"""
LLaDA2.0-Uni: MoE-based dLLM Backbone
Mixture of Experts для дискретной диффузионной языковой модели
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class MoEFFN(nn.Module):
    """
    Mixture of Experts Feed-Forward Network
    Несколько "экспертов", активируемых через маршрутизацию
    """
    
    def __init__(
        self,
        dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_capacity: Optional[int] = None
    ):
        super().__init__()
        
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_capacity = expert_capacity
        
        # Создаём экспертов
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.GELU(),
                nn.Linear(dim * 4, dim)
            )
            for _ in range(num_experts)
        ])
        
        # Router - определяет какой эксперт активировать
        self.router = nn.Linear(dim, num_experts)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, L, dim]
            
        Returns:
            output: [B, L, dim]
            load: информация о нагрузке на экспертов
        """
        B, L, dim = x.shape
        x_flat = x.view(-1, dim)  # [B*L, dim]
        
        # Маршрутизация
        router_logits = self.router(x_flat)  # [B*L, num_experts]
        router_probs = F.softmax(router_logits, dim=1)
        
        # Выбираем top-k экспертов
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=1, keepdim=True)
        
        # Инициализация выхода
        output = torch.zeros_like(x_flat)
        
        # Применяем каждого эксперта
        for i in range(self.num_experts):
            # Маска для токенов, которые идут к эксперту i
            expert_mask = (top_k_indices == i).any(dim=1)
            
            if expert_mask.sum() > 0:
                expert_input = x_flat[expert_mask]
                expert_output = self.experts[i](expert_input)
                
                # Взвешиваем по вероятности
                # Для упрощения: используем равномерное распределение среди top-k
                output[expert_mask] += expert_output / self.top_k
        
        # Информация о нагрузке
        load = router_probs.mean(dim=0)
        
        return output.view(B, L, dim), load


class BlockMaskedDiffusionAttention(nn.Module):
    """
    Attention с поддержкой block-level masked diffusion
    Позволяет работать с замаскированными токенами
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mask_token_id: int = 8192
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.mask_token_id = mask_token_id
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        
        self.scale = self.head_dim ** -0.5
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, dim]
            mask: [B, L] опциональная маска (True = замаскировано)
            
        Returns:
            output: [B, L, dim]
        """
        B, L, _ = x.shape
        
        # Проекции
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            # Маскируем attention для замаскированных токенов
            # Только для padding mask, не для diffusion mask
            mask_2d = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            attn = attn.masked_fill(mask_2d, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        
        out = out.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.o_proj(out)


class MoEDiffusionBlock(nn.Module):
    """
    Блок дискретной диффузии с MoE
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BlockMaskedDiffusionAttention(dim, num_heads)
        
        self.norm2 = nn.LayerNorm(dim)
        self.moe = MoEFFN(dim, num_experts, top_k)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention с residual
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        
        # MoE FFN с residual
        moe_out, load = self.moe(self.norm2(x))
        x = x + self.dropout(moe_out)
        
        return x, load


class DiscreteDiffusionLLM(nn.Module):
    """
    Дискретная диффузионная языковая модель с MoE
    """
    
    def __init__(
        self,
        vocab_size: int = 8193,  # +1 for mask token
        dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        num_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        
        # Токен эмбеддинги
        self.token_emb = nn.Embedding(vocab_size, dim)
        
        # Позиционные эмбеддинги
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        
        # Time embedding для диффузии (шаг t)
        self.time_emb = nn.Embedding(1024, dim)  # max steps
        
        # Блоки
        self.blocks = nn.ModuleList([
            MoEDiffusionBlock(
                dim=dim,
                num_heads=num_heads,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(dim)
        
        # Голова для предсказания токенов
        self.head = nn.Linear(dim, vocab_size)
        
    def forward(
        self,
        tokens: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            tokens: [B, L] - входные токены
            t: [B] - шаг диффузии (None для обычного языкового моделирования)
            mask: [B, L] - маска для attention
            condition: [B, L, dim] - опциональное условие
            
        Returns:
            logits: [B, L, vocab_size]
        """
        B, L = tokens.shape
        
        # Токен эмбеддинги
        x = self.token_emb(tokens)
        
        # Позиционные эмбеддинги
        positions = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_emb(positions)
        
        # Time embedding (для диффузии)
        if t is not None:
            t_emb = self.time_emb(torch.clamp(t, max=1023))
            x = x + t_emb.unsqueeze(1)
        
        # Добавляем условие если есть
        if condition is not None:
            x = x + condition
        
        # Проход через блоки
        for block in self.blocks:
            x, load = block(x, mask)
        
        x = self.norm(x)
        logits = self.head(x)
        
        return logits
    
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        num_steps: int = 100,
        temperature: float = 1.0,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Генерация с использованием дискретной диффузии
        
        Args:
            prompt_tokens: [B, L_prompt] - промпт
            num_steps: число шагов диффузии
            temperature: температура для семплирования
            condition: опциональное условие
            
        Returns:
            generated_tokens: [B, L]
        """
        B = prompt_tokens.shape[0]
        device = prompt_tokens.device
        
        # Начинаем с полностью замаскированных токенов
        current_tokens = torch.full(
            (B, 64),  # фиксированная длина для примера
            self.vocab_size - 1,  # mask token
            dtype=torch.long,
            device=device
        )
        
        # Вставляем промпт
        current_tokens[:, :prompt_tokens.shape[1]] = prompt_tokens
        
        # Обратная диффузия
        for t in reversed(range(num_steps)):
            t_tensor = torch.full((B,), t, device=device)
            
            # Предсказываем токены
            logits = self.forward(current_tokens, t=t_tensor, condition=condition)
            
            # Семплирование
            probs = F.softmax(logits / temperature, dim=-1)
            new_tokens = torch.multinomial(probs.view(-1, self.vocab_size), 1)
            new_tokens = new_tokens.view(B, -1)
            
            # Обновляем только замаскированные позиции
            mask = current_tokens == (self.vocab_size - 1)
            current_tokens = torch.where(mask, new_tokens, current_tokens)
        
        return current_tokens


# Пример использования
if __name__ == "__main__":
    # Создаём модель
    model = DiscreteDiffusionLLM(
        vocab_size=8193,
        dim=768,
        num_layers=12,
        num_heads=12,
        num_experts=8,
        top_k=2
    )
    
    # Тестовые данные
    tokens = torch.randint(0, 8192, (2, 32))
    t = torch.randint(0, 100, (2,))
    
    # Forward pass
    logits = model(tokens, t=t)
    print(f"Input tokens shape: {tokens.shape}")
    print(f"Output logits shape: {logits.shape}")
    
    # Генерация
    prompt = torch.randint(0, 8192, (1, 8))
    generated = model.generate(prompt, num_steps=20)
    print(f"Generated tokens shape: {generated.shape}")
