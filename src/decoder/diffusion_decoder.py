"""
LLaDA2.0-Uni: Diffusion Decoder
Реконструкция визуальных токенов в высококачественные изображения
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class SinusoidalPositionEmbedding(nn.Module):
    """Синусоидальные позиционные эмбеддинги для диффузии"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: [B] - временные шаги
            
        Returns:
            embeddings: [B, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        
        return embeddings


class ResidualBlock(nn.Module):
    """Блок с residual соединением"""
    
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        self.time_mlp = nn.Linear(time_dim, out_channels)
        
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        
        self.act = nn.SiLU()
        
        # Skip connection если каналы не совпадают
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()
            
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        
        # Добавляем time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention блок для U-Net"""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Normalize
        h = self.norm(x)
        
        # Reshape для attention
        h = h.reshape(B, C, H * W).permute(0, 2, 1)  # [B, H*W, C]
        
        # QKV
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Multi-head attention
        q = q.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, H * W, C)
        
        out = self.proj(out)
        
        # Reshape обратно
        out = out.permute(0, 2, 1).reshape(B, C, H, W)
        
        return x + out


class DiffusionDecoder(nn.Module):
    """
    Diffusion Decoder для реконструкции изображений из токенов
    
    Архитектура: U-Net style с attention
    """
    
    def __init__(
        self,
        token_dim: int = 768,
        vocab_size: int = 8192,
        image_size: int = 256,
        base_channels: int = 128,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        num_heads: int = 8,
        num_steps: int = 1000
    ):
        super().__init__()
        
        self.token_dim = token_dim
        self.vocab_size = vocab_size
        self.image_size = image_size
        self.num_steps = num_steps
        
        # Codebook lookup (эмбеддинги токенов)
        self.codebook = nn.Embedding(vocab_size, token_dim)
        
        # Проекция токенов в каналы изображения
        num_patches = (image_size // 16) ** 2  # After 4x downsampling
        self.token_proj = nn.Linear(token_dim, base_channels * channel_mults[0])
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(base_channels),
            nn.Linear(base_channels, base_channels * 4),
            nn.SiLU(),
            nn.Linear(base_channels * 4, base_channels * 4)
        )
        
        # Encoder (downsampling)
        self.encoder = nn.ModuleList()
        in_channels = base_channels
        
        for i, mult in enumerate(channel_mults):
            out_channels = base_channels * mult
            
            # Downsample блок
            block = nn.ModuleList()
            for _ in range(num_res_blocks):
                block.append(ResidualBlock(in_channels, out_channels, base_channels * 4))
                block.append(AttentionBlock(out_channels, num_heads))
                in_channels = out_channels
                
            # Downsample в конце (кроме последнего)
            if i < len(channel_mults) - 1:
                block.append(nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1))
                
            self.encoder.append(block)
            
        # Middle
        self.middle = nn.ModuleList([
            ResidualBlock(in_channels, in_channels, base_channels * 4),
            AttentionBlock(in_channels, num_heads),
            ResidualBlock(in_channels, in_channels, base_channels * 4)
        ])
        
        # Decoder (upsampling)
        self.decoder = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_mults)):
            out_channels = base_channels * mult
            
            # Upsample блок
            block = nn.ModuleList()
            
            for _ in range(num_res_blocks + 1):
                block.append(ResidualBlock(in_channels, out_channels, base_channels * 4))
                block.append(AttentionBlock(out_channels, num_heads))
                in_channels = out_channels
                
            # Upsample в начале (кроме первого)
            if i < len(channel_mults) - 1:
                block.insert(0, nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1))
                
            self.decoder.append(block)
            
        # Final output
        self.final_norm = nn.GroupNorm(8, base_channels)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(base_channels, 3, 3, padding=1)
        
    def forward(self, tokens: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, num_patches] - индексы токенов
            t: [B] - временной шаг
            
        Returns:
            images: [B, 3, H, W]
        """
        B = tokens.shape[0]
        
        # Получаем эмбеддинги токенов
        x = self.codebook(tokens)  # [B, num_patches, token_dim]
        
        # Проекция
        x = self.token_proj(x)  # [B, num_patches, base_channels]
        
        # Reshape в 2D
        num_patches_side = int(tokens.shape[1] ** 0.5)
        x = x.transpose(1, 2).reshape(B, -1, num_patches_side, num_patches_side)
        
        # Time embedding
        time_emb = self.time_mlp(t)
        
        # Encoder
        skips = []
        for block in self.encoder:
            for module in block:
                if isinstance(module, nn.Conv2d):
                    x = module(x)
                else:
                    x = module(x, time_emb) if hasattr(module, 'time_mlp') else module(x)
            skips.append(x)
            
        # Middle
        for module in self.middle:
            x = module(x, time_emb) if hasattr(module, 'time_mlp') else module(x)
            
        # Decoder
        for i, block in enumerate(self.decoder):
            for module in block:
                if isinstance(module, nn.ConvTranspose2d):
                    x = module(x)
                else:
                    x = module(x, time_emb) if hasattr(module, 'time_mlp') else module(x)
                    
        # Final
        x = self.final_norm(x)
        x = self.final_act(x)
        x = self.final_conv(x)
        
        return x
    
    @torch.no_grad()
    def sample(self, tokens: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        """
        Семплирование изображений
        
        Args:
            tokens: [B, num_patches] - токены условия
            num_steps: число шагов DDPM
            
        Returns:
            images: [B, 3, H, W]
        """
        num_steps = num_steps or self.num_steps
        
        # Начинаем с случайного шума
        device = tokens.device
        B = tokens.shape[0]
        
        # Простой DDPM семплинг (упрощённый)
        x = torch.randn(B, 3, self.image_size, self.image_size, device=device)
        
        for t in reversed(range(num_steps)):
            t_tensor = torch.full((B,), t, device=device)
            
            # Предсказание шума
            predicted = self.forward(tokens, t_tensor)
            
            # Упрощённое обновление
            if t > 0:
                x = x + (predicted - x) * 0.1
            else:
                x = predicted
                
        return torch.sigmoid(x)


# Пример использования
if __name__ == "__main__":
    decoder = DiffusionDecoder(
        token_dim=768,
        vocab_size=8192,
        image_size=256,
        base_channels=128
    )
    
    # Тестовые токены
    tokens = torch.randint(0, 8192, (2, 256))  # 16x16 = 256 patches
    t = torch.randint(0, 1000, (2,))
    
    # Forward
    output = decoder(tokens, t)
    print(f"Output shape: {output.shape}")
    
    # Sampling
    sampled = decoder.sample(tokens, num_steps=50)
    print(f"Sampled shape: {sampled.shape}")
