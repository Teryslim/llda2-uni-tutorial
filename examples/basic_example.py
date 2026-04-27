"""
Пример использования LLaDA2.0-Uni
Учебная реализация для понимания архитектуры
"""

import torch
from src import SigLIPVQTokenizer, DiscreteDiffusionLLM, DiffusionDecoder
from src.tokenizer import DiscreteDiffusion


def main():
    print("=" * 60)
    print("LLaDA2.0-Uni Tutorial - Пример использования")
    print("=" * 60)
    
    # 1. Инициализация компонентов
    print("\n[1] Инициализация компонентов...")
    
    tokenizer = SigLIPVQTokenizer(
        image_size=256,
        patch_size=16,
        vocab_size=8192,
        embed_dim=768
    )
    
    backbone = DiscreteDiffusionLLM(
        vocab_size=8193,
        dim=768,
        num_layers=12,
        num_heads=12,
        num_experts=8,
        top_k=2
    )
    
    decoder = DiffusionDecoder(
        token_dim=768,
        vocab_size=8192,
        image_size=256,
        base_channels=64  # Уменьшено для примера
    )
    
    print("   ✓ Tokenizer инициализирован")
    print("   ✓ Backbone (MoE dLLM) инициализирован")
    print("   ✓ Diffusion Decoder инициализирован")
    
    # 2. Кодирование изображения
    print("\n[2] Кодирование изображения в токены...")
    
    images = torch.randn(1, 3, 256, 256)
    indices, quantized, _ = tokenizer(images)
    
    print(f"   Input: {images.shape}")
    print(f"   Indices shape: {indices.shape}")
    print(f"   Quantized shape: {quantized.shape}")
    
    # 3. Обработка через backbone (дискретная диффузия)
    print("\n[3] Обработка через MoE Backbone...")
    
    diffusion = DiscreteDiffusion(num_tokens=8192, num_steps=100)
    
    # Добавляем шум
    noisy_tokens, mask = diffusion.add_noise(indices, t=50)
    
    # Модель предсказывает исходные токены
    t = torch.tensor([50])
    logits = backbone(noisy_tokens, t=t)
    
    print(f"   Noisy tokens shape: {noisy_tokens.shape}")
    print(f"   Output logits shape: {logits.shape}")
    
    # 4. Декодирование обратно в изображение
    print("\n[4] Декодирование токенов в изображение...")
    
    # Предсказанные индексы
    predicted_indices = logits.argmax(dim=-1)
    predicted_indices = predicted_indices[:, :indices.shape[1]]  # Обрезаем до нужной длины
    
    # Декодируем
    reconstructed = decoder.sample(predicted_indices, num_steps=50)
    
    print(f"   Predicted indices shape: {predicted_indices.shape}")
    print(f"   Reconstructed image shape: {reconstructed.shape}")
    
    # 5. Генерация из текста (упрощённо)
    print("\n[5] Генерация изображения из текста...")
    
    # Текстовый промпт (упрощённо - просто случайные токены)
    text_tokens = torch.randint(0, 8192, (1, 16))
    
    # Генерация через backbone
    generated_tokens = backbone.generate(
        text_tokens,
        num_steps=20,
        temperature=1.0
    )
    
    # Декодирование
    generated_image = decoder.sample(generated_tokens, num_steps=50)
    
    print(f"   Text tokens: {text_tokens.shape}")
    print(f"   Generated tokens: {generated_tokens.shape}")
    print(f"   Generated image: {generated_image.shape}")
    
    print("\n" + "=" * 60)
    print("Пример завершён успешно!")
    print("=" * 60)


if __name__ == "__main__":
    main()
