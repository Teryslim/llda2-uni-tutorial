# LLaDA2.0-Uni Tutorial Implementation

Учебная реализация архитектуры LLaDA2.0-Uni — унифицированной дискретной диффузионной языковой модели (dLLM) для мультимодального понимания и генерации.

Оригинальная статья: [LLaDA2.0-Uni](https://huggingface.co/papers/2604.20796)

## Архитектура

```
┌─────────────────────────────────────────────────────────────┐
│                    LLaDA2.0-Uni Architecture                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    │
│  │   Image     │    │   SigLIP    │    │    VQ       │    │
│  │   Input     │───▶│   Encoder   │───▶│  Tokenizer  │    │
│  └─────────────┘    └─────────────┘    └──────┬──────┘    │
│                                                │            │
│  ┌─────────────┐    ┌─────────────┐           ▼            │
│  │    Text     │    │   Text     │    ┌─────────────┐     │
│  │   Input     │───▶│  Embedding │───▶│   dLLM      │     │
│  └─────────────┘    └─────────────┘    │  (MoE)      │     │
│                                         └──────┬──────┘     │
│                                                │            │
│                                               ▼             │
│                                         ┌─────────────┐     │
│                                         │  Diffusion  │     │
│                                         │   Decoder   │     │
│                                         └──────┬──────┘     │
│                                                │            │
│                                               ▼             │
│                                         ┌─────────────┐     │
│                                         │  Generated  │     │
│                                         │    Image    │     │
│                                         └─────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

## Ключевые компоненты

### 1. Семантический дискретный токенизатор (SigLIP-VQ)
- Кодирует непрерывные визуальные входы в дискретные токены
- Использует SigLIP для семантического понимания
- VQ (Vector Quantization) для дискретизации

### 2. MoE-based dLLM Backbone
- Mixture of Experts (MoE) архитектура
- Block-level masked diffusion для text и vision
- Prefix-aware оптимизации для эффективного inference

### 3. Diffusion Decoder
- Реконструирует визуальные токены в высококачественные изображения
- Few-step distillation для ускорения генерации

## Установка

```bash
pip install torch transformers diffusers
```

## Структура проекта

```
llda2-uni-tutorial/
├── README.md
├── configs/              # Конфигурации модели
├── src/
│   ├── tokenizer/        # SigLIP-VQ токенизатор
│   ├── backbone/         # MoE dLLM backbone
│   ├── decoder/          # Diffusion decoder
│   └── utils/           # Утилиты
├── examples/             # Примеры использования
└── notebooks/           # Jupyter ноутбуки
```

## Основные концепции

### Дискретная диффузия (Discrete Diffusion)
В отличие от обычной диффузии, работающей с непрерывными данными, дискретная диффузия работает с дискретными токенами:

```
x_t → x_{t-1}: маскируем случайные токены и предсказываем их
```

### Masked Diffusion
```python
# Блочное маскирование для эффективности
masked_tokens = tokens.clone()
mask = random_mask(tokens.shape, ratio=0.15)
masked_tokens[mask] = <MASK>
```

## Ссылки

- [Оригинальный код](https://github.com/inclusionAI/LLaDA2.0-Uni)
- [Paper](https://huggingface.co/papers/2604.20796)
- [HuggingFace Model](https://huggingface.co/inclusionAI/LLaDA2.0-Uni)

## Лицензия

MIT License
