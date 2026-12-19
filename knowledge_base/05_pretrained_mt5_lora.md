# Pretrained mT5 and LoRA | النموذج المدرب مسبقا

## Architecture

The model uses a pretrained multilingual
encoder-decoder Transformer.

Base parameters: 300,178,816

LoRA adapter parameters: 1,376,256

Total parameters: 301,555,072

Trainable parameter percentage:
0.4564%.

## What is LoRA?

LoRA stands for Low-Rank Adaptation.

It introduces small trainable matrices into
selected neural network layers while keeping
the original base model weights frozen.

## Why use LoRA?

LoRA reduces the number of trainable parameters,
training memory requirements and adapter storage.

It makes fine-tuning a large pretrained model
more practical on limited GPU hardware.

LoRA does not remove the need to load the base
model during inference.

## Final configuration

Best epoch: 3

Maximum source length:
192

Maximum target length:
96

Generation strategy:
Blocked_Greedy

## لماذا استخدمنا LoRA؟

تسمح LoRA بتدريب عدد صغير من المعاملات
مع تجميد الأوزان الأصلية للنموذج.

تم تدريب 1,376,256 معامل فقط،
أي حوالي 0.4564% من إجمالي المعاملات.

يساعد ذلك في تقليل تكلفة التدريب
واستهلاك الذاكرة ومساحة حفظ الـ Adapter.

## Source

outputs/pretrained_mt5/final/config.json
