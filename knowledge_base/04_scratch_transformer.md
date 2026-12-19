# Scratch Transformer | الترانسفورمر من الصفر

## Architecture

The model is a custom encoder-decoder Transformer.

Total parameters:
22,709,760

Encoder layers:
4

Decoder layers:
4

Attention heads:
6

Model dimension:
384

Feed-forward dimension:
1536

Dropout:
0.1

Vocabulary size:
16,000

## Custom implementation

The model implements its own multi-head attention,
scaled dot-product attention, positional encoding,
layer normalization, encoder layers and decoder layers.

It does not use the ready-made nn.Transformer or
nn.MultiheadAttention modules.

## Why build from scratch?

Building the architecture from scratch demonstrates
understanding of attention mechanisms and neural
sequence-to-sequence modeling.

## V2 optimization

The original trained checkpoint was preserved.

V2 improves the generation strategy without
additional weight training.

Selected checkpoint epoch:
25

## شرح النموذج

تم بناء الترانسفورمر من الصفر باستخدام PyTorch.

يحتوي على 4
طبقات Encoder و4
طبقات Decoder و6
رؤوس Attention.

عدد المعاملات:
22,709,760.

في النسخة الثانية تم تحسين طريقة التوليد
مع الاحتفاظ بالأوزان المدربة الأصلية.

## Source

outputs/transformer_scratch/final/config.json
src/transformer_scratch.py
