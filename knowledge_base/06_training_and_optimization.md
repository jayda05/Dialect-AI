# Training and Optimization | التدريب والتحسين

## LSTM training

The LSTM model was further trained in V2.

The final checkpoint was selected at epoch
8.

Validation loss:
4.4645

Validation perplexity:
86.8753

## Scratch Transformer training

The scratch Transformer checkpoint was selected
at epoch 25.

Validation loss:
4.1640

Validation perplexity:
64.3269

V2 changed decoding rather than training
additional weights.

## mT5 training

The pretrained model was fine-tuned using LoRA.

Best epoch: 3

Best validation loss:
3.4457

## Improved Greedy Decoding

The final models use deterministic greedy
generation with repetition controls.

A repetition penalty of 1.2 discourages
repeated tokens.

A no-repeat n-gram size of 3 blocks repeated
token trigrams.

mT5 also blocks 100 sentinel token IDs.

## تحسين التدريب والتوليد

تم اختيار أفضل النماذج وإعدادات التوليد
باستخدام بيانات التحقق.

تم تقليل التكرار باستخدام Repetition Penalty
وNo Repeat N-gram.

لا يمكن مقارنة قيم Loss وPerplexity مباشرة
بين النماذج التي تستخدم Tokenizers مختلفة.

## Sources

outputs/seq2seq/final/config.json
outputs/transformer_scratch/final/config.json
outputs/pretrained_mt5/final/config.json
