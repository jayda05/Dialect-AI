# Seq2Seq LSTM | نموذج LSTM

## Architecture

The model uses a bidirectional LSTM encoder,
a recurrent decoder and Bahdanau Attention.

Total parameters: 27,155,328

Vocabulary size: 16,000

Embedding dimension: 256

Hidden dimension: 256

Attention dimension: 256

Encoder output dimension: 512

Dropout: 0.2

Best epoch: 8

## Tokenization and generation

The model uses a SentencePiece BPE tokenizer.

Maximum context length:
128 tokens.

Maximum target length:
96 tokens.

Decoding: Improved Greedy

Repetition penalty: 1.2

No-repeat n-gram size:
3

## شرح النموذج

يستخدم النموذج Encoder ثنائي الاتجاه لفهم السياق،
ثم Decoder لتوليد الرد كلمة بعد كلمة على مستوى التوكنات.

تسمح Bahdanau Attention بالتركيز على الأجزاء
الأكثر أهمية من المدخلات أثناء التوليد.

عدد المعاملات هو 27,155,328.

تم اختيار أفضل checkpoint عند epoch
8.

## Source

outputs/seq2seq/final/config.json
