# Dataset and Preprocessing | البيانات والمعالجة

## Dataset distribution

Training samples: 90,668

Development samples: 16,574

Test samples: 16,480

Zero-shot samples: 2,992

Total samples: 126,714

## Dataset structure

Each example contains a conversation ID, country,
dialect, domain, language, split, turn index,
conversation context and target response.

## Preprocessing

Language tags identify English and Arabic inputs.

Arabic contexts contain dialect metadata.

Tokenizers convert text into numerical token IDs.

Recent dialogue turns are preserved when the input
exceeds the model's maximum source length.

Each architecture uses its own tokenizer and
preprocessing pipeline.

## معالجة البيانات

تم تقسيم البيانات إلى تدريب وتحقق واختبار
واختبار للدول غير الموجودة في بيانات التدريب.

تستخدم علامات اللغة واللهجة لمساعدة النموذج
على تحديد اللغة المطلوبة.

يتم الاحتفاظ بأحدث أجزاء المحادثة عند تجاوز
الحد الأقصى لطول المدخلات.

## Source

assets/app_metadata.json
