# Evaluation Metrics | مقاييس التقييم

## BLEU

BLEU measures matching n-grams between generated
responses and reference responses, with a brevity
penalty.

BLEU is a reference-overlap metric, not a direct
measure of semantic correctness.

## chrF++

chrF++ measures character and word n-gram overlap.

It is useful for morphologically rich languages
and spelling variation, including Arabic dialects.

## ROUGE-L

ROUGE-L measures similarity using the longest
common subsequence.

## Distinct-1 and Distinct-2

These metrics measure lexical diversity using
unique unigrams and bigrams.

## Speaker accuracy

Speaker accuracy evaluates whether the generated
speaker matches the reference speaker.

Normalized speaker accuracy reduces the effect
of differences in capitalization and formatting.

## Language accuracy

Language accuracy measures agreement between
the requested language and detected output language.

## Repetition rate

The repetition diagnostic detects repeated
word trigrams in generated responses.

## Qualitative evaluation

Relevance, fluency and coherence were assessed
through an exploratory AI-assisted evaluation.

This is not independent human evaluation.

## شرح المقاييس

BLEU يقيس تشابه التوكنات والكلمات مع الرد المرجعي.

chrF++ يقيس تشابه الحروف والكلمات وهو مفيد
مع اختلافات الكتابة واللهجات العربية.

ROUGE-L يعتمد على أطول تسلسل مشترك.

Distinct يقيس تنوع الكلمات والتعبيرات.

Speaker Accuracy يقيس صحة الدور المتوقع للمتحدث.

لا يوجد مقياس واحد يكفي لتحديد أفضل نموذج
في جميع جوانب المحادثة.

## Sources

src/evaluation.py
outputs/unified_evaluation/unified_metrics_v2.csv


## BLEU calculation | حساب مقياس BLEU

BLEU measures modified n-gram precision between
generated responses and reference responses,
with a brevity penalty for short predictions.

The unified evaluation uses corpus-level
SacreBLEU with the default 13a tokenizer.

ازاي حسبنا BLEU؟

يتم حساب BLEU عن طريق مقارنة تسلسلات الكلمات
في الرد الناتج مع الرد المرجعي، مع تطبيق
عقوبة على الردود القصيرة.

استخدمنا مكتبة SacreBLEU لحساب المقياس
على مجموعة الردود بالكامل.

BLEU does not directly measure semantic correctness.

## chrF++ calculation | حساب مقياس chrF++

chrF++ measures character and word n-gram overlap
between predictions and reference responses.

يقيس chrF++ التشابه بين الحروف والكلمات،
وهو مفيد عند التعامل مع اختلافات الكتابة العربية.

## ROUGE-L calculation | حساب مقياس ROUGE-L

ROUGE-L uses the longest common subsequence
between generated and reference responses.

يعتمد ROUGE-L على أطول تسلسل مشترك بين
الرد الناتج والرد المرجعي.

## Distinct calculation | حساب التنوع اللغوي

Distinct-1 measures the proportion of unique
unigrams in generated responses.

Distinct-2 measures the proportion of unique
bigrams in generated responses.

يقيس Distinct-1 تنوع الكلمات المفردة،
بينما يقيس Distinct-2 تنوع أزواج الكلمات.

## Metric interpretation | تفسير النتائج

There is no single metric that fully measures
dialogue generation quality.

High reference overlap does not guarantee
that a response is relevant or factually correct.

ارتفاع قيمة المقياس لا يضمن أن الرد صحيح
أو مناسب للسياق.

## Additional sources

src/evaluation.py

outputs/unified_evaluation/unified_metrics_v2.csv
