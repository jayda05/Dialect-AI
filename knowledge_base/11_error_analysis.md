# Error Analysis | تحليل الأخطاء

## Main limitations

Models can generate incorrect speaker roles,
irrelevant information, grammatical errors,
short or incomplete responses and repeated words.

Diagnostic flags identify potential problems.
They are not necessarily confirmed semantic errors.

## تحليل الأخطاء

قد ينتج النموذج ردا غير مناسب للسياق،
أو يختار دور المتحدث بشكل غير صحيح،
أو ينتج جملا قصيرة أو غير مكتملة.

تم الاحتفاظ بالردود الأصلية دون تعديل يدوي.


## Seq2Seq LSTM — test

Error type: wrong_speaker

Flagged samples: 5271

Error rate: 31.9842%


## Seq2Seq LSTM — test

Error type: unknown_speaker

Flagged samples: 522

Error rate: 3.1675%


## Seq2Seq LSTM — test

Error type: missing_speaker_prefix

Flagged samples: 1

Error rate: 0.0061%


## Seq2Seq LSTM — test

Error type: language_mismatch

Flagged samples: 101

Error rate: 0.6129%


## Seq2Seq LSTM — test

Error type: repetition

Flagged samples: 13

Error rate: 0.0789%


## Seq2Seq LSTM — test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — test

Error type: short_response

Flagged samples: 4457

Error rate: 27.0449%


## Seq2Seq LSTM — test

Error type: long_response

Flagged samples: 281

Error rate: 1.7051%


## Seq2Seq LSTM — test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — test

Error type: low_reference_similarity

Flagged samples: 6042

Error rate: 36.6626%


## Scratch Transformer — test

Error type: wrong_speaker

Flagged samples: 5707

Error rate: 34.6299%


## Scratch Transformer — test

Error type: unknown_speaker

Flagged samples: 242

Error rate: 1.4684%


## Scratch Transformer — test

Error type: missing_speaker_prefix

Flagged samples: 2

Error rate: 0.0121%


## Scratch Transformer — test

Error type: language_mismatch

Flagged samples: 113

Error rate: 0.6857%


## Scratch Transformer — test

Error type: repetition

Flagged samples: 56

Error rate: 0.3398%


## Scratch Transformer — test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## Scratch Transformer — test

Error type: short_response

Flagged samples: 4352

Error rate: 26.4078%


## Scratch Transformer — test

Error type: long_response

Flagged samples: 350

Error rate: 2.1238%


## Scratch Transformer — test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## Scratch Transformer — test

Error type: low_reference_similarity

Flagged samples: 6403

Error rate: 38.8532%


## mT5 + LoRA — test

Error type: wrong_speaker

Flagged samples: 7020

Error rate: 42.5971%


## mT5 + LoRA — test

Error type: unknown_speaker

Flagged samples: 710

Error rate: 4.3083%


## mT5 + LoRA — test

Error type: missing_speaker_prefix

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — test

Error type: language_mismatch

Flagged samples: 20

Error rate: 0.1214%


## mT5 + LoRA — test

Error type: repetition

Flagged samples: 51

Error rate: 0.3095%


## mT5 + LoRA — test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — test

Error type: short_response

Flagged samples: 2706

Error rate: 16.4199%


## mT5 + LoRA — test

Error type: long_response

Flagged samples: 1007

Error rate: 6.1104%


## mT5 + LoRA — test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — test

Error type: low_reference_similarity

Flagged samples: 5042

Error rate: 30.5947%


## Seq2Seq LSTM — zero_shot_test

Error type: wrong_speaker

Flagged samples: 1110

Error rate: 37.0989%


## Seq2Seq LSTM — zero_shot_test

Error type: unknown_speaker

Flagged samples: 159

Error rate: 5.3142%


## Seq2Seq LSTM — zero_shot_test

Error type: missing_speaker_prefix

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — zero_shot_test

Error type: language_mismatch

Flagged samples: 42

Error rate: 1.4037%


## Seq2Seq LSTM — zero_shot_test

Error type: repetition

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — zero_shot_test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — zero_shot_test

Error type: short_response

Flagged samples: 1020

Error rate: 34.0909%


## Seq2Seq LSTM — zero_shot_test

Error type: long_response

Flagged samples: 38

Error rate: 1.2701%


## Seq2Seq LSTM — zero_shot_test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## Seq2Seq LSTM — zero_shot_test

Error type: low_reference_similarity

Flagged samples: 1320

Error rate: 44.1176%


## Scratch Transformer — zero_shot_test

Error type: wrong_speaker

Flagged samples: 1308

Error rate: 43.7166%


## Scratch Transformer — zero_shot_test

Error type: unknown_speaker

Flagged samples: 105

Error rate: 3.5094%


## Scratch Transformer — zero_shot_test

Error type: missing_speaker_prefix

Flagged samples: 1

Error rate: 0.0334%


## Scratch Transformer — zero_shot_test

Error type: language_mismatch

Flagged samples: 21

Error rate: 0.7019%


## Scratch Transformer — zero_shot_test

Error type: repetition

Flagged samples: 8

Error rate: 0.2674%


## Scratch Transformer — zero_shot_test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## Scratch Transformer — zero_shot_test

Error type: short_response

Flagged samples: 701

Error rate: 23.4291%


## Scratch Transformer — zero_shot_test

Error type: long_response

Flagged samples: 75

Error rate: 2.5067%


## Scratch Transformer — zero_shot_test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## Scratch Transformer — zero_shot_test

Error type: low_reference_similarity

Flagged samples: 1208

Error rate: 40.3743%


## mT5 + LoRA — zero_shot_test

Error type: wrong_speaker

Flagged samples: 1315

Error rate: 43.9505%


## mT5 + LoRA — zero_shot_test

Error type: unknown_speaker

Flagged samples: 209

Error rate: 6.9853%


## mT5 + LoRA — zero_shot_test

Error type: missing_speaker_prefix

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — zero_shot_test

Error type: language_mismatch

Flagged samples: 7

Error rate: 0.2340%


## mT5 + LoRA — zero_shot_test

Error type: repetition

Flagged samples: 9

Error rate: 0.3008%


## mT5 + LoRA — zero_shot_test

Error type: copies_last_turn

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — zero_shot_test

Error type: short_response

Flagged samples: 517

Error rate: 17.2794%


## mT5 + LoRA — zero_shot_test

Error type: long_response

Flagged samples: 155

Error rate: 5.1805%


## mT5 + LoRA — zero_shot_test

Error type: empty_response

Flagged samples: 0

Error rate: 0.0000%


## mT5 + LoRA — zero_shot_test

Error type: low_reference_similarity

Flagged samples: 924

Error rate: 30.8824%


## Source

outputs/unified_evaluation/error_analysis/error_summary.csv
