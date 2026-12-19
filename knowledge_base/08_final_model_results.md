# Final Model Results | النتائج النهائية

The following scores come directly from the saved
unified evaluation CSV files.

Higher BLEU, chrF++ and ROUGE-L indicate higher
reference overlap, not necessarily better semantics.


## test — All results


### Seq2Seq LSTM

Samples: 16,480

BLEU: 1.9856

chrF++: 14.0722

ROUGE-L: 12.4966

Normalized speaker accuracy:
68.0158%

Language accuracy:
99.3871%

Distinct-1: 6.9876

Distinct-2: 26.6297

Repetition rate:
0.0789%

### Scratch Transformer

Samples: 16,480

BLEU: 2.2410

chrF++: 14.1465

ROUGE-L: 11.6014

Normalized speaker accuracy:
65.3701%

Language accuracy:
99.3143%

Distinct-1: 3.2656

Distinct-2: 16.0600

Repetition rate:
0.3398%

### mT5 + LoRA

Samples: 16,480

BLEU: 1.2574

chrF++: 14.5745

ROUGE-L: 9.7101

Normalized speaker accuracy:
57.4029%

Language accuracy:
99.8786%

Distinct-1: 2.5573

Distinct-2: 12.5893

Repetition rate:
0.3095%


### Highest BLEU on test, All

Highest BLEU on test, All:
Scratch Transformer
with 2.2410.

أفضل نموذج في مقياس BLEU
على مجموعة test ولغة All
هو Scratch Transformer
بنتيجة 2.2410.


### Highest chrF++ on test, All

Highest chrF++ on test, All:
mT5 + LoRA
with 14.5745.

أفضل نموذج في مقياس chrF++
على مجموعة test ولغة All
هو mT5 + LoRA
بنتيجة 14.5745.


### Highest ROUGE_L on test, All

Highest ROUGE_L on test, All:
Seq2Seq LSTM
with 12.4966.

أفضل نموذج في مقياس ROUGE_L
على مجموعة test ولغة All
هو Seq2Seq LSTM
بنتيجة 12.4966.


### Highest speaker_normalized on test, All

Highest speaker_normalized on test, All:
Seq2Seq LSTM
with 68.0158.

أفضل نموذج في مقياس speaker_normalized
على مجموعة test ولغة All
هو Seq2Seq LSTM
بنتيجة 68.0158.


## test — English results


### Seq2Seq LSTM

Samples: 8,240

BLEU: 2.9227

chrF++: 17.0263

ROUGE-L: 18.2223

Normalized speaker accuracy:
68.8956%

Language accuracy:
100.0000%

Distinct-1: 3.5339

Distinct-2: 16.5955

Repetition rate:
0.1092%

### Scratch Transformer

Samples: 8,240

BLEU: 3.3229

chrF++: 17.4969

ROUGE-L: 17.0233

Normalized speaker accuracy:
66.4199%

Language accuracy:
100.0000%

Distinct-1: 1.5778

Distinct-2: 8.9622

Repetition rate:
0.6675%

### mT5 + LoRA

Samples: 8,240

BLEU: 1.8653

chrF++: 17.4347

ROUGE-L: 15.2331

Normalized speaker accuracy:
58.2888%

Language accuracy:
100.0000%

Distinct-1: 1.8082

Distinct-2: 9.1441

Repetition rate:
0.6189%


### Highest BLEU on test, English

Highest BLEU on test, English:
Scratch Transformer
with 3.3229.

أفضل نموذج في مقياس BLEU
على مجموعة test ولغة English
هو Scratch Transformer
بنتيجة 3.3229.


### Highest chrF++ on test, English

Highest chrF++ on test, English:
Scratch Transformer
with 17.4969.

أفضل نموذج في مقياس chrF++
على مجموعة test ولغة English
هو Scratch Transformer
بنتيجة 17.4969.


### Highest ROUGE_L on test, English

Highest ROUGE_L on test, English:
Seq2Seq LSTM
with 18.2223.

أفضل نموذج في مقياس ROUGE_L
على مجموعة test ولغة English
هو Seq2Seq LSTM
بنتيجة 18.2223.


### Highest speaker_normalized on test, English

Highest speaker_normalized on test, English:
Seq2Seq LSTM
with 68.8956.

أفضل نموذج في مقياس speaker_normalized
على مجموعة test ولغة English
هو Seq2Seq LSTM
بنتيجة 68.8956.


## test — Arabic results


### Seq2Seq LSTM

Samples: 8,240

BLEU: 0.4394

chrF++: 9.8228

ROUGE-L: 6.7709

Normalized speaker accuracy:
67.1359%

Language accuracy:
98.7743%

Distinct-1: 14.4013

Distinct-2: 48.7725

Repetition rate:
0.0485%

### Scratch Transformer

Samples: 8,240

BLEU: 0.4872

chrF++: 9.2482

ROUGE-L: 6.1794

Normalized speaker accuracy:
64.3204%

Language accuracy:
98.6286%

Distinct-1: 7.3865

Distinct-2: 33.7633

Repetition rate:
0.0121%

### mT5 + LoRA

Samples: 8,240

BLEU: 0.1949

chrF++: 10.4462

ROUGE-L: 4.1871

Normalized speaker accuracy:
56.5170%

Language accuracy:
99.7573%

Distinct-1: 4.3470

Distinct-2: 19.9643

Repetition rate:
0.0000%


### Highest BLEU on test, Arabic

Highest BLEU on test, Arabic:
Scratch Transformer
with 0.4872.

أفضل نموذج في مقياس BLEU
على مجموعة test ولغة Arabic
هو Scratch Transformer
بنتيجة 0.4872.


### Highest chrF++ on test, Arabic

Highest chrF++ on test, Arabic:
mT5 + LoRA
with 10.4462.

أفضل نموذج في مقياس chrF++
على مجموعة test ولغة Arabic
هو mT5 + LoRA
بنتيجة 10.4462.


### Highest ROUGE_L on test, Arabic

Highest ROUGE_L on test, Arabic:
Seq2Seq LSTM
with 6.7709.

أفضل نموذج في مقياس ROUGE_L
على مجموعة test ولغة Arabic
هو Seq2Seq LSTM
بنتيجة 6.7709.


### Highest speaker_normalized on test, Arabic

Highest speaker_normalized on test, Arabic:
Seq2Seq LSTM
with 67.1359.

أفضل نموذج في مقياس speaker_normalized
على مجموعة test ولغة Arabic
هو Seq2Seq LSTM
بنتيجة 67.1359.


## zero_shot_test — All results


### Seq2Seq LSTM

Samples: 2,992

BLEU: 2.0510

chrF++: 13.5893

ROUGE-L: 11.6796

Normalized speaker accuracy:
62.9011%

Language accuracy:
98.5963%

Distinct-1: 11.5108

Distinct-2: 33.5064

Repetition rate:
0.0000%

### Scratch Transformer

Samples: 2,992

BLEU: 2.3919

chrF++: 14.1603

ROUGE-L: 10.5811

Normalized speaker accuracy:
56.2834%

Language accuracy:
99.2981%

Distinct-1: 6.6672

Distinct-2: 26.8409

Repetition rate:
0.2674%

### mT5 + LoRA

Samples: 2,992

BLEU: 1.3665

chrF++: 14.8023

ROUGE-L: 9.8651

Normalized speaker accuracy:
56.0495%

Language accuracy:
99.7660%

Distinct-1: 5.6931

Distinct-2: 20.9730

Repetition rate:
0.3008%


### Highest BLEU on zero_shot_test, All

Highest BLEU on zero_shot_test, All:
Scratch Transformer
with 2.3919.

أفضل نموذج في مقياس BLEU
على مجموعة zero_shot_test ولغة All
هو Scratch Transformer
بنتيجة 2.3919.


### Highest chrF++ on zero_shot_test, All

Highest chrF++ on zero_shot_test, All:
mT5 + LoRA
with 14.8023.

أفضل نموذج في مقياس chrF++
على مجموعة zero_shot_test ولغة All
هو mT5 + LoRA
بنتيجة 14.8023.


### Highest ROUGE_L on zero_shot_test, All

Highest ROUGE_L on zero_shot_test, All:
Seq2Seq LSTM
with 11.6796.

أفضل نموذج في مقياس ROUGE_L
على مجموعة zero_shot_test ولغة All
هو Seq2Seq LSTM
بنتيجة 11.6796.


### Highest speaker_normalized on zero_shot_test, All

Highest speaker_normalized on zero_shot_test, All:
Seq2Seq LSTM
with 62.9011.

أفضل نموذج في مقياس speaker_normalized
على مجموعة zero_shot_test ولغة All
هو Seq2Seq LSTM
بنتيجة 62.9011.


## zero_shot_test — English results


### Seq2Seq LSTM

Samples: 1,496

BLEU: 3.1364

chrF++: 17.3014

ROUGE-L: 18.1047

Normalized speaker accuracy:
64.3048%

Language accuracy:
100.0000%

Distinct-1: 8.8072

Distinct-2: 29.7610

Repetition rate:
0.0000%

### Scratch Transformer

Samples: 1,496

BLEU: 3.6325

chrF++: 17.6217

ROUGE-L: 17.1052

Normalized speaker accuracy:
63.5027%

Language accuracy:
100.0000%

Distinct-1: 4.5262

Distinct-2: 21.0893

Repetition rate:
0.5348%

### mT5 + LoRA

Samples: 1,496

BLEU: 2.0216

chrF++: 17.6774

ROUGE-L: 15.6445

Normalized speaker accuracy:
57.0856%

Language accuracy:
100.0000%

Distinct-1: 4.7663

Distinct-2: 17.6477

Repetition rate:
0.6016%


### Highest BLEU on zero_shot_test, English

Highest BLEU on zero_shot_test, English:
Scratch Transformer
with 3.6325.

أفضل نموذج في مقياس BLEU
على مجموعة zero_shot_test ولغة English
هو Scratch Transformer
بنتيجة 3.6325.


### Highest chrF++ on zero_shot_test, English

Highest chrF++ on zero_shot_test, English:
mT5 + LoRA
with 17.6774.

أفضل نموذج في مقياس chrF++
على مجموعة zero_shot_test ولغة English
هو mT5 + LoRA
بنتيجة 17.6774.


### Highest ROUGE_L on zero_shot_test, English

Highest ROUGE_L on zero_shot_test, English:
Seq2Seq LSTM
with 18.1047.

أفضل نموذج في مقياس ROUGE_L
على مجموعة zero_shot_test ولغة English
هو Seq2Seq LSTM
بنتيجة 18.1047.


### Highest speaker_normalized on zero_shot_test, English

Highest speaker_normalized on zero_shot_test, English:
Seq2Seq LSTM
with 64.3048.

أفضل نموذج في مقياس speaker_normalized
على مجموعة zero_shot_test ولغة English
هو Seq2Seq LSTM
بنتيجة 64.3048.


## zero_shot_test — Arabic results


### Seq2Seq LSTM

Samples: 1,496

BLEU: 0.2129

chrF++: 7.8771

ROUGE-L: 5.2545

Normalized speaker accuracy:
61.4973%

Language accuracy:
97.1925%

Distinct-1: 19.4166

Distinct-2: 44.7529

Repetition rate:
0.0000%

### Scratch Transformer

Samples: 1,496

BLEU: 0.2485

chrF++: 8.9141

ROUGE-L: 4.0570

Normalized speaker accuracy:
49.0642%

Language accuracy:
98.5963%

Distinct-1: 11.7734

Distinct-2: 40.3848

Repetition rate:
0.0000%

### mT5 + LoRA

Samples: 1,496

BLEU: 0.1816

chrF++: 10.4578

ROUGE-L: 4.0857

Normalized speaker accuracy:
55.0134%

Language accuracy:
99.5321%

Distinct-1: 8.2508

Distinct-2: 28.5714

Repetition rate:
0.0000%


### Highest BLEU on zero_shot_test, Arabic

Highest BLEU on zero_shot_test, Arabic:
Scratch Transformer
with 0.2485.

أفضل نموذج في مقياس BLEU
على مجموعة zero_shot_test ولغة Arabic
هو Scratch Transformer
بنتيجة 0.2485.


### Highest chrF++ on zero_shot_test, Arabic

Highest chrF++ on zero_shot_test, Arabic:
mT5 + LoRA
with 10.4578.

أفضل نموذج في مقياس chrF++
على مجموعة zero_shot_test ولغة Arabic
هو mT5 + LoRA
بنتيجة 10.4578.


### Highest ROUGE_L on zero_shot_test, Arabic

Highest ROUGE_L on zero_shot_test, Arabic:
Seq2Seq LSTM
with 5.2545.

أفضل نموذج في مقياس ROUGE_L
على مجموعة zero_shot_test ولغة Arabic
هو Seq2Seq LSTM
بنتيجة 5.2545.


### Highest speaker_normalized on zero_shot_test, Arabic

Highest speaker_normalized on zero_shot_test, Arabic:
Seq2Seq LSTM
with 61.4973.

أفضل نموذج في مقياس speaker_normalized
على مجموعة zero_shot_test ولغة Arabic
هو Seq2Seq LSTM
بنتيجة 61.4973.


## V1 versus V2

Historical mT5 comparisons must be interpreted
carefully because preprocessing and original
checkpoint provenance are not fully equivalent.


### Seq2Seq LSTM — test

BLEU changed from 1.7382
to 1.9856.

chrF++ changed from 9.4915
to 14.0722.

ROUGE-L changed from 10.7026
to 12.4966.

Repetition changed from
18.6104%
to 0.0789%.


### Scratch Transformer — test

BLEU changed from 1.9113
to 2.2410.

chrF++ changed from 14.2655
to 14.1465.

ROUGE-L changed from 10.1270
to 11.6014.

Repetition changed from
0.3944%
to 0.3398%.


### mT5 + LoRA — test

BLEU changed from 1.2094
to 1.2574.

chrF++ changed from 13.6957
to 14.5745.

ROUGE-L changed from 8.4217
to 9.7101.

Repetition changed from
0.2670%
to 0.3095%.


### Seq2Seq LSTM — zero_shot_test

BLEU changed from 1.8546
to 2.0510.

chrF++ changed from 9.0014
to 13.5893.

ROUGE-L changed from 9.9438
to 11.6796.

Repetition changed from
16.4439%
to 0.0000%.


### Scratch Transformer — zero_shot_test

BLEU changed from 1.9890
to 2.3919.

chrF++ changed from 14.2032
to 14.1603.

ROUGE-L changed from 9.4224
to 10.5811.

Repetition changed from
0.3342%
to 0.2674%.


### mT5 + LoRA — zero_shot_test

BLEU changed from 1.2560
to 1.3665.

chrF++ changed from 13.8727
to 14.8023.

ROUGE-L changed from 8.3338
to 9.8651.

Repetition changed from
0.1671%
to 0.3008%.


## Baseline comparison

Baseline results provide a reference for evaluating
whether neural models improve upon simple strategies.


### copy_last_turn — test

BLEU: 0.7349

chrF++: 15.2895

ROUGE-L: 8.7137


### random_reply — test

BLEU: 0.2273

chrF++: 12.3875

ROUGE-L: 4.8451


### frequent_reply — test

BLEU: 0.1182

chrF++: 5.6562

ROUGE-L: 5.5829


### copy_last_turn — zero_shot_test

BLEU: 0.7259

chrF++: 15.7270

ROUGE-L: 8.8543


### random_reply — zero_shot_test

BLEU: 0.2152

chrF++: 12.5869

ROUGE-L: 4.9378


### frequent_reply — zero_shot_test

BLEU: 0.0760

chrF++: 5.5957

ROUGE-L: 5.4499


## Qualitative evaluation

These results are exploratory AI-assisted ratings.


### Scratch Transformer

Overall score: 2.9889

Contextual quality:
2.8000

Relevance: 3.0167

Fluency: 3.3667

Coherence: 2.5833


### mT5 + LoRA

Overall score: 2.8944

Contextual quality:
2.6667

Relevance: 2.9333

Fluency: 3.3500

Coherence: 2.4000


### Seq2Seq LSTM

Overall score: 2.5833

Contextual quality:
2.4000

Relevance: 2.5833

Fluency: 2.9500

Coherence: 2.2167


### frequent_reply

Overall score: 2.8889

Contextual quality:
1.8333

Relevance: 1.5167

Fluency: 5.0000

Coherence: 2.1500


### random_reply

Overall score: 2.4333

Contextual quality:
1.1583

Relevance: 1.1667

Fluency: 4.9833

Coherence: 1.1500


### copy_last_turn

Overall score: 2.3333

Contextual quality:
1.0000

Relevance: 1.0000

Fluency: 5.0000

Coherence: 1.0000


## Sources

outputs/unified_evaluation/unified_metrics_v2.csv
outputs/unified_evaluation/v1_vs_v2_unified_comparison.csv
outputs/unified_evaluation/baseline_metrics.csv
outputs/unified_evaluation/qualitative_evaluation/contextual_quality_summary.csv
