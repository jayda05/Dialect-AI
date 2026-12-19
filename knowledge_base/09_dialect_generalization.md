# Dialect Generalization | التعميم على اللهجات

## Training countries

Egypt, Jordan, Lebanon, Morocco, Mauritania,
Oman, Palestine, Saudi Arabia, Syria, Tunisia
and Yemen.

## Zero-shot countries

Libya and Sudan were held out from task-specific
training data.

Zero-shot does not imply that these languages or
countries were absent from mT5 pretraining.

## التعميم

تم استخدام ليبيا والسودان لاختبار قدرة
النماذج على التعميم خارج الدول المستخدمة
في التدريب الخاص بالمهمة.

## Arabic country-level results


### EG — Seq2Seq LSTM

Split: test

Samples: 752

BLEU: 0.2212

chrF++: 5.1353

ROUGE-L: 4.8859

Normalized speaker accuracy:
62.5000%


### JO — Seq2Seq LSTM

Split: test

Samples: 760

BLEU: 0.1078

chrF++: 4.7320

ROUGE-L: 5.1848

Normalized speaker accuracy:
68.8158%


### LB — Seq2Seq LSTM

Split: test

Samples: 737

BLEU: 0.2915

chrF++: 4.2484

ROUGE-L: 4.3999

Normalized speaker accuracy:
67.8426%


### MA — Seq2Seq LSTM

Split: test

Samples: 762

BLEU: 0.3854

chrF++: 4.9616

ROUGE-L: 3.7341

Normalized speaker accuracy:
63.9108%


### MR — Seq2Seq LSTM

Split: test

Samples: 755

BLEU: 0.5940

chrF++: 6.2429

ROUGE-L: 3.4862

Normalized speaker accuracy:
63.5762%


### OM — Seq2Seq LSTM

Split: test

Samples: 731

BLEU: 0.2082

chrF++: 5.0272

ROUGE-L: 4.7481

Normalized speaker accuracy:
64.9795%


### PS — Seq2Seq LSTM

Split: test

Samples: 739

BLEU: 0.2525

chrF++: 4.6068

ROUGE-L: 4.5565

Normalized speaker accuracy:
69.1475%


### SA — Seq2Seq LSTM

Split: test

Samples: 762

BLEU: 0.3027

chrF++: 4.6798

ROUGE-L: 4.3223

Normalized speaker accuracy:
65.3543%


### SY — Seq2Seq LSTM

Split: test

Samples: 761

BLEU: 0.2619

chrF++: 4.8595

ROUGE-L: 5.8460

Normalized speaker accuracy:
68.4625%


### TN — Seq2Seq LSTM

Split: test

Samples: 730

BLEU: 0.5073

chrF++: 5.2001

ROUGE-L: 4.5147

Normalized speaker accuracy:
64.5205%


### YE — Seq2Seq LSTM

Split: test

Samples: 751

BLEU: 0.3201

chrF++: 5.1336

ROUGE-L: 4.3212

Normalized speaker accuracy:
66.5779%


### EG — Scratch Transformer

Split: test

Samples: 752

BLEU: 0.2241

chrF++: 9.9189

ROUGE-L: 4.8853

Normalized speaker accuracy:
58.5106%


### JO — Scratch Transformer

Split: test

Samples: 760

BLEU: 0.3321

chrF++: 9.8309

ROUGE-L: 5.3588

Normalized speaker accuracy:
65.2632%


### LB — Scratch Transformer

Split: test

Samples: 737

BLEU: 0.3314

chrF++: 9.9202

ROUGE-L: 4.9917

Normalized speaker accuracy:
68.1140%


### MA — Scratch Transformer

Split: test

Samples: 762

BLEU: 0.4394

chrF++: 10.5738

ROUGE-L: 4.8812

Normalized speaker accuracy:
56.6929%


### MR — Scratch Transformer

Split: test

Samples: 755

BLEU: 0.3757

chrF++: 9.6961

ROUGE-L: 3.8557

Normalized speaker accuracy:
58.0132%


### OM — Scratch Transformer

Split: test

Samples: 731

BLEU: 0.4164

chrF++: 10.0291

ROUGE-L: 5.0590

Normalized speaker accuracy:
61.4227%


### PS — Scratch Transformer

Split: test

Samples: 739

BLEU: 0.4720

chrF++: 10.2342

ROUGE-L: 5.3378

Normalized speaker accuracy:
66.3058%


### SA — Scratch Transformer

Split: test

Samples: 762

BLEU: 0.2823

chrF++: 10.3151

ROUGE-L: 5.1873

Normalized speaker accuracy:
61.4173%


### SY — Scratch Transformer

Split: test

Samples: 761

BLEU: 0.5424

chrF++: 9.8400

ROUGE-L: 6.0459

Normalized speaker accuracy:
66.6229%


### TN — Scratch Transformer

Split: test

Samples: 730

BLEU: 0.6818

chrF++: 10.6759

ROUGE-L: 4.9128

Normalized speaker accuracy:
61.9178%


### YE — Scratch Transformer

Split: test

Samples: 751

BLEU: 0.3381

chrF++: 9.8446

ROUGE-L: 4.3737

Normalized speaker accuracy:
60.0533%


### EG — mT5 + LoRA

Split: test

Samples: 752

BLEU: 0.2962

chrF++: 10.0673

ROUGE-L: 3.6892

Normalized speaker accuracy:
55.4521%


### JO — mT5 + LoRA

Split: test

Samples: 760

BLEU: 0.1808

chrF++: 10.7316

ROUGE-L: 3.9747

Normalized speaker accuracy:
59.3421%


### LB — mT5 + LoRA

Split: test

Samples: 737

BLEU: 0.1819

chrF++: 9.8920

ROUGE-L: 3.2547

Normalized speaker accuracy:
57.2592%


### MA — mT5 + LoRA

Split: test

Samples: 762

BLEU: 0.2412

chrF++: 10.4880

ROUGE-L: 3.7366

Normalized speaker accuracy:
57.3491%


### MR — mT5 + LoRA

Split: test

Samples: 755

BLEU: 0.2650

chrF++: 10.3819

ROUGE-L: 3.6637

Normalized speaker accuracy:
58.6755%


### OM — mT5 + LoRA

Split: test

Samples: 731

BLEU: 0.2179

chrF++: 10.9792

ROUGE-L: 4.0252

Normalized speaker accuracy:
53.6252%


### PS — mT5 + LoRA

Split: test

Samples: 739

BLEU: 0.3409

chrF++: 10.6248

ROUGE-L: 4.2392

Normalized speaker accuracy:
56.5629%


### SA — mT5 + LoRA

Split: test

Samples: 762

BLEU: 0.2517

chrF++: 11.0161

ROUGE-L: 4.1896

Normalized speaker accuracy:
59.1864%


### SY — mT5 + LoRA

Split: test

Samples: 761

BLEU: 0.1673

chrF++: 10.1761

ROUGE-L: 3.8017

Normalized speaker accuracy:
58.8699%


### TN — mT5 + LoRA

Split: test

Samples: 730

BLEU: 0.1246

chrF++: 9.3058

ROUGE-L: 2.0507

Normalized speaker accuracy:
56.0274%


### YE — mT5 + LoRA

Split: test

Samples: 751

BLEU: 0.2519

chrF++: 10.1192

ROUGE-L: 3.1302

Normalized speaker accuracy:
59.2543%


### LY — Seq2Seq LSTM

Split: zero_shot_test

Samples: 735

BLEU: 0.2500

chrF++: 3.3413

ROUGE-L: 2.7643

Normalized speaker accuracy:
62.5850%


### SD — Seq2Seq LSTM

Split: zero_shot_test

Samples: 761

BLEU: 0.0968

chrF++: 3.3935

ROUGE-L: 3.4821

Normalized speaker accuracy:
59.6583%


### LY — Scratch Transformer

Split: zero_shot_test

Samples: 735

BLEU: 0.1461

chrF++: 9.4920

ROUGE-L: 2.8282

Normalized speaker accuracy:
42.1769%


### SD — Scratch Transformer

Split: zero_shot_test

Samples: 761

BLEU: 0.3544

chrF++: 9.7687

ROUGE-L: 4.0379

Normalized speaker accuracy:
50.8541%


### LY — mT5 + LoRA

Split: zero_shot_test

Samples: 735

BLEU: 0.2339

chrF++: 10.7591

ROUGE-L: 3.4741

Normalized speaker accuracy:
55.2381%


### SD — mT5 + LoRA

Split: zero_shot_test

Samples: 761

BLEU: 0.1800

chrF++: 10.4999

ROUGE-L: 3.8392

Normalized speaker accuracy:
56.1104%


### EG — Seq2Seq LSTM

Split: test

Samples: 752

BLEU: 0.4190

chrF++: 10.3559

ROUGE-L: 7.2395

Normalized speaker accuracy:
64.2287%


### JO — Seq2Seq LSTM

Split: test

Samples: 760

BLEU: 0.2276

chrF++: 8.9301

ROUGE-L: 6.8072

Normalized speaker accuracy:
69.3421%


### LB — Seq2Seq LSTM

Split: test

Samples: 737

BLEU: 0.5643

chrF++: 8.7403

ROUGE-L: 7.0137

Normalized speaker accuracy:
69.8779%


### MA — Seq2Seq LSTM

Split: test

Samples: 762

BLEU: 0.4549

chrF++: 10.3719

ROUGE-L: 6.6350

Normalized speaker accuracy:
64.8294%


### MR — Seq2Seq LSTM

Split: test

Samples: 755

BLEU: 0.3991

chrF++: 10.2458

ROUGE-L: 5.4913

Normalized speaker accuracy:
66.0927%


### OM — Seq2Seq LSTM

Split: test

Samples: 731

BLEU: 0.3129

chrF++: 9.7105

ROUGE-L: 6.8286

Normalized speaker accuracy:
64.8427%


### PS — Seq2Seq LSTM

Split: test

Samples: 739

BLEU: 0.4689

chrF++: 9.8986

ROUGE-L: 6.9816

Normalized speaker accuracy:
70.3654%


### SA — Seq2Seq LSTM

Split: test

Samples: 762

BLEU: 0.4298

chrF++: 9.8998

ROUGE-L: 6.4986

Normalized speaker accuracy:
66.5354%


### SY — Seq2Seq LSTM

Split: test

Samples: 761

BLEU: 0.6266

chrF++: 10.1252

ROUGE-L: 7.4483

Normalized speaker accuracy:
69.2510%


### TN — Seq2Seq LSTM

Split: test

Samples: 730

BLEU: 0.4262

chrF++: 10.1344

ROUGE-L: 7.4678

Normalized speaker accuracy:
65.7534%


### YE — Seq2Seq LSTM

Split: test

Samples: 751

BLEU: 0.3523

chrF++: 9.3099

ROUGE-L: 6.0997

Normalized speaker accuracy:
67.3768%


### EG — Scratch Transformer

Split: test

Samples: 752

BLEU: 0.2965

chrF++: 8.7380

ROUGE-L: 6.3273

Normalized speaker accuracy:
60.7713%


### JO — Scratch Transformer

Split: test

Samples: 760

BLEU: 0.4408

chrF++: 9.2278

ROUGE-L: 6.8153

Normalized speaker accuracy:
67.6316%


### LB — Scratch Transformer

Split: test

Samples: 737

BLEU: 0.4375

chrF++: 8.7768

ROUGE-L: 6.8430

Normalized speaker accuracy:
69.1995%


### MA — Scratch Transformer

Split: test

Samples: 762

BLEU: 0.4497

chrF++: 9.1351

ROUGE-L: 5.6114

Normalized speaker accuracy:
59.3176%


### MR — Scratch Transformer

Split: test

Samples: 755

BLEU: 0.3245

chrF++: 8.7535

ROUGE-L: 3.9771

Normalized speaker accuracy:
60.7947%


### OM — Scratch Transformer

Split: test

Samples: 731

BLEU: 0.3592

chrF++: 9.2314

ROUGE-L: 6.3342

Normalized speaker accuracy:
63.3379%


### PS — Scratch Transformer

Split: test

Samples: 739

BLEU: 0.5973

chrF++: 9.4849

ROUGE-L: 6.7120

Normalized speaker accuracy:
67.7943%


### SA — Scratch Transformer

Split: test

Samples: 762

BLEU: 0.5331

chrF++: 9.8701

ROUGE-L: 6.3300

Normalized speaker accuracy:
63.7795%


### SY — Scratch Transformer

Split: test

Samples: 761

BLEU: 0.7646

chrF++: 9.6911

ROUGE-L: 7.6589

Normalized speaker accuracy:
68.8568%


### TN — Scratch Transformer

Split: test

Samples: 730

BLEU: 0.6250

chrF++: 9.8050

ROUGE-L: 6.0930

Normalized speaker accuracy:
64.1096%


### YE — Scratch Transformer

Split: test

Samples: 751

BLEU: 0.4503

chrF++: 8.9590

ROUGE-L: 5.2845

Normalized speaker accuracy:
62.0506%


### EG — mT5 + LoRA

Split: test

Samples: 752

BLEU: 0.1905

chrF++: 10.3588

ROUGE-L: 4.3105

Normalized speaker accuracy:
54.7872%


### JO — mT5 + LoRA

Split: test

Samples: 760

BLEU: 0.2103

chrF++: 10.6579

ROUGE-L: 4.8536

Normalized speaker accuracy:
59.0789%


### LB — mT5 + LoRA

Split: test

Samples: 737

BLEU: 0.2243

chrF++: 10.3208

ROUGE-L: 4.3138

Normalized speaker accuracy:
57.2592%


### MA — mT5 + LoRA

Split: test

Samples: 762

BLEU: 0.2773

chrF++: 9.9319

ROUGE-L: 4.1974

Normalized speaker accuracy:
55.2493%


### MR — mT5 + LoRA

Split: test

Samples: 755

BLEU: 0.2646

chrF++: 10.7013

ROUGE-L: 3.0652

Normalized speaker accuracy:
57.2185%


### OM — mT5 + LoRA

Split: test

Samples: 731

BLEU: 0.2063

chrF++: 10.4449

ROUGE-L: 3.8300

Normalized speaker accuracy:
53.3516%


### PS — mT5 + LoRA

Split: test

Samples: 739

BLEU: 0.3166

chrF++: 10.6227

ROUGE-L: 4.9055

Normalized speaker accuracy:
54.5332%


### SA — mT5 + LoRA

Split: test

Samples: 762

BLEU: 0.3105

chrF++: 10.9251

ROUGE-L: 4.7286

Normalized speaker accuracy:
57.2178%


### SY — mT5 + LoRA

Split: test

Samples: 761

BLEU: 0.2375

chrF++: 10.3933

ROUGE-L: 5.0389

Normalized speaker accuracy:
58.4757%


### TN — mT5 + LoRA

Split: test

Samples: 730

BLEU: 0.0826

chrF++: 10.2979

ROUGE-L: 2.3497

Normalized speaker accuracy:
55.4795%


### YE — mT5 + LoRA

Split: test

Samples: 751

BLEU: 0.2401

chrF++: 10.2941

ROUGE-L: 4.3961

Normalized speaker accuracy:
58.8549%


### LY — Seq2Seq LSTM

Split: zero_shot_test

Samples: 735

BLEU: 0.2518

chrF++: 8.0009

ROUGE-L: 4.9098

Normalized speaker accuracy:
63.2653%


### SD — Seq2Seq LSTM

Split: zero_shot_test

Samples: 761

BLEU: 0.2072

chrF++: 7.7628

ROUGE-L: 5.5875

Normalized speaker accuracy:
59.7898%


### LY — Scratch Transformer

Split: zero_shot_test

Samples: 735

BLEU: 0.0723

chrF++: 8.7404

ROUGE-L: 3.3977

Normalized speaker accuracy:
44.8980%


### SD — Scratch Transformer

Split: zero_shot_test

Samples: 761

BLEU: 0.3702

chrF++: 9.0642

ROUGE-L: 4.6937

Normalized speaker accuracy:
53.0880%


### LY — mT5 + LoRA

Split: zero_shot_test

Samples: 735

BLEU: 0.2417

chrF++: 10.7722

ROUGE-L: 3.9115

Normalized speaker accuracy:
55.1020%


### SD — mT5 + LoRA

Split: zero_shot_test

Samples: 761

BLEU: 0.1892

chrF++: 10.1687

ROUGE-L: 4.2540

Normalized speaker accuracy:
54.9277%


## Source

outputs/unified_evaluation/country_level_metrics.csv
