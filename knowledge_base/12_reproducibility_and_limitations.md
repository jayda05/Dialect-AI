# Reproducibility and Limitations | قابلية إعادة النتائج

## Saved prediction consistency

Matching saved predictions:
300
out of 300.

The three inference engines reproduced the
saved responses on all checked examples.

## CPU-GPU consistency

Matching predictions:
299
out of 300.

Overall consistency:
99.6667%.

One LSTM response differed across devices.

## Important distinction

Prediction consistency measures reproducibility,
not the correctness of the generated response.

## Limitations

The qualitative evaluation is exploratory and
AI-assisted.

Reference-overlap metrics cannot fully measure
dialogue quality.

Historical mT5 checkpoint provenance is uncertain.

The benchmark uses one run per configuration
on specific hardware.

## القيود وقابلية إعادة النتائج

تم التحقق من تطابق الردود المحفوظة مع
الردود الناتجة من التطبيق على العينات المختبرة.

لا تعني نسبة التطابق أن دقة الإجابات 100%.

قد تتغير سرعة التشغيل على أجهزة مختلفة.

## Source

outputs/unified_evaluation/computational_cost/benchmark_manifest.json
