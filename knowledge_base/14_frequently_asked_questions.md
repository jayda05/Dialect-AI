# Frequently Asked Questions | أسئلة المناقشة

## Is this project machine translation?

No. It generates the next dialogue response
from conversation context.

المشروع ليس ترجمة، وإنما توليد رد المحادثة التالي.

## Why compare three models?

The architectures represent recurrent modeling,
custom attention-based modeling and pretrained
multilingual transfer learning.

تمت مقارنة النماذج لدراسة الجودة والسرعة
والتعميم والكفاءة الحسابية.

## How many parameters does the scratch Transformer have?

The scratch Transformer has
22,709,760 parameters.

عدد معاملات الترانسفورمر من الصفر هو
22,709,760.

## Why use LoRA?

LoRA reduces the number of trainable parameters
while preserving the pretrained base weights.

استخدمنا LoRA لتقليل عدد المعاملات المدربة
وتكلفة التدريب.

## Which model is best?

There is no universally best model.

The answer depends on the evaluation metric,
language, dataset split and computational goal.

لا يوجد نموذج أفضل في كل المقاييس،
ويعتمد الاختيار على الهدف من الاستخدام.

## Why use greedy decoding?

The final greedy configurations were selected
through development-set experiments.

Greedy decoding is deterministic and avoids
sampling randomness.

تم اختيار إعدادات Greedy بعد إجراء تجارب
على بيانات التحقق لتحقيق توازن بين الجودة
والتكرار وسرعة التوليد.

## Is 100 percent consistency the same as accuracy?

No. Consistency means that the inference engine
reproduced saved outputs on the tested examples.

التطابق لا يعني صحة جميع الإجابات.

## Can the application run offline?

The trained dialogue models and local evaluation
dashboards do not require an external API.

The necessary dependencies and model files must
already be installed locally.

## Sources

Project model configurations
Unified evaluation results
Inference verification results
