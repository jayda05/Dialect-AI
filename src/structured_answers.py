
import json
import re
from pathlib import Path

import pandas as pd

from src.rag_engine import RAGEngine


class StructuredAnswerRouter:

    def __init__(self, root=None):

        self.root = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.output = self.root / "outputs"

        self.eval_dir = (
            self.output / "unified_evaluation"
        )

        self.perf_dir = (
            self.eval_dir / "computational_cost"
        )

        self.metadata = self.read_json(
            self.root / "assets" / "app_metadata.json"
        )

        self.facts = self.read_json(
            self.root / "knowledge_base"
            / "verified_facts.json"
        )

        self.lstm_config = self.read_json(
            self.output / "seq2seq"
            / "final" / "config.json"
        )

        self.parameters = pd.read_csv(
            self.perf_dir / "parameter_comparison.csv"
        )

        self.metrics = pd.read_csv(
            self.eval_dir / "unified_metrics_v2.csv"
        )


    @staticmethod
    def read_json(path):

        return json.loads(
            path.read_text(encoding="utf-8")
        )


    def route(self, question):

        q = RAGEngine.normalize(question)

        arabic = bool(
            re.search(r"[\u0600-\u06FF]", question)
        )

        language = (
            "Arabic" if arabic else "English"
        )


        def result(answer, source, topic):

            return {
                "question": question,
                "language": language,
                "answer": answer + " [1]",
                "answered": True,
                "mode": "structured",
                "topic": topic,
                "sources": [{
                    "citation": 1,
                    "filename": source,
                    "section": topic,
                    "score": None,
                    "excerpt": answer
                }]
            }


        # ==========================================
        # 1. TRUE BATCH INFERENCE
        # ==========================================

        batch_query = (
            "batch" in q
            or "batching" in q
            or "باتش" in q
            or "دفعات" in q
        )

        if batch_query:

            general_batch_query = (
                any(term in q for term in [
                    "all three", "all models",
                    "true batch", "implementations",
                    "الموديلات", "النماذج",
                    "كل", "التلاته"
                ])
                and not any(term in q for term in [
                    "latency", "throughput",
                    "batch size", "speedup",
                    "سرعه", "حجم", "ذاكره"
                ])
            )

            if general_batch_query:

                fact = self.facts["batch_inference"]

                answer = fact[
                    "arabic" if arabic else "english"
                ]

                return result(
                    answer,
                    fact["source"],
                    "Batch inference"
                )


        # ==========================================
        # 2. CUSTOM TRANSFORMER IMPLEMENTATION
        # ==========================================

        transformer_query = (
            "transformer" in q
            or "ترانسفورمر" in q
        )

        implementation_query = any(
            term in q for term in [
                "ready-made",
                "built-in",
                "from scratch",
                "nn.transformer",
                "جاهز",
                "الصفر"
            ]
        )

        implementation_context = any(
            term in q for term in [
                "pytorch",
                "implemented",
                "implementation",
                "ready-made",
                "built-in",
                "nn.transformer",
                "جاهز",
                "بناء",
                "استخدمنا"
            ]
        )

        if (
            transformer_query
            and implementation_query
            and implementation_context
            and not any(term in q for term in [
                "parameters", "معاملات",
                "layers", "طبقات", "heads"
            ])
        ):

            fact = self.facts[
                "custom_transformer"
            ]

            return result(
                fact[
                    "arabic"
                    if arabic else "english"
                ],
                fact["source"],
                "Custom Transformer implementation"
            )


        # ==========================================
        # 3. DATASET SIZE
        # ==========================================

        dataset_query = any(
            term in q for term in [
                "dataset",
                "data set",
                "samples",
                "examples",
                "عينات",
                "البيانات",
                "داتا"
            ]
        )

        size_query = any(
            term in q for term in [
                "size", "total", "many",
                "number", "large",
                "عدد", "كام", "حجم"
            ]
        )

        excluded_dataset_topics = [
            "benchmark", "predictions",
            "parameters", "tokenizer",
            "vocabulary", "accuracy",
            "memory", "error", "batch",
            "qualitative", "معاملات",
            "اخطاء", "توقعات"
        ]

        if (
            dataset_query
            and size_query
            and not any(
                term in q
                for term in excluded_dataset_topics
            )
        ):

            dataset = self.metadata["dataset"]

            if any(term in q for term in [
                "zero-shot", "zero shot",
                "zero_shot", "زيرو شوت"
            ]):

                key = "zero_shot"

            elif any(term in q for term in [
                "development", "validation",
                "التحقق"
            ]):

                key = "dev"

            elif any(term in q for term in [
                "training", "train", "التدريب"
            ]):

                key = "train"

            elif any(term in q for term in [
                "test", "testing", "الاختبار"
            ]):

                key = "test"

            else:

                key = "total"

            names = {
                "train": ("Training", "التدريب"),
                "dev": ("Development", "التحقق"),
                "test": ("Test", "الاختبار"),
                "zero_shot": ("Zero-shot", "Zero-shot"),
                "total": ("Total dataset", "إجمالي البيانات")
            }

            en_name, ar_name = names[key]

            count = dataset[key]

            answer = (
                f"عدد عينات {ar_name} هو {count:,}."
                if arabic else
                f"{en_name}: {count:,} samples."
            )

            return result(
                answer,
                "assets/app_metadata.json",
                "Dataset size"
            )


        # ==========================================
        # 4. LSTM CHECKPOINT EPOCH
        # ==========================================

        if (
            "lstm" in q
            and (
                "epoch" in q
                or "ايبوك" in q
            )
            and any(term in q for term in [
                "selected", "best", "final",
                "checkpoint", "افضل", "اختيار"
            ])
        ):

            epoch = self.lstm_config["epoch"]

            answer = (
                f"تم اختيار أفضل LSTM checkpoint عند Epoch {epoch}."
                if arabic else
                f"The final LSTM checkpoint was selected at epoch {epoch}."
            )

            return result(
                answer,
                "outputs/seq2seq/final/config.json",
                "LSTM checkpoint"
            )


        # ==========================================
        # 5. BLEU CALCULATION
        # ==========================================

        definition_query = any(
            term in question.casefold()
            for term in [
                "how", "calculate", "calculated",
                "measure", "meaning",
                "حسبنا", "حساب", "بيقيس",
                "معنى", "يعني", "ازاي"
            ]
        )

        if (
            "bleu" in q
            and definition_query
            and not any(term in q for term in [
                "highest", "lowest", "best",
                "score", "improved", "افضل",
                "اعلي", "نتيجه", "تحسن"
            ])
        ):

            answer = (
                "يقيس BLEU تشابه تسلسلات الكلمات بين "
                "الرد الناتج والرد المرجعي باستخدام "
                "modified n-gram precision مع عقوبة "
                "على الردود القصيرة. استخدمنا SacreBLEU "
                "على مستوى مجموعة الردود بالكامل "
                "باستخدام tokenizer 13a. ولا يقيس "
                "BLEU صحة المعنى بشكل مباشر."
                if arabic else
                "BLEU measures modified n-gram "
                "precision between generated and "
                "reference responses, with a "
                "brevity penalty. The project uses "
                "corpus-level SacreBLEU with the "
                "13a tokenizer."
            )

            return result(
                answer,
                "knowledge_base/07_evaluation_metrics.md",
                "BLEU calculation"
            )


        # No recognized structured query
        return None
