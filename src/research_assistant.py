
import time
from pathlib import Path

from src.structured_answers import (
    StructuredAnswerRouter
)

from src.generative_rag import (
    GenerativeRAGEngine
)


class HybridResearchAssistant:

    def __init__(
        self,
        root=None,
        tokenizer=None,
        model=None,
        device="auto"
    ):

        self.root = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.router = StructuredAnswerRouter(
            root=self.root
        )

        self.generative = GenerativeRAGEngine(
            root=self.root,
            tokenizer=tokenizer,
            model=model,
            device=device
        )


    def answer(
        self,
        question,
        mode="auto",
        top_k=5
    ):

        if mode not in {
            "auto",
            "extractive",
            "generative"
        }:
            raise ValueError("Invalid answer mode")

        start = time.perf_counter()

        question = str(question).strip()

        # Deterministic answers in automatic mode
        if mode == "auto":

            structured = self.router.route(
                question
            )

            if structured is not None:

                structured["total_seconds"] = (
                    time.perf_counter() - start
                )

                return structured


        # Fast retrieval-only mode
        if mode == "extractive":

            result = (
                self.generative.retriever.answer(
                    question,
                    top_k=top_k
                )
            )

            result["total_seconds"] = (
                time.perf_counter() - start
            )

            return result


        # Full generative mode
        result = self.generative.answer(
            question,
            top_k=top_k
        )

        result["total_seconds"] = (
            time.perf_counter() - start
        )

        return result


    def unload_model(self):

        import gc
        import torch

        self.generative.model = None

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


    def model_loaded(self):

        return self.generative.model is not None
