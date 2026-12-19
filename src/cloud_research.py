"""Cloud research assistant: structured answers and original TF-IDF retrieval."""
import time
from types import SimpleNamespace
from .structured_answers import StructuredAnswerRouter
from .rag_engine import RAGEngine

class HybridResearchAssistant:
    def __init__(self, root=None, device="cpu"):
        self.router = StructuredAnswerRouter(root=root)
        self.generative = SimpleNamespace(retriever=RAGEngine(root=root))

    def answer(self, question, mode="auto", top_k=5):
        start = time.perf_counter()
        if mode not in ("auto", "extractive"):
            raise ValueError("Cloud supports auto and extractive answers only")
        result = self.router.route(question) if mode == "auto" else None
        if result is None:
            result = self.generative.retriever.answer(question, top_k=top_k)
        result["total_seconds"] = time.perf_counter() - start
        return result

    def unload_model(self):
        pass
