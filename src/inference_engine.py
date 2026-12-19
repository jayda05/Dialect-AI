
import gc
import time
import threading
from pathlib import Path

import torch

from .lstm_inference import LSTMInference
from .transformer_inference import TransformerInference
from .mt5_inference import MT5Inference


class UnifiedInferenceEngine:

    MODELS = {
        "lstm": {
            "name": "Seq2Seq LSTM",
            "engine": LSTMInference,
            "parameters": 27155328
        },

        "transformer": {
            "name": "Scratch Transformer",
            "engine": TransformerInference,
            "parameters": 22709760
        },

        "mt5": {
            "name": "Pretrained mT5 + LoRA",
            "engine": MT5Inference,
            "parameters": 301555072
        }
    }

    COUNTRIES = {
        "EG": "Egypt",
        "JO": "Jordan",
        "LB": "Lebanon",
        "MA": "Morocco",
        "MR": "Mauritania",
        "OM": "Oman",
        "PS": "Palestine",
        "SA": "Saudi Arabia",
        "SY": "Syria",
        "TN": "Tunisia",
        "YE": "Yemen",
        "LY": "Libya",
        "SD": "Sudan"
    }

    ZERO_SHOT_COUNTRIES = {"LY", "SD"}


    def __init__(self, root=None, device="auto"):

        self.root = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        if device == "auto":

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError("CUDA is not available")

        self.active_model = None
        self.engine = None
        self.loading_seconds = 0.0

        # Protect model switching and generation
        self.lock = threading.RLock()


    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


    def unload_model(self):

        with self.lock:

            self.synchronize()

            self.engine = None
            self.active_model = None
            self.loading_seconds = 0.0

            gc.collect()

            if self.device.type == "cuda":

                torch.cuda.empty_cache()


    def load_model(self, model_name):

        with self.lock:

            if model_name not in self.MODELS:

                raise ValueError(
                    f"Unknown model: {model_name}"
                )

            # Reuse the currently loaded model
            if (
                self.active_model == model_name
                and self.engine is not None
            ):
                return False

            # Release the previous model
            self.unload_model()

            self.synchronize()

            start = time.perf_counter()

            engine_class = self.MODELS[
                model_name
            ]["engine"]

            self.engine = engine_class(
                root=self.root,
                device=str(self.device)
            )

            self.synchronize()

            self.loading_seconds = (
                time.perf_counter() - start
            )

            self.active_model = model_name

            return True


    @staticmethod
    def format_context(
        conversation,
        language="English",
        dialect=None
    ):

        conversation = str(conversation).strip()

        if not conversation:

            raise ValueError(
                "Conversation cannot be empty"
            )

        language = language.strip().lower()

        if language not in {
            "english", "en", "arabic", "ar"
        }:

            raise ValueError(
                "Unsupported language"
            )

        # Preserve an already formatted dataset context
        if conversation.startswith(
            ("<LANG_EN>\n", "<LANG_AR>\n")
        ):

            expected_tag = (
                "<LANG_AR>"
                if language in {"arabic", "ar"}
                else "<LANG_EN>"
            )

            if conversation.splitlines()[0] != expected_tag:
                raise ValueError("Language tag mismatch")

            return conversation

        if language in {"arabic", "ar"}:

            if not dialect:

                raise ValueError(
                    "Arabic generation requires a dialect"
                )

            return (
                f"<LANG_AR>\n"
                f"<DIALECT> {dialect}\n"
                f"{conversation}"
            )

        return f"<LANG_EN>\n{conversation}"


    def memory_info(self):

        if self.device.type != "cuda":

            return {
                "device": "cpu",
                "allocated_mib": None,
                "reserved_mib": None
            }

        return {
            "device": str(self.device),

            "allocated_mib": round(
                torch.cuda.memory_allocated(self.device)
                / 1024**2, 3
            ),

            "reserved_mib": round(
                torch.cuda.memory_reserved(self.device)
                / 1024**2, 3
            )
        }


    def generate(
        self,
        model_name,
        context,
        country=None,
        max_new_tokens=None
    ):

        with self.lock:

            context = str(context).strip()

            if not context.startswith(
                ("<LANG_EN>\n", "<LANG_AR>\n")
            ):
                raise ValueError(
                    "Context must contain a valid language tag"
                )

            if country is not None:

                country = str(country).upper()

                if country not in self.COUNTRIES:
                    raise ValueError("Unsupported country")

            if (
                context.startswith("<LANG_AR>")
                and country is None
            ):
                raise ValueError(
                    "Arabic generation requires a country code"
                )

            newly_loaded = self.load_model(
                model_name
            )

            self.synchronize()

            start = time.perf_counter()

            if model_name == "mt5":

                response = self.engine.generate(
                    context=context,
                    country=country,
                    max_new_tokens=max_new_tokens
                )

            else:

                response = self.engine.generate(
                    context=context,
                    max_new_tokens=max_new_tokens
                )

            self.synchronize()

            elapsed = (
                time.perf_counter() - start
            )

            # Preserve the raw generated response
            raw_response = response.strip()

            speaker = None
            body = raw_response

            # Display-only speaker candidate
            if ":" in raw_response:

                prefix, remaining = (
                    raw_response.split(":", 1)
                )

                if (
                    prefix.strip()
                    and len(prefix.split()) <= 8
                    and "\n" not in prefix
                ):

                    speaker = prefix.strip()
                    body = remaining.strip()

            return {
                "model_id": model_name,

                "model_name": self.MODELS[
                    model_name
                ]["name"],

                "raw_response": raw_response,

                "speaker_candidate": speaker,

                "response_body": body,

                "country": country,

                "zero_shot_country": (
                    country in self.ZERO_SHOT_COUNTRIES
                ),

                "generation_seconds": elapsed,

                "loading_seconds": (
                    self.loading_seconds
                    if newly_loaded else 0.0
                ),

                "newly_loaded": newly_loaded,

                "parameters": self.engine.parameters,

                "device": str(self.device),

                "model_info": self.engine.info(),

                "memory": self.memory_info()
            }


    def compare_models(self, context, country=None):

        results = {}

        for model_name in self.MODELS:

            results[model_name] = self.generate(
                model_name=model_name,
                context=context,
                country=country
            )

        return results
