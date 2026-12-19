
import json
import re
from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from peft import PeftModel


class MT5Inference:

    PREFIX_RE = re.compile(
        r"^<LANG_(EN|AR)>\n(?:<DIALECT_[^\n]*>\n)?"
    )

    def __init__(self, root=None, device="auto"):

        self.root = (
            Path(root)
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.model_dir = (
            self.root
            / "outputs"
            / "pretrained_mt5"
            / "final"
        )

        if device == "auto":

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        # Load final configuration
        with open(
            self.model_dir / "config.json",
            encoding="utf-8"
        ) as f:

            self.config = json.load(f)

        # Portable model paths
        self.base_dir = (
            self.model_dir
            / self.config["base_model_path"]
        ).resolve()

        self.adapter_dir = (
            self.model_dir
            / self.config["adapter_path"]
        ).resolve()

        self.tokenizer_dir = (
            self.model_dir
            / self.config["tokenizer_path"]
        ).resolve()

        self.train_countries = set(
            self.config["train_countries"]
        )

        self.max_source_length = self.config[
            "max_source_length"
        ]

        # Load saved tokenizer locally
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.tokenizer_dir),
            local_files_only=True,
            trust_remote_code=False
        )

        # Load original base model
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            str(self.base_dir),
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            trust_remote_code=False
        )

        self.base_parameters = sum(
            p.numel()
            for p in base_model.parameters()
        )

        assert (
            self.base_parameters
            == self.config["base_parameters"]
        )

        assert (
            len(self.tokenizer)
            == base_model.config.vocab_size
        )

        # Attach the trained LoRA adapter
        self.model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_dir),
            is_trainable=False,
            local_files_only=True
        )

        self.model.to(self.device)

        self.model.eval()

        self.model.config.use_cache = True

        self.parameters = sum(
            p.numel()
            for p in self.model.parameters()
        )

        self.adapter_parameters = (
            self.parameters
            - self.base_parameters
        )

        assert (
            self.adapter_parameters
            == self.config["trainable_parameters"]
        )

        self.epoch = self.config["best_epoch"]

        self.generation_settings = self.config[
            "generation_settings"
        ].copy()

        # Verify saved sentinel token IDs
        sentinel_ids = sorted([
            token_id
            for token, token_id
            in self.tokenizer.get_vocab().items()

            if re.fullmatch(
                r"<extra_id_\d+>", token.lstrip("▁")
            )
        ])

        configured_ids = sorted([
            ids[0]
            for ids in self.generation_settings[
                "bad_words_ids"
            ]
        ])

        assert sentinel_ids == configured_ids


    def build_source(self, context, country):

        # Preserve the original training preprocessing
        m = self.PREFIX_RE.match(context)

        if m is None:

            raise ValueError(
                "Unexpected context format"
            )

        lang = m.group(1)

        body = context[m.end():].strip()

        body = body.replace(
            "\n", " <TURN> "
        )

        tags = f"<LANG_{lang}>"

        if (
            lang == "AR"
            and country in self.train_countries
        ):

            tags += f" <DIA_{country}>"

        return f"{tags} {body}"


    def encode_sources(self, sources):

        rows = []

        for source in sources:

            m = re.match(
                r'^(<LANG_(?:EN|AR)>(?: <DIA_[^>]+>)?)\s*(.*)$',
                source,
                re.S
            )

            assert m is not None

            tags = self.tokenizer(
                m.group(1),
                add_special_tokens=False
            )["input_ids"]

            body = self.tokenizer(
                m.group(2),
                add_special_tokens=False
            )["input_ids"]

            room = (
                self.max_source_length
                - len(tags)
                - 1
            )

            assert room > 0

            rows.append(
                tags
                + body[-room:]
                + [self.tokenizer.eos_token_id]
            )

        return {
            "input_ids": rows,

            "attention_mask": [
                [1] * len(row)
                for row in rows
            ]
        }


    @torch.inference_mode()
    def generate_batch(
        self,
        contexts,
        countries,
        batch_size=None,
        max_new_tokens=None
    ):

        contexts = list(contexts)
        countries = list(countries)

        if len(contexts) != len(countries):

            raise ValueError(
                "Contexts and countries must have equal lengths"
            )

        if not contexts:

            return []

        if batch_size is None:

            batch_size = self.config[
                "inference_batch_size"
            ]

        if batch_size < 1:

            raise ValueError("Invalid batch size")

        settings = self.generation_settings.copy()

        if max_new_tokens is not None:

            if max_new_tokens < 1:

                raise ValueError(
                    "Invalid generation length"
                )

            settings["max_new_tokens"] = (
                max_new_tokens
            )

        self.model.eval()

        responses = []

        for i in range(
            0, len(contexts), batch_size
        ):

            sources = [

                self.build_source(context, country)

                for context, country in zip(
                    contexts[i:i + batch_size],
                    countries[i:i + batch_size]
                )
            ]

            inputs = self.tokenizer.pad(
                self.encode_sources(sources),
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                **settings
            )

            decoded = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )

            responses.extend([
                response.strip()
                for response in decoded
            ])

        return responses


    @torch.inference_mode()
    def generate(
        self,
        context,
        country=None,
        max_new_tokens=None
    ):

        return self.generate_batch(
            [context],
            [country],
            batch_size=1,
            max_new_tokens=max_new_tokens
        )[0]


    def info(self):

        return {
            "model": "Pretrained mT5 + LoRA V2",

            "architecture":
                "Multilingual Encoder-Decoder Transformer",

            "device": str(self.device),

            "parameters": self.parameters,

            "base_parameters":
                self.base_parameters,

            "adapter_parameters":
                self.adapter_parameters,

            "epoch": self.epoch,

            "decoding": "Blocked Greedy",

            "blocked_sentinel_tokens": len(
                self.generation_settings["bad_words_ids"]
            ),

            "training_method": "LoRA",

            "local_files_only": True
        }
