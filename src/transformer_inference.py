
import json
from pathlib import Path

import torch

from .transformer_scratch import (
    TransformerConfig,
    Seq2SeqTransformer,
    DialogueTokenizer,
    generate_responses
)


class TransformerInference:

    def __init__(self, root=None, device="auto"):

        self.root = (
            Path(root)
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.model_dir = (
            self.root
            / "outputs"
            / "transformer_scratch"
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

        # Load original SentencePiece tokenizer
        self.tokenizer = DialogueTokenizer(
            self.model_dir / "spm_dialogue.model"
        )

        architecture = self.config[
            "architecture_config"
        ]

        assert (
            self.tokenizer.vocab_size
            == architecture["vocab_size"]
        )

        assert self.tokenizer.pad_id == architecture["pad_id"]
        assert self.tokenizer.bos_id == architecture["bos_id"]
        assert self.tokenizer.eos_id == architecture["eos_id"]

        # Rebuild custom Transformer architecture
        self.cfg = TransformerConfig(
            **architecture
        )

        self.model = Seq2SeqTransformer(
            self.cfg
        )

        # Load final model weights
        checkpoint = torch.load(
            self.model_dir / "final_transformer.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["state_dict"],
            strict=True
        )

        self.model.to(self.device)

        self.model.eval()

        self.epoch = self.config["epoch"]

        self.parameters = sum(
            p.numel()
            for p in self.model.parameters()
        )

        assert (
            self.parameters
            == self.config["parameters"]
        )

        self.generation_config = self.config[
            "generation_config"
        ].copy()


    @torch.inference_mode()
    def generate_batch(
        self,
        contexts,
        batch_size=None,
        max_new_tokens=None
    ):

        contexts = list(contexts)

        if not contexts:
            return []

        settings = self.generation_config.copy()

        if batch_size is not None:

            settings["batch_size"] = batch_size

        if max_new_tokens is not None:

            settings["max_new_tokens"] = max_new_tokens

        if settings["batch_size"] < 1:
            raise ValueError("Invalid batch size")

        if settings["max_new_tokens"] < 1:
            raise ValueError("Invalid generation length")

        if (
            settings["max_new_tokens"] + 1
            > self.cfg.max_len
        ):
            raise ValueError("Generation exceeds model capacity")

        responses = generate_responses(
            model=self.model,
            tokenizer=self.tokenizer,
            contexts=contexts,
            device=self.device,
            show_progress=False,
            **settings
        )

        return [
            response.strip()
            for response in responses
        ]


    @torch.inference_mode()
    def generate(self, context, max_new_tokens=None):

        return self.generate_batch(
            [context],
            batch_size=1,
            max_new_tokens=max_new_tokens
        )[0]


    def info(self):

        return {
            "model": "Scratch Transformer V2",
            "architecture":
                "Custom Encoder-Decoder Transformer",

            "device": str(self.device),

            "parameters": self.parameters,

            "epoch": self.epoch,

            "encoder_layers":
                self.cfg.n_encoder_layers,

            "decoder_layers":
                self.cfg.n_decoder_layers,

            "attention_heads":
                self.cfg.n_heads,

            "d_model":
                self.cfg.d_model,

            "decoding":
                "Improved Greedy"
        }
