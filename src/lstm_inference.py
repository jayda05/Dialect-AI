
import json
from pathlib import Path

import torch
import sentencepiece as spm

from .seq2seq_lstm import (
    LSTMEncoder,
    LSTMDecoder,
    Seq2Seq
)


class LSTMInference:

    def __init__(self, root=None, device="auto"):

        self.root = (
            Path(root)
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.model_dir = (
            self.root / "outputs" / "seq2seq" / "final"
        )

        if device == "auto":

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        # Load saved configuration
        with open(
            self.model_dir / "config.json",
            encoding="utf-8"
        ) as f:

            self.config = json.load(f)

        cfg = self.config

        # Load original tokenizer
        self.tokenizer = spm.SentencePieceProcessor()

        self.tokenizer.load(
            str(
                self.model_dir /
                "multilingual_bpe.model"
            )
        )

        assert self.tokenizer.get_piece_size() == cfg["vocab_size"]

        self.pad_id = cfg["pad_id"]
        self.bos_id = cfg["bos_id"]
        self.eos_id = cfg["eos_id"]
        self.unk_id = cfg["unk_id"]

        assert self.tokenizer.pad_id() == self.pad_id
        assert self.tokenizer.bos_id() == self.bos_id
        assert self.tokenizer.eos_id() == self.eos_id
        assert self.tokenizer.unk_id() == self.unk_id

        # Rebuild original architecture
        encoder = LSTMEncoder(
            vocab_size=cfg["vocab_size"],
            embedding_dim=cfg["embedding_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            pad_id=cfg["pad_id"]
        )

        decoder = LSTMDecoder(
            vocab_size=cfg["vocab_size"],
            embedding_dim=cfg["embedding_dim"],
            hidden_dim=cfg["hidden_dim"],
            encoder_dim=cfg["encoder_dim"],
            attention_dim=cfg["attention_dim"],
            dropout=cfg["dropout"],
            pad_id=cfg["pad_id"]
        )

        self.model = Seq2Seq(
            encoder,
            decoder,
            self.device
        )

        # Load trained weights
        checkpoint = torch.load(
            self.model_dir / "final_seq2seq.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.epoch = checkpoint["epoch"]

        self.model.to(self.device)

        self.model.eval()

        self.parameters = sum(
            p.numel()
            for p in self.model.parameters()
        )

        assert self.parameters == cfg["parameters"]


    def encode_context(self, context):

        lines = str(context).strip().splitlines()

        # Preserve language and dialect metadata
        header_count = (
            2 if lines and lines[0] == "<LANG_AR>"
            else 1
        )

        header = "\n".join(
            lines[:header_count]
        )

        body = "\n".join(
            lines[header_count:]
        )

        header_ids = self.tokenizer.encode(
            header,
            out_type=int
        )

        body_ids = self.tokenizer.encode(
            body,
            out_type=int
        )

        max_length = self.config["max_context_length"]

        header_ids = header_ids[:max_length - 1]

        available = max_length - len(header_ids) - 1

        recent_body = (
            body_ids[-available:]
            if available > 0
            else []
        )

        ids = (
            header_ids
            + recent_body
            + [self.eos_id]
        )

        return ids


    @staticmethod
    def banned_ngram_tokens(tokens, n=3):

        if n <= 0 or len(tokens) < n - 1:
            return set()

        prefix = tuple(tokens[-(n - 1):]) if n > 1 else ()

        banned = set()

        for i in range(len(tokens) - n + 1):

            gram = tuple(tokens[i:i + n])

            if gram[:-1] == prefix:
                banned.add(gram[-1])

        return banned


    @torch.inference_mode()
    def generate(self, context, max_new_tokens=None):

        if max_new_tokens is None:

            max_new_tokens = (
                self.config["max_target_length"] - 1
            )

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        ids = self.encode_context(context)

        source = torch.tensor(
            [ids],
            dtype=torch.long,
            device=self.device
        )

        lengths = torch.tensor(
            [len(ids)],
            dtype=torch.long
        )

        encoder_outputs, hidden, cell = (
            self.model.encoder(source, lengths)
        )

        decoder_input = torch.tensor(
            [self.bos_id],
            device=self.device
        )

        generated = []

        penalty = self.config["repetition_penalty"]

        ngram_size = self.config[
            "no_repeat_ngram_size"
        ]

        for _ in range(max_new_tokens):

            logits, hidden, cell, _ = (
                self.model.decoder(
                    decoder_input,
                    hidden,
                    cell,
                    encoder_outputs,
                    lengths
                )
            )

            scores = logits[0].clone()

            # Repetition penalty
            for token in set(generated):

                if scores[token] < 0:

                    scores[token] *= penalty

                else:

                    scores[token] /= penalty

            # Prevent repeated token n-grams
            for token in self.banned_ngram_tokens(
                generated,
                ngram_size
            ):

                scores[token] = float("-inf")

            scores[self.pad_id] = float("-inf")
            scores[self.bos_id] = float("-inf")

            next_token = int(scores.argmax().item())

            if next_token == self.eos_id:
                break

            generated.append(next_token)

            decoder_input = torch.tensor(
                [next_token],
                device=self.device
            )

        response = self.tokenizer.decode(
            generated
        )

        return response.strip()


    def generate_batch(self, contexts):

        return [
            self.generate(context)
            for context in contexts
        ]


    def info(self):

        return {
            "model": "Seq2Seq LSTM V2",
            "architecture": "BiLSTM + Bahdanau Attention",
            "device": str(self.device),
            "parameters": self.parameters,
            "epoch": self.epoch,
            "decoding": "Improved Greedy"
        }
