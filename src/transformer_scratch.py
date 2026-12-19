"""
Transformer encoder-decoder implemented from scratch in PyTorch
================================================================

Model 2 of the NLP Final Project (Option 2: Multilingual Neural Dialogue Generation).
Owner: Jaydaa Mohamed Abd El-Rehim Soliman (ID 2305284).

Course restrictions respected in this file:
  * No nn.Transformer, nn.TransformerEncoder(Layer), nn.TransformerDecoder(Layer)
    and no nn.MultiheadAttention. Attention, multi-head attention, the encoder,
    the decoder, layer normalisation and all masking are written by hand below.
  * Only basic PyTorch building blocks are used: nn.Linear, nn.Embedding,
    nn.Dropout, tensors and autograd.
  * Tokenisation uses the SentencePiece library (allowed: "You may use existing
    tokenization libraries").

Shape notation used in the comments:
  B = batch size, S = source length, T = target length,
  H = number of heads, D = d_model, Dk = D / H (size of one head).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

# ---------------------------------------------------------------------------
# 0. Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Fix every random number generator we use so runs are reproducible."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # numpy is optional for this module
        pass


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 384
    n_heads: int = 6
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    d_ff: int = 1536
    dropout: float = 0.1
    max_len: int = 512          # longest sequence the positional table covers
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    norm_first: bool = True     # Pre-LN (True) or original Post-LN (False)
    tie_embeddings: bool = True  # share input embedding and output projection

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 2. Building blocks
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    """Layer normalisation written by hand (Ba et al., 2016).

    For every token vector x (size D):  y = gamma * (x - mean) / sqrt(var + eps) + beta
    The statistics are taken over the feature dimension only, so each token is
    normalised on its own, independent of batch size and sequence length.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sine/cosine position signal from "Attention Is All You Need".

    PE[pos, 2i]   = sin(pos / 10000^(2i/D))
    PE[pos, 2i+1] = cos(pos / 10000^(2i/D))

    Attention itself is order-blind (it treats the input as a set), so this
    table is added to the embeddings to tell the model where each token is.
    """

    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)          # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )                                                                             # (D/2,)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # A buffer moves with .to(device) but is not a trainable parameter.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)                # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                               # x: (B, L, D)
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}")
        return self.dropout(x + self.pe[:, : x.size(1)])


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(Dk)) V

    q: (B, H, Tq, Dk)   k, v: (B, H, Tk, Dk)
    mask: boolean, broadcastable to (B, H, Tq, Tk); True = "may attend", False = blocked.

    Dividing by sqrt(Dk) keeps the dot products from growing with the head size;
    without it the softmax saturates and its gradients vanish.
    Blocked positions get the most negative finite value, so after softmax their
    weight is exactly 0.
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)                  # (B, H, Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return torch.matmul(weights, v), weights                                         # (B, H, Tq, Dk)


class MultiHeadAttention(nn.Module):
    """Multi-head attention written by hand.

    1. Project the inputs to queries, keys and values with three linear layers.
    2. Split D into H heads of size Dk, so each head can attend to different
       things (e.g. one head tracks the speaker name, another the topic word).
    3. Run scaled dot-product attention in every head in parallel.
    4. Concatenate the heads and mix them with the output projection W_o.

    The same module is used for encoder self-attention, decoder masked
    self-attention (query = key = value = decoder states) and encoder-decoder
    cross-attention (query = decoder states, key = value = encoder output).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.store_attention = False      # switch on to keep weights for plotting
        self.last_attention: Optional[torch.Tensor] = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:          # (B, L, D) -> (B, H, L, Dk)
        b, length, _ = x.shape
        return x.view(b, length, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:          # (B, H, L, Dk) -> (B, L, D)
        b, h, length, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(b, length, h * d_k)

    def forward(self, query, key, value, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))
        context, weights = scaled_dot_product_attention(q, k, v, mask, self.attn_dropout)
        if self.store_attention:
            self.last_attention = weights.detach()
        return self.w_o(self._merge_heads(context))


class PositionwiseFeedForward(nn.Module):
    """FFN(x) = W2 · ReLU(W1 · x + b1) + b2, applied to every position separately."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class ResidualSublayer(nn.Module):
    """Residual connection + layer norm around any sub-layer.

    Post-LN (original paper): x = LayerNorm(x + Dropout(sublayer(x)))
    Pre-LN  (our default):    x = x + Dropout(sublayer(LayerNorm(x)))

    Pre-LN keeps an un-normalised "highway" from input to output, which makes
    training from scratch more stable and less sensitive to the warm-up length.
    """

    def __init__(self, d_model: int, dropout: float, norm_first: bool):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


# ---------------------------------------------------------------------------
# 3. Masks
# ---------------------------------------------------------------------------


def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """(B, L) token ids -> (B, 1, 1, L) boolean mask; False where the token is padding.

    Broadcasting over heads and query positions means "no query may look at a pad key".
    """
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(length: int, device=None) -> torch.Tensor:
    """(1, 1, L, L) lower-triangular mask: position i may attend to positions 0..i only.

    This is what stops the decoder from "seeing the answer" during training,
    when the whole target sentence is fed in at once (teacher forcing).
    """
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None, None]


def make_decoder_mask(tgt_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Combine padding and causal masks for decoder self-attention: (B, 1, T, T)."""
    return make_padding_mask(tgt_ids, pad_id) & make_causal_mask(tgt_ids.size(1), tgt_ids.device)


# ---------------------------------------------------------------------------
# 4. Encoder and decoder
# ---------------------------------------------------------------------------


class EncoderLayer(nn.Module):
    """Self-attention over the dialogue context, then a feed-forward network."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sublayer1 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sublayer2 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)

    def forward(self, x, src_mask):
        x = self.sublayer1(x, lambda h: self.self_attn(h, h, h, src_mask))
        return self.sublayer2(x, self.ffn)


class DecoderLayer(nn.Module):
    """Masked self-attention -> cross-attention to the encoder -> feed-forward."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sublayer1 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sublayer2 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sublayer3 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.sublayer1(y, lambda h: self.self_attn(h, h, h, tgt_mask))
        y = self.sublayer2(y, lambda h: self.cross_attn(h, memory, memory, src_mask))
        return self.sublayer3(y, self.ffn)


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_encoder_layers))
        # With Pre-LN the last residual output is never normalised, so add a final norm.
        self.final_norm = LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.final_norm(x)


class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_decoder_layers))
        self.final_norm = LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    def forward(self, y, memory, tgt_mask, src_mask):
        for layer in self.layers:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.final_norm(y)


class Seq2SeqTransformer(nn.Module):
    """Full encoder-decoder Transformer for context -> response generation.

    One SentencePiece vocabulary is shared by English and Arabic, so one
    embedding table serves both the encoder and the decoder. With
    tie_embeddings=True the output projection re-uses the same matrix
    (Press & Wolf, 2017), which saves ~6M parameters at a 16k vocabulary.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.positional = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.generator = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._reset_parameters()
        if cfg.tie_embeddings:
            self.generator.weight = self.embedding.weight

    def _reset_parameters(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Embeddings are multiplied by sqrt(D) in _embed, so start them small.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[self.cfg.pad_id].zero_()

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        # Scaling by sqrt(D) puts embeddings on the same scale as the positional signal.
        return self.positional(self.embedding(ids) * math.sqrt(self.cfg.d_model))

    def encode(self, src: torch.Tensor):
        src_mask = make_padding_mask(src, self.cfg.pad_id)
        return self.encoder(self._embed(src), src_mask), src_mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        tgt_mask = make_decoder_mask(tgt_in, self.cfg.pad_id)
        hidden = self.decoder(self._embed(tgt_in), memory, tgt_mask, src_mask)
        return self.generator(hidden)                                    # (B, T, vocab) logits

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_store_attention(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                m.store_attention = flag
                if not flag:
                    m.last_attention = None


# ---------------------------------------------------------------------------
# 5. Tokenizer (SentencePiece, trained on our training split)
# ---------------------------------------------------------------------------

SEP_TOKEN = "<sep>"   # stands in for the newline between dialogue turns
SPECIAL_SYMBOLS = ["<LANG_EN>", "<LANG_AR>", "<DIALECT>", SEP_TOKEN]


class DialogueTokenizer:
    """Thin wrapper around a SentencePiece unigram model shared by English and Arabic.

    Why train our own instead of re-using the mT5 tokenizer?
      * A from-scratch model should not inherit a pretrained model's vocabulary.
      * 16k pieces learned on Alexandria fit the dialect spellings in our data and
        keep the embedding table small; mT5's 250k vocabulary covers 100+ languages.
    SentencePiece drops newlines, so turn boundaries are written as <sep>.
    """

    PAD, BOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self, model_file: str | Path):
        import sentencepiece as spm

        self.model_file = str(model_file)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_file)
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = self.PAD, self.BOS, self.EOS, self.UNK

    @staticmethod
    def preprocess(text: str) -> str:
        return text.replace("\r", "").replace("\n", f" {SEP_TOKEN} ").strip()

    @staticmethod
    def postprocess(text: str) -> str:
        return text.replace(f" {SEP_TOKEN} ", "\n").replace(SEP_TOKEN, "\n").strip()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        model_prefix: str | Path,
        vocab_size: int = 16000,
        model_type: str = "unigram",
        character_coverage: float = 0.9999,
        seed_sentencepiece_size: int = 1000000,
    ) -> "DialogueTokenizer":
        import sentencepiece as spm

        model_prefix = Path(model_prefix)
        model_prefix.parent.mkdir(parents=True, exist_ok=True)
        corpus = model_prefix.with_suffix(".corpus.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(cls.preprocess(t) + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            pad_id=cls.PAD, bos_id=cls.BOS, eos_id=cls.EOS, unk_id=cls.UNK,
            user_defined_symbols=SPECIAL_SYMBOLS,
            input_sentence_size=2_000_000,
            shuffle_input_sentence=True,
            seed_sentencepiece_size=seed_sentencepiece_size,
            num_threads=4,
            minloglevel=2,
        )
        return cls(str(model_prefix) + ".model")

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self.sp.encode(self.preprocess(text), out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def tokenize(self, text: str) -> List[str]:
        return self.sp.encode(self.preprocess(text), out_type=str)

    def decode(self, ids: Sequence[int]) -> str:
        clean = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            clean.append(i)
        return self.postprocess(self.sp.decode(clean))


# ---------------------------------------------------------------------------
# 6. Dataset, batching and collation
# ---------------------------------------------------------------------------


def split_context(context: str):
    """Separate the control header (<LANG_..>, <DIALECT> ...) from the dialogue turns."""
    header, body = [], []
    for line in context.split("\n"):
        if not body and line.startswith("<"):
            header.append(line)
        else:
            body.append(line)
    return "\n".join(header), "\n".join(body)


def encode_context(tokenizer: DialogueTokenizer, context: str, max_src_len: int) -> List[int]:
    """Encode the context and truncate from the LEFT, but never drop the header.

    The most recent turns matter most for the next reply, so older turns are cut
    first. The language/dialect tags are always kept because they tell the model
    which language (and dialect) to answer in.
    """
    header, body = split_context(context)
    header_ids = tokenizer.encode(header + "\n") if header else []
    body_ids = tokenizer.encode(body, add_eos=True)
    budget = max(max_src_len - len(header_ids), 1)
    if len(body_ids) > budget:
        body_ids = body_ids[-budget:]
    return header_ids + body_ids


class DialogueDataset(Dataset):
    """Pre-tokenises (context, target) pairs once, so training epochs are fast."""

    def __init__(self, df, tokenizer: DialogueTokenizer, max_src_len: int = 192, max_tgt_len: int = 96):
        self.src: List[List[int]] = []
        self.tgt: List[List[int]] = []
        for context, target in zip(df["context"].tolist(), df["target"].tolist()):
            self.src.append(encode_context(tokenizer, context, max_src_len))
            tgt = tokenizer.encode(target, add_bos=True, add_eos=True)
            if len(tgt) > max_tgt_len:                       # keep BOS, cut the tail, re-add EOS
                tgt = tgt[: max_tgt_len - 1] + [tokenizer.eos_id]
            self.tgt.append(tgt)

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, idx):
        return self.src[idx], self.tgt[idx]


class BucketBatchSampler(Sampler):
    """Groups examples of similar length into the same batch to minimise padding.

    Shuffle -> cut into pools of `pool_factor` batches -> sort each pool by
    length -> cut into batches -> shuffle the batch order. This keeps
    randomness between epochs while wasting far less compute on pad tokens.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True,
                 pool_factor: int = 50, seed: int = 42):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool_factor = pool_factor
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(idx)
        pool = self.batch_size * self.pool_factor
        batches = []
        for start in range(0, len(idx), pool):
            chunk = sorted(idx[start:start + pool], key=lambda i: self.lengths[i])
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_collate_fn(pad_id: int):
    def collate(batch):
        srcs, tgts = zip(*batch)
        src = torch.full((len(srcs), max(map(len, srcs))), pad_id, dtype=torch.long)
        tgt = torch.full((len(tgts), max(map(len, tgts))), pad_id, dtype=torch.long)
        for i, (s, t) in enumerate(zip(srcs, tgts)):
            src[i, : len(s)] = torch.tensor(s)
            tgt[i, : len(t)] = torch.tensor(t)
        return src, tgt
    return collate


# ---------------------------------------------------------------------------
# 7. Training utilities
# ---------------------------------------------------------------------------


def warmup_inverse_sqrt(warmup_steps: int):
    """LR multiplier: linear warm-up, then decay with 1/sqrt(step) (the "Noam" schedule).

    Early on the attention weights are random and large updates destabilise
    them, so the learning rate starts near 0 and ramps up.
    """
    def fn(step: int) -> float:
        step = max(step, 1)
        return min(step / warmup_steps, math.sqrt(warmup_steps / step))
    return fn


def run_epoch(model, loader, optimizer=None, scheduler=None, device="cpu", label_smoothing=0.1,
              clip_norm=1.0, scaler=None, log_every=0):
    """One pass over `loader`. Trains when an optimizer is given, otherwise evaluates.

    Teacher forcing: the decoder input is the target shifted right
    (BOS w1 w2 ...) and it must predict (w1 w2 ... EOS).

    Returns a dict with the label-smoothed loss (the training objective) and the
    plain cross-entropy (used for perplexity), both averaged per target token.
    """
    train = optimizer is not None
    model.train(train)
    pad = model.cfg.pad_id
    tot_ls = tot_ce = 0.0
    tot_tokens = 0
    start = time.time()
    use_amp = scaler is not None and str(device).startswith("cuda")
    for step, (src, tgt) in enumerate(loader, 1):
        src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        with torch.set_grad_enabled(train), torch.autocast("cuda", enabled=use_amp):
            logits = model(src, tgt_in)
            flat_logits = logits.reshape(-1, logits.size(-1)).float()
            flat_gold = tgt_out.reshape(-1)
            loss = F.cross_entropy(flat_logits, flat_gold, ignore_index=pad, label_smoothing=label_smoothing)
        with torch.no_grad():
            ce = F.cross_entropy(flat_logits, flat_gold, ignore_index=pad, reduction="sum")
        n_tok = int((tgt_out != pad).sum())
        if train:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
        tot_ls += loss.item() * n_tok
        tot_ce += ce.item()
        tot_tokens += n_tok
        if log_every and step % log_every == 0:
            lr = optimizer.param_groups[0]["lr"] if train else 0.0
            print(f"  step {step:>5}/{len(loader)} | loss {tot_ls / tot_tokens:.4f} | lr {lr:.2e} "
                  f"| {time.time() - start:.0f}s")
    avg_ce = tot_ce / max(tot_tokens, 1)
    return {"loss": tot_ls / max(tot_tokens, 1), "ce": avg_ce,
            "ppl": math.exp(min(avg_ce, 50)), "tokens": tot_tokens, "seconds": time.time() - start}


class EarlyStopping:
    """Stop when the validation loss has not improved for `patience` epochs."""

    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Returns True if this value is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.bad_epochs = value, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def save_checkpoint(path, model, tokenizer: DialogueTokenizer, extra: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict(),
                "tokenizer_file": Path(tokenizer.model_file).name, "extra": extra or {}}, path)


def load_checkpoint(path, tokenizer_file=None, device="cpu"):
    """Rebuild model + tokenizer from a checkpoint (used by the demo app too)."""
    path = Path(path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Seq2SeqTransformer(TransformerConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tok_file = Path(tokenizer_file) if tokenizer_file else path.parent / ckpt["tokenizer_file"]
    return model, DialogueTokenizer(tok_file), ckpt.get("extra", {})


# ---------------------------------------------------------------------------
# 8. Decoding (autoregressive generation)
# ---------------------------------------------------------------------------
# Generation re-runs the decoder on the whole prefix at every step (no key/value
# cache). That is O(T^2) per sentence but keeps the code easy to read; replies
# here are short (< 100 pieces) so it is fast enough.


def _apply_repetition_penalty(logits, ys, penalty: float):
    if penalty == 1.0:
        return logits
    seen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, ys, True)
    return torch.where(seen, torch.where(logits > 0, logits / penalty, logits * penalty), logits)


def _banned_ngram_tokens(seq: List[int], n: int) -> List[int]:
    """Tokens that would complete an n-gram already present in `seq`."""
    if n <= 0 or len(seq) < n:
        return []
    prefix = tuple(seq[-(n - 1):]) if n > 1 else tuple()
    banned = []
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            banned.append(seq[i + n - 1])
    return banned


@torch.no_grad()
def greedy_decode(model, src, max_len: int = 96, repetition_penalty: float = 1.0,
                  no_repeat_ngram_size: int = 0):
    """Batched greedy search: pick the single most likely token at every step."""
    cfg = model.cfg
    memory, src_mask = model.encode(src)
    b = src.size(0)
    ys = torch.full((b, 1), cfg.bos_id, dtype=torch.long, device=src.device)
    finished = torch.zeros(b, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask)[:, -1].float()
        logits = _apply_repetition_penalty(logits, ys, repetition_penalty)
        if no_repeat_ngram_size:
            for i in range(b):
                banned = _banned_ngram_tokens(ys[i].tolist(), no_repeat_ngram_size)
                if banned:
                    logits[i, banned] = float("-inf")
        nxt = logits.argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, cfg.pad_id), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= nxt == cfg.eos_id
        if finished.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def sample_decode(model, src, max_len: int = 96, temperature: float = 0.8, top_k: int = 0,
                  top_p: float = 0.9, repetition_penalty: float = 1.0):
    """Batched top-k / nucleus (top-p) sampling: more diverse, less repetitive replies."""
    cfg = model.cfg
    memory, src_mask = model.encode(src)
    b = src.size(0)
    ys = torch.full((b, 1), cfg.bos_id, dtype=torch.long, device=src.device)
    finished = torch.zeros(b, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask)[:, -1].float()
        logits = _apply_repetition_penalty(logits, ys, repetition_penalty) / max(temperature, 1e-5)
        if top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][:, -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum = sorted_logits.softmax(-1).cumsum(-1)
            remove = cum - sorted_logits.softmax(-1) > top_p      # keep the token that crosses p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
        nxt = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        nxt = torch.where(finished, torch.full_like(nxt, cfg.pad_id), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= nxt == cfg.eos_id
        if finished.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(model, src_single, beam_size: int = 4, max_len: int = 96, length_penalty: float = 0.8,
                no_repeat_ngram_size: int = 3):
    """Beam search for ONE example (src_single: (1, S)).

    Keeps the `beam_size` best partial replies by total log-probability.
    The GNMT length penalty ((5 + len) / 6) ** alpha stops it from preferring
    very short replies, and blocking repeated trigrams reduces loops.
    """
    cfg = model.cfg
    memory, src_mask = model.encode(src_single)
    beams = [([cfg.bos_id], 0.0)]
    finished = []
    for _ in range(max_len):
        seqs = torch.tensor([s for s, _ in beams], device=src_single.device)
        k = seqs.size(0)
        logp = model.decode(seqs, memory.expand(k, -1, -1), src_mask.expand(k, -1, -1, -1))[:, -1]
        logp = torch.log_softmax(logp.float(), dim=-1)
        candidates = []
        for i, (seq, score) in enumerate(beams):
            row = logp[i].clone()
            if no_repeat_ngram_size:
                banned = _banned_ngram_tokens(seq, no_repeat_ngram_size)
                if banned:
                    row[banned] = float("-inf")
            top_lp, top_ix = row.topk(beam_size)
            candidates += [(seq + [int(t)], score + float(lp)) for lp, t in zip(top_lp, top_ix)]
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = []
        for rank, (seq, score) in enumerate(candidates):
            if seq[-1] == cfg.eos_id:
                # Only a hypothesis that is among the top `beam_size` may finish;
                # otherwise unlikely early endings would fill the finished list.
                if rank < beam_size:
                    finished.append((seq, score / (((5 + len(seq) - 1) / 6) ** length_penalty)))
            else:
                beams.append((seq, score))
            if len(beams) == beam_size:
                break
        if not beams:
            break
        if len(finished) >= beam_size:
            # Log-probabilities only go down, so stop once no live beam can win.
            best_live = max(sc for _, sc in beams) / (((5 + len(beams[0][0]) - 1) / 6) ** length_penalty)
            if max(sc for _, sc in finished) >= best_live:
                break
    if not finished:
        finished = [(s, sc / (((5 + len(s) - 1) / 6) ** length_penalty)) for s, sc in beams]
    best = max(finished, key=lambda x: x[1])[0]
    return torch.tensor(best[1:], device=src_single.device)


def generate_responses(model, tokenizer: DialogueTokenizer, contexts: Sequence[str], device="cpu",
                       strategy: str = "greedy", batch_size: int = 64, max_src_len: int = 192,
                       max_new_tokens: int = 96, show_progress: bool = False, **kwargs) -> List[str]:
    """Generate one reply per context. strategy in {"greedy", "sample", "beam"}."""
    model.eval()
    encoded = [encode_context(tokenizer, c, max_src_len) for c in contexts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))   # batch similar lengths
    outputs: List[Optional[str]] = [None] * len(encoded)
    step = 1 if strategy == "beam" else batch_size
    collate = make_collate_fn(tokenizer.pad_id)
    for n, start in enumerate(range(0, len(order), step)):
        idx = order[start:start + step]
        src, _ = collate([(encoded[i], [0]) for i in idx])
        src = src.to(device)
        if strategy == "greedy":
            out = greedy_decode(model, src, max_new_tokens, **kwargs)
        elif strategy == "sample":
            out = sample_decode(model, src, max_new_tokens, **kwargs)
        elif strategy == "beam":
            out = beam_search(model, src, max_len=max_new_tokens, **kwargs)[None]
        else:
            raise ValueError(f"Unknown strategy {strategy!r}")
        for i, row in zip(idx, out.tolist()):
            outputs[i] = tokenizer.decode(row)
        if show_progress and n % 20 == 0:
            print(f"  generated {min(start + step, len(order))}/{len(order)}")
    return outputs  # type: ignore[return-value]


def chat(model, tokenizer, history: List[str], language: str = "English", dialect: Optional[str] = None,
         device="cpu", strategy: str = "beam", **kwargs) -> str:
    """Convenience helper for the demo app.

    history: previous turns as "Speaker: text" strings (last one = user message).
    Builds the same context format used in training (<LANG_..> header + turns).
    """
    if language.lower().startswith("ar"):
        header = "<LANG_AR>\n" + (f"<DIALECT> {dialect}\n" if dialect else "")
    else:
        header = "<LANG_EN>\n"
    context = header + "\n".join(history)
    return generate_responses(model, tokenizer, [context], device=device, strategy=strategy, **kwargs)[0]
