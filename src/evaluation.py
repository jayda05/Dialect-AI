"""
Shared evaluation for all three dialogue models
================================================

Owner: Jaydaa Mohamed Abd El-Rehim Soliman (ID 2305284) - "Model Evaluation".

Every model (Seq2Seq LSTM/GRU, Transformer from scratch, pretrained mT5) saves
its outputs in the SAME format, and this module scores them all the same way,
so the comparison is fair.

Prediction file format (parquet or csv), one row per test example:
    conv_id, country, dialect, domain, language, split, turn_index,
    context, target, prediction
i.e. the unified dataset columns + one `prediction` column. Save them as
    predictions/<model_name>_<split>.parquet     e.g. predictions/seq2seq_gru_test.parquet

What is measured and why
------------------------
Relevance / overlap with the reference reply
  * BLEU (sacreBLEU)  - n-gram precision; standard but harsh for open dialogue.
  * chrF++            - character n-gram F-score (+ word bigrams). More reliable
                        for Arabic, where one word carries clitics (و، ال، ب، ها...)
                        and dialect spellings vary.
  * ROUGE-L F1        - longest common subsequence of words (recall of content).
  * chrF++ (norm.)    - chrF++ after light Arabic orthographic normalisation
                        (alef forms, ta marbuta, alef maqsura, diacritics, tatweel).
                        Only for scoring: it forgives spelling variants that are
                        not real errors. Training text is never normalised.
Diversity
  * Distinct-1 / Distinct-2 - share of unique unigrams / bigrams over all replies.
                        Low values = the "I don't know" generic-reply problem.
  * Repetition rate   - share of replies that repeat a word trigram inside themselves.
Fluency / behaviour
  * Avg. length and length ratio (prediction / reference words).
  * Language consistency - reply is in the same language as the input
                        (project requirement: "the reply is in the same language").
  * Speaker accuracy  - predicted speaker name equals the reference next speaker
                        (does the model understand turn-taking?).
  * Empty rate        - share of empty replies.
Perplexity is model-specific (needs the model's own probabilities), so each
model notebook reports it next to these metrics.

By default the leading "Speaker:" prefix is removed before computing the text
metrics, because the speaker name is easy to copy from the context and would
inflate BLEU/chrF without saying anything about the reply itself.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

try:
    import sacrebleu
except ImportError as exc:  # pragma: no cover
    raise ImportError("Please `pip install sacrebleu`") from exc

REQUIRED_COLUMNS = ["context", "target", "prediction", "language"]

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_SPEAKER_RE = re.compile(r"^\s*([^:\n]{1,40}):\s*")
_ARABIC_CHAR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN_CHAR = re.compile(r"[A-Za-z]")
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def split_speaker(text: str):
    """'Farmer: hello there' -> ('Farmer', 'hello there'). No prefix -> ('', text)."""
    text = "" if text is None else str(text)
    m = _SPEAKER_RE.match(text)
    if m:
        return m.group(1).strip(), text[m.end():].strip()
    return "", text.strip()


def strip_speaker(text: str) -> str:
    return split_speaker(text)[1]


def normalize_arabic(text: str) -> str:
    """Light orthographic normalisation used ONLY for scoring (chrF++ norm.)."""
    text = _DIACRITICS.sub("", text)
    text = text.replace("ـ", "")                      # tatweel ـ
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def detect_language(text: str) -> str:
    """'Arabic' / 'English' / 'Unknown' from the share of Arabic vs Latin letters."""
    ar = len(_ARABIC_CHAR.findall(text or ""))
    la = len(_LATIN_CHAR.findall(text or ""))
    if ar + la == 0:
        return "Unknown"
    return "Arabic" if ar / (ar + la) >= 0.5 else "English"


def words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------


def distinct_n(texts: Iterable[str], n: int) -> float:
    total, unique = 0, set()
    for t in texts:
        w = words(t)
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return len(unique) / total if total else 0.0


def has_internal_repetition(text: str, n: int = 3) -> bool:
    w = words(text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(grams) != len(set(grams))


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    p, r = words(prediction), words(reference)
    lcs = _lcs_length(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def sentence_chrf(prediction: str, reference: str) -> float:
    return sacrebleu.sentence_chrf(prediction, [reference], word_order=2).score


# ---------------------------------------------------------------------------
# Corpus-level scoring
# ---------------------------------------------------------------------------


def compute_metrics(predictions: Sequence[str], references: Sequence[str],
                    languages: Optional[Sequence[str]] = None,
                    pred_speakers: Optional[Sequence[str]] = None,
                    ref_speakers: Optional[Sequence[str]] = None) -> Dict[str, float]:
    preds = ["" if p is None else str(p) for p in predictions]
    refs = ["" if r is None else str(r) for r in references]
    n = len(preds)
    if n == 0:
        return {"n": 0}
    pred_words = [len(words(p)) for p in preds]
    ref_words = [len(words(r)) for r in refs]
    out = {
        "n": n,
        "BLEU": sacrebleu.corpus_bleu(preds, [refs]).score,
        "chrF++": sacrebleu.corpus_chrf(preds, [refs], word_order=2).score,
        "chrF++ (norm.)": sacrebleu.corpus_chrf([normalize_arabic(p) for p in preds],
                                                [[normalize_arabic(r) for r in refs]], word_order=2).score,
        "ROUGE-L": 100 * sum(rouge_l_f1(p, r) for p, r in zip(preds, refs)) / n,
        "Distinct-1": 100 * distinct_n(preds, 1),
        "Distinct-2": 100 * distinct_n(preds, 2),
        "Repetition %": 100 * sum(has_internal_repetition(p) for p in preds) / n,
        "Avg. length": sum(pred_words) / n,
        "Length ratio": (sum(pred_words) / sum(ref_words)) if sum(ref_words) else 0.0,
        "Empty %": 100 * sum(1 for p in preds if not p.strip()) / n,
    }
    if languages is not None:
        out["Lang. consistency %"] = 100 * sum(
            detect_language(p) == lang for p, lang in zip(preds, languages)) / n
    if pred_speakers is not None and ref_speakers is not None:
        out["Speaker acc. %"] = 100 * sum(
            a.strip().lower() == b.strip().lower() for a, b in zip(pred_speakers, ref_speakers)) / n
    # Reference diversity gives a ceiling to compare Distinct-n against.
    out["Ref. Distinct-2"] = 100 * distinct_n(refs, 2)
    return out


def load_predictions(path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    df["prediction"] = df["prediction"].fillna("").astype(str)
    return df


def _prepare(df: pd.DataFrame, remove_speaker: bool) -> pd.DataFrame:
    d = df.copy()
    d["prediction"] = d["prediction"].fillna("").astype(str)
    sp_pred = d["prediction"].map(split_speaker)
    sp_ref = d["target"].map(split_speaker)
    d["pred_speaker"] = [s for s, _ in sp_pred]
    d["ref_speaker"] = [s for s, _ in sp_ref]
    d["pred_text"] = [t for _, t in sp_pred] if remove_speaker else d["prediction"]
    d["ref_text"] = [t for _, t in sp_ref] if remove_speaker else d["target"]
    return d


def evaluate_predictions(df: pd.DataFrame, remove_speaker: bool = True) -> Dict[str, float]:
    """Overall scores for one model's prediction table."""
    d = _prepare(df, remove_speaker)
    return compute_metrics(d["pred_text"], d["ref_text"], d["language"], d["pred_speaker"], d["ref_speaker"])


def evaluate_by(df: pd.DataFrame, by: str | List[str], remove_speaker: bool = True,
                min_examples: int = 20) -> pd.DataFrame:
    """Scores broken down by a column, e.g. by='language', 'country', 'domain'."""
    d = _prepare(df, remove_speaker)
    rows = []
    for key, g in d.groupby(by):
        if len(g) < min_examples:
            continue
        m = compute_metrics(g["pred_text"], g["ref_text"], g["language"], g["pred_speaker"], g["ref_speaker"])
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip([by] if isinstance(by, str) else by, key)), **m})
    return pd.DataFrame(rows)


def compare_models(model_dfs: Dict[str, pd.DataFrame], remove_speaker: bool = True,
                   by: Optional[str] = None) -> pd.DataFrame:
    """One row per model (or per model x group when `by` is given)."""
    frames = []
    for name, df in model_dfs.items():
        if by is None:
            frames.append(pd.DataFrame([{"model": name, **evaluate_predictions(df, remove_speaker)}]))
        else:
            t = evaluate_by(df, by, remove_speaker)
            t.insert(0, "model", name)
            frames.append(t)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Statistical confidence
# ---------------------------------------------------------------------------


def bootstrap_ci(df: pd.DataFrame, n_resamples: int = 1000, seed: int = 42,
                 remove_speaker: bool = True, alpha: float = 0.05) -> Dict[str, float]:
    """95% bootstrap confidence interval of mean sentence-level chrF++."""
    d = _prepare(df, remove_speaker)
    scores = [sentence_chrf(p, r) for p, r in zip(d["pred_text"], d["ref_text"])]
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(scores[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return {"mean": sum(scores) / n,
            "low": means[int(alpha / 2 * n_resamples)],
            "high": means[int((1 - alpha / 2) * n_resamples) - 1]}


def paired_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, n_resamples: int = 1000, seed: int = 42,
                     remove_speaker: bool = True) -> Dict[str, float]:
    """Paired bootstrap test on sentence chrF++ (Koehn, 2004).

    Both tables must hold the same examples. Returns how often model A beats B
    across resamples; win_rate > 0.95 means A is significantly better (p < 0.05).
    """
    key = ["conv_id", "language", "turn_index"]
    a = _prepare(df_a, remove_speaker)
    b = _prepare(df_b, remove_speaker)
    merged = a[key + ["pred_text", "ref_text"]].merge(b[key + ["pred_text"]], on=key, suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("The two prediction tables share no examples")
    sa = [sentence_chrf(p, r) for p, r in zip(merged["pred_text_a"], merged["ref_text"])]
    sb = [sentence_chrf(p, r) for p, r in zip(merged["pred_text_b"], merged["ref_text"])]
    rng = random.Random(seed)
    n, wins = len(sa), 0
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        wins += sum(sa[i] for i in idx) > sum(sb[i] for i in idx)
    return {"n": n, "mean_a": sum(sa) / n, "mean_b": sum(sb) / n,
            "win_rate_a": wins / n_resamples, "p_value": 1 - wins / n_resamples}


# ---------------------------------------------------------------------------
# Qualitative analysis
# ---------------------------------------------------------------------------


def side_by_side(model_dfs: Dict[str, pd.DataFrame], n: int = 5, seed: int = 0,
                 language: Optional[str] = None) -> pd.DataFrame:
    """Same contexts, every model's reply next to the reference."""
    key = ["conv_id", "language", "turn_index"]
    names = list(model_dfs)
    base = model_dfs[names[0]][key + ["country", "context", "target"]]
    for name in names:
        base = base.merge(model_dfs[name][key + ["prediction"]].rename(columns={"prediction": name}), on=key)
    if language:
        base = base[base["language"] == language]
    return base.sample(min(n, len(base)), random_state=seed).reset_index(drop=True)


def worst_and_best(df: pd.DataFrame, k: int = 5, remove_speaker: bool = True):
    """The k lowest- and highest-scoring replies by sentence chrF++ (for error analysis)."""
    d = _prepare(df, remove_speaker)
    d["chrF++"] = [sentence_chrf(p, r) for p, r in zip(d["pred_text"], d["ref_text"])]
    cols = ["language", "country", "context", "target", "prediction", "chrF++"]
    d = d[d["pred_text"].str.len() > 0]
    return d.nsmallest(k, "chrF++")[cols], d.nlargest(k, "chrF++")[cols]


def make_human_eval_sheet(model_dfs: Dict[str, pd.DataFrame], out_dir, n: int = 60, seed: int = 42):
    """Blind human-evaluation sheet for relevance, coherence and fluency (1-5).

    Automatic metrics compare against ONE reference reply, but many replies can
    be good. So each team member rates a random sample, with the model names
    hidden and shuffled per row. `key.csv` maps the letters back to models.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = ["conv_id", "language", "turn_index"]
    names = list(model_dfs)
    base = model_dfs[names[0]][key + ["context", "target"]]
    for name in names:
        base = base.merge(model_dfs[name][key + ["prediction"]].rename(columns={"prediction": name}), on=key)
    # Balance languages so Arabic and English are both judged.
    per_lang = max(n // max(base["language"].nunique(), 1), 1)
    sample = pd.concat([g.sample(min(per_lang, len(g)), random_state=seed)
                        for _, g in base.groupby("language")])
    rng = random.Random(seed)
    sheet, answer_key = [], []
    letters = [chr(ord("A") + i) for i in range(len(names))]
    for i, (_, row) in enumerate(sample.iterrows()):
        order = names[:]
        rng.shuffle(order)
        entry = {"item": i, "language": row["language"], "context": row["context"], "reference": row["target"]}
        for letter, name in zip(letters, order):
            entry[f"reply_{letter}"] = row[name]
            for crit in ("relevance", "coherence", "fluency"):
                entry[f"{crit}_{letter} (1-5)"] = ""
        sheet.append(entry)
        answer_key.append({"item": i, **{letter: name for letter, name in zip(letters, order)}})
    pd.DataFrame(sheet).to_csv(out_dir / "human_eval_sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(answer_key).to_csv(out_dir / "human_eval_key.csv", index=False)
    return out_dir / "human_eval_sheet.csv"


def score_human_eval(sheet_path, key_path) -> pd.DataFrame:
    """Average 1-5 ratings per model once the sheet has been filled in."""
    sheet, key = pd.read_csv(sheet_path), pd.read_csv(key_path)
    rows = []
    for (_, s), (_, k) in zip(sheet.iterrows(), key.iterrows()):
        for letter in [c for c in key.columns if c != "item"]:
            for crit in ("relevance", "coherence", "fluency"):
                val = pd.to_numeric(s.get(f"{crit}_{letter} (1-5)"), errors="coerce")
                if pd.notna(val):
                    rows.append({"model": k[letter], "criterion": crit, "score": float(val)})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot_table(index="model", columns="criterion", values="score", aggfunc="mean")
