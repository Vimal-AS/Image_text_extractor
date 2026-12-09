"""Grapheme-cluster aware CER and WER metrics for Tamil and mixed-script OCR."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Sequence

import regex


def grapheme_clusters(text: str) -> List[str]:
    """Split NFC-normalized text into Unicode grapheme clusters (\\X)."""
    nfc = unicodedata.normalize("NFC", text)
    return regex.findall(r"\X", nfc)


def normalize_for_eval(text: str) -> str:
    """Normalize to NFC and collapse repeated whitespace for fair line-wrap comparison."""
    nfc = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", nfc).strip()


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Standard Levenshtein edit distance over arbitrary token/grapheme sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


@dataclass
class EvalScore:
    cer: float
    wer: float
    char_edits: int
    ref_graphemes: int
    word_edits: int
    ref_words: int


def compute_cer_wer(pred: str, ref: str, collapse_whitespace: bool = True) -> EvalScore:
    """
    Compute grapheme-cluster CER and word WER between predicted and reference text.
    """
    p = normalize_for_eval(pred) if collapse_whitespace else unicodedata.normalize("NFC", pred or "").strip()
    r = normalize_for_eval(ref) if collapse_whitespace else unicodedata.normalize("NFC", ref or "").strip()

    p_g = grapheme_clusters(p)
    r_g = grapheme_clusters(r)
    c_edits = levenshtein_distance(p_g, r_g)
    cer = c_edits / max(1, len(r_g))

    p_w = p.split()
    r_w = r.split()
    w_edits = levenshtein_distance(p_w, r_w)
    wer = w_edits / max(1, len(r_w))

    return EvalScore(
        cer=round(cer, 4),
        wer=round(wer, 4),
        char_edits=c_edits,
        ref_graphemes=len(r_g),
        word_edits=w_edits,
        ref_words=len(r_w),
    )
