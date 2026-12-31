"""WER / CER scoring with substitution, deletion, insertion counts."""

from __future__ import annotations

from dataclasses import dataclass

from .alignment import DELETION, INSERTION, SUBSTITUTION, align_words
from .normalize import normalize


@dataclass(frozen=True)
class Score:
    """Result of comparing one hypothesis against one reference."""

    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    reference_chars: int

    def as_dict(self) -> dict:
        return {
            "wer": round(self.wer, 4),
            "cer": round(self.cer, 4),
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "reference_words": self.reference_words,
            "reference_chars": self.reference_chars,
        }


def _edit_counts(reference: list, hypothesis: list) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) from the shared alignment."""
    ops = align_words(reference, hypothesis)
    return (
        sum(op.kind == SUBSTITUTION for op in ops),
        sum(op.kind == DELETION for op in ops),
        sum(op.kind == INSERTION for op in ops),
    )

def score(reference: str, hypothesis: str, *, normalize_text: bool = True, roman_variants: bool = False) -> Score:
    """Score ``hypothesis`` against ``reference``.

    WER can exceed 1.0 when the hypothesis inserts many extra words;
    that is standard behaviour, not a bug. An empty reference scores
    0.0 only when the hypothesis is empty too, otherwise 1.0.
    """
    if normalize_text:
        reference = normalize(reference, roman_variants=roman_variants)
        hypothesis = normalize(hypothesis, roman_variants=roman_variants)

    ref_words = reference.split()
    hyp_words = hypothesis.split()
    subs, dels, ins = _edit_counts(ref_words, hyp_words)

    ref_chars = list(reference.replace(" ", ""))
    hyp_chars = list(hypothesis.replace(" ", ""))
    c_subs, c_dels, c_ins = _edit_counts(ref_chars, hyp_chars)

    if ref_words:
        wer = (subs + dels + ins) / len(ref_words)
    else:
        wer = 0.0 if not hyp_words else 1.0
    if ref_chars:
        cer = (c_subs + c_dels + c_ins) / len(ref_chars)
    else:
        cer = 0.0 if not hyp_chars else 1.0

    return Score(
        wer=wer,
        cer=cer,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        reference_words=len(ref_words),
        reference_chars=len(ref_chars),
    )
