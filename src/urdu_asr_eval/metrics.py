"""WER / CER scoring with substitution, deletion, insertion counts."""

from __future__ import annotations

from dataclasses import dataclass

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
    """Levenshtein alignment; returns (substitutions, deletions, insertions)."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    # dp[i][j] = edit distance between reference[:i] and hypothesis[:j]
    dp = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        dp[i][0] = i
    for j in range(1, cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,  # match / substitution
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
            )

    subs = dels = ins = 0
    i, j = len(reference), len(hypothesis)
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                subs += cost
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
            continue
        ins += 1
        j -= 1
    return subs, dels, ins


def score(reference: str, hypothesis: str, *, normalize_text: bool = True) -> Score:
    """Score ``hypothesis`` against ``reference``.

    WER can exceed 1.0 when the hypothesis inserts many extra words;
    that is standard behaviour, not a bug. An empty reference scores
    0.0 only when the hypothesis is empty too, otherwise 1.0.
    """
    if normalize_text:
        reference = normalize(reference)
        hypothesis = normalize(hypothesis)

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
