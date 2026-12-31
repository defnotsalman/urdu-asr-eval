"""Word-level alignment between a reference and a hypothesis.

The alignment is the backtrace of the same Levenshtein DP that powers the
WER counts in :mod:`urdu_asr_eval.metrics`, so the per-word view can never
disagree with the reported substitution/deletion/insertion totals.
"""

from __future__ import annotations

from dataclasses import dataclass

from .normalize import normalize

MATCH = "match"
SUBSTITUTION = "substitution"
DELETION = "deletion"
INSERTION = "insertion"


@dataclass(frozen=True)
class AlignmentOp:
    """One step of a word alignment.

    ``reference`` is ``None`` for insertions, ``hypothesis`` is ``None``
    for deletions; both are present for matches and substitutions.
    """

    kind: str
    reference: str | None
    hypothesis: str | None

    def as_dict(self) -> dict:
        return {"kind": self.kind, "reference": self.reference, "hypothesis": self.hypothesis}


def align_words(reference: list[str], hypothesis: list[str]) -> list[AlignmentOp]:
    """Align two token lists with Levenshtein edit operations."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        dp[i][0] = i
    for j in range(1, cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    ops: list[AlignmentOp] = []
    i, j = len(reference), len(hypothesis)
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                kind = MATCH if cost == 0 else SUBSTITUTION
                ops.append(AlignmentOp(kind, reference[i - 1], hypothesis[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(AlignmentOp(DELETION, reference[i - 1], None))
            i -= 1
            continue
        ops.append(AlignmentOp(INSERTION, None, hypothesis[j - 1]))
        j -= 1
    ops.reverse()
    return ops


def align(reference: str, hypothesis: str, *, normalize_text: bool = True, roman_variants: bool = False) -> list[AlignmentOp]:
    """Align a reference/hypothesis pair, normalizing Urdu text by default."""
    if normalize_text:
        reference = normalize(reference, roman_variants=roman_variants)
        hypothesis = normalize(hypothesis, roman_variants=roman_variants)
    return align_words(reference.split(), hypothesis.split())


_MARKERS = {MATCH: " ", SUBSTITUTION: "S", DELETION: "D", INSERTION: "I"}


def format_alignment(ops: list[AlignmentOp]) -> str:
    """Render an alignment as three aligned rows: REF / HYP / op markers.

    Example::

        REF: mera naam salman hai
        HYP: mera naam salmaan *** hai
             (markers row: S under the substitution, I under the insertion)
    """
    if not ops:
        return "REF:\nHYP:\n    "
    ref_cells, hyp_cells, marker_cells = [], [], []
    for op in ops:
        ref = op.reference or "***"
        hyp = op.hypothesis or "***"
        width = max(len(ref), len(hyp))
        ref_cells.append(ref.ljust(width))
        hyp_cells.append(hyp.ljust(width))
        marker_cells.append(_MARKERS[op.kind].ljust(width))
    return "\n".join(
        [
            "REF: " + " ".join(ref_cells).rstrip(),
            "HYP: " + " ".join(hyp_cells).rstrip(),
            "     " + " ".join(marker_cells).rstrip(),
        ]
    )
