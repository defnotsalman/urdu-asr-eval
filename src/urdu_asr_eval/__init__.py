"""Urdu / Roman Urdu ASR evaluation: normalization plus WER/CER."""

from .alignment import AlignmentOp, align, format_alignment
from .metrics import Score, score
from .normalize import normalize

__all__ = ["AlignmentOp", "Score", "align", "format_alignment", "normalize", "score"]
__version__ = "0.2.0"
