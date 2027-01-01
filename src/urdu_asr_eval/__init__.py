"""Urdu / Roman Urdu ASR evaluation: normalization plus WER/CER."""

from .alignment import AlignmentOp, align, format_alignment
from .metrics import Score, score
from .normalize import normalize
from .variants import VARIANTS, canonicalize_roman_urdu

__all__ = [
    "AlignmentOp",
    "Score",
    "VARIANTS",
    "align",
    "canonicalize_roman_urdu",
    "format_alignment",
    "normalize",
    "score",
]
__version__ = "1.0.0"
