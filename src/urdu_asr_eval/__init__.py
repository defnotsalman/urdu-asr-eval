"""Urdu / Roman Urdu ASR evaluation: normalization plus WER/CER."""

from .metrics import Score, score
from .normalize import normalize

__all__ = ["Score", "normalize", "score"]
__version__ = "0.1.0"
