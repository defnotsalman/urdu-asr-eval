"""Text normalization for Urdu and Roman Urdu ASR transcripts.

ASR systems rarely fail on the words alone. They also differ in Arabic
diacritics, punctuation, and which Unicode form of a letter they emit.
Normalizing both sides before scoring keeps WER/CER about recognition
quality instead of formatting noise.
"""

from __future__ import annotations

import re
import unicodedata

from .variants import canonicalize_roman_urdu

# Arabic vowel marks (tashkeel), superscript alef, and tatweel/kashida.
_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640]")

# Letters that ASR models and keyboards commonly swap. Map the Arabic
# forms onto the Urdu forms so "ي" and "ی" score as the same letter.
_LETTER_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh -> Farsi/Urdu yeh
        "\u0649": "\u06cc",  # alef maksura -> yeh
        "\u0643": "\u06a9",  # Arabic kaf -> keheh
        "\u0647": "\u06c1",  # Arabic heh -> heh goal
        "\u0629": "\u06c1",  # teh marbuta -> heh goal
        "\u0622": "\u0627",  # alef with madda -> alef
        "\u0623": "\u0627",  # alef with hamza above -> alef
        "\u0625": "\u0627",  # alef with hamza below -> alef
        "\u0671": "\u0627",  # alef wasla -> alef
    }
)

_PUNCTUATION = re.compile(r"[^\w\s\u0600-\u06ff]", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str, *, roman_variants: bool = False) -> str:
    """Return a scoring-friendly version of ``text``.

    Steps: Unicode NFC, strip diacritics/tatweel, unify Arabic/Urdu
    letter variants, drop punctuation, lowercase (Roman Urdu), and
    collapse whitespace. With ``roman_variants=True``, common Roman Urdu
    spelling variants ("achha", "boht", "nhi") are also mapped to one
    canonical form; see :mod:`urdu_asr_eval.variants`.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_LETTER_MAP)
    text = _PUNCTUATION.sub(" ", text)
    text = text.lower()
    text = _WHITESPACE.sub(" ", text).strip()
    if roman_variants:
        text = canonicalize_roman_urdu(text)
    return text
