"""Canonical forms for common Roman Urdu spelling variants.

Roman Urdu has no standard spelling, so the same spoken word shows up as
"acha"/"achha", "bohat"/"boht", "nahi"/"nhi". Scoring those as
substitutions punishes spelling choice, not recognition. This module maps
a conservative, hand-checked set of variants onto one canonical form.

It is opt-in (``roman_variants=True``) because it changes what WER means:
report strict WER and variant-normalized WER side by side, the same way
speech teams report WER with and without text normalization. Ambiguous
forms are deliberately left out -- "main" (I / in), "use" (him/her / English
"use") and similar would create false matches.
"""

from __future__ import annotations

# variant -> canonical. Keep this list boring and defensible: every entry
# is a spelling of the same word, never a different word.
VARIANTS: dict[str, str] = {
    "achha": "acha",
    "accha": "acha",
    "thik": "theek",
    "boht": "bohat",
    "bhut": "bohat",
    "bahut": "bohat",
    "nhi": "nahi",
    "nahin": "nahi",
    "kia": "kya",
    "hy": "hai",
    "hoon": "hun",
    "rha": "raha",
    "rhi": "rahi",
    "rhay": "rahe",
    "gya": "gaya",
    "gayi": "gai",
    "krna": "karna",
    "kro": "karo",
    "kr": "kar",
    "mujhy": "mujhe",
    "tumhy": "tumhe",
    "kese": "kaise",
    "kesay": "kaise",
    "wese": "waise",
    "wesay": "waise",
    "fir": "phir",
    "thora": "thoda",
    "thori": "thodi",
    "bhaii": "bhai",
    "yaar": "yar",
    "shukria": "shukriya",
    "meherbani": "mehrbani",
}


def canonicalize_roman_urdu(text: str) -> str:
    """Replace known Roman Urdu spelling variants with canonical forms.

    Expects already-normalized (lowercase, punctuation-free) text, as
    produced by :func:`urdu_asr_eval.normalize.normalize`. Unknown words
    and Urdu-script text pass through unchanged.
    """
    if not text:
        return ""
    return " ".join(VARIANTS.get(word, word) for word in text.split())
