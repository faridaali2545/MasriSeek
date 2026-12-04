"""Shared Arabic normalizer. Every module that compares text imports this one.

Two levels:
  * ``standard`` (default): what every system, metric and query uses.
  * ``light``: skips the letter-merging step; only for the normalization ablation.

``normalize_with_map`` also returns, for every output character, the index of the
raw character it came from. Verification uses it to splice a query into Whisper's
raw (unnormalized) hypothesis at the span stage 1 found on normalized text.
"""
from __future__ import annotations

import re
import unicodedata

__all__ = ["normalize", "normalize_with_map", "words", "has_latin", "is_arabic_text", "LEVELS"]

LEVELS = ("standard", "light")

# Harakat, superscript alef, Quranic annotation marks, small high letters.
_DIACRITICS = set(chr(c) for c in list(range(0x0610, 0x061B)) + list(range(0x064B, 0x0660))
                  + [0x0670] + list(range(0x06D6, 0x06EE)))
_REMOVE = _DIACRITICS | {"ـ", "‌", "‍", "‎", "‏", "﻿", "؜"}

_STANDARD = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
}
_LOOKALIKES = {
    "ک": "ك", "ی": "ي", "ے": "ي", "ھ": "ه", "ۀ": "ه",
    "ڤ": "ف", "چ": "ج", "پ": "ب", "گ": "ك",
}
_DIGITS = {**{chr(0x0660 + i): str(i) for i in range(10)},
           **{chr(0x06F0 + i): str(i) for i in range(10)}}

_SQUASH = re.compile(r"(.)\1{2,}")


def _map_char(ch: str, level: str) -> str:
    """Map one (already NFKC-normalized) character to its normalized form.

    Returns "" to drop the character and " " to turn it into a word break.
    """
    if ch in _REMOVE:
        return ""
    if level == "standard" and ch in _STANDARD:
        return _STANDARD[ch]
    if ch in _LOOKALIKES:
        return _LOOKALIKES[ch]
    if ch in _DIGITS:
        return _DIGITS[ch]
    if ch.isspace():
        return " "
    cat = unicodedata.category(ch)
    if cat[0] in ("P", "S", "C", "Z"):
        return " "
    if cat[0] == "M":  # any combining mark not listed above
        return ""
    if ch.isalnum():
        return ch.lower()
    return " "


def normalize_with_map(text: str, level: str = "standard", squash_repeats: bool = False):
    """Return ``(normalized_text, raw_index)``.

    ``raw_index[i]`` is the index in ``text`` of the character that produced
    ``normalized_text[i]``. NFKC is applied per character, so indices stay valid
    even when NFKC expands a ligature (all its output points to the ligature).
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; use one of {LEVELS}")
    out_chars: list[str] = []
    out_idx: list[int] = []
    for i, raw_ch in enumerate(text or ""):
        for ch in unicodedata.normalize("NFKC", raw_ch):
            mapped = _map_char(ch, level)
            for m in mapped:
                if m == " " and (not out_chars or out_chars[-1] == " "):
                    continue  # collapse runs of spaces, no leading space
                out_chars.append(m)
                out_idx.append(i)
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        out_idx.pop()
    norm = "".join(out_chars)
    if squash_repeats:
        # Collapse 3+ repeats of a letter to 2 (e.g. "يااااه" -> "يااه"); rebuild the map.
        keep = []
        run = 1
        for j, c in enumerate(norm):
            run = run + 1 if j > 0 and c == norm[j - 1] else 1
            if run <= 2 or c == " ":
                keep.append(j)
        norm = "".join(norm[j] for j in keep)
        out_idx = [out_idx[j] for j in keep]
    return norm, out_idx


def normalize(text: str, level: str = "standard", squash_repeats: bool = False) -> str:
    """Normalize Arabic (and code-switched Latin) text for search and scoring."""
    return normalize_with_map(text, level, squash_repeats)[0]


def words(text: str, level: str = "standard") -> list[str]:
    """Normalized whitespace tokens."""
    return normalize(text, level).split()


_LATIN = re.compile(r"[a-z]")
_ARABIC_LETTER = re.compile(r"[ء-ي]")


def has_latin(text: str) -> bool:
    """True if the (raw or normalized) text contains Latin letters (code-switching proxy)."""
    return bool(_LATIN.search((text or "").lower()))


def is_arabic_text(text: str) -> bool:
    """True if every token contains Arabic letters and no Latin letters."""
    toks = (text or "").split()
    return bool(toks) and all(_ARABIC_LETTER.search(t) and not has_latin(t) for t in toks)
