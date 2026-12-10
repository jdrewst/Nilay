"""TagLish-safe text preprocessing.

Design rules:
- Preserve Tagalog affixes (nag-, mag-, -um-, -in, nakaka-, pinaka-, reduplications).
- Preserve Tagalog discourse particles (naman, pala, kasi, lang, nga, ba, daw, raw, sana, diba, etc.).
- Preserve punctuation (!, ?, ..., quotes, hyphens inside words) and code-switched phrasing.
- Never apply English-only stopword removal or stemming/lemmatization.
"""

from __future__ import annotations

import re
import unicodedata

# Control characters to remove (keeps \n and \t)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
# Horizontal whitespace runs (spaces/tabs)
_HORIZ_SPACE_RE = re.compile(r"[ \t]+")
# Excessive blank lines (3+ newlines -> 2 newlines)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Word tokenization that preserves Tagalog hyphenated reduplications & prefixed forms
# e.g., "araw-araw", "nakaka-stress", "mag-overtime", "can't", "don't"
_TAGLISH_TOKEN_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ]+)*",
    re.UNICODE,
)


def normalize_taglish_text(text: str) -> str:
    """Normalize Unicode & whitespace while keeping all TagLish morphology intact.

    Preserves:
    - Casing, punctuation, emojis/emoticons, hyphens
    - Tagalog affixes & reduplications (e.g., nagpapasalamat, nakaka-stress, araw-araw)
    - Tagalog particles (naman, pala, kasi, lang, nga, sana, etc.)
    - Code-switched English-Tagalog clauses
    """
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

    lines = [_HORIZ_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def tokenize_taglish(text: str) -> list[str]:
    """Tokenize TagLish text preserving hyphenated affixes and contractions."""
    normalized = normalize_taglish_text(text)
    return _TAGLISH_TOKEN_RE.findall(normalized)


def count_words(text: str) -> int:
    """Count TagLish word tokens in an entry."""
    return len(tokenize_taglish(text))
