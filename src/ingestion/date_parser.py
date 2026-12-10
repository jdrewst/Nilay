"""Multi-format date extraction supporting ISO, English, and Tagalog dates."""

from __future__ import annotations

import re
from datetime import date

_MONTH_MAP: dict[str, int] = {
    # English full & abbreviated
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
    # Tagalog months
    "enero": 1,
    "pebrero": 2,
    "marso": 3,
    "abril": 4,
    "mayo": 5,
    "hunyo": 6,
    "hulyo": 7,
    "agosto": 8,
    "setyembre": 9,
    "oktubre": 10,
    "nobyembre": 11,
    "disyembre": 12,
}

_MONTH_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))

# 2026-11-05 or 2026/11/05
_ISO_RE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")

# Compact YYYYMMDD (used mainly in filenames like journal_20261105.txt)
_COMPACT_ISO_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)")

# November 5, 2026 or Nov 5 2026 or Nobyembre 5, 2026
_MDY_NAME_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,|\s)+\s*(\d{{4}})\b",
    re.IGNORECASE,
)

# 5 November 2026 or 5 Nobyembre 2026
_DMY_NAME_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\.?(?:,|\s)+\s*(\d{{4}})\b",
    re.IGNORECASE,
)

# MM/DD/YYYY or DD/MM/YYYY or MM-DD-YYYY
_SLASH_RE = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](\d{4})(?!\d)")


def _safe_iso(year: int, month: int, day: int) -> str | None:
    if not (1900 <= year <= 2100):
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def extract_date_from_text(text: str) -> str | None:
    """Extract the first valid calendar date in ISO 'YYYY-MM-DD' format from text."""
    if not text:
        return None

    m = _ISO_RE.search(text)
    if m:
        iso = _safe_iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            return iso

    m = _MDY_NAME_RE.search(text)
    if m:
        month = _MONTH_MAP[m.group(1).lower()]
        iso = _safe_iso(int(m.group(3)), month, int(m.group(2)))
        if iso:
            return iso

    m = _DMY_NAME_RE.search(text)
    if m:
        month = _MONTH_MAP[m.group(2).lower()]
        iso = _safe_iso(int(m.group(3)), month, int(m.group(1)))
        if iso:
            return iso

    m = _SLASH_RE.search(text)
    if m:
        first, second, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # Prefer MM/DD/YYYY (common in PH/US journals); fallback to DD/MM/YYYY if first > 12
        if first <= 12:
            iso = _safe_iso(year, first, second)
            if iso:
                return iso
        iso = _safe_iso(year, second, first)
        if iso:
            return iso

    return None


def extract_date_from_filename(filename: str) -> str | None:
    """Attempt to recover an entry date from a filename (e.g., 2026-11-05_log.txt)."""
    if not filename:
        return None

    direct = extract_date_from_text(filename)
    if direct:
        return direct

    m = _COMPACT_ISO_RE.search(filename)
    if m:
        return _safe_iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    return None


def month_from_date(entry_date: str | None) -> str:
    """Return 'YYYY-MM' for a dated entry or 'undated' otherwise."""
    if entry_date and len(entry_date) >= 7:
        return entry_date[:7]
    return "undated"
