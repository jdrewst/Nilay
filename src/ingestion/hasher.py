"""Deterministic deduplication hashing for journal entries."""

from __future__ import annotations

import hashlib


def compute_content_hash(entry_date: str | None, normalized_text: str) -> str:
    """Compute a stable SHA-256 hash from (entry_date, normalized_text).

    Deduplicates identical entries on the same date (or both undated) while
    allowing identical text written on different dates to coexist.
    """
    date_part = entry_date.strip() if entry_date else "undated"
    payload = f"{date_part}\n{normalized_text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
