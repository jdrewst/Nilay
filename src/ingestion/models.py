"""Data models for parsed journal entries."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParsedEntry:
    """Normalized representation of a single ingested journal entry."""

    entry_date: str | None  # ISO 'YYYY-MM-DD' or None if missing
    entry_month: str  # 'YYYY-MM' or 'undated'
    date_source: str  # 'explicit' | 'filename' | 'missing'
    title: str | None
    raw_text: str
    normalized_text: str
    word_count: int
    source_filename: str
    source_format: str  # 'md' | 'txt' | 'csv'
    content_hash: str


@dataclass
class IngestBatch:
    """Result of parsing a single journal file."""

    source_filename: str
    source_format: str
    entries: list[ParsedEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
