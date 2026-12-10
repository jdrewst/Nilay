"""Unit tests for TagLish journal ingestion (.md, .txt, .csv) and deduplication hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion import (
    compute_content_hash,
    extract_date_from_filename,
    extract_date_from_text,
    parse_bytes,
    parse_file,
)

SAMPLE_MD = Path(__file__).resolve().parent.parent / "data" / "sample_taglish_journals.md"


def test_parse_sample_taglish_markdown_has_15_dated_entries() -> None:
    batch = parse_file(SAMPLE_MD)
    assert batch.source_format == "md"
    assert len(batch.entries) == 15
    assert all(e.entry_month == "2026-11" for e in batch.entries)
    assert all(e.date_source == "explicit" for e in batch.entries)
    assert batch.warnings == []

    # Verify TagLish particles & affixes remain untouched in raw and normalized text
    combined = "\n".join(e.normalized_text for e in batch.entries)
    for token in ("naman", "pala", "kasi", "lang", "nakaka-stress", "nagpapasalamat"):
        assert token in combined


def test_parse_txt_supports_multiple_date_formats_and_tagalog_months() -> None:
    content = (
        "2026-11-02 - Morning Commute\n"
        "Traffic na naman pero okay lang kasi maaga ako umalis.\n"
        "---\n"
        "Nobyembre 4, 2026\n"
        "Masaya pala kapag nakapag-pahinga nang maayos!\n"
        "---\n"
        "11/07/2026\n"
        "Medyo kinakabahan sa demo next week, sana maging smooth.\n"
    ).encode("utf-8")

    batch = parse_bytes(content, "november_notes.txt")
    assert len(batch.entries) == 3
    assert [e.entry_date for e in batch.entries] == [
        "2026-11-02",
        "2026-11-04",
        "2026-11-07",
    ]
    assert batch.entries[0].title == "Morning Commute"


def test_parse_txt_handles_filename_date_and_missing_date_gracefully() -> None:
    dated_from_name = parse_bytes(
        b"Pagod pero nagpapasalamat pa rin naman today.",
        "2026-11-15_evening_log.txt",
    )
    assert len(dated_from_name.entries) == 1
    assert dated_from_name.entries[0].entry_date == "2026-11-15"
    assert dated_from_name.entries[0].date_source == "filename"

    undated = parse_bytes(
        b"Walang petsa ito pero importante pa ring mai-save nang maayos.",
        "random_thoughts.txt",
    )
    assert len(undated.entries) == 1
    assert undated.entries[0].entry_date is None
    assert undated.entries[0].entry_month == "undated"
    assert undated.entries[0].date_source == "missing"
    assert len(undated.warnings) == 1


def test_parse_csv_flexible_headers_and_missing_dates() -> None:
    csv_data = (
        "date,title,entry\n"
        '2026-11-09,Late Lunch,"Gutom na ako pero masarap naman yung sinigang!"\n'
        ',Unscheduled Note,"Medyo stressed lang kasi tambak ang emails."\n'
        'invalid-date,Bad Date Row,"Still saved gracefully as undated."\n'
    ).encode("utf-8")

    batch = parse_bytes(csv_data, "journal_export.csv")
    assert len(batch.entries) == 3
    assert batch.entries[0].entry_date == "2026-11-09"
    assert batch.entries[0].title == "Late Lunch"
    assert batch.entries[1].entry_date is None
    assert batch.entries[1].entry_month == "undated"
    assert batch.entries[2].entry_date is None
    assert len(batch.warnings) == 2


def test_unsupported_extension_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_bytes(b"hello", "journal.docx")


def test_date_helpers_and_dedup_hash() -> None:
    assert extract_date_from_text("November 29, 2026") == "2026-11-29"
    assert extract_date_from_text("2026-02-30") is None  # Invalid calendar date
    assert extract_date_from_filename("diary_20261121.txt") == "2026-11-21"

    h1 = compute_content_hash("2026-11-01", "Masaya naman pala today!")
    h2 = compute_content_hash("2026-11-01", "Masaya naman pala today!")
    h3 = compute_content_hash("2026-11-02", "Masaya naman pala today!")
    assert h1 == h2
    assert h1 != h3
