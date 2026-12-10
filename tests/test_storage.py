"""Unit tests for SQLite persistence, deduplication, audit runs, and trend queries."""

from __future__ import annotations

from pathlib import Path

from src.ingestion import parse_bytes, parse_file
from src.nlp import MockTagLishAnalyzer
from src.storage import Database, JournalRepository

SAMPLE_MD = Path(__file__).resolve().parent.parent / "data" / "sample_taglish_journals.md"


def test_sqlite_wal_mode_and_deduplication(repo: JournalRepository) -> None:
    with repo.db.session() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"

    batch = parse_file(SAMPLE_MD)
    first_insert = repo.insert_entries(batch.entries)
    assert first_insert["entries_inserted"] == 15
    assert first_insert["duplicates_skipped"] == 0
    assert first_insert["months_affected"] == ["2026-11"]

    # Re-inserting identical entries must skip all 15 via content_hash UNIQUE constraint
    second_insert = repo.insert_entries(batch.entries)
    assert second_insert["entries_inserted"] == 0
    assert second_insert["duplicates_skipped"] == 15

    # Same text on a different date is NOT a duplicate
    other_day = parse_bytes(
        b"2026-12-01\nTahimik lang ang bahay kaninang umaga.",
        "dec.txt",
    )
    same_text_other_day = parse_bytes(
        b"2026-12-02\nTahimik lang ang bahay kaninang umaga.",
        "dec2.txt",
    )
    assert repo.insert_entries(other_day.entries)["entries_inserted"] == 1
    assert repo.insert_entries(same_text_other_day.entries)["entries_inserted"] == 1


def test_audit_lifecycle_trends_and_monthly_report(repo: JournalRepository) -> None:
    batch = parse_file(SAMPLE_MD)
    repo.insert_entries(batch.entries)

    analyzer = MockTagLishAnalyzer()
    pending = repo.get_entries_for_audit(month="2026-11", reanalyze=False)
    assert len(pending) == 15

    run_id = repo.start_audit_run(
        target_month="2026-11",
        engine_mode=analyzer.engine_mode,
        model_name=analyzer.model_name,
    )
    preds = analyzer.analyze_batch([row["normalized_text"] for row in pending])
    repo.save_entry_analyses(
        run_id,
        [
            {
                "entry_id": row["id"],
                "sentiment_label": p.sentiment_label,
                "sentiment_score": p.sentiment_score,
                "primary_emotion": p.primary_emotion,
                "emotion_scores": p.emotion_scores,
                "confidence": p.confidence,
                "keywords": p.keywords,
            }
            for row, p in zip(pending, preds)
        ],
    )
    repo.complete_audit_run(run_id, entries_processed=len(pending), duration_ms=42)

    # No unaudited entries remain for 2026-11
    assert repo.get_entries_for_audit(month="2026-11", reanalyze=False) == []
    assert len(repo.get_entries_for_audit(month="2026-11", reanalyze=True)) == 15

    trends = repo.get_trends(month="2026-11")
    assert trends["audited_entries"] == 15
    assert len(trends["series"]) == 15
    assert sum(b["count"] for b in trends["sentiment_breakdown"]) == 15
    assert sum(b["count"] for b in trends["emotion_breakdown"]) == 15
    assert len(trends["top_themes"]) > 0

    report = repo.get_monthly_report("2026-11")
    assert report["month"] == "2026-11"
    assert report["audited_entries"] == 15
    assert report["total_entries"] == 15
    assert report["highlights"]["brightest_entry"] is not None
    assert report["highlights"]["most_challenging_entry"] is not None
    assert len(report["reflection_prompts"]) >= 2
