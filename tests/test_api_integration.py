"""End-to-end API integration tests using NILAY_MOCK_NLP=1."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

SAMPLE_MD = Path(__file__).resolve().parent.parent / "data" / "sample_taglish_journals.md"


def test_offline_ui_and_security_headers(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "Content-Security-Policy" in resp.headers
    assert "default-src 'self'" in resp.headers["Content-Security-Policy"]
    # Strict offline guarantee: zero external CDN links in served HTML
    html = resp.text
    assert "http://" not in html and "https://" not in html
    assert "/static/vendor/chart.umd.min.js" in html

    chart_resp = api_client.get("/static/vendor/chart.umd.min.js")
    assert chart_resp.status_code == 200
    assert len(chart_resp.content) > 50_000


def test_end_to_end_ingest_audit_trends_and_monthly_report(api_client: TestClient) -> None:
    # 1. Health check confirms offline loopback & mock mode
    health = api_client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["offline_only"] is True
    assert health["host"] == "127.0.0.1"
    assert health["engine_mode"] == "mock"
    assert health["model_ready"] is True
    assert health["total_entries"] == 0

    # 2. Upload sample_taglish_journals.md
    raw_bytes = SAMPLE_MD.read_bytes()
    ingest = api_client.post(
        "/api/ingest",
        files=[("files", ("sample_taglish_journals.md", raw_bytes, "text/markdown"))],
    )
    assert ingest.status_code == 200
    ingest_data = ingest.json()
    assert ingest_data["files_processed"] == 1
    assert ingest_data["entries_parsed"] == 15
    assert ingest_data["entries_inserted"] == 15
    assert ingest_data["duplicates_skipped"] == 0
    assert ingest_data["months_affected"] == ["2026-11"]

    # 3. Re-uploading identical file deduplicates all 15 entries
    re_ingest = api_client.post(
        "/api/ingest",
        files=[("files", ("sample_taglish_journals.md", raw_bytes, "text/markdown"))],
    )
    assert re_ingest.status_code == 200
    assert re_ingest.json()["entries_inserted"] == 0
    assert re_ingest.json()["duplicates_skipped"] == 15

    # 4. Run batch audit for 2026-11
    audit = api_client.post(
        "/api/audits/run",
        json={"month": "2026-11", "reanalyze": False},
    )
    assert audit.status_code == 200
    audit_data = audit.json()
    assert audit_data["status"] == "completed"
    assert audit_data["engine_mode"] == "mock"
    assert audit_data["entries_processed"] == 15
    assert audit_data["months_covered"] == ["2026-11"]
    assert audit_data["duration_ms"] < 5000

    # Running again without reanalyze skips already-audited entries
    audit_noop = api_client.post(
        "/api/audits/run",
        json={"month": "2026-11", "reanalyze": False},
    )
    assert audit_noop.status_code == 200
    assert audit_noop.json()["entries_processed"] == 0

    # 5. Fetch months & entries
    months = api_client.get("/api/months").json()["months"]
    assert months == [{"month": "2026-11", "entry_count": 15, "audited_count": 15}]

    entries_data = api_client.get("/api/entries?month=2026-11").json()
    assert entries_data["total"] == 15
    assert all(item["analysis"] is not None for item in entries_data["entries"])

    # 6. Fetch emotional trend time-series
    trends = api_client.get("/api/trends?month=2026-11").json()
    assert trends["audited_entries"] == 15
    assert len(trends["series"]) == 15
    dates = [p["date"] for p in trends["series"]]
    assert dates == sorted(dates)
    assert len(trends["top_themes"]) > 0

    # 7. Fetch structured printable monthly assessment report
    report = api_client.get("/api/reports/monthly/2026-11").json()
    assert report["month"] == "2026-11"
    assert report["audited_entries"] == 15
    assert report["overall_sentiment"]["label"] in {"positive", "neutral", "negative"}
    assert report["trend_direction"] in {"improving", "declining", "stable"}
    assert report["highlights"]["brightest_entry"]["sentiment_score"] > 0
    assert report["highlights"]["most_challenging_entry"]["sentiment_score"] < 0
    assert len(report["reflection_prompts"]) >= 2

    # 8. Verify audit history endpoint
    audits = api_client.get("/api/audits").json()["audits"]
    assert len(audits) == 2


def test_ingest_mixed_formats_with_undated_entries(api_client: TestClient) -> None:
    csv_bytes = b"date,text\n,Walang date pero okay lang naman today.\n"
    txt_bytes = b"2026-11-30\nLast day of November, sobrang grateful sa lahat ng natutunan!\n"

    resp = api_client.post(
        "/api/ingest",
        files=[
            ("files", ("undated.csv", csv_bytes, "text/csv")),
            ("files", ("closing.txt", txt_bytes, "text/plain")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["files_processed"] == 2
    assert body["entries_inserted"] == 2
    assert body["undated_count"] == 1
    assert len(body["warnings"]) >= 1


def test_direct_journal_entry_defaults_to_today_and_auto_analyzes(
    api_client: TestClient,
) -> None:
    today_iso = date.today().isoformat()
    today_month = today_iso[:7]

    # Omit entry_date -> must default to today's local date in SQLite
    resp = api_client.post(
        "/api/entries",
        json={
            "title": "Hapon na Kape",
            "text": "Nakakapagod yung morning meeting pero nagpapasalamat pa rin ako kasi natapos naman pala agad!",
            "auto_analyze": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["created"] is True
    assert data["duplicate"] is False
    assert data["audit_run_id"] is not None
    assert data["entry"]["entry_date"] == today_iso
    assert data["entry"]["entry_month"] == today_month
    assert data["entry"]["source_format"] == "manual"
    assert data["entry"]["source_filename"] == "direct_entry"
    assert "naman pala" in data["entry"]["normalized_text"]
    assert data["entry"]["analysis"] is not None

    # Submitting the exact same text on the same date deduplicates gracefully
    dup_resp = api_client.post(
        "/api/entries",
        json={
            "entry_date": today_iso,
            "text": "Nakakapagod yung morning meeting pero nagpapasalamat pa rin ako kasi natapos naman pala agad!",
            "auto_analyze": True,
        },
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["created"] is False
    assert dup_resp.json()["duplicate"] is True

    # A second distinct entry on the same day is saved without collision (auto_analyze=False)
    second_resp = api_client.post(
        "/api/entries",
        json={
            "entry_date": today_iso,
            "text": "Tahimik na gabi lang kasama ang pamilya, sobrang gaan ng pakiramdam.",
            "auto_analyze": False,
        },
    )
    assert second_resp.status_code == 200
    second_data = second_resp.json()
    assert second_data["created"] is True
    assert second_data["entry"]["analysis"] is None
    assert second_data["audit_run_id"] is None

    # Confirm both entries appear in SQLite for today's month
    entries = api_client.get(f"/api/entries?month={today_month}").json()
    assert entries["total"] == 2

