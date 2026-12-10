"""Local REST API routes for Nilay."""

from __future__ import annotations

from datetime import date
import time
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from src import __version__
from src.api.schemas import (
    AuditHistoryResponse,
    AuditRunRequest,
    AuditRunResponse,
    CreateEntryRequest,
    CreateEntryResponse,
    EntriesResponse,
    HealthResponse,
    IngestResponse,
    MonthlyReportResponse,
    MonthsResponse,
    TrendsResponse,
)
from src.ingestion.date_parser import extract_date_from_text, month_from_date
from src.ingestion.hasher import compute_content_hash
from src.ingestion.models import ParsedEntry
from src.ingestion.parsers import SUPPORTED_EXTENSIONS, parse_bytes
from src.nlp.engine import BaseAnalyzer
from src.nlp.preprocess import count_words, normalize_taglish_text
from src.storage.repository import JournalRepository

router = APIRouter(prefix="/api", tags=["nilay"])


def _get_repo(request: Request) -> JournalRepository:
    return request.app.state.repo


def _get_analyzer(request: Request) -> BaseAnalyzer:
    return request.app.state.analyzer


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    repo = _get_repo(request)
    analyzer = _get_analyzer(request)
    counts = repo.get_counts()
    return HealthResponse(
        status="ok",
        version=__version__,
        offline_only=True,
        host=request.app.state.config.host,
        engine_mode=analyzer.engine_mode,
        model_name=analyzer.model_name,
        model_ready=analyzer.is_ready(),
        total_entries=counts["total_entries"],
        audited_entries=counts["audited_entries"],
        audit_runs=counts["audit_runs"],
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_logs(
    request: Request,
    files: Annotated[list[UploadFile], File(description="Journal files (.md, .txt, .csv)")],
) -> IngestResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one journal file is required.")

    repo = _get_repo(request)
    all_entries = []
    warnings: list[str] = []
    files_processed = 0

    for upload in files:
        filename = upload.filename or "untitled.txt"
        raw = await upload.read()
        try:
            batch = parse_bytes(raw, filename)
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        files_processed += 1
        all_entries.extend(batch.entries)
        warnings.extend(batch.warnings)

    if files_processed == 0:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"No supported journal files uploaded. Supported formats: {supported}",
        )

    insert_stats = repo.insert_entries(all_entries)
    return IngestResponse(
        files_processed=files_processed,
        entries_parsed=len(all_entries),
        entries_inserted=insert_stats["entries_inserted"],
        duplicates_skipped=insert_stats["duplicates_skipped"],
        undated_count=insert_stats["undated_count"],
        months_affected=insert_stats["months_affected"],
        warnings=warnings,
    )


@router.get("/months", response_model=MonthsResponse)
def list_months(request: Request) -> MonthsResponse:
    repo = _get_repo(request)
    return MonthsResponse(months=repo.list_months())


@router.get("/entries", response_model=EntriesResponse)
def list_entries(
    request: Request,
    month: str | None = Query(default=None, description="Filter by 'YYYY-MM' or 'undated'"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> EntriesResponse:
    repo = _get_repo(request)
    data = repo.list_entries(month=month, limit=limit, offset=offset)
    return EntriesResponse(**data)


@router.post("/entries", response_model=CreateEntryResponse)
def create_direct_entry(request: Request, payload: CreateEntryRequest) -> CreateEntryResponse:
    """Create a journal entry directly inside the Nilay desktop app.

    Defaults to today's local date when entry_date is omitted or empty,
    and optionally runs offline NLP analysis immediately.
    """
    raw_text = payload.text.strip()
    normalized_text = normalize_taglish_text(raw_text)
    if not normalized_text:
        raise HTTPException(status_code=400, detail="Journal entry text cannot be empty.")

    if payload.entry_date and payload.entry_date.strip():
        resolved_date = extract_date_from_text(payload.entry_date.strip())
        if not resolved_date:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid entry_date '{payload.entry_date}'. Use YYYY-MM-DD.",
            )
    else:
        resolved_date = date.today().isoformat()

    entry_month = month_from_date(resolved_date)
    content_hash = compute_content_hash(resolved_date, normalized_text)

    parsed = ParsedEntry(
        entry_date=resolved_date,
        entry_month=entry_month,
        date_source="explicit",
        title=payload.title.strip() if payload.title and payload.title.strip() else None,
        raw_text=raw_text,
        normalized_text=normalized_text,
        word_count=count_words(normalized_text),
        source_filename="direct_entry",
        source_format="manual",
        content_hash=content_hash,
    )

    repo = _get_repo(request)
    analyzer = _get_analyzer(request)

    stats = repo.insert_entries([parsed])
    saved = repo.get_entry_by_hash(content_hash)
    if saved is None:
        raise HTTPException(status_code=500, detail="Failed to persist journal entry.")

    created = stats["entries_inserted"] == 1
    duplicate = stats["duplicates_skipped"] == 1
    audit_run_id: int | None = None

    if payload.auto_analyze and saved["analysis"] is None and analyzer.is_ready():
        run_id = repo.start_audit_run(
            target_month=entry_month,
            engine_mode=analyzer.engine_mode,
            model_name=analyzer.model_name,
        )
        t0 = time.perf_counter()
        try:
            pred = analyzer.analyze_one(saved["normalized_text"])
            repo.save_entry_analyses(
                run_id,
                [
                    {
                        "entry_id": saved["id"],
                        "sentiment_label": pred.sentiment_label,
                        "sentiment_score": pred.sentiment_score,
                        "primary_emotion": pred.primary_emotion,
                        "emotion_scores": pred.emotion_scores,
                        "confidence": pred.confidence,
                        "keywords": pred.keywords,
                    }
                ],
            )
            duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
            repo.complete_audit_run(run_id, entries_processed=1, duration_ms=duration_ms)
            audit_run_id = run_id
            saved = repo.get_entry_by_id(saved["id"]) or saved
        except Exception as exc:
            duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
            repo.fail_audit_run(run_id, duration_ms=duration_ms, error_message=str(exc))

    return CreateEntryResponse(
        created=created,
        duplicate=duplicate,
        entry=saved,
        audit_run_id=audit_run_id,
    )


@router.post("/audits/run", response_model=AuditRunResponse)
def run_batch_audit(request: Request, payload: AuditRunRequest) -> AuditRunResponse:
    repo = _get_repo(request)
    analyzer = _get_analyzer(request)

    if not analyzer.is_ready():
        raise HTTPException(
            status_code=503,
            detail=(
                "Offline ONNX model is not ready. Run `python scripts/export_onnx.py` "
                "to export INT8 xlm-roberta-base locally, or restart with NILAY_MOCK_NLP=1."
            ),
        )

    pending = repo.get_entries_for_audit(
        month=payload.month,
        reanalyze=payload.reanalyze,
    )

    run_id = repo.start_audit_run(
        target_month=payload.month,
        engine_mode=analyzer.engine_mode,
        model_name=analyzer.model_name,
    )
    t0 = time.perf_counter()

    try:
        if pending:
            texts = [row["normalized_text"] for row in pending]
            predictions = analyzer.analyze_batch(texts)
            records = [
                {
                    "entry_id": row["id"],
                    "sentiment_label": pred.sentiment_label,
                    "sentiment_score": pred.sentiment_score,
                    "primary_emotion": pred.primary_emotion,
                    "emotion_scores": pred.emotion_scores,
                    "confidence": pred.confidence,
                    "keywords": pred.keywords,
                }
                for row, pred in zip(pending, predictions)
            ]
            repo.save_entry_analyses(run_id, records)

        months_covered = sorted({row["entry_month"] for row in pending})
        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        summary = (
            repo.get_monthly_report(payload.month)
            if payload.month and payload.month != "undated"
            else None
        )
        repo.complete_audit_run(
            run_id,
            entries_processed=len(pending),
            duration_ms=duration_ms,
            summary=summary,
        )
    except Exception as exc:
        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        repo.fail_audit_run(run_id, duration_ms=duration_ms, error_message=str(exc))
        raise HTTPException(status_code=500, detail=f"Batch audit failed: {exc}") from exc

    return AuditRunResponse(
        audit_run_id=run_id,
        status="completed",
        engine_mode=analyzer.engine_mode,
        model_name=analyzer.model_name,
        entries_processed=len(pending),
        duration_ms=duration_ms,
        months_covered=months_covered,
    )


@router.get("/audits", response_model=AuditHistoryResponse)
def list_audits(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> AuditHistoryResponse:
    repo = _get_repo(request)
    return AuditHistoryResponse(audits=repo.list_audit_runs(limit=limit))


@router.get("/trends", response_model=TrendsResponse)
def get_trends(
    request: Request,
    month: str | None = Query(default=None, description="Optional 'YYYY-MM' filter"),
) -> TrendsResponse:
    repo = _get_repo(request)
    return TrendsResponse(**repo.get_trends(month=month))


@router.get("/reports/monthly/{month}", response_model=MonthlyReportResponse)
def get_monthly_report(request: Request, month: str) -> MonthlyReportResponse:
    repo = _get_repo(request)
    return MonthlyReportResponse(**repo.get_monthly_report(month=month))
