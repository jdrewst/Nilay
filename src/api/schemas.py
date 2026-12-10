"""Pydantic schemas for Nilay's local FastAPI contract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    offline_only: bool = True
    host: str = "127.0.0.1"
    engine_mode: str
    model_name: str
    model_ready: bool
    total_entries: int
    audited_entries: int
    audit_runs: int


class IngestResponse(BaseModel):
    files_processed: int
    entries_parsed: int
    entries_inserted: int
    duplicates_skipped: int
    undated_count: int
    months_affected: list[str]
    warnings: list[str]


class MonthSummary(BaseModel):
    month: str
    entry_count: int
    audited_count: int


class MonthsResponse(BaseModel):
    months: list[MonthSummary]


class EntryAnalysisSchema(BaseModel):
    audit_run_id: int
    sentiment_label: str
    sentiment_score: float
    primary_emotion: str
    emotion_scores: dict[str, float]
    confidence: float
    keywords: list[str]
    analyzed_at: str


class EntryItem(BaseModel):
    id: int
    entry_date: str | None
    entry_month: str
    date_source: str
    title: str | None
    raw_text: str
    normalized_text: str
    word_count: int
    source_filename: str
    source_format: str
    ingested_at: str
    analysis: EntryAnalysisSchema | None = None


class CreateEntryRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw TagLish journal entry text.")
    entry_date: str | None = Field(
        default=None,
        description="Optional date ('YYYY-MM-DD'); defaults to today's local date.",
    )
    title: str | None = Field(default=None, description="Optional short title for the entry.")
    auto_analyze: bool = Field(
        default=True,
        description="Run offline NLP analysis immediately after saving.",
    )


class CreateEntryResponse(BaseModel):
    created: bool
    duplicate: bool
    entry: EntryItem
    audit_run_id: int | None = None


class EntriesResponse(BaseModel):
    total: int
    entries: list[EntryItem]


class AuditRunRequest(BaseModel):
    month: str | None = Field(
        default=None,
        description="Optional target month in 'YYYY-MM' format (null audits all pending entries).",
    )
    reanalyze: bool = Field(
        default=False,
        description="If true, re-run NLP inference even on already audited entries.",
    )


class AuditRunResponse(BaseModel):
    audit_run_id: int
    status: str
    engine_mode: str
    model_name: str
    entries_processed: int
    duration_ms: int
    months_covered: list[str]


class AuditHistoryItem(BaseModel):
    id: int
    target_month: str | None
    engine_mode: str
    model_name: str
    status: str
    entries_processed: int
    duration_ms: int | None
    started_at: str
    completed_at: str | None
    error_message: str | None


class AuditHistoryResponse(BaseModel):
    audits: list[AuditHistoryItem]


class TrendPoint(BaseModel):
    date: str
    entry_count: int
    avg_sentiment_score: float
    dominant_emotion: str
    avg_confidence: float


class SentimentBreakdownItem(BaseModel):
    label: str
    count: int
    percentage: float


class EmotionBreakdownItem(BaseModel):
    emotion: str
    count: int
    percentage: float


class ThemeItem(BaseModel):
    theme: str
    count: int
    avg_sentiment_score: float


class TrendsResponse(BaseModel):
    month: str | None
    audited_entries: int
    series: list[TrendPoint]
    sentiment_breakdown: list[SentimentBreakdownItem]
    emotion_breakdown: list[EmotionBreakdownItem]
    top_themes: list[ThemeItem]


class ReportHighlight(BaseModel):
    entry_id: int
    entry_date: str | None
    title: str | None
    sentiment_label: str
    sentiment_score: float
    primary_emotion: str
    excerpt: str


class MonthlyReportResponse(BaseModel):
    month: str
    generated_at: str
    engine_mode: str | None
    total_entries: int
    audited_entries: int
    undated_entries_in_db: int
    overall_sentiment: dict[str, Any]
    trend_direction: str
    sentiment_breakdown: list[SentimentBreakdownItem]
    emotion_breakdown: list[EmotionBreakdownItem]
    top_themes: list[ThemeItem]
    highlights: dict[str, Any]
    reflection_prompts: list[str]
