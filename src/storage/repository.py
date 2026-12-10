"""Repository layer for SQLite CRUD, deduplication, audit runs, and trend queries."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from src.ingestion.models import ParsedEntry
from src.storage.database import Database


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class JournalRepository:
    """High-level data access layer over nilay.db."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Entries & Deduplication
    # ------------------------------------------------------------------

    def insert_entries(self, entries: list[ParsedEntry]) -> dict[str, Any]:
        """Insert parsed entries with deterministic deduplication by content_hash."""
        now = _utc_now_iso()
        inserted = 0
        duplicates = 0
        undated = 0
        months_affected: set[str] = set()

        with self.db.session() as conn:
            for entry in entries:
                if entry.entry_date is None:
                    undated += 1
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO entries (
                        entry_date, entry_month, date_source, title,
                        raw_text, normalized_text, word_count,
                        source_filename, source_format, content_hash, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.entry_date,
                        entry.entry_month,
                        entry.date_source,
                        entry.title,
                        entry.raw_text,
                        entry.normalized_text,
                        entry.word_count,
                        entry.source_filename,
                        entry.source_format,
                        entry.content_hash,
                        now,
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                    months_affected.add(entry.entry_month)
                else:
                    duplicates += 1

        return {
            "entries_inserted": inserted,
            "duplicates_skipped": duplicates,
            "undated_count": undated,
            "months_affected": sorted(months_affected),
        }

    def get_counts(self) -> dict[str, int]:
        with self.db.session() as conn:
            total = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
            audited = conn.execute(
                "SELECT COUNT(*) FROM latest_entry_analyses"
            ).fetchone()[0]
            runs = conn.execute("SELECT COUNT(*) FROM audit_runs").fetchone()[0]
        return {
            "total_entries": int(total),
            "audited_entries": int(audited),
            "audit_runs": int(runs),
        }

    def list_months(self) -> list[dict[str, Any]]:
        query = """
            SELECT
                e.entry_month AS month,
                COUNT(e.id) AS entry_count,
                COUNT(la.id) AS audited_count
            FROM entries e
            LEFT JOIN latest_entry_analyses la ON la.entry_id = e.id
            GROUP BY e.entry_month
            ORDER BY CASE WHEN e.entry_month = 'undated' THEN 1 ELSE 0 END, e.entry_month DESC
        """
        with self.db.session() as conn:
            rows = conn.execute(query).fetchall()
        return [
            {
                "month": row["month"],
                "entry_count": int(row["entry_count"]),
                "audited_count": int(row["audited_count"]),
            }
            for row in rows
        ]

    def _row_to_entry_dict(self, row: Any) -> dict[str, Any]:
        analysis = None
        if row["sentiment_label"] is not None:
            analysis = {
                "audit_run_id": int(row["audit_run_id"]),
                "sentiment_label": row["sentiment_label"],
                "sentiment_score": float(row["sentiment_score"]),
                "primary_emotion": row["primary_emotion"],
                "emotion_scores": json.loads(row["emotion_scores_json"]),
                "confidence": float(row["confidence"]),
                "keywords": json.loads(row["keywords_json"]),
                "analyzed_at": row["analyzed_at"],
            }
        return {
            "id": int(row["id"]),
            "entry_date": row["entry_date"],
            "entry_month": row["entry_month"],
            "date_source": row["date_source"],
            "title": row["title"],
            "raw_text": row["raw_text"],
            "normalized_text": row["normalized_text"],
            "word_count": int(row["word_count"]),
            "source_filename": row["source_filename"],
            "source_format": row["source_format"],
            "ingested_at": row["ingested_at"],
            "analysis": analysis,
        }

    def get_entry_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        sql = """
            SELECT
                e.*,
                la.audit_run_id,
                la.sentiment_label,
                la.sentiment_score,
                la.primary_emotion,
                la.emotion_scores_json,
                la.confidence,
                la.keywords_json,
                la.analyzed_at
            FROM entries e
            LEFT JOIN latest_entry_analyses la ON la.entry_id = e.id
            WHERE e.content_hash = ?
            LIMIT 1
        """
        with self.db.session() as conn:
            row = conn.execute(sql, (content_hash,)).fetchone()
        return self._row_to_entry_dict(row) if row else None

    def get_entry_by_id(self, entry_id: int) -> dict[str, Any] | None:
        sql = """
            SELECT
                e.*,
                la.audit_run_id,
                la.sentiment_label,
                la.sentiment_score,
                la.primary_emotion,
                la.emotion_scores_json,
                la.confidence,
                la.keywords_json,
                la.analyzed_at
            FROM entries e
            LEFT JOIN latest_entry_analyses la ON la.entry_id = e.id
            WHERE e.id = ?
            LIMIT 1
        """
        with self.db.session() as conn:
            row = conn.execute(sql, (entry_id,)).fetchone()
        return self._row_to_entry_dict(row) if row else None

    def list_entries(
        self,
        month: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        where_sql = ""
        params: list[Any] = []
        if month:
            where_sql = "WHERE e.entry_month = ?"
            params.append(month)

        count_sql = f"SELECT COUNT(*) FROM entries e {where_sql}"
        data_sql = f"""
            SELECT
                e.*,
                la.audit_run_id,
                la.sentiment_label,
                la.sentiment_score,
                la.primary_emotion,
                la.emotion_scores_json,
                la.confidence,
                la.keywords_json,
                la.analyzed_at
            FROM entries e
            LEFT JOIN latest_entry_analyses la ON la.entry_id = e.id
            {where_sql}
            ORDER BY
                CASE WHEN e.entry_date IS NULL THEN 1 ELSE 0 END,
                e.entry_date ASC,
                e.id ASC
            LIMIT ? OFFSET ?
        """
        with self.db.session() as conn:
            total = int(conn.execute(count_sql, params).fetchone()[0])
            rows = conn.execute(data_sql, [*params, limit, offset]).fetchall()

        items = [self._row_to_entry_dict(row) for row in rows]
        return {"total": total, "entries": items}

    def get_entries_for_audit(
        self,
        month: str | None = None,
        reanalyze: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch entries needing NLP analysis for a batch audit run."""
        conditions: list[str] = []
        params: list[Any] = []
        if month:
            conditions.append("e.entry_month = ?")
            params.append(month)
        if not reanalyze:
            conditions.append("la.id IS NULL")

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"""
            SELECT e.id, e.entry_date, e.entry_month, e.title, e.raw_text, e.normalized_text
            FROM entries e
            LEFT JOIN latest_entry_analyses la ON la.entry_id = e.id
            {where_sql}
            ORDER BY CASE WHEN e.entry_date IS NULL THEN 1 ELSE 0 END, e.entry_date ASC, e.id ASC
        """
        with self.db.session() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Audit Runs & Analysis Results
    # ------------------------------------------------------------------

    def start_audit_run(
        self,
        *,
        target_month: str | None,
        engine_mode: str,
        model_name: str,
    ) -> int:
        now = _utc_now_iso()
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_runs (
                    target_month, engine_mode, model_name, status,
                    entries_processed, started_at
                ) VALUES (?, ?, ?, 'running', 0, ?)
                """,
                (target_month, engine_mode, model_name, now),
            )
            return int(cur.lastrowid)

    def save_entry_analyses(
        self,
        audit_run_id: int,
        analyses: list[dict[str, Any]],
    ) -> None:
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO entry_analyses (
                    entry_id, audit_run_id, sentiment_label, sentiment_score,
                    primary_emotion, emotion_scores_json, confidence,
                    keywords_json, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item["entry_id"],
                        audit_run_id,
                        item["sentiment_label"],
                        float(item["sentiment_score"]),
                        item["primary_emotion"],
                        json.dumps(item["emotion_scores"], ensure_ascii=False),
                        float(item["confidence"]),
                        json.dumps(item["keywords"], ensure_ascii=False),
                        now,
                    )
                    for item in analyses
                ],
            )

    def complete_audit_run(
        self,
        audit_run_id: int,
        *,
        entries_processed: int,
        duration_ms: int,
        summary: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now_iso()
        summary_str = json.dumps(summary, ensure_ascii=False) if summary is not None else None
        with self.db.session() as conn:
            conn.execute(
                """
                UPDATE audit_runs
                SET status = 'completed',
                    entries_processed = ?,
                    duration_ms = ?,
                    summary_json = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (entries_processed, duration_ms, summary_str, now, audit_run_id),
            )

    def fail_audit_run(
        self,
        audit_run_id: int,
        *,
        duration_ms: int,
        error_message: str,
    ) -> None:
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                UPDATE audit_runs
                SET status = 'failed',
                    duration_ms = ?,
                    error_message = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (duration_ms, error_message, now, audit_run_id),
            )

    def list_audit_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT id, target_month, engine_mode, model_name, status,
                       entries_processed, duration_ms, started_at, completed_at, error_message
                FROM audit_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Trends & Monthly Assessment Queries
    # ------------------------------------------------------------------

    def _fetch_analyzed_rows(self, month: str | None = None) -> list[dict[str, Any]]:
        where_sql = "WHERE e.entry_month = ?" if month else ""
        params = [month] if month else []
        sql = f"""
            SELECT
                e.id,
                e.entry_date,
                e.entry_month,
                e.title,
                e.raw_text,
                e.normalized_text,
                e.word_count,
                la.sentiment_label,
                la.sentiment_score,
                la.primary_emotion,
                la.emotion_scores_json,
                la.confidence,
                la.keywords_json,
                ar.engine_mode,
                ar.model_name
            FROM entries e
            INNER JOIN latest_entry_analyses la ON la.entry_id = e.id
            INNER JOIN audit_runs ar ON ar.id = la.audit_run_id
            {where_sql}
            ORDER BY
                CASE WHEN e.entry_date IS NULL THEN 1 ELSE 0 END,
                e.entry_date ASC,
                e.id ASC
        """
        with self.db.session() as conn:
            rows = conn.execute(sql, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["emotion_scores"] = json.loads(item.pop("emotion_scores_json"))
            item["keywords"] = json.loads(item.pop("keywords_json"))
            result.append(item)
        return result

    def get_trends(self, month: str | None = None) -> dict[str, Any]:
        """Compute chronological daily trend series, sentiment/emotion breakdowns, and top TagLish themes."""
        rows = self._fetch_analyzed_rows(month=month)
        total = len(rows)

        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sentiment_counts: Counter[str] = Counter()
        emotion_counts: Counter[str] = Counter()
        theme_scores: dict[str, list[float]] = defaultdict(list)

        for row in rows:
            sentiment_counts[row["sentiment_label"]] += 1
            emotion_counts[row["primary_emotion"]] += 1
            if row["entry_date"]:
                by_date[row["entry_date"]].append(row)
            for kw in row["keywords"]:
                theme_scores[kw].append(float(row["sentiment_score"]))

        series: list[dict[str, Any]] = []
        for dt in sorted(by_date.keys()):
            day_rows = by_date[dt]
            avg_score = sum(float(r["sentiment_score"]) for r in day_rows) / len(day_rows)
            avg_conf = sum(float(r["confidence"]) for r in day_rows) / len(day_rows)
            dom_emotion = Counter(r["primary_emotion"] for r in day_rows).most_common(1)[0][0]
            series.append(
                {
                    "date": dt,
                    "entry_count": len(day_rows),
                    "avg_sentiment_score": round(avg_score, 4),
                    "dominant_emotion": dom_emotion,
                    "avg_confidence": round(avg_conf, 4),
                }
            )

        sentiment_breakdown = []
        for label in ("positive", "neutral", "negative"):
            cnt = sentiment_counts.get(label, 0)
            pct = round((cnt / total) * 100.0, 1) if total else 0.0
            sentiment_breakdown.append({"label": label, "count": cnt, "percentage": pct})

        emotion_breakdown = [
            {
                "emotion": emo,
                "count": cnt,
                "percentage": round((cnt / total) * 100.0, 1) if total else 0.0,
            }
            for emo, cnt in emotion_counts.most_common()
        ]

        top_themes = sorted(
            (
                {
                    "theme": term,
                    "count": len(scores),
                    "avg_sentiment_score": round(sum(scores) / len(scores), 4),
                }
                for term, scores in theme_scores.items()
            ),
            key=lambda x: (-x["count"], -abs(x["avg_sentiment_score"]), x["theme"]),
        )[:15]

        return {
            "month": month,
            "audited_entries": total,
            "series": series,
            "sentiment_breakdown": sentiment_breakdown,
            "emotion_breakdown": emotion_breakdown,
            "top_themes": top_themes,
        }

    def get_monthly_report(self, month: str) -> dict[str, Any]:
        """Build a structured, printable monthly assessment summary for YYYY-MM."""
        with self.db.session() as conn:
            total_in_month = int(
                conn.execute(
                    "SELECT COUNT(*) FROM entries WHERE entry_month = ?", (month,)
                ).fetchone()[0]
            )
            undated_total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM entries WHERE entry_month = 'undated'"
                ).fetchone()[0]
            )

        rows = self._fetch_analyzed_rows(month=month)
        trends = self.get_trends(month=month)
        audited_count = len(rows)

        if audited_count == 0:
            return {
                "month": month,
                "generated_at": _utc_now_iso(),
                "engine_mode": None,
                "total_entries": total_in_month,
                "audited_entries": 0,
                "undated_entries_in_db": undated_total,
                "overall_sentiment": {
                    "label": "neutral",
                    "avg_score": 0.0,
                    "volatility_std": 0.0,
                },
                "trend_direction": "insufficient_data",
                "sentiment_breakdown": trends["sentiment_breakdown"],
                "emotion_breakdown": [],
                "top_themes": [],
                "highlights": {
                    "brightest_entry": None,
                    "most_challenging_entry": None,
                    "mixed_emotion_entries": [],
                },
                "reflection_prompts": [
                    "Run a batch audit on this month's entries to generate your offline reflection summary."
                ],
            }

        scores = [float(r["sentiment_score"]) for r in rows]
        avg_score = sum(scores) / audited_count
        variance = sum((s - avg_score) ** 2 for s in scores) / audited_count
        std_dev = math.sqrt(variance)

        if avg_score >= 0.15:
            overall_label = "positive"
        elif avg_score <= -0.15:
            overall_label = "negative"
        else:
            overall_label = "neutral"

        # Compare first half vs second half of the month to estimate trend direction
        if audited_count < 4:
            trend_direction = "insufficient_data"
        else:
            mid = audited_count // 2
            first_half_avg = sum(scores[:mid]) / mid
            second_half_avg = sum(scores[mid:]) / (audited_count - mid)
            delta = second_half_avg - first_half_avg
            if delta >= 0.12:
                trend_direction = "improving"
            elif delta <= -0.12:
                trend_direction = "declining"
            else:
                trend_direction = "stable"

        def _make_highlight(row: dict[str, Any]) -> dict[str, Any]:
            snippet = row["raw_text"].strip().replace("\n", " ")
            if len(snippet) > 180:
                snippet = snippet[:177].rstrip() + "..."
            return {
                "entry_id": int(row["id"]),
                "entry_date": row["entry_date"],
                "title": row["title"],
                "sentiment_label": row["sentiment_label"],
                "sentiment_score": round(float(row["sentiment_score"]), 4),
                "primary_emotion": row["primary_emotion"],
                "excerpt": snippet,
            }

        brightest = max(rows, key=lambda r: float(r["sentiment_score"]))
        challenging = min(rows, key=lambda r: float(r["sentiment_score"]))
        mixed_rows = [
            r
            for r in rows
            if r["primary_emotion"] == "mixed"
            or (
                abs(float(r["sentiment_score"])) < 0.25
                and max(r["emotion_scores"].values(), default=0.0) < 0.55
            )
        ][:3]

        dominant_emotion = (
            trends["emotion_breakdown"][0]["emotion"]
            if trends["emotion_breakdown"]
            else "calm"
        )
        top_theme_names = [t["theme"] for t in trends["top_themes"][:3]]
        prompts = _generate_offline_reflection_prompts(
            overall_label=overall_label,
            trend_direction=trend_direction,
            dominant_emotion=dominant_emotion,
            top_themes=top_theme_names,
            volatility_std=std_dev,
        )

        engine_mode = rows[-1].get("engine_mode")

        return {
            "month": month,
            "generated_at": _utc_now_iso(),
            "engine_mode": engine_mode,
            "total_entries": total_in_month,
            "audited_entries": audited_count,
            "undated_entries_in_db": undated_total,
            "overall_sentiment": {
                "label": overall_label,
                "avg_score": round(avg_score, 4),
                "volatility_std": round(std_dev, 4),
            },
            "trend_direction": trend_direction,
            "sentiment_breakdown": trends["sentiment_breakdown"],
            "emotion_breakdown": trends["emotion_breakdown"],
            "top_themes": trends["top_themes"][:10],
            "highlights": {
                "brightest_entry": _make_highlight(brightest),
                "most_challenging_entry": _make_highlight(challenging),
                "mixed_emotion_entries": [_make_highlight(r) for r in mixed_rows],
            },
            "reflection_prompts": prompts,
        }


def _generate_offline_reflection_prompts(
    *,
    overall_label: str,
    trend_direction: str,
    dominant_emotion: str,
    top_themes: list[str],
    volatility_std: float,
) -> list[str]:
    """Generate grounded, rule-based reflection prompts 100% offline."""
    prompts: list[str] = []

    if top_themes:
        joined = ", ".join(f"'{t}'" for t in top_themes)
        prompts.append(
            f"Recurring themes this month included {joined}. Which of these gave you energy, and which quietly drained you?"
        )

    if trend_direction == "improving":
        prompts.append(
            "Your emotional tone trended upward in the second half of the month. What specific habits, boundaries, or small wins helped shift your momentum?"
        )
    elif trend_direction == "declining":
        prompts.append(
            "Emotional load appeared heavier toward the end of the month. What is one commitment or stressor you can pause or simplify next month?"
        )
    else:
        prompts.append(
            "Your overall emotional baseline stayed fairly steady this month. What moments stood out as worth remembering or carrying forward?"
        )

    if volatility_std >= 0.45:
        prompts.append(
            "There were notable emotional swings across your entries. Notice what helped you recover after the heaviest days."
        )
    elif dominant_emotion in {"stress", "anxiety", "frustration", "sadness"}:
        prompts.append(
            f"'{dominant_emotion.title()}' appeared frequently in your reflections. What kind of rest or support would help you feel more grounded?"
        )
    elif overall_label == "positive":
        prompts.append(
            f"'{dominant_emotion.title()}' stood out as your leading emotional signal. How can you protect the routines that sustained it?"
        )
    else:
        prompts.append(
            "Many entries held mixed or nuanced feelings. Which unspoken thought from this month deserves a gentler second look?"
        )

    return prompts
