"""Local SQLite database manager for Nilay (WAL mode, foreign keys enforced)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_date      TEXT,
    entry_month     TEXT NOT NULL,
    date_source     TEXT NOT NULL,
    title           TEXT,
    raw_text        TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    word_count      INTEGER NOT NULL,
    source_filename TEXT NOT NULL,
    source_format   TEXT NOT NULL,
    content_hash    TEXT NOT NULL UNIQUE,
    ingested_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entries_date  ON entries(entry_date);
CREATE INDEX IF NOT EXISTS idx_entries_month ON entries(entry_month);

CREATE TABLE IF NOT EXISTS audit_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    target_month      TEXT,
    engine_mode       TEXT NOT NULL,
    model_name        TEXT NOT NULL,
    status            TEXT NOT NULL,
    entries_processed INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER,
    summary_json      TEXT,
    started_at        TEXT NOT NULL,
    completed_at      TEXT,
    error_message     TEXT
);

CREATE TABLE IF NOT EXISTS entry_analyses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id            INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    audit_run_id        INTEGER NOT NULL REFERENCES audit_runs(id) ON DELETE CASCADE,
    sentiment_label     TEXT NOT NULL,
    sentiment_score     REAL NOT NULL,
    primary_emotion     TEXT NOT NULL,
    emotion_scores_json TEXT NOT NULL,
    confidence          REAL NOT NULL,
    keywords_json       TEXT NOT NULL,
    analyzed_at         TEXT NOT NULL,
    UNIQUE(entry_id, audit_run_id)
);

CREATE INDEX IF NOT EXISTS idx_analyses_entry ON entry_analyses(entry_id);
CREATE INDEX IF NOT EXISTS idx_analyses_run   ON entry_analyses(audit_run_id);

CREATE VIEW IF NOT EXISTS latest_entry_analyses AS
SELECT ea.*
FROM entry_analyses ea
INNER JOIN (
    SELECT entry_id, MAX(audit_run_id) AS max_run_id
    FROM entry_analyses
    GROUP BY entry_id
) latest
    ON ea.entry_id = latest.entry_id
   AND ea.audit_run_id = latest.max_run_id;
"""


class Database:
    """Thin wrapper around a local SQLite database file."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)
