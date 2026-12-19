"""Shared pytest fixtures for Nilay (isolated temp SQLite DB & NILAY_MOCK_NLP=1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import NilayConfig
from src.storage.database import Database
from src.storage.repository import JournalRepository

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JOURNAL_PATH = PROJECT_ROOT / "data" / "sample_taglish_journals.md"


@pytest.fixture()
def mock_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NilayConfig:
    db_file = tmp_path / "test_nilay.db"
    model_dir = tmp_path / "models" / "roberta-tagalog-base-int8"
    monkeypatch.setenv("NILAY_MOCK_NLP", "1")
    monkeypatch.setenv("NILAY_DB_PATH", str(db_file))
    monkeypatch.setenv("NILAY_MODEL_DIR", str(model_dir))
    return NilayConfig.from_env()


@pytest.fixture()
def repo(mock_config: NilayConfig) -> JournalRepository:
    db = Database(mock_config.db_path)
    return JournalRepository(db)


@pytest.fixture()
def api_client(mock_config: NilayConfig) -> TestClient:
    app = create_app(config=mock_config)
    with TestClient(app) as client:
        yield client
