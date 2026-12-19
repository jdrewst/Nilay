"""Centralized offline configuration for Nilay."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class NilayConfig:
    """Immutable runtime settings enforcing local-only execution."""

    project_root: Path
    db_path: Path
    model_dir: Path
    mock_nlp: bool
    host: str = "127.0.0.1"
    onnx_max_length: int = 256
    onnx_batch_size: int = 8
    onnx_intra_threads: int = 0  # 0 lets onnxruntime pick optimal CPU count

    @classmethod
    def from_env(cls) -> "NilayConfig":
        db_env = os.environ.get("NILAY_DB_PATH")
        db_path = Path(db_env) if db_env else PROJECT_ROOT / "nilay.db"

        model_env = os.environ.get("NILAY_MODEL_DIR")
        model_dir = (
            Path(model_env)
            if model_env
            else PROJECT_ROOT / "models" / "roberta-tagalog-base-int8"
        )

        mock_nlp = _parse_bool(os.environ.get("NILAY_MOCK_NLP"), default=False)
        max_len = int(os.environ.get("NILAY_ONNX_MAX_LENGTH", "256"))
        batch_size = int(os.environ.get("NILAY_ONNX_BATCH_SIZE", "8"))
        intra_threads = int(os.environ.get("NILAY_ONNX_THREADS", "0"))

        return cls(
            project_root=PROJECT_ROOT,
            db_path=db_path.resolve(),
            model_dir=model_dir.resolve(),
            mock_nlp=mock_nlp,
            host="127.0.0.1",
            onnx_max_length=max(32, min(max_len, 512)),
            onnx_batch_size=max(1, min(batch_size, 64)),
            onnx_intra_threads=max(0, intra_threads),
        )


def enforce_offline_env() -> None:
    """Force Hugging Face / Transformers libraries into strict offline mode."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
