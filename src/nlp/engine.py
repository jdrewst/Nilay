"""Abstract NLP analyzer interface and engine factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.config import NilayConfig, enforce_offline_env

EMOTION_LABELS: tuple[str, ...] = (
    "joy",
    "gratitude",
    "calm",
    "anxiety",
    "stress",
    "sadness",
    "frustration",
    "mixed",
)


@dataclass(frozen=True)
class AnalysisResult:
    """Standardized per-entry inference output."""

    sentiment_label: str  # 'positive' | 'neutral' | 'negative'
    sentiment_score: float  # Continuous polarity in [-1.0, 1.0]
    primary_emotion: str  # One of EMOTION_LABELS
    emotion_scores: dict[str, float]
    confidence: float  # [0.0, 1.0]
    keywords: list[str]


class BaseAnalyzer(ABC):
    """Contract implemented by both MockTagLishAnalyzer and OnnxRobertaTagalogAnalyzer."""

    engine_mode: str = "unknown"
    model_name: str = "unknown"

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True if the engine is ready to run offline inference."""

    @abstractmethod
    def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Analyze a batch of TagLish journal entries."""

    def analyze_one(self, text: str) -> AnalysisResult:
        return self.analyze_batch([text])[0]


def create_analyzer(config: NilayConfig | None = None) -> BaseAnalyzer:
    """Instantiate the configured offline NLP analyzer.

    When NILAY_MOCK_NLP=1 (config.mock_nlp is True), returns the lightweight
    deterministic MockTagLishAnalyzer so the pipeline & UI work without weights.
    Otherwise returns OnnxRobertaTagalogAnalyzer pointing at local INT8 ONNX artifacts.
    """
    enforce_offline_env()
    cfg = config or NilayConfig.from_env()
    if cfg.mock_nlp:
        from src.nlp.mock_analyzer import MockTagLishAnalyzer

        return MockTagLishAnalyzer()

    from src.nlp.onnx_analyzer import OnnxRobertaTagalogAnalyzer

    return OnnxRobertaTagalogAnalyzer(
        model_dir=cfg.model_dir,
        max_length=cfg.onnx_max_length,
        batch_size=cfg.onnx_batch_size,
        intra_threads=cfg.onnx_intra_threads,
    )
