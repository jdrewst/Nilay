"""Unit tests for TagLish-safe preprocessing, theme extraction, and NLP engine factory."""

from __future__ import annotations

from pathlib import Path

from src.config import NilayConfig
from src.nlp import (
    MockTagLishAnalyzer,
    OnnxXlmRobertaAnalyzer,
    create_analyzer,
    extract_batch_keywords,
    normalize_taglish_text,
    tokenize_taglish,
)


def test_taglish_preprocessing_preserves_particles_affixes_and_punctuation() -> None:
    raw = "  Sobrang   nakaka-stress   naman pala kasi araw-araw lang ganito?! Pero nagpapasalamat pa rin!  "
    cleaned = normalize_taglish_text(raw)

    assert cleaned == "Sobrang nakaka-stress naman pala kasi araw-araw lang ganito?! Pero nagpapasalamat pa rin!"
    tokens = tokenize_taglish(cleaned)
    for expected in (
        "nakaka-stress",
        "naman",
        "pala",
        "kasi",
        "araw-araw",
        "lang",
        "nagpapasalamat",
    ):
        assert expected in tokens


def test_theme_extraction_keeps_taglish_morphology_without_stemming() -> None:
    texts = [
        "Sobrang nakaka-stress yung overtime at deadline sa trabaho.",
        "Pagod sa overtime ulit pero nagpapasalamat sa supportive teammates sa trabaho.",
        "Quiet Sunday kasama ang pamilya, nakapahinga mula sa deadline at trabaho.",
    ]
    batch_kw = extract_batch_keywords(texts, top_k=5)
    assert len(batch_kw) == 3
    all_kw = {kw for kws in batch_kw for kw in kws}
    # Affixed & hyphenated TagLish forms remain intact (not stemmed to broken roots)
    assert any("trabaho" in kw for kw in all_kw)
    assert any("deadline" in kw or "overtime" in kw or "nakaka-stress" in kw for kw in all_kw)


def test_mock_analyzer_determinism_and_mixed_emotions() -> None:
    analyzer = MockTagLishAnalyzer()
    assert analyzer.is_ready() is True

    entries = [
        "Sobrang masaya at nagpapasalamat ako sa pamilya ko today! Ang gaan ng loob ko.",
        "Grabe yung traffic at overtime, sobrang nakaka-stress at nakakainis talaga!",
        "Sobrang pagod at stressed sa deadline, pero nagpapasalamat at proud pa rin ako sa supportive team!",
    ]
    first = analyzer.analyze_batch(entries)
    second = analyzer.analyze_batch(entries)

    assert first == second  # Strictly deterministic
    assert first[0].sentiment_label == "positive"
    assert first[0].sentiment_score > 0.2
    assert first[1].sentiment_label == "negative"
    assert first[1].sentiment_score < -0.2
    assert first[2].primary_emotion == "mixed" or first[2].emotion_scores["mixed"] > 0.1
    for res in first:
        assert 0.0 <= res.confidence <= 1.0
        assert abs(sum(res.emotion_scores.values()) - 1.0) < 0.02


def test_create_analyzer_factory_modes(tmp_path: Path) -> None:
    mock_cfg = NilayConfig(
        project_root=tmp_path,
        db_path=tmp_path / "a.db",
        model_dir=tmp_path / "models",
        mock_nlp=True,
    )
    assert isinstance(create_analyzer(mock_cfg), MockTagLishAnalyzer)

    onnx_cfg = NilayConfig(
        project_root=tmp_path,
        db_path=tmp_path / "b.db",
        model_dir=tmp_path / "missing_model_dir",
        mock_nlp=False,
    )
    onnx_engine = create_analyzer(onnx_cfg)
    assert isinstance(onnx_engine, OnnxXlmRobertaAnalyzer)
    assert onnx_engine.is_ready() is False
