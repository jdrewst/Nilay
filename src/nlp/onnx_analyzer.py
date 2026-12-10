"""Offline INT8-quantized xlm-roberta-base inference engine via ONNX Runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import enforce_offline_env
from src.nlp.engine import AnalysisResult, BaseAnalyzer
from src.nlp.mock_analyzer import score_taglish_emotions
from src.nlp.preprocess import normalize_taglish_text
from src.nlp.themes import extract_batch_keywords


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class OnnxXlmRobertaAnalyzer(BaseAnalyzer):
    """Strictly offline CPU inference engine using onnxruntime + local tokenizer.json."""

    engine_mode = "onnx_int8"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_length: int = 256,
        batch_size: int = 8,
        intra_threads: int = 0,
    ) -> None:
        enforce_offline_env()
        self.model_dir = Path(model_dir).resolve()
        self.max_length = max_length
        self.batch_size = batch_size
        self.intra_threads = intra_threads
        self.model_name = self.model_dir.name or "xlm-roberta-base-int8"

        self._session = None
        self._tokenizer = None
        self._id2label: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
        self._input_names: set[str] = set()

    def _resolve_model_file(self) -> Path | None:
        for candidate in ("model_quantized.onnx", "model.onnx"):
            path = self.model_dir / candidate
            if path.is_file():
                return path
        return None

    def is_ready(self) -> bool:
        model_file = self._resolve_model_file()
        tokenizer_file = self.model_dir / "tokenizer.json"
        return model_file is not None and tokenizer_file.is_file()

    def _load(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return

        model_file = self._resolve_model_file()
        tokenizer_file = self.model_dir / "tokenizer.json"
        if not model_file or not tokenizer_file.is_file():
            raise RuntimeError(
                f"Offline ONNX model artifacts not found in '{self.model_dir}'. "
                "Run `python scripts/export_onnx.py` once to export and INT8-quantize "
                "xlm-roberta-base, or set NILAY_MOCK_NLP=1 for mock mode."
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        # Load tokenizer strictly from local file (zero network access)
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        tokenizer.enable_truncation(max_length=self.max_length)
        pad_id = tokenizer.token_to_id("<pad>") or 1
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        # Read local Hugging Face config.json for label mappings
        config_file = self.model_dir / "config.json"
        if config_file.is_file():
            cfg_data = json.loads(config_file.read_text(encoding="utf-8"))
            raw_id2label = cfg_data.get("id2label") or {}
            if raw_id2label:
                self._id2label = {int(k): str(v).lower() for k, v in raw_id2label.items()}

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.intra_threads > 0:
            opts.intra_op_num_threads = self.intra_threads

        session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {inp.name for inp in session.get_inputs()}

    def _map_sentiment(self, probs: np.ndarray) -> tuple[str, float, float]:
        """Map ONNX logits softmax vector to (sentiment_label, sentiment_score, confidence)."""
        num_classes = len(probs)
        labels = [self._id2label.get(i, f"label_{i}") for i in range(num_classes)]

        # Standard 3-class sentiment head (negative / neutral / positive)
        pos_idx = next((i for i, lbl in enumerate(labels) if "pos" in lbl or lbl == "label_2"), None)
        neg_idx = next((i for i, lbl in enumerate(labels) if "neg" in lbl or lbl == "label_0"), None)
        neu_idx = next((i for i, lbl in enumerate(labels) if "neu" in lbl or lbl == "label_1"), None)

        if pos_idx is not None and neg_idx is not None:
            p_pos = float(probs[pos_idx])
            p_neg = float(probs[neg_idx])
            p_neu = float(probs[neu_idx]) if neu_idx is not None else max(0.0, 1.0 - p_pos - p_neg)
            score = round(max(-1.0, min(1.0, p_pos - p_neg)), 4)
            best_idx = int(np.argmax(probs))
            if best_idx == pos_idx:
                label = "positive"
            elif best_idx == neg_idx:
                label = "negative"
            else:
                label = "neutral"
            confidence = round(max(p_pos, p_neg, p_neu), 4)
            return label, score, confidence

        # Binary fallback
        if num_classes == 2:
            p_neg, p_pos = float(probs[0]), float(probs[1])
            score = round(p_pos - p_neg, 4)
            label = "positive" if score >= 0.1 else ("negative" if score <= -0.1 else "neutral")
            return label, score, round(max(p_pos, p_neg), 4)

        best_idx = int(np.argmax(probs))
        return "neutral", 0.0, round(float(probs[best_idx]), 4)

    def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        if not texts:
            return []

        self._load()
        assert self._session is not None and self._tokenizer is not None

        normalized_texts = [normalize_taglish_text(t) for t in texts]
        batch_keywords = extract_batch_keywords(normalized_texts, top_k=5)
        results: list[AnalysisResult] = []

        for start in range(0, len(normalized_texts), self.batch_size):
            chunk = normalized_texts[start : start + self.batch_size]
            chunk_kw = batch_keywords[start : start + self.batch_size]

            encodings = self._tokenizer.encode_batch(chunk)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, feeds)
            logits = np.asarray(outputs[0], dtype=np.float32)
            probs_batch = _softmax(logits)

            for text, probs, keywords in zip(chunk, probs_batch, chunk_kw):
                sentiment_label, sentiment_score, confidence = self._map_sentiment(probs)
                # Blend ONNX polarity with TagLish lexical emotion cues for granular emotion breakdown
                emo_probs, _ = score_taglish_emotions(text)
                if sentiment_label == "positive":
                    emo_probs["joy"] = round(emo_probs["joy"] + 0.12, 4)
                    emo_probs["gratitude"] = round(emo_probs["gratitude"] + 0.08, 4)
                elif sentiment_label == "negative":
                    emo_probs["stress"] = round(emo_probs["stress"] + 0.10, 4)
                    emo_probs["sadness"] = round(emo_probs["sadness"] + 0.08, 4)
                total = sum(emo_probs.values()) or 1.0
                emo_probs = {k: round(v / total, 4) for k, v in emo_probs.items()}
                primary_emotion = max(emo_probs, key=emo_probs.get)

                results.append(
                    AnalysisResult(
                        sentiment_label=sentiment_label,
                        sentiment_score=sentiment_score,
                        primary_emotion=primary_emotion,
                        emotion_scores=emo_probs,
                        confidence=confidence,
                        keywords=keywords,
                    )
                )

        return results
