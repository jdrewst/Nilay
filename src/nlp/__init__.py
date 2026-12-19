"""TagLish-safe NLP package (preprocessing, themes, INT8 ONNX & mock engines)."""

from src.nlp.engine import AnalysisResult, BaseAnalyzer, EMOTION_LABELS, create_analyzer
from src.nlp.mock_analyzer import MockTagLishAnalyzer
from src.nlp.onnx_analyzer import OnnxRobertaTagalogAnalyzer, OnnxXlmRobertaAnalyzer
from src.nlp.preprocess import count_words, normalize_taglish_text, tokenize_taglish
from src.nlp.themes import extract_batch_keywords, extract_entry_keywords

__all__ = [
    "AnalysisResult",
    "BaseAnalyzer",
    "EMOTION_LABELS",
    "MockTagLishAnalyzer",
    "OnnxRobertaTagalogAnalyzer",
    "OnnxXlmRobertaAnalyzer",
    "count_words",
    "create_analyzer",
    "extract_batch_keywords",
    "extract_entry_keywords",
    "normalize_taglish_text",
    "tokenize_taglish",
]
