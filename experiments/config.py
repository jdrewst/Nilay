"""Shared configuration for Nilay's 2-experiment TagLish emotion benchmark."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "experiments"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "outputs"

# 7 core personal-journal emotions aligned with Nilay's NLP schema
EMOTION_LABELS: tuple[str, ...] = (
    "joy",
    "gratitude",
    "calm",
    "stress",
    "anxiety",
    "sadness",
    "frustration",
)

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(EMOTION_LABELS)}


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry for a candidate pretrained transformer."""

    key: str
    display_name: str
    hf_id: str
    language_scope: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "xlm-roberta": ModelSpec(
        key="xlm-roberta",
        display_name="XLM-RoBERTa Base",
        hf_id="xlm-roberta-base",
        language_scope="Multilingual (100 languages incl. Tagalog & English)",
    ),
    "deberta-small": ModelSpec(
        key="deberta-small",
        display_name="DeBERTa-v3 Small",
        hf_id="microsoft/deberta-v3-small",
        language_scope="English-only contrast baseline",
    ),
    "mdeberta-base": ModelSpec(
        key="mdeberta-base",
        display_name="mDeBERTa-v3 Base",
        hf_id="microsoft/mdeberta-v3-base",
        language_scope="Multilingual DeBERTa-v3 (100 languages)",
    ),
    "roberta-tagalog": ModelSpec(
        key="roberta-tagalog",
        display_name="RoBERTa-Tagalog Base",
        hf_id="jcblaise/roberta-tagalog-base",
        language_scope="Filipino / Tagalog (TLUnified)",
    ),
}

DEFAULT_MODEL_KEYS: tuple[str, ...] = tuple(MODEL_REGISTRY.keys())

# TagLish-safe normalization (mirrors src/nlp/preprocess.py so experiments are self-contained on Colab)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
_HORIZ_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_taglish_text(text: str) -> str:
    """Normalize Unicode & whitespace while preserving Tagalog affixes, particles, and punctuation."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    lines = [_HORIZ_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def load_pretrained_tokenizer(model_name_or_path: str):
    """Load a Hugging Face tokenizer reliably across XLM-R, RoBERTa-Tagalog, and DeBERTa-v3.

    DeBERTa-v3 models ship a binary SentencePiece `spm.model` file that can trigger a
    `tiktoken` text-parsing crash (`ValueError: Error parsing line b'\\x0e'`) during fast
    tokenizer conversion. Loading `DebertaV2Tokenizer` directly with `use_fast=False`
    bypasses that conversion path.
    """
    from transformers import AutoTokenizer

    name_lower = str(model_name_or_path).lower()
    if "deberta-v3" in name_lower or "deberta-v2" in name_lower:
        try:
            from transformers import DebertaV2Tokenizer

            return DebertaV2Tokenizer.from_pretrained(model_name_or_path)
        except ImportError:
            pass
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)

    try:
        return AutoTokenizer.from_pretrained(model_name_or_path)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
