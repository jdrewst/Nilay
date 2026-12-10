"""Lightweight deterministic TagLish-aware mock/stub NLP analyzer (NILAY_MOCK_NLP=1).

Allows end-to-end testing of ingestion, SQLite storage, batch auditing, trend charts,
and monthly reports immediately without downloading xlm-roberta-base model weights.
"""

from __future__ import annotations

import math

from src.nlp.engine import AnalysisResult, BaseAnalyzer
from src.nlp.preprocess import normalize_taglish_text, tokenize_taglish
from src.nlp.themes import extract_batch_keywords

# Curated TagLish emotion lexicons preserving Tagalog affixes & code-switching
_EMOTION_LEXICON: dict[str, set[str]] = {
    "joy": {
        "masaya",
        "saya",
        "tuwa",
        "natutuwa",
        "nakakatuwa",
        "kilig",
        "excited",
        "happy",
        "proud",
        "win",
        "wins",
        "panalo",
        "celebrate",
        "sulit",
        "ganda",
        "ang-ganda",
        "tawa",
        "natawa",
        "fulfilled",
        "accomplished",
        "breakthrough",
        "approved",
        "promoted",
        "good",
        "great",
        "awesome",
        "love",
        "loved",
    },
    "gratitude": {
        "salamat",
        "nagpapasalamat",
        "pasasalamat",
        "grateful",
        "thankful",
        "blessed",
        "appreciate",
        "appreciated",
        "buti",
        "mabuti",
        "swerte",
        "comforting",
        "warmth",
        "supportive",
        "kasama",
        "pamilya",
        "alaga",
    },
    "calm": {
        "kalma",
        "kalmado",
        "pahinga",
        "nakapahinga",
        "relax",
        "relaxed",
        "peaceful",
        "payapa",
        "quiet",
        "tahimik",
        "relieved",
        "relief",
        "gaan",
        "magaan",
        "gumaan",
        "steady",
        "grounded",
        "breathe",
        "huminga",
        "slow",
        "recharge",
        "okay",
        "ayos",
    },
    "stress": {
        "pagod",
        "nakakapagod",
        "napagod",
        "stress",
        "stressed",
        "nakaka-stress",
        "nakakastress",
        "overwhelmed",
        "burnout",
        "burned",
        "overtime",
        "deadline",
        "deadlines",
        "tambak",
        "sabay-sabay",
        "puyat",
        "napuyat",
        "traffic",
        "trapik",
        "drained",
        "exhausted",
        "hectic",
        "pressure",
        "pressured",
        "ngarag",
        "hagardo",
    },
    "anxiety": {
        "kaba",
        "kinakabahan",
        "kabado",
        "takot",
        "natatakot",
        "anxious",
        "anxiety",
        "worried",
        "worry",
        "overthink",
        "overthinking",
        "nag-ooverthink",
        "nervous",
        "uncertain",
        "unsure",
        "duda",
        "alanganin",
        "panic",
        "restless",
        "bothered",
    },
    "sadness": {
        "lungkot",
        "malungkot",
        "nalulungkot",
        "nakakalungkot",
        "iyak",
        "umiyak",
        "naiyak",
        "sad",
        "lonely",
        "mag-isa",
        "miss",
        "namimiss",
        "heavy",
        "mabigat",
        "bigat",
        "down",
        "hollow",
        "empty",
        "disappointed",
        "sayang",
        "hurt",
        "masakit",
    },
    "frustration": {
        "inis",
        "naiinis",
        "nakakainis",
        "galit",
        "nagalit",
        "frustrated",
        "frustrating",
        "annoyed",
        "annoying",
        "badtrip",
        "bad-trip",
        "hassle",
        "nakakabadtrip",
        "nakakairita",
        "irita",
        "ulit",
        "paulit-ulit",
        "unfair",
        "stuck",
        "hirap",
        "mahirap",
        "nahihirapan",
        "sakit",
        "ulo",
    },
}

_POSITIVE_EMOTIONS = {"joy", "gratitude", "calm"}
_NEGATIVE_EMOTIONS = {"stress", "anxiety", "sadness", "frustration"}

# Tagalog & English intensifiers and softeners (preserving particles like naman, pala, kasi, lang)
_INTENSIFIERS = {
    "sobra",
    "sobrang",
    "grabe",
    "grabeng",
    "super",
    "napaka",
    "todo",
    "talaga",
    "talagang",
    "really",
    "very",
    "extremely",
    "too",
    "ngang",
}
_SOFTENERS = {"medyo", "lang", "naman", "konti", "slightly", "bit", "kinda", "parang"}
_NEGATORS = {"hindi", "di", "wala", "walang", "not", "never", "dont", "don't", "cant", "can't"}


def score_taglish_emotions(text: str) -> tuple[dict[str, float], float]:
    """Compute heuristic emotion probabilities and raw polarity signal from TagLish text.

    Used directly by MockTagLishAnalyzer and also available as a lightweight
    TagLish lexical signal helper when augmenting 3-class sentiment ONNX models.
    """
    normalized = normalize_taglish_text(text)
    tokens = [tok.lower() for tok in tokenize_taglish(normalized)]

    raw_scores: dict[str, float] = {emo: 0.05 for emo in _EMOTION_LEXICON}

    for idx, tok in enumerate(tokens):
        window = tokens[max(0, idx - 3) : idx]
        weight = 1.0
        if any(w in _INTENSIFIERS for w in window):
            weight *= 1.45
        if any(w in _SOFTENERS for w in window):
            weight *= 0.85
        negated = any(w in _NEGATORS for w in window)

        for emo, vocab in _EMOTION_LEXICON.items():
            matched = tok in vocab or any(
                tok.startswith(prefix) and tok[len(prefix) :] in vocab
                for prefix in ("nakaka-", "napaka-", "nag-", "mag-", "pinaka-")
            )
            if not matched:
                continue
            if negated:
                # Negating a negative (e.g., "hindi na stressed") nudges calm/relief;
                # negating a positive (e.g., "hindi masaya") nudges sadness/frustration.
                if emo in _NEGATIVE_EMOTIONS:
                    raw_scores["calm"] += 0.65 * weight
                else:
                    raw_scores["sadness"] += 0.65 * weight
            else:
                raw_scores[emo] += 1.0 * weight

    # Punctuation intensity cue (preserved by TagLish preprocessing!)
    exclamations = normalized.count("!")
    if exclamations >= 2:
        top_emo = max(raw_scores, key=raw_scores.get)
        raw_scores[top_emo] += 0.25

    pos_signal = sum(raw_scores[e] - 0.05 for e in _POSITIVE_EMOTIONS)
    neg_signal = sum(raw_scores[e] - 0.05 for e in _NEGATIVE_EMOTIONS)

    # Mixed-emotion detection when both positive and negative emotional cues are strong
    mixed_signal = 0.0
    if pos_signal >= 0.85 and neg_signal >= 0.85:
        balance = min(pos_signal, neg_signal) / max(pos_signal, neg_signal)
        if balance >= 0.45:
            mixed_signal = min(pos_signal, neg_signal) * (0.95 + 0.55 * balance)

    raw_scores["mixed"] = 0.05 + mixed_signal

    # Normalize into clean probability distribution
    total = sum(raw_scores.values())
    probs = {emo: round(val / total, 4) for emo, val in raw_scores.items()}

    # Continuous polarity in [-1.0, 1.0]
    denom = pos_signal + neg_signal + 1.5
    polarity = math.tanh((pos_signal - neg_signal) / max(denom * 0.45, 0.75))
    return probs, round(float(polarity), 4)


class MockTagLishAnalyzer(BaseAnalyzer):
    """Deterministic TagLish-aware mock analyzer activated via NILAY_MOCK_NLP=1."""

    engine_mode = "mock"
    model_name = "nilay-mock-taglish-v1"

    def is_ready(self) -> bool:
        return True

    def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        if not texts:
            return []

        batch_keywords = extract_batch_keywords(texts, top_k=5)
        results: list[AnalysisResult] = []

        for text, keywords in zip(texts, batch_keywords):
            probs, polarity = score_taglish_emotions(text)
            primary_emotion = max(probs, key=probs.get)

            if polarity >= 0.15:
                sentiment_label = "positive"
            elif polarity <= -0.15:
                sentiment_label = "negative"
            else:
                sentiment_label = "neutral"

            # Deterministic confidence scaled cleanly into [0.55, 0.96]
            signal_strength = max(probs.values()) + abs(polarity) * 0.35
            confidence = round(min(0.96, max(0.55, 0.48 + signal_strength * 0.52)), 4)

            results.append(
                AnalysisResult(
                    sentiment_label=sentiment_label,
                    sentiment_score=polarity,
                    primary_emotion=primary_emotion,
                    emotion_scores=probs,
                    confidence=confidence,
                    keywords=keywords,
                )
            )

        return results
