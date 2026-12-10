"""TagLish-safe keyword & recurring theme extraction.

Does NOT apply stemming, lemmatization, or English-only stopword stripping.
Preserves Tagalog affixes (e.g., nagpapasalamat, nakakapagod, pinaghirapan),
hyphenated TagLish compounds (e.g., nakaka-stress, mag-overtime, araw-araw),
and code-switched phrases.
"""

from __future__ import annotations

import math
from collections import Counter

from src.nlp.preprocess import tokenize_taglish

# Minimal cross-lingual grammatical glue words filtered ONLY for display themes
# (never stripped from text sent to the NLP model).
# Deliberately excludes emotionally meaningful Tagalog particles (naman, pala, kasi, lang, sana)
# when they appear inside bigrams, while avoiding noisy single-word articles/prepositions as themes.
_STRUCTURAL_GLUE: frozenset[str] = frozenset(
    {
        # Tagalog structural markers / pronouns / basic connectors
        "ang",
        "ng",
        "nang",
        "sa",
        "mga",
        "si",
        "ni",
        "kay",
        "kina",
        "at",
        "ay",
        "na",
        "pa",
        "ko",
        "mo",
        "ka",
        "ako",
        "ikaw",
        "siya",
        "kami",
        "tayo",
        "kayo",
        "sila",
        "ito",
        "iyan",
        "iyon",
        "dito",
        "doon",
        "yung",
        "ung",
        "din",
        "rin",
        "daw",
        "raw",
        "ba",
        "po",
        "eh",
        "kasi",
        "naman",
        "pala",
        "lang",
        "nga",
        "pero",
        "kung",
        "dahil",
        "para",
        "may",
        "meron",
        "talaga",
        "parang",
        "medyo",
        "sobrang",
        "kanina",
        "ngayon",
        "tapos",
        "kahit",
        "hindi",
        "wala",
        # Minimal English structural glue (not an English-only stopword list)
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "was",
        "were",
        "are",
        "is",
        "am",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "it",
        "its",
        "my",
        "me",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "but",
        "or",
        "so",
        "just",
        "very",
        "really",
        "still",
        "today",
        "about",
        "into",
        "out",
        "up",
        "all",
        "not",
        "no",
        "had",
        "has",
        "did",
        "do",
        "does",
        "would",
        "could",
        "should",
        "will",
        "can",
        "than",
        "then",
        "when",
        "what",
        "how",
        "more",
        "some",
        "like",
        "feel",
        "feeling",
        "felt",
    }
)


def _candidate_terms(text: str) -> list[str]:
    """Generate TagLish-preserving unigram and meaningful bigram candidates."""
    raw_tokens = tokenize_taglish(text)
    lower_tokens = [tok.lower() for tok in raw_tokens]

    terms: list[str] = []
    # Unigrams: keep words >= 3 chars not in minimal glue set
    for tok in lower_tokens:
        if len(tok) >= 3 and tok not in _STRUCTURAL_GLUE:
            terms.append(tok)

    # Bigrams: keep adjacent content pairs (e.g. "work pressure", "late night", "family dinner")
    for a, b in zip(lower_tokens, lower_tokens[1:]):
        if (
            len(a) >= 3
            and len(b) >= 3
            and a not in _STRUCTURAL_GLUE
            and b not in _STRUCTURAL_GLUE
            and a != b
        ):
            terms.append(f"{a} {b}")

    return terms


def extract_entry_keywords(
    text: str,
    *,
    corpus_df: Counter[str] | None = None,
    corpus_size: int = 1,
    top_k: int = 5,
) -> list[str]:
    """Extract top TagLish keywords/themes for a single entry without stemming."""
    candidates = _candidate_terms(text)
    if not candidates:
        return []

    tf = Counter(candidates)
    scored: list[tuple[float, str]] = []

    for term, count in tf.items():
        # Slight boost for hyphenated TagLish compounds & multi-word phrases
        phrase_boost = 1.25 if (" " in term or "-" in term) else 1.0
        if corpus_df is not None and corpus_size > 1:
            df = corpus_df.get(term, 1)
            # Smooth TF-IDF that still favors recurring themes across a month
            idf = math.log((corpus_size + 1) / (df + 1)) + 1.0
            score = (1.0 + math.log(count)) * idf * phrase_boost
        else:
            score = (1.0 + math.log(count)) * phrase_boost
        scored.append((score, term))

    scored.sort(key=lambda x: (-x[0], x[1]))

    selected: list[str] = []
    for _, term in scored:
        # Avoid redundant unigram if already covered inside a higher-ranked bigram
        if " " not in term and any(term in chosen.split() for chosen in selected if " " in chosen):
            continue
        selected.append(term)
        if len(selected) >= top_k:
            break

    return selected


def extract_batch_keywords(texts: list[str], top_k: int = 5) -> list[list[str]]:
    """Extract TagLish keywords across a batch of entries using corpus-aware weighting."""
    if not texts:
        return []
    corpus_df: Counter[str] = Counter()
    for text in texts:
        unique_terms = set(_candidate_terms(text))
        corpus_df.update(unique_terms)

    n = len(texts)
    return [
        extract_entry_keywords(text, corpus_df=corpus_df, corpus_size=n, top_k=top_k)
        for text in texts
    ]
