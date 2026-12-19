"""Prepare stratified, leakage-free train/val/test JSONL splits for Nilay's 7-class emotion benchmark.

Supports four modes:
1. --source local       : Use your own labeled TagLish CSV/JSONL (e.g. data/experiments/taglish_journal_seed.csv)
2. --source brighter    : Download SemEval-2025 BRIGHTER Tagalog ('tgl') emotion dataset
3. --source go_emotions : Download GoEmotions (simplified) mapped to Nilay's 7 emotions
4. --source hybrid      : Combine BRIGHTER Tagalog + GoEmotions + local TagLish CSV (recommended for Colab)

Every record is normalized with TagLish-safe preprocessing (preserving affixes, particles,
and punctuation), deduplicated by normalized text hash before splitting, and stratified by label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.config import (
    DEFAULT_DATA_DIR,
    EMOTION_LABELS,
    LABEL2ID,
    normalize_taglish_text,
)

# Mapping from GoEmotions (simplified) label names -> Nilay's 7 journal emotions
GO_EMOTIONS_MAP: dict[str, str] = {
    "joy": "joy",
    "excitement": "joy",
    "amusement": "joy",
    "pride": "joy",
    "gratitude": "gratitude",
    "admiration": "gratitude",
    "relief": "calm",
    "neutral": "calm",
    "optimism": "calm",
    "nervousness": "anxiety",
    "fear": "anxiety",
    "sadness": "sadness",
    "grief": "sadness",
    "disappointment": "sadness",
    "remorse": "sadness",
    "anger": "frustration",
    "annoyance": "frustration",
    "disapproval": "frustration",
    "disgust": "frustration",
    # GoEmotions lacks a standalone 'stress' class; embarrassment/confusion are not stress,
    # so stress is primarily learned from TagLish journal entries & optional stress-augmented rows.
}

# Mapping from BRIGHTER-emotion-categories columns -> Nilay's 7 journal emotions
BRIGHTER_COL_MAP: dict[str, str] = {
    "joy": "joy",
    "sadness": "sadness",
    "fear": "anxiety",
    "anger": "frustration",
    "disgust": "frustration",
}

LABEL_ALIASES: dict[str, str] = {
    "happy": "joy",
    "happiness": "joy",
    "thankful": "gratitude",
    "grateful": "gratitude",
    "peaceful": "calm",
    "relief": "calm",
    "relieved": "calm",
    "stressed": "stress",
    "burnout": "stress",
    "overwhelmed": "stress",
    "anxious": "anxiety",
    "fear": "anxiety",
    "worried": "anxiety",
    "sad": "sadness",
    "lonely": "sadness",
    "angry": "frustration",
    "anger": "frustration",
    "annoyed": "frustration",
    "frustrated": "frustration",
}


def canonicalize_label(raw_label: str) -> str | None:
    cleaned = raw_label.strip().lower()
    if cleaned in LABEL2ID:
        return cleaned
    return LABEL_ALIASES.get(cleaned)


def _text_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.lower().encode("utf-8")).hexdigest()


def load_local_records(path: Path, default_source: str = "local") -> list[dict[str, Any]]:
    """Load labeled records from a local CSV or JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Local dataset file not found: {path}")

    records: list[dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = normalize_taglish_text(row.get("text") or row.get("entry") or "")
                label = canonicalize_label(row.get("label") or row.get("emotion") or "")
                if text and label:
                    records.append(
                        {
                            "text": text,
                            "label": label,
                            "label_id": LABEL2ID[label],
                            "source": (row.get("source") or default_source).strip(),
                        }
                    )
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = normalize_taglish_text(row.get("text") or row.get("entry") or "")
                label = canonicalize_label(str(row.get("label") or row.get("emotion") or ""))
                if text and label:
                    records.append(
                        {
                            "text": text,
                            "label": label,
                            "label_id": LABEL2ID[label],
                            "source": str(row.get("source") or default_source).strip(),
                        }
                    )
    else:
        raise ValueError(f"Unsupported local dataset format '{suffix}'. Use .csv or .jsonl.")

    return records


def load_brighter_tagalog(max_per_class: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    """Load Tagalog ('tgl') emotion rows from BRIGHTER-emotion-categories on Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset("brighter-dataset/BRIGHTER-emotion-categories", "tgl")
    records: list[dict[str, Any]] = []

    for split_name in ds.keys():
        for row in ds[split_name]:
            text = normalize_taglish_text(str(row.get("text") or ""))
            if not text:
                continue
            active: list[str] = []
            for col, target_label in BRIGHTER_COL_MAP.items():
                if row.get(col) == 1:
                    active.append(target_label)
            unique_active = sorted(set(active))
            # Keep clean single-label rows for multi-class classification
            if len(unique_active) == 1:
                lbl = unique_active[0]
                records.append(
                    {
                        "text": text,
                        "label": lbl,
                        "label_id": LABEL2ID[lbl],
                        "source": "brighter_tgl",
                    }
                )

    return _cap_per_class(records, max_per_class=max_per_class, seed=seed)


def load_go_emotions_mapped(
    max_per_class: int | None = 400,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load single-label GoEmotions rows mapped cleanly into Nilay's 7 emotions."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    label_names = ds["train"].features["labels"].feature.names
    records: list[dict[str, Any]] = []

    for split_name in ("train", "validation", "test"):
        if split_name not in ds:
            continue
        for row in ds[split_name]:
            raw_ids = row.get("labels") or []
            mapped = {
                GO_EMOTIONS_MAP[label_names[i]]
                for i in raw_ids
                if label_names[i] in GO_EMOTIONS_MAP
            }
            if len(mapped) != 1:
                continue
            text = normalize_taglish_text(str(row.get("text") or ""))
            if not text:
                continue
            lbl = next(iter(mapped))
            records.append(
                {
                    "text": text,
                    "label": lbl,
                    "label_id": LABEL2ID[lbl],
                    "source": "go_emotions",
                }
            )

    return _cap_per_class(records, max_per_class=max_per_class, seed=seed)


def _cap_per_class(
    records: list[dict[str, Any]],
    *,
    max_per_class: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if max_per_class is None or max_per_class <= 0:
        return records
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    sampled: list[dict[str, Any]] = []
    for lbl in EMOTION_LABELS:
        bucket = by_label.get(lbl, [])
        rng.shuffle(bucket)
        sampled.extend(bucket[:max_per_class])
    return sampled


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate texts (case-insensitive over normalized TagLish text) to prevent leakage."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        h = _text_hash(rec["text"])
        if h in seen:
            continue
        seen.add(h)
        unique.append(rec)
    return unique


def stratified_split(
    records: list[dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Perform a deterministic stratified train/val/test split with zero cross-split leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f}).")

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for lbl in sorted(by_label.keys()):
        bucket = list(by_label[lbl])
        rng.shuffle(bucket)
        n = len(bucket)
        if n < 3:
            # Extremely tiny class: keep at least 1 in train, 1 in test if possible
            train_rows.extend(bucket[: max(1, n - 1)])
            if n >= 2:
                test_rows.append(bucket[-1])
            continue

        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        n_train = max(1, n - n_val - n_test)
        # Re-adjust if rounding overshot n
        while n_train + n_val + n_test > n:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                n_train -= 1

        train_rows.extend(bucket[:n_train])
        val_rows.extend(bucket[n_train : n_train + n_val])
        test_rows.extend(bucket[n_train + n_val :])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_splits(
    *,
    source: str,
    output_dir: Path,
    local_file: Path | None = None,
    journal_test_file: Path | None = None,
    max_per_class_external: int = 350,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Load data from chosen source(s), deduplicate, split, and write JSONL outputs."""
    records: list[dict[str, Any]] = []

    if source in ("local", "hybrid"):
        if local_file is None:
            local_file = DEFAULT_DATA_DIR / "taglish_journal_seed.csv"
        records.extend(load_local_records(local_file, default_source="taglish_local"))

    if source in ("brighter", "hybrid"):
        try:
            records.extend(
                load_brighter_tagalog(max_per_class=max_per_class_external, seed=seed)
            )
        except Exception as exc:
            if source == "brighter":
                raise
            print(f"[prepare_dataset] Warning: Could not load BRIGHTER Tagalog ({exc}); continuing.")

    if source in ("go_emotions", "hybrid"):
        records.extend(
            load_go_emotions_mapped(max_per_class=max_per_class_external, seed=seed)
        )

    # If a dedicated held-out journal test file is provided, remove any overlapping texts
    # from the training/val/test pool to strictly prevent data leakage!
    held_out_journal: list[dict[str, Any]] = []
    if journal_test_file is not None:
        held_out_journal = deduplicate_records(
            load_local_records(journal_test_file, default_source="gold_journal_test")
        )
        held_out_hashes = {_text_hash(r["text"]) for r in held_out_journal}
        records = [r for r in records if _text_hash(r["text"]) not in held_out_hashes]

    deduped = deduplicate_records(records)
    if not deduped:
        raise ValueError("No valid labeled records were loaded.")

    train_rows, val_rows, test_rows = stratified_split(
        deduped,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "val.jsonl", val_rows)
    write_jsonl(output_dir / "test.jsonl", test_rows)
    if held_out_journal:
        write_jsonl(output_dir / "journal_test.jsonl", held_out_journal)

    summary = {
        "source": source,
        "seed": seed,
        "total_unique_records": len(deduped),
        "splits": {
            "train": {"count": len(train_rows), "labels": dict(Counter(r["label"] for r in train_rows))},
            "val": {"count": len(val_rows), "labels": dict(Counter(r["label"] for r in val_rows))},
            "test": {"count": len(test_rows), "labels": dict(Counter(r["label"] for r in test_rows))},
        },
        "sources_breakdown": dict(Counter(r["source"] for r in deduped)),
        "held_out_journal_test_count": len(held_out_journal),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-free stratified train/val/test JSONL splits for TagLish emotion experiments."
    )
    parser.add_argument(
        "--source",
        choices=("local", "brighter", "go_emotions", "hybrid"),
        default="local",
        help="Dataset source mode (default: local).",
    )
    parser.add_argument(
        "--local-file",
        type=Path,
        default=DEFAULT_DATA_DIR / "taglish_journal_seed.csv",
        help="Path to local labeled TagLish CSV/JSONL (used in 'local' and 'hybrid' modes).",
    )
    parser.add_argument(
        "--journal-test-file",
        type=Path,
        default=None,
        help="Optional dedicated held-out Gold TagLish Journal test CSV/JSONL (excluded from train/val).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR / "splits",
        help="Output directory for train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument(
        "--max-per-class-external",
        type=int,
        default=350,
        help="Max samples per class from each external HF dataset (default: 350).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_splits(
        source=args.source,
        output_dir=args.output_dir,
        local_file=args.local_file,
        journal_test_file=args.journal_test_file,
        max_per_class_external=args.max_per_class_external,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
