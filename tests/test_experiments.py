"""Unit tests for Nilay's 2-experiment TagLish emotion benchmarking suite."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.config import EMOTION_LABELS, MODEL_REGISTRY
from experiments.metrics import (
    build_comparison_rows,
    compute_classification_metrics,
    load_jsonl,
    write_comparison_reports,
)
from experiments.prepare_dataset import build_splits, load_local_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED_CSV = PROJECT_ROOT / "data" / "experiments" / "taglish_journal_seed.csv"
COLAB_NB = PROJECT_ROOT / "experiments" / "colab_runner.ipynb"


def test_model_registry_and_seed_dataset_balance() -> None:
    assert set(MODEL_REGISTRY.keys()) == {
        "xlm-roberta",
        "deberta-small",
        "mdeberta-base",
        "roberta-tagalog",
    }
    assert MODEL_REGISTRY["xlm-roberta"].hf_id == "xlm-roberta-base"
    assert MODEL_REGISTRY["deberta-small"].hf_id == "microsoft/deberta-v3-small"
    assert MODEL_REGISTRY["mdeberta-base"].hf_id == "microsoft/mdeberta-v3-base"
    assert MODEL_REGISTRY["roberta-tagalog"].hf_id == "jcblaise/roberta-tagalog-base"

    records = load_local_records(SEED_CSV)
    assert len(records) == 70
    counts = {lbl: sum(1 for r in records if r["label"] == lbl) for lbl in EMOTION_LABELS}
    assert all(c == 10 for c in counts.values())


def test_prepare_dataset_stratified_and_zero_leakage(tmp_path: Path) -> None:
    # Create a held-out journal test file containing 1 entry that overlaps with seed CSV
    # plus 1 brand-new entry, to verify strict leakage removal.
    seed_records = load_local_records(SEED_CSV)
    overlap_text = seed_records[0]["text"]
    held_out_csv = tmp_path / "gold_journal.csv"
    held_out_csv.write_text(
        "text,label,source\n"
        f'"{overlap_text}",joy,gold\n'
        '"Sobrang nakakapagod yung biyahe pero nagpapasalamat pa rin ako sa pahinga.",stress,gold\n',
        encoding="utf-8",
    )

    out_dir = tmp_path / "splits"
    summary = build_splits(
        source="local",
        output_dir=out_dir,
        local_file=SEED_CSV,
        journal_test_file=held_out_csv,
        seed=42,
    )

    train_rows = load_jsonl(out_dir / "train.jsonl")
    val_rows = load_jsonl(out_dir / "val.jsonl")
    test_rows = load_jsonl(out_dir / "test.jsonl")
    journal_rows = load_jsonl(out_dir / "journal_test.jsonl")

    assert summary["total_unique_records"] == 69  # 1 overlapping row removed from train pool
    assert len(journal_rows) == 2

    train_texts = {r["text"] for r in train_rows}
    val_texts = {r["text"] for r in val_rows}
    test_texts = {r["text"] for r in test_rows}
    journal_texts = {r["text"] for r in journal_rows}

    # Strict anti-leakage guarantees across all splits
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
    assert train_texts.isdisjoint(journal_texts)
    assert val_texts.isdisjoint(journal_texts)
    assert test_texts.isdisjoint(journal_texts)

    # All 7 emotion labels represented in train, val, and test splits
    assert {r["label"] for r in train_rows} == set(EMOTION_LABELS)
    assert {r["label"] for r in val_rows} == set(EMOTION_LABELS)
    assert {r["label"] for r in test_rows} == set(EMOTION_LABELS)


def test_metrics_and_exp1_vs_exp2_comparison_reports(tmp_path: Path) -> None:
    y_true = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]
    y_pred_exp1 = [0, 1, 2, 3, 3, 5, 6, 1, 1, 2]  # 8/10 correct
    y_pred_exp2 = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]  # 10/10 correct

    m1 = compute_classification_metrics(y_true, y_pred_exp1)
    m2 = compute_classification_metrics(y_true, y_pred_exp2)
    assert m1["accuracy"] == 0.8
    assert m2["accuracy"] == 1.0
    assert m2["macro_f1"] == 1.0
    assert m2["macro_f1"] > m1["macro_f1"]

    # Simulate saved Exp 1 and Exp 2 JSON outputs for two models
    for model_key, acc1, f1_1, acc2, f1_2 in (
        ("xlm-roberta", 0.62, 0.60, 0.84, 0.83),
        ("deberta-small", 0.48, 0.45, 0.71, 0.69),
    ):
        e1_dir = tmp_path / "exp1_baseline" / model_key
        e2_dir = tmp_path / "exp2_finetuned" / model_key
        e1_dir.mkdir(parents=True)
        e2_dir.mkdir(parents=True)
        (e1_dir / "metrics_test.json").write_text(
            json.dumps(
                {
                    "latency_ms_per_100": 110.5,
                    "metrics": {"accuracy": acc1, "macro_f1": f1_1, "weighted_f1": f1_1},
                }
            ),
            encoding="utf-8",
        )
        (e2_dir / "metrics_test.json").write_text(
            json.dumps(
                {
                    "latency_ms_per_100": 95.2,
                    "metrics": {"accuracy": acc2, "macro_f1": f1_2, "weighted_f1": f1_2},
                }
            ),
            encoding="utf-8",
        )

    rows = build_comparison_rows(tmp_path, test_split_name="test")
    assert len(rows) == 2
    assert rows[0]["model_key"] == "xlm-roberta"  # Ranked highest by Exp 2 Macro-F1
    assert rows[0]["delta_macro_f1"] == 0.23

    csv_path, md_path = write_comparison_reports(rows, tmp_path, test_split_name="test")
    assert csv_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "XLM-RoBERTa Base" in md_text
    assert "+0.2300" in md_text


def test_colab_notebook_is_valid_json() -> None:
    nb = json.loads(COLAB_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments.prepare_dataset" in joined
    assert "experiments.exp1_baseline_probe" in joined
    assert "experiments.exp2_finetune" in joined
    assert "experiments.evaluate" in joined
