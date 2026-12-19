"""Shared classification metrics and Exp 1 vs Exp 2 comparison table builders."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from experiments.config import EMOTION_LABELS, ID2LABEL, LABEL2ID, MODEL_REGISTRY


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    labels: tuple[str, ...] = EMOTION_LABELS,
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Weighted-F1, per-class metrics, and confusion matrix.

    Implemented in pure Python so local unit tests and reporting work without heavy ML deps.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")
    n = len(y_true)
    num_classes = len(labels)
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]

    correct = 0
    for t, p in zip(y_true, y_pred):
        if t == p:
            correct += 1
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t][p] += 1

    accuracy = (correct / n) if n else 0.0
    per_class: dict[str, dict[str, Any]] = {}
    macro_f1_vals: list[float] = []
    weighted_f1_sum = 0.0
    total_support = 0

    for idx, label_name in enumerate(labels):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(num_classes) if r != idx)
        fn = sum(cm[idx][c] for c in range(num_classes) if c != idx)
        support = tp + fn

        precision = (tp / (tp + fp)) if (tp + fp) else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class[label_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            macro_f1_vals.append(f1)
            weighted_f1_sum += f1 * support
            total_support += support

    macro_f1 = (sum(macro_f1_vals) / len(macro_f1_vals)) if macro_f1_vals else 0.0
    weighted_f1 = (weighted_f1_sum / total_support) if total_support else 0.0

    return {
        "num_samples": n,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": cm,
        },
    }


def save_predictions_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    y_pred: list[int],
    confidences: list[float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, (row, pred_id) in enumerate(zip(rows, y_pred)):
            record = {
                "text": row["text"],
                "true_label": row["label"],
                "pred_label": ID2LABEL[int(pred_id)],
                "correct": int(pred_id) == LABEL2ID[row["label"]],
                "source": row.get("source", ""),
            }
            if confidences is not None:
                record["confidence"] = round(float(confidences[idx]), 4)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_comparison_rows(output_dir: Path, test_split_name: str = "test") -> list[dict[str, Any]]:
    """Aggregate Exp 1 (before fine-tuning) and Exp 2 (after fine-tuning) metrics per model."""
    rows: list[dict[str, Any]] = []

    for model_key, spec in MODEL_REGISTRY.items():
        exp1_file = output_dir / "exp1_baseline" / model_key / f"metrics_{test_split_name}.json"
        exp2_file = output_dir / "exp2_finetuned" / model_key / f"metrics_{test_split_name}.json"

        if not exp1_file.is_file() and not exp2_file.is_file():
            continue

        exp1 = json.loads(exp1_file.read_text(encoding="utf-8")) if exp1_file.is_file() else None
        exp2 = json.loads(exp2_file.read_text(encoding="utf-8")) if exp2_file.is_file() else None

        e1_acc = exp1["metrics"]["accuracy"] if exp1 else None
        e1_f1 = exp1["metrics"]["macro_f1"] if exp1 else None
        e1_wf1 = exp1["metrics"]["weighted_f1"] if exp1 else None
        e1_ms = exp1.get("latency_ms_per_100") if exp1 else None

        e2_acc = exp2["metrics"]["accuracy"] if exp2 else None
        e2_f1 = exp2["metrics"]["macro_f1"] if exp2 else None
        e2_wf1 = exp2["metrics"]["weighted_f1"] if exp2 else None
        e2_ms = exp2.get("latency_ms_per_100") if exp2 else None

        delta_acc = round(e2_acc - e1_acc, 4) if (e1_acc is not None and e2_acc is not None) else None
        delta_f1 = round(e2_f1 - e1_f1, 4) if (e1_f1 is not None and e2_f1 is not None) else None

        rows.append(
            {
                "model_key": model_key,
                "model_name": spec.display_name,
                "hf_id": spec.hf_id,
                "language_scope": spec.language_scope,
                "split": test_split_name,
                "exp1_accuracy": e1_acc,
                "exp1_macro_f1": e1_f1,
                "exp1_weighted_f1": e1_wf1,
                "exp1_ms_per_100": e1_ms,
                "exp2_accuracy": e2_acc,
                "exp2_macro_f1": e2_f1,
                "exp2_weighted_f1": e2_wf1,
                "exp2_ms_per_100": e2_ms,
                "delta_accuracy": delta_acc,
                "delta_macro_f1": delta_f1,
            }
        )

    rows.sort(
        key=lambda r: (
            -(r["exp2_macro_f1"] if r["exp2_macro_f1"] is not None else -1.0),
            -(r["exp1_macro_f1"] if r["exp1_macro_f1"] is not None else -1.0),
        )
    )
    return rows


def write_comparison_reports(
    rows: list[dict[str, Any]],
    output_dir: Path,
    test_split_name: str = "test",
) -> tuple[Path, Path]:
    """Write side-by-side Exp 1 vs Exp 2 comparison CSV and Markdown summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"comparison_{test_split_name}.csv"
    md_path = output_dir / f"comparison_{test_split_name}.md"

    fieldnames = [
        "model_key",
        "model_name",
        "hf_id",
        "language_scope",
        "split",
        "exp1_accuracy",
        "exp1_macro_f1",
        "exp1_weighted_f1",
        "exp1_ms_per_100",
        "exp2_accuracy",
        "exp2_macro_f1",
        "exp2_weighted_f1",
        "exp2_ms_per_100",
        "delta_accuracy",
        "delta_macro_f1",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    def _fmt(val: float | None, signed: bool = False) -> str:
        if val is None:
            return "—"
        return f"{val:+.4f}" if signed else f"{val:.4f}"

    def _fmt_ms(val: float | None) -> str:
        return f"{val:.1f} ms" if val is not None else "—"

    lines = [
        f"# Nilay Benchmark Comparison — `{test_split_name}` Split",
        "",
        "Experiment 1 = **Before Fine-Tuning** (Frozen-Backbone Linear Probe)  ",
        "Experiment 2 = **After Fine-Tuning** (Full End-to-End Fine-Tuning)",
        "",
        "| Model | Exp 1 Acc | Exp 1 Macro-F1 | Exp 2 Acc | Exp 2 Macro-F1 | Δ Macro-F1 | Exp 2 Latency / 100 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| **{r['model_name']}** (`{r['hf_id']}`) "
            f"| {_fmt(r['exp1_accuracy'])} "
            f"| {_fmt(r['exp1_macro_f1'])} "
            f"| {_fmt(r['exp2_accuracy'])} "
            f"| {_fmt(r['exp2_macro_f1'])} "
            f"| **{_fmt(r['delta_macro_f1'], signed=True)}** "
            f"| {_fmt_ms(r['exp2_ms_per_100'])} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path
