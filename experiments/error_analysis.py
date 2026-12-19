"""Evaluation & Error Analysis for Nilay's TagLish Emotion Models.

Reads saved `metrics_<split>.json` and `predictions_<split>.jsonl` produced by
Experiment 1 or Experiment 2 and generates:
  1. Per-class Precision / Recall / F1 / Support + overall Accuracy, Macro-F1, Weighted-F1
  2. Confusion Matrix (Markdown table, CSV, and optional PNG heatmap via matplotlib)
  3. Error Analysis Report:
     - Top confused (true -> predicted) emotion pairs
     - Accuracy & error rate broken down by data source (taglish_seed, brighter_tgl, go_emotions, etc.)
     - Error rate on TagLish contrast/particle/negation slices (pero, hindi, naman, pala, kasi, lang)
     - Highest-confidence misclassifications with full text excerpts
  4. Full `misclassified_<split>.csv` for manual review and dataset refinement.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.config import DEFAULT_OUTPUT_DIR, EMOTION_LABELS, LABEL2ID, MODEL_REGISTRY
from experiments.metrics import compute_classification_metrics, load_jsonl

_CONTRAST_PARTICLE_RE = re.compile(
    r"\b(pero|kahit|hindi|naman|pala|kasi|lang|sana|nga|medyo|sobrang|grabe)\b",
    re.IGNORECASE,
)


def _format_confusion_matrix_md(labels: list[str], matrix: list[list[int]]) -> str:
    header = "| True \\ Pred | " + " | ".join(labels) + " | Total |"
    sep = "| :--- | " + " | ".join([":---:"] * (len(labels) + 1)) + " |"
    lines = [header, sep]
    for idx, lbl in enumerate(labels):
        row = matrix[idx]
        row_total = sum(row)
        cells = [
            f"**{val}**" if c_idx == idx else str(val)
            for c_idx, val in enumerate(row)
        ]
        lines.append(f"| **{lbl}** | " + " | ".join(cells) + f" | {row_total} |")
    return "\n".join(lines)


def _save_confusion_matrix_csv(path: Path, labels: list[str], matrix: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *labels, "support"])
        for idx, lbl in enumerate(labels):
            writer.writerow([lbl, *matrix[idx], sum(matrix[idx])])


def _save_confusion_matrix_png(
    path: Path,
    labels: list[str],
    matrix: list[list[int]],
    *,
    title: str,
    macro_f1: float,
    accuracy: float,
) -> bool:
    """Render a clean confusion matrix heatmap PNG if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    arr = np.array(matrix, dtype=float)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=150)
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Emotion", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Emotion", fontsize=11, fontweight="bold")
    ax.set_title(
        f"{title}\nMacro-F1: {macro_f1:.4f} | Accuracy: {accuracy:.4f}",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    for i in range(len(labels)):
        for j in range(len(labels)):
            count = matrix[i][j]
            pct = norm[i, j] * 100.0
            text_color = "white" if norm[i, j] >= 0.55 else "#1f2933"
            label_str = f"{count}\n({pct:.0f}%)" if row_sums[i, 0] > 0 else "0"
            ax.text(
                j,
                i,
                label_str,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def analyze_predictions(
    predictions: list[dict[str, Any]],
    *,
    labels: tuple[str, ...] = EMOTION_LABELS,
) -> dict[str, Any]:
    """Compute confusion matrix, Macro-F1, per-class metrics, and rich error analysis."""
    if not predictions:
        raise ValueError("Predictions list is empty.")

    y_true = [LABEL2ID[row["true_label"]] for row in predictions]
    y_pred = [LABEL2ID[row["pred_label"]] for row in predictions]
    metrics = compute_classification_metrics(y_true, y_pred, labels=labels)

    misclassified: list[dict[str, Any]] = []
    confusion_pairs: Counter[tuple[str, str]] = Counter()
    source_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    taglish_slice = {"total": 0, "correct": 0}
    non_taglish_slice = {"total": 0, "correct": 0}

    for row in predictions:
        true_lbl = row["true_label"]
        pred_lbl = row["pred_label"]
        is_correct = true_lbl == pred_lbl
        src = str(row.get("source") or "unknown")
        source_stats[src]["total"] += 1
        if is_correct:
            source_stats[src]["correct"] += 1

        has_taglish_cue = bool(_CONTRAST_PARTICLE_RE.search(row.get("text") or ""))
        bucket = taglish_slice if has_taglish_cue else non_taglish_slice
        bucket["total"] += 1
        if is_correct:
            bucket["correct"] += 1

        if not is_correct:
            confusion_pairs[(true_lbl, pred_lbl)] += 1
            misclassified.append(
                {
                    "true_label": true_lbl,
                    "pred_label": pred_lbl,
                    "confidence": float(row.get("confidence", 0.0)),
                    "source": src,
                    "has_taglish_cue": has_taglish_cue,
                    "text": row.get("text", ""),
                }
            )

    misclassified.sort(key=lambda r: (-r["confidence"], r["true_label"], r["pred_label"]))

    top_confusions = [
        {"true_label": t, "pred_label": p, "count": cnt}
        for (t, p), cnt in confusion_pairs.most_common(12)
    ]

    by_source = []
    for src, st in sorted(source_stats.items(), key=lambda kv: -kv[1]["total"]):
        acc = st["correct"] / st["total"] if st["total"] else 0.0
        by_source.append(
            {
                "source": src,
                "total": st["total"],
                "correct": st["correct"],
                "errors": st["total"] - st["correct"],
                "accuracy": round(acc, 4),
            }
        )

    def _slice_summary(st: dict[str, int]) -> dict[str, Any]:
        acc = st["correct"] / st["total"] if st["total"] else 0.0
        return {
            "total": st["total"],
            "correct": st["correct"],
            "errors": st["total"] - st["correct"],
            "accuracy": round(acc, 4),
        }

    return {
        "metrics": metrics,
        "total_samples": len(predictions),
        "total_errors": len(misclassified),
        "error_rate": round(len(misclassified) / len(predictions), 4),
        "top_confusions": top_confusions,
        "by_source": by_source,
        "taglish_particle_slice": _slice_summary(taglish_slice),
        "other_text_slice": _slice_summary(non_taglish_slice),
        "misclassified": misclassified,
    }


def generate_error_analysis_report(
    *,
    model_key: str,
    experiment: str = "exp2_finetuned",
    split_name: str = "test",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    top_errors_in_md: int = 20,
) -> dict[str, Any]:
    """Load saved predictions for a model, generate confusion matrix + error analysis artifacts."""
    model_dir = output_dir / experiment / model_key
    pred_file = model_dir / f"predictions_{split_name}.jsonl"
    if not pred_file.is_file():
        raise FileNotFoundError(
            f"Predictions file not found: {pred_file}. Run exp1/exp2 first."
        )

    predictions = load_jsonl(pred_file)
    analysis = analyze_predictions(predictions)
    metrics = analysis["metrics"]
    cm_labels = metrics["confusion_matrix"]["labels"]
    cm_matrix = metrics["confusion_matrix"]["matrix"]

    spec = MODEL_REGISTRY.get(model_key)
    display_name = spec.display_name if spec else model_key
    hf_id = spec.hf_id if spec else model_key

    report_dir = model_dir / "error_analysis"
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix CSV & PNG
    cm_csv = report_dir / f"confusion_matrix_{split_name}.csv"
    _save_confusion_matrix_csv(cm_csv, cm_labels, cm_matrix)

    cm_png = report_dir / f"confusion_matrix_{split_name}.png"
    png_created = _save_confusion_matrix_png(
        cm_png,
        cm_labels,
        cm_matrix,
        title=f"{display_name} ({experiment} — {split_name})",
        macro_f1=metrics["macro_f1"],
        accuracy=metrics["accuracy"],
    )

    # 2. Full Misclassified Samples CSV
    mis_csv = report_dir / f"misclassified_{split_name}.csv"
    with mis_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["true_label", "pred_label", "confidence", "source", "has_taglish_cue", "text"],
        )
        writer.writeheader()
        for row in analysis["misclassified"]:
            writer.writerow(row)

    # 3. Structured JSON + Markdown Report
    json_path = report_dir / f"error_analysis_{split_name}.json"
    summary_json = {k: v for k, v in analysis.items() if k != "misclassified"}
    summary_json.update(
        {
            "model_key": model_key,
            "model_name": display_name,
            "hf_id": hf_id,
            "experiment": experiment,
            "split": split_name,
            "artifacts": {
                "confusion_matrix_csv": str(cm_csv),
                "confusion_matrix_png": str(cm_png) if png_created else None,
                "misclassified_csv": str(mis_csv),
            },
        }
    )
    json_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build crisp Markdown report
    per_class_rows = [
        "| Emotion | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for lbl in cm_labels:
        pc = metrics["per_class"][lbl]
        per_class_rows.append(
            f"| **{lbl}** | {pc['precision']:.4f} | {pc['recall']:.4f} | **{pc['f1']:.4f}** | {pc['support']} |"
        )

    source_rows = [
        "| Data Source | Samples | Correct | Errors | Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in analysis["by_source"]:
        source_rows.append(
            f"| `{s['source']}` | {s['total']} | {s['correct']} | {s['errors']} | {s['accuracy']:.4f} |"
        )

    conf_pair_rows = [
        "| True Emotion | Predicted Emotion | Count |",
        "| :--- | :--- | :---: |",
    ]
    for cp in analysis["top_confusions"]:
        conf_pair_rows.append(
            f"| {cp['true_label']} | {cp['pred_label']} | {cp['count']} |"
        )

    high_conf_lines = [
        "| True | Pred | Conf | Source | Text Excerpt |",
        "| :--- | :--- | :---: | :--- | :--- |",
    ]
    for err in analysis["misclassified"][:top_errors_in_md]:
        excerpt = err["text"].replace("\n", " ").replace("|", "\\|")
        if len(excerpt) > 130:
            excerpt = excerpt[:127].rstrip() + "..."
        high_conf_lines.append(
            f"| {err['true_label']} | {err['pred_label']} | {err['confidence']:.2f} | `{err['source']}` | {excerpt} |"
        )

    t_slice = analysis["taglish_particle_slice"]
    o_slice = analysis["other_text_slice"]

    md_lines = [
        f"# Evaluation & Error Analysis — {display_name} (`{hf_id}`)",
        "",
        f"- **Experiment:** `{experiment}` | **Split:** `{split_name}`",
        f"- **Macro-F1:** **{metrics['macro_f1']:.4f}** | **Weighted-F1:** {metrics['weighted_f1']:.4f} | **Accuracy:** {metrics['accuracy']:.4f}",
        f"- **Errors:** {analysis['total_errors']} / {analysis['total_samples']} ({analysis['error_rate'] * 100:.1f}% error rate)",
        "",
        "## 1. Per-Class Classification Metrics",
        "",
        *per_class_rows,
        "",
        "## 2. Confusion Matrix (Rows = True, Columns = Predicted)",
        "",
        _format_confusion_matrix_md(cm_labels, cm_matrix),
        "",
        "## 3. Top Confused Emotion Pairs",
        "",
        *(conf_pair_rows if analysis["top_confusions"] else ["_Zero misclassifications!_"]),
        "",
        "## 4. Performance by Data Source & TagLish Slice",
        "",
        *source_rows,
        "",
        f"- **Entries with TagLish contrast/particles** (`pero, hindi, naman, pala, kasi, lang, ...`): "
        f"{t_slice['correct']}/{t_slice['total']} correct (**{t_slice['accuracy']:.4f}** accuracy)",
        f"- **Other entries:** {o_slice['correct']}/{o_slice['total']} correct (**{o_slice['accuracy']:.4f}** accuracy)",
        "",
        f"## 5. Top {min(top_errors_in_md, len(analysis['misclassified']))} Highest-Confidence Misclassifications",
        "",
        *(high_conf_lines if analysis["misclassified"] else ["_No misclassified samples._"]),
        "",
    ]

    md_path = report_dir / f"error_analysis_{split_name}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    summary_json["artifacts"]["report_md"] = str(md_path)
    summary_json["artifacts"]["report_json"] = str(json_path)
    return summary_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation (Macro-F1 + Confusion Matrix) and structured error analysis."
    )
    parser.add_argument(
        "--model",
        default="roberta-tagalog",
        choices=tuple(MODEL_REGISTRY.keys()),
        help="Model key to analyze (default: roberta-tagalog).",
    )
    parser.add_argument(
        "--experiment",
        choices=("exp1_baseline", "exp2_finetuned"),
        default="exp2_finetuned",
        help="Which experiment's predictions to analyze (default: exp2_finetuned).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Evaluation split name (default: test; e.g. journal_test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root experiments output directory.",
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=20,
        help="Number of highest-confidence misclassifications to include in Markdown report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_error_analysis_report(
        model_key=args.model,
        experiment=args.experiment,
        split_name=args.split,
        output_dir=args.output_dir,
        top_errors_in_md=args.top_errors,
    )
    md_path = Path(summary["artifacts"]["report_md"])
    print(md_path.read_text(encoding="utf-8"))
    print("Saved artifacts:", json.dumps(summary["artifacts"], indent=2))


if __name__ == "__main__":
    main()
