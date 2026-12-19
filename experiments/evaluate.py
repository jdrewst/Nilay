"""Unified evaluation and Exp 1 vs Exp 2 comparison report generator.

Modes:
1. --compare (default): Reads saved metrics from outputs/exp1_baseline and outputs/exp2_finetuned,
   prints a side-by-side table, and writes comparison_<split>.csv + comparison_<split>.md.
2. --checkpoint <dir> --test-file <jsonl>: Evaluates any fine-tuned Hugging Face checkpoint
   on an arbitrary held-out test JSONL file (e.g., an updated Gold TagLish Journal test set).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.config import DEFAULT_OUTPUT_DIR
from experiments.metrics import (
    build_comparison_rows,
    compute_classification_metrics,
    load_jsonl,
    save_predictions_jsonl,
    write_comparison_reports,
)


def evaluate_saved_checkpoint(
    checkpoint_dir: Path,
    test_file: Path,
    *,
    max_length: int = 256,
    batch_size: int = 32,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run inference on a saved Hugging Face classification checkpoint and compute metrics."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = load_jsonl(test_file)
    if not rows:
        raise ValueError(f"No test records found in {test_file}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), use_fast=False)

    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    model.eval()
    model.to(device)

    texts = [r["text"] for r in rows]
    y_true = [int(r["label_id"]) for r in rows]
    all_preds: list[int] = []
    all_confs: list[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.float().cpu().numpy()
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
            all_preds.extend(np.argmax(probs, axis=-1).tolist())
            all_confs.extend(np.max(probs, axis=-1).tolist())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_100 = round((elapsed_ms / len(rows)) * 100.0, 2)
    metrics = compute_classification_metrics(y_true, all_preds)

    result = {
        "checkpoint_dir": str(checkpoint_dir),
        "test_file": str(test_file),
        "device": device,
        "eval_total_ms": round(elapsed_ms, 2),
        "latency_ms_per_100": ms_per_100,
        "metrics": metrics,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        split_stem = test_file.stem
        (save_dir / f"metrics_{split_stem}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_predictions_jsonl(
            save_dir / f"predictions_{split_stem}.jsonl",
            rows,
            all_preds,
            confidences=all_confs,
        )

    return result


def run_comparison(output_dir: Path, splits: list[str]) -> None:
    any_found = False
    for split_name in splits:
        rows = build_comparison_rows(output_dir, test_split_name=split_name)
        if not rows:
            continue
        any_found = True
        csv_path, md_path = write_comparison_reports(
            rows, output_dir, test_split_name=split_name
        )
        print(md_path.read_text(encoding="utf-8"))
        print(f"Saved: {csv_path} and {md_path}\n")

    if not any_found:
        print(
            f"No metrics files found under '{output_dir}'. "
            "Run exp1_baseline_probe.py and/or exp2_finetune.py first."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoints or generate Exp 1 vs Exp 2 comparison tables."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root experiments output directory.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "journal_test"],
        help="Test split names to compare (default: test journal_test).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to a saved fine-tuned model directory to evaluate directly.",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=None,
        help="Path to test JSONL file (required when --checkpoint is set).",
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        if args.test_file is None:
            raise SystemExit("--test-file is required when using --checkpoint.")
        res = evaluate_saved_checkpoint(
            args.checkpoint,
            args.test_file,
            max_length=args.max_length,
            batch_size=args.batch_size,
            save_dir=args.checkpoint.parent,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    run_comparison(args.output_dir, splits=args.splits)


if __name__ == "__main__":
    main()
