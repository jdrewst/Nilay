"""Experiment 1 (Before Fine-Tuning): Frozen-Backbone Linear Probe Benchmark.

Freezes 100% of each pretrained transformer's weights, extracts attention-masked
mean-pooled embeddings for train/test splits, fits a balanced LogisticRegression
linear probe on train embeddings, and evaluates classification performance on
test.jsonl (and optional journal_test.jsonl).

Designed to be edited in VS Code and executed on Google Colab's free T4 GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_KEYS,
    DEFAULT_OUTPUT_DIR,
    MODEL_REGISTRY,
)
from experiments.metrics import (
    compute_classification_metrics,
    load_jsonl,
    save_predictions_jsonl,
)


def _load_tokenizer(hf_id: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(hf_id)
    except Exception:
        # DeBERTa-v3 SentencePiece tokenizers occasionally require slow tokenizer fallback
        return AutoTokenizer.from_pretrained(hf_id, use_fast=False)


def _extract_frozen_embeddings(
    model_hf_id: str,
    texts: list[str],
    *,
    max_length: int = 256,
    batch_size: int = 32,
    device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Run a single frozen forward pass and return (mean_pooled_embeddings, elapsed_ms)."""
    import torch
    from transformers import AutoModel

    tokenizer = _load_tokenizer(model_hf_id)
    model = AutoModel.from_pretrained(model_hf_id)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    model.to(device)

    all_embeddings: list[np.ndarray] = []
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

            use_amp = device.startswith("cuda")
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**enc)
                token_emb = outputs.last_hidden_state  # [B, T, H]
                mask = enc["attention_mask"].unsqueeze(-1).float()  # [B, T, 1]
                summed = (token_emb * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                mean_pooled = summed / counts

            all_embeddings.append(mean_pooled.float().cpu().numpy())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return np.vstack(all_embeddings), elapsed_ms


def run_exp1_for_model(
    model_key: str,
    *,
    splits_dir: Path,
    output_dir: Path,
    max_length: int = 256,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    spec = MODEL_REGISTRY[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load_jsonl(splits_dir / "train.jsonl")
    test_rows = load_jsonl(splits_dir / "test.jsonl")
    journal_test_path = splits_dir / "journal_test.jsonl"
    journal_rows = load_jsonl(journal_test_path) if journal_test_path.is_file() else []

    print(f"\n[Exp 1 | {spec.display_name}] Extracting frozen embeddings on {device}...")
    x_train, train_ms = _extract_frozen_embeddings(
        spec.hf_id,
        [r["text"] for r in train_rows],
        max_length=max_length,
        batch_size=batch_size,
        device=device,
    )
    y_train = [int(r["label_id"]) for r in train_rows]

    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
    )
    probe.fit(x_train, y_train)

    model_out = output_dir / "exp1_baseline" / model_key
    model_out.mkdir(parents=True, exist_ok=True)

    results_by_split: dict[str, Any] = {}
    eval_sets = [("test", test_rows)]
    if journal_rows:
        eval_sets.append(("journal_test", journal_rows))

    for split_name, rows in eval_sets:
        x_eval, eval_ms = _extract_frozen_embeddings(
            spec.hf_id,
            [r["text"] for r in rows],
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
        t_pred = time.perf_counter()
        probs = probe.predict_proba(x_eval)
        preds = [int(probe.classes_[i]) for i in np.argmax(probs, axis=1)]
        confs = [float(p) for p in np.max(probs, axis=1)]
        pred_ms = (time.perf_counter() - t_pred) * 1000.0

        total_eval_ms = eval_ms + pred_ms
        ms_per_100 = round((total_eval_ms / max(1, len(rows))) * 100.0, 2)
        y_true = [int(r["label_id"]) for r in rows]
        metrics = compute_classification_metrics(y_true, preds)

        payload = {
            "experiment": "exp1_frozen_linear_probe",
            "model_key": model_key,
            "model_name": spec.display_name,
            "hf_id": spec.hf_id,
            "split": split_name,
            "device": device,
            "train_embedding_ms": round(train_ms, 2),
            "eval_total_ms": round(total_eval_ms, 2),
            "latency_ms_per_100": ms_per_100,
            "metrics": metrics,
        }
        (model_out / f"metrics_{split_name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_predictions_jsonl(
            model_out / f"predictions_{split_name}.jsonl",
            rows,
            preds,
            confidences=confs,
        )
        print(
            f"  [{split_name}] Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | Latency={ms_per_100:.1f} ms/100"
        )
        results_by_split[split_name] = payload

    return results_by_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 1 (Before Fine-Tuning): Frozen-backbone linear probe across candidate models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=DEFAULT_MODEL_KEYS,
        default=list(DEFAULT_MODEL_KEYS),
        help="Model keys to benchmark (default: all 4 models).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_DATA_DIR / "splits",
        help="Directory containing train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write Exp 1 metrics and predictions.",
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in args.models:
        run_exp1_for_model(
            key,
            splits_dir=args.splits_dir,
            output_dir=args.output_dir,
            max_length=args.max_length,
            batch_size=args.batch_size,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
