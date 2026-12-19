"""Experiment 2 (After Fine-Tuning): End-to-End Fine-Tuning Benchmark.

Fine-tunes each candidate model (XLM-RoBERTa, DeBERTa-v3-small, mDeBERTa-v3-base,
RoBERTa-Tagalog) on train.jsonl / val.jsonl using identical hyperparameters, inverse-frequency
class weights, and best-checkpoint selection by Validation Macro-F1.

Saves each best checkpoint cleanly (ready for scripts/export_onnx.py) and evaluates
immediately on test.jsonl (plus optional journal_test.jsonl).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_KEYS,
    DEFAULT_OUTPUT_DIR,
    EMOTION_LABELS,
    ID2LABEL,
    LABEL2ID,
    MODEL_REGISTRY,
)
from experiments.metrics import (
    compute_classification_metrics,
    load_jsonl,
    save_predictions_jsonl,
)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_tokenizer(hf_id: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(hf_id)
    except Exception:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=False)


def _compute_class_weights(label_ids: list[int], num_classes: int) -> list[float]:
    counts = Counter(label_ids)
    total = len(label_ids)
    weights: list[float] = []
    for idx in range(num_classes):
        cnt = counts.get(idx, 0)
        if cnt == 0:
            weights.append(1.0)
        else:
            weights.append(total / (num_classes * cnt))
    return weights


def run_exp2_for_model(
    model_key: str,
    *,
    splits_dir: Path,
    output_dir: Path,
    epochs: int = 4,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    _set_seed(seed)
    spec = MODEL_REGISTRY[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load_jsonl(splits_dir / "train.jsonl")
    val_rows = load_jsonl(splits_dir / "val.jsonl")
    test_rows = load_jsonl(splits_dir / "test.jsonl")
    journal_test_path = splits_dir / "journal_test.jsonl"
    journal_rows = load_jsonl(journal_test_path) if journal_test_path.is_file() else []

    print(f"\n[Exp 2 | {spec.display_name}] Fine-tuning {spec.hf_id} on {device}...")
    tokenizer = _load_tokenizer(spec.hf_id)

    def _to_hf_dataset(rows: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(
            [{"text": r["text"], "label": int(r["label_id"])} for r in rows]
        )
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = _to_hf_dataset(train_rows)
    val_ds = _to_hf_dataset(val_rows)

    class_weights = torch.tensor(
        _compute_class_weights([int(r["label_id"]) for r in train_rows], len(EMOTION_LABELS)),
        dtype=torch.float32,
    )

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    def compute_eval_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1).tolist()
        m = compute_classification_metrics(labels.tolist(), preds)
        return {
            "accuracy": m["accuracy"],
            "f1_macro": m["macro_f1"],
            "f1_weighted": m["weighted_f1"],
        }

    model = AutoModelForSequenceClassification.from_pretrained(
        spec.hf_id,
        num_labels=len(EMOTION_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    model_out = output_dir / "exp2_finetuned" / model_key
    ckpt_dir = model_out / "checkpoints"
    best_model_dir = model_out / "best_model"
    model_out.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(batch_size, 32),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        report_to="none",
        seed=seed,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_eval_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    t_train = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - t_train, 2)

    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    # Evaluate best fine-tuned checkpoint on test splits
    results_by_split: dict[str, Any] = {}
    eval_sets = [("test", test_rows)]
    if journal_rows:
        eval_sets.append(("journal_test", journal_rows))

    for split_name, rows in eval_sets:
        eval_ds = _to_hf_dataset(rows)
        t_eval = time.perf_counter()
        pred_out = trainer.predict(eval_ds)
        eval_ms = (time.perf_counter() - t_eval) * 1000.0

        logits = pred_out.predictions
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        preds = np.argmax(probs, axis=-1).tolist()
        confs = np.max(probs, axis=-1).tolist()
        y_true = [int(r["label_id"]) for r in rows]

        metrics = compute_classification_metrics(y_true, preds)
        ms_per_100 = round((eval_ms / max(1, len(rows))) * 100.0, 2)

        payload = {
            "experiment": "exp2_full_finetuning",
            "model_key": model_key,
            "model_name": spec.display_name,
            "hf_id": spec.hf_id,
            "checkpoint_dir": str(best_model_dir),
            "split": split_name,
            "device": device,
            "hyperparameters": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "max_length": max_length,
                "weight_decay": weight_decay,
                "seed": seed,
            },
            "train_seconds": train_seconds,
            "eval_total_ms": round(eval_ms, 2),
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
            f"Macro-F1={metrics['macro_f1']:.4f} | Latency={ms_per_100:.1f} ms/100 "
            f"(trained in {train_seconds:.1f}s)"
        )
        results_by_split[split_name] = payload

    # Free GPU VRAM cleanly before next model
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results_by_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 2 (After Fine-Tuning): Fine-tune candidate models on TagLish emotion data."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=DEFAULT_MODEL_KEYS,
        default=list(DEFAULT_MODEL_KEYS),
        help="Model keys to fine-tune (default: all 4 models).",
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
        help="Directory to save checkpoints, metrics, and predictions.",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in args.models:
        run_exp2_for_model(
            key,
            splits_dir=args.splits_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
