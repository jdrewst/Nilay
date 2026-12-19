"""One-time CLI script to export and INT8-quantize RoBERTa-Tagalog for offline CPU use.

Supports two export backends:
- `auto` (default): Uses `optimum` if cleanly installed, otherwise falls back seamlessly
  to native `torch.onnx.export` + `onnxruntime.quantization.quantize_dynamic` (immune to
  `optimum` / `huggingface_hub` version mismatches on Colab).
- `native`: Forces native PyTorch ONNX export + ONNX Runtime INT8 dynamic quantization.
- `optimum`: Forces Hugging Face Optimum ONNX export + ORTQuantizer.

Usage:
    python scripts/export_onnx.py --model-id ./path/to/roberta-tagalog/best_model --verify
    python scripts/export_onnx.py --backend native --model-id ./best_model --verify

After export completes, Nilay runs 100% offline using only `onnxruntime` and `tokenizers`
pointing at `models/roberta-tagalog-base-int8/`.
"""

from __future__ import annotations

import argparse
import inspect
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "jcblaise/roberta-tagalog-base"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "roberta-tagalog-base-int8"


def _select_quantization_config(mode: str):
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    if mode == "avx512":
        return AutoQuantizationConfig.avx512(is_static=False, per_channel=False)
    if mode == "avx512_vnni":
        return AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    if mode == "arm64":
        return AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    return AutoQuantizationConfig.avx2(is_static=False, per_channel=False)


def _export_with_optimum(
    model_id: str,
    output_dir: Path,
    fp32_dir: Path,
    quantize_mode: str,
) -> Path:
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from transformers import AutoTokenizer

    print(f"[Nilay Export | optimum] Exporting '{model_id}' to ONNX (FP32)...")
    ort_model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    ort_model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(output_dir)

    fp32_config = fp32_dir / "config.json"
    if fp32_config.is_file():
        shutil.copy2(fp32_config, output_dir / "config.json")

    print(f"[Nilay Export | optimum] Applying dynamic INT8 quantization ({quantize_mode})...")
    quantizer = ORTQuantizer.from_pretrained(fp32_dir)
    qconfig = _select_quantization_config(quantize_mode)
    quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)
    return output_dir / "model_quantized.onnx"


def _export_with_native_torch(
    model_id: str,
    output_dir: Path,
    fp32_dir: Path,
) -> Path:
    try:
        import onnx  # noqa: F401
        import torch
        import torch.nn as nn
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Native ONNX export requires `torch`, `transformers`, `onnx`, and `onnxruntime`.\n"
            "Install them with: pip install onnx onnxruntime transformers torch\n"
            f"Original error: {exc}"
        ) from exc

    print(f"[Nilay Export | native] Loading '{model_id}' on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    model.to("cpu")

    # Save tokenizer.json & config.json locally for 100% offline inference
    tokenizer.save_pretrained(output_dir)
    model.config.save_pretrained(output_dir)

    class _LogitsWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = _LogitsWrapper(model)
    dummy = tokenizer(
        "Sobrang pagod sa trabaho pero nagpapasalamat pa rin naman!",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=32,
    )
    input_ids = dummy["input_ids"].to(torch.int64)
    attention_mask = dummy["attention_mask"].to(torch.int64)

    fp32_onnx = fp32_dir / "model.onnx"
    quantized_onnx = output_dir / "model_quantized.onnx"

    print(f"[Nilay Export | native] Tracing FP32 ONNX -> {fp32_onnx} ...")
    export_kwargs = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 14,
        "do_constant_folding": True,
    }
    # Prefer stable legacy TorchScript ONNX exporter on PyTorch 2.5+
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(fp32_onnx),
            **export_kwargs,
        )

    print(f"[Nilay Export | native] Applying dynamic INT8 quantization -> {quantized_onnx} ...")
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(quantized_onnx),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    return quantized_onnx


def export_and_quantize(
    model_id: str,
    output_dir: Path,
    quantize_mode: str = "avx2",
    keep_fp32: bool = False,
    backend: str = "auto",
) -> Path:
    """Export a RoBERTa-Tagalog sequence classification model to ONNX and quantize to INT8."""
    output_dir = output_dir.resolve()
    fp32_dir = output_dir / "_fp32_tmp"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    if backend == "optimum":
        quantized_path = _export_with_optimum(model_id, output_dir, fp32_dir, quantize_mode)
    elif backend == "native":
        quantized_path = _export_with_native_torch(model_id, output_dir, fp32_dir)
    else:
        try:
            quantized_path = _export_with_optimum(model_id, output_dir, fp32_dir, quantize_mode)
        except Exception as exc:
            print(
                f"[Nilay Export] Optimum backend unavailable ({exc}); "
                "falling back to native PyTorch ONNX + onnxruntime INT8 quantization."
            )
            quantized_path = _export_with_native_torch(model_id, output_dir, fp32_dir)

    if not keep_fp32:
        shutil.rmtree(fp32_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    size_mb = quantized_path.stat().st_size / (1024 * 1024) if quantized_path.exists() else 0.0
    print(
        f"[Nilay Export] Done in {elapsed:.1f}s -> {quantized_path} ({size_mb:.1f} MB)\n"
        "[Nilay Export] Nilay can now run 100% offline with NILAY_MOCK_NLP=0."
    )
    return quantized_path


def verify_offline_inference(output_dir: Path) -> None:
    """Run an offline smoke test on TagLish entries using OnnxRobertaTagalogAnalyzer."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.nlp.onnx_analyzer import OnnxRobertaTagalogAnalyzer

    samples = [
        "Sobrang pagod sa trabaho kanina, pero nagpapasalamat pa rin ako kasi natapos yung deadline!",
        "Grabe yung traffic pauwi, nakaka-stress naman talaga pero at least nakapag-pahinga na.",
    ]
    analyzer = OnnxRobertaTagalogAnalyzer(model_dir=output_dir)
    t0 = time.perf_counter()
    results = analyzer.analyze_batch(samples)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Nilay Verify] Offline CPU inference succeeded in {elapsed_ms:.1f} ms:")
    for idx, res in enumerate(results, start=1):
        print(
            f"  Entry {idx}: sentiment={res.sentiment_label} ({res.sentiment_score:+.3f}), "
            f"emotion={res.primary_emotion}, conf={res.confidence:.2f}, themes={res.keywords}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and INT8-quantize RoBERTa-Tagalog for offline Nilay CPU inference."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=(
            "Local fine-tuned RoBERTa-Tagalog checkpoint directory or Hugging Face model ID "
            f"(default: {DEFAULT_MODEL_ID})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Local destination directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "optimum"),
        default="auto",
        help="Export backend: 'auto' (tries optimum, falls back to native PyTorch+ORT), 'native', or 'optimum'.",
    )
    parser.add_argument(
        "--quantize-mode",
        choices=("avx2", "avx512", "avx512_vnni", "arm64"),
        default="avx2",
        help="CPU quantization instruction target when using optimum backend (default: avx2)",
    )
    parser.add_argument(
        "--keep-fp32",
        action="store_true",
        help="Retain intermediate FP32 ONNX files under _fp32_tmp/",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a local offline TagLish inference smoke check after quantization",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_and_quantize(
        model_id=args.model_id,
        output_dir=args.output_dir,
        quantize_mode=args.quantize_mode,
        keep_fp32=args.keep_fp32,
        backend=args.backend,
    )
    if args.verify:
        verify_offline_inference(args.output_dir)


if __name__ == "__main__":
    main()
