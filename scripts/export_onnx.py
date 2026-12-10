"""One-time CLI script to export and INT8-quantize xlm-roberta-base for offline CPU use.

Usage (requires requirements-export.txt installed once while online):
    python scripts/export_onnx.py
    python scripts/export_onnx.py --model-id cardiffnlp/twitter-xlm-roberta-base-sentiment --verify

After export completes, Nilay runs 100% offline using only `onnxruntime` and `tokenizers`
pointing at `models/xlm-roberta-base-int8/`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "xlm-roberta-base-int8"


def _select_quantization_config(mode: str):
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    if mode == "avx512":
        return AutoQuantizationConfig.avx512(is_static=False, per_channel=False)
    if mode == "avx512_vnni":
        return AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    if mode == "arm64":
        return AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    # Default: broad x86_64 Windows CPU compatibility (AVX2)
    return AutoQuantizationConfig.avx2(is_static=False, per_channel=False)


def export_and_quantize(
    model_id: str,
    output_dir: Path,
    quantize_mode: str = "avx2",
    keep_fp32: bool = False,
) -> Path:
    """Export an XLM-RoBERTa sequence classification model to ONNX and quantize to INT8."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Export dependencies are missing. Install them once with:\n"
            "  pip install -r requirements-export.txt\n"
            f"Original error: {exc}"
        ) from exc

    output_dir = output_dir.resolve()
    fp32_dir = output_dir / "_fp32_tmp"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Nilay Export] Exporting '{model_id}' to ONNX (FP32)...")
    t0 = time.perf_counter()
    ort_model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    ort_model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(output_dir)

    # Copy model config.json into final output directory
    fp32_config = fp32_dir / "config.json"
    if fp32_config.is_file():
        shutil.copy2(fp32_config, output_dir / "config.json")

    print(f"[Nilay Export] Applying dynamic INT8 quantization ({quantize_mode})...")
    quantizer = ORTQuantizer.from_pretrained(fp32_dir)
    qconfig = _select_quantization_config(quantize_mode)
    quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)

    if not keep_fp32:
        shutil.rmtree(fp32_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    quantized_path = output_dir / "model_quantized.onnx"
    size_mb = quantized_path.stat().st_size / (1024 * 1024) if quantized_path.exists() else 0.0
    print(
        f"[Nilay Export] Done in {elapsed:.1f}s -> {quantized_path} ({size_mb:.1f} MB)\n"
        "[Nilay Export] Nilay can now run 100% offline with NILAY_MOCK_NLP=0."
    )
    return quantized_path


def verify_offline_inference(output_dir: Path) -> None:
    """Run an offline smoke test on TagLish entries using OnnxXlmRobertaAnalyzer."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.nlp.onnx_analyzer import OnnxXlmRobertaAnalyzer

    samples = [
        "Sobrang pagod sa trabaho kanina, pero nagpapasalamat pa rin ako kasi natapos yung deadline!",
        "Grabe yung traffic pauwi, nakaka-stress naman talaga pero at least nakapag-pahinga na.",
    ]
    analyzer = OnnxXlmRobertaAnalyzer(model_dir=output_dir)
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
        description="Export and INT8-quantize xlm-roberta-base for offline Nilay CPU inference."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=(
            "Hugging Face model ID based on xlm-roberta-base "
            f"(default: {DEFAULT_MODEL_ID}; can also use 'xlm-roberta-base' or a local checkpoint)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Local destination directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--quantize-mode",
        choices=("avx2", "avx512", "avx512_vnni", "arm64"),
        default="avx2",
        help="CPU quantization instruction target (default: avx2)",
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
    )
    if args.verify:
        verify_offline_inference(args.output_dir)


if __name__ == "__main__":
    main()
