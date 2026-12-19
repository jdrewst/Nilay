# Nilay

**Nilay** is a privacy-first, 100% offline desktop application in Python that automates personal journal auditing and emotional trend tracking for **TagLish (Tagalog–English)** daily logs.

## Core Guarantees
- **100% Offline & Local-First:** Zero external API calls, zero telemetry, locally bundled Chart.js, strict Content-Security-Policy (`default-src 'self'`), and server binding locked strictly to `127.0.0.1`.
- **TagLish-Safe NLP:** Preserves Tagalog affixes (*nag-, mag-, nakaka-, pinaka-*), discourse particles (*naman, pala, kasi, lang, sana, nga*), punctuation, and code-switched phrasing without English-only stopword stripping or stemming.
- **CPU-Friendly INT8 Inference:** Designed for INT8-quantized `jcblaise/roberta-tagalog-base` via `onnxruntime`, plus a lightweight `NILAY_MOCK_NLP=1` mode for immediate offline testing without downloading model weights.

## Quickstart (Windows PowerShell)

1. Activate the virtual environment:
   ```powershell
   .\.Nilay-venv\Scripts\Activate.ps1
   ```
2. Install core dependencies (if not yet installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the desktop app immediately in Mock NLP mode:
   ```powershell
   $env:NILAY_MOCK_NLP = "1"
   python -m src.main
   ```
   Or run headless (local browser on `127.0.0.1`):
   ```powershell
   python -m src.main --mock-nlp --headless --port 8765
   ```
4. Try uploading `data/sample_taglish_journals.md` in the UI and clicking **Run Batch Audit**.

## Exporting INT8 `roberta-tagalog-base` for Full Offline Inference

Run once to export and dynamically INT8-quantize your fine-tuned RoBERTa-Tagalog checkpoint into `models/roberta-tagalog-base-int8/`:

```powershell
pip install -r requirements-export.txt
python scripts/export_onnx.py --model-id .\path\to\roberta-tagalog\best_model --verify
```

Once exported, run Nilay completely offline without `NILAY_MOCK_NLP`:

```powershell
$env:NILAY_MOCK_NLP = "0"
python -m src.main
```

## Running Tests

```powershell
$env:NILAY_MOCK_NLP = "1"
pytest -v
```
