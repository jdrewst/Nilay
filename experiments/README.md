# Nilay — TagLish Emotion Classification Benchmark (VS Code → Google Colab)

This folder contains the reproducible **2-experiment benchmark** comparing 4 transformer models on **7-class TagLish emotion classification** (`joy`, `gratitude`, `calm`, `stress`, `anxiety`, `sadness`, `frustration`):

| Key | Model | Scope |
| :--- | :--- | :--- |
| `xlm-roberta` | `xlm-roberta-base` | Multilingual (100 languages incl. Tagalog & English) |
| `deberta-small` | `microsoft/deberta-v3-small` | English-only contrast baseline |
| `mdeberta-base` | `microsoft/mdeberta-v3-base` | Multilingual DeBERTa-v3 |
| `roberta-tagalog` | `jcblaise/roberta-tagalog-base` | Filipino / Tagalog (`TLUnified`) |

## Two Experiments
1. **Experiment 1 — Before Fine-Tuning (`exp1_baseline_probe.py`):**
   - Freezes 100% of each pretrained transformer's weights, extracts attention-masked mean-pooled embeddings, fits a balanced `LogisticRegression` linear probe on `train.jsonl`, and evaluates on `test.jsonl` (and optional `journal_test.jsonl`).
   - Gives an apples-to-apples measure of each model's raw pretrained representation quality on TagLish without random classification-head noise.
2. **Experiment 2 — After Fine-Tuning (`exp2_finetune.py`):**
   - Full end-to-end fine-tuning of all 4 models using identical hyperparameters (`max_length=256`, `lr=2e-5`, `batch_size=16`, `epochs=4`, class-weighted cross-entropy, best checkpoint selected by Validation Macro-F1).
3. **Side-by-Side Comparison (`evaluate.py`):**
   - Generates `comparison_test.csv` and `comparison_test.md` reporting Accuracy, Macro-F1, Weighted-F1, `Δ Macro-F1` (Exp 2 − Exp 1), and latency per 100 entries.

## Getting Your Training & Testing Data

1. **Starter Seed Dataset:** [data/experiments/taglish_journal_seed.csv](../data/experiments/taglish_journal_seed.csv) includes 70 balanced TagLish journal entries (10 per emotion) showing the exact CSV schema (`text,label,source`).
2. **Recommended Hybrid Mix (Colab):**
   `prepare_dataset.py --source hybrid` combines:
   - `brighter-dataset/BRIGHTER-emotion-categories` (`tgl` Tagalog split — SemEval-2025 Task 11)
   - `google-research-datasets/go_emotions` (`simplified`, mapped to Nilay's 7 emotions)
   - Your local TagLish CSV (`--local-file`)
3. **Recommended Gold Journal Test Set:**
   Create a separate CSV (e.g. `data/experiments/gold_journal_test.csv` with 150–300 real TagLish journal entries) and pass `--journal-test-file data/experiments/gold_journal_test.csv`. `prepare_dataset.py` automatically strips any overlapping texts from train/val to guarantee **zero data leakage**.

## Running on Google Colab (Free T4 GPU)

1. Edit scripts cleanly in **VS Code** and push to GitHub (or sync the `Nilay/` folder to Google Drive).
2. Open [colab_runner.ipynb](colab_runner.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
3. Run cells 1–8 in order; all splits, metrics, predictions, and fine-tuned checkpoints save directly to `/content/drive/MyDrive/Nilay_Experiments`.
4. Once you pick the winning model (`roberta-tagalog`), export it to INT8 ONNX via Cell 9 (or locally via `scripts/export_onnx.py`) and copy the folder into `models/roberta-tagalog-base-int8/` for 100% offline Nilay desktop inference.
