# Nilay — Project Documentation

> **Project Overview:** Nilay is a privacy-first, offline desktop application engineered to automate personal journal auditing and emotional trend tracking. It directly addresses the cognitive strain of manually parsing unstructured, cross-lingual TagLish (Tagalog–English) text collections. By ingesting raw daily logs, the application eliminates a tedious 2-to-3-hour manual review process and transforms a month’s worth of data into structured, visual assessment reports in less than 10 minutes.  
> **Stack:** Python, FastAPI, `pywebview`, SQLite (WAL), ONNX Runtime (INT8), Hugging Face `tokenizers` / `transformers` / `optimum`, Vanilla JS + Locally Bundled Chart.js

---

## 1. Problem Statement & Constraints

### Problem
This project grew directly out of personal experience keeping daily reflections written in unstructured, cross-lingual **TagLish** (Tagalog–English). At the end of every month, reviewing those accumulated daily logs to understand emotional patterns, recurring stressors, and personal progress was a **tedious 2-to-3-hour manual auditing process** that caused noticeable cognitive strain.

Automating this personal workflow with off-the-shelf journaling or AI tools ran into three obstacles:

1. **Cognitive Strain of Manual Monthly Auditing:** Reading back through dozens of unstructured `.md`, `.txt`, and `.csv` daily logs—tracking emotional shifts, pinpointing recurring triggers, and summarizing monthly takeaways by hand—takes hours and makes consistent monthly reflection hard to sustain.
2. **Linguistic Mismatch in Standard NLP Pipelines:** Most off-the-shelf sentiment/emotion tools assume clean English text and apply English-only stopword removal, stemming, or lemmatization. On natural TagLish entries, those steps break Tagalog morphology—mangling affixes (*nag-*, *mag-*, *nakaka-*, *pinaka-*), reduplications (*araw-araw*, *paulit-ulit*), hyphenated code-switched compounds (*nakaka-stress*, *mag-overtime*), and discourse particles (*naman, pala, kasi, lang, sana, nga*) that carry essential emotional nuance.
3. **Privacy Risk of Cloud AI:** Personal journals hold deeply private reflections about mental health, work, and family. Uploading raw daily logs to external cloud APIs or third-party servers was a non-starter.

**Nilay** solves this by ingesting raw daily TagLish logs locally and transforming a full month's worth of unstructured entries into structured, visual assessment reports in **under 10 minutes**—completely offline.

### Project Constraints
- **End-to-End Turnaround (< 10 Minutes per Month of Logs):**
  - Must compress a 2-to-3-hour manual review workflow into a sub-10-minute automated batch audit (ingestion, deduplication, sentiment/emotion inference, theme extraction, trend charting, and printable monthly assessment report).
- **100% Offline & Local-First Privacy (`src/config.py`, `src/api/app.py`, `src/main.py`):**
  - Zero external API calls and zero telemetry (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`).
  - Local FastAPI server hard-bound strictly to loopback `127.0.0.1` on an ephemeral free port.
  - Strict HTTP security headers on every response: `Content-Security-Policy: default-src 'self'`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`.
  - All frontend assets—including `chart.umd.min.js`—are bundled locally with zero CDN calls.
- **CPU-Only Local Inference Footprint (`requirements.txt`, `scripts/export_onnx.py`):**
  - Must run smoothly on standard consumer CPUs (Windows x86_64) without requiring a local GPU or installing PyTorch/Transformers at runtime.
  - Production inference relies strictly on `onnxruntime` (CPUExecutionProvider) + `tokenizers` with dynamically INT8-quantized weights, paired with a zero-weight `NILAY_MOCK_NLP=1` mode for immediate offline testing and CI.
- **TagLish Linguistic Preservation (`src/nlp/preprocess.py`, `src/ingestion/date_parser.py`):**
  - Preprocessing must never apply English-only stopword stripping or stemming/lemmatization to model inputs.
  - Ingestion must gracefully handle messy, unstructured `.md`, `.txt`, and `.csv` journal files, including Tagalog month names (*Enero*–*Disyembre*), undated entries, and duplicate re-imports.
- **Zero-Cost Training Infrastructure (`experiments/colab_runner.ipynb`):**
  - Model benchmarking and fine-tuning must run within **Google Colab's Free Tesla T4 GPU** tier (15 GB VRAM) with persistent checkpoints saved to Google Drive.

---

## 2. System Architecture

### End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph UI_IN["1. User Input (pywebview Desktop Shell)"]
        A1["Batch File Upload (.md, .txt, .csv) - POST /api/ingest"]
        A2["Direct Journal Composer - POST /api/entries"]
    end

    subgraph PREP["2. Ingestion & TagLish-Safe Preprocessing"]
        B1["Format Parsers & Bilingual Date Extractor (src/ingestion/parsers.py, date_parser.py)"]
        B2["TagLish NFC Normalization - Keeps Affixes & Particles (src/nlp/preprocess.py)"]
        B3["SHA-256 Deduplication Hash of Date + Text (src/ingestion/hasher.py)"]
    end

    subgraph ML["3. Offline Sentiment, Emotion & Theme Models"]
        C1["NLP Engine Factory (src/nlp/engine.py)"]
        C2["ONNX INT8 RoBERTa-Tagalog CPU Engine (src/nlp/onnx_analyzer.py)"]
        C3["TagLish Emotion Lexicon & Affix/Negation Rules (src/nlp/mock_analyzer.py)"]
        C4["TagLish Smooth TF-IDF Theme Extractor (src/nlp/themes.py)"]
    end

    subgraph DB["4. Local Database / Storage (SQLite WAL)"]
        D1[("nilay.db: entries, audit_runs, entry_analyses, latest_entry_analyses view")]
    end

    subgraph UI_OUT["5. Offline Analytics UI (127.0.0.1 + Local Chart.js)"]
        E1["Dashboard KPIs & Daily Emotional Trend Line (GET /api/health, /api/trends)"]
        E2["Sentiment Doughnut, Emotion Bar Chart & TagLish Theme Chips"]
        E3["Audited Entries & Printable Monthly Assessment Report (GET /api/reports/monthly)"]
    end

    A1 --> B1 --> B2 --> B3 --> D1
    A2 --> B2
    D1 -->|"POST /api/audits/run or auto_analyze"| C1
    C1 --> C2
    C1 --> C3
    C2 --> C3
    C2 --> C4
    C3 --> C4
    C4 -->|"Persist sentiment, emotions, confidence & themes"| D1
    D1 --> E1
    D1 --> E2
    D1 --> E3
```

### How the ML Pipeline Connects to the Application Layer
1. **Desktop Bootstrapping (`src/main.py` → `src/api/app.py`):**
   - `src/main.py` enforces offline environment variables, allocates an ephemeral TCP port strictly on `127.0.0.1`, starts `uvicorn` in a background daemon thread serving the FastAPI app, waits for `GET /api/health`, and opens a native `pywebview` window pointing to `http://127.0.0.1:<port>` (a `--headless` flag is also supported for browser/CLI use).
   - `create_app()` initializes three shared singletons on `app.state`: `Database` (`nilay.db` in SQLite WAL mode with foreign keys enabled), `JournalRepository`, and a `BaseAnalyzer` instance returned by `create_analyzer(config)`.
2. **Decoupled Inference Contract (`src/nlp/engine.py`):**
   - The application layer depends only on the `BaseAnalyzer` interface (`is_ready()`, `analyze_batch()`, `analyze_one()`), returning standardized `AnalysisResult` objects (`sentiment_label`, `sentiment_score`, `primary_emotion`, `emotion_scores`, `confidence`, `keywords`).
   - Switching between the production **INT8 ONNX engine** (`OnnxRobertaTagalogAnalyzer`, lazy-loaded on first inference) and the lightweight **Mock engine** (`MockTagLishAnalyzer`) requires only toggling `NILAY_MOCK_NLP=0/1` with zero API or UI changes.
3. **Request-to-Inference Flows (`src/api/routes.py`):**
   - **Direct Entry (`POST /api/entries`):** Normalizes and inserts a single entry into SQLite; if `auto_analyze=True` and the engine is ready, immediately runs `analyzer.analyze_one()`, records a 1-entry `audit_runs` row, and persists the result in `entry_analyses`.
   - **Batch Audit (`POST /api/audits/run`):** Queries `JournalRepository.get_entries_for_audit()` for unaudited entries (or all entries in scope when `reanalyze=True`), executes chunked CPU inference (`batch_size=8`) via `analyzer.analyze_batch()`, atomically saves all rows into `entry_analyses`, and records execution latency (`duration_ms`) and status (`completed`/`failed`) in `audit_runs`.
4. **Read-Optimized Analytics Layer (`src/storage/repository.py`):**
   - Dashboard endpoints (`GET /api/trends`, `GET /api/entries`, `GET /api/months`, `GET /api/reports/monthly/{month}`) query the SQLite `latest_entry_analyses` view directly. This separates ML compute from UI rendering so switching months, charting daily polarity trends, inspecting recurring TagLish themes, and printing monthly assessment reports happen instantaneously offline.

---

## 3. Data Source

Instead of fragile ad-hoc web scraping—which introduces noisy labels, HTML artifacts, and privacy/ToS concerns for personal diary text—Nilay builds its benchmark and training corpus programmatically via `experiments/prepare_dataset.py` using a **Hybrid Dataset Strategy** (`--source hybrid`) that combines two peer-reviewed open Hugging Face datasets with curated domain-specific TagLish journal entries:

1. **BRIGHTER Tagalog (`brighter-dataset/BRIGHTER-emotion-categories`, `"tgl"` split — SemEval-2025 Task 11):**
   - Provides authentic Tagalog/Filipino emotion-labeled text.
   - Multi-label rows are filtered to clean **single-label** instances and mapped to Nilay's 7-class schema: `joy → joy`, `sadness → sadness`, `fear → anxiety`, and `anger` / `disgust → frustration`.
2. **GoEmotions (`google-research-datasets/go_emotions`, `"simplified"` config):**
   - Provides broad English emotional coverage (28 fine-grained labels) to strengthen the English half of TagLish code-switching.
   - Single-label rows are mapped cleanly into 6 of Nilay's 7 emotions:
     - `joy`, `excitement`, `amusement`, `pride` → `joy`
     - `gratitude`, `admiration` → `gratitude`
     - `relief`, `neutral`, `optimism` → `calm`
     - `nervousness`, `fear` → `anxiety`
     - `sadness`, `grief`, `disappointment`, `remorse` → `sadness`
     - `anger`, `annoyance`, `disapproval`, `disgust` → `frustration`
   - *Design Note:* Because neither BRIGHTER nor GoEmotions contains a standalone `stress` class, the `stress` category is anchored by Nilay's curated TagLish journal data and balanced during training via class-weighted loss.
3. **Curated Local TagLish Journal Seed (`data/experiments/taglish_journal_seed.csv`):**
   - **70 balanced TagLish journal entries** (10 entries per class across all 7 emotions: `joy`, `gratitude`, `calm`, `stress`, `anxiety`, `sadness`, `frustration`) authored in CSV format (`text,label,source`).
   - Captures realistic Filipino daily life (commuting/EDSA traffic, work deadlines/overtime, family dinners, career anxiety, personal wins) using natural Tagalog–English code-switching, affixes, and particles.
4. **Dedicated Held-Out Gold Journal Test Set (Optional `--journal-test-file`):**
   - `prepare_dataset.py` supports an independent CSV/JSONL of real TagLish journal entries (recommended 150–300 entries) saved as `journal_test.jsonl` for unbiased domain evaluation.
5. **End-to-End App Sample & Default Export Checkpoint:**
   - `data/sample_taglish_journals.md` contains 15 realistic November 2026 TagLish journal entries for testing the desktop app UI and monthly reports.
   - `scripts/export_onnx.py` defaults to `jcblaise/roberta-tagalog-base` and accepts any local fine-tuned 7-class emotion checkpoint via `--model-id` (e.g., `exp2_finetuned/roberta-tagalog/best_model`), outputting to `models/roberta-tagalog-base-int8/`.

### How the Collection / Ingestion Process Works
- **Automated Programmatic Retrieval (No Manual Scraping):** External corpora are fetched reproducibly via the Hugging Face `datasets.load_dataset()` API inside Google Colab (`experiments/prepare_dataset.py`), eliminating brittle HTML scrapers and ensuring exact reproducibility across runs (`--seed 42`).
- **Volume Capping:** External datasets are randomly sampled and capped per class (`--max-per-class-external 350`) so high-volume English Reddit samples do not overwhelm Tagalog and TagLish journal signals.
- **Label Canonicalization:** Incoming labels from local CSV/JSONL files pass through `canonicalize_label()` using `LABEL_ALIASES` (e.g., `happy → joy`, `burnout/overwhelmed → stress`, `angry → frustration`) to ensure consistent 7-class indexing (`LABEL2ID`).

---

## 4. Model Selection & Data Pipeline

### Why These Models Were Chosen Over Alternatives

#### 1. Transformer Candidate Comparison (`experiments/config.py`)
Nilay benchmarks **4 pretrained encoder transformers** rather than committing blindly to a single architecture:

| Model Key | Hugging Face ID | Language Scope | Role in Selection |
| :--- | :--- | :--- | :--- |
| `roberta-tagalog` | `jcblaise/roberta-tagalog-base` | Filipino / Tagalog (`TLUnified`) | **Selected production model.** Achieved the highest fine-tuned Macro-F1 (`0.6312`) and lowest inference latency (`92.04 ms / 100 entries`), with a compact ~50k vocabulary that yields a smaller, faster INT8 ONNX footprint on CPU-only Windows. |
| `xlm-roberta` | `xlm-roberta-base` | Multilingual (100 languages incl. Tagalog & English) | Strong multilingual runner-up (`0.5413` Exp 1 Macro-F1, `0.6626` Exp 2 Accuracy), but lower Exp 2 Macro-F1 (`0.5584`) on minority TagLish classes and larger 250k-token embedding table. |
| `deberta-small` | `microsoft/deberta-v3-small` | English-only | Lightweight contrast baseline; demonstrates lower pretrained TagLish Macro-F1 (`0.3811`) compared to Filipino/multilingual encoders. |
| `mdeberta-base` | `microsoft/mdeberta-v3-base` | Multilingual DeBERTa-v3 (100 languages) | High-capacity multilingual challenger using disentangled relative attention; eliminated due to lowest Macro-F1 (`0.4885`) and ~2× slower latency (`183.15 ms / 100`). |

#### 2. Why Quantized Encoder Transformers Instead of Alternatives
- **vs. Cloud LLMs (OpenAI / Gemini APIs):** Disqualified by the 100% offline privacy constraint.
- **vs. Local 7B+ LLMs (Ollama / llama.cpp):** Require 4–8+ GB RAM/VRAM and high per-entry latency when batch-auditing dozens of monthly journal logs on standard laptops. An INT8-quantized `jcblaise/roberta-tagalog-base` ONNX model uses a fraction of the memory footprint (~125 MB) and executes fast batched CPU inference (`batch_size=8`, `max_length=256`, `ORT_ENABLE_ALL`) using only `onnxruntime` and `tokenizers`.
- **vs. Pure Lexicon / Bag-of-Words Models:** Pure lexicons fail on contextual polarity shifts and sarcasm. Nilay retains a deterministic TagLish lexicon (`src/nlp/mock_analyzer.py`) strictly as (a) an offline zero-weight dev/test engine (`NILAY_MOCK_NLP=1`) and (b) a lightweight emotion-cue helper blended with 3-class ONNX sentiment polarity (supporting `mixed` emotion detection when strong positive and negative signals co-occur).
- **Topic / Theme Extraction (`src/nlp/themes.py`) vs. Neural Topic Models (BERTopic / LDA):** Monthly personal journals typically contain 10–30 entries—far too small for LDA or UMAP/HDBSCAN clustering to produce stable topics. Nilay instead uses a **TagLish-safe corpus-aware smooth TF-IDF unigram/bigram extractor** with a `1.25×` phrase boost for hyphenated TagLish compounds (*nakaka-stress*, *mag-overtime*) and multi-word phrases, plus redundant-unigram suppression.

---

### Handling the Messy Parts (Data Pipeline)

1. **TagLish-Safe Text Cleaning (`src/nlp/preprocess.py` & `experiments/config.py`):**
   - Applies Unicode `NFC` normalization, unifies line endings (`\r\n`/`\r` → `\n`), strips invisible control characters (`\x00-\x08`, zero-width spaces `\u200b-\u200f`, BOM `\ufeff`), collapses repeated spaces/tabs, and caps consecutive blank lines to two.
   - **Strictly preserves** casing, punctuation (`!`, `?`, `...`), emojis, Tagalog affixes (*nagpapasalamat*, *nakakapagod*), reduplications (*araw-araw*), hyphenated TagLish compounds (*nakaka-stress*, *mag-overtime*), and discourse particles (*naman, pala, kasi, lang, sana, nga*).
   - Minimal bilingual structural glue words (`_STRUCTURAL_GLUE`) are filtered **only** for display theme extraction—never stripped from text fed to the transformer.
2. **Tokenization:**
   - **Lexicon / Word Counting / Themes:** Regex `_TAGLISH_TOKEN_RE = r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ]+)*"` keeps hyphenated TagLish compounds and English contractions intact as single tokens.
   - **Local ONNX Inference:** Loads `tokenizer.json` directly from disk via Hugging Face `tokenizers` (`Tokenizer.from_file`) with `max_length=256`, `<pad>` padding, and truncation—requiring zero network access.
   - **Colab Training Compatibility (`load_pretrained_tokenizer`):** Explicitly loads `DebertaV2Tokenizer` (`use_fast=False`) for DeBERTa-v3 checkpoints to avoid a known `tiktoken` fast-tokenizer parsing crash on binary `spm.model` files.
3. **Unstructured & Noisy Journal Entries (`src/ingestion/`):**
   - **Encoding Resilience:** Decodes uploaded bytes sequentially through `utf-8-sig` → `utf-8` → `cp1252` → `latin-1` → UTF-8 replacement.
   - **Multi-Format Parsing (`parsers.py`):**
     - *Markdown (`.md`, `.markdown`):* Splits on dated `#`/`##`/`###` headings or horizontal rules (`---`, `***`, `===`), separating document titles from entry dates/titles.
     - *Plain Text (`.txt`):* Detects standalone date headers (`Date: ...`, `[Nov 1, 2026]`, `2026-11-01`) while ignoring narrative sentences that happen to mention dates.
     - *CSV (`.csv`):* Auto-detects date, text, and title columns across English and Tagalog aliases (e.g., `petsa`, `pamagat`, `entry`, `journal`, `content`).
   - **Bilingual Date Recovery (`date_parser.py`):** Parses ISO (`YYYY-MM-DD`), compact filename dates (`YYYYMMDD`), English months, Tagalog months (*Enero*–*Disyembre*), and slash dates (`MM/DD/YYYY` with `DD/MM/YYYY` fallback). Falls back from explicit heading date → filename date → `entry_month="undated"` with non-fatal warnings.
   - **Deterministic Deduplication (`hasher.py`):** Computes `SHA-256(entry_date + "\n" + normalized_text)` enforced by a SQLite `UNIQUE` constraint (`INSERT OR IGNORE`), preventing duplicate imports while allowing identical text written on different dates.
4. **Leakage-Free Training / Validation / Test Splits (`experiments/prepare_dataset.py`):**
   - Normalizes all texts first, then deduplicates globally using lowercase SHA-256 text hashes (`deduplicate_records`).
   - If a dedicated `--journal-test-file` is provided, any text whose hash appears in `journal_test.jsonl` is **removed from the training/validation/test pool** prior to splitting to guarantee zero cross-split data leakage.
   - Applies deterministic **70% Train / 15% Validation / 15% Test** per-class stratified splitting (`seed=42`), ensuring all 7 emotions are represented across splits, and exports `train.jsonl`, `val.jsonl`, `test.jsonl`, optional `journal_test.jsonl`, and `dataset_summary.json`.

---

## 5. Training & Iteration

### Experimentation Process: Baseline vs. Final Model
Nilay implements a reproducible **2-experiment benchmarking pipeline** (`experiments/`) comparing all 4 candidate models under identical splits and evaluation metrics (`Accuracy`, `Macro-F1`, `Weighted-F1`, per-class P/R/F1, confusion matrix, and inference latency per 100 entries):

1. **Experiment 1 — Baseline / Before Fine-Tuning (`experiments/exp1_baseline_probe.py`):**
   - Freezes **100% of each pretrained transformer's weights** (`requires_grad = False`).
   - Extracts attention-masked mean-pooled `last_hidden_state` embeddings (`max_length=256`, `batch_size=32`, CUDA AMP).
   - Fits a standardized, class-balanced linear probe (`StandardScaler` + `LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=42)`) on `train.jsonl` and evaluates on `test.jsonl` (and optional `journal_test.jsonl`).
   - *Purpose:* Establishes a fair, zero-noise baseline of each model's raw pretrained TagLish representation quality before gradient updates.
2. **Experiment 2 — End-to-End Fine-Tuning (`experiments/exp2_finetune.py`):**
   - Performs full end-to-end fine-tuning of `AutoModelForSequenceClassification` (7 emotion classes) across all 4 models on the exact same splits.
   - Selects the best checkpoint per model by **Validation Macro-F1** and saves each `best_model/` directory ready for ONNX export.
3. **Side-by-Side Comparison (`experiments/evaluate.py` & `experiments/metrics.py`):**
   - Aggregates saved Exp 1 and Exp 2 JSON metrics into `comparison_test.csv` and `comparison_test.md`, computing `Δ Accuracy` and `Δ Macro-F1` (`Exp 2 − Exp 1`) and ranking models by Exp 2 Macro-F1.

#### Benchmark Results Summary (`test` split — Google Colab Tesla T4 GPU)

| Model | Exp 1 Acc (Baseline) | Exp 1 Macro-F1 | Exp 2 Acc (Fine-Tuned) | Exp 2 Macro-F1 | Δ Macro-F1 | Exp 2 Latency / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoBERTa-Tagalog Base** (`jcblaise/roberta-tagalog-base`) | 0.4387 | 0.5157 | 0.6166 | **0.6312** | **+0.1155** | **92.04 ms** |
| **DeBERTa-v3 Small** (`microsoft/deberta-v3-small`) | 0.4448 | 0.3811 | 0.6595 | 0.5652 | +0.1841 | 92.63 ms |
| **XLM-RoBERTa Base** (`xlm-roberta-base`) | **0.4663** | **0.5413** | **0.6626** | 0.5584 | +0.0171 | 98.18 ms |
| **mDeBERTa-v3 Base** (`microsoft/mdeberta-v3-base`) | 0.3405 | 0.3876 | 0.5767 | 0.4885 | +0.1009 | 183.15 ms |

*Selection Outcome:* **`jcblaise/roberta-tagalog-base`** was selected as Nilay's production model based on achieving the highest fine-tuned **Macro-F1 (`0.6312`)** across all 7 emotions and the fastest inference latency (`92.04 ms / 100 entries`), alongside a compact vocabulary well-suited for INT8 ONNX CPU deployment.

### Key Training & Deployment Decisions
- **Controlled Hyperparameters & Regularization (`exp2_finetune.py`):**
  - Standardized across all 4 models: `epochs=4`, `batch_size=16` (eval batch size `32`), `learning_rate=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, `max_length=256`, `seed=42`, dynamic batch padding (`DataCollatorWithPadding`), and `EarlyStoppingCallback(early_stopping_patience=2)`.
  - Checkpoint selection uses `load_best_model_at_end=True` with `metric_for_best_model="f1_macro"` and `save_total_limit=1` to preserve Colab/Drive storage while preventing overfitting.
- **Handling Class Imbalance:**
  - Because `stress` appears only in the local TagLish seed CSV while other classes receive up to 350 external samples each from BRIGHTER and GoEmotions, raw accuracy would mask minority-class failure.
  - Mitigated via three mechanisms: (1) capping external classes (`--max-per-class-external 350`), (2) `class_weight="balanced"` in Exp 1's linear probe, and (3) a custom `WeightedTrainer` in Exp 2 that computes inverse-frequency class weights (`w_c = N / (K × count_c)`) inside `nn.CrossEntropyLoss(weight=class_weights)`, combined with Macro-F1 checkpointing.
- **Cloud GPU Training → Local INT8 Quantized Export:**
  - **Training (`experiments/colab_runner.ipynb`):** Code is developed and unit-tested locally in VS Code (`pytest -v`, including `tests/test_experiments.py`), synced to Colab via GitHub, and executed on a free **Tesla T4 GPU** using mixed precision (`fp16=True`), explicit VRAM garbage collection (`del trainer, model; gc.collect(); torch.cuda.empty_cache()`) between models, and Google Drive persistence (`/content/drive/MyDrive/Nilay_Experiments`).
  - **Export & Quantization (`scripts/export_onnx.py`):** The selected fine-tuned `jcblaise/roberta-tagalog-base` checkpoint is exported once to FP32 ONNX via `ORTModelForSequenceClassification(..., export=True)` and dynamically quantized to **INT8** via `ORTQuantizer` (`AutoQuantizationConfig.avx2(is_static=False, per_channel=False)` by default for broad Windows x86_64 compatibility, with `avx512`, `avx512_vnni`, and `arm64` flags available). Intermediate FP32 artifacts (`_fp32_tmp/`) are automatically deleted, leaving only `model_quantized.onnx`, `tokenizer.json`, and `config.json` in `models/roberta-tagalog-base-int8/`.
  - **Offline Verification:** Running `python scripts/export_onnx.py --model-id <best_model_dir> --verify` executes an offline CPU smoke test on real TagLish journal sentences through `OnnxRobertaTagalogAnalyzer` (which natively decodes the 7-class emotion logits and derives polarity + mixed-emotion signals) before deploying to the desktop app with `NILAY_MOCK_NLP=0`.
