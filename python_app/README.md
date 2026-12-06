# Bhagavad Gita Mindfulness Analyzer (`python_app/`)

A clean, modular, college-project-friendly **Streamlit + Python NLP application** that trains, compares, explains, and deploys **4 BERT-family Transformer models** (**BERT, RoBERTa, DeBERTa-v3, SBERT**) alongside **4 fast Classical ML baselines** on the foundational 10-label Bhagavad Gita dataset (`python_app/files/train.csv`), with one-click **Power BI** CSV export.

> Looking specifically for how **BERT, RoBERTa, DeBERTa-v3, and SBERT** work, how they are trained, and viva Q&A? Read [`ModelsExplained.md`](./ModelsExplained.md).

---

## 1. Foundational Dataset Schema (`python_app/files/train.csv`)

The application is built around the 2,096-row Bhagavad Gita multi-label verse dataset stored at `python_app/files/train.csv`:

| Property | Value |
|---|---|
| **Total Rows (Raw / Unique Cleaned Verses)** | 2,096 raw → 2,087 unique verses after mojibake cleaning & deduplication |
| **Text Column** | `verse` (auto-detected; also supports `Sentence` / `text` fallback) |
| **Word Length per Verse** | Min: 8 · Median: 24 · 95th percentile: 37 · Max: 83 words (fits `max_length=128` without truncation) |
| **Encoding Cleanup** | Automatic UTF-8 mojibake repair (`â€œ`, `â€™`, `â€”` across 207+ rows) via `config.clean_verse_text()` |
| **Label Cardinality (`Total`)** | `0` labels (neutral narrative): 193 rows (9.2%) · `1` label: 1,024 · `2` labels: 704 · `3` labels: 175 |

### Exact 10 Binary Target Labels (`LABEL_COLS`)

| # | Label Name | Category | Positive Rows | Prevalence |
|---:|---|---|---:|---:|
| 1 | **Wisdom** | Positive Mindfulness | 194 | 9.26% |
| 2 | **Knowledge** | Positive Mindfulness | 461 | 21.99% |
| 3 | **Righteous action without attachment** | Positive Mindfulness | 358 | 17.08% |
| 4 | **Equanimity** | Positive Mindfulness *(rarest)* | 141 | 6.73% |
| 5 | **Self awareness** | Positive Mindfulness | 170 | 8.11% |
| 6 | **Meditation** | Positive Mindfulness | 163 | 7.78% |
| 7 | **Devotion** | Positive Mindfulness | 327 | 15.60% |
| 8 | **Liberation** | Positive Mindfulness | 247 | 11.78% |
| 9 | **Divine consciousness** | Positive Mindfulness *(most common)* | 560 | 26.72% |
| 10 | **Negative** | Negative / Shadow Theme | 336 | 16.03% |

---

## 2. Project File Structure

```text
repo_root/
├── .env                          # Active shared constants & training hyperparameters
├── .env.example                  # Default template (auto-loaded right after git clone)
└── python_app/
    ├── files/
    │   └── train.csv             # Foundational 10-label Bhagavad Gita dataset
    ├── config.py                 # .env loader, 10-label schema, mojibake cleaner, writable HF cache guard
    ├── train_transformers.py     # Trains & evaluates BERT, RoBERTa, DeBERTa-v3, and SBERT
    ├── train_simple.py           # Fast (~5s CPU) 4-model classical baseline trainer (TF-IDF + ML)
    ├── predict_utils.py          # Single & batch CSV inference, Polarity-Aware MI, attention explainability, schema guards
    ├── export_for_powerbi.py     # Exports flat CSV tables to python_app/powerbi_exports/
    ├── app.py                    # 4-tab Streamlit UI
    ├── requirements.txt          # Python dependencies (CPU-only & CUDA install instructions)
    ├── README.md                 # This overall application guide
    └── ModelsExplained.md        # Deep-dive on BERT, RoBERTa, DeBERTa-v3, SBERT & viva Q&A
```

---

## 3. Installation (CPU-Only or NVIDIA GPU)

Create and activate a virtual environment first:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
```

### Option A: Lightweight CPU-Only Install (Recommended for Cloud / Deployment — No NVIDIA bloat)
Plain `pip install torch` on Linux downloads multi-GB `nvidia-*` CUDA libraries. Install the CPU wheel first to keep your environment small (~180 MB):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r python_app/requirements.txt
```

### Option B: Local NVIDIA GPU Install (e.g., RTX 2050 4 GB VRAM)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r python_app/requirements.txt
```

---

## 4. Quick Start — Launch Directly with Streamlit

You do **not** have to run any training script beforehand. Launch the app directly:

```bash
streamlit run python_app/app.py
```

- On first launch, `.env` (or `.env.example` automatically right after `git clone`) points to `python_app/files/train.csv`.
- Open **Tab 2 (`2. Train Models`)** to tune parameters, write them to `.env`, and train **BERT, RoBERTa, DeBERTa-v3, and SBERT** (or train the 4 fast classical baselines in ~5 seconds).
- You can also run trainers from the CLI if you prefer:
  ```bash
  python python_app/train_transformers.py   # Train all 4 BERT-family models
  python python_app/train_simple.py         # Train all 4 fast classical baselines
  python python_app/export_for_powerbi.py   # Generate Power BI CSV tables
  ```

---

## 5. How the 4 Streamlit Tabs Work

### Tab 1: `1. Analyze Sentence` (Single Verse + Batch CSV Upload)
- **Single Sentence Mode:**
  - Pick an authentic Bhagavad Gita sample verse or paste your own text.
  - Displays **4 KPIs**: **Mindfulness Index (0–100)**, **Top Dimension**, **Negative Score (%)**, and **VADER Sentiment Polarity**.
  - Renders a **Color-Coded 10-Label Bar Chart** (blue for active positive mindfulness values, red for active `Negative`), a **10-Axis Radar Chart** (overlaid with SBERT cosine anchor similarity when SBERT is active), and a **Top Influential Words** explainability table (Self-Attention for BERT/RoBERTa/DeBERTa, Cosine Anchor Similarity for SBERT, TF-IDF weights for baselines).
  - Includes a **Side-by-Side BERT Comparison** expander to compare all trained BERT-family models on the exact same verse, plus downloadable **Session History CSV**.
- **Batch CSV Upload (`verse` column) Mode:**
  - Upload any `.csv` file (auto-detects the `verse` column, or lets you pick any text column).
  - Runs fast batched inference across all verses, cleans mojibake automatically, and produces:
    1. KPI summary cards (`Verses Analyzed`, `Avg Mindfulness Index`, `Most Common Top Value`, `Positive Polarity %`),
    2. A **Structured Results Table** (`Mindfulness_Index`, `Negative_Score`, `Polarity`, `Top_Dimension`, `Predicted_Labels`, and all 10 `Prob_<Dimension>` columns),
    3. **1-Click Output CSV Download**,
    4. **Aggregate Charts** (mean 10-label bar chart, radar profile, Mindfulness Index histogram, and Polarity breakdown),
    5. An **Individual Verse Drill-Down Inspector** to visualize any row's personal bar & radar charts.

### Tab 2: `2. Train Models` (`.env`-Driven Training Studio)
- Every form control saves directly into the root `.env` file (`dataset_file_name`, `dataset_file_path`, `transformer_device` = `auto`/`cpu`/`cuda`, `hf_cache_dir`, `train_test_size`, `random_seed`, `transformer_epochs`, `transformer_batch_size`, `transformer_grad_accum`, `transformer_max_length`, `transformer_lr`, `transformer_fp16`, `transformer_grad_ckpt`, `sbert_mlp_epochs`, `mindfulness_alpha`, `tune_thresholds`, and all 4 Hugging Face model checkpoints).
- Stratified Train / Validation / Test splitting keeps rare labels (`Equanimity` 6.73%, `Meditation` 7.78%) and `Total=0` neutral verses balanced across all splits.
- Automatically enforces a writable Hugging Face cache directory (`python_app/hf_cache` by default) so read-only system paths like `/mnt/S/HuggingFace` never trigger `PermissionError`.

### Tab 3: `3. Models` (4-Model Scoring & Comparison Dashboard)
- Switch between the **4 BERT-Family Models** (`BERT`, `RoBERTa`, `DeBERTa-v3`, `SBERT`) and **4 Classical ML Baselines**.
- Displays:
  - Top 4 highlight KPI cards (`Best Macro-F1`, `Best Label Accuracy`, `Best Subset Accuracy`, `Fastest Inference`),
  - Full Train / Val / Test metrics table (`Subset Acc`, `Label Acc`, `Macro Precision`, `Macro Recall`, `Macro F1`, `Micro F1`, `Hamming Loss`, `Train Time`, `Latency`),
  - Grouped Test Benchmark bar chart + Train-vs-Test Overfitting Gap chart,
  - Epoch-by-Epoch Loss & Validation Macro-F1 Learning Curves,
  - **10-Dimension Per-Class Test F1 Heatmap**,
  - Auto-generated **Overall Difference Summary** identifying the F1 leader, best generalizer, fastest model, and per-dimension winners.

### Tab 4: `4. Power BI Export`
Generates flat, clean CSV files inside `python_app/powerbi_exports/`:

| Exported File | Contents | Best Power BI Visuals |
|---|---|---|
| `pbi_dataset_predictions.csv` | Verse-level predictions, `Mindfulness_Index`, `Negative_Score`, `Polarity`, `Top_Dimension`, and all 10 `Prob_<Label>` columns | KPI Cards, Polarity Donut, Verse Slicer Table |
| `pbi_dimension_summary.csv` | Per-dimension `Category` (`Positive Mindfulness` vs `Negative / Shadow`), `True_Positive_Verses`, `True_Positive_Pct`, `Avg_Predicted_Probability` | Horizontal Bar Chart colored by `Category` |
| `pbi_model_metrics.csv` | Train/Val/Test scores, train time, and latency across all 4 BERT models & 4 baselines | Clustered Bar Chart comparing Models × Split |

---

## 6. Configuration Reference (`.env`)

All constants live in the root `.env` file (created automatically from `.env.example` if absent). Blank values automatically use built-in safe defaults:

```ini
dataset_file_name="train.csv"
dataset_file_path="python_app/files/train.csv"
transformer_device="auto"      # auto (GPU if available, else CPU) | cpu | cuda
hf_cache_dir=""                # blank -> auto-selects writable python_app/hf_cache
```

---

## 7. Built-In Safeguards & Troubleshooting

- **Upgrading from an older label schema:** If you previously trained models on an earlier CSV with different column names, `predict_utils.py` and Tab 3 automatically verify `label_cols == LABEL_COLS` and prompt you to retrain in Tab 2 rather than crashing with a `KeyError`.
- **`Permission denied` on Hugging Face cache:** `config.ensure_writable_hf_cache()` tests directory writability and overrides `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_HUB_CACHE`, `TRANSFORMERS_CACHE`, and `SENTENCE_TRANSFORMERS_HOME` to `python_app/hf_cache` (or `~/.cache/bhagavadgita_hf`) automatically.
- **Pandas 3.0 + Python 3.14 compatibility:** All `train_test_split` calls explicitly cast inputs using `.to_numpy(dtype=object)` and `.to_numpy(dtype=int)` to avoid PyArrow `ChunkedArray` indexing errors.
- **Low-VRAM GPU (4 GB RTX 2050) safety:** Training uses `batch_size=8`, `grad_accum=2` (effective batch 16), `fp16` mixed precision on CUDA, gradient checkpointing, explicit `torch.cuda.empty_cache()` between models, and `@st.cache_resource(max_entries=1)` in Streamlit so switching models never causes OOM.
