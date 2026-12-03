# Bhagavad Gita Multi-Label Mindfulness Analysis — Python Notebooks

Three modular Jupyter notebooks covering data preprocessing, multi-label transformer training (optimized for **NVIDIA RTX 2050 4 GB VRAM**), the mathematical **Mindfulness Index (MI)**, **Attention + SHAP** explainability, and 3-author Bhagavad Gita evaluation (**Easwaran**, **Gandhi**, **Purohit Swami**).

## Notebook Execution Order

1. **`01_data_preprocessing_and_eda.ipynb`**
   - Audits `demofile.csv` (1,111 rows, 10 binary mindfulness labels + `Total Values`) and optional holdout `test_dataset.csv`.
   - Removes exact duplicate sentences and eliminates train/test leakage before splitting.
   - Creates stratified 80/20 Train/Val splits via `MultilabelStratifiedKFold` and computes inverse-frequency positive class weights.
   - Generates **Fig 2A** (10×10 label co-occurrence & correlation heatmap).
   - Clones `sydney-machine-learning/sentimentanalysis_bhagavadgita`, normalizes verses across all 3 translators, and computes VADER polarity + chapter-level mindfulness keyword counts.

2. **`02_baseline_training_and_benchmarking.ipynb`**
   - Fine-tunes **BERT** (`bert-base-uncased`), **RoBERTa** (`roberta-base`), **DeBERTa** (`microsoft/deberta-v3-small` / `base` with mean pooling), and **SBERT** (`all-MiniLM-L6-v2` + MLP head + cosine anchor bank).
   - Configured for 4 GB VRAM (`fp16=True`, `max_length=128`, batch size 8 × grad accum 2, gradient checkpointing, CUDA cache cleanup between models).
   - Performs per-class threshold tuning ($\tau_c \in [0.30, 0.70]$) to maximize Macro-F1.
   - Computes Subset Accuracy, Sample/Label Accuracy, Macro/Micro P/R/F1, Hamming Loss, and Inference Latency.
   - Generates **Fig 3** (Train vs. Test performance) and **Fig 5** (4-model benchmark comparison).

3. **`03_mindfulness_index_explainability_and_gita_eval.ipynb`**
   - Computes the composite **Mindfulness Index (MI)** fusing supervised classifier probabilities with SBERT cosine anchor alignment.
   - Extracts **Last-Layer Self-Attention** token weights and **SHAP** token-level + global feature importance (**Fig 1**).
   - Runs trained models across all ~2,100 verses of Easwaran, Gandhi, and Purohit Swami and caches `artifacts/gita_predictions.parquet`.
   - Generates **Fig 2B** (3 Authors × 10 Dimensions heatmap) and **Fig 4** (Polarity breakdown, 10-axis radar, and Chapter 1–18 MI trends).

## Local Setup (RTX 2050 / Secondary SSD)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r notebooks/requirements.txt
jupyter lab notebooks/
```

All three notebooks automatically read shared constants (`dataset_file_name`, `dataset_file_path`, `notebook_output_root`, `deberta_checkpoint`, `mindfulness_alpha`) from the root `.env` file (falling back to `.env.example` right after `git clone`). Edit `notebook_output_root` in `.env` if you want model checkpoints and cached artifacts written to your secondary SSD (e.g., `D:/gita_mindfulness_artifacts`).
