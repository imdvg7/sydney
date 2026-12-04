# Simple Streamlit UI + 4 BERT Models + Power BI Export

This folder is separate from `/notebooks/` and lets you train, compare, and demo all **4 BERT-family models** (**BERT**, **RoBERTa**, **DeBERTa-v3**, **SBERT**) locally via a clean 4-tab Streamlit UI, with all parameters stored in the shared root `.env` file.

> **For your project briefing / viva explanation of how BERT, RoBERTa, DeBERTa-v3, and SBERT work, read [`ModelsExplained.md`](./ModelsExplained.md).**

## Files Overview

| File | Purpose |
|---|---|
| `ModelsExplained.md` | Complete plain-English briefing explaining **BERT, RoBERTa, DeBERTa-v3, and SBERT**, RTX 2050 training optimizations, Mindfulness Index math, metrics glossary, and viva Q&A. |
| `../.env` / `../.env.example` | Shared project & training constants (`dataset_file_name`, `dataset_file_path`, epochs, batch size, LR, checkpoints) used by **both** `python_app/` and `notebooks/`. |
| `config.py` | Lightweight `.env` loader & writer (`update_env_vars`) so changing parameters in Tab 2 updates `.env` directly. |
| `files/demofile.csv` | Input 10-label mindfulness dataset CSV inside `python_app/files/`. |
| `train_transformers.py` | Fine-tunes and evaluates **BERT**, **RoBERTa**, **DeBERTa-v3**, and **SBERT** (RTX 2050 4 GB VRAM tuned with `fp16`, grad accum, and automatic CPU fallback) using live `.env` parameters. |
| `train_simple.py` | Optional ~5-second CPU classical baseline trainer (Logistic Regression, Linear SVM, Complement Naive Bayes, Random Forest). |
| `predict_utils.py` | Loads any trained BERT-family model (or classical baseline), computes the **Mindfulness Index (0–100)**, and extracts last-layer **Self-Attention** / cosine word attributions. |
| `export_for_powerbi.py` | Generates flat, Power-BI-ready CSV tables inside `python_app/powerbi_exports/` including all 4 BERT models' scores. |
| `app.py` | 4-tab Streamlit UI (**1. Analyze Sentence**, **2. Train Models**, **3. Models**, **4. Power BI Export**). |

## Quick Start

```bash
# 1A. Lightweight CPU-only install (~180 MB PyTorch, NO huge nvidia-* packages — great for CPU/deployment):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r python_app/requirements.txt

# 1B. (OR) GPU install if you want NVIDIA RTX 2050 CUDA acceleration locally:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
# pip install -r python_app/requirements.txt

# 2. Launch the Streamlit UI directly (train all 4 BERT models in Tab 2, or analyze single sentences / batch `verse` CSVs in Tab 1!)
streamlit run python_app/app.py

# (Optional) Train all 4 BERT models from CLI:
python python_app/train_transformers.py
```
