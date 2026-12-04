# Simple Streamlit UI + 4-Model Trainer + Power BI Export

This folder is separate from `/notebooks/` and contains clean, easy-to-explain Python scripts for running a local college project demo, training 4 multi-label models from `.env` parameters, comparing their performance, and exporting CSVs for Power BI.

## Files Overview

| File | Purpose |
|---|---|
| `../.env` / `../.env.example` | Shared project & training constants (`dataset_file_name`, `dataset_file_path`, split size, TF-IDF & model hyperparameters) used by **both** `python_app/` and `notebooks/`. |
| `config.py` | Lightweight `.env` loader & writer (`update_env_vars`) so changing parameters in the Streamlit UI updates `.env` directly. |
| `files/demofile.csv` | Input 10-label mindfulness dataset CSV inside `python_app/files/`. |
| `train_simple.py` | Trains and tests 4 fast models (**Logistic Regression**, **Linear SVM**, **Complement Naive Bayes**, **Random Forest**) using `.env` parameters and saves `saved_simple_model/all_models_metrics.json`. |
| `predict_utils.py` | Loads any of the 4 trained models (or Notebook 02 transformers), computes the **Mindfulness Index (0–100)**, and extracts influential words. |
| `export_for_powerbi.py` | Generates flat, Power-BI-ready CSV tables inside `python_app/powerbi_exports/` including all 4 models' metrics. |
| `app.py` | 4-tab Streamlit UI (**1. Analyze Sentence**, **2. Train Models**, **3. Models**, **4. Power BI Export**). |

## Quick Start

```bash
# 1. Install lightweight Python dependencies
pip install -r python_app/requirements.txt

# 2. Launch the Streamlit UI (you can train all 4 models directly from Tab 2, or run train_simple.py from CLI)
python python_app/train_simple.py
streamlit run python_app/app.py
```
