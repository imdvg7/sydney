# Simple Streamlit UI + Power BI Export (College Project Edition)

This folder is completely separate from `/notebooks/` and contains 4 small, easy-to-explain Python scripts so you can run a clean local demo and build Power BI dashboards without React/TSX complexity.

## Files Overview

| File | Purpose |
|---|---|
| `train_simple.py` | Trains a fast (~3 sec) TF-IDF + Logistic Regression multi-label baseline on `BhagwadgeetaPrj1_76b48c73.csv` and saves `saved_simple_model/simple_model.pkl`. |
| `predict_utils.py` | Runs predictions, computes the scalar **Mindfulness Index (0–100)**, extracts top influential words, and optionally loads fine-tuned BERT/RoBERTa/DeBERTa checkpoints from `notebooks/artifacts/saved_models/`. |
| `export_for_powerbi.py` | Generates flat, Power-BI-ready CSV tables inside `python_app/powerbi_exports/`. |
| `app.py` | Simple 3-tab Streamlit UI (Analyze Sentence, Model Results, Power BI Export). |

## Quick Start (3 Commands)

```bash
# 1. Install lightweight Python dependencies
pip install -r python_app/requirements.txt

# 2. Train the fast baseline & generate initial Power BI CSVs
python python_app/train_simple.py
python python_app/export_for_powerbi.py

# 3. Launch the Streamlit UI
streamlit run python_app/app.py
```

## Using Power BI Desktop

1. Run `python python_app/export_for_powerbi.py` (or click **Generate Power BI CSV Files** in Tab 3 of the Streamlit app).
2. Open **Power BI Desktop** → **Home** → **Get Data** → **Text/CSV**.
3. Load any CSV from `python_app/powerbi_exports/`:
   - `pbi_dataset_predictions.csv` — Sentence-level predictions, Mindfulness Index, and VADER Polarity.
   - `pbi_dimension_summary.csv` — Unpivoted 10-dimension totals & average probabilities (for bar/radar charts).
   - `pbi_model_metrics.csv` — Train vs. Test metrics across the baseline and any Notebook 02 models.
   - `pbi_gita_3authors.csv` — Automatically included once you run Notebook 03 (`gita_predictions.parquet`), ready for Chapter 1–18 line charts comparing Easwaran, Gandhi, and Purohit Swami.
