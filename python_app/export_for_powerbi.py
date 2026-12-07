"""
Power BI CSV Exporter
---------------------
Exports clean, flat, Power-BI-ready CSV tables into `python_app/powerbi_exports/`
aligned to the 10-label foundational Bhagavad Gita dataset (`train.csv`).
Automatically includes schema-verified BERT-family models (BERT, RoBERTa,
DeBERTa-v3, SBERT) and classical baselines.

Run:
    python python_app/export_for_powerbi.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEFAULT_THRESHOLD,
    LABEL_COLS,
    NEGATIVE_COL,
    NOTEBOOK_OUTPUT_ROOT,
    POWERBI_EXPORT_DIR,
    load_training_dataframe,
)
from predict_utils import (
    ALL_MODELS_METRICS_PATH,
    SIMPLE_METRICS_PATH,
    compute_mindfulness_index,
    get_polarity,
    list_trained_transformer_models,
    load_simple_model,
    load_trained_transformer,
    schema_matches_current,
)
from train_transformers import get_transformer_metrics_path

NOTEBOOK_ARTIFACTS_DIR = NOTEBOOK_OUTPUT_ROOT
EXPORT_DIR = POWERBI_EXPORT_DIR
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def _predict_dataset_probs(verses: list[str]) -> tuple[np.ndarray, str]:
    """Use the best schema-compatible trained BERT-family model if available, else fast baseline."""
    trained_transformers = list_trained_transformer_models()
    if trained_transformers:
        import torch

        priority = ["deberta", "roberta", "bert", "sbert"]
        avail_keys = [k for k, _ in trained_transformers]
        chosen_key = next((k for k in priority if k in avail_keys), avail_keys[0])
        bundle = load_trained_transformer(chosen_key)
        device = bundle["device"]

        if bundle["kind"] == "sbert":
            embs = bundle["encoder"].encode(verses, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            with torch.no_grad():
                probs = torch.sigmoid(
                    bundle["mlp"](torch.tensor(embs, dtype=torch.float32, device=device))
                ).cpu().numpy()
            return probs, bundle["meta"]["display_name"]

        model = bundle["model"]
        tokenizer = bundle["tokenizer"]
        max_len = int(bundle["meta"].get("max_length", 128))
        all_probs = []
        for i in range(0, len(verses), 32):
            batch = verses[i : i + 32]
            enc = tokenizer(batch, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc)["logits"]
                all_probs.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.vstack(all_probs), bundle["meta"]["display_name"]

    bundle = load_simple_model()
    probs = bundle["pipeline"].predict_proba(verses)
    return probs, bundle.get("display_name", "Logistic Regression")


def export_all_powerbi_tables() -> dict[str, Path]:
    """Generate all Power BI CSV files and return a dict of {table_name: path}."""
    exported = {}

    # ------------------------------------------------------------------
    # 1. Dataset Predictions Table (Verse-level for Slicers & Cards)
    # ------------------------------------------------------------------
    df, text_col, _ = load_training_dataframe()
    verses = df[text_col].tolist()
    probs_matrix, used_model_name = _predict_dataset_probs(verses)

    def _safe_int(val, fallback: int) -> int:
        try:
            if pd.isna(val):
                return fallback
            return int(float(val))
        except Exception:
            return fallback

    pred_rows = []
    for idx, row in df.iterrows():
        verse_text = row[text_col]
        probs = {col: round(float(probs_matrix[idx, i]), 4) for i, col in enumerate(LABEL_COLS)}
        active = [col for col, p in probs.items() if p >= DEFAULT_THRESHOLD]
        polarity, vader = get_polarity(verse_text)
        record = {
            "Verse_ID": _safe_int(row["Row"], idx + 1) if "Row" in df.columns else idx + 1,
            "Verse": verse_text,
            "Scored_By_Model": used_model_name,
            "Top_Dimension": max(probs, key=probs.get),
            "Predicted_Labels": ", ".join(active) if active else "None",
            "Predicted_Label_Count": len(active),
            "True_Label_Count": int(row[LABEL_COLS].sum()),
            "Mindfulness_Index": compute_mindfulness_index(probs),
            "Negative_Score": probs[NEGATIVE_COL],
            "Polarity": polarity,
            "VADER_Score": vader,
        }
        for col in LABEL_COLS:
            record[f"Prob_{col}"] = probs[col]
        pred_rows.append(record)

    pred_df = pd.DataFrame(pred_rows)
    p1 = EXPORT_DIR / "pbi_dataset_predictions.csv"
    pred_df.to_csv(p1, index=False)
    exported["pbi_dataset_predictions.csv"] = p1

    # ------------------------------------------------------------------
    # 2. Unpivoted Dimension Summary (Ideal for Power BI Bar/Radar Charts)
    # ------------------------------------------------------------------
    dim_rows = []
    for i, col in enumerate(LABEL_COLS):
        dim_rows.append(
            {
                "Dimension": col,
                "Category": "Negative / Shadow" if col == NEGATIVE_COL else "Positive Mindfulness",
                "True_Positive_Verses": int(df[col].sum()),
                "True_Positive_Pct": round(100.0 * float(df[col].mean()), 2),
                "Avg_Predicted_Probability": round(float(probs_matrix[:, i].mean()), 4),
            }
        )
    dim_df = pd.DataFrame(dim_rows)
    p2 = EXPORT_DIR / "pbi_dimension_summary.csv"
    dim_df.to_csv(p2, index=False)
    exported["pbi_dimension_summary.csv"] = p2

    # ------------------------------------------------------------------
    # 3. Model Metrics Table (Schema-Verified BERT-Family + Classical)
    # ------------------------------------------------------------------
    metric_rows = []
    tr_metrics_path = get_transformer_metrics_path()
    if tr_metrics_path.exists():
        try:
            tr_data = json.loads(tr_metrics_path.read_text(encoding="utf-8"))
        except Exception:
            tr_data = {}
        if schema_matches_current(tr_data.get("label_cols")):
            for _, res in tr_data.get("models", {}).items():
                for split_name in ["train", "val", "test"]:
                    if split_name not in res:
                        continue
                    m = res[split_name]
                    metric_rows.append(
                        {
                            "Model": res["model_name"],
                            "Suite": "BERT-Family Transformer",
                            "Family": res.get("family", "Transformer"),
                            "Split": split_name.capitalize(),
                            "Subset_Accuracy": m["subset_accuracy"],
                            "Label_Accuracy": m["label_accuracy"],
                            "Macro_Precision": m["macro_precision"],
                            "Macro_Recall": m["macro_recall"],
                            "Macro_F1": m["macro_f1"],
                            "Micro_F1": m["micro_f1"],
                            "Hamming_Loss": m["hamming_loss"],
                            "Train_Time_sec": res.get("train_time_sec", 0.0),
                            "Latency_ms": res.get("latency_ms_per_sentence", 0.0),
                        }
                    )

    if ALL_MODELS_METRICS_PATH.exists():
        try:
            all_data = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            all_data = {}
        if schema_matches_current(all_data.get("label_cols")):
            for _, res in all_data.get("models", {}).items():
                for split_name in ["train", "test"]:
                    if split_name not in res:
                        continue
                    m = res[split_name]
                    metric_rows.append(
                        {
                            "Model": res["model_name"],
                            "Suite": "Classical Baseline",
                            "Family": res.get("family", "ML"),
                            "Split": split_name.capitalize(),
                            "Subset_Accuracy": m["subset_accuracy"],
                            "Label_Accuracy": m["label_accuracy"],
                            "Macro_Precision": m["macro_precision"],
                            "Macro_Recall": m["macro_recall"],
                            "Macro_F1": m["macro_f1"],
                            "Micro_F1": m["micro_f1"],
                            "Hamming_Loss": m["hamming_loss"],
                            "Train_Time_sec": res.get("train_time_sec", 0.0),
                            "Latency_ms": res.get("latency_ms_per_sentence", 0.0),
                        }
                    )
    elif SIMPLE_METRICS_PATH.exists():
        try:
            sm = json.loads(SIMPLE_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            sm = {}
        if schema_matches_current(sm.get("label_cols")):
            for split_name in ["train", "test"]:
                if split_name not in sm:
                    continue
                m = sm[split_name]
                metric_rows.append(
                    {
                        "Model": sm.get("model_name", "Logistic Regression"),
                        "Suite": "Classical Baseline",
                        "Family": "Linear Probabilistic",
                        "Split": split_name.capitalize(),
                        "Subset_Accuracy": m["subset_accuracy"],
                        "Label_Accuracy": m["label_accuracy"],
                        "Macro_Precision": m["macro_precision"],
                        "Macro_Recall": m["macro_recall"],
                        "Macro_F1": m["macro_f1"],
                        "Micro_F1": m["micro_f1"],
                        "Hamming_Loss": m["hamming_loss"],
                        "Train_Time_sec": 0.0,
                        "Latency_ms": 0.2,
                    }
                )

    metrics_df = pd.DataFrame(metric_rows)
    p3 = EXPORT_DIR / "pbi_model_metrics.csv"
    metrics_df.to_csv(p3, index=False)
    exported["pbi_model_metrics.csv"] = p3

    # ------------------------------------------------------------------
    # 4. 3-Author Bhagavad Gita Table (if Notebook 03 parquet exists & matches)
    # ------------------------------------------------------------------
    gita_parquet = NOTEBOOK_ARTIFACTS_DIR / "gita_predictions.parquet"
    if gita_parquet.exists():
        gita_df = pd.read_parquet(gita_parquet)
        keep_cols = [
            c
            for c in ["author", "chapter", "verse", "clean_text", "polarity", "vader_compound", "mindfulness_index"]
            if c in gita_df.columns
        ] + [f"prob_{d}" for d in LABEL_COLS if f"prob_{d}" in gita_df.columns]
        if keep_cols:
            p4 = EXPORT_DIR / "pbi_gita_3authors.csv"
            gita_df[keep_cols].to_csv(p4, index=False)
            exported["pbi_gita_3authors.csv"] = p4

    return exported


def main():
    files = export_all_powerbi_tables()
    print(f"Exported {len(files)} Power BI CSV files to: {EXPORT_DIR}")
    for name, path in files.items():
        rows = len(pd.read_csv(path))
        print(f"  - {name:30s} ({rows} rows)")


if __name__ == "__main__":
    main()
