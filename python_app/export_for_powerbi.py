"""
Power BI CSV Exporter
---------------------
Exports clean, flat, Power-BI-ready CSV tables into `python_app/powerbi_exports/`.
Includes all 4 trained models' metrics automatically.

Run:
    python python_app/export_for_powerbi.py
"""

import json
from pathlib import Path

import pandas as pd

from config import (
    DEFAULT_THRESHOLD,
    LABEL_COLS,
    NOTEBOOK_OUTPUT_ROOT,
    POWERBI_EXPORT_DIR,
    find_dataset_csv,
)
from predict_utils import (
    ALL_MODELS_METRICS_PATH,
    SIMPLE_METRICS_PATH,
    compute_mindfulness_index,
    get_polarity,
    load_simple_model,
)

NOTEBOOK_ARTIFACTS_DIR = NOTEBOOK_OUTPUT_ROOT
EXPORT_DIR = POWERBI_EXPORT_DIR
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def export_all_powerbi_tables() -> dict[str, Path]:
    """Generate all Power BI CSV files and return a dict of {table_name: path}."""
    exported = {}

    # ------------------------------------------------------------------
    # 1. Dataset Predictions Table (Sentence-level for Slicers & Cards)
    # ------------------------------------------------------------------
    bundle = load_simple_model()
    pipeline = bundle["pipeline"]
    df = pd.read_csv(find_dataset_csv(), encoding="utf-8-sig")
    df["Sentence"] = df["Sentence"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["Sentence"]).reset_index(drop=True)

    probs_matrix = pipeline.predict_proba(df["Sentence"].tolist())
    pred_rows = []
    for idx, row in df.iterrows():
        probs = {col: round(float(probs_matrix[idx, i]), 4) for i, col in enumerate(LABEL_COLS)}
        active = [col for col, p in probs.items() if p >= DEFAULT_THRESHOLD]
        polarity, vader = get_polarity(row["Sentence"])
        record = {
            "Sentence_ID": idx + 1,
            "Sentence": row["Sentence"],
            "Top_Dimension": max(probs, key=probs.get),
            "Predicted_Labels": ", ".join(active) if active else "None",
            "Predicted_Label_Count": len(active),
            "True_Label_Count": int(row[LABEL_COLS].sum()),
            "Mindfulness_Index": compute_mindfulness_index(probs),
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
                "True_Positive_Sentences": int(df[col].sum()),
                "True_Positive_Pct": round(100.0 * float(df[col].mean()), 2),
                "Avg_Predicted_Probability": round(float(probs_matrix[:, i].mean()), 4),
            }
        )
    dim_df = pd.DataFrame(dim_rows)
    p2 = EXPORT_DIR / "pbi_dimension_summary.csv"
    dim_df.to_csv(p2, index=False)
    exported["pbi_dimension_summary.csv"] = p2

    # ------------------------------------------------------------------
    # 3. Model Metrics Table (All 4 Local Models + Optional Notebook 02 Models)
    # ------------------------------------------------------------------
    metric_rows = []
    if ALL_MODELS_METRICS_PATH.exists():
        all_data = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
        for _, res in all_data.get("models", {}).items():
            for split_name in ["train", "test"]:
                m = res[split_name]
                metric_rows.append(
                    {
                        "Model": res["model_name"],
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
        sm = json.loads(SIMPLE_METRICS_PATH.read_text(encoding="utf-8"))
        for split_name in ["train", "test"]:
            m = sm[split_name]
            metric_rows.append(
                {
                    "Model": sm.get("model_name", "Logistic Regression"),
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

    nb_metrics_path = NOTEBOOK_ARTIFACTS_DIR / "metrics" / "metrics_summary.json"
    if nb_metrics_path.exists():
        nb_data = json.loads(nb_metrics_path.read_text(encoding="utf-8"))
        for _, res in nb_data.get("models", {}).items():
            for split_name in ["train", "val", "test"]:
                m = res[split_name]
                metric_rows.append(
                    {
                        "Model": f"{res['model']} (Notebook)",
                        "Family": "Transformer",
                        "Split": split_name.capitalize(),
                        "Subset_Accuracy": m["subset_accuracy"],
                        "Label_Accuracy": m["label_accuracy"],
                        "Macro_Precision": m["macro_precision"],
                        "Macro_Recall": m["macro_recall"],
                        "Macro_F1": m["macro_f1"],
                        "Micro_F1": m["micro_f1"],
                        "Hamming_Loss": m["hamming_loss"],
                        "Train_Time_sec": 0.0,
                        "Latency_ms": res.get("latency_ms_per_sentence", 0.0),
                    }
                )

    metrics_df = pd.DataFrame(metric_rows)
    p3 = EXPORT_DIR / "pbi_model_metrics.csv"
    metrics_df.to_csv(p3, index=False)
    exported["pbi_model_metrics.csv"] = p3

    # ------------------------------------------------------------------
    # 4. 3-Author Bhagavad Gita Table (if Notebook 03 parquet exists)
    # ------------------------------------------------------------------
    gita_parquet = NOTEBOOK_ARTIFACTS_DIR / "gita_predictions.parquet"
    if gita_parquet.exists():
        gita_df = pd.read_parquet(gita_parquet)
        keep_cols = [
            c
            for c in ["author", "chapter", "verse", "clean_text", "polarity", "vader_compound", "mindfulness_index"]
            if c in gita_df.columns
        ] + [f"prob_{d}" for d in LABEL_COLS if f"prob_{d}" in gita_df.columns]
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
