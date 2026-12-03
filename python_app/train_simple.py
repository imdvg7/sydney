"""
Simple Multi-Label Baseline Trainer (College Project Edition)
-------------------------------------------------------------
Trains a fast, easy-to-explain TF-IDF + Logistic Regression model on the
10-label Bhagavad Gita Mindfulness dataset (~3 seconds on CPU).

Run:
    python python_app/train_simple.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

# 10 binary mindfulness dimensions from the CSV
LABEL_COLS = [
    "Equanimity",
    "Devotion",
    "Knowledge",
    "Meditation",
    "Action without attachment",
    "Self awareness",
    "Satva",
    "Righteous action",
    "Divine consciousness",
    "Purity",
]

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "saved_simple_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_dataset_csv() -> Path:
    """Locate BhagwadgeetaPrj1_76b48c73.csv automatically."""
    candidates = [
        APP_DIR.parent / "public" / "assets" / "aistudio" / "BhagwadgeetaPrj1_76b48c73.csv",
        APP_DIR / "BhagwadgeetaPrj1_76b48c73.csv",
        Path("BhagwadgeetaPrj1_76b48c73.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find BhagwadgeetaPrj1_76b48c73.csv. "
        "Place it inside python_app/ or run from the project root."
    )


def evaluate_split(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute standard multi-label classification metrics."""
    h_loss = float(hamming_loss(y_true, y_pred))
    return {
        "subset_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "label_accuracy": round(1.0 - h_loss, 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "hamming_loss": round(h_loss, 4),
        "per_class_f1": {
            col: round(float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4)
            for i, col in enumerate(LABEL_COLS)
        },
    }


def main():
    csv_path = find_dataset_csv()
    print(f"Loading dataset: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["Sentence"] = df["Sentence"].astype(str).str.strip()

    # Remove exact duplicate sentences so train and test stay clean
    df = df.drop_duplicates(subset=["Sentence"]).reset_index(drop=True)
    X = df["Sentence"].values
    y = df[LABEL_COLS].astype(int).values

    # Simple 80% Train / 20% Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Clean 2-step pipeline: TF-IDF word features -> 10 binary Logistic Regressions
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=4000, stop_words="english")),
        ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0))),
    ])

    print(f"Training TF-IDF + Logistic Regression on {len(X_train)} sentences...")
    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    metrics = {
        "model_name": "TF-IDF + Logistic Regression (Simple Baseline)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "label_cols": LABEL_COLS,
        "train": evaluate_split(y_train, train_pred),
        "test": evaluate_split(y_test, test_pred),
    }

    # Save model bundle and metrics JSON
    joblib.dump({"pipeline": pipeline, "label_cols": LABEL_COLS}, OUTPUT_DIR / "simple_model.pkl")
    with open(OUTPUT_DIR / "simple_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Done! Saved model to:", OUTPUT_DIR / "simple_model.pkl")
    print(
        f"Test Label Accuracy: {metrics['test']['label_accuracy']:.4f} | "
        f"Test Macro-F1: {metrics['test']['macro_f1']:.4f} | "
        f"Subset Accuracy: {metrics['test']['subset_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
