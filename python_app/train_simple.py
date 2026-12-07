"""
Multi-Model Trainer (4 Fast Classical Baselines — Reads Parameters Directly from `.env`)
----------------------------------------------------------------------------------------
Trains and compares 4 distinct, easy-to-explain multi-label models on the
10-label Bhagavad Gita Mindfulness dataset (`python_app/files/train.csv`, ~5-10s on CPU):
  1. Logistic Regression       (Linear probabilistic classifier)
  2. Linear SVM (Calibrated)   (Max-margin hyperplane + Platt probability calibration)
  3. Complement Naive Bayes    (Fast generative text model for imbalanced classes)
  4. Random Forest             (Non-linear decision tree ensemble)

All training parameters are loaded live from the root `.env` file via `config.py`.

Run from CLI:
    python python_app/train_simple.py
Or trigger directly from the Streamlit "2. Train Models" tab.
"""

import json
import time
from datetime import datetime
from typing import Callable

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (
    LABEL_COLS,
    SIMPLE_MODEL_DIR,
    get_training_params,
    load_training_dataframe,
)

OUTPUT_DIR = SIMPLE_MODEL_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS_METRICS_PATH = OUTPUT_DIR / "all_models_metrics.json"

MODEL_CATALOG = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "family": "Linear Probabilistic",
        "short_desc": "Learns weighted word/phrase coefficients with calibrated sigmoid probabilities.",
    },
    "linear_svm": {
        "display_name": "Linear SVM (Calibrated)",
        "family": "Maximum-Margin Linear",
        "short_desc": "Finds maximum-margin separating hyperplanes with Platt probability calibration.",
    },
    "naive_bayes": {
        "display_name": "Complement Naive Bayes",
        "family": "Generative Probabilistic",
        "short_desc": "Fast word-frequency probabilistic model tailored for imbalanced text labels.",
    },
    "random_forest": {
        "display_name": "Random Forest",
        "family": "Non-Linear Tree Ensemble",
        "short_desc": "Ensemble of decision trees capturing non-linear word combinations.",
    },
}


def stratified_multilabel_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int,
):
    """
    Split multi-label (X, y) while keeping rare dimensions (e.g., Equanimity 6.7%,
    Meditation 7.8%) and neutral Total=0 verses evenly represented across splits.
    Uses iterative stratification if `iterative-stratification` is installed, else
    stratifies by each row's rarest active label.
    """
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        tr_idx, te_idx = next(splitter.split(X, y))
        return X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
    except Exception:
        pass

    # Fallback: assign each row to its rarest active label (or -1 if neutral Total=0)
    col_counts = y.sum(axis=0)
    rarity_order = np.argsort(col_counts)  # rarest label first
    strat_key = np.full(len(y), -1, dtype=int)
    for row_i in range(len(y)):
        for col_j in rarity_order:
            if y[row_i, col_j] == 1:
                strat_key[row_i] = int(col_j)
                break

    _, counts = np.unique(strat_key, return_counts=True)
    if np.all(counts >= 2):
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=strat_key
        )
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_model_pipeline(
    model_key: str,
    params: dict,
    n_train: int = 100,
    min_class_count: int = 10,
) -> Pipeline:
    """Construct a clean 2-step TF-IDF + multi-label classifier using `.env` parameters."""
    cw = "balanced" if params["class_weight_mode"] == "balanced" else None
    seed = int(params["random_seed"])
    tfidf = TfidfVectorizer(
        ngram_range=(1, int(params["tfidf_ngram_max"])),
        max_features=int(params["tfidf_max_features"]),
        stop_words="english",
        sublinear_tf=True,
        min_df=2 if n_train >= 25 else 1,
    )

    if model_key == "logistic_regression":
        clf = OneVsRestClassifier(
            LogisticRegression(
                max_iter=1000,
                class_weight=cw,
                C=float(params["logreg_c"]),
                random_state=seed,
            )
        )
    elif model_key == "linear_svm":
        base_svm = LinearSVC(
            class_weight=cw,
            C=float(params["svm_c"]),
            max_iter=3000,
            random_state=seed,
        )
        cv_folds = max(2, min(3, int(min_class_count))) if min_class_count >= 2 else 2
        clf = OneVsRestClassifier(CalibratedClassifierCV(estimator=base_svm, cv=cv_folds))
    elif model_key == "naive_bayes":
        clf = OneVsRestClassifier(ComplementNB(alpha=float(params["nb_alpha"])))
    elif model_key == "random_forest":
        max_depth = int(params["rf_max_depth"])
        clf = OneVsRestClassifier(
            RandomForestClassifier(
                n_estimators=int(params["rf_n_estimators"]),
                max_depth=max_depth if max_depth > 0 else None,
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            )
        )
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def evaluate_split(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    """Compute standard multi-label classification metrics at the configured threshold."""
    y_pred = (y_prob >= threshold).astype(int)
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


def train_all_models(
    selected_keys: list[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """
    Train and evaluate all selected classical models using live `.env` parameters.
    Saves each model `.pkl` and writes `all_models_metrics.json` (+ `simple_metrics.json`).
    """
    params = get_training_params()
    keys_to_train = selected_keys or list(MODEL_CATALOG.keys())

    df, text_col, csv_path = load_training_dataframe()
    print(f"Loading dataset: {csv_path} (column='{text_col}', {len(df)} clean unique verses)")

    # Explicit NumPy arrays prevent pandas 3.0 ArrowStringArray errors in scikit-learn
    X = df[text_col].to_numpy(dtype=object)
    y = df[LABEL_COLS].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = stratified_multilabel_split(
        X,
        y,
        test_size=float(params["train_test_size"]),
        random_state=int(params["random_seed"]),
    )

    threshold = float(params["default_threshold"])

    # Preserve previously trained models ONLY if they match the current 10-label schema
    existing_models = {}
    if ALL_MODELS_METRICS_PATH.exists():
        try:
            prev_payload = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
            if prev_payload.get("label_cols") == LABEL_COLS:
                existing_models = prev_payload.get("models", {})
        except Exception:
            existing_models = {}

    results_models = dict(existing_models)
    total = len(keys_to_train)

    for idx, key in enumerate(keys_to_train, start=1):
        meta = MODEL_CATALOG[key]
        if progress_callback:
            progress_callback(idx - 1, total, f"Training {meta['display_name']} ({idx}/{total})...")
        print(f"[{idx}/{total}] Training {meta['display_name']}...")

        pos_counts = y_train.sum(axis=0)
        neg_counts = len(y_train) - pos_counts
        min_cls_cnt = int(min(pos_counts.min(), neg_counts.min()))
        pipeline = build_model_pipeline(
            key,
            params,
            n_train=len(X_train),
            min_class_count=min_cls_cnt,
        )

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_sec = round(time.perf_counter() - t0, 3)

        train_probs = pipeline.predict_proba(X_train)

        t_inf = time.perf_counter()
        test_probs = pipeline.predict_proba(X_test)
        latency_ms = round(((time.perf_counter() - t_inf) * 1000.0) / max(len(X_test), 1), 3)

        train_metrics = evaluate_split(y_train, train_probs, threshold=threshold)
        test_metrics = evaluate_split(y_test, test_probs, threshold=threshold)

        bundle = {
            "model_key": key,
            "display_name": meta["display_name"],
            "family": meta["family"],
            "pipeline": pipeline,
            "label_cols": LABEL_COLS,
            "text_col": text_col,
            "params": params,
        }
        joblib.dump(bundle, OUTPUT_DIR / f"model_{key}.pkl")

        # Keep legacy `simple_model.pkl` updated with Logistic Regression for backward compatibility
        if key == "logistic_regression" or not (OUTPUT_DIR / "simple_model.pkl").exists():
            joblib.dump(bundle, OUTPUT_DIR / "simple_model.pkl")

        results_models[key] = {
            "model_key": key,
            "model_name": meta["display_name"],
            "family": meta["family"],
            "short_desc": meta["short_desc"],
            "train_time_sec": train_time_sec,
            "latency_ms_per_sentence": latency_ms,
            "train": train_metrics,
            "test": test_metrics,
        }

        print(
            f"   -> Test Label Acc: {test_metrics['label_accuracy']:.4f} | "
            f"Test Macro-F1: {test_metrics['macro_f1']:.4f} | "
            f"Subset Acc: {test_metrics['subset_accuracy']:.4f} | "
            f"Train Time: {train_time_sec:.2f}s"
        )

    if progress_callback:
        progress_callback(total, total, "Training complete!")

    ordered_models = {k: results_models[k] for k in MODEL_CATALOG if k in results_models}
    summary_payload = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": str(csv_path),
        "dataset_text_col": text_col,
        "total_clean_rows": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "label_cols": LABEL_COLS,
        "env_params": params,
        "models": ordered_models,
    }

    ALL_MODELS_METRICS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Keep legacy simple_metrics.json synced with Logistic Regression (or first model)
    primary_key = "logistic_regression" if "logistic_regression" in ordered_models else next(iter(ordered_models))
    primary_res = ordered_models[primary_key]
    legacy_metrics = {
        "model_name": primary_res["model_name"],
        "train_size": summary_payload["train_size"],
        "test_size": summary_payload["test_size"],
        "label_cols": LABEL_COLS,
        "train": primary_res["train"],
        "test": primary_res["test"],
    }
    (OUTPUT_DIR / "simple_metrics.json").write_text(json.dumps(legacy_metrics, indent=2), encoding="utf-8")

    print(f"\nSaved {len(ordered_models)} models & metrics to: {OUTPUT_DIR}")
    return summary_payload


def main():
    train_all_models()


if __name__ == "__main__":
    main()
