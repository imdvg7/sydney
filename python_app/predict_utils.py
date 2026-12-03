"""
Prediction & Explainability Helpers for the Simple Streamlit App
----------------------------------------------------------------
Supports:
  1. Simple Baseline Model (TF-IDF + Logistic Regression from train_simple.py)
  2. Optional Transformer Checkpoints saved by Notebook 02 (BERT / RoBERTa / DeBERTa)
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except ImportError:
    _VADER = None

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
SIMPLE_MODEL_PATH = APP_DIR / "saved_simple_model" / "simple_model.pkl"
SIMPLE_METRICS_PATH = APP_DIR / "saved_simple_model" / "simple_metrics.json"
NOTEBOOK_ARTIFACTS_DIR = APP_DIR.parent / "notebooks" / "artifacts"


def get_polarity(sentence: str) -> tuple[str, float]:
    """Return (Positive/Neutral/Negative, compound score) using VADER."""
    if _VADER is None:
        return "Neutral", 0.0
    score = float(_VADER.polarity_scores(sentence)["compound"])
    if score >= 0.05:
        return "Positive", round(score, 3)
    if score <= -0.05:
        return "Negative", round(score, 3)
    return "Neutral", round(score, 3)


def compute_mindfulness_index(probs: dict[str, float]) -> float:
    """
    Simple scalar Mindfulness Index (0 to 100):
    Average confidence across the 10 mindfulness dimensions * 100.
    """
    vals = list(probs.values())
    return round(100.0 * float(np.mean(vals)), 2)


def load_simple_model():
    """Load the TF-IDF + Logistic Regression model (auto-trains if missing)."""
    if not SIMPLE_MODEL_PATH.exists():
        from train_simple import main as train_now
        train_now()
    return joblib.load(SIMPLE_MODEL_PATH)


def predict_with_simple_model(sentence: str, bundle: dict, threshold: float = 0.50) -> dict:
    """Predict 10 mindfulness probabilities and top influential words."""
    pipeline = bundle["pipeline"]
    labels = bundle["label_cols"]

    probs_arr = pipeline.predict_proba([sentence])[0]
    probs = {col: round(float(p), 4) for col, p in zip(labels, probs_arr)}
    active_labels = [col for col, p in probs.items() if p >= threshold]

    # Simple word-level explainability: TF-IDF weight * LogisticRegression coefficient
    tfidf = pipeline.named_steps["tfidf"]
    ovr_clf = pipeline.named_steps["clf"]
    top_idx = int(np.argmax(probs_arr))
    top_label = labels[top_idx]

    vec = tfidf.transform([sentence])
    feature_names = tfidf.get_feature_names_out()
    coefs = ovr_clf.estimators_[top_idx].coef_[0]

    word_scores = []
    for col_idx, val in zip(vec.indices, vec.data):
        contribution = float(val * coefs[col_idx])
        word_scores.append((feature_names[col_idx], round(contribution, 4)))
    word_scores.sort(key=lambda x: abs(x[1]), reverse=True)

    polarity, vader_score = get_polarity(sentence)
    return {
        "sentence": sentence,
        "model_used": "TF-IDF + Logistic Regression",
        "probabilities": probs,
        "active_labels": active_labels,
        "top_label": top_label,
        "mindfulness_index": compute_mindfulness_index(probs),
        "polarity": polarity,
        "vader_compound": vader_score,
        "top_words": word_scores[:8],
    }


def list_available_notebook_models() -> list[str]:
    """Check if BERT/RoBERTa/DeBERTa checkpoints exist from Notebook 02."""
    models_dir = NOTEBOOK_ARTIFACTS_DIR / "saved_models"
    if not models_dir.exists():
        return []
    found = []
    for key in ["deberta", "roberta", "bert"]:
        if (models_dir / key / "model_state.pt").exists() and (models_dir / key / "bundle_meta.json").exists():
            found.append(key)
    return found


def predict_with_notebook_transformer(sentence: str, run_key: str) -> dict:
    """
    Optional: Run inference using a fine-tuned PyTorch transformer from Notebook 02.
    Requires torch and transformers to be installed.
    """
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    bundle_dir = NOTEBOOK_ARTIFACTS_DIR / "saved_models" / run_key
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _SimpleTransformerWrapper(nn.Module):
        def __init__(self, checkpoint, num_labels, pool_strategy, dropout_rate):
            super().__init__()
            self.pool_strategy = pool_strategy
            cfg = AutoConfig.from_pretrained(checkpoint)
            self.encoder = AutoModel.from_pretrained(checkpoint, config=cfg)
            self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            self.classifier = nn.Linear(cfg.hidden_size, num_labels)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "return_dict": True}
            if token_type_ids is not None and "token_type_ids" in self.encoder.forward.__code__.co_varnames:
                kwargs["token_type_ids"] = token_type_ids
            hidden = self.encoder(**kwargs).last_hidden_state
            if self.pool_strategy == "mean":
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                pooled = hidden[:, 0, :]
            return self.classifier(self.dropout(pooled))

    tokenizer = AutoTokenizer.from_pretrained(bundle_dir)
    model = _SimpleTransformerWrapper(
        meta["checkpoint"], len(meta["label_cols"]), meta["pool_strategy"], meta["dropout_rate"]
    )
    model.load_state_dict(torch.load(bundle_dir / "model_state.pt", map_location=device))
    model.to(device).eval()

    enc = tokenizer(sentence, truncation=True, max_length=meta.get("max_length", 128), return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        probs_arr = torch.sigmoid(model(**enc))[0].cpu().numpy()

    labels = meta["label_cols"]
    thresholds = meta.get("thresholds", {})
    probs = {col: round(float(p), 4) for col, p in zip(labels, probs_arr)}
    active_labels = [col for col, p in probs.items() if p >= thresholds.get(col, 0.50)]
    top_label = max(probs, key=probs.get)

    # Lightweight keyword highlights from sentence tokens
    tokens = [w for w in re.findall(r"[A-Za-z]{4,}", sentence.lower())][:8]
    polarity, vader_score = get_polarity(sentence)
    return {
        "sentence": sentence,
        "model_used": f"{meta['display_name']} ({meta['checkpoint']})",
        "probabilities": probs,
        "active_labels": active_labels,
        "top_label": top_label,
        "mindfulness_index": compute_mindfulness_index(probs),
        "polarity": polarity,
        "vader_compound": vader_score,
        "top_words": [(tok, probs[top_label]) for tok in tokens],
    }
