"""
Prediction & Explainability Helpers for the Simple Streamlit App
----------------------------------------------------------------
Aligned to the 10-label foundational Bhagavad Gita schema (`LABEL_COLS`):
  - 9 Positive Mindfulness Dimensions:
      Wisdom, Knowledge, Righteous action without attachment, Equanimity,
      Self awareness, Meditation, Devotion, Liberation, Divine consciousness
  - 1 Negative / Shadow Dimension:
      Negative

Supports:
  1. All 4 Local BERT-Family Models trained via `train_transformers.py`:
     - BERT (`bert`), RoBERTa (`roberta`), DeBERTa-v3 (`deberta`),
       SBERT (`sbert` + Canonical Cosine Anchor Bank)
  2. All 4 Fast Classical Baseline Models trained via `train_simple.py`:
     - Logistic Regression, Linear SVM, Complement Naive Bayes, Random Forest
  3. Optional Notebook 02 Transformer Checkpoints (schema-verified)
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

from config import (
    DEFAULT_THRESHOLD,
    LABEL_COLS,
    MINDFULNESS_ALPHA,
    NEGATIVE_COL,
    NOTEBOOK_OUTPUT_ROOT,
    POSITIVE_MINDFULNESS_COLS,
    SIMPLE_MODEL_DIR,
    clean_verse_text,
    ensure_writable_hf_cache,
    get_transformer_models_dir,
    get_transformer_params,
)

SIMPLE_MODEL_PATH = SIMPLE_MODEL_DIR / "simple_model.pkl"
SIMPLE_METRICS_PATH = SIMPLE_MODEL_DIR / "simple_metrics.json"
ALL_MODELS_METRICS_PATH = SIMPLE_MODEL_DIR / "all_models_metrics.json"
NOTEBOOK_ARTIFACTS_DIR = NOTEBOOK_OUTPUT_ROOT

TRANSFORMER_MODEL_ORDER = [
    ("bert", "BERT"),
    ("roberta", "RoBERTa"),
    ("deberta", "DeBERTa-v3"),
    ("sbert", "SBERT"),
]

LOCAL_MODEL_ORDER = [
    ("logistic_regression", "Logistic Regression"),
    ("linear_svm", "Linear SVM (Calibrated)"),
    ("naive_bayes", "Complement Naive Bayes"),
    ("random_forest", "Random Forest"),
]


def schema_matches_current(label_cols) -> bool:
    """Verify a saved checkpoint or metrics file matches the exact 10-label `LABEL_COLS` schema."""
    if label_cols is None:
        return False
    return list(label_cols) == LABEL_COLS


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


def compute_mindfulness_index(
    probs: dict[str, float],
    sbert_sim: dict[str, float] | None = None,
    alpha: float = MINDFULNESS_ALPHA,
) -> float:
    """
    Polarity-Aware Composite Mindfulness Index (0 to 100):
      For each dimension c:
        f_c = alpha * p_c + (1 - alpha) * s_c   (if SBERT anchor similarity s_c is available)
        f_c = p_c                               (otherwise)

      Positive Mindfulness Mean across the 9 positive dimensions:
        M_pos = mean_{c in POSITIVE_MINDFULNESS_COLS}( f_c )

      Negative Damping using the `Negative` label:
        MI(x) = 100 * clip( M_pos * (1 - 0.5 * f_Negative), 0, 1 )

    Separating `Negative` prevents selfish/angry/deluded verses from artificially
    inflating the Mindfulness Index while preserving nuanced mixed verses.
    """
    pos_cols = [c for c in POSITIVE_MINDFULNESS_COLS if c in probs]
    if not pos_cols:
        pos_cols = list(probs.keys())

    def _fused(col: str) -> float:
        p_val = float(probs.get(col, 0.0))
        if sbert_sim is not None and col in sbert_sim:
            return alpha * p_val + (1.0 - alpha) * float(sbert_sim[col])
        return p_val

    pos_mean = float(np.mean([_fused(c) for c in pos_cols])) if pos_cols else 0.0
    neg_val = _fused(NEGATIVE_COL) if NEGATIVE_COL in probs else 0.0
    damped = float(np.clip(pos_mean * (1.0 - 0.5 * neg_val), 0.0, 1.0))
    return round(100.0 * damped, 2)


# ------------------------------------------------------------------
# 1. Local BERT-Family Transformer Models (python_app/saved_transformer_models/)
# ------------------------------------------------------------------
def list_trained_transformer_models() -> list[tuple[str, str]]:
    """Return [(key, display_name)] for all schema-compatible trained BERT/RoBERTa/DeBERTa/SBERT models."""
    t_dir = get_transformer_models_dir()
    if not t_dir.exists():
        return []
    found = []
    for key, name in TRANSFORMER_MODEL_ORDER:
        sub = t_dir / key
        weight_file = sub / ("mlp_head.pt" if key == "sbert" else "model_state.pt")
        meta_file = sub / "bundle_meta.json"
        if weight_file.exists() and meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if schema_matches_current(meta.get("label_cols")):
                    found.append((key, name))
            except Exception:
                continue
    return found


def has_stale_transformer_models() -> bool:
    """Return True if old-schema BERT checkpoints exist on disk that need retraining on `train.csv`."""
    t_dir = get_transformer_models_dir()
    if not t_dir.exists():
        return False
    for key, _ in TRANSFORMER_MODEL_ORDER:
        meta_file = t_dir / key / "bundle_meta.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if not schema_matches_current(meta.get("label_cols")):
                    return True
            except Exception:
                return True
    return False


def load_trained_transformer(model_key: str) -> dict:
    """
    Load one trained BERT/RoBERTa/DeBERTa/SBERT model into memory.
    Uses eager attention for BERT/RoBERTa/DeBERTa so self-attention highlights always work cleanly.
    """
    import torch
    from train_transformers import (
        build_sbert_mlp_head,
        build_transformer_classifier,
        clear_vram,
        load_safe_sbert,
        load_safe_tokenizer,
        load_transformer_weights,
        resolve_torch_device,
        safe_torch_load,
    )

    ensure_writable_hf_cache()
    clear_vram()
    t_dir = get_transformer_models_dir()
    bundle_dir = t_dir / model_key
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))

    if not schema_matches_current(meta.get("label_cols")):
        raise ValueError(
            f"Saved {model_key.upper()} checkpoint was trained on an older label schema "
            f"({meta.get('label_cols')}). Please retrain on the new 10-label `train.csv` in Tab 2."
        )

    device = resolve_torch_device(get_transformer_params().get("transformer_device", "auto"))

    if model_key == "sbert":
        encoder = load_safe_sbert(meta["checkpoint"], device=device)
        mlp = build_sbert_mlp_head(
            in_dim=int(meta.get("embed_dim", 384)),
            hidden_dim=int(meta.get("hidden_dim", 256)),
            num_labels=len(meta["label_cols"]),
            dropout_rate=float(meta.get("dropout_rate", 0.25)),
        )
        mlp.load_state_dict(safe_torch_load(bundle_dir / "mlp_head.pt", map_location=device))
        mlp.to(device).eval()

        anchor_path = t_dir / "sbert_anchors.npz"
        anchors = None
        if anchor_path.exists():
            npz = np.load(anchor_path, allow_pickle=True)
            anchor_labels = npz["label_cols"].tolist() if "label_cols" in npz else None
            if schema_matches_current(anchor_labels):
                anchors = npz["anchors"].astype(np.float32)

        return {
            "kind": "sbert",
            "model_key": "sbert",
            "meta": meta,
            "encoder": encoder,
            "mlp": mlp,
            "anchors": anchors,
            "device": device,
        }

    tokenizer = load_safe_tokenizer(bundle_dir)
    model = build_transformer_classifier(
        checkpoint=meta["checkpoint"],
        num_labels=len(meta["label_cols"]),
        pool_strategy=meta["pool_strategy"],
        dropout_rate=float(meta.get("dropout_rate", 0.1)),
        gradient_checkpointing=False,
        eager_attention=True,
        head_type=meta.get("head_type", "linear"),
    )
    load_transformer_weights(model, bundle_dir / "model_state.pt", map_location=device)
    model.to(device).eval()
    return {
        "kind": "encoder",
        "model_key": model_key,
        "meta": meta,
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
    }


def _extract_attention_words(model, tokenizer, enc: dict) -> list[tuple[str, float]]:
    """Extract last-layer [CLS] self-attention scores merged cleanly into whole words."""
    import torch

    try:
        with torch.inference_mode():
            out = model(**enc, output_attentions=True)
        attentions = out.get("attentions")
        if not attentions:
            return []
        last_attn = attentions[-1][0].mean(dim=0)  # (seq_len, seq_len)
        cls_scores = last_attn[0].float().cpu().numpy()
    except Exception:
        return []
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].cpu().tolist())
    special = set(tokenizer.all_special_tokens)

    words: list[str] = []
    scores: list[float] = []
    for tok, sc in zip(tokens, cls_scores):
        if tok in special:
            continue
        if tok.startswith("##"):
            if words:
                words[-1] += tok[2:]
                scores[-1] = max(scores[-1], float(sc))
        elif tok.startswith("▁") or tok.startswith("Ġ"):
            clean_tok = tok[1:]
            if clean_tok:
                words.append(clean_tok)
                scores.append(float(sc))
        elif not words or re.match(r"^[.,;:!?'\"()\-]+$", tok):
            words.append(tok)
            scores.append(float(sc))
        else:
            words[-1] += tok
            scores[-1] = max(scores[-1], float(sc))

    # Filter pure punctuation & normalize to [0, 1]
    filtered = [(w, s) for w, s in zip(words, scores) if re.search(r"[A-Za-z0-9]", w)]
    if not filtered:
        return []
    arr = np.array([s for _, s in filtered], dtype=np.float32)
    if arr.max() - arr.min() > 1e-9:
        arr = (arr - arr.min()) / (arr.max() - arr.min())
    ranked = sorted(zip([w for w, _ in filtered], arr.tolist()), key=lambda x: x[1], reverse=True)
    return [(w, round(float(s), 4)) for w, s in ranked[:8]]


def predict_with_loaded_transformer(
    sentence: str,
    loaded_bundle: dict,
    threshold_override: float | None = None,
) -> dict:
    """Run inference + attention/semantic explainability on a loaded BERT/RoBERTa/DeBERTa/SBERT bundle."""
    import torch

    cleaned_sentence = clean_verse_text(sentence)
    meta = loaded_bundle["meta"]
    labels = meta["label_cols"]
    device = loaded_bundle["device"]
    saved_thresholds = meta.get("thresholds", {})
    alpha = float(get_transformer_params().get("mindfulness_alpha", MINDFULNESS_ALPHA))

    sbert_sim_dict = None
    top_words: list[tuple[str, float]] = []

    if loaded_bundle["kind"] == "sbert":
        encoder = loaded_bundle["encoder"]
        mlp = loaded_bundle["mlp"]
        anchors = loaded_bundle.get("anchors")

        emb = encoder.encode([cleaned_sentence], normalize_embeddings=True, show_progress_bar=False)
        with torch.no_grad():
            probs_arr = torch.sigmoid(mlp(torch.tensor(emb, dtype=torch.float32, device=device)))[0].cpu().numpy()

        if anchors is not None and len(anchors) == len(labels):
            sim_arr = np.clip((emb @ anchors.T)[0], 0.0, 1.0)
            sbert_sim_dict = {col: round(float(s), 4) for col, s in zip(labels, sim_arr)}

        # Word-level semantic cosine contribution against top predicted anchor
        top_idx = int(np.argmax(probs_arr))
        cand_words = list(dict.fromkeys(w for w in re.findall(r"[A-Za-z]{3,}", cleaned_sentence)))
        if cand_words and anchors is not None and top_idx < len(anchors):
            w_embs = encoder.encode(cand_words, normalize_embeddings=True, show_progress_bar=False)
            w_sims = np.clip(w_embs @ anchors[top_idx], 0.0, 1.0)
            top_words = sorted(
                [(w, round(float(s), 4)) for w, s in zip(cand_words, w_sims)],
                key=lambda x: x[1],
                reverse=True,
            )[:8]
    else:
        model = loaded_bundle["model"]
        tokenizer = loaded_bundle["tokenizer"]
        enc = tokenizer(
            cleaned_sentence,
            truncation=True,
            max_length=int(meta.get("max_length", 128)),
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc, output_attentions=False)["logits"]
            probs_arr = torch.sigmoid(logits)[0].cpu().numpy()

        top_words = _extract_attention_words(model, tokenizer, enc)

    probs = {col: round(float(p), 4) for col, p in zip(labels, probs_arr)}
    if threshold_override is not None:
        active_labels = [col for col, p in probs.items() if p >= threshold_override]
    else:
        active_labels = [col for col, p in probs.items() if p >= float(saved_thresholds.get(col, 0.50))]

    top_label = max(probs, key=probs.get)
    polarity, vader_score = get_polarity(cleaned_sentence)
    mi_score = compute_mindfulness_index(probs, sbert_sim=sbert_sim_dict, alpha=alpha)
    negative_score = round(float(probs.get(NEGATIVE_COL, 0.0)), 4)

    return {
        "sentence": cleaned_sentence,
        "model_used": f"{meta['display_name']} ({meta['checkpoint']})",
        "probabilities": probs,
        "sbert_alignment": sbert_sim_dict,
        "active_labels": active_labels,
        "top_label": top_label,
        "mindfulness_index": mi_score,
        "negative_score": negative_score,
        "mi_mode": "Polarity-Aware Composite (9 Positive + SBERT Anchors, Negative-Damped)"
        if sbert_sim_dict
        else "Polarity-Aware Probability Mean (9 Positive, Negative-Damped)",
        "polarity": polarity,
        "vader_compound": vader_score,
        "top_words": top_words,
        "explain_metric": "Cosine Similarity to Anchor" if loaded_bundle["kind"] == "sbert" else "Normalized Self-Attention",
    }


# ------------------------------------------------------------------
# 2. Fast Classical ML Baseline Models (python_app/saved_simple_model/)
# ------------------------------------------------------------------
def _classical_metrics_schema_ok() -> bool:
    if not ALL_MODELS_METRICS_PATH.exists():
        return False
    try:
        data = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
        return schema_matches_current(data.get("label_cols"))
    except Exception:
        return False


def list_trained_local_models() -> list[tuple[str, str]]:
    """Return [(model_key, display_name)] for schema-compatible trained classical `.pkl` models."""
    if ALL_MODELS_METRICS_PATH.exists() and not _classical_metrics_schema_ok():
        return []

    found = []
    for key, name in LOCAL_MODEL_ORDER:
        pkl_path = SIMPLE_MODEL_DIR / f"model_{key}.pkl"
        if pkl_path.exists():
            if _classical_metrics_schema_ok():
                found.append((key, name))
            else:
                try:
                    bundle = joblib.load(pkl_path)
                    if schema_matches_current(bundle.get("label_cols")):
                        found.append((key, name))
                except Exception:
                    continue
    if not found and SIMPLE_MODEL_PATH.exists():
        try:
            bundle = joblib.load(SIMPLE_MODEL_PATH)
            if schema_matches_current(bundle.get("label_cols")):
                found.append(("logistic_regression", "Logistic Regression"))
        except Exception:
            pass
    return found


def load_trained_model(model_key: str = "logistic_regression") -> dict:
    """
    Load a specific trained classical baseline bundle.
    Automatically retrains on the new 10-label `train.csv` if missing or stale.
    """
    model_path = SIMPLE_MODEL_DIR / f"model_{model_key}.pkl"
    if model_path.exists():
        bundle = joblib.load(model_path)
        if schema_matches_current(bundle.get("label_cols")):
            return bundle
    if model_key == "logistic_regression" and SIMPLE_MODEL_PATH.exists():
        bundle = joblib.load(SIMPLE_MODEL_PATH)
        if schema_matches_current(bundle.get("label_cols")):
            return bundle

    from train_simple import train_all_models

    train_all_models()
    if model_path.exists():
        return joblib.load(model_path)
    return joblib.load(SIMPLE_MODEL_PATH)


def load_simple_model() -> dict:
    return load_trained_model("logistic_regression")


def _extract_word_contributions(pipeline, sentence: str, top_idx: int) -> list[tuple[str, float]]:
    tfidf = pipeline.named_steps["tfidf"]
    ovr_clf = pipeline.named_steps["clf"]
    est = ovr_clf.estimators_[top_idx]

    vec = tfidf.transform([sentence])
    feature_names = tfidf.get_feature_names_out()

    weights = None
    if hasattr(est, "coef_"):
        weights = est.coef_[0]
    elif hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
        coef_list = [
            cc.estimator.coef_[0]
            for cc in est.calibrated_classifiers_
            if hasattr(cc, "estimator") and hasattr(cc.estimator, "coef_")
        ]
        if coef_list:
            weights = np.mean(coef_list, axis=0)
    elif hasattr(est, "feature_log_prob_"):
        log_probs = est.feature_log_prob_
        weights = log_probs[1] - log_probs[0] if log_probs.shape[0] > 1 else -log_probs[0]
    elif hasattr(est, "feature_importances_"):
        weights = est.feature_importances_

    word_scores = []
    for col_idx, val in zip(vec.indices, vec.data):
        score = float(val * weights[col_idx]) if weights is not None else float(val)
        word_scores.append((feature_names[col_idx], round(score, 4)))

    word_scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return word_scores[:8]


def predict_with_simple_model(sentence: str, bundle: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    cleaned_sentence = clean_verse_text(sentence)
    pipeline = bundle["pipeline"]
    labels = bundle.get("label_cols", LABEL_COLS)
    model_name = bundle.get("display_name", "Logistic Regression")

    probs_arr = pipeline.predict_proba([cleaned_sentence])[0]
    probs = {col: round(float(p), 4) for col, p in zip(labels, probs_arr)}
    active_labels = [col for col, p in probs.items() if p >= threshold]

    top_idx = int(np.argmax(probs_arr))
    top_label = labels[top_idx]
    word_scores = _extract_word_contributions(pipeline, cleaned_sentence, top_idx)

    polarity, vader_score = get_polarity(cleaned_sentence)
    return {
        "sentence": cleaned_sentence,
        "model_used": model_name,
        "probabilities": probs,
        "sbert_alignment": None,
        "active_labels": active_labels,
        "top_label": top_label,
        "mindfulness_index": compute_mindfulness_index(probs),
        "negative_score": round(float(probs.get(NEGATIVE_COL, 0.0)), 4),
        "mi_mode": "Polarity-Aware Probability Mean (9 Positive, Negative-Damped)",
        "polarity": polarity,
        "vader_compound": vader_score,
        "top_words": word_scores,
        "explain_metric": "TF-IDF Weight Contribution",
    }


# ------------------------------------------------------------------
# 3. Optional Notebook 02 Transformer Checkpoints (Schema-Verified)
# ------------------------------------------------------------------
def list_available_notebook_models() -> list[str]:
    models_dir = NOTEBOOK_ARTIFACTS_DIR / "saved_models"
    if not models_dir.exists():
        return []
    found = []
    for key in ["deberta", "roberta", "bert"]:
        meta_path = models_dir / key / "bundle_meta.json"
        if (models_dir / key / "model_state.pt").exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if schema_matches_current(meta.get("label_cols")):
                    found.append(key)
            except Exception:
                continue
    return found


def predict_with_notebook_transformer(sentence: str, run_key: str) -> dict:
    import torch
    from train_transformers import (
        build_transformer_classifier,
        load_safe_tokenizer,
        load_transformer_weights,
    )

    bundle_dir = NOTEBOOK_ARTIFACTS_DIR / "saved_models" / run_key
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    if not schema_matches_current(meta.get("label_cols")):
        raise ValueError(
            f"Notebook checkpoint `{run_key}` uses an outdated label schema. Retrain on `train.csv`."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_safe_tokenizer(bundle_dir)
    model = build_transformer_classifier(
        checkpoint=meta["checkpoint"],
        num_labels=len(meta["label_cols"]),
        pool_strategy=meta["pool_strategy"],
        dropout_rate=float(meta.get("dropout_rate", 0.1)),
        eager_attention=True,
        head_type=meta.get("head_type", "linear"),
    )
    load_transformer_weights(model, bundle_dir / "model_state.pt", map_location=device)
    model.to(device).eval()

    loaded_bundle = {
        "kind": "encoder",
        "model_key": run_key,
        "meta": meta,
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
    }
    return predict_with_loaded_transformer(sentence, loaded_bundle, threshold_override=None)


# ------------------------------------------------------------------
# 4. Batch CSV Prediction Helper (for Tab 1 `verse` CSV Upload)
# ------------------------------------------------------------------
def predict_batch_sentences(
    sentences: list[str],
    kind: str,
    bundle: dict,
    threshold_override: float | None = DEFAULT_THRESHOLD,
    batch_size: int = 32,
    progress_callback=None,
) -> tuple[list[dict], str]:
    """
    Score a list of sentences/verses in clean batches using any loaded model
    ('transformer' or 'classical'). Automatically cleans UTF-8 mojibake.
    Returns (structured_rows, model_display_name).
    """
    clean_sents = [clean_verse_text(str(s)) for s in sentences]
    clean_sents = [s for s in clean_sents if len(s) > 0]
    n_total = len(clean_sents)
    if n_total == 0:
        return [], "Unknown"

    alpha = float(get_transformer_params().get("mindfulness_alpha", MINDFULNESS_ALPHA))
    sbert_sims_matrix = None

    if kind == "transformer":
        import torch

        meta = bundle["meta"]
        labels = meta["label_cols"]
        device = bundle["device"]
        model_name = f"{meta['display_name']} ({meta['checkpoint']})"
        saved_thresholds = meta.get("thresholds", {})

        if bundle["kind"] == "sbert":
            encoder = bundle["encoder"]
            mlp = bundle["mlp"]
            anchors = bundle.get("anchors")
            if progress_callback:
                progress_callback(0.3, f"Encoding {n_total} verses with SBERT...")
            embs = encoder.encode(clean_sents, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
            with torch.no_grad():
                probs_matrix = torch.sigmoid(
                    mlp(torch.tensor(embs, dtype=torch.float32, device=device))
                ).cpu().numpy()
            if anchors is not None and len(anchors) == len(labels):
                sbert_sims_matrix = np.clip(embs @ anchors.T, 0.0, 1.0)
            if progress_callback:
                progress_callback(0.85, "Computing Polarity-Aware Mindfulness Index...")
        else:
            model = bundle["model"]
            tokenizer = bundle["tokenizer"]
            max_len = int(meta.get("max_length", 128))
            all_probs = []
            for start in range(0, n_total, batch_size):
                batch_txt = clean_sents[start : start + batch_size]
                enc = tokenizer(batch_txt, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = model(**enc, output_attentions=False)["logits"]
                    all_probs.append(torch.sigmoid(logits).float().cpu().numpy())
                if progress_callback:
                    done = min(start + batch_size, n_total)
                    progress_callback(0.85 * (done / n_total), f"Scoring verses ({done}/{n_total})...")
            probs_matrix = np.vstack(all_probs)
    else:
        pipeline = bundle["pipeline"]
        labels = bundle.get("label_cols", LABEL_COLS)
        model_name = bundle.get("display_name", "Logistic Regression")
        saved_thresholds = {}
        if progress_callback:
            progress_callback(0.4, f"Scoring {n_total} verses with {model_name}...")
        probs_matrix = pipeline.predict_proba(clean_sents)

    rows = []
    for idx, text in enumerate(clean_sents):
        probs = {col: round(float(probs_matrix[idx, i]), 4) for i, col in enumerate(labels)}
        s_sim = (
            {col: round(float(sbert_sims_matrix[idx, i]), 4) for i, col in enumerate(labels)}
            if sbert_sims_matrix is not None
            else None
        )
        if threshold_override is not None:
            active = [col for col, p in probs.items() if p >= threshold_override]
        else:
            active = [col for col, p in probs.items() if p >= float(saved_thresholds.get(col, 0.50))]

        top_label = max(probs, key=probs.get)
        polarity, vader = get_polarity(text)
        mi_score = compute_mindfulness_index(probs, sbert_sim=s_sim, alpha=alpha)
        neg_score = round(float(probs.get(NEGATIVE_COL, 0.0)), 4)

        row_dict = {
            "Row": idx + 1,
            "Verse": text,
            "Model": model_name,
            "Mindfulness_Index": mi_score,
            "Negative_Score": neg_score,
            "Polarity": polarity,
            "VADER_Score": vader,
            "Top_Dimension": top_label,
            "Active_Values": len(active),
            "Predicted_Labels": ", ".join(active) if active else "None",
        }
        for col in labels:
            row_dict[f"Prob_{col}"] = probs[col]
        rows.append(row_dict)

    if progress_callback:
        progress_callback(1.0, f"Completed scoring {n_total} verses!")
    return rows, model_name
