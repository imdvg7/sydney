"""
4 BERT-Family Multi-Label Trainer (BERT, RoBERTa, DeBERTa-v3, SBERT)
--------------------------------------------------------------------
Reads all training hyperparameters directly from the shared root `.env` file
via `config.py`, trains on the foundational 10-label Bhagavad Gita dataset,
and adapts automatically to GPU or CPU hardware:

  - Hardware-Aware Training Modes (`transformer_train_mode` in `.env`):
      * `auto` (default):
          - On CUDA GPU -> `full` end-to-end fine-tuning with fp16 + dynamic batch padding.
          - On CPU      -> `frozen_head` fast encoder feature-extraction (length-sorted
                           dynamic padding) + LayerNorm/GELU MLP head (~20–60s/model!).
      * `frozen_head`   : Fast CPU-friendly mode using each model's authentic encoder
                          & pooling ([CLS] / <s> / Masked Mean) + MLP head.
      * `last_2_layers` : Unfreezes the top 2 transformer blocks + classification head.
      * `full`          : Full end-to-end fine-tuning across all layers.

  - Resilience & Speed Guarantees:
      * `TOKENIZERS_PARALLELISM=false` to prevent Linux Rust/OpenMP thread deadlocks.
      * Cache-first (`local_files_only=True`) Hugging Face loading to avoid offline DNS hangs.
      * Length-sorted dynamic padding (4x–6x faster than `padding="max_length"`).
      * Live flushed progress & ETA in both terminal (`flush=True`) and Streamlit UI.
      * Atomic mid-extraction / mid-epoch / end-of-epoch resume checkpoints.
      * Immediate per-model saving to `transformer_models_metrics.json`.

Run from CLI:
    python python_app/train_transformers.py
Or trigger directly from the Streamlit "2. Train Models" tab.
"""

import contextlib
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

# Prevent Linux Rust tokenizers + PyTorch OpenMP deadlocks BEFORE importing transformers/torch
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config import (
    LABEL_COLS,
    ensure_writable_hf_cache,
    get_transformer_models_dir,
    get_transformer_params,
    load_training_dataframe,
)

TRANSFORMER_CATALOG = {
    "bert": {
        "display_name": "BERT",
        "family": "WordPiece Bidirectional Encoder",
        "pool_strategy": "cls",
        "dropout_rate": 0.15,
        "checkpoint_env_key": "bert_checkpoint",
        "short_desc": "Bidirectional WordPiece encoder using the [CLS] token representation for 10-label classification.",
    },
    "roberta": {
        "display_name": "RoBERTa",
        "family": "Byte-Level BPE Encoder",
        "pool_strategy": "roberta",
        "dropout_rate": 0.2,
        "checkpoint_env_key": "roberta_checkpoint",
        "short_desc": "Dynamically masked BPE encoder with Dropout(0.2) on <s>; handles philosophical phrasing smoothly.",
    },
    "deberta": {
        "display_name": "DeBERTa-v3",
        "family": "Disentangled Attention Encoder",
        "pool_strategy": "mean",
        "dropout_rate": 0.15,
        "checkpoint_env_key": "deberta_checkpoint",
        "short_desc": "Separates content and relative-position attention with Masked Mean Pooling across all tokens.",
    },
    "sbert": {
        "display_name": "SBERT",
        "family": "Siamese Semantic Embedding Encoder",
        "pool_strategy": "sbert_mlp",
        "dropout_rate": 0.25,
        "checkpoint_env_key": "sbert_checkpoint",
        "short_desc": "Fast 384-d Siamese sentence embeddings + MLP head + Canonical Cosine Anchor Bank for Mindfulness Index.",
    },
}

# Canonical Bhagavad Gita semantic descriptions for all 10 labels (blended 50/50 with train centroids)
CANONICAL_ANCHOR_TEXTS = {
    "Wisdom": (
        "Illumined spiritual wisdom, sagacity, clear discernment of eternal truth over fleeting appearances, "
        "steadfast understanding of the sage who sees rightly."
    ),
    "Knowledge": (
        "Sacred knowledge of Sankhya, dharma, the three gunas, the field and the knower of the field, "
        "scriptural instruction, and intellectual understanding of cosmic principles."
    ),
    "Righteous action without attachment": (
        "Performing one's prescribed duty and karma yoga wholeheartedly without craving rewards or fruits "
        "of action, acting selflessly for the welfare of the world."
    ),
    "Equanimity": (
        "Perfect evenness and steadiness of mind, remaining alike in pleasure and pain, victory and defeat, "
        "profit and loss, praise and blame, unshaken by dualities."
    ),
    "Self awareness": (
        "Mastery over the senses and restless mind, honest inner self-control, observing ego, desires, "
        "and mental fluctuations as a detached inner witness."
    ),
    "Meditation": (
        "Practicing dhyana yoga, sitting still with steady breath and single-pointed concentration, "
        "withdrawing the senses inward into deep absorption and samadhi."
    ),
    "Devotion": (
        "Wholehearted bhakti, loving surrender, faith, refuge, prayer, and offering all actions and thoughts "
        "to the Lord with singleness of purpose."
    ),
    "Liberation": (
        "Moksha and freedom from the bonds of karma, breaking the cycle of rebirth and mortality, "
        "attaining supreme peace and eternal release beyond suffering."
    ),
    "Divine consciousness": (
        "Realizing the supreme Self, Brahman, and the eternal Lord dwelling within all beings, "
        "perceiving cosmic unity and the divine presence everywhere."
    ),
    "Negative": (
        "Selfish desire, greed, anger, delusion, fear, grief, ignorance, attachment to pleasure and power, "
        "sin, dishonor, arrogance, and spiritual downfall."
    ),
}


def check_transformer_dependencies() -> tuple[bool, list[str], dict]:
    """Check whether PyTorch, Transformers, and Sentence-Transformers are installed + report GPU/CPU."""
    required = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("sentence_transformers", "sentence-transformers"),
    ]
    missing = [pip_name for mod_name, pip_name in required if importlib.util.find_spec(mod_name) is None]
    device_info = {"device": "cpu", "gpu_name": None, "vram_gb": None, "cuda_available": False}

    if not missing:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            device_info = {
                "device": "cuda",
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 2),
                "cuda_available": True,
            }
    return len(missing) == 0, missing, device_info


def get_transformer_metrics_path() -> Path:
    return get_transformer_models_dir() / "transformer_models_metrics.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically so an interruption mid-write never corrupts JSON metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(obj, path: Path) -> None:
    """Save PyTorch checkpoint atomically so a mid-save interruption never corrupts weights."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_npz_save(path: Path, **arrays) -> None:
    """Save NumPy .npz archive atomically without auto-appending an extra .npz suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def resolve_train_mode(requested: str, device_type: str) -> str:
    """
    Resolve effective training mode:
      - `auto` -> `full` on CUDA GPU, `frozen_head` on CPU (fast & accurate like SBERT).
      - Explicit `frozen_head`, `last_2_layers`, or `full` is always respected.
    """
    req = (requested or "auto").strip().lower()
    if req in {"frozen_head", "last_2_layers", "full"}:
        return req
    return "full" if device_type == "cuda" else "frozen_head"


def _compute_run_signature(
    model_key: str,
    checkpoint: str,
    csv_path: Path,
    total_rows: int,
    params: dict,
    effective_mode: str = "full",
) -> str:
    """Deterministic signature ensuring resume checkpoints only apply to the exact same dataset & setup."""
    payload = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "train_mode": effective_mode,
        "dataset_name": csv_path.name,
        "total_rows": int(total_rows),
        "label_cols": LABEL_COLS,
        "seed": int(params["random_seed"]),
        "test_size": float(params["train_test_size"]),
        "max_length": int(params["transformer_max_length"]),
    }
    if effective_mode != "frozen_head" and model_key != "sbert":
        payload.update(
            {
                "batch_size": int(params["transformer_batch_size"]),
                "grad_accum": int(params["transformer_grad_accum"]),
                "lr": float(params["transformer_lr"]),
            }
        )
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def get_training_checkpoint_status() -> dict[str, dict]:
    """
    Inspect `saved_transformer_models/` and return live status for each of the 4 BERT-family models:
      - state: 'completed' | 'in_progress' | 'not_started'
      - detail: human-readable progress string
    """
    out_dir = get_transformer_models_dir()
    status: dict[str, dict] = {}
    for key in ["bert", "roberta", "deberta", "sbert"]:
        save_dir = out_dir / key
        resume_meta_path = save_dir / "resume_meta.json"
        bundle_meta_path = save_dir / "bundle_meta.json"
        weight_path = save_dir / ("mlp_head.pt" if key == "sbert" else "model_state.pt")

        has_resume_blob = (save_dir / "resume_checkpoint.pt").exists() or (save_dir / "embed_resume.npz").exists()
        if resume_meta_path.exists() and has_resume_blob:
            try:
                rm = json.loads(resume_meta_path.read_text(encoding="utf-8"))
                if rm.get("label_cols") == LABEL_COLS:
                    ds_name = rm.get("dataset_name", "dataset")
                    phase = rm.get("phase", "finetune")
                    if phase == "encoding":
                        done = int(rm.get("encoded_count", 0))
                        total = int(rm.get("total_count", 0))
                        detail = f"Paused encoding ({done}/{total} verses) on {ds_name} — will resume!"
                    else:
                        ep = int(rm.get("current_epoch", 1))
                        tot_ep = int(rm.get("total_epochs", 1))
                        step = int(rm.get("in_epoch_step", 0))
                        tot_steps = int(rm.get("steps_per_epoch", 0))
                        if step > 0 and tot_steps > 0:
                            detail = f"Paused in Epoch {ep}/{tot_ep} (batch {step}/{tot_steps}) on {ds_name} — will resume!"
                        else:
                            comp = int(rm.get("completed_epochs", 0))
                            detail = f"Completed {comp}/{tot_ep} epochs on {ds_name} — will resume from Epoch {comp + 1}!"
                    status[key] = {"state": "in_progress", "detail": detail, "meta": rm}
                    continue
            except Exception:
                pass

        if bundle_meta_path.exists() and weight_path.exists():
            try:
                bm = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
                if bm.get("label_cols") == LABEL_COLS:
                    ds_name = bm.get("dataset_name", "dataset")
                    eps = bm.get("epochs_trained", "?")
                    mode_tag = bm.get("train_mode", "finetune")
                    status[key] = {
                        "state": "completed",
                        "detail": f"Trained & saved ({eps} epochs, {mode_tag}, {ds_name})",
                        "meta": bm,
                    }
                    continue
            except Exception:
                pass

        status[key] = {"state": "not_started", "detail": "Not trained yet", "meta": {}}
    return status


def _stratified_multilabel_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int,
):
    """
    Stratified multi-label split keeping rare labels (Equanimity, Meditation,
    Self awareness) and neutral Total=0 verses evenly balanced across Train/Val/Test.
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

    col_counts = y.sum(axis=0)
    rarity_order = np.argsort(col_counts)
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


def _autocast_ctx(device_type: str, enabled: bool):
    import torch

    if enabled and device_type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=True)
        return torch.cuda.amp.autocast(enabled=True)
    return contextlib.nullcontext()


def _make_grad_scaler(use_fp16: bool):
    if not use_fp16:
        return None
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            return torch.cuda.amp.GradScaler(enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def safe_torch_load(path: Path, map_location, weights_only: bool = True):
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_transformer_weights(model, weight_path: Path, map_location) -> None:
    """Load either a lightweight head-only checkpoint (`frozen_head`) or a full encoder+head state_dict."""
    state = safe_torch_load(weight_path, map_location=map_location, weights_only=True)
    if isinstance(state, dict) and state.get("_head_only") is True and "head_state_dict" in state:
        model.classifier.load_state_dict(state["head_state_dict"])
    else:
        model.load_state_dict(state)


def resolve_torch_device(requested: str = "auto"):
    """Resolve PyTorch device ('auto' uses CUDA GPU if available, otherwise CPU; 'cpu' forces CPU)."""
    import torch

    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_safe_tokenizer(checkpoint_or_dir):
    """
    Cache-first tokenizer loader:
      1. If local directory -> load directly.
      2. Otherwise try `local_files_only=True` FIRST (instant offline, zero DNS hangs).
      3. Only hit the Hugging Face Hub if not yet cached locally.
    """
    cache_dir = str(ensure_writable_hf_cache() / "hub")
    from transformers import AutoTokenizer

    is_local = Path(str(checkpoint_or_dir)).exists()
    if is_local:
        try:
            return AutoTokenizer.from_pretrained(checkpoint_or_dir)
        except Exception:
            return AutoTokenizer.from_pretrained(checkpoint_or_dir, use_fast=False)

    # Try cached local files first (fast & offline-safe)
    for use_fast in (True, False):
        try:
            return AutoTokenizer.from_pretrained(
                checkpoint_or_dir,
                cache_dir=cache_dir,
                local_files_only=True,
                use_fast=use_fast,
            )
        except Exception:
            continue

    # Not cached yet -> fetch from Hugging Face Hub
    try:
        return AutoTokenizer.from_pretrained(checkpoint_or_dir, cache_dir=cache_dir)
    except Exception:
        return AutoTokenizer.from_pretrained(checkpoint_or_dir, cache_dir=cache_dir, use_fast=False)


def load_safe_sbert(checkpoint: str, device):
    """Cache-first SentenceTransformer loader that avoids DNS timeouts when offline."""
    from sentence_transformers import SentenceTransformer

    sbert_cache = str(ensure_writable_hf_cache() / "sentence_transformers")
    try:
        return SentenceTransformer(
            checkpoint,
            device=str(device),
            cache_folder=sbert_cache,
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer(
            checkpoint,
            device=str(device),
            cache_folder=sbert_cache,
        )


def clear_vram():
    gc.collect()
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_transformer_classifier(
    checkpoint: str,
    num_labels: int = 10,
    pool_strategy: str = "cls",
    dropout_rate: float = 0.1,
    gradient_checkpointing: bool = False,
    eager_attention: bool = False,
    head_type: str = "linear",
):
    """
    Instantiate a clean PyTorch multi-label wrapper around BERT / RoBERTa / DeBERTa.
      - `head_type="linear"` : Dropout -> Linear(H, num_labels) (used for full / last_2_layers fine-tuning)
      - `head_type="mlp"`    : LayerNorm -> Dropout -> Linear(H, 256) -> LayerNorm -> GELU -> Dropout -> Linear(256, num_labels)
                               (used for fast CPU `frozen_head` training — strong accuracy & identical inference path)
    """
    cache_dir = str(ensure_writable_hf_cache() / "hub")
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel
    from transformers.utils import logging as hf_logging

    def _load_config_cache_first():
        try:
            return AutoConfig.from_pretrained(checkpoint, cache_dir=cache_dir, local_files_only=True)
        except Exception:
            return AutoConfig.from_pretrained(checkpoint, cache_dir=cache_dir)

    def _load_model_cache_first(cfg):
        prev_verb = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            for local_only in (True, False):
                load_kwargs = {
                    "config": cfg,
                    "cache_dir": cache_dir,
                    "local_files_only": local_only,
                }
                if eager_attention:
                    load_kwargs["attn_implementation"] = "eager"
                try:
                    return AutoModel.from_pretrained(checkpoint, **load_kwargs)
                except (TypeError, ValueError):
                    load_kwargs.pop("attn_implementation", None)
                    try:
                        return AutoModel.from_pretrained(checkpoint, **load_kwargs)
                    except Exception:
                        if not local_only:
                            raise
                except Exception:
                    if not local_only:
                        raise
        finally:
            hf_logging.set_verbosity(prev_verb)

    class TransformerMultiLabelClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.checkpoint = checkpoint
            self.pool_strategy = pool_strategy
            self.head_type = head_type
            self.config = _load_config_cache_first()

            if gradient_checkpointing and hasattr(self.config, "use_cache"):
                self.config.use_cache = False

            self.encoder = _load_model_cache_first(self.config)

            if gradient_checkpointing:
                if hasattr(self.encoder, "activation_checkpointing_enable"):
                    try:
                        self.encoder.activation_checkpointing_enable()
                    except Exception:
                        pass
                elif hasattr(self.encoder, "gradient_checkpointing_enable"):
                    try:
                        self.encoder.gradient_checkpointing_enable()
                    except Exception:
                        pass

            self._accepts_token_type_ids = (
                "token_type_ids" in inspect.signature(self.encoder.forward).parameters
                and getattr(self.config, "type_vocab_size", 0) > 1
            )

            h_dim = int(self.config.hidden_size)
            if head_type == "mlp":
                self.dropout = nn.Identity()
                self.classifier = nn.Sequential(
                    nn.LayerNorm(h_dim),
                    nn.Dropout(dropout_rate),
                    nn.Linear(h_dim, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Dropout(dropout_rate),
                    nn.Linear(256, num_labels),
                )
            else:
                self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
                self.classifier = nn.Linear(h_dim, num_labels)

        def encode_pooled(self, input_ids, attention_mask, token_type_ids=None, output_attentions=False):
            kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "output_attentions": output_attentions,
                "return_dict": True,
            }
            if token_type_ids is not None and self._accepts_token_type_ids:
                kwargs["token_type_ids"] = token_type_ids

            outputs = self.encoder(**kwargs)
            hidden = outputs.last_hidden_state

            if self.pool_strategy == "mean":
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                pooled = hidden[:, 0, :]

            return pooled, (outputs.attentions if output_attentions else None)

        def forward(self, input_ids, attention_mask, token_type_ids=None, output_attentions=False):
            pooled, attentions = self.encode_pooled(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_attentions=output_attentions,
            )
            logits = self.classifier(self.dropout(pooled))
            return {"logits": logits, "attentions": attentions}

    return TransformerMultiLabelClassifier()


def build_sbert_mlp_head(in_dim: int = 384, hidden_dim: int = 256, num_labels: int = 10, dropout_rate: float = 0.25):
    """Instantiate the weighted MLP classification head on top of SBERT embeddings."""
    import torch.nn as nn

    class SBERTMLPHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, num_labels),
            )

        def forward(self, x):
            return self.net(x)

    return SBERTMLPHead()


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float = 0.50,
) -> dict:
    if isinstance(thresholds, (int, float)):
        thr = np.full(y_prob.shape[1], float(thresholds), dtype=np.float32)
    else:
        thr = np.asarray(thresholds, dtype=np.float32)

    y_pred = (y_prob >= thr[None, :]).astype(int)
    h_loss = float(hamming_loss(y_true, y_pred))
    return {
        "subset_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "label_accuracy": round(1.0 - h_loss, 4),
        "jaccard_samples": round(float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "hamming_loss": round(h_loss, 4),
        "per_class_f1": {
            col: round(float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4)
            for i, col in enumerate(LABEL_COLS)
        },
    }


def tune_per_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low: float = 0.25,
    high: float = 0.75,
    step: float = 0.02,
) -> np.ndarray:
    """Grid-search per-class decision thresholds on the Validation split to maximize each label's F1."""
    grid = np.round(np.arange(low, high + 1e-9, step), 3)
    best_thresholds = np.full(y_true.shape[1], 0.50, dtype=np.float32)
    for c in range(y_true.shape[1]):
        best_f1 = -1.0
        best_t = 0.50
        for t in grid:
            pred_c = (y_prob[:, c] >= t).astype(int)
            score = f1_score(y_true[:, c], pred_c, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        best_thresholds[c] = best_t
    return best_thresholds


def _measure_encoder_latency_ms(
    model,
    tokenizer,
    sample_texts: list[str],
    max_length: int,
    device,
    use_fp16: bool,
    batch_size: int = 16,
) -> float:
    """Measure realistic end-to-end (tokenize + encoder + head) inference latency on a fast 32-verse sample."""
    import torch

    if not sample_texts:
        return 0.0
    sample = sample_texts[:32]
    model.eval()

    with torch.inference_mode():
        # Warmup on up to 4 sentences
        warm_enc = tokenizer(sample[:4], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        warm_enc = {k: v.to(device) for k, v in warm_enc.items()}
        with _autocast_ctx(device.type, use_fp16):
            _ = model(**warm_enc)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(sample), batch_size):
            batch_txt = sample[start : start + batch_size]
            enc = tokenizer(batch_txt, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with _autocast_ctx(device.type, use_fp16):
                _ = torch.sigmoid(model(**enc)["logits"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(len(sample), 1), 3)


def _extract_length_sorted_embeddings(
    model,
    tokenizer,
    all_texts: list[str],
    max_length: int,
    device,
    use_fp16: bool,
    display_name: str,
    save_dir: Path,
    run_sig: str,
    dataset_name: str,
    resume_from_checkpoint: bool,
    step_cb: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """
    Fast length-sorted dynamic-padding encoder pass with atomic mid-run resume caching.
    Eliminates `padding="max_length"` waste (4x–6x speedup on short Bhagavad Gita verses)
    and prints live progress + ETA every ~2 seconds.
    """
    import torch

    n_total = len(all_texts)
    hidden_dim = int(model.config.hidden_size)
    cache_path = save_dir / "embeddings_cache.npz"
    partial_path = save_dir / "embed_resume.npz"
    resume_meta_path = save_dir / "resume_meta.json"

    if not resume_from_checkpoint:
        cache_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)
        resume_meta_path.unlink(missing_ok=True)

    # 1. Instant hit if full embeddings were already cached for this exact run_sig
    if resume_from_checkpoint and cache_path.exists():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached["run_signature"][0]) == run_sig and cached["embeddings"].shape == (n_total, hidden_dim):
                print(f"  [{display_name}] Loaded cached {n_total} encoder embeddings instantly!", flush=True)
                if step_cb:
                    step_cb(0.70, f"{display_name}: Loaded cached embeddings ({n_total} verses)!")
                return cached["embeddings"].astype(np.float32)
        except Exception:
            pass

    # Sort verses by character length so every batch has near-identical token length (minimal padding!)
    order = sorted(range(n_total), key=lambda i: len(all_texts[i]))
    sorted_texts = [all_texts[i] for i in order]

    batch_size = 64 if device.type == "cuda" else 32
    embeddings_sorted = np.zeros((n_total, hidden_dim), dtype=np.float32)
    start_pos = 0

    # 2. Resume mid-encoding if interrupted previously
    if resume_from_checkpoint and partial_path.exists():
        try:
            part = np.load(partial_path, allow_pickle=False)
            if str(part["run_signature"][0]) == run_sig and part["embeddings_sorted"].shape == (n_total, hidden_dim):
                embeddings_sorted = part["embeddings_sorted"].astype(np.float32)
                start_pos = int(part["next_pos"][0])
                print(
                    f"  [{display_name}] Resuming verse encoding from {start_pos}/{n_total}...",
                    flush=True,
                )
                if step_cb:
                    step_cb(
                        0.05 + 0.65 * (start_pos / max(n_total, 1)),
                        f"{display_name}: Resuming encoding from {start_pos}/{n_total} verses...",
                    )
        except Exception:
            start_pos = 0

    model.eval()
    t0 = time.perf_counter()
    last_log_t = 0.0
    batches_since_ckpt = 0
    done_initial = start_pos

    print(
        f"  [{display_name}] Encoding {n_total - start_pos} verses (dynamic length-sorted batches of {batch_size})...",
        flush=True,
    )

    with torch.inference_mode():
        for pos in range(start_pos, n_total, batch_size):
            end_pos = min(pos + batch_size, n_total)
            batch_texts = sorted_texts[pos:end_pos]

            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            token_type_ids = enc.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            with _autocast_ctx(device.type, use_fp16):
                pooled, _ = model.encode_pooled(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    output_attentions=False,
                )
            embeddings_sorted[pos:end_pos] = pooled.float().cpu().numpy()
            batches_since_ckpt += 1

            now = time.perf_counter()
            if (now - last_log_t) >= 2.0 or pos == start_pos or end_pos == n_total:
                last_log_t = now
                done_session = end_pos - done_initial
                rate = done_session / max(now - t0, 1e-6)
                rem_sec = int((n_total - end_pos) / max(rate, 1e-6))
                pct = 100.0 * end_pos / max(n_total, 1)
                msg = (
                    f"{display_name}: Encoding verses {end_pos}/{n_total} ({pct:.0f}%) "
                    f"| {rate:.1f} verses/s | ETA ~{rem_sec}s"
                )
                print(f"  [{display_name}] {msg}", flush=True)
                if step_cb:
                    step_cb(0.05 + 0.65 * (end_pos / max(n_total, 1)), msg)

            # Save atomic partial resume cache every 35 batches (~1,120 verses)
            if batches_since_ckpt >= 35 and end_pos < n_total:
                batches_since_ckpt = 0
                _atomic_npz_save(
                    partial_path,
                    run_signature=np.array([run_sig]),
                    next_pos=np.array([end_pos], dtype=np.int64),
                    embeddings_sorted=embeddings_sorted,
                )
                _atomic_write_text(
                    resume_meta_path,
                    json.dumps(
                        {
                            "phase": "encoding",
                            "run_signature": run_sig,
                            "label_cols": LABEL_COLS,
                            "dataset_name": dataset_name,
                            "encoded_count": int(end_pos),
                            "total_count": int(n_total),
                            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        },
                        indent=2,
                    ),
                )

    # Unsort back to exact original index order
    embeddings = np.zeros_like(embeddings_sorted)
    for sorted_i, orig_i in enumerate(order):
        embeddings[orig_i] = embeddings_sorted[sorted_i]

    # Persist full reusable embedding cache & clean partial resume markers
    _atomic_npz_save(
        cache_path,
        run_signature=np.array([run_sig]),
        embeddings=embeddings,
    )
    partial_path.unlink(missing_ok=True)
    resume_meta_path.unlink(missing_ok=True)
    return embeddings


def _train_encoder_frozen_head(
    model_key: str,
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
    X_test: list[str],
    y_test: np.ndarray,
    pos_weights,
    params: dict,
    out_dir: Path,
    device,
    use_fp16: bool,
    csv_path: Path,
    total_clean_rows: int,
    resume_from_checkpoint: bool = True,
    step_cb: Callable[[float, str], None] | None = None,
) -> dict:
    """
    Fast CPU-friendly trainer for BERT, RoBERTa, and DeBERTa-v3:
      1. Extracts each model's authentic pretrained pooled embeddings ([CLS] / <s> / Masked Mean)
         using length-sorted dynamic padding (with resumable embedding cache + live ETA).
      2. Trains the model's LayerNorm+GELU MLP classifier head with class-weighted BCEWithLogitsLoss.
      3. Tunes per-class validation thresholds and saves a lightweight, 100% inference-compatible bundle.
    """
    import torch
    import torch.nn as nn

    meta_spec = TRANSFORMER_CATALOG[model_key]
    checkpoint = params[meta_spec["checkpoint_env_key"]]
    max_length = int(params["transformer_max_length"])
    mlp_epochs = min(max(30, int(params.get("sbert_mlp_epochs", 40))), 60)
    save_dir = out_dir / model_key
    save_dir.mkdir(parents=True, exist_ok=True)

    run_sig = _compute_run_signature(
        model_key, checkpoint, csv_path, total_clean_rows, params, effective_mode="frozen_head"
    )

    clear_vram()
    print(f"\n[{meta_spec['display_name']}] Loading tokenizer & pretrained encoder ({checkpoint}) [mode=frozen_head]...", flush=True)
    if step_cb:
        step_cb(0.02, f"{meta_spec['display_name']}: Loading tokenizer & weights ({checkpoint})...")

    t_total_start = time.perf_counter()
    tokenizer = load_safe_tokenizer(checkpoint)
    model = build_transformer_classifier(
        checkpoint=checkpoint,
        num_labels=len(LABEL_COLS),
        pool_strategy=meta_spec["pool_strategy"],
        dropout_rate=meta_spec["dropout_rate"],
        gradient_checkpointing=False,
        eager_attention=False,
        head_type="mlp",
    ).to(device)

    for p in model.encoder.parameters():
        p.requires_grad = False

    print(f"  [{meta_spec['display_name']}] Pretrained encoder loaded cleanly on {device}.", flush=True)

    n_tr = len(X_train)
    n_va = len(X_val)
    all_texts = X_train + X_val + X_test

    all_emb = _extract_length_sorted_embeddings(
        model=model,
        tokenizer=tokenizer,
        all_texts=all_texts,
        max_length=max_length,
        device=device,
        use_fp16=use_fp16,
        display_name=meta_spec["display_name"],
        save_dir=save_dir,
        run_sig=run_sig,
        dataset_name=csv_path.name,
        resume_from_checkpoint=resume_from_checkpoint,
        step_cb=step_cb,
    )

    X_train_emb = all_emb[:n_tr]
    X_val_emb = all_emb[n_tr : n_tr + n_va]
    X_test_emb = all_emb[n_tr + n_va :]

    if step_cb:
        step_cb(0.74, f"{meta_spec['display_name']}: Training MLP classification head ({mlp_epochs} epochs)...")
    print(f"  [{meta_spec['display_name']}] Training MLP classification head ({mlp_epochs} epochs)...", flush=True)

    head = model.classifier
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=mlp_epochs)

    X_tr_t = torch.tensor(X_train_emb, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_va_t = torch.tensor(X_val_emb, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_test_emb, dtype=torch.float32, device=device)

    history: list[dict] = []
    best_f1 = -1.0
    best_head_state = None
    log_every = max(1, mlp_epochs // 6)
    head_batch = 64

    for ep in range(1, mlp_epochs + 1):
        head.train()
        perm = torch.randperm(X_tr_t.size(0), device=device)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, X_tr_t.size(0), head_batch):
            idx = perm[i : i + head_batch]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_p = torch.sigmoid(head(X_va_t)).cpu().numpy()
            val_bce = float(
                nn.functional.binary_cross_entropy(
                    torch.tensor(np.clip(val_p, 1e-6, 1.0 - 1e-6), dtype=torch.float32),
                    torch.tensor(y_val, dtype=torch.float32),
                ).item()
            )
        m_ep = compute_multilabel_metrics(y_val, val_p, float(params["default_threshold"]))

        if ep == 1 or ep == mlp_epochs or ep % log_every == 0:
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(n_batches, 1), 4),
                    "val_loss": round(val_bce, 4),
                    "val_macro_f1": m_ep["macro_f1"],
                    "val_subset_acc": m_ep["subset_accuracy"],
                }
            )
            print(
                f"  [{meta_spec['display_name']}] Head Ep {ep:02d}/{mlp_epochs} | "
                f"train_loss={ep_loss / max(n_batches, 1):.4f} | val_loss={val_bce:.4f} | val_macro_f1={m_ep['macro_f1']:.4f}",
                flush=True,
            )
            if step_cb:
                step_cb(
                    0.75 + 0.17 * (ep / max(mlp_epochs, 1)),
                    f"{meta_spec['display_name']}: Head Epoch {ep}/{mlp_epochs} (Val F1={m_ep['macro_f1']:.3f})",
                )

        if m_ep["macro_f1"] >= best_f1 or best_head_state is None:
            best_f1 = max(best_f1, m_ep["macro_f1"])
            best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_head_state)
    head.eval()
    train_time_sec = round(time.perf_counter() - t_total_start, 2)

    if step_cb:
        step_cb(0.94, f"{meta_spec['display_name']}: Tuning thresholds & evaluating Train / Val / Test...")

    with torch.inference_mode():
        train_probs = torch.sigmoid(head(X_tr_t)).cpu().numpy()
        val_probs = torch.sigmoid(head(X_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(head(X_te_t)).cpu().numpy()

    latency_ms = _measure_encoder_latency_ms(
        model, tokenizer, X_test, max_length=max_length, device=device, use_fp16=use_fp16
    )

    if bool(params["tune_thresholds"]):
        thresholds = tune_per_class_thresholds(y_val, val_probs)
    else:
        thresholds = np.full(len(LABEL_COLS), float(params["default_threshold"]), dtype=np.float32)

    train_metrics = compute_multilabel_metrics(y_train, train_probs, thresholds)
    val_metrics = compute_multilabel_metrics(y_val, val_probs, thresholds)
    test_metrics = compute_multilabel_metrics(y_test, test_probs, thresholds)

    # Save lightweight head-only checkpoint + tokenizer + bundle_meta.json
    _atomic_torch_save({"_head_only": True, "head_state_dict": best_head_state}, save_dir / "model_state.pt")
    tokenizer.save_pretrained(save_dir)

    bundle_meta = {
        "model_key": model_key,
        "display_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "pool_strategy": meta_spec["pool_strategy"],
        "head_type": "mlp",
        "train_mode": "frozen_head",
        "dropout_rate": meta_spec["dropout_rate"],
        "max_length": max_length,
        "label_cols": LABEL_COLS,
        "dataset_name": csv_path.name,
        "run_signature": run_sig,
        "epochs_trained": mlp_epochs,
        "thresholds": {c: round(float(t), 3) for c, t in zip(LABEL_COLS, thresholds)},
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
    }
    _atomic_write_text(save_dir / "bundle_meta.json", json.dumps(bundle_meta, indent=2))

    # Remove any old full-finetune resume checkpoints
    (save_dir / "resume_checkpoint.pt").unlink(missing_ok=True)
    (save_dir / "resume_meta.json").unlink(missing_ok=True)

    print(
        f"  [{meta_spec['display_name']}] DONE in {train_time_sec:.1f}s | "
        f"Test Label Acc={test_metrics['label_accuracy']:.4f} | "
        f"Test Macro-F1={test_metrics['macro_f1']:.4f} | Latency={latency_ms:.2f} ms/sent",
        flush=True,
    )

    del model, optimizer, scheduler, X_tr_t, y_tr_t, X_va_t, X_te_t
    clear_vram()

    return {
        "model_key": model_key,
        "model_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "train_mode": "frozen_head",
        "short_desc": meta_spec["short_desc"],
        "run_signature": run_sig,
        "epochs_trained": mlp_epochs,
        "thresholds": bundle_meta["thresholds"],
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
        "history": history,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }


def _freeze_except_last_n_layers(model, n_unfrozen: int = 2) -> None:
    """Freeze embeddings & lower transformer blocks; keep top `n_unfrozen` layers + head trainable."""
    for p in model.encoder.parameters():
        p.requires_grad = False

    layers = None
    enc = model.encoder
    if hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):
        layers = enc.encoder.layer
    elif hasattr(enc, "transformer") and hasattr(enc.transformer, "layer"):
        layers = enc.transformer.layer

    if layers is not None and len(layers) > 0:
        for block in layers[-n_unfrozen:]:
            for p in block.parameters():
                p.requires_grad = True
    if hasattr(enc, "pooler") and enc.pooler is not None:
        for p in enc.pooler.parameters():
            p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def _train_encoder_finetune(
    model_key: str,
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
    X_test: list[str],
    y_test: np.ndarray,
    pos_weights,
    params: dict,
    out_dir: Path,
    device,
    use_fp16: bool,
    csv_path: Path,
    total_clean_rows: int,
    effective_mode: str = "full",
    resume_from_checkpoint: bool = True,
    step_cb: Callable[[float, str], None] | None = None,
) -> dict:
    """
    End-to-end (`full`) or top-layer (`last_2_layers`) fine-tuning with:
      - Pre-tokenization + dynamic batch padding (4x–6x faster than `padding="max_length"`)
      - Zero GradScaler overhead on CPU
      - Live batch progress + ETA every ~3 seconds in terminal & Streamlit
      - Atomic mid-epoch & end-of-epoch resume checkpoints
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, Subset
    from transformers import get_linear_schedule_with_warmup

    meta_spec = TRANSFORMER_CATALOG[model_key]
    checkpoint = params[meta_spec["checkpoint_env_key"]]
    max_length = int(params["transformer_max_length"])
    batch_size = int(params["transformer_batch_size"])
    grad_accum = int(params["transformer_grad_accum"])
    epochs = int(params["transformer_epochs"])
    lr = float(params["transformer_lr"])
    seed = int(params["random_seed"])
    grad_ckpt = bool(params["transformer_grad_ckpt"]) and (device.type == "cuda") and (effective_mode == "full")

    if model_key == "deberta" and abs(lr - 2e-5) < 1e-9:
        lr = 3e-5

    save_dir = out_dir / model_key
    save_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = save_dir / "model_state.pt"
    resume_ckpt_path = save_dir / "resume_checkpoint.pt"
    resume_meta_path = save_dir / "resume_meta.json"
    run_sig = _compute_run_signature(
        model_key, checkpoint, csv_path, total_clean_rows, params, effective_mode=effective_mode
    )

    clear_vram()
    print(
        f"\n[{meta_spec['display_name']}] Loading tokenizer & pretrained weights ({checkpoint}) [mode={effective_mode}]...",
        flush=True,
    )
    if step_cb:
        step_cb(0.02, f"{meta_spec['display_name']}: Loading tokenizer & pretrained weights ({checkpoint})...")

    tokenizer = load_safe_tokenizer(checkpoint)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Pre-tokenize all splits ONCE (padding=False) -> zero tokenizer calls inside training loop!
    tr_enc = tokenizer(X_train, truncation=True, max_length=max_length, padding=False)
    va_enc = tokenizer(X_val, truncation=True, max_length=max_length, padding=False)
    te_enc = tokenizer(X_test, truncation=True, max_length=max_length, padding=False)

    class _PreTokenizedDataset(Dataset):
        def __init__(self, enc_dict, labels: np.ndarray):
            self.input_ids = enc_dict["input_ids"]
            self.attention_mask = enc_dict["attention_mask"]
            self.token_type_ids = enc_dict.get("token_type_ids")
            self.labels = labels.astype(np.float32)

        def __len__(self):
            return len(self.input_ids)

        def __getitem__(self, idx):
            item = {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "labels": self.labels[idx],
            }
            if self.token_type_ids is not None:
                item["token_type_ids"] = self.token_type_ids[idx]
            return item

    def _dynamic_collate(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        has_tti = "token_type_ids" in batch[0]
        tti = torch.zeros((bsz, max_len), dtype=torch.long) if has_tti else None
        lbls = torch.tensor(np.stack([x["labels"] for x in batch]), dtype=torch.float32)
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
            if has_tti and tti is not None:
                tti[i, :l] = torch.tensor(x["token_type_ids"], dtype=torch.long)
        out = {"input_ids": ids, "attention_mask": mask, "labels": lbls}
        if tti is not None:
            out["token_type_ids"] = tti
        return out

    pin = device.type == "cuda"
    train_ds = _PreTokenizedDataset(tr_enc, y_train)
    val_ds = _PreTokenizedDataset(va_enc, y_val)
    test_ds = _PreTokenizedDataset(te_enc, y_test)

    steps_per_epoch = max(1, (len(train_ds) + batch_size - 1) // batch_size)
    eval_bs = max(batch_size * 2, 32)
    train_eval_loader = DataLoader(train_ds, batch_size=eval_bs, shuffle=False, collate_fn=_dynamic_collate)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=_dynamic_collate)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, collate_fn=_dynamic_collate)

    model = build_transformer_classifier(
        checkpoint=checkpoint,
        num_labels=len(LABEL_COLS),
        pool_strategy=meta_spec["pool_strategy"],
        dropout_rate=meta_spec["dropout_rate"],
        gradient_checkpointing=grad_ckpt,
        eager_attention=False,
        head_type="linear",
    ).to(device)

    if effective_mode == "last_2_layers":
        _freeze_except_last_n_layers(model, n_unfrozen=2)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"  [{meta_spec['display_name']}] Weights loaded cleanly ({sum(p.numel() for p in trainable_params):,} trainable params).",
        flush=True,
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (steps_per_epoch // max(grad_accum, 1)) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_opt_steps * 0.1), num_training_steps=total_opt_steps
    )
    scaler = _make_grad_scaler(use_fp16)

    @torch.inference_mode()
    def _predict(loader):
        model.eval()
        probs_list = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            with _autocast_ctx(device.type, use_fp16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )["logits"]
                probs = torch.sigmoid(logits)
            probs_list.append(probs.float().cpu().numpy())
        return np.vstack(probs_list)

    # Resume Logic: restore exact epoch & mid-epoch batch if interrupted
    history: list[dict] = []
    best_val_f1 = -1.0
    start_epoch = 1
    resume_step = 0
    resume_running_loss = 0.0
    elapsed_prev_sec = 0.0

    if not resume_from_checkpoint:
        resume_ckpt_path.unlink(missing_ok=True)
        resume_meta_path.unlink(missing_ok=True)
    elif resume_ckpt_path.exists():
        try:
            ckpt = safe_torch_load(resume_ckpt_path, map_location=device, weights_only=False)
            if ckpt.get("run_signature") == run_sig and ckpt.get("label_cols") == LABEL_COLS:
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                if ckpt.get("total_epochs") == epochs and "scheduler_state_dict" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                if scaler is not None and ckpt.get("scaler_state_dict"):
                    try:
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    except Exception:
                        pass
                history = list(ckpt.get("history", []))
                best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
                elapsed_prev_sec = float(ckpt.get("elapsed_train_time_sec", 0.0))

                saved_step = int(ckpt.get("in_epoch_step", 0))
                saved_cur_ep = int(ckpt.get("current_epoch", 1))
                saved_comp_ep = int(ckpt.get("completed_epochs", 0))

                if saved_step > 0 and saved_cur_ep <= epochs:
                    start_epoch = saved_cur_ep
                    resume_step = saved_step
                    resume_running_loss = float(ckpt.get("running_loss", 0.0))
                    msg = f"{meta_spec['display_name']}: Resuming Epoch {start_epoch}/{epochs} from batch {resume_step}/{steps_per_epoch}..."
                else:
                    start_epoch = saved_comp_ep + 1
                    resume_step = 0
                    msg = f"{meta_spec['display_name']}: Resuming from Epoch {start_epoch}/{epochs} ({saved_comp_ep} epochs cached)..."

                print(f"  [RESUME] {msg}", flush=True)
                if step_cb:
                    step_cb(0.05, msg)
        except Exception as exc:
            print(f"  [WARN] Could not load resume checkpoint ({exc}); starting fresh.", flush=True)

    def _save_resume_snapshot(cur_ep: int, comp_ep: int, in_step: int, run_loss: float, t_session_start: float):
        total_elapsed = elapsed_prev_sec + (time.perf_counter() - t_session_start)
        snapshot = {
            "run_signature": run_sig,
            "label_cols": LABEL_COLS,
            "dataset_name": csv_path.name,
            "total_epochs": epochs,
            "current_epoch": cur_ep,
            "completed_epochs": comp_ep,
            "in_epoch_step": in_step,
            "steps_per_epoch": steps_per_epoch,
            "running_loss": run_loss,
            "best_val_f1": best_val_f1,
            "history": history,
            "elapsed_train_time_sec": total_elapsed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        }
        _atomic_torch_save(snapshot, resume_ckpt_path)
        _atomic_write_text(
            resume_meta_path,
            json.dumps(
                {
                    "phase": "finetune",
                    "run_signature": run_sig,
                    "label_cols": LABEL_COLS,
                    "dataset_name": csv_path.name,
                    "total_epochs": epochs,
                    "current_epoch": cur_ep,
                    "completed_epochs": comp_ep,
                    "in_epoch_step": in_step,
                    "steps_per_epoch": steps_per_epoch,
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            ),
        )

    mid_ckpt_every = 50 if steps_per_epoch >= 80 else 0
    t_train_start = time.perf_counter()
    total_all_steps = max(1, epochs * steps_per_epoch)

    for epoch in range(start_epoch, epochs + 1):
        g = torch.Generator()
        g.manual_seed(seed + epoch * 1009)
        perm_indices = torch.randperm(len(train_ds), generator=g).tolist()

        skip_batches = resume_step if epoch == start_epoch else 0
        skip_samples = skip_batches * batch_size
        remaining_indices = perm_indices[skip_samples:]

        epoch_loader = DataLoader(
            Subset(train_ds, remaining_indices),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin,
            collate_fn=_dynamic_collate,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = resume_running_loss if (epoch == start_epoch and skip_batches > 0) else 0.0
        ep_t0 = time.perf_counter()
        last_log_t = 0.0

        for local_idx, batch in enumerate(epoch_loader, start=1):
            step = skip_batches + local_idx
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            with _autocast_ctx(device.type, use_fp16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )["logits"]
                loss = criterion(logits, labels) / max(grad_accum, 1)

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item()) * max(grad_accum, 1)

            if step % max(grad_accum, 1) == 0 or step == steps_per_epoch:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            now = time.perf_counter()
            if (now - last_log_t) >= 3.0 or local_idx == 1 or step == steps_per_epoch:
                last_log_t = now
                rate = local_idx / max(now - ep_t0, 1e-6)
                rem_ep = int((steps_per_epoch - step) / max(rate, 1e-6))
                avg_l = running_loss / max(step, 1)
                overall_done = (epoch - 1) * steps_per_epoch + step
                msg = (
                    f"{meta_spec['display_name']}: Epoch {epoch}/{epochs} | "
                    f"batch {step}/{steps_per_epoch} | loss={avg_l:.4f} | {rate:.1f} it/s | ep ETA ~{rem_ep}s"
                )
                print(f"  [{meta_spec['display_name']}] {msg}", flush=True)
                if step_cb:
                    step_cb(0.05 + 0.85 * (overall_done / total_all_steps), msg)

            if mid_ckpt_every > 0 and step < steps_per_epoch and (step % mid_ckpt_every == 0):
                _save_resume_snapshot(epoch, epoch - 1, step, running_loss, t_train_start)

        resume_step = 0
        resume_running_loss = 0.0

        train_loss = running_loss / max(steps_per_epoch, 1)
        val_probs = _predict(val_loader)
        val_bce = float(
            nn.functional.binary_cross_entropy(
                torch.tensor(np.clip(val_probs, 1e-6, 1.0 - 1e-6), dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32),
            ).item()
        )
        val_m05 = compute_multilabel_metrics(y_val, val_probs, float(params["default_threshold"]))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_bce, 4),
                "val_macro_f1": val_m05["macro_f1"],
                "val_subset_acc": val_m05["subset_accuracy"],
            }
        )
        print(
            f"  [{meta_spec['display_name']}] Ep {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_bce:.4f} | val_macro_f1={val_m05['macro_f1']:.4f}",
            flush=True,
        )

        if val_m05["macro_f1"] >= best_val_f1 or not best_weights_path.exists():
            best_val_f1 = max(best_val_f1, val_m05["macro_f1"])
            _atomic_torch_save(model.state_dict(), best_weights_path)

        _save_resume_snapshot(epoch + 1, epoch, 0, 0.0, t_train_start)

    train_time_sec = round(elapsed_prev_sec + (time.perf_counter() - t_train_start), 2)

    if best_weights_path.exists():
        load_transformer_weights(model, best_weights_path, map_location=device)
    else:
        _atomic_torch_save(model.state_dict(), best_weights_path)
    tokenizer.save_pretrained(save_dir)

    if step_cb:
        step_cb(0.93, f"{meta_spec['display_name']}: Evaluating Train / Val / Test splits...")

    train_probs = _predict(train_eval_loader)
    val_probs = _predict(val_loader)
    test_probs = _predict(test_loader)
    latency_ms = _measure_encoder_latency_ms(
        model, tokenizer, X_test, max_length=max_length, device=device, use_fp16=use_fp16
    )

    if bool(params["tune_thresholds"]):
        thresholds = tune_per_class_thresholds(y_val, val_probs)
    else:
        thresholds = np.full(len(LABEL_COLS), float(params["default_threshold"]), dtype=np.float32)

    train_metrics = compute_multilabel_metrics(y_train, train_probs, thresholds)
    val_metrics = compute_multilabel_metrics(y_val, val_probs, thresholds)
    test_metrics = compute_multilabel_metrics(y_test, test_probs, thresholds)

    bundle_meta = {
        "model_key": model_key,
        "display_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "pool_strategy": meta_spec["pool_strategy"],
        "head_type": "linear",
        "train_mode": effective_mode,
        "dropout_rate": meta_spec["dropout_rate"],
        "max_length": max_length,
        "label_cols": LABEL_COLS,
        "dataset_name": csv_path.name,
        "run_signature": run_sig,
        "epochs_trained": epochs,
        "thresholds": {c: round(float(t), 3) for c, t in zip(LABEL_COLS, thresholds)},
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
    }
    _atomic_write_text(save_dir / "bundle_meta.json", json.dumps(bundle_meta, indent=2))

    resume_ckpt_path.unlink(missing_ok=True)
    resume_meta_path.unlink(missing_ok=True)

    print(
        f"  [{meta_spec['display_name']}] DONE in {train_time_sec:.1f}s | "
        f"Test Label Acc={test_metrics['label_accuracy']:.4f} | "
        f"Test Macro-F1={test_metrics['macro_f1']:.4f} | Latency={latency_ms:.2f} ms/sent",
        flush=True,
    )

    del model, optimizer, scheduler, scaler, train_eval_loader, val_loader, test_loader
    clear_vram()

    return {
        "model_key": model_key,
        "model_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "train_mode": effective_mode,
        "short_desc": meta_spec["short_desc"],
        "run_signature": run_sig,
        "epochs_trained": epochs,
        "thresholds": bundle_meta["thresholds"],
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
        "history": history,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }


def _train_sbert_model(
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
    X_test: list[str],
    y_test: np.ndarray,
    pos_weights,
    params: dict,
    out_dir: Path,
    device,
    csv_path: Path,
    total_clean_rows: int,
    step_cb: Callable[[float, str], None] | None = None,
) -> dict:
    import torch
    import torch.nn as nn

    meta_spec = TRANSFORMER_CATALOG["sbert"]
    checkpoint = params["sbert_checkpoint"]
    mlp_epochs = int(params["sbert_mlp_epochs"])
    run_sig = _compute_run_signature(
        "sbert", checkpoint, csv_path, total_clean_rows, params, effective_mode="frozen_head"
    )

    clear_vram()
    print(f"\n[SBERT] Loading encoder ({checkpoint}) & encoding verses...", flush=True)
    if step_cb:
        step_cb(0.10, f"SBERT: Encoding verses with {checkpoint}...")

    t_start = time.perf_counter()
    encoder = load_safe_sbert(checkpoint, device=device)

    X_train_emb = encoder.encode(X_train, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    if step_cb:
        step_cb(0.45, "SBERT: Encoded train split; encoding validation & test splits...")
    X_val_emb = encoder.encode(X_val, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    X_test_emb = encoder.encode(X_test, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    embed_dim = int(X_train_emb.shape[1])
    mlp = build_sbert_mlp_head(in_dim=embed_dim, hidden_dim=256, num_labels=len(LABEL_COLS), dropout_rate=0.25).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-2)

    X_tr_t = torch.tensor(X_train_emb, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_va_t = torch.tensor(X_val_emb, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_test_emb, dtype=torch.float32, device=device)

    history = []
    best_f1 = -1.0
    best_state = None
    log_every = max(1, mlp_epochs // 6)

    if step_cb:
        step_cb(0.65, f"SBERT: Training MLP classification head ({mlp_epochs} epochs)...")

    for ep in range(1, mlp_epochs + 1):
        mlp.train()
        perm = torch.randperm(X_tr_t.size(0), device=device)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, X_tr_t.size(0), 32):
            idx = perm[i : i + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(mlp(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1

        mlp.eval()
        with torch.inference_mode():
            val_p = torch.sigmoid(mlp(X_va_t)).cpu().numpy()
            val_bce = float(
                nn.functional.binary_cross_entropy(
                    torch.tensor(np.clip(val_p, 1e-6, 1.0 - 1e-6), dtype=torch.float32),
                    torch.tensor(y_val, dtype=torch.float32),
                ).item()
            )
        m_ep = compute_multilabel_metrics(y_val, val_p, float(params["default_threshold"]))

        if ep == 1 or ep == mlp_epochs or ep % log_every == 0:
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(n_batches, 1), 4),
                    "val_loss": round(val_bce, 4),
                    "val_macro_f1": m_ep["macro_f1"],
                    "val_subset_acc": m_ep["subset_accuracy"],
                }
            )
        if m_ep["macro_f1"] >= best_f1 or best_state is None:
            best_f1 = max(best_f1, m_ep["macro_f1"])
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    train_time_sec = round(time.perf_counter() - t_start, 2)
    mlp.load_state_dict(best_state)
    mlp.eval()

    with torch.inference_mode():
        train_probs = torch.sigmoid(mlp(X_tr_t)).cpu().numpy()
        val_probs = torch.sigmoid(mlp(X_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(mlp(X_te_t)).cpu().numpy()

    # Timed end-to-end SBERT + MLP inference latency on a fast 64-verse sample
    lat_sample = X_test[:64]
    _ = encoder.encode(lat_sample[:8], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter()
    emb_timed = encoder.encode(lat_sample, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    with torch.inference_mode():
        _ = torch.sigmoid(mlp(torch.tensor(emb_timed, dtype=torch.float32, device=device)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = round(((time.perf_counter() - t_inf) * 1000.0) / max(len(lat_sample), 1), 3)

    if bool(params["tune_thresholds"]):
        thresholds = tune_per_class_thresholds(y_val, val_probs)
    else:
        thresholds = np.full(len(LABEL_COLS), float(params["default_threshold"]), dtype=np.float32)

    # Build & persist 10 Canonical SBERT Cosine Anchor Centroids for Polarity-Aware Mindfulness Index
    anchor_vectors = []
    for idx, dim in enumerate(LABEL_COLS):
        desc_vec = encoder.encode([CANONICAL_ANCHOR_TEXTS[dim]], normalize_embeddings=True, show_progress_bar=False)[0]
        pos_vecs = X_train_emb[y_train[:, idx] == 1]
        if len(pos_vecs) > 0:
            pos_centroid = pos_vecs.mean(axis=0)
            pos_centroid = pos_centroid / max(float(np.linalg.norm(pos_centroid)), 1e-9)
            blended = 0.5 * desc_vec + 0.5 * pos_centroid
        else:
            blended = desc_vec
        blended = blended / max(float(np.linalg.norm(blended)), 1e-9)
        anchor_vectors.append(blended)

    anchor_matrix = np.vstack(anchor_vectors).astype(np.float32)
    _atomic_npz_save(
        out_dir / "sbert_anchors.npz",
        anchors=anchor_matrix,
        label_cols=np.array(LABEL_COLS),
        checkpoint=np.array([checkpoint]),
    )

    save_dir = out_dir / "sbert"
    save_dir.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(best_state, save_dir / "mlp_head.pt")

    bundle_meta = {
        "model_key": "sbert",
        "display_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "pool_strategy": "sbert_mlp",
        "head_type": "mlp",
        "train_mode": "frozen_head",
        "embed_dim": embed_dim,
        "hidden_dim": 256,
        "dropout_rate": 0.25,
        "label_cols": LABEL_COLS,
        "dataset_name": csv_path.name,
        "run_signature": run_sig,
        "epochs_trained": mlp_epochs,
        "thresholds": {c: round(float(t), 3) for c, t in zip(LABEL_COLS, thresholds)},
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
    }
    _atomic_write_text(save_dir / "bundle_meta.json", json.dumps(bundle_meta, indent=2))

    train_metrics = compute_multilabel_metrics(y_train, train_probs, thresholds)
    val_metrics = compute_multilabel_metrics(y_val, val_probs, thresholds)
    test_metrics = compute_multilabel_metrics(y_test, test_probs, thresholds)

    print(
        f"  [SBERT] DONE in {train_time_sec:.1f}s | "
        f"Test Label Acc={test_metrics['label_accuracy']:.4f} | "
        f"Test Macro-F1={test_metrics['macro_f1']:.4f} | Latency={latency_ms:.2f} ms/sent",
        flush=True,
    )

    del encoder, mlp, optimizer
    clear_vram()

    return {
        "model_key": "sbert",
        "model_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "train_mode": "frozen_head",
        "short_desc": meta_spec["short_desc"],
        "run_signature": run_sig,
        "epochs_trained": mlp_epochs,
        "thresholds": bundle_meta["thresholds"],
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": latency_ms,
        "history": history,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }


def train_all_transformers(
    selected_keys: list[str] | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    resume_from_checkpoint: bool = True,
) -> dict:
    """
    Train and evaluate selected BERT-family models (BERT, RoBERTa, DeBERTa-v3, SBERT)
    using live parameters from `.env` on the 10-label Bhagavad Gita dataset.
    """
    ok, missing, dev_info = check_transformer_dependencies()
    if not ok:
        raise RuntimeError(
            f"Missing deep learning packages: {', '.join(missing)}. "
            "Install them via: pip install -r python_app/requirements.txt"
        )

    import torch

    ensure_writable_hf_cache()
    params = get_transformer_params()
    keys_to_train = selected_keys or ["bert", "roberta", "deberta", "sbert"]
    seed = int(params["random_seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_torch_device(params.get("transformer_device", "auto"))
    use_fp16 = bool(params["transformer_fp16"]) and device.type == "cuda"
    effective_mode = resolve_train_mode(params.get("transformer_train_mode", "auto"), device.type)

    out_dir = get_transformer_models_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "transformer_models_metrics.json"

    df, text_col, csv_path = load_training_dataframe()
    print(
        f"Loading dataset: {csv_path} (column='{text_col}', {len(df)} unique verses) | "
        f"Device: {device} (fp16={use_fp16}) | Train Mode: {effective_mode}",
        flush=True,
    )

    # Pandas 3.0 safe NumPy extraction
    X = df[text_col].to_numpy(dtype=object)
    y = df[LABEL_COLS].to_numpy(dtype=int)

    # Stratified Train / Val / Test split (Test split strictly held out)
    test_size = float(params["train_test_size"])
    X_dev, X_test, y_dev, y_test = _stratified_multilabel_split(X, y, test_size=test_size, random_state=seed)
    X_train, X_val, y_train, y_val = _stratified_multilabel_split(X_dev, y_dev, test_size=0.15, random_state=seed)

    X_train_list = X_train.tolist()
    X_val_list = X_val.tolist()
    X_test_list = X_test.tolist()

    # Positive class weights w_c = (N - N_c) / N_c (clamped to [1.0, 12.0] for rare labels)
    n_tr = len(y_train)
    pos_counts = y_train.sum(axis=0).clip(min=1)
    weights_arr = np.clip((n_tr - pos_counts) / pos_counts, 1.0, 12.0)
    pos_weights = torch.tensor(weights_arr, dtype=torch.float32)

    # Preserve previously trained models ONLY if they match the current 10-label schema
    existing_models = {}
    if metrics_path.exists():
        try:
            prev_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            if prev_payload.get("label_cols") == LABEL_COLS:
                existing_models = prev_payload.get("models", {})
        except Exception:
            existing_models = {}

    results_models = dict(existing_models)
    device_label = dev_info.get("gpu_name") if device.type == "cuda" and dev_info.get("gpu_name") else "CPU"
    failed_models: dict[str, str] = {}

    def _persist_metrics_now() -> dict:
        ordered = {k: results_models[k] for k in ["bert", "roberta", "deberta", "sbert"] if k in results_models}
        payload = {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "device": device_label,
            "train_mode": effective_mode,
            "fp16_used": use_fp16,
            "dataset_path": str(csv_path),
            "dataset_text_col": text_col,
            "total_clean_rows": int(len(df)),
            "train_size": int(len(X_train_list)),
            "val_size": int(len(X_val_list)),
            "test_size": int(len(X_test_list)),
            "label_cols": LABEL_COLS,
            "env_params": params,
            "models": ordered,
            "errors": failed_models,
        }
        _atomic_write_text(metrics_path, json.dumps(payload, indent=2))
        return payload

    total = len(keys_to_train)

    for idx, key in enumerate(keys_to_train):
        base_frac = idx / max(total, 1)

        def _cb(local_frac: float, msg: str, _base=base_frac, _idx=idx):
            if progress_callback:
                clamped = max(0.0, min(1.0, float(local_frac)))
                overall = min(0.99, _base + clamped / max(total, 1))
                progress_callback(overall, f"[{_idx + 1}/{total}] {msg}")

        meta_spec = TRANSFORMER_CATALOG[key]
        ckpt_name = params[meta_spec["checkpoint_env_key"]]
        model_mode = "frozen_head" if key == "sbert" else effective_mode
        expected_sig = _compute_run_signature(
            key, ckpt_name, csv_path, len(df), params, effective_mode=model_mode
        )
        target_eps = (
            int(params["sbert_mlp_epochs"])
            if key == "sbert"
            else (
                min(max(30, int(params.get("sbert_mlp_epochs", 40))), 60)
                if model_mode == "frozen_head"
                else int(params["transformer_epochs"])
            )
        )

        # Skip model cleanly if already trained on the exact same dataset/signature & resume is enabled
        weight_file = out_dir / key / ("mlp_head.pt" if key == "sbert" else "model_state.pt")
        has_partial = (out_dir / key / "resume_checkpoint.pt").exists() or (out_dir / key / "embed_resume.npz").exists()
        if (
            resume_from_checkpoint
            and key in results_models
            and weight_file.exists()
            and not has_partial
            and results_models[key].get("run_signature") == expected_sig
            and int(results_models[key].get("epochs_trained", 0)) >= target_eps
        ):
            msg = f"{meta_spec['display_name']} already trained on {csv_path.name} — using cached model."
            print(f"  [CACHED] {msg}", flush=True)
            _cb(0.95, msg)
            continue

        _cb(0.01, f"Starting {meta_spec['display_name']} ({model_mode})...")

        try:
            if key == "sbert":
                res = _train_sbert_model(
                    X_train_list, y_train, X_val_list, y_val, X_test_list, y_test,
                    pos_weights, params, out_dir, device, csv_path, len(df),
                    step_cb=_cb,
                )
            elif effective_mode == "frozen_head":
                res = _train_encoder_frozen_head(
                    key, X_train_list, y_train, X_val_list, y_val, X_test_list, y_test,
                    pos_weights, params, out_dir, device, use_fp16, csv_path, len(df),
                    resume_from_checkpoint=resume_from_checkpoint,
                    step_cb=_cb,
                )
            else:
                res = _train_encoder_finetune(
                    key, X_train_list, y_train, X_val_list, y_val, X_test_list, y_test,
                    pos_weights, params, out_dir, device, use_fp16, csv_path, len(df),
                    effective_mode=effective_mode,
                    resume_from_checkpoint=resume_from_checkpoint,
                    step_cb=_cb,
                )

            results_models[key] = res
            _persist_metrics_now()
            _cb(1.0, f"{meta_spec['display_name']} trained & saved!")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failed_models[key] = err_msg
            print(f"  [ERROR] {meta_spec['display_name']} failed: {err_msg}", flush=True)
            clear_vram()
            if total == 1:
                raise

    if failed_models and len(failed_models) == total:
        combined = "; ".join(f"{TRANSFORMER_CATALOG[k]['display_name']}: {v}" for k, v in failed_models.items())
        raise RuntimeError(f"All selected models failed — {combined}")

    summary_payload = _persist_metrics_now()
    if progress_callback:
        progress_callback(1.0, "Selected BERT-family models trained & saved!")

    print(f"\nSaved {len(summary_payload['models'])} BERT-family models & metrics to: {out_dir}", flush=True)
    return summary_payload


def main():
    train_all_transformers()


if __name__ == "__main__":
    main()
