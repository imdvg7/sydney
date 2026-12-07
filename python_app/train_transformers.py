"""
4 BERT-Family Multi-Label Trainer (BERT, RoBERTa, DeBERTa-v3, SBERT)
--------------------------------------------------------------------
Reads all training hyperparameters directly from the shared root `.env` file
via `config.py`, trains on the foundational 10-label Bhagavad Gita dataset,
supports GPU (e.g. RTX 2050 4 GB VRAM with fp16 + activation checkpointing)
or CPU, and includes **atomic mid-epoch / epoch-level resume checkpointing**
plus immediate per-model persistence:
  1. BERT    (`bert-base-uncased`)                      : [CLS] -> Linear(768, 10)
  2. RoBERTa (`roberta-base`)                           : <s> -> Dropout(0.2) -> Linear(768, 10)
  3. DeBERTa (`microsoft/deberta-v3-small` / `base`)    : Masked Mean Pooling -> Linear(H, 10)
  4. SBERT   (`sentence-transformers/all-MiniLM-L6-v2`) : 384-d Embeddings -> MLP Head + Cosine Anchor Bank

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
        "dropout_rate": 0.1,
        "checkpoint_env_key": "bert_checkpoint",
        "short_desc": "Baseline bidirectional encoder using the [CLS] token representation for 10-label classification.",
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
        "dropout_rate": 0.1,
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


def _compute_run_signature(
    model_key: str,
    checkpoint: str,
    csv_path: Path,
    total_rows: int,
    params: dict,
) -> str:
    """Deterministic signature ensuring resume checkpoints only apply to the exact same dataset & setup."""
    payload = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "dataset_name": csv_path.name,
        "total_rows": int(total_rows),
        "label_cols": LABEL_COLS,
        "seed": int(params["random_seed"]),
        "test_size": float(params["train_test_size"]),
        "max_length": int(params["transformer_max_length"]),
        "batch_size": int(params["transformer_batch_size"]),
        "grad_accum": int(params["transformer_grad_accum"]),
        "lr": float(params["transformer_lr"]),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def get_training_checkpoint_status() -> dict[str, dict]:
    """
    Inspect `saved_transformer_models/` and return live status for each of the 4 BERT-family models:
      - state: 'completed' | 'in_progress' | 'not_started'
      - detail: human-readable progress string (e.g. 'Paused at Epoch 2/4 (step 200/503)')
    """
    out_dir = get_transformer_models_dir()
    status: dict[str, dict] = {}
    for key in ["bert", "roberta", "deberta", "sbert"]:
        save_dir = out_dir / key
        resume_meta_path = save_dir / "resume_meta.json"
        bundle_meta_path = save_dir / "bundle_meta.json"
        weight_path = save_dir / ("mlp_head.pt" if key == "sbert" else "model_state.pt")

        if resume_meta_path.exists() and (save_dir / "resume_checkpoint.pt").exists():
            try:
                rm = json.loads(resume_meta_path.read_text(encoding="utf-8"))
                if rm.get("label_cols") == LABEL_COLS:
                    ep = int(rm.get("current_epoch", 1))
                    tot_ep = int(rm.get("total_epochs", 1))
                    step = int(rm.get("in_epoch_step", 0))
                    tot_steps = int(rm.get("steps_per_epoch", 0))
                    ds_name = rm.get("dataset_name", "dataset")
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
                    status[key] = {
                        "state": "completed",
                        "detail": f"Trained & saved ({eps} epochs on {ds_name})",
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
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_fp16)
        except TypeError:
            return torch.cuda.amp.GradScaler(enabled=use_fp16)
    return torch.cuda.amp.GradScaler(enabled=use_fp16)


def safe_torch_load(path: Path, map_location, weights_only: bool = True):
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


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
    """Load tokenizer safely using a guaranteed-writable Hugging Face cache folder."""
    cache_dir = str(ensure_writable_hf_cache() / "hub")
    from transformers import AutoTokenizer

    is_local = Path(str(checkpoint_or_dir)).exists()
    kwargs = {} if is_local else {"cache_dir": cache_dir}
    try:
        return AutoTokenizer.from_pretrained(checkpoint_or_dir, **kwargs)
    except Exception:
        return AutoTokenizer.from_pretrained(checkpoint_or_dir, use_fast=False, **kwargs)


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
):
    """Instantiate a clean PyTorch multi-label wrapper around BERT / RoBERTa / DeBERTa."""
    cache_dir = str(ensure_writable_hf_cache() / "hub")
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class TransformerMultiLabelClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.checkpoint = checkpoint
            self.pool_strategy = pool_strategy
            self.config = AutoConfig.from_pretrained(checkpoint, cache_dir=cache_dir)

            # Prevent `[transformers] use_cache=True is incompatible with gradient checkpointing` warning
            if gradient_checkpointing and hasattr(self.config, "use_cache"):
                self.config.use_cache = False

            load_kwargs = {"config": self.config, "cache_dir": cache_dir}
            if eager_attention:
                load_kwargs["attn_implementation"] = "eager"

            try:
                self.encoder = AutoModel.from_pretrained(checkpoint, **load_kwargs)
            except TypeError:
                load_kwargs.pop("attn_implementation", None)
                self.encoder = AutoModel.from_pretrained(checkpoint, **load_kwargs)

            # Use newer `activation_checkpointing_enable` (Transformers v5/v6) with clean fallback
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
            self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            self.classifier = nn.Linear(self.config.hidden_size, num_labels)

        def forward(self, input_ids, attention_mask, token_type_ids=None, output_attentions=False):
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

            logits = self.classifier(self.dropout(pooled))
            return {"logits": logits, "attentions": outputs.attentions if output_attentions else None}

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


def _train_single_encoder(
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
    step_cb: Callable[[str], None] | None = None,
) -> dict:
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
    # Gradient/activation checkpointing saves VRAM on GPU; on CPU it adds overhead without benefit
    grad_ckpt = bool(params["transformer_grad_ckpt"]) and (device.type == "cuda")

    if model_key == "deberta" and abs(lr - 2e-5) < 1e-9:
        lr = 3e-5

    save_dir = out_dir / model_key
    save_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = save_dir / "model_state.pt"
    resume_ckpt_path = save_dir / "resume_checkpoint.pt"
    resume_meta_path = save_dir / "resume_meta.json"
    run_sig = _compute_run_signature(model_key, checkpoint, csv_path, total_clean_rows, params)

    clear_vram()
    if step_cb:
        step_cb(f"{meta_spec['display_name']}: Loading tokenizer & pretrained weights ({checkpoint})...")

    tokenizer = load_safe_tokenizer(checkpoint)

    class _TextDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray):
            self.texts = texts
            self.labels = labels.astype(np.float32)

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
            return item

    pin = device.type == "cuda"
    train_ds = _TextDataset(X_train, y_train)
    val_ds = _TextDataset(X_val, y_val)
    test_ds = _TextDataset(X_test, y_test)

    steps_per_epoch = max(1, (len(train_ds) + batch_size - 1) // batch_size)
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size * 2, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    model = build_transformer_classifier(
        checkpoint=checkpoint,
        num_labels=len(LABEL_COLS),
        pool_strategy=meta_spec["pool_strategy"],
        dropout_rate=meta_spec["dropout_rate"],
        gradient_checkpointing=grad_ckpt,
        eager_attention=False,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (steps_per_epoch // max(grad_accum, 1)) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )
    scaler = _make_grad_scaler(use_fp16)

    @torch.no_grad()
    def _predict(loader):
        model.eval()
        probs_list = []
        n_items = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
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
            n_items += input_ids.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_sent = ((time.perf_counter() - t_start) * 1000.0) / max(n_items, 1)
        return np.vstack(probs_list), ms_per_sent

    # ------------------------------------------------------------------
    # Resume Logic: restore exact epoch & mid-epoch step if interrupted!
    # ------------------------------------------------------------------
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
                if use_fp16 and ckpt.get("scaler_state_dict"):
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
                    msg = f"{meta_spec['display_name']}: Resuming from Epoch {start_epoch}/{epochs} ({saved_comp_ep} epochs already cached)..."

                print(f"  [RESUME] {msg}")
                if step_cb:
                    step_cb(msg)
        except Exception as exc:
            print(f"  [WARN] Could not load resume checkpoint ({exc}); starting fresh.")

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
            "scaler_state_dict": scaler.state_dict() if use_fp16 else None,
        }
        _atomic_torch_save(snapshot, resume_ckpt_path)
        _atomic_write_text(
            resume_meta_path,
            json.dumps(
                {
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

    # Periodic mid-epoch checkpoint interval (saves every ~75 batches on large CPU datasets)
    mid_ckpt_every = 75 if steps_per_epoch >= 100 else 0
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        # Deterministic per-epoch permutation so mid-epoch resume never repeats already-trained batches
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
        )

        if step_cb:
            if skip_batches > 0:
                step_cb(f"{meta_spec['display_name']}: Resuming Epoch {epoch}/{epochs} (batch {skip_batches}/{steps_per_epoch})...")
            else:
                step_cb(f"{meta_spec['display_name']}: Training Epoch {epoch}/{epochs}...")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = resume_running_loss if (epoch == start_epoch and skip_batches > 0) else 0.0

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

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * max(grad_accum, 1)

            if step % max(grad_accum, 1) == 0 or step == steps_per_epoch:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if mid_ckpt_every > 0 and step < steps_per_epoch and (step % mid_ckpt_every == 0):
                _save_resume_snapshot(epoch, epoch - 1, step, running_loss, t_train_start)
                if step_cb:
                    step_cb(
                        f"{meta_spec['display_name']}: Epoch {epoch}/{epochs} "
                        f"(batch {step}/{steps_per_epoch} — checkpoint saved)"
                    )

        # Reset mid-epoch resume markers once epoch completes
        resume_step = 0
        resume_running_loss = 0.0

        train_loss = running_loss / max(steps_per_epoch, 1)
        val_probs, _ = _predict(val_loader)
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
            f"train_loss={train_loss:.4f} | val_loss={val_bce:.4f} | val_macro_f1={val_m05['macro_f1']:.4f}"
        )

        if val_m05["macro_f1"] >= best_val_f1 or not best_weights_path.exists():
            best_val_f1 = max(best_val_f1, val_m05["macro_f1"])
            _atomic_torch_save(model.state_dict(), best_weights_path)

        # Persist end-of-epoch resume checkpoint atomically
        _save_resume_snapshot(epoch + 1, epoch, 0, 0.0, t_train_start)

    train_time_sec = round(elapsed_prev_sec + (time.perf_counter() - t_train_start), 2)

    # Restore best validation checkpoint for final evaluation
    if best_weights_path.exists():
        model.load_state_dict(safe_torch_load(best_weights_path, map_location=device))
    else:
        _atomic_torch_save(model.state_dict(), best_weights_path)
    tokenizer.save_pretrained(save_dir)

    if step_cb:
        step_cb(f"{meta_spec['display_name']}: Evaluating Train / Val / Test splits...")

    train_probs, _ = _predict(train_eval_loader)
    val_probs, _ = _predict(val_loader)
    _, _ = _predict(test_loader)  # Warmup
    test_probs, latency_ms = _predict(test_loader)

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
        "dropout_rate": meta_spec["dropout_rate"],
        "max_length": max_length,
        "label_cols": LABEL_COLS,
        "dataset_name": csv_path.name,
        "run_signature": run_sig,
        "epochs_trained": epochs,
        "thresholds": {c: round(float(t), 3) for c, t in zip(LABEL_COLS, thresholds)},
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": round(float(latency_ms), 3),
    }
    _atomic_write_text(save_dir / "bundle_meta.json", json.dumps(bundle_meta, indent=2))

    # Clean temporary resume checkpoint now that final model & metadata are safely saved
    resume_ckpt_path.unlink(missing_ok=True)
    resume_meta_path.unlink(missing_ok=True)

    del model, optimizer, scheduler, scaler, train_eval_loader, val_loader, test_loader
    clear_vram()

    return {
        "model_key": model_key,
        "model_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
        "short_desc": meta_spec["short_desc"],
        "run_signature": run_sig,
        "epochs_trained": epochs,
        "thresholds": bundle_meta["thresholds"],
        "train_time_sec": train_time_sec,
        "latency_ms_per_sentence": round(float(latency_ms), 3),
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
    step_cb: Callable[[str], None] | None = None,
) -> dict:
    import torch
    import torch.nn as nn
    from sentence_transformers import SentenceTransformer

    meta_spec = TRANSFORMER_CATALOG["sbert"]
    checkpoint = params["sbert_checkpoint"]
    mlp_epochs = int(params["sbert_mlp_epochs"])
    run_sig = _compute_run_signature("sbert", checkpoint, csv_path, total_clean_rows, params)

    clear_vram()
    if step_cb:
        step_cb(f"SBERT: Encoding verses with {checkpoint}...")

    t_start = time.perf_counter()
    sbert_cache = str(ensure_writable_hf_cache() / "sentence_transformers")
    encoder = SentenceTransformer(checkpoint, device=str(device), cache_folder=sbert_cache)

    X_train_emb = encoder.encode(X_train, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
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
        step_cb(f"SBERT: Training MLP classification head ({mlp_epochs} epochs)...")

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
        with torch.no_grad():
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
        if m_ep["macro_f1"] >= best_f1:
            best_f1 = m_ep["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    train_time_sec = round(time.perf_counter() - t_start, 2)
    mlp.load_state_dict(best_state)
    mlp.eval()

    with torch.no_grad():
        train_probs = torch.sigmoid(mlp(X_tr_t)).cpu().numpy()
        val_probs = torch.sigmoid(mlp(X_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(mlp(X_te_t)).cpu().numpy()

    # Timed end-to-end SBERT + MLP inference latency on Test split
    _ = encoder.encode(X_test, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter()
    emb_timed = encoder.encode(X_test, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    with torch.no_grad():
        _ = torch.sigmoid(mlp(torch.tensor(emb_timed, dtype=torch.float32, device=device)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = round(((time.perf_counter() - t_inf) * 1000.0) / max(len(X_test), 1), 3)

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
    np.savez(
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
        f"  [SBERT] Test Label Acc={test_metrics['label_accuracy']:.4f} | "
        f"Test Macro-F1={test_metrics['macro_f1']:.4f} | Latency={latency_ms:.2f} ms/sent"
    )

    del encoder, mlp, optimizer
    clear_vram()

    return {
        "model_key": "sbert",
        "model_name": meta_spec["display_name"],
        "family": meta_spec["family"],
        "checkpoint": checkpoint,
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

    Resilience features:
      - Saves each model + updates `transformer_models_metrics.json` immediately on completion.
      - Saves atomic mid-epoch & end-of-epoch checkpoints so interrupted runs resume cleanly.
      - Skips models already trained on the exact same dataset/signature when `resume_from_checkpoint=True`.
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

    out_dir = get_transformer_models_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "transformer_models_metrics.json"

    df, text_col, csv_path = load_training_dataframe()
    print(f"Loading dataset: {csv_path} (column='{text_col}', {len(df)} unique verses) | Device: {device} (fp16={use_fp16})")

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

    def _persist_metrics_now() -> dict:
        ordered = {k: results_models[k] for k in ["bert", "roberta", "deberta", "sbert"] if k in results_models}
        payload = {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "device": device_label,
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
        }
        _atomic_write_text(metrics_path, json.dumps(payload, indent=2))
        return payload

    total = len(keys_to_train)

    for idx, key in enumerate(keys_to_train):
        base_frac = idx / max(total, 1)

        def _cb(msg: str, frac_offset: float = 0.0):
            if progress_callback:
                progress_callback(min(0.99, base_frac + frac_offset / max(total, 1)), msg)

        meta_spec = TRANSFORMER_CATALOG[key]
        ckpt_name = params[meta_spec["checkpoint_env_key"]]
        expected_sig = _compute_run_signature(key, ckpt_name, csv_path, len(df), params)
        target_eps = int(params["sbert_mlp_epochs"]) if key == "sbert" else int(params["transformer_epochs"])

        # Skip model cleanly if already trained on the exact same dataset/signature & resume is enabled
        weight_file = out_dir / key / ("mlp_head.pt" if key == "sbert" else "model_state.pt")
        resume_file = out_dir / key / "resume_checkpoint.pt"
        if (
            resume_from_checkpoint
            and key in results_models
            and weight_file.exists()
            and not resume_file.exists()
            and results_models[key].get("run_signature") == expected_sig
            and int(results_models[key].get("epochs_trained", 0)) >= target_eps
        ):
            msg = f"[{idx + 1}/{total}] {meta_spec['display_name']} already trained on {csv_path.name} — using cached model."
            print(f"  [CACHED] {msg}")
            _cb(msg, 0.9)
            continue

        _cb(f"[{idx + 1}/{total}] Starting {meta_spec['display_name']}...", 0.05)

        if key == "sbert":
            res = _train_sbert_model(
                X_train_list, y_train, X_val_list, y_val, X_test_list, y_test,
                pos_weights, params, out_dir, device, csv_path, len(df),
                step_cb=lambda m: _cb(m, 0.5),
            )
        else:
            res = _train_single_encoder(
                key, X_train_list, y_train, X_val_list, y_val, X_test_list, y_test,
                pos_weights, params, out_dir, device, use_fp16, csv_path, len(df),
                resume_from_checkpoint=resume_from_checkpoint,
                step_cb=lambda m: _cb(m, 0.5),
            )

        results_models[key] = res
        # Save metrics immediately after EACH completed model so progress is never lost
        _persist_metrics_now()

    summary_payload = _persist_metrics_now()
    if progress_callback:
        progress_callback(1.0, "All selected BERT-family models trained & saved!")

    print(f"\nSaved {len(summary_payload['models'])} BERT-family models & metrics to: {out_dir}")
    return summary_payload


def main():
    train_all_transformers()


if __name__ == "__main__":
    main()
