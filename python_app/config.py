"""
Shared Configuration, New 10-Label Schema & Dataset Utilities for `python_app/`
-------------------------------------------------------------------------------
Reads constants from the single root `.env` file (falling back to `.env.example`
automatically right after `git clone`), guarantees a writable Hugging Face cache
directory, cleans UTF-8 mojibake in Bhagavad Gita verses, and defines the exact
10-label foundational schema from `python_app/files/train.csv`.
"""

import os
import re
import unicodedata
from pathlib import Path

# Prevent Hugging Face Rust tokenizers + PyTorch OpenMP thread-pool deadlocks on Linux
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

# Exact 10 binary multi-label targets from the foundational training dataset (`train.csv`)
LABEL_COLS = [
    "Wisdom",
    "Knowledge",
    "Righteous action without attachment",
    "Equanimity",
    "Self awareness",
    "Meditation",
    "Devotion",
    "Liberation",
    "Divine consciousness",
    "Negative",
]

NEGATIVE_COL = "Negative"
POSITIVE_MINDFULNESS_COLS = [c for c in LABEL_COLS if c != NEGATIVE_COL]

_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Mojibake & smart-punctuation normalization table (fixes 207+ verses in train.csv)
_TEXT_REPLACEMENTS = {
    "\u00e2\u20ac\u0153": '"',   # â€œ
    "\u00e2\u20ac\u009d": '"',   # â€
    "\u00e2\u20ac\u2122": "'",   # â€™
    "\u00e2\u20ac\u02dc": "'",   # â€˜
    "\u00e2\u20ac\u201d": " - ", # â€”
    "\u00e2\u20ac\u201c": "-",   # â€“
    "\u00e2\u20ac\u00a6": "...", # â€¦
    "\u00e2\u20ac": '"',         # trailing truncated â€
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u00a0": " ",
}


def clean_verse_text(text: str) -> str:
    """Clean UTF-8 mojibake, curly punctuation, and redundant whitespace while preserving case."""
    if not isinstance(text, str):
        return ""
    cleaned = text
    for bad, good in _TEXT_REPLACEMENTS.items():
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def detect_text_column(columns: list[str]) -> str:
    """Auto-detect the text column (`verse` preferred, with fallback to `Sentence` / `text`)."""
    preferred = ["verse", "verses", "clean_text", "sentence", "sentences", "text"]
    lower_map = {str(c).strip().lower(): c for c in columns}
    for key in preferred:
        if key in lower_map:
            return lower_map[key]
    raise KeyError(
        f"Could not find a text column (expected 'verse' or 'Sentence'). Available columns: {list(columns)}"
    )


def load_training_dataframe(csv_path: Path | None = None):
    """
    Load, validate, clean, and deduplicate the foundational multi-label CSV dataset.
    Handles blank/NaN/inf label cells (coerced safely to 0), float 0.0/1.0 values,
    UTF-8/Latin-1 encodings, UTF-8 mojibake, and case/whitespace header variations.
    Returns `(df, text_col_name, resolved_path)` where `df[text_col_name]` is cleaned
    and all 10 `LABEL_COLS` are guaranteed finite binary integers (0 or 1).
    """
    import pandas as pd

    path = csv_path or find_dataset_csv()
    df = None
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if df is None:
        raise last_err or ValueError(f"Unable to read CSV file: {path}")

    df.columns = [str(c).strip() for c in df.columns]

    # Case-insensitive column normalization so minor casing differences still map to LABEL_COLS
    lower_to_actual = {c.lower(): c for c in df.columns}
    rename_map = {}
    for target_col in LABEL_COLS:
        if target_col not in df.columns and target_col.lower() in lower_to_actual:
            rename_map[lower_to_actual[target_col.lower()]] = target_col
    if rename_map:
        df = df.rename(columns=rename_map)

    text_col = detect_text_column(df.columns.tolist())
    missing_labels = [c for c in LABEL_COLS if c not in df.columns]
    if missing_labels:
        raise ValueError(
            f"Dataset '{path.name}' is missing expected label columns: {missing_labels}. "
            f"Found columns: {df.columns.tolist()}"
        )

    df = df.dropna(how="all").copy()
    df[text_col] = df[text_col].fillna("").astype(str).map(clean_verse_text)
    df = df[df[text_col].str.len() > 0].copy()

    for col in LABEL_COLS:
        # Coerce blanks, NaNs, strings, or +/-inf safely to finite 0/1 ints (prevents IntCastingNaNError)
        num = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([float("inf"), float("-inf")], float("nan"))
            .fillna(0.0)
        )
        df[col] = (num > 0.0).astype(int)

    # Remove exact duplicate verses so Train/Val/Test splits remain strictly leak-free
    df["_dedup_key"] = df[text_col].str.lower()
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).reset_index(drop=True)
    return df, text_col, path


def _parse_env_file(path: Path) -> dict[str, str]:
    """Tiny zero-dependency .env parser supporting quotes and ${var} expansion."""
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        val = _VAR_REF_RE.sub(lambda m: values.get(m.group(1), os.environ.get(m.group(1), m.group(0))), val)
        values[key] = val
    return values


def get_writable_env_path() -> Path:
    """Return the root `.env` path (creates it from `.env.example` if missing)."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        example_path = REPO_ROOT / ".env.example"
        if example_path.exists():
            lines = [
                ln
                for ln in example_path.read_text(encoding="utf-8").splitlines()
                if not ln.startswith(
                    (
                        "GEMINI_API_KEY=",
                        "APP_URL=",
                        "# GEMINI_API_KEY",
                        "# AI Studio",
                        "# Users configure",
                        "# APP_URL",
                        "# Used for self-referential",
                    )
                )
            ]
            env_path.write_text("\n".join(lines).lstrip() + "\n", encoding="utf-8")
        else:
            env_path.write_text(
                'dataset_file_name="train.csv"\ndataset_file_path="python_app/files/train.csv"\n',
                encoding="utf-8",
            )
    return env_path


def load_project_env(override: bool = False) -> Path | None:
    """
    Load shared project constants into os.environ.
    Search priority:
      1. Current working directory `.env` (optional local override)
      2. Repo root `.env` (primary shared config)
      3. Repo root `.env.example` (automatic fallback right after `git clone`)
    """
    candidates = [
        Path.cwd() / ".env",
        APP_DIR / ".env",
        REPO_ROOT / ".env",
        REPO_ROOT / ".env.example",
    ]

    loaded_from: Path | None = None
    for env_path in candidates:
        if env_path.exists():
            parsed = _parse_env_file(env_path)
            for k, v in parsed.items():
                if override:
                    os.environ[k] = v
                else:
                    os.environ.setdefault(k, v)
            if loaded_from is None:
                loaded_from = env_path
            if env_path.name == ".env":
                break
    return loaded_from


def update_env_vars(updates: dict[str, str]) -> Path:
    """
    Write/update key="value" entries in the root `.env` file while preserving
    existing comments and untouched constants, then reload into `os.environ`.
    """
    env_path = get_writable_env_path()
    existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = {k: str(v) for k, v in updates.items()}
    new_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                val = remaining.pop(key).replace('"', '\\"')
                new_lines.append(f'{key}="{val}"')
                continue
        new_lines.append(line)

    for key, val in remaining.items():
        safe_val = val.replace('"', '\\"')
        new_lines.append(f'{key}="{safe_val}"')

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    for key, val in updates.items():
        os.environ[key] = str(val)
    return env_path


ACTIVE_ENV_FILE = load_project_env()


def get_env(name: str, default: str = "") -> str:
    """Case-tolerant env lookup (matches both `dataset_file_name` and `DATASET_FILE_NAME`)."""
    for candidate in (name, name.lower(), name.upper()):
        val = os.environ.get(candidate)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def get_env_bool(name: str, default: bool = True) -> bool:
    raw = get_env(name, "true" if default else "false").lower()
    return raw in {"1", "true", "yes", "on"}


def resolve_project_path(raw_path: str) -> Path:
    """Resolve relative paths against the repository root; keep absolute paths as-is."""
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _is_dir_writable(path: Path) -> bool:
    """Test whether a directory can be created and written to by the current user."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def ensure_writable_hf_cache() -> Path:
    """
    Guarantee that Hugging Face cache environment variables point to a writable directory.
    Prevents `[Errno 13] Permission denied` when system HF_HOME / HUGGINGFACE_HUB_CACHE
    points to an unwritable drive (e.g. `/mnt/S/HuggingFace`).
    """
    configured = get_env("hf_cache_dir", "")
    candidates: list[Path] = []
    if configured:
        candidates.append(resolve_project_path(configured))

    existing_hf_home = os.environ.get("HF_HOME", "").strip()
    if existing_hf_home:
        candidates.append(Path(existing_hf_home))

    candidates.append(APP_DIR / "hf_cache")
    candidates.append(Path.home() / ".cache" / "bhagavadgita_hf")

    chosen = next((p for p in candidates if _is_dir_writable(p)), APP_DIR / "hf_cache")
    hub_dir = chosen / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(chosen)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(chosen / "sentence_transformers")
    return chosen


HF_CACHE_DIR = ensure_writable_hf_cache()

# ------------------------------------------------------------------
# Shared Constants (loaded from .env / .env.example)
# ------------------------------------------------------------------
DATASET_FILE_NAME = get_env("dataset_file_name", "train.csv")
DATASET_FILE_DIR = resolve_project_path(get_env("dataset_file_dir", "python_app/files"))
DATASET_FILE_PATH = resolve_project_path(
    get_env("dataset_file_path", f"python_app/files/{DATASET_FILE_NAME}")
)
HOLDOUT_TEST_FILE_NAME = get_env("holdout_test_file_name", "test_dataset.csv")

NOTEBOOK_OUTPUT_ROOT = resolve_project_path(get_env("notebook_output_root", "notebooks/artifacts"))
SIMPLE_MODEL_DIR = resolve_project_path(get_env("simple_model_dir", "python_app/saved_simple_model"))
TRANSFORMER_MODELS_DIR = resolve_project_path(
    get_env("transformer_models_dir", "python_app/saved_transformer_models")
)
POWERBI_EXPORT_DIR = resolve_project_path(get_env("powerbi_export_dir", "python_app/powerbi_exports"))

RANDOM_SEED = int(get_env("random_seed", "42"))
DEBERTA_CHECKPOINT = get_env("deberta_checkpoint", "microsoft/deberta-v3-small")
MINDFULNESS_ALPHA = float(get_env("mindfulness_alpha", "0.70"))
DEFAULT_THRESHOLD = float(get_env("default_threshold", "0.50"))


def get_transformer_models_dir() -> Path:
    """Resolve the active Transformer checkpoint output directory live from `.env`."""
    load_project_env(override=True)
    return resolve_project_path(get_env("transformer_models_dir", "python_app/saved_transformer_models"))


def get_training_params() -> dict:
    """Read live classical baseline training parameters from `.env`."""
    load_project_env(override=True)
    cw_raw = get_env("class_weight_mode", "balanced").lower()
    ds_name = get_env("dataset_file_name", "train.csv")
    return {
        "dataset_file_name": ds_name,
        "dataset_file_path": get_env("dataset_file_path", f"python_app/files/{ds_name}"),
        "random_seed": int(get_env("random_seed", "42")),
        "default_threshold": float(get_env("default_threshold", "0.50")),
        "train_test_size": float(get_env("train_test_size", "0.20")),
        "tfidf_max_features": int(get_env("tfidf_max_features", "5000")),
        "tfidf_ngram_max": int(get_env("tfidf_ngram_max", "2")),
        "class_weight_mode": "balanced" if cw_raw == "balanced" else "none",
        "logreg_c": float(get_env("logreg_c", "2.0")),
        "svm_c": float(get_env("svm_c", "1.0")),
        "nb_alpha": float(get_env("nb_alpha", "0.5")),
        "rf_n_estimators": int(get_env("rf_n_estimators", "150")),
        "rf_max_depth": int(get_env("rf_max_depth", "25")),
    }


def get_transformer_params() -> dict:
    """Read live BERT / RoBERTa / DeBERTa / SBERT training parameters from `.env`."""
    load_project_env(override=True)
    ds_name = get_env("dataset_file_name", "train.csv")
    dev_raw = get_env("transformer_device", "auto").lower()
    if dev_raw not in {"auto", "cpu", "cuda"}:
        dev_raw = "auto"
    mode_raw = get_env("transformer_train_mode", "auto").lower()
    if mode_raw not in {"auto", "frozen_head", "last_2_layers", "full"}:
        mode_raw = "auto"
    return {
        "dataset_file_name": ds_name,
        "dataset_file_path": get_env("dataset_file_path", f"python_app/files/{ds_name}"),
        "transformer_models_dir": get_env("transformer_models_dir", "python_app/saved_transformer_models"),
        "hf_cache_dir": get_env("hf_cache_dir", str(HF_CACHE_DIR)),
        "transformer_device": dev_raw,
        "transformer_train_mode": mode_raw,
        "random_seed": int(get_env("random_seed", "42")),
        "default_threshold": float(get_env("default_threshold", "0.50")),
        "train_test_size": float(get_env("train_test_size", "0.20")),
        "bert_checkpoint": get_env("bert_checkpoint", "bert-base-uncased"),
        "roberta_checkpoint": get_env("roberta_checkpoint", "roberta-base"),
        "deberta_checkpoint": get_env("deberta_checkpoint", "microsoft/deberta-v3-small"),
        "sbert_checkpoint": get_env("sbert_checkpoint", "sentence-transformers/all-MiniLM-L6-v2"),
        "transformer_epochs": int(get_env("transformer_epochs", "4")),
        "transformer_batch_size": int(get_env("transformer_batch_size", "8")),
        "transformer_grad_accum": int(get_env("transformer_grad_accum", "2")),
        "transformer_max_length": int(get_env("transformer_max_length", "128")),
        "transformer_lr": float(get_env("transformer_lr", "2e-5")),
        "transformer_fp16": get_env_bool("transformer_fp16", True),
        "transformer_grad_ckpt": get_env_bool("transformer_grad_ckpt", True),
        "sbert_mlp_epochs": int(get_env("sbert_mlp_epochs", "50")),
        "mindfulness_alpha": float(get_env("mindfulness_alpha", "0.70")),
        "tune_thresholds": get_env_bool("tune_thresholds", True),
    }


def find_dataset_csv() -> Path:
    """Locate the foundational dataset CSV (`train.csv` or `demofile.csv`) using live `.env` constants."""
    load_project_env(override=False)
    ds_name = get_env("dataset_file_name", "train.csv")
    ds_dir = resolve_project_path(get_env("dataset_file_dir", "python_app/files"))
    ds_path = resolve_project_path(get_env("dataset_file_path", f"python_app/files/{ds_name}"))

    candidates = [
        ds_path,
        ds_dir / ds_name,
        APP_DIR / "files" / ds_name,
        APP_DIR / "files" / "train.csv",
        APP_DIR / "files" / "demofile.csv",
        APP_DIR / ds_name,
        REPO_ROOT / "public" / "assets" / "aistudio" / ds_name,
        Path.cwd() / "files" / ds_name,
        Path.cwd() / ds_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find '{ds_name}'. Expected at '{ds_path}' "
        f"(configured via {ACTIVE_ENV_FILE or '.env'})."
    )


def find_holdout_test_csv() -> Path | None:
    """Locate optional external holdout test CSV if present."""
    candidates = [
        DATASET_FILE_DIR / HOLDOUT_TEST_FILE_NAME,
        APP_DIR / "files" / HOLDOUT_TEST_FILE_NAME,
        REPO_ROOT / HOLDOUT_TEST_FILE_NAME,
        REPO_ROOT / "notebooks" / HOLDOUT_TEST_FILE_NAME,
        Path.cwd() / HOLDOUT_TEST_FILE_NAME,
    ]
    return next((p for p in candidates if p.exists()), None)
