"""
Shared Configuration Loader for BOTH `python_app/` and `notebooks/`
-------------------------------------------------------------------
Reads constants from the single root `.env` file (and automatically falls back
to `.env.example` right after `git clone` so everything runs out of the box).

Change `dataset_file_name` or `dataset_file_path` in `.env` once, and every
Python script and Jupyter notebook picks it up automatically.
"""

import os
import re
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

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

_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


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
        # Expand ${other_var} references using already-parsed keys or os.environ
        val = _VAR_REF_RE.sub(lambda m: values.get(m.group(1), os.environ.get(m.group(1), m.group(0))), val)
        values[key] = val
    return values


def load_project_env() -> Path | None:
    """
    Load shared project constants into os.environ (without overwriting explicit OS vars).
    Search priority:
      1. Current working directory `.env` (optional local override)
      2. Repo root `.env` (primary shared config for python_app + notebooks)
      3. Repo root `.env.example` (automatic fallback right after `git clone`)
    """
    candidates = [
        Path.cwd() / ".env",
        APP_DIR / ".env",
        REPO_ROOT / ".env",
        REPO_ROOT / ".env.example",
    ]

    # Prefer python-dotenv if installed, always backed by our built-in parser
    loaded_from: Path | None = None
    for env_path in candidates:
        if env_path.exists():
            parsed = _parse_env_file(env_path)
            for k, v in parsed.items():
                os.environ.setdefault(k, v)
            if loaded_from is None:
                loaded_from = env_path
            # Stop after loading the first real .env (or fallback .env.example)
            if env_path.name == ".env":
                break
    return loaded_from


ACTIVE_ENV_FILE = load_project_env()


def get_env(name: str, default: str = "") -> str:
    """Case-tolerant env lookup (matches both `dataset_file_name` and `DATASET_FILE_NAME`)."""
    for candidate in (name, name.lower(), name.upper()):
        val = os.environ.get(candidate)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def resolve_project_path(raw_path: str) -> Path:
    """Resolve relative paths against the repository root; keep absolute paths as-is."""
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


# ------------------------------------------------------------------
# Shared Constants (loaded from .env / .env.example)
# ------------------------------------------------------------------
DATASET_FILE_NAME = get_env("dataset_file_name", "demofile.csv")
DATASET_FILE_DIR = resolve_project_path(get_env("dataset_file_dir", "python_app/files"))
DATASET_FILE_PATH = resolve_project_path(
    get_env("dataset_file_path", f"python_app/files/{DATASET_FILE_NAME}")
)
HOLDOUT_TEST_FILE_NAME = get_env("holdout_test_file_name", "test_dataset.csv")

NOTEBOOK_OUTPUT_ROOT = resolve_project_path(get_env("notebook_output_root", "notebooks/artifacts"))
SIMPLE_MODEL_DIR = resolve_project_path(get_env("simple_model_dir", "python_app/saved_simple_model"))
POWERBI_EXPORT_DIR = resolve_project_path(get_env("powerbi_export_dir", "python_app/powerbi_exports"))

RANDOM_SEED = int(get_env("random_seed", "42"))
DEBERTA_CHECKPOINT = get_env("deberta_checkpoint", "microsoft/deberta-v3-small")
MINDFULNESS_ALPHA = float(get_env("mindfulness_alpha", "0.70"))
DEFAULT_THRESHOLD = float(get_env("default_threshold", "0.50"))


def find_dataset_csv() -> Path:
    """Locate the main dataset CSV using .env constants with smooth post-clone fallbacks."""
    candidates = [
        DATASET_FILE_PATH,
        DATASET_FILE_DIR / DATASET_FILE_NAME,
        APP_DIR / "files" / DATASET_FILE_NAME,
        APP_DIR / "assets" / DATASET_FILE_NAME,
        APP_DIR / DATASET_FILE_NAME,
        REPO_ROOT / "public" / "assets" / "aistudio" / DATASET_FILE_NAME,
        Path.cwd() / "files" / DATASET_FILE_NAME,
        Path.cwd() / DATASET_FILE_NAME,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find '{DATASET_FILE_NAME}'. Expected at '{DATASET_FILE_PATH}' "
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
