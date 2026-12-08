"""
Bhagavad Gita Mindfulness Analyzer — Simple College Project Streamlit UI
------------------------------------------------------------------------
Clean 4-tab Streamlit web interface featuring the 4 BERT-Family Models
(BERT, RoBERTa, DeBERTa-v3, SBERT) plus fast Classical Baselines:
  Tab 1: Analyze Sentence  (Input -> 10 Dimensions + Mindfulness Index + Charts + Attention)
  Tab 2: Train Models      (Configure `.env` parameters -> Train & Test BERT/RoBERTa/DeBERTa/SBERT)
  Tab 3: Models            (Compare all 4 BERT models: scores, curves, heatmap & differences)
  Tab 4: Power BI Export   (1-click CSV export + Power BI Desktop guide)

Run:
    streamlit run python_app/app.py
"""

import inspect
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    ACTIVE_ENV_FILE,
    HF_CACHE_DIR,
    LABEL_COLS,
    NEGATIVE_COL,
    ensure_writable_hf_cache,
    find_dataset_csv,
    get_training_params,
    get_transformer_params,
    get_writable_env_path,
    update_env_vars,
)
from export_for_powerbi import EXPORT_DIR, export_all_powerbi_tables
from predict_utils import (
    ALL_MODELS_METRICS_PATH,
    has_stale_transformer_models,
    list_available_notebook_models,
    list_trained_local_models,
    list_trained_transformer_models,
    load_trained_model,
    load_trained_transformer,
    predict_batch_sentences,
    predict_with_loaded_transformer,
    predict_with_notebook_transformer,
    predict_with_simple_model,
    schema_matches_current,
)
from train_simple import MODEL_CATALOG as CLASSICAL_CATALOG, train_all_models
from train_transformers import (
    TRANSFORMER_CATALOG,
    check_transformer_dependencies,
    get_training_checkpoint_status,
    get_transformer_metrics_path,
    train_all_transformers,
)

_DF_SUPPORTS_WIDTH_STR = "width" in inspect.signature(st.dataframe).parameters


def _render_df(df: pd.DataFrame, hide_index: bool = True):
    """Render DataFrame cleanly using Streamlit's modern `width='stretch'` API (no deprecation warnings)."""
    if _DF_SUPPORTS_WIDTH_STR:
        try:
            st.dataframe(df, width="stretch", hide_index=hide_index)
            return
        except TypeError:
            pass
    st.dataframe(df, use_container_width=True, hide_index=hide_index)

# ------------------------------------------------------------------
# Page Config & Sample Verses (Aligned to the 10-Label `train.csv` Schema)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Bhagavad Gita Mindfulness Analyzer",
    layout="wide",
)

SAMPLE_SENTENCES = {
    "Custom input...": "",
    "Righteous Action Without Attachment (Gita 2.47)": "You have the right to work, but never to the fruit of work. You should never engage in action for the sake of reward, nor should you long for inaction.",
    "Equanimity & Karma Yoga (Gita 2.48)": "Perform work in this world, Arjuna, as a man established within himself without selfish attachments, and alike in success and defeat. For yoga is perfect evenness of mind.",
    "Wisdom & Divine Consciousness (Gita 2.46)": "Just as a reservoir is of little use when the whole countryside is flooded, scriptures are of little use to the illumined man or woman, who sees the Lord everywhere.",
    "Knowledge & Liberation (Gita 2.39)": "You have heard the intellectual explanation of Sankhya, Arjuna; now listen to the principles of yoga. By practicing these you can break through the bonds of karma.",
    "Meditation & Self Awareness": "Sitting still with steady breath and quiet mind, withdraw the senses from restless desires and observe the ego with calm inner self-control.",
    "Devotion & Wisdom": "Those who follow this path, resolving deep within themselves to seek me alone, attain singleness of purpose.",
    "Negative (Selfish Desire & Attachment)": "Their hearts are full of selfish desires, Arjuna. Their idea of heaven is their own enjoyment, and the aim of all their activities is pleasure and power.",
}


# Keep max_entries=1 for Transformer cache so 4 GB VRAM (RTX 2050) never OOMs when switching models
@st.cache_resource(max_entries=1)
def get_cached_transformer(model_key: str):
    return load_trained_transformer(model_key)


@st.cache_resource(max_entries=4)
def get_cached_classical(model_key: str):
    return load_trained_model(model_key)


# ------------------------------------------------------------------
# Clean Matplotlib Chart Helpers
# ------------------------------------------------------------------
def plot_horizontal_bars(probs: dict[str, float], threshold: float):
    items = sorted(probs.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = [
        ("#c2413a" if lbl == NEGATIVE_COL else "#2b5c8f") if val >= threshold else "#cbd5e1"
        for lbl, val in items
    ]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.barh(labels, values, color=colors)
    ax.axvline(threshold, color="#c2413a", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:.2f})")
    ax.set_xlim(0, 1.10)
    ax.set_xlabel("Predicted Probability")
    ax.set_title("10 Bhagavad Gita Label Scores (Blue = Positive, Red = Negative)", fontweight="bold")
    for idx, v in enumerate(values):
        ax.text(v + 0.02, idx, f"{v:.2f}", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_radar_chart(probs: dict[str, float], sbert_sim: dict[str, float] | None = None):
    vals = [probs[c] for c in LABEL_COLS]
    vals += vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(LABEL_COLS), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.8, 5.2), subplot_kw={"polar": True})
    ax.plot(angles, vals, linewidth=2, color="#2b5c8f", label="Classifier Prob (p)")
    ax.fill(angles, vals, color="#2b5c8f", alpha=0.16)

    if sbert_sim is not None:
        s_vals = [sbert_sim[c] for c in LABEL_COLS]
        s_vals += s_vals[:1]
        ax.plot(angles, s_vals, linewidth=1.6, linestyle="--", color="#2e7d5b", label="SBERT Anchor Sim (s)")
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(LABEL_COLS, fontsize=8)
    ax.tick_params(axis="x", pad=10)
    ax.set_ylim(0, 1.0)
    ax.set_title("Mindfulness Profile Radar", fontweight="bold", pad=18)
    plt.tight_layout()
    return fig


def plot_predicted_label_counts(df_results: pd.DataFrame, title_prefix: str = "Predicted Label Counts"):
    """
    Horizontal bar chart displaying exact integer counts of how many verses/sentences
    were predicted for each of the 10 labels (e.g. `7 / 50 (14.0%)`), sorted by frequency.
    """
    total_n = len(df_results)
    counts = {lbl: 0 for lbl in LABEL_COLS}
    neutral_n = 0

    if "Predicted_Labels" in df_results.columns:
        for raw_val in df_results["Predicted_Labels"].fillna(""):
            text_val = str(raw_val).strip()
            if not text_val or text_val.lower() == "none":
                neutral_n += 1
                continue
            row_labels = [x.strip() for x in text_val.split(",") if x.strip()]
            matched_any = False
            for lbl in row_labels:
                if lbl in counts:
                    counts[lbl] += 1
                    matched_any = True
            if not matched_any:
                neutral_n += 1

    items = sorted(counts.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = [
        ("#c2413a" if lbl == NEGATIVE_COL else "#2b5c8f") if cnt > 0 else "#cbd5e1"
        for lbl, cnt in items
    ]

    max_cnt = max(values) if values else 0
    x_limit = max(max_cnt * 1.28, 3.0)

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, x_limit)
    ax.set_xlabel(f"Number of Verses Predicted (Out of {total_n})")
    ax.set_title(
        f"{title_prefix} (Out of {total_n} Verses  |  Neutral / No Label: {neutral_n})",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    for idx, cnt in enumerate(values):
        pct = (100.0 * cnt / total_n) if total_n > 0 else 0.0
        ax.text(cnt + x_limit * 0.015, idx, f"{cnt} / {total_n} ({pct:.1f}%)", va="center", fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_batch_distribution_and_polarity(batch_df: pd.DataFrame):
    """Side-by-side Mindfulness Index histogram and Sentiment Polarity breakdown for CSV batch results."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    # Left: Mindfulness Index distribution
    mi_vals = batch_df["Mindfulness_Index"].astype(float).values
    axes[0].hist(mi_vals, bins=min(15, max(5, len(mi_vals) // 3)), color="#2b5c8f", edgecolor="white", alpha=0.9)
    axes[0].axvline(float(np.mean(mi_vals)), color="#c2413a", linestyle="--", linewidth=1.4, label=f"Mean = {np.mean(mi_vals):.1f}")
    axes[0].set_title("Mindfulness Index Distribution (Uploaded CSV)", fontweight="bold")
    axes[0].set_xlabel("Mindfulness Index (0–100)")
    axes[0].set_ylabel("Number of Verses")
    axes[0].legend()

    # Right: Polarity counts
    pol_order = ["Positive", "Neutral", "Negative"]
    pol_counts = [int((batch_df["Polarity"] == p).sum()) for p in pol_order]
    bars = axes[1].bar(pol_order, pol_counts, color=["#2e7d5b", "#94a3b8", "#c2413a"], width=0.55)
    axes[1].set_title("Sentiment Polarity Breakdown", fontweight="bold")
    axes[1].set_ylabel("Number of Verses")
    for bar, cnt in zip(bars, pol_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(pol_counts) * 0.02 + 0.1, str(cnt), ha="center", fontsize=9)
    axes[1].set_ylim(0, max(pol_counts) * 1.18 + 1)

    plt.tight_layout()
    return fig


def plot_4model_benchmark(models_dict: dict, title: str = "Model Performance Comparison (Test Split)"):
    metrics_spec = [
        ("subset_accuracy", "Subset Acc"),
        ("label_accuracy", "Label Acc"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
    ]
    palette = ["#2b5c8f", "#2e7d5b", "#d97736", "#7c3aed", "#0f766e", "#be123c", "#ca8a04", "#475569"]
    keys = list(models_dict.keys())
    x = np.arange(len(metrics_spec))
    width = 0.78 / max(len(keys), 1)

    fig, ax = plt.subplots(figsize=(max(10.0, 8.5 + 0.5 * len(keys)), 4.6))
    for i, key in enumerate(keys):
        res = models_dict[key]
        vals = [res["test"][m] for m, _ in metrics_spec]
        offset = (i - (len(keys) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=res["model_name"], color=palette[i % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                fontsize=7.0 if len(keys) > 4 else 7.8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_spec])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test Set Score")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2 if len(keys) <= 4 else 3, fontsize=8.0)
    plt.tight_layout()
    return fig


def plot_metric_pair_chart(
    models_dict: dict,
    series_a: tuple[str, str, str, str],
    series_b: tuple[str, str, str, str],
    title: str,
    ylabel: str,
):
    """
    Dedicated single-metric comparison chart (e.g. Precision, Recall, F1-Score, or Accuracy)
    showing two cleanly labeled bar series per selected model.
    Each series tuple is: (split_key, metric_key, legend_label, hex_color).
    """
    names = [res["model_name"] for res in models_dict.values()]
    s1_split, s1_key, s1_lbl, s1_col = series_a
    s2_split, s2_key, s2_lbl, s2_col = series_b

    vals_a = [float(res.get(s1_split, {}).get(s1_key, 0.0)) for res in models_dict.values()]
    vals_b = [float(res.get(s2_split, {}).get(s2_key, 0.0)) for res in models_dict.values()]

    x = np.arange(len(names))
    w = 0.34 if len(names) > 1 else 0.24

    fig, ax = plt.subplots(figsize=(max(6.4, 4.6 + 0.65 * len(names)), 4.1))
    b1 = ax.bar(x - w / 2, vals_a, width=w, label=s1_lbl, color=s1_col)
    b2 = ax.bar(x + w / 2, vals_b, width=w, label=s2_lbl, color=s2_col)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                fontsize=7.8 if len(names) <= 5 else 7.0,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18 if len(names) > 3 else 8, ha="right" if len(names) > 3 else "center", fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.3)
    plt.tight_layout()
    return fig


def plot_train_vs_test_gap(models_dict: dict):
    names = [res["model_name"] for res in models_dict.values()]
    train_f1 = [res["train"]["macro_f1"] for res in models_dict.values()]
    test_f1 = [res["test"]["macro_f1"] for res in models_dict.values()]
    x = np.arange(len(names))
    w = 0.34 if len(names) > 1 else 0.24

    fig, ax = plt.subplots(figsize=(max(7.2, 5.2 + 0.6 * len(names)), 4.4))
    b1 = ax.bar(x - w / 2, train_f1, width=w, label="Train Macro-F1", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, test_f1, width=w, label="Test Macro-F1", color="#d97736")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=16 if len(names) > 3 else 10, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Train vs. Test Generalization (Overfitting Check)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def plot_epoch_learning_curves(models_dict: dict):
    """Plot Validation Macro-F1 & Loss curves across training epochs for selected models with epoch history."""
    curve_keys = [k for k, res in models_dict.items() if res.get("history")]
    if not curve_keys:
        return None

    palette = {"bert": "#2b5c8f", "roberta": "#2e7d5b", "deberta": "#d97736", "sbert": "#7c3aed"}
    fallback_colors = ["#0f766e", "#be123c", "#ca8a04", "#475569"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))

    for i, key in enumerate(curve_keys):
        res = models_dict[key]
        hist = pd.DataFrame(res["history"])
        col = palette.get(key, fallback_colors[i % len(fallback_colors)])
        axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", linestyle="-", color=col, label=f"{res['model_name']} Train")
        axes[0].plot(hist["epoch"], hist["val_loss"], marker="s", linestyle="--", color=col, alpha=0.7, label=f"{res['model_name']} Val")
        axes[1].plot(hist["epoch"], hist["val_macro_f1"], marker="o", linewidth=2, color=col, label=res["model_name"])

    axes[0].set_title("Epoch Loss Curves (Train vs. Val)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(linestyle="--", alpha=0.3)
    axes[0].legend(fontsize=7.8, ncol=2)

    axes[1].set_title("Validation Macro-F1 Trajectory", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Macro-F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(linestyle="--", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_per_dimension_heatmap(models_dict: dict):
    model_names = [res["model_name"] for res in models_dict.values()]
    matrix = np.array(
        [[res["test"]["per_class_f1"].get(dim, 0.0) for dim in LABEL_COLS] for res in models_dict.values()],
        dtype=float,
    )

    fig_h = max(2.8, 1.45 + 0.55 * len(model_names))
    fig, ax = plt.subplots(figsize=(11.0, fig_h))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_xticks(np.arange(len(LABEL_COLS)))
    ax.set_xticklabels(LABEL_COLS, rotation=28, ha="right", fontsize=8.5)
    ax.set_title("Per-Dimension Test F1 Score Across Selected Models", fontweight="bold", pad=10)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            txt_color = "white" if val >= 0.62 else "#111827"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)

    fig.colorbar(im, ax=ax, shrink=0.85, label="Test F1")
    plt.tight_layout()
    return fig


def render_model_comparison_section(
    models_dict: dict,
    suite_title: str,
    meta_caption: str = "",
    env_params_map: dict | None = None,
):
    """Shared comparison dashboard renderer for any selected subset of BERT and/or Classical models."""
    if not models_dict:
        st.warning("Select at least one trained model above to display visualizations.")
        return

    if meta_caption:
        st.caption(meta_caption)

    # Top 4 Highlight Cards
    best_f1 = max(models_dict.values(), key=lambda r: r["test"]["macro_f1"])
    best_acc = max(models_dict.values(), key=lambda r: r["test"]["label_accuracy"])
    best_sub = max(models_dict.values(), key=lambda r: r["test"]["subset_accuracy"])
    fastest = min(models_dict.values(), key=lambda r: r["latency_ms_per_sentence"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Macro-F1", f"{best_f1['test']['macro_f1']:.4f}", best_f1["model_name"])
    k2.metric("Best Label Accuracy", f"{best_acc['test']['label_accuracy']:.4f}", best_acc["model_name"])
    k3.metric("Best Subset Accuracy", f"{best_sub['test']['subset_accuracy']:.4f}", best_sub["model_name"])
    k4.metric("Fastest Inference", f"{fastest['latency_ms_per_sentence']:.2f} ms/sent", fastest["model_name"])

    # Full Scoring Parameters Table
    st.markdown(f"#### Scoring Parameters — {suite_title}")
    has_val = any("val" in r for r in models_dict.values())
    split_options = ["Test Only", "Train vs. Val vs. Test" if has_val else "Train vs. Test", "Train Only"]
    split_filter = st.radio(
        "View Split:",
        options=split_options,
        horizontal=True,
        key="viz_split_radio",
    )

    if split_filter == "Test Only":
        splits_to_show = ["test"]
    elif split_filter == "Train Only":
        splits_to_show = ["train"]
    else:
        splits_to_show = ["train", "val", "test"] if has_val else ["train", "test"]

    table_rows = []
    for res in models_dict.values():
        for sp in splits_to_show:
            if sp not in res:
                continue
            m = res[sp]
            table_rows.append({
                "Model": res["model_name"],
                "Suite": res.get("_suite_tag", ""),
                "Architecture / Family": res.get("family", ""),
                "Checkpoint": res.get("checkpoint", "TF-IDF"),
                "Split": sp.capitalize(),
                "Subset Acc": m["subset_accuracy"],
                "Label Acc": m["label_accuracy"],
                "Macro Precision": m["macro_precision"],
                "Macro Recall": m["macro_recall"],
                "Macro F1": m["macro_f1"],
                "Micro F1": m["micro_f1"],
                "Hamming Loss": m["hamming_loss"],
                "Train Time (s)": res.get("train_time_sec", 0.0),
                "Latency (ms/sent)": res.get("latency_ms_per_sentence", 0.0),
            })
    _render_df(pd.DataFrame(table_rows), hide_index=True)

    # Separate Dedicated Charts for Precision, Recall, F1-Score, and Accuracy (2x2 Grid)
    st.markdown("#### Separate Metric Visualizations — Precision, Recall, F1-Score & Accuracy")
    m_row1_left, m_row1_right = st.columns(2)
    with m_row1_left:
        st.pyplot(
            plot_metric_pair_chart(
                models_dict,
                series_a=("train", "macro_precision", "Train Macro Precision", "#93c5fd"),
                series_b=("test", "macro_precision", "Test Macro Precision", "#1d4ed8"),
                title="Precision Comparison (Train vs. Test Macro Precision)",
                ylabel="Precision Score",
            )
        )
    with m_row1_right:
        st.pyplot(
            plot_metric_pair_chart(
                models_dict,
                series_a=("train", "macro_recall", "Train Macro Recall", "#86efac"),
                series_b=("test", "macro_recall", "Test Macro Recall", "#15803d"),
                title="Recall Comparison (Train vs. Test Macro Recall)",
                ylabel="Recall Score",
            )
        )

    m_row2_left, m_row2_right = st.columns(2)
    with m_row2_left:
        st.pyplot(
            plot_metric_pair_chart(
                models_dict,
                series_a=("test", "macro_f1", "Test Macro F1", "#d97736"),
                series_b=("test", "micro_f1", "Test Micro F1", "#7c3aed"),
                title="F1-Score Comparison (Test Macro F1 vs. Micro F1)",
                ylabel="F1 Score",
            )
        )
    with m_row2_right:
        st.pyplot(
            plot_metric_pair_chart(
                models_dict,
                series_a=("test", "label_accuracy", "Test Label Accuracy", "#0f766e"),
                series_b=("test", "subset_accuracy", "Test Subset Accuracy (Exact Match)", "#be123c"),
                title="Accuracy Comparison (Test Label Acc vs. Subset Acc)",
                ylabel="Accuracy Score",
            )
        )

    # Charts Row: Grouped Benchmark + Train vs Test Overfitting Check
    st.markdown("#### Combined Benchmark & Generalization Check")
    chart_left, chart_right = st.columns([1.35, 1.0])
    with chart_left:
        st.pyplot(plot_4model_benchmark(models_dict, title=f"{suite_title} — Test Benchmark"))
    with chart_right:
        st.pyplot(plot_train_vs_test_gap(models_dict))

    # Epoch Learning Curves (automatically shown whenever any selected model has epoch history)
    curve_fig = plot_epoch_learning_curves(models_dict)
    if curve_fig is not None:
        st.markdown("#### Transformer Training & Validation Learning Curves")
        st.pyplot(curve_fig)

    # Per-Dimension F1 Heatmap
    st.markdown("#### Per-Dimension Test F1 Breakdown (Where Each Model Differs)")
    st.pyplot(plot_per_dimension_heatmap(models_dict))

    # Auto-Generated Overall Difference Summary
    st.markdown("#### Overall Summary Across Selected Models")
    sorted_by_f1 = sorted(models_dict.values(), key=lambda r: r["test"]["macro_f1"], reverse=True)
    top_m = sorted_by_f1[0]
    low_m = sorted_by_f1[-1]
    f1_spread = (top_m["test"]["macro_f1"] - low_m["test"]["macro_f1"]) * 100.0

    gaps = [
        (res["model_name"], round(res["train"]["macro_f1"] - res["test"]["macro_f1"], 4))
        for res in models_dict.values()
    ]
    most_overfit = max(gaps, key=lambda x: x[1])
    best_generalizer = min(gaps, key=lambda x: abs(x[1]))

    dim_winners = {res["model_name"]: [] for res in models_dict.values()}
    for dim in LABEL_COLS:
        winner = max(models_dict.values(), key=lambda r: r["test"]["per_class_f1"].get(dim, 0.0))
        dim_winners[winner["model_name"]].append(dim)

    if len(models_dict) == 1:
        only_m = top_m
        only_gap = only_m["train"]["macro_f1"] - only_m["test"]["macro_f1"]
        st.markdown(
            f"- **Selected Model:** **{only_m['model_name']}** achieved Test Macro-F1 **{only_m['test']['macro_f1']:.4f}**, "
            f"Macro Precision **{only_m['test']['macro_precision']:.4f}**, Macro Recall **{only_m['test']['macro_recall']:.4f}**, "
            f"and Label Accuracy **{only_m['test']['label_accuracy']:.4f}**.\n"
            f"- **Generalization:** Train–Test Macro-F1 gap is **{only_gap:+.4f}**.\n"
            f"- **Speed:** Trained in **{only_m.get('train_time_sec', 0.0):.1f}s**, inference latency **{only_m.get('latency_ms_per_sentence', 0.0):.2f} ms/sentence**."
        )
    else:
        st.markdown(
            f"- **Overall F1 Leader:** **{top_m['model_name']}** achieved the highest Test Macro-F1 "
            f"(**{top_m['test']['macro_f1']:.4f}**) and Label Accuracy (**{top_m['test']['label_accuracy']:.4f}**), "
            f"outperforming **{low_m['model_name']}** (**{low_m['test']['macro_f1']:.4f}**) by **{f1_spread:.2f} percentage points**.\n"
            f"- **Generalization vs. Overfitting:** **{best_generalizer[0]}** had the smallest Train–Test Macro-F1 gap "
            f"(**{best_generalizer[1]:+.4f}**), while **{most_overfit[0]}** had the largest gap "
            f"(**{most_overfit[1]:+.4f}**).\n"
            f"- **Speed Trade-Off:** **{fastest['model_name']}** had the lowest inference latency "
            f"(**{fastest['latency_ms_per_sentence']:.2f} ms/sentence**, trained in **{fastest['train_time_sec']:.1f}s**)."
        )

    # Render model summary cards in neat rows of up to 4 columns
    model_values = list(models_dict.values())
    for row_start in range(0, len(model_values), 4):
        chunk = model_values[row_start : row_start + 4]
        card_cols = st.columns(len(chunk))
        for col, res in zip(card_cols, chunk):
            gap_val = res["train"]["macro_f1"] - res["test"]["macro_f1"]
            won_list = dim_winners.get(res["model_name"], [])
            with col:
                st.markdown(f"**{res['model_name']}**")
                st.caption(f"{res.get('_suite_tag', '')} · {res.get('family', '')}".strip(" ·"))
                st.write(res.get("short_desc", ""))
                st.caption(
                    f"P: `{res['test']['macro_precision']:.3f}` · R: `{res['test']['macro_recall']:.3f}` · "
                    f"F1: `{res['test']['macro_f1']:.3f}` · Acc: `{res['test']['label_accuracy']:.3f}`"
                )
                st.caption(f"Gap: `{gap_val:+.3f}` · Dims Won: `{len(won_list)}/10`")
                if won_list:
                    st.caption("Strongest on: " + ", ".join(won_list[:4]) + ("..." if len(won_list) > 4 else ""))

    if env_params_map:
        with st.expander("`.env` Parameters Used for These Runs"):
            st.json(env_params_map)


# ------------------------------------------------------------------
# Header & Sidebar Settings
# ------------------------------------------------------------------
tr_params = get_transformer_params()
cl_params = get_training_params()
deps_ok, missing_pkgs, dev_info = check_transformer_dependencies()

st.title("Bhagavad Gita Mindfulness Analyzer")
st.caption("Multi-label NLP studio for training & comparing BERT, RoBERTa, DeBERTa-v3, and SBERT on your local dataset.")

trained_transformers = list_trained_transformer_models()
trained_classical = list_trained_local_models()
notebook_models = list_available_notebook_models()
stale_bert_detected = has_stale_transformer_models()

model_registry: dict[str, tuple[str, str]] = {}
for key, name in trained_transformers:
    model_registry[f"{name} (Trained BERT-Family)"] = ("transformer", key)
for key, name in trained_classical:
    model_registry[f"{name} (Fast Baseline)"] = ("classical", key)
for key in notebook_models:
    model_registry[f"{key.upper()} (Notebook 02)"] = ("notebook", key)

if not model_registry:
    model_registry["Logistic Regression (Auto-Train Fast Baseline)"] = ("classical", "logistic_regression")

with st.sidebar:
    st.header("Settings")
    use_custom_threshold = st.checkbox("Override per-class threshold", value=True)
    threshold = st.slider(
        "Prediction Threshold",
        min_value=0.30,
        max_value=0.70,
        value=float(tr_params["default_threshold"]),
        step=0.05,
        disabled=not use_custom_threshold,
    )
    st.divider()
    if stale_bert_detected and not trained_transformers:
        st.warning("Older-schema BERT checkpoints detected. Retrain in **2. Train Models** on the new 10-label `train.csv`.")
    if deps_ok:
        hw_text = f"GPU: {dev_info['gpu_name']} ({dev_info['vram_gb']} GB)" if dev_info["cuda_available"] else "CPU Mode (CUDA not detected)"
        st.caption(f"PyTorch: `{hw_text}`")
    else:
        st.caption(f"Install BERT deps: `{' '.join(missing_pkgs)}`")
    st.caption(f"Dataset (.env): `{tr_params['dataset_file_name']}`")
    st.caption(f"Trained Models Ready: `{len(model_registry)}`")
    st.caption("Schema: `9 Positive Dimensions + Negative`")
    if ACTIVE_ENV_FILE is not None:
        st.caption(f"Config loaded: `{ACTIVE_ENV_FILE.name}`")
    st.markdown(
        "**Workflow:**\n"
        "1. **Analyze Sentence** (pick `Select ALL` or any trained model; single verse or CSV `verse` upload).\n"
        "2. **Train Models** with `.env` hyperparameters.\n"
        "3. **Models** to compare all 4 BERT models.\n"
        "4. **Power BI Export** for CSV dashboards."
    )

if "history" not in st.session_state:
    st.session_state["history"] = []


def _run_single_model_inference(text: str, model_label: str, thr_val: float, override_thr: bool) -> dict:
    """Run single-sentence inference for one model label from `model_registry`."""
    kind, model_key = model_registry[model_label]
    if kind == "transformer":
        loaded = get_cached_transformer(model_key)
        thr_arg = thr_val if override_thr else None
        return predict_with_loaded_transformer(text, loaded, threshold_override=thr_arg)
    if kind == "notebook":
        return predict_with_notebook_transformer(text, model_key)
    bundle = get_cached_classical(model_key)
    return predict_with_simple_model(text, bundle, threshold=thr_val)


def _run_batch_model_inference(
    verses: list[str],
    model_label: str,
    thr_val: float,
    override_thr: bool,
    progress_cb=None,
) -> tuple[list[dict], str]:
    """Run batch CSV inference for one model label from `model_registry`."""
    kind, model_key = model_registry[model_label]
    if kind == "transformer":
        loaded = get_cached_transformer(model_key)
        thr_arg = thr_val if override_thr else None
        return predict_batch_sentences(
            verses,
            kind="transformer",
            bundle=loaded,
            threshold_override=thr_arg,
            progress_callback=progress_cb,
        )
    if kind == "notebook":
        rows_out = []
        used_name = model_label
        for idx_v, v_txt in enumerate(verses, start=1):
            if progress_cb:
                progress_cb(idx_v / max(len(verses), 1), f"Scoring verse {idx_v}/{len(verses)}...")
            r_v = predict_with_notebook_transformer(v_txt, model_key)
            used_name = r_v["model_used"]
            rows_out.append({
                "Row": idx_v,
                "Verse": r_v["sentence"],
                "Model": used_name,
                "Mindfulness_Index": r_v["mindfulness_index"],
                "Negative_Score": r_v.get("negative_score", 0.0),
                "Polarity": r_v["polarity"],
                "VADER_Score": r_v["vader_compound"],
                "Top_Dimension": r_v["top_label"],
                "Active_Values": len(r_v["active_labels"]),
                "Predicted_Labels": ", ".join(r_v["active_labels"]) or "None",
                **{f"Prob_{k}": v for k, v in r_v["probabilities"].items()},
            })
        return rows_out, used_name
    bundle = get_cached_classical(model_key)
    return predict_batch_sentences(
        verses,
        kind="classical",
        bundle=bundle,
        threshold_override=thr_val,
        progress_callback=progress_cb,
    )


def _render_single_result_detail(result: dict, thr_val: float):
    """Render full KPI row, status banner, bar/radar charts, and top words for one model result."""
    neg_score = result.get("negative_score", result["probabilities"].get(NEGATIVE_COL, 0.0))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mindfulness Index", f"{result['mindfulness_index']:.1f} / 100")
    c2.metric("Top Dimension", result["top_label"])
    c3.metric("Negative Score", f"{neg_score * 100:.1f}%")
    c4.metric("Sentiment Polarity", f"{result['polarity']} ({result['vader_compound']:+.2f})")

    pos_active = [lbl for lbl in result["active_labels"] if lbl != NEGATIVE_COL]
    neg_active = NEGATIVE_COL in result["active_labels"]
    if pos_active and neg_active:
        st.warning(
            f"**Mixed Verse ({result['model_used']}):** Positive -> "
            + "  |  ".join(pos_active)
            + "   •   Flagged -> **Negative**"
        )
    elif neg_active:
        st.error(f"**Negative / Shadow Theme Detected ({result['model_used']}):** Negative ({neg_score:.2f})")
    elif pos_active:
        st.success(f"**Detected Mindfulness Values ({result['model_used']}):** " + "  |  ".join(pos_active))
    else:
        st.info("Neutral narrative verse (no label exceeded threshold). Try lowering the threshold in the sidebar.")

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.pyplot(plot_horizontal_bars(result["probabilities"], thr_val))
    with col_right:
        st.pyplot(plot_radar_chart(result["probabilities"], sbert_sim=result.get("sbert_alignment")))

    if result["top_words"]:
        st.subheader(f"Top Influential Words for '{result['top_label']}'")
        words_df = pd.DataFrame(
            result["top_words"],
            columns=["Word / Phrase", result.get("explain_metric", "Score")],
        )
        _render_df(words_df, hide_index=True)


def _render_single_batch_report(
    out_df: pd.DataFrame,
    model_name: str,
    source_file: str,
    batch_thr: float,
    key_suffix: str,
):
    """Render full Batch CSV KPIs, table, download, Real Label Counts + aggregate charts, and verse inspector."""
    avg_mi = float(out_df["Mindfulness_Index"].mean()) if not out_df.empty else 0.0
    dominant_dim = out_df["Top_Dimension"].value_counts().idxmax() if not out_df.empty else "None"
    pos_pct = 100.0 * float((out_df["Polarity"] == "Positive").mean()) if not out_df.empty else 0.0

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Verses Analyzed", str(len(out_df)))
    b2.metric("Avg Mindfulness Index", f"{avg_mi:.1f} / 100")
    b3.metric("Most Common Top Value", dominant_dim)
    b4.metric("Positive Polarity", f"{pos_pct:.1f}%")

    st.markdown("#### Structured Results Table")
    summary_cols = [
        c for c in [
            "Row", "Verse", "Mindfulness_Index", "Negative_Score", "Polarity",
            "VADER_Score", "Top_Dimension", "Active_Values", "Predicted_Labels",
        ]
        if c in out_df.columns
    ]
    _render_df(out_df[summary_cols], hide_index=True)

    safe_model_tag = "".join(ch if ch.isalnum() else "_" for ch in model_name)[:30].strip("_").lower()
    dl_col1, _ = st.columns([1.6, 1.8])
    dl_col1.download_button(
        f"Download Output CSV — {model_name}",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name=f"analyzed_{safe_model_tag}_{source_file}",
        mime="text/csv",
        type="primary",
        key=f"download_batch_csv_{key_suffix}",
    )
    with st.expander("View Full Table Including All 10 Dimension Probabilities"):
        _render_df(out_df, hide_index=True)

    st.markdown("#### Aggregate Mindfulness Visualizations")
    avg_probs = {col: round(float(out_df[f"Prob_{col}"].mean()), 4) for col in LABEL_COLS if f"Prob_{col}" in out_df.columns}

    cnt_l, cnt_r = st.columns([1.25, 1.0])
    with cnt_l:
        st.pyplot(plot_predicted_label_counts(out_df, title_prefix="Real Predicted Label Counts"))
    with cnt_r:
        st.pyplot(plot_horizontal_bars(avg_probs, batch_thr))

    rad_l, rad_r = st.columns([1.0, 1.4])
    with rad_l:
        st.pyplot(plot_radar_chart(avg_probs))
    with rad_r:
        st.pyplot(plot_batch_distribution_and_polarity(out_df))

    if not out_df.empty:
        st.markdown("#### Inspect Individual Verse from Uploaded CSV")
        row_idx = st.selectbox(
            "Pick a verse to inspect its individual chart:",
            options=list(range(len(out_df))),
            format_func=lambda i: f"Row {out_df.iloc[i]['Row']}: {str(out_df.iloc[i]['Verse'])[:95]}",
            key=f"batch_verse_inspector_{key_suffix}",
        )
        sel_row = out_df.iloc[row_idx]
        sel_probs = {col: float(sel_row[f"Prob_{col}"]) for col in LABEL_COLS if f"Prob_{col}" in out_df.columns}
        st.caption(
            f"**Verse:** {sel_row['Verse']}  \n"
            f"**Mindfulness Index:** `{sel_row['Mindfulness_Index']:.1f} / 100` · "
            f"**Polarity:** `{sel_row['Polarity']} ({sel_row['VADER_Score']:+.2f})` · "
            f"**Predicted Labels:** `{sel_row['Predicted_Labels']}`"
        )
        d_l, d_r = st.columns([1.2, 1.0])
        with d_l:
            st.pyplot(plot_horizontal_bars(sel_probs, batch_thr))
        with d_r:
            st.pyplot(plot_radar_chart(sel_probs))


tab1, tab2, tab3, tab4 = st.tabs([
    "1. Analyze Sentence",
    "2. Train Models",
    "3. Models",
    "4. Power BI Export",
])

# ==================================================================
# TAB 1: LIVE SENTENCE INPUT OR BATCH CSV UPLOAD (`verse` COLUMN)
# ==================================================================
with tab1:
    # Model selector radio buttons: Select ALL first, followed by every available trained model
    available_model_labels = list(model_registry.keys())
    model_radio_options = ["Select ALL"] + available_model_labels
    selected_analyze_option = st.radio(
        "Choose Trained Model(s) to Analyze With:",
        options=model_radio_options,
        horizontal=True,
        key="analyze_model_radio",
    )
    active_model_labels = (
        available_model_labels if selected_analyze_option == "Select ALL" else [selected_analyze_option]
    )
    if selected_analyze_option == "Select ALL":
        st.caption(f"Running predictions across **all {len(active_model_labels)} available trained model(s)**: " + " · ".join(active_model_labels))
    else:
        st.caption(f"Active model: **{selected_analyze_option}**")

    input_mode = st.radio(
        "Input Mode:",
        options=["Single Sentence", "Batch CSV Upload (verse column)"],
        horizontal=True,
        key="analyze_input_mode_radio",
    )

    if input_mode == "Single Sentence":
        sample_choice = st.selectbox("Pick a sample sentence (or choose Custom input):", list(SAMPLE_SENTENCES.keys()))
        default_text = SAMPLE_SENTENCES[sample_choice]

        sentence = st.text_area(
            "Enter a sentence or Bhagavad Gita verse:",
            value=default_text,
            height=100,
            placeholder="Type or paste a sentence here...",
        )

        analyze_btn_label = (
            f"Analyze Sentence ({len(active_model_labels)} Models)"
            if selected_analyze_option == "Select ALL" and len(active_model_labels) > 1
            else "Analyze Sentence"
        )
        if st.button(analyze_btn_label, type="primary", key="run_single_analyze_btn"):
            if not sentence.strip():
                st.warning("Please enter a sentence first.")
            else:
                run_results: list[tuple[str, dict]] = []
                if len(active_model_labels) == 1:
                    m_lbl = active_model_labels[0]
                    with st.spinner(f"Running {m_lbl}..."):
                        res = _run_single_model_inference(sentence.strip(), m_lbl, threshold, use_custom_threshold)
                    run_results.append((m_lbl, res))
                else:
                    prog_s = st.progress(0.0, text="Running all trained models...")
                    for i, m_lbl in enumerate(active_model_labels, start=1):
                        prog_s.progress((i - 0.5) / len(active_model_labels), text=f"Scoring with {m_lbl} ({i}/{len(active_model_labels)})...")
                        res = _run_single_model_inference(sentence.strip(), m_lbl, threshold, use_custom_threshold)
                        run_results.append((m_lbl, res))
                        prog_s.progress(i / len(active_model_labels), text=f"Finished {m_lbl} ({i}/{len(active_model_labels)})")
                    prog_s.empty()

                for _, result in run_results:
                    log_row = {
                        "Sentence": result["sentence"],
                        "Model": result["model_used"],
                        "Mindfulness_Index": result["mindfulness_index"],
                        "Negative_Score": result.get("negative_score", result["probabilities"].get(NEGATIVE_COL, 0.0)),
                        "Polarity": result["polarity"],
                        "Top_Dimension": result["top_label"],
                        "Predicted_Labels": ", ".join(result["active_labels"]) or "None",
                        **{f"Prob_{k}": v for k, v in result["probabilities"].items()},
                    }
                    st.session_state["history"].append(log_row)

                st.session_state["last_single_results"] = {
                    "items": run_results,
                    "threshold": threshold,
                }

        if "last_single_results" in st.session_state:
            last_single = st.session_state["last_single_results"]
            run_results = last_single["items"]
            run_thr = last_single["threshold"]

            if len(run_results) == 1:
                _, only_res = run_results[0]
                _render_single_result_detail(only_res, run_thr)
            elif len(run_results) > 1:
                st.markdown("#### All Trained Models — Side-by-Side Comparison")
                comp_rows = []
                for m_lbl, res in run_results:
                    comp_rows.append({
                        "Model": res["model_used"],
                        "Mindfulness Index": res["mindfulness_index"],
                        "Negative Score": res.get("negative_score", res["probabilities"].get(NEGATIVE_COL, 0.0)),
                        "Polarity": f"{res['polarity']} ({res['vader_compound']:+.2f})",
                        "Top Dimension": res["top_label"],
                        "Top Prob": res["probabilities"][res["top_label"]],
                        "Predicted Labels": ", ".join(res["active_labels"]) or "None",
                    })
                _render_df(pd.DataFrame(comp_rows), hide_index=True)

                # Consensus / Ensemble Average across all selected models
                ens_probs = {
                    col: round(float(np.mean([r["probabilities"].get(col, 0.0) for _, r in run_results])), 4)
                    for col in LABEL_COLS
                }
                ens_mi = round(float(np.mean([r["mindfulness_index"] for _, r in run_results])), 2)
                ens_neg = round(float(np.mean([r.get("negative_score", 0.0) for _, r in run_results])), 4)
                ens_top = max(ens_probs, key=ens_probs.get)

                st.markdown("#### Detailed Visuals by Model")
                sub_tab_names = ["Ensemble Average"] + [lbl for lbl, _ in run_results]
                sub_tabs = st.tabs(sub_tab_names)

                with sub_tabs[0]:
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Avg Mindfulness Index", f"{ens_mi:.1f} / 100")
                    e2.metric("Consensus Top Dimension", ens_top)
                    e3.metric("Avg Negative Score", f"{ens_neg * 100:.1f}%")
                    e4.metric("Models Averaged", str(len(run_results)))
                    el, er = st.columns([1.2, 1.0])
                    with el:
                        st.pyplot(plot_horizontal_bars(ens_probs, run_thr))
                    with er:
                        st.pyplot(plot_radar_chart(ens_probs))

                for tab_obj, (_, res) in zip(sub_tabs[1:], run_results):
                    with tab_obj:
                        _render_single_result_detail(res, run_thr)

        if st.session_state["history"]:
            st.divider()
            st.subheader("Analyzed Sentences History (Current Session)")
            hist_df = pd.DataFrame(st.session_state["history"])
            _render_df(
                hist_df[["Sentence", "Model", "Mindfulness_Index", "Negative_Score", "Polarity", "Top_Dimension", "Predicted_Labels"]],
                hide_index=True,
            )
            st.pyplot(plot_predicted_label_counts(hist_df, title_prefix="Session Predicted Label Counts"))
            st.download_button(
                "Download Session History as CSV (for Power BI)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="custom_analyzed_sentences.csv",
                mime="text/csv",
                key="download_session_history_btn",
            )

    else:
        st.markdown("Upload a `.csv` file with a **`verse`** column (or select any text column) to score all sentences in bulk, view structured tables & charts, and download the output CSV.")
        uploaded_csv = st.file_uploader("Upload CSV file with verses/sentences:", type=["csv"], key="batch_csv_uploader")

        if uploaded_csv is not None:
            in_df = None
            for enc in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    uploaded_csv.seek(0)
                    in_df = pd.read_csv(uploaded_csv, encoding=enc)
                    break
                except Exception:
                    continue
            if in_df is None:
                st.error("Could not decode the uploaded CSV file. Please save it as UTF-8 CSV.")
                in_df = pd.DataFrame()

            if in_df.empty:
                st.warning("Uploaded CSV is empty.")
            else:
                cols_list = in_df.columns.tolist()
                # Auto-select column named 'verse' (case-insensitive), else 'clean_text' / 'sentence' / 'text'
                preferred_names = ["verse", "verses", "clean_text", "sentence", "sentences", "text"]
                default_col_idx = 0
                for pref in preferred_names:
                    match_idx = next((i for i, c in enumerate(cols_list) if str(c).strip().lower() == pref), None)
                    if match_idx is not None:
                        default_col_idx = match_idx
                        break

                col_sel, col_info = st.columns([1.2, 1.8])
                text_col = col_sel.selectbox("Column containing verses / sentences:", options=cols_list, index=default_col_idx)
                valid_verses = in_df[text_col].dropna().astype(str).str.strip()
                valid_verses = valid_verses[valid_verses.str.len() > 0].tolist()
                col_info.info(f"Found **{len(valid_verses)}** non-empty verses in column **`{text_col}`**.")

                with st.expander("Preview Uploaded CSV (First 5 Rows)"):
                    _render_df(in_df.head(5), hide_index=True)

                batch_btn_label = (
                    f"Analyze CSV Verses ({len(active_model_labels)} Models)"
                    if selected_analyze_option == "Select ALL" and len(active_model_labels) > 1
                    else "Analyze CSV Verses"
                )
                if st.button(batch_btn_label, type="primary", key="run_batch_csv_btn"):
                    if not valid_verses:
                        st.warning(f"No non-empty text found in column `{text_col}`.")
                    else:
                        prog_batch = st.progress(0.0, text="Initializing batch inference...")
                        per_model_results: list[dict] = []
                        n_models = len(active_model_labels)
                        try:
                            for m_idx, m_lbl in enumerate(active_model_labels):
                                base_f = m_idx / max(n_models, 1)

                                def _batch_cb(frac: float, msg: str, _base=base_f, _lbl=m_lbl, _idx=m_idx):
                                    overall = min(0.99, _base + (frac / max(n_models, 1)))
                                    prefix = f"[{_idx + 1}/{n_models} {_lbl}] " if n_models > 1 else ""
                                    prog_batch.progress(max(0.0, overall), text=f"{prefix}{msg}")

                                rows_out, used_name = _run_batch_model_inference(
                                    valid_verses,
                                    m_lbl,
                                    threshold,
                                    use_custom_threshold,
                                    progress_cb=_batch_cb,
                                )
                                per_model_results.append({
                                    "label": m_lbl,
                                    "model_name": used_name,
                                    "df": pd.DataFrame(rows_out),
                                })

                            prog_batch.empty()
                            st.session_state["batch_csv_result"] = {
                                "per_model": per_model_results,
                                "threshold": threshold,
                                "source_file": uploaded_csv.name,
                            }
                        except Exception as exc:
                            prog_batch.empty()
                            st.error(f"Batch CSV analysis failed: {exc}")

        # Render persisted Batch CSV results (single model OR all trained models side-by-side)
        if "batch_csv_result" in st.session_state:
            batch_res = st.session_state["batch_csv_result"]
            per_model_list = batch_res.get("per_model")
            # Backward safety if an older single-df session state exists
            if not per_model_list and "df" in batch_res:
                per_model_list = [{
                    "label": batch_res.get("model_name", "Model"),
                    "model_name": batch_res.get("model_name", "Model"),
                    "df": batch_res["df"],
                }]
            batch_thr = batch_res["threshold"]
            source_file = batch_res["source_file"]

            st.divider()
            if len(per_model_list) == 1:
                item = per_model_list[0]
                st.subheader(f"Batch Analysis Results — `{source_file}` ({item['model_name']})")
                _render_single_batch_report(
                    item["df"],
                    item["model_name"],
                    source_file,
                    batch_thr,
                    key_suffix="single_0",
                )
            elif len(per_model_list) > 1:
                st.subheader(f"Batch Analysis Results — `{source_file}` (All {len(per_model_list)} Trained Models)")

                # Cross-Model Summary Table
                st.markdown("#### All Trained Models — Batch Summary Comparison")
                comp_batch_rows = []
                for item in per_model_list:
                    mdf = item["df"]
                    comp_batch_rows.append({
                        "Model": item["model_name"],
                        "Verses": len(mdf),
                        "Avg Mindfulness Index": round(float(mdf["Mindfulness_Index"].mean()), 2) if not mdf.empty else 0.0,
                        "Avg Negative Score": round(float(mdf["Negative_Score"].mean()), 4) if "Negative_Score" in mdf.columns and not mdf.empty else 0.0,
                        "Most Common Top Value": mdf["Top_Dimension"].value_counts().idxmax() if not mdf.empty else "None",
                        "Positive Polarity %": round(100.0 * float((mdf["Polarity"] == "Positive").mean()), 1) if not mdf.empty else 0.0,
                    })
                _render_df(pd.DataFrame(comp_batch_rows), hide_index=True)

                combined_df = pd.concat([item["df"] for item in per_model_list], ignore_index=True)
                st.download_button(
                    f"Download Combined Output CSV (All {len(per_model_list)} Models)",
                    data=combined_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"analyzed_all_models_{source_file}",
                    mime="text/csv",
                    type="primary",
                    key="download_batch_csv_combined_all",
                )

                # Per-Model Detailed Sub-Tabs (tables, Real Label Counts chart, probability charts, verse drill-down)
                model_tabs = st.tabs([item["label"] for item in per_model_list])
                for m_i, (m_tab, item) in enumerate(zip(model_tabs, per_model_list)):
                    with m_tab:
                        _render_single_batch_report(
                            item["df"],
                            item["model_name"],
                            source_file,
                            batch_thr,
                            key_suffix=f"multi_{m_i}",
                        )


# ==================================================================
# TAB 2: TRAIN MODELS (BERT / RoBERTa / DeBERTa / SBERT -> `.env`)
# ==================================================================
with tab2:
    st.subheader("Train & Test BERT, RoBERTa, DeBERTa-v3, and SBERT (Saved to `.env`)")
    st.write(
        "Configure the training parameters below. Clicking **Save to .env & Train BERT Models** writes all "
        "parameters directly into `.env` and runs fine-tuning + validation threshold tuning + holdout testing."
    )

    # Hardware & dataset check banner
    col_hw, col_ds = st.columns(2)
    with col_hw:
        if not deps_ok:
            st.error(
                f"Missing packages for BERT models: `{', '.join(missing_pkgs)}`. "
                "Run: `pip install -r python_app/requirements.txt`"
            )
        elif dev_info["cuda_available"]:
            st.success(f"GPU Ready: **{dev_info['gpu_name']}** ({dev_info['vram_gb']} GB VRAM) — `auto` mode uses Full GPU Fine-Tuning (`fp16`)")
        else:
            st.info("CPU Mode — `auto` automatically uses **Fast CPU Mode** (`frozen_head`: dynamic-padded encoder + MLP head) so BERT, RoBERTa, DeBERTa-v3 & SBERT all finish fast with live ETA!")

    with col_ds:
        try:
            resolved_csv = find_dataset_csv()
            st.info(f"Active Dataset (`.env`): `{resolved_csv}`")
        except FileNotFoundError as exc:
            st.error(str(exc))

    # Show Saved Model & Mid-Training Resume Checkpoint Status
    ckpt_status = get_training_checkpoint_status()
    status_rows = [
        {
            "Model": TRANSFORMER_CATALOG[k]["display_name"],
            "Status": (
                "Paused — Ready to Resume"
                if ckpt_status[k]["state"] == "in_progress"
                else ("Saved on Disk" if ckpt_status[k]["state"] == "completed" else "Not Trained")
            ),
            "Details": ckpt_status[k]["detail"],
        }
        for k in ["bert", "roberta", "deberta", "sbert"]
    ]
    with st.expander("Saved Model & Resume Checkpoint Cache Status", expanded=any(v["state"] == "in_progress" for v in ckpt_status.values())):
        _render_df(pd.DataFrame(status_rows), hide_index=True)

    with st.form("train_bert_env_form"):
        st.markdown("#### 1. Dataset, Cache & Compute Device (`.env`)")
        c1, c2, c3 = st.columns(3)
        in_ds_name = c1.text_input("dataset_file_name", value=tr_params["dataset_file_name"])
        in_ds_path = c2.text_input("dataset_file_path", value=tr_params["dataset_file_path"])
        in_out_dir = c3.text_input("transformer_models_dir (checkpoints folder)", value=tr_params["transformer_models_dir"])

        d1, d2, d3 = st.columns([1.0, 1.35, 1.45])
        dev_opts = ["auto", "cpu", "cuda"]
        in_device = d1.selectbox(
            "transformer_device",
            options=dev_opts,
            index=dev_opts.index(tr_params["transformer_device"]) if tr_params["transformer_device"] in dev_opts else 0,
        )
        mode_opts = ["auto", "frozen_head", "last_2_layers", "full"]
        mode_labels = {
            "auto": "auto (CPU-Fast on CPU / Full on GPU)",
            "frozen_head": "frozen_head (Fast CPU — ~30-60s/model)",
            "last_2_layers": "last_2_layers (Top 2 Layers + Head)",
            "full": "full (All Layers — Best on CUDA GPU)",
        }
        in_train_mode = d2.selectbox(
            "transformer_train_mode",
            options=mode_opts,
            index=mode_opts.index(tr_params["transformer_train_mode"]) if tr_params["transformer_train_mode"] in mode_opts else 0,
            format_func=lambda m: mode_labels.get(m, m),
        )
        in_hf_cache = d3.text_input(
            "hf_cache_dir (writable Hugging Face cache folder)",
            value=tr_params["hf_cache_dir"],
        )

        c4, c5, c6, c7 = st.columns(4)
        in_test_size = c4.slider("train_test_size", 0.10, 0.35, float(tr_params["train_test_size"]), 0.05)
        in_seed = c5.number_input("random_seed", min_value=0, max_value=9999, value=int(tr_params["random_seed"]), step=1)
        in_threshold = c6.slider("default_threshold", 0.30, 0.70, float(tr_params["default_threshold"]), 0.05)
        in_alpha = c7.slider("mindfulness_alpha (MI weight)", 0.0, 1.0, float(tr_params["mindfulness_alpha"]), 0.05)

        st.markdown("#### 2. BERT / RoBERTa / DeBERTa / SBERT Hyperparameters (GPU 4GB VRAM / CPU Safe)")
        h1, h2, h3, h4 = st.columns(4)
        in_epochs = h1.number_input("transformer_epochs", min_value=1, max_value=12, value=int(tr_params["transformer_epochs"]), step=1)
        in_batch = h2.selectbox("transformer_batch_size", options=[4, 8, 16], index=[4, 8, 16].index(int(tr_params["transformer_batch_size"])) if int(tr_params["transformer_batch_size"]) in [4, 8, 16] else 1)
        in_accum = h3.selectbox("transformer_grad_accum", options=[1, 2, 4], index=[1, 2, 4].index(int(tr_params["transformer_grad_accum"])) if int(tr_params["transformer_grad_accum"]) in [1, 2, 4] else 1)
        in_maxlen = h4.selectbox("transformer_max_length", options=[64, 128, 256], index=[64, 128, 256].index(int(tr_params["transformer_max_length"])) if int(tr_params["transformer_max_length"]) in [64, 128, 256] else 1)

        h5, h6, h7, h8 = st.columns(4)
        lr_choices = ["1e-5", "2e-5", "3e-5", "5e-5"]
        cur_lr_str = f"{tr_params['transformer_lr']:.0e}".replace("e-0", "e-")
        in_lr = h5.selectbox("transformer_lr", options=lr_choices, index=lr_choices.index(cur_lr_str) if cur_lr_str in lr_choices else 1)
        in_sbert_ep = h6.number_input("sbert_mlp_epochs", min_value=10, max_value=120, value=int(tr_params["sbert_mlp_epochs"]), step=10)
        in_fp16 = h7.checkbox("transformer_fp16 (GPU only; auto-off on CPU)", value=bool(tr_params["transformer_fp16"]))
        in_grad_ckpt = h8.checkbox("transformer_grad_ckpt", value=bool(tr_params["transformer_grad_ckpt"]))

        st.markdown("#### 3. Hugging Face Model Checkpoints (`.env`)")
        ck1, ck2, ck3, ck4 = st.columns(4)
        in_bert_ck = ck1.text_input("bert_checkpoint", value=tr_params["bert_checkpoint"])
        in_rob_ck = ck2.text_input("roberta_checkpoint", value=tr_params["roberta_checkpoint"])
        deberta_opts = ["microsoft/deberta-v3-small", "microsoft/deberta-v3-base"]
        in_deb_ck = ck3.selectbox(
            "deberta_checkpoint",
            options=deberta_opts,
            index=deberta_opts.index(tr_params["deberta_checkpoint"]) if tr_params["deberta_checkpoint"] in deberta_opts else 0,
        )
        in_sbert_ck = ck4.text_input("sbert_checkpoint", value=tr_params["sbert_checkpoint"])

        in_tune_thr = st.checkbox(
            "tune_thresholds (Optimize per-class thresholds on Validation split to maximize Macro-F1)",
            value=bool(tr_params["tune_thresholds"]),
        )

        st.markdown("#### 4. Select Which BERT Models to Train")
        all_t_keys = ["bert", "roberta", "deberta", "sbert"]
        selected_t_keys = st.multiselect(
            "Models to fine-tune & test:",
            options=all_t_keys,
            default=all_t_keys,
            format_func=lambda k: f"{TRANSFORMER_CATALOG[k]['display_name']} — {TRANSFORMER_CATALOG[k]['family']}",
        )
        in_resume = st.checkbox(
            "Resume from saved checkpoint if available (picks up interrupted epochs/batches & skips already-trained models on the same dataset)",
            value=True,
        )

        b1, b2 = st.columns([1, 1.6])
        save_env_clicked = b1.form_submit_button("Save Parameters to .env")
        train_bert_clicked = b2.form_submit_button("Save to .env & Train BERT Models", type="primary", disabled=not deps_ok)

    if save_env_clicked or train_bert_clicked:
        env_updates = {
            "dataset_file_name": in_ds_name.strip(),
            "dataset_file_path": in_ds_path.strip(),
            "transformer_models_dir": in_out_dir.strip(),
            "transformer_device": in_device,
            "transformer_train_mode": in_train_mode,
            "hf_cache_dir": in_hf_cache.strip(),
            "train_test_size": f"{in_test_size:.2f}",
            "random_seed": str(int(in_seed)),
            "default_threshold": f"{in_threshold:.2f}",
            "mindfulness_alpha": f"{in_alpha:.2f}",
            "transformer_epochs": str(int(in_epochs)),
            "transformer_batch_size": str(int(in_batch)),
            "transformer_grad_accum": str(int(in_accum)),
            "transformer_max_length": str(int(in_maxlen)),
            "transformer_lr": in_lr,
            "transformer_fp16": "true" if in_fp16 else "false",
            "transformer_grad_ckpt": "true" if in_grad_ckpt else "false",
            "sbert_mlp_epochs": str(int(in_sbert_ep)),
            "bert_checkpoint": in_bert_ck.strip(),
            "roberta_checkpoint": in_rob_ck.strip(),
            "deberta_checkpoint": in_deb_ck.strip(),
            "sbert_checkpoint": in_sbert_ck.strip(),
            "tune_thresholds": "true" if in_tune_thr else "false",
        }
        saved_env_path = update_env_vars(env_updates)
        active_cache = ensure_writable_hf_cache()
        st.success(f"Saved {len(env_updates)} parameters to `{saved_env_path}` (HF Cache: `{active_cache}`).")

        if train_bert_clicked:
            if not selected_t_keys:
                st.warning("Select at least one model to train.")
            else:
                progress_bar = st.progress(0.0, text="Initializing PyTorch training pipeline...")

                def _on_tr_progress(frac: float, msg: str):
                    progress_bar.progress(max(0.0, min(1.0, frac)), text=msg)

                try:
                    summary = train_all_transformers(
                        selected_keys=selected_t_keys,
                        progress_callback=_on_tr_progress,
                        resume_from_checkpoint=in_resume,
                    )
                    get_cached_transformer.clear()
                    trained_ok = [k for k in selected_t_keys if k in summary.get("models", {})]
                    st.success(
                        f"Finished training {len(trained_ok)}/{len(selected_t_keys)} BERT-family model(s) "
                        f"(mode: `{summary.get('train_mode', 'auto')}`) on {summary['train_size']} train / "
                        f"{summary['val_size']} val / {summary['test_size']} test rows! Open **3. Models** to compare them."
                    )
                    if summary.get("errors"):
                        for ek, emsg in summary["errors"].items():
                            st.warning(f"{TRANSFORMER_CATALOG.get(ek, {}).get('display_name', ek)} skipped/failed: {emsg}")
                    quick_rows = [
                        {
                            "Model": summary["models"][k]["model_name"],
                            "Checkpoint": summary["models"][k]["checkpoint"],
                            "Test Label Acc": summary["models"][k]["test"]["label_accuracy"],
                            "Test Macro F1": summary["models"][k]["test"]["macro_f1"],
                            "Test Subset Acc": summary["models"][k]["test"]["subset_accuracy"],
                            "Train Time (s)": summary["models"][k]["train_time_sec"],
                            "Latency (ms/sent)": summary["models"][k]["latency_ms_per_sentence"],
                        }
                        for k in selected_t_keys
                        if k in summary.get("models", {})
                    ]
                    _render_df(pd.DataFrame(quick_rows), hide_index=True)
                except Exception as exc:
                    st.error(f"Transformer training failed: {exc}")

    # Optional: Fast Classical Baselines (3-second CPU training)
    with st.expander("Optional: Train Fast Classical Baselines (TF-IDF + LogReg / SVM / Naive Bayes / Random Forest)"):
        st.caption("Trains in ~5 seconds on CPU if you want a non-neural baseline to compare against BERT.")
        if st.button("Train All 4 Fast Classical Baselines"):
            prog_cl = st.progress(0.0, text="Training classical baselines...")
            cl_summary = train_all_models(
                progress_callback=lambda d, t, m: prog_cl.progress(d / max(t, 1), text=m)
            )
            get_cached_classical.clear()
            st.success(f"Trained 4 classical baselines on {cl_summary['train_size']} rows.")

    with st.expander("View Current `.env` File Contents"):
        env_file = get_writable_env_path()
        st.code(env_file.read_text(encoding="utf-8"), language="bash")

# ==================================================================
# TAB 3: MODELS — VISUALIZATION & COMPARISON (SELECT ALL / INDIVIDUAL)
# ==================================================================
with tab3:
    st.subheader("Models Comparison & Visualizations")

    tr_metrics_path = get_transformer_metrics_path()
    tr_data = None
    cl_data = None
    stale_warnings: list[str] = []

    if tr_metrics_path.exists():
        try:
            raw_tr = json.loads(tr_metrics_path.read_text(encoding="utf-8"))
            if schema_matches_current(raw_tr.get("label_cols")) and raw_tr.get("models"):
                tr_data = raw_tr
            else:
                stale_warnings.append(
                    "Saved BERT metrics on disk belong to an older label schema. Retrain in **2. Train Models** to refresh."
                )
        except Exception:
            pass

    if ALL_MODELS_METRICS_PATH.exists():
        try:
            raw_cl = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
            if schema_matches_current(raw_cl.get("label_cols")) and raw_cl.get("models"):
                cl_data = raw_cl
            else:
                stale_warnings.append(
                    "Saved Classical ML baseline metrics on disk belong to an older label schema. Retrain in **2. Train Models** to refresh."
                )
        except Exception:
            pass

    for warn_msg in stale_warnings:
        st.warning(warn_msg)

    # Combine all schema-valid trained models (BERT-Family + Classical ML) for flexible selection
    combined_viz_models: dict[str, dict] = {}
    bert_viz_keys: list[str] = []
    classical_viz_keys: list[str] = []

    if tr_data is not None:
        for k, res in tr_data.get("models", {}).items():
            tagged = dict(res)
            tagged["_suite_tag"] = "BERT-Family"
            combined_viz_models[k] = tagged
            bert_viz_keys.append(k)

    if cl_data is not None:
        for k, res in cl_data.get("models", {}).items():
            tagged = dict(res)
            tagged["_suite_tag"] = "Classical ML"
            combined_viz_models[k] = tagged
            classical_viz_keys.append(k)

    if not combined_viz_models:
        st.info(
            "No trained model metrics found yet. Go to **2. Train Models** and train BERT-family "
            "models and/or Classical ML baselines to view visualizations here."
        )
    else:
        all_viz_keys = list(combined_viz_models.keys())

        # Quick preset selector (Select ALL / BERT-Family Only / Classical ML Only) + Individual multiselect
        preset_options = ["Select ALL"]
        if bert_viz_keys and classical_viz_keys:
            preset_options.extend(["All BERT-Family Models", "All Classical ML Models"])

        viz_preset = st.radio(
            "Quick Model Filter:",
            options=preset_options,
            horizontal=True,
            key="viz_model_preset_radio",
        )

        if viz_preset == "All BERT-Family Models":
            default_viz_keys = list(bert_viz_keys)
        elif viz_preset == "All Classical ML Models":
            default_viz_keys = list(classical_viz_keys)
        else:
            default_viz_keys = list(all_viz_keys)

        selected_viz_keys = st.multiselect(
            "Choose Trained Model(s) to Visualize (mix any BERT & Classical models or inspect individually):",
            options=all_viz_keys,
            default=default_viz_keys,
            format_func=lambda k: f"{combined_viz_models[k]['model_name']} ({combined_viz_models[k]['_suite_tag']})",
            key=f"viz_model_multiselect_{viz_preset}",
        )

        filtered_models = {k: combined_viz_models[k] for k in selected_viz_keys if k in combined_viz_models}

        # Build clean metadata caption & env params map for the selected suites
        meta_lines: list[str] = []
        env_map: dict = {}
        has_sel_bert = any(k in bert_viz_keys for k in filtered_models)
        has_sel_cl = any(k in classical_viz_keys for k in filtered_models)

        if has_sel_bert and tr_data is not None:
            b_parts = [
                f"**BERT-Family** trained: `{tr_data.get('trained_at', 'N/A')}`",
                f"Rows: `{tr_data.get('total_clean_rows', '-')}` (Train: {tr_data.get('train_size', '-')}, Val: {tr_data.get('val_size', '-')}, Test: {tr_data.get('test_size', '-')})",
            ]
            if tr_data.get("device"):
                b_parts.append(f"Hardware: `{tr_data['device']}`")
            meta_lines.append(" · ".join(b_parts))
            env_map["BERT-Family (.env)"] = tr_data.get("env_params", {})

        if has_sel_cl and cl_data is not None:
            c_parts = [
                f"**Classical ML** trained: `{cl_data.get('trained_at', 'N/A')}`",
                f"Rows: `{cl_data.get('total_clean_rows', '-')}` (Train: {cl_data.get('train_size', '-')}, Test: {cl_data.get('test_size', '-')})",
            ]
            meta_lines.append(" · ".join(c_parts))
            env_map["Classical ML (.env)"] = cl_data.get("env_params", {})

        if has_sel_bert and has_sel_cl:
            active_suite_title = f"Selected Models ({len(filtered_models)} BERT + Classical)"
        elif has_sel_bert:
            active_suite_title = f"Selected BERT-Family Models ({len(filtered_models)})"
        else:
            active_suite_title = f"Selected Classical ML Models ({len(filtered_models)})"

        render_model_comparison_section(
            filtered_models,
            suite_title=active_suite_title,
            meta_caption="  \n".join(meta_lines),
            env_params_map=env_map,
        )

# ==================================================================
# TAB 4: POWER BI EXPORT & IMPORT GUIDE
# ==================================================================
with tab4:
    st.subheader("Export Clean CSV Tables for Power BI")
    st.write(
        "Click below to generate flat, Power-BI-ready CSV files inside `python_app/powerbi_exports/`. "
        "All schema-verified BERT-family models (**BERT, RoBERTa, DeBERTa-v3, SBERT**) are automatically included in `pbi_model_metrics.csv`."
    )

    if st.button("Generate Power BI CSV Files", type="primary"):
        with st.spinner("Generating Power BI tables..."):
            exported_files = export_all_powerbi_tables()
        st.success(f"Generated {len(exported_files)} CSV files in `{EXPORT_DIR}`")

    existing_csvs = sorted(EXPORT_DIR.glob("*.csv")) if EXPORT_DIR.exists() else []
    if existing_csvs:
        for csv_file in existing_csvs:
            df_prev = pd.read_csv(csv_file)
            with st.expander(f"{csv_file.name} ({len(df_prev)} rows × {len(df_prev.columns)} cols)"):
                _render_df(df_prev.head(10), hide_index=True)
                st.download_button(
                    f"Download {csv_file.name}",
                    data=csv_file.read_bytes(),
                    file_name=csv_file.name,
                    mime="text/csv",
                    key=f"dl_{csv_file.name}",
                )

    st.divider()
    st.subheader("Quick Power BI Desktop Dashboard Guide")
    st.markdown(
        """
| Power BI Visual | CSV File to Load | Recommended Fields |
|---|---|---|
| **KPI Cards** (Avg Mindfulness Index, Avg Negative Score, Total Verses) | `pbi_dataset_predictions.csv` | `Average of Mindfulness_Index`, `Average of Negative_Score`, `Count of Verse_ID` |
| **10-Label Dimension Bar Chart** (Positive vs. Negative) | `pbi_dimension_summary.csv` | Axis: `Dimension` · Legend: `Category` · Values: `True_Positive_Verses` or `Avg_Predicted_Probability` |
| **Polarity Donut / Stacked Bar** | `pbi_dataset_predictions.csv` | Legend: `Polarity` · Values: `Count of Verse_ID` |
| **4-BERT Model Benchmark Clustered Bar (Train vs Test)** | `pbi_model_metrics.csv` | Axis: `Model` · Legend: `Split` · Filter `Suite = BERT-Family Transformer` · Values: `Macro_F1`, `Label_Accuracy`, `Subset_Accuracy` |
| **3-Author Gita Chapter Trends (Line Chart)** | `pbi_gita_3authors.csv` *(after Notebook 03)* | Axis: `chapter` · Legend: `author` · Values: `Average of mindfulness_index` |
"""
    )
