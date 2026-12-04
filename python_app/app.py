"""
Bhagavad Gita Mindfulness Analyzer — Simple College Project Streamlit UI
------------------------------------------------------------------------
Clean, easy-to-explain 4-tab Streamlit web interface:
  Tab 1: Analyze Sentence  (Input -> 10 Dimensions + Mindfulness Index + Charts)
  Tab 2: Train Models      (Configure training params -> save to `.env` -> Train & Test 4 models)
  Tab 3: Models            (Compare all 4 trained models: scores, charts, heatmap & differences)
  Tab 4: Power BI Export   (1-click CSV export + Power BI Desktop guide)

Run:
    streamlit run python_app/app.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    ACTIVE_ENV_FILE,
    LABEL_COLS,
    find_dataset_csv,
    get_training_params,
    get_writable_env_path,
    update_env_vars,
)
from export_for_powerbi import EXPORT_DIR, export_all_powerbi_tables
from predict_utils import (
    ALL_MODELS_METRICS_PATH,
    NOTEBOOK_ARTIFACTS_DIR,
    list_available_notebook_models,
    list_trained_local_models,
    load_trained_model,
    predict_with_notebook_transformer,
    predict_with_simple_model,
)
from train_simple import MODEL_CATALOG, train_all_models

# ------------------------------------------------------------------
# Page Config & Sample Sentences
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Bhagavad Gita Mindfulness Analyzer",
    layout="wide",
)

SAMPLE_SENTENCES = {
    "Custom input...": "",
    "Gita 2.47 (Karma Yoga)": "You have the right to perform your prescribed duty, but you are not entitled to the fruits of action.",
    "Equanimity & Devotion": "Even when the sudden market crash wiped out years of savings, he remained steady as a lamp in a windless room, trusting that life unfolds with a deeper wisdom.",
    "Meditation & Self Awareness": "As she focused steadily on her breath, she caught the subtle flicker of pride rising in her chest and let it pass without judgment.",
    "Righteous Action & Purity": "He refused the lucrative bribe without hesitation, choosing to uphold his moral duty while keeping his conscience spotless.",
    "Knowledge & Divine Consciousness": "Through patient self-inquiry, she pierced the illusion of the separate ego and awakened to the timeless unity underlying all existence.",
}


@st.cache_resource
def get_cached_local_model(model_key: str):
    return load_trained_model(model_key)


# ------------------------------------------------------------------
# Simple Matplotlib Chart Helpers
# ------------------------------------------------------------------
def plot_horizontal_bars(probs: dict[str, float], threshold: float):
    items = sorted(probs.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#2b5c8f" if v >= threshold else "#cbd5e1" for v in values]

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.barh(labels, values, color=colors)
    ax.axvline(threshold, color="#c2413a", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:.2f})")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Predicted Probability")
    ax.set_title("10 Mindfulness Dimension Scores", fontweight="bold")
    for idx, v in enumerate(values):
        ax.text(v + 0.02, idx, f"{v:.2f}", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_radar_chart(probs: dict[str, float]):
    vals = [probs[c] for c in LABEL_COLS]
    vals += vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(LABEL_COLS), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.8, 5.2), subplot_kw={"polar": True})
    ax.plot(angles, vals, linewidth=2, color="#2b5c8f")
    ax.fill(angles, vals, color="#2b5c8f", alpha=0.18)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(LABEL_COLS, fontsize=8)
    ax.tick_params(axis="x", pad=10)
    ax.set_ylim(0, 1.0)
    ax.set_title("Mindfulness Profile Radar", fontweight="bold", pad=18)
    plt.tight_layout()
    return fig


def plot_4model_benchmark(models_dict: dict):
    metrics_spec = [
        ("subset_accuracy", "Subset Acc"),
        ("label_accuracy", "Label Acc"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
    ]
    palette = ["#2b5c8f", "#2e7d5b", "#d97736", "#7c3aed"]
    keys = list(models_dict.keys())
    x = np.arange(len(metrics_spec))
    width = 0.76 / max(len(keys), 1)

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for i, key in enumerate(keys):
        res = models_dict[key]
        vals = [res["test"][m] for m, _ in metrics_spec]
        offset = (i - (len(keys) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=res["model_name"], color=palette[i % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_spec])
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Test Set Score")
    ax.set_title("4-Model Performance Comparison (Test Split)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_train_vs_test_gap(models_dict: dict):
    names = [res["model_name"] for res in models_dict.values()]
    train_f1 = [res["train"]["macro_f1"] for res in models_dict.values()]
    test_f1 = [res["test"]["macro_f1"] for res in models_dict.values()]
    x = np.arange(len(names))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    b1 = ax.bar(x - w / 2, train_f1, width=w, label="Train Macro-F1", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, test_f1, width=w, label="Test Macro-F1", color="#d97736")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Train vs. Test Generalization (Overfitting Check)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def plot_per_dimension_heatmap(models_dict: dict):
    model_names = [res["model_name"] for res in models_dict.values()]
    matrix = np.array(
        [[res["test"]["per_class_f1"].get(dim, 0.0) for dim in LABEL_COLS] for res in models_dict.values()],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(11.0, 3.9))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_xticks(np.arange(len(LABEL_COLS)))
    ax.set_xticklabels(LABEL_COLS, rotation=28, ha="right", fontsize=8.5)
    ax.set_title("Per-Dimension Test F1 Score Across All 4 Models", fontweight="bold", pad=10)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            txt_color = "white" if val >= 0.62 else "#111827"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)

    fig.colorbar(im, ax=ax, shrink=0.85, label="Test F1")
    plt.tight_layout()
    return fig


# ------------------------------------------------------------------
# Header & Sidebar Settings
# ------------------------------------------------------------------
live_params = get_training_params()

st.title("Bhagavad Gita Mindfulness Analyzer")
st.caption("Simple multi-label NLP interface for training models, comparing 4 algorithms, analyzing sentences, and exporting to Power BI.")

trained_local_models = list_trained_local_models()
local_label_to_key = {f"{name} (Local)": key for key, name in trained_local_models}
if not local_label_to_key:
    local_label_to_key = {"Logistic Regression (Auto-Train)": "logistic_regression"}

notebook_models = list_available_notebook_models()
model_options = list(local_label_to_key.keys()) + [
    f"Transformer ({m.upper()} from Notebook 02)" for m in notebook_models
]

with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("Active Model (for Tab 1)", model_options)
    threshold = st.slider(
        "Prediction Threshold",
        min_value=0.30,
        max_value=0.70,
        value=float(live_params["default_threshold"]),
        step=0.05,
    )
    st.divider()
    st.caption(f"Dataset (.env): `{live_params['dataset_file_name']}`")
    if ACTIVE_ENV_FILE is not None:
        st.caption(f"Config loaded: `{ACTIVE_ENV_FILE.name}`")
    st.markdown(
        "**Workflow:**\n"
        "1. **Analyze Sentence** with any trained model.\n"
        "2. **Train Models** with custom `.env` parameters.\n"
        "3. **Models** to compare all 4 models side-by-side.\n"
        "4. **Power BI Export** for CSV dashboards."
    )

if "history" not in st.session_state:
    st.session_state["history"] = []

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Analyze Sentence",
    "2. Train Models",
    "3. Models",
    "4. Power BI Export",
])

# ==================================================================
# TAB 1: LIVE SENTENCE INPUT & VISUALIZATION
# ==================================================================
with tab1:
    sample_choice = st.selectbox("Pick a sample sentence (or choose Custom input):", list(SAMPLE_SENTENCES.keys()))
    default_text = SAMPLE_SENTENCES[sample_choice]

    sentence = st.text_area(
        "Enter a sentence or Bhagavad Gita verse:",
        value=default_text,
        height=100,
        placeholder="Type or paste a sentence here...",
    )

    if st.button("Analyze Sentence", type="primary"):
        if not sentence.strip():
            st.warning("Please enter a sentence first.")
        else:
            if selected_model in local_label_to_key:
                model_key = local_label_to_key[selected_model]
                bundle = get_cached_local_model(model_key)
                result = predict_with_simple_model(sentence.strip(), bundle, threshold=threshold)
            else:
                run_key = selected_model.split("(")[1].split(" ")[0].lower()
                result = predict_with_notebook_transformer(sentence.strip(), run_key)

            log_row = {
                "Sentence": result["sentence"],
                "Model": result["model_used"],
                "Mindfulness_Index": result["mindfulness_index"],
                "Polarity": result["polarity"],
                "Top_Dimension": result["top_label"],
                "Predicted_Labels": ", ".join(result["active_labels"]) or "None",
                **{f"Prob_{k}": v for k, v in result["probabilities"].items()},
            }
            st.session_state["history"].append(log_row)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mindfulness Index", f"{result['mindfulness_index']:.1f} / 100")
            c2.metric("Top Dimension", result["top_label"])
            c3.metric("Sentiment Polarity", f"{result['polarity']} ({result['vader_compound']:+.2f})")
            c4.metric("Active Values", str(len(result["active_labels"])))

            if result["active_labels"]:
                st.success(f"**Detected Mindfulness Values ({result['model_used']}):** " + "  |  ".join(result["active_labels"]))
            else:
                st.info("No dimension exceeded the threshold. Try lowering the threshold in the sidebar.")

            col_left, col_right = st.columns([1.2, 1.0])
            with col_left:
                st.pyplot(plot_horizontal_bars(result["probabilities"], threshold))
            with col_right:
                st.pyplot(plot_radar_chart(result["probabilities"]))

            if result["top_words"]:
                st.subheader(f"Top Influential Words for '{result['top_label']}'")
                words_df = pd.DataFrame(result["top_words"], columns=["Word / Phrase", "Weight Contribution"])
                st.dataframe(words_df, use_container_width=True, hide_index=True)

    if st.session_state["history"]:
        st.divider()
        st.subheader("Analyzed Sentences History (Current Session)")
        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(
            hist_df[["Sentence", "Model", "Mindfulness_Index", "Polarity", "Top_Dimension", "Predicted_Labels"]],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Session History as CSV (for Power BI)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="custom_analyzed_sentences.csv",
            mime="text/csv",
        )

# ==================================================================
# TAB 2: TRAIN MODELS (WRITES TRAINING PARAMS TO `.env` & TRAINS)
# ==================================================================
with tab2:
    st.subheader("Train & Test All 4 Models (Parameters Saved to `.env`)")
    st.write(
        "Adjust the training parameters below. Clicking **Save to .env & Train Models** writes your values "
        "directly into the project's `.env` file and runs training + test evaluation using those exact `.env` settings."
    )

    try:
        resolved_csv = find_dataset_csv()
        st.info(f"Active Dataset Detected: `{resolved_csv}`")
    except FileNotFoundError as exc:
        st.error(str(exc))

    with st.form("train_env_form"):
        st.markdown("#### 1. Dataset & Train/Test Split (`.env`)")
        col_a, col_b, col_c = st.columns(3)
        in_ds_name = col_a.text_input("dataset_file_name", value=live_params["dataset_file_name"])
        in_ds_path = col_b.text_input("dataset_file_path", value=live_params["dataset_file_path"])
        in_test_size = col_c.slider(
            "train_test_size (Test Fraction)",
            min_value=0.10,
            max_value=0.40,
            value=float(live_params["train_test_size"]),
            step=0.05,
        )

        col_d, col_e, col_f = st.columns(3)
        in_seed = col_d.number_input("random_seed", min_value=0, max_value=9999, value=int(live_params["random_seed"]), step=1)
        in_threshold = col_e.slider(
            "default_threshold (Evaluation Cutoff)",
            min_value=0.30,
            max_value=0.70,
            value=float(live_params["default_threshold"]),
            step=0.05,
        )
        in_class_weight = col_f.selectbox(
            "class_weight_mode",
            options=["balanced", "none"],
            index=0 if live_params["class_weight_mode"] == "balanced" else 1,
        )

        st.markdown("#### 2. Text Feature Extraction (TF-IDF in `.env`)")
        col_t1, col_t2 = st.columns(2)
        in_max_feat = col_t1.slider(
            "tfidf_max_features",
            min_value=1000,
            max_value=10000,
            value=int(live_params["tfidf_max_features"]),
            step=500,
        )
        in_ngram = col_t2.selectbox(
            "tfidf_ngram_max (1 = unigrams, 2 = unigrams + bigrams)",
            options=[1, 2],
            index=0 if int(live_params["tfidf_ngram_max"]) == 1 else 1,
        )

        st.markdown("#### 3. Per-Model Hyperparameters (`.env`)")
        m1, m2, m3, m4 = st.columns(4)
        in_logreg_c = m1.number_input(
            "logreg_c (Logistic Reg C)",
            min_value=0.1,
            max_value=20.0,
            value=float(live_params["logreg_c"]),
            step=0.5,
        )
        in_svm_c = m2.number_input(
            "svm_c (Linear SVM C)",
            min_value=0.1,
            max_value=20.0,
            value=float(live_params["svm_c"]),
            step=0.5,
        )
        in_nb_alpha = m3.number_input(
            "nb_alpha (Naive Bayes alpha)",
            min_value=0.1,
            max_value=5.0,
            value=float(live_params["nb_alpha"]),
            step=0.1,
        )
        in_rf_trees = m4.number_input(
            "rf_n_estimators (RF Trees)",
            min_value=20,
            max_value=300,
            value=int(live_params["rf_n_estimators"]),
            step=20,
        )
        in_rf_depth = m4.number_input(
            "rf_max_depth (0 = unlimited)",
            min_value=0,
            max_value=60,
            value=int(live_params["rf_max_depth"]),
            step=5,
        )

        st.markdown("#### 4. Select Models to Train")
        all_keys = list(MODEL_CATALOG.keys())
        selected_keys = st.multiselect(
            "Choose which models to train & test:",
            options=all_keys,
            default=all_keys,
            format_func=lambda k: f"{MODEL_CATALOG[k]['display_name']} — {MODEL_CATALOG[k]['family']}",
        )

        btn_col1, btn_col2 = st.columns([1, 1.5])
        save_only_clicked = btn_col1.form_submit_button("Save Parameters to .env")
        train_clicked = btn_col2.form_submit_button("Save to .env & Train Models", type="primary")

    if save_only_clicked or train_clicked:
        env_updates = {
            "dataset_file_name": in_ds_name.strip(),
            "dataset_file_path": in_ds_path.strip(),
            "random_seed": str(int(in_seed)),
            "default_threshold": f"{in_threshold:.2f}",
            "train_test_size": f"{in_test_size:.2f}",
            "tfidf_max_features": str(int(in_max_feat)),
            "tfidf_ngram_max": str(int(in_ngram)),
            "class_weight_mode": in_class_weight,
            "logreg_c": f"{in_logreg_c:.2f}",
            "svm_c": f"{in_svm_c:.2f}",
            "nb_alpha": f"{in_nb_alpha:.2f}",
            "rf_n_estimators": str(int(in_rf_trees)),
            "rf_max_depth": str(int(in_rf_depth)),
        }
        saved_env_path = update_env_vars(env_updates)
        st.success(f"Saved {len(env_updates)} training parameters to `{saved_env_path}`.")

        if train_clicked:
            if not selected_keys:
                st.warning("Please select at least one model to train.")
            else:
                progress_bar = st.progress(0.0, text="Starting training...")

                def _on_progress(done: int, total: int, msg: str):
                    progress_bar.progress(done / max(total, 1), text=msg)

                try:
                    summary = train_all_models(selected_keys=selected_keys, progress_callback=_on_progress)
                    # Clear cached models so Tab 1 immediately uses the newly trained `.pkl` files
                    get_cached_local_model.clear()
                    st.success(
                        f"Trained {len(selected_keys)} model(s) on {summary['train_size']} train rows and "
                        f"evaluated on {summary['test_size']} test rows! Open the **3. Models** tab to compare them."
                    )

                    quick_rows = []
                    for k in selected_keys:
                        r = summary["models"][k]
                        quick_rows.append({
                            "Model": r["model_name"],
                            "Test Label Acc": r["test"]["label_accuracy"],
                            "Test Macro F1": r["test"]["macro_f1"],
                            "Test Subset Acc": r["test"]["subset_accuracy"],
                            "Hamming Loss": r["test"]["hamming_loss"],
                            "Train Time (s)": r["train_time_sec"],
                        })
                    st.dataframe(pd.DataFrame(quick_rows), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    with st.expander("View Current `.env` File Contents"):
        env_file = get_writable_env_path()
        st.code(env_file.read_text(encoding="utf-8"), language="bash")

# ==================================================================
# TAB 3: MODELS — 4-MODEL SCORING, PERFORMANCE & DIFFERENCES
# ==================================================================
with tab3:
    st.subheader("4-Model Benchmark Comparison & Differences")

    if not ALL_MODELS_METRICS_PATH.exists():
        st.info(
            "No 4-model benchmark results found yet. Go to **2. Train Models** and click "
            "**Save to .env & Train Models** (or run `python python_app/train_simple.py`)."
        )
    else:
        all_data = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
        models_dict = all_data.get("models", {})

        if not models_dict:
            st.warning("Metrics file is empty. Please retrain in Tab 2.")
        else:
            st.caption(
                f"Last trained: **{all_data.get('trained_at', 'N/A')}**  |  "
                f"Dataset rows: **{all_data.get('total_clean_rows', '-')}** "
                f"(Train: {all_data.get('train_size', '-')}, Test: {all_data.get('test_size', '-')})  |  "
                f"Threshold: **{all_data.get('env_params', {}).get('default_threshold', 0.50)}**"
            )

            # Top 4 Highlight Cards
            best_f1 = max(models_dict.values(), key=lambda r: r["test"]["macro_f1"])
            best_acc = max(models_dict.values(), key=lambda r: r["test"]["label_accuracy"])
            best_sub = max(models_dict.values(), key=lambda r: r["test"]["subset_accuracy"])
            fastest = min(models_dict.values(), key=lambda r: r["latency_ms_per_sentence"])

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Best Macro-F1", f"{best_f1['test']['macro_f1']:.4f}", best_f1["model_name"])
            k2.metric("Best Label Accuracy", f"{best_acc['test']['label_accuracy']:.4f}", best_acc["model_name"])
            k3.metric("Best Subset Accuracy", f"{best_sub['test']['subset_accuracy']:.4f}", best_sub["model_name"])
            k4.metric("Fastest Inference", f"{fastest['latency_ms_per_sentence']:.3f} ms/sent", fastest["model_name"])

            # Full Scoring Parameters Table
            st.markdown("#### Scoring Parameters Across All 4 Models")
            split_filter = st.radio(
                "View Split:",
                options=["Test Only", "Train vs. Test", "Train Only"],
                horizontal=True,
            )

            table_rows = []
            splits_to_show = ["test"] if split_filter == "Test Only" else (["train"] if split_filter == "Train Only" else ["train", "test"])
            for res in models_dict.values():
                for sp in splits_to_show:
                    m = res[sp]
                    table_rows.append({
                        "Model": res["model_name"],
                        "Family": res.get("family", ""),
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
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # Side-by-side Performance & Overfitting Charts
            chart_left, chart_right = st.columns([1.35, 1.0])
            with chart_left:
                st.pyplot(plot_4model_benchmark(models_dict))
            with chart_right:
                st.pyplot(plot_train_vs_test_gap(models_dict))

            # Per-Dimension F1 Heatmap
            st.markdown("#### Per-Dimension F1 Breakdown (Where Each Model Differs)")
            st.pyplot(plot_per_dimension_heatmap(models_dict))

            # Overall Difference Summary (Auto-generated from trained dataset results)
            st.markdown("#### Overall Difference Between the 4 Models (Based on Your Dataset)")
            sorted_by_f1 = sorted(models_dict.values(), key=lambda r: r["test"]["macro_f1"], reverse=True)
            top_m = sorted_by_f1[0]
            low_m = sorted_by_f1[-1]
            f1_spread = (top_m["test"]["macro_f1"] - low_m["test"]["macro_f1"]) * 100.0

            # Compute Train - Test overfitting gap per model
            gaps = [
                (res["model_name"], round(res["train"]["macro_f1"] - res["test"]["macro_f1"], 4))
                for res in models_dict.values()
            ]
            most_overfit = max(gaps, key=lambda x: x[1])
            best_generalizer = min(gaps, key=lambda x: abs(x[1]))

            # Per-dimension winners
            dim_winners = {res["model_name"]: [] for res in models_dict.values()}
            for dim in LABEL_COLS:
                winner = max(models_dict.values(), key=lambda r: r["test"]["per_class_f1"].get(dim, 0.0))
                dim_winners[winner["model_name"]].append(dim)

            summary_bullets = [
                f"**Overall F1 Leader:** **{top_m['model_name']}** achieved the highest Test Macro-F1 (**{top_m['test']['macro_f1']:.4f}**) and Label Accuracy (**{top_m['test']['label_accuracy']:.4f}**), outperforming **{low_m['model_name']}** (**{low_m['test']['macro_f1']:.4f}**) by **{f1_spread:.2f} percentage points**.",
                f"**Generalization vs. Overfitting:** **{best_generalizer[0]}** showed the smallest Train–Test Macro-F1 gap (**{best_generalizer[1]:+.4f}**), while **{most_overfit[0]}** had the largest gap (**{most_overfit[1]:+.4f}**), indicating stronger memorization of training phrases.",
                f"**Speed Trade-Off:** **{fastest['model_name']}** was fastest at inference (**{fastest['latency_ms_per_sentence']:.3f} ms/sentence**, trained in **{fastest['train_time_sec']:.2f}s**).",
            ]
            for bullet in summary_bullets:
                st.markdown(f"- {bullet}")

            # Compact Model Cards explaining each model's role & dimensions won
            card_cols = st.columns(len(models_dict))
            for col, res in zip(card_cols, models_dict.values()):
                gap_val = res["train"]["macro_f1"] - res["test"]["macro_f1"]
                won_list = dim_winners.get(res["model_name"], [])
                with col:
                    st.markdown(f"**{res['model_name']}**")
                    st.caption(res.get("family", ""))
                    st.write(res.get("short_desc", ""))
                    st.caption(
                        f"Test F1: `{res['test']['macro_f1']:.3f}` · "
                        f"Train–Test Gap: `{gap_val:+.3f}` · "
                        f"Dims Won: `{len(won_list)}/10`"
                    )
                    if won_list:
                        st.caption("Strongest on: " + ", ".join(won_list[:4]) + ("..." if len(won_list) > 4 else ""))

            with st.expander("`.env` Parameters Used for This Training Run"):
                st.json(all_data.get("env_params", {}))

    # Optional: Also display Notebook 02 Transformer Benchmarks & Figures if available
    nb_metrics_path = NOTEBOOK_ARTIFACTS_DIR / "metrics" / "metrics_summary.json"
    figures_dir = NOTEBOOK_ARTIFACTS_DIR / "figures"
    if nb_metrics_path.exists() or (figures_dir.exists() and list(figures_dir.glob("*.png"))):
        st.divider()
        with st.expander("Notebook 02/03 Transformer Results & Saved Figures (BERT / RoBERTa / DeBERTa / SBERT)"):
            if nb_metrics_path.exists():
                nb_data = json.loads(nb_metrics_path.read_text(encoding="utf-8"))
                nb_rows = []
                for _, res in nb_data.get("models", {}).items():
                    for sp in ["train", "test"]:
                        m = res[sp]
                        nb_rows.append({
                            "Model": res["model"],
                            "Split": sp.capitalize(),
                            "Subset Acc": m["subset_accuracy"],
                            "Label Acc": m["label_accuracy"],
                            "Macro P": m["macro_precision"],
                            "Macro R": m["macro_recall"],
                            "Macro F1": m["macro_f1"],
                            "Hamming Loss": m["hamming_loss"],
                        })
                st.dataframe(pd.DataFrame(nb_rows), use_container_width=True, hide_index=True)

            if figures_dir.exists():
                for img_path in sorted(figures_dir.glob("*.png")):
                    st.image(str(img_path), caption=img_path.name, use_container_width=True)

# ==================================================================
# TAB 4: POWER BI EXPORT & IMPORT GUIDE
# ==================================================================
with tab4:
    st.subheader("Export Clean CSV Tables for Power BI")
    st.write(
        "Click below to generate flat, Power-BI-ready CSV files inside `python_app/powerbi_exports/`. "
        "All 4 trained models' scores are automatically included in `pbi_model_metrics.csv`."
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
                st.dataframe(df_prev.head(10), use_container_width=True, hide_index=True)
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
| **KPI Cards** (Avg Mindfulness Index, Total Sentences) | `pbi_dataset_predictions.csv` | `Average of Mindfulness_Index`, `Count of Sentence_ID` |
| **Mindfulness Dimension Bar Chart** | `pbi_dimension_summary.csv` | Axis: `Dimension` · Values: `True_Positive_Sentences` or `Avg_Predicted_Probability` |
| **Polarity Donut / Stacked Bar** | `pbi_dataset_predictions.csv` | Legend: `Polarity` · Values: `Count of Sentence_ID` |
| **4-Model Benchmark Clustered Bar (Train vs Test)** | `pbi_model_metrics.csv` | Axis: `Model` · Legend: `Split` · Values: `Macro_F1`, `Label_Accuracy`, `Subset_Accuracy` |
| **3-Author Gita Chapter Trends (Line Chart)** | `pbi_gita_3authors.csv` *(after Notebook 03)* | Axis: `chapter` · Legend: `author` · Values: `Average of mindfulness_index` |
"""
    )
