"""
Bhagavad Gita Mindfulness Analyzer — Simple College Project Streamlit UI
------------------------------------------------------------------------
Clean, easy-to-explain 3-tab Streamlit web interface:
  Tab 1: Live Sentence Analysis (Input -> 10 Dimensions + Mindfulness Index + Charts)
  Tab 2: Model Evaluation & Saved Figures
  Tab 3: Power BI Export (1-click CSV export + Power BI Desktop guide)

Run:
    streamlit run python_app/app.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import ACTIVE_ENV_FILE, DATASET_FILE_NAME, DEFAULT_THRESHOLD, LABEL_COLS
from export_for_powerbi import EXPORT_DIR, export_all_powerbi_tables
from predict_utils import (
    NOTEBOOK_ARTIFACTS_DIR,
    SIMPLE_METRICS_PATH,
    list_available_notebook_models,
    load_simple_model,
    predict_with_notebook_transformer,
    predict_with_simple_model,
)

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
def get_simple_bundle():
    return load_simple_model()


def plot_horizontal_bars(probs: dict[str, float], threshold: float):
    """Simple horizontal bar chart of the 10 mindfulness probabilities."""
    items = sorted(probs.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#2b5c8f" if v >= threshold else "#cbd5e1" for v in values]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(labels, values, color=colors)
    ax.axvline(threshold, color="#c2413a", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:.2f})")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Predicted Probability")
    ax.set_title("10 Mindfulness Dimension Scores", fontweight="bold")
    for idx, v in enumerate(values):
        ax.text(v + 0.02, idx, f"{v:.2f}", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_radar_chart(probs: dict[str, float]):
    """Clean 10-axis radar chart for the input sentence."""
    vals = [probs[c] for c in LABEL_COLS]
    vals += vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(LABEL_COLS), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw={"polar": True})
    ax.plot(angles, vals, linewidth=2, color="#2b5c8f")
    ax.fill(angles, vals, color="#2b5c8f", alpha=0.18)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(LABEL_COLS, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("Mindfulness Profile Radar", fontweight="bold", pad=14)
    plt.tight_layout()
    return fig


# ------------------------------------------------------------------
# Header & Sidebar Settings
# ------------------------------------------------------------------
st.title("Bhagavad Gita Mindfulness Analyzer")
st.caption("Simple multi-label NLP interface for sentence analysis, visualization, and Power BI export.")

notebook_models = list_available_notebook_models()
model_options = ["Simple Baseline (TF-IDF + LogisticReg)"] + [
    f"Transformer ({m.upper()} from Notebook 02)" for m in notebook_models
]

with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("Model", model_options)
    threshold = st.slider(
        "Prediction Threshold",
        min_value=0.30,
        max_value=0.70,
        value=float(DEFAULT_THRESHOLD),
        step=0.05,
    )
    st.divider()
    st.caption(f"Dataset (.env): `{DATASET_FILE_NAME}`")
    if ACTIVE_ENV_FILE is not None:
        st.caption(f"Config loaded: `{ACTIVE_ENV_FILE.name}`")
    st.markdown(
        "**How it works:**\n"
        "1. Enter any sentence or Gita verse.\n"
        "2. The model predicts 10 mindfulness values.\n"
        "3. Export CSVs in Tab 3 to build Power BI dashboards."
    )

# Session history so user can export their own tested sentences to Power BI
if "history" not in st.session_state:
    st.session_state["history"] = []

tab1, tab2, tab3 = st.tabs(["1. Analyze Sentence", "2. Model Results", "3. Power BI Export"])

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
            if selected_model.startswith("Simple Baseline"):
                bundle = get_simple_bundle()
                result = predict_with_simple_model(sentence.strip(), bundle, threshold=threshold)
            else:
                run_key = selected_model.split("(")[1].split(" ")[0].lower()
                result = predict_with_notebook_transformer(sentence.strip(), run_key)

            # Save to session log for easy Power BI download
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

            # Top KPI Row
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mindfulness Index", f"{result['mindfulness_index']:.1f} / 100")
            c2.metric("Top Dimension", result["top_label"])
            c3.metric("Sentiment Polarity", f"{result['polarity']} ({result['vader_compound']:+.2f})")
            c4.metric("Active Values", str(len(result["active_labels"])))

            if result["active_labels"]:
                st.success("**Detected Mindfulness Values:** " + "  |  ".join(result["active_labels"]))
            else:
                st.info("No dimension exceeded the threshold. Try lowering the threshold in the sidebar.")

            # Side-by-side Bar + Radar Visualizations
            col_left, col_right = st.columns([1.2, 1.0])
            with col_left:
                st.pyplot(plot_horizontal_bars(result["probabilities"], threshold))
            with col_right:
                st.pyplot(plot_radar_chart(result["probabilities"]))

            # Simple Word-Level Explainability Table
            if result["top_words"]:
                st.subheader(f"Top Influential Words for '{result['top_label']}'")
                words_df = pd.DataFrame(result["top_words"], columns=["Word / Phrase", "Weight Contribution"])
                st.dataframe(words_df, use_container_width=True, hide_index=True)

    # Show session history & 1-click CSV download
    if st.session_state["history"]:
        st.divider()
        st.subheader("Analyzed Sentences History (Current Session)")
        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist_df[["Sentence", "Mindfulness_Index", "Polarity", "Top_Dimension", "Predicted_Labels"]], use_container_width=True, hide_index=True)
        st.download_button(
            "Download Session History as CSV (for Power BI)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="custom_analyzed_sentences.csv",
            mime="text/csv",
        )

# ==================================================================
# TAB 2: MODEL EVALUATION & SAVED NOTEBOOK FIGURES
# ==================================================================
with tab2:
    st.subheader("Model Evaluation Summary")

    nb_metrics_path = NOTEBOOK_ARTIFACTS_DIR / "metrics" / "metrics_summary.json"
    rows = []

    if SIMPLE_METRICS_PATH.exists():
        sm = json.loads(SIMPLE_METRICS_PATH.read_text(encoding="utf-8"))
        for split in ["train", "test"]:
            m = sm[split]
            rows.append({
                "Model": "TF-IDF + LogisticReg",
                "Split": split.capitalize(),
                "Subset Acc": m["subset_accuracy"],
                "Label Acc": m["label_accuracy"],
                "Macro P": m["macro_precision"],
                "Macro R": m["macro_recall"],
                "Macro F1": m["macro_f1"],
                "Hamming Loss": m["hamming_loss"],
            })

    if nb_metrics_path.exists():
        nb_data = json.loads(nb_metrics_path.read_text(encoding="utf-8"))
        for _, res in nb_data.get("models", {}).items():
            for split in ["train", "test"]:
                m = res[split]
                rows.append({
                    "Model": res["model"],
                    "Split": split.capitalize(),
                    "Subset Acc": m["subset_accuracy"],
                    "Label Acc": m["label_accuracy"],
                    "Macro P": m["macro_precision"],
                    "Macro R": m["macro_recall"],
                    "Macro F1": m["macro_f1"],
                    "Hamming Loss": m["hamming_loss"],
                })

    if rows:
        metrics_df = pd.DataFrame(rows)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        # Quick Test Macro-F1 & Label Accuracy Comparison Bar Chart
        test_only = metrics_df[metrics_df["Split"] == "Test"]
        if not test_only.empty:
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            x = np.arange(len(test_only))
            w = 0.34
            ax.bar(x - w / 2, test_only["Label Acc"], width=w, label="Label Accuracy", color="#2b5c8f")
            ax.bar(x + w / 2, test_only["Macro F1"], width=w, label="Macro F1", color="#4f8a6e")
            ax.set_xticks(x)
            ax.set_xticklabels(test_only["Model"], rotation=12)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Test Score")
            ax.set_title("Test Set Performance Comparison", fontweight="bold")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
    else:
        st.info("Run `python python_app/train_simple.py` first to generate baseline metrics.")

    # Automatically show any Figures 1-5 exported by the notebooks
    figures_dir = NOTEBOOK_ARTIFACTS_DIR / "figures"
    if figures_dir.exists():
        pngs = sorted(figures_dir.glob("*.png"))
        if pngs:
            st.divider()
            st.subheader("Saved Figures from Notebooks (Figs 1–5)")
            for img_path in pngs:
                st.image(str(img_path), caption=img_path.name, use_container_width=True)

# ==================================================================
# TAB 3: POWER BI EXPORT & IMPORT GUIDE
# ==================================================================
with tab3:
    st.subheader("Export Clean CSV Tables for Power BI")
    st.write(
        "Click below to generate flat, Power-BI-ready CSV files inside `python_app/powerbi_exports/`. "
        "You can load them directly into **Power BI Desktop** using **Get Data → Text/CSV**."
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
| **Model Benchmark Clustered Bar (Train vs Test)** | `pbi_model_metrics.csv` | Axis: `Model` · Legend: `Split` · Values: `Macro_F1`, `Label_Accuracy` |
| **3-Author Gita Chapter Trends (Line Chart)** | `pbi_gita_3authors.csv` *(after Notebook 03)* | Axis: `chapter` · Legend: `author` · Values: `Average of mindfulness_index` |
"""
    )
