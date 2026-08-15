"""
Dry Bean Classifier - Streamlit App
------------------------------------
Interactive demo for the BITS Pilani M.Tech ML Assignment 2.

Lets a user upload a CSV of test data (features + true "Class" label),
pick one of 5 pre-trained classification models (or compare all of them),
and see predictions, evaluation metrics, a confusion matrix, and a
classification report -- all computed live on the uploaded data.

Run locally:
    streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------------------------------
# Config / constants
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = ROOT_DIR / "model" / "saved_models"
METRICS_PATH = ROOT_DIR / "model" / "metrics.json"
DEFAULT_TEST_DATA = ROOT_DIR / "test_data.csv"
TARGET_COL = "Class"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest_ensemble.pkl",
}

# Categorical palette (fixed order, from the design system's default theme)
CATEGORICAL_COLORS = {
    "Logistic Regression": "#2a78d6",   # blue
    "Decision Tree": "#eb6834",         # orange
    "kNN": "#1baf7a",                   # aqua
    "Naive Bayes": "#eda100",           # yellow
    "Random Forest (Ensemble)": "#e87ba4",  # magenta
}

# Sequential blue ramp for the confusion-matrix heatmap
BLUE_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_sequential", ["#fcfcfb", "#9ec5f4", "#3987e5", "#184f95"]
)

st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🫘",
    layout="wide",
)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open(SAVED_MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(SAVED_MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open(SAVED_MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    models = {}
    for name, filename in MODEL_FILES.items():
        with open(SAVED_MODELS_DIR / filename, "rb") as f:
            models[name] = pickle.load(f)

    with open(METRICS_PATH) as f:
        held_out_metrics = json.load(f)

    return scaler, label_encoder, feature_cols, models, held_out_metrics


def compute_metrics(y_true_enc, y_pred_enc, y_proba, n_classes):
    if n_classes == 2:
        auc = roc_auc_score(y_true_enc, y_proba[:, 1])
    else:
        try:
            auc = roc_auc_score(
                y_true_enc, y_proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            auc = np.nan
    return {
        "accuracy": accuracy_score(y_true_enc, y_pred_enc),
        "auc": auc,
        "precision": precision_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0),
        "recall": recall_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0),
        "f1": f1_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true_enc, y_pred_enc),
    }


def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap=BLUE_SEQUENTIAL)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "#0b0b0b"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Count")
    fig.tight_layout()
    return fig


def plot_metric_bar(metrics_by_model, metric_key, metric_label):
    names = list(metrics_by_model.keys())
    values = [metrics_by_model[n][metric_key] for n in names]
    colors = [CATEGORICAL_COLORS[n] for n in names]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, values, color=colors, width=0.6)
    ax.set_ylabel(metric_label)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{metric_label} by model")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def main():
    st.title("🫘 Dry Bean Classifier")
    st.caption(
        "BITS Pilani M.Tech (AIML/DSE) - Machine Learning Assignment 2 | "
        "Dataset: UCI Dry Bean Dataset (13,611 instances, 16 features, 7 classes)"
    )

    scaler, label_encoder, feature_cols, models, held_out_metrics = load_artifacts()
    n_classes = len(label_encoder.classes_)

    # ---- Sidebar controls -------------------------------------------------
    st.sidebar.header("Controls")
    uploaded_file = st.sidebar.file_uploader(
        "Upload test data (CSV)",
        type="csv",
        help=(
            "CSV must contain the 16 Dry Bean feature columns. Include the "
            "'Class' column too if you want evaluation metrics computed. "
            "If you don't upload anything, the bundled test_data.csv is used."
        ),
    )

    model_choice = st.sidebar.selectbox(
        "Model",
        options=["Compare All Models"] + list(models.keys()),
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Models available:**\n"
        "- Logistic Regression\n- Decision Tree\n- kNN\n"
        "- Naive Bayes (Gaussian)\n- Random Forest (Ensemble)"
    )

    # ---- Load data ----------------------------------------------------------
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        source_note = f"Using uploaded file: **{uploaded_file.name}**"
    else:
        data = pd.read_csv(DEFAULT_TEST_DATA)
        source_note = "No file uploaded - using bundled **test_data.csv** as a sample."

    st.info(source_note)

    missing_cols = [c for c in feature_cols if c not in data.columns]
    if missing_cols:
        st.error(
            f"Uploaded CSV is missing required feature column(s): {missing_cols}. "
            f"Expected columns: {feature_cols}"
        )
        st.stop()

    has_labels = TARGET_COL in data.columns

    with st.expander("Preview uploaded data", expanded=False):
        st.dataframe(data.head(20), use_container_width=True)
        st.caption(f"{len(data)} rows x {len(data.columns)} columns")

    X = data[feature_cols]
    X_scaled = scaler.transform(X)

    if has_labels:
        y_true_enc = label_encoder.transform(data[TARGET_COL])
    else:
        y_true_enc = None
        st.warning(
            "No 'Class' column found in the uploaded data, so evaluation metrics "
            "and the confusion matrix can't be computed - only predictions will "
            "be shown."
        )

    # ---- Single model view --------------------------------------------------
    if model_choice != "Compare All Models":
        model = models[model_choice]
        y_pred_enc = model.predict(X_scaled)
        y_pred_labels = label_encoder.inverse_transform(y_pred_enc)
        y_proba = model.predict_proba(X_scaled)

        st.subheader(f"Results - {model_choice}")

        if has_labels:
            m = compute_metrics(y_true_enc, y_pred_enc, y_proba, n_classes)
            cols = st.columns(6)
            labels = ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"]
            keys = ["accuracy", "auc", "precision", "recall", "f1", "mcc"]
            for c, lab, k in zip(cols, labels, keys):
                c.metric(lab, f"{m[k]:.4f}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Confusion Matrix**")
                cm = confusion_matrix(y_true_enc, y_pred_enc)
                st.pyplot(plot_confusion_matrix(cm, label_encoder.classes_))
            with col2:
                st.markdown("**Classification Report**")
                report = classification_report(
                    y_true_enc,
                    y_pred_enc,
                    target_names=label_encoder.classes_,
                    output_dict=True,
                    zero_division=0,
                )
                report_df = pd.DataFrame(report).transpose().round(3)
                st.dataframe(report_df, use_container_width=True)
        else:
            st.write("Predicted classes:")

        st.markdown("**Predictions (first 50 rows)**")
        preview = data.copy()
        preview["Predicted"] = y_pred_labels
        st.dataframe(preview.head(50), use_container_width=True)

        st.download_button(
            "Download predictions as CSV",
            preview.to_csv(index=False).encode("utf-8"),
            file_name=f"predictions_{model_choice.replace(' ', '_')}.csv",
            mime="text/csv",
        )

    # ---- Compare all models view ---------------------------------------------
    else:
        st.subheader("Model Comparison")

        if has_labels:
            live_metrics = {}
            for name, model in models.items():
                y_pred_enc = model.predict(X_scaled)
                y_proba = model.predict_proba(X_scaled)
                live_metrics[name] = compute_metrics(y_true_enc, y_pred_enc, y_proba, n_classes)

            comparison_df = pd.DataFrame(live_metrics).T[
                ["accuracy", "auc", "precision", "recall", "f1", "mcc"]
            ]
            comparison_df.columns = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
            comparison_df = comparison_df.round(4)

            def highlight_best(col):
                # Set background AND text color together on the winning cell so
                # it stays readable regardless of Streamlit's light/dark theme
                # (the theme's default text color is what made the previous
                # light-blue highlight unreadable in dark mode).
                is_best = col == col.max()
                return [
                    "background-color: #184f95; color: #ffffff; font-weight: 600;"
                    if v else ""
                    for v in is_best
                ]

            st.markdown("**Evaluation metrics on the uploaded/selected data**")
            st.dataframe(
                comparison_df.style.apply(highlight_best, axis=0),
                use_container_width=True,
            )

            metric_label_map = {
                "Accuracy": "accuracy",
                "AUC": "auc",
                "Precision": "precision",
                "Recall": "recall",
                "F1": "f1",
                "MCC": "mcc",
            }
            metric_pick = st.selectbox("Metric to visualize", list(metric_label_map.keys()))
            st.pyplot(plot_metric_bar(live_metrics, metric_label_map[metric_pick], metric_pick))

            best_model = comparison_df["MCC"].idxmax()
            st.success(f"Best model by MCC on this data: **{best_model}**")
        else:
            st.markdown(
                "Upload data containing the `Class` column to compare live metrics. "
                "Meanwhile, here are the metrics recorded from the original held-out "
                "test split used during training:"
            )
            held_out_df = pd.DataFrame(held_out_metrics).T[
                ["accuracy", "auc", "precision", "recall", "f1", "mcc"]
            ]
            held_out_df.columns = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
            st.dataframe(held_out_df.round(4), use_container_width=True)

        st.markdown("**Sample predictions from each model (first 20 rows)**")
        preview = data[feature_cols].head(20).copy()
        for name, model in models.items():
            preview[f"Pred_{name.split(' ')[0]}"] = label_encoder.inverse_transform(
                model.predict(scaler.transform(data[feature_cols].head(20)))
            )
        st.dataframe(preview, use_container_width=True)

    st.markdown("---")
    st.caption(
        "Built with scikit-learn + Streamlit | "
        "Models: Logistic Regression, Decision Tree, kNN, Gaussian Naive Bayes, Random Forest"
    )


if __name__ == "__main__":
    main()
