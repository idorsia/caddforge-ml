"""Standalone Streamlit classifier review."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import metrics

from cadd_ml.explore_classifier.derivative import (
    positive_probabilities,
    read_classifier,
    save_derivative,
)

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "explore_classifier_meta.json").read_text())
DEFAULT_MODEL = config["default_model"]

st.set_page_config(page_title="Classifier Explorer", layout="wide")
st.title("Classifier Explorer")

meta = config["models"]
model_names = [m["name"] for m in meta]
default_idx = model_names.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_names else 0
model_choice = st.selectbox("Select model", model_names, index=default_idx)
selected = next(m for m in meta if m["name"] == model_choice)

preds_path = Path(selected["predictions_path"])
artifact_path = Path(selected["artifact_path"])

if not preds_path.exists():
    st.error(f"Predictions file not found: {preds_path}")
    st.stop()

df = pd.read_csv(preds_path)
target_col = "y_true_class" if "y_true_class" in df.columns else "y_true"
if target_col not in df.columns:
    st.error("y_true/y_true_class missing; cannot compute metrics.")
    st.stop()

bundle, labels = read_classifier(artifact_path)
if set(df[target_col]) != set(labels):
    st.error("Evaluation requires both fitted labels and no unknown classes.")
    st.stop()

positive = selected["positive_class"]
if positive is None:
    positive = getattr(bundle, "positive_class", None)
if positive is None:
    positive = labels[1]
st.sidebar.header("Controls")
pos_class = st.sidebar.selectbox(
    "Positive class",
    labels,
    index=labels.index(positive),
    key=f"positive-{model_choice}",
)
default = getattr(bundle, "decision_threshold", None)
threshold = st.slider(
    "Decision threshold",
    0.0,
    1.0,
    step=0.01,
    value=0.5 if default is None else float(default),
    key=f"threshold-{model_choice}-{pos_class}",
)
proba_pos = pd.Series(positive_probabilities(df, labels, pos_class), index=df.index)
y_true = (df[target_col] == pos_class).astype(int)
y_pred = (proba_pos >= threshold).astype(int)

tp = int(((y_true == 1) & (y_pred == 1)).sum())
tn = int(((y_true == 0) & (y_pred == 0)).sum())
fp = int(((y_true == 0) & (y_pred == 1)).sum())
fn = int(((y_true == 1) & (y_pred == 0)).sum())
total = max(len(y_true), 1)

col_cm, col_metrics = st.columns(2)
with col_cm:
    st.subheader("Confusion matrix")
    cm_df = pd.DataFrame(
        {
            "Actual Positive": [tp, fn],
            "Actual Negative": [fp, tn],
        },
        index=["Predicted Positive", "Predicted Negative"],
    )
    st.table(cm_df)

accuracy = (tp + tn) / total
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
specificity = tn / max(tn + fp, 1)
npv = tn / max(tn + fn, 1)
f1 = 2 * tp / (2 * tp + fp + fn)
bal_acc = 0.5 * (recall + specificity)
mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den > 0 else 0.0
try:
    roc_auc = metrics.roc_auc_score(y_true, proba_pos)
except Exception:
    roc_auc = None
try:
    pr_auc = metrics.average_precision_score(y_true, proba_pos)
except Exception:
    pr_auc = None

metrics_info = [
    ("accuracy", "Overall fraction of correct predictions.", accuracy),
    (
        "precision",
        "TP / (TP+FP): how often predicted positives are correct.",
        precision,
    ),
    ("recall", "TP / (TP+FN): how many actual positives are found.", recall),
    ("specificity", "TN / (TN+FP): how many actual negatives are found.", specificity),
    (
        "npv",
        "TN / (TN+FN): among predicted negatives, fraction that are truly negative.",
        npv,
    ),
    ("f1", "Harmonic mean of precision and recall.", f1),
    ("balanced_accuracy", "Average of recall and specificity.", bal_acc),
    ("mcc", "Matthews correlation coefficient (-1 to 1).", mcc),
]
with col_metrics:
    st.subheader("Metrics")
    rows_html = "".join(
        [
            f"<tr><td title='{tip}'>{name}</td><td>{val:.4f}</td></tr>"
            if val is not None
            else f"<tr><td title='{tip}'>{name}</td><td>n/a</td></tr>"
            for name, tip, val in metrics_info
        ]
    )
    table_html = (
        "<table style='width:100%; border-collapse: collapse;'>"
        "<thead><tr><th style='text-align:left;'>Metric</th><th style='text-align:left;'>Value</th></tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
    with st.expander("How to read these metrics"):
        st.markdown(
            "- **Accuracy**: share of all predictions that are correct.\n"
            "- **Precision**: among predicted positives, fraction that are truly positive.\n"
            "- **Recall (TPR)**: among actual positives, fraction caught by the model.\n"
            "- **Specificity (TNR)**: among actual negatives, fraction correctly rejected.\n"
            "- **NPV**: among predicted negatives, fraction that are truly negative.\n"
            "- **F1**: harmonic mean of precision and recall (higher balances both).\n"
            "- **Balanced accuracy**: average of recall and specificity; robust to imbalance.\n"
            "- **MCC**: correlation-style score in [-1,1]; 0 = random, 1 = perfect."
        )

st.subheader("Metrics vs threshold")
st.caption(
    "Select metrics to see how they move as the decision threshold changes (step 0.01)."
)
threshold_points = np.arange(0.0, 1.0001, 0.01)
curve_rows = []
for thr in threshold_points:
    y_pred_thr = (proba_pos >= thr).astype(int)
    tp_t = int(((y_true == 1) & (y_pred_thr == 1)).sum())
    tn_t = int(((y_true == 0) & (y_pred_thr == 0)).sum())
    fp_t = int(((y_true == 0) & (y_pred_thr == 1)).sum())
    fn_t = int(((y_true == 1) & (y_pred_thr == 0)).sum())
    total_t = max(len(y_true), 1)
    accuracy_t = (tp_t + tn_t) / total_t if total_t else np.nan
    precision_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else np.nan
    recall_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else np.nan
    specificity_t = tn_t / (tn_t + fp_t) if (tn_t + fp_t) > 0 else np.nan
    npv_t = tn_t / (tn_t + fn_t) if (tn_t + fn_t) > 0 else np.nan
    f1_t = (
        (2 * precision_t * recall_t / (precision_t + recall_t))
        if (
            precision_t is not None
            and recall_t is not None
            and (precision_t + recall_t) > 0
        )
        else np.nan
    )
    bal_acc_t = 0.5 * (
        (recall_t if recall_t is not None else 0)
        + (specificity_t if specificity_t is not None else 0)
    )
    mcc_den_t = np.sqrt((tp_t + fp_t) * (tp_t + fn_t) * (tn_t + fp_t) * (tn_t + fn_t))
    mcc_t = ((tp_t * tn_t) - (fp_t * fn_t)) / mcc_den_t if mcc_den_t > 0 else np.nan
    curve_rows.append(
        {
            "threshold": thr,
            "accuracy": accuracy_t,
            "precision": precision_t,
            "recall": recall_t,
            "specificity": specificity_t,
            "npv": npv_t,
            "f1": f1_t,
            "balanced_accuracy": bal_acc_t,
            "mcc": mcc_t,
        }
    )
curve_df = pd.DataFrame(curve_rows)
available_metrics = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "npv",
    "f1",
    "balanced_accuracy",
    "mcc",
]
selected_metrics = st.multiselect(
    "Metrics to plot",
    available_metrics,
    default=[
        "precision",
        "recall",
        "npv",
        "f1",
        "balanced_accuracy",
        "mcc",
        "accuracy",
    ],
    help="Toggle which metrics you want to visualize against the threshold.",
)
if selected_metrics:
    fig_thr = px.line(curve_df, x="threshold", y=selected_metrics)
    fig_thr.update_layout(
        legend_title="Metric", yaxis_title="Value", xaxis_title="Threshold"
    )
    st.plotly_chart(fig_thr, use_container_width=True)
else:
    st.info("Select at least one metric to plot.")

st.subheader("Curves")
st.caption(
    "PR: precision vs recall; ROC: TPR vs FPR. Hover the info icons for interpretation tips."
)
pr_help = "Precision-Recall: precision vs recall across thresholds; upper-right and higher area are better."
roc_help = "ROC: true positive rate vs false positive rate across thresholds; upper-left and higher area are better."
col1, col2 = st.columns(2)
with col1:
    st.markdown(
        f"Precision-Recall Curve <span title='{pr_help}'>ℹ️</span>",
        unsafe_allow_html=True,
    )
    try:
        prec, rec, _ = metrics.precision_recall_curve(y_true, proba_pos)
        pr_title = (
            f"Precision-Recall (AUC={pr_auc:.3f})"
            if pr_auc is not None
            else "Precision-Recall"
        )
        fig_pr = px.area(
            x=rec, y=prec, labels={"x": "Recall", "y": "Precision"}, title=pr_title
        )
        st.plotly_chart(fig_pr, use_container_width=True)
    except Exception:
        st.info("Could not compute PR curve.")
with col2:
    st.markdown(f"ROC Curve <span title='{roc_help}'>ℹ️</span>", unsafe_allow_html=True)
    try:
        fpr, tpr, _ = metrics.roc_curve(y_true, proba_pos)
        title = f"ROC (AUC={roc_auc:.3f})" if roc_auc is not None else "ROC"
        fig_roc = px.area(x=fpr, y=tpr, labels={"x": "FPR", "y": "TPR"}, title=title)
        st.plotly_chart(fig_roc, use_container_width=True)
    except Exception:
        st.info("Could not compute ROC curve.")

if st.button("Save threshold"):
    try:
        out_path = save_derivative(
            artifact_path,
            ROOT / "derivatives",
            threshold,
            pos_class,
            expected=selected["sha256"],
        )
    except Exception as error:
        st.error(f"Could not save a new classifier version. {error}")
    else:
        st.success(f"Saved a new classifier version in {out_path}")

st.caption("Close the Streamlit server (Ctrl+C) to exit.")
