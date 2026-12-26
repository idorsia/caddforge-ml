"""Standalone Streamlit classifier review."""

import json
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import metrics

from cadd_ml.explore_classifier.derivative import (
    positive_probabilities,
    threshold_metrics,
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

data = preds_path.read_bytes()
if sha256(data).hexdigest() != selected["predictions_sha256"]:
    st.error("Predictions changed since review. Start a new session.")
    st.stop()
df = pd.read_csv(BytesIO(data))
target_col = "y_true_class" if "y_true_class" in df.columns else "y_true"
if target_col not in df.columns:
    st.error("y_true/y_true_class missing; cannot compute metrics.")
    st.stop()

try:
    bundle, labels = read_classifier(artifact_path, selected["sha256"])
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()
if set(df[target_col]) != set(labels):
    st.error("Evaluation requires both fitted labels and no unknown classes.")
    st.stop()

positive = selected["positive_class"]
if positive is None:
    positive = getattr(bundle, "positive_class", None)
if positive is None:
    positive = labels[1]
if positive not in labels:
    st.error(f"Positive class must be one of {labels}.")
    st.stop()
pos_class = st.selectbox(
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

actual = y_true.to_numpy(dtype=bool)
scores = proba_pos.to_numpy()
values = threshold_metrics(actual, scores, threshold)
try:
    roc_auc = metrics.roc_auc_score(y_true, proba_pos)
except Exception:
    roc_auc = None
try:
    pr_auc = metrics.average_precision_score(y_true, proba_pos)
except Exception:
    pr_auc = None

metrics_info = [(name, name.replace("_", " "), value) for name, value in values.items()]
with col_metrics:
    st.subheader("Metrics")
    rows_html = "".join(
        [
            f"<tr><td title='{tip}'>{name}</td><td>{val:.4f}</td></tr>"
            if np.isfinite(val)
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
curve_df = pd.DataFrame(
    [
        {"threshold": point, **threshold_metrics(actual, scores, point)}
        for point in np.arange(101) / 100
    ]
)
available_metrics = list(values)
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
            f"Precision-Recall (AP={pr_auc:.3f})"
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

st.write(
    f"Save a new version of {model_choice} with positive class {pos_class} at probability ≥ {threshold:g}. The original stays unchanged."
)
if st.button("Save threshold"):
    try:
        out_path = save_derivative(
            artifact_path,
            ROOT / "derivatives",
            threshold,
            pos_class,
            expected=selected["sha256"],
            predictions=(preds_path, selected["predictions_sha256"]),
        )
    except Exception as error:
        st.error(f"Could not save a new classifier version. {error}")
    else:
        st.success(f"Saved a new classifier version in {out_path}")

st.caption("Close the Streamlit server (Ctrl+C) to exit.")
