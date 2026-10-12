"""Interactive classifier exploration (threshold tweaking) tool."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

logger = logging.getLogger(__name__)


class ExploreClassifierConfig(BaseConfig):  # type: ignore[misc]
    """Configuration for the classifier exploration UI."""

    job_id: str = Field(description="Job ID of a model-zoo or model-factory classification run.")
    run_base: Path = Field(default=Path("runs"), description="Base directory containing runs/<date>/<job-id>.")
    model_name: str | None = Field(
        default=None, description="Optional model name (for model-factory jobs). If omitted, a selector is shown."
    )
    positive_class: int | None = Field(
        default=None,
        description="Positive class label for thresholding (binary). Defaults to 1. Ignored for multiclass.",
    )


@dataclass
class ModelEntry:
    name: str
    predictions_path: Path
    artifact_path: Path
    task: str
    positive_class: int


class ExploreClassifierWorkflow(Workflow):  # type: ignore[misc]
    """Launch an interactive Streamlit UI to tweak decision thresholds."""

    tool_name = "explore-classifier"
    section = "ml"

    def __init__(self, config: ExploreClassifierConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        job = Job(
            id=self.config.job_id,
            tool_name=self.tool_name,
            run_directory=None,
            metadata={"section": self.section},
        )
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job) -> Result:
        run_dir = self._resolve_run_dir()
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "explore_classifier.log"
        run_logger, handler = self._setup_logger(log_path, job.id)
        run_logger.info("Launching classifier explorer for job %s", job.id)
        update_status(job.id, JobStatus.RUNNING, registry_path=self.config.registry_path)

        try:
            self._launch_app(run_dir, run_logger)
            status = JobStatus.COMPLETED
            metrics = {"status": "launched"}
            paths = {"log": log_path}
        except Exception as exc:  # pragma: no cover - interactive
            run_logger.exception("Failed to launch explorer")
            status = JobStatus.FAILED
            metrics = {"error": str(exc)}
            paths = {}
            log_path.write_text(f"Error: {exc}\n", encoding="utf-8")

        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=paths,
            extra={"run_dir": str(run_dir)},
        )
        result_obj.save(results_dir / "explore_classifier_result.json")
        update_status(job.id, status, registry_path=self.config.registry_path)
        if handler:
            run_logger.removeHandler(handler)
        return result_obj

    def _resolve_run_dir(self) -> Path:
        base = self.config.run_base
        matches = list(base.glob("*/" + self.config.job_id))
        if not matches:
            raise FileNotFoundError(f"Could not find run directory for job {self.config.job_id} under {base}")
        return matches[0]

    def _collect_models(self, run_dir: Path) -> list[ModelEntry]:
        models: list[ModelEntry] = []
        main_artifacts = run_dir / "artifacts"
        zoo_preds = run_dir / "results" / "predictions.csv"
        if zoo_preds.exists():
            models.append(
                ModelEntry(
                    name="model-zoo",
                    predictions_path=zoo_preds,
                    artifact_path=main_artifacts / "model.joblib",
                    task="classification",
                    positive_class=self.config.positive_class or 1,
                )
            )
        for subdir in run_dir.iterdir():
            if not subdir.is_dir():
                continue
            preds = subdir / "results" / "predictions.csv"
            if preds.exists():
                models.append(
                    ModelEntry(
                        name=subdir.name,
                        predictions_path=preds,
                        artifact_path=main_artifacts / f"{subdir.name}_model.joblib",
                        task="classification",
                        positive_class=self.config.positive_class or 1,
                    )
                )
        return models

    def _launch_app(self, run_dir: Path, run_logger: logging.Logger) -> None:
        models = self._collect_models(run_dir)
        if not models:
            raise ValueError("No prediction files found for this job.")
        try:
            import streamlit  # type: ignore
        except ImportError as exc:
            raise ImportError("streamlit is required for explore-classifier; install it to continue.") from exc

        meta = [
            {
                "name": m.name,
                "predictions_path": str(m.predictions_path.resolve()),
                "artifact_path": str(m.artifact_path.resolve()),
                "positive_class": m.positive_class,
            }
            for m in models
        ]
        meta_path = run_dir / "explore_classifier_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        app_path = run_dir / "explore_classifier_app.py"
        default_model = self.config.model_name or models[0].name

        app_template = r"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import metrics

META_PATH = Path(r"__META_PATH__")
DEFAULT_MODEL = "__DEFAULT_MODEL__"


def load_meta():
    return json.loads(META_PATH.read_text())


def load_threshold(artifact_path: Path, default=0.5):
    try:
        bundle = joblib.load(artifact_path)
        if hasattr(bundle, "decision_threshold") and bundle.decision_threshold is not None:
            pos = getattr(bundle, "positive_class", None)
            return float(bundle.decision_threshold), pos
    except Exception:
        pass
    return default, None


def save_threshold(artifact_path: Path, model_name: str, threshold: float, pos_class: int):
    pos_int = int(pos_class)
    try:
        bundle = joblib.load(artifact_path)
        if hasattr(bundle, "__dict__"):
            bundle.decision_threshold = float(threshold)
            bundle.positive_class = pos_int
            joblib.dump(bundle, artifact_path)
    except Exception:
        pass
    out_path = artifact_path.parent.parent / f"{model_name}_threshold.json"
    out_path.write_text(json.dumps({"threshold": float(threshold), "positive_class": pos_int}, indent=2))
    return out_path


st.set_page_config(page_title="Classifier Explorer", layout="wide")
st.title("Classifier Explorer")

meta = load_meta()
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

proba_cols = [c for c in df.columns if c.startswith("proba_")]
unique_classes = sorted(pd.Series(df[target_col]).unique())
if len(proba_cols) < 2:
    st.info("Threshold tweaking only available for classifiers with probability columns (proba_*).")
    st.stop()
if len(unique_classes) > 2:
    st.info("More than two classes detected; threshold tweaking is only supported for binary classifiers.")
    st.stop()

default_thresh, stored_pos = load_threshold(artifact_path, default=0.5)
pos_class = stored_pos if stored_pos is not None else (1 if 1 in unique_classes else unique_classes[-1])

st.sidebar.header("Controls")
pos_class = st.sidebar.selectbox("Positive class", unique_classes, index=unique_classes.index(pos_class))
initial_thr = st.session_state.get("threshold_slider", float(default_thresh))
threshold = st.slider(
    "Decision threshold",
    0.0,
    1.0,
    value=float(initial_thr),
    step=0.01,
    key="threshold_slider",
    help="Move to adjust predicted class assignment.",
)
threshold = st.session_state.get("threshold_slider", threshold)

proba_col = f"proba_{pos_class}"
if proba_col not in df.columns:
    proba_col = proba_cols[-1]

proba_pos = df[proba_col]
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
f1 = 2 * precision * recall / max(precision + recall, 1)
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
    ("precision", "TP / (TP+FP): how often predicted positives are correct.", precision),
    ("recall", "TP / (TP+FN): how many actual positives are found.", recall),
    ("specificity", "TN / (TN+FP): how many actual negatives are found.", specificity),
    ("npv", "TN / (TN+FN): among predicted negatives, fraction that are truly negative.", npv),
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
st.caption("Select metrics to see how they move as the decision threshold changes (step 0.01).")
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
    f1_t = (2 * precision_t * recall_t / (precision_t + recall_t)) if (precision_t is not None and recall_t is not None and (precision_t + recall_t) > 0) else np.nan
    bal_acc_t = 0.5 * ((recall_t if recall_t is not None else 0) + (specificity_t if specificity_t is not None else 0))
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
available_metrics = ["accuracy", "precision", "recall", "specificity", "npv", "f1", "balanced_accuracy", "mcc"]
selected_metrics = st.multiselect(
    "Metrics to plot",
    available_metrics,
    default=["precision", "recall", "npv", "f1", "balanced_accuracy", "mcc", "accuracy"],
    help="Toggle which metrics you want to visualize against the threshold.",
)
if selected_metrics:
    fig_thr = px.line(curve_df, x="threshold", y=selected_metrics)
    fig_thr.update_layout(legend_title="Metric", yaxis_title="Value", xaxis_title="Threshold")
    st.plotly_chart(fig_thr, use_container_width=True)
else:
    st.info("Select at least one metric to plot.")

st.subheader("Curves")
st.caption("PR: precision vs recall; ROC: TPR vs FPR. Hover the info icons for interpretation tips.")
pr_help = "Precision-Recall: precision vs recall across thresholds; upper-right and higher area are better."
roc_help = "ROC: true positive rate vs false positive rate across thresholds; upper-left and higher area are better."
col1, col2 = st.columns(2)
with col1:
    st.markdown(f"Precision-Recall Curve <span title='{pr_help}'>ℹ️</span>", unsafe_allow_html=True)
    try:
        prec, rec, _ = metrics.precision_recall_curve(y_true, proba_pos)
        pr_title = f"Precision-Recall (AUC={pr_auc:.3f})" if pr_auc is not None else "Precision-Recall"
        fig_pr = px.area(x=rec, y=prec, labels={"x": "Recall", "y": "Precision"}, title=pr_title)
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
    out_path = save_threshold(artifact_path, model_choice, threshold, pos_class)
    st.success(f"Saved threshold to {out_path}")

st.caption("Close the Streamlit server (Ctrl+C) to exit.")
"""

        app_code = (
            app_template.replace("__META_PATH__", str(meta_path.resolve()))
            .replace("__DEFAULT_MODEL__", default_model)
        )
        app_path.write_text(app_code, encoding="utf-8")
        run_logger.info("Launching Streamlit app at %s", app_path)
        # Prefer modern streamlit.web.bootstrap; fall back to legacy bootstrap, then CLI.
        try:
            streamlit.web.bootstrap.run(str(app_path), False, [], {})  # type: ignore[attr-defined]
        except AttributeError:  # pragma: no cover - depends on streamlit version
            if hasattr(streamlit, "bootstrap"):
                streamlit.bootstrap.run(str(app_path), False, [], {})  # type: ignore
            else:  # Fallback to CLI invocation
                subprocess.run(["streamlit", "run", str(app_path)], check=True)

    def _setup_logger(self, log_path: Path, job_id: str) -> tuple[logging.Logger, logging.Handler | None]:
        logger_name = f"{__name__}.{job_id}"
        run_logger = logging.getLogger(logger_name)
        run_logger.setLevel(logging.INFO)
        run_logger.propagate = False

        for handler in list(run_logger.handlers):
            run_logger.removeHandler(handler)

        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler | None = None
        try:
            handler = logging.FileHandler(log_path, encoding="utf-8")
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            run_logger.addHandler(handler)
        except OSError:
            handler = None
        return run_logger, handler
