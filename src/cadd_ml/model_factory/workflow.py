"""Workflow for training/evaluating multiple models (factory) using the model zoo."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd

from caddforge.core.execution import default_run_directory
from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.filesystem import copy_verified, file_sha256
from ..tables import TableConfig, read_table, resolve_task
from pydantic import Field, model_validator
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from ..model_zoo.workflow import ModelZooConfig, ModelZooWorkflow, MODEL_REGISTRY

logger = logging.getLogger(__name__)


class ModelFactoryConfig(TableConfig):  # type: ignore[misc]
    """Configuration for fitting multiple models in one run."""

    train_path: Path
    target_column: str
    task: Literal["regression", "classification"] | None = None
    feature_columns: list[str] | None = None
    ignore_columns: list[str] = []
    test_path: Path | None = None
    smiles_column: str | None = None
    fingerprint_types: list[str] = Field(default_factory=lambda: ["morgan", "atompair", "featmorgan"])
    fp_bits: int = 2048
    fp_radius: int = 2
    fp_use_chirality: bool = True
    model_names: list[str] | None = None
    model_params: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Optional per-model params keyed by model name."
    )
    calibrate: bool = False
    calibrate_method: Literal["sigmoid", "isotonic"] = "sigmoid"
    test_size: float = Field(default=0.2, ge=0.0, le=0.9)
    random_state: int = 123
    predictions_filename: str = "predictions.csv"
    results_filename: str = "results.json"
    metrics_filename: str = "metrics.json"
    id_column: str | None = None
    classification_thresholds: list[float] | None = None
    time_column: str | None = None
    standardize_targets: bool = False
    positive_class: int | None = Field(
        default=None,
        description="Optional positive class label for binary classification (used for confusion matrix). Defaults to 1.",
    )
    log_targets: bool = Field(
        default=False,
        description="Deprecated: use target_transform='log'. Kept for backward compatibility.",
    )
    target_transform: Literal["none", "log", "log1p"] = Field(
        default="none",
        description="Regression only: optional transform applied to targets before fitting (then inverted for outputs).",
    )
    drop_non_positive_targets: bool = Field(
        default=True,
        description="When using target_transform='log' (or legacy log_targets), drop non-positive targets instead of erroring.",
    )

    @model_validator(mode="after")
    def _validate_models(self) -> "ModelFactoryConfig":
        if self.model_names:
            if len(self.model_names) != len(set(self.model_names)):
                raise ValueError("Model names must be unique")
            unknown = [m for m in self.model_names if m not in MODEL_REGISTRY]
            if unknown:
                raise ValueError(f"Unknown model_names {unknown}. Known: {sorted(MODEL_REGISTRY)}")
        if self.log_targets and self.target_transform != "none":
            raise ValueError("Use either log_targets (deprecated) or target_transform, not both.")
        if self.log_targets and self.target_transform == "none":
            self.target_transform = "log"
        return self


@dataclass
class ModelSummary:
    model: str
    metrics: dict[str, Any]
    paths: dict[str, str]
    uncertainty_correlation: float | None
    task: str
    confusion_matrix: dict[str, int] | None


class ModelFactoryWorkflow(Workflow):  # type: ignore[misc]
    """Fit and evaluate multiple zoo models and aggregate their metrics."""

    tool_name = "model-factory"
    section = "ml"

    def __init__(self, config: ModelFactoryConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        """Allocate the factory job, persist metadata, and register it."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section},
        )
        job.save_metadata(run_dir / "metadata.json")
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute the per-model zoo runs and collate summary artifacts."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        artifacts_dir = run_dir / "artifacts"
        results_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "stdout.log"
        run_logger, handler = self._setup_logger(log_path, job.id)

        run_logger.info("Starting Model Factory run for job %s", job.id)
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        report_stage("Model evaluation")
        try:
            metrics_out, extra, paths = self._run_models(run_dir, results_dir, artifacts_dir, run_logger, log_path)
            status = JobStatus.FAILED if metrics_out["models_failed"] else JobStatus.COMPLETED
        except Exception as exc:  # pragma: no cover
            run_logger.exception("Model Factory run failed")
            status = JobStatus.FAILED
            metrics_out = {"error": str(exc)}
            extra = {"traceback": repr(exc)}
            paths = {}
            log_path.write_text(f"Error: {exc}\n", encoding="utf-8")

        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics_out,
            paths=paths,
            extra=extra,
        )
        result_obj.save(results_dir / "result_record.json")

        job.status = status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(job.id, status, finished_at=job.finished_at, registry_path=self.config.registry_path)
        if handler:
            run_logger.removeHandler(handler)
        return result_obj

    def _run_models(
        self,
        run_dir: Path,
        results_dir: Path,
        artifacts_dir: Path,
        run_logger: logging.Logger,
        log_path: Path,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        model_list = cfg.model_names
        if not model_list:
            resolved = resolve_task(cfg, read_table(cfg.train_path, cfg.id_column, ignored=cfg.ignore_columns)[cfg.target_column])
            model_list = [m for m, (task, *_rest) in MODEL_REGISTRY.items() if task in {resolved, "both"}]

        summaries: list[ModelSummary] = []
        for model_name in model_list:
            report_stage(f"Evaluate {model_name}")
            run_logger.info("Running model %s", model_name)
            model_dir = run_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            mz_cfg = ModelZooConfig(
                run_directory=model_dir,
                train_path=cfg.train_path,
                target_column=cfg.target_column,
                task=cfg.task,
                feature_columns=cfg.feature_columns,
                ignore_columns=cfg.ignore_columns,
                test_path=cfg.test_path,
                smiles_column=cfg.smiles_column,
                fingerprint_types=cfg.fingerprint_types,
                fp_bits=cfg.fp_bits,
                fp_radius=cfg.fp_radius,
                fp_use_chirality=cfg.fp_use_chirality,
                model_name=model_name,
                model_params=cfg.model_params.get(model_name, {}),
                calibrate=cfg.calibrate,
                calibrate_method=cfg.calibrate_method,
                test_size=cfg.test_size,
                random_state=cfg.random_state,
                predictions_filename=cfg.predictions_filename,
                results_filename=cfg.results_filename,
                metrics_filename=cfg.metrics_filename,
                id_column=cfg.id_column,
                classification_thresholds=cfg.classification_thresholds,
                time_column=cfg.time_column,
                standardize_targets=cfg.standardize_targets,
                mode="train",
                model_path=Path("artifacts/model.joblib"),
                registry_path=cfg.registry_path,
                target_transform=cfg.target_transform,
                drop_non_positive_targets=cfg.drop_non_positive_targets,
                positive_class=cfg.positive_class,
            )
            mz_workflow = ModelZooWorkflow(mz_cfg)
            mz_job = mz_workflow.prepare_job()
            res = mz_workflow.run(mz_job)
            if res.status != JobStatus.COMPLETED:
                run_logger.info("Model %s failed: %s", model_name, res.metrics)
                summaries.append(ModelSummary(model=model_name, metrics=res.metrics, paths={}, uncertainty_correlation=None, task=cfg.task or "unknown", confusion_matrix=None))
                continue
            preds_path = res.paths.get("predictions_csv")
            corr = None
            if preds_path:
                corr = self._uncertainty_correlation(preds_path, task=res.extra["task"])
            ols_metrics: dict[str, float] = {}
            if res.extra["task"] == "regression" and preds_path:
                ols_metrics = self._ols_fit_metrics(preds_path)
            confusion = None
            if res.extra["task"] == "classification" and res.extra["class_count"] == 2:
                confusion = self._maybe_confusion_matrix(
                    preds_path,
                    cfg.classification_thresholds,
                    res.extra["positive_class"],
                )
            # pool artifacts into main artifacts dir
            model_artifact_path = res.paths.get("model_artifact")
            if model_artifact_path:
                dest = artifacts_dir / f"{model_name}_model.joblib"
                copy_verified(model_artifact_path, dest)
            summaries.append(
                ModelSummary(
                    model=model_name,
                    metrics={**res.metrics, **ols_metrics},
                    paths={k: str(v) for k, v in res.paths.items()},
                    uncertainty_correlation=corr,
                    task=res.extra["task"],
                    confusion_matrix=confusion,
                )
            )

        summary_rows = []
        for s in summaries:
            row = {"model": s.model, "task": s.task, "uncertainty_correlation": s.uncertainty_correlation}
            row.update({f"metric_{k}": v for k, v in s.metrics.items()})
            if s.confusion_matrix:
                row.update({f"confusion_{k}": v for k, v in s.confusion_matrix.items()})
            summary_rows.append(row)
        summary_df = pd.DataFrame(summary_rows)
        summary_csv = results_dir / "summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        summary_json = results_dir / "summary.json"
        summary_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

        metrics_out = {"models_run": len(model_list)}
        extra = {"models": [s.model for s in summaries]}
        paths = {
            "summary_csv": summary_csv,
            "summary_json": summary_json,
            "log": log_path,
        }
        extra["retained_sha256"] = {}
        for summary in summaries:
            if summary.paths:
                model = artifacts_dir / f"{summary.model}_model.joblib"
                key = f"{summary.model}_model"
                paths[key] = model
                extra["retained_sha256"][key] = file_sha256(model)
                paths[f"{summary.model}_card"] = Path(summary.paths["model_card"])
                predictions = f"{summary.model}_predictions"
                paths[predictions] = Path(summary.paths["predictions_csv"])
                extra["retained_sha256"][predictions] = file_sha256(paths[predictions])
        metrics_out["models_succeeded"] = sum(bool(m.paths) for m in summaries)
        metrics_out["models_failed"] = len(summaries) - metrics_out["models_succeeded"]
        return metrics_out, extra, paths

    def _ols_fit_metrics(self, predictions_csv: Path) -> dict[str, float]:
        """Compute OLS-fit metrics for predicted vs true values.

        Fits the best linear mapping `y_pred ≈ slope * y_true + intercept` and reports:
        - `r2_ols`, `rmse_ols` (residuals to the fitted line)
        - `ols_slope`, `ols_intercept`

        This is useful as a calibration-style diagnostic and intentionally differs from
        identity-line metrics like RMSE(y_pred, y_true).
        """
        try:
            df = pd.read_csv(predictions_csv)
        except Exception:
            return {}
        if "y_true" not in df.columns or "y_pred" not in df.columns:
            return {}
        x = df["y_true"].to_numpy(dtype=float)
        y = df["y_pred"].to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        if x.size < 2 or np.ptp(x) == 0:
            return {}
        slope, intercept = np.polyfit(x, y, 1)
        y_hat = slope * x + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        rmse_ols = float(np.sqrt(np.mean((y - y_hat) ** 2)))
        return {
            "ols_slope": float(slope),
            "ols_intercept": float(intercept),
            **({"r2_ols": 1.0 - ss_res / ss_tot} if ss_tot > 0 else {}),
            "rmse_ols": float(rmse_ols),
        }

    def _uncertainty_correlation(self, preds_path: Path, task: str | None) -> float | None:
        try:
            preds = pd.read_csv(preds_path)
        except Exception:
            return None
        if task == "classification" or ("proba_0" in preds.columns or "entropy" in preds.columns):
            if "y_true" not in preds or "y_pred" not in preds:
                return None
            error = (preds.get("y_true_class", preds["y_true"]) != preds["y_pred"]).astype(float)
            if not np.std(error) > 0:
                return None
            if "entropy" in preds:
                entropy = preds["entropy"].to_numpy()
                if np.std(entropy) > 0:
                    return float(np.corrcoef(entropy, error)[0, 1])
            return None
        else:
            if "y_true" not in preds or "y_pred" not in preds:
                return None
            abs_err = np.abs(preds["y_true"].to_numpy() - preds["y_pred"].to_numpy())
            if not np.std(abs_err) > 0:
                return None
            if "y_std" in preds and np.std(preds["y_std"]) > 0:
                return float(np.corrcoef(preds["y_std"], abs_err)[0, 1])
            if "gp_std" in preds and np.std(preds["gp_std"]) > 0:
                return float(np.corrcoef(preds["gp_std"], abs_err)[0, 1])
            return None

    def _maybe_confusion_matrix(
        self,
        preds_path: Path | None,
        thresholds: list[float] | None,
        positive_class: int | None,
    ) -> dict[str, int] | None:
        if preds_path is None:
            return None
        try:
            preds = pd.read_csv(preds_path)
        except Exception:
            return None
        if "y_true" not in preds or "y_pred" not in preds:
            return None
        if thresholds is not None and len(thresholds) != 1:
            return None
        y_true = preds["y_true_class"] if "y_true_class" in preds else preds["y_true"]
        y_pred = preds["y_pred"]
        if len(np.unique(y_true)) > 2:
            return None
        pos = positive_class if positive_class is not None else 1
        y_true_bin = (y_true == pos).astype(int)
        y_pred_bin = (y_pred == pos).astype(int)
        tp = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
        tn = int(((y_true_bin == 0) & (y_pred_bin == 0)).sum())
        fp = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
        fn = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
        total = max(len(y_true_bin), 1)
        return {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp_pct": tp / total,
            "tn_pct": tn / total,
            "fp_pct": fp / total,
            "fn_pct": fn / total,
        }

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory("runs", job_id)

    def _write_config(self, path: Path) -> None:
        data = self.config.model_dump()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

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
