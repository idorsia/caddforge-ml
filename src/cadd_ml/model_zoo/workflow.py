"""Workflow and config for a scikit-learn model zoo (regression/classification)."""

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
from pydantic import Field, model_validator
from sklearn import metrics
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.svm import SVR, SVC
import joblib
from caddforge.core.execution import default_run_directory
from caddforge.core.filesystem import file_sha256
from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.runtime_context import RuntimeContext

from ..model_io import load_model, reviewed_digest, write_card
from ..tables import TableConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from ..simple_gp.fingerprints import fingerprints_from_smiles

logger = logging.getLogger(__name__)


MODEL_REGISTRY = {
    "ridge": ("regression", False, lambda params: Ridge(**params)),
    "lasso": ("regression", False, lambda params: Lasso(**params)),
    "elasticnet": ("regression", False, lambda params: ElasticNet(**params)),
    "bayesian_ridge": ("regression", False, lambda params: BayesianRidge(**params)),
    "logistic_regression": ("classification", False, lambda params: LogisticRegression(max_iter=1000, **params)),
    "random_forest": ("both", True, lambda params, task: RandomForestRegressor(**params) if task == "regression" else RandomForestClassifier(**params)),
    "extra_trees": ("both", True, lambda params, task: ExtraTreesRegressor(**params) if task == "regression" else ExtraTreesClassifier(**params)),
    "svm": ("both", True, lambda params, task: SVR(**params) if task == "regression" else SVC(probability=True, **params)),
    "knn": ("both", True, lambda params, task: KNeighborsRegressor(**params) if task == "regression" else KNeighborsClassifier(**params)),
    "gaussian_process": ("regression", False, lambda params: GaussianProcessRegressor(**params)),
    "xgboost": ("both", True, "xgboost"),
}


class ModelZooConfig(TableConfig):  # type: ignore[misc]
    """Configuration for the model zoo workflow."""

    train_path: Path | None = None
    target_column: str
    task: Literal["regression", "classification"] | None = Field(
        default=None, description="Task type; inferred if not provided (classification if target is non-numeric)."
    )
    feature_columns: list[str] | None = None
    ignore_columns: list[str] = Field(default_factory=list)
    test_path: Path | None = None
    smiles_column: str | None = None
    fingerprint_types: list[str] = Field(default_factory=lambda: ["morgan", "atompair", "featmorgan"])
    fp_bits: int = 2048
    fp_radius: int = 2
    fp_use_chirality: bool = True
    model_name: str = Field(default="random_forest", description="Model registry key.")
    model_params: dict[str, Any] = Field(default_factory=dict)
    calibrate: bool = Field(default=False, description="Calibrate classifier probabilities (classification only).")
    calibrate_method: Literal["sigmoid", "isotonic"] = "sigmoid"
    test_size: float = Field(default=0.2, ge=0.0, le=0.9, description="Holdout test size when test_path not provided.")
    random_state: int = 123
    predictions_filename: str = "predictions.csv"
    results_filename: str = "results.json"
    metrics_filename: str = "metrics.json"
    id_column: str | None = Field(
        default=None, description="Optional ID column; defaults to row index if not provided."
    )
    classification_thresholds: list[float] | None = Field(
        default=None,
        description="Optional thresholds to bin continuous targets into classes for classification.",
    )
    time_column: str | None = Field(
        default=None,
        description="Optional time column; when provided and no test_path is given, "
        "a chronological split is used instead of a random split.",
    )
    mode: Literal["train", "predict"] = Field(
        default="train", description="Train (fit+predict) or predict-only using a saved model."
    )
    model_path: Path | None = Field(
        default=None,
        description="Path to save/load the serialized model, default artifacts/model.joblib (relative paths go under run_dir/artifacts).",
    )
    standardize_targets: bool = Field(
        default=False,
        description="Regression only: standardize targets before fitting and invert for outputs.",
    )
    target_transform: Literal["none", "log", "log1p"] = Field(
        default="none",
        description="Regression only: optional transform applied to targets before fitting (then inverted for outputs).",
    )
    log_targets: bool = Field(
        default=False,
        description="Deprecated: use target_transform='log'. Kept for backward compatibility.",
    )
    drop_non_positive_targets: bool = Field(
        default=True,
        description="When using target_transform='log' (or legacy log_targets), drop non-positive targets instead of erroring.",
    )
    positive_class: int | None = Field(
        default=None,
        description="Optional positive class label for binary classification; defaults to 1 or the highest class.",
    )
    predict_chunk_rows: int | None = Field(
        default=None,
        description="Optional chunk size (rows) for prediction in predict mode to reduce memory use on large CSVs.",
    )

    @model_validator(mode="after")
    def _validate_model(self) -> "ModelZooConfig":
        if self.model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model_name '{self.model_name}'. Known: {sorted(MODEL_REGISTRY)}")
        if self.mode == "train" and not self.train_path:
            raise ValueError("train_path is required in train mode.")
        if self.mode == "predict" and not self.test_path:
            raise ValueError("test_path is required in predict mode.")
        if self.log_targets and self.target_transform != "none":
            raise ValueError("Use either log_targets (deprecated) or target_transform, not both.")
        if self.log_targets and self.target_transform == "none":
            self.target_transform = "log"
        return self


@dataclass
class FittedModelBundle:
    pipeline: Pipeline
    task: str
    model_name: str
    feature_columns: list[str]
    smiles_column: str | None
    fingerprint_types: list[str]
    fp_bits: int
    fp_radius: int
    fp_use_chirality: bool
    calibrate: bool
    classification_thresholds: list[float] | None
    y_mean: float | None
    y_std: float | None
    target_transform: Literal["none", "log", "log1p"]
    positive_class: int | None = None
    decision_threshold: float | None = None


@dataclass
class RegressionAggregator:
    """Streaming regression metrics (MAE, RMSE, R2) without holding all predictions."""

    n: int = 0
    sum_abs_err: float = 0.0
    ss_res: float = 0.0
    sum_y: float = 0.0
    sum_y2: float = 0.0

    def update(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        diff = y_true - y_pred
        self.n += y_true.shape[0]
        self.sum_abs_err += np.abs(diff).sum()
        self.ss_res += np.square(diff).sum()
        self.sum_y += y_true.sum()
        self.sum_y2 += np.square(y_true).sum()

    def finalize(self) -> dict[str, float]:
        if self.n == 0:
            return {}
        mae = self.sum_abs_err / self.n
        rmse = np.sqrt(self.ss_res / self.n)
        mean_y = self.sum_y / self.n
        ss_tot = self.sum_y2 - self.n * (mean_y**2)
        values = {"mae": float(mae), "rmse": float(rmse)}
        if ss_tot > 0:
            values["r2"] = float(1.0 - self.ss_res / ss_tot)
        return values


@dataclass
class ClassificationAggregator:
    """Streaming classification metrics/summary without holding all predictions."""

    correct: int = 0
    total: int = 0
    log_loss_sum: float = 0.0
    log_loss_count: int = 0
    confusion: dict[tuple[int, int], int] | None = None
    classes_: np.ndarray | None = None

    def update(
        self,
        y_true: np.ndarray | None,
        y_pred: np.ndarray,
        proba: np.ndarray | None,
        classes: np.ndarray | None,
    ) -> None:
        y_pred = np.asarray(y_pred)
        if y_true is None:
            return
        y_true = np.asarray(y_true)
        if y_true.shape[0] == 0:
            return
        self.total += y_true.shape[0]
        self.correct += int((y_true == y_pred).sum())
        if self.confusion is None:
            self.confusion = {}
        for t, p in zip(y_true, y_pred):
            key = (int(t), int(p))
            self.confusion[key] = self.confusion.get(key, 0) + 1
        if proba is not None and classes is not None:
            self.log_loss_sum += float(metrics.log_loss(y_true, proba, labels=classes, normalize=False))
            self.log_loss_count += len(y_true)

    def finalize(self) -> dict[str, float]:
        if self.total == 0:
            return {}
        metrics_out: dict[str, float] = {"accuracy": float(self.correct / self.total)}
        if self.log_loss_count > 0:
            metrics_out["log_loss"] = float(self.log_loss_sum / self.log_loss_count)
        if self.confusion:
            metrics_out["confusion_matrix"] = {f"{k[0]}_{k[1]}": v for k, v in self.confusion.items()}
        return metrics_out


class ModelZooWorkflow(Workflow):  # type: ignore[misc]
    """Train or predict with a single model from the scikit-learn model zoo."""

    tool_name = "model-zoo"
    section = "ml"

    def __init__(self, config: ModelZooConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        """Allocate a run directory and register the job."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "model": self.config.model_name},
        )
        job.save_metadata(run_dir / "metadata.json")
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute training or prediction for the configured model."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        artifacts_dir = run_dir / "artifacts"
        results_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "stdout.log"
        run_logger, handler = self._setup_logger(log_path, job.id)

        run_logger.info("Starting Model Zoo run for job %s", job.id)
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        report_stage("Predict" if self.config.mode == "predict" else "Train and evaluate")
        try:
            if self.config.mode == "predict":
                metrics_out, extra, paths = self._predict_only(reviewed_digest(job), results_dir, artifacts_dir, log_path, run_logger)
            else:
                metrics_out, extra, paths = self._fit_and_predict(results_dir, artifacts_dir, log_path, run_logger)
            extra.setdefault("retained_sha256", {})["predictions_csv"] = file_sha256(paths["predictions_csv"])
            status = JobStatus.COMPLETED
        except Exception as exc:  # pragma: no cover - defensive logging
            run_logger.exception("Model Zoo run failed")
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
        update_status(
            job.id,
            status,
            finished_at=job.finished_at,
            registry_path=self.config.registry_path,
        )
        if handler:
            run_logger.removeHandler(handler)
        return result_obj

    def _apply_target_transform(self, y: np.ndarray, transform: str) -> np.ndarray:
        """Apply a configured target transform (regression only)."""
        if transform == "none":
            return y
        if transform == "log":
            return np.log(y)
        if transform == "log1p":
            return np.log1p(y)
        raise ValueError(f"Unknown target_transform '{transform}'")

    def _invert_target_transform(self, y: np.ndarray, transform: str) -> np.ndarray:
        """Invert a configured target transform (regression only)."""
        if transform == "none":
            return y
        if transform == "log":
            return np.exp(y)
        if transform == "log1p":
            return np.expm1(y)
        raise ValueError(f"Unknown target_transform '{transform}'")

    def _fit_and_predict(
        self, results_dir: Path, artifacts_dir: Path, log_path: Path, run_logger: logging.Logger
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        if cfg.train_path is None:
            raise ValueError("train_path is required in train mode.")
        train_df = pd.read_csv(cfg.train_path, dtype={cfg.id_column: str} if cfg.id_column else None)
        predict_df = pd.read_csv(cfg.test_path, dtype={cfg.id_column: str} if cfg.id_column else None) if cfg.test_path else None
        run_logger.info("Loaded training rows=%s from %s", len(train_df), cfg.train_path)
        if predict_df is not None:
            run_logger.info("Loaded prediction rows=%s from %s", len(predict_df), cfg.test_path)

        feature_cols = cfg.feature_columns or [
            c for c in train_df.columns if c not in {cfg.target_column, cfg.smiles_column} | set(cfg.ignore_columns)
        ]

        target_series = train_df[cfg.target_column]
        is_numeric_target = pd.api.types.is_numeric_dtype(target_series)

        thresholds = cfg.classification_thresholds
        if thresholds is not None:
            thresholds = sorted(thresholds)

        if cfg.task:
            task = cfg.task
            if task == "regression" and thresholds:
                raise ValueError("classification_thresholds provided but task='regression'; remove thresholds or set task='classification'.")
            if task == "regression" and not is_numeric_target:
                raise ValueError("Non-numeric target detected but task='regression' was requested.")
        else:
            if thresholds is not None:
                task = "classification"
            else:
                task = "regression" if is_numeric_target else "classification"

        run_logger.info("Task resolved as %s", task)

        X = self._build_feature_matrix(
            train_df,
            feature_cols,
            cfg.smiles_column,
            cfg.fingerprint_types,
            cfg.fp_bits,
            cfg.fp_radius,
            cfg.fp_use_chirality,
        )
        y_raw = train_df[cfg.target_column].to_numpy(dtype=float)
        y = y_raw
        y_mean = 0.0
        y_std = 1.0
        if task == "regression" and cfg.target_transform in {"log", "log1p"}:
            if cfg.target_transform == "log":
                invalid_mask = y <= 0
                invalid_label = "non-positive"
            else:
                invalid_mask = y <= -1
                invalid_label = "<= -1"
            if np.any(invalid_mask):
                if cfg.drop_non_positive_targets:
                    keep = ~invalid_mask
                    X = X[keep]
                    y = y[keep]
                    y_raw = y_raw[keep]
                    train_df = train_df.loc[keep]
                    run_logger.info(
                        "Dropped %s invalid targets (%s) before %s transform.",
                        int(np.sum(invalid_mask)),
                        invalid_label,
                        cfg.target_transform,
                    )
                else:
                    raise ValueError(f"target_transform='{cfg.target_transform}' has invalid targets ({invalid_label}).")
            y = self._apply_target_transform(y, cfg.target_transform)
        if task == "regression" and cfg.standardize_targets:
            y_mean = float(np.mean(y))
            y_std = float(np.std(y))
            if y_std > 0:
                y = (y - y_mean) / y_std

        if thresholds is not None and task == "classification":
            y = np.digitize(y_raw, thresholds)

        stratify = None
        if task == "classification":
            unique_classes = np.unique(y)
            if len(unique_classes) > 1:
                stratify = y

        if predict_df is None:
            if cfg.time_column:
                X_train, X_test, y_train, y_test, train_idx, test_idx = self._time_based_split(
                    train_df,
                    X,
                    y,
                    cfg.time_column,
                    test_size=cfg.test_size,
                )
            else:
                X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
                    X,
                    y,
                    np.arange(len(X)),
                    test_size=cfg.test_size,
                    random_state=cfg.random_state,
                    stratify=stratify,
                )
            predict_df = train_df.iloc[test_idx]
            split_train_ids = train_df.iloc[train_idx].reset_index(drop=True)
            split_label = True
        else:
            X_train, y_train = X, y
            X_test = self._build_feature_matrix(
                predict_df,
                feature_cols,
                cfg.smiles_column,
                cfg.fingerprint_types,
                cfg.fp_bits,
                cfg.fp_radius,
                cfg.fp_use_chirality,
            )
            split_label = False

        pipeline = self._build_pipeline(task, cfg.model_name, cfg.model_params)
        pipeline.fit(X_train, y_train)

        if task == "classification" and cfg.calibrate:
            base_est = pipeline.steps[-1][1]
            calibrated = CalibratedClassifierCV(base_est, method=cfg.calibrate_method, cv=3)
            pipeline.steps[-1] = ("calibrated", calibrated)
            pipeline.fit(X_train, y_train)
        pos_class = None
        if task == "classification":
            unique_classes = np.unique(y_train)
            if cfg.positive_class is not None:
                pos_class = int(cfg.positive_class)
                if pos_class not in unique_classes:
                    raise ValueError("Positive class must be a fitted label")
            elif 1 in unique_classes:
                pos_class = 1
            elif len(unique_classes) > 0:
                pos_class = int(np.max(unique_classes))

        bundle = FittedModelBundle(
            pipeline=pipeline,
            task=task,
            model_name=cfg.model_name,
            feature_columns=feature_cols,
            smiles_column=cfg.smiles_column,
            fingerprint_types=cfg.fingerprint_types,
            fp_bits=cfg.fp_bits,
            fp_radius=cfg.fp_radius,
            fp_use_chirality=cfg.fp_use_chirality,
            calibrate=cfg.calibrate,
            classification_thresholds=thresholds,
            y_mean=y_mean if task == "regression" and cfg.standardize_targets else None,
            y_std=y_std if task == "regression" and cfg.standardize_targets else None,
            target_transform=cfg.target_transform if task == "regression" else "none",
            positive_class=pos_class,
            decision_threshold=None,
        )
        model_path = self._resolve_model_path(cfg.model_path, results_dir, artifacts_dir)
        joblib.dump(bundle, model_path)

        preds_df, metrics_out = self._predict_and_format(
            bundle,
            X_train,
            y_train,
            X_test,
            predict_df,
            feature_cols,
            cfg.target_column,
            cfg.id_column,
            split_label,
            thresholds,
            cfg.standardize_targets if task == "regression" else False,
            y_mean,
            y_std,
            cfg.target_transform if task == "regression" else "none",
        )

        predictions_path = results_dir / cfg.predictions_filename
        preds_df.to_csv(predictions_path, index=False)
        run_logger.info("Wrote predictions to %s", predictions_path)

        metrics_path = results_dir / cfg.metrics_filename
        metrics_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
        results_path = results_dir / cfg.results_filename
        results_summary = {
            "model": cfg.model_name,
            "task": task,
            "train_rows": len(y_train),
            "predict_rows": len(preds_df),
        }
        results_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

        paths = {
            "predictions_csv": predictions_path,
            "metrics_json": metrics_path,
            "results_json": results_path,
            "model_artifact": model_path,
            "model_card": write_card(results_dir, bundle, file_sha256(model_path), cfg.target_column),
            "log": log_path,
        }
        extra = {
            "retained_sha256": {"model_artifact": file_sha256(model_path), "predictions_csv": file_sha256(predictions_path)},
            "feature_columns": feature_cols,
            "target_column": cfg.target_column,
            "model": cfg.model_name,
            "task": task,
            "positive_class": pos_class,
            "class_count": len(np.unique(y_train)) if task == "classification" else 0,
        }
        return metrics_out, extra, paths

    def _predict_only_chunked(
        self,
        cfg: ModelZooConfig,
        bundle: FittedModelBundle,
        feature_cols: list[str],
        predictions_path: Path,
        run_logger: logging.Logger,
    ) -> tuple[dict[str, Any], int]:
        """Stream prediction in chunks to reduce memory usage on large CSVs."""
        chunk_size = cfg.predict_chunk_rows or 50000
        reader = pd.read_csv(cfg.test_path, dtype={cfg.id_column: str} if cfg.id_column else None, chunksize=chunk_size)
        header_written = False
        total_rows = 0
        regression_agg: RegressionAggregator | None = None
        class_agg: ClassificationAggregator | None = None
        classes_cache: np.ndarray | None = None

        for idx, predict_df in enumerate(reader, start=1):
            X_chunk = self._build_feature_matrix(
                predict_df,
                feature_cols,
                bundle.smiles_column,
                bundle.fingerprint_types,
                bundle.fp_bits,
                bundle.fp_radius,
                bundle.fp_use_chirality,
            )
            preds_df, _ = self._predict_and_format(
                bundle,
                None,
                None,
                X_chunk,
                predict_df,
                feature_cols,
                cfg.target_column,
                cfg.id_column,
                has_split=False,
                thresholds=bundle.classification_thresholds,
                standardize_targets=bundle.task == "regression" and bundle.y_std is not None and bundle.y_std > 0,
                y_mean=bundle.y_mean or 0.0,
                y_std=bundle.y_std or 1.0,
                target_transform=bundle.target_transform if bundle.task == "regression" else "none",
            )
            preds_df.to_csv(predictions_path, mode="a", header=not header_written, index=False)
            header_written = True
            total_rows += len(preds_df)
            run_logger.info("Predicted chunk %s rows=%s total=%s", idx, len(preds_df), total_rows)

            if cfg.target_column in predict_df.columns:
                if bundle.task == "regression":
                    if regression_agg is None:
                        regression_agg = RegressionAggregator()
                    regression_agg.update(preds_df["y_true"], preds_df["y_pred"])
                else:
                    if class_agg is None:
                        class_agg = ClassificationAggregator()
                    y_true_used = preds_df["y_true"]
                    if "y_true_class" in preds_df:
                        y_true_used = preds_df["y_true_class"]
                    proba_cols = [c for c in preds_df.columns if c.startswith("proba_")]
                    proba = None
                    if proba_cols:
                        proba = preds_df[proba_cols].to_numpy()
                        if classes_cache is None:
                            classes_cache = np.asarray(bundle.pipeline.classes_)
                    y_pred = preds_df["y_pred"].to_numpy()
                    class_agg.update(
                        y_true_used.to_numpy(),
                        y_pred,
                        proba,
                        classes_cache,
                    )

        metrics_out: dict[str, Any] = {"mode": "predict", "chunk_size": chunk_size, "rows": total_rows}
        if regression_agg is not None:
            metrics_out.update(regression_agg.finalize())
        if class_agg is not None:
            metrics_out.update(class_agg.finalize())
        return metrics_out, total_rows

    def _predict_only(
        self, expected: str | None, results_dir: Path, artifacts_dir: Path, log_path: Path, run_logger: logging.Logger
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        if cfg.test_path is None:
            raise ValueError("test_path is required in predict mode.")
        bundle = self._load_model_bundle(expected, cfg, results_dir, artifacts_dir)
        feature_cols = bundle.feature_columns

        predictions_path = results_dir / cfg.predictions_filename
        metrics_path = results_dir / cfg.metrics_filename
        results_path = results_dir / cfg.results_filename
        model_artifact_path = self._resolve_model_path(cfg.model_path, results_dir, artifacts_dir)

        if cfg.predict_chunk_rows:
            metrics_out, total_rows = self._predict_only_chunked(
                cfg,
                bundle,
                feature_cols,
                predictions_path,
                run_logger,
            )
        else:
            predict_df = pd.read_csv(cfg.test_path, dtype={cfg.id_column: str} if cfg.id_column else None)
            run_logger.info("Loaded prediction rows=%s from %s", len(predict_df), cfg.test_path)
            X_test = self._build_feature_matrix(
                predict_df,
                feature_cols,
                bundle.smiles_column,
                bundle.fingerprint_types,
                bundle.fp_bits,
                bundle.fp_radius,
                bundle.fp_use_chirality,
            )
            preds_df, metrics_out = self._predict_and_format(
                bundle,
                None,
                None,
                X_test,
                predict_df,
                feature_cols,
                cfg.target_column,
                cfg.id_column,
                has_split=False,
                thresholds=bundle.classification_thresholds,
                standardize_targets=bundle.task == "regression" and bundle.y_std is not None and bundle.y_std > 0,
                y_mean=bundle.y_mean or 0.0,
                y_std=bundle.y_std or 1.0,
                target_transform=bundle.target_transform if bundle.task == "regression" else "none",
            )
            preds_df.to_csv(predictions_path, index=False)
            total_rows = len(preds_df)
            run_logger.info("Wrote predictions to %s", predictions_path)

        metrics_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
        results_summary = {
            "model": bundle.model_name,
            "task": bundle.task,
            "predict_rows": total_rows,
            "mode": "predict",
        }
        results_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

        paths = {
            "predictions_csv": predictions_path,
            "metrics_json": metrics_path,
            "results_json": results_path,
            "model_card": write_card(results_dir, bundle, expected or file_sha256(model_artifact_path), cfg.target_column),
            **({"model_artifact": model_artifact_path} if expected is None else {}),
            "log": log_path,
        }
        extra = {
            "feature_columns": feature_cols,
            "target_column": cfg.target_column,
            "model": bundle.model_name,
            "task": bundle.task,
            "mode": "predict",
        }
        return metrics_out, extra, paths

    def _predict_and_format(
        self,
        bundle: FittedModelBundle,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        predict_df: pd.DataFrame,
        feature_cols: list[str],
        target_column: str,
        id_column: str | None,
        has_split: bool,
        thresholds: list[float] | None,
        standardize_targets: bool,
        y_mean: float,
        y_std: float,
        target_transform: Literal["none", "log", "log1p"],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        task = bundle.task
        pipeline = bundle.pipeline
        y_pred = pipeline.predict(X_test)

        if id_column and id_column in predict_df.columns:
            ids = predict_df[id_column].to_numpy()
        else:
            ids = predict_df.index.to_numpy()

        preds = pd.DataFrame({"id": ids, "source_row": predict_df.index.to_numpy() + 1, "split": "test" if has_split else "predict"})
        if bundle.smiles_column and bundle.smiles_column in predict_df.columns:
            preds["smiles"] = predict_df[bundle.smiles_column].astype(str).to_numpy()
        y_true_used = None
        if target_column in predict_df.columns:
            y_true_raw = predict_df[target_column].to_numpy()
            preds["y_true"] = y_true_raw
            if thresholds is not None and task == "classification":
                y_true_used = np.digitize(y_true_raw, thresholds)
                preds["y_true_class"] = y_true_used
            else:
                y_true_used = y_true_raw
        preds["y_pred"] = y_pred

        metrics_out: dict[str, Any] = {}
        if task == "regression":
            # y_pred is initially in "model space":
            # - if target_transform != 'none': transformed target (e.g. log(y))
            # - if standardize_targets: standardized transformed target
            y_pred_model = y_pred
            y_pred_space = y_pred_model
            if standardize_targets and y_std > 0:
                y_pred_space = y_pred_space * y_std + y_mean
            y_pred_final = self._invert_target_transform(y_pred_space, target_transform)
            preds["y_pred"] = y_pred_final
            y_pred = y_pred_final

            # Compute predictive uncertainty where available, staying consistent with preprocessing.
            # We need X transformed up to the final estimator for per-estimator/GPR access.
            X_model = X_test
            for _, step in pipeline.steps[:-1]:
                if hasattr(step, "transform"):
                    X_model = step.transform(X_model)
            model = pipeline.steps[-1][1]

            std_space: np.ndarray | None = None
            if hasattr(model, "estimators_"):
                estimators = model.estimators_
                tree_preds = np.stack([est.predict(X_model) for est in estimators], axis=0)
                std_space = tree_preds.std(axis=0)
            elif isinstance(model, GaussianProcessRegressor):
                _, gp_std = model.predict(X_model, return_std=True)
                std_space = gp_std

            if std_space is not None:
                if standardize_targets and y_std > 0:
                    std_space = std_space * y_std
                if target_transform in {"log", "log1p"}:
                    # If Z ~ N(mu, var) and Y = exp(Z) (log) or Y = exp(Z)-1 (log1p):
                    # Var[Y] = (exp(var)-1)*exp(2mu+var). RMSE/std use sqrt(var).
                    mu = y_pred_space
                    var = np.square(std_space)
                    var_lin = np.expm1(var) * np.exp(2 * mu + var)
                    preds["y_variance_linear"] = var_lin
                    preds["y_std_linear"] = np.sqrt(np.maximum(var_lin, 0.0))
                    preds["y_std"] = preds["y_std_linear"]
                else:
                    preds["y_std"] = std_space

            if y_true_used is not None:
                y_true = y_true_used
                metrics_out.update(
                    {
                        "mae": float(metrics.mean_absolute_error(y_true, y_pred)),
                        "rmse": float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))),
                        **({"r2": float(metrics.r2_score(y_true, y_pred))} if len(y_true) > 1 and np.ptp(y_true) else {}),
                    }
                )
        else:
            proba = None
            if hasattr(pipeline, "predict_proba"):
                proba = pipeline.predict_proba(X_test)
                for i in range(proba.shape[1]):
                    preds[f"proba_{i}"] = proba[:, i]
                preds["confidence"] = proba.max(axis=1)
                preds["entropy"] = -(proba * np.log(np.clip(proba, 1e-12, 1))).sum(axis=1)

            # Default class predictions
            preds["y_pred"] = pipeline.predict(X_test)

            # Apply stored decision threshold for binary classifiers when probabilities are available
            if proba is not None and proba.shape[1] == 2 and getattr(bundle, "decision_threshold", None) is not None:
                classes = None
                try:
                    classes = pipeline[-1].classes_
                except Exception:
                    try:
                        classes = pipeline.classes_
                    except Exception:
                        pass
                if classes is None:
                    classes = np.array([0, 1])
                pos_class_val = bundle.positive_class
                if pos_class_val is None:
                    pos_class_val = classes[1] if len(classes) > 1 else classes[0]
                if pos_class_val in classes:
                    pos_idx = int(np.where(classes == pos_class_val)[0][0])
                else:
                    pos_idx = 1 if len(classes) > 1 else 0
                neg_idx = 1 - pos_idx if len(classes) > 1 else 0
                pos_probs = proba[:, pos_idx]
                threshold = float(bundle.decision_threshold)
                chosen = np.where(pos_probs >= threshold, classes[pos_idx], classes[neg_idx])
                preds["y_pred"] = chosen

            if y_true_used is not None:
                y_true = y_true_used
                metrics_out.update(
                    {
                        "accuracy": float(metrics.accuracy_score(y_true, preds["y_pred"])),
                    }
                )
                if "proba_0" in preds:
                    metrics_out["log_loss"] = float(metrics.log_loss(y_true, proba, labels=pipeline.classes_))
                if len(np.unique(y_true)) == 2 and proba is not None and proba.shape[1] == 2:
                    metrics_out["roc_auc"] = float(metrics.roc_auc_score(y_true, preds["proba_1"]))
        return preds, metrics_out

    def _build_pipeline(self, task: str, model_name: str, model_params: dict[str, Any]) -> Pipeline:
        entry = MODEL_REGISTRY[model_name]
        allowed_task, uses_task, factory = entry
        if allowed_task != "both" and allowed_task != task:
            raise ValueError(f"Model '{model_name}' does not support task '{task}'.")
        if factory == "xgboost":
            try:
                import xgboost as xgb  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "xgboost is required for model_name='xgboost'. Install with pip install xgboost or extras."
                ) from exc
            if task == "regression":
                estimator = xgb.XGBRegressor(**model_params)
            else:
                estimator = xgb.XGBClassifier(**model_params)
        else:
            estimator = factory(model_params, task) if uses_task else factory(model_params)
        steps = []
        if model_name in {"svm", "ridge", "lasso", "elasticnet", "bayesian_ridge", "logistic_regression", "knn", "gaussian_process"}:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        return Pipeline(steps)

    def _resolve_model_path(self, model_path: Path | None, results_dir: Path, artifacts_dir: Path) -> Path:
        if model_path is None:
            return artifacts_dir / "model.joblib"
        if model_path.is_absolute():
            return model_path
        if model_path.parts and model_path.parts[0] == "artifacts":
            return results_dir.parent / model_path
        return artifacts_dir / model_path

    def _load_model_bundle(self, expected: str | None, cfg: ModelZooConfig, results_dir: Path, artifacts_dir: Path) -> FittedModelBundle:
        model_path = self._resolve_model_path(cfg.model_path, results_dir, artifacts_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        bundle = load_model(model_path, expected)
        if not isinstance(bundle, FittedModelBundle):
            raise ValueError("Loaded model is not a FittedModelBundle.")
        if not hasattr(bundle, "positive_class"):
            bundle.positive_class = cfg.positive_class
        if not hasattr(bundle, "decision_threshold"):
            bundle.decision_threshold = None
        if not hasattr(bundle, "target_transform"):
            # Backward compatibility with legacy bundles that stored log_targets.
            bundle.target_transform = "log" if getattr(bundle, "log_targets", False) else "none"
        if expected and (cfg.feature_columns != bundle.feature_columns or cfg.smiles_column != bundle.smiles_column):
            raise ValueError("Reviewed feature columns differ from the fitted model")
        return bundle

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

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        smiles_column: str | None,
        fingerprint_types: list[str],
        fp_bits: int,
        fp_radius: int,
        fp_use_chirality: bool,
    ) -> np.ndarray:
        parts: list[np.ndarray] = []
        if feature_cols:
            parts.append(df[feature_cols].to_numpy(dtype=float))
        if smiles_column:
            smiles_values = df[smiles_column].astype(str).tolist()
            fps = fingerprints_from_smiles(
                smiles_values,
                fingerprint_types=fingerprint_types,
                n_bits=fp_bits,
                radius=fp_radius,
                use_chirality=fp_use_chirality,
            )
            parts.append(fps)
        if not parts:
            raise ValueError("No features available; provide feature_columns or smiles_column.")
        return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    def _time_based_split(
        self,
        df: pd.DataFrame,
        X: np.ndarray,
        y: np.ndarray,
        time_column: str,
        test_size: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if time_column not in df.columns:
            raise ValueError(f"time_column '{time_column}' not found in data.")
        try:
            times = pd.to_datetime(df[time_column], errors="coerce")
        except Exception:
            times = pd.to_datetime(df[time_column], errors="coerce", format=None)
        if times.isna().all():
            raise ValueError(f"Could not parse time_column '{time_column}' into datetime.")

        order = np.argsort(times.fillna(pd.Timestamp.min).to_numpy())
        n = len(order)
        n_test = max(1, int(np.ceil(n * test_size)))
        test_idx = order[-n_test:]
        train_idx = order[: n - n_test]

        return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx
