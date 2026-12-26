"""Workflow and config for the Simple GP tool."""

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
from pydantic import Field, field_validator, model_validator

from caddforge.core.execution import default_run_directory
from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.filesystem import file_sha256
from ..model_io import load_model, reviewed_digest, write_card
from ..tables import TableConfig, read_table
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from .fingerprints import fingerprints_from_smiles
from .gp_simple import KernelFunc, SimpleGP, rbf_kernel, tanimoto_kernel

logger = logging.getLogger(__name__)


class SimpleGPConfig(TableConfig):  # type: ignore[misc]
    """Configuration for lightweight Gaussian Process regression.

    Supports mixed feature sources (explicit columns plus optional SMILES fingerprints),
    log-space training with optional dropping of non-positive targets, and lightweight
    reporting/plotting hooks.
    """

    train_path: Path | None = Field(default=None, description="CSV with training data including target column.")
    target_column: str = Field(description="Column name containing the regression target.")
    feature_columns: list[str] | None = Field(
        default=None,
        description="Explicit feature columns. If omitted, all non-target columns are used.",
    )
    ignore_columns: list[str] = Field(
        default_factory=list,
        description="Columns to exclude from automatic feature selection.",
    )
    test_path: Path | None = Field(
        default=None,
        description="Optional CSV for evaluation/prediction. If omitted, predict on the training set.",
    )
    smiles_column: str | None = Field(
        default=None,
        description="Optional SMILES column used to auto-generate fingerprints.",
    )
    fingerprint_types: list[str] = Field(
        default_factory=lambda: ["morgan", "atompair", "featmorgan"],
        description="Fingerprints to concatenate when using smiles_column.",
    )
    fp_bits: int = Field(default=2048, ge=1, description="Bits per fingerprint type.")
    fp_radius: int = Field(default=2, ge=1, description="Radius for (feat)Morgan fingerprints.")
    fp_use_chirality: bool = Field(default=True, description="Include chirality in fingerprints.")
    kernel: str = Field(
        default="tanimoto",
        description="Kernel to use: 'tanimoto' (default) or 'rbf'.",
    )
    kernel_power: int = Field(
        default=4,
        description="Power for Tanimoto kernel (ignored for RBF).",
    )
    length_scale: float = Field(
        default=1.0,
        gt=0,
        description="Length scale for RBF kernel (ignored for Tanimoto).",
    )
    noise: float = Field(
        default=0.1,
        ge=0.0,
        description="Observation noise variance (diagonal term) added to Kxx.",
    )
    standardize_targets: bool = Field(
        default=False,
        description="Center and scale targets before fitting for numerical stability.",
    )
    predictions_filename: str = Field(
        default="predictions.csv",
        description="Filename (under results/) for exported predictions.",
    )
    log_targets: bool = Field(
        default=False,
        description="Apply natural log to targets before fitting (for strictly positive targets).",
    )
    drop_non_positive_targets: bool = Field(
        default=True,
        description="When log_targets is True, drop rows with non-positive targets instead of failing.",
    )
    save_report: bool = Field(default=True, description="Write a JSON report with train/test metrics.")
    report_filename: str = Field(default="results.json", description="Filename for the report (under results/).")
    generate_scatter_plot: bool = Field(
        default=True,
        description="If csv-scatter is available and targets are present, render a target vs gp_mean plot.",
    )
    scatter_filename: str = Field(
        default="gp_scatter.html",
        description="Filename for the optional scatter plot (under results/).",
    )
    mode: Literal["train", "predict"] = Field(
        default="train",
        description="Training (fit + predict) or prediction-only using a serialized model.",
    )
    model_path: Path | None = Field(
        default=None,
        description="Path to save/load the serialized model (relative paths go under results/).",
    )
    id_column: str | None = Field(
        default=None,
        description="Optional ID column to carry into predictions; defaults to row index if missing.",
    )
    use_pca: bool = Field(
        default=False,
        description="Reduce feature dimensions with PCA before GP (forces RBF kernel).",
    )
    pca_n_components: int | None = Field(
        default=None,
        ge=1,
        description="Number of PCA components; defaults to min(n_samples, n_features).",
    )
    pca_standardize: bool = Field(
        default=True,
        description="Center and scale features before PCA.",
    )

    @field_validator("fingerprint_types")
    @classmethod
    def _validate_fingerprints(cls, value: list[str]) -> list[str]:
        allowed = {"morgan", "atompair", "featmorgan"}
        normalized = [item.lower() for item in value]
        unknown = [item for item in normalized if item not in allowed]
        if unknown:
            raise ValueError(f"Unsupported fingerprint types {unknown}; allowed: {sorted(allowed)}")
        return normalized

    @field_validator("ignore_columns", mode="before")
    @classmethod
    def _normalize_ignore(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    @model_validator(mode="after")
    def _validate_paths(self) -> "SimpleGPConfig":
        for field in (self.target_column, self.id_column):
            if field and (field.startswith("gp_") or field in {"source_row", "split", "y_pred", "y_std", "y_std_linear", "y_variance_linear", "y_observation_std"}):
                raise ValueError(f"Reserved prediction column {field}")
        if self.mode == "train" and not self.train_path:
            raise ValueError("train_path is required in train mode.")
        if self.mode == "predict" and not self.test_path:
            raise ValueError("test_path (data for prediction) is required in predict mode.")
        if self.smiles_column and not self.fingerprint_types:
            raise ValueError("fingerprint_types must be provided when smiles_column is set.")
        return self

    @model_validator(mode="before")
    @classmethod
    def _alias_predict_path(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Accept legacy 'predict_path' key and map it to test_path."""
        if "predict_path" in values and "test_path" not in values:
            values["test_path"] = values["predict_path"]
        return values

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "train_path": "train.csv",
                "target_column": "y",
                "feature_columns": ["f1", "f2", "f3"],
                "test_path": "test.csv",
                "kernel": "tanimoto",
                "kernel_power": 4,
                "noise": 0.1,
                "log_targets": False,
                "use_pca": False,
                "pca_n_components": None,
                "pca_standardize": True,
                "mode": "train",
                "model_path": "simple_gp_model.joblib",
            }
        )
        return example


class SimpleGPWorkflow(Workflow):  # type: ignore[misc]
    """Workflow that trains and predicts with a minimal GP model.

    Key behaviors:
    - Optional log-space fitting (with filtering of non-positive targets).
    - Variances are kept in model space for interpretability; linear-space variances
      are additionally provided when log targets are used.
    - Optional scatter plot via csv-scatter if available.
    """

    tool_name = "simple-gp"
    section = "ml"

    def __init__(self, config: SimpleGPConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        """Create and register a new simple-GP job with its run directory."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "kernel": self.config.kernel},
        )
        job.save_metadata(run_dir / "metadata.json")
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Fit or load the GP model, generate predictions, and write artifacts."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "stdout.log"
        run_logger, handler = self._setup_logger(log_path, job.id)

        run_logger.info("Starting Simple GP run for job %s", job.id)
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        report_stage("Gaussian process predictions")
        try:
            if self.config.mode == "predict":
                metrics, extra, paths = self._predict_only(reviewed_digest(job), results_dir, log_path, run_logger)
            else:
                metrics, extra, paths = self._fit_and_predict(results_dir, log_path, run_logger)
            extra.setdefault("retained_sha256", {})["predictions_csv"] = file_sha256(paths["predictions_csv"])
            status = JobStatus.COMPLETED
        except Exception as exc:  # pragma: no cover - defensive logging
            run_logger.exception("Simple GP run failed")
            status = JobStatus.FAILED
            metrics = {"error": str(exc)}
            extra = {"traceback": repr(exc)}
            paths = {}
            log_path.write_text(f"Error: {exc}\n", encoding="utf-8")

        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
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

    def _write_config(self, path: Path) -> None:
        """Persist validated config to disk for provenance."""
        data = self.config.model_dump()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _fit_and_predict(
        self, results_dir: Path, log_path: Path, run_logger: logging.Logger
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        train_df = read_table(cfg.train_path, cfg.id_column, ignored=cfg.ignore_columns)
        predict_df = read_table(cfg.test_path, cfg.id_column) if cfg.test_path else train_df.copy()
        run_logger.info("Loaded training rows=%s from %s", len(train_df), cfg.train_path)
        if cfg.test_path:
            run_logger.info("Loaded prediction rows=%s from %s", len(predict_df), cfg.test_path)
        else:
            run_logger.info("No test_path provided; will predict on training data.")

        if cfg.use_pca and cfg.kernel.lower() != "rbf":
            raise ValueError("use_pca=True requires kernel='rbf' (PCA is intended for RBF kernels).")

        ignored = {*cfg.ignore_columns, cfg.target_column, cfg.id_column}
        if cfg.smiles_column:
            ignored.add(cfg.smiles_column)
        default_feature_cols = [c for c in train_df.columns if c not in ignored]
        feature_cols = cfg.feature_columns or default_feature_cols
        if cfg.target_column not in train_df.columns:
            raise ValueError(f"Target column '{cfg.target_column}' not found in training data.")
        if cfg.smiles_column and cfg.smiles_column not in train_df.columns:
            raise ValueError(f"SMILES column '{cfg.smiles_column}' not found in training data.")
        if cfg.smiles_column and cfg.test_path and cfg.smiles_column not in predict_df.columns:
            raise ValueError(f"SMILES column '{cfg.smiles_column}' not found in predict data.")
        missing_features = [col for col in feature_cols if col not in train_df.columns]
        if feature_cols and missing_features:
            raise ValueError(f"Feature columns missing from training data: {missing_features}")
        missing_predict = [col for col in feature_cols if col not in predict_df.columns]
        if feature_cols and missing_predict:
            raise ValueError(f"Feature columns missing from predict data: {missing_predict}")

        X_train = self._build_feature_matrix(train_df, feature_cols)
        y_train_original = train_df[cfg.target_column].to_numpy(dtype=float).reshape(-1)
        y_train = y_train_original.copy()
        if not np.isfinite(y_train).all():
            raise ValueError("Training targets must be finite")
        train_df_effective = train_df
        if cfg.log_targets:
            non_pos_mask = y_train <= 0
            if np.any(non_pos_mask):
                if cfg.drop_non_positive_targets:
                    run_logger.info(
                        "Dropping %s non-positive targets before log transform.",
                        int(np.sum(non_pos_mask)),
                    )
                    keep_mask = ~non_pos_mask
                    X_train = X_train[keep_mask]
                    y_train = y_train[keep_mask]
                    y_train_original = y_train_original[keep_mask]
                    train_df_effective = train_df.loc[keep_mask].copy()
                else:
                    raise ValueError("log_targets=True requires strictly positive targets.")
            y_train = np.log(y_train)
        X_pred = self._build_feature_matrix(predict_df, feature_cols)

        y_mean = float(np.mean(y_train)) if cfg.standardize_targets else 0.0
        y_std = float(np.std(y_train)) if cfg.standardize_targets else 1.0
        if cfg.standardize_targets and y_std > 0:
            y_train_std = (y_train - y_mean) / y_std
        else:
            y_train_std = y_train

        kernel, kernel_kwargs = self._build_kernel(cfg)
        model = SimpleGP(kernel, noise=cfg.noise, **kernel_kwargs)
        run_logger.info(
            "Fitting model with kernel=%s, noise=%.4f, n_train=%s, features=%s",
            cfg.kernel,
            cfg.noise,
            len(train_df_effective),
            feature_cols,
        )
        X_train_fit, X_pred_fit, pca_info, pca_bundle = self._maybe_apply_pca(
            cfg, X_train, X_pred, run_logger
        )

        model.fit(X_train_fit, y_train_std)

        mu_pred_std, var_pred_model = model.predict(X_pred_fit, diag_only=True)
        if cfg.standardize_targets and y_std > 0:
            mu_pred = mu_pred_std * y_std + y_mean
            var_pred_model = var_pred_model * (y_std ** 2)
        else:
            mu_pred = mu_pred_std

        mu_train_std, var_train_model = model.predict(X_train_fit, diag_only=True)
        mu_train = mu_train_std * y_std + y_mean if cfg.standardize_targets and y_std > 0 else mu_train_std
        residuals = y_train_original - mu_train
        train_mae = float(np.mean(np.abs(residuals)))
        train_rmse = float(np.sqrt(np.mean(residuals ** 2)))

        var_pred_model = np.maximum(var_pred_model, 0.0)
        if cfg.standardize_targets and y_std > 0:
            var_train_model *= y_std ** 2
        var_train_model = np.maximum(var_train_model, 0.0)
        var_pred_linear: np.ndarray | None = None
        var_train_linear: np.ndarray | None = None

        noise_variance = self._scaled_noise_variance(y_std)
        var_pred_observation = np.maximum(var_pred_model + noise_variance, 0.0)

        var_pred_observation_linear: np.ndarray | None = None

        if cfg.log_targets:
            mu_pred_log = mu_pred
            # Convert predictions/variances back to original space (log-normal).
            mu_pred, var_pred_linear = self._log_normal_to_linear(mu_pred_log, var_pred_model)
            _, var_pred_observation_linear = self._log_normal_to_linear(
                mu_pred_log, var_pred_observation
            )

            mu_train_orig, var_train_linear = self._log_normal_to_linear(mu_train, var_train_model)
            y_true_train = train_df_effective[cfg.target_column].to_numpy(dtype=float).reshape(-1)
            residuals = y_true_train - mu_train_orig
            train_mae = float(np.mean(np.abs(residuals)))
            train_rmse = float(np.sqrt(np.mean(residuals ** 2)))
        else:
            if cfg.standardize_targets and y_std > 0:
                y_train = y_train * y_std + y_mean

        # Ensure non-negative variances after transformations
        if var_pred_linear is not None:
            var_pred_linear = np.maximum(var_pred_linear, 0.0)
        if var_pred_observation_linear is not None:
            var_pred_observation_linear = np.maximum(var_pred_observation_linear, 0.0)

        predictions = predict_df.copy()
        self._identify(predictions, cfg.id_column)
        split_label = "train" if cfg.test_path is None else "test"
        predictions.insert(1, "split", split_label)
        if cfg.test_path is None:
            predictions.loc[~predictions.index.isin(train_df_effective.index), "split"] = "excluded"

        if cfg.smiles_column and cfg.smiles_column in predict_df.columns:
            predictions["smiles"] = predict_df[cfg.smiles_column].astype(str).to_numpy()

        predictions["y_pred"] = mu_pred
        predictions["gp_mean"] = mu_pred  # backward compatibility
        if cfg.test_path is None:
            predictions["y_true"] = train_df[cfg.target_column].to_numpy(dtype=float)
        elif cfg.target_column in predict_df.columns:
            predictions["y_true"] = predict_df[cfg.target_column].to_numpy(dtype=float)

        # gp_variance reflects model-space uncertainty (log-space when log_targets is True)
        predictions["gp_variance"] = var_pred_model
        predictions["gp_std"] = np.sqrt(var_pred_model)
        predictions["y_std"] = predictions["gp_std"]
        predictions["gp_observation_variance"] = var_pred_observation
        predictions["gp_observation_std"] = np.sqrt(var_pred_observation)
        predictions["y_observation_std"] = predictions["gp_observation_std"]
        if var_pred_linear is not None:
            predictions["gp_variance_linear"] = var_pred_linear
            predictions["gp_std_linear"] = np.sqrt(var_pred_linear)
            predictions["y_variance_linear"] = var_pred_linear
            predictions["y_std_linear"] = predictions["gp_std_linear"]
        if var_pred_observation_linear is not None:
            predictions["gp_observation_variance_linear"] = var_pred_observation_linear
            predictions["gp_observation_std_linear"] = np.sqrt(var_pred_observation_linear)

        predictions_path = results_dir / cfg.predictions_filename
        predictions.to_csv(predictions_path, index=False)
        run_logger.info("Wrote predictions to %s", predictions_path)

        artifacts_dir = results_dir.parent / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        report_path: Path | None = None
        test_metrics: dict[str, float] | None = None
        if cfg.save_report:
            if cfg.test_path is not None:
                test_metrics = self._maybe_compute_test_metrics(predict_df, mu_pred, cfg.target_column)
            report = {
                "train": {"mae": train_mae, "rmse": train_rmse},
                "test": test_metrics or {},
                "kernel": cfg.kernel,
                "fingerprints": {
                    "enabled": bool(cfg.smiles_column),
                    "types": cfg.fingerprint_types if cfg.smiles_column else [],
                    "bits_per_type": cfg.fp_bits,
                    "radius": cfg.fp_radius,
                    "use_chirality": cfg.fp_use_chirality,
                },
                "feature_columns": feature_cols,
                "target_column": cfg.target_column,
                "train_rows": len(train_df_effective),
                "predict_rows": len(predictions),
            }
            report_path = results_dir / cfg.report_filename
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            run_logger.info("Wrote results to %s", report_path)

        metrics = {
            "train_samples": len(train_df_effective),
            "predict_samples": len(predictions),
            "train_mae": train_mae,
            "train_rmse": train_rmse,
        }
        if test_metrics:
            metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
        extra = {
            "feature_columns": feature_cols,
            "target_column": cfg.target_column,
            "kernel": cfg.kernel,
            "test_path": str(cfg.test_path) if cfg.test_path else None,
        }
        if pca_info:
            extra["pca"] = pca_info
        artifact, fitted = self._save_model_bundle(
            cfg,
            results_dir,
            feature_cols,
            model,
            y_mean,
            y_std,
            pca_bundle,
        )
        paths = {
            "predictions_csv": predictions_path,
            "log": log_path,
        }
        paths["model_artifact"] = artifact
        paths["model_card"] = write_card(results_dir, fitted, file_sha256(artifact), cfg.target_column)
        extra["retained_sha256"] = {"model_artifact": file_sha256(artifact)}
        if report_path:
            paths["results_json"] = report_path
            metrics_path = results_dir / "metrics.json"
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            paths["metrics_json"] = metrics_path
        scatter_path = self._maybe_generate_scatter(predictions, predictions_path, results_dir, run_logger)
        if scatter_path:
            paths["scatter_html"] = scatter_path
        return metrics, extra, paths

    def _predict_only(
        self, expected: str | None, results_dir: Path, log_path: Path, run_logger: logging.Logger
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        run_dir = results_dir.parent
        predict_path = cfg.test_path
        if predict_path is None:
            raise ValueError("test_path is required in predict mode.")
        predict_df = read_table(predict_path, cfg.id_column)
        run_logger.info("Loaded prediction rows=%s from %s", len(predict_df), predict_path)

        bundle = self._load_model_bundle(expected, cfg, results_dir)
        feature_cols = bundle.feature_columns
        if cfg.smiles_column and cfg.smiles_column not in predict_df.columns:
            raise ValueError(f"SMILES column '{cfg.smiles_column}' not found in predict data.")
        missing_predict = [col for col in feature_cols if col not in predict_df.columns]
        if feature_cols and missing_predict:
            raise ValueError(f"Feature columns missing from predict data: {missing_predict}")

        X_pred = self._build_feature_matrix(
            predict_df,
            feature_cols,
            smiles_column=bundle.smiles_column,
            fingerprint_types=bundle.fingerprint_types,
            fp_bits=bundle.fp_bits,
            fp_radius=bundle.fp_radius,
            fp_use_chirality=bundle.fp_use_chirality,
        )

        X_pred_proc = X_pred
        if bundle.use_pca:
            scaler = bundle.feature_scaler
            pca = bundle.pca_model
            if scaler is None or pca is None:
                raise ValueError("Model bundle missing scaler/pca while use_pca=True.")
            X_pred_scaled = scaler.transform(X_pred_proc)
            X_pred_proc = pca.transform(X_pred_scaled)

        mu_pred_std, var_pred_model = bundle.model.predict(X_pred_proc, diag_only=True)

        if bundle.standardize_targets and bundle.y_std > 0:
            mu_pred = mu_pred_std * bundle.y_std + bundle.y_mean
            var_pred_model = var_pred_model * (bundle.y_std ** 2)
        else:
            mu_pred = mu_pred_std

        var_pred_linear: np.ndarray | None = None
        var_pred_observation_linear: np.ndarray | None = None

        noise_variance = bundle.noise_variance
        var_pred_model = np.maximum(var_pred_model, 0.0)
        var_pred_observation = np.maximum(var_pred_model + noise_variance, 0.0)

        if bundle.log_targets:
            mu_pred_log = mu_pred
            mu_pred, var_pred_linear = self._log_normal_to_linear(mu_pred_log, var_pred_model)
            _, var_pred_observation_linear = self._log_normal_to_linear(
                mu_pred_log, var_pred_observation
            )

        predictions = predict_df.copy()
        self._identify(predictions, cfg.id_column)
        predictions["y_pred"] = mu_pred
        predictions["gp_mean"] = mu_pred
        predictions["gp_variance"] = var_pred_model
        predictions["gp_std"] = np.sqrt(var_pred_model)
        predictions["gp_observation_variance"] = var_pred_observation
        predictions["gp_observation_std"] = np.sqrt(var_pred_observation)
        if var_pred_linear is not None:
            predictions["gp_variance_linear"] = np.maximum(var_pred_linear, 0.0)
            predictions["gp_std_linear"] = np.sqrt(np.maximum(var_pred_linear, 0.0))
        if var_pred_observation_linear is not None:
            predictions["gp_observation_variance_linear"] = np.maximum(
                var_pred_observation_linear, 0.0
            )
            predictions["gp_observation_std_linear"] = np.sqrt(
                np.maximum(var_pred_observation_linear, 0.0)
            )

        if cfg.target_column in predict_df.columns:
            predictions["y_true"] = predict_df[cfg.target_column].to_numpy(dtype=float)

        predictions_path = results_dir / cfg.predictions_filename
        predictions.to_csv(predictions_path, index=False)
        run_logger.info("Wrote predictions to %s", predictions_path)

        test_metrics = self._maybe_compute_test_metrics(predict_df, mu_pred, cfg.target_column)
        metrics: dict[str, Any] = {"predict_samples": len(predictions)}
        if test_metrics:
            metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

        extra = {
            "feature_columns": feature_cols,
            "target_column": cfg.target_column,
            "kernel": bundle.kernel,
            "pca": bundle.pca_info(),
            "mode": "predict",
        }
        paths = {
            "predictions_csv": predictions_path,
            "log": log_path,
        }
        model_path = cfg.model_path or (results_dir.parent / "artifacts" / "simple_gp_model.joblib").resolve()
        paths["model_card"] = write_card(results_dir, bundle, expected or file_sha256(results_dir / model_path), cfg.target_column)
        paths["metrics_json"] = results_dir / "metrics.json"
        paths["metrics_json"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics, extra, paths

    @staticmethod
    def _identify(predictions: pd.DataFrame, column: str | None) -> None:
        """Keep row identity stable in both training and inference."""
        predictions["source_row"] = predictions.index.to_numpy() + 1
        ids = predictions[column] if column else predictions.get("id", predictions.index)
        if "id" in predictions:
            predictions["id"] = ids
        else:
            predictions.insert(0, "id", ids)

    def _maybe_compute_test_metrics(self, predictions: pd.DataFrame, y_pred: np.ndarray, target_column: str) -> dict[str, float] | None:
        """Compute test metrics if a target column is available in predictions."""
        if target_column not in predictions.columns:
            return None
        y_true = predictions[target_column].to_numpy(dtype=float)
        if not np.isfinite(y_true).all():
            raise ValueError("Evaluation targets must be finite")
        residuals = y_true - y_pred
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        values = {"mae": mae, "rmse": rmse}
        if ss_tot > 0:
            values["r2"] = float(1 - ss_res / ss_tot)
        return values

    def _build_kernel(self, cfg: SimpleGPConfig) -> tuple[KernelFunc, dict[str, Any]]:
        if cfg.kernel.lower() == "tanimoto":
            return tanimoto_kernel, {"power": cfg.kernel_power}
        if cfg.kernel.lower() == "rbf":
            return rbf_kernel, {"length_scale": cfg.length_scale}
        raise ValueError(f"Unsupported kernel '{cfg.kernel}'. Use 'tanimoto' or 'rbf'.")

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory("runs", job_id)

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        smiles_column: str | None = None,
        fingerprint_types: list[str] | None = None,
        fp_bits: int | None = None,
        fp_radius: int | None = None,
        fp_use_chirality: bool | None = None,
    ) -> np.ndarray:
        """Build feature matrix, optionally augmenting with fingerprints."""
        parts: list[np.ndarray] = []
        cfg = self.config
        if feature_cols:
            parts.append(df[feature_cols].to_numpy(dtype=float))
        smiles_col = smiles_column if smiles_column is not None else cfg.smiles_column
        if smiles_col:
            smiles_values = df[smiles_col].astype(str).tolist()
            fps = fingerprints_from_smiles(
                smiles_values,
                fingerprint_types=fingerprint_types or cfg.fingerprint_types,
                n_bits=fp_bits or cfg.fp_bits,
                radius=fp_radius or cfg.fp_radius,
                use_chirality=fp_use_chirality if fp_use_chirality is not None else cfg.fp_use_chirality,
            )
            if len(fps) != len(df):
                raise ValueError("Some SMILES could not be fingerprinted; ensure all rows are valid.")
            parts.append(fps)
        if not parts:
            raise ValueError("No features available. Provide feature_columns and/or a smiles_column.")
        matrix = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        if not np.isfinite(matrix).all():
            raise ValueError("Feature columns must contain finite values")
        return matrix

    def _setup_logger(self, log_path: Path, job_id: str) -> tuple[logging.Logger, logging.Handler | None]:
        """Set up a file-backed logger for a specific job."""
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

    def _maybe_apply_pca(
        self,
        cfg: SimpleGPConfig,
        X_train: np.ndarray,
        X_pred: np.ndarray,
        run_logger: logging.Logger,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None, tuple[Any | None, Any | None] | None]:
        """Optionally project features with PCA before GP fitting."""
        if not cfg.use_pca:
            return X_train, X_pred, None, None

        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler(with_mean=True, with_std=cfg.pca_standardize)
        X_train_scaled = scaler.fit_transform(X_train)
        X_pred_scaled = scaler.transform(X_pred)
        feature_scale = scaler.scale_
        if feature_scale is None:
            feature_scale = np.ones_like(scaler.mean_)

        n_samples, n_features = X_train_scaled.shape
        max_components = min(n_samples, n_features)
        n_components = cfg.pca_n_components or max_components
        n_components = min(n_components, max_components)

        pca = PCA(n_components=n_components, svd_solver="full")
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_pred_pca = pca.transform(X_pred_scaled)

        evr = pca.explained_variance_ratio_
        run_logger.info(
            "Applied PCA: n_components=%s (variance captured=%.4f)",
            n_components,
            float(np.sum(evr)),
        )
        pca_info = {
            "n_components": int(n_components),
            "explained_variance_ratio_sum": float(np.sum(evr)),
            "explained_variance_ratio": evr.tolist(),
            "feature_mean": scaler.mean_.tolist(),
            "feature_scale": feature_scale.tolist(),
        }
        return X_train_pca, X_pred_pca, pca_info, (scaler, pca)

    def _scaled_noise_variance(self, y_std: float) -> float:
        """Return observation noise variance scaled into the current model space."""
        noise_var = float(self.config.noise)
        if self.config.standardize_targets and y_std > 0:
            return noise_var * (y_std ** 2)
        return noise_var
    def _save_model_bundle(
        self,
        cfg: SimpleGPConfig,
        results_dir: Path,
        feature_columns: list[str],
        model: SimpleGP,
        y_mean: float,
        y_std: float,
        pca_bundle: tuple[Any | None, Any | None] | None,
    ) -> tuple[Path, SimpleGPModelBundle]:
        """Persist model and preprocessing for reuse."""
        import joblib

        scaler, pca = pca_bundle if pca_bundle else (None, None)
        bundle = SimpleGPModelBundle(
            target_column=cfg.target_column,
            model=model,
            standardize_targets=cfg.standardize_targets,
            y_mean=y_mean,
            y_std=y_std,
            log_targets=cfg.log_targets,
            feature_columns=feature_columns,
            smiles_column=cfg.smiles_column,
            fingerprint_types=cfg.fingerprint_types,
            fp_bits=cfg.fp_bits,
            fp_radius=cfg.fp_radius,
            fp_use_chirality=cfg.fp_use_chirality,
            use_pca=cfg.use_pca,
            pca_standardize=cfg.pca_standardize,
            pca_n_components=cfg.pca_n_components,
            feature_scaler=scaler,
            pca_model=pca,
            kernel=cfg.kernel,
            noise_variance=self._scaled_noise_variance(y_std),
        )
        model_path = cfg.model_path or (results_dir.parent / "artifacts" / "simple_gp_model.joblib").resolve()
        if not model_path.is_absolute():
            if model_path.parts and model_path.parts[0] == "artifacts":
                model_path = results_dir.parent / model_path
            else:
                model_path = (results_dir.parent / "artifacts") / model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)

        return model_path, bundle

    def _load_model_bundle(self, expected: str | None, cfg: SimpleGPConfig, results_dir: Path) -> SimpleGPModelBundle:
        model_path = cfg.model_path or (results_dir.parent / "artifacts" / "simple_gp_model.joblib").resolve()
        if not model_path.is_absolute():
            model_path = results_dir / model_path
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        bundle = load_model(model_path, expected)
        if not isinstance(bundle, SimpleGPModelBundle):
            raise ValueError("Loaded model file is not a SimpleGPModelBundle.")
        if expected and getattr(bundle, "target_column", None) != cfg.target_column:
            raise ValueError("Target does not match fitted model")
        if expected and (cfg.feature_columns != bundle.feature_columns or cfg.smiles_column != bundle.smiles_column):
            raise ValueError("Reviewed feature columns differ from the fitted model")
        return bundle

    def _log_normal_to_linear(
        self,
        mu_log: np.ndarray,
        cov_log: np.ndarray,
        return_covariance: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform log-space mean/covariance to linear space using log-normal moments.

        Args:
            mu_log: Mean vector in log space.
            cov_log: Variance vector or covariance matrix in log space.
            return_covariance: When True, return the full covariance matrix in linear space.
                When False (default), return only marginal variances using diag(cov_log).
        """
        mu_log = np.asarray(mu_log, dtype=float).reshape(-1)
        cov_log = np.asarray(cov_log, dtype=float)
        if cov_log.ndim == 1:
            var_log = cov_log.reshape(-1)
            cov_matrix = np.diag(var_log)
        elif cov_log.ndim == 2:
            cov_matrix = 0.5 * (cov_log + cov_log.T)
            var_log = np.diag(cov_matrix)
        else:
            raise ValueError("cov_log must be a 1D variance vector or 2D covariance matrix.")

        mean = np.exp(mu_log + 0.5 * var_log)

        if return_covariance:
            exp_cov = np.exp(cov_matrix)
            mu_sum = mu_log[:, None] + mu_log[None, :]
            var_sum = 0.5 * (var_log[:, None] + var_log[None, :])
            cross = np.exp(mu_sum + var_sum)
            cov_linear = (exp_cov - 1.0) * cross
            return mean, cov_linear

        variance = np.expm1(var_log) * np.exp(2.0 * mu_log + var_log)
        return mean, variance

    def _maybe_generate_scatter(
        self,
        predictions: pd.DataFrame,
        predictions_path: Path,
        results_dir: Path,
        run_logger: logging.Logger,
    ) -> Path | None:
        """If csv-scatter is available and targets exist, create a plot."""
        if not self.config.generate_scatter_plot:
            return None
        if self.config.target_column not in predictions.columns:
            run_logger.info("Skipping scatter plot; target column missing in predictions.")
            return None
        try:
            from cadd_datascience import CsvScatterConfig, CsvScatterWorkflow
        except ImportError:
            run_logger.info("csv-scatter not installed; skipping plot.")
            return None

        scatter_run_dir = results_dir / "scatter"
        color_column = "gp_observation_std_linear" if self.config.log_targets else "gp_observation_std"
        scatter_cfg = CsvScatterConfig(
            csv_path=predictions_path,
            x_column="gp_mean",
            y_column=self.config.target_column,
            color_column=color_column,
            smiles_column=self.config.smiles_column,
            output_filename=self.config.scatter_filename,
            run_directory=scatter_run_dir,
            registry_path=self.config.registry_path,
            x_scale="log" if self.config.log_targets else "linear",
            y_scale="log" if self.config.log_targets else "linear",
        )
        try:
            workflow = CsvScatterWorkflow(scatter_cfg)
            job = workflow.prepare_job()
            result = workflow.run(job)
            plot_path = result.paths.get("plot_html")
            if plot_path:
                run_logger.info("Generated scatter plot at %s", plot_path)
            return plot_path
        except Exception as exc:  # pragma: no cover - defensive
            run_logger.info("Failed to generate scatter plot: %s", exc)
            return None


@dataclass
class SimpleGPModelBundle:
    """Serializable bundle for GP model and preprocessing."""

    model: SimpleGP
    standardize_targets: bool
    y_mean: float
    y_std: float
    log_targets: bool
    feature_columns: list[str]
    smiles_column: str | None
    fingerprint_types: list[str]
    fp_bits: int
    fp_radius: int
    fp_use_chirality: bool
    use_pca: bool
    pca_standardize: bool
    pca_n_components: int | None
    feature_scaler: Any | None
    pca_model: Any | None
    kernel: str
    noise_variance: float
    target_column: str | None = None

    def pca_info(self) -> dict[str, Any] | None:
        if not self.use_pca:
            return None
        if self.pca_model is None or self.feature_scaler is None:
            return None
        evr = getattr(self.pca_model, "explained_variance_ratio_", None)
        return {
            "n_components": self.pca_model.n_components_,
            "explained_variance_ratio_sum": float(np.sum(evr)) if evr is not None else None,
            "explained_variance_ratio": evr.tolist() if evr is not None else None,
        }
