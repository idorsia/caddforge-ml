"""Workflow and config for a lightweight PCA tool."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import Field, field_validator, model_validator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from caddforge.core.filesystem import file_sha256
from caddforge.core.execution import default_run_directory
from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.runtime_context import RuntimeContext
from ..tables import TableConfig, read_table
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

logger = logging.getLogger(__name__)


class PCAConfig(TableConfig):  # type: ignore[misc]
    """Configuration for Principal Component Analysis."""

    data_path: Path = Field(description="CSV with feature columns to analyze.")
    id_column: str | None = Field(default=None, description="Optional original row identifier.")
    feature_columns: list[str] | None = Field(
        default=None,
        description="Explicit feature columns. If omitted, all columns except id_column and ignore_columns are used.",
    )
    ignore_columns: list[str] = Field(
        default_factory=list,
        description="Columns to exclude from automatic feature selection.",
    )
    n_components: int | None = Field(
        default=None,
        ge=1,
        description="Number of principal components to retain. Defaults to min(n_samples, n_features).",
    )
    standardize: bool = Field(
        default=True,
        description="Center and scale features to unit variance before PCA.",
    )
    drop_missing_rows: bool = Field(
        default=True,
        description="Drop rows with missing values in selected features. If False, missing values raise.",
    )
    scores_filename: str = Field(
        default="pca_scores.csv",
        description="Filename (under results/) for per-row principal component scores.",
    )
    components_filename: str = Field(
        default="pca_components.csv",
        description="Filename (under results/) for component loadings.",
    )
    results_filename: str = Field(
        default="results.json",
        description="Legacy output name. Read PCA metrics from pca_summary.json because the runner owns results.json.",
    )

    @field_validator("ignore_columns", mode="before")
    @classmethod
    def _normalize_ignore(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    @model_validator(mode="after")
    def _validate_paths(self) -> "PCAConfig":
        if not self.data_path:
            raise ValueError("data_path is required.")
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "data_path": "features.csv",
                "feature_columns": ["f1", "f2", "f3"],
                "n_components": 3,
                "standardize": True,
            }
        )
        return example


class PCAWorkflow(Workflow):  # type: ignore[misc]
    """Workflow that performs PCA on a tabular dataset."""

    tool_name = "pca"
    section = "ml"

    def __init__(self, config: PCAConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        """Allocate run directory, persist metadata/config, and register the job."""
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
        """Execute the PCA computation and write outputs/results."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "stdout.log"
        run_logger, handler = self._setup_logger(log_path, job.id)

        run_logger.info("Starting PCA run for job %s", job.id)
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        report_stage("Principal component analysis")
        try:
            metrics, extra, paths = self._compute_pca(results_dir, run_logger)
            status = JobStatus.COMPLETED
        except Exception as exc:  # pragma: no cover - defensive logging
            run_logger.exception("PCA run failed")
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

    def _compute_pca(self, results_dir: Path, run_logger: logging.Logger) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        cfg = self.config
        df = read_table(cfg.data_path, cfg.id_column, ignored=cfg.ignore_columns)
        run_logger.info("Loaded %s rows from %s", len(df), cfg.data_path)

        feature_cols = cfg.feature_columns
        if feature_cols is None:
            feature_cols = [c for c in df.columns if c not in {*cfg.ignore_columns, cfg.id_column}]
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns missing from data: {missing}")
        if not feature_cols:
            raise ValueError("No feature columns available for PCA.")

        X = df[feature_cols].to_numpy(dtype=float)
        if not cfg.drop_missing_rows and np.isnan(X).any():
            raise ValueError("Missing values present; set drop_missing_rows=True to drop them.")
        if cfg.drop_missing_rows:
            mask = np.isfinite(X).all(axis=1)
            dropped = int((~mask).sum())
            if dropped:
                run_logger.info("Dropping %s rows with missing values.", dropped)
            X = X[mask]
            df = df.loc[mask]
        else:
            dropped = 0

        if X.size == 0:
            raise ValueError("No data left after dropping missing rows.")

        scaler = StandardScaler(with_mean=True, with_std=cfg.standardize)
        X_proc = scaler.fit_transform(X)
        feature_scale = scaler.scale_
        if feature_scale is None:
            feature_scale = np.ones_like(scaler.mean_)

        n_samples, n_features = X_proc.shape
        max_components = min(n_samples, n_features)
        n_components = cfg.n_components or max_components
        n_components = min(n_components, max_components)

        if n_samples < 2 or not np.any(np.var(X_proc, axis=0) > 0):
            raise ValueError("PCA requires two rows and nonzero total variance")
        pca = PCA(n_components=n_components, svd_solver="full")
        scores = pca.fit_transform(X_proc)
        components = pca.components_

        explained_variance = pca.explained_variance_
        explained_variance_ratio = pca.explained_variance_ratio_

        pc_labels = [f"PC{i+1}" for i in range(n_components)]
        scores_df = pd.DataFrame(scores, columns=pc_labels)
        scores_df.insert(0, "source_row", df.index.to_numpy() + 1)
        if cfg.id_column:
            scores_df.insert(1, "id", df[cfg.id_column].to_numpy())
        scores_path = results_dir / cfg.scores_filename
        scores_df.to_csv(scores_path, index=False)

        components_df = pd.DataFrame(components, columns=feature_cols, index=pc_labels)
        components_path = results_dir / cfg.components_filename
        components_df.to_csv(components_path, index_label="component")

        results = {
            "n_samples": n_samples,
            "n_features": n_features,
            "n_components": n_components,
            "dropped_rows": dropped,
            "explained_variance": explained_variance.tolist(),
            "explained_variance_ratio": explained_variance_ratio.tolist(),
            "feature_columns": feature_cols,
            "standardize": cfg.standardize,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": feature_scale.tolist(),
        }
        results_path = results_dir / cfg.results_filename
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        public_summary = results_dir / "pca_summary.json"
        public_summary.write_text(json.dumps(results, indent=2), encoding="utf-8")

        metrics = {
            "n_samples": n_samples,
            "n_features": n_features,
            "n_components": n_components,
            "dropped_rows": dropped,
            "explained_variance_ratio_sum": float(explained_variance_ratio.sum()),
        }
        extra = {
            "retained_sha256": {"scores_csv": file_sha256(scores_path)},
            "feature_columns": feature_cols,
            "standardize": cfg.standardize,
        }
        paths = {
            "pca_summary": public_summary,
            "scores_csv": scores_path,
            "components_csv": components_path,
            "results_json": results_path,
        }
        return metrics, extra, paths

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
