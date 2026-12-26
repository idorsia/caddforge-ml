"""Interactive classifier exploration (threshold tweaking) tool."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from uuid import uuid4

from caddforge.core.execution import default_run_directory
from caddforge.core.filesystem import file_sha256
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

    job_id: str = Field(
        pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$",
        description="Job ID of a model-zoo or model-factory classification run.",
    )
    run_base: Path = Field(
        default=Path("runs"),
        description="Base directory containing runs/<date>/<job-id>.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional model name (for model-factory jobs). If omitted, a selector is shown.",
    )
    positive_class: int | None = Field(
        default=None,
        description="Positive class label for thresholding (binary). Defaults to the stored class or second fitted label.",
    )


@dataclass
class ModelEntry:
    name: str
    predictions_path: Path
    artifact_path: Path
    task: str
    positive_class: int | None


class ExploreClassifierWorkflow(Workflow):  # type: ignore[misc]
    """Launch an interactive Streamlit UI to tweak decision thresholds."""

    tool_name = "explore-classifier"
    section = "ml"

    def __init__(self, config: ExploreClassifierConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        job = Job(
            id=uuid4().hex,
            tool_name=self.tool_name,
            run_directory=None,
            metadata={"section": self.section, "source_job_ids": [self.config.job_id]},
        )
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job) -> Result:
        run_dir = job.run_directory or default_run_directory(
            self.config.run_base, job.id
        )
        job.run_directory = run_dir
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "explore_classifier.log"
        run_logger, handler = self._setup_logger(log_path, job.id)
        run_logger.info("Launching classifier explorer for job %s", job.id)
        update_status(
            job.id, JobStatus.RUNNING, registry_path=self.config.registry_path
        )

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
            raise FileNotFoundError(
                f"Could not find run directory for job {self.config.job_id} under {base}"
            )
        if len(matches) != 1 or not matches[0].resolve().is_relative_to(base.resolve()):
            raise ValueError("Ambiguous or external training run")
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
                    positive_class=self.config.positive_class,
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
                        positive_class=self.config.positive_class,
                    )
                )
        return models

    def _launch_app(self, run_dir: Path, run_logger: logging.Logger) -> None:
        models = self._collect_models(self._resolve_run_dir())
        if not models:
            raise ValueError("No prediction files found for this job.")
        try:
            import streamlit  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "streamlit is required for explore-classifier; install it to continue."
            ) from exc

        meta = [
            {
                "name": m.name,
                "sha256": file_sha256(m.artifact_path),
                "predictions_sha256": file_sha256(m.predictions_path),
                "predictions_path": str(m.predictions_path.resolve()),
                "artifact_path": str(m.artifact_path.resolve()),
                "positive_class": m.positive_class,
            }
            for m in models
        ]
        for item in meta:
            record = Path(item["predictions_path"]).with_name("result_record.json")
            if record.is_file():
                hashes = (
                    json.loads(record.read_text())
                    .get("extra", {})
                    .get("retained_sha256", {})
                )
                for key, field in (
                    ("model_artifact", "sha256"),
                    ("predictions_csv", "predictions_sha256"),
                ):
                    if key in hashes and hashes[key] != item[field]:
                        raise ValueError("Training artifacts have changed")
        meta_path = run_dir / "explore_classifier_meta.json"
        meta_path.write_text(
            json.dumps({"models": meta, "default_model": self.config.model_name})
        )
        app_path = run_dir / "explore_classifier_app.py"
        app_path.write_bytes(Path(__file__).with_name("app.py").read_bytes())
        run_logger.info("Launching Streamlit app at %s", app_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.address=127.0.0.1",
            ],
            check=True,
        )

    def _setup_logger(
        self, log_path: Path, job_id: str
    ) -> tuple[logging.Logger, logging.Handler | None]:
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
