"""Finite, noninteractive decision-threshold edits."""

from pathlib import Path
from uuid import uuid4

from pydantic import Field

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result, Workflow
from caddforge.core.filesystem import file_sha256
from caddforge.core.reporting import report_stage, reported_workflow
from caddforge.core.runtime_context import RuntimeContext

from .derivative import save_derivative


class ThresholdConfig(BaseConfig):
    """Save an immutable derivative of a trusted binary probability classifier."""

    model_path: Path = Field(
        description="Trusted fitted Model Zoo bundle. Never load untrusted files."
    )
    threshold: float = Field(
        strict=True,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Assign the positive class at or above this probability.",
    )
    positive_class: int | None = Field(
        default=None,
        strict=True,
        description="Fitted integer label. Defaults to the stored label or second fitted class.",
    )


class ThresholdWorkflow(Workflow):
    """Apply a threshold without retraining or modifying the input."""

    section = "ml"
    tool_name = "classifier-threshold"

    def __init__(self, config: ThresholdConfig, **kwargs: object) -> None:
        self.config = config

    def prepare_job(self) -> Job:
        return Job(uuid4().hex, self.tool_name, metadata={"section": self.section})

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        report_stage("Verify and save classifier")
        expected = None
        if "host_review" in job.metadata:
            (expected,) = job.metadata["host_input_sha256"]["model"]
            if not expected:
                raise ValueError("Missing reviewed model digest")
        directory = save_derivative(
            self.config.model_path,
            Path(job.run_directory) / "derivatives",
            self.config.threshold,
            self.config.positive_class,
            expected=expected,
        )
        model = directory / "model.joblib"
        return Result(
            job.id,
            job.tool_name,
            JobStatus.COMPLETED,
            metrics={"threshold": self.config.threshold, "version": directory.name},
            paths={"model_artifact": model, "provenance": directory / "threshold.json"},
            extra={"retained_sha256": {"model_artifact": file_sha256(model)}},
        )
