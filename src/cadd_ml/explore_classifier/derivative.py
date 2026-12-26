"""Immutable threshold edits for trusted fitted classifiers."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np

from caddforge.core.filesystem import file_sha256
from ..model_zoo.workflow import FittedModelBundle


def read_classifier(path: Path) -> tuple[FittedModelBundle, list[int]]:
    """Read only trusted training artifacts, preserving fitted probability order."""
    bundle = joblib.load(path)
    if not isinstance(bundle, FittedModelBundle) or bundle.task != "classification":
        raise ValueError("Expected a fitted Model Zoo classifier")
    labels = list(getattr(bundle.pipeline, "classes_", ()))
    if (
        len(labels) != 2
        or not callable(getattr(bundle.pipeline, "predict_proba", None))
        or not all(
            isinstance(x, Real)
            and not isinstance(x, bool)
            and math.isfinite(x)
            and x == int(x)
            for x in labels
        )
        or labels[0] == labels[1]
    ):
        raise ValueError("Expected a binary probability classifier with integer labels")
    return bundle, [int(x) for x in labels]


def positive_probabilities(frame, labels: list[int], positive: int) -> np.ndarray:
    """Resolve probability columns by fitted index, independently of observed rows."""
    values = frame[["proba_0", "proba_1"]].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1)
    ):
        raise ValueError("Invalid binary probabilities")
    return values[:, labels.index(positive)]


def save_derivative(
    source: Path,
    root: Path,
    threshold: float,
    positive: int | None,
    *,
    expected: str | None = None,
) -> Path:
    """Atomically publish a new version and provenance, leaving the source untouched."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    digest = file_sha256(source)
    if expected is not None and digest != expected:
        raise ValueError("Classifier changed since review")
    bundle, labels = read_classifier(source)
    old_positive = getattr(bundle, "positive_class", None)
    if positive is None:
        positive = labels[1] if old_positive is None else int(old_positive)
    if positive not in labels:
        raise ValueError("Positive class must be a fitted label")
    version = uuid4().hex
    provenance = dict(
        version=version,
        source_sha256=digest,
        model=bundle.model_name,
        classes=labels,
        positive_class=positive,
        threshold=threshold,
        comparison=">=",
        previous_threshold=getattr(bundle, "decision_threshold", None),
        previous_positive_class=None if old_positive is None else int(old_positive),
    )
    bundle.positive_class = positive
    bundle.decision_threshold = threshold
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        directory = Path(staging) / version
        directory.mkdir()
        model = directory / "model.joblib"
        joblib.dump(bundle, model)
        loaded, order = read_classifier(model)
        if (
            order != labels
            or loaded.positive_class != positive
            or loaded.decision_threshold != threshold
            or file_sha256(source) != digest
        ):
            raise ValueError("Classifier verification failed")
        provenance["sha256"] = file_sha256(model)
        (directory / "threshold.json").write_text(
            json.dumps(provenance, allow_nan=False, indent=2)
        )
        return directory.rename(root / version)
