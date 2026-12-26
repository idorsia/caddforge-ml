"""Immutable threshold edits for trusted fitted classifiers."""

from __future__ import annotations

import json
import hashlib
from tempfile import SpooledTemporaryFile
import math
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np

from caddforge.core.filesystem import file_sha256
from ..model_zoo.workflow import FittedModelBundle


def read_classifier(
    path: Path, expected: str | None = None
) -> tuple[FittedModelBundle, list[int]]:
    """Read only trusted training artifacts, preserving fitted probability order."""
    # Hash and load the same private bytes, including when the original is replaced.
    digest = hashlib.sha256()
    with SpooledTemporaryFile(max_size=8 * 1024 * 1024) as snapshot:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                snapshot.write(chunk)
        if expected is not None and digest.hexdigest() != expected:
            raise ValueError("Classifier changed since review")
        snapshot.seek(0)
        bundle = joblib.load(snapshot)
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
    predictions: tuple[Path, str] | None = None,
) -> Path:
    """Atomically publish a new version and provenance, leaving the source untouched."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    digest = file_sha256(source)
    if expected is not None and digest != expected:
        raise ValueError("Classifier changed since review")
    bundle, labels = read_classifier(source, digest)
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
    if predictions:
        if file_sha256(predictions[0]) != predictions[1]:
            raise ValueError("Predictions changed since review")
        provenance["predictions_sha256"] = predictions[1]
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


def threshold_metrics(
    actual: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute binary metrics for a sample containing both labels."""
    chosen = probability >= threshold
    tp = int(np.sum(actual & chosen))
    tn = int(np.sum(~actual & ~chosen))
    fp = int(np.sum(~actual & chosen))
    fn = int(np.sum(actual & ~chosen))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(
        accuracy=(tp + tn) / len(actual),
        precision=tp / (tp + fp) if tp + fp else math.nan,
        recall=recall,
        specificity=specificity,
        npv=tn / (tn + fn) if tn + fn else math.nan,
        f1=2 * tp / (2 * tp + fp + fn),
        balanced_accuracy=(recall + specificity) / 2,
        mcc=(tp * tn - fp * fn) / denominator if denominator else math.nan,
    )
