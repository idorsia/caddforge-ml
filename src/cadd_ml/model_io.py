"""Worker-only loading for trusted local and reviewed retained models."""

import hashlib
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import Any

import joblib
from caddforge.core import Job


def reviewed_digest(job: Job) -> str | None:
    """A Host worker must have an exact binding. CLI sources are locally trusted."""
    if "host_review" not in job.metadata:
        return None
    (expected,) = job.metadata["host_input_sha256"]["model"]
    if not expected:
        raise ValueError("Missing reviewed model digest")
    return expected


def load_model(path: Path, expected: str | None) -> Any:
    """Deserialize a private snapshot after checking the reviewed bytes."""
    # Hash and load the same private bytes, including when the original is replaced.
    digest = hashlib.sha256()
    with SpooledTemporaryFile(max_size=8 * 1024 * 1024) as snapshot:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                snapshot.write(chunk)
        if expected is not None and digest.hexdigest() != expected:
            raise ValueError("Model changed since review")
        snapshot.seek(0)
        bundle = joblib.load(snapshot)
    return bundle


def write_card(directory: Path, bundle: Any, digest: str, target: str) -> Path:
    """Publish path-free features and fitted model identity for display clients."""
    from importlib.metadata import version
    from caddforge.core.filesystem import atomic_write_json

    card = directory / "model_card.json"
    pipeline = getattr(bundle, "pipeline", None)
    classes = getattr(pipeline, "classes_", None)
    atomic_write_json(
        card,
        {
            "sha256": digest,
            "target_column": getattr(bundle, "target_column", None),
            "evaluation_column": target,
            "feature_columns": bundle.feature_columns,
            "smiles_column": bundle.smiles_column,
            "fingerprint_types": bundle.fingerprint_types,
            "fp_bits": bundle.fp_bits,
            "fp_radius": bundle.fp_radius,
            "fp_use_chirality": bundle.fp_use_chirality,
            "model": getattr(bundle, "model_name", "simple-gp"),
            "task": getattr(bundle, "task", "regression"),
            "kernel": getattr(bundle, "kernel", None),
            "use_pca": getattr(bundle, "use_pca", False),
            "target_transform": getattr(
                bundle,
                "target_transform",
                "log" if getattr(bundle, "log_targets", False) else "none",
            ),
            "class_order": classes.tolist() if classes is not None else None,
            "positive_class": getattr(bundle, "positive_class", None),
            "decision_threshold": getattr(bundle, "decision_threshold", None),
            "execution_environment": {
                name: version(name)
                for name in ("caddforge-ml", "scikit-learn", "joblib", "numpy")
            },
        },
    )
    return card
