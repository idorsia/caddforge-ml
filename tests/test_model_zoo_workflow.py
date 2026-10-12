from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORE_SRC = ROOT.parent / "caddforge-core" / "src"
for path in (SRC, CORE_SRC):
    if path.exists():
        sys.path.insert(0, str(path))

from cadd_ml.model_zoo.workflow import ModelZooConfig, ModelZooWorkflow  # noqa: E402
from caddforge.core.job import JobStatus  # noqa: E402


def test_model_zoo_regression_random_forest(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "f2": [1.0, 0.5, 0.0, -0.5],
            "y": [1.0, 2.1, 2.9, 3.8],
        }
    )
    train_path = tmp_path / "train.csv"
    train_df.to_csv(train_path, index=False)

    cfg = ModelZooConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1", "f2"],
        model_name="random_forest",
        run_directory=tmp_path / "run_rf",
        test_size=0.5,
        random_state=0,
    )
    workflow = ModelZooWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    preds = pd.read_csv(result.paths["predictions_csv"])
    assert "y_pred" in preds


def test_model_zoo_classification_logistic(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "f2": [1.0, 0.5, 0.0, -0.5],
            "y": [0, 1, 1, 0],
        }
    )
    train_path = tmp_path / "train_cls.csv"
    train_df.to_csv(train_path, index=False)

    cfg = ModelZooConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1", "f2"],
        model_name="logistic_regression",
        task="classification",
        run_directory=tmp_path / "run_logreg",
        test_size=0.5,
        random_state=0,
    )
    workflow = ModelZooWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED
    preds = pd.read_csv(result.paths["predictions_csv"])
    assert "y_pred" in preds
    assert any(col.startswith("proba_") for col in preds.columns)


def test_model_zoo_regression_log_and_standardize_targets_has_sane_r2(tmp_path: Path) -> None:
    """Regression should invert standardization before exp when log_targets is used."""

    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.exp(0.5 * x + 0.1 * rng.normal(size=n) + 2.0)
    df = pd.DataFrame({"x": x, "y": y})
    train_path = tmp_path / "train_logstd.csv"
    df.to_csv(train_path, index=False)

    cfg = ModelZooConfig(
        train_path=train_path,
        test_path=train_path,
        target_column="y",
        feature_columns=["x"],
        task="regression",
        model_name="ridge",
        log_targets=True,
        standardize_targets=True,
        run_directory=tmp_path / "run_logstd",
    )
    workflow = ModelZooWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["r2"] > 0.8


def test_model_zoo_regression_log1p_and_standardize_targets_has_sane_r2(tmp_path: Path) -> None:
    """Regression should support log1p target transform with standardization."""

    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.expm1(0.5 * x + 0.1 * rng.normal(size=n) + 2.0)
    y = np.maximum(y, 0.0)
    df = pd.DataFrame({"x": x, "y": y})
    train_path = tmp_path / "train_log1p.csv"
    df.to_csv(train_path, index=False)

    cfg = ModelZooConfig(
        train_path=train_path,
        test_path=train_path,
        target_column="y",
        feature_columns=["x"],
        task="regression",
        model_name="ridge",
        target_transform="log1p",
        standardize_targets=True,
        run_directory=tmp_path / "run_log1p",
    )
    workflow = ModelZooWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["r2"] > 0.8
