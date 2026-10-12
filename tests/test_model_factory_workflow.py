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

from cadd_ml.model_factory.workflow import ModelFactoryConfig, ModelFactoryWorkflow  # noqa: E402
from caddforge.core.job import JobStatus  # noqa: E402


def test_model_factory_runs_multiple_models(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "f2": [1.0, 0.5, 0.0, -0.5],
            "y": [1.0, 2.1, 2.9, 3.8],
        }
    )
    train_path = tmp_path / "train.csv"
    train_df.to_csv(train_path, index=False)

    cfg = ModelFactoryConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1", "f2"],
        model_names=["ridge", "random_forest"],
        task="regression",
        run_directory=tmp_path / "run_factory",
        test_size=0.5,
        random_state=0,
    )
    workflow = ModelFactoryWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    summary_json = result.paths["summary_json"]
    summary_csv = result.paths["summary_csv"]
    assert summary_json.exists()
    assert summary_csv.exists()
    summary = pd.read_csv(summary_csv)
    assert "metric_r2_ols" in summary.columns
    assert "metric_rmse_ols" in summary.columns


def test_model_factory_r2_log_and_standardize_targets(tmp_path: Path) -> None:
    """Factory should report sane R2 for log_targets+standardize_targets via model-zoo."""

    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.exp(0.5 * x + 0.1 * rng.normal(size=n) + 2.0)
    df = pd.DataFrame({"x": x, "y": y})
    train_path = tmp_path / "train_logstd.csv"
    df.to_csv(train_path, index=False)

    cfg = ModelFactoryConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["x"],
        model_names=["ridge"],
        task="regression",
        log_targets=True,
        standardize_targets=True,
        run_directory=tmp_path / "run_factory_logstd",
        test_size=0.2,
        random_state=0,
    )
    workflow = ModelFactoryWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    summary = pd.read_csv(result.paths["summary_csv"])
    r2 = float(summary.loc[0, "metric_r2"])
    assert r2 > 0.8


def test_model_factory_r2_log1p_and_standardize_targets(tmp_path: Path) -> None:
    """Factory should report sane R2 for target_transform=log1p."""

    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.expm1(0.5 * x + 0.1 * rng.normal(size=n) + 2.0)
    y = np.maximum(y, 0.0)
    df = pd.DataFrame({"x": x, "y": y})
    train_path = tmp_path / "train_log1p.csv"
    df.to_csv(train_path, index=False)

    cfg = ModelFactoryConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["x"],
        model_names=["ridge"],
        task="regression",
        target_transform="log1p",
        standardize_targets=True,
        run_directory=tmp_path / "run_factory_log1p",
        test_size=0.2,
        random_state=0,
    )
    workflow = ModelFactoryWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    summary = pd.read_csv(result.paths["summary_csv"])
    r2 = float(summary.loc[0, "metric_r2"])
    assert r2 > 0.8
