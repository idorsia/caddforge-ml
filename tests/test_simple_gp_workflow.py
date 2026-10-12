from pathlib import Path
import sys
import json

import pandas as pd
import pytest

# Allow running tests without installing packages in editable mode.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORE_SRC = ROOT.parent / "caddforge-core" / "src"
for path in (SRC, CORE_SRC):
    if path.exists():
        sys.path.insert(0, str(path))

from cadd_ml import SimpleGPConfig, SimpleGPWorkflow
from caddforge.core.job import JobStatus


def test_simple_gp_workflow_runs(tmp_path: Path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    # Simple linear-ish dataset
    train_df = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "f2": [1.0, 0.5, 0.0, -0.5],
            "y": [1.0, 2.1, 2.9, 3.8],
        }
    )
    predict_df = pd.DataFrame({"f1": [1.5, 2.5], "f2": [0.25, -0.25]})
    train_df.to_csv(train_path, index=False)
    predict_df.to_csv(test_path, index=False)

    cfg = SimpleGPConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1", "f2"],
        test_path=test_path,
        noise=0.05,
        run_directory=tmp_path / "run",
    )
    workflow = SimpleGPWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["train_samples"] == len(train_df)
    assert result.metrics["predict_samples"] == len(predict_df)
    predictions_path = result.paths["predictions_csv"]
    assert predictions_path.exists()
    preds = pd.read_csv(predictions_path)
    assert {"gp_mean", "gp_variance"}.issubset(set(preds.columns))


def test_simple_gp_with_pca(tmp_path: Path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_df = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "f2": [1.0, 0.5, 0.0, -0.5],
            "f3": [0.2, 0.3, 0.4, 0.5],
            "y": [1.0, 2.1, 2.9, 3.8],
        }
    )
    predict_df = pd.DataFrame({"f1": [1.5, 2.5], "f2": [0.25, -0.25], "f3": [0.3, 0.4]})
    train_df.to_csv(train_path, index=False)
    predict_df.to_csv(test_path, index=False)

    cfg = SimpleGPConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1", "f2", "f3"],
        test_path=test_path,
        kernel="rbf",
        use_pca=True,
        pca_n_components=2,
        run_directory=tmp_path / "run_pca",
    )
    workflow = SimpleGPWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    preds = pd.read_csv(result.paths["predictions_csv"])
    assert {"gp_mean", "gp_variance"}.issubset(set(preds.columns))
    assert "pca" in result.extra
    assert result.extra["pca"]["n_components"] == 2


def test_simple_gp_workflow_with_smiles_and_report(tmp_path: Path):
    rdkit = pytest.importorskip("rdkit")  # noqa: F841
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCN", "CCC", "CCOCC"],
            "y": [1.0, 1.5, 2.0, 2.5],
        }
    )
    predict_df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCC"],
            "y": [1.1, 2.1],  # provide ground truth for report
        }
    )
    train_df.to_csv(train_path, index=False)
    predict_df.to_csv(test_path, index=False)

    cfg = SimpleGPConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=[],
        smiles_column="smiles",
        test_path=test_path,
        noise=0.1,
        run_directory=tmp_path / "run_smiles",
        fingerprint_types=["morgan"],
    )
    workflow = SimpleGPWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert "results_json" in result.paths
    results_path = result.paths["results_json"]
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert "train" in results and "test" in results


def test_log_targets_drops_non_positive(tmp_path: Path):
    train_path = tmp_path / "train.csv"
    train_df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0],
            "y": [1.0, 0.0, 2.0],  # includes non-positive entry
        }
    )
    train_df.to_csv(train_path, index=False)

    cfg = SimpleGPConfig(
        train_path=train_path,
        target_column="y",
        feature_columns=["f1"],
        log_targets=True,
        drop_non_positive_targets=True,
        run_directory=tmp_path / "run_log",
    )
    workflow = SimpleGPWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    # one row dropped
    assert result.metrics["train_samples"] == 2
    preds = pd.read_csv(result.paths["predictions_csv"])
    assert "gp_mean" in preds and len(preds) == len(train_df)  # predictions cover all input rows
    # ensure variance column present
    assert "gp_variance" in preds
