import json
from pathlib import Path

import numpy as np
import pandas as pd

from cadd_ml.pca.workflow import PCAConfig, PCAWorkflow
from caddforge.core.job import JobStatus


def test_pca_workflow_creates_outputs(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "f1": [1.0, 2.0, 3.0, 4.0],
            "f2": [2.0, 1.0, 0.0, -1.0],
            "f3": [0.5, 0.5, 0.5, 0.5],
        }
    )
    data_path = tmp_path / "data.csv"
    data.to_csv(data_path, index=False)

    cfg = PCAConfig(
        data_path=data_path,
        ignore_columns=["id"],
        n_components=2,
        standardize=True,
        run_directory=tmp_path / "pca_run",
    )
    workflow = PCAWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED

    results_dir = Path(cfg.run_directory) / "results"
    scores_path = results_dir / cfg.scores_filename
    components_path = results_dir / cfg.components_filename
    results_path = results_dir / cfg.results_filename

    assert scores_path.exists()
    assert components_path.exists()
    assert results_path.exists()

    results = json.loads(results_path.read_text())
    ratio_sum = float(sum(results["explained_variance_ratio"]))
    assert np.isclose(ratio_sum, 1.0)
    assert results["n_components"] == 2


def test_default_job_paths_are_unambiguous(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    table = tmp_path / "data.csv"
    table.write_text("id,x,y\n001,1,2\nNA,3,4\n003,5,6\n")
    wf = PCAWorkflow(PCAConfig(data_path=table, id_column="id", registry_path=tmp_path / "jobs.sqlite"))
    job = wf.prepare_job()
    result = wf.run(job)
    assert job.run_directory.is_absolute()
    scores = result.paths["scores_csv"]
    assert scores.is_absolute() and scores.is_relative_to(job.run_directory)
    assert pd.read_csv(scores, keep_default_na=False, dtype=str).id.tolist() == ["001", "NA", "003"]
