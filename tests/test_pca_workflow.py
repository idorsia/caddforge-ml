import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORE_SRC = ROOT.parent / "caddforge-core" / "src"
for path in (SRC, CORE_SRC):
    if path.exists():
        sys.path.insert(0, str(path))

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
