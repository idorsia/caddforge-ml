import json

import pandas as pd

from cadd_ml.explore_classifier.workflow import ExploreClassifierConfig, ExploreClassifierWorkflow
from caddforge.core.job import JobStatus


def test_explore_classifier_run_smoke(tmp_path, monkeypatch):
    """Smoke-test the explorer workflow without launching Streamlit."""

    job_id = "explore123"
    base = tmp_path / "runs"
    run_dir = base / "2025-01-01" / job_id
    results_dir = run_dir / "results"
    artifacts_dir = run_dir / "artifacts"
    results_dir.mkdir(parents=True)
    artifacts_dir.mkdir(parents=True)

    # minimal predictions/proba for binary classifier
    preds = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "y_true": [0, 1, 0],
            "proba_0": [0.8, 0.2, 0.7],
            "proba_1": [0.2, 0.8, 0.3],
        }
    )
    preds.to_csv(results_dir / "predictions.csv", index=False)
    # placeholder artifact path expected by collector
    (artifacts_dir / "model.joblib").write_bytes(b"")

    cfg = ExploreClassifierConfig(job_id=job_id, run_base=base)
    wf = ExploreClassifierWorkflow(cfg)

    called = {}

    def _fake_launch(self, run_dir, run_logger):
        called["flag"] = True
        # ensure metadata file can be written
        (run_dir / "explore_classifier_meta.json").write_text(json.dumps([]))

    monkeypatch.setattr(ExploreClassifierWorkflow, "_launch_app", _fake_launch)

    job = wf.prepare_job()
    result = wf.run(job)

    assert called.get("flag") is True
    assert result.status == JobStatus.COMPLETED
    assert (results_dir / "explore_classifier_result.json").exists()
