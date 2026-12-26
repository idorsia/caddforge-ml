import json

import pandas as pd

from cadd_ml.explore_classifier.workflow import (
    ExploreClassifierConfig,
    ExploreClassifierWorkflow,
)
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
    assert job.id != job_id
    assert (job.run_directory / "results" / "explore_classifier_result.json").exists()
    assert list(results_dir.iterdir()) == [results_dir / "predictions.csv"]
    assert not (run_dir / "explore_classifier_meta.json").exists()


def test_immutable_threshold_versions(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import joblib
    import numpy as np
    import pytest
    from cadd_ml.explore_classifier.derivative import (
        positive_probabilities,
        save_derivative,
    )
    from caddforge.core.filesystem import file_sha256

    source = fitted(tmp_path)
    original = file_sha256(source)
    root = tmp_path / "versions"
    frame = pd.DataFrame(
        {"proba_0": [0.7, 0.69, 0.95, 0.10], "proba_1": [0.3, 0.31, 0.05, 0.90]}
    )
    observed = positive_probabilities(frame, [0, 2], 0)
    assert np.where(observed >= 0.70, 0, 2).tolist() == [0, 2, 0, 2]
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(
            pool.map(lambda t: save_derivative(source, root, t, 0), [0.70, 0.80])
        )
    assert paths[0] != paths[1]
    for directory, value in zip(paths, [0.70, 0.80]):
        bundle = joblib.load(directory / "model.joblib")
        assert bundle.positive_class == 0 and bundle.decision_threshold == value
        np.testing.assert_array_equal(
            bundle.pipeline.predict_proba([[2]]),
            joblib.load(source).pipeline.predict_proba([[2]]),
        )
        assert (
            json.loads((directory / "threshold.json").read_text())["source_sha256"]
            == original
        )
    with pytest.raises(ValueError, match="fitted label"):
        save_derivative(source, root, 0.2, 1)
    with pytest.raises(ValueError, match="changed"):
        save_derivative(source, root, 0.2, 0, expected="stale")
    for invalid in [np.nan, -1, 1.01]:
        with pytest.raises(ValueError):
            save_derivative(source, root, invalid, 0)
        with pytest.raises(ValueError):
            positive_probabilities(frame.assign(proba_0=invalid), [0, 2], 0)

    def fail(bundle, path):
        path.write_bytes(b"partial")
        raise OSError("full")

    monkeypatch.setattr(joblib, "dump", fail)
    with pytest.raises(OSError, match="full"):
        save_derivative(source, root, 0.1, 0)
    assert set(root.iterdir()) == set(paths)
    assert file_sha256(source) == original


def fitted(root):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from cadd_ml.model_zoo.workflow import FittedModelBundle

    pipeline = make_pipeline(LogisticRegression()).fit(
        [[1], [2], [3], [4]], [0, 0, 2, 2]
    )
    source = root / "original.joblib"
    joblib.dump(
        FittedModelBundle(
            pipeline,
            "classification",
            "logistic_regression",
            ["x"],
            None,
            [],
            2048,
            2,
            True,
            False,
            None,
            None,
            None,
            "none",
        ),
        source,
    )
    return source


def test_streamlit_threshold(tmp_path):
    import pytest
    from pathlib import Path
    import cadd_ml.explore_classifier.workflow as module
    from caddforge.core.filesystem import file_sha256

    app = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("plotly")
    model = fitted(tmp_path)
    digest = file_sha256(model)
    table = tmp_path / "predictions.csv"
    table.write_text(
        "y_true,proba_0,proba_1\n0,.70,.30\n0,.69,.31\n2,.95,.05\n2,.10,.90\n"
    )
    (tmp_path / "explore_classifier_meta.json").write_text(
        json.dumps(
            {
                "default_model": None,
                "models": [
                    dict(
                        name="example",
                        positive_class=0,
                        predictions_path=str(table),
                        artifact_path=str(model),
                        sha256=digest,
                        predictions_sha256=file_sha256(table),
                    )
                ],
            }
        )
    )
    script = tmp_path / "app.py"
    script.write_bytes(Path(module.__file__).with_name("app.py").read_bytes())
    ui = app.AppTest.from_file(str(script), default_timeout=20).run()
    assert not ui.exception
    ui.slider[0].set_value(0.70).run()
    assert ui.table[0].value.values.tolist() == [[1, 1], [1, 1]]
    assert not (tmp_path / "derivatives").exists()
    ui.button[0].click().run()
    assert ui.success and not ui.exception
    table.write_text("changed")
    ui.run()
    assert ui.error and "Predictions changed" in ui.error[0].value
    assert not ui.button
    assert file_sha256(model) == digest


def test_derivative_prediction_matches_across_chunks(tmp_path):
    import joblib
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from cadd_ml.explore_classifier.derivative import save_derivative
    from cadd_ml.model_zoo.workflow import ModelZooConfig, ModelZooWorkflow
    import pytest

    path = fitted(tmp_path)
    bundle = joblib.load(path)
    train = [[i] for i in range(1, 5) for _ in range(4)]
    labels = [0 if j < count else 2 for count in (1, 2, 3, 1) for j in range(4)]
    bundle.pipeline = make_pipeline(KNeighborsClassifier(n_neighbors=4)).fit(
        train, labels
    )
    bundle.model_name = "knn"
    joblib.dump(bundle, path)
    model = save_derivative(path, tmp_path / "versions", 0.5, 0) / "model.joblib"
    test = tmp_path / "test.csv"
    test.write_text("x,y\n1,0\n2,2\n3,0\n4,2\n")
    for chunk in (None, 1, 2):
        cfg = ModelZooConfig(
            mode="predict",
            model_path=model,
            test_path=test,
            predict_chunk_rows=chunk,
            target_column="y",
            run_directory=tmp_path / f"run-{chunk}",
            registry_path=tmp_path / "registry.sqlite",
        )
        workflow = ModelZooWorkflow(cfg)
        result = workflow.run(workflow.prepare_job())
        assert result.status == JobStatus.COMPLETED, result.metrics
        table = pd.read_csv(result.paths["predictions_csv"])
        assert list(table["id"]) == [0, 1, 2, 3]
        assert list(table["y_pred"]) == [2, 0, 0, 2]
        assert result.metrics["log_loss"] == pytest.approx(0.6637014216458493)
