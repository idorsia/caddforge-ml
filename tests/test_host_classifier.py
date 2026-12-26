"""An installed producer supplies all classifier capabilities and retained models."""

import base64
import hashlib
import json
import os
import sys
import time

import pytest

host = pytest.importorskip("caddforge.host.catalog")
if not hasattr(host, "host_outputs"):
    pytest.skip("Requires retained-source support", allow_module_level=True)
from caddforge.host.conformance import Client, check_descriptor, check_review


def test_threshold_bridge(tmp_path):
    root = tmp_path / "state"
    client = Client(sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(root)})
    session = next(
        t for t in client.call("catalog")["tools"] if t["id"] == "ml/explore-classifier"
    )
    assert session["spec"]["operation"] == "session"
    assert "missing:streamlit.session.v1" in session["blockers"]["execution"]
    assert (
        "ml/classifier-threshold"
        in session["spec"]["requirements"]["local"][-1]["remedy"]
    )
    assert (
        client.request(
            "review", tool=session["id"], descriptor=session["descriptor_fingerprint"]
        )["error"]
        == "unsupported_operation"
    )
    zoo = check_descriptor(client, "ml/model-zoo")
    tool = check_descriptor(client, "ml/classifier-threshold")
    data = (
        "id,x,y\n" + "".join(f"a{i},{i},{2 * (i % 2)}\n" for i in range(40))
    ).encode()
    asset = client.call(
        "upload",
        suffix=".csv",
        data=base64.b64encode(data).decode(),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    settings = dict(
        model_name="logistic_regression",
        task="classification",
        feature_columns=["x"],
        target_column="y",
        id_column="id",
    )
    for leaked in ("id", "y"):
        rejected = client.request(
            "validate",
            tool=zoo["id"],
            descriptor=zoo["descriptor_fingerprint"],
            settings={**settings, "feature_columns": [leaked]},
            inputs={"train": [asset["handle"]]},
        )
        assert "error" in rejected
    review = check_review(client, zoo, {"train": [asset["handle"]]}, settings)

    def submit(review, key):
        job = client.call(
            "submit",
            key=key,
            review=review["review"],
            fingerprint=review["fingerprint"],
        )["job"]
        for _ in range(30):
            state = client.call("status", job=job)["status"]
            if state in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.2)
        assert state == "COMPLETED", client.call("results", job=job)
        rows = client.call("results", job=job)["rows"]
        return {row["name"]: row["asset"] for row in rows if row["kind"] == "artifact"}

    fitted = submit(review, "train")["model_artifact"]
    assert fitted["producer"]["tool"] == zoo["id"]
    for cutoff in (False, True, 0, 1):
        outcome = client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs={"model": [fitted["handle"]]},
            settings={"threshold": cutoff},
        )
        assert ("error" in outcome) == isinstance(cutoff, bool)
    edit = check_review(
        client,
        tool,
        {"model": [fitted["handle"]]},
        {"positive_class": 0, "threshold": 0.7},
    )
    edited = submit(edit, "edit")
    assert edited["model_artifact"]["sha256"] != fitted["sha256"]
    assert edited["model_artifact"]["producer"]["tool"] == tool["id"]
    provenance = json.loads(
        base64.b64decode(
            client.call("download", handle=edited["provenance"]["handle"])["data"]
        )
    )
    assert provenance["source_sha256"] == fitted["sha256"]
    assert provenance["sha256"] == edited["model_artifact"]["sha256"]
    assert provenance["positive_class"] == 0 and provenance["classes"] == [0, 2]
    assert provenance["threshold"] == 0.7


def test_pipeline_aliases(tmp_path):
    from types import SimpleNamespace

    from caddforge.core import JobStatus, Result
    from caddforge.pipeline.executor import PipelineExecutor
    from cadd_ml.tool import ModelZooTool

    paths = {
        key: tmp_path / key
        for key in (
            "model_artifact",
            "predictions_csv",
            "metrics_json",
            "results_json",
            "log",
        )
    }
    artifacts = PipelineExecutor._artifacts_from_result(
        None,
        SimpleNamespace(outputs={}, id="train"),
        Result("job", "model-zoo", JobStatus.COMPLETED, paths=paths),
        ModelZooTool,
    )
    assert {key: item.path for key, item in artifacts.items()} == paths


def test_worker_rejects_replacement_before_load(tmp_path, monkeypatch):
    from cadd_ml.explore_classifier.batch import ThresholdWorkflow, ThresholdConfig
    from caddforge.core.filesystem import file_sha256
    import joblib

    source = tmp_path / "asset.joblib"
    source.write_bytes(b"first")
    workflow = ThresholdWorkflow(ThresholdConfig(model_path=source, threshold=0.7))
    job = workflow.prepare_job()
    job.run_directory = tmp_path / "worker"
    job.run_directory.mkdir()
    job.metadata.update(
        host_review="review", host_input_sha256={"model": [file_sha256(source)]}
    )
    source.write_bytes(b"replacement")
    monkeypatch.setattr(
        joblib, "load", lambda *args: pytest.fail("unverified model loaded")
    )
    with pytest.raises(ValueError, match="changed"):
        workflow.run(job)
    assert not (job.run_directory / "derivatives").exists()
