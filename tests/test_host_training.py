"""Portable training, projection, inference and row correspondence."""

import base64
import csv
import hashlib
import io
import json
import os
import sys
import time

import pytest

catalog = pytest.importorskip("caddforge.host.catalog")
if not hasattr(catalog, "host_outputs"):
    pytest.skip("Requires independent Host output selection", allow_module_level=True)

from caddforge.host.conformance import Client, check_descriptor, check_review


def test_workbench_training(tmp_path):
    pytest.importorskip("caddforge_gui")
    from caddforge.gui import discover_gui_extensions
    from caddforge_gui.workbench import Workbench, GuiConfig

    extensions = discover_gui_extensions()
    wb = Workbench(
        GuiConfig(runs_root=tmp_path, registry_path=tmp_path / "jobs.sqlite"),
        extensions,
    )
    table = tmp_path / "train.csv"
    table.write_text("code,x,y\n001,1,2\n002,3,4\n")
    for tool in ("model-zoo", "simple-gp", "model-factory", "pca"):
        assert wb.descriptor("ml", tool)["backends"] in (["local"], ("local",))
        data = dict(id_column="code", feature_columns=["x"])
        if tool == "pca":
            data["data_path"] = table
        else:
            data.update(train_path=table, target_column="y")
        cfg, errors = wb.validate("ml", tool, data)
        assert not errors, errors
        spec, _, _ = wb.resolve("ml", tool)
        assert "code, x, y" in spec.review_adapter(cfg)["rows"].values()
        if tool in ("model-zoo", "simple-gp"):
            assert wb.validate(
                "ml",
                tool,
                {
                    **data,
                    "model_path": str(table),
                    "mode": "predict",
                    "test_path": table,
                },
            )[1]


def test_table_workflows(tmp_path):
    client = Client(
        sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(tmp_path / "state")}
    )

    def upload(text):
        data = text.encode()
        return [
            client.call(
                "upload",
                suffix=".csv",
                data=base64.b64encode(data).decode(),
                sha256=hashlib.sha256(data).hexdigest(),
            )["handle"]
        ]

    def run(tool, inputs, settings, key):
        reviewed = check_review(client, tool, inputs, settings)
        job = client.call(
            "submit",
            key=key,
            review=reviewed["review"],
            fingerprint=reviewed["fingerprint"],
        )["job"]
        for _ in range(30):
            status = client.call("status", job=job)["status"]
            if status in ("FAILED", "COMPLETED"):
                break
            time.sleep(0.25)
        result = client.call("results", job=job)
        assert status == "COMPLETED", result["rows"]
        return {
            row["name"]: row["asset"]
            for row in result["rows"]
            if row["kind"] == "artifact"
        }

    def read(asset):
        return base64.b64decode(
            client.call("download", handle=asset["handle"])["data"]
        ).decode()

    data = upload("code,x,z\n001,2,0\n002,,1\n003,-2,0\n004,0,1\n005,0,-1\n")
    pca = check_descriptor(client, "ml/pca")
    assert pca["schema"]["properties"]["feature_columns"]["x-caddforge-column"][
        "ports"
    ] == ["data"]
    result = run(
        pca,
        {"data": data},
        dict(
            id_column="code",
            feature_columns=["x", "z"],
            n_components=1,
            standardize=False,
        ),
        "pca",
    )
    rows = list(csv.DictReader(io.StringIO(read(result["scores_csv"]))))
    assert [r["id"] for r in rows] == ["001", "003", "004", "005"]
    assert [r["source_row"] for r in rows] == ["1", "3", "4", "5"]
    assert json.loads(read(result["pca_summary"]))[
        "explained_variance_ratio"
    ] == pytest.approx([0.8])

    training = upload("code,x,y\n001,1,2\n002,2,4\n003,3,6\n004,4,8\n")
    test = upload("x,code,y\n3,003,6\n1,001,2\n")
    inference = upload("code,x\n001,1\n003,3\n")
    settings = dict(id_column="code", feature_columns=["x"], target_column="y")
    for name, options in (
        ("model-zoo", dict(model_name="ridge")),
        ("simple-gp", dict(kernel="rbf")),
        ("model-factory", dict(model_names=["ridge"], task="regression")),
    ):
        tool = check_descriptor(client, "ml/" + name)
        trained = run(
            tool, {"train": training, "test": test}, {**settings, **options}, name
        )
        factory = name == "model-factory"
        model = trained["ridge_model" if factory else "model_artifact"]
        card = json.loads(read(trained["ridge_card" if factory else "model_card"]))
        assert card["sha256"] == model["sha256"] and card["feature_columns"] == ["x"]
        rows = list(
            csv.DictReader(
                io.StringIO(
                    read(trained["ridge_predictions" if factory else "predictions_csv"])
                )
            )
        )
        assert [r["id"] for r in rows] == ["003", "001"]
        predict = check_descriptor(client, "ml/model-zoo") if factory else tool
        inputs = {"test": inference, "model": [model["handle"]]}
        result = run(predict, inputs, {**settings, "mode": "predict"}, name + "-infer")
        assert "model_artifact" not in result
        predicted = list(csv.DictReader(io.StringIO(read(result["predictions_csv"]))))
        assert [r["id"] for r in predicted] == ["001", "003"]
        assert [float(r["y_pred"]) for r in predicted] == pytest.approx(
            [float(r["y_pred"]) for r in reversed(rows)]
        )


def test_missing_columns_and_mode_conflicts(tmp_path):
    from cadd_ml.portable import inspect_table

    table = tmp_path / "rows.csv"
    table.write_text("id,x\n1,2\n")
    settings = {"feature_columns": ["x", "z"], "target_column": "y"}
    with pytest.raises(ValueError, match="Missing columns"):
        inspect_table("test", table, 0, settings)
    with pytest.raises(ValueError, match="Train requires"):
        inspect_table("model", table, 0, settings)
    with pytest.raises(ValueError, match="Train requires"):
        inspect_table("train", table, 0, {**settings, "mode": "predict"})


def test_gp_reference(tmp_path):
    from cadd_ml.simple_gp.workflow import SimpleGPConfig, SimpleGPWorkflow

    table = tmp_path / "train.csv"
    table.write_text("id,x,y\n001,1,2\n")
    cfg = SimpleGPConfig(
        train_path=table,
        target_column="y",
        feature_columns=["x"],
        id_column="id",
        noise=0.25,
        kernel="rbf",
        generate_scatter_plot=False,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = SimpleGPWorkflow(cfg)
    result = wf.run(wf.prepare_job())
    assert result.status.value == "COMPLETED", result.metrics
    row = next(csv.DictReader(result.paths["predictions_csv"].open()))
    assert row["id"] == "001"
    assert float(row["gp_mean"]) == pytest.approx(1.6)
    assert float(row["gp_variance"]) == pytest.approx(0.2)
    assert float(row["gp_observation_variance"]) == pytest.approx(0.45)
    assert "test_rmse" not in result.metrics


def test_identity_and_roles(tmp_path):
    from cadd_ml.tables import read_table
    from cadd_ml.simple_gp.workflow import SimpleGPConfig
    from cadd_ml.gui_extension import prepare_tables

    table = tmp_path / "train.csv"
    data = dict(train_path=table, feature_columns=["x"], target_column="y")
    with pytest.raises(ValueError, match="Cannot read"):
        prepare_tables(data, state_root=tmp_path)
    table.write_text("x,y\n1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="match header"):
        read_table(table, None)
    with pytest.raises(ValueError, match="Features must exclude"):
        prepare_tables(dict(data, feature_columns=["y"]), state_root=tmp_path)
    with pytest.raises(ValueError, match="Reserved prediction"):
        SimpleGPConfig(**dict(data, target_column="y_pred"))
    table.write_text("id,y\nNA,2\nNULL,5\n")
    assert read_table(table, "id").id.tolist() == ["NA", "NULL"]


def test_train_only_scaling(tmp_path):
    import joblib
    from cadd_ml.model_zoo.workflow import ModelZooConfig, ModelZooWorkflow

    table = tmp_path / "train.csv"
    table.write_text("id,x,y,t\nNA,1,1,1\n02,2,2,2\n03,3,3,3\n04,4,4,4\nNULL,5,500,5\n")
    cfg = ModelZooConfig(
        train_path=table,
        target_column="y",
        time_column="t",
        standardize_targets=True,
        id_column="id",
        model_name="ridge",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "jobs.sqlite",
    )
    wf = ModelZooWorkflow(cfg)
    res = wf.run(wf.prepare_job())
    bundle = joblib.load(res.paths["model_artifact"])
    assert bundle.target_column == "y"
    assert bundle.feature_columns == ["x"]
    assert bundle.y_mean == pytest.approx(2.5)
    assert bundle.y_std == pytest.approx(1.25**0.5)


def test_factory_binned_uncertainty(tmp_path):
    from cadd_ml.model_factory.workflow import ModelFactoryWorkflow

    table = tmp_path / "predictions.csv"
    table.write_text("y_true,y_true_class,y_pred,entropy\n1.1,0,0,0.1\n2.1,1,0,0.5\n")
    assert ModelFactoryWorkflow._uncertainty_correlation(
        None, table, "classification"
    ) == pytest.approx(1)
