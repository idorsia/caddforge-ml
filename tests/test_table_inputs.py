"""Standalone column validation and scientific checks without Host."""

import pytest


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


def test_constant_truth_retains_factory_model(tmp_path):
    from cadd_ml.model_factory.workflow import ModelFactoryConfig, ModelFactoryWorkflow

    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    train.write_text("x,y\n1,3\n2,4\n3,7\n")
    test.write_text("x,y\n1,0\n2,0\n")
    cfg = ModelFactoryConfig(
        train_path=train,
        test_path=test,
        target_column="y",
        model_names=["ridge"],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "jobs.sqlite",
    )
    wf = ModelFactoryWorkflow(cfg)
    res = wf.run(wf.prepare_job())
    assert res.status.value == "COMPLETED", res.metrics
    assert res.paths["summary_csv"].is_file()
    assert res.extra["retained_sha256"]["ridge_model"]
    test.write_text("y_true,y_pred\n1,4\n2,4\n")
    assert "r2_ols" not in wf._ols_fit_metrics(test)


def test_automatic_features(tmp_path):
    from cadd_ml.gui_extension import prepare_tables, review
    from cadd_ml.pca.workflow import PCAConfig
    from cadd_ml.tables import read_table

    table = tmp_path / "table.csv"
    table.write_text("code,x,z\n001,1,2\n002,2,3\n")
    with pytest.raises(ValueError, match="cod"):
        prepare_tables(
            dict(data_path=table, ignore_columns=["cod"]), state_root=tmp_path
        )
    with pytest.raises(ValueError, match="cod"):
        read_table(table, None, ignored=["cod"])
    cfg = PCAConfig(data_path=table, ignore_columns=["code"])
    assert review(cfg)["rows"]["Automatic features"] == "x, z"
