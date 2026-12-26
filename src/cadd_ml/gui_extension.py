"""Local table analysis and training in the shared Workbench."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig
from caddforge.gui import GuiInputChoiceSpec, GuiFieldGroup, GuiResultView, GuiToolSpec

from .tool import ModelFactoryTool, ModelZooTool, PCATool, SimpleGPTool


def prepare_tables(data: dict[str, Any], *, state_root: Path) -> dict[str, Any]:
    """Validate table roles before the workbench enables review."""
    from .tables import inspect_header

    for name in ("train", "test", "data"):
        path = data.get(f"{name}_path")
        if path:
            if not isinstance(path, (Path, str)):
                raise ValueError(f"Invalid {name} CSV path")
            inspect_header(name, Path(path), data, explicit=False)
    return data


def review(config: BaseConfig) -> dict[str, Any]:
    """Show a bounded set of available column names alongside the selected roles."""
    rows = {}
    for field in ("train_path", "test_path", "data_path"):
        path = getattr(config, field, None)
        if path is None:
            continue
        try:
            with Path(path).open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader([stream.readline(65536)]), [])
        except (OSError, UnicodeError, csv.Error):
            return {
                "rows": {},
                "warnings": [f"Cannot read {field}. Check the file before submitting."],
            }
        if field != "test_path" and not config.feature_columns:
            excluded = set(config.ignore_columns)
            excluded.update(
                getattr(config, key, None)
                for key in (
                    "id_column",
                    "target_column",
                    "smiles_column",
                    "time_column",
                )
            )
            features = [column for column in header if column not in excluded]
            rows["Automatic features"] = ", ".join(features)[:2048]
        rows[f"{field} columns"] = ", ".join(header[:64])[:2048]
    for key in (
        "id_column",
        "feature_columns",
        "ignore_columns",
        "target_column",
        "smiles_column",
        "time_column",
    ):
        if getattr(config, key, None):
            rows[key] = str(getattr(config, key))[:2048]
    return {"rows": rows, "warnings": []}


def training(tool: type, title: str) -> GuiToolSpec:
    """Keep arbitrary serialized input and output paths outside browser control."""
    fields = tool.config_cls.model_fields
    fixed = {
        key: field.get_default(call_default_factory=True)
        for key, field in fields.items()
        if key.endswith("_filename") or key in ("model_params", "mode", "model_path")
    }
    pca = tool is PCATool
    factory = tool is ModelFactoryTool
    table = "scores_csv" if pca else "summary_csv" if factory else "predictions_csv"
    return GuiToolSpec(
        tool_id=f"ml/{tool.name}",
        title=title,
        category="Machine learning",
        description="Project numerical features into principal components."
        if pca
        else "Train on a CSV table. Use the Host API for prediction from retained models.",
        backends=("local",),
        fixed_fields=fixed,
        config_preparer=prepare_tables,
        review_adapter=review,
        groups=(
            GuiFieldGroup(
                "Tables",
                ("data_path",) if pca else ("train_path", "test_path"),
                step="inputs",
            ),
            GuiFieldGroup(
                "Column roles",
                tuple(
                    name
                    for name in (
                        "id_column",
                        "target_column",
                        "feature_columns",
                        "smiles_column",
                        "time_column",
                        "ignore_columns",
                    )
                    if name in fields
                ),
            ),
        ),
        results=(
            GuiResultView("metrics"),
            GuiResultView(
                "table",
                "Projections"
                if pca
                else "Model comparison"
                if factory
                else "Predictions",
                table,
            ),
        ),
    )


def prepare_analogues(data: dict[str, Any], *, state_root: Path) -> dict[str, Any]:
    """Restrict model resources to those installed with ANNalog."""
    from .analogs.portable import installed_generation

    installed_generation(data)
    return data


def analogue_view() -> GuiToolSpec:
    """Keep scientific settings in the same model as the CLI."""
    return GuiToolSpec(
        tool_id="ml/annalog",
        title="ANNalog",
        category="Machine learning",
        description="Generate analogues from one seed or a file of uniquely identified seeds. Install caddforge-ml[annalog]. Use the bundled checkpoint and vocabulary. Optional SDF coordinates are 2D depictions.",
        backends=("local",),
        fixed_fields={"records_manifest": None},
        config_preparer=prepare_analogues,
        groups=(
            GuiFieldGroup("Portfolio", ("mode", "targets", "generation")),
            GuiFieldGroup(
                "Selection",
                (
                    "size",
                    "closeness",
                    "physchem",
                    "checks",
                    "dedup_scope",
                    "dedup_normalization",
                ),
            ),
            GuiFieldGroup("Exclusions", ("exclude",), step="inputs"),
            GuiFieldGroup("Reports", ("output",)),
        ),
        input_choices=(
            GuiInputChoiceSpec(
                "seeds",
                "Seeds",
                (
                    GuiFieldGroup("SMILES", ("input_smiles",), step="inputs"),
                    GuiFieldGroup(
                        "Seed file",
                        ("input_path", "smiles_column", "id_column"),
                        step="inputs",
                    ),
                ),
            ),
        ),
        results=(
            GuiResultView("metrics"),
            GuiResultView("table", "Accepted analogues", "accepted_csv"),
        ),
    )


class MLGuiExtension:
    """Use shared configuration, execution and tabular presentation."""

    plugin_id = "ml"
    display_name = "Machine learning"
    api_version = "v1"
    ui_compat_version = "1"
    nav_items = []
    remote_modules = []
    router = frontend_dir = remote_entry = None
    tools = (
        training(SimpleGPTool, "Simple GP"),
        training(ModelZooTool, "Model Zoo"),
        training(ModelFactoryTool, "Model Factory"),
        training(PCATool, "Principal component analysis"),
        analogue_view(),
    )
