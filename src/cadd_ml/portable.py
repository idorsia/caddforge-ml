"""Producer declarations for installed Host v1 clients."""

from dataclasses import replace
from pathlib import Path

from caddforge.core import ArtifactKind, InputPort, OutputPort, ToolPlugin
from caddforge.host import (
    Capabilities,
    Column,
    Cardinality,
    HostSpec,
    InputSemantics,
    Item,
    OutputSemantics,
    Requirement,
    Requirements,
    RetainedSource,
)


def inspect_model(name: str, path: Path, index: int, settings: dict) -> Item:
    """Retained artifacts remain opaque until execution in the worker."""
    return Item(format="joblib", records=(str(index),))


def configure(
    session: type[ToolPlugin],
    threshold: type[ToolPlugin],
    zoo: type[ToolPlugin],
    gp: type[ToolPlugin],
    pca: type[ToolPlugin],
    factory: type[ToolPlugin],
) -> None:
    """Declare an interactive tool separately from the portable fallback."""
    fallback = "Use ml/classifier-threshold for a finite, immutable threshold edit."
    session.host_spec = HostSpec(
        operation="session",
        editable=("job_id", "model_name", "positive_class"),
        setup=Capabilities(required=("streamlit.session.v1",)),
        execution=Capabilities(required=("streamlit.session.v1",)),
        requirements=Requirements(
            planning=(),
            local=(
                Requirement(
                    kind="package",
                    name="streamlit",
                    versions=">=1.29",
                    extra="ui",
                    remedy=f"Install caddforge-ml[ui]. {fallback}",
                ),
                Requirement(
                    kind="package",
                    name="plotly",
                    versions=">=5.15",
                    extra="ui",
                    remedy=f"Install caddforge-ml[ui]. {fallback}",
                ),
                Requirement(
                    kind="presentation", name="streamlit.session.v1", remedy=fallback
                ),
            ),
        ),
    )
    threshold.host_spec = HostSpec(
        setup=Capabilities(),
        execution=Capabilities(),
        results=Capabilities(),
        editable=("threshold", "positive_class"),
        requirements=Requirements(planning=(), local=()),
        retained_inputs={
            "model": tuple(
                RetainedSource(tool=tool, result_path_key="model_artifact")
                for tool in ("ml/model-zoo", "ml/classifier-threshold")
            )
        },
    )
    threshold.input_ports = (
        replace(
            threshold.input_ports[0],
            semantics=InputSemantics(
                "trusted binary probability classifier", ("joblib",)
            ),
        ),
    )
    threshold.inspect_host_input = staticmethod(inspect_model)
    threshold.output_ports = (
        replace(
            threshold.output_ports[0],
            semantics=OutputSemantics(
                "opaque classifier derivative", "joblib", "artifact", reusable=True
            ),
        ),
        replace(
            threshold.output_ports[1],
            semantics=OutputSemantics(
                "source and derivative hashes, fitted labels and threshold policy",
                "json",
                "artifact",
            ),
        ),
    )
    from .model_zoo.workflow import MODEL_REGISTRY

    factory_sources = tuple(
        RetainedSource(tool="ml/model-factory", result_path_key=f"{m}_model")
        for m in MODEL_REGISTRY
    )
    zoo_sources = threshold.host_spec.retained_inputs["model"] + factory_sources
    threshold.host_spec = threshold.host_spec.model_copy(
        update={"retained_inputs": {"model": zoo_sources}}
    )
    for tool in (gp, zoo, factory, pca):
        fit = tool in (gp, zoo)
        retained = {}
        ports = []
        for port in tool.input_ports:
            group = "fitted-or-train" if fit and port.name == "train" else None
            role = {
                "train": "training rows",
                "test": "evaluation rows or inference rows in predict mode",
                "data": "rows for PCA",
            }[port.name]
            ports.append(
                replace(
                    port,
                    required=port.name != "test",
                    semantics=InputSemantics(
                        role,
                        ("csv",),
                        alternative_group=group,
                        constraints=(
                            "Select feature_columns from the CSV header in fitted order",
                            "id_column identifies rows and must not be a feature",
                            "target_column required in training data"
                            if tool != pca
                            else "Rows with missing values follow drop_missing_rows",
                        ),
                    ),
                )
            )
        if fit:
            ports.append(
                InputPort(
                    "model",
                    ArtifactKind.FILE,
                    "model_path",
                    required=False,
                    semantics=InputSemantics(
                        "retained fitted model for predict mode",
                        ("joblib",),
                        alternative_group="fitted-or-train",
                    ),
                )
            )
            retained["model"] = (
                (RetainedSource(tool="ml/simple-gp", result_path_key="model_artifact"),)
                if tool == gp
                else zoo_sources
            )
        tool.host_input_ports = tuple(ports)
        from caddforge.config import BaseConfig

        excluded = {
            *BaseConfig.model_fields,
            *(port.config_field for port in ports),
            "model_params",
            "generate_scatter_plot",
            "save_report",
            "log_targets" if tool != gp else "report_filename",
        }
        fields = tuple(
            key
            for key in tool.config_cls.model_fields
            if key not in excluded and not key.endswith("_filename")
        )
        deps = tuple(
            Requirement(
                name=name,
                kind="package",
                remedy="Install caddforge-ml with its fitted model dependencies",
            )
            for name in ("pandas", "scikit-learn", "joblib")
        )
        tool.host_spec = HostSpec(
            editable=fields,
            requirements=Requirements(planning=deps, local=deps),
            setup=Capabilities(),
            execution=Capabilities(),
            results=Capabilities(),
            retained_inputs=retained,
        )
        tool.inspect_host_input = staticmethod(inspect_table)
    prediction = (
        Column("id", "row identifier"),
        Column("source_row", "one-based CSV data row"),
        Column("y_pred", "predicted target"),
    )
    for tool in (zoo, gp):
        extra = (
            (
                Column("gp_variance", "latent variance on fitted target scale"),
                Column(
                    "gp_observation_variance",
                    "observation variance on fitted target scale",
                ),
            )
            if tool == gp
            else ()
        )
        tool.host_output_ports = (
            output(
                "model_artifact",
                "opaque fitted model",
                "joblib",
                optional=True,
                reusable=True,
            ),
            output(
                "predictions_csv",
                "predictions",
                "csv",
                prediction + extra,
                reusable=True,
            ),
            output("metrics_json", "evaluation metrics", "json", optional=True),
            output("model_card", "fitted features, versions and model digest", "json"),
        )
    pca.host_output_ports = (
        output(
            "scores_csv",
            "PCA projections",
            "csv",
            (Column("source_row", "one-based CSV data row"),),
            reusable=True,
        ),
        output(
            "components_csv",
            "component loadings",
            "csv",
            (Column("component", "component label"),),
        ),
        output("pca_summary", "variance, features and scaling", "json"),
    )
    factory.host_output_ports = (
        output(
            "summary_csv", "model comparison", "csv", (Column("model", "model key"),)
        ),
        *(
            port
            for model in MODEL_REGISTRY
            for port in (
                output(
                    f"{model}_model",
                    f"opaque fitted {model}",
                    "joblib",
                    optional=True,
                    reusable=True,
                ),
                output(
                    f"{model}_predictions",
                    f"{model} predictions",
                    "csv",
                    prediction,
                    optional=True,
                    reusable=True,
                ),
                output(
                    f"{model}_card",
                    f"{model} fitted features and digest",
                    "json",
                    optional=True,
                ),
            )
        ),
    )


def output(
    key: str,
    role: str,
    fmt: str,
    columns: tuple[Column, ...] = (),
    *,
    optional: bool = False,
    reusable: bool = False,
) -> OutputPort:
    """Describe a public result without changing the default pipeline map."""
    return OutputPort(
        key,
        ArtifactKind.TABULAR_SCORES if columns else ArtifactKind.FILE,
        key,
        required=not optional,
        semantics=OutputSemantics(
            role,
            fmt,
            "table" if columns else "artifact",
            columns=columns,
            records_per_item=Cardinality(0, None) if columns else Cardinality(),
            reusable=reusable,
        ),
    )


def inspect_table(name: str, path: Path, index: int, settings: dict) -> Item:
    """Resolve column roles against the input header without reading estimator bytes."""

    predicting = settings.get("mode") == "predict"
    if name in ("model", "train") and predicting != (name == "model"):
        raise ValueError(
            "Train requires training data and predict requires a retained model"
        )
    if name == "model":
        return inspect_model(name, path, index, settings)
    return inspect_header(name, path, index, settings, explicit=True)


def inspect_header(
    name: str, path: Path, index: int, settings: dict, *, explicit: bool
) -> Item:
    """Validate selected roles with one bounded CSV header read."""
    import csv

    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            line = stream.readline(65537)
        if len(line) > 65536:
            raise ValueError("CSV header exceeds 65536 characters")
        header = next(csv.reader([line], strict=True), [])
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot read {name} CSV header") from error
    if not header or len(set(header)) != len(header) or not all(header):
        raise ValueError("Expected unique CSV column names")
    features = settings.get("feature_columns") or []
    if (
        not isinstance(features, list)
        or (explicit and not features)
        or not all(isinstance(column, str) for column in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("Select distinct feature columns")
    required = set(features)
    for key in ("target_column", "id_column", "smiles_column", "time_column"):
        selected = settings.get(key)
        if selected and not isinstance(selected, str):
            raise ValueError(f"Invalid {key}")
        if selected in features:
            raise ValueError(
                "Features must exclude identifiers, SMILES, time and target"
            )
        if selected and (key in ("smiles_column", "id_column") or name == "train"):
            required.add(selected)
    if missing := required.difference(header):
        raise ValueError(f"Missing columns {sorted(missing)}")
    return Item(format="csv", records=(str(index),))
