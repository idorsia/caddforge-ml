"""Producer declarations for installed Host v1 clients."""

from dataclasses import replace
from pathlib import Path

from caddforge.core import ArtifactKind, OutputPort, ToolPlugin
from caddforge.host import (
    Capabilities,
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
    session: type[ToolPlugin], threshold: type[ToolPlugin], zoo: type[ToolPlugin]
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
    zoo.host_spec = HostSpec(
        setup=Capabilities(),
        execution=Capabilities(),
        results=Capabilities(),
        editable=(
            "target_column",
            "task",
            "feature_columns",
            "ignore_columns",
            "id_column",
            "model_name",
            "test_size",
            "random_state",
            "positive_class",
        ),
        requirements=Requirements(planning=(), local=()),
    )
    zoo.host_input_ports = tuple(
        replace(
            port,
            required=port.name == "train",
            semantics=InputSemantics(
                "training table" if port.name == "train" else "evaluation table",
                ("csv",),
                items=Cardinality(int(port.name == "train"), 1),
            ),
        )
        for port in zoo.input_ports
    )
    zoo.inspect_host_input = staticmethod(inspect_table)
    zoo.host_output_ports = (
        OutputPort(
            "model",
            ArtifactKind.FILE,
            "model_artifact",
            semantics=OutputSemantics(
                "opaque fitted model", "joblib", "artifact", reusable=True
            ),
        ),
        OutputPort(
            "predictions",
            ArtifactKind.TABULAR_SCORES,
            "predictions_csv",
            semantics=OutputSemantics(
                "row predictions", "csv", "table", records_per_item=Cardinality(1, None)
            ),
        ),
        OutputPort(
            "metrics",
            ArtifactKind.FILE,
            "metrics_json",
            semantics=OutputSemantics("model metrics", "json", "artifact"),
        ),
    )


def inspect_table(name: str, path: Path, index: int, settings: dict) -> Item:
    """Check the declared table roles without loading a fitted estimator."""
    import csv

    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(set(header)) != len(header):
        raise ValueError("Expected unique CSV column names")
    features = settings.get("feature_columns")
    if (
        not isinstance(features, list)
        or not features
        or len(set(features)) != len(features)
    ):
        raise ValueError("Select distinct feature columns")
    required = set(features)
    if required.intersection(
        {settings.get("target_column"), settings.get("id_column")}
    ):
        raise ValueError("Features must exclude the target and row identifier")
    if name == "train":
        if settings.get("target_column"):
            required.add(settings["target_column"])
    if settings.get("id_column"):
        required.add(settings["id_column"])
    if missing := required.difference(header):
        raise ValueError(f"Missing columns {sorted(missing)}")
    return Item(format="csv", records=(str(index),))
