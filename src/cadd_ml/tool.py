"""Tool plugins for caddforge-ml."""

from __future__ import annotations

from importlib.util import find_spec

from .explore_classifier.batch import ThresholdConfig, ThresholdWorkflow

from caddforge.core import (
    ArtifactKind,
    InputPort,
    OutputPort,
    SplitContract,
    ToolPlugin,
)

from .simple_gp.workflow import SimpleGPConfig, SimpleGPWorkflow
from .model_zoo.workflow import ModelZooConfig, ModelZooWorkflow
from .pca.workflow import PCAConfig, PCAWorkflow
from .model_factory.workflow import ModelFactoryConfig, ModelFactoryWorkflow
from .explore_classifier.workflow import ExploreClassifierConfig, ExploreClassifierWorkflow
from .analogs import distribution as annalog_distribution
from .analogs.workflow import AnnalogConfig, AnnalogWorkflow


class SimpleGPTool(ToolPlugin):
    """Plugin entry class for the Simple GP tool."""

    section = "ml"
    name = "simple-gp"
    config_cls = SimpleGPConfig
    workflow_cls = SimpleGPWorkflow
    input_ports = (
        InputPort("train", ArtifactKind.TABULAR_SCORES, "train_path", required=False),
        InputPort("test", ArtifactKind.TABULAR_SCORES, "test_path", required=False),
    )


class PCATool(ToolPlugin):
    """Plugin entry class for PCA."""

    section = "ml"
    name = "pca"
    config_cls = PCAConfig
    workflow_cls = PCAWorkflow
    input_ports = (InputPort("data", ArtifactKind.TABULAR_SCORES, "data_path"),)


class ModelZooTool(ToolPlugin):
    """Plugin entry class for the model zoo."""

    section = "ml"
    name = "model-zoo"
    config_cls = ModelZooConfig
    workflow_cls = ModelZooWorkflow
    input_ports = (
        InputPort("train", ArtifactKind.TABULAR_SCORES, "train_path", required=False),
        InputPort("test", ArtifactKind.TABULAR_SCORES, "test_path", required=False),
    )


class ModelFactoryTool(ToolPlugin):
    """Plugin entry class for the model factory."""

    section = "ml"
    name = "model-factory"
    config_cls = ModelFactoryConfig
    workflow_cls = ModelFactoryWorkflow
    input_ports = (
        InputPort("train", ArtifactKind.TABULAR_SCORES, "train_path"),
        InputPort("test", ArtifactKind.TABULAR_SCORES, "test_path", required=False),
    )


class ExploreClassifierTool(ToolPlugin):
    """Plugin entry for interactive classifier exploration."""

    section = "ml"
    name = "explore-classifier"
    config_cls = ExploreClassifierConfig
    workflow_cls = ExploreClassifierWorkflow


class AnnalogTool(ToolPlugin):
    """Plugin entry class for ANNalog analogue generation."""

    section = "ml"
    name = "annalog"
    config_cls = AnnalogConfig
    workflow_cls = AnnalogWorkflow
    input_ports = (
        InputPort("records_manifest", ArtifactKind.FILE, "records_manifest", required=False),
        InputPort("exclude_file", ArtifactKind.FILE, "exclude", required=False, runtime_selector="exclude.path"),
        InputPort("checkpoint", ArtifactKind.FILE, "generation", required=False, runtime_selector="generation.checkpoint_path"),
        InputPort("vocabulary", ArtifactKind.FILE, "generation", required=False, runtime_selector="generation.vocab_path"),
        InputPort(
            "seeds",
            ArtifactKind.MOLECULE_COLLECTION,
            "input_path",
            required=False,
            description="Seed molecules to generate analogues for.",
        ),
    )
    output_ports = (
        OutputPort(
            "analogs",
            ArtifactKind.MOLECULE_COLLECTION,
            "analogs_smi",
            description="Accepted analogues as a SMILES file.",
        ),
        OutputPort(
            "analogs_table",
            ArtifactKind.TABULAR_SCORES,
            "analogs_table",
            description=(
                "Per-molecule table with structural edit categories, provenance, "
                "descriptors and MPO scores. Written as TSV by default, so a "
                "downstream filter.tabular stage needs input_delimiter: \"\\t\"."
            ),
        ),
        OutputPort(
            "analogs_sdf",
            ArtifactKind.MOLECULE_COLLECTION,
            "analogs_sdf",
            required=False,
            description="Optional SDF with 2D coordinates and all columns as SD tags.",
        ),
        OutputPort(
            "rejected_table",
            ArtifactKind.TABULAR_SCORES,
            "rejected_table",
            required=False,
            description="Audit trail of discarded molecules and their reasons.",
        ),
    )
    split_contracts = (
        SplitContract(
            input_field="input_path", prepare=annalog_distribution.prepare,
            collect=annalog_distribution.collect, verify=annalog_distribution.verify,
            retains_inputs=True, legacy_scatter=False,
        ),
    )




class ThresholdTool(ToolPlugin):
    """Save a new binary classifier version with a reviewed decision threshold."""

    section = "ml"
    name = "classifier-threshold"
    config_cls = ThresholdConfig
    workflow_cls = ThresholdWorkflow
    input_ports = (InputPort("model", ArtifactKind.FILE, "model_path"),)
    output_ports = (
        OutputPort("model", ArtifactKind.FILE, "model_artifact"),
        OutputPort("provenance", ArtifactKind.FILE, "provenance"),
    )



if find_spec("caddforge.host") is not None:

    from importlib import import_module

    if hasattr(import_module("caddforge.host.catalog"), "host_outputs"):
        from .portable import configure

        configure(ExploreClassifierTool, ThresholdTool, ModelZooTool, SimpleGPTool, PCATool, ModelFactoryTool)

        from .analogs.portable import configure as configure_annalog

        configure_annalog(AnnalogTool)
