"""Tool plugins for caddforge-ml."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputPort, ToolPlugin

from .simple_gp.workflow import SimpleGPConfig, SimpleGPWorkflow
from .model_zoo.workflow import ModelZooConfig, ModelZooWorkflow
from .pca.workflow import PCAConfig, PCAWorkflow
from .model_factory.workflow import ModelFactoryConfig, ModelFactoryWorkflow
from .explore_classifier.workflow import ExploreClassifierConfig, ExploreClassifierWorkflow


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
