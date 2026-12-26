"""Reviewed ANNalog inputs and molecule outputs for local clients."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import AnnalogConfig, ExcludeSettings, GenerationSettings, OutputSettings


def installed_generation(options: dict[str, Any]) -> None:
    """Never deserialize browser- or client-supplied checkpoints or pickle files."""
    generation = GenerationSettings.model_validate(options.get("generation", {}))
    if any(
        (generation.resources_dir, generation.checkpoint_path, generation.vocab_path)
    ):
        raise ValueError("Use the installed ANNalog checkpoint and vocabulary")


def inspect_input(
    name: str, value: str | Path, index: int, settings: dict[str, Any]
) -> Any:
    """Check ordered identities and installed model resources without generation."""
    from caddforge.host import Item
    from .annalog_backend import resolve_resources, verify_bundled
    from .filters import load_exclude_list
    from .postprocess import load_seeds

    if name == "exclude_file":
        excluded = load_exclude_list(ExcludeSettings(path=value))
        if not len(excluded) or excluded.unparsed:
            raise ValueError("Expected a complete, nonempty exclusion list")
        return Item(format=Path(value).suffix[1:].lower(), records=("exclude",))

    installed_generation(settings)
    output = OutputSettings.model_validate(settings.get("output", {}))
    if output.table_format != "tsv" or not output.write_rejected:
        raise ValueError("Use TSV reports with the rejection audit enabled")
    for key in type(output).model_fields:
        if key.endswith("_filename") and getattr(output, key) != getattr(
            OutputSettings(), key
        ):
            raise ValueError("Use default output names")
    config = AnnalogConfig(
        **settings, **{"input_path" if name == "seeds" else "input_smiles": value}
    )
    with ExitStack() as stack:
        verify_bundled(resolve_resources(config, stack))
    seeds = load_seeds(config)
    if any(any(c in seed.seed_id for c in "\t\n\r") for seed in seeds):
        raise ValueError("Seed IDs must fit a single SMILES field")
    return Item(
        format=value.suffix[1:].lower() if isinstance(value, Path) else "smiles",
        records=tuple(seed.seed_id for seed in seeds),
    )


def configure(tool: type) -> None:
    """Declare seed alternatives, exclusions and per-seed product identity."""
    from caddforge.core import InputPort, OutputPort
    from caddforge.host import (
        Capabilities,
        Cardinality,
        Column,
        HostSpec,
        InputSemantics,
        OutputSemantics,
        Requirement,
        Requirements,
    )

    dependencies = tuple(
        Requirement(
            kind="package",
            name=name,
            versions=versions,
            remedy="Install caddforge-ml[annalog] including the bundled checkpoint and vocabulary",
        )
        for name, versions in (
            ("annalog", "==1.0.6"),
            ("torch", ">=2.8,<3"),
            ("chembl-gen-check", "==0.1.3"),
            ("dimorphite-dl", ">=2.1,<3"),
        )
    )
    tool.host_spec = HostSpec(
        requirements=Requirements(planning=dependencies, local=dependencies),
        editable=(
            "smiles_column",
            "id_column",
            "targets",
            "mode",
            "generation",
            "dedup_scope",
            "dedup_normalization",
            "size",
            "closeness",
            "physchem",
            "checks",
            "output",
        ),
        setup=Capabilities(optional=("workbench.v1",)),
        execution=Capabilities(),
        results=Capabilities(),
    )
    ports = {port.name: port for port in tool.input_ports}
    tool.host_input_ports = (
        InputPort(
            "seed",
            "text",
            "input_smiles",
            required=False,
            semantics=InputSemantics(
                "seed", ("smiles",), binding="value", alternative_group="seeds"
            ),
        ),
        replace(
            ports["seeds"],
            semantics=InputSemantics(
                "seed",
                ("csv", "tsv", "smi", "smiles", "txt"),
                alternative_group="seeds",
                ordered=True,
                records_per_item=Cardinality(1, None),
                constraints=(
                    "Use unique seed IDs. Repeated structures may have distinct IDs.",
                ),
            ),
        ),
        replace(
            ports["exclude_file"],
            semantics=InputSemantics(
                "canonical exclusions", ("csv", "tsv", "smi"), binding="selector"
            ),
        ),
    )
    rows = Cardinality(0, None)
    seed = Column("seed_id", "source_id")
    outputs = {
        "analogs": OutputSemantics(
            "SMILES without coordinates, named seed_id:rank",
            "smi",
            "artifact",
            records_per_item=rows,
            ordering="source",
        ),
        "analogs_table": OutputSemantics(
            "accepted analogues",
            "tsv",
            "table",
            records_per_item=rows,
            ordering="source",
            columns=(
                seed,
                Column("rank", "one-based rank within seed", ranking="ascending"),
                Column("generated_smiles", "product SMILES"),
                Column("generation_profile", "generation profile"),
            ),
        ),
        "analogs_sdf": OutputSemantics(
            "generated 2D depictions named seed_id:rank",
            "sdf",
            "structure",
            coordinate_frame="generated 2D",
            records_per_item=rows,
            ordering="source",
        ),
        "rejected_table": OutputSemantics(
            "rejection audit",
            "tsv",
            "table",
            records_per_item=rows,
            columns=(
                seed,
                Column("reason", "rejection reason"),
                Column("generated_smiles_raw", "raw candidate"),
            ),
        ),
    }
    tool.host_output_ports = tuple(
        replace(port, semantics=outputs[port.name]) for port in tool.output_ports
    ) + (
        OutputPort(
            "provenance",
            "file",
            "provenance",
            semantics=OutputSemantics(
                "model and vocabulary digests, ordered seed IDs and product counts",
                "json",
                "artifact",
            ),
        ),
    )
    tool.inspect_host_input = staticmethod(inspect_input)
