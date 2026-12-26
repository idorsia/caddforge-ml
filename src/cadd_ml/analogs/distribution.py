"""Partition independent ANNalog seeds and collect their committed reports."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from statistics import median

from caddforge.config.distribution import DistributionConfig
from caddforge.core.execution import load_result_for_job
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.partitioning import _concatenate_text, _merge_paths, split_path
from caddforge.core.result import Result

from .annalog_backend import CHECKPOINT_FILENAME, VOCAB_FILENAME
from .config import AnnalogConfig
from .postprocess import load_seeds


def prepare(config: AnnalogConfig, directory: Path, options: DistributionConfig) -> Iterator[AnnalogConfig]:
    """Validate identities and retain the coupled inputs once per campaign."""
    if config.dedup_scope == "global" or config.closeness.max_total_seconds is not None:
        raise ValueError("ANNalog scatter requires per_seed deduplication and the derived MCS budget")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "seeds.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for seed in load_seeds(config):
            stream.write(json.dumps({"id": seed.seed_id, "smiles": seed.smiles}) + "\n")

    def retain(source: Path | None, category: str) -> Path | None:
        if source is None:
            return None
        target = directory / category / source.name
        copy_verified(source, target)
        return target

    generation = config.generation
    resources = generation.resources_dir
    checkpoint = generation.checkpoint_path or (resources / CHECKPOINT_FILENAME if resources else None)
    vocabulary = generation.vocab_path or (resources / VOCAB_FILENAME if resources else None)
    if bool(checkpoint) != bool(vocabulary):
        raise ValueError("ANNalog needs both custom checkpoint and vocabulary files")
    settings = generation.model_copy(update={
        "resources_dir": None, "checkpoint_path": retain(checkpoint, "checkpoint"),
        "vocab_path": retain(vocabulary, "vocabulary"),
    })
    excluded = config.exclude.model_copy(update={"path": retain(config.exclude.path, "exclude")})
    for chunk in split_path(manifest, directory, chunks=options.chunks,
                            chunk_size=options.chunk_size, strategy="lines"):
        yield config.model_copy(update={
            "input_path": None, "records_manifest": chunk, "generation": settings, "exclude": excluded,
        })


def verify(job: Job, config: AnnalogConfig, result: Result) -> None:
    """Verify the complete scientific output inventory before reuse."""
    root = Path(job.run_directory).resolve()
    checksums = result.extra.get("artifact_sha256", {})
    required = {"analogs_smi", "analogs_table", "results_json", "resolved_config_json"}
    if config.output.write_rejected:
        required.add("rejected_table")
    if config.output.write_sdf:
        required.add("analogs_sdf")
    if not required <= checksums.keys():
        raise ValueError(f"Missing ANNalog artifact checksums for {job.id}")
    for key, checksum in checksums.items():
        path = Path(result.paths[key]).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != checksum:
            raise ValueError(f"ANNalog artifact {key} failed verification for {job.id}")


def collect(job: Job, config: AnnalogConfig, children: list[Job]) -> Result:
    """Pool in manifest order, with strict shortfalls and failed shards visible."""
    output = Path(job.run_directory) / "results"
    output.mkdir(parents=True, exist_ok=True)
    settings = config.output
    tables = {
        "analogs_table": (settings.analogs_table_filename, settings.table_format),
        "analogs_smi": (settings.analogs_smi_filename, "lines"),
    }
    if settings.write_rejected:
        tables["rejected_table"] = settings.rejected_filename, settings.table_format
    if settings.write_sdf:
        tables["analogs_sdf"] = settings.analogs_sdf_filename, "sdf"
    results = []
    missing = []
    shortfalls = []
    failed = []
    per_seed = {}
    metrics = {}
    for child in children:
        result = load_result_for_job(child)
        if result is None or "analogs_table" not in result.paths:
            missing.append(child.id)
            continue
        verify(child, config, result)
        results.append(result)
        if result.status != JobStatus.COMPLETED:
            failed.append(child.id)
        child_seeds = result.extra["per_seed"]
        if per_seed.keys() & child_seeds.keys():
            raise ValueError("Duplicate ANNalog seed ID in collected shards")
        per_seed.update(child_seeds)
        shortfalls.extend(result.extra.get("strict_shortfall", []))
        for key, value in result.metrics.items():
            if key in {"seeds", "accepted", "rejected", "seeds_meeting_target", "seeds_meeting_strict_target"} or key.startswith(("rejected_", "flagged_", "closeness_")):
                metrics[key] = metrics.get(key, 0) + value if not isinstance(value, bool) else bool(metrics.get(key) or value)
    paths = {}
    if results:
        for key, (filename, reducer) in tables.items():
            sources = [Path(result.paths[key]) for result in results]
            path = output / filename
            if reducer == "lines":
                _concatenate_text(sources, path)
            else:
                _merge_paths(sources, path, reducer)
            paths[key] = path
        # The collector is a distinct job and does not inherit GUI metadata.
        from .report import review_table
        paths["accepted_csv"] = review_table(paths["analogs_table"], settings)
        with paths["analogs_table"].open(encoding="utf-8", newline="") as stream:
            scores = [float(row["mpo_score"]) for row in csv.DictReader(stream, delimiter=settings.delimiter)
                      if row.get("mpo_score")]
        if scores:
            metrics.update(mean_mpo_score=round(sum(scores) / len(scores), 4),
                           median_mpo_score=round(median(scores), 4))
        counts = [entry["accepted"] for entry in per_seed.values()]
        metrics.update(accepted_min_per_seed=min(counts), accepted_max_per_seed=max(counts),
                       accepted_mean_per_seed=round(sum(counts) / len(counts), 3),
                       rounds_used_max=max(entry["rounds_used"] for entry in per_seed.values()))
    metrics.update(requested_per_seed=config.targets.target_molecules, strict=config.targets.strict,
                   chunks_unavailable=len(missing))
    extra = {
        "per_seed": per_seed, "strict_shortfall": shortfalls, "unavailable_chunks": missing, "failed_chunks": failed,
        "generators": [result.extra.get("generator", {}) for result in results],
    }
    if results:
        resolved = paths["resolved_config_json"] = output / settings.resolved_config_filename
        copy_verified(Path(results[0].paths["resolved_config_json"]), resolved)
    summary = paths["results_json"] = output / settings.results_filename
    summary.write_text(json.dumps({"metrics": metrics, **extra}, indent=2), encoding="utf-8")
    extra["artifact_sha256"] = {key: file_sha256(path) for key, path in paths.items()}
    status = JobStatus.COMPLETED if results and not missing and not failed else JobStatus.FAILED
    return Result(job.id, "annalog", status, metrics, paths, extra)
