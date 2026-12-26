"""Workflow for ANNalog analogue generation."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from caddforge.core.artifact_sync import ArtifactSyncQueue
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import reported_workflow
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.progress import StageProgress
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from .checks import MoleculeChecker, PrecedentChecker, build_profile
from .closeness import ClosenessScorer
from .config import AnnalogConfig, ClosenessSettings
from .dedup import DedupKeyBuilder
from .filters import load_exclude_list
from .generation import (
    AnalogGenerator,
    GenerationRequest,
)
from .ionization import PHYSIOLOGICAL_PH
from .ionization import engine_version as ionization_engine_version
from .physchem import DESCRIPTOR_NAMES, MpoScorer
from .postprocess import (
    ALL_REJECTION_REASONS,
    AcceptanceFunnel,
    AcceptedRecord,
    RejectedRecord,
    Seed,
    load_seeds,
)
from .presets import (
    ASCENDING_SORT_KEYS,
    GenerationProfile,
    ResolvedFilters,
    ResolvedGeneration,
    default_max_rounds,
    get_mode_spec,
    get_portfolio,
    resolve_filters,
    resolve_generation,
)
from .report import (
    accepted_columns,
    record_to_row,
    write_rejected,
    write_sdf,
    write_smi,
    write_table,
)

logger = logging.getLogger(__name__)
_PARTIAL_SAVE_INTERVAL = 30.0


class AnnalogWorkflow(Workflow):  # type: ignore[misc]
    """Generate analogues for one or more seed molecules using ANNalog."""

    tool_name = "annalog"
    section = "ml"

    def __init__(
        self,
        config: AnnalogConfig,
        generator: AnalogGenerator | None = None,
        checker: MoleculeChecker | None = None,
        **_compat: Any,
    ) -> None:
        """Initialize the workflow.

        Args:
            config: Tool configuration.
            generator: Optional generator override. When omitted the real ANNalog
                backend is constructed lazily, so tests and alternative compute
                backends can substitute their own implementation.
            checker: Optional precedent-checker override, used for the same reason.
            **_compat: Ignored, for forward compatibility with the executor.
        """
        self.config = config
        self._generator = generator
        self._runtime_generator: AnalogGenerator | None = None
        self._checker = checker
        self._context: Any | None = None

    def prepare_job(self) -> Job:
        """Allocate the run directory, persist metadata/config, and register the job."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "mode": self.config.mode,
                "dimorphite_dl_version": ionization_engine_version(),
                "ionization_ph": PHYSIOLOGICAL_PH,
            },
        )
        job.save_metadata(run_dir / "metadata.json")
        persist_config(self.config, run_dir)
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Run through the core lifecycle for either Python or backend execution."""
        if context is not None and context.managed_execution:
            return self._run_science(job, context)
        runtime = context or context_from_job(job)
        return execute_job(job, self._run_science, runtime, registry_path=self.config.registry_path)

    @reported_workflow("cadd_ml.analogs")
    def _run_science(self, job: Job, context: RuntimeContext) -> Result:
        if "shard_index" in job.metadata:
            raise ValueError("ANNalog scatter requires an explicit submission mode, such as individual")
        self._context = context
        work = self._work_results_dir(context.results_dir, context, job.id)
        partial_path = context.run_dir / "partials" / f"analogs-{uuid4().hex}.smi"
        partial_sync = ArtifactSyncQueue(interval_seconds=1.0) if context.allocated_runtime else None
        original = self.config
        logger.info("Starting ANNalog analogue generation for job %s", job.id)
        try:
            if context.allocated_runtime:
                self.config = self._stage_inputs(work.parent / f"inputs-{job.id}")
            metrics, extra, paths, shortfall = self._generate(work, logger, partial_path, partial_sync)
            if "gui_contract_version" in job.metadata and "host_review" not in job.metadata:
                paths["accepted_csv"] = self._review_table(paths["analogs_table"])
            if "host_review" in job.metadata:
                model = extra["generator"]
                provenance = {
                    "model": {key: model[key] for key in (
                        "annalog_version", "torch_version", "checkpoint_sha256",
                        "vocabulary_sha256", "vocabulary_size", "device",
                    )},
                    "seeds": [{"seed_id":key, "accepted":values["accepted"]}
                              for key,values in extra["per_seed"].items()],
                    "excluded": extra["exclude_list"]["structures"],
                }
                paths["provenance"] = work / "provenance.json"
                paths["provenance"].write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            extra["artifact_sha256"] = {key: file_sha256(path) for key, path in paths.items()}
            if work != context.results_dir:
                paths = self._publish_scratch_results(paths, work, context.results_dir, context, logger)
            status = JobStatus.FAILED if shortfall else JobStatus.COMPLETED
            if shortfall:
                extra["strict_shortfall"] = shortfall
                logger.error("Strict target not met: %s", shortfall)
        except Exception as exc:
            logger.exception("ANNalog analogue generation failed")
            if context.allocated_runtime:
                context.retain_scratch("ANNalog execution or publication was interrupted")
            status = JobStatus.FAILED
            metrics, extra, paths = {"error": str(exc)}, {"traceback": repr(exc)}, {}
        finally:
            self.config = original
            self._close_runtime_generator(logger)
            if partial_sync is not None and not partial_sync.finalize().complete:
                context.retain_scratch("ANNalog partial output publication remains incomplete")
                logger.warning("ANNalog partial output publication remains incomplete")
        if partial_path.is_file():
            paths["analogs_partial_smi"] = partial_path
        return Result(job.id, self.tool_name, status, metrics, paths, extra)

    def _review_table(self, table: Path) -> Path:
        """Stream the native TSV into a CSV view for the shared Workbench."""
        import csv
        if self.config.output.table_format == "csv":
            return table
        view = table.parent / "workbench" / "accepted.csv"
        view.parent.mkdir(exist_ok=True)
        with table.open(encoding="utf-8", newline="") as src, view.open("w", encoding="utf-8", newline="") as dst:
            csv.writer(dst).writerows(csv.reader(src, delimiter="\t"))
        return view

    def _stage_inputs(self, directory: Path) -> AnnalogConfig:
        """Stage only the configured input files on allocated workers."""
        from .annalog_backend import CHECKPOINT_FILENAME, VOCAB_FILENAME

        def stage(path: Path | None, category: str) -> Path | None:
            if path is None:
                return None
            target = directory / category / path.name
            copy_verified(path, target)
            return target

        config = self.config
        generation = config.generation
        resources = generation.resources_dir
        checkpoint = generation.checkpoint_path or (resources / CHECKPOINT_FILENAME if resources else None)
        vocabulary = generation.vocab_path or (resources / VOCAB_FILENAME if resources else None)
        return config.model_copy(update={
            "input_path": stage(config.input_path, "seeds"),
            "records_manifest": stage(config.records_manifest, "records"),
            "exclude": config.exclude.model_copy(update={"path": stage(config.exclude.path, "exclude")}),
            "generation": generation.model_copy(update={
                "resources_dir": None, "checkpoint_path": stage(checkpoint, "checkpoint"),
                "vocab_path": stage(vocabulary, "vocabulary"),
            }),
        })

    @staticmethod
    def _work_results_dir(
        results_dir: Path, context: Any | None, job_id: str
    ) -> Path:
        """Choose scratch for allocated execution and persistent results otherwise."""
        if context is None or not bool(getattr(context, "allocated_runtime", False)):
            return results_dir
        scratch_dir = Path(context.scratch_dir) / "annalog-results" / job_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @staticmethod
    def _publish_scratch_results(
        paths: dict[str, Path],
        scratch_results_dir: Path,
        persistent_results_dir: Path,
        context: Any | None,
        run_logger: logging.Logger,
    ) -> dict[str, Path]:
        """Verify and publish closed scratch artifacts before terminal status.

        Args:
            paths: Source artifact paths produced under scratch.
            scratch_results_dir: Root of the job-local artifact tree.
            persistent_results_dir: Durable job result directory.
            context: Runtime context, retained on unresolved publication.
            run_logger: Per-job logger.

        Returns:
            dict[str, Path]: Result paths remapped to durable destinations.

        Raises:
            RuntimeError: If one or more closed artifacts cannot be published.
        """
        copies: list[tuple[Path, Path]] = []
        published: dict[str, Path] = {}
        for key, source in paths.items():
            source = Path(source)
            try:
                relative = source.relative_to(scratch_results_dir)
            except ValueError as exc:
                raise RuntimeError(
                    f"ANNalog scratch artifact escapes its result root: {source}"
                ) from exc
            destination = persistent_results_dir / relative
            copies.append((source, destination))
            published[key] = destination

        queue = ArtifactSyncQueue(interval_seconds=1.0)
        queue.enqueue_files(copies, group_id="annalog-final-results")
        report = queue.finalize()
        if not report.complete:
            pending = ", ".join(str(copy.destination) for copy in report.pending)
            if context is not None and hasattr(context, "retain_scratch"):
                context.retain_scratch(
                    "ANNalog result publication incomplete: " + pending
                )
            raise RuntimeError(
                "ANNalog completed scientific work but could not publish closed "
                f"artifacts: {pending}"
            )
        run_logger.info("Published %d ANNalog artifact(s) from scratch", len(copies))
        return published

    def _generate(
        self, results_dir: Path, run_logger: logging.Logger, partial_path: Path,
        partial_sync: ArtifactSyncQueue | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path], list[str]]:
        """Run generation for every seed and write the reports.

        Args:
            results_dir: Directory for output files.
            run_logger: Per-job logger.
            partial_path: Persistent SMILES snapshot for this run attempt.

        Returns:
            tuple: ``(metrics, extra, paths, shortfall)`` where ``shortfall``
                lists seeds that failed their strict target.
        """
        cfg = self.config
        # Seeds and candidates must share one key builder, or echo
        # detection stops matching.
        dedup = DedupKeyBuilder(cfg.dedup_normalization)
        seeds = load_seeds(cfg, dedup)
        run_logger.info("Loaded %s seed molecule(s)", len(seeds))

        generator = self._resolve_generator()
        filters = resolve_filters(cfg)
        exclude = load_exclude_list(cfg.exclude)
        if exclude.source is not None:
            run_logger.info(
                "Exclude list %s: %s structure(s)", exclude.source, len(exclude)
            )
        closeness = self._resolve_closeness(run_logger, seed_count=len(seeds))
        checker = self._resolve_checker(filters, run_logger)
        scorer = MpoScorer(build_profile(cfg, filters, checker), filters.pass_threshold)
        funnel = AcceptanceFunnel(
            cfg,
            filters=filters,
            exclude=exclude if len(exclude) else None,
            closeness=closeness,
            scorer=scorer,
            checker=checker,
            compute_physchem=cfg.physchem.enabled,
            dedup=dedup,
        )
        if not cfg.physchem.enabled:
            run_logger.info(
                "Physicochemical scoring is disabled; the size window "
                "(seed-relative %s, absolute %s-%s heavy atoms) still applies",
                filters.size_relative_tolerance,
                cfg.size.min_heavy_atoms,
                cfg.size.max_heavy_atoms,
            )

        accepted: list[AcceptedRecord] = []
        rejected: list[RejectedRecord] = []
        per_seed: dict[str, dict[str, Any]] = {}
        shortfall: list[str] = []

        saved_count = 0
        next_save = 0.0
        staged_partial = results_dir / f".{partial_path.name}.pending"

        def save_partial(current_seed: list[AcceptedRecord], force: bool) -> None:
            nonlocal saved_count, next_save
            total = len(accepted) + len(current_seed)
            if total == saved_count or (not force and monotonic() < next_save):
                return
            next_save = monotonic() + _PARTIAL_SAVE_INTERVAL
            try:
                write_smi(staged_partial, [*accepted, *current_seed])
                if partial_sync is None:
                    copy_verified(staged_partial, partial_path)
                else:
                    partial_sync.enqueue_snapshot(
                        staged_partial, partial_path, snapshot_directory=results_dir / ".snapshots",
                        preserve_pending=True,
                    )
            except OSError as exc:
                run_logger.warning("Could not save partial ANNalog output: %s", exc)
                return
            finally:
                try:
                    staged_partial.unlink(missing_ok=True)
                except OSError:
                    pass
            if saved_count == 0:
                run_logger.info("Partial accepted analogues are saved to %s", partial_path)
            saved_count = total

        for seed in seeds:
            if cfg.records_manifest:
                closeness.begin_independent_seed()
            funnel.begin_seed()
            seed_accepted, seed_rejected, seed_stats = self._generate_for_seed(
                seed, generator, funnel, run_logger, save_partial
            )
            accepted.extend(seed_accepted)
            rejected.extend(seed_rejected)
            window = funnel.size_window(seed)
            seed_stats["heavy_atoms"] = seed.heavy_atoms
            seed_stats["size_window"] = [window.minimum, window.maximum]
            per_seed[seed.seed_id] = seed_stats
            if cfg.targets.strict and not seed_stats["strict_target_met"]:
                shortfall.append(
                    f"{seed.seed_id}: accepted {seed_stats['accepted']} of "
                    f"{cfg.targets.target_molecules} requested after "
                    f"{seed_stats['rounds_used']} round(s) "
                    f"({seed_stats['stopped_reason']})"
                )

        accepted = self._sort_accepted(accepted, filters.sort_by)
        paths = self._write_reports(
            results_dir, accepted, rejected, filters, checker, closeness
        )
        metrics = self._build_metrics(seeds, accepted, rejected, per_seed, closeness)

        resolved = resolve_generation(cfg)
        resolved_payload = {
            "mode": cfg.mode,
            "ionization": {
                "engine": "dimorphite-dl",
                "version": ionization_engine_version(),
                "ph": PHYSIOLOGICAL_PH,
                "precision": 0.0,
            },
            "portfolio": [
                {
                    "name": profile.name,
                    "method": profile.method,
                    "prefix_fraction": profile.prefix_fraction,
                    "temperature": profile.temperature,
                    "exploration": profile.exploration,
                    "loops": profile.loops,
                    "variant_number": profile.variant_number,
                    "reserve": profile.reserve,
                }
                for profile in get_portfolio(cfg.mode)
            ],
            "generation": resolved.to_dict(),
            "filters": filters.to_dict(),
            "closeness": {
                **cfg.closeness.model_dump(),
                "target_category": cfg.mode,
                "effective_max_total_seconds": closeness.max_total_seconds,
            },
            "targets": {
                **cfg.targets.model_dump(),
                "effective_max_rounds": (
                    cfg.targets.max_rounds
                    if cfg.targets.max_rounds is not None
                    else default_max_rounds(cfg.mode)
                ),
            },
            "physchem": scorer.profile.model_dump(),
            "dedup_scope": cfg.dedup_scope,
            "dedup_normalization": cfg.dedup_normalization,
        }
        resolved_path = results_dir / cfg.output.resolved_config_filename
        resolved_path.write_text(
            json.dumps(resolved_payload, indent=2, default=str), encoding="utf-8"
        )
        paths["resolved_config_json"] = resolved_path

        extra: dict[str, Any] = {
            "per_seed": per_seed,
            "resolved": resolved_payload,
            "generator": generator.describe(),
            "checks": checker.describe() if checker is not None else {"enabled": False},
            "exclude_list": {
                "path": str(exclude.source) if exclude.source else None,
                "structures": len(exclude),
                "unparsed": exclude.unparsed,
            },
        }

        summary_path = results_dir / cfg.output.results_filename
        summary_path.write_text(
            json.dumps({"metrics": metrics, **extra}, indent=2, default=str),
            encoding="utf-8",
        )
        paths["results_json"] = summary_path

        run_logger.info(
            "Accepted %s molecule(s) across %s seed(s); %s rejected",
            len(accepted),
            len(seeds),
            len(rejected),
        )
        return metrics, extra, paths, shortfall

    def _generate_for_seed(
        self,
        seed: Seed,
        generator: AnalogGenerator,
        funnel: AcceptanceFunnel,
        run_logger: logging.Logger,
        save_partial: Callable[[list[AcceptedRecord], bool], None],
    ) -> tuple[list[AcceptedRecord], list[RejectedRecord], dict[str, Any]]:
        """Generate and filter analogues for a single seed.

        Rounds escalate rather than repeat: the beam decoders contain no
        randomness, so an identical second round would reproduce identical
        output. Each round therefore widens the beam and, for the deterministic
        methods, switches to randomized SMILES encodings of the seed so the
        encoder input genuinely differs.

        Args:
            seed: The seed molecule.
            generator: Analogue generator.
            funnel: Acceptance funnel, already scoped to this seed.
            run_logger: Per-job logger.
            save_partial: Publish a persistent snapshot of accepted molecules.

        Returns:
            tuple: ``(accepted, rejected, stats)`` for this seed.
        """
        cfg = self.config
        targets = cfg.targets
        base = resolve_generation(cfg)
        minimum = targets.minimum_accepted()

        accepted: list[AcceptedRecord] = []
        rejected: list[RejectedRecord] = []
        history: list[dict[str, Any]] = []

        stalled = 0
        rounds_used = 0
        stopped_reason = "round_budget_exhausted"

        # A mode sizes its own round budget from its portfolio, so a reserve
        # profile is actually reachable. An explicitly configured max_rounds
        # always wins, including one that deliberately stops short.
        max_rounds = (
            targets.max_rounds
            if targets.max_rounds is not None
            else default_max_rounds(self.config.mode)
        )

        progress = StageProgress(
            f"generation/{seed.seed_id}",
            max_rounds,
            logger=run_logger,
            interval_seconds=cfg.progress_interval_seconds,
            unit="rounds",
        )

        for round_index in range(max_rounds):
            request = self._build_request(base, round_index, seed.smiles)
            rounds_used = round_index + 1

            raw = generator.generate(seed.smiles, request)

            # Score candidates in bounded look-ahead batches. The funnel itself
            # remains the one state-mutating, ordered pass. In strict mode this
            # prevents a large final decoder batch from spending MCS budget on
            # thousands of records after the exact accepted target is already
            # met; at most one look-ahead batch is surplus work.
            workers = getattr(generator, "num_workers", None) or 1
            lookahead = max(64, workers * 8)
            before = len(accepted)
            raw_processed = 0
            prefetched = 0
            for offset in range(0, len(raw), lookahead):
                batch = raw[offset : offset + lookahead]
                if funnel.closeness is not None:
                    prefetched += funnel.prefetch_closeness(
                        seed, batch, max_workers=workers
                    )
                for candidate in batch:
                    # Strict means exactly N reported molecules per seed, not at
                    # least N. Stop before processing surplus candidates so they
                    # do not enter global accepted-dedup state and suppress
                    # another seed's legitimate output.
                    if targets.strict and len(accepted) >= targets.target_molecules:
                        break
                    outcome = funnel.process(
                        seed,
                        candidate,
                        round_index=round_index,
                        round_seed=request.seed,
                        generation_profile=request.profile_name,
                    )
                    raw_processed += 1
                    if outcome.accepted is not None:
                        accepted.append(outcome.accepted)
                    elif outcome.rejected is not None:
                        rejected.append(outcome.rejected)
                save_partial(accepted, False)
                if targets.strict and len(accepted) >= targets.target_molecules:
                    break
            save_partial(accepted, True)
            gained = len(accepted) - before

            history.append(
                {
                    "round": round_index,
                    "profile": request.profile_name,
                    "method": request.method,
                    "generation_number": request.generation_number,
                    "temperature": request.temperature,
                    "prefix": request.prefix,
                    "exploration": request.exploration,
                    "variant_number": request.variant_number,
                    "loops": request.loops,
                    "seed": request.seed,
                    "raw_generated": len(raw),
                    "raw_processed": raw_processed,
                    "closeness_prefetched": prefetched,
                    "accepted_new": gained,
                    "accepted_total": len(accepted),
                }
            )
            run_logger.info(
                "Seed %s round %s (%s, width %s, %s): %s raw, %s new, %s total",
                seed.seed_id,
                round_index,
                request.method,
                request.generation_number,
                request.exploration,
                len(raw),
                gained,
                len(accepted),
            )
            progress.update(
                rounds_used,
                force=True,
                accepted_total=len(accepted),
                accepted_new=gained,
                raw_generated=len(raw),
            )

            if len(accepted) >= targets.target_molecules:
                stopped_reason = "target_reached"
                break
            if not targets.strict and len(accepted) >= minimum:
                stopped_reason = "minimum_fraction_reached"
                break

            if gained == 0:
                stalled += 1
                if stalled >= targets.max_stalled_rounds:
                    stopped_reason = "stalled"
                    run_logger.warning(
                        "Seed %s: %s consecutive round(s) produced no new molecule; "
                        "stopping early with %s accepted",
                        seed.seed_id,
                        stalled,
                        len(accepted),
                    )
                    break
            else:
                stalled = 0

        progress.update(
            rounds_used,
            force=True,
            status="completed",
            stop_reason=stopped_reason,
            accepted_total=len(accepted),
        )

        stats = {
            "requested": targets.target_molecules,
            "minimum_accepted": minimum,
            "accepted": len(accepted),
            "rejected": len(rejected),
            "rounds_used": rounds_used,
            "stopped_reason": stopped_reason,
            "target_met": len(accepted) >= minimum,
            "strict_target_met": len(accepted) >= targets.target_molecules,
            "rounds": history,
        }
        return accepted, rejected, stats

    def _build_request(
        self, base: ResolvedGeneration, round_index: int, seed_smiles: str
    ) -> GenerationRequest:
        """Build the generation request for one round.

        Args:
            base: Resolved round-zero parameters.
            round_index: Zero-based round number.
            seed_smiles: The seed being generated from, needed to resolve a
                fractional prefix against this molecule's own length.

        Returns:
            GenerationRequest: Parameters for this round, escalated as needed.
        """
        targets = self.config.targets

        # In mode runs each round draws the next profile from the portfolio, so
        # successive rounds change *strategy* rather than only widening the
        # beam. Escalation resumes once the portfolio is exhausted.
        portfolio = get_portfolio(self.config.mode)
        profile = portfolio[round_index % len(portfolio)]
        cycle = round_index // len(portfolio)

        width = base.generation_number
        if cycle:
            width = round(width * targets.escalation_growth**cycle)
        width = max(1, min(width, targets.max_generation_number))
        return self._profile_request(profile, base, width, round_index, seed_smiles)

    def _profile_request(
        self,
        profile: GenerationProfile,
        base: ResolvedGeneration,
        width: int,
        round_index: int,
        seed_smiles: str,
    ) -> GenerationRequest:
        """Build a request from one portfolio profile.

        Explicitly configured generation fields still take precedence over the
        profile, so a user can pin a decoder or temperature while keeping the
        mode's gating and scheduling.

        Args:
            profile: Portfolio entry for this round.
            base: Resolved parameters, carrying any explicit user overrides.
            width: Generation budget for this round.
            round_index: Zero-based round number.
            seed_smiles: Seed being generated from, for fractional prefixes.

        Returns:
            GenerationRequest: Parameters for this round.
        """
        settings = self.config.generation
        explicit = settings.model_fields_set

        # For these fields None is the "unset, fill from the profile" sentinel,
        # so membership in model_fields_set is the wrong test: writing
        # `temperature: null` explicitly would otherwise pass None straight to
        # the sampling decoder.
        method = settings.method if settings.method is not None else profile.method
        temperature = (
            settings.temperature
            if settings.temperature is not None
            else (
                profile.temperature
                if profile.temperature is not None
                # Beam decoders ignore temperature, but GenerationRequest keeps
                # the field concrete. Do not inherit unrelated configuration merely to fill an
                # ignored value.
                else 1.0
            )
        )
        exploration = (
            settings.exploration
            if settings.exploration is not None
            else profile.exploration
        )
        loops = settings.loops if settings.loops is not None else profile.loops

        # A non-zero absolute prefix wins. A fraction wins over the disabled
        # sentinel prefix=0, so users may spell both ``prefix: 0`` and a useful
        # fraction. Otherwise an explicitly written 0/"" disables the mode
        # profile's prefix; testing truthiness here used to ignore that override.
        if settings.prefix not in (None, 0, ""):
            prefix: int | str = settings.prefix
        elif settings.prefix_fraction is not None:
            prefix = base.prefix_for(seed_smiles)
        elif "prefix" in explicit and settings.prefix is not None:
            prefix = 0
        elif profile.prefix_fraction is None:
            # A profile without a prefix fraction means no prefix constraint.
            # Falling through to another default here would silently anchor the
            # unanchored exploratory profiles.
            prefix = 0
        else:
            resolved = replace(base, prefix_fraction=profile.prefix_fraction)
            prefix = resolved.prefix_for(seed_smiles)

        return GenerationRequest(
            method=method,
            generation_number=width,
            temperature=temperature,
            seed=self.config.targets.seed_for_round(round_index),
            prefix=prefix,
            filter_invalid=base.filter_invalid,
            max_length=base.max_length,
            exploration=exploration,
            variant_number=(
                settings.variant_number
                if settings.variant_number is not None
                else profile.variant_number
            ),
            loops=loops,
            profile_name=profile.name,
        )

    def _sort_accepted(
        self, accepted: list[AcceptedRecord], sort_by: str
    ) -> list[AcceptedRecord]:
        """Order accepted molecules within each seed, preserving seed order.

        Args:
            accepted: Accepted analogues in generation order.
            sort_by: ``mpo_score``, ``annalog_score`` or
                ``closeness_distance``. Most keys rank highest-first; keys in
                ``ASCENDING_SORT_KEYS`` rank lowest-first, because for an edit
                distance a smaller value is the better molecule.

        Returns:
            list[AcceptedRecord]: Sorted records, grouped by seed.
        """
        seed_order: dict[str, int] = {}
        for record in accepted:
            seed_order.setdefault(record.seed_id, len(seed_order))

        ascending = sort_by in ASCENDING_SORT_KEYS
        missing = float("inf") if ascending else float("-inf")

        def key(record: AcceptedRecord) -> tuple[int, float, float]:
            if sort_by == "annalog_score":
                primary = record.annalog_score
            else:
                raw = record.columns.get(sort_by)
                primary = float(raw) if isinstance(raw, (int, float)) else missing
            # Unscored molecules sort last in either direction; the model score
            # breaks ties and always ranks highest-first.
            ordered = primary if ascending else -primary
            return (seed_order[record.seed_id], ordered, -record.annalog_score)

        return sorted(accepted, key=key)

    def _write_reports(
        self,
        results_dir: Path,
        accepted: list[AcceptedRecord],
        rejected: list[RejectedRecord],
        filters: ResolvedFilters,
        checker: MoleculeChecker | None,
        closeness: ClosenessScorer | None = None,
    ) -> dict[str, Path]:
        """Write every configured report file.

        Args:
            results_dir: Output directory.
            accepted: Accepted analogues in report order.
            rejected: Rejected molecules.
            filters: Resolved filter settings.
            checker: Active checker, or ``None``.
            closeness: Active closeness scorer, or ``None``.

        Returns:
            dict[str, Path]: ``Result.paths`` entries.
        """
        output = self.config.output
        columns = accepted_columns(output, self._extra_columns(checker, closeness))

        per_seed_rank: dict[str, int] = {}
        rows = []
        for record in accepted:
            rank = per_seed_rank.get(record.seed_id, 0) + 1
            per_seed_rank[record.seed_id] = rank
            rows.append(record_to_row(record, rank))

        table_path = results_dir / output.analogs_table_filename
        write_table(table_path, columns, rows, output.delimiter)

        smi_path = results_dir / output.analogs_smi_filename
        write_smi(smi_path, accepted)

        paths: dict[str, Path] = {
            "analogs_table": table_path,
            "analogs_smi": smi_path,
        }

        if output.write_sdf:
            sdf_path = results_dir / output.analogs_sdf_filename
            write_sdf(sdf_path, accepted, columns, rows)
            paths["analogs_sdf"] = sdf_path

        if output.write_rejected:
            rejected_path = results_dir / output.rejected_filename
            write_rejected(rejected_path, rejected, output.delimiter)
            paths["rejected_table"] = rejected_path

        return paths

    def _extra_columns(
        self,
        checker: MoleculeChecker | None,
        closeness: ClosenessScorer | None = None,
    ) -> list[str]:
        """Compose the feature-dependent column order.

        Args:
            checker: Active checker, or ``None``.
            closeness: Active closeness scorer, or ``None``.

        Returns:
            list[str]: Columns after the base set, in report order.
        """
        columns: list[str] = []
        if closeness is not None:
            columns.extend(closeness.column_names())
        if self.config.physchem.enabled:
            columns.extend(name for name in DESCRIPTOR_NAMES if name != "heavy_atoms")
        # Size columns are always present: the artifact gate is independent of
        # physicochemical scoring.
        columns.extend(
            ["heavy_atoms", "heavy_atoms_seed", "heavy_atom_delta", "heavy_atom_ratio"]
        )
        if checker is not None:
            columns.extend(checker.column_names())
        columns.extend(["mpo_score", "mpo_pass"])
        return columns

    def _resolve_closeness(
        self,
        run_logger: logging.Logger,
        *,
        seed_count: int = 1,
    ) -> ClosenessScorer:
        """Build the scorer for the selected mode.

        Args:
            run_logger: Per-job logger.
            seed_count: Number of independently processed seeds sharing the
                scorer and its cumulative budget.

        Returns:
            ClosenessScorer: Configured scorer and category gate.
        """
        settings = self.config.closeness
        budget = self._closeness_budget(settings, seed_count=1 if self.config.records_manifest else seed_count)
        if settings.enforce:
            run_logger.info(
                "Closeness gate active: accepting %s (per-pair MCS timeout %gs, "
                "budget %s)",
                self.config.mode,
                settings.mcs_timeout_seconds,
                f"{budget:g}s" if budget is not None else "unlimited",
            )
        else:
            run_logger.warning(
                "Closeness gate disabled for diagnostic run; all structural "
                "categories will be reported"
            )
        return ClosenessScorer(
            settings,
            self.config.mode,
            settings.enforce,
            max_total_seconds=budget,
        )

    def _closeness_budget(
        self, settings: ClosenessSettings, *, seed_count: int = 1
    ) -> float | None:
        """Derive the cumulative MCS budget for this job.

        A fixed budget is wrong at both ends: 300 s over-permits a 40-molecule
        run and silently throttles anything above roughly 8,000 molecules, where
        the measured worst case of 38 ms per molecule on eight threads exceeds
        it. The budget therefore scales with the molecules actually requested.

        Args:
            settings: Closeness settings, carrying any explicit budget.
            seed_count: Number of seeds sharing the cumulative budget.

        Returns:
            float | None: Seconds, or None for no limit.
        """
        if settings.max_total_seconds is not None:
            return settings.max_total_seconds
        factor = get_mode_spec(self.config.mode).oversample_factor
        expected = self.config.targets.target_molecules * factor * seed_count
        return max(300.0, expected * settings.seconds_per_molecule_budget)

    def _resolve_checker(
        self, filters: ResolvedFilters, run_logger: logging.Logger
    ) -> MoleculeChecker | None:
        """Build the precedent checker, or ``None`` when checking is disabled.

        Args:
            filters: Resolved filter settings carrying the check actions.
            run_logger: Per-job logger.

        Returns:
            MoleculeChecker | None: The checker to use.
        """
        if self._checker is not None:
            return self._checker
        if not self.config.checks.enabled:
            run_logger.info("Precedent checks are disabled")
            return None
        return PrecedentChecker(self.config.checks, filters.check_actions)

    def _build_metrics(
        self,
        seeds: list[Seed],
        accepted: list[AcceptedRecord],
        rejected: list[RejectedRecord],
        per_seed: dict[str, dict[str, Any]],
        closeness: ClosenessScorer | None = None,
    ) -> dict[str, Any]:
        """Aggregate run metrics.

        Args:
            seeds: All seeds processed.
            accepted: Accepted analogues.
            rejected: Rejected molecules.
            per_seed: Per-seed statistics.
            closeness: Active closeness scorer, for timing metrics.

        Returns:
            dict[str, Any]: Flat metrics mapping.
        """
        tallies = {reason: 0 for reason in ALL_REJECTION_REASONS}
        for record in rejected:
            tallies[record.reason] = tallies.get(record.reason, 0) + 1

        counts = [stats["accepted"] for stats in per_seed.values()] or [0]
        rounds = [stats["rounds_used"] for stats in per_seed.values()] or [0]

        mpo_scores = [
            float(record.columns["mpo_score"])
            for record in accepted
            if isinstance(record.columns.get("mpo_score"), (int, float))
        ]

        metrics: dict[str, Any] = {
            "seeds": len(seeds),
            "requested_per_seed": self.config.targets.target_molecules,
            "accepted": len(accepted),
            "rejected": len(rejected),
            "accepted_min_per_seed": min(counts),
            "accepted_max_per_seed": max(counts),
            "accepted_mean_per_seed": round(sum(counts) / len(counts), 3),
            "rounds_used_max": max(rounds),
            "seeds_meeting_target": sum(
                1 for stats in per_seed.values() if stats["target_met"]
            ),
            "seeds_meeting_strict_target": sum(
                1 for stats in per_seed.values() if stats["strict_target_met"]
            ),
            "strict": self.config.targets.strict,
        }
        if mpo_scores:
            metrics["mean_mpo_score"] = round(sum(mpo_scores) / len(mpo_scores), 4)
            metrics["median_mpo_score"] = round(_median(mpo_scores), 4)

        categories = [
            str(record.columns["closeness_category"])
            for record in accepted
            if record.columns.get("closeness_category")
        ]
        if categories:
            for name in ("close", "balanced", "exploratory", "unavailable"):
                metrics[f"closeness_{name}"] = sum(
                    1 for value in categories if value == name
                )
        if closeness is not None:
            metrics.update(closeness.metrics)

        for flag in self._flag_columns(accepted):
            metrics[f"flagged_{flag}"] = sum(
                1 for record in accepted if record.columns.get(flag) is True
            )

        for reason, count in tallies.items():
            metrics[f"rejected_{reason}"] = count
        return metrics

    @staticmethod
    def _flag_columns(accepted: list[AcceptedRecord]) -> list[str]:
        """Return the flag column names present on the accepted records."""
        names: list[str] = []
        for record in accepted:
            for key in record.columns:
                if key.startswith("flag_") and key not in names:
                    names.append(key)
        return names

    def _resolve_generator(self) -> AnalogGenerator:
        """Return an injected generator or one owned production backend."""
        if self._generator is not None:
            return self._generator
        if self._runtime_generator is None:
            from .annalog_backend import AnnalogBackendGenerator

            self._runtime_generator = AnnalogBackendGenerator(
                self.config, context=self._context
            )
        return self._runtime_generator

    def _close_runtime_generator(self, run_logger: logging.Logger) -> None:
        """Close only the backend this workflow owns.

        Injected generators are test/application seams owned by their caller and
        must never be closed implicitly. Cleanup warnings stay separate from the
        already-computed scientific result.
        """
        generator = self._runtime_generator
        self._runtime_generator = None
        if generator is None:
            return
        close = getattr(generator, "close", None)
        if not callable(close):
            return
        try:
            close()
        except (OSError, RuntimeError) as exc:  # pragma: no cover - cleanup path
            run_logger.warning("ANNalog backend cleanup failed: %s", exc)

    def _default_run_directory(self, job_id: str) -> Path:
        return self.config.run_directory or default_run_directory(Path("runs"), job_id)


def _median(values: list[float]) -> float:
    """Return the median of a non-empty list of floats."""
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0
