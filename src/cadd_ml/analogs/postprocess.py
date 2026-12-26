"""Seed parsing and the acceptance funnel.

Why canonicalize
----------------
ANNalog emits raw decoder output: it never canonicalizes, its beam decoders do
not deduplicate at all, its sampling decoder deduplicates only on token
sequences, and its CLI does not deduplicate across variants or recursive
rounds. Two SMILES strings for the same molecule are therefore routine. Without
canonicalization the unique-molecule target would count duplicates, exclude-list
matching would miss entries written in another form, and echoes of the seed
would slip through. Canonicalization is a correctness requirement here, not a
cosmetic step.

Canonical form is RDKit's canonical SMILES with ``isomericSmiles=True`` so that
stereochemistry is preserved -- the model's vocabulary contains ``[C@H]`` and
``[C@@H]``, so discarding stereo would merge genuinely distinct outputs.

The funnel is ordered cheap-to-expensive so that the costly scoring and
database checks only ever see molecules that already passed the trivial filters.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

from .config import AnnalogConfig
from .dedup import DedupKeyBuilder
from .filters import (
    ExcludeList,
    SizeWindow,
    build_size_window,
    detect_column,
)
from .generation import GeneratedSmiles
from .physchem import DESCRIPTOR_NAMES, MpoScorer, compute_descriptors
from .presets import ResolvedFilters

logger = logging.getLogger(__name__)

# RDKit writes parse failures straight to stderr; generation produces invalid
# SMILES routinely and we record those ourselves, so silence the global logger.
RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]


class RejectionReason:
    """Stable rejection reason strings, written to the audit trail."""

    INVALID = "invalid"
    INPUT_ECHO = "input_echo"
    DUPLICATE = "duplicate"
    EXCLUDED = "excluded"
    SIZE_WINDOW = "size_window"
    HARD_LIMIT = "hard_limit"
    CLOSENESS_CATEGORY = "closeness_category"
    CLOSENESS_EXCEEDS_CAP = "closeness_exceeds_cap"
    CLOSENESS_INSUFFICIENT_RETENTION = "closeness_insufficient_retention"
    CLOSENESS_EXCESSIVE_RING_CHANGES = "closeness_excessive_ring_changes"
    CLOSENESS_LOMAP_ZERO_SCORE = "closeness_lomap_zero_score"
    CLOSENESS_UNSUPPORTED_EDIT = "closeness_unsupported_edit"
    SEVERE_ALERTS = "severe_alerts"
    LACAN = "lacan"
    RING_SYSTEMS = "ring_systems"
    CHECK_UNAVAILABLE = "check_unavailable"
    MPO_BELOW_THRESHOLD = "mpo_below_threshold"


#: Every reason the funnel can emit, in funnel order. Used to build complete
#: rejection tallies even for reasons that did not occur.
ALL_REJECTION_REASONS: tuple[str, ...] = (
    RejectionReason.INVALID,
    RejectionReason.INPUT_ECHO,
    RejectionReason.DUPLICATE,
    RejectionReason.EXCLUDED,
    RejectionReason.SIZE_WINDOW,
    RejectionReason.HARD_LIMIT,
    RejectionReason.CLOSENESS_CATEGORY,
    RejectionReason.CLOSENESS_EXCEEDS_CAP,
    RejectionReason.CLOSENESS_INSUFFICIENT_RETENTION,
    RejectionReason.CLOSENESS_EXCESSIVE_RING_CHANGES,
    RejectionReason.CLOSENESS_UNSUPPORTED_EDIT,
    RejectionReason.CLOSENESS_LOMAP_ZERO_SCORE,
    RejectionReason.SEVERE_ALERTS,
    RejectionReason.LACAN,
    RejectionReason.RING_SYSTEMS,
    RejectionReason.CHECK_UNAVAILABLE,
    RejectionReason.MPO_BELOW_THRESHOLD,
)


@dataclass(frozen=True)
class Seed:
    """One parsed seed molecule.

    Attributes:
        seed_id: Stable identifier used in every output row.
        smiles: The seed SMILES exactly as supplied by the user.
        canonical_smiles: Canonical isomeric form.
        identity_key: Normalised identity, used for echo detection so a
            tautomer or redrawn charge state of the seed is still recognised as
            the seed rather than reported as an analogue of it.
        mol: Parsed RDKit molecule.
        heavy_atoms: Heavy-atom count, the reference for the size window.
    """

    seed_id: str
    smiles: str
    canonical_smiles: str
    identity_key: str
    mol: Any
    heavy_atoms: int


@dataclass
class AcceptedRecord:
    """One accepted analogue and its computed columns."""

    seed_id: str
    seed_smiles: str
    generated_smiles: str
    generated_smiles_raw: str
    annalog_score: float
    round_index: int
    round_seed: int | None
    source_encoding: str
    generation_profile: str | None = None
    columns: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RejectedRecord:
    """One discarded molecule and why it was discarded.

    ``annalog_score`` is carried so generation rank can be analysed after the
    run. It is ``None`` only when unavailable from the generator.
    """

    seed_id: str
    generated_smiles_raw: str
    generated_smiles: str
    reason: str
    detail: str
    round_index: int
    generation_profile: str | None = None
    annalog_score: float | None = None


@dataclass
class FunnelOutcome:
    """Result of pushing one candidate through the funnel."""

    accepted: AcceptedRecord | None = None
    rejected: RejectedRecord | None = None


@dataclass
class _PreparedCandidate:
    """Molecule data shared by the preview and ordered acceptance pass."""

    mol: Any | None
    canonical: str = ""
    identity: str = ""
    descriptors: dict[str, float] | None = None

    def get_descriptors(self) -> dict[str, float]:
        if self.descriptors is None:
            self.descriptors = compute_descriptors(self.mol)
        return self.descriptors


def canonicalize(smiles: str) -> str | None:
    """Return the canonical isomeric SMILES, or ``None`` if unparseable.

    Args:
        smiles: Any SMILES string.

    Returns:
        str | None: Canonical isomeric SMILES, or ``None`` when RDKit cannot
            parse or sanitize the input.
    """
    mol = parse_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def parse_smiles(smiles: str) -> Any | None:
    """Parse and sanitize a SMILES string.

    Args:
        smiles: Any SMILES string.

    Returns:
        Any | None: An RDKit molecule, or ``None`` when parsing fails or the
            result has no atoms.
    """
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def build_seed(
    seed_id: str,
    smiles: str,
    dedup: DedupKeyBuilder | None = None,
) -> Seed:
    """Parse one seed molecule.

    Args:
        seed_id: Stable identifier for this seed.
        smiles: Seed SMILES.
        dedup: Key builder used for the seed's identity key. The funnel must be
            given a seed whose key was built the same way as the candidates',
            otherwise echo detection silently stops matching.

    Returns:
        Seed: The parsed seed.

    Raises:
        ValueError: If the seed SMILES cannot be parsed.
    """
    mol = parse_smiles(smiles)
    if mol is None:
        raise ValueError(f"Seed {seed_id!r} is not a valid SMILES: {smiles!r}")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    builder = dedup or DedupKeyBuilder("canonical")
    return Seed(
        seed_id=seed_id,
        smiles=smiles.strip(),
        canonical_smiles=canonical,
        identity_key=builder.key(mol, canonical),
        mol=mol,
        heavy_atoms=mol.GetNumHeavyAtoms(),
    )


class AcceptanceFunnel:
    """Decides whether a raw generation becomes a reported analogue.

    Stages run cheap-to-expensive and short-circuit on the first rejection, so
    an invalid or duplicate molecule never reaches descriptor calculation, structural
    classification, or the precedent database:

    1. parse and sanitize
    2. canonicalize
    3. drop echoes of the seed
    4. deduplicate
    5. exclude list
    6. seed-relative heavy-atom window
    7. descriptors and their hard limits
    8. structural closeness category
    9. precedent checks and the severe-alert gate
    10. MPO aggregate against the pass threshold
    """

    def __init__(
        self,
        config: AnnalogConfig,
        *,
        filters: ResolvedFilters,
        exclude: ExcludeList | None = None,
        closeness: Any | None = None,
        scorer: MpoScorer | None = None,
        checker: Any | None = None,
        compute_physchem: bool = True,
        dedup: DedupKeyBuilder | None = None,
    ) -> None:
        """Initialize the funnel.

        Args:
            config: Resolved tool configuration.
            filters: Mode-resolved filter settings.
            exclude: Loaded exclude list, or ``None`` to skip the stage.
            closeness: Structural closeness scorer, or ``None`` to skip the
                stage. Runs after cheap parsing/identity checks and before the
                precedent checks: its maximum common substructure search is
                the most expensive stage, but it also rejects the most when
                enforcing, so running it before the database lookups avoids
                paying for checks on molecules of the wrong class.
            scorer: MPO scorer, or ``None`` to skip the scoring stages.
            checker: Precedent checker, or ``None`` to skip the check stage.
            dedup: Shared identity-key builder. Pass the same instance used to
                build the seeds so echo detection compares like with like.
            compute_physchem: Whether to calculate physicochemical descriptors.
                When false no descriptor is computed or reported, and no physchem
                hard limit applies; the size window is unaffected.
        """
        self.config = config
        self.filters = filters
        self.exclude = exclude
        self.closeness = closeness
        self.scorer = scorer
        self.checker = checker
        self.compute_physchem = compute_physchem
        # Every candidate processed for the current seed, accepted or not.
        # Rejected candidates are seed-relative (category, size window, etc.) and
        # must never leak into another seed's duplicate state.
        self._seen_current_seed: set[str] = set()
        # Only successful outputs participate in global deduplication. A molecule
        # rejected relative to seed A may be valid relative to seed B.
        self._accepted_global: set[str] = set()
        self._dedup = dedup or DedupKeyBuilder(config.dedup_normalization)
        self._windows: dict[str, SizeWindow] = {}
        self._prepared_batch: dict[str, _PreparedCandidate] = {}

    @property
    def dedup(self) -> DedupKeyBuilder:
        """Key builder, so callers can build seeds with the same normalisation."""
        return self._dedup

    def begin_seed(self) -> None:
        """Reset processing state for a new seed.

        The current-seed set is always reset. Under global scope only accepted
        outputs survive across seeds; retaining rejected identities would make
        acceptance depend on seed order because every scientific gate is
        evaluated relative to the current seed.
        """
        self._seen_current_seed = set()
        self._prepared_batch.clear()

    def _is_duplicate(self, identity: str) -> bool:
        """Whether an identity was processed here or accepted by an earlier seed."""
        return identity in self._seen_current_seed or (
            self.config.dedup_scope == "global" and identity in self._accepted_global
        )

    def _mark_processed(self, identity: str, *, accepted: bool = False) -> None:
        """Record a processed identity, promoting successful global outputs."""
        self._seen_current_seed.add(identity)
        if accepted and self.config.dedup_scope == "global":
            self._accepted_global.add(identity)

    def size_window(self, seed: Seed) -> SizeWindow:
        """Return (and cache) the heavy-atom window for a seed."""
        if seed.seed_id not in self._windows:
            self._windows[seed.seed_id] = build_size_window(
                seed.heavy_atoms, self.config.size, self.filters.size_relative_tolerance
            )
        return self._windows[seed.seed_id]

    def _prepare_candidate(self, smiles: str) -> _PreparedCandidate:
        mol = parse_smiles(smiles)
        if mol is None:
            return _PreparedCandidate(None)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        return _PreparedCandidate(mol, canonical, self._dedup.key(mol, canonical))

    def prefetch_closeness(
        self,
        seed: Seed,
        candidates: list[GeneratedSmiles],
        *,
        max_workers: int,
    ) -> int:
        """Pre-score only candidates eligible to reach the closeness stage.

        The preview retains prepared molecules for the current batch and leaves
        acceptance state to :meth:`process`, preserving rejection counts and order.

        Args:
            seed: Seed against which candidates will be classified.
            candidates: Raw output for one generation round.
            max_workers: Thread budget forwarded to the closeness scorer.

        Returns:
            int: Number of unique eligible molecules prefetched.
        """
        self._prepared_batch.clear()
        if self.closeness is None:
            return 0

        eligible: list[Any] = []
        pending_identities: set[str] = set()
        window = self.size_window(seed)
        for candidate in candidates:
            prepared = self._prepared_batch.get(candidate.smiles)
            if prepared is None:
                prepared = self._prepare_candidate(candidate.smiles)
                self._prepared_batch[candidate.smiles] = prepared
            mol = prepared.mol
            if mol is None:
                continue
            identity = prepared.identity
            if not self.config.output.keep_input_echo and identity == seed.identity_key:
                continue
            if self._is_duplicate(identity) or identity in pending_identities:
                continue
            if self.exclude is not None and self.exclude.contains(mol):
                continue
            if self.filters.size_enforce and not window.contains(
                mol.GetNumHeavyAtoms()
            ):
                continue
            if self.compute_physchem and self.scorer is not None:
                descriptors = prepared.get_descriptors()
                if (
                    self.scorer.check_hard_limits(
                        descriptors, names=DESCRIPTOR_NAMES
                    )
                    is not None
                ):
                    continue
            pending_identities.add(identity)
            eligible.append(mol)

        return self.closeness.prefetch(
            seed.seed_id, seed.mol, eligible, max_workers=max_workers
        )

    def process(
        self,
        seed: Seed,
        candidate: GeneratedSmiles,
        round_index: int,
        round_seed: int | None,
        generation_profile: str | None = None,
    ) -> FunnelOutcome:
        """Push one raw generation through every funnel stage.

        Args:
            seed: The seed this candidate was generated from.
            candidate: The raw generation.
            round_index: Zero-based generation round.
            round_seed: RNG seed used for the round, if any.
        generation_profile: Mode-portfolio profile used for this round.

        Returns:
            FunnelOutcome: Either an accepted record or a rejection.
        """
        raw = candidate.smiles
        canonical = ""
        columns: dict[str, Any] = {}
        properties: dict[str, float] = {}

        def reject(reason: str, detail: str) -> FunnelOutcome:
            return FunnelOutcome(
                rejected=RejectedRecord(
                    seed_id=seed.seed_id,
                    generated_smiles_raw=raw,
                    generated_smiles=canonical,
                    reason=reason,
                    detail=detail,
                    round_index=round_index,
                    generation_profile=generation_profile,
                    annalog_score=float(candidate.score),
                )
            )

        prepared = self._prepared_batch.get(raw)
        if prepared is None:
            prepared = self._prepare_candidate(raw)
        mol = prepared.mol
        if mol is None:
            return reject(
                RejectionReason.INVALID, "RDKit could not parse the generated SMILES"
            )

        canonical = prepared.canonical
        # Report the generated structure even if normalization merges identities.
        identity = prepared.identity

        if not self.config.output.keep_input_echo and identity == seed.identity_key:
            return reject(
                RejectionReason.INPUT_ECHO,
                "generated molecule is identical to its seed",
            )

        if self._is_duplicate(identity):
            return reject(
                RejectionReason.DUPLICATE,
                f"already seen in this run ({self.config.dedup_scope} scope)",
            )

        if self.exclude is not None and self.exclude.contains(mol):
            # Mark as seen so a later round does not re-run the whole funnel for it.
            self._mark_processed(identity)
            return reject(
                RejectionReason.EXCLUDED,
                f"present in the exclude list ({self.config.exclude.match} match)",
            )

        heavy_atoms = mol.GetNumHeavyAtoms()
        window = self.size_window(seed)
        columns["heavy_atoms"] = heavy_atoms
        columns["heavy_atoms_seed"] = seed.heavy_atoms
        columns["heavy_atom_delta"] = heavy_atoms - seed.heavy_atoms
        columns["heavy_atom_ratio"] = (
            round(heavy_atoms / seed.heavy_atoms, 4) if seed.heavy_atoms else ""
        )
        # Always enforced when size filtering is on, independently of whether
        # physicochemical scoring is enabled: this is artifact removal.
        if self.filters.size_enforce and not window.contains(heavy_atoms):
            self._mark_processed(identity)
            return reject(RejectionReason.SIZE_WINDOW, window.describe(heavy_atoms))

        if self.compute_physchem:
            descriptors = prepared.get_descriptors()
            properties.update(descriptors)
            for name in DESCRIPTOR_NAMES:
                if name == "heavy_atoms":
                    continue  # already written as an int by the size stage
                value = descriptors[name]
                columns[name] = round(value, 4) if isinstance(value, float) else value
            if self.scorer is not None:
                veto = self.scorer.check_hard_limits(properties, names=DESCRIPTOR_NAMES)
                if veto is not None:
                    self._mark_processed(identity)
                    return reject(RejectionReason.HARD_LIMIT, veto.detail)

        if self.closeness is not None:
            closeness_outcome = self.closeness.evaluate(seed.seed_id, seed.mol, mol)
            columns.update(closeness_outcome.columns)
            properties.update(closeness_outcome.properties)
            if closeness_outcome.veto_reason is not None:
                self._mark_processed(identity)
                return reject(
                    closeness_outcome.veto_reason, closeness_outcome.veto_detail
                )

        if self.checker is not None:
            check_outcome = self.checker.evaluate(mol, canonical, seed)
            columns.update(check_outcome.columns)
            properties.update(check_outcome.properties)
            if check_outcome.veto_reason is not None:
                self._mark_processed(identity)
                return reject(check_outcome.veto_reason, check_outcome.veto_detail)

        if self.scorer is not None:
            score = self.scorer.evaluate(properties)
            if score.scored:
                columns["mpo_score"] = round(score.score, 4)
                columns["mpo_pass"] = score.passed
            if not score.passed:
                self._mark_processed(identity)
                reason = (
                    RejectionReason.HARD_LIMIT
                    if score.veto == "hard_limit"
                    else RejectionReason.MPO_BELOW_THRESHOLD
                )
                return reject(reason, score.detail)

        self._mark_processed(identity, accepted=True)

        record = AcceptedRecord(
            seed_id=seed.seed_id,
            seed_smiles=seed.smiles,
            generated_smiles=canonical,
            generated_smiles_raw=raw,
            annalog_score=float(candidate.score),
            round_index=round_index,
            round_seed=round_seed,
            source_encoding=candidate.source_encoding,
            generation_profile=generation_profile,
            columns=columns,
        )
        return FunnelOutcome(accepted=record)


def load_seeds(
    config: AnnalogConfig, dedup: DedupKeyBuilder | None = None
) -> list[Seed]:
    """Load every seed molecule described by the configuration.

    Args:
        config: Tool configuration with exactly one seed source set.

    Returns:
        list[Seed]: Parsed seeds in input order.

    Raises:
        ValueError: If no usable seed could be read.
    """
    if config.records_manifest:
        import json

        with config.records_manifest.open(encoding="utf-8") as stream:
            return [build_seed(row["id"], row["smiles"], dedup)
                    for row in map(json.loads, stream)]
    if config.input_smiles:
        return [build_seed("seed-1", config.input_smiles, dedup)]

    path = Path(config.input_path)  # type: ignore[arg-type]
    if not path.exists():
        raise ValueError(f"Seed file does not exist: {path}")

    rows = _read_seed_file(path, config)
    seeds: list[Seed] = []
    first_row_by_id: dict[str, int] = {}
    for index, identifier, smiles in rows:
        seed_id = str(identifier or f"seed-{index}")
        if seed_id in first_row_by_id:
            raise ValueError(
                f"Duplicate seed identifier {seed_id!r} at input rows "
                f"{first_row_by_id[seed_id]} and {index}. Seed identifiers must "
                "be unique because they key per-seed caches, metrics and output "
                "provenance."
            )
        first_row_by_id[seed_id] = index
        seeds.append(build_seed(seed_id, smiles, dedup))
    if not seeds:
        raise ValueError(f"No seed molecules found in {path}")
    return seeds


def _read_seed_file(path: Path, config: AnnalogConfig) -> Iterator[tuple[int, str | None, str]]:
    """Read ``(index, identifier, smiles)`` records from a seed file.

    Supports ``.smi``/``.smiles``/``.txt`` (whitespace-separated SMILES then an
    optional name) and ``.csv``/``.tsv`` with optional gzip compression.

    Args:
        path: Seed file path.
        config: Tool configuration supplying column overrides.

    Returns:
        Iterator[tuple[int, str | None, str]]: Original indices, identifiers and SMILES.

    Raises:
        ValueError: If a delimited file has no resolvable SMILES column.
    """
    from caddforge.core.compression import logical_suffix, smart_open

    suffix = logical_suffix(path).lower()

    if suffix in {".csv", ".tsv"}:
        import csv

        delimiter = "\t" if suffix == ".tsv" else ","
        with smart_open(path, "rt") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            fieldnames = reader.fieldnames or []
            smiles_col = config.smiles_column or detect_column(
                fieldnames, ("smiles", "canonical_smiles", "structure")
            )
            if smiles_col not in fieldnames:
                raise ValueError(
                    f"Could not find a SMILES column in {path}; set smiles_column explicitly. "
                    f"Columns present: {fieldnames}"
                )
            id_col = config.id_column or detect_column(
                fieldnames, ("id", "name", "seed_id", "compound_id", "molecule_id")
            )
            if id_col and id_col not in fieldnames:
                raise ValueError(f"Missing seed ID column {id_col}")
            if len(set(fieldnames)) != len(fieldnames):
                raise ValueError("Expected unique seed column names")
            for index, row in enumerate(reader, start=1):
                smiles = (row.get(smiles_col) or "").strip()
                if not smiles:
                    continue
                identifier = (row.get(id_col) or "").strip() if id_col else None
                yield index, identifier or None, smiles
        return

    with smart_open(path, "rt") as handle:
        for index, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            smiles = parts[0]
            identifier = parts[1] if len(parts) > 1 else None
            yield index, identifier, smiles
