"""Configuration models for the ANNalog analogue-generation tool.

The configuration is deliberately split into nested blocks so that each concern
(generation parameters, convergence targets, filtering, scoring, output) can be
documented, validated and overridden independently.

All user-facing defaults live here as pydantic field defaults rather than in the
workflow code, so ``caddforge show-config ml annalog`` is the single source of
truth for what a run will do.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Delimiters for the supported tabular output formats.
_TABLE_DELIMITERS: dict[str, str] = {"tsv": "\t", "csv": ","}

#: Supported keys in ``checks.actions``. Kept in configuration rather than
#: presets so validation does not create a config <-> resolver import cycle.
CHECK_ACTION_NAMES: frozenset[str] = frozenset(
    {
        "scaffold",
        "skeleton",
        "ring_systems",
        "severe_alerts",
        "structural_alerts",
        "lacan",
    }
)


class TargetSettings(BaseModel):
    """How many unique molecules to produce and how hard to try.

    ``strict`` controls whether the run must reach ``target_molecules`` exactly.
    With ``strict`` disabled the run may stop early once
    ``ceil(target_molecules * min_fraction)`` molecules have been accepted, and
    may also report more than the target if a round overshoots.
    """

    model_config = ConfigDict(extra="forbid")

    target_molecules: int = Field(
        default=100,
        ge=1,
        description="Number of unique, post-filtered molecules requested per seed.",
    )
    strict: bool = Field(
        default=False,
        description=(
            "When true, keep generating rounds until exactly target_molecules unique "
            "molecules are accepted, and fail the seed if that cannot be reached."
        ),
    )
    min_fraction: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description=(
            "Non-strict stopping threshold as a fraction of target_molecules. "
            "0.8 with a target of 100 lets the run stop once 80 molecules are accepted."
        ),
    )
    max_rounds: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum generation rounds per seed. Null derives the budget from "
            "the selected mode so every core and reserve profile is reachable; "
            "a number pins an explicit cap."
        ),
    )
    escalation_growth: float = Field(
        default=2.0,
        ge=1.0,
        description=(
            "Factor applied to generation_number after each unsuccessful round. "
            "The beam methods are deterministic, so a repeated round with identical "
            "parameters reproduces identical output; escalation is what makes "
            "additional rounds useful at all."
        ),
    )
    max_generation_number: int = Field(
        default=10000,
        ge=1,
        description="Upper bound on the escalated generation_number.",
    )
    max_stalled_rounds: int = Field(
        default=2,
        ge=1,
        description=(
            "Give up on a seed after this many consecutive rounds that contribute no "
            "new accepted molecule, rather than burning the remaining round budget."
        ),
    )
    seeds: list[int] = Field(
        default_factory=lambda: [42],
        min_length=1,
        description=(
            "RNG seeds consumed one per round. Once exhausted, subsequent rounds "
            "continue deterministically from the last seed plus an offset. Only the "
            "sampling method consumes randomness during decoding; the variants "
            "exploration mode uses the seed for its randomized SMILES encodings."
        ),
    )

    def minimum_accepted(self) -> int:
        """Return the smallest acceptable count under the current settings.

        Returns:
            int: ``target_molecules`` when strict, otherwise
                ``ceil(target_molecules * min_fraction)``.
        """
        if self.strict:
            return self.target_molecules
        return max(1, math.ceil(self.target_molecules * self.min_fraction))

    def seed_for_round(self, round_index: int) -> int:
        """Return the RNG seed for a zero-based round index.

        Seeds are consumed in order; once the configured list runs out the
        sequence continues deterministically from the final seed so that reruns
        reproduce the same escalation path.

        Args:
            round_index: Zero-based round number.

        Returns:
            int: The seed for that round.
        """
        if round_index < len(self.seeds):
            return self.seeds[round_index]
        return self.seeds[-1] + (round_index - len(self.seeds) + 1)


class GenerationSettings(BaseModel):
    """ANNalog generation parameters.

    Fields left as ``None`` are filled from the selected mode's current
    generation profile; anything set explicitly wins. ``caddforge show-config``
    renders the resolved values, and each run writes the fully resolved set to
    ``results/resolved_config.json``.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["beam", "BF-beam", "sampling"] | None = Field(
        default=None,
        description=(
            "Decoding strategy. beam and BF-beam are deterministic and ignore the "
            "seed; sampling is stochastic and uses temperature."
        ),
    )
    generation_number: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Beam width or sample count. ANNalog also truncates its output to this "
            "many molecules. Defaults to oversample_factor x target_molecules."
        ),
    )
    oversample_factor: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Multiplier used to derive generation_number from target_molecules when "
            "generation_number is not set explicitly."
        ),
    )
    temperature: float | None = Field(
        default=None,
        gt=0.0,
        description="Sampling temperature. Ignored by the beam methods.",
    )
    prefix: int | str | None = Field(
        default=None,
        description=(
            "Override the mode profile's prefix. Null uses the current profile; "
            "0 or an empty string disables the profile's prefix (a user-set "
            "prefix_fraction still applies); a positive integer keeps that many "
            "leading characters; a string is a literal prefix that must match "
            "the seed's start. When active, the seed is used verbatim because "
            "normalizing would invalidate the match."
        ),
    )
    prefix_fraction: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Fix this fraction of each seed's SMILES, resolved per seed so it "
            "scales with molecule size. This is the only native lever that forces "
            "ANNalog to make local edits: the decoder can only vary the unfrozen "
            "tail. Combine with exploration: variants so each randomized encoding "
            "freezes a different region and the edits spread across the whole "
            "structure. Mutually exclusive with prefix."
        ),
    )
    prefix_min_free: int = Field(
        default=10,
        ge=1,
        description=(
            "Minimum number of SMILES characters a fractional prefix must leave "
            "free. Without this floor a high fraction suffocates small molecules: "
            "90% of a 27-character seed freezes all but three characters, leaving "
            "the decoder no room and the run no output. Caps the resolved prefix; "
            "has no effect on large seeds where the fraction already leaves room."
        ),
    )
    filter_invalid: bool = Field(
        default=True,
        description="Discard partially invalid sequences inside the decoder.",
    )
    max_length: int = Field(
        default=102,
        ge=4,
        description=(
            "Decoder length cap in tokens. This also sizes the model's positional "
            "embeddings, so it must match the trained checkpoint."
        ),
    )
    exploration: Literal["normal", "variants", "recursive"] | None = Field(
        default=None,
        description=(
            "normal generates from the seed; variants first builds randomized SMILES "
            "encodings of the seed; recursive feeds each round's output back in."
        ),
    )
    variant_number: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of randomized SMILES encodings for the variants mode. Collisions "
            "mean the realized count can be lower."
        ),
    )
    loops: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Recursive exploration depth. Null uses the current profile; a "
            "number overrides every profile. The adapter distributes one global "
            "generation_number cap across all depths."
        ),
    )
    device: Literal["cpu", "cuda"] | None = Field(
        default=None,
        description="Torch device. Defaults to cuda when available, else cpu.",
    )
    num_workers: int = Field(
        default=0,
        ge=0,
        description=(
            "CPU cores this job may use for generation. 0 means auto-detect "
            "(allocated runtime CPU count or one local CPU). The limit is "
            "enforced on torch and the BLAS backends, which otherwise default to "
            "every core on the machine. Beam search benefits from several cores; "
            "sampling is a sequential decode loop and gains little beyond one."
        ),
    )
    resources_dir: Path | None = Field(
        json_schema_extra={"x-caddforge-resource": {"role":"model resource directory", "host_source":"installed annalog==1.0.6"}},
        default=None,
        description=(
            "Directory containing Lev_extended.pt and stereo_experiment_vocab_ttf.pkl. "
            "Defaults to the files bundled with the installed annalog package."
        ),
    )
    checkpoint_path: Path | None = Field(
        json_schema_extra={"x-caddforge-resource": {"role":"model checkpoint", "host_source":"installed annalog==1.0.6"}},
        default=None,
        description="Explicit model checkpoint path, overriding resources_dir.",
    )
    vocab_path: Path | None = Field(
        json_schema_extra={"x-caddforge-resource": {"role":"vocabulary", "host_source":"installed annalog==1.0.6"}},
        default=None,
        description="Explicit vocabulary pickle path, overriding resources_dir.",
    )

    @field_validator("prefix", mode="before")
    @classmethod
    def _validate_prefix_value(cls, value: Any) -> int | str | None:
        """Reject numeric prefixes that upstream ANNalog would misinterpret."""
        if isinstance(value, bool) or (isinstance(value, int) and value < 0):
            raise ValueError(
                "generation.prefix must be a non-negative integer, string, or null"
            )
        return value

    @model_validator(mode="after")
    def _validate_prefix(self) -> GenerationSettings:
        """Reject contradictory prefix settings."""
        explicit = self.prefix not in (None, 0, "")
        if explicit and self.prefix_fraction is not None:
            raise ValueError(
                "generation.prefix and generation.prefix_fraction are mutually "
                "exclusive; prefix fixes an absolute character count, "
                "prefix_fraction scales with each seed."
            )
        return self


class OutputSettings(BaseModel):
    """Which report files to write and how to shape their columns."""

    model_config = ConfigDict(extra="forbid")

    table_format: Literal["tsv", "csv"] = Field(
        default="tsv",
        description="Delimiter format for the analogue and rejection tables.",
    )
    include_seed_column: bool = Field(
        default=False,
        description=(
            "Include the literal seed SMILES as a column. The stable seed_id column is "
            "always written, so seed-to-analogue provenance is preserved either way."
        ),
    )
    keep_input_echo: bool = Field(
        default=False,
        description=(
            "Keep generated molecules that are identical to their own seed. "
            "ANNalog frequently reproduces its input; these are dropped by default."
        ),
    )
    write_sdf: bool = Field(
        default=False,
        description=(
            "Also write accepted molecules as an SDF with 2D coordinates and all "
            "report columns as SD tags, for downstream tools that consume molecules."
        ),
    )
    write_rejected: bool = Field(
        default=True,
        description="Write the rejection audit trail listing why each molecule was discarded.",
    )
    sort_by: Literal["mpo_score", "annalog_score", "closeness_distance"] | None = Field(
        default=None,
        description=(
            "Report ordering within each seed. Null uses the mode policy: close "
            "orders by edit distance; balanced/exploratory by MPO score."
        ),
    )
    analogs_table_filename: str = Field(
        default="analogs.tsv",
        description="Filename (under results/) for the accepted-molecule table.",
    )
    analogs_smi_filename: str = Field(
        default="analogs.smi",
        description="Filename (under results/) for the plain SMILES list.",
    )
    analogs_sdf_filename: str = Field(
        default="analogs.sdf",
        description="Filename (under results/) for the optional SDF output.",
    )
    rejected_filename: str = Field(
        default="rejected.tsv",
        description="Filename (under results/) for the rejection audit trail.",
    )
    results_filename: str = Field(
        default="annalog_summary.json",
        description="Filename (under results/) for the run summary.",
    )
    resolved_config_filename: str = Field(
        default="resolved_config.json",
        description="Filename (under results/) for the mode-resolved configuration.",
    )

    @model_validator(mode="after")
    def _align_table_extensions(self) -> OutputSettings:
        """Match table filename extensions to ``table_format`` unless set explicitly."""
        suffix = f".{self.table_format}"
        for field_name, stem in (
            ("analogs_table_filename", "analogs"),
            ("rejected_filename", "rejected"),
        ):
            if field_name in self.model_fields_set:
                continue
            object.__setattr__(self, field_name, f"{stem}{suffix}")
        names = (self.analogs_table_filename, self.analogs_smi_filename,
                 self.analogs_sdf_filename, self.rejected_filename,
                 self.results_filename, self.resolved_config_filename)
        if len(set(names)) != len(names) or any(
            not name or Path(name).name != name or name in {
                "..", "results.json", "result_record.json", "progress.json",
            } for name in names
        ):
            raise ValueError("ANNalog outputs require distinct filenames inside results/")
        return self

    @property
    def delimiter(self) -> str:
        """Return the column delimiter implied by ``table_format``."""
        return _TABLE_DELIMITERS[self.table_format]


class ExcludeSettings(BaseModel):
    """Optional list of structures that must never be reported.

    Typical uses are suppressing molecules that already exist in-house and
    avoiding structures covered by a patent. Matching is done on a canonical
    form, so an entry written in any valid SMILES spelling still matches.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path | None = Field(
        default=None,
        description="Exclude list file (.smi, .csv or .tsv). Disabled when unset.",
    )
    format: Literal["auto", "smi", "csv", "tsv"] = Field(
        default="auto",
        description="File format. auto resolves from the filename extension.",
    )
    smiles_column: str | None = Field(
        default=None,
        description="SMILES column for delimited exclude files. Auto-detected when omitted.",
    )
    match: Literal["canonical_smiles", "inchikey"] = Field(
        default="canonical_smiles",
        description=(
            "Identity used for matching. canonical_smiles is exact including "
            "stereochemistry; inchikey additionally matches across tautomer-"
            "insensitive representations of the same connectivity."
        ),
    )


class MappedEditLimits(BaseModel):
    """Directional structural bounds for one category."""

    model_config = ConfigDict(extra="forbid")

    min_parent_retained: float = Field(ge=0, le=1)
    min_child_retained: float = Field(ge=0, le=1)
    max_regions: int = Field(ge=0)
    max_acyclic_growth: int = Field(ge=0)
    max_ring_replacements: int = Field(ge=0)


class ClosenessSettings(BaseModel):
    """Structural closeness classification and gating.

    The mapped strategy uses structural edit regions and directional
    eligibility limits.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["mapped", "lomap", "lomap_hybrid"] = Field(
        default="mapped",
        description=(
            "Mapped structural gating is the default. Select lomap for FEP-focused "
            "selection using standard LOMAP score bands and a zero-score veto. "
            "Lomap_hybrid combines scoring with structural rules."
        ),
    )
    lomap_close_min: float = Field(default=0.72, ge=0, le=1)
    lomap_balanced_min: float = Field(default=0.40, ge=0, le=1)
    max_parent_deleted_fraction: float = Field(default=0.40, ge=0, le=1)
    max_added_atoms: int = Field(default=12, ge=0)
    close_limits: MappedEditLimits = Field(default_factory=lambda: MappedEditLimits(
        min_parent_retained=0.75, min_child_retained=0.75,
        max_regions=2, max_acyclic_growth=3, max_ring_replacements=0,
    ))
    balanced_limits: MappedEditLimits = Field(default_factory=lambda: MappedEditLimits(
        min_parent_retained=0.65, min_child_retained=0.65,
        max_regions=2, max_acyclic_growth=5, max_ring_replacements=1,
    ))
    exploratory_limits: MappedEditLimits = Field(default_factory=lambda: MappedEditLimits(
        min_parent_retained=0.50, min_child_retained=0.50,
        max_regions=3, max_acyclic_growth=8, max_ring_replacements=2,
    ))

    @model_validator(mode="after")
    def _validate_mapped_limits(self) -> ClosenessSettings:
        if self.lomap_close_min <= self.lomap_balanced_min:
            raise ValueError("lomap_close_min must exceed lomap_balanced_min")
        for tight, loose in (
            (self.close_limits, self.balanced_limits),
            (self.balanced_limits, self.exploratory_limits),
        ):
            if (
                tight.min_parent_retained < loose.min_parent_retained
                or tight.min_child_retained < loose.min_child_retained
                or tight.max_regions > loose.max_regions
                or tight.max_acyclic_growth > loose.max_acyclic_growth
                or tight.max_ring_replacements > loose.max_ring_replacements
            ):
                raise ValueError("Mapped limits must loosen from close to exploratory")
        if self.strategy in ("lomap", "lomap_hybrid"):
            from .mapped_closeness import lomap_bindings

            try:
                lomap_bindings()
            except (ImportError, OSError) as exc:
                raise ValueError("LOMAP scoring requires importable LOMAP and GUFE") from exc
        return self

    enforce: bool = Field(
        default=True,
        description=(
            "Gate output to the selected mode's structural category. This is "
            "true by default and is what guarantees mode='balanced' returns "
            "balanced molecules only. Set false only for diagnostic sweeps that "
            "need to observe all category yields."
        ),
    )
    mcs_timeout_seconds: int = Field(
        default=20,
        ge=1,
        description=(
            "Whole-second maximum per-pair maximum-common-substructure timeout. "
            "RDKit accepts only integer seconds, so fractional values are "
            "rejected rather than rounded upward beyond the requested cap."
        ),
    )
    max_total_seconds: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Cumulative closeness-scoring wall-time budget per job in seconds. "
            "A number pins the cap. Null means derive it from the requested "
            "molecule and seed counts at a measured worst case of about 40 ms "
            "per molecule on eight threads, with a 300 s floor. Null therefore "
            "round-trips as adaptive behavior; it never means unlimited. Once "
            "spent, remaining molecules are reported as unavailable rather than "
            "left to run."
        ),
    )
    seconds_per_molecule_budget: float = Field(
        default=0.08,
        gt=0.0,
        description=(
            "Per-molecule allowance used to derive max_total_seconds when it is "
            "unset. The measured worst case on a 30-heavy-atom seed with eight "
            "threads is 38 ms per molecule; the default carries roughly a two "
            "times safety factor."
        ),
    )


class SizeSettings(BaseModel):
    """Seed-relative heavy-atom window used to discard generation artifacts.

    The window is ``max(relative_tolerance * seed_heavy_atoms,
    min_absolute_delta)`` either side of the seed's heavy-atom count. The
    absolute floor matters for small seeds: at 9 heavy atoms a 15% relative
    window is +/-1.35 atoms, which would reject almost everything.

    It is **enforced** by default because its purpose is removing truncated or
    run-away decoder output rather than shaping the target category.
    """

    model_config = ConfigDict(extra="forbid")

    enforce: bool = Field(
        default=True,
        description="Reject molecules outside the size window instead of only reporting them.",
    )
    relative_tolerance: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Fractional heavy-atom artifact tolerance relative to the seed. Null "
            "uses the selected mode's value."
        ),
    )
    min_absolute_delta: int = Field(
        default=3,
        ge=0,
        description="Minimum heavy-atom tolerance, so small seeds keep a usable window.",
    )
    min_heavy_atoms: int = Field(
        default=6,
        ge=1,
        description=(
            "Absolute lower heavy-atom bound, independent of the seed. Catches "
            "degenerate fragments. Applies even when physchem scoring is disabled."
        ),
    )
    max_heavy_atoms: int = Field(
        default=70,
        ge=1,
        description=(
            "Absolute upper heavy-atom bound, independent of the seed. Catches "
            "run-away decoder output. Applies even when physchem scoring is disabled."
        ),
    )

    @model_validator(mode="after")
    def _check_absolute_bounds(self) -> SizeSettings:
        """Reject an inverted absolute heavy-atom range."""
        if self.min_heavy_atoms > self.max_heavy_atoms:
            raise ValueError(
                f"size.min_heavy_atoms ({self.min_heavy_atoms}) must not exceed "
                f"size.max_heavy_atoms ({self.max_heavy_atoms})."
            )
        return self


class HardLimit(BaseModel):
    """Inclusive bounds on a property. Violating either forces an MPO score of 0."""

    model_config = ConfigDict(extra="forbid")

    min: float | None = Field(default=None, description="Inclusive lower bound.")
    max: float | None = Field(default=None, description="Inclusive upper bound.")


class DesirabilitySpec(BaseModel):
    """Desirability function mapping one property value onto [0, 1].

    ``params`` are always written in ascending order along the property axis so a
    spec reads left to right:

    * ``linear`` -- two params. The direction of benefit is **not** inferable
      from the ordering and must be stated: ``lower_better`` scores 1 at
      ``params[0]`` falling to 0 at ``params[1]``; ``higher_better`` is the
      reverse.
    * ``hump`` -- four ascending params ``[a, b, c, d]``: 0 up to ``a``, rising
      to 1 across ``[a, b]``, flat at 1 across ``[b, c]``, falling to 0 across
      ``[c, d]``, 0 beyond ``d``.
    * ``step`` -- ``[threshold, direction]`` where a non-negative direction means
      values at or above the threshold score 1.
    """

    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=1.0, ge=0.0, description="Weight in the aggregate.")
    type: Literal["linear", "hump", "step"] = Field(description="Function shape.")
    params: list[float] = Field(description="Shape parameters in ascending order.")
    direction: Literal["lower_better", "higher_better"] | None = Field(
        default=None,
        description="Direction of benefit; required for linear, invalid otherwise.",
    )

    @model_validator(mode="after")
    def _check_shape(self) -> DesirabilitySpec:
        """Enforce arity, ascending params and the direction contract."""
        if not self.params:
            raise ValueError("desirability 'params' must be non-empty")
        if self.type == "linear":
            if len(self.params) != 2:
                raise ValueError(
                    f"'linear' desirability needs exactly 2 params, got {len(self.params)}"
                )
            if self.params[0] > self.params[1]:
                raise ValueError(
                    f"'linear' params must be ascending, got {self.params}; write them "
                    "low-to-high and use 'direction' to say which end is good"
                )
            if self.direction is None:
                raise ValueError(
                    "'linear' desirability requires an explicit 'direction' of "
                    "'lower_better' or 'higher_better'"
                )
        elif self.type == "hump":
            if len(self.params) != 4:
                raise ValueError(
                    f"'hump' desirability needs exactly 4 params, got {len(self.params)}"
                )
            if any(a > b for a, b in zip(self.params, self.params[1:])):
                raise ValueError(f"'hump' params must be ascending, got {self.params}")
            if self.direction is not None:
                raise ValueError("'direction' is only valid for 'linear' desirability")
        else:  # step
            if len(self.params) not in (1, 2):
                raise ValueError(
                    f"'step' desirability needs 1 or 2 params, got {len(self.params)}"
                )
            if self.direction is not None:
                raise ValueError("'direction' is only valid for 'linear' desirability")
        return self


def _default_hard_limits() -> dict[str, HardLimit]:
    """Return the default hard limits (rule of five plus Veber, loosened).

    Absolute heavy-atom bounds deliberately live in :class:`SizeSettings`
    instead: they are artifact protection rather than drug-likeness, and must
    survive ``physchem.enabled: false``.
    """
    return {
        "mw": HardLimit(max=600.0),
        "clogp": HardLimit(min=-3.0, max=7.0),
        "hbd": HardLimit(max=10),
        "hba": HardLimit(max=15),
        "tpsa": HardLimit(max=180.0),
        "rot_bonds": HardLimit(max=15),
    }


def _default_properties() -> dict[str, DesirabilitySpec]:
    """Return the default desirability terms (rule of five plus Veber)."""
    return {
        "mw": DesirabilitySpec(type="hump", params=[150.0, 200.0, 500.0, 550.0]),
        "clogp": DesirabilitySpec(type="hump", params=[-1.0, 0.0, 5.0, 6.0]),
        "hbd": DesirabilitySpec(
            type="linear", params=[5.0, 7.0], direction="lower_better"
        ),
        "hba": DesirabilitySpec(
            type="linear", params=[10.0, 12.0], direction="lower_better"
        ),
        "tpsa": DesirabilitySpec(type="hump", params=[20.0, 40.0, 140.0, 160.0]),
        "rot_bonds": DesirabilitySpec(
            type="linear", params=[10.0, 12.0], direction="lower_better"
        ),
    }


class MpoProfile(BaseModel):
    """Multi-parameter scoring profile.

    Precedence is strict: a missing required property or any hard-limit
    violation forces ``(0.0, False)``; only when neither applies is the weighted
    aggregate computed and compared to ``pass_threshold``.

    Hard limits are deliberately looser than the soft ramps so the region just
    past a guideline (for instance molecular weight above the rule-of-five line)
    is scored down rather than vetoed outright.

    The defaults are Lipinski's rule of five plus Veber's rules. They are field
    defaults rather than a separately constructed profile, so overriding one key
    in YAML -- for example only ``pass_threshold`` -- keeps the rest of the
    profile instead of silently emptying it. Write ``properties: {}`` explicitly
    to opt out, or set ``enabled: false`` to skip descriptor calculation and
    physicochemical gating altogether.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Compute physicochemical descriptors and gate on them. When false, no "
            "descriptors are calculated, no physchem hard limit or desirability "
            "term applies, and the descriptor columns are omitted. The "
            "seed-relative size window and the absolute heavy-atom bounds in the "
            "'size' block are independent and remain in force, so run-away and "
            "degenerate generation artifacts are still removed."
        ),
    )
    aggregation: Literal["weighted_sum", "weighted_geomean"] = Field(
        default="weighted_sum",
        description=(
            "weighted_sum is the weight-normalized sum of desirabilities. "
            "weighted_geomean is the weighted geometric mean and scores 0 if any "
            "single term is 0, making every term effectively mandatory."
        ),
    )
    pass_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum aggregate score to report. Null uses the selected mode policy.",
    )
    hard_limits: dict[str, HardLimit] = Field(
        default_factory=_default_hard_limits,
        description="Outright vetoes keyed by property name.",
    )
    properties: dict[str, DesirabilitySpec] = Field(
        default_factory=_default_properties,
        description="Weighted desirability terms keyed by property name.",
    )

    def required_properties(self) -> set[str]:
        """Return every property this profile depends on."""
        return set(self.hard_limits) | set(self.properties)


def default_physchem_profile() -> MpoProfile:
    """Return the default Lipinski rule-of-five plus Veber profile.

    ``heavy_atoms`` intentionally carries no desirability term: molecular weight
    already covers size and correlates strongly with heavy-atom count, so a
    second size term would double-count size in the aggregate. Its hard limits
    are seed-independent artifact protection -- the seed-relative window lives in
    :class:`SizeSettings`.
    """
    return MpoProfile()


class CheckSettings(BaseModel):
    """ChEMBL/SureChEMBL precedent checks via ``chembl-gen-check``.

    The underlying checks report whether a structure's scaffold, generic
    skeleton or ring systems are **already present** in the chosen database --
    that is, whether they have medicinal-chemistry precedent. Close-analogue
    modes therefore want these to be true, while exploratory modes read the same
    signal inverted, as novelty.

    ``check_structural_alerts`` returns only a count, so it cannot express which
    alerts fired. A "severe alert" gate is therefore built separately from an
    RDKit filter catalog; the count remains available as a reported or softly
    scored column.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Run the precedent checks. Disabling drops their columns and gates.",
    )
    database: Literal["chembl", "surechembl"] = Field(
        default="chembl",
        description=(
            "Reference database. chembl is medicinal chemistry from the literature; "
            "surechembl is structures extracted from patents, useful as a "
            "patent-precedent signal."
        ),
    )
    lacan_mode: Literal["threshold", "score"] = Field(
        default="threshold",
        description=(
            "LACAN flags bonds whose atom environments are essentially unseen in the "
            "database. threshold returns a 1/0 pass-fail on the weakest bond; score "
            "returns a continuous value, which suits soft scoring better."
        ),
    )
    lacan_threshold: float = Field(
        default=0.05,
        gt=0.0,
        description="Pointwise-mutual-information cutoff for the LACAN threshold mode.",
    )
    severe_alert_catalogs: list[str] = Field(
        default_factory=lambda: ["PAINS_A", "BRENK"],
        description=(
            "RDKit FilterCatalog names forming the severe-alert gate. Available names "
            "come from rdkit.Chem.FilterCatalog.FilterCatalogParams.FilterCatalogs."
        ),
    )
    severe_alert_smarts: list[str] = Field(
        default_factory=list,
        description="Additional SMARTS patterns treated as severe alerts.",
    )
    severe_alerts_mode: Literal["seed_relative", "absolute"] = Field(
        default="seed_relative",
        description=(
            "How the severe-alert value is counted. seed_relative counts only "
            "alerts the generated molecule has that its seed did not, so a "
            "liability inherited from the parent does not penalise its analogues "
            "-- necessary because marketed drugs often carry PAINS/BRENK alerts "
            "themselves. absolute counts every alert on the molecule, which is "
            "what a design-out campaign wants: combined with a soft_gate it ranks "
            "analogues that removed the alert above those that kept it, and with "
            "a gate it requires removal. The total, inherited and newly "
            "introduced counts are reported in both modes."
        ),
    )
    actions: dict[
        str, Literal["report", "flag", "novelty_label", "soft_gate", "gate"]
    ] = Field(
        default_factory=dict,
        description=(
            "Per-check action overrides on top of the selected mode. Keys: "
            "scaffold, skeleton, ring_systems, severe_alerts, structural_alerts, lacan. "
            "report emits a column; flag adds a flag column and a tally; novelty_label "
            "emits the inverted sense; soft_gate adds a weighted MPO term; gate vetoes."
        ),
    )

    @field_validator("actions")
    @classmethod
    def _validate_action_names(cls, actions: dict[str, str]) -> dict[str, str]:
        """Reject a misspelled check action instead of silently dropping it."""
        unknown = sorted(set(actions) - CHECK_ACTION_NAMES)
        if unknown:
            raise ValueError(
                "Unknown checks.actions key(s): "
                f"{', '.join(unknown)}. Supported keys: "
                f"{', '.join(sorted(CHECK_ACTION_NAMES))}."
            )
        return actions


class AnnalogConfig(BaseConfig):  # type: ignore[misc]
    """Configuration for ANNalog analogue generation.

    Exactly one of ``input_smiles`` or ``input_path`` must be provided. Targets
    and filters are applied **per seed**, so a multi-seed input behaves like one
    independent run per seed sharing a single job directory.
    """

    model_config = ConfigDict(extra="forbid")

    slurm_time: str | None = Field(
        default="0",
        description=(
            "SLURM wall time. '0' requests unlimited time, null uses the "
            "partition default, and an explicit limit uses SLURM time format."
        ),
    )

    input_smiles: str | None = Field(
        default=None,
        description="A single seed SMILES to generate analogues for.",
    )
    input_path: Path | None = Field(
        default=None,
        description="File of seed molecules (.smi, .csv or .csv.gz). Mutually exclusive with input_smiles.",
    )
    records_manifest: Path | None = None
    smiles_column: str | None = Field(
        default=None,
        description="SMILES column name for delimited seed files. Auto-detected when omitted.",
    )
    id_column: str | None = Field(
        default=None,
        description="Seed identifier column for delimited seed files. Falls back to a 1-based index.",
    )
    mode: Literal["close", "balanced", "exploratory"] = Field(
        default="balanced",
        description=(
            "Target analogue class. Each mode runs a measured portfolio of "
            "generation profiles and normally gates output to exactly that "
            "structural category, so selecting 'balanced' returns balanced "
            "molecules only. Explicit generation fields may override portfolio "
            "mechanics, but not the target category. Set closeness.enforce false "
            "only for a diagnostic yield sweep."
        ),
    )
    progress_interval_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description=(
            "Interval for worker heartbeats and rate-limited stage progress. "
            "Heartbeats distinguish a quiet ANNalog decode or MCS wave from a "
            "stalled worker in both the GUI and `caddforge logs --follow`."
        ),
    )
    dedup_normalization: Literal["canonical", "tautomer", "tautomer_uncharged"] = Field(
        default="tautomer",
        description=(
            "How molecular identity is decided when deduplicating. A canonical "
            "SMILES is not a compound identity: the same species can be drawn "
            "as different tautomers or charge states and will canonicalise "
            "differently, inflating the unique count that the convergence loop "
            "depends on. 'tautomer' canonicalises the tautomer first and is the "
            "default; 'tautomer_uncharged' also merges drawn charge states; "
            "'canonical' is the cheapest and the historical behaviour."
        ),
    )
    dedup_scope: Literal["per_seed", "global"] = Field(
        default="per_seed",
        description=(
            "Whether uniqueness is enforced within each seed or across the whole run. "
            "per_seed lets two seeds legitimately produce the same analogue."
        ),
    )
    targets: TargetSettings = Field(
        default_factory=TargetSettings,
        description="Unique-molecule target, strict mode, escalation and seeds.",
    )
    generation: GenerationSettings = Field(
        default_factory=GenerationSettings,
        description="ANNalog generation parameters; unset fields come from the mode portfolio.",
    )
    exclude: ExcludeSettings = Field(
        default_factory=ExcludeSettings,
        description="Optional exclude list of structures that must never be reported.",
    )
    size: SizeSettings = Field(
        default_factory=SizeSettings,
        description="Seed-relative heavy-atom window that discards generation artifacts.",
    )
    closeness: ClosenessSettings = Field(
        default_factory=ClosenessSettings,
        description=(
            "Structural edit thresholds and compute budgets. Classification "
            "is always computed and the selected mode is always enforced."
        ),
    )
    physchem: MpoProfile = Field(
        default_factory=default_physchem_profile,
        description=(
            "RDKit physicochemical scoring profile. Defaults to Lipinski's rule of "
            "five plus Veber's rules with soft desirability ramps and looser hard limits."
        ),
    )
    checks: CheckSettings = Field(
        default_factory=CheckSettings,
        description="ChEMBL precedent checks and the severe-alert gate.",
    )
    output: OutputSettings = Field(
        default_factory=OutputSettings,
        description="Report files, column selection and table format.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> AnnalogConfig:
        """Require exactly one seed source.

        Returns:
            AnnalogConfig: The validated config.

        Raises:
            ValueError: If neither or both seed sources are provided.
        """
        has_smiles = bool(self.input_smiles and self.input_smiles.strip())
        has_path = self.input_path is not None
        if self.records_manifest and not has_smiles and not has_path:
            return self
        if self.records_manifest or (has_smiles and has_path):
            raise ValueError(
                "input_smiles and input_path are mutually exclusive; provide exactly one."
            )
        if not has_smiles and not has_path:
            raise ValueError(
                "Provide a seed source: either input_smiles (one SMILES) or input_path (a seed file)."
            )
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Return a YAML-serializable config for the default balanced mode.

        Nested models are expanded into plain data and mode-filled fields are
        materialized, giving a config that is complete, schema-valid and an
        accurate picture of what a default run will do.
        """
        example = super().example_dict()
        example = {key: _jsonify(value) for key, value in example.items()}

        # Do not materialize mode-derived generation/filter values here.
        # Reloading a rendered method, prefix, width, check action or sort key
        # makes it an explicit user override and changes behavior when `mode` is
        # edited or when a later portfolio profile runs. The resolved values are
        # instead recorded after execution in resolved_config.json.
        example.update(
            {
                "input_smiles": "<REQUIRED unless input_path is set>",
                "input_path": None,
                "mode": "balanced",
            }
        )
        return example


def _jsonify(value: Any) -> Any:
    """Recursively convert pydantic models and paths into plain data.

    Args:
        value: Any config value.

    Returns:
        Any: A JSON/YAML-serializable equivalent.
    """
    if isinstance(value, BaseModel):
        return {key: _jsonify(item) for key, item in value.model_dump().items()}
    if isinstance(value, dict):
        return {key: _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value
