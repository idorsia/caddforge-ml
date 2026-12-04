"""Three target modes and pure configuration resolution.

``close``, ``balanced`` and ``exploratory`` each define a complete generation
portfolio, gating category, artifact-size window, MPO threshold, result ordering
and precedent-check policy. No mode falls through to another mode or to the
removed fingerprint-based five-level system.

Resolution is pure: it reads a validated configuration and returns immutable
resolved values without mutating the input, so the exact settings can be
recorded for provenance.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

from .config import AnnalogConfig

logger = logging.getLogger(__name__)

#: Actions available for each ChEMBL-precedent check.
#:
#: ``report`` emits a column only. ``flag`` adds a boolean flag column and a
#: metrics tally. ``novelty_label`` emits the inverted sense, because the
#: underlying check returns "found in the database" and exploratory modes care
#: about novelty instead. ``soft_gate`` contributes a weighted MPO term that can
#: push a molecule below the pass threshold. ``gate`` is an outright veto.
CHECK_ACTIONS: frozenset[str] = frozenset(
    {"report", "flag", "novelty_label", "soft_gate", "gate"}
)

#: Names of the checks that can be gated.
CHECK_NAMES: tuple[str, ...] = (
    "scaffold",
    "skeleton",
    "ring_systems",
    "severe_alerts",
    "structural_alerts",
    "lacan",
)


@dataclass(frozen=True)
class ResolvedGeneration:
    """Shared generation parameters after mode resolution."""

    method: str
    generation_number: int
    temperature: float
    prefix: int | str
    filter_invalid: bool
    max_length: int
    exploration: str
    variant_number: int
    loops: int
    device: str | None
    prefix_fraction: float | None = None
    prefix_min_free: int = 10

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping."""
        return asdict(self)

    def prefix_for(self, seed_smiles: str) -> int | str:
        """Resolve the prefix for one seed.

        A fractional prefix is converted to a character count against this
        seed's own SMILES, so the same setting means the same proportion of
        every molecule in a multi-seed run. The count is then capped so at least
        ``prefix_min_free`` characters stay free: a 90% prefix on a
        27-character seed would otherwise leave three characters and the
        decoder no room to generate anything at all.

        Args:
            seed_smiles: The seed SMILES this request will be run against.

        Returns:
            int | str: The prefix to pass to ANNalog.
        """
        if self.prefix_fraction is None:
            return self.prefix
        requested = int(len(seed_smiles) * self.prefix_fraction)
        headroom = len(seed_smiles) - self.prefix_min_free
        return max(1, min(requested, headroom))


@dataclass(frozen=True)
class ResolvedFilters:
    """Filtering and scoring parameters after mode resolution."""

    size_relative_tolerance: float
    size_enforce: bool
    pass_threshold: float
    sort_by: str
    check_actions: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping."""
        return asdict(self)


@dataclass(frozen=True)
class GenerationProfile:
    """One generation configuration inside a mode portfolio.

    Attributes:
        name: Identifier recorded in the ``round_profile`` output column.
        method: ANNalog decoder.
        prefix_fraction: Fraction of the seed SMILES held fixed, or None for no
            prefix constraint.
        temperature: Sampling temperature; ignored by the beam decoders.
        exploration: ``normal``, ``variants`` or ``recursive``.
        loops: Recursive generation depth.
        note: Why this profile is in the portfolio.
        reserve: Whether this profile is a conditional reserve. Reserves sit at
            the end of a portfolio and are only reached when the earlier
            profiles failed to fill the target, because the round loop stops as
            soon as the target or ``min_fraction`` is met. They buy coverage for
            difficult seeds without charging easy ones for it.
    """

    name: str
    method: str
    prefix_fraction: float | None
    temperature: float | None
    exploration: str
    loops: int
    note: str
    reserve: bool = False
    variant_number: int = 10


# Close and balanced were measured with the mapped gate on citalopram,
# oxcarbazepine and risperidone. See benchmarks/annalog-gating/portfolio.
# Profiles run lazily, one per round. Reserve profiles follow the core and
# are reached only if the target is unmet and the run still has budget.
MODE_PORTFOLIOS: dict[str, tuple[GenerationProfile, ...]] = {
    "close": (
        GenerationProfile(
            "bfbeam_p90", "BF-beam", 0.90, None, "variants", 1,
            "Most productive close starter at width 200 across the three seeds.",
        ),
        GenerationProfile(
            "beam_p85", "beam", 0.85, None, "variants", 1,
            "Tight beam complement reached the close target more reliably across RNG seeds.",
        ),
        GenerationProfile(
            "beam_p75", "beam", 0.75, None, "variants", 1,
            "Recovered the risperidone shortfall at the default close width.",
            reserve=True,
        ),
        GenerationProfile(
            "beam_p50", "beam", 0.50, None, "variants", 1,
            "Broader beam search contributed additional close structures.",
            reserve=True,
        ),
    ),
    "balanced": (
        GenerationProfile(
            "beam_p65", "beam", 0.65, None, "variants", 1,
            "Efficient intermediate-prefix starter with strong citalopram yield.",
        ),
        GenerationProfile(
            "beam_p75", "beam", 0.75, None, "variants", 1,
            "Complementary, slightly tighter beam with strong risperidone yield.",
        ),
        GenerationProfile(
            "bfbeam_p90", "BF-beam", 0.90, None, "variants", 1,
            "Recovered the oxcarbazepine shortfall in the width-400 trial.",
            reserve=True,
        ),
        GenerationProfile(
            "beam_p55", "beam", 0.55, None, "variants", 1,
            "Broader beam reserve with higher throughput in the 10,000-target benchmark.",
            reserve=True,
        ),
    ),
    # Exploratory is sampling-dominated and inherently the most expensive mode.
    # Three profiles reach 90% of achievable coverage.
    "exploratory": (
        GenerationProfile(
            "samp_t15_var",
            "sampling",
            None,
            1.5,
            "variants",
            1,
            "best exploratory yield per CPU-minute at 54",
        ),
        GenerationProfile(
            "samp_t12_p30",
            "sampling",
            0.30,
            1.2,
            "normal",
            1,
            "anchored exploration: 97% of its output is exploratory",
        ),
        GenerationProfile(
            "beam_p75",
            "beam",
            0.75,
            None,
            "variants",
            1,
            "cheap deterministic contributor; adds 97 unique for 2.3 min",
        ),
        GenerationProfile(
            "beam_p50",
            "beam",
            0.50,
            None,
            "variants",
            1,
            "reserve: adds 104 unique exploratory molecules for 3.2 CPU-min",
            reserve=True,
        ),
    ),
}

#: Oversample factors per mode, from the measured share of each category in the
#: funnel's accepted output. Generating only ``target`` molecules guarantees a
#: second round once the gate is enforced, and a round costs a full generation
#: pass, so the cheaper move is to overshoot the first one.
#: Kept as a derived view so callers importing it stay valid; the authoritative
#: values live in MODE_SPECS.
MODE_OVERSAMPLE: dict[str, float] = {}

MODES: tuple[str, ...] = ("close", "balanced", "exploratory")


@dataclass(frozen=True)
class ModeSpec:
    """Complete specification for one target mode.

    A mode defines every parameter it needs. This prevents an unrelated mode
    or removed compatibility system from silently supplying omitted behavior.

    Attributes:
        oversample_factor: First-round generation multiple, the reciprocal of
            the category's measured share of accepted output.
        size_relative_tolerance: Seed-relative heavy-atom window. Under a
            closeness gate this is artifact removal only - the gate's net-atom
            bound is far tighter for close and balanced - so it is set wide
            enough not to second-guess the gate.
        pass_threshold: MPO acceptance threshold.
        sort_by: Ranking within the accepted category.
        check_actions: Precedent-check gating actions.
    """

    oversample_factor: float
    size_relative_tolerance: float
    pass_threshold: float
    sort_by: str
    check_actions: dict[str, str]


#: Sort keys where a *smaller* value is better.
ASCENDING_SORT_KEYS: frozenset[str] = frozenset({"closeness_distance"})


MODE_SPECS: dict[str, ModeSpec] = {
    "close": ModeSpec(
        oversample_factor=2.0,
        # Keep the cheap seed-relative size filter ahead of the mapped gate.
        size_relative_tolerance=0.20,
        pass_threshold=0.6,
        # Rank by how minimal the edit is: a user asking for close analogues
        # wants the most conservative ones first. Smaller distance is better.
        sort_by="closeness_distance",
        check_actions={
            "scaffold": "report",
            "skeleton": "report",
            # Ring topology is handled by the structural category; database
            # precedent is a different signal and remains a soft term.
            "ring_systems": "soft_gate",
            "severe_alerts": "soft_gate",
            "structural_alerts": "report",
            "lacan": "soft_gate",
        },
    ),
    "balanced": ModeSpec(
        oversample_factor=4.0,
        size_relative_tolerance=0.35,
        pass_threshold=0.5,
        sort_by="mpo_score",
        check_actions={
            "scaffold": "report",
            "skeleton": "report",
            "ring_systems": "report",
            "severe_alerts": "soft_gate",
            "structural_alerts": "soft_gate",
            "lacan": "flag",
        },
    ),
    "exploratory": ModeSpec(
        # exploratory is 77-97% of sampling output
        oversample_factor=1.3,
        # Scaffold hops legitimately change size more, so this must not be
        # tighter than the old level-5 window it replaces.
        size_relative_tolerance=0.50,
        pass_threshold=0.5,
        sort_by="mpo_score",
        check_actions={
            # Read precedent inverted here: absence of precedent is the point.
            "scaffold": "novelty_label",
            "skeleton": "novelty_label",
            "ring_systems": "report",
            "severe_alerts": "report",
            "structural_alerts": "report",
            "lacan": "report",
        },
    ),
}


MODE_OVERSAMPLE.update(
    {name: spec.oversample_factor for name, spec in MODE_SPECS.items()}
)


def get_mode_spec(mode: str) -> ModeSpec:
    """Return the complete specification for a mode.

    Args:
        mode: ``close``, ``balanced`` or ``exploratory``.

    Returns:
        ModeSpec: Every parameter the mode defines.

    Raises:
        ValueError: If the mode is unknown.
    """
    try:
        return MODE_SPECS[mode]
    except KeyError:
        available = ", ".join(MODES)
        raise ValueError(
            f"Unknown mode {mode!r}; available modes: {available}"
        ) from None


def core_profiles(mode: str) -> tuple[GenerationProfile, ...]:
    """Return only the non-reserve profiles for a mode.

    Args:
        mode: ``close``, ``balanced`` or ``exploratory``.

    Returns:
        tuple[GenerationProfile, ...]: Profiles expected to run on an ordinary
        seed, excluding conditional reserves.
    """
    return tuple(p for p in get_portfolio(mode) if not p.reserve)


def default_max_rounds(mode: str) -> int:
    """Rounds needed to reach every profile plus one escalated cycle.

    A portfolio is useless if ``max_rounds`` stops short of its reserves, so a
    mode run sizes the round budget from its own portfolio rather than taking
    the generic default.

    Args:
        mode: Selected mode.

    Returns:
        int: Default round budget.
    """
    return len(get_portfolio(mode)) + 1


def get_portfolio(mode: str) -> tuple[GenerationProfile, ...]:
    """Return the generation portfolio for a mode.

    Args:
        mode: ``close``, ``balanced`` or ``exploratory``.

    Returns:
        tuple[GenerationProfile, ...]: Profiles in round order.

    Raises:
        ValueError: If the mode is unknown.
    """
    try:
        return MODE_PORTFOLIOS[mode]
    except KeyError:
        available = ", ".join(MODES)
        raise ValueError(
            f"Unknown mode {mode!r}; available modes: {available}"
        ) from None


def resolve_filters(config: AnnalogConfig) -> ResolvedFilters:
    """Resolve filtering, scoring and report-order parameters for one mode.

    Args:
        config: Tool configuration.

    Returns:
        ResolvedFilters: Concrete filter settings.
    """
    spec = get_mode_spec(config.mode)
    size = config.size
    actions = dict(spec.check_actions)
    actions.update(config.checks.actions)

    return ResolvedFilters(
        size_relative_tolerance=(
            size.relative_tolerance
            if size.relative_tolerance is not None
            else spec.size_relative_tolerance
        ),
        size_enforce=size.enforce,
        pass_threshold=(
            config.physchem.pass_threshold
            if config.physchem.pass_threshold is not None
            else spec.pass_threshold
        ),
        sort_by=config.output.sort_by or spec.sort_by,
        check_actions=actions,
    )


def resolve_generation(config: AnnalogConfig) -> ResolvedGeneration:
    """Resolve shared generation parameters for a mode portfolio.

    Per-round method, temperature, exploration and prefix come from the selected
    :class:`GenerationProfile` unless explicitly overridden. This base contains
    only user settings and mode-derived budget values; it has no compatibility
    fallback.

    Args:
        config: Tool configuration.

    Returns:
        ResolvedGeneration: Concrete shared parameters.
    """
    settings = config.generation
    first = get_portfolio(config.mode)[0]

    # A non-zero absolute prefix and a fraction are mutually exclusive. An
    # explicitly written zero is meaningful to _profile_request (disable the
    # profile prefix), but the base fraction remains unset.
    prefix_fraction = settings.prefix_fraction
    generation_number = settings.generation_number
    if generation_number is None:
        factor = (
            settings.oversample_factor
            if settings.oversample_factor is not None
            else get_mode_spec(config.mode).oversample_factor
        )
        wanted = max(1, round(config.targets.target_molecules * factor))
        cap = config.targets.max_generation_number
        if wanted > cap:
            logger.warning(
                "Requested %d molecules needs a first-round width of %d "
                "(%.1fx oversample) but max_generation_number is %d; the "
                "effective oversample is %.2fx and more rounds will be needed. "
                "Raise targets.max_generation_number or targets.max_rounds.",
                config.targets.target_molecules,
                wanted,
                factor,
                cap,
                cap / max(config.targets.target_molecules, 1),
            )
        generation_number = wanted
    generation_number = min(generation_number, config.targets.max_generation_number)

    return ResolvedGeneration(
        method=settings.method or first.method,
        generation_number=generation_number,
        temperature=(
            settings.temperature
            if settings.temperature is not None
            else (first.temperature if first.temperature is not None else 1.0)
        ),
        prefix=(0 if settings.prefix is None else settings.prefix),
        filter_invalid=settings.filter_invalid,
        max_length=settings.max_length,
        exploration=settings.exploration or first.exploration,
        variant_number=(
            settings.variant_number
            if settings.variant_number is not None
            else first.variant_number
        ),
        loops=settings.loops if settings.loops is not None else first.loops,
        device=settings.device,
        prefix_fraction=prefix_fraction,
        prefix_min_free=settings.prefix_min_free,
    )
