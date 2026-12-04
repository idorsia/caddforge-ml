"""Tests for the three target modes and their generation portfolios.

A mode is a request for one structural class of molecule. These tests assert
the three things that makes true: the gate is on, it accepts only that class,
and each round draws a different generation strategy from the measured
portfolio rather than merely widening the previous beam.
"""

from __future__ import annotations

import pytest

from cadd_ml.analogs.config import AnnalogConfig
from cadd_ml.analogs.presets import (
    MODE_OVERSAMPLE,
    MODE_PORTFOLIOS,
    MODES,
    core_profiles,
    default_max_rounds,
    get_portfolio,
    resolve_filters,
    resolve_generation,
)
from cadd_ml.analogs.workflow import AnnalogWorkflow

SEED = "CC1=C(C=CC2=C1N=C(N2)[C@@]3(CCCN3C(=O)C4=C(C=CC(=C4)OC)N5N=CC=N5)C)Cl"


def _workflow(**kwargs) -> tuple[AnnalogWorkflow, AnnalogConfig]:
    config = AnnalogConfig(input_smiles=SEED, **kwargs)
    return AnnalogWorkflow(config), config


@pytest.mark.parametrize("mode", MODES)
def test_mode_is_its_own_enforced_category(mode: str) -> None:
    """Selecting a mode makes that category authoritative by default."""
    config = AnnalogConfig(input_smiles=SEED, mode=mode)
    assert config.mode == mode
    assert config.closeness.enforce is True


def test_gate_can_be_disabled_only_as_an_explicit_diagnostic_override() -> None:
    """Yield sweeps may observe all categories without changing mode mechanics."""
    config = AnnalogConfig(
        input_smiles=SEED, mode="close", closeness={"enforce": False}
    )
    assert config.mode == "close"
    assert config.closeness.enforce is False


def test_category_accept_list_is_not_user_overridable() -> None:
    """Mode semantics cannot be contradicted by a second category setting."""
    with pytest.raises(ValueError, match="accept"):
        AnnalogConfig(
            input_smiles=SEED,
            mode="close",
            closeness={"accept": ["balanced"]},
        )


def test_default_mode_is_balanced_and_gated() -> None:
    """Omitting mode has one unambiguous, production-safe behavior."""
    config = AnnalogConfig(input_smiles=SEED)
    assert config.mode == "balanced"
    assert config.closeness.enforce is True


@pytest.mark.parametrize("mode", MODES)
def test_rounds_change_strategy_not_just_width(mode: str) -> None:
    """Each round within the portfolio uses a different profile.

    The beam decoders are deterministic, so a round that repeats the previous
    strategy at the same width reproduces the previous output. Varying the
    strategy is what makes a second round worth running.
    """
    workflow, config = _workflow(mode=mode)
    base = resolve_generation(config)
    portfolio = get_portfolio(mode)

    requests = [
        workflow._build_request(base, index, SEED) for index in range(len(portfolio))
    ]
    signatures = {
        (r.method, r.temperature, r.prefix, r.exploration, r.loops) for r in requests
    }
    assert len(signatures) == len(portfolio), (
        f"{mode}: {len(portfolio)} profiles collapsed to {len(signatures)} "
        "distinct requests"
    )
    # Within the portfolio the budget is held constant; only strategy varies.
    assert len({r.generation_number for r in requests}) == 1


@pytest.mark.parametrize("mode", MODES)
def test_portfolio_cycles_then_escalates(mode: str) -> None:
    """Past the portfolio the strategy repeats with a widened budget."""
    workflow, config = _workflow(mode=mode)
    base = resolve_generation(config)
    size = len(get_portfolio(mode))

    first = workflow._build_request(base, 0, SEED)
    wrapped = workflow._build_request(base, size, SEED)
    assert wrapped.method == first.method
    assert wrapped.generation_number > first.generation_number


@pytest.mark.parametrize("mode", MODES)
def test_oversampling_is_applied(mode: str) -> None:
    """The first round deliberately overshoots the requested count.

    With the gate enforced, generating exactly ``target`` molecules guarantees a
    shortfall, and a second round costs a full generation pass. The factor is
    the reciprocal of the measured share of that category in accepted output.
    """
    target = 100
    config = AnnalogConfig(
        input_smiles=SEED, mode=mode, targets={"target_molecules": target}
    )
    resolved = resolve_generation(config)
    assert resolved.generation_number == round(target * MODE_OVERSAMPLE[mode])


def test_close_oversamples_more_than_exploratory() -> None:
    """The narrower the band, the harder the first round has to work."""
    assert MODE_OVERSAMPLE["balanced"] > MODE_OVERSAMPLE["close"]
    assert MODE_OVERSAMPLE["close"] > MODE_OVERSAMPLE["exploratory"]


def test_exploratory_profiles_are_not_silently_anchored() -> None:
    """A profile with no prefix fraction must generate without a prefix.

    Falling through to an unrelated default here would anchor the unanchored
    exploratory profiles and quietly defeat the mode.
    """
    workflow, config = _workflow(mode="exploratory")
    base = resolve_generation(config)
    request = workflow._build_request(base, 0, SEED)
    assert get_portfolio("exploratory")[0].prefix_fraction is None
    assert request.prefix == 0


def test_explicit_generation_fields_win_over_the_profile() -> None:
    """A user can pin a decoder while keeping the mode's gating."""
    workflow, config = _workflow(
        mode="exploratory", generation={"method": "beam", "temperature": 0.5}
    )
    base = resolve_generation(config)
    request = workflow._build_request(base, 0, SEED)
    assert request.method == "beam"
    assert request.temperature == 0.5


@pytest.mark.parametrize("mode", MODES)
def test_portfolio_entries_are_well_formed(mode: str) -> None:
    """Every profile is runnable and documented."""
    for profile in get_portfolio(mode):
        assert profile.method in ("beam", "BF-beam", "sampling")
        assert profile.exploration in ("normal", "variants", "recursive")
        assert profile.loops >= 1
        assert profile.note, f"{profile.name} has no rationale recorded"
        if profile.prefix_fraction is not None:
            assert 0.0 < profile.prefix_fraction <= 1.0
        if profile.method == "sampling":
            assert profile.temperature is not None


def test_no_portfolio_contains_a_duplicate_profile() -> None:
    """Within a mode every profile must be a distinct strategy.

    A prefix fraction above about 0.80 is a no-op because ``prefix_min_free``
    caps the frozen region, so 0.85, 0.90 and 0.95 produce identical output.
    Two such entries in one portfolio would double the cost for nothing.
    """
    for mode, portfolio in MODE_PORTFOLIOS.items():
        signatures = {
            (p.method, p.prefix_fraction, p.temperature, p.exploration, p.loops)
            for p in portfolio
        }
        assert len(signatures) == len(portfolio), f"{mode} has a duplicate profile"


def test_unknown_mode_is_rejected() -> None:
    """An unknown mode fails with the available options."""
    with pytest.raises(ValueError, match="available modes"):
        get_portfolio("very-close")


@pytest.mark.parametrize("mode", MODES)
def test_reserves_come_last(mode: str) -> None:
    """Reserve profiles sit at the end of the portfolio.

    Profiles are consumed one per round and the round loop exits as soon as the
    target or min_fraction is met, so a portfolio is a lazy schedule. A reserve
    placed anywhere but the end would be charged to every seed.
    """
    portfolio = get_portfolio(mode)
    reserve_flags = [p.reserve for p in portfolio]
    assert reserve_flags == sorted(reserve_flags), (
        f"{mode}: a reserve profile precedes a core profile"
    )
    assert not portfolio[0].reserve, f"{mode}: round 0 must not be a reserve"
    assert core_profiles(mode), f"{mode}: portfolio is all reserves"


@pytest.mark.parametrize("mode", MODES)
def test_reserve_is_only_reached_after_every_core_profile(mode: str) -> None:
    """A reserve runs only once all core profiles have had a round."""
    portfolio = get_portfolio(mode)
    core = core_profiles(mode)
    for index, profile in enumerate(portfolio):
        if profile.reserve:
            assert index >= len(core), (
                f"{mode}: reserve {profile.name} would run at round {index} "
                f"before all {len(core)} core profiles"
            )


@pytest.mark.parametrize("mode", MODES)
def test_default_round_budget_reaches_every_profile(mode: str) -> None:
    """The default round budget is large enough to reach the reserves.

    A reserve that max_rounds can never reach is dead configuration.
    """
    assert default_max_rounds(mode) >= len(get_portfolio(mode))


@pytest.mark.parametrize("mode", MODES)
def test_mode_sizes_its_own_round_budget(mode: str) -> None:
    """A mode run raises max_rounds from its portfolio unless told otherwise."""
    _, config = _workflow(mode=mode)
    assert "max_rounds" not in config.targets.model_fields_set
    # The generic default must not silently truncate a longer portfolio.
    assert default_max_rounds(mode) >= len(get_portfolio(mode))


def test_explicit_max_rounds_is_respected() -> None:
    """An explicit round budget wins, including one that stops short."""
    config = AnnalogConfig(
        input_smiles=SEED, mode="balanced", targets={"max_rounds": 2}
    )
    assert config.targets.max_rounds == 2
    assert "max_rounds" in config.targets.model_fields_set


@pytest.mark.parametrize("mode", MODES)
def test_profiles_are_ordered_cheapest_effective_first(mode: str) -> None:
    """The first profile is a beam or BF-beam decoder where one is available.

    Sampling is roughly three times more expensive per accepted molecule, so a
    sampling profile in first position would charge every seed for the costly
    decoder before trying a cheap one. Exploratory is the exception: its
    category is only reachable by sampling.
    """
    first = get_portfolio(mode)[0]
    if mode == "exploratory":
        assert first.method == "sampling"
    else:
        assert first.method in ("beam", "BF-beam")


@pytest.mark.parametrize("mode", MODES)
def test_mode_specifies_every_parameter_it_needs(mode: str) -> None:
    """A mode resolves every filtering parameter without another fallback."""
    from cadd_ml.analogs.presets import get_mode_spec

    spec = get_mode_spec(mode)
    resolved = resolve_filters(AnnalogConfig(input_smiles=SEED, mode=mode))

    assert resolved.size_relative_tolerance == spec.size_relative_tolerance
    assert resolved.pass_threshold == spec.pass_threshold
    assert resolved.sort_by == spec.sort_by
    for check, action in spec.check_actions.items():
        assert resolved.check_actions[check] == action, check


def test_close_mode_keeps_the_strict_chemistry_gating() -> None:
    """Close analogues must not be less carefully screened than before.

    The abandoned level 1 soft-gated severe alerts and LACAN. A close-mode run
    has to keep that, otherwise switching to modes quietly loosens liability
    screening on exactly the molecules most likely to be made.
    """
    resolved = resolve_filters(AnnalogConfig(input_smiles=SEED, mode="close"))
    assert resolved.check_actions["severe_alerts"] == "soft_gate"
    assert resolved.check_actions["lacan"] == "soft_gate"
    assert resolved.pass_threshold >= 0.6


def test_exploratory_mode_keeps_the_widest_artifact_window() -> None:
    """The exploratory artifact window is wider than both other modes."""
    values = {
        mode: resolve_filters(
            AnnalogConfig(input_smiles=SEED, mode=mode)
        ).size_relative_tolerance
        for mode in MODES
    }
    assert values["exploratory"] > values["balanced"] > values["close"]


def test_close_mode_ranks_by_minimal_edit() -> None:
    """Close results are ordered most-conservative-first, not by MPO score."""
    from cadd_ml.analogs.presets import ASCENDING_SORT_KEYS

    resolved = resolve_filters(AnnalogConfig(input_smiles=SEED, mode="close"))
    assert resolved.sort_by == "closeness_distance"
    assert resolved.sort_by in ASCENDING_SORT_KEYS


def test_ascending_sort_puts_the_smallest_edit_first() -> None:
    """The edit-distance ranking is ascending and unscored records sort last."""
    from cadd_ml.analogs.postprocess import AcceptedRecord

    def record(distance, score):
        columns = {} if distance is None else {"closeness_distance": distance}
        return AcceptedRecord(
            seed_id="s1",
            seed_smiles=SEED,
            generated_smiles="C",
            generated_smiles_raw="C",
            annalog_score=score,
            round_index=0,
            round_seed=42,
            source_encoding="normal",
            columns=columns,
        )

    workflow, _ = _workflow(mode="close")
    records = [record(5.0, -1.0), record(None, -1.0), record(1.0, -1.0)]
    ordered = workflow._sort_accepted(records, "closeness_distance")
    distances = [r.columns.get("closeness_distance") for r in ordered]
    assert distances == [1.0, 5.0, None]


def test_explicit_settings_still_override_the_mode_spec() -> None:
    """A user can override any mode-supplied parameter."""
    config = AnnalogConfig(
        input_smiles=SEED,
        mode="close",
        size={"relative_tolerance": 0.45},
        physchem={"pass_threshold": 0.4},
        output={"sort_by": "mpo_score"},
        checks={"actions": {"lacan": "report"}},
    )
    resolved = resolve_filters(config)
    assert resolved.size_relative_tolerance == 0.45
    assert resolved.pass_threshold == 0.4
    assert resolved.sort_by == "mpo_score"
    assert resolved.check_actions["lacan"] == "report"


def test_oversample_above_the_generation_cap_is_reported(caplog) -> None:
    """Clamping the first-round width must not happen silently.

    A 4x oversample clamped to 1x guarantees the shortfall the oversample
    exists to prevent, so the run has to say so.
    """
    import logging

    config = AnnalogConfig(
        input_smiles=SEED, mode="balanced", targets={"target_molecules": 10_000}
    )
    with caplog.at_level(logging.WARNING, logger="cadd_ml.analogs.presets"):
        resolve_generation(config)
    assert "effective oversample" in caplog.text


@pytest.mark.parametrize(
    ("target", "mode", "minimum"),
    [(40, "close", 300.0), (100, "balanced", 300.0), (10_000, "balanced", 3200.0)],
)
def test_mcs_budget_scales_with_the_request(
    target: int, mode: str, minimum: float
) -> None:
    """The gate budget tracks the molecules requested.

    A fixed 300 s budget is wrong at both ends: it over-permits a 40-molecule
    run and silently throttles anything past roughly 8,000 molecules, where the
    measured 38 ms per molecule on eight threads exceeds it and the gate starts
    rejecting molecules as unavailable.
    """
    config = AnnalogConfig(
        input_smiles=SEED, mode=mode, targets={"target_molecules": target}
    )
    workflow = AnnalogWorkflow(config)
    assert workflow._closeness_budget(config.closeness) >= minimum


def test_explicit_mcs_budget_is_pinned() -> None:
    """An explicitly configured budget is never recomputed."""
    config = AnnalogConfig(
        input_smiles=SEED, mode="balanced", closeness={"max_total_seconds": 120}
    )
    assert AnnalogWorkflow(config)._closeness_budget(config.closeness) == 120.0


def test_a_ten_thousand_molecule_run_is_not_throttled_by_default() -> None:
    """The scale the tool is aimed at must not hit the budget by default.

    Measured worst case is 38 ms per molecule on eight threads, so 10,000
    molecules need about 380 s of gate time.
    """
    config = AnnalogConfig(
        input_smiles=SEED, mode="close", targets={"target_molecules": 10_000}
    )
    budget = AnnalogWorkflow(config)._closeness_budget(config.closeness)
    assert budget > 10_000 * 0.038, "default budget would throttle a 10k run"


@pytest.mark.parametrize("field", ["temperature", "exploration", "method"])
def test_explicit_null_falls_back_to_the_profile(field: str) -> None:
    """Writing a generation field as null must not reach the decoder as None.

    None is the "unset, fill from the preset" sentinel for these fields, so a
    configuration that spells it out explicitly has to behave like omitting it.
    Testing membership in model_fields_set instead of the value passed None
    straight through to the sampling decoder as its temperature.
    """
    config = AnnalogConfig(
        input_smiles=SEED, mode="exploratory", generation={field: None}
    )
    workflow = AnnalogWorkflow(config)
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert getattr(request, field) is not None, field


def test_explicit_null_prefix_fraction_is_not_anchored() -> None:
    """A null prefix fraction behaves like the profile's own setting."""
    config = AnnalogConfig(
        input_smiles=SEED, mode="exploratory", generation={"prefix_fraction": None}
    )
    workflow = AnnalogWorkflow(config)
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert request.prefix == 0


def test_explicit_zero_prefix_disables_a_mode_profile_prefix() -> None:
    """The documented zero sentinel must override an anchored mode profile.

    This used to test prefix truthiness, so an explicitly supplied zero was
    ignored and the profile's fraction remained active.
    """
    workflow, config = _workflow(mode="close", generation={"prefix": 0})
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert request.prefix == 0


def test_explicit_fraction_wins_over_disabled_absolute_prefix() -> None:
    """``prefix: 0`` may accompany a real fraction without suppressing it."""
    workflow, config = _workflow(
        mode="close", generation={"prefix": 0, "prefix_fraction": 0.5}
    )
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert request.prefix > 0
    assert request.prefix == min(
        int(len(SEED) * 0.5), len(SEED) - config.generation.prefix_min_free
    )


def test_profile_variant_count_has_no_hidden_preset_dependency() -> None:
    """A mode profile supplies its own randomized-encoding count."""
    workflow, config = _workflow(mode="close")
    profile = get_portfolio("close")[0]
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert request.variant_number == profile.variant_number


def test_explicit_variant_count_overrides_the_profile() -> None:
    """A user-supplied randomized-encoding count wins."""
    workflow, config = _workflow(mode="close", generation={"variant_number": 17})
    request = workflow._build_request(resolve_generation(config), 0, SEED)
    assert request.variant_number == 17


def test_beam_profile_uses_a_concrete_ignored_temperature() -> None:
    """Beam requests carry a stable concrete value even though they ignore it."""
    config = AnnalogConfig(input_smiles=SEED, mode="close")
    request = AnnalogWorkflow(config)._build_request(
        resolve_generation(config), 0, SEED
    )
    assert request.method in ("beam", "BF-beam")
    assert request.temperature == 1.0


def test_derived_budget_scales_with_every_seed_sharing_it() -> None:
    """A scorer shared by ten seeds receives ten times the variable allowance."""
    config = AnnalogConfig(
        input_smiles=SEED,
        mode="balanced",
        targets={"target_molecules": 1_000},
    )
    workflow = AnnalogWorkflow(config)
    one = workflow._closeness_budget(config.closeness, seed_count=1)
    ten = workflow._closeness_budget(config.closeness, seed_count=10)
    assert one == 320.0
    assert ten == 3_200.0


def test_explicit_budget_is_job_wide_and_not_multiplied_by_seed_count() -> None:
    """An explicit cap is authoritative for the whole multi-seed job."""
    config = AnnalogConfig(
        input_smiles=SEED,
        mode="balanced",
        closeness={"max_total_seconds": 123.0},
    )
    workflow = AnnalogWorkflow(config)
    assert workflow._closeness_budget(config.closeness, seed_count=10) == 123.0


def test_null_budget_round_trips_as_adaptive_not_unlimited() -> None:
    """Rendered YAML must preserve omitted adaptive-budget semantics.

    Pydantic records an emitted null as explicitly set. The old implementation
    inspected ``model_fields_set``, so loading `show-config` changed a derived
    300 s bound into no limit.
    """
    omitted = AnnalogConfig(
        input_smiles=SEED,
        mode="balanced",
        targets={"target_molecules": 1_000},
    )
    explicit_null = AnnalogConfig(
        input_smiles=SEED,
        mode="balanced",
        targets={"target_molecules": 1_000},
        closeness={"max_total_seconds": None},
    )
    assert (
        AnnalogWorkflow(omitted)._closeness_budget(omitted.closeness, seed_count=1)
        == AnnalogWorkflow(explicit_null)._closeness_budget(
            explicit_null.closeness, seed_count=1
        )
        == 320.0
    )


def test_example_dict_keeps_adaptive_budget_after_reload() -> None:
    """The generated example's null budget remains derived when parsed."""
    example = AnnalogConfig.example_dict()
    assert example["closeness"]["max_total_seconds"] is None
    example["input_smiles"] = SEED
    config = AnnalogConfig(**example)
    assert (
        AnnalogWorkflow(config)._closeness_budget(config.closeness, seed_count=1)
        is not None
    )


def test_profile_fallback_uses_distinct_profile_values_not_base_values() -> None:
    """Fallback coverage uses unequal sentinels so preset leakage is detectable."""
    from dataclasses import replace

    workflow, config = _workflow(mode="close")
    base = resolve_generation(config)
    assert base.variant_number != 37
    assert base.loops != 3
    profile = replace(
        get_portfolio("close")[0],
        variant_number=37,
        loops=3,
    )
    request = workflow._profile_request(
        profile,
        base,
        width=123,
        round_index=0,
        seed_smiles=SEED,
    )
    assert request.variant_number == 37
    assert request.loops == 3


def test_profile_temperature_fallback_uses_profile_not_base() -> None:
    """A sampling profile's temperature cannot leak from an obsolete preset."""
    from dataclasses import replace

    workflow, config = _workflow(mode="exploratory")
    base = replace(resolve_generation(config), temperature=9.9)
    profile = replace(get_portfolio("exploratory")[0], temperature=0.42)
    request = workflow._profile_request(
        profile,
        base,
        width=123,
        round_index=0,
        seed_smiles=SEED,
    )
    assert request.temperature == 0.42


def test_generated_config_can_change_mode_without_stale_overrides() -> None:
    """Editing only `mode` in show-config selects the new portfolio completely."""
    example = AnnalogConfig.example_dict()
    example["input_smiles"] = SEED
    example["mode"] = "close"
    close = AnnalogConfig(**example)
    close_request = AnnalogWorkflow(close)._build_request(
        resolve_generation(close), 0, SEED
    )

    example["mode"] = "exploratory"
    exploratory = AnnalogConfig(**example)
    exploratory_request = AnnalogWorkflow(exploratory)._build_request(
        resolve_generation(exploratory), 0, SEED
    )

    assert close_request.profile_name == "bfbeam_p90"
    assert close_request.method == "BF-beam"
    assert close_request.prefix > 0
    assert exploratory_request.profile_name == "samp_t15_var"
    assert exploratory_request.method == "sampling"
    assert exploratory_request.prefix == 0


def test_removed_level_and_similarity_fields_fail_validation() -> None:
    """Obsolete public fields fail loudly rather than being silently ignored."""
    with pytest.raises(ValueError, match="diversity_level"):
        AnnalogConfig(input_smiles=SEED, diversity_level=3)
    with pytest.raises(ValueError, match="similarity"):
        AnnalogConfig(input_smiles=SEED, similarity={"fingerprint": "ecfp4"})


@pytest.mark.parametrize(
    ("generation", "expected_prefix"),
    [
        ({"prefix": 5}, 5),
        ({"prefix": "CC1="}, "CC1="),
        ({"prefix": ""}, 0),
    ],
)
def test_explicit_prefix_branches_override_a_distinct_profile(
    generation: dict[str, object], expected_prefix: int | str
) -> None:
    """Positive, literal, and empty prefix values cannot fall through silently."""
    from dataclasses import replace

    workflow, config = _workflow(mode="close", generation=generation)
    base = resolve_generation(config)
    profile = replace(get_portfolio("close")[0], prefix_fraction=0.2)
    request = workflow._profile_request(
        profile,
        base,
        width=123,
        round_index=0,
        seed_smiles=SEED,
    )
    assert request.prefix == expected_prefix


def test_explicit_loop_override_beats_a_distinct_profile_loop() -> None:
    """An explicit recursion depth wins over the current portfolio profile."""
    from dataclasses import replace

    workflow, config = _workflow(mode="close", generation={"loops": 7})
    request = workflow._profile_request(
        replace(get_portfolio("close")[0], loops=3),
        resolve_generation(config),
        width=123,
        round_index=0,
        seed_smiles=SEED,
    )
    assert request.loops == 7
