"""Tests for structural reporting and closeness-scoring budgets."""

from __future__ import annotations

import pytest
from rdkit import Chem

from cadd_ml.analogs import closeness as closeness_module
from cadd_ml.analogs import mapped_closeness
from cadd_ml.analogs.closeness import (
    UNAVAILABLE,
    ClosenessProfile,
    ClosenessScorer,
    ring_descriptors,
    score_many,
    score_pair,
)
from cadd_ml.analogs.config import ClosenessSettings


def _mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"unparseable test SMILES: {smiles}"
    return mol


@pytest.mark.parametrize(
    ("smiles", "expected_systems"),
    [
        ("CC(=O)Nc1ccccc1", 1),
        ("CC(=O)Nc1ccc2ccccc2n1", 1),
        ("CC(=O)Nc1ccc(C2CC2)cc1", 2),
        ("CC(=O)Nc1ccc(-c2ccccc2)cc1", 2),
        ("CC(=O)NC1CC2CCC1C2", 1),
        ("CCCCN(C)C(C)=O", 0),
    ],
)
def test_ring_systems_counted_over_bonds(smiles: str, expected_systems: int) -> None:
    """Ring systems are bond-connected components, not atom-connected ones."""
    assert ring_descriptors(_mol(smiles)).systems == expected_systems


def test_budget_exhaustion_reports_unavailable() -> None:
    """A spent budget yields an explicit unavailable verdict, never a pass."""
    scorer = ClosenessScorer(
        ClosenessSettings(enforce=True, max_total_seconds=1e-9),
        target_category="close",
    )
    parent, child = _mol("CC(=O)Nc1ccccc1"), _mol("CC(=O)Nc1ccc(F)cc1")
    first = scorer.evaluate("seed-1", parent, child)
    second = scorer.evaluate("seed-1", parent, _mol("CC(=O)Nc1ccc(Cl)cc1"))
    assert first.category == "close"
    assert second.category == UNAVAILABLE
    assert second.veto_reason == "check_unavailable"
    assert scorer.metrics["closeness_budget_exhausted"] is True


def test_parallel_prefetch_checks_budget_between_worker_waves(monkeypatch) -> None:
    """A budget cannot wait until the entire input batch has completed.

    With two workers and a seven-molecule input, a 1 s wall budget permits
    three 0.4 s waves (six molecules) and stops before the seventh. Each profile
    reports 0.6 s of MCS time, so summed MCS time crosses 1 s after the *first*
    wave. The test therefore fails if enforcement accidentally switches from
    wall time to aggregate worker time.
    """
    import cadd_ml.analogs.closeness as module

    calls = []

    def fake_score_pair(seed_mol, mol, settings, seed_rings=None):
        calls.append(Chem.MolToSmiles(mol))
        return ClosenessProfile(
            category="close",
            mcs_evaluated=True,
            mcs_seconds=0.6,
        )

    times = iter([0.0, 0.4, 0.4, 0.8, 0.8, 1.2])
    monkeypatch.setattr(module, "score_pair", fake_score_pair)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))

    scorer = ClosenessScorer(
        ClosenessSettings(max_total_seconds=1.0),
        target_category="close",
        enforce=True,
    )
    seed = _mol("c1ccccc1")
    mols = [
        _mol(s) for s in ("CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC", "CCCCCCCC")
    ]
    scored = scorer.prefetch("seed-1", seed, mols, max_workers=2)

    assert scored == 6
    assert len(calls) == 6
    assert scorer.metrics == {
        "closeness_mcs_calls": 6,
        "closeness_scoring_wall_seconds": 1.2,
        "closeness_mcs_sum_seconds": 3.6,
        "closeness_mcs_timeouts": 0,
        "closeness_budget_exhausted": True,
    }
    # The unsubmitted fifth molecule is explicitly unavailable; evaluate must
    # not evade the exhausted budget and call score_pair itself.
    outcome = scorer.evaluate("seed-1", seed, mols[-1])
    assert outcome.category == UNAVAILABLE
    assert outcome.veto_reason == "check_unavailable"
    assert len(calls) == 6


def test_serial_and_prefetch_paths_report_the_same_units(monkeypatch) -> None:
    """Wall time and summed per-call MCS time remain separate on serial scoring."""
    import cadd_ml.analogs.closeness as module

    def fake_score_pair(seed_mol, mol, settings, seed_rings=None):
        return ClosenessProfile(
            category="close",
            mcs_evaluated=True,
            mcs_seconds=0.1,
        )

    times = iter([10.0, 10.25])
    monkeypatch.setattr(module, "score_pair", fake_score_pair)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    scorer = ClosenessScorer(
        ClosenessSettings(max_total_seconds=5.0),
        target_category="close",
    )
    scorer.evaluate("seed-1", _mol("c1ccccc1"), _mol("Fc1ccccc1"))

    metrics = scorer.metrics
    assert metrics["closeness_scoring_wall_seconds"] == 0.25
    assert metrics["closeness_mcs_sum_seconds"] == 0.1
    assert metrics["closeness_mcs_calls"] == 1


def test_cached_profile_is_not_counted_twice(monkeypatch) -> None:
    """The sequential funnel consumes prefetched results without re-accounting them."""
    import cadd_ml.analogs.closeness as module

    def fake_score_pair(seed_mol, mol, settings, seed_rings=None):
        return ClosenessProfile(category="close", mcs_evaluated=True, mcs_seconds=0.2)

    times = iter([0.0, 0.3])
    monkeypatch.setattr(module, "score_pair", fake_score_pair)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    scorer = ClosenessScorer(
        ClosenessSettings(max_total_seconds=5.0),
        target_category="close",
    )
    seed, mol = _mol("c1ccccc1"), _mol("Fc1ccccc1")
    scorer.prefetch("seed-1", seed, [mol], max_workers=1)
    before = dict(scorer.metrics)
    scorer.evaluate("seed-1", seed, mol)
    assert scorer.metrics == before


def test_acyclic_pair_does_not_invent_a_ring_system_replacement() -> None:
    """Two empty Murcko scaffolds mean no rings, not different ring systems."""
    profile = score_pair(_mol("CCCCCl"), _mol("CCCCBr"), ClosenessSettings())
    assert profile.ring_topology_same is True
    assert profile.ring_system_replaced is False
    assert profile.category != "exploratory"


def test_acyclic_single_atom_extension_can_be_close() -> None:
    """A one-carbon extension can remain close for an acyclic seed."""
    profile = score_pair(_mol("CCCO"), _mol("CCCCO"), ClosenessSettings())
    assert profile.category == "close"


def test_fractional_mcs_timeout_is_rejected_not_rounded_up() -> None:
    """The advertised per-pair maximum must be representable by RDKit."""
    with pytest.raises(ValueError, match="mcs_timeout_seconds"):
        ClosenessSettings(mcs_timeout_seconds=0.5)
    assert ClosenessSettings(mcs_timeout_seconds=2).mcs_timeout_seconds == 2


def test_score_many_matches_individual_scoring() -> None:
    """Caching the seed across a batch preserves each pair's verdict."""
    seed = _mol("CC(=O)Nc1ccccc1")
    pairs = [(seed, _mol(child)) for child in ("CC(=O)Nc1ccc(F)cc1", "CC(=O)Nc1ccccn1")]
    settings = ClosenessSettings()
    batched = score_many(pairs, settings)
    individual = [score_pair(parent, child, settings) for parent, child in pairs]
    assert [(item.category, item.transformation_types) for item in batched] == [
        (item.category, item.transformation_types) for item in individual
    ]


def test_completed_identical_mapping_reports_zero_edits() -> None:
    """Report measured zero edits even when identical inputs require no search."""
    seed = _mol("CC(=O)Nc1ccccc1")
    columns = score_pair(seed, seed, ClosenessSettings()).to_columns()
    assert columns["mcs_evaluated"] is False
    assert columns["atoms_added"] == 0
    assert columns["atoms_substituted"] == 0
    assert columns["f_parent_retained"] == 1.0


# --------------------------------------------------------------------------- #
# Tied MCS embeddings on symmetric molecules
# --------------------------------------------------------------------------- #


def _edits(**overrides) -> mapped_closeness.MappedEdits:
    """A neutral mapped-evidence record with overridable fields."""
    base = {
        "regions": 1,
        "ring_replacements": 0,
        "acyclic_growth": 0,
        "decoration": False,
        "local_growth": False,
        "category_floor": 2,
        "types": ("core_or_major_ring_edit",),
        "retained": 5,
    }
    base.update(overrides)
    return mapped_closeness.MappedEdits(**base)


def _patched_analyze(monkeypatch: pytest.MonkeyPatch, records: dict) -> None:
    """Return canned evidence per tied correspondence."""
    monkeypatch.setattr(
        mapped_closeness, "analyze", lambda p, c, m: records[tuple(sorted(m.items()))]
    )


def test_tie_with_descriptive_only_evidence_differs_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symmetric embeddings may relabel evidence without changing the verdict.

    Equally ranked MCS embeddings of a symmetric molecule can report the
    same chemical edit differently -- for instance as a peripheral fragment
    edit under one embedding and a small decoration under another. As long
    as every classification- and veto-relevant quantity stays equal, the
    deterministically smallest mapping stands instead of failing the pair.
    """
    parent, child = _mol("c1ccccc1"), _mol("Cc1ccccc1")
    chosen = ((0, 0), (1, 1))
    other = ((0, 1), (1, 0))
    _patched_analyze(monkeypatch, {
        chosen: _edits(types=("local_element_substitution",)),
        other: _edits(types=("local_element_substitution", "peripheral_fragment_edit")),
    })
    closeness_module._verify_tied_correspondences(
        parent, child, chosen, {chosen, other}, ClosenessSettings(), 6, 7
    )


@pytest.mark.parametrize(
    ("chosen_edits", "other_edits"),
    [
        (_edits(), _edits(category_floor=1)),
        (_edits(), _edits(regions=4)),
        (_edits(), _edits(acyclic_growth=9)),
        (_edits(), _edits(ring_replacements=3)),
        # Low retention vetoes the plain mapping; decoration skips the
        # retention veto, so the two mappings disagree.
        (_edits(retained=2), _edits(decoration=True, retained=2)),
    ],
)
def test_tie_with_divergent_verdict_fails_closed(
    monkeypatch: pytest.MonkeyPatch, chosen_edits, other_edits
) -> None:
    """A tie that changes category or veto outcome stays fail-closed.

    The category floor moves the category; regions, acyclic growth and ring
    replacements exceed the exploratory caps for the reference molecule, and
    decoration flips the retention veto. Each is a real verdict change, so
    the ambiguity must reject the pair rather than pick a mapping.
    """
    parent, child = _mol("c1ccccc1"), _mol("Cc1ccccc1")
    chosen = ((0, 0), (1, 1))
    other = ((0, 1), (1, 0))
    _patched_analyze(monkeypatch, {chosen: chosen_edits, other: other_edits})
    with pytest.raises(ValueError, match="disagree"):
        closeness_module._verify_tied_correspondences(
            parent, child, chosen, {chosen, other}, ClosenessSettings(), 6, 7
        )


def test_score_driven_tie_compares_lomap_categories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under lomap_hybrid, a tie is accepted only if the score bands agree.

    The evidence (floor one, no decoration or peripheral ring edit) is
    score-sensitive, so tied embeddings are compared through their actual
    LOMAP scores: different categories fail closed, the same category is
    accepted.
    """
    pytest.importorskip("lomap")
    pytest.importorskip("gufe")
    parent, child = _mol("c1ccccc1"), _mol("Cc1ccccc1")
    chosen = ((0, 0), (1, 1))
    other = ((0, 1), (1, 0))
    edits = _edits(category_floor=1, types=("local_element_substitution",))
    _patched_analyze(monkeypatch, {chosen: edits, other: edits})
    settings = ClosenessSettings(strategy="lomap_hybrid")

    scores = iter([0.9, 0.1])
    monkeypatch.setattr(mapped_closeness, "standard_score", lambda *a: next(scores))
    with pytest.raises(ValueError, match="disagree"):
        closeness_module._verify_tied_correspondences(
            parent, child, chosen, {chosen, other}, settings, 6, 7
        )

    same_band = iter([0.9, 0.75])
    monkeypatch.setattr(mapped_closeness, "standard_score", lambda *a: next(same_band))
    closeness_module._verify_tied_correspondences(
        parent, child, chosen, {chosen, other}, settings, 6, 7
    )


def test_score_independent_tie_never_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Floor-two evidence is score-independent; a tie must not invoke LOMAP."""
    monkeypatch.setattr(
        mapped_closeness,
        "standard_score",
        lambda *a: pytest.fail("score-independent tie must not call LOMAP"),
    )
    parent, child = _mol("c1ccccc1"), _mol("Cc1ccccc1")
    chosen = ((0, 0), (1, 1))
    other = ((0, 1), (1, 0))
    _patched_analyze(monkeypatch, {
        chosen: _edits(),
        other: _edits(regions=2, acyclic_growth=1),
    })
    settings = ClosenessSettings(strategy="lomap_hybrid")
    closeness_module._verify_tied_correspondences(
        parent, child, chosen, {chosen, other}, settings, 6, 7
    )


def test_symmetric_pair_scores_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: a symmetric analogue pair scores without failing closed.

    The pair yields several equally ranked MCS embeddings, so the tie
    verification must run. Whatever the embeddings relabel, the reported
    verdict has to be a real category -- never ``unavailable`` -- and has
    to be stable across repeated calls in both argument orders.
    """
    calls = []
    original = closeness_module._tie_verdict

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(closeness_module, "_tie_verdict", counted)
    seed = _mol("COc1ccc(Cl)c(Cl)c1")
    analogue = _mol("O=C(N)c1ccc(Cl)cc1Cl")
    settings = ClosenessSettings()

    first = score_pair(seed, analogue, settings)
    second = score_pair(seed, analogue, settings)
    reversed_order = score_pair(analogue, seed, settings)

    assert calls, "the pair must exercise the tied-embedding verification"
    assert first.category != UNAVAILABLE, first.detail
    assert first.category == second.category == "exploratory"
    assert first.detail == second.detail == ""
    assert first.transformation_types == second.transformation_types
    # Both argument orders agree; the reversed call reuses the seed cache
    # only within one scorer, so this asserts the mapping choice itself.
    assert reversed_order.category == first.category
