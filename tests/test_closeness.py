"""Tests for structural reporting and closeness-scoring budgets."""

from __future__ import annotations

import pytest
from rdkit import Chem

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
