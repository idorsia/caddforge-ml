"""Regression contracts for ANNalog's mapped gate and validation candidate."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from rdkit import Chem

from cadd_ml.analogs import closeness, mapped_closeness
from cadd_ml.analogs.config import ClosenessSettings


def mol(smiles: str) -> Chem.Mol:
    result = Chem.MolFromSmiles(smiles)
    assert result is not None
    return result


@pytest.fixture
def settings() -> ClosenessSettings:
    return ClosenessSettings(strategy="mapped")


def test_exact_match_and_report_only(settings: ClosenessSettings) -> None:
    parent, child = mol("CC(=O)Nc1ccccc1"), mol("CC(=O)Nc1ccc(F)cc1")
    for mode in closeness.CATEGORIES:
        scorer = closeness.ClosenessScorer(settings, mode)
        outcome = scorer.evaluate("seed", parent, child)
        assert outcome.category == "close"
        assert outcome.veto_reason == (None if mode == "close" else "closeness_category")
    scorer = closeness.ClosenessScorer(settings, "exploratory", enforce=False)
    assert scorer.evaluate("seed", parent, child).veto_reason is None


def test_no_second_mcs_and_canonical_order(
    settings: ClosenessSettings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent, child = mol("Clc1ccc(OC)cc1"), mol("COc1ccc(Br)cc1")
    find_mcs = closeness.rdFMCS.FindMCS
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return find_mcs(*args, **kwargs)

    monkeypatch.setattr(closeness.rdFMCS, "FindMCS", counted)
    first = closeness.score_pair(parent, child, settings)
    assert len(calls) == 1
    order = list(reversed(range(child.GetNumAtoms())))
    for original, modified in (
        (parent, Chem.RenumberAtoms(child, order)),
        (parent, mol("BrC1=CC=C(OC)C=C1")),
        (child, parent),
    ):
        result = closeness.score_pair(original, modified, settings)
        assert result.category == first.category == "close"
        assert result.transformation_types == first.transformation_types
    assert len(calls) == 4


@pytest.mark.parametrize("canceled", [True, False])
def test_missing_mapping(
    settings: ClosenessSettings, monkeypatch: pytest.MonkeyPatch, canceled: bool,
) -> None:
    monkeypatch.setattr(closeness.rdFMCS, "FindMCS", lambda *args, **kwargs: SimpleNamespace(
        canceled=canceled, numAtoms=0, smartsString="",
    ))
    parent, child = mol("Oc1ccccc1"), mol("Fc1ccccc1")
    outcome = closeness.ClosenessScorer(settings, "exploratory").evaluate("s", parent, child)
    assert outcome.category == closeness.UNAVAILABLE
    assert outcome.veto_reason == "check_unavailable"
    assert outcome.columns["f_parent_retained"] == ""
    assert outcome.columns["closeness_detail"]


def test_nondestructive_report(settings: ClosenessSettings) -> None:
    parent, child = mol("c1ccccc1"), mol("CCCCCCCCCCCCCCCc1ccccc1")
    enforced = closeness.ClosenessScorer(settings, "exploratory").evaluate("s", parent, child)
    reported = closeness.ClosenessScorer(settings, "exploratory", enforce=False).evaluate(
        "s", parent, child,
    )
    assert enforced.veto_reason == "closeness_exceeds_cap"
    assert reported.veto_reason is None
    assert reported.columns["closeness_eligibility_reason"] == enforced.veto_reason
    assert json.loads(json.dumps(reported.columns))["edit_regions"] == 1


@pytest.mark.parametrize("kwargs", [
    {"strategy": "auto"},
    {"strategy": "legacy"},
    {"close_max_sites": 2},
    {"lomap_close_min": 1.01},
    {"lomap_close_min": .2},
    {"max_parent_deleted_fraction": -.1},
    {"max_added_atoms": -1},
    {"something_unknown": True},
    {"close_limits": {"min_parent_retained": .1, "min_child_retained": .1,
                      "max_regions": 5, "max_acyclic_growth": 8,
                      "max_ring_replacements": 3}},
])
def test_invalid_configuration(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        ClosenessSettings(**kwargs)


def test_optional_dependency_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise ImportError("test missing LOMAP")

    monkeypatch.setattr(mapped_closeness, "lomap_bindings", missing)
    with pytest.raises(ValidationError, match="requires importable LOMAP and GUFE"):
        ClosenessSettings(strategy="lomap_hybrid")


def test_standard_lomap_mapping_symmetry() -> None:
    pytest.importorskip("lomap")
    pytest.importorskip("gufe")
    settings = ClosenessSettings(strategy="lomap_hybrid")
    parent, child = mol("Oc1ccc(F)cc1"), mol("Oc1ccc(Cl)cc1")
    first = closeness.score_pair(parent, child, settings)
    reverse = closeness.score_pair(child, parent, settings)
    assert first.category == reverse.category == "close", first.detail
    assert first.lomap_score is not None
    assert first.lomap_score == reverse.lomap_score


@pytest.mark.skipif(
    os.environ.get("ANNALOG_VALIDATE_REVISED") != "1",
    reason="Run frozen-label acceptance checks in the CPU-01 validation job",
)
def test_frozen_reference_acceptance_targets() -> None:
    path = Path(__file__).resolve().parents[1] / "benchmarks/annalog-gating/reference.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({row["pair_id"] for row in rows}) == 179
    assert sum(row["split"] == "holdout" for row in rows) == 56
    assert sum(row["expected_eligibility"] == "false" for row in rows) == 5
    strategy = ClosenessSettings()
    assert strategy.strategy == "mapped"
    errors: list[str] = []
    holdout_errors: list[str] = []
    mandatory_errors: list[str] = []
    unsafe_ids: list[str] = []
    for row in rows:
        parent, child = mol(row["parent_smiles"]), mol(row["child_smiles"])
        assert Chem.MolToSmiles(parent, isomericSmiles=True) == row["parent_smiles"]
        assert Chem.MolToSmiles(child, isomericSmiles=True) == row["child_smiles"]
        profile = closeness.score_pair(parent, child, strategy)
        permutation = list(reversed(range(child.GetNumAtoms())))
        equivalent = mol(Chem.MolToSmiles(
            child, rootedAtAtom=permutation[0], canonical=False, isomericSmiles=True,
        ))
        for representation in (Chem.RenumberAtoms(child, permutation), equivalent):
            repeated = closeness.score_pair(parent, representation, strategy)
            assert (
                repeated.category, repeated.transformation_types, repeated.eligibility_reason
            ) == (
                profile.category, profile.transformation_types, profile.eligibility_reason
            ), row["pair_id"]
        eligible = profile.category != "unavailable" and profile.eligibility_reason is None
        if row["expected_eligibility"] == "false":
            if eligible:
                unsafe_ids.append(row["pair_id"])
            continue
        expected = {row["expected_category"], row["allowed_alternative_category"]}
        if not eligible or profile.category not in expected:
            errors.append(f"{row['pair_id']} / {profile.category} / {profile.detail}")
            if not row["allowed_alternative_category"]:
                mandatory_errors.append(errors[-1])
            if row["split"] == "holdout":
                holdout_errors.append(row["pair_id"])
    assert not unsafe_ids, unsafe_ids
    assert not mandatory_errors, mandatory_errors
    assert len(holdout_errors) <= .1 * sum(row["split"] == "holdout" for row in rows), holdout_errors
    assert len(errors) <= .05 * len(rows), errors


def test_funnel_preserves_eligibility_veto(settings: ClosenessSettings) -> None:
    from cadd_ml.analogs.config import AnnalogConfig
    from cadd_ml.analogs.generation import GeneratedSmiles
    from cadd_ml.analogs.postprocess import AcceptanceFunnel, build_seed
    from cadd_ml.analogs.presets import resolve_filters

    smiles = "c1ccccc1"
    config = AnnalogConfig(
        input_smiles=smiles, mode="exploratory", size={"enforce": False},
        checks={"enabled": False}, physchem={"enabled": False},
        closeness=settings,
    )
    funnel = AcceptanceFunnel(
        config, filters=resolve_filters(config),
        closeness=closeness.ClosenessScorer(settings, "exploratory"),
        compute_physchem=False,
    )
    seed = build_seed("seed-1", smiles, funnel.dedup)
    result = funnel.process(
        seed, GeneratedSmiles("CCCCCCCCCCCCCCCc1ccccc1", -1.0),
        round_index=0, round_seed=None, generation_profile="fixture",
    )
    assert result.rejected is not None
    assert result.rejected.reason == "closeness_exceeds_cap"


def test_drawn_formal_charge_stays_visible(settings: ClosenessSettings) -> None:
    parent = mol("COc1ccc(CCN(C)C)cc1")
    child = mol("COc1ccc(CC[NH+](C)C)cc1")
    profile = closeness.score_pair(parent, child, settings)
    assert profile.category == "exploratory", profile.detail
    assert profile.net_charge_change == 1
    assert profile.eligibility_reason is None
    assert profile.f_parent_retained == profile.f_child_retained == 1


def test_local_stereo_and_tautomer_are_preserved(settings: ClosenessSettings) -> None:
    parent = mol("COc1ccc([C@H](F)CO)cc1")
    child = mol("COc1ccc([C@@H](F)CO)cc1")
    profile = closeness.score_pair(parent, child, settings)
    assert profile.category == "balanced", profile.detail
    assert "stereo_or_local_charge_edit" in profile.transformation_types
    lactam, lactim = mol("O=c1cccc[nH]1"), mol("Oc1ccccn1")
    assert mapped_closeness.normalized_mol(lactam)[0] != mapped_closeness.normalized_mol(lactim)[0]


@pytest.mark.parametrize(("score", "veto"), [
    (0.0, "closeness_lomap_zero_score"),
    (0.2, None),
])
def test_fep_gate_uses_score_eligibility(monkeypatch, score, veto) -> None:
    monkeypatch.setattr(mapped_closeness, "lomap_bindings", lambda: ())
    monkeypatch.setattr(mapped_closeness, "standard_score", lambda *_: score)
    parent, child = mol("c1ccccc1"), mol("CCCCCCCCCCCCCCCc1ccccc1")
    settings = ClosenessSettings(strategy="lomap")
    scorer = closeness.ClosenessScorer(settings, "exploratory")
    assert scorer.evaluate("seed", parent, child).veto_reason == veto
    mapped = closeness.ClosenessScorer(ClosenessSettings(), "exploratory")
    assert mapped.evaluate("seed", parent, child).veto_reason == "closeness_exceeds_cap"
    report = closeness.ClosenessScorer(settings, "exploratory", enforce=False)
    assert report.evaluate("seed", parent, child).veto_reason is None
