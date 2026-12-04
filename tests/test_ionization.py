"""Tests for deterministic Dimorphite-DL charge prediction."""

from __future__ import annotations

import pytest
from types import SimpleNamespace
from rdkit import Chem

from cadd_ml.analogs import ionization
from cadd_ml.analogs.ionization import (
    IonizationPredictionError,
    predict_ionization,
    predict_net_charge,
)


def _mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return mol


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("CC(=O)O", -1),
        ("CC(=O)[O-]", -1),
        ("CC(=O)OC", 0),
        ("CC(=O)NC", 0),
        ("CCNC", 1),
        ("NCC(=O)O", 0),
        ("C[N+](C)(C)C", 1),
    ],
)
def test_dominant_charge_at_ph_7_4(smiles: str, expected: int) -> None:
    """Representative states produce one pinned dominant charge."""
    assert predict_net_charge(_mol(smiles)) == expected


def test_drawn_and_predicted_charge_are_separate() -> None:
    """A neutral drawing does not force a neutral prediction."""
    acid = predict_ionization(_mol("CC(=O)O"))
    assert acid.formal_charge == 0
    assert acid.net_charge == -1
    assert acid.differs_from_drawn is True
    assert acid.engine_version
    assert acid.state_smiles


def test_motivating_comparisons_use_predicted_not_drawn_charge() -> None:
    """The three comparisons that drawn formal charges get backwards."""
    acid = predict_net_charge(_mol("CC(=O)O"))
    anion = predict_net_charge(_mol("CC(=O)[O-]"))
    ester = predict_net_charge(_mol("CC(=O)OC"))
    amide = predict_net_charge(_mol("CC(=O)NC"))
    amine = predict_net_charge(_mol("CCNC"))
    assert acid == anion
    assert acid != ester
    assert amide != amine


def _fake_engine(monkeypatch, fake, *, fallback=False):
    def protonator(**kwargs):
        return SimpleNamespace(
            to_list=lambda: fake(kwargs.pop("smiles_input")[0], **kwargs),
            stats=SimpleNamespace(fallback_used=int(fallback)),
        )

    monkeypatch.setattr("dimorphite_dl.protonate.run.Protonate", protonator)


def test_engine_fallback_does_not_become_a_prediction(monkeypatch) -> None:
    _fake_engine(monkeypatch, lambda smiles, **options: [smiles], fallback=True)
    ionization._predict_smiles.cache_clear()
    try:
        with pytest.raises(IonizationPredictionError, match="prediction failed"):
            predict_net_charge(_mol("CC(=O)O"))
    finally:
        ionization._predict_smiles.cache_clear()


def test_engine_call_is_pinned_to_one_ph_and_zero_precision(monkeypatch) -> None:
    """The library's broad default window must never leak into classification."""
    seen = {}

    def fake(smiles, **kwargs):
        seen.update(kwargs)
        return [smiles]

    _fake_engine(monkeypatch, fake)
    ionization._predict_smiles.cache_clear()
    try:
        predict_net_charge(_mol("CCO"))
    finally:
        ionization._predict_smiles.cache_clear()
    assert seen["ph_min"] == seen["ph_max"] == 7.4
    assert seen["precision"] == 0.0
    assert seen["validate_output"] is True


def test_different_charge_variants_fail_instead_of_picking_first(monkeypatch) -> None:
    """Ambiguous engine output cannot become order-dependent classification."""
    _fake_engine(
        monkeypatch,
        lambda *args, **kwargs: ["CCN", "CC[NH3+]"],
    )
    ionization._predict_smiles.cache_clear()
    try:
        with pytest.raises(IonizationPredictionError, match="different net charges"):
            predict_net_charge(_mol("CCN"))
    finally:
        ionization._predict_smiles.cache_clear()


def test_no_parseable_state_fails_explicitly(monkeypatch) -> None:
    """An engine failure never silently falls back to another algorithm."""
    _fake_engine(
        monkeypatch,
        lambda *args, **kwargs: ["not_a_smiles(("],
    )
    ionization._predict_smiles.cache_clear()
    try:
        with pytest.raises(IonizationPredictionError, match="no parseable state"):
            predict_net_charge(_mol("CCO"))
    finally:
        ionization._predict_smiles.cache_clear()


def test_predictions_are_cached(monkeypatch) -> None:
    """Repeated molecules call Dimorphite-DL only once."""
    calls = 0

    def fake(smiles, **kwargs):
        nonlocal calls
        calls += 1
        return [smiles]

    _fake_engine(monkeypatch, fake)
    ionization._predict_smiles.cache_clear()
    try:
        mol = _mol("CCO")
        predict_net_charge(mol)
        predict_net_charge(mol)
    finally:
        ionization._predict_smiles.cache_clear()
    assert calls == 1


def test_null_molecule_fails_explicitly() -> None:
    """A missing molecule is not invented as neutral."""
    with pytest.raises(IonizationPredictionError, match="null molecule"):
        predict_net_charge(None)
