"""Tests for eligibility filtering before parallel closeness prefetch."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from rdkit import Chem

from cadd_ml.analogs import postprocess
from cadd_ml.analogs.closeness import ClosenessOutcome
from cadd_ml.analogs.config import AnnalogConfig
from cadd_ml.analogs.dedup import DedupKeyBuilder
from cadd_ml.analogs.generation import GeneratedSmiles
from cadd_ml.analogs.physchem import MpoScorer
from cadd_ml.analogs.postprocess import AcceptanceFunnel, build_seed
from cadd_ml.analogs.presets import resolve_filters


class RecordingCloseness:
    """Minimal scorer recording the molecules submitted to prefetch."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def prefetch(self, seed_id, seed_mol, mols, max_workers=1) -> int:
        self.batches.append([Chem.MolToSmiles(mol) for mol in mols])
        return len(mols)

    def evaluate(self, seed_id, seed_mol, mol) -> ClosenessOutcome:
        return ClosenessOutcome(
            columns={"closeness_category": "close"},
            category="close",
        )


def _candidate(smiles: str) -> GeneratedSmiles:
    return GeneratedSmiles(smiles, -1.0)


def test_prefetch_reuses_preparation_and_scores_only_eligible_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalids, echoes, duplicates and size artifacts never reach the MCS pool.

    The funnel still performs its authoritative sequential pass afterwards;
    prefetch is a read-only eligibility preview and must not alter rejection
    counts or ordering.
    """
    parse = Mock(wraps=postprocess.parse_smiles)
    descriptors = Mock(wraps=postprocess.compute_descriptors)
    seed_smiles = "CC(=O)Nc1ccccc1"
    config = AnnalogConfig(
        input_smiles=seed_smiles,
        mode="close",
        checks={"enabled": False},
        physchem={"hard_limits": {"mw": {"max": 160}}, "properties": {}},
    )
    dedup = DedupKeyBuilder("tautomer")
    seed = build_seed("seed-1", seed_smiles, dedup)
    monkeypatch.setattr(postprocess, "parse_smiles", parse)
    monkeypatch.setattr(postprocess, "compute_descriptors", descriptors)
    scorer = RecordingCloseness()
    funnel = AcceptanceFunnel(
        config,
        filters=resolve_filters(config),
        closeness=scorer,
        scorer=MpoScorer(config.physchem, pass_threshold=0.0),
        dedup=dedup,
    )
    candidates = [
        _candidate(seed_smiles),  # seed echo
        _candidate("not_a_smiles(("),  # invalid
        _candidate("CC(=O)Nc1ccc(F)cc1"),  # eligible
        _candidate("Fc1ccc(NC(C)=O)cc1"),  # same canonical molecule
        _candidate("Oc1ccccn1"),  # eligible tautomer
        _candidate("O=c1cccc[nH]1"),  # same tautomer identity
        _candidate("CC(=O)Nc1ccc(Br)cc1"),  # fails molecular weight limit
        _candidate("CCCCCCCCCCCCCCCC"),  # outside size window
    ]

    assert funnel.prefetch_closeness(seed, candidates, max_workers=4) == 2
    assert scorer.batches == [["CC(=O)Nc1ccc(F)cc1", "Oc1ccccn1"]]

    outcomes = [
        funnel.process(seed, candidate, round_index=0, round_seed=42)
        for candidate in candidates
    ]
    assert [outcome.accepted.generated_smiles for outcome in outcomes if outcome.accepted] == scorer.batches[0]
    assert [outcome.rejected.reason for outcome in outcomes if outcome.rejected] == [
        "input_echo", "invalid", "duplicate", "duplicate", "hard_limit", "size_window",
    ]
    assert parse.call_count == len(candidates)
    assert descriptors.call_count == 3


def test_prefetch_skips_a_candidate_processed_in_an_earlier_round() -> None:
    """The read-only preview consults authoritative current-seed state."""
    seed_smiles = "CC(=O)Nc1ccccc1"
    candidate = _candidate("CC(=O)Nc1ccc(F)cc1")
    config = AnnalogConfig(
        input_smiles=seed_smiles,
        mode="close",
        checks={"enabled": False},
        physchem={"enabled": False},
    )
    dedup = DedupKeyBuilder("tautomer")
    seed = build_seed("seed-1", seed_smiles, dedup)
    scorer = RecordingCloseness()
    funnel = AcceptanceFunnel(
        config,
        filters=resolve_filters(config),
        closeness=scorer,
        compute_physchem=False,
        dedup=dedup,
    )

    assert funnel.prefetch_closeness(seed, [candidate], max_workers=1) == 1
    outcome = funnel.process(seed, candidate, round_index=0, round_seed=42)
    assert outcome.accepted is not None
    assert funnel.prefetch_closeness(seed, [candidate], max_workers=1) == 0
