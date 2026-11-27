"""Tests for molecular identity keys used in deduplication.

A canonical SMILES identifies a *drawing*, not a compound. These tests pin the
cases where the two differ, because every reported "unique molecules" count and
the convergence loop that decides whether to run another round depend on the
distinction.
"""

from __future__ import annotations

import pytest
from rdkit import Chem

from cadd_ml.analogs.config import AnnalogConfig
from cadd_ml.analogs.dedup import DedupKeyBuilder
from cadd_ml.analogs.postprocess import build_seed


def _mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return mol


#: (name, two drawings of one compound)
TAUTOMER_PAIRS = [
    ("hydroxypyridine_pyridone", "Oc1ccccn1", "O=c1cccc[nH]1"),
    ("keto_enol_acetylacetone", "CC(=O)CC(C)=O", "CC(O)=CC(C)=O"),
    ("amide_imidic_acid", "CC(N)=O", "CC(=N)O"),
]

#: (name, two drawn charge states of one species)
CHARGE_PAIRS = [
    ("acetic_acid", "CC(=O)O", "CC(=O)[O-]"),
    ("benzoic_acid", "OC(=O)c1ccccc1", "[O-]C(=O)c1ccccc1"),
]


@pytest.mark.parametrize(
    ("name", "left", "right"), TAUTOMER_PAIRS, ids=[c[0] for c in TAUTOMER_PAIRS]
)
def test_tautomers_share_an_identity(name: str, left: str, right: str) -> None:
    """Two tautomers of one compound get one key."""
    plain = DedupKeyBuilder("canonical")
    assert plain.key(_mol(left)) != plain.key(_mol(right)), (
        f"{name}: the pair is not distinguishable by canonical SMILES, "
        "so it cannot demonstrate anything"
    )
    builder = DedupKeyBuilder("tautomer")
    assert builder.key(_mol(left)) == builder.key(_mol(right)), name


@pytest.mark.parametrize(
    ("name", "left", "right"), CHARGE_PAIRS, ids=[c[0] for c in CHARGE_PAIRS]
)
def test_charge_states_share_an_identity_when_uncharging(
    name: str, left: str, right: str
) -> None:
    """Drawn charge states merge only at the tautomer_uncharged level."""
    tautomer = DedupKeyBuilder("tautomer")
    assert tautomer.key(_mol(left)) != tautomer.key(_mol(right)), name

    builder = DedupKeyBuilder("tautomer_uncharged")
    assert builder.key(_mol(left)) == builder.key(_mol(right)), name


def test_different_compounds_never_merge() -> None:
    """Normalisation must not collapse genuinely different molecules.

    Over-merging silently deletes results, which is worse than the duplicate it
    would have removed.
    """
    distinct = [
        "CC(=O)Nc1ccccc1",
        "CC(=O)Nc1ccc(F)cc1",
        "CC(=O)Nc1ccc(Cl)cc1",
        "CC(=O)Nc1ccc(C)cc1",
        "CC(=O)Nc1ccc(OC)cc1",
        "CC(=O)Nc1ccccn1",
    ]
    for level in ("canonical", "tautomer", "tautomer_uncharged"):
        builder = DedupKeyBuilder(level)
        keys = {builder.key(_mol(s)) for s in distinct}
        assert len(keys) == len(distinct), level


def test_permanent_charge_survives_uncharging() -> None:
    """A quaternary ammonium cannot be neutralised and must stay distinct."""
    builder = DedupKeyBuilder("tautomer_uncharged")
    quaternary = builder.key(_mol("C[N+](C)(C)C"))
    tertiary = builder.key(_mol("CN(C)C"))
    assert quaternary != tertiary


def test_canonical_level_is_the_historical_behaviour() -> None:
    """The cheapest level is exactly the canonical SMILES."""
    builder = DedupKeyBuilder("canonical")
    mol = _mol("Oc1ccccn1")
    assert builder.key(mol) == Chem.MolToSmiles(mol, isomericSmiles=True)


def test_keys_are_cached() -> None:
    """Repeated lookups reuse the computed key."""
    builder = DedupKeyBuilder("tautomer")
    mol = _mol("Oc1ccccn1")
    first = builder.key(mol)
    assert builder.key(mol) == first
    assert len(builder._cache) == 1


def test_failure_falls_back_to_canonical() -> None:
    """A normalisation failure degrades rather than dropping the molecule.

    Falling back is conservative: it can miss a duplicate but never merges two
    different compounds.
    """
    builder = DedupKeyBuilder("tautomer")

    class Exploding:
        def Canonicalize(self, mol):
            raise RuntimeError("enumeration blew up")

    builder._enumerator = Exploding()
    mol = _mol("Oc1ccccn1")
    assert builder.key(mol) == Chem.MolToSmiles(mol, isomericSmiles=True)
    assert builder.failures == 1


def test_default_normalization_is_tautomer() -> None:
    """Tautomer normalisation is on by default."""
    config = AnnalogConfig(input_smiles="CC(=O)Nc1ccccc1")
    assert config.dedup_normalization == "tautomer"


def test_seed_identity_uses_the_same_builder() -> None:
    """A tautomer of the seed is recognised as the seed, not as an analogue.

    The seed's key must be built with the builder the candidates use, or echo
    detection silently stops matching.
    """
    builder = DedupKeyBuilder("tautomer")
    seed = build_seed("seed-1", "Oc1ccccn1", builder)
    assert seed.identity_key == builder.key(_mol("O=c1cccc[nH]1"))


def test_seed_without_a_builder_uses_canonical() -> None:
    """The default keeps build_seed usable on its own."""
    seed = build_seed("seed-1", "Oc1ccccn1")
    assert seed.identity_key == seed.canonical_smiles
