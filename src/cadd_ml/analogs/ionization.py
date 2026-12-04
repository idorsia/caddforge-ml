"""Predicted dominant ionization state at physiological pH.

A SMILES records a drawn protonation state, not a physical one. This module uses
Dimorphite-DL at exactly pH 7.4 (``precision=0``) and compares the resulting net
charges. It is deliberately a required, single backend: selecting an algorithm
based on which optional packages happen to be installed makes category results
non-reproducible.

Dimorphite-DL is a substructure-pKa model, not an experimental measurement. The
result is used only to detect a predicted charge-class change. Failures and
ambiguous output are explicit; they never silently fall back to a second model.

The CADDForge descriptors plugin exposes a full Dimorphite workflow with richer
per-molecule provenance. ANNalog calls Dimorphite-DL directly here rather than
depending on ``caddforge-descriptors``, because that plugin also brings unrelated
ANI, PyOCL, clustering, and descriptor dependencies. The engine settings remain
identical to the descriptor workflow's single-pH mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

from rdkit import Chem

logger = logging.getLogger(__name__)

PHYSIOLOGICAL_PH = 7.4
MAX_VARIANTS = 16


class IonizationPredictionError(RuntimeError):
    """Raised when no unambiguous dominant charge can be predicted."""


@dataclass(frozen=True)
class IonizationPrediction:
    """Predicted dominant charge for one molecule.

    Attributes:
        net_charge: Predicted formal net charge at pH 7.4.
        formal_charge: Net charge in the input drawing.
        state_smiles: Canonical SMILES of the selected predicted state.
        variants: Canonical states returned by the engine. Multiple structures
            are permitted only when all carry the same net charge.
        engine_version: Installed Dimorphite-DL distribution version.
    """

    net_charge: int
    formal_charge: int
    state_smiles: str
    variants: tuple[str, ...]
    engine_version: str

    @property
    def differs_from_drawn(self) -> bool:
        """Whether the prediction disagrees with the input formal charge."""
        return self.net_charge != self.formal_charge

    def describe(self) -> str:
        """Return a concise diagnostic description."""
        return (
            f"Dimorphite-DL {self.engine_version} at pH {PHYSIOLOGICAL_PH:g}: "
            f"drawn {self.formal_charge:+d}, predicted {self.net_charge:+d}"
        )


@lru_cache(maxsize=1)
def engine_version() -> str:
    """Return the installed Dimorphite-DL version."""
    try:
        return version("dimorphite-dl")
    except PackageNotFoundError as exc:  # pragma: no cover - required dependency
        raise ImportError(
            "Install caddforge-ml[annalog] to use ANNalog."
        ) from exc


@lru_cache(maxsize=65_536)
def _predict_smiles(canonical_smiles: str) -> tuple[int, str, tuple[str, ...]]:
    """Predict and cache one canonical input SMILES.

    ``precision=0`` is essential. The library default widens the pH window by
    one pKa standard deviation and returns several microstates; taking the first
    then makes output order, rather than the requested pH, decide the charge.
    """
    try:
        from dimorphite_dl.protonate.run import Protonate

        engine = Protonate(
            smiles_input=[canonical_smiles],
            ph_min=PHYSIOLOGICAL_PH,
            ph_max=PHYSIOLOGICAL_PH,
            precision=0.0,
            max_variants=MAX_VARIANTS,
            validate_output=True,
        )
        raw_states = engine.to_list()
    except (RuntimeError, ValueError, TypeError) as exc:
        raise IonizationPredictionError(
            f"Dimorphite-DL failed for {canonical_smiles!r}: {exc}"
        ) from exc

    if engine.stats.fallback_used:
        raise IonizationPredictionError("Dimorphite-DL returned the input after prediction failed")

    states: dict[str, int] = {}
    for raw in raw_states:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            continue
        state = Chem.MolToSmiles(mol, isomericSmiles=True)
        states[state] = Chem.GetFormalCharge(mol)
    if not states:
        raise IonizationPredictionError(
            f"Dimorphite-DL produced no parseable state for {canonical_smiles!r}"
        )

    charges = set(states.values())
    if len(charges) != 1:
        detail = ", ".join(
            f"{smiles} ({charge:+d})" for smiles, charge in sorted(states.items())
        )
        raise IonizationPredictionError(
            "Dimorphite-DL returned states with different net charges at "
            f"pH {PHYSIOLOGICAL_PH:g}: {detail}"
        )

    variants = tuple(sorted(states))
    return charges.pop(), variants[0], variants


def predict_ionization(mol) -> IonizationPrediction:
    """Predict the dominant net charge of an RDKit molecule at pH 7.4.

    Args:
        mol: An RDKit molecule.

    Returns:
        IonizationPrediction: Unambiguous predicted charge and state.

    Raises:
        IonizationPredictionError: If no unambiguous state is available.
    """
    if mol is None:
        raise IonizationPredictionError("Cannot predict ionization for a null molecule")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    charge, state, variants = _predict_smiles(canonical)
    return IonizationPrediction(
        net_charge=charge,
        formal_charge=Chem.GetFormalCharge(mol),
        state_smiles=state,
        variants=variants,
        engine_version=engine_version(),
    )


def predict_net_charge(mol) -> int:
    """Return only the predicted dominant net charge at pH 7.4."""
    return predict_ionization(mol).net_charge
