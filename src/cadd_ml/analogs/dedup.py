"""Identity keys for deduplicating generated molecules.

A canonical SMILES is not an identity key for a *compound*. The same species can
be written several ways that all canonicalise differently:

* **Protonation.** ``CC(=O)O`` and ``CC(=O)[O-]`` are one compound at
  physiological pH written in two charge states.
* **Tautomers.** A 2-hydroxypyridine and a 2-pyridone are one compound; so are
  the amide and imidic-acid forms the decoder sometimes emits.

ANNalog makes this worse than usual: its beam decoders do not deduplicate at
all and its sampling decoder deduplicates only on token sequences, so the raw
output contains redundancy that plain canonicalisation cannot see. Every
reported count of "unique molecules", and the convergence loop that decides
whether to run another round, depends on getting this right.

Measured on 3,445 distinct generated molecules across three seeds, tautomer
normalisation removed 13 further duplicates (0.38%) and adding neutralisation
removed 15 (0.44%). Small, but they are factual errors in a uniqueness count,
and the cost is about 2.5 ms per molecule against roughly 38 ms for the
closeness gate.

Normalisation levels
--------------------
``canonical``
    Canonical isomeric SMILES. Cheapest; the historical behaviour.
``tautomer``
    Canonical tautomer, then canonical SMILES. The default.
``tautomer_uncharged``
    Neutralise what can be neutralised, then canonical tautomer. Also merges
    drawn charge states. Permanent charges such as a quaternary ammonium are
    untouched because they cannot be neutralised.

The key is used for identity only. Reported structures are always the molecule
as generated, never the normalised form.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

DedupNormalization = Literal["canonical", "tautomer", "tautomer_uncharged"]

#: Bounds on tautomer enumeration. A molecule with many mobile hydrogens can
#: otherwise enumerate for a long time, and this runs on every raw generation
#: rather than only on survivors.
MAX_TAUTOMERS = 64
MAX_TRANSFORMS = 100


class DedupKeyBuilder:
    """Builds and caches identity keys for generated molecules.

    The enumerator and uncharger are constructed once: they compile transform
    catalogues on creation, which is far more expensive than a single call.

    Attributes:
        normalization: Which normalisation level to apply.
    """

    def __init__(self, normalization: DedupNormalization = "tautomer") -> None:
        """Initialize the builder.

        Args:
            normalization: ``canonical``, ``tautomer`` or
                ``tautomer_uncharged``.
        """
        self.normalization = normalization
        self._cache: dict[str, str] = {}
        self._failures = 0
        self._enumerator: Any | None = None
        self._uncharger: Any | None = None
        if normalization != "canonical":
            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(MAX_TAUTOMERS)
            enumerator.SetMaxTransforms(MAX_TRANSFORMS)
            self._enumerator = enumerator
        if normalization == "tautomer_uncharged":
            self._uncharger = rdMolStandardize.Uncharger()

    @property
    def failures(self) -> int:
        """Number of molecules that fell back to the plain canonical key."""
        return self._failures

    def key(self, mol: Any, canonical: str | None = None) -> str:
        """Return the identity key for one molecule.

        Args:
            mol: An RDKit molecule.
            canonical: Its canonical isomeric SMILES, if already computed.

        Returns:
            str: The identity key. Falls back to the canonical SMILES when
            normalisation fails, so a difficult molecule is still deduplicated
            at least as well as before.
        """
        if canonical is None:
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if self.normalization == "canonical":
            return canonical
        cached = self._cache.get(canonical)
        if cached is not None:
            return cached

        key = canonical
        try:
            working = mol
            if self._uncharger is not None:
                working = self._uncharger.uncharge(working)
            if self._enumerator is not None:
                working = self._enumerator.Canonicalize(working)
            candidate = Chem.MolToSmiles(working, isomericSmiles=True)
            if candidate:
                key = candidate
        except (RuntimeError, ValueError) as exc:
            # A normalisation failure must not drop a molecule. Degrading to the
            # canonical key keeps identity conservative: it can miss a duplicate
            # but never merges two different compounds.
            self._failures += 1
            logger.debug("Dedup normalisation failed for %s: %s", canonical, exc)

        self._cache[canonical] = key
        return key
