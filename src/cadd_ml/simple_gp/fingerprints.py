"""Fingerprint utilities inspired by GPredict."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np

try:  # pragma: no cover - optional dependency guard
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem import rdFingerprintGenerator as rfg
except ImportError as exc:  # pragma: no cover
    raise ImportError("rdkit is required for fingerprint generation.") from exc

logger = logging.getLogger(__name__)


def _bv_to_np_uint8(bv, n_bits: int) -> np.ndarray:
    """Convert an RDKit ExplicitBitVect to a numpy array of 0/1 uint8."""
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def fp_morgan_bits(mol, radius: int = 2, use_chirality: bool = True, n_bits: int = 2048) -> np.ndarray:
    """Morgan/ECFP bit fingerprint (hashed)."""
    try:
        mgen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=use_chirality)
        bv = mgen.GetFingerprint(mol)
    except Exception:
        bv = rdmd.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits, useChirality=use_chirality)
    return _bv_to_np_uint8(bv, n_bits)


def fp_atompair_bits(mol, include_chirality: bool = True, n_bits: int = 2048) -> np.ndarray:
    """AtomPairs hashed bit fingerprint."""
    try:
        agen = rfg.GetAtomPairGenerator(fpSize=n_bits, includeChirality=include_chirality)
        bv = agen.GetFingerprint(mol)
    except Exception:
        bv = rdmd.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=n_bits, includeChirality=include_chirality)
    return _bv_to_np_uint8(bv, n_bits)


def fp_featmorgan_bits(mol, radius: int = 2, use_chirality: bool = True, n_bits: int = 2048) -> np.ndarray:
    """Feature-invariant Morgan bit fingerprint."""
    try:
        feat_inv = rfg.GetMorganFeatureAtomInvGen()
        gen = rfg.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
            includeChirality=use_chirality,
            atomInvariantsGenerator=feat_inv,
        )
        bv = gen.GetFingerprint(mol)
    except Exception:
        bv = rdmd.GetMorganFingerprintAsBitVect(
            mol, radius=radius, nBits=n_bits, useFeatures=True, useChirality=use_chirality
        )
    return _bv_to_np_uint8(bv, n_bits)


def fingerprints_from_smiles(
    smiles: Iterable[str],
    *,
    fingerprint_types: list[str],
    n_bits: int = 2048,
    radius: int = 2,
    use_chirality: bool = True,
) -> np.ndarray:
    """Compute concatenated fingerprints for a list of SMILES strings."""
    fps: list[np.ndarray] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            logger.warning("Skipping invalid SMILES: %s", smi)
            continue
        parts: list[np.ndarray] = []
        for fp_type in fingerprint_types:
            if fp_type == "morgan":
                parts.append(fp_morgan_bits(mol, radius=radius, use_chirality=use_chirality, n_bits=n_bits))
            elif fp_type == "atompair":
                parts.append(fp_atompair_bits(mol, include_chirality=use_chirality, n_bits=n_bits))
            elif fp_type == "featmorgan":
                parts.append(fp_featmorgan_bits(mol, radius=radius, use_chirality=use_chirality, n_bits=n_bits))
            else:  # pragma: no cover - validation should prevent this
                raise ValueError(f"Unsupported fingerprint type '{fp_type}'.")
        if parts:
            fps.append(np.concatenate(parts, axis=0))
    if not fps:
        raise ValueError("No valid SMILES strings could be fingerprinted.")
    return np.stack(fps, axis=0).astype(np.float32, copy=False)
