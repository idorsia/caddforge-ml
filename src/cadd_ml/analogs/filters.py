"""Exclude lists and the seed-relative size-artifact window."""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem

from .config import ExcludeSettings, SizeSettings

logger = logging.getLogger(__name__)

#: Column names searched when a delimited exclude file has no explicit column.
_SMILES_COLUMN_CANDIDATES: tuple[str, ...] = (
    "smiles",
    "canonical_smiles",
    "structure",
    "smi",
)


def _canonical_key(mol: Any) -> str:
    """Canonical isomeric SMILES identity."""
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _inchikey_key(mol: Any) -> str:
    """InChIKey identity, falling back to canonical SMILES if InChI fails."""
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001 - InChI generation can fail on odd valences
        key = ""
    return key or _canonical_key(mol)


#: Identity functions by ``ExcludeSettings.match``. New identity schemes (for
#: example an OpenChemLib idcode) can be registered here without changing the
#: loader or the funnel.
IDENTITY_FUNCTIONS: dict[str, Callable[[Any], str]] = {
    "canonical_smiles": _canonical_key,
    "inchikey": _inchikey_key,
}


@dataclass
class ExcludeList:
    """Set of structure identities that must never be reported."""

    keys: frozenset[str]
    identity: Callable[[Any], str]
    source: Path | None = None
    unparsed: int = 0

    def __len__(self) -> int:
        return len(self.keys)

    def contains(self, mol: Any) -> bool:
        """Whether the molecule matches an excluded structure.

        Args:
            mol: An RDKit molecule.

        Returns:
            bool: True when the molecule's identity is in the exclude list.
        """
        if not self.keys:
            return False
        return self.identity(mol) in self.keys


def load_exclude_list(settings: ExcludeSettings) -> ExcludeList:
    """Load the configured exclude list.

    Entries are normalized to the configured identity, so a list written in any
    valid SMILES spelling still matches the canonicalized generator output.

    Args:
        settings: Exclude configuration.

    Returns:
        ExcludeList: The loaded list; empty when no path is configured.

    Raises:
        ValueError: If the file is missing, the format cannot be resolved, or a
            delimited file has no usable SMILES column.
    """
    identity = IDENTITY_FUNCTIONS[settings.match]
    if settings.path is None:
        return ExcludeList(keys=frozenset(), identity=identity)

    path = Path(settings.path)
    if not path.exists():
        raise ValueError(f"Exclude list does not exist: {path}")

    resolved = _resolve_exclude_format(path, settings.format)
    smiles_values = _read_exclude_values(path, resolved, settings)

    keys: set[str] = set()
    unparsed = 0
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            unparsed += 1
            continue
        keys.add(identity(mol))

    if unparsed:
        logger.warning(
            "Exclude list %s: %s entr%s could not be parsed and were ignored",
            path,
            unparsed,
            "y" if unparsed == 1 else "ies",
        )
    logger.info("Exclude list %s: %s structure(s) loaded", path, len(keys))
    return ExcludeList(
        keys=frozenset(keys), identity=identity, source=path, unparsed=unparsed
    )


def _resolve_exclude_format(path: Path, configured: str) -> str:
    """Resolve the concrete exclude-list format.

    Args:
        path: Exclude file path.
        configured: Configured format, possibly ``auto``.

    Returns:
        str: ``smi``, ``csv`` or ``tsv``.

    Raises:
        ValueError: If ``auto`` cannot resolve the extension.
    """
    if configured != "auto":
        return configured

    from caddforge.core.compression import logical_suffix

    suffix = logical_suffix(path).lower()
    if suffix in {".smi", ".smiles", ".txt"}:
        return "smi"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    raise ValueError(
        f"Cannot determine the exclude-list format for {path.name!r}; "
        "set exclude.format to one of: smi, csv, tsv."
    )


def _read_exclude_values(
    path: Path, resolved_format: str, settings: ExcludeSettings
) -> list[str]:
    """Read raw SMILES strings out of an exclude file."""
    from caddforge.core.compression import smart_open

    if resolved_format == "smi":
        values: list[str] = []
        with smart_open(path, "rt") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                values.append(stripped.split()[0])
        return values

    delimiter = "\t" if resolved_format == "tsv" else ","
    with smart_open(path, "rt") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = reader.fieldnames or []
        column = settings.smiles_column or detect_column(
            fieldnames, _SMILES_COLUMN_CANDIDATES
        )
        if not column:
            raise ValueError(
                f"Could not find a SMILES column in the exclude list {path}; set "
                f"exclude.smiles_column explicitly. Columns present: {fieldnames}"
            )
        if column not in fieldnames:
            raise ValueError(
                f"Exclude list {path} has no column {column!r}. "
                f"Columns present: {fieldnames}"
            )
        return [row[column].strip() for row in checked_rows(reader, column)]


def checked_rows(reader: csv.DictReader, column: str) -> Iterable[dict[str, str]]:
    """Reject ambiguous records before a seed or exclusion can be lost."""
    header = [name.strip().casefold() for name in reader.fieldnames or []]
    if not all(header) or len(header) != len(set(header)):
        raise ValueError("Expected distinct nonempty column names")
    for row in reader:
        if None in row or None in row.values() or not row[column].strip():
            raise ValueError(f"Malformed record or missing SMILES on line {reader.line_num}")
        yield row


def detect_column(fieldnames: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    """Return the first field whose lowercased name matches a candidate.

    Shared by the seed loader and the exclude-list loader so both accept the
    same spellings.

    Args:
        fieldnames: Column names from a delimited file.
        candidates: Acceptable lowercased names, in priority order.

    Returns:
        str | None: The matching original column name, or ``None``.
    """
    lookup = {str(name).strip().lower(): str(name) for name in fieldnames if name}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


@dataclass(frozen=True)
class SizeWindow:
    """Concrete heavy-atom bounds for one seed.

    Combines the seed-relative window with the absolute artifact bounds, so a
    single check covers both "too different from the seed" and "degenerate or
    run-away output".
    """

    seed_heavy_atoms: int
    minimum: int
    maximum: int
    tolerance: int
    absolute_minimum: int
    absolute_maximum: int

    def contains(self, heavy_atoms: int) -> bool:
        """Whether a heavy-atom count falls inside the window."""
        return self.minimum <= heavy_atoms <= self.maximum

    def describe(self, heavy_atoms: int) -> str:
        """Explain why a heavy-atom count fell outside the window.

        Args:
            heavy_atoms: The rejected count.

        Returns:
            str: A reason naming the bound that was breached.
        """
        if heavy_atoms < self.absolute_minimum:
            return (
                f"heavy_atoms={heavy_atoms} below the absolute minimum "
                f"{self.absolute_minimum}"
            )
        if heavy_atoms > self.absolute_maximum:
            return (
                f"heavy_atoms={heavy_atoms} above the absolute maximum "
                f"{self.absolute_maximum}"
            )
        return (
            f"heavy_atoms={heavy_atoms} outside the seed-relative window "
            f"[{self.minimum}, {self.maximum}] "
            f"(seed={self.seed_heavy_atoms}, tolerance=+/-{self.tolerance})"
        )


def build_size_window(
    seed_heavy_atoms: int, settings: SizeSettings, relative_tolerance: float
) -> SizeWindow:
    """Build the effective heavy-atom window for one seed.

    The seed-relative tolerance is ``max(relative_tolerance * seed_heavy_atoms,
    min_absolute_delta)``, so a small seed keeps a usable window instead of
    collapsing to a fraction of an atom. The result is then clamped by the
    seed-independent absolute bounds.

    Args:
        seed_heavy_atoms: Heavy-atom count of the seed.
        settings: Size configuration.
        relative_tolerance: Resolved fractional tolerance.

    Returns:
        SizeWindow: Inclusive effective bounds.
    """
    relative = relative_tolerance * seed_heavy_atoms
    tolerance = int(max(relative, settings.min_absolute_delta))
    return SizeWindow(
        seed_heavy_atoms=seed_heavy_atoms,
        minimum=max(settings.min_heavy_atoms, seed_heavy_atoms - tolerance),
        maximum=min(settings.max_heavy_atoms, seed_heavy_atoms + tolerance),
        tolerance=tolerance,
        absolute_minimum=settings.min_heavy_atoms,
        absolute_maximum=settings.max_heavy_atoms,
    )
