"""Report writers for the analogue generator.

Column order is composed by the caller rather than inferred from the data, so
the table layout is stable across runs even when optional features (structural classification, checks, MPO scoring) are disabled.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import OutputSettings
from .postprocess import AcceptedRecord, RejectedRecord

logger = logging.getLogger(__name__)

#: Columns always present in the accepted-molecule table, in order.
BASE_COLUMNS: tuple[str, ...] = (
    "seed_id",
    "rank",
    "generated_smiles",
    "generated_smiles_raw",
    "annalog_score",
    "round",
    "generation_profile",
    "round_seed",
    "source_encoding",
)

#: Columns of the rejection audit trail, in order.
REJECTED_COLUMNS: tuple[str, ...] = (
    "seed_id",
    "round",
    "generation_profile",
    "reason",
    "annalog_score",
    "detail",
    "generated_smiles",
    "generated_smiles_raw",
)


def accepted_columns(
    output: OutputSettings, extra_columns: Sequence[str] = ()
) -> list[str]:
    """Build the full column list for the accepted-molecule table.

    Args:
        output: Output settings controlling optional columns.
        extra_columns: Feature-dependent columns, in the order they should appear.

    Returns:
        list[str]: Ordered column names.
    """
    columns = list(BASE_COLUMNS)
    if output.include_seed_column:
        columns.insert(1, "seed_smiles")
    columns.extend(extra_columns)
    return columns


def record_to_row(record: AcceptedRecord, rank: int) -> dict[str, Any]:
    """Flatten an accepted record into a row mapping.

    Args:
        record: The accepted analogue.
        rank: One-based rank within its seed, assigned after sorting.

    Returns:
        dict[str, Any]: Row values keyed by column name.
    """
    row: dict[str, Any] = {
        "seed_id": record.seed_id,
        "seed_smiles": record.seed_smiles,
        "rank": rank,
        "generated_smiles": record.generated_smiles,
        "generated_smiles_raw": record.generated_smiles_raw,
        "annalog_score": record.annalog_score,
        "round": record.round_index,
        "generation_profile": record.generation_profile or "",
        "round_seed": "" if record.round_seed is None else record.round_seed,
        "source_encoding": record.source_encoding,
    }
    row.update(record.columns)
    return row


def write_table(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[dict[str, Any]],
    delimiter: str,
) -> None:
    """Write a delimited table with a header.

    Args:
        path: Destination file.
        columns: Ordered column names; values outside this set are dropped.
        rows: Row mappings.
        delimiter: Column delimiter.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(columns), delimiter=delimiter, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def write_smi(path: Path, records: Sequence[AcceptedRecord]) -> None:
    """Write accepted molecules as a two-column SMILES file.

    The second column carries ``<seed_id>:<rank>`` so provenance survives into
    tools that only read ``.smi``.

    Args:
        path: Destination file.
        records: Accepted analogues in report order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    per_seed: dict[str, int] = {}
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            rank = per_seed.get(record.seed_id, 0) + 1
            per_seed[record.seed_id] = rank
            handle.write(f"{record.generated_smiles}\t{record.seed_id}:{rank}\n")


def write_rejected(
    path: Path, records: Sequence[RejectedRecord], delimiter: str
) -> None:
    """Write the rejection audit trail.

    Args:
        path: Destination file.
        records: Rejected molecules in the order they were discarded.
        delimiter: Column delimiter.
    """
    rows = [
        {
            "seed_id": record.seed_id,
            "round": record.round_index,
            "generation_profile": record.generation_profile or "",
            "reason": record.reason,
            "annalog_score": ""
            if record.annalog_score is None
            else record.annalog_score,
            "detail": record.detail,
            "generated_smiles": record.generated_smiles,
            "generated_smiles_raw": record.generated_smiles_raw,
        }
        for record in records
    ]
    write_table(path, REJECTED_COLUMNS, rows, delimiter)


def write_sdf(
    path: Path,
    records: Sequence[AcceptedRecord],
    columns: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    """Write accepted molecules as an SDF with 2D coordinates and SD tags.

    Coordinates are a 2D depiction layout, not a conformer: 3D embedding is a
    separate scientific step and belongs to a downstream preparation tool.

    Args:
        path: Destination file.
        records: Accepted analogues in report order.
        columns: Column names to emit as SD tags.
        rows: Row mappings aligned with ``records``.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    try:
        for record, row in zip(records, rows):
            mol = Chem.MolFromSmiles(record.generated_smiles)
            if mol is None:  # pragma: no cover - canonical SMILES always reparse
                logger.warning(
                    "Skipping %s in the SDF: it could not be re-parsed",
                    record.generated_smiles,
                )
                continue
            AllChem.Compute2DCoords(mol)  # type: ignore[attr-defined]
            mol.SetProp("_Name", f"{record.seed_id}:{row.get('rank', '')}")
            for column in columns:
                value = row.get(column, "")
                mol.SetProp(column, "" if value is None else str(value))
            writer.write(mol)
    finally:
        writer.close()


def review_table(table: Path, output: OutputSettings) -> Path:
    """Stream the native TSV into a CSV view for the shared Workbench."""
    if output.table_format == "csv":
        return table
    view = table.parent / "workbench" / "accepted.csv"
    view.parent.mkdir(exist_ok=True)
    with table.open(encoding="utf-8", newline="") as src, view.open("w", encoding="utf-8", newline="") as dst:
        csv.writer(dst).writerows(csv.reader(src, delimiter="\t"))
    return view
