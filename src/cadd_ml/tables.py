"""Shared role declarations for table-backed ML configurations."""

from pathlib import Path
from typing import Any
from caddforge.config import BaseConfig
from pydantic import ConfigDict


def column_roles(schema: dict[str, Any]) -> None:
    """Annotate CSV choices so a client can offer fields from its selected table."""
    properties = schema["properties"]
    tables = ["data"] if "data_path" in properties else ["train", "test"]
    for field, role in {
        "feature_columns": "ordered features",
        "id_column": "row identifier",
        "target_column": "target",
        "smiles_column": "fingerprint source",
        "ignore_columns": "excluded features",
        "time_column": "chronological split",
    }.items():
        if field in properties:
            properties[field]["x-caddforge-column"] = {
                "role": role,
                "ports": ["train"] if field == "time_column" else tables,
                "optional_at_inference": field == "target_column",
            }


class TableConfig(BaseConfig):
    """Use common column role metadata while retaining the Core configuration."""

    model_config = ConfigDict(json_schema_extra=column_roles)


def read_table(
    path: Path,
    identifier: str | None,
    *,
    ignored: list[str] | None = None,
    chunksize: int | None = None,
) -> Any:
    """Preserve literal IDs and reject ragged rows before pandas can infer an index."""
    import csv
    import pandas as pd

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError("Expected distinct CSV column names")
        if missing := set(ignored or []).difference(header):
            raise ValueError(f"Unknown excluded columns {sorted(missing)}")
        if identifier and identifier not in header:
            raise ValueError(f"Missing ID column {identifier}")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row ending at line {reader.line_num} does not match header"
                )
    # Pandas 3 applies NA detection even after a string converter.
    # Protect just the identifier, retaining default missing-value handling elsewhere.
    parsed = pd.read_csv(
        path,
        index_col=False,
        chunksize=chunksize,
        converters={identifier: str.encode} if identifier else None,
    )

    def restore(frame: pd.DataFrame) -> pd.DataFrame:
        if identifier:
            frame[identifier] = frame[identifier].map(bytes.decode)
        return frame

    return restore(parsed) if chunksize is None else map(restore, parsed)


def resolve_task(config: Any, target: Any) -> str:
    """Resolve default model eligibility in the same way for Factory and Zoo."""
    from pandas.api.types import is_numeric_dtype

    if config.task == "regression":
        if config.classification_thresholds is not None or not is_numeric_dtype(target):
            raise ValueError("Regression requires numeric, unbinned targets")
    return config.task or (
        "classification"
        if config.classification_thresholds is not None or not is_numeric_dtype(target)
        else "regression"
    )


def inspect_header(
    name: str, path: Path, settings: dict[str, Any], *, explicit: bool
) -> None:
    """Validate selected roles with one bounded CSV header read."""
    import csv

    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            line = stream.readline(65537)
        if len(line) > 65536:
            raise ValueError("CSV header exceeds 65536 characters")
        header = next(csv.reader([line], strict=True), [])
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot read {name} CSV header") from error
    if not header or len(set(header)) != len(header) or not all(header):
        raise ValueError("Expected unique CSV column names")
    features = settings.get("feature_columns") or []
    if (
        not isinstance(features, list)
        or (explicit and not features)
        or not all(isinstance(column, str) for column in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("Select distinct feature columns")
    required = set(features)
    if name in ("train", "data"):
        ignored = settings.get("ignore_columns") or []
        if not isinstance(ignored, list) or not all(
            isinstance(c, str) for c in ignored
        ):
            raise ValueError("Expected a list of excluded columns")
        required.update(ignored)
    for key in ("target_column", "id_column", "smiles_column", "time_column"):
        selected = settings.get(key)
        if selected and not isinstance(selected, str):
            raise ValueError(f"Invalid {key}")
        if selected in features:
            raise ValueError(
                "Features must exclude identifiers, SMILES, time and target"
            )
        if selected and (key in ("smiles_column", "id_column") or name == "train"):
            required.add(selected)
    if missing := required.difference(header):
        raise ValueError(f"Missing columns {sorted(missing)}")
