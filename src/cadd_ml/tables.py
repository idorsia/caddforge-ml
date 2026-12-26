"""Shared role declarations for table-backed ML configurations."""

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
