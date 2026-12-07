from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """Load a JSON file.

    Args:
        path: File path.

    Returns:
        Parsed JSON payload.
    """
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_gzip_json(path: Path, payload: dict[str, Any]) -> None:
    """Write payload to gzipped JSON atomically.

    Args:
        path: Target file path.
        payload: JSON-serializable dictionary.
    """
    tmp_path = path.with_suffix(".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)
    tmp_path.replace(path)


def read_gzip_json(path: Path) -> dict[str, Any]:
    """Load gzipped JSON payload.

    Args:
        path: Gzipped JSON path.

    Returns:
        Parsed dictionary.
    """
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)
