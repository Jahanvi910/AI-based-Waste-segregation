"""Small JSON storage helpers for Waste Wise."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def read_data(path: Path) -> list:
    """Read a JSON list; return [] if the file is missing or corrupt."""
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_data(path: Path, data: list) -> bool:
    """Write JSON atomically so a crash cannot leave a half-written file."""
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def total_points(entries: list, user: str | None = None) -> int:
    """Sum eco points, optionally for one user only."""
    total = 0
    for item in entries:
        if user is not None and item.get("user", "Guest") != user:
            continue
        try:
            total += int(item.get("points", 0))
        except (TypeError, ValueError):
            continue
    return total
