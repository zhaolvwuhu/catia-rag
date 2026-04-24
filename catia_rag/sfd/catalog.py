"""
Phase 4: Profile / section catalog loaded from CSV (``section_name`` column).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Set


def load_profile_catalog(path: Path) -> Set[str]:
    """
    Load allowed ``section_name`` values from a CSV file.

    Expected header includes ``section_name`` (case-insensitive). Empty file returns empty set.

    Args:
        path: CSV path.

    Returns:
        Set of normalized section names (stripped strings).
    """
    if not path.is_file():
        return set()
    names: Set[str] = set()
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return set()
        key = None
        for h in reader.fieldnames:
            if h and h.strip().lower() == "section_name":
                key = h
                break
        if key is None:
            return set()
        for row in reader:
            v = row.get(key)
            if v and str(v).strip():
                names.add(str(v).strip())
    return names
