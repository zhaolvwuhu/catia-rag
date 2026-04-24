"""ExportGridIndex flattening (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path

from catia_rag.sfd.context_ingest import iter_grid_points


def test_iter_grid_points_sample() -> None:
    p = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = list(iter_grid_points(raw))
    ids = {r["catia_id"] for r in rows}
    assert "Grid:Frame_10" in ids
    assert "Grid:Deck_03" in ids
    assert all("semantic_text" in r for r in rows)
