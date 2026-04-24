"""Orchestrator helpers and Re-plan classification (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path

from catia_rag.sfd.context_query import resolve_alias_from_export
from catia_rag.sfd.orchestrator import (
    build_available_refs,
    classify_executor_hint,
    strip_grid_ids_from_text,
)


def test_classify_executor_hint() -> None:
    assert classify_executor_hint("INVALID_REFERENCE") == "retryable"
    assert classify_executor_hint("CATALOG_NOT_FOUND") == "retryable"
    assert classify_executor_hint("COM_NOT_CONNECTED") == "fatal"
    assert classify_executor_hint("UNKNOWN_OP") == "fatal"


def test_build_available_refs() -> None:
    p = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    export_obj = json.loads(p.read_text(encoding="utf-8"))
    refs = build_available_refs(export_obj, [], max_refs=100)
    assert "Grid:Deck_01" in refs
    assert "Grid:Frame_10" in refs


def test_resolve_alias() -> None:
    p = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    export_obj = json.loads(p.read_text(encoding="utf-8"))
    assert resolve_alias_from_export(export_obj, "10号肋位") == "Grid:Frame_10"


def test_strip_grid_ids() -> None:
    allowed = {"Grid:Deck_03"}
    bad = strip_grid_ids_from_text('support "Grid:Deck_99"', allowed)
    assert "Grid:Deck_99" in bad
