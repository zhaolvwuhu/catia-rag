"""Unit tests: SfdExecutor DSL validation (Phase 1–4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from catia_rag.sfd.executor import SfdExecutor, probe_catia_com
from catia_rag.sfd.models import ExecuteRequest, Step


def test_probe_com_non_windows_or_simulate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SFD_SIMULATE_CATIA_CONNECTED", "1")
    assert probe_catia_com() is True


def test_init_and_panel_stub() -> None:
    ex = SfdExecutor(stub_com=True)
    sample = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    ex.load_context_json(sample)
    req = ExecuteRequest(
        steps=[
            Step(op="InitSfdSystem", args={"part_name": "Structure_01"}),
            Step(op="SetActiveGrid", args={"grid_name": "Main_Ship_Grid"}),
            Step(
                op="CreatePanel",
                args={
                    "id": "Panel_Deck3",
                    "support": "Grid:Deck_03",
                    "material": "Steel_A36",
                    "thickness": 12.0,
                    "limits": ["Grid:Frame_10", "Grid:Frame_20", "Grid:L_Bhd_P15", "Grid:L_Bhd_Center"],
                },
            ),
        ],
    )
    resp = ex.execute(req)
    assert resp.ok
    assert len(resp.results) == 3


def test_invalid_grid_reference() -> None:
    ex = SfdExecutor(stub_com=True)
    sample = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    ex.load_context_json(sample)
    req = ExecuteRequest(
        steps=[
            Step(op="InitSfdSystem", args={"part_name": "Structure_01"}),
            Step(
                op="CreatePanel",
                args={
                    "id": "P1",
                    "support": "Grid:Nonexistent",
                    "material": "Steel_A36",
                    "thickness": 10.0,
                    "limits": [],
                },
            ),
        ],
    )
    resp = ex.execute(req)
    assert not resp.ok
    assert resp.results[-1].executor_hint == "INVALID_REFERENCE"


def test_stiffener_catalog_not_found(tmp_path: Path) -> None:
    catalog = tmp_path / "c.csv"
    catalog.write_text("section_name\nHP999x99\n", encoding="utf-8")
    ex = SfdExecutor(stub_com=True, profile_catalog_path=catalog)
    sample = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    ex.load_context_json(sample)
    req = ExecuteRequest(
        steps=[
            Step(op="InitSfdSystem", args={"part_name": "Structure_01"}),
            Step(
                op="CreatePanel",
                args={
                    "id": "Panel_Deck3",
                    "support": "Grid:Deck_03",
                    "material": "Steel_A36",
                    "thickness": 12.0,
                    "limits": [],
                },
            ),
            Step(
                op="CreateStiffener",
                args={
                    "id": "S1",
                    "support_panel": "Panel_Deck3",
                    "trace": "Grid:Frame_10",
                    "section_type": "BulbFlat",
                    "section_name": "HP200x10",
                    "orientation": "WebLeft",
                },
            ),
        ],
    )
    resp = ex.execute(req)
    assert not resp.ok
    assert resp.results[-1].executor_hint == "CATALOG_NOT_FOUND"


def test_stiffener_catalog_ok(tmp_path: Path) -> None:
    catalog = Path(__file__).resolve().parent.parent / "sample_data" / "profile_catalog.sample.csv"
    ex = SfdExecutor(stub_com=True, profile_catalog_path=catalog)
    sample = Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json"
    ex.load_context_json(sample)
    req = ExecuteRequest(
        steps=[
            Step(op="InitSfdSystem", args={"part_name": "Structure_01"}),
            Step(
                op="CreatePanel",
                args={
                    "id": "Panel_Deck3",
                    "support": "Grid:Deck_03",
                    "material": "Steel_A36",
                    "thickness": 12.0,
                    "limits": [],
                },
            ),
            Step(
                op="CreateStiffener",
                args={
                    "id": "S1",
                    "support_panel": "Panel_Deck3",
                    "trace": "Grid:Frame_10",
                    "section_type": "BulbFlat",
                    "section_name": "HP200x10",
                    "orientation": "WebLeft",
                },
            ),
        ],
    )
    resp = ex.execute(req)
    assert resp.ok
