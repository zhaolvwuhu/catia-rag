"""HTTP bridge contract (Phase 1–2)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from catia_rag.sfd.bridge_server import create_bridge_app


def test_health() -> None:
    app = create_bridge_app(token="", stub_com=True)
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_execute_unknown_op() -> None:
    app = create_bridge_app(token="", stub_com=True)
    c = TestClient(app)
    r = c.post("/execute", json={"steps": [{"op": "NotARealOp", "args": {}}]})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["results"]


def test_auth_token_rejects() -> None:
    app = create_bridge_app(token="secret", stub_com=True)
    c = TestClient(app)
    r = c.post("/execute", json={"steps": [{"op": "InitSfdSystem", "args": {"part_name": "x"}}]})
    assert r.status_code == 401


def test_auth_token_accepts() -> None:
    app = create_bridge_app(token="secret", stub_com=True)
    c = TestClient(app)
    r = c.post(
        "/execute",
        json={"steps": [{"op": "InitSfdSystem", "args": {"part_name": "x"}}]},
        headers={"X-SFD-Token": "secret"},
    )
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_context_upload() -> None:
    import json
    from pathlib import Path

    app = create_bridge_app(token="", stub_com=True)
    c = TestClient(app)
    raw = (Path(__file__).resolve().parent.parent / "sample_data" / "export_grid_index.sample.json").read_text(
        encoding="utf-8"
    )
    r = c.post("/context", json=json.loads(raw))
    assert r.status_code == 200
    assert r.json()["grid_count"] > 0
