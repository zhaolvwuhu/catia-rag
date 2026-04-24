"""Phase 2: COM probe path when stub_com=False."""

from __future__ import annotations

import pytest

from catia_rag.sfd.executor import SfdExecutor
from catia_rag.sfd.models import ExecuteRequest, Step


def test_init_fails_when_com_probe_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catia_rag.sfd.executor.probe_catia_com", lambda: False)
    ex = SfdExecutor(stub_com=False)
    req = ExecuteRequest(steps=[Step(op="InitSfdSystem", args={"part_name": "Hull_01"})])
    resp = ex.execute(req)
    assert not resp.ok
    assert resp.results[0].executor_hint == "COM_NOT_CONNECTED"


def test_init_ok_when_com_probe_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catia_rag.sfd.executor.probe_catia_com", lambda: True)
    ex = SfdExecutor(stub_com=False)
    req = ExecuteRequest(steps=[Step(op="InitSfdSystem", args={"part_name": "Hull_01"})])
    resp = ex.execute(req)
    assert resp.ok
    assert resp.catia_connected is True
