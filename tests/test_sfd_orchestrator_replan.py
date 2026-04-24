"""Phase 6: Re-plan loop with mocked bridge HTTP."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from catia_rag.config import AppSettings
from catia_rag.sfd.orchestrator import run_sfd_orchestration


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "st"))
    monkeypatch.setenv("CATIA_HTML_ROOT", str(tmp_path / "html"))
    (tmp_path / "html").mkdir()
    (tmp_path / "st").mkdir()
    return AppSettings.from_env()


def test_replan_after_invalid_reference(settings: AppSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "catia_rag.sfd.orchestrator.run_retrieval",
        lambda *a, **k: MagicMock(chunks=[]),
    )
    monkeypatch.setattr(
        "catia_rag.sfd.orchestrator.search_sfd_context",
        lambda *a, **k: [],
    )

    bad = [
        {"op": "InitSfdSystem", "args": {"part_name": "x"}},
        {
            "op": "CreatePanel",
            "args": {
                "id": "P1",
                "support": "Grid:Bad",
                "material": "Steel",
                "thickness": 10.0,
                "limits": [],
            },
        },
    ]
    good = [{"op": "InitSfdSystem", "args": {"part_name": "x"}}]
    calls: list[int] = []

    def plan_fn(_s, *, user_query, manual_chunks, available_refs, extra_system=""):
        calls.append(1)
        return bad if len(calls) == 1 else good

    fail_body = {
        "ok": False,
        "results": [
            {"step_index": 0, "ok": True, "op": "InitSfdSystem"},
            {
                "step_index": 1,
                "ok": False,
                "op": "CreatePanel",
                "executor_hint": "INVALID_REFERENCE",
                "message": "Unknown grid",
            },
        ],
    }
    ok_body = {
        "ok": True,
        "results": [{"step_index": 0, "ok": True, "op": "InitSfdSystem"}],
    }

    post_mocks = [
        MagicMock(status_code=200, json=lambda: fail_body),
        MagicMock(status_code=200, json=lambda: ok_body),
    ]

    mock_inst = MagicMock()
    mock_inst.post.side_effect = post_mocks
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_inst
    mock_cm.__exit__.return_value = False

    with patch("catia_rag.sfd.orchestrator.httpx.Client", return_value=mock_cm):
        out = run_sfd_orchestration(
            settings,
            user_query="test",
            export_obj=None,
            max_replan=3,
            plan_fn=plan_fn,
        )

    assert out.execute is not None
    assert out.execute.ok is True
    assert out.replan_attempts >= 1
    assert len(calls) >= 2
