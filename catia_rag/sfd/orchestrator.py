"""
Phase 5–6: Retrieve (A+B[+C]) → LLM Plan → Execute bridge → optional Re-plan.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import httpx

from catia_rag.config import AppSettings
from catia_rag.query_service import QueryServiceError, run_retrieval
from catia_rag.sfd.context_query import search_sfd_context
from catia_rag.sfd.models import ExecuteRequest, ExecuteResponse, Step

logger = logging.getLogger(__name__)

# Phase 6: map executor_hint to retryability
RETRYABLE_HINTS = frozenset({"INVALID_REFERENCE", "CATALOG_NOT_FOUND"})
TRANSIENT_HINTS = frozenset({"COM_BUSY", "INTERNAL"})


def classify_executor_hint(hint: Optional[str]) -> str:
    """
    Classify Add-in / executor hint for Re-plan policy.

    Args:
        hint: ``executor_hint`` from failed step.

    Returns:
        One of: ``retryable``, ``transient``, ``fatal``.
    """
    if not hint:
        return "fatal"
    if hint in RETRYABLE_HINTS:
        return "retryable"
    if hint in TRANSIENT_HINTS:
        return "transient"
    if hint in ("COM_NOT_CONNECTED", "UNKNOWN_OP", "MISSING_FIELD"):
        return "fatal"
    return "retryable"


@dataclass
class OrchestratorResult:
    """End-to-end outcome."""

    user_query: str
    manual_chunks: list[dict[str, Any]]
    context_hits: list[dict[str, Any]]
    available_refs: list[str]
    plan_steps: list[dict[str, Any]]
    execute: Optional[ExecuteResponse] = None
    replan_attempts: int = 0
    diagnostics: list[str] = field(default_factory=list)


def build_available_refs(
    export_obj: Optional[dict[str, Any]],
    context_hits: list[dict[str, Any]],
    *,
    max_refs: int = 64,
) -> list[str]:
    """
    Merge alias targets and vector hits into ``Grid:...`` id list for LLM constraint.

    Args:
        export_obj: Optional in-memory ExportGridIndex.
        context_hits: From ``search_sfd_context``.
        max_refs: Cap list length.

    Returns:
        Deduplicated catia_id list.
    """
    seen: set[str] = set()
    out: list[str] = []
    if export_obj:
        aliases = export_obj.get("semantic_aliases") or {}
        if isinstance(aliases, dict):
            for v in aliases.values():
                if v and str(v) not in seen:
                    seen.add(str(v))
                    out.append(str(v))
        gd = export_obj.get("grid_dictionary") or {}
        if isinstance(gd, dict):
            for items in gd.values():
                if not isinstance(items, list):
                    continue
                for it in items:
                    if isinstance(it, dict) and it.get("id"):
                        cid = str(it["id"])
                        if cid not in seen:
                            seen.add(cid)
                            out.append(cid)
    for h in context_hits:
        cid = str(h.get("catia_id") or "")
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out[:max_refs]


def _llm_plan_json(
    settings: AppSettings,
    *,
    user_query: str,
    manual_chunks: list[dict[str, Any]],
    available_refs: list[str],
    extra_system: str = "",
) -> list[dict[str, Any]]:
    """
    Call OpenAI-compatible Chat Completions to produce ``{"steps":[{op,args},...]}``.

    Args:
        settings: API base + key + model.
        user_query: Natural language goal.
        manual_chunks: Retrieved help chunks (text + source_path).
        available_refs: Allowed Grid ids / refs.
        extra_system: Optional system append.

    Returns:
        List of step dicts.

    Raises:
        RuntimeError: On missing key, bad JSON, or empty steps.
    """
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY required for orchestrator plan")

    ctx_lines = []
    for c in manual_chunks[:12]:
        sp = c.get("source_path", "")
        tx = (c.get("text") or "")[:1500]
        ctx_lines.append(f"[{sp}]\n{tx}")
    manual_block = "\n\n".join(ctx_lines) or "(no manual hits)"

    refs_block = "\n".join(available_refs) or "(no grid refs; use only InitSfdSystem / SetActiveGrid names from user text)"

    system = (
        "You output ONLY valid JSON with key \"steps\": array of {op, args}. "
        "Allowed op values: InitSfdSystem, SetActiveGrid, CreatePanel, CreateStiffener, CreateOpening. "
        "Any Grid reference in args MUST be chosen from AVAILABLE_REFS exactly when list is non-empty. "
        "Do not invent Grid ids. If insufficient refs, output minimal InitSfdSystem + SetActiveGrid only.\n"
        f"{extra_system}"
    )
    user = (
        f"USER_GOAL:\n{user_query}\n\n"
        f"AVAILABLE_REFS:\n{refs_block}\n\n"
        f"MANUAL_EXCERPTS:\n{manual_block}\n"
    )

    url = (settings.openai_api_base or "").rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }
    if os.environ.get("LLM_JSON_OBJECT_MODE", "1").strip() not in ("0", "false", "no"):
        body["response_format"] = {"type": "json_object"}
    with httpx.Client(timeout=120.0) as client:
        r = client.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        r.raise_for_status()
        data = r.json()
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    steps = parsed.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RuntimeError("LLM returned no steps")
    out: list[dict[str, Any]] = []
    for s in steps:
        if isinstance(s, dict) and s.get("op"):
            out.append({"op": str(s["op"]), "args": dict(s.get("args") or {})})
    if not out:
        raise RuntimeError("No valid steps after parse")
    return out


def run_sfd_orchestration(
    settings: AppSettings,
    *,
    user_query: str,
    export_obj: Optional[dict[str, Any]] = None,
    context_query: Optional[str] = None,
    max_replan: int = 3,
    plan_fn: Optional[Callable[..., list[dict[str, Any]]]] = None,
) -> OrchestratorResult:
    """
    Full pipeline: manual RAG + B-path search → plan → POST execute → Re-plan on retryable errors.

    Args:
        settings: App settings.
        user_query: User goal.
        export_obj: Optional ExportGridIndex (memory); improves AVAILABLE_REFS.
        context_query: Optional extra query for B-path; defaults to ``user_query``.
        max_replan: Phase 6 cap.
        plan_fn: Inject for tests; default ``_llm_plan_json``.

    Returns:
        ``OrchestratorResult`` with last execute response.
    """
    cq = (context_query or user_query).strip()
    diagnostics: list[str] = []

    try:
        manual = run_retrieval(
            settings,
            mode="fusion_cached",
            query=user_query,
            top_k=8,
        )
        manual_chunks = manual.chunks
    except QueryServiceError as e:
        diagnostics.append(f"manual_retrieval: {e}")
        manual_chunks = []

    ctx_hits: list[dict[str, Any]] = []
    try:
        ctx_hits = search_sfd_context(settings, cq, top_k=8)
    except Exception as exc:  # noqa: BLE001
        diagnostics.append(f"context_search: {exc}")
        logger.warning("context search failed: %s", exc)

    available = build_available_refs(export_obj, ctx_hits)

    planner = plan_fn or _llm_plan_json
    steps_dicts = planner(
        settings,
        user_query=user_query,
        manual_chunks=manual_chunks,
        available_refs=available,
    )
    last_plan_dicts = steps_dicts

    base_url = settings.sfd_bridge_url
    token = settings.sfd_bridge_token
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-SFD-Token"] = token

    last_resp: Optional[ExecuteResponse] = None
    replan_count = 0

    for attempt in range(max_replan + 1):
        steps = [Step(op=s["op"], args=s.get("args") or {}) for s in steps_dicts]
        req = ExecuteRequest(trace_id=f"orch-{attempt}", run_id="sfd-run", steps=steps)
        with httpx.Client(timeout=180.0) as client:
            r = client.post(f"{base_url}/execute", headers=headers, json=req.model_dump())
            if r.status_code >= 400:
                last_resp = ExecuteResponse(
                    ok=False,
                    error_code="HTTP_ERROR",
                    message=r.text[:2000],
                    results=[],
                )
                break
            last_resp = ExecuteResponse.model_validate(r.json())

        if last_resp.ok:
            break

        fail = next((x for x in last_resp.results if not x.ok), None)
        hint = fail.executor_hint if fail else last_resp.error_code
        klass = classify_executor_hint(hint)
        diagnostics.append(f"attempt {attempt} failed: {hint} class={klass}")

        if klass == "fatal" or attempt >= max_replan:
            break

        if klass == "retryable" and settings.openai_api_key:
            repair = (
                f"Previous plan failed at step with hint {hint}. Message: {fail.message if fail else last_resp.message}. "
                f"Fix ONLY grid/section references using AVAILABLE_REFS: {available[:40]}"
            )
            try:
                steps_dicts = planner(
                    settings,
                    user_query=user_query + "\n\n" + repair,
                    manual_chunks=manual_chunks,
                    available_refs=available,
                    extra_system="Prefer fewer steps; fix invalid ids.\n",
                )
                last_plan_dicts = steps_dicts
                replan_count += 1
                continue
            except Exception as exc:  # noqa: BLE001
                diagnostics.append(f"replan_llm_failed: {exc}")
                break
        else:
            break

    return OrchestratorResult(
        user_query=user_query,
        manual_chunks=manual_chunks,
        context_hits=ctx_hits,
        available_refs=available,
        plan_steps=last_plan_dicts,
        execute=last_resp,
        replan_attempts=replan_count,
        diagnostics=diagnostics,
    )


def strip_grid_ids_from_text(text: str, allowed: set[str]) -> list[str]:
    """
    Optional guard: find ``Grid:...`` tokens in text and flag unknown (for eval).

    Args:
        text: Serialized plan or answer.
        allowed: Allowed id set.

    Returns:
        List of unknown tokens found.
    """
    found = re.findall(r"Grid:[^\s\"']+", text)
    return [x for x in found if x not in allowed]
