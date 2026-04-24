"""
FastAPI entry: ``/api`` JSON routes and optional static hosting of ``web/dist``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from catia_rag.config import AppSettings
from catia_rag.query_service import QueryServiceError, run_answer, run_retrieval
from catia_rag.sfd.context_query import search_sfd_context
from catia_rag.sfd.orchestrator import run_sfd_orchestration

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WEB_DIST = _PROJECT_ROOT / "web" / "dist"


class QueryRequest(BaseModel):
    """POST /api/query body."""

    query: str = Field(..., min_length=1, description="User question")
    mode: str = Field(
        "fusion_cached",
        description="dense | fusion_cached | fusion_qwen | answer",
    )
    top_k: int = Field(8, ge=1, le=50)
    per_channel_k: int = Field(20, ge=1, le=100)
    fusion_top_k: int = Field(50, ge=1, le=200)
    dual_dense: bool = False
    fusion_qwen_both_en: bool = False
    hyde: bool = False


class QueryResponse(BaseModel):
    """Successful query response."""

    chunks: list[dict]
    mode: str
    answer: str | None = None
    rewrite: dict[str, str] | None = None


class SfdContextSearchRequest(BaseModel):
    """POST /api/sfd/context/search body."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(8, ge=1, le=50)
    entity_group: str | None = None


class SfdOrchestrateRequest(BaseModel):
    """POST /api/sfd/orchestrate body (Phase 5–6)."""

    user_query: str = Field(..., min_length=1)
    export_json: dict | None = Field(None, description="Optional inline ExportGridIndex")
    context_query: str | None = None
    max_replan: int = Field(3, ge=0, le=10)


class SfdOrchestrateResponse(BaseModel):
    """Orchestration result."""

    user_query: str
    available_refs: list[str]
    plan_steps: list[dict]
    manual_chunks: list[dict]
    context_hits: list[dict]
    execute: dict | None
    replan_attempts: int
    diagnostics: list[str]


def create_app() -> FastAPI:
    """Build FastAPI application with routes and optional SPA static files."""
    app = FastAPI(title="CATIA RAG API", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.post("/api/query", response_model=QueryResponse)
    def query(body: QueryRequest) -> QueryResponse:
        """Run retrieval or answer mode using the same logic as ``query_cli``."""
        settings = AppSettings.from_env()
        mode = body.mode.strip()
        if mode not in ("dense", "fusion_cached", "fusion_qwen", "answer"):
            raise HTTPException(
                status_code=400,
                detail="mode must be one of: dense, fusion_cached, fusion_qwen, answer",
            )
        try:
            if mode == "answer":
                text = run_answer(
                    settings,
                    query=body.query,
                    per_channel_k=body.per_channel_k,
                    fusion_top_k=body.fusion_top_k,
                )
                return QueryResponse(chunks=[], mode=mode, answer=text, rewrite=None)
            result = run_retrieval(
                settings,
                mode=mode,  # type: ignore[arg-type]
                query=body.query,
                top_k=body.top_k,
                per_channel_k=body.per_channel_k,
                fusion_top_k=body.fusion_top_k,
                dual_dense=body.dual_dense,
                fusion_qwen_both_en=body.fusion_qwen_both_en,
                hyde=body.hyde,
            )
            return QueryResponse(
                chunks=result.chunks,
                mode=result.mode,
                answer=None,
                rewrite=result.rewrite,
            )
        except QueryServiceError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/sfd/context/search")
    def sfd_context_search(body: SfdContextSearchRequest) -> dict[str, list]:
        """B-path vector search over ``sfd_active_context`` (Phase 3)."""
        settings = AppSettings.from_env()
        hits = search_sfd_context(
            settings,
            body.query,
            top_k=body.top_k,
            entity_group=body.entity_group,
        )
        return {"hits": hits}

    @app.post("/api/sfd/orchestrate", response_model=SfdOrchestrateResponse)
    def sfd_orchestrate(body: SfdOrchestrateRequest) -> SfdOrchestrateResponse:
        """
        Retrieve manual + context → LLM plan → SFD bridge ``/execute`` (Phase 5–6).

        Requires ``OPENAI_API_KEY`` and a running bridge (``SFD_BRIDGE_URL``).
        """
        settings = AppSettings.from_env()
        try:
            out = run_sfd_orchestration(
                settings,
                user_query=body.user_query,
                export_obj=body.export_json,
                context_query=body.context_query,
                max_replan=body.max_replan,
            )
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        ex = out.execute.model_dump() if out.execute else None
        return SfdOrchestrateResponse(
            user_query=out.user_query,
            available_refs=out.available_refs,
            plan_steps=out.plan_steps,
            manual_chunks=out.manual_chunks,
            context_hits=out.context_hits,
            execute=ex,
            replan_attempts=out.replan_attempts,
            diagnostics=out.diagnostics,
        )

    if _WEB_DIST.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(_WEB_DIST), html=True),
            name="spa",
        )

    return app


app = create_app()
