"""
Phase 1–2: HTTP bridge (Python). Mirrors planned C# Add-in routes: ``/health``, ``/execute``, ``POST /context``.

Runs a single worker thread so COM calls stay serialized (STA-style) when using real executor.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn

from catia_rag.sfd.executor import SfdExecutor
from catia_rag.sfd.models import ExecuteRequest, ExecuteResponse

logger = logging.getLogger(__name__)

T = TypeVar("T")


def create_bridge_app(
    *,
    token: str = "",
    stub_com: bool = True,
    profile_catalog_path: Optional[Path] = None,
) -> FastAPI:
    """
    Build FastAPI app with shared executor and serializing worker queue.

    Args:
        token: If non-empty, require ``X-SFD-Token`` header to match.
        stub_com: Passed to ``SfdExecutor``.
        profile_catalog_path: Phase 4 catalog path.

    Returns:
        Configured ``FastAPI`` instance.
    """
    executor = SfdExecutor(stub_com=stub_com, profile_catalog_path=profile_catalog_path)
    work_q: queue.Queue[tuple[Future[Any], Callable[[], Any]]] = queue.Queue()

    def worker_loop() -> None:
        while True:
            fut, fn = work_q.get()
            try:
                res = fn()
                if not fut.done():
                    fut.set_result(res)
            except Exception as exc:  # noqa: BLE001
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                work_q.task_done()

    threading.Thread(target=worker_loop, daemon=True, name="sfd-bridge-worker").start()

    def submit(fn: Callable[[], T]) -> T:
        fut: Future[T] = Future()
        work_q.put((fut, fn))
        return fut.result(timeout=float(os.environ.get("SFD_BRIDGE_EXEC_TIMEOUT", "120")))

    app = FastAPI(title="SFD Bridge", version="0.1.0")

    def _auth(x_sfd_token: Optional[str]) -> None:
        if not token:
            return
        if (x_sfd_token or "").strip() != token:
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "role": "sfd_bridge_stub" if stub_com else "sfd_bridge"}

    @app.post("/context")
    async def post_context(
        body: dict[str, Any],
        x_sfd_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        """Upload ExportGridIndex JSON into executor resolver."""

        def _load() -> dict[str, Any]:
            _auth(x_sfd_token)
            executor.set_grid_context(body)
            return {"ok": True, "grid_count": executor.grid_id_count()}

        try:
            return await asyncio.to_thread(submit, _load)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("context load failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/execute", response_model=ExecuteResponse)
    async def execute(
        body: ExecuteRequest,
        request: Request,
        x_sfd_token: Optional[str] = Header(default=None),
    ) -> ExecuteResponse:
        """Run DSL steps on the worker thread."""

        def _run() -> ExecuteResponse:
            _auth(x_sfd_token)
            # Optional: raw body size guard
            return executor.execute(body)

        try:
            return await asyncio.to_thread(submit, _run)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("execute failed")
            return ExecuteResponse(
                ok=False,
                trace_id=body.trace_id,
                results=[],
                error_code="INTERNAL",
                message=str(exc),
            )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled")
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


def main() -> None:
    """CLI: ``python -m catia_rag.sfd.bridge_server``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    host = os.environ.get("SFD_BRIDGE_BIND", "127.0.0.1")
    port = int(os.environ.get("SFD_BRIDGE_PORT", "8765"))
    token = os.environ.get("SFD_BRIDGE_TOKEN", "").strip()
    stub = os.environ.get("SFD_BRIDGE_STUB_COM", "1").lower() in ("1", "true", "yes")
    pc = os.environ.get("PROFILE_CATALOG_PATH", "").strip()
    catalog_path = Path(pc).expanduser().resolve() if pc else None

    app = create_bridge_app(token=token, stub_com=stub, profile_catalog_path=catalog_path)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
