"""
Pydantic models for SFD JSON DSL and bridge API (Phase 1+).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Step(BaseModel):
    """One atomic DSL operation."""

    op: str
    args: dict[str, Any] = Field(default_factory=dict)


class ExecuteRequest(BaseModel):
    """POST /execute body."""

    trace_id: Optional[str] = None
    run_id: Optional[str] = None
    steps: list[Step]


class StepResult(BaseModel):
    """Per-step outcome for Re-plan (Phase 6)."""

    step_index: int
    ok: bool
    op: str
    executor_hint: Optional[str] = None
    message: Optional[str] = None
    echo: Optional[dict[str, Any]] = None


class ExecuteResponse(BaseModel):
    """POST /execute response."""

    ok: bool
    trace_id: Optional[str] = None
    catia_connected: Optional[bool] = None
    results: list[StepResult] = Field(default_factory=list)
    error_code: Optional[str] = None
    message: Optional[str] = None
