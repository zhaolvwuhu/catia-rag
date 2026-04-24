"""
SFD DSL executor: validation, grid reference checks, catalog checks, optional COM probe (Phase 2).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Set

from catia_rag.sfd.catalog import load_profile_catalog
from catia_rag.sfd.models import ExecuteRequest, ExecuteResponse, StepResult

KNOWN_OPS = frozenset(
    {
        "InitSfdSystem",
        "SetActiveGrid",
        "CreatePanel",
        "CreateStiffener",
        "CreateOpening",
    }
)


def probe_catia_com() -> bool:
    """
    Return True if a running CATIA.Automation session appears reachable (Phase 2).

    On non-Windows always False unless ``SFD_SIMULATE_CATIA_CONNECTED=1``.
    On Windows tries ``win32com.client.GetObject(None, "CATIA.Application")`` if pywin32 is installed.

    Returns:
        Whether COM connection probe succeeded.
    """
    if os.environ.get("SFD_SIMULATE_CATIA_CONNECTED", "").lower() in ("1", "true", "yes"):
        return True
    if sys.platform != "win32":
        return False
    try:
        import win32com.client  # type: ignore[import-untyped]

        win32com.client.GetObject(None, "CATIA.Application")
        return True
    except Exception:
        return False


class SfdExecutor:
    """
    Session-scoped executor: grid context, panel ids, catalog whitelist.

    ``stub_com``: if True, skip COM_NOT_CONNECTED for InitSfdSystem (Phase 1 stub).
    """

    def __init__(
        self,
        *,
        stub_com: bool = True,
        profile_catalog_path: Optional[Path] = None,
    ) -> None:
        self.stub_com = stub_com
        self._catalog: Set[str] = (
            load_profile_catalog(profile_catalog_path) if profile_catalog_path else set()
        )
        self._grid_ids: Set[str] = set()
        self._panel_ids: Set[str] = set()
        self._active_grid: Optional[str] = None
        self._raw_context: dict[str, Any] = {}

    def set_grid_context(self, export_obj: dict[str, Any]) -> None:
        """
        Load ExportGridIndex JSON into resolver state.

        Args:
            export_obj: Parsed ``ExportGridIndex`` dictionary.
        """
        self._raw_context = dict(export_obj)
        self._grid_ids.clear()
        gd = export_obj.get("grid_dictionary") or {}
        for _group, items in gd.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                cid = it.get("id")
                if cid:
                    self._grid_ids.add(str(cid))
        aliases = export_obj.get("semantic_aliases") or {}
        if isinstance(aliases, dict):
            for _k, v in aliases.items():
                if v:
                    self._grid_ids.add(str(v))

    def load_context_json(self, path: Path) -> None:
        """Load context from a JSON file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("context JSON root must be object")
        self.set_grid_context(data)

    def grid_id_count(self) -> int:
        """Number of resolved grid / alias ids in current context."""
        return len(self._grid_ids)

    def _is_grid_ref(self, s: str) -> bool:
        return isinstance(s, str) and s.startswith("Grid:")

    def _known_grid(self, s: str) -> bool:
        if not self._grid_ids:
            return True
        return s in self._grid_ids

    def _fail(
        self,
        step_index: int,
        op: str,
        *,
        hint: str,
        message: str,
        partial: list[StepResult],
    ) -> ExecuteResponse:
        partial.append(
            StepResult(
                step_index=step_index,
                ok=False,
                op=op,
                executor_hint=hint,
                message=message,
            )
        )
        return ExecuteResponse(
            ok=False,
            results=partial,
            error_code=hint,
            message=message,
        )

    def execute(self, req: ExecuteRequest) -> ExecuteResponse:
        """
        Run all steps sequentially; stop on first hard failure.

        Args:
            req: Execute request.

        Returns:
            Structured response for orchestrator / Re-plan.
        """
        results: list[StepResult] = []
        com_ok = probe_catia_com() if not self.stub_com else True

        for i, step in enumerate(req.steps):
            op = (step.op or "").strip()
            args = step.args or {}

            if op not in KNOWN_OPS:
                return self._fail(
                    i,
                    op or "?",
                    hint="UNKNOWN_OP",
                    message=f"Unknown op: {op!r}",
                    partial=results,
                )

            if op == "InitSfdSystem":
                if not self.stub_com and not com_ok:
                    return self._fail(
                        i,
                        op,
                        hint="COM_NOT_CONNECTED",
                        message="CATIA.Application not reachable (GetObject failed).",
                        partial=results,
                    )
                part_name = args.get("part_name")
                if not part_name or not str(part_name).strip():
                    return self._fail(
                        i,
                        op,
                        hint="MISSING_FIELD",
                        message="InitSfdSystem requires part_name",
                        partial=results,
                    )
                results.append(
                    StepResult(
                        step_index=i,
                        ok=True,
                        op=op,
                        executor_hint=None,
                        message=None,
                        echo={"part_name": part_name, "stub": self.stub_com},
                    )
                )
                continue

            if op == "SetActiveGrid":
                gn = args.get("grid_name")
                if not gn or not str(gn).strip():
                    return self._fail(
                        i,
                        op,
                        hint="MISSING_FIELD",
                        message="SetActiveGrid requires grid_name",
                        partial=results,
                    )
                self._active_grid = str(gn).strip()
                results.append(
                    StepResult(
                        step_index=i,
                        ok=True,
                        op=op,
                        echo={"grid_name": self._active_grid},
                    )
                )
                continue

            if op == "CreatePanel":
                pid = args.get("id")
                support = args.get("support")
                if not pid or not support:
                    return self._fail(
                        i,
                        op,
                        hint="MISSING_FIELD",
                        message="CreatePanel requires id and support",
                        partial=results,
                    )
                if self._is_grid_ref(str(support)) and self._grid_ids and not self._known_grid(str(support)):
                    return self._fail(
                        i,
                        op,
                        hint="INVALID_REFERENCE",
                        message=f"Unknown grid support: {support!r}",
                        partial=results,
                    )
                limits = args.get("limits") or []
                if isinstance(limits, list):
                    for lim in limits:
                        if self._is_grid_ref(str(lim)) and self._grid_ids and not self._known_grid(str(lim)):
                            return self._fail(
                                i,
                                op,
                                hint="INVALID_REFERENCE",
                                message=f"Unknown grid limit: {lim!r}",
                                partial=results,
                            )
                self._panel_ids.add(str(pid))
                results.append(
                    StepResult(
                        step_index=i,
                        ok=True,
                        op=op,
                        echo={"id": pid, "support": support},
                    )
                )
                continue

            if op == "CreateStiffener":
                sid = args.get("id")
                panel = args.get("support_panel")
                trace = args.get("trace")
                section_name = args.get("section_name")
                if not sid or not panel or not trace or not section_name:
                    return self._fail(
                        i,
                        op,
                        hint="MISSING_FIELD",
                        message="CreateStiffener requires id, support_panel, trace, section_name",
                        partial=results,
                    )
                if panel not in self._panel_ids:
                    return self._fail(
                        i,
                        op,
                        hint="INVALID_REFERENCE",
                        message=f"support_panel {panel!r} not created in this run",
                        partial=results,
                    )
                if self._is_grid_ref(str(trace)) and self._grid_ids and not self._known_grid(str(trace)):
                    return self._fail(
                        i,
                        op,
                        hint="INVALID_REFERENCE",
                        message=f"Unknown trace grid: {trace!r}",
                        partial=results,
                    )
                sn = str(section_name).strip()
                if self._catalog and sn not in self._catalog:
                    allowed = sorted(self._catalog)[:20]
                    return self._fail(
                        i,
                        op,
                        hint="CATALOG_NOT_FOUND",
                        message=f"section_name {sn!r} not in catalog; allowed sample: {allowed}",
                        partial=results,
                    )
                results.append(
                    StepResult(
                        step_index=i,
                        ok=True,
                        op=op,
                        echo={"id": sid, "section_name": sn},
                    )
                )
                continue

            if op == "CreateOpening":
                target = args.get("target")
                contour = args.get("contour")
                location = args.get("location")
                if not target or not contour or not location:
                    return self._fail(
                        i,
                        op,
                        hint="MISSING_FIELD",
                        message="CreateOpening requires target, contour, location",
                        partial=results,
                    )
                if target not in self._panel_ids:
                    return self._fail(
                        i,
                        op,
                        hint="INVALID_REFERENCE",
                        message=f"target panel {target!r} unknown",
                        partial=results,
                    )
                if self._is_grid_ref(str(location)) and self._grid_ids and not self._known_grid(str(location)):
                    return self._fail(
                        i,
                        op,
                        hint="INVALID_REFERENCE",
                        message=f"Unknown location grid: {location!r}",
                        partial=results,
                    )
                results.append(
                    StepResult(
                        step_index=i,
                        ok=True,
                        op=op,
                        echo={"target": target, "contour": contour},
                    )
                )
                continue

        return ExecuteResponse(
            ok=True,
            trace_id=req.trace_id,
            catia_connected=com_ok if not self.stub_com else None,
            results=results,
        )
