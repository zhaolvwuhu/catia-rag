"""
SFD Text-to-CAD: JSON DSL bridge, grid context (B path), catalog (C path), orchestration.

Phase 1–2: HTTP bridge (Python reference; Windows C# in-process Add-in: see ``sfd_bridge_dotnet/``).
"""

from catia_rag.sfd.models import ExecuteRequest, ExecuteResponse, Step, StepResult

__all__ = ["ExecuteRequest", "ExecuteResponse", "Step", "StepResult"]
