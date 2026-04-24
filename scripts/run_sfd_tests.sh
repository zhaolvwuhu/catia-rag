#!/usr/bin/env bash
# Run SFD Text-to-CAD unit tests (Phase 1–6 smoke).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
$PY -m pip install -q pytest 2>/dev/null || true
exec $PY -m pytest tests/test_sfd_*.py -q "$@"
