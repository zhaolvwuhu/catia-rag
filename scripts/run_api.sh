#!/usr/bin/env bash
# 必须在 catia-rag 仓库内启动（脚本会自动 cd 到仓库根）。
# 若在家目录直接运行 ``uvicorn api.main:app``，会因找不到 ``api`` 包报错。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python"
fi
exec "$PYTHON" -m uvicorn api.main:app --host 0.0.0.0 --port 8000 "$@"
