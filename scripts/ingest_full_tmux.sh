#!/usr/bin/env bash
# 全量 HTML 入库（不加 --subset-system）。默认带 --force 以重建向量（换 BGE-M3 后必须）。
# 传入任意参数时原样交给 ``python -m catia_rag.ingest``（可只跑 ``--dry-run``）。
# 用法::
#   ./scripts/ingest_full_tmux.sh                    # → ingest --force
#   ./scripts/ingest_full_tmux.sh --dry-run          # 仅统计文件数与 fingerprint
#   INGEST_TMUX_SESSION=my ./scripts/ingest_full_tmux.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${INGEST_TMUX_SESSION:-catia-ingest-full}"
cd "$ROOT"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python"
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "未找到 tmux：sudo apt install tmux" >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "会话「$SESSION」已存在，正在附加。" >&2
  exec tmux attach -t "$SESSION"
fi

if [[ $# -eq 0 ]]; then
  inner_cmd="$(printf '%q' "$PYTHON") -m catia_rag.ingest --force"
else
  inner_cmd="$(printf '%q' "$PYTHON") -m catia_rag.ingest"
  for _arg in "$@"; do
    inner_cmd+=" $(printf '%q' "$_arg")"
  done
fi
tmux new-session -d -s "$SESSION" bash -lc "cd $(printf '%q' "$ROOT") && exec $inner_cmd"

echo "已在 tmux「$SESSION」中启动 ingest。"
echo "查看: tmux attach -t $SESSION"
