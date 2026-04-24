#!/usr/bin/env bash
# 在 tmux 会话中运行模型下载：SSH 断线仍继续；复用 HF_HOME 已有缓存续传。
# 用法::
#   ./scripts/download_hf_models_tmux.sh
#   ./scripts/download_hf_models_tmux.sh --with-rerank
#   HF_DL_TMUX_SESSION=my-dl ./scripts/download_hf_models_tmux.sh --with-rerank
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${HF_DL_TMUX_SESSION:-hf-models-dl}"
cd "$ROOT"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python"
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "未找到 tmux，请先安装：sudo apt install tmux" >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "会话「$SESSION」已存在，正在附加（勿重复启动下载除非你确认上一个已结束）。" >&2
  exec tmux attach -t "$SESSION"
fi

inner_cmd="$(printf '%q' "$PYTHON") $(printf '%q' "$ROOT/scripts/download_hf_models.py")"
for _arg in "$@"; do
  inner_cmd+=" $(printf '%q' "$_arg")"
done
tmux new-session -d -s "$SESSION" bash -lc "cd $(printf '%q' "$ROOT") && exec $inner_cmd"

echo "已在后台 tmux 会话「$SESSION」中启动下载（续用 \$HF_HOME；请自行传入 --mirror 或依赖 .env 的 HF_ENDPOINT）。"
echo "查看进度:  tmux attach -t $SESSION"
echo "列出会话:  tmux ls"
