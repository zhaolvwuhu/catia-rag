#!/usr/bin/env bash
# 提前下载 BGE 嵌入 + 重排模型：国内镜像 + 数据盘缓存（与 .env 中 HF_HOME 建议一致）。
# 可通过环境变量覆盖路径；子进程会再加载项目 .env（override=True，以 .env 为准若已配置）。
# 用法（项目根目录）::
#   chmod +x scripts/download_models_cn_data_disk.sh
#   ./scripts/download_models_cn_data_disk.sh
#   ./scripts/download_models_cn_data_disk.sh --no-mirror   # 走 huggingface.co
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 数据盘 + 国内镜像默认值（无环境变量时使用）
export HF_HOME="${HF_HOME:-/data2/lz/cache/huggingface}"
# 显式走国内镜像（与 download_hf_models.py --mirror 一致）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python"
fi

echo "Using HF_HOME=$HF_HOME"
echo "Using HF_ENDPOINT=$HF_ENDPOINT"
exec "$PYTHON" "$ROOT/scripts/download_hf_models.py" --mirror --with-rerank "$@"
