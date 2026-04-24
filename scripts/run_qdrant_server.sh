#!/usr/bin/env bash
# 在项目根目录启动 Docker Qdrant（与 .env 中 QDRANT_URL=http://127.0.0.1:6333 配合）。
# 用法：./scripts/run_qdrant_server.sh
# 首次从嵌入式切换到 Server 后，需在仓库根执行 ingest 与（若需要）context_cli ingest 重建集合。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if ! command -v docker >/dev/null 2>&1; then
  echo "未找到 docker，请先安装 Docker 或使用本机安装的 Qdrant 并设置 QDRANT_URL。" >&2
  exit 1
fi
docker compose up -d qdrant
echo "Qdrant 已启动。请在 .env 中设置 QDRANT_URL=http://127.0.0.1:6333 后重启 uvicorn。"
echo "若首次从 storage/qdrant_local 切换过来，请重建向量："
echo "  source .venv/bin/activate && python -m catia_rag.ingest --subset-system --force"
echo "  python -m catia_rag.sfd.context_cli ingest sample_data/export_grid_index.sample.json --recreate"
