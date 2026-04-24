#!/usr/bin/env bash
# 一键：子集入库 + Dense 查询。默认轻量多语言嵌入 + 小 cross-encoder（易下载、与镜像兼容）。
# 换 BGE-M3：配置代理后 export EMBED_MODEL=BAAI/bge-m3 RERANK_MODEL=BAAI/bge-reranker-base 再运行。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=/dev/null
source .venv/bin/activate
export EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2}"
export RERANK_MODEL="${RERANK_MODEL:-cross-encoder/ms-marco-MiniLM-L-6-v2}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
python -m catia_rag.ingest --subset-system --force
python -m catia_rag.query_cli --mode dense --query "CATBaseUnknown 是什么" --top-k 5
echo "OK: manifest 与 Qdrant 已对齐当前 EMBED_MODEL。"
