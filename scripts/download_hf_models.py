#!/usr/bin/env python3
"""
将 Hugging Face 上的嵌入/重排模型下载到本机缓存。

默认把 ``HF_HOME`` 设为数据盘路径（避免占满根分区 ``/``），可通过环境变量或 ``.env`` 覆盖。

**端点策略（与 ingest/query 一致，避免「本地已有模型却仍连 hf-mirror 报错」）：**

- 默认：**不修改** ``HF_ENDPOINT``——未设置时使用 Hugging Face 官方 ``huggingface.co``（与 ``huggingface_hub`` 默认一致）。
- ``--mirror``：显式使用国内镜像 ``https://hf-mirror.com``（适合国内有网环境）。
- ``--no-mirror``：清除本次进程中的 ``HF_ENDPOINT`` / ``HUGGINGFACE_HUB_ENDPOINT``（覆盖 ``.env`` 里错误的镜像），强制走官方站点。

若 ``HF_ENDPOINT`` 指向镜像且对 ``.DS_Store`` 等文件返回 403，脚本会跳过这些无关文件（不影响模型权重）。

用法（在项目根目录、已激活 ``.venv``）::

    python scripts/download_hf_models.py              # 官方 Hub（.env 未设 HF_ENDPOINT 时）
    python scripts/download_hf_models.py --mirror     # 国内镜像
    python scripts/download_hf_models.py --no-mirror  # 忽略 .env 中的 HF_ENDPOINT，强制官方
    python scripts/download_hf_models.py --with-rerank

依赖：``huggingface_hub``（已随 sentence-transformers 等安装）。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

# 先加载 .env，再设置默认 HF_HOME（与 README 中 UV 数据盘约定一致）
load_dotenv(_ROOT / ".env", override=True)

# 默认数据盘缓存根目录；无数据盘时可于 .env 中设置 HF_HOME 指向其他路径
_DEFAULT_HF_HOME = Path("/data2/lz/cache/huggingface")

# 部分镜像站对仓库内 macOS 元数据等路径返回 403，导致 snapshot 失败；跳过即可（不影响推理）
_SNAPSHOT_IGNORE_PATTERNS = [
    "**/.DS_Store",
    ".DS_Store",
    "**/Thumbs.db",
]


def _resolve_hf_home() -> Path:
    """
    解析 Hugging Face 缓存根目录。

    Returns:
        已创建目录的绝对路径。
    """
    raw = os.environ.get("HF_HOME", "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
    else:
        p = _DEFAULT_HF_HOME
    p.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(p)
    # Hub 默认使用 HF_HOME/hub；显式设置可避免旧环境变量指向根分区
    hub = os.environ.get("HF_HUB_CACHE", "").strip()
    if not hub:
        os.environ["HF_HUB_CACHE"] = str(p / "hub")
    else:
        os.environ["HF_HUB_CACHE"] = str(Path(hub).expanduser().resolve())
        Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    return p


def _apply_endpoint_args(*, use_mirror: bool, no_mirror: bool) -> None:
    """
    Resolve HF endpoint from CLI flags.

    ``--no-mirror`` wins over ``--mirror`` if both passed.
    """
    if no_mirror:
        os.environ.pop("HF_ENDPOINT", None)
        os.environ.pop("HUGGINGFACE_HUB_ENDPOINT", None)
        print("Using official Hugging Face endpoint (--no-mirror: HF_ENDPOINT cleared for this run).")
        return
    if use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("Using mirror: HF_ENDPOINT=https://hf-mirror.com (--mirror)")


def main() -> None:
    """Parse CLI and download requested model snapshots."""
    parser = argparse.ArgumentParser(description="Download BGE models into HF_HOME (data disk by default).")
    parser.add_argument(
        "--with-rerank",
        action="store_true",
        help="Also download BAAI/bge-reranker-base (matches RERANK_MODEL in .env).",
    )
    parser.add_argument(
        "--embed-model",
        default="BAAI/bge-m3",
        help="Hugging Face repo id for embedding model (default: BAAI/bge-m3).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Unset HF_ENDPOINT for this run (use huggingface.co). Overrides .env mirror when DNS/proxy fails.",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Use https://hf-mirror.com for this run (domestic networks). Ignored if --no-mirror.",
    )
    args = parser.parse_args()

    if args.mirror and args.no_mirror:
        print("Warning: both --mirror and --no-mirror; --no-mirror takes precedence.", file=sys.stderr)

    _apply_endpoint_args(use_mirror=args.mirror, no_mirror=args.no_mirror)

    hf_home = _resolve_hf_home()
    print(f"HF_HOME={hf_home}")
    print(f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')}")
    ep = (os.environ.get("HF_ENDPOINT") or "").strip()
    if ep:
        print(f"HF_ENDPOINT={ep}")
    else:
        print("HF_ENDPOINT=(unset) -> huggingface_hub default (typically https://huggingface.co)")

    from huggingface_hub import snapshot_download

    repos: list[str] = [args.embed_model]
    if args.with_rerank:
        repos.append("BAAI/bge-reranker-base")

    for repo_id in repos:
        print(f"Downloading {repo_id} ...")
        snapshot_download(
            repo_id=repo_id,
            ignore_patterns=_SNAPSHOT_IGNORE_PATTERNS,
        )
        print(f"  ok: {repo_id}")

    print("Done. Ensure .env sets HF_HOME to the same path before ingest/query.")
    print(
        "Offline tip: on air-gapped hosts, set HF_HUB_OFFLINE=1 (or EMBED_LOCAL_FILES_ONLY=1) and "
        "comment HF_ENDPOINT in .env so load does not call unreachable mirrors."
    )


if __name__ == "__main__":
    main()
