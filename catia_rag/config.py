"""
Application configuration loaded from environment variables.

Environment keys mirror ``.env.example``. Paths are resolved to absolute ``Path`` objects.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 以项目根目录 ``.env`` 为准，避免 shell 里残留的 export 与文件不一致（如曾试用 BGE-M3）。
load_dotenv(_PROJECT_ROOT / ".env", override=True)


def _normalize_hf_cache_paths() -> None:
    """
    将 ``HF_HOME`` / ``HF_HUB_CACHE`` / ``TRANSFORMERS_CACHE`` 展开为绝对路径，
    便于把缓存放在数据盘（``.env`` 中设置 ``HF_HOME=/data2/...``）。
    """
    for key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        val = os.environ.get(key)
        if val:
            os.environ[key] = str(Path(val).expanduser().resolve())


_normalize_hf_cache_paths()


def _strip_hub_endpoint_when_offline() -> None:
    """
    在显式离线模式下移除自定义 Hub 端点，避免 ``HF_ENDPOINT`` 仍指向无法解析的镜像域名。

    ``huggingface_hub`` / ``transformers`` 在部分代码路径会忽略 ``local_files_only`` 仍访问 Hub API；
    清除端点与 ``pipeline`` 中的临时离线上下文配合，可减少误连 ``hf-mirror.com`` 等地址。
    """

    def _truthy(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

    if not (_truthy("HF_HUB_OFFLINE") or _truthy("EMBED_LOCAL_FILES_ONLY")):
        return
    for key in ("HF_ENDPOINT", "HUGGINGFACE_HUB_ENDPOINT"):
        os.environ.pop(key, None)


_strip_hub_endpoint_when_offline()

# 大模型权重下载（如 bge-m3）易超时；可通过 .env 覆盖
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")


@dataclass(frozen=True)
class AppSettings:
    """
    Runtime settings for ingest and query pipelines.

    Attributes:
        catia_html_root: Root directory of unpacked CATIA help (contains ``English/``, ``generated/``).
        qdrant_url: HTTP URL for Qdrant; empty string means use embedded local path (see ``qdrant_local_path``).
        qdrant_api_key: Optional API key for Qdrant Cloud.
        qdrant_local_path: Filesystem path used when ``qdrant_url`` is unset.
        collection_name: Qdrant collection name for dense vectors.
        embed_model: HuggingFace model id for embeddings (default: lightweight multilingual MiniLM).
        rerank_model: Cross-encoder model id for reranking.
        storage_dir: Directory for BM25 cache and ingest manifest.
        openai_api_key: API key for OpenAI-compatible endpoints (Qwen, etc.).
        openai_api_base: Base URL for OpenAI-compatible API.
        qwen_query_model: Model name for query translation (JSON ``q_en``).
        llm_model: Model name for answer synthesis.
        sfd_context_collection: Qdrant collection for B-path grid context (``sfd_active_context``).
        sfd_bridge_url: Base URL of the SFD bridge / Add-in HTTP stub (no trailing slash).
        sfd_bridge_token: Optional shared secret (``X-SFD-Token`` header).
        profile_catalog_path: Optional CSV path for Phase 4 stiffener catalog (``section_name`` column).
    """

    catia_html_root: Path
    qdrant_url: str
    qdrant_api_key: str
    qdrant_local_path: Path
    collection_name: str
    embed_model: str
    rerank_model: str
    storage_dir: Path
    openai_api_key: str
    openai_api_base: str
    qwen_query_model: str
    llm_model: str
    sfd_context_collection: str
    sfd_bridge_url: str
    sfd_bridge_token: str
    profile_catalog_path: Path | None

    @staticmethod
    def from_env() -> "AppSettings":
        """
        Build settings from process environment.

        Returns:
            AppSettings: Frozen configuration snapshot.
        """
        root = Path(os.environ.get("CATIA_HTML_ROOT", "/home/lz/catia v6")).expanduser().resolve()
        storage = Path(os.environ.get("STORAGE_DIR", "./storage")).expanduser().resolve()
        pc_raw = os.environ.get("PROFILE_CATALOG_PATH", "").strip()
        profile_catalog = Path(pc_raw).expanduser().resolve() if pc_raw else None
        bridge_url = os.environ.get("SFD_BRIDGE_URL", "http://127.0.0.1:8765").strip().rstrip("/")
        return AppSettings(
            catia_html_root=root,
            # Default empty: embedded local DB under storage/qdrant_local (no Docker). Set QDRANT_URL for server mode.
            qdrant_url=os.environ.get("QDRANT_URL", "").strip(),
            qdrant_api_key=os.environ.get("QDRANT_API_KEY", "").strip(),
            qdrant_local_path=(storage / "qdrant_local").resolve(),
            collection_name=os.environ.get("COLLECTION_NAME", "catia_help_mvp").strip(),
            embed_model=os.environ.get(
                "EMBED_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ).strip(),
            rerank_model=os.environ.get(
                "RERANK_MODEL",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ).strip(),
            storage_dir=storage,
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            openai_api_base=os.environ.get("OPENAI_API_BASE", "https://api.deepseek.com").strip(),
            qwen_query_model=os.environ.get("QWEN_QUERY_MODEL", "deepseek-chat").strip(),
            llm_model=os.environ.get("LLM_MODEL", "deepseek-chat").strip(),
            sfd_context_collection=os.environ.get("SFD_CONTEXT_COLLECTION", "sfd_active_context").strip(),
            sfd_bridge_url=bridge_url,
            sfd_bridge_token=os.environ.get("SFD_BRIDGE_TOKEN", "").strip(),
            profile_catalog_path=profile_catalog,
        )
