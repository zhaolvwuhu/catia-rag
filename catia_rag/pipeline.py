"""
Shared helpers: embeddings, Qdrant vector store, retrievers, fusion, rerank.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Generator, List, Optional, Sequence

from huggingface_hub import _CACHED_NO_EXIST, try_to_load_from_cache

from llama_index.core import Document, PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.llms.mock import MockLLM
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever, VectorIndexRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from catia_rag.config import AppSettings

logger = logging.getLogger(__name__)


def _sentence_transformer_local_files_only() -> bool:
    """
    When True, ``SentenceTransformer`` / ``CrossEncoder`` skip Hub HTTP and use cache only.

    Controlled by ``HF_HUB_OFFLINE=1`` (Hugging Face standard) or ``EMBED_LOCAL_FILES_ONLY=1``.
    Use when the model is already under ``HF_HOME`` but the machine cannot resolve ``HF_ENDPOINT``
    (e.g. hf-mirror.com DNS failure).
    """

    def _truthy(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

    return _truthy("HF_HUB_OFFLINE") or _truthy("EMBED_LOCAL_FILES_ONLY")


def _hub_snapshots_root(repo_id: str) -> Path:
    """
    Hub 缓存中某 repo 的 ``snapshots`` 父路径（``models--org--name/snapshots``）。

    Args:
        repo_id: 如 ``BAAI/bge-m3``。

    Returns:
        ``snapshots`` 目录的 Path（可能不存在）。
    """
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))).expanduser()
    safe = repo_id.replace("/", "--")
    return hub / f"models--{safe}" / "snapshots"


def _resolved_local_model_dir(model_name_or_id: str) -> str | None:
    """
    将 Hub repo id 或路径解析为可直接 ``os.path.isdir`` 的本地模型目录（含 ``config.json`` 的快照目录）。

    ``transformers`` 在 ``AutoTokenizer.from_pretrained("org/name")`` 时 ``is_local`` 为 False，仍会调用
    ``model_info()``；传入本函数返回的绝对路径可避免联网。

    注意：``try_to_load_from_cache`` 可能指向 ``blobs/`` 下文件，对其取父目录会得到错误路径；因此优先扫描
    ``hub/models--…/snapshots/<revision>/``。

    Args:
        model_name_or_id: Hub repo id 或本地模型目录。

    Returns:
        已解析的绝对目录路径；无法解析则返回 ``None``。
    """
    raw = model_name_or_id.strip()
    p = Path(raw).expanduser()
    if p.is_dir() and (p / "config.json").is_file():
        return str(p.resolve())

    snap_root = _hub_snapshots_root(raw)
    if snap_root.is_dir():
        candidates = sorted(snap_root.iterdir(), key=lambda x: x.stat().st_mtime_ns, reverse=True)
        for snap in candidates:
            if snap.is_dir() and (snap / "config.json").exists():
                return str(snap.resolve())

    cfg = try_to_load_from_cache(raw, "config.json")
    if cfg is None or cfg is _CACHED_NO_EXIST:
        return None
    cfg_p = Path(cfg).resolve()
    parts = cfg_p.parts
    if "snapshots" in parts:
        idx = parts.index("snapshots")
        if idx + 1 < len(parts):
            return str(Path(*parts[: idx + 2]))
    return None


def _has_local_hf_snapshot(model_name_or_id: str) -> bool:
    """
    判断嵌入模型是否已在 Hugging Face 缓存或本地目录中可用（无需再访问 Hub）。

    Args:
        model_name_or_id: Hub repo id（如 ``BAAI/bge-m3``）或含 ``config.json`` 的本地目录路径。

    Returns:
        若 :func:`_resolved_local_model_dir` 能解析出目录则为 True。
    """
    return _resolved_local_model_dir(model_name_or_id) is not None


@contextmanager
def _offline_hub_load_context() -> Generator[None, None, None]:
    """
    在加载 SentenceTransformer / tokenizer 期间临时关闭自定义 Hub 端点并启用离线模式。

    避免 ``transformers`` 在 ``AutoTokenizer.from_pretrained`` 等路径调用 ``model_info()`` 时
    仍向 ``HF_ENDPOINT`` 发 HTTP 请求（DNS 失败时直接导致 500）。

    Yields:
        None
    """
    saved: dict[str, str] = {}
    for key in ("HF_ENDPOINT", "HUGGINGFACE_HUB_ENDPOINT"):
        if key in os.environ:
            saved[key] = os.environ.pop(key)
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline
        for key, val in saved.items():
            os.environ[key] = val


def resolve_retrieval_settings(settings: AppSettings) -> AppSettings:
    """
    将检索用的嵌入模型与 ``ingest_manifest.json`` 对齐，保证查询向量与 Qdrant 中维度一致。

    若 manifest 中的 ``embed_model`` 与当前 ``settings.embed_model`` 不同（常见于先跑小模型 ingest、
    后改 ``.env`` 为 BGE-M3），则使用 manifest 中的值并记录告警。

    Args:
        settings: 自环境加载的应用配置。

    Returns:
        用于稠密检索与向量化查询的配置（可能与原 ``embed_model`` 不同）。
    """
    manifest_path = settings.storage_dir / "ingest_manifest.json"
    if not manifest_path.is_file():
        return settings
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return settings
    me = data.get("embed_model")
    if not me or not str(me).strip():
        return settings
    me = str(me).strip()
    if me == settings.embed_model:
        return settings
    logger.warning(
        "EMBED_MODEL=%s 与 ingest_manifest 中的 %s 不一致；检索将使用 manifest 中的模型以避免向量维度不匹配。",
        settings.embed_model,
        me,
    )
    return replace(settings, embed_model=me)


def build_embed_model(settings: AppSettings) -> HuggingFaceEmbedding:
    """
    创建 HuggingFace 句向量模型（默认多为轻量多语言 MiniLM；也可在 ``.env`` 中换 ``BAAI/bge-m3`` 等）。

    若 ``HF_HOME`` 中已有模型快照，会自动使用 ``local_files_only=True`` 并在构造期间临时启用 Hub 离线上下文，
    避免 ``.env`` 中残留的 ``HF_ENDPOINT``（如 hf-mirror）在 tokenizer 加载时触发联网与 DNS 失败。

    也可显式设置 ``HF_HUB_OFFLINE=1`` 或 ``EMBED_LOCAL_FILES_ONLY=1``；仍建议无法访问镜像时注释 ``HF_ENDPOINT``。

    Args:
        settings: 应用配置。

    Returns:
        ``HuggingFaceEmbedding`` 实例。
    """
    model_id = settings.embed_model.strip()
    kwargs: dict = {"trust_remote_code": True}
    env_force = _sentence_transformer_local_files_only()
    cache_hit = _has_local_hf_snapshot(model_id)
    force_local = env_force or cache_hit
    if force_local:
        kwargs["local_files_only"] = True
        if cache_hit and not env_force:
            logger.info(
                "Embedding: local HuggingFace cache hit for %s — local_files_only + temporary hub offline.",
                model_id,
            )
        else:
            logger.info("Embedding: local_files_only=True (offline flags and/or cache hit).")
    load_name = model_id
    if force_local:
        resolved = _resolved_local_model_dir(model_id)
        if resolved:
            load_name = resolved
            logger.info("Embedding: using local directory for load: %s", load_name)
    load_ctx = _offline_hub_load_context() if force_local else nullcontext()
    with load_ctx:
        return HuggingFaceEmbedding(model_name=load_name, **kwargs)


def build_qdrant_client(settings: AppSettings) -> QdrantClient:
    """
    Instantiate ``QdrantClient`` from URL or local path.

    Args:
        settings: Application settings.

    Returns:
        Connected ``QdrantClient``.
    """
    if settings.qdrant_url:
        kwargs = {"url": settings.qdrant_url}
        if settings.qdrant_api_key:
            kwargs["api_key"] = settings.qdrant_api_key
        return QdrantClient(**kwargs)
    settings.qdrant_local_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_local_path))


def build_vector_store(settings: AppSettings, client: QdrantClient) -> QdrantVectorStore:
    """
    Build ``QdrantVectorStore`` with text stored in payload for ``from_vector_store`` reload.

    Args:
        settings: Application settings.
        client: Qdrant client.

    Returns:
        Configured vector store.
    """
    return QdrantVectorStore(
        client=client,
        collection_name=settings.collection_name,
    )


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[NodeWithScore]],
    *,
    k: float = 60.0,
) -> List[NodeWithScore]:
    """
    Reciprocal rank fusion (same formula as LlamaIndex ``QueryFusionRetriever``).

    Args:
        result_lists: One ranked list per retriever or query variant.
        k: RRF constant (default 60).

    Returns:
        Fused ranked nodes with ``score`` set to fused RRF score.
    """
    fused_scores: dict = {}
    hash_to_node: dict = {}
    for nodes_with_scores in result_lists:
        sorted_ns = sorted(
            nodes_with_scores,
            key=lambda x: x.score or 0.0,
            reverse=True,
        )
        for rank, nws in enumerate(sorted_ns):
            h = nws.node.hash
            hash_to_node[h] = nws
            fused_scores[h] = fused_scores.get(h, 0.0) + 1.0 / (rank + k)
    ordered = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)
    out: List[NodeWithScore] = []
    for h in ordered:
        nws = hash_to_node[h]
        nws.score = fused_scores[h]
        out.append(nws)
    return out


def build_dense_retriever(
    index: VectorStoreIndex,
    *,
    similarity_top_k: int = 20,
) -> VectorIndexRetriever:
    """Create a dense retriever with configurable ``similarity_top_k``."""
    return index.as_retriever(similarity_top_k=similarity_top_k)


def build_bm25_retriever(
    nodes: Sequence,
    *,
    similarity_top_k: int = 20,
) -> BM25Retriever:
    """
    Build BM25 over the same nodes as Qdrant; English stopwords via ``language='en'`` (bm25s).

    Args:
        nodes: LlamaIndex nodes used at ingest time (or reloaded).
        similarity_top_k: BM25 top-k.

    Returns:
        ``BM25Retriever`` instance.
    """
    return BM25Retriever(
        nodes=list(nodes),
        similarity_top_k=similarity_top_k,
        language="en",
    )


def build_fusion_retriever(
    dense: VectorIndexRetriever,
    bm25: BM25Retriever,
    *,
    similarity_top_k: int = 50,
) -> QueryFusionRetriever:
    """
    RRF fusion of dense + BM25 with ``num_queries=1`` (no LLM query expansion).

    Per-retriever internal top-k should be set on ``dense`` and ``bm25`` (e.g. 20);
    ``similarity_top_k`` here caps the fused list length before rerank.

    Args:
        dense: Vector retriever.
        bm25: BM25 retriever.
        similarity_top_k: Final fused cutoff.

    Returns:
        ``QueryFusionRetriever`` in ``reciprocal_rerank`` mode.
    """
    return QueryFusionRetriever(
        [dense, bm25],
        num_queries=1,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=similarity_top_k,
        use_async=False,
        # ``QueryFusionRetriever`` 仍会解析 LLM；无 OPENAI_API_KEY 时用 Mock，避免纯检索路径报错。
        llm=MockLLM(),
    )


def build_reranker(settings: AppSettings, *, top_n: int = 8) -> SentenceTransformerRerank:
    """
    Cross-encoder reranker (default ``bge-reranker-base``).

    离线时与 ``build_embed_model`` 相同：设置 ``HF_HUB_OFFLINE=1`` 后需在缓存中已有对应 cross-encoder。
    """
    # LlamaIndex 的 SentenceTransformerRerank 未暴露 local_files_only；依赖 HF_HUB_OFFLINE 全局行为。
    return SentenceTransformerRerank(
        model=settings.rerank_model,
        top_n=top_n,
        trust_remote_code=True,
    )


def rerank_nodes(
    reranker: SentenceTransformerRerank,
    query_bundle: QueryBundle,
    nodes: List[NodeWithScore],
) -> List[NodeWithScore]:
    """Apply ``SentenceTransformerRerank.postprocess_nodes``."""
    return reranker.postprocess_nodes(nodes, query_bundle=query_bundle)


def load_index_from_qdrant(settings: AppSettings) -> VectorStoreIndex:
    """
    Reload ``VectorStoreIndex`` from an existing Qdrant collection.

    Args:
        settings: Application settings.

    Returns:
        Ready-to-query index.
    """
    rs = resolve_retrieval_settings(settings)
    client = build_qdrant_client(rs)
    vs = build_vector_store(rs, client)
    embed = build_embed_model(rs)
    return VectorStoreIndex.from_vector_store(vs, embed_model=embed)


def load_bm25_from_cache(path: str) -> BM25Retriever:
    """Load BM25 retriever from ``BM25Retriever.persist`` directory."""
    return BM25Retriever.from_persist_dir(path)


def apply_bm25_top_k(bm25: BM25Retriever, k: int) -> None:
    """
    将 BM25 的 ``similarity_top_k`` 设为 ``k``，且不超过语料文档数（bm25s 要求 k ≤ corpus size）。

    Args:
        bm25: 已加载的 BM25 检索器。
        k: 期望的 top-k。
    """
    n_docs = int(bm25.bm25.scores.get("num_docs", 0) or 0)
    if n_docs > 0 and k > n_docs:
        logger.warning(
            "BM25 similarity_top_k=%s 大于语料条数 %s，已降为 %s。",
            k,
            n_docs,
            n_docs,
        )
        bm25.similarity_top_k = n_docs
    else:
        bm25.similarity_top_k = k


_CATIA_ZH_ANSWER_TEMPLATE = PromptTemplate(
    "以下是 CATIA / 3DEXPERIENCE 离线帮助检索到的片段。请**仅根据**这些内容用**中文**作答；"
    "若片段不足以回答，请明确说明。引用来源时，在相应句子后使用方括号给出页面路径，例如 "
    "[generated/interfaces/System/interface_CATBaseUnknown_14959.htm]。\n\n"
    "---------------------\n{context_str}\n---------------------\n"
    "问题: {query_str}\n\n回答:"
)


def build_answer_engine(
    retriever: BaseRetriever,
    settings: AppSettings,
) -> RetrieverQueryEngine:
    """
    Build a ``RetrieverQueryEngine`` with OpenAI-compatible LLM (Qwen, etc.)，中文回答并引导标注 ``source_path``。

    Args:
        retriever: Final retriever (e.g. fusion or dense).
        settings: Application settings (API keys, model names).

    Returns:
        Query engine for ``.query(...)``.
    """
    from llama_index.llms.openai import OpenAI

    llm = OpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key or "dummy",
        api_base=settings.openai_api_base,
    )
    return RetrieverQueryEngine.from_args(
        retriever,
        llm=llm,
        response_mode="compact",
        text_qa_template=_CATIA_ZH_ANSWER_TEMPLATE,
    )


def apply_query_transform(transform, query_str: str) -> QueryBundle:
    """Run a query transform and return the resulting ``QueryBundle``."""
    return transform(query_str)
