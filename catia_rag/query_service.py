"""
Programmatic query API for HTTP layer and tests: mirrors ``query_cli`` retrieval modes without ``sys.exit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence

from llama_index.core.schema import NodeWithScore, QueryBundle

from catia_rag.config import AppSettings
from catia_rag.ingest import load_manifest
from catia_rag.pipeline import (
    apply_bm25_top_k,
    apply_query_transform,
    build_answer_engine,
    build_dense_retriever,
    build_fusion_retriever,
    build_reranker,
    load_bm25_from_cache,
    load_index_from_qdrant,
    rerank_nodes,
)
from catia_rag.query_cli import (
    retrieve_dense,
    retrieve_dual_dense_bm25,
    retrieve_hybrid_cached,
    retrieve_hybrid_dense_sparse_split,
    retrieve_with_hyde_branch,
)
from catia_rag.transforms import QwenJsonEnQueryTransform, build_qwen_llm

QueryMode = Literal["dense", "fusion_cached", "fusion_qwen", "answer"]


class QueryServiceError(Exception):
    """Raised when configuration or corpus state prevents a query."""

    pass


def _bm25_cache_dir(settings: AppSettings) -> str:
    """
    Resolve BM25 persist directory from ingest manifest fingerprint.

    Args:
        settings: Application settings.

    Returns:
        Absolute path string.

    Raises:
        QueryServiceError: If manifest or BM25 cache is missing.
    """
    manifest = load_manifest(settings)
    if not manifest or "fingerprint" not in manifest:
        raise QueryServiceError("No ingest manifest; run: python -m catia_rag.ingest --subset-system")
    fp = manifest["fingerprint"]
    p = settings.storage_dir / f"bm25_{fp}"
    if not p.is_dir():
        raise QueryServiceError(f"BM25 cache missing: {p}. Re-run ingest.")
    return str(p)


def nodes_to_chunks(nodes: Sequence[NodeWithScore], *, limit: int) -> List[Dict[str, Any]]:
    """
    Serialize retrieval nodes for JSON responses.

    Args:
        nodes: Scored nodes from LlamaIndex retrievers.
        limit: Max number of items.

    Returns:
        List of dicts with score, source_path, and text preview.
    """
    out: List[Dict[str, Any]] = []
    for nws in nodes[:limit]:
        meta = nws.node.metadata or {}
        src = meta.get("source_path", "")
        text = (nws.node.get_content() or "").strip()
        preview = text[:2000] if len(text) <= 2000 else text[:2000] + "…"
        out.append(
            {
                "score": float(nws.score or 0.0),
                "source_path": str(src),
                "text": text,
                "preview": preview,
            }
        )
    return out


@dataclass(frozen=True)
class QueryResult:
    """Structured result for REST / CLI consumers."""

    chunks: List[Dict[str, Any]]
    mode: str
    rewrite: Optional[Dict[str, str]] = None


def run_retrieval(
    settings: AppSettings,
    *,
    mode: QueryMode,
    query: str,
    top_k: int = 8,
    per_channel_k: int = 20,
    fusion_top_k: int = 50,
    dual_dense: bool = False,
    fusion_qwen_both_en: bool = False,
    hyde: bool = False,
) -> QueryResult:
    """
    Run retrieval-only modes (dense, fusion_cached, fusion_qwen).

    Args:
        settings: Application configuration.
        mode: Retrieval strategy.
        query: User question.
        top_k: Final number of chunks to return.
        per_channel_k: Per-channel retrieval depth.
        fusion_top_k: Fusion pool size before rerank.
        dual_dense: For fusion_qwen: triple RRF (zh dense, en dense, BM25).
        fusion_qwen_both_en: For fusion_qwen: use q_en for both dense and BM25.
        hyde: Append HyDE dense branch and rerank (needs API key).

    Returns:
        QueryResult with chunks and optional rewrite metadata.

    Raises:
        QueryServiceError: Missing keys, manifest, or BM25 cache.
    """
    q = query.strip()
    if not q:
        raise QueryServiceError("Query must not be empty.")

    nodes: List[NodeWithScore]
    rerank_q = q
    rewrite: Optional[Dict[str, str]] = None

    if mode == "dense":
        nodes = retrieve_dense(settings, q, top_k=top_k)
    elif mode == "fusion_cached":
        nodes = retrieve_hybrid_cached(
            settings,
            q,
            per_channel_k=per_channel_k,
            fusion_top_k=fusion_top_k,
            rerank_top_n=top_k,
        )
    elif mode == "fusion_qwen":
        if not settings.openai_api_key:
            raise QueryServiceError("OPENAI_API_KEY required for fusion_qwen (OpenAI-compatible endpoint).")
        llm = build_qwen_llm(settings)
        transform = QwenJsonEnQueryTransform(llm)
        qb_en = apply_query_transform(transform, q)
        q_en = qb_en.query_str
        rewrite = {"q_en": q_en}
        if dual_dense:
            nodes = retrieve_dual_dense_bm25(
                settings,
                q,
                q_en,
                per_channel_k=per_channel_k,
                fusion_top_k=fusion_top_k,
                rerank_top_n=top_k,
            )
        elif fusion_qwen_both_en:
            nodes = retrieve_hybrid_cached(
                settings,
                q_en,
                per_channel_k=per_channel_k,
                fusion_top_k=fusion_top_k,
                rerank_top_n=top_k,
                rerank_query=q_en,
            )
        else:
            nodes = retrieve_hybrid_dense_sparse_split(
                settings,
                q,
                q_en,
                per_channel_k=per_channel_k,
                fusion_top_k=fusion_top_k,
                rerank_top_n=top_k,
                rerank_query=q_en,
            )
        rerank_q = q_en
    elif mode == "answer":
        raise QueryServiceError("Use run_answer() for mode answer.")
    else:
        raise QueryServiceError(f"Unsupported mode: {mode}")

    if hyde:
        if not settings.openai_api_key:
            raise QueryServiceError("OPENAI_API_KEY required for HyDE.")
        nodes = retrieve_with_hyde_branch(settings, q, nodes, per_channel_k=per_channel_k)
        reranker = build_reranker(settings, top_n=top_k)
        nodes = rerank_nodes(reranker, QueryBundle(query_str=rerank_q), nodes)

    return QueryResult(chunks=nodes_to_chunks(nodes, limit=top_k), mode=mode, rewrite=rewrite)


def run_answer(
    settings: AppSettings,
    *,
    query: str,
    per_channel_k: int = 20,
    fusion_top_k: int = 50,
) -> str:
    """
    Run fusion retriever + LLM answer (compact).

    Args:
        settings: Application configuration.
        query: User question.
        per_channel_k: Dense/BM25 channel top-k.
        fusion_top_k: Fusion pool size.

    Returns:
        Answer text.

    Raises:
        QueryServiceError: If API key or corpus prerequisites are missing.
    """
    if not settings.openai_api_key:
        raise QueryServiceError("OPENAI_API_KEY required for answer mode.")
    q = query.strip()
    if not q:
        raise QueryServiceError("Query must not be empty.")
    bm25_path = _bm25_cache_dir(settings)
    index = load_index_from_qdrant(settings)
    dense = build_dense_retriever(index, similarity_top_k=per_channel_k)
    bm25 = load_bm25_from_cache(bm25_path)
    apply_bm25_top_k(bm25, per_channel_k)
    fusion = build_fusion_retriever(dense, bm25, similarity_top_k=fusion_top_k)
    engine = build_answer_engine(fusion, settings)
    resp = engine.query(q)
    text = getattr(resp, "response", None)
    if text is None:
        text = str(resp)
    return str(text).strip()
