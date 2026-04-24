"""
Interactive and batch query CLI: dense, hybrid (BM25 cache + dense), Qwen JSON rewrite, optional HyDE, answer mode.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Sequence

from llama_index.core.indices.query.query_transform.base import HyDEQueryTransform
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
    reciprocal_rank_fusion,
    rerank_nodes,
)
from catia_rag.transforms import QwenJsonEnQueryTransform, build_qwen_llm

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _bm25_cache_dir(settings: AppSettings) -> str:
    manifest = load_manifest(settings)
    if not manifest or "fingerprint" not in manifest:
        sys.exit("No ingest manifest; run: python -m catia_rag.ingest --subset-system")
    fp = manifest["fingerprint"]
    p = settings.storage_dir / f"bm25_{fp}"
    if not p.is_dir():
        sys.exit(f"BM25 cache missing: {p}. Re-run ingest.")
    return str(p)


def _print_nodes(nodes: Sequence[NodeWithScore], *, limit: int = 8) -> None:
    for i, nws in enumerate(nodes[:limit], 1):
        meta = nws.node.metadata or {}
        src = meta.get("source_path", "")
        preview = (nws.node.get_content() or "")[:400].replace("\n", " ")
        print(f"{i}. score={nws.score:.4f} path={src}")
        print(f"   {preview}...")


def retrieve_dense(
    settings: AppSettings,
    query: str,
    *,
    top_k: int = 8,
) -> List[NodeWithScore]:
    """MVP-0: dense only."""
    index = load_index_from_qdrant(settings)
    retriever = build_dense_retriever(index, similarity_top_k=top_k)
    return retriever.retrieve(QueryBundle(query_str=query))


def retrieve_hybrid_cached(
    settings: AppSettings,
    query: str,
    *,
    per_channel_k: int = 20,
    fusion_top_k: int = 50,
    rerank_top_n: int = 8,
    rerank_query: str | None = None,
) -> List[NodeWithScore]:
    """MVP-1: Qdrant dense + on-disk BM25, RRF, cross-encoder rerank."""
    index = load_index_from_qdrant(settings)
    dense = build_dense_retriever(index, similarity_top_k=per_channel_k)
    bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
    apply_bm25_top_k(bm25, per_channel_k)
    fusion = build_fusion_retriever(dense, bm25, similarity_top_k=fusion_top_k)
    bundle = QueryBundle(query_str=query)
    fused = fusion.retrieve(bundle)
    reranker = build_reranker(settings, top_n=rerank_top_n)
    rq = rerank_query if rerank_query else query
    return rerank_nodes(reranker, QueryBundle(query_str=rq), fused)


def retrieve_hybrid_dense_sparse_split(
    settings: AppSettings,
    q_dense: str,
    q_sparse: str,
    *,
    per_channel_k: int = 20,
    fusion_top_k: int = 50,
    rerank_top_n: int = 8,
    rerank_query: str | None = None,
) -> List[NodeWithScore]:
    """
    MVP-2：稠密通道与稀疏通道使用不同查询串（典型：Dense=q_zh 多语向量，BM25=q_en 英文词项），RRF 后 Rerank。

    Args:
        settings: 应用配置。
        q_dense: 送入向量检索的查询（如中文原句）。
        q_sparse: 送入 BM25 的查询（如 JSON 改写得到的 ``q_en``）。
        per_channel_k: 各通道内部 top-k。
        fusion_top_k: RRF 融合后截断长度。
        rerank_top_n: 交叉编码器重排保留条数。
        rerank_query: 重排所用查询文本；默认使用 ``q_sparse``。

    Returns:
        重排后的 ``NodeWithScore`` 列表。
    """
    index = load_index_from_qdrant(settings)
    dense = build_dense_retriever(index, similarity_top_k=per_channel_k)
    bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
    apply_bm25_top_k(bm25, per_channel_k)
    r_d = dense.retrieve(QueryBundle(query_str=q_dense))
    r_b = bm25.retrieve(QueryBundle(query_str=q_sparse))
    fused = reciprocal_rank_fusion([r_d, r_b])[:fusion_top_k]
    reranker = build_reranker(settings, top_n=rerank_top_n)
    rq = rerank_query if rerank_query is not None else q_sparse
    return rerank_nodes(reranker, QueryBundle(query_str=rq), fused)


def retrieve_dual_dense_bm25(
    settings: AppSettings,
    q_zh: str,
    q_en: str,
    *,
    per_channel_k: int = 20,
    fusion_top_k: int = 60,
    rerank_top_n: int = 8,
) -> List[NodeWithScore]:
    """Optional: RRF over dense(q_zh), dense(q_en), BM25(q_en), then rerank with q_en."""
    index = load_index_from_qdrant(settings)
    dense = build_dense_retriever(index, similarity_top_k=per_channel_k)
    bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
    apply_bm25_top_k(bm25, per_channel_k)
    r_zh = dense.retrieve(QueryBundle(query_str=q_zh))
    r_en = dense.retrieve(QueryBundle(query_str=q_en))
    r_b = bm25.retrieve(QueryBundle(query_str=q_en))
    fused = reciprocal_rank_fusion([r_zh, r_en, r_b])[:fusion_top_k]
    reranker = build_reranker(settings, top_n=rerank_top_n)
    return rerank_nodes(reranker, QueryBundle(query_str=q_en), fused)


def retrieve_with_hyde_branch(
    settings: AppSettings,
    query: str,
    base_nodes: List[NodeWithScore],
    *,
    per_channel_k: int = 20,
) -> List[NodeWithScore]:
    """RRF base retrieval with an extra dense branch using a HyDE hypothetical passage."""
    llm = build_qwen_llm(settings)
    hyde = HyDEQueryTransform(llm=llm, include_original=False)
    qb = hyde.run(query)
    index = load_index_from_qdrant(settings)
    dense = build_dense_retriever(index, similarity_top_k=per_channel_k)
    hypo = (qb.custom_embedding_strs or [query])[0]
    hyde_nodes = dense.retrieve(QueryBundle(query_str=hypo))
    return reciprocal_rank_fusion([base_nodes, hyde_nodes])


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CATIA RAG query CLI")
    parser.add_argument(
        "--mode",
        choices=("dense", "fusion_cached", "fusion", "hybrid", "fusion_qwen", "answer"),
        default="dense",
        help="fusion/hybrid/fusion_cached: BM25 from ingest cache + dense; fusion_qwen: JSON rewrite then hybrid(en)",
    )
    parser.add_argument("--query", "-q", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--per-channel-k", type=int, default=20)
    parser.add_argument("--fusion-top-k", type=int, default=50)
    parser.add_argument("--dual-dense", action="store_true", help="With fusion_qwen: RRF zh+en dense + BM25(en)")
    parser.add_argument(
        "--fusion-qwen-both-en",
        action="store_true",
        help="With fusion_qwen: Dense 与 BM25 均使用 q_en（默认：Dense=q_zh，BM25=q_en）",
    )
    parser.add_argument("--hyde", action="store_true", help="RRF with HyDE dense branch (needs LLM API)")
    args = parser.parse_args(argv)
    settings = AppSettings.from_env()

    mode = args.mode
    if mode in ("fusion", "hybrid"):
        mode = "fusion_cached"

    nodes: List[NodeWithScore]
    rerank_q = args.query

    if mode == "dense":
        nodes = retrieve_dense(settings, args.query, top_k=args.top_k)
    elif mode == "fusion_cached":
        nodes = retrieve_hybrid_cached(
            settings,
            args.query,
            per_channel_k=args.per_channel_k,
            fusion_top_k=args.fusion_top_k,
            rerank_top_n=args.top_k,
        )
    elif mode == "fusion_qwen":
        if not settings.openai_api_key:
            sys.exit("OPENAI_API_KEY required for fusion_qwen (OpenAI-compatible Qwen endpoint)")
        llm = build_qwen_llm(settings)
        transform = QwenJsonEnQueryTransform(llm)
        qb_en = apply_query_transform(transform, args.query)
        q_en = qb_en.query_str
        if args.dual_dense:
            nodes = retrieve_dual_dense_bm25(
                settings,
                args.query,
                q_en,
                per_channel_k=args.per_channel_k,
                fusion_top_k=args.fusion_top_k,
                rerank_top_n=args.top_k,
            )
        elif args.fusion_qwen_both_en:
            nodes = retrieve_hybrid_cached(
                settings,
                q_en,
                per_channel_k=args.per_channel_k,
                fusion_top_k=args.fusion_top_k,
                rerank_top_n=args.top_k,
                rerank_query=q_en,
            )
        else:
            nodes = retrieve_hybrid_dense_sparse_split(
                settings,
                args.query,
                q_en,
                per_channel_k=args.per_channel_k,
                fusion_top_k=args.fusion_top_k,
                rerank_top_n=args.top_k,
                rerank_query=q_en,
            )
        rerank_q = q_en
    elif mode == "answer":
        if not settings.openai_api_key:
            sys.exit("OPENAI_API_KEY required for --mode answer")
        index = load_index_from_qdrant(settings)
        dense = build_dense_retriever(index, similarity_top_k=args.per_channel_k)
        bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
        apply_bm25_top_k(bm25, args.per_channel_k)
        fusion = build_fusion_retriever(dense, bm25, similarity_top_k=args.fusion_top_k)
        engine = build_answer_engine(fusion, settings)
        resp = engine.query(args.query)
        print(resp)
        return
    else:
        sys.exit(f"Unknown mode {args.mode}")

    if args.hyde:
        if not settings.openai_api_key:
            sys.exit("OPENAI_API_KEY required for --hyde")
        nodes = retrieve_with_hyde_branch(settings, args.query, nodes, per_channel_k=args.per_channel_k)
        reranker = build_reranker(settings, top_n=args.top_k)
        nodes = rerank_nodes(reranker, QueryBundle(query_str=rerank_q), nodes)

    _print_nodes(nodes, limit=args.top_k)


if __name__ == "__main__":
    main()
