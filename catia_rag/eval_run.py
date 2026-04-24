"""
Batch evaluation against ``eval_queries.json`` (Recall@k by gold_paths).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from llama_index.core.schema import NodeWithScore, QueryBundle

from catia_rag.config import AppSettings
from catia_rag.pipeline import (
    apply_bm25_top_k,
    apply_query_transform,
    build_dense_retriever,
    build_fusion_retriever,
    build_reranker,
    load_bm25_from_cache,
    load_index_from_qdrant,
    reciprocal_rank_fusion,
    rerank_nodes,
)
from catia_rag.query_cli import _bm25_cache_dir, retrieve_hybrid_dense_sparse_split
from catia_rag.transforms import QwenJsonEnQueryTransform, build_qwen_llm


def _format_topk_for_verbose(nodes: List[NodeWithScore], k: int) -> str:
    """将前 k 条结果的 rank、score、source_path 格式化为多行缩进文本（用于 --verbose）。"""
    lines: List[str] = []
    for i, nws in enumerate(nodes[:k], 1):
        sp = (nws.node.metadata or {}).get("source_path", "")
        lines.append(f"      {i}. score={nws.score:.4f} {sp}")
    return "\n".join(lines)


def _recall_at_k(
    nodes: List[NodeWithScore],
    entry: Dict[str, Any],
    k: int,
) -> bool:
    """True if any ``gold_paths`` appears in top-k ``source_path`` metadata."""
    gold_paths: List[str] = entry.get("gold_paths") or []
    if not gold_paths:
        return False
    top = nodes[:k]
    spaths = [
        (n.node.metadata or {}).get("source_path", "") for n in top
    ]
    for gp in gold_paths:
        for s in spaths:
            if gp in s or s.endswith(gp):
                return True
    return False


def _retrieve_fusion_then_rerank(
    fusion,
    reranker,
    query: str,
    *,
    rerank_query: str | None = None,
) -> List[NodeWithScore]:
    """
    使用已构建的融合检索器与重排序器执行单次查询（避免重复加载嵌入与 Qdrant）。

    Args:
        fusion: ``QueryFusionRetriever`` 实例。
        reranker: ``SentenceTransformerRerank`` 实例。
        query: 送入稠密/BM25 通道的查询字符串。
        rerank_query: 重排序用查询；默认与 ``query`` 相同。

    Returns:
        重排序后的 ``NodeWithScore`` 列表。
    """
    rq = rerank_query if rerank_query is not None else query
    fused = fusion.retrieve(QueryBundle(query_str=query))
    return rerank_nodes(reranker, QueryBundle(query_str=rq), fused)


def _retrieve_dual_dense_bm25_cached(
    dense,
    bm25,
    q_zh: str,
    q_en: str,
    reranker,
    *,
    fusion_top_k: int = 60,
) -> List[NodeWithScore]:
    """
    双路稠密 + BM25(en) RRF 后重排序（复用已构建的 retriever）。

    Args:
        dense: 稠密检索器。
        bm25: BM25 检索器（应对 ``q_en``）。
        q_zh: 中文查询。
        q_en: 英文查询（BM25 与 rerank）。
        reranker: 交叉编码器重排序器。
        fusion_top_k: RRF 融合后截断长度。

    Returns:
        重排序后的节点列表。
    """
    r_zh = dense.retrieve(QueryBundle(query_str=q_zh))
    r_en = dense.retrieve(QueryBundle(query_str=q_en))
    r_b = bm25.retrieve(QueryBundle(query_str=q_en))
    fused = reciprocal_rank_fusion([r_zh, r_en, r_b])[:fusion_top_k]
    return rerank_nodes(reranker, QueryBundle(query_str=q_en), fused)


def _run_compare_table(
    data: List[Dict[str, Any]],
    settings: AppSettings,
    *,
    top_k: int,
    fusion_qwen_both_en: bool,
    verbose: bool = False,
) -> None:
    """
    在同一批黄金问句上对比各 MVP 阶段检索 Recall@k，输出 Markdown 表与汇总。

    Args:
        data: ``eval_queries.json`` 解析后的列表。
        settings: 应用配置。
        top_k: k。
        fusion_qwen_both_en: ``fusion_qwen`` 是否 Dense/BM25 均用 q_en。
        verbose: 为 True 时，在表格外逐条打印各模式的 Top-k 路径与命中说明。
    """
    per_channel_k = 20
    fusion_top_k = 50
    dense_top_k = max(top_k, 20)
    rerank_top_n = max(top_k, 10)

    mode_labels: List[str] = ["dense", "fusion_cached"]
    has_llm = bool(settings.openai_api_key)
    if has_llm:
        mode_labels.extend(["fusion_qwen", "dual"])

    recall: Dict[str, int] = {m: 0 for m in mode_labels}

    index = load_index_from_qdrant(settings)
    dense_wide = build_dense_retriever(index, similarity_top_k=dense_top_k)
    dense_narrow = build_dense_retriever(index, similarity_top_k=per_channel_k)
    bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
    apply_bm25_top_k(bm25, per_channel_k)
    fusion = build_fusion_retriever(dense_narrow, bm25, similarity_top_k=fusion_top_k)
    reranker = build_reranker(settings, top_n=rerank_top_n)

    transform: QwenJsonEnQueryTransform | None = None
    if has_llm:
        transform = QwenJsonEnQueryTransform(build_qwen_llm(settings))

    header = "| id | category | " + " | ".join(mode_labels) + " |"
    sep = "|" + "|".join(["---"] * (2 + len(mode_labels))) + "|"
    print(header)
    print(sep)

    for entry in data:
        q = entry["query_zh"]
        if verbose:
            gps = entry.get("gold_paths") or []
            print(f"\n=== {entry.get('id')} category={entry.get('category')} ===")
            print(f"query_zh: {q}")
            print(f"gold_paths: {gps}")
        row: List[str] = [str(entry.get("id", "")), str(entry.get("category", ""))]
        for mode in mode_labels:
            if mode == "dense":
                nodes = dense_wide.retrieve(QueryBundle(query_str=q))
            elif mode == "fusion_cached":
                nodes = _retrieve_fusion_then_rerank(fusion, reranker, q)
            elif mode == "fusion_qwen":
                assert transform is not None
                qb = apply_query_transform(transform, q)
                q_en = qb.query_str
                if verbose:
                    print(f"  (fusion_qwen) q_en from LLM JSON: {q_en!r}")
                if fusion_qwen_both_en:
                    nodes = _retrieve_fusion_then_rerank(fusion, reranker, q_en, rerank_query=q_en)
                else:
                    nodes = retrieve_hybrid_dense_sparse_split(
                        settings,
                        q,
                        q_en,
                        per_channel_k=per_channel_k,
                        fusion_top_k=fusion_top_k,
                        rerank_top_n=rerank_top_n,
                        rerank_query=q_en,
                    )
            else:
                assert transform is not None
                qb = apply_query_transform(transform, q)
                if verbose:
                    print(f"  (dual) q_en from LLM JSON: {qb.query_str!r}")
                nodes = _retrieve_dual_dense_bm25_cached(
                    dense_narrow,
                    bm25,
                    q,
                    qb.query_str,
                    reranker,
                    fusion_top_k=60,
                )
            ok = _recall_at_k(nodes, entry, top_k)
            recall[mode] += int(ok)
            row.append("OK" if ok else "MISS")
            if verbose:
                hit = "HIT" if ok else "MISS"
                print(f"  -- {mode} [{hit}] Recall@{top_k} 判定: 若 top-{top_k} 中任一 source_path 包含 gold_paths 子串则 OK")
                print(_format_topk_for_verbose(nodes, top_k))
        print("| " + " | ".join(row) + " |")

    print()
    for m in mode_labels:
        h = recall[m]
        print(f"Recall@{top_k} {m}: {h}/{len(data)} = {h / max(len(data), 1):.2%}")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run eval_queries.json against retrieval modes")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "eval_queries.json",
    )
    parser.add_argument("--mode", choices=("dense", "fusion_cached", "fusion_qwen", "dual"), default="dense")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run dense + fusion_cached + fusion_qwen + dual (if API key) and print a Markdown comparison table",
    )
    parser.add_argument(
        "--fusion-qwen-both-en",
        action="store_true",
        help="fusion_qwen / --compare: use q_en for both Dense and BM25 (default: Dense=q_zh, BM25=q_en)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="With --compare: print per-query gold_paths and each mode's top-k paths/scores (computation trace)",
    )
    args = parser.parse_args(argv)
    data = json.loads(args.eval_file.read_text(encoding="utf-8"))
    settings = AppSettings.from_env()

    if args.compare:
        _run_compare_table(
            data,
            settings,
            top_k=args.top_k,
            fusion_qwen_both_en=args.fusion_qwen_both_en,
            verbose=args.verbose,
        )
        return

    per_channel_k = 20
    fusion_top_k = 50
    dense_top_k = max(args.top_k, 20)
    rerank_top_n = max(args.top_k, 10)

    hits = 0

    if args.mode == "dense":
        index = load_index_from_qdrant(settings)
        dense_r = build_dense_retriever(index, similarity_top_k=dense_top_k)
        for entry in data:
            q = entry["query_zh"]
            nodes = dense_r.retrieve(QueryBundle(query_str=q))
            ok = _recall_at_k(nodes, entry, args.top_k)
            hits += int(ok)
            status = "OK" if ok else "MISS"
            print(f"{status} {entry.get('id')} cat={entry.get('category')} k={args.top_k} q={q[:48]}...")
    elif args.mode == "fusion_cached":
        index = load_index_from_qdrant(settings)
        dense_r = build_dense_retriever(index, similarity_top_k=per_channel_k)
        bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
        apply_bm25_top_k(bm25, per_channel_k)
        fusion = build_fusion_retriever(dense_r, bm25, similarity_top_k=fusion_top_k)
        reranker = build_reranker(settings, top_n=rerank_top_n)
        for entry in data:
            q = entry["query_zh"]
            nodes = _retrieve_fusion_then_rerank(fusion, reranker, q)
            ok = _recall_at_k(nodes, entry, args.top_k)
            hits += int(ok)
            status = "OK" if ok else "MISS"
            print(f"{status} {entry.get('id')} cat={entry.get('category')} k={args.top_k} q={q[:48]}...")
    elif args.mode == "fusion_qwen":
        if not settings.openai_api_key:
            sys.exit("OPENAI_API_KEY required for fusion_qwen eval")
        llm = build_qwen_llm(settings)
        transform = QwenJsonEnQueryTransform(llm)
        fusion = None
        reranker = build_reranker(settings, top_n=rerank_top_n)
        if args.fusion_qwen_both_en:
            index = load_index_from_qdrant(settings)
            dense_r = build_dense_retriever(index, similarity_top_k=per_channel_k)
            bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
            apply_bm25_top_k(bm25, per_channel_k)
            fusion = build_fusion_retriever(dense_r, bm25, similarity_top_k=fusion_top_k)
        for entry in data:
            q = entry["query_zh"]
            qb = apply_query_transform(transform, q)
            q_en = qb.query_str
            if args.fusion_qwen_both_en:
                assert fusion is not None
                nodes = _retrieve_fusion_then_rerank(fusion, reranker, q_en, rerank_query=q_en)
            else:
                nodes = retrieve_hybrid_dense_sparse_split(
                    settings,
                    q,
                    q_en,
                    per_channel_k=per_channel_k,
                    fusion_top_k=fusion_top_k,
                    rerank_top_n=rerank_top_n,
                    rerank_query=q_en,
                )
            ok = _recall_at_k(nodes, entry, args.top_k)
            hits += int(ok)
            status = "OK" if ok else "MISS"
            print(f"{status} {entry.get('id')} cat={entry.get('category')} k={args.top_k} q={q[:48]}...")
    else:
        if not settings.openai_api_key:
            sys.exit("OPENAI_API_KEY required for dual eval")
        index = load_index_from_qdrant(settings)
        dense_r = build_dense_retriever(index, similarity_top_k=per_channel_k)
        bm25 = load_bm25_from_cache(_bm25_cache_dir(settings))
        apply_bm25_top_k(bm25, per_channel_k)
        reranker = build_reranker(settings, top_n=rerank_top_n)
        llm = build_qwen_llm(settings)
        transform = QwenJsonEnQueryTransform(llm)
        for entry in data:
            q = entry["query_zh"]
            qb = apply_query_transform(transform, q)
            nodes = _retrieve_dual_dense_bm25_cached(
                dense_r,
                bm25,
                q,
                qb.query_str,
                reranker,
                fusion_top_k=60,
            )
            ok = _recall_at_k(nodes, entry, args.top_k)
            hits += int(ok)
            status = "OK" if ok else "MISS"
            print(f"{status} {entry.get('id')} cat={entry.get('category')} k={args.top_k} q={q[:48]}...")

    print(f"\nRecall@{args.top_k}: {hits}/{len(data)} = {hits / max(len(data), 1):.2%}")


if __name__ == "__main__":
    main()
