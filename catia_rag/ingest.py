"""
Ingest offline HTML help into Qdrant (dense) and persist BM25 + manifest (corpus fingerprint).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode

from catia_rag.config import AppSettings
from catia_rag.corpus_hash import compute_corpus_fingerprint
from catia_rag.html_parse import collect_paths_for_subset, html_file_to_text_and_meta
from catia_rag.pipeline import (
    build_bm25_retriever,
    build_embed_model,
    build_qdrant_client,
    build_vector_store,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MANIFEST_NAME = "ingest_manifest.json"


def _manifest_path(settings: AppSettings) -> Path:
    return settings.storage_dir / MANIFEST_NAME


def _bm25_dir(settings: AppSettings, fingerprint: str) -> Path:
    return settings.storage_dir / f"bm25_{fingerprint}"


def load_manifest(settings: AppSettings) -> Dict[str, Any] | None:
    """Load ingest manifest if present."""
    p = _manifest_path(settings)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_manifest(settings: AppSettings, payload: Dict[str, Any]) -> None:
    """Write ingest manifest atomically."""
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    p = _manifest_path(settings)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def documents_from_paths(root: Path, paths: List[Path]) -> List[Document]:
    """
    Parse HTML paths into ``Document`` objects (skip empty).

    Args:
        root: Corpus root.
        paths: Files to parse.

    Returns:
        List of ``Document`` instances with metadata.
    """
    docs: List[Document] = []
    for path in paths:
        text, meta = html_file_to_text_and_meta(path, root)
        if not text.strip():
            logger.warning("Skipping empty extract: %s", path)
            continue
        docs.append(Document(text=text, metadata=meta))
    return docs


def run_ingest(
    settings: AppSettings,
    *,
    paths: List[Path],
    force: bool = False,
    skip_if_same: bool = False,
    subset_system: bool = False,
    max_files: int | None = None,
) -> Tuple[str, int]:
    """
    Run full ingest: embed + Qdrant upsert, BM25 build, persist, manifest.

    Args:
        settings: Application settings.
        paths: HTML files to include.
        force: If True, recreate Qdrant collection and ignore cache.
        skip_if_same: If fingerprint matches manifest and cache exists, skip (unless ``force``).
        subset_system: Whether this ingest used ``--subset-system`` (stored in manifest).
        max_files: Optional ``--max-files`` cap (stored in manifest when set).

    Returns:
        Tuple of (fingerprint hex, node count).
    """
    root = settings.catia_html_root.resolve()
    fingerprint = compute_corpus_fingerprint(root, paths)
    bm25_path = _bm25_dir(settings, fingerprint)
    manifest = load_manifest(settings)

    if (
        not force
        and skip_if_same
        and manifest
        and manifest.get("fingerprint") == fingerprint
        and bm25_path.is_dir()
    ):
        logger.info("Fingerprint %s unchanged; skip ingest (--skip-if-same).", fingerprint)
        return fingerprint, int(manifest.get("num_nodes", 0))

    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    docs = documents_from_paths(root, paths)
    if not docs:
        raise SystemExit("No documents produced; check CATIA_HTML_ROOT and subset paths.")

    embed_model = build_embed_model(settings)
    client = build_qdrant_client(settings)

    if force:
        try:
            client.delete_collection(settings.collection_name)
            logger.info("Deleted collection %s", settings.collection_name)
        except Exception as exc:  # noqa: BLE001
            logger.debug("delete_collection: %s", exc)

    # Build vector store *after* optional delete so QdrantVectorStore sees correct
    # collection existence (local mode would otherwise skip _create_collection on add).
    vector_store = build_vector_store(settings, client)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # One TextNode per page so BM25/Qdrant share identical payloads (Qdrant local mode
    # does not populate index.docstore; do not rely on docstore for BM25).
    nodes: List[TextNode] = []
    for i, doc in enumerate(docs):
        nodes.append(
            TextNode(
                text=doc.text,
                metadata=dict(doc.metadata),
                id_=doc.doc_id or f"catia_doc_{i}",
            )
        )
    logger.info("Indexing %s nodes into Qdrant...", len(nodes))
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    logger.info("Building BM25 over %s nodes...", len(nodes))
    bm25 = build_bm25_retriever(nodes, similarity_top_k=20)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    if bm25_path.exists():
        import shutil

        shutil.rmtree(bm25_path)
    bm25.persist(str(bm25_path))

    probe_vec = embed_model.get_text_embedding(" ")
    embed_dim = len(probe_vec)

    manifest_payload: Dict[str, Any] = {
        "fingerprint": fingerprint,
        "collection_name": settings.collection_name,
        "num_nodes": len(nodes),
        "embed_model": settings.embed_model,
        "embed_dim": embed_dim,
        "catia_html_root": str(root),
        "subset_system": subset_system,
        "files": [str(p.relative_to(root)) for p in paths],
    }
    if max_files is not None:
        manifest_payload["max_files_cap"] = max_files
    save_manifest(settings, manifest_payload)
    logger.info("Done. fingerprint=%s nodes=%s bm25=%s", fingerprint, len(nodes), bm25_path)
    return fingerprint, len(nodes)


def main(argv: List[str] | None = None) -> None:
    """CLI entry for ingest."""
    parser = argparse.ArgumentParser(description="Ingest CATIA HTML help into Qdrant + BM25 cache.")
    parser.add_argument(
        "--subset-system",
        action="store_true",
        help="Only ingest generated/interfaces/System and SystemTS (MVP default).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Cap number of files after sort (debug).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate Qdrant collection and BM25 cache.",
    )
    parser.add_argument(
        "--skip-if-same",
        action="store_true",
        help="If corpus fingerprint matches manifest, skip work.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print file count + corpus fingerprint (MD5 over paths+bytes), no embedding.",
    )
    args = parser.parse_args(argv)
    settings = AppSettings.from_env()
    paths = collect_paths_for_subset(
        settings.catia_html_root,
        subset_system=args.subset_system,
        max_files=args.max_files,
    )
    if not paths:
        sys.exit(f"No HTML files under {settings.catia_html_root}")
    root = settings.catia_html_root.resolve()
    if args.dry_run:
        fp = compute_corpus_fingerprint(root, paths)
        info = {
            "num_files": len(paths),
            "fingerprint": fp,
            "subset_system": args.subset_system,
            "catia_html_root": str(root),
        }
        if args.max_files is not None:
            info["max_files_cap"] = args.max_files
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return
    run_ingest(
        settings,
        paths=paths,
        force=args.force,
        skip_if_same=args.skip_if_same,
        subset_system=args.subset_system,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()
