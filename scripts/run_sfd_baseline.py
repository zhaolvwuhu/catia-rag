#!/usr/bin/env python3
"""
Phase 0: Run SFD-oriented retrieval smoke tests against manual RAG (A path).

Usage:
  cd /path/to/catia-rag && source .venv/bin/activate
  python scripts/run_sfd_baseline.py [--strict]

Exits 0 if at least one chunk per query matches expect_path_contains_any for >=70% queries
(or all if --strict). Exits 2 if manifest/Qdrant missing (ingest not run).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from catia_rag.config import AppSettings
from catia_rag.ingest import load_manifest
from catia_rag.query_service import QueryServiceError, run_retrieval


def _load_queries(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("queries") or [])


def _chunk_matches(chunk: dict, needles: list[str]) -> bool:
    sp = str(chunk.get("source_path") or "")
    text = str(chunk.get("text") or "") + sp
    return any(n.lower() in text.lower() for n in needles)


def main() -> int:
    parser = argparse.ArgumentParser(description="SFD baseline retrieval smoke tests.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require 100%% of queries to pass (default: 70%%).",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=_PROJECT_ROOT / "scripts" / "sfd_baseline_queries.json",
        help="Path to baseline JSON.",
    )
    parser.add_argument("--top-k", type=int, default=8, help="Retrieval top_k.")
    args = parser.parse_args()

    settings = AppSettings.from_env()
    manifest = load_manifest(settings)
    if not manifest:
        print("ERROR: No ingest manifest. Run: python -m catia_rag.ingest --subset-system", file=sys.stderr)
        return 2

    queries = _load_queries(args.queries)
    if not queries:
        print("ERROR: No queries in JSON.", file=sys.stderr)
        return 2

    print(f"embed_model (manifest): {manifest.get('embed_model')}")
    print(f"collection: {settings.collection_name}")
    print(f"fingerprint: {manifest.get('fingerprint')}")
    print("---")

    passed = 0
    for item in queries:
        q = item.get("query") or ""
        needles = list(item.get("expect_path_contains_any") or [])
        try:
            result = run_retrieval(
                settings,
                mode="fusion_cached",
                query=q,
                top_k=args.top_k,
            )
        except QueryServiceError as e:
            print(f"FAIL (service): {q!r} -> {e}")
            continue

        chunks = result.chunks
        ok = any(_chunk_matches(c, needles) for c in chunks) if chunks else False
        if ok:
            passed += 1
            print(f"PASS: {q!r}")
        else:
            preview = (chunks[0].get("source_path") if chunks else "(no chunks)")
            print(f"FAIL: {q!r} first_hit={preview!r}")

    threshold = 1.0 if args.strict else 0.7
    need = max(1, int(len(queries) * threshold + 0.999)) if not args.strict else len(queries)
    ok_total = passed >= need
    print("---")
    print(f"Result: {passed}/{len(queries)} passed (need >= {need} for threshold {threshold})")
    return 0 if ok_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
