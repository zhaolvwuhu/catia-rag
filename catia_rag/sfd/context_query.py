"""
Phase 3: Vector search over ``sfd_active_context`` with optional entity_group filter.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from catia_rag.config import AppSettings
from catia_rag.pipeline import build_embed_model, build_qdrant_client

logger = logging.getLogger(__name__)


def search_sfd_context(
    settings: AppSettings,
    query: str,
    *,
    top_k: int = 8,
    entity_group: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Dense search in B-path collection; returns payload + score.

    Args:
        settings: Application settings.
        query: Natural language or grid nickname.
        top_k: Number of hits.
        entity_group: If set, Qdrant filter on ``entity_group``.

    Returns:
        List of dicts: score, catia_id, entity_group, semantic_text, source_path-like fields.
    """
    q = (query or "").strip()
    if not q:
        return []

    embed = build_embed_model(settings)
    vec = embed.get_text_embedding(q)
    client: QdrantClient = build_qdrant_client(settings)
    coll = settings.sfd_context_collection

    if not client.collection_exists(coll):
        logger.warning("Qdrant collection %s does not exist; run context ingest.", coll)
        return []

    flt: Filter | None = None
    if entity_group:
        flt = Filter(must=[FieldCondition(key="entity_group", match=MatchValue(value=entity_group))])

    hits = client.search(
        collection_name=coll,
        query_vector=vec,
        limit=top_k,
        query_filter=flt,
        with_payload=True,
    )
    out: list[dict[str, Any]] = []
    for h in hits:
        pl = h.payload or {}
        out.append(
            {
                "score": float(h.score or 0.0),
                "catia_id": pl.get("catia_id", ""),
                "entity_group": pl.get("entity_group", ""),
                "semantic_text": pl.get("semantic_text", ""),
                "coordinate": pl.get("coordinate"),
                "session_meta_json": pl.get("session_meta_json", ""),
            }
        )
    return out


def resolve_alias_from_export(export_obj: dict, phrase: str) -> Optional[str]:
    """
    Exact match on ``semantic_aliases`` keys (Phase 3 shortcut).

    Args:
        export_obj: ExportGridIndex dict (optional in-memory).
        phrase: User phrase.

    Returns:
        ``catia_id`` if alias hit, else None.
    """
    aliases = export_obj.get("semantic_aliases") or {}
    if not isinstance(aliases, dict):
        return None
    p = phrase.strip()
    if p in aliases:
        return str(aliases[p])
    return None
