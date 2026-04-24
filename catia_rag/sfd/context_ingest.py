"""
Phase 3: Flatten ExportGridIndex JSON and upsert points into Qdrant ``sfd_active_context`` collection.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Iterator

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from catia_rag.config import AppSettings
from catia_rag.pipeline import build_embed_model, build_qdrant_client

logger = logging.getLogger(__name__)


def iter_grid_points(export_obj: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """
    Yield one record per grid entry for vector indexing.

    Args:
        export_obj: ExportGridIndex root object.

    Yields:
        Dicts with keys: catia_id, entity_group, coordinate, semantic_text, session_meta_json.
    """
    session_meta = export_obj.get("session_meta") or {}
    sm_json = json.dumps(session_meta, ensure_ascii=False)
    gd = export_obj.get("grid_dictionary") or {}
    if not isinstance(gd, dict):
        return
    for entity_group, items in gd.items():
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            cid = it.get("id")
            if not cid:
                continue
            name = str(it.get("name") or "")
            coord = it.get("coord_x")
            if coord is None:
                coord = it.get("coord_y")
            if coord is None:
                coord = it.get("coord_z")
            unit = str(it.get("unit") or "mm")
            semantic = it.get("semantic_text")
            if not semantic:
                semantic = (
                    f"{entity_group} 参考 {name}，标识 {cid}，坐标约 {coord} {unit}。"
                    f" Transverse longitudinal deck bulkhead frame."
                )
            yield {
                "catia_id": str(cid),
                "entity_group": str(entity_group),
                "coordinate": float(coord) if coord is not None else None,
                "semantic_text": str(semantic),
                "session_meta_json": sm_json,
            }


def ingest_grid_export(
    settings: AppSettings,
    json_path: Path,
    *,
    recreate_collection: bool = False,
) -> int:
    """
    Embed ``semantic_text`` and upsert into ``settings.sfd_context_collection``.

    Args:
        settings: App settings (Qdrant, embed model, collection name).
        json_path: Path to ExportGridIndex JSON.
        recreate_collection: If True, delete collection first.

    Returns:
        Number of points written.
    """
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Export JSON root must be object")

    embed = build_embed_model(settings)
    probe = embed.get_text_embedding(" ")
    dim = len(probe)
    client: QdrantClient = build_qdrant_client(settings)
    coll = settings.sfd_context_collection

    if recreate_collection:
        try:
            client.delete_collection(coll)
        except Exception as exc:  # noqa: BLE001
            logger.debug("delete_collection %s: %s", coll, exc)

    if not client.collection_exists(coll):
        client.create_collection(
            collection_name=coll,
            vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
        )

    points: list[qm.PointStruct] = []
    for rec in iter_grid_points(raw):
        vec = embed.get_text_embedding(rec["semantic_text"])
        pid = str(uuid.uuid4())
        payload = {
            "source_type": "project_grid_dict",
            "catia_id": rec["catia_id"],
            "entity_group": rec["entity_group"],
            "coordinate": rec["coordinate"],
            "semantic_text": rec["semantic_text"],
            "session_meta_json": rec["session_meta_json"],
        }
        points.append(qm.PointStruct(id=pid, vector=vec, payload=payload))

    if points:
        client.upsert(collection_name=coll, points=points, wait=True)
    logger.info("Ingested %s points into %s", len(points), coll)
    return len(points)
