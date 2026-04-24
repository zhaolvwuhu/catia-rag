"""
CLI: ingest ExportGridIndex into Qdrant B collection.

Usage:
  python -m catia_rag.sfd.context_cli ingest sample_data/export_grid_index.sample.json [--recreate]
"""

from __future__ import annotations

import argparse
import logging
import sys

from catia_rag.config import AppSettings
from catia_rag.sfd.context_ingest import ingest_grid_export


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="SFD context Qdrant ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="Upsert grid export JSON")
    ing.add_argument("json_path", help="Path to ExportGridIndex JSON")
    ing.add_argument("--recreate", action="store_true", help="Delete collection first")
    args = p.parse_args(argv)

    if args.cmd == "ingest":
        settings = AppSettings.from_env()
        from pathlib import Path

        n = ingest_grid_export(settings, Path(args.json_path), recreate_collection=args.recreate)
        print(f"Ingested {n} points into {settings.sfd_context_collection}")


if __name__ == "__main__":
    main(sys.argv[1:])
