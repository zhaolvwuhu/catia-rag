"""
Corpus fingerprinting for aligning Qdrant builds with BM25 cache files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, List


def iter_html_files(root: Path) -> List[Path]:
    """
    List all ``.htm`` and ``.html`` files under ``root``, sorted for stable hashing.

    Args:
        root: Directory to walk.

    Returns:
        Sorted list of file paths.
    """
    paths: List[Path] = []
    for ext in ("*.htm", "*.html"):
        paths.extend(root.rglob(ext))
    return sorted({p.resolve() for p in paths})


def compute_corpus_fingerprint(root: Path, files: Iterable[Path]) -> str:
    """
    Compute an MD5 fingerprint over relative paths and raw file bytes.

    Any change to included files or content invalidates the fingerprint so BM25
    on-disk cache can be rebuilt together with Qdrant.

    Args:
        root: Corpus root (used to compute relative paths).
        files: Files included in this ingest (already resolved paths under ``root``).

    Returns:
        32-character hex MD5 digest.
    """
    root = root.resolve()
    h = hashlib.md5()
    for path in sorted({Path(p).resolve() for p in files}):
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()
