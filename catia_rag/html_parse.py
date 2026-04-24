"""
Parse CATIA offline HTML help into plain text and metadata.

API pages under ``generated/interfaces`` get richer extraction: ``activateLink`` scripts
are replaced with type names, and ``dt.dtmethod`` blocks are prepended as signature lines.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

# Second argument of activateLink('...','TYPE') is the typelib name we want in text.
_RE_ACTIVATE_LINK = re.compile(
    r"<script[^>]*>\s*activateLink\(\s*'[^']*'\s*,\s*'([^']+)'\s*\)\s*[^<]*</script>",
    re.IGNORECASE | re.DOTALL,
)


def _framework_from_path(rel_posix: str) -> str:
    """Infer framework folder name from a relative POSIX path."""
    parts = rel_posix.split("/")
    if "generated" in parts and "interfaces" in parts:
        idx = parts.index("interfaces")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return ""


def _doc_kind(rel_posix: str) -> str:
    """Return ``api`` or ``narrative`` based on path."""
    return "api" if "generated/interfaces" in rel_posix else "narrative"


def _page_title(soup: BeautifulSoup) -> str:
    """Extract ``<title>`` text if present."""
    t = soup.title
    if t and t.string:
        return t.get_text(strip=True)
    return ""


def _table_to_pseudo_lines(table_tag: Any) -> List[str]:
    """
    Convert an HTML table to human- and model-friendly lines.

    Method index tables become ``Name — description``; generic tables become TSV-like rows.

    Args:
        table_tag: BeautifulSoup ``table`` node.

    Returns:
        Non-empty lines to append to document text.
    """
    lines: List[str] = []
    rows = table_tag.find_all("tr")
    if not rows:
        return lines
    header_cells = rows[0].find_all(["th", "td"])
    header_text = " ".join(c.get_text(" ", strip=True) for c in header_cells).lower()
    is_method_index = "method" in header_text and "index" in header_text

    for tr in rows[1:]:
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        texts = [c.get_text(" ", strip=True) for c in cells]
        texts = [t for t in texts if t]
        if not texts:
            continue
        if is_method_index and len(texts) >= 2:
            # Method index: left = name/link text, right = short description
            sig = f"{texts[0]} — {texts[1]}"
            lines.append(sig)
        elif len(texts) >= 3 and any("parameter" in header_text for _ in [0]) or "returns" in header_text:
            # Heuristic pseudo-signature row: Name, Type, In/Out
            lines.append(" | ".join(texts))
        else:
            lines.append("\t".join(texts))
    return lines


def _extract_method_signature_lines(main: Any) -> str:
    """
    Collect ``dt.dtmethod`` blocks as compact signature lines (already script-stripped in HTML).

    Args:
        main: BeautifulSoup subtree for ``main`` content.

    Returns:
        Newline-joined signatures, or empty string.
    """
    lines: List[str] = []
    for dt in main.find_all("dt", class_=lambda c: c and "dtmethod" in str(c).lower()):
        text = dt.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text)
        if len(text) > 3:
            lines.append(text)
    return "\n".join(lines)


def html_file_to_text_and_meta(path: Path, root: Path) -> Tuple[str, Dict[str, Any]]:
    """
    Read one HTML file and produce plain text plus metadata for indexing.

    Args:
        path: Absolute path to ``.htm`` / ``.html``.
        root: Corpus root used for ``source_path`` and framework inference.

    Returns:
        Tuple of (document text, metadata dict).
    """
    raw = path.read_bytes().decode("iso-8859-1", errors="replace")
    raw = _RE_ACTIVATE_LINK.sub(r"\1", raw)
    soup = BeautifulSoup(raw, "lxml")
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    meta: Dict[str, Any] = {
        "source_path": rel,
        "framework": _framework_from_path(rel),
        "doc_kind": _doc_kind(rel),
        "page_title": _page_title(soup),
    }
    main = soup.find("main", id="main") or soup.body
    if main is None:
        return "", meta

    root_el = main
    table_lines: List[str] = []
    for table in list(root_el.find_all("table")):
        table_lines.extend(_table_to_pseudo_lines(table))
        table.decompose()

    for tag in root_el(["script", "style"]):
        tag.decompose()
    for nav in root_el.find_all("nav"):
        nav.decompose()

    method_sigs = _extract_method_signature_lines(root_el)
    body_text = root_el.get_text("\n", strip=True)
    chunks: List[str] = []
    if table_lines:
        chunks.append("## Tables\n" + "\n".join(table_lines))
    if method_sigs:
        chunks.append("## Method signatures\n" + method_sigs)
    if body_text:
        chunks.append(body_text)
    text = "\n\n".join(c for c in chunks if c)
    return text, meta


def collect_paths_for_subset(
    root: Path,
    *,
    subset_system: bool = False,
    max_files: Optional[int] = None,
    extra_rel_paths: Optional[List[str]] = None,
) -> List[Path]:
    """
    Collect HTML paths for ingest according to MVP subset rules.

    Args:
        root: Help root directory.
        subset_system: If True, only ``generated/interfaces/System`` and ``SystemTS``.
        max_files: Optional cap after sorting (for quick tests).
        extra_rel_paths: Additional POSIX paths relative to ``root``.

    Returns:
        List of absolute ``Path`` objects to ingest.
    """
    paths: List[Path] = []
    if subset_system:
        for sub in ("generated/interfaces/System", "generated/interfaces/SystemTS"):
            d = root / sub
            if d.is_dir():
                paths.extend(d.rglob("*.htm"))
                paths.extend(d.rglob("*.html"))
    else:
        for ext in ("*.htm", "*.html"):
            paths.extend(root.rglob(ext))
    if extra_rel_paths:
        for rel in extra_rel_paths:
            p = (root / rel).resolve()
            if p.is_file():
                paths.append(p)
    paths = sorted({p.resolve() for p in paths if p.is_file()})
    if max_files is not None:
        paths = paths[:max_files]
    return paths
