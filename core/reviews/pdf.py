"""Main-text cut of a submission PDF: pages 1 through the page holding the references heading.

Reviewers mostly judge the main text, and the cut roughly halves generation cost. The heading
is found by text extraction (PyMuPDF): the first page, from page 2 on, with a line that reads
only "References" or "Bibliography" (any case, optionally numbered, e.g. "7 REFERENCES").
That page is kept, so a section ending on it is not cut. When no such line is found, the full
PDF is kept and the fallback is recorded.

The cut is written deterministically (no new document id, fixed metadata), so re-running it
reproduces the same bytes; request cache keys still hash the *source* PDF and the page range
(:func:`pdf_key`), never the written file.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

HEADING_RE = re.compile(
    r"^\s*(?:\d{1,2}\.?\s+|[A-Z]\.?\s+)?(references|bibliography|references and notes)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pdf_key(source_sha256: str, pages_kept: int) -> str:
    """Content identity of a main-text cut: the source PDF hash and the kept page range."""
    return f"{source_sha256}:p1-{int(pages_kept)}"


def find_references_page(doc) -> int | None:
    """0-based index of the first page (from the second on) with a references heading line."""
    for i in range(1, doc.page_count):
        if HEADING_RE.search(doc[i].get_text("text") or ""):
            return i
    return None


def page_texts(pdf: bytes | str | Path, max_pages: int | None = None) -> list[str]:
    import pymupdf
    doc = pymupdf.open(stream=pdf, filetype="pdf") if isinstance(pdf, bytes) else pymupdf.open(pdf)
    n = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
    return [doc[i].get_text("text") or "" for i in range(n)]


def cut_main_text(src: bytes, out_path: str | Path) -> dict:
    """Write pages 1..references-page of ``src`` to ``out_path``; return the cut record."""
    import pymupdf
    doc = pymupdf.open(stream=src, filetype="pdf")
    n = doc.page_count
    ref = find_references_page(doc)
    keep = n if ref is None else ref + 1
    out = pymupdf.open()
    out.insert_pdf(doc, from_page=0, to_page=keep - 1)
    out.set_metadata({})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_path), garbage=3, deflate=True, no_new_id=True, reproducible=True)
    src_sha = sha256_bytes(src)
    return {"pages_total": int(n), "references_page": None if ref is None else int(ref + 1),
            "pages_kept": int(keep), "fallback_full": ref is None, "source_sha256": src_sha,
            "cut_sha256": sha256_bytes(out_path.read_bytes()), "pdf_key": pdf_key(src_sha, keep)}


def reencode_images(path: str | Path, *, dpi: int = 150, quality: int = 75) -> dict:
    """Downsample images above ``dpi`` and re-encode them as JPEG ``quality`` in place.

    The fallback for a main-text cut above the provider's PDF size limit (OpenAI accepts at most
    32 MB of file content per request); text and vector graphics are untouched.
    """
    import pymupdf
    path = Path(path)
    before = path.stat().st_size
    doc = pymupdf.open(str(path))
    doc.rewrite_images(dpi_threshold=dpi + 10, dpi_target=dpi, quality=quality)
    tmp = path.with_suffix(".tmp.pdf")
    doc.save(str(tmp), garbage=3, deflate=True, no_new_id=True, reproducible=True)
    doc.close()
    tmp.replace(path)
    return {"reencoded": True, "dpi": dpi, "quality": quality, "bytes_before": before,
            "bytes_after": path.stat().st_size, "cut_sha256": sha256_bytes(path.read_bytes())}
