"""
PDF utility helpers — filename sanitization, metadata extraction, section splitting.
"""

import re
from pathlib import Path


def sanitize_filename(title: str, max_length: int = 120) -> str:
    """Turn a paper title into a safe, readable filename (no extension)."""
    name = re.sub(r'[^\w\s-]', '', title)
    name = re.sub(r'\s+', '_', name.strip())
    return name[:max_length]


def ensure_data_dirs() -> dict:
    """Create and return all data directories used by the agent."""
    base = Path(__file__).resolve().parents[1] / "data"
    dirs = {
        "pdfs": base / "pdfs",
        "reports": base / "reports",
        "logs": base / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return {k: str(v) for k, v in dirs.items()}


def get_pdf_metadata(pdf_path: str) -> dict:
    """Extract basic metadata from a PDF file using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        meta = doc.metadata
        doc.close()
        return {
            "title": meta.get("title", ""),
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "page_count": doc.page_count,
            "file_size_kb": round(Path(pdf_path).stat().st_size / 1024, 1),
        }
    except Exception as e:
        return {"error": str(e)}


def list_downloaded_pdfs() -> list:
    """Return a list of all PDFs in the data/pdfs directory."""
    pdfs_dir = Path(__file__).resolve().parents[1] / "data" / "pdfs"
    if not pdfs_dir.exists():
        return []
    return sorted([str(p) for p in pdfs_dir.glob("*.pdf")])
