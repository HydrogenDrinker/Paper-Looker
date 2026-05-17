"""
PDF Parser tool — reads downloaded PDFs and returns clean Markdown text.

Two modes:
  1. Cloud (default): LlamaParse via llama-cloud — best quality for academic papers.
  2. Local fallback:   pymupdf4llm — free, offline, good enough for simple layouts.

The mode is auto-selected: tries LlamaParse first, falls back to pymupdf4llm
if the API key is missing or unable to be used.
"""

import os
from pathlib import Path
from smolagents import tool
from utils.logger import get_logger

log = get_logger("pdf_parser")


def _parse_with_llamaparse(file_path: str) -> str:
    """Parse a PDF using LlamaParse cloud API. Returns Markdown string."""
    api_key = os.getenv("LLAMA_CLOUD_API_KEY", "")
    if not api_key:
        raise RuntimeError("LLAMA_CLOUD_API_KEY not set")

    from llama_cloud import LlamaCloud

    client = LlamaCloud(api_key=api_key)
    result = client.files.parse(
        file_path=file_path,
        config={
            "result_type": "markdown",
            "parsing_instruction": (
                "This is a scientific research paper. "
                "Prioritize accurate extraction of tables, LaTeX equations, "
                "and figure captions. Maintain the logical reading order of "
                "multi-column layouts."
            ),
        },
    )

    # Extract markdown from result
    if hasattr(result, 'markdown'):
        if hasattr(result.markdown, 'pages'):
            return "\n\n".join(p.markdown for p in result.markdown.pages)
        return str(result.markdown)
    return str(result)


def _parse_with_pymupdf(file_path: str) -> str:
    """Parse a PDF using pymupdf4llm (local, free). Returns Markdown string."""
    import pymupdf4llm

    md_text = pymupdf4llm.to_markdown(file_path)
    return md_text


def parse_pdf_internal(file_path: str) -> str:
    """Parse a PDF, trying LlamaParse first then falling back to pymupdf4llm."""
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"
    if path.suffix.lower() != ".pdf":
        return f"Error: Not a PDF file: {file_path}"

    # Try LlamaParse first (better quality)
    try:
        log.info(f"Parsing with LlamaParse: {path.name}")
        text = _parse_with_llamaparse(file_path)
        log.info(f"LlamaParse succeeded: {len(text)} chars")
        return text
    except Exception as e:
        log.warning(f"LlamaParse failed ({e}), falling back to pymupdf4llm")

    # Fallback to pymupdf4llm
    try:
        log.info(f"Parsing with pymupdf4llm: {path.name}")
        text = _parse_with_pymupdf(file_path)
        log.info(f"pymupdf4llm succeeded: {len(text)} chars")
        return text
    except Exception as e:
        log.error(f"Both parsers failed for {path.name}: {e}")
        return f"Error: Failed to parse PDF: {e}"


@tool
def parse_pdf(file_path: str) -> str:
    """Reads a PDF file and extracts its text content as clean Markdown.
    Tries LlamaParse (cloud, high quality) first, then falls back to
    pymupdf4llm (local, free) if the cloud parser is unavailable.

    Args:
        file_path: Absolute path to the PDF file to parse.
    """
    return parse_pdf_internal(file_path)


@tool
def list_downloaded_papers() -> str:
    """Lists all PDF papers that have been downloaded to the data/pdfs/ folder.
    Returns the filename and path of each paper.

    Args:
        No arguments needed.
    """
    pdfs_dir = Path(__file__).resolve().parents[2] / "data" / "pdfs"
    if not pdfs_dir.exists():
        return "No papers downloaded yet. The data/pdfs/ folder doesn't exist."

    pdfs = sorted(pdfs_dir.glob("*.pdf"))
    if not pdfs:
        return "No papers downloaded yet. The data/pdfs/ folder is empty."

    lines = [f"📚 {len(pdfs)} papers downloaded:\n"]
    for i, p in enumerate(pdfs, 1):
        size_kb = round(p.stat().st_size / 1024, 1)
        lines.append(f"  {i}. {p.stem}  ({size_kb} KB)\n     Path: {p}")

    return "\n".join(lines)
