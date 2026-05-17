"""
Scout tools — search ArXiv, Semantic Scholar, and DuckDuckGo.
Downloads PDFs to data/pdfs/ with sanitized filenames.
All network calls are wrapped with tenacity retry logic.
"""

import os
import re
import requests
import arxiv
from pathlib import Path
from smolagents import tool, DuckDuckGoSearchTool
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ─── Constants ────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "pdfs"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"

# ─── Utilities ────────────────────────────────────────────────────────────────

def _sanitize_filename(title: str) -> str:
    """Turn a paper title into a safe, readable filename."""
    name = re.sub(r'[^\w\s-]', '', title)           # remove special chars
    name = re.sub(r'\s+', '_', name.strip())         # spaces → underscores
    return name[:120]                                 # cap length


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((requests.exceptions.RequestException, ConnectionError)),
    reraise=True,
)
def _download_pdf(url: str, filename: str) -> str:
    """Download a PDF from *url* and save to data/pdfs/{filename}.pdf. Returns the local path."""
    filepath = DATA_DIR / f"{filename}.pdf"
    if filepath.exists():
        return str(filepath)

    resp = requests.get(url, timeout=60, stream=True)
    resp.raise_for_status()
    with open(filepath, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return str(filepath)


# ─── DuckDuckGo (re-export the built-in tool) ─────────────────────────────────

duckduckgo_search_tool = DuckDuckGoSearchTool()


# ─── ArXiv ─────────────────────────────────────────────────────────────────────

@tool
def arxiv_search_tool(query: str, max_results: int = 5) -> str:
    """Searches ArXiv for research papers. Returns titles, abstracts, PDF URLs,
    and automatically downloads the PDFs to your local data/pdfs/ folder.

    Args:
        query: The scientific topic or keywords to search for.
        max_results: Number of results to return (1-10). Defaults to 5.
    """
    max_results = min(max(max_results, 1), 10)

    # Use a Client with conservative page_size to avoid ArXiv rate limits
    client = arxiv.Client(page_size=max_results, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    try:
        results = list(client.results(search))
    except Exception as e:
        return f"ArXiv search failed (likely rate-limited): {e}"

    if not results:
        return "No papers found on ArXiv for that query."

    output_parts = []
    for i, paper in enumerate(results, 1):
        # Try to download the PDF
        local_path = "download failed"
        try:
            safe_name = _sanitize_filename(paper.title)
            local_path = _download_pdf(paper.pdf_url, safe_name)
        except Exception as e:
            local_path = f"download failed: {e}"

        authors_str = ", ".join(a.name for a in paper.authors[:5])
        if len(paper.authors) > 5:
            authors_str += f" (+{len(paper.authors) - 5} more)"

        published = paper.published.strftime("%Y-%m-%d") if paper.published else "N/A"

        output_parts.append(
            f"--- Result {i} ---\n"
            f"Title: {paper.title}\n"
            f"Authors: {authors_str}\n"
            f"Published: {published}\n"
            f"Abstract: {paper.summary[:500]}{'...' if len(paper.summary) > 500 else ''}\n"
            f"PDF URL: {paper.pdf_url}\n"
            f"Local PDF: {local_path}\n"
        )

    return "\n".join(output_parts)


# ─── Semantic Scholar ──────────────────────────────────────────────────────────

@tool
def semantic_scholar_search_tool(query: str, max_results: int = 5) -> str:
    """Searches Semantic Scholar for research papers. Returns titles, abstracts,
    citation counts, and download links. Covers venues beyond ArXiv
    (ACL, NeurIPS, medical journals, etc.).

    Args:
        query: The scientific topic or keywords to search for.
        max_results: Number of results to return (1-10). Defaults to 5.
    """
    max_results = min(max(max_results, 1), 10)

    try:
        resp = _semantic_scholar_request(query, max_results)
    except Exception as e:
        return f"Semantic Scholar search failed: {e}"

    data = resp.get("data", [])
    if not data:
        return "No papers found on Semantic Scholar for that query."

    output_parts = []
    for i, paper in enumerate(data, 1):
        title = paper.get("title", "Untitled")
        abstract = paper.get("abstract", "No abstract available.") or "No abstract available."
        citation_count = paper.get("citationCount", "N/A")
        year = paper.get("year", "N/A")

        authors = paper.get("authors", [])
        authors_str = ", ".join(a.get("name", "") for a in authors[:5])
        if len(authors) > 5:
            authors_str += f" (+{len(authors) - 5} more)"

        # Check for open-access PDF
        pdf_url = "Not available"
        local_path = "Not downloaded"
        if paper.get("openAccessPdf") and paper["openAccessPdf"].get("url"):
            pdf_url = paper["openAccessPdf"]["url"]
            try:
                safe_name = _sanitize_filename(title)
                local_path = _download_pdf(pdf_url, safe_name)
            except Exception as e:
                local_path = f"download failed: {e}"

        output_parts.append(
            f"--- Result {i} ---\n"
            f"Title: {title}\n"
            f"Authors: {authors_str}\n"
            f"Year: {year}\n"
            f"Citations: {citation_count}\n"
            f"Abstract: {abstract[:500]}{'...' if len(abstract) > 500 else ''}\n"
            f"PDF URL: {pdf_url}\n"
            f"Local PDF: {local_path}\n"
        )

    return "\n".join(output_parts)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((requests.exceptions.RequestException, ConnectionError)),
    reraise=True,
)
def _semantic_scholar_request(query: str, max_results: int) -> dict:
    """Make a retried request to the Semantic Scholar API."""
    resp = requests.get(
        SEMANTIC_SCHOLAR_API,
        params={
            "query": query,
            "limit": max_results,
            "fields": "title,abstract,authors,year,citationCount,openAccessPdf",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()