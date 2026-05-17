"""
LangGraph Research Workflow — the orchestrating state machine.

Routes user queries through: Memory Recall → Search → Download → Parse → Ingest → Synthesize
with conditional branching, retry loops, and quality checks.
"""

import os
from typing import TypedDict, Annotated, Literal, Optional
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from litellm import completion

from src.tools.web_search import (
    arxiv_search_tool,
    semantic_scholar_search_tool,
    duckduckgo_search_tool,
    _download_pdf,
    _sanitize_filename,
    DATA_DIR,
)
from src.tools.pdf_parser import parse_pdf_internal
from src.tools.memory import save_to_memory, search_memory, list_memory_sources
from src.prompts import SYSTEM_PROMPT, ROUTER_PROMPT, SYNTHESIS_PROMPT, QUALITY_CHECK_PROMPT
from utils.logger import get_logger

log = get_logger("engine")

# ─── Configuration ────────────────────────────────────────────────────────────

MODEL_ID = "gemini/gemini-flash-latest"
API_KEY = os.getenv("GEMINI_API_KEY", "")

MAX_RETRIES = 2


def _llm_call(messages: list, temperature: float = 0.3) -> str:
    """Make an LLM call via LiteLLM."""
    resp = completion(
        model=MODEL_ID,
        messages=messages,
        api_key=API_KEY,
        temperature=temperature,
    )
    return resp.choices[0].message.content


# ─── State Definition ─────────────────────────────────────────────────────────

class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]   # conversation history
    user_query: str                            # original user request
    route: str                                 # chosen route: search, recall, synthesize, direct
    search_results: str                        # raw search output
    downloaded_pdfs: list                      # list of local PDF paths
    parsed_texts: list                         # parsed PDF content (markdown)
    memory_hits: str                           # results from ChromaDB search
    final_report: str                          # final synthesized answer
    retry_count: int                           # track retries
    error: Optional[str]                       # last error if any


# ─── Nodes ─────────────────────────────────────────────────────────────────────

def router_node(state: ResearchState) -> dict:
    """Decide what to do: search the web, check memory, or answer directly."""
    log.info("🔀 ROUTER: deciding route...")

    query = state.get("user_query", "")
    memory_status = list_memory_sources.forward()

    prompt = ROUTER_PROMPT.format(query=query, memory_status=memory_status)

    response = _llm_call([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ])

    route = "search"  # default
    response_lower = response.strip().lower()
    if "recall" in response_lower:
        route = "recall"
    elif "direct" in response_lower:
        route = "direct"
    elif "search" in response_lower:
        route = "search"

    log.info(f"🔀 ROUTER → {route}")
    return {"route": route}


def recall_node(state: ResearchState) -> dict:
    """Search ChromaDB for relevant stored knowledge."""
    log.info("🧠 RECALL: searching memory...")
    query = state.get("user_query", "")

    hits = search_memory.forward(query=query, n_results=5)
    log.info(f"🧠 RECALL: found results")
    return {"memory_hits": hits}


def scout_node(state: ResearchState) -> dict:
    """Search ArXiv and Semantic Scholar for papers."""
    log.info("🔍 SCOUT: searching for papers...")
    query = state.get("user_query", "")

    results_parts = []

    # ArXiv search
    try:
        arxiv_results = arxiv_search_tool.forward(query=query, max_results=3)
        results_parts.append("=== ArXiv Results ===\n" + arxiv_results)
    except Exception as e:
        log.warning(f"ArXiv search failed: {e}")
        results_parts.append(f"=== ArXiv ===\nSearch failed: {e}")

    # Semantic Scholar search
    try:
        ss_results = semantic_scholar_search_tool.forward(query=query, max_results=3)
        results_parts.append("\n=== Semantic Scholar Results ===\n" + ss_results)
    except Exception as e:
        log.warning(f"Semantic Scholar search failed: {e}")
        results_parts.append(f"\n=== Semantic Scholar ===\nSearch failed: {e}")

    combined = "\n".join(results_parts)
    log.info(f"🔍 SCOUT: search complete ({len(combined)} chars)")
    return {"search_results": combined}


def download_node(state: ResearchState) -> dict:
    """Extract PDF paths from search results (already downloaded by scout tools)."""
    log.info("📥 DOWNLOAD: collecting downloaded PDFs...")

    search_results = state.get("search_results", "")
    pdfs = []

    # Parse local PDF paths from search results
    for line in search_results.split("\n"):
        if line.startswith("Local PDF: ") and "failed" not in line.lower():
            path = line.replace("Local PDF: ", "").strip()
            if Path(path).exists():
                pdfs.append(path)

    log.info(f"📥 DOWNLOAD: found {len(pdfs)} PDFs")
    return {"downloaded_pdfs": pdfs}


def reader_node(state: ResearchState) -> dict:
    """Parse downloaded PDFs into Markdown text."""
    log.info("📖 READER: parsing PDFs...")
    pdfs = state.get("downloaded_pdfs", [])

    parsed = []
    for pdf_path in pdfs[:3]:  # limit to 3 papers to save API credits
        try:
            text = parse_pdf_internal(pdf_path)
            if text and not text.startswith("Error:"):
                parsed.append(f"=== {Path(pdf_path).stem} ===\n{text[:5000]}")
                log.info(f"📖 Parsed: {Path(pdf_path).name} ({len(text)} chars)")
            else:
                log.warning(f"📖 Parse returned error for {Path(pdf_path).name}")
        except Exception as e:
            log.error(f"📖 Failed to parse {pdf_path}: {e}")

    log.info(f"📖 READER: parsed {len(parsed)}/{len(pdfs)} PDFs")
    return {"parsed_texts": parsed}


def ingest_node(state: ResearchState) -> dict:
    """Save parsed text to ChromaDB for long-term memory."""
    log.info("💾 INGEST: saving to memory...")
    parsed = state.get("parsed_texts", [])

    for text_block in parsed:
        # Extract title from the header
        lines = text_block.split("\n")
        title = lines[0].replace("===", "").strip() if lines else "Unknown"
        content = "\n".join(lines[1:])

        try:
            save_to_memory.forward(
                text=content[:10000],  # cap at 10k chars per paper
                source_title=title,
                source_type="paper",
            )
        except Exception as e:
            log.error(f"💾 Failed to ingest '{title}': {e}")

    log.info(f"💾 INGEST: processed {len(parsed)} documents")
    return {}


def synthesize_node(state: ResearchState) -> dict:
    """Combine all gathered information into a final report."""
    log.info("✍️ SYNTHESIZE: generating report...")

    query = state.get("user_query", "")
    search_results = state.get("search_results", "")
    parsed_texts = state.get("parsed_texts", [])
    memory_hits = state.get("memory_hits", "")

    # Build context for the LLM
    context_parts = []
    if memory_hits and "empty" not in memory_hits.lower():
        context_parts.append(f"## From Memory (Previously Read Papers)\n{memory_hits}")
    if search_results:
        context_parts.append(f"## From Web Search\n{search_results[:3000]}")
    if parsed_texts:
        combined_parsed = "\n\n".join(parsed_texts)[:5000]
        context_parts.append(f"## From Parsed Papers\n{combined_parsed}")

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No context gathered."

    prompt = SYNTHESIS_PROMPT.format(query=query, context=context)

    report = _llm_call(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
    )

    log.info(f"✍️ SYNTHESIZE: report generated ({len(report)} chars)")
    return {"final_report": report}


def quality_check_node(state: ResearchState) -> dict:
    """Validate the quality and completeness of the synthesized report."""
    log.info("✅ QUALITY CHECK: validating report...")

    report = state.get("final_report", "")
    query = state.get("user_query", "")
    retry_count = state.get("retry_count", 0)

    if retry_count >= MAX_RETRIES:
        log.warning("✅ Max retries reached, accepting current report")
        return {"retry_count": retry_count}

    prompt = QUALITY_CHECK_PROMPT.format(query=query, report=report)

    response = _llm_call([
        {"role": "system", "content": "You are a research quality evaluator. Respond with PASS or FAIL followed by a brief reason."},
        {"role": "user", "content": prompt},
    ])

    if "fail" in response.lower() and retry_count < MAX_RETRIES:
        log.warning(f"✅ Quality check FAILED (attempt {retry_count + 1}): {response[:100]}")
        return {"retry_count": retry_count + 1, "error": response}
    else:
        log.info("✅ Quality check PASSED")
        return {"retry_count": retry_count}


def direct_answer_node(state: ResearchState) -> dict:
    """Answer a simple question directly without searching."""
    log.info("💬 DIRECT: answering without search...")
    query = state.get("user_query", "")

    response = _llm_call([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ])

    return {"final_report": response}


# ─── Routing Functions ─────────────────────────────────────────────────────────

def route_decision(state: ResearchState) -> Literal["scout", "recall", "direct"]:
    """Route based on the router node's decision."""
    route = state.get("route", "search")
    if route == "recall":
        return "recall"
    elif route == "direct":
        return "direct"
    return "scout"


def check_downloads(state: ResearchState) -> Literal["reader", "synthesize"]:
    """If we have PDFs, read them. Otherwise go straight to synthesis."""
    pdfs = state.get("downloaded_pdfs", [])
    return "reader" if pdfs else "synthesize"


def check_quality(state: ResearchState) -> Literal["end", "router"]:
    """If quality check passed or max retries, end. Otherwise re-route."""
    retry_count = state.get("retry_count", 0)
    error = state.get("error")
    if error and retry_count < MAX_RETRIES:
        return "router"
    return "end"


# ─── Build the Graph ──────────────────────────────────────────────────────────

def build_research_graph() -> StateGraph:
    """Construct and compile the full research workflow graph."""

    workflow = StateGraph(ResearchState)

    # Add all nodes
    workflow.add_node("router", router_node)
    workflow.add_node("scout", scout_node)
    workflow.add_node("download", download_node)
    workflow.add_node("reader", reader_node)
    workflow.add_node("ingest", ingest_node)
    workflow.add_node("recall", recall_node)
    workflow.add_node("synthesize", synthesize_node)
    workflow.add_node("quality_check", quality_check_node)
    workflow.add_node("direct", direct_answer_node)

    # Entry point
    workflow.add_edge(START, "router")

    # Router → branch
    workflow.add_conditional_edges("router", route_decision, {
        "scout": "scout",
        "recall": "recall",
        "direct": "direct",
    })

    # Search branch: scout → download → reader (if PDFs) → ingest → synthesize
    workflow.add_edge("scout", "download")
    workflow.add_conditional_edges("download", check_downloads, {
        "reader": "reader",
        "synthesize": "synthesize",
    })
    workflow.add_edge("reader", "ingest")
    workflow.add_edge("ingest", "synthesize")

    # Recall branch: recall → synthesize
    workflow.add_edge("recall", "synthesize")

    # Synthesis → quality check → end (or retry)
    workflow.add_edge("synthesize", "quality_check")
    workflow.add_conditional_edges("quality_check", check_quality, {
        "end": END,
        "router": "router",
    })

    # Direct answer → end
    workflow.add_edge("direct", END)

    return workflow.compile()


# ─── Convenience runner ───────────────────────────────────────────────────────

_graph = None


def get_graph():
    """Get or create the compiled research graph (singleton)."""
    global _graph
    if _graph is None:
        _graph = build_research_graph()
    return _graph


def run_research(query: str) -> str:
    """Run a research query through the full LangGraph workflow. Returns the final report."""
    graph = get_graph()

    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "user_query": query,
        "route": "",
        "search_results": "",
        "downloaded_pdfs": [],
        "parsed_texts": [],
        "memory_hits": "",
        "final_report": "",
        "retry_count": 0,
        "error": None,
    }

    log.info(f"🚀 Starting research workflow for: {query[:80]}...")
    result = graph.invoke(initial_state)
    log.info("🏁 Research workflow complete")

    return result.get("final_report", "No report generated.")
