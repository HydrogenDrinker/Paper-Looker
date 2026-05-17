"""
Long-term memory tools — store and retrieve knowledge using ChromaDB.
Uses persistent storage in research_db/ so data survives restarts.
"""

import hashlib
import textwrap
from pathlib import Path
from smolagents import tool
from utils.logger import get_logger

log = get_logger("memory")

# ─── ChromaDB Client (lazy singleton) ─────────────────────────────────────────

_client = None
_collection = None

DB_PATH = str(Path(__file__).resolve().parents[2] / "research_db")
COLLECTION_NAME = "research_papers"


def _get_collection():
    """Lazy-init the ChromaDB client and collection."""
    global _client, _collection
    if _collection is not None:
        return _collection

    import chromadb

    _client = chromadb.PersistentClient(path=DB_PATH)
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    log.info(f"ChromaDB initialized at {DB_PATH} (collection: {COLLECTION_NAME}, "
             f"{_collection.count()} documents)")
    return _collection


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list:
    """Split text into overlapping chunks for embedding."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


def _make_id(text: str, prefix: str = "") -> str:
    """Generate a deterministic ID from text content."""
    h = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}_{h}" if prefix else h


# ─── Tools ─────────────────────────────────────────────────────────────────────

@tool
def save_to_memory(text: str, source_title: str, source_type: str = "paper") -> str:
    """Saves text content to long-term memory (ChromaDB) so it can be recalled
    in future sessions. The text is automatically chunked and embedded.

    Args:
        text: The text content to save (e.g., a paper summary, key findings, or full text).
        source_title: Title or name of the source (e.g., the paper title).
        source_type: Type of content: 'paper', 'notes', 'summary', or 'other'. Defaults to 'paper'.
    """
    collection = _get_collection()

    chunks = _chunk_text(text)
    if not chunks:
        return "Nothing to save — the text was empty."

    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        doc_id = _make_id(chunk, prefix=source_title[:20].replace(" ", "_"))

        # Skip if already exists
        existing = collection.get(ids=[doc_id])
        if existing and existing["ids"]:
            continue

        ids.append(doc_id)
        documents.append(chunk)
        metadatas.append({
            "source_title": source_title,
            "source_type": source_type,
            "chunk_index": i,
            "total_chunks": len(chunks),
        })

    if not ids:
        return f"All {len(chunks)} chunks from '{source_title}' are already in memory."

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    log.info(f"Saved {len(ids)} chunks from '{source_title}' to memory")

    return (
        f"✅ Saved {len(ids)} new chunks from '{source_title}' to memory. "
        f"Total documents in memory: {collection.count()}"
    )


@tool
def search_memory(query: str, n_results: int = 5) -> str:
    """Searches long-term memory (ChromaDB) for information relevant to the query.
    Uses semantic similarity to find the most relevant stored content.
    Always check memory before searching the web!

    Args:
        query: The question or topic to search for in memory.
        n_results: Number of results to return (1-20). Defaults to 5.
    """
    collection = _get_collection()
    n_results = min(max(n_results, 1), 20)

    if collection.count() == 0:
        return "Memory is empty — no papers have been saved yet."

    # Don't request more results than available
    n_results = min(n_results, collection.count())

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"][0]:
        return "No relevant memories found for that query."

    output_parts = [f"🧠 Found {len(results['documents'][0])} relevant memories:\n"]

    for i, (doc, meta, dist) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]), 1
    ):
        similarity = round(1 - dist, 3)  # cosine distance → similarity
        source = meta.get("source_title", "Unknown")
        stype = meta.get("source_type", "unknown")

        output_parts.append(
            f"--- Memory {i} (similarity: {similarity}) ---\n"
            f"Source: {source} [{stype}]\n"
            f"Content: {doc[:400]}{'...' if len(doc) > 400 else ''}\n"
        )

    return "\n".join(output_parts)


@tool
def list_memory_sources() -> str:
    """Lists all papers and sources currently stored in long-term memory,
    with document counts for each source. Use this to see what the agent
    has previously read and remembers.

    Args:
        No arguments needed.
    """
    collection = _get_collection()

    if collection.count() == 0:
        return "Memory is empty — no papers have been saved yet."

    # Get all metadata to extract unique sources
    all_data = collection.get(include=["metadatas"])

    sources = {}
    for meta in all_data["metadatas"]:
        title = meta.get("source_title", "Unknown")
        stype = meta.get("source_type", "unknown")
        key = f"{title} [{stype}]"
        sources[key] = sources.get(key, 0) + 1

    lines = [f"📚 Memory contains {collection.count()} chunks from {len(sources)} sources:\n"]
    for i, (source, count) in enumerate(sorted(sources.items()), 1):
        lines.append(f"  {i}. {source} — {count} chunks")

    return "\n".join(lines)
