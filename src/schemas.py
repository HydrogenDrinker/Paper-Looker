from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class SearchResult(BaseModel):
    """A single result from an academic search."""
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: str = ""
    pdf_url: Optional[str] = None
    source: str = Field(description="Where this result came from: 'arxiv', 'semantic_scholar', 'duckduckgo'")
    published_date: Optional[str] = None
    citation_count: Optional[int] = None
    arxiv_id: Optional[str] = None


class DownloadedPaper(BaseModel):
    """Metadata for a downloaded paper."""
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: str = ""
    local_path: str = Field(description="Local filesystem path to the downloaded PDF")
    source_url: str = Field(description="Original URL the paper was downloaded from")
    downloaded_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    arxiv_id: Optional[str] = None


class PaperSummary(BaseModel):
    """Structured summary of an academic paper."""
    title: str
    key_takeaway: str = Field(description="One sentence essence of the paper")
    methodology: str
    limitations: List[str]
    suggested_next_steps: List[str]


class CitationEntry(BaseModel):
    """A single citation reference."""
    title: str
    authors: List[str] = Field(default_factory=list)
    year: Optional[str] = None
    source: str = Field(description="Where the paper was found: 'arxiv', 'semantic_scholar', etc.")
    url: Optional[str] = None


class ResearchReport(BaseModel):
    """Full structured research report."""
    query: str = Field(description="The original user query")
    executive_summary: str = Field(description="2-3 sentence overview of findings")
    key_findings: List[str] = Field(default_factory=list)
    methodology_analysis: str = ""
    limitations_and_gaps: List[str] = Field(default_factory=list)
    future_directions: List[str] = Field(default_factory=list)
    references: List[CitationEntry] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())