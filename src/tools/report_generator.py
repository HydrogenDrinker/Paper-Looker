"""
Report Generator — saves research reports as Markdown files.
"""

from pathlib import Path
from datetime import datetime
from smolagents import tool
from utils.logger import get_logger

log = get_logger("report_generator")

REPORTS_DIR = Path(__file__).resolve().parents[2] / "data" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@tool
def save_report(report_text: str, title: str = "research_report") -> str:
    """Saves a research report as a Markdown (.md) file to data/reports/.
    Returns the file path of the saved report.

    Args:
        report_text: The full report content in Markdown format.
        title: A short title for the report filename (no extension needed). Defaults to 'research_report'.
    """
    # Sanitize filename
    safe_title = "".join(c if c.isalnum() or c in " _-" else "" for c in title)
    safe_title = safe_title.strip().replace(" ", "_")[:80] or "report"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_title}_{timestamp}.md"
    filepath = REPORTS_DIR / filename

    # Add header metadata
    full_report = (
        f"---\n"
        f"title: {title}\n"
        f"generated: {datetime.now().isoformat()}\n"
        f"---\n\n"
        f"{report_text}"
    )

    filepath.write_text(full_report, encoding="utf-8")
    log.info(f"Report saved: {filepath}")

    return f"✅ Report saved to: {filepath}"


@tool
def list_reports() -> str:
    """Lists all saved research reports in data/reports/.

    Args:
        No arguments needed.
    """
    reports = sorted(REPORTS_DIR.glob("*.md"), reverse=True)

    if not reports:
        return "No reports saved yet."

    lines = [f"📄 {len(reports)} saved reports:\n"]
    for i, r in enumerate(reports, 1):
        size_kb = round(r.stat().st_size / 1024, 1)
        lines.append(f"  {i}. {r.name}  ({size_kb} KB)")

    return "\n".join(lines)
