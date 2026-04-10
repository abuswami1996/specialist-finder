"""Agent tools for searching, scraping, and saving specialist data.

Each @tool function is a simple operation the agent can invoke.
The agent decides when and how to use them -- the docstrings guide it.

Call configure() before using any tools to set up API clients and output path.
"""

import csv
import logging
import os
from pathlib import Path

from firecrawl import Firecrawl
from langchain.tools import tool
from tavily import TavilyClient

from zocdoc_parser import clean_zocdoc_markdown, extract_available_dates

logger = logging.getLogger(__name__)

_tavily: TavilyClient | None = None
_firecrawl: Firecrawl | None = None
_output_path: Path = Path("specialists.csv")
_min_results: int = 3
_saved_count: int = 0

CSV_COLUMNS = [
    "name", "specialty", "address", "zocdoc_url", "insurance",
    "available_dates", "confidence", "evidence_summary",
]


def configure(output_path: Path | None = None, min_results: int = 3):
    """Initialize API clients from env vars. Must be called before tools are used."""
    global _tavily, _firecrawl, _output_path, _min_results, _saved_count
    _tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    _firecrawl = Firecrawl(api_key=os.environ["FIRECRAWL_API_KEY"])
    if output_path:
        _output_path = output_path
    _min_results = min_results
    _saved_count = 0


@tool
def search_zocdoc(condition: str, city: str, state: str, from_rank: int = 1) -> str:
    """Search ZocDoc for providers who may treat a condition in a given location.

    Returns a numbered list of provider profile URLs with titles.
    Use this as your starting point to find candidate providers.

    To paginate, call again with from_rank=11, then 21, etc.
    If a page returns no results, you've exhausted available providers.

    Args:
        condition: Medical condition (e.g. "endometriosis")
        city: City name (e.g. "New York")
        state: State name (e.g. "New York")
        from_rank: Starting rank for pagination (default 1). Use 11 for page 2, 21 for page 3, etc.
    """
    response = _tavily.search(
        query=f"{condition} specialist {city} {state}",
        max_results=10,
        include_domains=["zocdoc.com"],
        from_rank=from_rank,
    )
    results = response.get("results", [])
    profiles = [r for r in results if "/doctor/" in r.get("url", "")]

    if not profiles:
        return "No ZocDoc provider profiles found for this search."

    lines = []
    for i, r in enumerate(profiles, from_rank):
        lines.append(f"[{i}] {r['title']}\n    URL: {r['url']}")
    return "\n\n".join(lines)


@tool
def scrape_zocdoc_profile(url: str) -> str:
    """Scrape a ZocDoc provider profile page and return cleaned content.

    Navigation boilerplate and appointment calendars are removed automatically.
    The returned text contains: provider name, specialty, address, insurance list,
    about section, education/training, and patient reviews.

    Use this to evaluate whether a provider mentions the target condition
    and accepts the target insurance.

    Args:
        url: Full ZocDoc profile URL (must contain '/doctor/')
    """
    try:
        doc = _firecrawl.scrape(url, formats=["markdown"])
        raw_markdown = doc.markdown or ""
    except Exception as e:
        return f"Failed to scrape {url}: {e}"

    if not raw_markdown:
        return f"No content returned from {url}"

    available_dates = extract_available_dates(raw_markdown)
    cleaned = clean_zocdoc_markdown(raw_markdown)

    if available_dates:
        cleaned += f"\n\n## Next available appointments\n{', '.join(available_dates)}"
    else:
        cleaned += "\n\n## Next available appointments\nNone listed"

    return cleaned


@tool
def search_web(query: str) -> str:
    """Search the web for information about a provider's credentials or expertise.

    Use this to research whether a provider is a genuine specialist -- look for
    their publications, hospital bios, conference presentations, research papers,
    or news articles about their work.

    Good queries: '"Dr. Jane Smith" endometriosis research',
                  '"Jane Smith" endometriosis pubmed',
                  '"Jane Smith" endometriosis specialist NYC'

    Args:
        query: Search query string
    """
    try:
        response = _tavily.search(query=query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"

    results = response.get("results", [])
    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        snippet = r.get("content", "")
        lines.append(f"[{i}] {r.get('title', 'N/A')}\n    URL: {r.get('url', '')}\n    {snippet}")
    return "\n\n".join(lines)


@tool
def scrape_page(url: str) -> str:
    """Scrape a web page and return its text content.

    Use this to read the full content of pages that might contain specialist
    evidence: PubMed abstracts, hospital bio pages, research articles,
    conference proceedings, etc.

    Do NOT use this for ZocDoc pages -- use scrape_zocdoc_profile instead.

    Args:
        url: The URL to scrape
    """
    try:
        doc = _firecrawl.scrape(url, formats=["markdown"], only_main_content=True)
        content = doc.markdown or ""
    except Exception as e:
        return f"Failed to scrape {url}: {e}"

    if not content:
        return f"No content returned from {url}"

    if len(content) > 15000:
        content = content[:15000] + "\n\n[... content truncated ...]"
    return content


def _existing_urls() -> set[str]:
    """Read the CSV and return all zocdoc_url values already saved."""
    if not _output_path.exists():
        return set()
    with open(_output_path, newline="") as f:
        reader = csv.DictReader(f)
        return {row["zocdoc_url"] for row in reader if "zocdoc_url" in row}


@tool
def save_specialist(
    name: str,
    specialty: str,
    address: str,
    zocdoc_url: str,
    insurance: str,
    available_dates: str,
    confidence: str,
    evidence_summary: str,
) -> str:
    """Save a confirmed specialist to the output CSV file.

    Only call this when you have STRONG external evidence (outside ZocDoc) that
    the provider genuinely specializes in the target condition.

    Args:
        name: Provider's full name with credentials (e.g. "Dr. Jane Smith, MD")
        specialty: Their medical specialty (e.g. "Gynecologist")
        address: Office address
        zocdoc_url: Their ZocDoc profile URL
        insurance: Accepted insurance plans as listed on ZocDoc (e.g. "Aetna, Cigna, UHC")
        available_dates: Next available appointment dates from ZocDoc (e.g. "Thu Apr 23, Fri Apr 25")
        confidence: Your confidence level -- "high", "medium", or "low"
        evidence_summary: 2-3 sentences citing ONLY external evidence (publications, hospital bios, fellowships)
    """
    global _saved_count

    if zocdoc_url in _existing_urls():
        return f"Already saved {name} (duplicate URL), skipping."

    file_exists = _output_path.exists()
    with open(_output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "name": name,
            "specialty": specialty,
            "address": address,
            "zocdoc_url": zocdoc_url,
            "insurance": insurance,
            "available_dates": available_dates,
            "confidence": confidence,
            "evidence_summary": evidence_summary,
        })

    _saved_count += 1
    remaining = _min_results - _saved_count
    if remaining > 0:
        return f"Saved {name} ({_saved_count} of {_min_results} target, {remaining} more needed)"
    return f"Saved {name} ({_saved_count} of {_min_results} target — target reached!)"
