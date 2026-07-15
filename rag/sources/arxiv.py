"""Discover arXiv papers relevant to LLM topics and hand back a pdf_url per paper.

Ported from notebooks/get_arxiv_data.ipynb. Full PDF text extraction (parsing,
tables, figures) now happens in rag.parsing, not here -- this module's job is
just to find candidate papers and their PDF URLs.
"""
import urllib.parse
from dataclasses import dataclass
from datetime import datetime

import feedparser

SEARCH_QUERY = "cat:cs.AI OR cat:cs.CL OR cat:cs.LG OR cat:cs.IR"

LLM_KEYWORDS = [
    "large language model",
    "large-language model",
    "small language model",
    "slm",
    "llm",
    "foundation model",
    "generative language model",
    "transformer-based language model",
]


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    abstract: str
    categories: list[str]
    published: str
    updated: str
    pdf_url: str


def _contains_llm_keyword(text: str) -> bool:
    text = text.lower()
    return any(k in text for k in LLM_KEYWORDS)


def _fetch_page(search_query: str, start: int, batch_size: int) -> feedparser.FeedParserDict:
    base_url = "http://export.arxiv.org/api/query?"
    encoded_query = urllib.parse.quote(search_query, safe="")
    url = (
        f"{base_url}search_query={encoded_query}"
        f"&start={start}&max_results={batch_size}"
        f"&sortBy=submittedDate&sortOrder=descending"
    )
    return feedparser.parse(url)


def discover_papers(
    from_date: datetime,
    max_results: int = 4000,
    batch_size: int = 100,
) -> list[ArxivPaper]:
    """Page through the arXiv API, keeping LLM-related papers published after `from_date`."""
    papers: dict[str, ArxivPaper] = {}

    for start in range(0, max_results, batch_size):
        feed = _fetch_page(SEARCH_QUERY, start=start, batch_size=batch_size)
        if not feed.entries:
            break

        for entry in feed.entries:
            if not hasattr(entry, "published"):
                continue
            published = datetime.strptime(entry.published, "%Y-%m-%dT%H:%M:%SZ")
            if published < from_date:
                continue

            text_blob = f"{entry.title} {entry.summary}"
            if not _contains_llm_keyword(text_blob):
                continue

            arxiv_id = entry.id.split("/")[-1]
            papers[arxiv_id] = ArxivPaper(
                arxiv_id=arxiv_id,
                title=entry.title.strip().replace("\n", " "),
                abstract=entry.summary.strip().replace("\n", " "),
                categories=[t["term"] for t in entry.tags],
                published=entry.published,
                updated=entry.updated,
                pdf_url=next(l.href for l in entry.links if l.type == "application/pdf"),
            )

    return list(papers.values())
