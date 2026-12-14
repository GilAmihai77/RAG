"""Discover arXiv papers relevant to LLM topics and hand back a pdf_url per paper.

Ported from notebooks/get_arxiv_data.ipynb. Full PDF text extraction (parsing,
tables, figures) now happens in rag.parsing, not here -- this module's job is
just to find candidate papers and their PDF URLs.
"""
import logging
import multiprocessing
import time
import urllib.parse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime

import feedparser
import requests

log = logging.getLogger(__name__)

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

# arXiv's API terms: at most one request every 3 seconds, one connection at a time.
MIN_REQUEST_INTERVAL_S = 3.0

# Waits before retrying a search arXiv refused (rate limit or server trouble).
RETRY_WAITS_S = (30, 60, 120)
_RETRY_STATUSES = {429, 500, 502, 503, 504}


class ArxivError(RuntimeError):
    """arXiv search failed, as opposed to finding no papers."""

# When the last arXiv request finished (0 = none yet). Its built-in lock also
# serializes requests. Worker processes must receive the parent's instance via
# share_rate_limit, or each would throttle only itself.
_last_request = multiprocessing.Value("d", 0.0)


def rate_limit_state():
    """Shared limiter state to hand to worker processes (see share_rate_limit)."""
    return _last_request


def share_rate_limit(state) -> None:
    """ProcessPoolExecutor initializer: adopt the parent's limiter state."""
    global _last_request
    _last_request = state


@contextmanager
def arxiv_request() -> Iterator[None]:
    """Wrap every HTTP request to arXiv in this. Holds the lock for the whole
    request, so there is only ever one connection open across all workers."""
    with _last_request.get_lock():
        # time.time(), not monotonic(): the value is compared across processes
        wait = _last_request.value + MIN_REQUEST_INTERVAL_S - time.time()
        if wait > 0:
            time.sleep(min(wait, MIN_REQUEST_INTERVAL_S))
        try:
            yield
        finally:
            _last_request.value = time.time()


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    abstract: str
    categories: list[str]
    published: str
    updated: str
    pdf_url: str
    authors: list[str] = field(default_factory=list)


def _contains_llm_keyword(text: str) -> bool:
    text = text.lower()
    return any(k in text for k in LLM_KEYWORDS)


def _fetch_page(search_query: str, start: int, batch_size: int) -> feedparser.FeedParserDict:
    base_url = "https://export.arxiv.org/api/query?"
    encoded_query = urllib.parse.quote(search_query, safe="")
    url = (
        f"{base_url}search_query={encoded_query}"
        f"&start={start}&max_results={batch_size}"
        f"&sortBy=submittedDate&sortOrder=descending"
    )
    # Fetched with requests, not feedparser: feedparser turns an error page into
    # an empty feed, which looks the same as "no papers found".
    for wait in (*RETRY_WAITS_S, None):
        try:
            with arxiv_request():
                response = requests.get(url, timeout=60)
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = f"{type(e).__name__}: {e}"
        else:
            if response.ok:
                return feedparser.parse(response.content)
            problem = f"HTTP {response.status_code}: {response.text.strip()[:200]}"
            if response.status_code not in _RETRY_STATUSES:
                break
        if wait is not None:
            log.warning("arXiv search failed (%s), retrying in %ss", problem, wait)
            time.sleep(wait)
    raise ArxivError(f"arXiv search failed ({problem})")


def discover_papers(
    from_date: datetime,
    limit: int = 50,
    batch_size: int = 100,
    max_fetch: int = 2000,
    skip_ids: set[str] | None = None,
    is_relevant: Callable[[str, str], bool] | None = None,
) -> list[ArxivPaper]:
    """Page through the arXiv API until `limit` LLM-related papers published
    after `from_date` are found.

    `limit` counts papers that pass the date + keyword filters (i.e. papers the
    caller will actually ingest), not raw API entries -- `max_fetch` caps the
    raw entries scanned so a narrow filter can't page through the API forever.
    `skip_ids` (versioned arxiv ids, e.g. "2607.15275v1") are already-ingested
    papers: they're dropped before counting toward `limit`, so re-running with
    an overlapping --since window still ingests `limit` *new* papers. A new
    version of a known paper (v2 when v1 was ingested) is NOT skipped -- the
    caller decides how to replace the old version.
    `is_relevant(title, abstract)` is a closer check run on papers that pass the
    keyword filter (see rag.sources.relevance); rejected ones don't count either.
    """
    papers: dict[str, ArxivPaper] = {}

    for start in range(0, max_fetch, batch_size):
        feed = _fetch_page(SEARCH_QUERY, start=start, batch_size=batch_size)
        if not feed.entries:
            if start == 0:
                # the query covers whole categories, so it always has results
                raise ArxivError("arXiv search returned no entries at all")
            break

        page_all_older = True
        for entry in feed.entries:
            if not hasattr(entry, "published"):
                continue
            published = datetime.strptime(entry.published, "%Y-%m-%dT%H:%M:%SZ")
            if published < from_date:
                continue
            page_all_older = False

            arxiv_id = entry.id.split("/")[-1]
            if skip_ids and arxiv_id in skip_ids:
                continue

            text_blob = f"{entry.title} {entry.summary}"
            if not _contains_llm_keyword(text_blob):
                continue

            title = entry.title.strip().replace("\n", " ")
            abstract = entry.summary.strip().replace("\n", " ")
            if is_relevant and not is_relevant(title, abstract):
                log.info("Skipping arxiv:%s, not mainly about LLMs: %s", arxiv_id, title)
                continue

            papers[arxiv_id] = ArxivPaper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                categories=[t["term"] for t in entry.tags],
                published=entry.published,
                updated=entry.updated,
                pdf_url=next(l.href for l in entry.links if l.type == "application/pdf"),
                authors=[a["name"] for a in entry.get("authors", []) if a.get("name")],
            )
            if len(papers) >= limit:
                return list(papers.values())

        if page_all_older:
            # feed is sorted by submittedDate descending, so once an entire
            # page predates from_date the remaining pages will too
            break

    return list(papers.values())
