"""arXiv rate limiting and source attribution (no network or database)."""
import time
from concurrent.futures import ProcessPoolExecutor

import feedparser
import pytest

from rag.retrieval.retriever import RetrievedChunk
from rag.sources import arxiv


def _timed_request(_) -> tuple[float, float]:
    with arxiv.arxiv_request():
        start = time.time()
        time.sleep(0.05)
        return start, time.time()


def test_rate_limit_is_shared_across_worker_processes():
    with ProcessPoolExecutor(
        max_workers=2, initializer=arxiv.share_rate_limit, initargs=(arxiv.rate_limit_state(),)
    ) as pool:
        spans = sorted(pool.map(_timed_request, range(3)))
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start - prev_end >= arxiv.MIN_REQUEST_INTERVAL_S - 0.1


def test_discovery_captures_authors(monkeypatch):
    feed = feedparser.parse(
        """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
        <id>http://arxiv.org/abs/2607.00001v1</id><title>An LLM paper</title><summary>About LLMs.</summary>
        <published>2026-07-01T00:00:00Z</published><updated>2026-07-01T00:00:00Z</updated>
        <author><name>Ada Example</name></author><author><name>Bo Example</name></author>
        <category term="cs.CL"/>
        <link href="http://arxiv.org/pdf/2607.00001v1" type="application/pdf"/>
        </entry></feed>"""
    )
    monkeypatch.setattr(arxiv, "_fetch_page", lambda *a, **kw: feed)
    [paper] = arxiv.discover_papers(from_date=arxiv.datetime(2026, 1, 1), limit=1)
    assert paper.authors == ["Ada Example", "Bo Example"]


@pytest.mark.parametrize(
    "doc_id, url",
    [
        ("arxiv:2607.11881v1", "https://arxiv.org/abs/2607.11881v1"),
        ("hf:org/model", "https://huggingface.co/org/model"),
        ("other:x", None),
    ],
)
def test_source_url(doc_id, url):
    chunk = RetrievedChunk("id", doc_id, "text", None, None, "t", None, None, None, 0.0, 0.0, 0.0)
    assert chunk.source_url == url
