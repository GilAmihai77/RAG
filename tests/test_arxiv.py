from datetime import datetime
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rag import cli
from rag.sources import arxiv, relevance

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2612.00001v1</id><title>An LLM paper</title><summary>Text</summary>
<published>2026-12-01T00:00:00Z</published><updated>2026-12-01T00:00:00Z</updated>
<author><name>A. Author</name></author><category term="cs.CL"/>
<link href="https://arxiv.org/pdf/2612.00001v1" type="application/pdf"/>
</entry></feed>"""
EMPTY_FEED = b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def _response(status, content=b""):
    return SimpleNamespace(ok=status < 400, status_code=status, content=content, text=content.decode())


@pytest.fixture
def fake_arxiv(monkeypatch):
    """Serve the queued responses in order; records retry waits."""
    responses, waits = [], []
    monkeypatch.setattr(arxiv, "MIN_REQUEST_INTERVAL_S", 0)
    monkeypatch.setattr(arxiv.time, "sleep", waits.append)
    monkeypatch.setattr(arxiv.requests, "get", lambda url, timeout: responses.pop(0))
    return responses, waits


def _discover():
    return arxiv.discover_papers(from_date=datetime(2025, 1, 1), limit=1)


def test_rate_limited_search_is_retried(fake_arxiv):
    responses, waits = fake_arxiv
    responses += [_response(429, b"Rate exceeded."), _response(200, FEED)]
    assert [p.arxiv_id for p in _discover()] == ["2612.00001v1"]
    assert waits == [arxiv.RETRY_WAITS_S[0]]


def test_persistent_rate_limit_raises(fake_arxiv):
    responses, waits = fake_arxiv
    responses += [_response(429, b"Rate exceeded.")] * (len(arxiv.RETRY_WAITS_S) + 1)
    with pytest.raises(arxiv.ArxivError, match="429: Rate exceeded"):
        _discover()
    assert waits == list(arxiv.RETRY_WAITS_S)


def test_bad_request_is_not_retried(fake_arxiv):
    responses, waits = fake_arxiv
    responses.append(_response(400, b"bad query"))
    with pytest.raises(arxiv.ArxivError, match="400"):
        _discover()
    assert waits == []


def test_empty_first_page_raises(fake_arxiv):
    fake_arxiv[0].append(_response(200, EMPTY_FEED))
    with pytest.raises(arxiv.ArxivError):
        _discover()


def test_cli_reports_search_failure(fake_arxiv, monkeypatch):
    fake_arxiv[0].append(_response(400, b"bad query"))
    monkeypatch.setattr(cli, "existing_doc_ids", set)
    result = CliRunner().invoke(cli.app, ["ingest", "--source", "arxiv"])
    assert result.exit_code == 1
    assert "arXiv search failed" in result.output


def test_irrelevant_papers_are_dropped(fake_arxiv):
    fake_arxiv[0].extend([_response(200, FEED), _response(200, EMPTY_FEED)])
    assert arxiv.discover_papers(datetime(2025, 1, 1), limit=1, is_relevant=lambda title, abstract: False) == []


@pytest.mark.parametrize("reply, expected", [("It maps tools.\nMENTION", False), ("It trains LLMs.\n**CORE**", True), ("", True)])
def test_relevance_verdict(monkeypatch, reply, expected):
    monkeypatch.setattr(relevance, "hf_chat", lambda *a, **kw: reply)
    assert relevance.is_about_llms("t", "a") is expected


def test_relevance_check_failure_keeps_the_paper(monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError("no credits")

    monkeypatch.setattr(relevance, "hf_chat", fail)
    assert relevance.is_about_llms("t", "a")
