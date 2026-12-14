"""Tables from the retrieved documents reach the LLM, without displacing other chunks."""
import pytest

from rag import generation
from rag.retrieval.retriever import RetrievedChunk


def _chunk(chunk_id, modality, score=0.0, caption=None, doc_id="arxiv:1"):
    return RetrievedChunk(chunk_id, doc_id, modality, 1, None, "t", None, None, caption, 0.0, 0.0, 0.0, score)


def _context(monkeypatch, top, tables, modality=None):
    def fake_retrieve(question, k, modality, doc_ids=None):
        if modality != "table":
            return top
        return [t for t in tables if doc_ids is None or t.doc_id in doc_ids][:k]

    monkeypatch.setattr(generation, "retrieve", fake_retrieve)
    return [c.chunk_id for c in generation._retrieve_context("q", 2, modality)]


TEXT = _chunk("text", "text")


def test_related_tables_are_added_up_to_the_limit(monkeypatch):
    tables = [_chunk(i, "table", s) for i, s in (("a", 4.0), ("b", -4.0), ("c", -4.5))]
    assert _context(monkeypatch, [TEXT], tables) == ["text", "a", "b"]


def test_unrelated_tables_are_not_added(monkeypatch):
    assert _context(monkeypatch, [TEXT], [_chunk("a", "table", -9.0)]) == ["text"]


def test_a_weak_table_in_the_top_k_does_not_stop_the_search(monkeypatch):
    own = _chunk("own", "table", 1.0)
    assert _context(monkeypatch, [TEXT, own], [own, _chunk("a", "table", -1.0)]) == ["text", "own", "a"]


def test_a_strong_table_stops_the_search_in_its_own_document_only(monkeypatch):
    own = _chunk("own", "table", 4.0)
    tables = [own, _chunk("a", "table", 2.0), _chunk("b", "table", 1.0, doc_id="arxiv:2")]
    assert _context(monkeypatch, [TEXT, own], tables) == ["text", "own"]
    text2 = _chunk("text2", "text", doc_id="arxiv:2")
    assert _context(monkeypatch, [own, text2], tables) == ["own", "text2", "b"]


def test_documents_take_turns(monkeypatch):
    top = [TEXT, _chunk("text2", "text", doc_id="arxiv:2")]
    tables = [_chunk("a", "table", 3.0), _chunk("b", "table", 2.0), _chunk("c", "table", -4.0, doc_id="arxiv:2")]
    assert _context(monkeypatch, top, tables) == ["text", "text2", "a", "c"]


def test_tables_from_other_documents_are_not_added(monkeypatch):
    other = _chunk("other", "table", 9.0, doc_id="arxiv:2")
    assert _context(monkeypatch, [TEXT], [other, _chunk("a", "table", 1.0)]) == ["text", "a"]
    assert _context(monkeypatch, [TEXT], [other]) == ["text"]


def test_charts_mistaken_for_tables_are_not_added(monkeypatch):
    chart = _chunk("chart", "table", 5.0, "(Auto-generated description) This bar chart compares agents.")
    authors_words = _chunk("a", "table", 1.0, "Table 2: Accuracy on chart questions")
    assert _context(monkeypatch, [TEXT], [chart, authors_words]) == ["text", "a"]


@pytest.mark.parametrize("top, modality", [([TEXT], "text"), ([], None)])
def test_nothing_is_added_when_not_needed(monkeypatch, top, modality):
    assert _context(monkeypatch, top, [_chunk("a", "table", 5.0)], modality) == [c.chunk_id for c in top]
