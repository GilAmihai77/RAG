"""Tables always reach the LLM, without displacing other chunks."""
import pytest

from rag import generation
from rag.retrieval.retriever import RetrievedChunk


def _chunk(chunk_id, modality, score=0.0, caption=None):
    return RetrievedChunk(chunk_id, "arxiv:1", modality, 1, None, "t", None, None, caption, 0.0, 0.0, 0.0, score)


def _context(monkeypatch, top, tables, modality=None):
    def fake_retrieve(question, k, modality):
        return tables[:k] if modality == "table" else top

    monkeypatch.setattr(generation, "retrieve", fake_retrieve)
    return [c.chunk_id for c in generation._retrieve_context("q", 2, modality)]


TEXT = _chunk("text", "text")


def test_best_table_is_added_even_when_it_scores_low(monkeypatch):
    tables = [_chunk("a", "table", -9.0), _chunk("b", "table", -10.0)]
    assert _context(monkeypatch, [TEXT], tables) == ["text", "a"]


def test_more_tables_are_added_only_if_relevant_and_up_to_the_limit(monkeypatch):
    tables = [_chunk(i, "table", s) for i, s in (("a", 4.0), ("b", 3.0), ("c", 2.0), ("d", 1.0))]
    assert _context(monkeypatch, [TEXT], tables) == ["text", "a", "b", "c"]


def test_charts_mistaken_for_tables_are_not_added(monkeypatch):
    chart = _chunk("chart", "table", 5.0, "(Auto-generated description) This bar chart compares agents.")
    authors_words = _chunk("a", "table", 1.0, "Table 2: Accuracy on chart questions")
    assert _context(monkeypatch, [TEXT], [chart, authors_words]) == ["text", "a"]


@pytest.mark.parametrize("top, modality", [([TEXT, _chunk("own", "table")], None), ([TEXT], "text"), ([], None)])
def test_nothing_is_added_when_not_needed(monkeypatch, top, modality):
    assert _context(monkeypatch, top, [_chunk("a", "table", 5.0)], modality) == [c.chunk_id for c in top]
