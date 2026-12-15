"""The agent's limits hold whatever the LLM replies, and it always answers."""
import pytest

from rag import agent
from rag.generation import Answer
from rag.retrieval.retriever import RetrievedChunk


def _chunk(chunk_id):
    return RetrievedChunk(chunk_id, "arxiv:1", "text", 1, None, "t", None, None, None, 0.0, 0.0, 0.0, 0.0)


@pytest.fixture
def run(monkeypatch):
    """Run the agent on scripted LLM replies (the last one repeats)."""

    def _run(replies, results=None, first=("start",)):
        calls = []

        def generate(parts, system):
            calls.append(parts)
            reply = replies[min(len(calls), len(replies)) - 1]
            if isinstance(reply, Exception):
                raise reply
            return reply

        def retrieve(query, k, modality=None):
            names = results[query] if results is not None else [f"{query}-{i}" for i in range(k)]
            return [_chunk(n) for n in names]

        monkeypatch.setattr(agent, "generate", generate)
        monkeypatch.setattr(agent, "retrieve", retrieve)
        monkeypatch.setattr(agent, "retrieve_context", lambda q, k, m: [_chunk(n) for n in first])
        monkeypatch.setattr(agent, "answer_from_chunks", lambda q, chunks: Answer(q, "answer", chunks, []))
        result = agent.agentic_answer("the question")
        return [c.chunk_id for c in result.chunks], result.searches, len(calls)

    return _run


def test_enough_context_means_no_search(run):
    assert run(["All covered.\nENOUGH"]) == (["start"], [], 1)


def test_searches_until_the_context_is_enough(run):
    replies = ["The reason is missing.\nSEARCH: why a", "ENOUGH"]
    assert run(replies, {"why a": ["start", "x"]}) == (["start", "x"], ["why a"], 2)


def test_rounds_queries_and_chunks_are_limited(run):
    replies = ["\n".join(f"SEARCH: r{r}q{q}" for q in range(5)) for r in range(9)]
    chunks, searches, calls = run(replies)
    assert calls == agent.MAX_ROUNDS
    assert len(searches) == agent.MAX_ROUNDS * agent.MAX_QUERIES
    assert len(chunks) == 1 + len(searches) * agent.MAX_NEW_CHUNKS


def test_repeated_searches_stop_the_loop(run):
    assert run(["SEARCH: the question"])[1:] == ([], 1)
    assert run(["SEARCH: a", "SEARCH: A"])[1:] == (["a"], 2)


def test_stops_when_nothing_new_is_found(run):
    assert run(["SEARCH: a"], {"a": ["start"]}) == (["start"], ["a"], 1)


def test_the_same_chunk_is_added_once(run):
    assert run(["SEARCH: a\nSEARCH: b", "ENOUGH"], {"a": ["x"], "b": ["x", "y"]})[0] == ["start", "x", "y"]


def test_a_failed_or_unclear_check_still_answers(run):
    assert run([RuntimeError("down")]) == (["start"], [], 1)
    assert run(["I am not sure."]) == (["start"], [], 1)


def test_nothing_retrieved_means_no_check(run):
    assert run(["SEARCH: a"], first=()) == ([], [], 0)


def test_formatting_around_the_search_line_is_ignored(run):
    assert run(["**SEARCH: why a**", "ENOUGH"], {"why a": ["x"]})[1] == ["why a"]
