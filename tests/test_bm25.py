from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.retriever import fuse


def _index():
    # "model" is in every chunk, "polycosci" in one
    rows = [
        ("a", "doc1", "text", "model", 3),
        ("a", "doc1", "text", "agent", 1),
        ("b", "doc1", "text", "model", 1),
        ("b", "doc1", "text", "polycosci", 1),
        ("c", "doc2", "table", "model", 1),
        ("d", "doc2", "text", None, 1),  # a chunk with no words
    ]
    return Bm25Index.build(rows)


def test_rare_term_outweighs_repeated_common_term():
    hits = _index().search(["model", "polycosci"], k=10)
    assert hits[0][0] == "b"


def test_only_chunks_with_a_query_term_score():
    ids = [c for c, _ in _index().search(["agent"], k=10)]
    assert ids == ["a"]


def test_unknown_terms_and_repeats_are_ignored():
    index = _index()
    assert index.search(["unseen"], k=10) == []
    assert index.search(["agent", "agent"], k=10) == index.search(["agent"], k=10)


def test_filters_and_k():
    index = _index()
    assert [c for c, _ in index.search(["model"], k=10, modality="table")] == ["c"]
    assert {c for c, _ in index.search(["model"], k=10, doc_ids=["doc1"])} == {"a", "b"}
    assert len(index.search(["model"], k=2)) == 2


def test_fuse_rewards_agreement_and_weights_branches():
    scores = fuse(["x", "y"], ["y", "z"], alpha=0.5, rrf_k=60)
    assert max(scores, key=scores.get) == "y"
    vector_heavy = fuse(["x"], ["z"], alpha=0.9, rrf_k=60)
    assert vector_heavy["x"] > vector_heavy["z"]
