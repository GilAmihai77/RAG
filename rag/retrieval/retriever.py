"""Hybrid retrieval: pgvector cosine ranking + BM25 ranking (rag.retrieval.bm25),
fused with weighted Reciprocal Rank Fusion, then reranked by a cross-encoder.

RRF works on ranks, not raw scores, so the unbounded BM25 scale and the
[0,1] cosine scale never mix (a raw weighted sum let the vector term dominate
regardless of alpha). BM25 scores any chunk holding a query term, weighting
rare terms far above common ones. The fused top rerank_candidates (default 30) then go
through a cross-encoder that scores each (query, chunk_text) pair jointly --
one batched forward pass -- and the top k by that score are returned.

Because text chunks, table captions/headers, and figure captions are all
embedded into the same vector space (see rag.embeddings), one query here
searches across all three modalities; pass `modality` to restrict to one.
Full table grids and figure images enter the pipeline only after final top-k
selection (rag.retrieval.context.build_context).
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from sqlalchemy import text

from rag.config import get_settings
from rag.embeddings import get_embedder
from rag.retrieval.bm25 import bm25_search
from rag.storage.db import get_session


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    modality: str
    page_number: int | None
    section_title: str | None
    text_for_embedding: str
    table_json: dict[str, Any] | None
    image_uri: str | None
    caption: str | None
    vector_score: float
    text_score: float
    combined_score: float  # weighted RRF of the two rankings
    rerank_score: float | None = None  # cross-encoder score; None if reranking disabled
    # attribution, from the parent document
    title: str | None = None
    authors: list[str] | None = None  # None for model cards and papers ingested before authors were stored

    @property
    def source_url(self) -> str | None:
        """Link to the original paper/model page, derived from the doc_id prefix."""
        source, _, source_id = self.doc_id.partition(":")
        if source == "arxiv":
            return f"https://arxiv.org/abs/{source_id}"
        if source == "hf":
            return f"https://huggingface.co/{source_id}"
        return None


def _vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec.tolist()) + "]"


_VECTOR_SQL = text(
    """
    SELECT chunk_id, 1 - (embedding <=> (:query_embedding)::vector) AS vector_score
    FROM chunks
    WHERE ((:modality)::text IS NULL OR modality = (:modality)::text)
      AND ((:doc_ids)::text[] IS NULL OR doc_id = ANY((:doc_ids)::text[]))
    ORDER BY embedding <=> (:query_embedding)::vector
    LIMIT :candidate_k
    """
)

_ROWS_SQL = text(
    """
    SELECT c.chunk_id, c.doc_id, c.modality, c.page_number, c.section_title,
           c.text_for_embedding, c.table_json, c.image_uri, c.caption,
           d.title, d.doc_metadata->'authors' AS authors
    FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
    WHERE c.chunk_id = ANY((:ids)::uuid[])
    """
)


@lru_cache(maxsize=128)
def _query_embedding(query: str) -> str:
    """One embedding per query string: answering a question searches it twice
    (top k, then the extra tables in rag.generation.retrieve_context)."""
    return _vector_literal(get_embedder().embed_text([query], is_query=True)[0])


def fuse(vector_ids: list[str], text_ids: list[str], alpha: float, rrf_k: int) -> dict[str, float]:
    """Weighted Reciprocal Rank Fusion of two best-first id lists."""
    scores: dict[str, float] = {}
    for rank, chunk_id in enumerate(vector_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + alpha / (rrf_k + rank)
    for rank, chunk_id in enumerate(text_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1 - alpha) / (rrf_k + rank)
    return scores


def retrieve(
    query: str,
    k: int = 10,
    alpha: float | None = None,
    modality: Literal["text", "table", "figure"] | None = None,
    candidate_k: int = 200,
    rerank: bool | None = None,
    doc_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: RRF-fused hybrid search, then cross-encoder rerank.

    `rerank=None` follows settings.reranker_enabled; pass False to get the
    raw fusion ranking (e.g. for evaluating the stages separately).
    `doc_ids` restricts the search to those documents.
    """
    settings = get_settings()
    alpha = alpha if alpha is not None else settings.hybrid_alpha
    rerank = rerank if rerank is not None else settings.reranker_enabled

    # With reranking on, pull a wider fused pool for the cross-encoder to sort.
    fetch_k = max(k, settings.rerank_candidates) if rerank else k

    with get_session() as session:
        vector_hits = session.execute(
            _VECTOR_SQL,
            {
                "query_embedding": _query_embedding(query),
                "modality": modality,
                "doc_ids": doc_ids,
                "candidate_k": candidate_k,
            },
        ).all()
    text_hits = bm25_search(query, candidate_k, modality, doc_ids)

    vector_score = {str(chunk_id): float(score) for chunk_id, score in vector_hits}
    text_score = dict(text_hits)
    combined = fuse(list(vector_score), list(text_score), alpha, settings.rrf_k)
    top_ids = sorted(combined, key=combined.get, reverse=True)[:fetch_k]
    if not top_ids:
        return []

    with get_session() as session:
        rows = {str(r["chunk_id"]): r for r in session.execute(_ROWS_SQL, {"ids": top_ids}).mappings()}
    chunks = [
        RetrievedChunk(
            **{**rows[cid], "chunk_id": cid},
            vector_score=vector_score.get(cid, 0.0),
            text_score=text_score.get(cid, 0.0),
            combined_score=combined[cid],
        )
        for cid in top_ids
        if cid in rows
    ]

    if rerank and chunks:
        from rag.retrieval.reranker import rerank_chunks  # lazy: keeps the model out of ingest-only processes

        chunks = rerank_chunks(query, chunks, k)
    return chunks[:k]
