"""Hybrid retrieval: pgvector cosine ranking + Postgres full-text ranking,
fused with weighted Reciprocal Rank Fusion, then reranked by a cross-encoder.

RRF works on ranks, not raw scores, so the unbounded ts_rank_cd scale and the
[0,1] cosine scale never mix (a raw weighted sum let the vector term dominate
regardless of alpha). The full-text branch matches query terms with OR
semantics (partial coverage qualifies, fuller coverage ranks higher) rather
than plainto_tsquery's all-terms AND. The fused top rerank_candidates (default 30) then go
through a cross-encoder that scores each (query, chunk_text) pair jointly --
one batched forward pass -- and the top k by that score are returned.

Because text chunks, table captions/headers, and figure captions are all
embedded into the same vector space (see rag.embeddings), one query here
searches across all three modalities; pass `modality` to restrict to one.
Full table grids and figure images enter the pipeline only after final top-k
selection (rag.retrieval.context.build_context).
"""
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sqlalchemy import text

from rag.config import get_settings
from rag.embeddings import get_embedder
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


_HYBRID_SQL = text(
    """
    WITH or_query AS (
        -- plainto_tsquery ANDs every term, which drops a chunk over one
        -- missing word; re-join the lexemes with OR so partial coverage still
        -- matches, and let ts_rank_cd's cover-density scoring rank fuller,
        -- tighter coverage higher. An empty tsquery (all stopwords) matches
        -- nothing, same as before.
        SELECT CASE WHEN raw.q = ''::tsquery THEN raw.q
                    ELSE to_tsquery('english', replace(raw.q::text, ' & ', ' | '))
               END AS tsq
        FROM (SELECT plainto_tsquery('english', :query_text) AS q) raw
    ),
    vector_ranked AS (
        SELECT chunk_id,
               1 - (embedding <=> (:query_embedding)::vector) AS vector_score,
               ROW_NUMBER() OVER (ORDER BY embedding <=> (:query_embedding)::vector) AS rank
        FROM chunks
        WHERE ((:modality)::text IS NULL OR modality = (:modality)::text)
          AND ((:doc_ids)::text[] IS NULL OR doc_id = ANY((:doc_ids)::text[]))
        ORDER BY embedding <=> (:query_embedding)::vector
        LIMIT :candidate_k
    ),
    text_ranked AS (
        SELECT chunk_id, text_score,
               ROW_NUMBER() OVER (ORDER BY text_score DESC) AS rank
        FROM (
            SELECT chunk_id,
                   ts_rank_cd(to_tsvector('english', text_for_embedding), or_query.tsq) AS text_score
            FROM chunks, or_query
            WHERE ((:modality)::text IS NULL OR modality = (:modality)::text)
              AND ((:doc_ids)::text[] IS NULL OR doc_id = ANY((:doc_ids)::text[]))
              AND to_tsvector('english', text_for_embedding) @@ or_query.tsq
            ORDER BY text_score DESC
            LIMIT :candidate_k
        ) matches
    )
    SELECT c.chunk_id, c.doc_id, c.modality, c.page_number, c.section_title,
           c.text_for_embedding, c.table_json, c.image_uri, c.caption,
           d.title, d.doc_metadata->'authors' AS authors,
           COALESCE(v.vector_score, 0) AS vector_score,
           COALESCE(t.text_score, 0) AS text_score,
           :alpha * COALESCE(1.0 / (:rrf_k + v.rank), 0)
           + (1 - :alpha) * COALESCE(1.0 / (:rrf_k + t.rank), 0) AS combined_score
    FROM chunks c
    JOIN documents d ON d.doc_id = c.doc_id
    LEFT JOIN vector_ranked v ON v.chunk_id = c.chunk_id
    LEFT JOIN text_ranked t ON t.chunk_id = c.chunk_id
    WHERE v.chunk_id IS NOT NULL OR t.chunk_id IS NOT NULL
    ORDER BY combined_score DESC
    LIMIT :k
    """
)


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

    embedder = get_embedder()
    query_embedding = embedder.embed_text([query], is_query=True)[0]

    with get_session() as session:
        rows = session.execute(
            _HYBRID_SQL,
            {
                "query_embedding": _vector_literal(query_embedding),
                "query_text": query,
                "alpha": alpha,
                "rrf_k": settings.rrf_k,
                "modality": modality,
                "doc_ids": doc_ids,
                "candidate_k": candidate_k,
                "k": fetch_k,
            },
        ).mappings().all()

    chunks = [RetrievedChunk(**dict(row)) for row in rows]

    if rerank and chunks:
        from rag.retrieval.reranker import rerank_chunks  # lazy: keeps the model out of ingest-only processes

        chunks = rerank_chunks(query, chunks, k)
    return chunks[:k]
