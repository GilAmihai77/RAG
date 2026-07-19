"""Hybrid retrieval: pgvector cosine similarity + Postgres full-text search,
combined with a weighted sum -- the SQL-native successor to the notebook's
manual embedding + TF-IDF fusion (notebooks/retrieve_and_rank.ipynb).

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
    combined_score: float


def _vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec.tolist()) + "]"


_HYBRID_SQL = text(
    """
    WITH vector_scores AS (
        SELECT chunk_id, 1 - (embedding <=> (:query_embedding)::vector) AS vector_score
        FROM chunks
        WHERE ((:modality)::text IS NULL OR modality = (:modality)::text)
        ORDER BY embedding <=> (:query_embedding)::vector
        LIMIT :candidate_k
    ),
    text_scores AS (
        SELECT chunk_id,
               ts_rank_cd(to_tsvector('english', text_for_embedding), plainto_tsquery('english', :query_text)) AS text_score
        FROM chunks
        WHERE ((:modality)::text IS NULL OR modality = (:modality)::text)
          AND to_tsvector('english', text_for_embedding) @@ plainto_tsquery('english', :query_text)
    )
    SELECT c.chunk_id, c.doc_id, c.modality, c.page_number, c.section_title,
           c.text_for_embedding, c.table_json, c.image_uri, c.caption,
           COALESCE(v.vector_score, 0) AS vector_score,
           COALESCE(t.text_score, 0) AS text_score,
           :alpha * COALESCE(v.vector_score, 0) + (1 - :alpha) * COALESCE(t.text_score, 0) AS combined_score
    FROM chunks c
    LEFT JOIN vector_scores v ON v.chunk_id = c.chunk_id
    LEFT JOIN text_scores t ON t.chunk_id = c.chunk_id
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
) -> list[RetrievedChunk]:
    settings = get_settings()
    alpha = alpha if alpha is not None else settings.hybrid_alpha

    embedder = get_embedder()
    query_embedding = embedder.embed_text([query], is_query=True)[0]

    with get_session() as session:
        rows = session.execute(
            _HYBRID_SQL,
            {
                "query_embedding": _vector_literal(query_embedding),
                "query_text": query,
                "alpha": alpha,
                "modality": modality,
                "candidate_k": candidate_k,
                "k": k,
            },
        ).mappings().all()

    return [RetrievedChunk(**dict(row)) for row in rows]
