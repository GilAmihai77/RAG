"""Cross-encoder reranking: stage 2 of retrieval.

Unlike the bi-encoder (which embeds query and chunk separately), the
cross-encoder reads each (query, chunk_text) pair jointly and outputs one
relevance score -- far more accurate, but O(pairs), so it only ever sees the
fused top rerank_candidates, never the corpus. All pairs are scored in one
batched forward pass.

Tables and figures are judged by the same semantic text the retriever
indexed (caption/headers, never the markdown grid) -- see
rag.parsing.tables.table_embedding_text for the rationale.
"""
import logging
import os
from functools import lru_cache
from typing import TYPE_CHECKING

from rag.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

    from rag.retrieval.retriever import RetrievedChunk

log = logging.getLogger(__name__)


@lru_cache
def get_reranker() -> "CrossEncoder":
    """Load the cross-encoder once per process (same pattern as get_embedder:
    without the cache every retrieve() call would reload the model)."""
    import torch
    from sentence_transformers import CrossEncoder

    settings = get_settings()
    # process-wide: the query embedder runs on the same threads
    torch.set_num_threads(settings.torch_threads or os.cpu_count() or 1)
    log.info("Loading reranker %s (%d threads)", settings.reranker_model, torch.get_num_threads())
    # raw logits for every model: some (bge) default to a sigmoid, which would
    # put their scores on a different scale from the thresholds in rag.generation
    return CrossEncoder(
        settings.reranker_model, max_length=settings.reranker_max_length, activation_fn=torch.nn.Identity()
    )


def rerank_chunks(query: str, chunks: "list[RetrievedChunk]", k: int) -> "list[RetrievedChunk]":
    """Score all (query, chunk) pairs in one batch, return the top k.

    Pairs longer than the model's window (512 tokens for MiniLM) are
    truncated on the chunk side; chunks were embedded under the same limit
    (e5-base-v2), so the reranker sees the text the retriever indexed.
    """
    pairs = [(query, chunk.text_for_embedding) for chunk in chunks]
    scores = get_reranker().predict(pairs)
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)
    return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[:k]
