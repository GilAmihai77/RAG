"""HTTP query service: a thin FastAPI wrapper around hybrid retrieval.

Same read path as `rag query` (retrieve -> build_context), exposed over HTTP so
the deployed stack (ECS/App Runner + RDS + S3) can serve users without shell
access. Ingestion stays a CLI/batch concern -- this app is read-only.

Figures: the object store (local disk or a private S3 bucket) isn't browsable
by clients, so figure and table results carry an `image_url` pointing back at this
service (/figures/{chunk_id}), which streams the bytes server-side. Serving by
chunk_id rather than by raw URI keeps clients from fetching arbitrary
objects/paths through us.
"""
import logging
import mimetypes
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import select

from rag.config import get_settings
from rag.retrieval.context import build_context
from rag.retrieval.retriever import retrieve
from rag.storage.db import get_session
from rag.storage.models import Chunk
from rag.storage.object_store import get_object_store

log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Load the embedding model (and reranker, if enabled) at startup, not on
    # the first user query -- otherwise whoever queries first eats the
    # multi-second model load.
    from rag.embeddings import get_embedder

    get_embedder().embed_text(["warmup"], is_query=True)

    if get_settings().reranker_enabled:
        from rag.retrieval.reranker import get_reranker

        get_reranker().predict([("warmup", "warmup")])
    yield


app = FastAPI(title="RAG query API", lifespan=_lifespan)


class ChunkResult(BaseModel):
    chunk_id: str
    doc_id: str
    # attribution: who wrote the source and where the original lives
    title: str | None
    authors: list[str] | None  # None for model cards and papers ingested before authors were stored
    source_url: str | None
    modality: str
    page_number: int | None
    section_title: str | None
    # Prompt-ready block text: chunk text as-is, caption + markdown grid for
    # tables, caption for figures (see rag.retrieval.context).
    text: str
    image_url: str | None
    combined_score: float  # weighted RRF of the vector and BM25 rankings
    vector_score: float
    text_score: float  # BM25 score; 0 when no query word is in the chunk
    rerank_score: float | None  # cross-encoder score (results are ordered by this when enabled)


class QueryResponse(BaseModel):
    query: str
    results: list[ChunkResult]


class AnswerResponse(BaseModel):
    query: str
    answer: str
    sources: list[ChunkResult]  # the context blocks the LLM saw, rank order == citation numbering


def _chunk_results(chunks, blocks) -> list[ChunkResult]:
    return [
        ChunkResult(
            # raw-SQL retrieval hands chunk_id back as uuid.UUID, not str
            chunk_id=str(chunk.chunk_id),
            doc_id=chunk.doc_id,
            title=chunk.title,
            authors=chunk.authors,
            source_url=chunk.source_url,
            modality=chunk.modality,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            text=block.text,
            image_url=f"/figures/{chunk.chunk_id}" if chunk.image_uri else None,
            combined_score=chunk.combined_score,
            vector_score=chunk.vector_score,
            text_score=chunk.text_score,
            rerank_score=chunk.rerank_score,
        )
        for chunk, block in zip(chunks, blocks)
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/query", response_model=QueryResponse)
def query(
    q: str = Query(..., min_length=1, description="Natural-language query"),
    k: int = Query(10, ge=1, le=50),
    modality: Literal["text", "table", "figure"] | None = None,
) -> QueryResponse:
    chunks = retrieve(q, k=k, modality=modality)
    # include_images=False: blocks only need text here; figure bytes are
    # streamed lazily via /figures/{chunk_id} when the client asks for them
    blocks = build_context(chunks, include_images=False)
    return QueryResponse(query=q, results=_chunk_results(chunks, blocks))


@app.get("/ask", response_model=AnswerResponse)
def ask(
    q: str = Query(..., min_length=1, description="Natural-language question"),
    k: int = Query(6, ge=1, le=20),
    modality: Literal["text", "table", "figure"] | None = None,
) -> AnswerResponse:
    """Full RAG turn: retrieval + multimodal context + LLM answer (see
    rag.generation). Slower than /query -- it waits on the LLM call."""
    from rag.generation import answer as generate_answer

    result = generate_answer(q, k=k, modality=modality)
    return AnswerResponse(query=q, answer=result.answer, sources=_chunk_results(result.chunks, result.blocks))


@app.get("/figures/{chunk_id}")
def figure(chunk_id: str) -> Response:
    try:
        uuid.UUID(chunk_id)  # column is UUID-typed; a malformed id would error in SQL, not return no rows
    except ValueError:
        raise HTTPException(status_code=404, detail="No figure image for this chunk_id")
    with get_session() as session:
        image_uri = session.execute(select(Chunk.image_uri).where(Chunk.chunk_id == chunk_id)).scalar_one_or_none()
    if not image_uri:
        raise HTTPException(status_code=404, detail="No figure image for this chunk_id")
    try:
        image_bytes = get_object_store().get(image_uri)
    except Exception as e:
        log.warning("Failed to fetch figure %s: %s", image_uri, e)
        raise HTTPException(status_code=502, detail="Figure image unavailable") from e
    media_type = mimetypes.guess_type(image_uri)[0] or "image/jpeg"
    return Response(content=image_bytes, media_type=media_type)
