"""SQLAlchemy models for the multimodal chunk store.

One `documents` row per source paper/model-card; one `chunks` row per
retrievable unit regardless of modality (text paragraph, table, or figure).
Keeping modalities in a single table (discriminated by `modality`) rather than
three tables is what lets retrieval run a single ANN query across all of them.
"""
import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from rag.config import get_settings

EMBEDDING_DIM = get_settings().embedding_dim


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String, primary_key=True)  # source-prefixed: "arxiv:2607.11881v1" | "hf:org/model"
    source: Mapped[str] = mapped_column(String, nullable=False)  # "arxiv" | "huggingface"
    title: Mapped[str] = mapped_column(Text, nullable=False)
    raw_object_uri: Mapped[str | None] = mapped_column(String, nullable=True)  # original PDF in ObjectStore
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    chunks: Mapped[list["Chunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.doc_id"), nullable=False)

    modality: Mapped[str] = mapped_column(String, nullable=False)  # "text" | "table" | "figure"
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(String, nullable=True)

    bbox_x1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_x2: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y2: Mapped[float | None] = mapped_column(Float, nullable=True)

    # what actually got embedded: raw text for text chunks, semantic-only text
    # for tables (caption + headers + row labels -- never numeric cells, see
    # rag.parsing.tables.table_embedding_text), caption for figures -- always
    # populated so retrieval is modality-agnostic. The full table grid / figure
    # image is only materialized into LLM context for final top-k chunks
    # (rag.retrieval.context.build_context).
    text_for_embedding: Mapped[str] = mapped_column(Text, nullable=False)

    # modality-specific payloads: table_json for tables, image_uri for figures and tables
    table_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    image_uri: Mapped[str | None] = mapped_column(String, nullable=True)  # ObjectStore URI; figures and tables
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)  # figure/table only

    embedding_model: Mapped[str] = mapped_column(String, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    document: Mapped["Document"] = relationship(back_populates="chunks")


Index("ix_chunks_doc_id", Chunk.doc_id)
Index("ix_chunks_modality", Chunk.modality)
# ANN (HNSW) + full-text GIN indexes are created via raw SQL in the Alembic
# migration -- neither is expressible as a plain SQLAlchemy Index here
