"""Turn final top-k retrieved chunks into LLM-ready context blocks.

Embeddings deliberately carry only semantic text (chunk text, table
caption/headers, figure captions -- see rag.pipeline.ingest). The heavy
payloads live in the DB/object store and are materialized here, only for the
chunks that actually survived final top-k selection:

- text chunk   -> its text as-is
- table chunk  -> caption + the full markdown grid rendered from table_json
                  (the numbers re-enter the pipeline here, where the
                  answering LLM can read them -- never in the embedding) + the
                  cropped table image, since OCR can garble headers and cells
- figure chunk -> caption + the cropped image bytes from the object store,
                  ready for a multimodal message
"""
import logging
from dataclasses import dataclass

from rag.parsing.tables import table_to_markdown
from rag.retrieval.retriever import RetrievedChunk
from rag.storage.object_store import get_object_store

log = logging.getLogger(__name__)


@dataclass
class ContextBlock:
    modality: str  # "text" | "table" | "figure"
    text: str  # prompt-facing text for this block
    image_bytes: bytes | None = None  # figures and tables (None if fetch failed or skipped)
    image_uri: str | None = None  # figures and tables
    source: RetrievedChunk | None = None  # provenance (doc, page, scores)


def build_context(chunks: list[RetrievedChunk], include_images: bool = True) -> list[ContextBlock]:
    """Expand retrieved chunks into context blocks, preserving rank order."""
    object_store = get_object_store() if include_images else None

    blocks: list[ContextBlock] = []
    for chunk in chunks:
        image_bytes = None
        if include_images and chunk.image_uri:
            try:
                image_bytes = object_store.get(chunk.image_uri)
            except Exception as e:
                # A missing/unreachable image shouldn't sink the whole
                # context -- the caption or markdown alone is still useful.
                log.warning("Failed to fetch image %s: %s", chunk.image_uri, e)
        if chunk.modality == "table" and chunk.table_json:
            markdown = table_to_markdown(chunk.table_json)
            text = f"{chunk.caption}\n{markdown}" if chunk.caption else markdown
            blocks.append(
                ContextBlock(
                    modality="table", text=text, image_bytes=image_bytes, image_uri=chunk.image_uri, source=chunk
                )
            )
        elif chunk.modality == "figure":
            blocks.append(
                ContextBlock(
                    modality="figure",
                    text=chunk.caption or chunk.text_for_embedding,
                    image_bytes=image_bytes,
                    image_uri=chunk.image_uri,
                    source=chunk,
                )
            )
        else:
            blocks.append(ContextBlock(modality=chunk.modality, text=chunk.text_for_embedding, source=chunk))
    return blocks
