"""Orchestrates: fetch -> parse -> caption -> embed -> upsert.

This is the module that replaces get_arxiv_data.ipynb / get_HF_data.ipynb /
make_embeddings.ipynb -- one call per document does the full multimodal
ingestion instead of three separate notebook passes over flat parquet files.
"""
import logging
import shutil
import tempfile
from pathlib import Path

import requests
from sqlalchemy import delete, select

from rag.config import get_settings
from rag.embeddings import get_embedder
from rag.parsing.figures import load_figure_image
from rag.parsing.pdf_parser import parse_pdf
from rag.parsing.tables import AUTO_DESCRIPTION_PREFIX, is_contents_list, table_embedding_text, table_to_json
from rag.pipeline.chunking import TextChunk, chunk_text_elements, coverage
from rag.sources.arxiv import ArxivPaper, arxiv_request
from rag.sources.huggingface import HFModelCard
from rag.storage.db import get_session
from rag.storage.models import Chunk, Document
from rag.storage.object_store import get_object_store

log = logging.getLogger(__name__)


def existing_doc_ids() -> set[str]:
    """Source-prefixed doc_ids already in the store ("arxiv:..." / "hf:...")."""
    with get_session() as session:
        return {row[0] for row in session.execute(select(Document.doc_id))}


def delete_documents(doc_ids: list[str]) -> None:
    """Remove documents and their chunks (e.g. an arXiv v1 superseded by v2).

    Object-store artifacts (raw PDF, figure crops) are left in place -- the
    store has no delete API, and orphaned files are harmless.
    """
    if not doc_ids:
        return
    with get_session() as session:
        session.execute(delete(Chunk).where(Chunk.doc_id.in_(doc_ids)))
        session.execute(delete(Document).where(Document.doc_id.in_(doc_ids)))


def _download_pdf(pdf_url: str, timeout: int = 30) -> bytes:
    with arxiv_request():
        response = requests.get(pdf_url, timeout=timeout)
    response.raise_for_status()
    return response.content


def _table_text(caption: str | None, table_json: dict, image_path: str | None, where: str) -> tuple[str, str | None]:
    """(text to embed, caption to store) for a table.

    Embeds only the table's semantic text (caption/headers/row labels) --
    numeric cells dilute a mean-pooled embedding and match no natural-language
    query. The full grid still reaches the LLM when this chunk survives final
    top-k retrieval (rag.retrieval.context.build_context).
    """
    if caption or not image_path:
        return table_embedding_text(caption, table_json), caption

    # No caption: headers and labels alone rarely say what a table is about
    # (and OCR garbles them), so have the VLM summarize the cropped image.
    from rag.captioning.vlm_caption import caption_table

    try:
        summary = caption_table(load_figure_image(image_path))
    except Exception as e:
        log.warning("Table summary failed for %s: %s", where, e)
        summary = ""
    if not summary:
        return table_embedding_text(None, table_json), None
    # Labelled in the stored caption so the LLM doesn't take it for the authors' words
    return table_embedding_text(summary, table_json), f"{AUTO_DESCRIPTION_PREFIX} {summary}"


# Below this share of the abstract found in the parsed text, the abstract from
# the arXiv metadata is added as its own chunk (the parse can lose it, e.g. as
# front matter when the paper has no "Abstract" heading).
_MIN_ABSTRACT_COVERAGE = 0.5


def ingest_arxiv_paper(paper: ArxivPaper, pdf_bytes: bytes | None = None) -> None:
    """Parse, embed and store one paper, replacing any earlier version of its
    chunks. `pdf_bytes` skips the download (re-ingesting a stored PDF)."""
    settings = get_settings()
    embedder = get_embedder()
    object_store = get_object_store()

    # doc_id is the primary key across BOTH sources, so it carries a source
    # prefix ("arxiv:2607.11881v1" / "hf:org/model") -- uniqueness must not
    # rest on arxiv and HF never minting the same id string.
    doc_id = f"arxiv:{paper.arxiv_id}"

    if pdf_bytes is None:
        pdf_bytes = _download_pdf(paper.pdf_url)
    raw_uri = object_store.put(f"arxiv/{paper.arxiv_id}.pdf", pdf_bytes, content_type="application/pdf")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"rag_{paper.arxiv_id}_"))
    pdf_path = tmp_dir / f"{paper.arxiv_id}.pdf"
    pdf_path.write_bytes(pdf_bytes)

    try:
        elements = parse_pdf(pdf_path, strategy=settings.parsing_strategy, image_output_dir=tmp_dir / "images")

        text_chunks = chunk_text_elements(elements)
        if paper.abstract and coverage(paper.abstract, text_chunks) < _MIN_ABSTRACT_COVERAGE:
            text_chunks.insert(0, TextChunk(text=" ".join(paper.abstract.split()), page_number=1, section_title="Abstract"))
        table_elements = [e for e in elements if e.modality == "table"]
        figure_elements = [e for e in elements if e.modality == "figure"]

        # -- build (text_for_embedding, chunk_kwargs) pairs per modality --
        pending: list[tuple[str, dict]] = []

        for tc in text_chunks:
            pending.append((tc.text, dict(modality="text", page_number=tc.page_number, section_title=tc.section_title)))

        for el in table_elements:
            table_json = table_to_json(el)
            if is_contents_list(el.caption, table_json):
                continue  # the sections it lists are already chunked as text
            text_for_embedding, caption = _table_text(el.caption, table_json, el.image_path, where=f"{paper.arxiv_id} page {el.page_number}")
            if not text_for_embedding:
                # No semantic text obtainable at all -- skip the table rather
                # than embed a wall of numbers (same policy as figures whose
                # caption call fails).
                log.warning("Skipping table on page %s of %s: no semantic text to embed", el.page_number, paper.arxiv_id)
                continue
            # Keep the crop: OCR often garbles headers and cells, so the LLM gets
            # the original next to the markdown (rag.retrieval.context).
            image_uri = None
            if el.image_path:
                table_image = load_figure_image(el.image_path)
                image_uri = object_store.put(
                    f"arxiv/{paper.arxiv_id}/tables/{Path(el.image_path).name}",
                    table_image.image_bytes,
                    content_type=table_image.content_type,
                )
            pending.append(
                (
                    text_for_embedding,
                    dict(
                        modality="table",
                        image_uri=image_uri,
                        page_number=el.page_number,
                        table_json=table_json,
                        caption=caption,
                        bbox=el.bbox,
                    ),
                )
            )

        for el in figure_elements:
            if not el.text:
                # Only figures with a PDF-native "Figure N: ..." caption (the
                # authors' own words, found adjacent during parsing) are
                # ingested. A VLM re-describing the cropped image yields
                # generic text ("two robot arms and a toy car") with no real
                # semantic signal, so embedding it would only add noise --
                # skip the figure entirely, image upload included.
                log.info("Skipping uncaptioned figure on page %s of %s", el.page_number, paper.arxiv_id)
                continue
            caption = el.text
            figure_image = load_figure_image(el.image_path)
            image_uri = object_store.put(
                f"arxiv/{paper.arxiv_id}/figures/{Path(el.image_path).name}",
                figure_image.image_bytes,
                content_type=figure_image.content_type,
            )
            pending.append(
                (
                    caption,
                    dict(modality="figure", page_number=el.page_number, image_uri=image_uri, caption=caption, bbox=el.bbox),
                )
            )

        if not pending:
            log.warning("No chunks extracted for arxiv:%s", paper.arxiv_id)
            return

        texts = [text for text, _ in pending]
        embeddings = embedder.embed_text(texts, is_query=False)

        with get_session() as session:
            session.merge(
                Document(
                    doc_id=doc_id,
                    source="arxiv",
                    title=paper.title,
                    raw_object_uri=raw_uri,
                    doc_metadata={
                        "authors": paper.authors,
                        "categories": paper.categories,
                        "published": paper.published,
                        "abstract": paper.abstract,
                    },
                )
            )
            # Re-ingesting the same paper (merge above) must replace its
            # chunks, not pile new rows on top of the old embeddings.
            session.execute(delete(Chunk).where(Chunk.doc_id == doc_id))
            for (text, kwargs), embedding in zip(pending, embeddings):
                bbox = kwargs.pop("bbox", None)
                session.add(
                    Chunk(
                        doc_id=doc_id,
                        text_for_embedding=text,
                        embedding_model=settings.local_embedding_model
                        if settings.embedding_provider == "local"
                        else settings.bedrock_embedding_model_id,
                        embedding=embedding.tolist(),
                        bbox_x1=bbox.x1 if bbox else None,
                        bbox_y1=bbox.y1 if bbox else None,
                        bbox_x2=bbox.x2 if bbox else None,
                        bbox_y2=bbox.y2 if bbox else None,
                        **kwargs,
                    )
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def ingest_hf_model(model: HFModelCard) -> None:
    """HF model cards are text-only: one summary chunk (metadata header +
    cleaned description) always, plus one chunk per extracted README section
    (intended use / limitations / training), mirroring how paper sections
    carry a section_title."""
    settings = get_settings()
    embedder = get_embedder()

    card_chunks: list[tuple[str, str | None]] = [(model.retrieval_text, None)]
    for section_title, section_text in (
        ("Intended use", model.intended_use),
        ("Limitations", model.limitations),
        ("Training", model.training_summary),
    ):
        if section_text:
            # prefix the model id so a section chunk stays self-describing
            # when it's retrieved without its siblings
            card_chunks.append((f"{model.hf_id} | {section_title}\n{section_text}", section_title))

    embeddings = embedder.embed_text([text for text, _ in card_chunks], is_query=False)

    # same source-prefix scheme as ingest_arxiv_paper
    doc_id = f"hf:{model.hf_id}"
    with get_session() as session:
        session.merge(
            Document(
                doc_id=doc_id,
                source="huggingface",
                title=model.title,
                raw_object_uri=None,
                doc_metadata={
                    "model_type": model.model_type,
                    "tags": model.tags,
                    "downloads": model.downloads,
                    "paper_arxiv_id": model.paper_arxiv_id,
                },
            )
        )
        session.execute(delete(Chunk).where(Chunk.doc_id == doc_id))
        for (text, section_title), embedding in zip(card_chunks, embeddings):
            session.add(
                Chunk(
                    doc_id=doc_id,
                    modality="text",
                    page_number=None,
                    section_title=section_title,
                    text_for_embedding=text,
                    embedding_model=settings.local_embedding_model
                    if settings.embedding_provider == "local"
                    else settings.bedrock_embedding_model_id,
                    embedding=embedding.tolist(),
                )
            )
