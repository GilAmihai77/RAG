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

from rag.config import get_settings
from rag.embeddings import get_embedder
from rag.parsing.figures import load_figure_image
from rag.parsing.pdf_parser import parse_pdf
from rag.parsing.tables import table_to_json, table_to_markdown
from rag.pipeline.chunking import chunk_text_elements
from rag.sources.arxiv import ArxivPaper
from rag.sources.huggingface import HFModelCard
from rag.storage.db import get_session
from rag.storage.models import Chunk, Document
from rag.storage.object_store import get_object_store

log = logging.getLogger(__name__)


def _download_pdf(pdf_url: str, timeout: int = 30) -> bytes:
    response = requests.get(pdf_url, timeout=timeout)
    response.raise_for_status()
    return response.content


def ingest_arxiv_paper(paper: ArxivPaper) -> None:
    settings = get_settings()
    embedder = get_embedder()
    object_store = get_object_store()

    pdf_bytes = _download_pdf(paper.pdf_url)
    raw_uri = object_store.put(f"arxiv/{paper.arxiv_id}.pdf", pdf_bytes, content_type="application/pdf")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"rag_{paper.arxiv_id}_"))
    pdf_path = tmp_dir / f"{paper.arxiv_id}.pdf"
    pdf_path.write_bytes(pdf_bytes)

    try:
        elements = parse_pdf(pdf_path, strategy=settings.parsing_strategy, image_output_dir=tmp_dir / "images")

        text_chunks = chunk_text_elements(elements)
        table_elements = [e for e in elements if e.modality == "table"]
        figure_elements = [e for e in elements if e.modality == "figure"]

        # -- build (text_for_embedding, chunk_kwargs) pairs per modality --
        pending: list[tuple[str, dict]] = []

        for tc in text_chunks:
            pending.append((tc.text, dict(modality="text", page_number=tc.page_number, section_title=tc.section_title)))

        for el in table_elements:
            table_json = table_to_json(el)
            markdown = table_to_markdown(table_json)
            pending.append(
                (
                    markdown,
                    dict(
                        modality="table",
                        page_number=el.page_number,
                        table_json=table_json,
                        bbox=el.bbox,
                    ),
                )
            )

        for el in figure_elements:
            figure_image = load_figure_image(el.image_path)
            image_uri = object_store.put(
                f"arxiv/{paper.arxiv_id}/figures/{Path(el.image_path).name}",
                figure_image.image_bytes,
                content_type=figure_image.content_type,
            )
            if el.text:
                # A PDF-native "Figure N: ..." caption was found adjacent to this
                # figure during parsing -- ground truth from the paper's authors,
                # so prefer it over a VLM re-describing the cropped image.
                caption = el.text
            else:
                from rag.captioning.vlm_caption import caption_figure  # lazy: avoid loading the HF Inference client at import time

                try:
                    caption = caption_figure(figure_image)
                except Exception as e:
                    # A single bad caption call (rate limit, model cold-start, network
                    # blip) shouldn't sink the whole paper's text+table chunks -- skip
                    # just this figure, still uploaded to the object store above.
                    log.warning("Caption failed for %s figure %s: %s", paper.arxiv_id, el.image_path, e)
                    continue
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
                    doc_id=paper.arxiv_id,
                    source="arxiv",
                    title=paper.title,
                    raw_object_uri=raw_uri,
                    doc_metadata={"categories": paper.categories, "published": paper.published, "abstract": paper.abstract},
                )
            )
            for (text, kwargs), embedding in zip(pending, embeddings):
                bbox = kwargs.pop("bbox", None)
                session.add(
                    Chunk(
                        doc_id=paper.arxiv_id,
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
    """HF model cards are text-only -- one chunk per card, no PDF parsing needed."""
    settings = get_settings()
    embedder = get_embedder()

    embedding = embedder.embed_text([model.retrieval_text], is_query=False)[0]

    with get_session() as session:
        session.merge(
            Document(
                doc_id=model.hf_id,
                source="huggingface",
                title=model.title,
                raw_object_uri=None,
                doc_metadata={"tags": model.tags, "downloads": model.downloads, "paper_arxiv_id": model.paper_arxiv_id},
            )
        )
        session.add(
            Chunk(
                doc_id=model.hf_id,
                modality="text",
                page_number=None,
                section_title=None,
                text_for_embedding=model.retrieval_text,
                embedding_model=settings.local_embedding_model
                if settings.embedding_provider == "local"
                else settings.bedrock_embedding_model_id,
                embedding=embedding.tolist(),
            )
        )
