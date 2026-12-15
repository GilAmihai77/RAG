"""Entrypoint: `rag ingest --source arxiv --limit 50`, `rag query "..."`."""
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import typer

from rag.pipeline.ingest import delete_documents, existing_doc_ids, ingest_arxiv_paper, ingest_hf_model
from rag.retrieval.retriever import RetrievedChunk, retrieve
from rag.sources import arxiv, huggingface
from rag.sources.arxiv import ArxivPaper
from rag.sources.relevance import is_about_llms

app = typer.Typer()
log = logging.getLogger(__name__)

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _base_arxiv_id(arxiv_id: str) -> str:
    return _ARXIV_VERSION_RE.sub("", arxiv_id)


def _credit(chunk: RetrievedChunk) -> str:
    """One-line attribution: title, authors (when stored), link to the original."""
    authors = chunk.authors or []
    names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    return " | ".join(p for p in (chunk.title, names, chunk.source_url) if p)


def _ingest_one_arxiv(paper: ArxivPaper) -> tuple[str, str | None]:
    """Runs in a worker process (hi_res parsing is the CPU-bound cost, so
    parallelizing across processes -- not threads -- actually uses more cores).
    Returns (arxiv_id, error_message_or_None) instead of raising, since an
    exception raised inside a worker still needs to surface as a per-paper
    failure rather than aborting the whole pool.
    """
    try:
        ingest_arxiv_paper(paper)
    except Exception as e:
        return paper.arxiv_id, str(e)
    return paper.arxiv_id, None


@app.command()
def ingest(
    source: str = typer.Option(..., help="arxiv | huggingface"),
    limit: int = typer.Option(50, help="Documents to actually ingest (discovery keeps scanning until this many pass the filters)"),
    since: str = typer.Option("2025-01-01", help="Only include documents from this date onward (YYYY-MM-DD)"),
    workers: int = typer.Option(
        1,
        help="Parallel worker processes for arxiv hi_res parsing (CPU-bound -- ignored for huggingface, which is already I/O-bound "
        "and fast sequential). Each worker loads its own copy of the layout/OCR/embedding models, so pick this against free RAM, "
        "not just core count.",
    ),
):
    """Discover + ingest a small batch of documents -- meant for local dry runs
    before pointing DATABASE_URL/STORAGE_BACKEND at AWS.
    """
    from_date = datetime.strptime(since, "%Y-%m-%d")
    existing = existing_doc_ids()  # already-ingested docs are skipped, not re-ingested

    if source == "arxiv":
        known_arxiv = {d.removeprefix("arxiv:") for d in existing if d.startswith("arxiv:")}
        try:
            papers = arxiv.discover_papers(from_date=from_date, limit=limit, skip_ids=known_arxiv, is_relevant=is_about_llms)
        except arxiv.ArxivError as e:
            typer.echo(f"{e}. Nothing was ingested.", err=True)
            raise typer.Exit(code=1)
        if not papers:
            typer.echo("No new matching arXiv papers found.")

        def _replace_superseded(paper: ArxivPaper) -> None:
            # a known paper with the same base id but older version (v1 when
            # this is v2) is superseded -- delete it only after the new
            # version ingests successfully, so a failure can't lose both
            superseded = [f"arxiv:{a}" for a in known_arxiv if _base_arxiv_id(a) == _base_arxiv_id(paper.arxiv_id)]
            if superseded:
                typer.echo(f"    replacing superseded version(s): {', '.join(superseded)}")
                delete_documents(superseded)

        if workers <= 1:
            for i, paper in enumerate(papers, start=1):
                typer.echo(f"[{i}/{len(papers)}] ingesting arxiv:{paper.arxiv_id} - {paper.title[:60]}")
                arxiv_id, err = _ingest_one_arxiv(paper)
                if err is not None:
                    log.error("Failed to ingest arxiv:%s: %s", arxiv_id, err)
                else:
                    _replace_superseded(paper)
        else:
            # Discovery already produced the full, fixed paper list above, so
            # there's no cross-worker race on `existing`/`known_arxiv` -- each
            # worker only ever touches its own paper's rows.
            with ProcessPoolExecutor(
                max_workers=workers,
                # one arXiv rate limit across all workers, not one each
                initializer=arxiv.share_rate_limit,
                initargs=(arxiv.rate_limit_state(),),
            ) as pool:
                futures = {pool.submit(_ingest_one_arxiv, paper): paper for paper in papers}
                for i, future in enumerate(as_completed(futures), start=1):
                    paper = futures[future]
                    arxiv_id, err = future.result()
                    if err is not None:
                        typer.echo(f"[{i}/{len(papers)}] FAILED arxiv:{arxiv_id}: {err}")
                        log.error("Failed to ingest arxiv:%s: %s", arxiv_id, err)
                    else:
                        typer.echo(f"[{i}/{len(papers)}] ingested arxiv:{arxiv_id} - {paper.title[:60]}")
                        _replace_superseded(paper)
    elif source == "huggingface":
        known_hf = {d.removeprefix("hf:") for d in existing if d.startswith("hf:")}
        models = huggingface.discover_models(cutoff_date=from_date, limit=limit, skip_ids=known_hf)
        for i, model in enumerate(models, start=1):
            typer.echo(f"[{i}/{len(models)}] ingesting hf:{model.hf_id} ({model.model_type})")
            try:
                ingest_hf_model(model)
            except Exception as e:
                log.exception("Failed to ingest hf:%s: %s", model.hf_id, e)
    else:
        raise typer.BadParameter("source must be 'arxiv' or 'huggingface'")


@app.command()
def reingest(
    doc_id: list[str] = typer.Option(None, "--doc-id", help="Only these papers, e.g. arxiv:2612.17333v1 (repeatable)"),
):
    """Parse, embed and store the stored arXiv papers again from their saved PDFs,
    after a change to parsing or chunking. Model cards are not re-fetched."""
    from sqlalchemy import select

    from rag.storage.db import get_session
    from rag.storage.models import Document
    from rag.storage.object_store import get_object_store

    with get_session() as session:
        query_ = select(Document).where(Document.source == "arxiv")
        if doc_id:
            query_ = query_.where(Document.doc_id.in_(doc_id))
        docs = [(d.doc_id, d.title, d.raw_object_uri, dict(d.doc_metadata or {})) for d in session.scalars(query_)]
    if not docs:
        typer.echo("No stored arXiv papers matched.")
        return

    store = get_object_store()
    failed = 0
    for i, (stored_id, title, raw_uri, meta) in enumerate(docs, start=1):
        arxiv_id = stored_id.removeprefix("arxiv:")
        paper = ArxivPaper(
            arxiv_id=arxiv_id,
            title=title,
            abstract=meta.get("abstract", ""),
            categories=meta.get("categories", []),
            published=meta.get("published", ""),
            updated=meta.get("published", ""),
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
            authors=meta.get("authors", []),
        )
        typer.echo(f"[{i}/{len(docs)}] re-ingesting {stored_id} - {title[:60]}")
        try:
            pdf_bytes = store.get(raw_uri) if raw_uri else None
        except OSError:
            pdf_bytes = None  # saved PDF missing: download it again
        try:
            ingest_arxiv_paper(paper, pdf_bytes=pdf_bytes)
        except Exception as e:
            failed += 1
            log.exception("Failed to re-ingest %s: %s", stored_id, e)
    if failed:
        typer.echo(f"{failed} of {len(docs)} papers failed; their earlier chunks are unchanged.", err=True)
        raise typer.Exit(code=1)


@app.command()
def query(
    text: str,
    k: int = typer.Option(10, help="Number of results"),
    modality: str = typer.Option(None, help="Restrict to text | table | figure"),
):
    """Run a hybrid (vector + full-text) query against the chunk store."""
    from rag.retrieval.context import build_context

    results = retrieve(text, k=k, modality=modality)
    # skip image fetch: the CLI prints text, so the URI is enough
    blocks = build_context(results, include_images=False)
    for i, (r, block) in enumerate(zip(results, blocks), start=1):
        score = f"rerank={r.rerank_score:.4f}" if r.rerank_score is not None else f"rrf={r.combined_score:.4f}"
        typer.echo(f"\n[{i}] {r.modality} | doc={r.doc_id} | page={r.page_number} | {score}")
        typer.echo(f"    {_credit(r)}")
        if block.modality == "table":
            for line in block.text.splitlines():
                typer.echo(f"    {line}")
        elif block.modality == "figure":
            typer.echo(f"    {block.text[:200]}")
            typer.echo(f"    image: {block.image_uri}")
        else:
            typer.echo(f"    {block.text[:200]}")


@app.command()
def ask(
    question: str,
    k: int = typer.Option(6, help="Context chunks to retrieve"),
    modality: str = typer.Option(None, help="Restrict context to text | table | figure"),
    agentic: bool = typer.Option(False, "--agentic", help="Let the LLM search again for missing information (slower)"),
):
    """Full RAG turn: retrieve -> multimodal context -> LLM answer (rag.generation)."""
    if agentic:
        from rag.agent import agentic_answer as generate_answer
    else:
        from rag.generation import answer as generate_answer

    result = generate_answer(question, k=k, modality=modality)
    typer.echo(result.answer)
    if result.searches:
        typer.echo("\nExtra searches:")
        for search in result.searches:
            typer.echo(f"  - {search}")
    if result.chunks:
        typer.echo("\nSources:")
        for i, c in enumerate(result.chunks, start=1):
            score = f"rerank={c.rerank_score:.4f}" if c.rerank_score is not None else f"rrf={c.combined_score:.4f}"
            typer.echo(f"  [{i}] {c.modality} | doc={c.doc_id} | page={c.page_number} | {score}")
            typer.echo(f"      {_credit(c)}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind address (0.0.0.0 for containers)"),
    port: int = typer.Option(8000),
):
    """Run the FastAPI query service (rag.api) -- the container entrypoint on AWS."""
    import uvicorn

    uvicorn.run("rag.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
