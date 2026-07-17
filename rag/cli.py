"""Entrypoint: `rag ingest --source arxiv --limit 50`, `rag query "..."`."""
import logging
from datetime import datetime

import typer

from rag.pipeline.ingest import ingest_arxiv_paper, ingest_hf_model
from rag.retrieval.retriever import retrieve
from rag.sources import arxiv, huggingface

app = typer.Typer()
log = logging.getLogger(__name__)


@app.command()
def ingest(
    source: str = typer.Option(..., help="arxiv | huggingface"),
    limit: int = typer.Option(50, help="Max documents to ingest, for a quick local test run"),
    since: str = typer.Option("2025-01-01", help="Only include documents from this date onward (YYYY-MM-DD)"),
):
    """Discover + ingest a small batch of documents -- meant for local dry runs
    before pointing DATABASE_URL/STORAGE_BACKEND at AWS.
    """
    from_date = datetime.strptime(since, "%Y-%m-%d")

    if source == "arxiv":
        papers = arxiv.discover_papers(from_date=from_date, max_results=limit, batch_size=min(limit, 100))
        for i, paper in enumerate(papers[:limit], start=1):
            typer.echo(f"[{i}/{min(limit, len(papers))}] ingesting arxiv:{paper.arxiv_id} - {paper.title[:60]}")
            try:
                ingest_arxiv_paper(paper)
            except Exception as e:
                log.exception("Failed to ingest arxiv:%s: %s", paper.arxiv_id, e)
    elif source == "huggingface":
        models = huggingface.discover_models(cutoff_date=from_date, limit=limit)
        for i, model in enumerate(models[:limit], start=1):
            typer.echo(f"[{i}/{min(limit, len(models))}] ingesting hf:{model.hf_id}")
            try:
                ingest_hf_model(model)
            except Exception as e:
                log.exception("Failed to ingest hf:%s: %s", model.hf_id, e)
    else:
        raise typer.BadParameter("source must be 'arxiv' or 'huggingface'")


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
        typer.echo(f"\n[{i}] {r.modality} | doc={r.doc_id} | page={r.page_number} | score={r.combined_score:.4f}")
        if block.modality == "table":
            for line in block.text.splitlines():
                typer.echo(f"    {line}")
        elif block.modality == "figure":
            typer.echo(f"    {block.text[:200]}")
            typer.echo(f"    image: {block.image_uri}")
        else:
            typer.echo(f"    {block.text[:200]}")


if __name__ == "__main__":
    app()
