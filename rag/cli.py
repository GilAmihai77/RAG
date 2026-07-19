"""Entrypoint: `rag ingest --source arxiv --limit 50`, `rag query "..."`."""
import logging
import re
from datetime import datetime

import typer

from rag.pipeline.ingest import delete_documents, existing_doc_ids, ingest_arxiv_paper, ingest_hf_model
from rag.retrieval.retriever import retrieve
from rag.sources import arxiv, huggingface

app = typer.Typer()
log = logging.getLogger(__name__)

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _base_arxiv_id(arxiv_id: str) -> str:
    return _ARXIV_VERSION_RE.sub("", arxiv_id)


@app.command()
def ingest(
    source: str = typer.Option(..., help="arxiv | huggingface"),
    limit: int = typer.Option(50, help="Documents to actually ingest (discovery keeps scanning until this many pass the filters)"),
    since: str = typer.Option("2025-01-01", help="Only include documents from this date onward (YYYY-MM-DD)"),
):
    """Discover + ingest a small batch of documents -- meant for local dry runs
    before pointing DATABASE_URL/STORAGE_BACKEND at AWS.
    """
    from_date = datetime.strptime(since, "%Y-%m-%d")
    existing = existing_doc_ids()  # already-ingested docs are skipped, not re-ingested

    if source == "arxiv":
        known_arxiv = {d.removeprefix("arxiv:") for d in existing if d.startswith("arxiv:")}
        papers = arxiv.discover_papers(from_date=from_date, limit=limit, skip_ids=known_arxiv)
        for i, paper in enumerate(papers, start=1):
            typer.echo(f"[{i}/{len(papers)}] ingesting arxiv:{paper.arxiv_id} - {paper.title[:60]}")
            # a known paper with the same base id but older version (v1 when
            # this is v2) is superseded -- delete it only after the new
            # version ingests successfully, so a failure can't lose both
            superseded = [f"arxiv:{a}" for a in known_arxiv if _base_arxiv_id(a) == _base_arxiv_id(paper.arxiv_id)]
            try:
                ingest_arxiv_paper(paper)
            except Exception as e:
                log.exception("Failed to ingest arxiv:%s: %s", paper.arxiv_id, e)
            else:
                if superseded:
                    typer.echo(f"    replacing superseded version(s): {', '.join(superseded)}")
                    delete_documents(superseded)
    elif source == "huggingface":
        known_hf = {d.removeprefix("hf:") for d in existing if d.startswith("hf:")}
        models = huggingface.discover_models(cutoff_date=from_date, limit=limit, skip_ids=known_hf)
        for i, model in enumerate(models, start=1):
            typer.echo(f"[{i}/{len(models)}] ingesting hf:{model.hf_id}")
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
        score = f"rerank={r.rerank_score:.4f}" if r.rerank_score is not None else f"rrf={r.combined_score:.4f}"
        typer.echo(f"\n[{i}] {r.modality} | doc={r.doc_id} | page={r.page_number} | {score}")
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
):
    """Full RAG turn: retrieve -> multimodal context -> LLM answer (rag.generation)."""
    from rag.generation import answer as generate_answer

    result = generate_answer(question, k=k, modality=modality)
    typer.echo(result.answer)
    if result.chunks:
        typer.echo("\nSources:")
        for i, c in enumerate(result.chunks, start=1):
            score = f"rerank={c.rerank_score:.4f}" if c.rerank_score is not None else f"rrf={c.combined_score:.4f}"
            typer.echo(f"  [{i}] {c.modality} | doc={c.doc_id} | page={c.page_number} | {score}")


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
