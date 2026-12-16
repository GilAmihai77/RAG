# Multimodal RAG

New LLMs and research papers are released constantly, but even frontier models
such as ChatGPT and Claude only know what was published before their training
cutoff. This project closes that gap: it maintains a routinely updated
knowledge base of arXiv papers and Hugging Face model cards, retrieves the
passages, tables, and figures relevant to a question, and supplies them to an
LLM as context. Answers can therefore draw on recent models and research that
the LLM never saw in training.

Ingests arXiv papers and Hugging Face model cards, extracting text, tables,
and figures as separate but jointly-searchable chunks. All three are embedded
into one vector space, so a single hybrid query retrieves across them. What is
embedded is the text that describes each chunk:

- **Text**: the passage itself.
- **Tables**: caption, column headers, and row labels, but not the numeric
  cells. A vision model summarizes tables that have no caption.
- **Figures**: the authors' caption.

The layout model (`unstructured` hi_res) finds where the text blocks, tables
and figures are. The words themselves come from the PDF's own text layer
whenever it agrees with what the layout model read. The text layer keeps the
spaces and exact numbers that OCR loses, and the parser joins words split
across lines by a hyphen. Table grids are read from the text layer too, falling
back to OCR when the grid can't be recovered. Captions are matched to tables
and figures by position on the page, so a chart the layout model took for a
table is stored as a figure. If the parsed text misses most of the abstract,
the abstract from arXiv is added as its own chunk.

Two things are not indexed: figures with no detected caption, and everything
from a paper's acknowledgements or references onward, including any appendices
that follow them.

Retrieval is two-stage: pgvector cosine similarity and BM25 keyword ranking
(`rag/retrieval/bm25.py`, an in-memory index over Postgres's English word
stems) are fused with weighted Reciprocal Rank Fusion (`rag/retrieval/retriever.py`),
then the fused candidates are reranked by a cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2`
(`rag/retrieval/reranker.py`), before the top k are returned. BM25 replaced
Postgres's `ts_rank_cd`, which weighs every word the same: on a 106-paper store
common words such as "model" pushed answer passages out of the candidates.
`eval/retrieval_recall.py` reports where each eval question's answer passage
ranks at every stage. On top of that,
`rag/generation.py` assembles the retrieved chunks (text, full tables as
markdown plus their images, figure images) into a multimodal prompt and calls a
vision-capable LLM for a full question -> answer turn. It also adds up
to two more matching tables from the same documents, unless a strongly matching
one is already there. Retrieval and
generation are exposed over HTTP by `rag/api.py` (`/query` for retrieval only,
`/ask` for retrieval + generation).

## Layout

- `rag/sources/` -- discover candidate documents (arXiv API, HF Hub API)
- `rag/parsing/` -- layout-aware PDF parsing (text/table/figure + page/bbox)
- `rag/captioning/` -- VLM summaries of tables that have no caption
- `rag/embeddings/` -- swappable embedder: local sentence-transformers (e5-base-v2) or Bedrock Titan Multimodal
- `rag/storage/` -- object store (PDFs/images) + Postgres/pgvector chunk store
- `rag/pipeline/` -- ingestion orchestration (fetch -> parse -> caption -> embed -> upsert)
- `rag/retrieval/` -- vector + BM25 fused by RRF, then cross-encoder reranking
- `rag/generation.py` -- final RAG stage: retrieved context + question -> LLM answer
- `rag/agent.py` -- optional agentic mode: searches again for missing information before answering
- `rag/api.py` -- FastAPI service (`/query`, `/ask`, `/figures/{chunk_id}`, `/health`)
- `notebooks/` -- original exploratory notebooks; not used by the pipeline

## Local dev

Requires Python 3.11+, Docker, and, for PDF parsing, Tesseract and Poppler on
your `PATH` (the `Dockerfile` installs both in the container).

Ingestion and `rag query` work with the defaults in `.env.example`. Three
features need credentials in `.env`:

- **`rag ask`**: either `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, or
  `LLM_PROVIDER=hf` and `HF_TOKEN`.
- **Summaries of uncaptioned tables**: `HF_TOKEN`. Without it, those tables are
  indexed by their headers and row labels only.
- **Checking that a paper is really about LLMs**: `HF_TOKEN`. Without it, any paper
  whose title or abstract mentions LLMs is ingested.

```bash
cp .env.example .env
docker compose up -d postgres
pip install -e ".[dev]"
alembic upgrade head           # creates documents/chunks tables + indexes

# small local test run
rag ingest --source arxiv --limit 10
rag ingest --source huggingface --limit 10
rag query "how do models handle long context windows?"   # retrieval only
rag ask "how do models handle long context windows?"      # retrieval + LLM answer
rag ask --agentic "how do models handle long context windows?"  # can search again
rag serve                                                  # FastAPI at :8000

pytest
```

`rag ingest` skips documents that are already stored. `--since YYYY-MM-DD` sets
the earliest date to include (default `2025-01-01`), and `--workers N` parses
arXiv PDFs in parallel; each worker loads its own copy of the models, so choose
N by available RAM.

`rag reingest` parses, embeds and stores the stored arXiv papers again from
their saved PDFs, for example after a change to parsing or chunking.
`--doc-id arxiv:...` limits it to particular papers. A paper that fails keeps
its earlier chunks. `python eval/ingestion_eval.py` compares the stored chunks
with each PDF's own text and reports what was lost or damaged.

`rag ask --agentic` first asks the LLM whether the retrieved context is enough.
If something is missing, the LLM writes new searches, at most two per round for
two rounds, and then answers. It takes about twice as long as plain `rag ask`.

For Hugging Face, `--limit` is split between LLMs (half), embedding models and
rerankers (a quarter each). Models are taken in order of downloads, with at least
1,000 downloads and at most two of each type per
author, skipping repackaged copies such as GGUF.

## Path to AWS

See [aws_deployment_plan.md](aws_deployment_plan.md) for the full walkthrough
(RDS, S3, ECR, App Runner). Summary of what changes per environment -- same
code, only `Settings`/env vars differ:

1. Point `DATABASE_URL` at an RDS/Aurora PostgreSQL (pgvector) endpoint --
   same schema, same Alembic migrations, no code change.
2. Set `STORAGE_BACKEND=s3` + `S3_BUCKET` -- swaps `LocalObjectStore` for
   `S3ObjectStore` via `rag/storage/object_store.py`, no code change.
3. Set `EMBEDDING_PROVIDER=bedrock` and `EMBEDDING_DIM=1024` to switch to Titan
   Multimodal Embeddings. On a new database, set both before running
   `alembic upgrade head`. An existing one needs a new migration to resize the
   `embedding` column, and every document must be re-ingested.
4. Set `LLM_PROVIDER=bedrock` + `BEDROCK_LLM_MODEL_ID` to switch answer
   generation to the Bedrock converse API (IAM role auth instead of `HF_TOKEN`).
5. Containerize with the existing `Dockerfile` and run on ECS Fargate / App Runner.

Answer generation defaults to Azure (`LLM_PROVIDER=azure`), which routes the
final LLM call at a GPT-5.x deployment via `AZURE_OPENAI_ENDPOINT` /
`AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_DEPLOYMENT` (default deployment
`gpt-5.6-luna` -- takes image input, so retrieved figures still go into the
prompt). It is independent of the rest of the stack, so it works against a
local database; `tests/test_azure_openai.py` checks a live deployment both
answers and actually reads the attached figures, and skips when the endpoint
and key are unset.

## Data sources and credits

Thank you to arXiv for use of its open access interoperability. This project is
not affiliated with or endorsed by arXiv or Hugging Face.

Papers and model cards remain the property of their respective authors and are
subject to their individual licences. The corpus is not distributed with this
repository; it is downloaded from the original sources when you run ingestion.
Saved outputs in `notebooks/` contain some excerpts. Query results link back to
the original paper or model page. Anyone deploying this project publicly is
responsible for complying with the licences of the content they serve.
