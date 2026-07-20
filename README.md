# Multimodal RAG

Ingests arXiv papers and Hugging Face model cards, extracting text, tables,
and figures as separate but jointly-searchable chunks. Text chunks, table
markdown, and figure captions are all embedded into one vector space so a
single hybrid query retrieves across all three modalities.

Retrieval is two-stage: pgvector cosine similarity and Postgres full-text
search are fused with weighted Reciprocal Rank Fusion (`rag/retrieval/retriever.py`),
then the fused candidates are reranked by a cross-encoder
(`rag/retrieval/reranker.py`) before the top k are returned. On top of that,
`rag/generation.py` assembles the retrieved chunks (text, table markdown,
figure images) into a multimodal prompt and calls an LLM (Qwen2.5-VL) for a
full question -> answer turn. Both stages are exposed over HTTP by
`rag/api.py` (`/query` for retrieval only, `/ask` for retrieval + generation).

## Layout

- `rag/sources/` -- discover candidate documents (arXiv API, HF Hub API)
- `rag/parsing/` -- layout-aware PDF parsing (text/table/figure + page/bbox)
- `rag/captioning/` -- VLM captioning for figures
- `rag/embeddings/` -- swappable embedder: local sentence-transformers (e5-base-v2) or Bedrock Titan Multimodal
- `rag/storage/` -- object store (PDFs/images) + Postgres/pgvector chunk store
- `rag/pipeline/` -- ingestion orchestration (fetch -> parse -> caption -> embed -> upsert)
- `rag/retrieval/` -- hybrid RRF query + cross-encoder reranking
- `rag/generation.py` -- final RAG stage: retrieved context + question -> LLM answer
- `rag/api.py` -- FastAPI service (`/query`, `/ask`, `/figures/{chunk_id}`, `/health`)
- `notebooks/` -- original exploratory notebooks; not used by the pipeline

## Local dev

```bash
cp .env.example .env          # local defaults work as-is; add HF_TOKEN for
                               # figure captioning and/or LLM_PROVIDER=hf
docker compose up -d postgres
pip install -e ".[dev]"
alembic upgrade head           # creates documents/chunks tables + indexes

# small local test run
rag ingest --source arxiv --limit 10
rag query "how do models handle long context windows?"   # retrieval only
rag ask "how do models handle long context windows?"      # retrieval + LLM answer
rag serve                                                  # FastAPI at :8000

pytest
```

## Path to AWS

See [aws_deployment_plan.md](aws_deployment_plan.md) for the full walkthrough
(RDS, S3, ECR, App Runner). Summary of what changes per environment -- same
code, only `Settings`/env vars differ:

1. Point `DATABASE_URL` at an RDS/Aurora PostgreSQL (pgvector) endpoint --
   same schema, same Alembic migrations, no code change.
2. Set `STORAGE_BACKEND=s3` + `S3_BUCKET` -- swaps `LocalObjectStore` for
   `S3ObjectStore` via `rag/storage/object_store.py`, no code change.
3. Set `EMBEDDING_PROVIDER=bedrock` to switch to Titan Multimodal Embeddings
   (requires a new Alembic migration to resize the `embedding` column to
   match `EMBEDDING_DIM`).
4. Set `LLM_PROVIDER=bedrock` + `BEDROCK_LLM_MODEL_ID` to switch answer
   generation to the Bedrock converse API (IAM role auth instead of `HF_TOKEN`).
5. Containerize with the existing `Dockerfile` and run on ECS Fargate / App Runner.
