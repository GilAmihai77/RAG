# AWS Deployment Plan

Goal: DB populated **from scratch** in AWS, users query through the FastAPI
service (`rag serve` / `rag/api.py`). Ingestion stays a batch job run from a
dev machine; only the read path (API) runs in AWS.

## Architecture

```
                        ┌─────────────────────────── AWS ───────────────────────────┐
                        │                                                           │
  dev machine           │   App Runner (or ECS Fargate)          RDS PostgreSQL 16  │
  ─────────────         │   ┌──────────────────────┐             ┌───────────────┐  │
  alembic upgrade head ─┼──►│  rag serve (:8000)    │── SQL ────► │  pgvector     │  │
  rag ingest ... ───────┼──►│  /query /ask /figures │             │  documents    │  │
       │                │   │  /health              │             │  chunks+HNSW  │  │
       │                │   └──────────┬───────────┘             └───────────────┘  │
       │                │              │ GetObject                                  │
       └── PDFs/figures ┼──────────────▼───────────────► S3 bucket (private)        │
                        └───────────────────────────────────────────────────────────┘
```

- **Ingest from the dev machine**: hi_res PDF parsing + e5 embedding are the
  heavy part and run fine locally; only the resulting rows/objects land in AWS.
  (Fallback: run the same container as a one-off ECS task — much slower on
  Fargate CPUs.)
- **API in AWS**: the existing Docker image, `serve` command. Figures are
  streamed server-side via `/figures/{chunk_id}`, so the S3 bucket stays
  private — no public bucket, no presigned URLs needed.

## Environment variables (the only per-environment config)

| Variable | Local value | AWS value |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://rag:rag@localhost:5432/rag` | `postgresql+psycopg://rag:<password>@<rds-endpoint>:5432/rag` |
| `STORAGE_BACKEND` | `local` | `s3` |
| `S3_BUCKET` | – | bucket name |
| `AWS_REGION` | – | e.g. `us-east-1` |
| `HF_TOKEN` | set | needed for ingest (VLM table summaries) and for the API **iff** `LLM_PROVIDER=hf` |
| `LLM_PROVIDER` | `hf` | `hf` or `bedrock` |
| `BEDROCK_LLM_MODEL_ID` | – | Qwen2.5-VL model id / Marketplace endpoint ARN (only if `LLM_PROVIDER=bedrock`) |

`EMBEDDING_DIM` stays 768 (e5-base-v2). It is baked into the `vector(768)`
column at migration time — decide the embedding model **before** step 3.

Retrieval tuning (`HYBRID_ALPHA`, `RRF_K`, `RERANKER_ENABLED`,
`RERANKER_MODEL`, `RERANK_CANDIDATES`) isn't in the table above because it's
algorithm config, not per-environment — same values in local and AWS, defaults
live in `rag/config.py`. Only touch these in AWS if `/query` latency or result
quality needs tuning post-deploy.

## Step 1 — S3 bucket

```
aws s3 mb s3://<bucket> --region us-east-1
```

Keep Block Public Access on (default). Nothing else — the code's
`S3ObjectStore` handles keys/URIs.

## Step 2 — RDS PostgreSQL 16

Console or CLI; the choices that matter:

- Engine: **PostgreSQL 16** (pgvector is a supported extension; no Aurora
  needed at this scale)
- Instance: `db.t4g.small` (2 GB RAM) is enough for tens of thousands of
  chunks; `db.t4g.micro` works for a demo
- Storage: 20 GB gp3
- Public access: **yes** temporarily (simplest for running migration + ingest
  from the dev machine); security group inbound rule = your IP only, port 5432
- Create initial database `rag`

```
aws rds create-db-instance \
  --db-instance-identifier rag-db \
  --engine postgres --engine-version 16 \
  --db-instance-class db.t4g.small \
  --allocated-storage 20 --storage-type gp3 \
  --master-username rag --master-user-password <password> \
  --db-name rag \
  --publicly-accessible \
  --vpc-security-group-ids <sg-allowing-your-ip-5432>
```

## Step 3 — Schema init (this is all the "migration code" needed)

From the dev machine, pointed at RDS:

```
set DATABASE_URL=postgresql+psycopg://rag:<password>@<rds-endpoint>:5432/rag
alembic upgrade head
```

The single migration creates the `vector` extension (RDS master user may run
`CREATE EXTENSION vector`), both tables, the **HNSW** ANN index, and the GIN
full-text index. HNSW needs no training data, so creating it on the empty
table *before* the bulk load is correct — **no post-ingest index rebuild**.

## Step 4 — Initial ingest (from the dev machine)

Same env as step 3, plus `STORAGE_BACKEND=s3`, `S3_BUCKET`, `AWS_REGION`,
`HF_TOKEN`, and AWS credentials with `s3:PutObject` on the bucket:

```
python -m rag.cli ingest --source arxiv       --since 2026-02-01 --limit 50
python -m rag.cli ingest --source huggingface --since 2026-02-01 --limit 50
```

Re-runs are incremental: existing doc_ids are skipped (they don't count toward
`--limit`), and a new arXiv version (v2 over an ingested v1) replaces the old
one. Monthly refresh = re-run the same two commands with a recent `--since`.

## Step 5 — Build and push the image

```
aws ecr create-repository --repository-name rag
aws ecr get-login-password | docker login --username AWS --password-stdin <acct>.dkr.ecr.<region>.amazonaws.com
docker build -t <acct>.dkr.ecr.<region>.amazonaws.com/rag:latest .
docker push <acct>.dkr.ecr.<region>.amazonaws.com/rag:latest
```

The Dockerfile already installs CPU-only torch and poppler/tesseract; the
entrypoint is `rag`, so the API is just command `serve`. Build on/for
**linux/amd64**.

## Step 6 — Run the API (App Runner)

App Runner is the least-pieces option: managed HTTPS endpoint, autoscaling,
health checks — no ALB/cluster to assemble. (ECS Fargate + ALB is the
conventional alternative; same image, same env, more setup.)

- Source: the ECR image, port **8000**, start command `serve`
- CPU/memory: **1 vCPU / 3 GB** (the e5 embedder + torch need ~2 GB; the
  MiniLM-L-6 cross-encoder reranker adds only ~90 MB more, so 3 GB still
  holds. OOM shows up as the service dying during warmup)
- Env vars: `DATABASE_URL`, `STORAGE_BACKEND=s3`, `S3_BUCKET`, `AWS_REGION`,
  plus the LLM choice: either `LLM_PROVIDER=hf` + `HF_TOKEN`, or
  `LLM_PROVIDER=bedrock` + `BEDROCK_LLM_MODEL_ID` (put the DB password and
  HF token in Secrets Manager and reference them, rather than plain env
  vars, if this outlives the course)
- Instance role: needs `s3:GetObject` on `arn:aws:s3:::<bucket>/*`
  (for `/figures/{chunk_id}` and for figure images sent to the LLM), and
  `bedrock:InvokeModel` on the Qwen model/endpoint if `LLM_PROVIDER=bedrock`
- Networking: a **VPC connector** into the RDS VPC, and RDS's security group
  must allow 5432 from the connector's security group. Once this works,
  RDS public access from step 2 can be turned off.
- Health check: path `/health`, and be generous — startup loads torch, the
  embedding model, and (if `RERANKER_ENABLED=true`, the default) the
  cross-encoder reranker (1–3 min). Set the health check interval/threshold so
  the service isn't killed mid-warmup. `rag/api.py`'s `_lifespan` warms both
  models before `/health` reports ready, so no request pays a cold-load
  penalty.

## Step 7 — Verify

```
curl https://<service-url>/health
curl "https://<service-url>/query?q=one-shot+imitation+from+human+video&k=3"
curl -o fig.jpg "https://<service-url>/figures/<chunk_id-from-previous-response>"
curl "https://<service-url>/ask?q=how+does+one-shot+imitation+from+human+video+work&k=6"
```

Expect the same results as local: mixed text/table/figure hits, tables as
markdown, figures with an `image_url` that streams the jpeg.

## Known gaps / decisions

- **No auth.** `/query` is open to anyone with the URL. Fine for a demo; if it
  must be limited, the cheap fix is an `X-Api-Key` header check in
  `rag/api.py` (one dependency function), not AWS-side machinery.
- **Read-only API.** Ingestion is deliberately not exposed over HTTP.
- **Orphaned S3 objects.** Superseding an arXiv version deletes DB rows but
  leaves the old PDF/figure objects in S3 (ObjectStore has no delete API).
  Harmless at this scale.
- **Switching embedding models later** (multilingual-e5: drop-in 768; bge-m3:
  1024) requires a full re-embed, and for a dim change, a new migration
  altering `vector(768)` — from-scratch reruns of steps 3–4 also work.
- **`/query` latency**: two-stage retrieval (RRF fusion, then a cross-encoder
  over `RERANK_CANDIDATES` pairs — 30 by default) adds a batched CPU forward
  pass per query on top of the DB round-trip. If that's too slow in practice,
  lower `RERANK_CANDIDATES` (e.g. ~15) before reaching for more CPU.
- **Rough monthly cost** (us-east-1): RDS db.t4g.small ~$25, App Runner
  1 vCPU/3 GB ~$40 always-on (scales to ~$0 compute if configured to pause /
  min instances 0 is not supported — ECS Fargate with the task stopped is the
  cheap-when-idle option), S3/ECR a few dollars. Stop the RDS instance when
  not demoing.
