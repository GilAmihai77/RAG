from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- database ---
    # local:  postgresql+psycopg://rag:rag@localhost:5432/rag
    # aurora: postgresql+psycopg://<user>:<pass>@<aurora-endpoint>:5432/rag
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    # --- object storage (raw PDFs, cropped figure images) ---
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_dir: str = "./data/objects"
    s3_bucket: str | None = None
    aws_region: str = "us-east-1"

    # --- embeddings ---
    embedding_provider: Literal["local", "bedrock"] = "local"
    local_embedding_model: str = "intfloat/e5-base-v2"
    embedding_dim: int = 768  # must match the active embedding model/provider
    bedrock_embedding_model_id: str = "amazon.titan-embed-image-v1"

    # --- summaries of uncaptioned tables (VLM, via HF -- no local download) ---
    # Picked over gemma-3-27b-it (2026-12), which misread metrics on the same
    # tables. Verify a new model/provider really reads the image.
    hf_token: str | None = None
    caption_model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"
    caption_provider: str = "deepinfra"

    # --- answer generation (final RAG stage: question + context -> LLM) ---
    # Every backend is multimodal, so retrieved figure images go into the
    # prompt alongside text chunks and markdown tables.
    # "azure" (default): GPT-5.x on Azure OpenAI (see the azure_* block below).
    # "hf": Qwen3-VL on the HF Inference API with HF_TOKEN -- the model is
    # far too big to run locally.
    # "bedrock" (AWS option): Qwen2.5-VL, authenticated via the service's
    # IAM role instead of a token.
    # NOTE (hf): verify any model/provider combo actually processes images
    # (probe: prompt_tokens must jump when an image is attached, and a
    # solid-color image must be named correctly). Verified 2026-07:
    # featherless-ai silently DROPS images for Qwen2.5-VL-32B-Instruct (its
    # only provider) but processed them for the 72B; the
    # 32B is left as the Bedrock default, where AWS runs the model itself.
    llm_provider: Literal["hf", "bedrock", "azure"] = "azure"
    # 2026-12: moved from the 72B to Qwen3-VL-235B. On figure questions the 72B
    # replied with a bare citation ("[1]") every time; it was also rate-limited.
    llm_model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct"
    llm_hf_provider: str = "deepinfra"
    # Verify the id/availability in your region; if Qwen2.5-VL is only offered
    # through Bedrock Marketplace there, set this to the endpoint ARN instead
    # (converse() accepts either).
    bedrock_llm_model_id: str = "qwen.qwen2-5-vl-32b-instruct-v1:0"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.2

    # --- answer generation via Azure OpenAI (llm_provider="azure") ---
    # Talks to Azure's "v1" API surface with the stock `openai` client, so
    # there's no api-version to pin -- just the resource endpoint plus the
    # deployment name you gave the model in the Foundry portal.
    # Endpoint is the resource root -- the client appends /openai/v1/ itself, so
    # strip any operation path the portal's copy button included.
    azure_openai_endpoint: str | None = None  # https://<resource>.services.ai.azure.com
    azure_openai_api_key: str | None = None
    # Deployment name, which need not match the model name. gpt-5.6-luna is the
    # cheap tier ($0.20/$1.20 per 1M in/out) and takes image input, so figure
    # crops still reach the model.
    azure_openai_deployment: str = "gpt-5.6-luna"
    # GPT-5.x are reasoning models: temperature/top_p/max_tokens are rejected
    # outright, and thinking tokens are billed and counted as output. So the
    # cap is separate from llm_max_tokens and deliberately much higher -- it
    # has to cover reasoning *plus* the visible answer, and a prompt that runs
    # out mid-thought returns an empty message.
    azure_max_completion_tokens: int = 4096
    azure_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "low"

    # --- pdf parsing ---
    parsing_strategy: str = "hi_res"  # unstructured strategy: hi_res needed for table/figure bbox

    # --- retrieval ---
    # Stage 1 fusion: weighted Reciprocal Rank Fusion of the vector and
    # BM25 rankings. Rank-based, so the unbounded BM25 scale and the [0,1]
    # cosine scale never mix.
    # 0.5 = canonical unweighted RRF. Fusion only gates which candidates reach
    # the reranker, so this is a recall dial, not a precision one.
    hybrid_alpha: float = 0.5  # weight on the vector RRF term vs. the BM25 RRF term
    rrf_k: int = 60  # RRF damping constant: contribution_i = 1 / (rrf_k + rank_i)
    # Stage 2: cross-encoder reranks the fused pool down to the caller's k.
    # Scores (query, text_for_embedding) pairs in one batch; MiniLM-L-6 does
    # 30 pairs in ~3 s on a laptop CPU (~90 MB weights). BAAI/bge-reranker-base
    # ranked answer passages slightly higher in eval/retrieval_recall.py but
    # took ~8 s at 256 tokens and did no better on the answer set; switching
    # means resetting the table thresholds in rag.generation.
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # tokens of (query + chunk) the cross-encoder reads; cost grows faster than
    # linearly with it. Text chunks are ~310 tokens (median), so 512 reads
    # every chunk whole.
    reranker_max_length: int = 512
    rerank_candidates: int = 30  # fused candidates fed to the cross-encoder
    # CPU threads for torch (reranker and query embedding), set when the
    # reranker loads. None = every logical core: on the 8-core dev laptop 30
    # pairs take 2.7 s against 3.5 s with torch's default of 4, but other
    # programs slow down while it runs. Lower it to leave cores free.
    torch_threads: int | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
