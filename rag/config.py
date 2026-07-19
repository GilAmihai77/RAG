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

    # --- figure captioning (VLM, via HF Inference API -- no local download) ---
    # Qwen2.5-VL's only live provider (featherless-ai) silently drops image
    # input and answers text-only; gemma-3-27b-it via scaleway actually
    # processes the image (verified via prompt_tokens scaling with image size).
    hf_token: str | None = None
    caption_model: str = "google/gemma-3-27b-it"
    caption_provider: str = "scaleway"

    # --- answer generation (final RAG stage: question + context -> LLM) ---
    # Qwen2.5-VL is multimodal, so retrieved figure images go into the prompt
    # alongside text chunks and markdown tables. "hf" (local dev): HF
    # Inference API with HF_TOKEN -- the model is far too big to run locally.
    # "bedrock" (AWS option): same model, authenticated via the service's IAM
    # role instead of a token.
    # NOTE (hf): verify any model/provider combo actually processes images
    # (probe: prompt_tokens must jump when an image is attached, and a
    # solid-color image must be named correctly). Verified 2026-07:
    # featherless-ai silently DROPS images for Qwen2.5-VL-32B-Instruct (its
    # only provider) but processes them for the 72B -- hence 72B here; the
    # 32B is left as the Bedrock default, where AWS runs the model itself.
    llm_provider: Literal["hf", "bedrock"] = "hf"
    llm_model: str = "Qwen/Qwen2.5-VL-72B-Instruct"
    llm_hf_provider: str = "featherless-ai"
    # Verify the id/availability in your region; if Qwen2.5-VL is only offered
    # through Bedrock Marketplace there, set this to the endpoint ARN instead
    # (converse() accepts either).
    bedrock_llm_model_id: str = "qwen.qwen2-5-vl-32b-instruct-v1:0"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.2

    # --- pdf parsing ---
    parsing_strategy: str = "hi_res"  # unstructured strategy: hi_res needed for table/figure bbox

    # --- retrieval ---
    # Stage 1 fusion: weighted Reciprocal Rank Fusion of the vector and
    # full-text rankings. Rank-based, so the unbounded ts_rank_cd scale and
    # the [0,1] cosine scale never mix.
    # 0.5 = canonical unweighted RRF. Fusion only gates which candidates reach
    # the reranker, so this is a recall dial, not a precision one; raise it if
    # the OR-matched text branch lets too much noise into the pool.
    hybrid_alpha: float = 0.5  # weight on the vector RRF term vs. the full-text RRF term
    rrf_k: int = 60  # RRF damping constant: contribution_i = 1 / (rrf_k + rank_i)
    # Stage 2: cross-encoder reranks the fused pool down to the caller's k.
    # Scores (query, text_for_embedding) pairs in one batch; MiniLM-L-6 does
    # 30 pairs in well under a second on CPU (~90 MB weights). Swap for
    # BAAI/bge-reranker-v2-m3 if quality matters more than CPU latency.
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 30  # fused candidates fed to the cross-encoder


@lru_cache
def get_settings() -> Settings:
    return Settings()
