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

    # --- pdf parsing ---
    parsing_strategy: str = "hi_res"  # unstructured strategy: hi_res needed for table/figure bbox

    # --- retrieval ---
    hybrid_alpha: float = 0.7  # weight on vector similarity vs. full-text rank


@lru_cache
def get_settings() -> Settings:
    return Settings()
