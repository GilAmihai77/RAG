from functools import lru_cache

from rag.config import get_settings
from rag.embeddings.base import Embedder


@lru_cache
def get_embedder() -> Embedder:
    """Factory that returns the configured Embedder implementation.

    Swap EMBEDDING_PROVIDER in .env (local -> bedrock) to change backend
    without touching any calling code -- both implement the same interface.

    Cached: constructing LocalEmbedder loads the SentenceTransformer and
    re-checks model files against the HF Hub (~3.7s) -- without the cache
    every retrieve()/ingest call paid that, not just the first.
    """
    settings = get_settings()
    if settings.embedding_provider == "local":
        from rag.embeddings.local import LocalEmbedder

        return LocalEmbedder(model_name=settings.local_embedding_model)
    elif settings.embedding_provider == "bedrock":
        from rag.embeddings.bedrock import BedrockTitanEmbedder

        return BedrockTitanEmbedder(model_id=settings.bedrock_embedding_model_id, region=settings.aws_region)
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
