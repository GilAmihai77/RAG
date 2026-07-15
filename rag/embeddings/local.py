import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag.embeddings.base import Embedder


class LocalEmbedder(Embedder):
    """sentence-transformers E5, matching what notebooks/retrieve_and_rank.ipynb used."""

    def __init__(self, model_name: str = "intfloat/e5-base-v2"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_name, device=device)

    @property
    def dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed_text(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = "query: " if is_query else "passage: "
        prefixed = [prefix + t for t in texts]
        embeddings = self._model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
        return embeddings.astype(np.float32)
