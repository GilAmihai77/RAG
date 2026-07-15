from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Common interface so pipeline/ingest.py and retrieval/retriever.py don't
    care whether embeddings come from a local sentence-transformers model or
    a Bedrock-hosted one.
    """

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed_text(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Embed a batch of text strings (chunks, table markdown, figure captions).

        `is_query` matters for models like E5 that need a "query: "/"passage: "
        prefix to use the asymmetric encoder correctly.

        Returns an (N, dim) float32 array.
        """
        ...
