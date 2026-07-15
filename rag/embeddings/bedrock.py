import json

import boto3
import numpy as np

from rag.embeddings.base import Embedder


class BedrockTitanEmbedder(Embedder):
    """Amazon Titan Multimodal Embeddings (amazon.titan-embed-image-v1).

    Titan Multimodal embeds text and images into the *same* vector space, so
    once this is the active provider, figures can be embedded directly from
    their pixels (see embed_image) instead of going through VLM captioning --
    captions remain useful for display/debugging but stop being required for
    retrieval. Text and image embeddings stay comparable via cosine similarity.

    The API takes one input per invoke_model call (no batching), so embed_text
    loops -- fine at ingestion-pipeline volumes, not meant for hot-path bulk use.
    """

    def __init__(self, model_id: str = "amazon.titan-embed-image-v1", region: str = "us-east-1", output_dim: int = 1024):
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id
        self._output_dim = output_dim

    @property
    def dim(self) -> int:
        return self._output_dim

    def _invoke(self, body: dict) -> np.ndarray:
        response = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(body),
            accept="application/json",
            contentType="application/json",
        )
        payload = json.loads(response["body"].read())
        return np.array(payload["embedding"], dtype=np.float32)

    def embed_text(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        vectors = [
            self._invoke({"inputText": text, "embeddingConfig": {"outputEmbeddingLength": self._output_dim}})
            for text in texts
        ]
        return np.stack(vectors)

    def embed_image(self, image_base64: str) -> np.ndarray:
        """Embed raw image bytes (base64-encoded) directly -- no captioning needed."""
        return self._invoke(
            {"inputImage": image_base64, "embeddingConfig": {"outputEmbeddingLength": self._output_dim}}
        )
