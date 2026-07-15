"""Caption a figure/illustration with a vision-language model so it can be
embedded and retrieved through the same text embedding space as everything else.

Uses Qwen2.5-VL via the Hugging Face Inference API -- no local model download,
no GPU required.
"""
import base64

from huggingface_hub import InferenceClient

from rag.config import get_settings
from rag.parsing.figures import FigureImage

_PROMPT = (
    "You are indexing a figure extracted from a scientific paper for retrieval. "
    "Write a concise (2-4 sentence) description of what this figure shows: "
    "chart type, axes/variables if visible, key trend or comparison, and any "
    "caption-like text baked into the image. Do not speculate beyond what's visible."
)


def caption_figure(figure: FigureImage) -> str:
    settings = get_settings()
    client = InferenceClient(model=settings.caption_model, token=settings.hf_token)

    data_uri = f"data:{figure.content_type};base64,{base64.standard_b64encode(figure.image_bytes).decode('utf-8')}"

    response = client.chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ],
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()
