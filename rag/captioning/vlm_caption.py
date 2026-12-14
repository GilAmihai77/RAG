"""Caption a figure/illustration with a vision-language model so it can be
embedded and retrieved through the same text embedding space as everything else.

Uses a VLM via the Hugging Face Inference API (see Settings.caption_model /
caption_provider) -- no local model download, no GPU required.
"""
import base64

from rag.config import get_settings
from rag.hf_router import hf_chat
from rag.parsing.figures import FigureImage

# Direct instructions only -- no "You are indexing..." role framing, which
# small caption VLMs tend to echo back into the caption itself, polluting the
# embedded text with boilerplate. "From a scientific paper" stays: it's a fact
# about the input that primes for axes/metrics vocabulary, not a persona.
_PROMPT = (
    "Describe in 2-4 sentences what this figure from a scientific paper shows: "
    "chart type, axes/variables if visible, key trend or comparison, and any "
    "caption-like text baked into the image. Do not speculate beyond what is visible."
)

_TABLE_PROMPT = (
    "Summarize in 1-2 sentences what this table from a scientific paper reports: "
    "what is being compared or measured, and along which dimensions (column/row "
    "headings). Use the headings' own wording. If it is actually a chart, say so. "
    "Do not list the numeric values. Do not speculate beyond what is visible. "
    "Reply with the summary only."
)


def caption_figure(figure: FigureImage, prompt: str = _PROMPT) -> str:
    settings = get_settings()
    data_uri = f"data:{figure.content_type};base64,{base64.standard_b64encode(figure.image_bytes).decode('utf-8')}"

    return hf_chat(
        settings.caption_model,
        settings.caption_provider,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        max_tokens=300,
    ).strip()


def caption_table(table_image: FigureImage) -> str:
    """VLM summary of a table's cropped image, for tables with no PDF-native
    caption: their OCR'd headers and labels alone are too thin to search on."""
    return caption_figure(table_image, prompt=_TABLE_PROMPT)
