"""Isolate the Qwen2.5-VL-3B HF Inference API call and print its raw output.

Renders one page of the sample PDF, sends it to Qwen with the same prompt used
in test_qwen_bbox_and_caption.py, and dumps everything about the response
(finish_reason, raw content string, repr, length) so we can see whether the
model is actually replying "[]" / prose / truncated JSON / something else.
"""
import base64
import io
import sys
from pathlib import Path

import fitz  # pymupdf
from huggingface_hub import InferenceClient

from rag.config import get_settings

PDF_PATH = Path(__file__).parent / "objects" / "sample_5pages.pdf"
RENDER_DPI = 150
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

_PROMPT = (
    "Find every figure, chart, diagram, and table on this page. "
    "Reply with ONLY a JSON array, no prose, no markdown fences. "
    "Each element: {\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"figure\" or \"table\", "
    "\"caption\": \"2-4 sentence description of what it shows\"}. "
    "Coordinates are pixels in this image, origin top-left. "
    "If there are none, reply []."
)


def render_page(pdf_path: Path, page_num: int, dpi: int):
    import PIL.Image as PILImage

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    page = doc[page_num - 1]
    pix = page.get_pixmap(matrix=matrix)
    return PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)


def image_to_data_uri(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.standard_b64encode(buf.getvalue()).decode('utf-8')}"


def main():
    page_num = int(sys.argv[1]) if len(sys.argv) > 1 else 1

    settings = get_settings()
    print(f"caption_model in settings: {settings.caption_model}", flush=True)
    print(f"hf_token set: {bool(settings.hf_token)}", flush=True)

    image = render_page(PDF_PATH, page_num, RENDER_DPI)
    print(f"rendered page {page_num}: {image.size}", flush=True)

    data_uri = image_to_data_uri(image)
    print(f"data_uri length: {len(data_uri)}", flush=True)

    client = InferenceClient(model=MODEL_ID, token=settings.hf_token)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": _PROMPT},
            ],
        }
    ]

    response = client.chat_completion(messages=messages, max_tokens=512)

    print("\n=== FULL RESPONSE OBJECT ===")
    print(response)

    choice = response.choices[0]
    print("\n=== finish_reason ===")
    print(choice.finish_reason)

    content = choice.message.content
    print("\n=== message.content (str) ===")
    print(content)

    print("\n=== message.content repr (to spot hidden whitespace/tokens) ===")
    print(repr(content))

    print(f"\n=== length of content: {len(content) if content else 0} ===")


if __name__ == "__main__":
    main()
