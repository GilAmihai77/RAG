"""Compare unstructured's hi_res layout+caption pipeline against a single
Qwen2.5-VL-3B-Instruct pass that detects bboxes AND writes captions in one shot.

Renders the same 5-page sample PDF used for the hi_res timing benchmark to
page images, runs both pipelines over it, and prints a side-by-side report.

unstructured side: parse_pdf() (hi_res/detectron2) for bboxes, then the
existing remote caption_figure() (Qwen2.5-VL-7B via HF Inference API) for
figure captions -- i.e. what the real ingest pipeline does today.

Qwen-3B side: one Qwen2.5-VL-3B-Instruct call per page image via the HF
Inference API, prompted to return JSON bboxes + labels + captions for every
figure/table on the page -- no local model download, no GPU required.
"""
import base64
import io
import json
import re
import time
from pathlib import Path

import fitz  # pymupdf
from huggingface_hub import InferenceClient

from rag.captioning.vlm_caption import caption_figure
from rag.config import get_settings
from rag.parsing.figures import load_figure_image
from rag.parsing.pdf_parser import parse_pdf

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


def render_pages(pdf_path: Path, dpi: int) -> dict[int, "Image"]:
    import PIL.Image as PILImage

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pages = {}
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=matrix)
        pages[i] = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pages


def pdf_bbox_to_pixels(bbox, dpi: int):
    scale = dpi / 72.0
    return (
        round(bbox.x1 * scale, 1),
        round(bbox.y1 * scale, 1),
        round(bbox.x2 * scale, 1),
        round(bbox.y2 * scale, 1),
    )


def run_unstructured(pdf_path: Path):
    print("=== Running unstructured hi_res parse ===", flush=True)
    start = time.perf_counter()
    elements = parse_pdf(pdf_path, strategy="hi_res")
    elapsed = time.perf_counter() - start
    print(f"unstructured parse_pdf: {elapsed:.2f}s for {len(elements)} elements", flush=True)

    by_page: dict[int, list[dict]] = {}
    for el in elements:
        if el.modality not in ("figure", "table"):
            continue
        entry = {
            "modality": el.modality,
            "bbox_px": pdf_bbox_to_pixels(el.bbox, RENDER_DPI) if el.bbox else None,
            "caption": None,
        }
        if el.modality == "figure" and el.image_path:
            try:
                fig = load_figure_image(el.image_path)
                entry["caption"] = caption_figure(fig)
            except Exception as exc:  # noqa: BLE001 -- best-effort caption for a comparison script
                entry["caption"] = f"<caption failed: {exc}>"
        elif el.modality == "table":
            entry["caption"] = (el.text or "")[:200]
        by_page.setdefault(el.page_number, []).append(entry)
    return by_page


def get_qwen_client() -> InferenceClient:
    print(f"=== Using {MODEL_ID} via HF Inference API ===", flush=True)
    settings = get_settings()
    return InferenceClient(model=MODEL_ID, token=settings.hf_token)


def image_to_data_uri(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.standard_b64encode(buf.getvalue()).decode('utf-8')}"


def parse_json_array(text: str):
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    else:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_raw": text}


def run_qwen(client: InferenceClient, page_images: dict):
    results = {}
    for page_num, image in page_images.items():
        data_uri = image_to_data_uri(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ]
        start = time.perf_counter()
        response = client.chat_completion(messages=messages, max_tokens=512)
        elapsed = time.perf_counter() - start

        text = response.choices[0].message.content
        parsed = parse_json_array(text)
        results[page_num] = {"elapsed_s": elapsed, "detections": parsed}
        print(f"page {page_num}: qwen-3b generate took {elapsed:.2f}s", flush=True)
    return results


def main():
    page_images = render_pages(PDF_PATH, RENDER_DPI)
    print(f"rendered {len(page_images)} pages at {RENDER_DPI} DPI", flush=True)

    unstructured_by_page = run_unstructured(PDF_PATH)
    client = get_qwen_client()
    qwen_by_page = run_qwen(client, page_images)

    print("\n" + "=" * 80)
    print("SIDE-BY-SIDE COMPARISON")
    print("=" * 80)
    for page_num in sorted(page_images.keys()):
        print(f"\n--- Page {page_num} ---")

        print("[unstructured hi_res + remote 7B caption]")
        for entry in unstructured_by_page.get(page_num, []):
            print(f"  {entry['modality']:7s} bbox_px={entry['bbox_px']}")
            print(f"          caption: {entry['caption']}")
        if not unstructured_by_page.get(page_num):
            print("  (no figures/tables detected)")

        print("[Qwen2.5-VL-3B via HF Inference API, single pass]")
        qwen_result = qwen_by_page[page_num]
        print(f"  generate time: {qwen_result['elapsed_s']:.2f}s")
        detections = qwen_result["detections"]
        if isinstance(detections, dict) and "_raw" in detections:
            print(f"  (failed to parse JSON) raw output: {detections['_raw'][:500]}")
        elif not detections:
            print("  (no figures/tables detected)")
        else:
            for det in detections:
                print(f"  {det.get('label', '?'):7s} bbox_2d={det.get('bbox_2d')}")
                print(f"          caption: {det.get('caption')}")


if __name__ == "__main__":
    main()
