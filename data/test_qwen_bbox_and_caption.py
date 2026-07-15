"""Compare unstructured's hi_res layout+caption pipeline against a single
VLM pass that detects bboxes AND writes captions in one shot.

Renders the same 5-page sample PDF used for the hi_res timing benchmark to
page images, runs both pipelines over it, prints a side-by-side report, and
saves a PNG per page with both models' bboxes drawn in different colors.

unstructured side: parse_pdf() (hi_res/detectron2) for bboxes, then the
existing remote caption_figure() (Qwen2.5-VL-7B via HF Inference API) for
figure captions -- i.e. what the real ingest pipeline does today.

VLM side: one call per page image via the HF Inference API, prompted to
return JSON bboxes + labels + captions for every figure/table on the page.

NOTE: Qwen2.5-VL-3B/7B-Instruct's only live HF Inference provider
(featherless-ai) silently drops image input and answers text-only -- verified
by prompt_tokens being identical with/without the image. google/gemma-3-27b-it
via the "scaleway" provider does process the image (prompt_tokens scale with
image content, and it correctly reads page text/figures), so that's used here.
"""
import base64
import io
import json
import re
import tempfile
import time
from pathlib import Path

import fitz  # pymupdf
from huggingface_hub import InferenceClient
from unstructured.partition.pdf import partition_pdf

from rag.captioning.vlm_caption import caption_figure
from rag.config import get_settings
from rag.parsing.figures import load_figure_image

PDF_PATH = Path(__file__).parent / "objects" / "sample_5pages.pdf"
COMPARISON_DIR = Path(__file__).parent / "objects" / "bbox_comparisons"
RENDER_DPI = 150
MODEL_ID = "google/gemma-3-27b-it"
MODEL_PROVIDER = "scaleway"

UNSTRUCTURED_COLOR = "red"
VLM_COLOR = "dodgerblue"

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


def coordinates_to_pixels(coordinates, target_size: tuple[int, int]):
    """Scale unstructured's element coordinates into our rendered page's pixel space.

    unstructured's hi_res elements report coordinates in whatever space
    `coordinates.system` declares (PixelSpace at the layout model's internal
    resolution for Table/Image, PointSpace at 72 DPI for text) -- never assume
    it's PDF points. Normalize by the system's own width/height first, then
    scale to the target render's pixel dimensions.
    """
    if coordinates is None:
        return None
    sys_w, sys_h = coordinates.system.width, coordinates.system.height
    target_w, target_h = target_size
    xs = [p[0] / sys_w * target_w for p in coordinates.points]
    ys = [p[1] / sys_h * target_h for p in coordinates.points]
    return (round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1))


def run_unstructured(pdf_path: Path, page_images: dict):
    print("=== Running unstructured hi_res parse ===", flush=True)
    start = time.perf_counter()
    image_output_dir = Path(tempfile.mkdtemp(prefix="rag_pdf_cmp_"))
    raw_elements = partition_pdf(
        filename=str(pdf_path),
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_output_dir=str(image_output_dir),
    )
    elapsed = time.perf_counter() - start
    print(f"unstructured parse_pdf: {elapsed:.2f}s for {len(raw_elements)} elements", flush=True)

    by_page: dict[int, list[dict]] = {}
    for el in raw_elements:
        if el.category not in ("Table", "Image"):
            continue
        modality = "figure" if el.category == "Image" else "table"
        page_number = el.metadata.page_number or 0
        target_size = page_images[page_number].size if page_number in page_images else None
        bbox_px = (
            coordinates_to_pixels(el.metadata.coordinates, target_size)
            if target_size is not None
            else None
        )
        entry = {"modality": modality, "bbox_px": bbox_px, "caption": None}
        if modality == "figure":
            image_path = getattr(el.metadata, "image_path", None)
            if image_path:
                try:
                    fig = load_figure_image(image_path)
                    entry["caption"] = caption_figure(fig)
                except Exception as exc:  # noqa: BLE001 -- best-effort caption for a comparison script
                    entry["caption"] = f"<caption failed: {exc}>"
        else:
            entry["caption"] = (el.text or "")[:200]
        by_page.setdefault(page_number, []).append(entry)
    return by_page


def get_vlm_client() -> InferenceClient:
    print(f"=== Using {MODEL_ID} via HF Inference API (provider={MODEL_PROVIDER}) ===", flush=True)
    settings = get_settings()
    return InferenceClient(model=MODEL_ID, provider=MODEL_PROVIDER, token=settings.hf_token)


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


def run_vlm(client: InferenceClient, page_images: dict):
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
        print(f"page {page_num}: {MODEL_ID} generate took {elapsed:.2f}s", flush=True)
    return results


def _normalized_bbox(bbox):
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def draw_comparison(page_images: dict, unstructured_by_page: dict, vlm_by_page: dict, out_dir: Path):
    import PIL.ImageDraw as ImageDraw
    import PIL.ImageFont as ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    saved_paths = []
    for page_num, image in page_images.items():
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)

        for entry in unstructured_by_page.get(page_num, []):
            bbox = _normalized_bbox(entry.get("bbox_px"))
            if bbox is None:
                continue
            draw.rectangle(bbox, outline=UNSTRUCTURED_COLOR, width=4)
            draw.text((bbox[0], max(bbox[1] - 20, 0)), f"U:{entry['modality']}", fill=UNSTRUCTURED_COLOR, font=font)

        detections = vlm_by_page.get(page_num, {}).get("detections")
        if isinstance(detections, list):
            for det in detections:
                bbox = _normalized_bbox(det.get("bbox_2d"))
                if bbox is None:
                    continue
                draw.rectangle(bbox, outline=VLM_COLOR, width=4)
                label_y = min(bbox[3] + 4, canvas.height - 20)
                draw.text((bbox[0], label_y), f"V:{det.get('label', '?')}", fill=VLM_COLOR, font=font)

        draw.rectangle((10, 10, 30, 25), outline=UNSTRUCTURED_COLOR, width=3)
        draw.text((35, 10), "unstructured hi_res", fill=UNSTRUCTURED_COLOR, font=font)
        draw.rectangle((10, 35, 30, 50), outline=VLM_COLOR, width=3)
        draw.text((35, 35), f"{MODEL_ID} ({MODEL_PROVIDER})", fill=VLM_COLOR, font=font)

        out_path = out_dir / f"page{page_num}_bboxes.png"
        canvas.save(out_path)
        saved_paths.append(out_path)
        print(f"saved comparison figure: {out_path}", flush=True)
    return saved_paths


def main():
    page_images = render_pages(PDF_PATH, RENDER_DPI)
    print(f"rendered {len(page_images)} pages at {RENDER_DPI} DPI", flush=True)

    unstructured_by_page = run_unstructured(PDF_PATH, page_images)
    client = get_vlm_client()
    vlm_by_page = run_vlm(client, page_images)

    draw_comparison(page_images, unstructured_by_page, vlm_by_page, COMPARISON_DIR)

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

        print(f"[{MODEL_ID} via HF Inference API ({MODEL_PROVIDER}), single pass]")
        vlm_result = vlm_by_page[page_num]
        print(f"  generate time: {vlm_result['elapsed_s']:.2f}s")
        detections = vlm_result["detections"]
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
