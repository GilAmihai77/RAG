"""Inspect a single PDF page: print unstructured's raw hi_res parse output for
every element on that page, and save a PNG with all bboxes drawn (colored by
category) so layout misclassifications can be eyeballed directly.

unstructured has no per-page partition entry point, so this parses the whole
document and filters to the requested page -- same cost as a full parse_pdf()
call, just with the raw (pre-filtering) element list exposed instead of the
ParsedElement objects rag/parsing/pdf_parser.py produces.

Usage:
    python data/inspect_page.py <page_number> [--pdf PATH] [--dpi DPI]
"""
import argparse
from pathlib import Path

import fitz  # pymupdf
from unstructured.partition.pdf import partition_pdf

DEFAULT_PDF = Path(__file__).parent / "objects" / "sample_5pages.pdf"
DEFAULT_DPI = 150
OUT_DIR = Path(__file__).parent / "objects" / "page_inspections"

CATEGORY_COLORS = {
    "Table": "red",
    "Image": "dodgerblue",
    "Title": "orange",
    "NarrativeText": "green",
    "FigureCaption": "purple",
    "Caption": "purple",
    "Header": "gray",
    "Footer": "gray",
    "UncategorizedText": "brown",
    "ListItem": "teal",
}
DEFAULT_COLOR = "magenta"


def render_page(pdf_path: Path, page_number: int, dpi: int):
    import PIL.Image as PILImage

    doc = fitz.open(pdf_path)
    page = doc[page_number - 1]
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    return PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)


def coordinates_to_pixels(coordinates, target_size):
    """Same normalize-then-scale approach as pdf_parser._bbox_from_coordinates
    and the bbox-comparison script -- unstructured's coordinate space varies
    by element type, so always go through coordinates.system's own width/height.
    """
    if coordinates is None:
        return None
    sys_w, sys_h = coordinates.system.width, coordinates.system.height
    target_w, target_h = target_size
    xs = [p[0] / sys_w * target_w for p in coordinates.points]
    ys = [p[1] / sys_h * target_h for p in coordinates.points]
    return (round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1))


def draw_bboxes(image, elements_on_page, out_path):
    import PIL.ImageDraw as ImageDraw
    import PIL.ImageFont as ImageFont

    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for i, el in elements_on_page:
        bbox = coordinates_to_pixels(el.metadata.coordinates, canvas.size)
        if bbox is None:
            continue
        color = CATEGORY_COLORS.get(el.category, DEFAULT_COLOR)
        draw.rectangle(bbox, outline=color, width=3)
        draw.text((bbox[0], max(bbox[1] - 18, 0)), f"[{i}] {el.category}", fill=color, font=font)

    canvas.save(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=int, help="1-indexed page number to inspect")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF path (default: sample_5pages.pdf)")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="render DPI for the output PNG")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {args.pdf} with unstructured hi_res (whole document -- no per-page partition entry point)...", flush=True)
    raw_elements = partition_pdf(
        filename=str(args.pdf),
        strategy="hi_res",
        infer_table_structure=True,
    )

    elements_on_page = [
        (i, el) for i, el in enumerate(raw_elements) if (el.metadata.page_number or 0) == args.page
    ]
    print(f"{len(elements_on_page)} elements on page {args.page} (of {len(raw_elements)} total in doc)\n", flush=True)

    # Windows consoles (cp1255 etc.) choke on unicode math symbols that show up
    # in academic PDF text -- dump to a UTF-8 file as the source of truth and
    # print a best-effort (non-fatal) copy to the console.
    dump_path = OUT_DIR / f"page{args.page}_raw_elements.txt"
    with open(dump_path, "w", encoding="utf-8") as f:
        for i, el in elements_on_page:
            coords = el.metadata.coordinates
            line1 = f"[{i}] category={el.category!r}"
            line2 = f"    text={el.text!r}"
            f.write(line1 + "\n")
            f.write(line2 + "\n")
            if coords:
                line3 = f"    coordinate_system={type(coords.system).__name__} points={coords.points}"
                f.write(line3 + "\n")
            else:
                line3 = "    coordinate_system=None"
                f.write(line3 + "\n")
            html = None
            if el.category == "Table":
                html = getattr(el.metadata, "text_as_html", None)
                f.write(f"    text_as_html={html!r}\n")
            f.write("\n")

            for line in (line1, line2, line3):
                try:
                    print(line, flush=True)
                except UnicodeEncodeError:
                    print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)
            if html is not None:
                try:
                    print(f"    text_as_html={html!r}", flush=True)
                except UnicodeEncodeError:
                    pass
            print(flush=True)

    print(f"saved raw dump: {dump_path}", flush=True)

    image = render_page(args.pdf, args.page, args.dpi)
    out_path = OUT_DIR / f"page{args.page}_raw_bboxes.png"
    draw_bboxes(image, elements_on_page, out_path)
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
