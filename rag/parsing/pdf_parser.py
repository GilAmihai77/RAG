"""Layout-aware PDF parsing: split a PDF into text / table / figure elements.

Replaces the old get_arxiv_data.ipynb approach (PyMuPDF raw text + regex to find
a "conclusion" section) with `unstructured`'s hi_res strategy, which segments
the page and reports a bounding box + page number per element, plus keeps
tables and figures as distinct element types instead of flattening everything
to plain text.
"""
import re
import tempfile
from pathlib import Path

from unstructured.partition.pdf import partition_pdf

from rag.parsing.elements import BBox, ParsedElement

_CAPTION_RE = re.compile(r"^(Figure|Table)\s+\d+", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(abstract|\d+(\.\d+)*\s+\S)", re.IGNORECASE)


def _first_heading_index(raw_elements: list, page_number: int) -> int | None:
    """Index of the first section-heading-like element on `page_number`.

    Front matter above the first heading (title, author/affiliation block) is
    where the hi_res layout model most often misfires -- e.g. classifying a
    multi-column author/affiliation grid as a Table, then table-structure
    inference shreds it into single-word cells with no real row/column
    structure. Category alone isn't reliable here (an author name can itself
    get tagged "Title"), so this matches on heading-shaped text instead.
    """
    for i, el in enumerate(raw_elements):
        if (el.metadata.page_number or 0) != page_number:
            continue
        text = (el.text or "").strip()
        if _HEADING_RE.match(text):
            return i
    return None


def _adjacent_caption(raw_elements: list, index: int, page_number: int) -> tuple[str, int] | None:
    """Look at the next element for a PDF-native caption like "Figure 2: ...".

    Academic PDFs place caption text immediately after the figure/table float in
    reading order. When present it's ground truth (the authors' own words) and
    free, unlike a VLM re-describing the cropped image -- so prefer it over
    calling out to caption_figure() when we can find one.
    """
    if index + 1 >= len(raw_elements):
        return None
    nxt = raw_elements[index + 1]
    if (nxt.metadata.page_number or 0) != page_number:
        return None
    if nxt.category not in ("FigureCaption", "Caption", "NarrativeText"):
        return None
    text = (nxt.text or "").strip()
    if not _CAPTION_RE.match(text):
        return None
    return text, index + 1


def _bbox_from_coordinates(coordinates) -> BBox | None:
    """Build a relative (0-1) BBox from unstructured's element coordinates.

    unstructured reports coordinates in whatever space `coordinates.system`
    declares -- PixelSpace at the hi_res layout model's internal resolution
    for Table/Image elements, PointSpace at 72 DPI for text -- never
    consistently PDF points. Normalizing by the system's own width/height
    here keeps BBox meaningful regardless of which space a given element
    came from; see BBox's docstring for how callers should use it.
    """
    if coordinates is None:
        return None
    sys_w, sys_h = coordinates.system.width, coordinates.system.height
    points = coordinates.points  # ((x1,y1), (x2,y2), (x3,y3), (x4,y4))
    xs = [p[0] / sys_w for p in points]
    ys = [p[1] / sys_h for p in points]
    return BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))


def parse_pdf(
    pdf_path: str | Path,
    strategy: str = "hi_res",
    image_output_dir: str | Path | None = None,
) -> list[ParsedElement]:
    """Parse a PDF into text/table/figure elements with page + bbox metadata.

    `image_output_dir` is where unstructured writes cropped table/figure images;
    defaults to a temp dir that the caller should move images out of (e.g. into
    the ObjectStore) before it's cleaned up.
    """
    image_output_dir = Path(image_output_dir) if image_output_dir else Path(tempfile.mkdtemp(prefix="rag_pdf_"))
    image_output_dir.mkdir(parents=True, exist_ok=True)

    raw_elements = partition_pdf(
        filename=str(pdf_path),
        strategy=strategy,
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_output_dir=str(image_output_dir),
    )

    page1_heading_index = _first_heading_index(raw_elements, page_number=1)

    elements: list[ParsedElement] = []
    consumed_caption_indices: set[int] = set()
    for i, el in enumerate(raw_elements):
        if i in consumed_caption_indices:
            continue

        category = el.category
        page_number = el.metadata.page_number or 0
        bbox = _bbox_from_coordinates(el.metadata.coordinates)

        if category == "Table":
            if page_number == 1 and page1_heading_index is not None and i < page1_heading_index:
                # front matter above the first heading (title/author/affiliation
                # block) misclassified as a table -- see _first_heading_index
                continue
            elements.append(
                ParsedElement(
                    modality="table",
                    page_number=page_number,
                    bbox=bbox,
                    text=el.text,
                    html=getattr(el.metadata, "text_as_html", None),
                )
            )
        elif category == "Image":
            image_path = getattr(el.metadata, "image_path", None)
            if image_path is None:
                continue
            caption = _adjacent_caption(raw_elements, i, page_number)
            if caption is not None:
                caption_text, caption_index = caption
                consumed_caption_indices.add(caption_index)
            else:
                caption_text = ""  # filled in later by rag.captioning.vlm_caption
            elements.append(
                ParsedElement(
                    modality="figure",
                    page_number=page_number,
                    bbox=bbox,
                    text=caption_text,
                    image_path=image_path,
                )
            )
        else:
            if not el.text or not el.text.strip():
                continue
            elements.append(
                ParsedElement(
                    modality="text",
                    page_number=page_number,
                    bbox=bbox,
                    text=el.text,
                    category=category,
                )
            )

    return elements
