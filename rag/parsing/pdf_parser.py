"""Layout-aware PDF parsing: split a PDF into text / table / figure elements.

Replaces the old get_arxiv_data.ipynb approach (PyMuPDF raw text + regex to find
a "conclusion" section) with `unstructured`'s hi_res strategy, which segments
the page and reports a bounding box + page number per element, plus keeps
tables and figures as distinct element types instead of flattening everything
to plain text.
"""
import tempfile
from pathlib import Path

from unstructured.partition.pdf import partition_pdf

from rag.parsing.elements import BBox, ParsedElement


def _bbox_from_coordinates(coordinates) -> BBox | None:
    if coordinates is None:
        return None
    points = coordinates.points  # ((x1,y1), (x2,y2), (x3,y3), (x4,y4))
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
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

    elements: list[ParsedElement] = []
    for el in raw_elements:
        category = el.category
        page_number = el.metadata.page_number or 0
        bbox = _bbox_from_coordinates(el.metadata.coordinates)

        if category == "Table":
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
            elements.append(
                ParsedElement(
                    modality="figure",
                    page_number=page_number,
                    bbox=bbox,
                    text="",  # filled in later by rag.captioning.vlm_caption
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
