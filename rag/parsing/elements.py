"""Parsed-element data types, kept dependency-free (no `unstructured` import)
so downstream modules like chunking/tables can be used/tested without pulling
in the PDF parsing stack.
"""
import re
from dataclasses import dataclass
from typing import Literal

Modality = Literal["text", "table", "figure"]

# Shared between pdf_parser (front-matter detection) and chunking (section-title
# tracking) -- kept here so chunking.py doesn't have to import the unstructured-
# dependent pdf_parser module just for this pattern.
# Two ways a heading can look: numbered ("1 Introduction", "2.3 Methodology")
# or one of a closed set of common *unnumbered* top-level section names,
# anchored to end-of-string so "the introduction covers..." body text doesn't
# false-match. Acknowledgements/References/Bibliography are deliberately left
# out of the whitelist -- pdf_parser._BACK_MATTER_RE already owns those, with
# looser matching (mid-element, no Title-category requirement) that this
# stricter pattern shouldn't duplicate.
_UNNUMBERED_HEADINGS = (
    r"introduction|related work|background|methodology|methods?|results|discussion|conclusions?"
)
HEADING_RE = re.compile(
    rf"^(abstract|\d+(\.\d+)*\s+\S|({_UNNUMBERED_HEADINGS})\s*:?\s*$|[IVX]+\.\s+[A-Z])", re.IGNORECASE
)
# The last alternative is IEEE style: "I. INTRODUCTION", "IV. RESULTS".


@dataclass
class BBox:
    """Relative bounding box: each coordinate is a 0-1 fraction of the page's
    width (x) or height (y), origin top-left. Source elements can report
    coordinates in different native spaces (PixelSpace at the layout model's
    resolution, PointSpace at 72 DPI, ...), so callers must multiply by
    whatever pixel/point canvas they're actually rendering onto -- never
    treat these as absolute pixels or points.
    """

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class ParsedElement:
    modality: Modality
    page_number: int
    bbox: BBox | None
    text: str  # plain text (text elements), serialized markdown (tables), or the
    # PDF-native "Figure N: ..." caption if one was found adjacent to a figure
    # (empty string means none was found; caller should call
    # rag.captioning.vlm_caption.caption_figure() as a fallback)
    html: str | None = None  # raw HTML table, only for modality == "table"
    caption: str | None = None  # PDF-native "Table N: ..." caption, only for modality == "table"
    # (figure captions live in `text`, see above)
    image_path: str | None = None  # local path to the cropped image (figures and tables)
    category: str | None = None  # raw unstructured category (e.g. "Title", "NarrativeText"); text elements only
    # table cells read from the PDF's text layer, first row = header; None when the
    # page has no text layer there (tables only). Preferred over `html`, which is OCR.
    cells: list[list[str | None]] | None = None
