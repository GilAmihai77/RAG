"""Read a figure/table crop produced by pdf_parser.parse_pdf off disk, ready
to hand to rag.storage.object_store and rag.captioning.vlm_caption. Also works
out where a whole figure sits when the layout model only found pieces of it.
"""
from dataclasses import dataclass
from pathlib import Path

from rag.parsing.elements import BBox

# A captioned "Image" covering less of the page than this is an icon or other
# fragment of a composite figure, not the figure (seen: icons ~0.1-0.2% of the
# page, real figures 6%+).
_FRAGMENT_MAX_AREA = 0.01
# Categories that can be body text or a neighboring float above a figure.
_BODY_CATEGORIES = {"NarrativeText", "ListItem", "Table", "FigureCaption", "Caption"}
_REGION_PAD = 0.03


def is_fragment(bbox: BBox | None) -> bool:
    return bbox is not None and (bbox.x2 - bbox.x1) * (bbox.y2 - bbox.y1) < _FRAGMENT_MAX_AREA


def composite_figure_region(caption: BBox, page_elements: list[tuple[str, BBox]]) -> BBox | None:
    """Region of a whole figure, given its caption and the page's
    (category, bbox) elements.

    The figure is taken to span from its caption up to the nearest body text or
    float above that is about as wide as the caption (labels inside a figure
    are narrower), or to the topmost element if there is none. Returns None if
    no image sits there, e.g. when the caption is above its figure.
    """
    min_body_width = max(0.8 * (caption.x2 - caption.x1), 0.3)
    above = [
        (category, b)
        for category, b in page_elements
        if category not in ("Header", "Footer") and b.y2 <= caption.y1 + 0.005
    ]
    body_bottoms = [
        b.y2
        for category, b in above
        if category in _BODY_CATEGORIES
        and b.x2 - b.x1 >= min_body_width
        and min(b.x2, caption.x2) > max(b.x1, caption.x1)
    ]
    top = max(body_bottoms, default=None)
    if top is None:
        top = max(min((b.y1 for _, b in above), default=0.0) - _REGION_PAD / 2, 0.0)

    # Captions can be narrower than their figure: widen to take in images that
    # overlap the region or sit right next to it.
    images = [b for category, b in above if category == "Image" and b.y1 >= top - 0.005]
    x1, x2, found = caption.x1, caption.x2, False
    while touching := [b for b in images if b.x1 <= x2 + 0.05 and b.x2 >= x1 - 0.05]:
        found = True
        images = [b for b in images if b not in touching]
        x1 = min(x1, *(b.x1 for b in touching))
        x2 = max(x2, *(b.x2 for b in touching))
    if not found or caption.y1 <= top:
        return None
    return BBox(x1=max(x1 - _REGION_PAD, 0.0), y1=top, x2=min(x2 + _REGION_PAD, 1.0), y2=caption.y1)


@dataclass
class FigureImage:
    image_bytes: bytes
    content_type: str
    source_path: Path


_CONTENT_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def load_figure_image(image_path: str | Path) -> FigureImage:
    path = Path(image_path)
    content_type = _CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FigureImage(image_bytes=path.read_bytes(), content_type=content_type, source_path=path)
