"""Read a figure/table crop produced by pdf_parser.parse_pdf off disk, ready
to hand to rag.storage.object_store and rag.captioning.vlm_caption.
"""
from dataclasses import dataclass
from pathlib import Path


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
