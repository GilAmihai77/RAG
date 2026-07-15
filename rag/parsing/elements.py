"""Parsed-element data types, kept dependency-free (no `unstructured` import)
so downstream modules like chunking/tables can be used/tested without pulling
in the PDF parsing stack.
"""
from dataclasses import dataclass
from typing import Literal

Modality = Literal["text", "table", "figure"]


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class ParsedElement:
    modality: Modality
    page_number: int
    bbox: BBox | None
    text: str  # plain text (text elements) or serialized markdown (tables)
    html: str | None = None  # raw HTML table, only for modality == "table"
    image_path: str | None = None  # local path to cropped image, only for modality == "figure"
    category: str | None = None  # raw unstructured category (e.g. "Title", "NarrativeText"); text elements only
