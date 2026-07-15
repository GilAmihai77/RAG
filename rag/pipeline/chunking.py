"""Group unstructured's fine-grained text elements (title/paragraph/list-item)
into passage-sized chunks for embedding, tracking the running section title.
"""
from dataclasses import dataclass

from rag.parsing.elements import ParsedElement

MAX_CHUNK_CHARS = 1200


@dataclass
class TextChunk:
    text: str
    page_number: int
    section_title: str | None


def chunk_text_elements(elements: list[ParsedElement], max_chars: int = MAX_CHUNK_CHARS) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    buffer: list[str] = []
    buffer_page: int | None = None
    current_section: str | None = None

    def flush():
        if buffer:
            chunks.append(TextChunk(text=" ".join(buffer).strip(), page_number=buffer_page, section_title=current_section))
            buffer.clear()

    for el in elements:
        if el.modality != "text":
            continue
        if el.category == "Title":
            flush()
            current_section = el.text.strip()
            continue

        if buffer_page is None:
            buffer_page = el.page_number
        buffer.append(el.text.strip())

        if sum(len(s) for s in buffer) >= max_chars:
            flush()
            buffer_page = None

    flush()
    return [c for c in chunks if c.text]
