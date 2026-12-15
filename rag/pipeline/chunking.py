"""Group unstructured's fine-grained text elements (title/paragraph/list-item)
into passage-sized chunks for embedding, tracking the running section title.
"""
import re
from dataclasses import dataclass

from rag.parsing.elements import HEADING_RE, ParsedElement

MAX_CHUNK_CHARS = 1200
# ~15% of MAX_CHUNK_CHARS: carries the trailing sentence(s) of a chunk into
# the next one so a chunk's opening line still has its preceding context.
# Kept small enough that MAX_CHUNK_CHARS + OVERLAP_CHARS stays well under
# e5-base-v2's 512-token ceiling (~340 tokens at ~4 chars/token).
OVERLAP_CHARS = 150

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TextChunk:
    text: str
    page_number: int
    section_title: str | None


_WORD_RE = re.compile(r"[a-z0-9]+")
_NGRAM = 6


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {tuple(words[i : i + _NGRAM]) for i in range(len(words) - _NGRAM + 1)}


def coverage(text: str, chunks: list[TextChunk]) -> float:
    """Share of `text`'s word 6-grams that appear in some chunk (1.0 for text too
    short to judge)."""
    wanted = _ngrams(text)
    if not wanted:
        return 1.0
    have = set().union(*(_ngrams(c.text) for c in chunks)) if chunks else set()
    return len(wanted & have) / len(wanted)


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text.strip()) if s]


def chunk_text_elements(
    elements: list[ParsedElement],
    max_chars: int = MAX_CHUNK_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    buffer: list[tuple[int, str]] = []  # (page_number, sentence)
    current_section: str | None = None
    # False right after a carry_overlap flush, until a new sentence is
    # appended -- catches the case where a section boundary lands immediately
    # after a max_chars flush, which would otherwise re-emit the carried
    # overlap verbatim as its own chunk (a pure duplicate of the previous
    # chunk's tail, with no new content).
    buffer_has_new_content = True

    def flush(carry_overlap: bool):
        nonlocal buffer, buffer_has_new_content
        if not buffer:
            return
        if buffer_has_new_content:
            text = " ".join(s for _, s in buffer).strip()
            chunks.append(TextChunk(text=text, page_number=buffer[0][0], section_title=current_section))

        if not carry_overlap:
            buffer = []
            buffer_has_new_content = True
            return

        # Keep trailing sentences (never a partial one) up to overlap_chars
        # as the next chunk's lead-in.
        kept: list[tuple[int, str]] = []
        kept_len = 0
        for page, sentence in reversed(buffer):
            kept.append((page, sentence))
            kept_len += len(sentence)
            if kept_len >= overlap_chars:
                break
        kept.reverse()
        buffer = kept
        buffer_has_new_content = False

    for el in elements:
        if el.modality != "text":
            continue
        # unstructured's raw "Title" category isn't reliable as "this is a
        # section heading" -- it also tags things like author-name lines the
        # same way. Require heading-shaped text too, so a mistagged element
        # can't corrupt current_section for everything downstream of it.
        if el.category == "Title" and HEADING_RE.match(el.text.strip()):
            flush(carry_overlap=False)  # new section -- don't blend context across it
            current_section = el.text.strip()
            continue

        for sentence in _split_sentences(el.text):
            buffer.append((el.page_number, sentence))
            buffer_has_new_content = True
            if sum(len(s) for _, s in buffer) >= max_chars:
                flush(carry_overlap=True)

    flush(carry_overlap=False)
    return [c for c in chunks if c.text]
