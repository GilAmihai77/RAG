from rag.parsing.elements import ParsedElement
from rag.pipeline.chunking import chunk_text_elements


def _text_el(text: str, page: int, category: str = "NarrativeText") -> ParsedElement:
    return ParsedElement(modality="text", page_number=page, bbox=None, text=text, category=category)


def test_single_paragraph_becomes_one_chunk():
    elements = [_text_el("Hello world.", page=1)]
    chunks = chunk_text_elements(elements)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].page_number == 1


def test_title_starts_a_new_section():
    elements = [
        _text_el("Introduction", page=1, category="Title"),
        _text_el("This paper studies X.", page=1),
        _text_el("Methodology", page=2, category="Title"),
        _text_el("We use Y.", page=2),
    ]
    chunks = chunk_text_elements(elements)
    assert [c.section_title for c in chunks] == ["Introduction", "Methodology"]
    assert [c.text for c in chunks] == ["This paper studies X.", "We use Y."]


def test_long_text_splits_on_max_chars():
    elements = [_text_el("word " * 100, page=1), _text_el("more " * 100, page=1)]
    chunks = chunk_text_elements(elements, max_chars=200)
    assert len(chunks) >= 2


def test_non_text_elements_are_ignored():
    elements = [
        ParsedElement(modality="table", page_number=1, bbox=None, text="a table", html="<table></table>"),
        _text_el("real text", page=1),
    ]
    chunks = chunk_text_elements(elements)
    assert len(chunks) == 1
    assert chunks[0].text == "real text"
