from rag.parsing.elements import ParsedElement
from rag.parsing.tables import is_contents_list, table_to_json, table_to_markdown


def test_table_to_json_parses_html():
    html = "<table><tr><th>Model</th><th>Score</th></tr><tr><td>A</td><td>0.9</td></tr></table>"
    element = ParsedElement(modality="table", page_number=1, bbox=None, text="", html=html)

    result = table_to_json(element)

    assert result["columns"] == ["Model", "Score"]
    assert result["rows"] == [["A", "0.9"]]


def test_table_to_json_falls_back_on_bad_html():
    element = ParsedElement(modality="table", page_number=1, bbox=None, text="fallback text", html="not a table")

    result = table_to_json(element)

    assert result == {"columns": ["raw_text"], "rows": [["fallback text"]]}


def test_table_to_markdown_renders_header_and_rows():
    table_json = {"columns": ["Model", "Score"], "rows": [["A", "0.9"], ["B", "0.8"]]}

    markdown = table_to_markdown(table_json)

    assert markdown == "| Model | Score |\n| --- | --- |\n| A | 0.9 |\n| B | 0.8 |"


def _parse(html):
    return table_to_json(ParsedElement(modality="table", page_number=1, bbox=None, text="", html=html))


def test_two_row_headers_are_joined_without_pandas_placeholders():
    html = (
        "<table><thead><tr><th>Models</th><th colspan=2>Overall</th></tr>"
        "<tr><th>Models</th><th>Direct</th><th></th></tr></thead>"
        "<tbody><tr><td>A</td><td>1</td><td>2</td></tr></tbody></table>"
    )
    assert _parse(html)["columns"] == ["Models", "Overall / Direct", "Overall"]


def test_headerless_tables_get_blank_names_not_numbers():
    assert _parse("<table><tr><td>A</td><td>x</td></tr></table>")["columns"] == ["", ""]


def test_contents_list_is_recognized_only_without_caption_and_headers():
    rows = [["1", "Introduction"], ["2", "Cost"], ["", "References"]]
    contents = {"columns": ["", ""], "rows": rows}
    assert is_contents_list(None, contents)
    assert not is_contents_list("Table 1: Sections", contents)
    assert not is_contents_list(None, {"columns": ["No.", "Section"], "rows": rows})
    assert not is_contents_list(None, {"columns": ["", ""], "rows": [["GPT", "20"], ["Claude", "21"]]})


def test_table_image_reaches_the_prompt(monkeypatch):
    from rag.generation import _prompt_parts
    from rag.retrieval import context
    from rag.retrieval.retriever import RetrievedChunk

    class Store:
        def get(self, uri):
            return b"img"

    monkeypatch.setattr(context, "get_object_store", Store)
    chunk = RetrievedChunk(
        "id", "arxiv:1", "table", 1, None, "t", {"columns": ["M"], "rows": [["A"]]}, "t.jpg", "Table 1", 0.0, 0.0, 0.0
    )
    parts = _prompt_parts("q", [chunk], context.build_context([chunk]))
    assert parts[1] == ("image", b"img", "image/jpeg")
