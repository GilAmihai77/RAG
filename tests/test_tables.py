from rag.parsing.elements import ParsedElement
from rag.parsing.tables import table_to_json, table_to_markdown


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
