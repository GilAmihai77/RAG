"""Convert a parsed table element into structured JSON (for storage/display)
and a markdown serialization (for embedding alongside text chunks).
"""
from io import StringIO
from typing import Any

import pandas as pd

from rag.parsing.elements import ParsedElement


def table_to_json(element: ParsedElement) -> dict[str, Any]:
    """Best-effort structured parse of a table element's HTML into rows/columns.

    Falls back to a single-column {"raw_text": ...} payload if the HTML can't
    be parsed as a table (e.g. malformed HTML from OCR-based extraction).
    """
    if element.html:
        try:
            (df,) = pd.read_html(StringIO(element.html))
            df = df.fillna("")
            return {"columns": [str(c) for c in df.columns], "rows": df.astype(str).values.tolist()}
        except (ValueError, IndexError):
            pass
    return {"columns": ["raw_text"], "rows": [[element.text]]}


def table_to_markdown(table_json: dict[str, Any]) -> str:
    """Serialize table JSON to markdown -- this is the text that gets embedded."""
    columns = table_json["columns"]
    rows = table_json["rows"]

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join([header, separator, body])
