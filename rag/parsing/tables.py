"""Convert a parsed table element into structured JSON (for storage/display),
a markdown serialization (shown to the LLM when the table is retrieved), and
a semantic-only string (what actually gets embedded).
"""
import re
from io import StringIO
from typing import Any

# Unused here, but must load before pandas: on Windows, importing pandas first
# makes torch's c10.dll fail to initialize (WinError 1114).
import torch  # noqa: F401  isort: skip
import pandas as pd

from rag.parsing.elements import ParsedElement

# A cell that is only digits/punctuation/units carries no semantic signal for
# a mean-pooled text embedding -- matches things like "4.92", "25.8", "100K",
# "3.5e-4", "±0.1", "10^6".
_NUMERIC_CELL_RE = re.compile(r"^[\d\s.,;:%+\-±^*/()eExX×KMBk]*$")

# Cap how many row labels feed the embedding so a very long table can't drown
# out its own caption (the embedder's window is ~512 tokens anyway).
_MAX_ROW_LABELS = 20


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


def _is_semantic_cell(cell: str) -> bool:
    cell = cell.strip()
    return bool(cell) and not _NUMERIC_CELL_RE.match(cell)


def table_embedding_text(caption: str | None, table_json: dict[str, Any]) -> str:
    """Semantic-only text to embed for a table: caption, column headers, and
    non-numeric row labels. Numeric cells are deliberately excluded -- digit
    strings dilute a mean-pooled embedding and match no natural-language
    query. The full grid still reaches the LLM via table_to_markdown() when
    the chunk survives final top-k retrieval (rag.retrieval.context).

    Returns "" when the table has no semantic text at all (no caption and an
    unparseable/headerless grid) -- the caller should fall back to a VLM
    summary of the table's cropped image.
    """
    parts: list[str] = []
    if caption:
        parts.append(caption.strip())

    # pd.read_html names headerless columns 0..n (numeric, filtered out here)
    # and blank header cells "Unnamed: N"; "raw_text" is table_to_json's
    # failed-parse pseudo-header. None of these are real headers.
    headers = [
        str(c)
        for c in table_json.get("columns", [])
        if str(c) != "raw_text" and not str(c).startswith("Unnamed:") and _is_semantic_cell(str(c))
    ]
    if headers:
        parts.append("Columns: " + ", ".join(headers))

    labels: list[str] = []
    if table_json.get("columns") != ["raw_text"]:
        for row in table_json.get("rows", []):
            if row and _is_semantic_cell(str(row[0])) and str(row[0]) not in labels:
                labels.append(str(row[0]))
            if len(labels) >= _MAX_ROW_LABELS:
                break
    if labels:
        parts.append("Rows: " + ", ".join(labels))

    return "\n".join(parts)


def table_to_markdown(table_json: dict[str, Any]) -> str:
    """Serialize table JSON to markdown -- what the LLM sees when this table
    is selected in final top-k retrieval (see rag.retrieval.context)."""
    columns = table_json["columns"]
    rows = table_json["rows"]

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join([header, separator, body])
