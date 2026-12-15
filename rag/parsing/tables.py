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

# Starts the stored caption of a table described by the VLM, so neither the LLM
# nor rag.generation takes it for the authors' own caption.
AUTO_DESCRIPTION_PREFIX = "(Auto-generated description)"


# Section names that give away a table of contents parsed as a data table.
_CONTENTS_ENTRY_RE = re.compile(
    r"^[\d.\s]*(contents|introduction|conclusions?|references|bibliography|acknowledge?ments?|appendix(\s+\w)?)$",
    re.IGNORECASE,
)


def _column_names(df: pd.DataFrame) -> list[str]:
    """Readable header names; "" where the table has none.

    pandas numbers the columns of a headerless table 0..n, fills blank header
    cells with "Unnamed: N", and turns a multi-row header into tuples. None of
    that was in the paper, so it must not reach the LLM as if it were.
    """
    if isinstance(df.columns, pd.RangeIndex) or all(isinstance(c, int) for c in df.columns):
        return [""] * len(df.columns)
    names = []
    for column in df.columns:
        levels: list[str] = []
        for level in column if isinstance(column, tuple) else (column,):
            level = str(level).strip()
            if level and not level.startswith("Unnamed:") and level not in levels:
                levels.append(level)
        names.append(" / ".join(levels))
    return names


def is_contents_list(caption: str | None, table_json: dict[str, Any]) -> bool:
    """A table of contents without leader dots (which pdf_parser._is_toc_like
    relies on): uncaptioned, headerless, and listing section names."""
    if caption or any(table_json["columns"]):
        return False
    cells = [str(cell).strip() for row in table_json["rows"] for cell in row]
    return sum(bool(_CONTENTS_ENTRY_RE.match(cell)) for cell in cells) >= 2


# A text-layer grid with fewer filled cells than this (after dropping empty rows
# and columns) is a misread layout, not a table; the OCR grid is used instead.
_MIN_GRID_FILL = 0.5


def grid_to_json(cells: list[list[str | None]]) -> dict[str, Any] | None:
    """Table JSON from a text-layer grid (first row = header), or None if the
    grid doesn't look like a table."""
    grid = [[" ".join((cell or "").split()).replace("−", "-") for cell in row] for row in cells]
    grid = [row for row in grid if any(row)]
    if not grid:
        return None
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]
    keep = [j for j in range(width) if any(row[j] for row in grid)]
    grid = [[row[j] for j in keep] for row in grid]
    if len(grid) < 2 or len(keep) < 2:
        return None
    filled = sum(bool(cell) for row in grid for cell in row) / (len(grid) * len(keep))
    if filled < _MIN_GRID_FILL:
        return None
    return {"columns": grid[0], "rows": grid[1:]}


def table_to_json(element: ParsedElement) -> dict[str, Any]:
    """Structured rows/columns for a table element.

    Prefers the grid read from the PDF's text layer (exact numbers); otherwise
    parses the OCR-based HTML; otherwise falls back to a single-column
    {"raw_text": ...} payload.
    """
    if element.cells and (grid := grid_to_json(element.cells)):
        return grid
    if element.html:
        try:
            (df,) = pd.read_html(StringIO(element.html))
            df = df.fillna("")
            return {"columns": _column_names(df), "rows": df.astype(str).values.tolist()}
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

    # "raw_text" is table_to_json's failed-parse pseudo-header, not a real one.
    headers = [
        str(c)
        for c in table_json.get("columns", [])
        if str(c) != "raw_text" and _is_semantic_cell(str(c))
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
