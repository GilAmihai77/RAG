"""Helpers for pdf_parser that don't need `unstructured`: reading text from the
PDF's own text layer, and pairing tables/figures with their captions by position.

unstructured's hi_res strategy finds *where* things are (text blocks, tables,
figures) well, but the text it extracts loses spaces in justified lines
("foldatatime,fromF0"), keeps line-break hyphens ("exem- plars"), and OCRs table
cells ("+0.5" read as "405"). A born-digital PDF's text layer has none of these
problems, so the text is taken from there wherever it agrees with what
unstructured found.
"""
import re
from difflib import SequenceMatcher

from rag.parsing.elements import BBox

# Caption prefixes: "Figure 2", "Fig. 3", "FIG 4", "Image 2", "Figure S1",
# "Fig. A.2" (appendix/supplementary ids), "TABLE II" (IEEE roman numerals).
# Anchored to the element start and requiring a number, so a body paragraph
# mentioning "in Figure 3" never matches. After the number comes punctuation or
# a capitalised word: "Table 1: ...", "Table 1 A software task", "TABLE II. Top-1",
# but not a sentence such as "Table 2 gives the leaderboard".
_ID = r"(?:[A-Z]\.?)?(?:\d+|[IVXLC]+\b)"
CAPTION_RES = {
    "Figure": re.compile(
        rf"^(?:(?i:fig(?:ure)?)\.?\s*{_ID}\s*(?:[:.|]|\s+[A-Z(\[])|(?i:image)\s*{_ID}\s*[:.|])",
    ),
    "Table": re.compile(rf"^(?i:tab(?:le)?)\.?\s*{_ID}\s*(?:[:.|]|\s+[A-Z(\[])"),
}


def caption_kind(text: str) -> str | None:
    """"Table" or "Figure" if `text` starts like a caption, else None."""
    text = text.strip()
    for kind, rx in CAPTION_RES.items():
        if rx.match(text):
            return kind
    return None


# -- text layer -------------------------------------------------------------

_LETTERS_RE = re.compile(r"[^a-z0-9]")
# Agreement needed before text-layer text replaces unstructured's (compared on
# letters and digits only, so the spacing differences being fixed don't count).
MIN_AGREEMENT = 0.85


def agreement(a: str, b: str) -> float:
    a, b = _LETTERS_RE.sub("", a.lower()), _LETTERS_RE.sub("", b.lower())
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def words_to_text(words: list[tuple], keep_hyphen: set[str] | None = None) -> str:
    """Join PyMuPDF words (x0, y0, x1, y1, text, block, line, word_no) into text.

    A word ending in "-" at the end of a line is joined to the first word of the
    next line ("exem-" + "plars" -> "exemplars"), unless the hyphenated form
    appears elsewhere in the document (`keep_hyphen`, lowercase), as with
    compounds such as "agent-planned".
    """
    keep_hyphen = keep_hyphen or set()
    lines: list[list[str]] = []
    last_key = None
    for w in sorted(words, key=lambda w: (w[5], w[6], w[7])):
        key = (w[5], w[6])
        if key != last_key:
            lines.append([])
            last_key = key
        lines[-1].append(w[4])

    out: list[str] = []
    for line in lines:
        if out and out[-1].endswith("-") and len(out[-1]) > 1 and line and line[0][:1].islower():
            head, tail = out[-1], line[0]
            hyphenated = head + tail  # "agent-" + "planned"
            word = re.sub(r"[^A-Za-z-]", "", hyphenated).lower()  # drop trailing punctuation
            out[-1] = hyphenated if word in keep_hyphen else head[:-1] + tail
            out.extend(line[1:])
        else:
            out.extend(line)
    return " ".join(out)


def hyphenated_words(page_texts: list[str]) -> set[str]:
    """Lowercase hyphenated words written within a line somewhere in the document."""
    return {m.group(0).lower() for t in page_texts for m in re.finditer(r"\b[A-Za-z]+-[A-Za-z]+\b", t)}


# -- table grids ------------------------------------------------------------

# Most fragments a repaired text-layer grid may still have; above it the OCR grid is used.
MAX_FRAGMENT_RATE = 0.05


def _tokens(cell: str | None) -> list[str]:
    return (cell or "").split()


def repair_splits(rows: list[list[str | None]], words: set[str]) -> list[list[str]]:
    """Mend words a column boundary cut in two ("held-o" | "ut met" ->
    "held-out" | "met"): when the last token of a cell and the first token of
    the next cell in the row join into a word on the page, the second part
    moves left. `words` are the page's words in the table's area."""
    out = []
    for row in rows:
        cells = [_tokens(c) for c in row]
        for j in range(len(cells) - 1):
            left, right = cells[j], cells[j + 1]
            while left and right and left[-1] not in words and left[-1] + right[0] in words:
                left[-1] += right.pop(0)
        out.append([" ".join(c) for c in cells])
    return out


def fragment_rate(rows: list[list[str]], words: set[str]) -> float:
    """Share of the grid's tokens that are pieces of a longer word on the page."""
    tokens = [t for row in rows for cell in row for t in _tokens(cell)]
    if not tokens:
        return 1.0
    fragments = [t for t in tokens if t not in words and any(t in w for w in words)]
    return len(fragments) / len(tokens)


# -- caption matching -------------------------------------------------------

# Largest gap between a float and its caption, as a fraction of page height.
_MAX_CAPTION_GAP = 0.12
# Captions usually sit above tables and below figures; the other side costs this much.
_WRONG_SIDE_COST = 0.04


def _gap(a: BBox, b: BBox) -> float:
    return max(0.0, b.y1 - a.y2, a.y1 - b.y2)


def _overlaps_horizontally(a: BBox, b: BBox) -> bool:
    return min(a.x2, b.x2) > max(a.x1, b.x1)


def match_captions(floats: list[tuple[str, BBox]], captions: list[tuple[str, BBox]]) -> dict[int, int]:
    """Pair floats with captions on one page, closest pairs first.

    floats: (category, bbox) with category "Table" or "Image".
    captions: (kind, bbox) with kind "Table" or "Figure".
    Returns {float index: caption index}. Each caption is used once. Any float
    may take either kind of caption: a chart the layout model called a Table is
    still a figure when its caption says "Figure 3".
    """
    pairs = []
    for i, (category, fb) in enumerate(floats):
        for j, (kind, cb) in enumerate(captions):
            if not _overlaps_horizontally(fb, cb):
                continue
            gap = _gap(fb, cb)
            if gap > _MAX_CAPTION_GAP:
                continue
            caption_above = cb.y2 <= fb.y1 + 0.01
            expected_above = kind == "Table"
            cost = gap + (0 if caption_above == expected_above else _WRONG_SIDE_COST)
            pairs.append((cost, i, j))
    matched: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in sorted(pairs):
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched
