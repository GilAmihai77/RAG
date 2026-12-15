"""Layout-aware PDF parsing: split a PDF into text / table / figure elements.

Replaces the old get_arxiv_data.ipynb approach (PyMuPDF raw text + regex to find
a "conclusion" section) with `unstructured`'s hi_res strategy, which segments
the page and reports a bounding box + page number per element, plus keeps
tables and figures as distinct element types instead of flattening everything
to plain text.
"""
import os
import re
import sys
import tempfile
from pathlib import Path

import fitz  # noqa: F401  -- PyMuPDF must load before unstructured pulls in onnxruntime, or onnxruntime's DLL import fails on this Windows/conda stack

# tesseract.exe ships in the conda env's Library\bin, which isn't on PATH when
# python is launched by absolute path (no `conda activate`) -- and unstructured's
# hi_res OCR shells out to plain "tesseract". Prepend it so parsing works
# regardless of how the interpreter was started.
_CONDA_LIBRARY_BIN = Path(sys.prefix) / "Library" / "bin"
if _CONDA_LIBRARY_BIN.is_dir() and str(_CONDA_LIBRARY_BIN) not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = str(_CONDA_LIBRARY_BIN) + os.pathsep + os.environ.get("PATH", "")

from unstructured.partition.pdf import partition_pdf  # noqa: E402

from rag.parsing.elements import BBox, HEADING_RE, ParsedElement  # noqa: E402
from rag.parsing.figures import composite_figure_region, is_fragment  # noqa: E402
from rag.parsing.layout import (  # noqa: E402
    MAX_FRAGMENT_RATE,
    MIN_AGREEMENT,
    agreement,
    caption_kind,
    fragment_rate,
    hyphenated_words,
    match_captions,
    repair_splits,
    words_to_text,
)

# Elements that may hold a "Table N: ..." / "Figure N: ..." caption; the layout
# model often tags a caption as plain text.
_CAPTION_CATEGORIES = {"FigureCaption", "Caption", "NarrativeText", "Title", "UncategorizedText"}
# Margin (PDF points) added around a layout box before reading the text layer in it
_CLIP_MARGIN = 2.0

# Running heads, page numbers, and formulas: unstructured's hi_res OCR mangles
# equations into meaningless character soup, and Header/Footer are never body
# content -- none of these belong in a retrieval chunk.
_NOISE_CATEGORIES = {"Header", "Footer", "Formula"}
# hi_res frequently shreds rotated/sidebar text (e.g. the arXiv ID watermark)
# into a run of 1-2 char elements; a real word/token is never this short.
_MIN_TEXT_LEN = 3

# A table of contents misclassified as a Table by the layout model (seen on
# survey papers): TOC lines are full of leader-dot runs ("Introduction .... 3")
# which never appear in a real data table. The dots may come through
# space-separated (". . . .") depending on the extraction path, so each dot
# unit allows an optional trailing space. A letter/digit between dots breaks
# the run, so decimals ("4.92 25.8") and initials ("J. R. R.") never match.
_LEADER_DOTS_RE = re.compile(r"(?:\.\s?){4,}")
_TOC_LEADER_FRACTION = 0.05


def _is_toc_like(text: str) -> bool:
    if not text:
        return False
    leader_chars = sum(len(m) for m in _LEADER_DOTS_RE.findall(text))
    return leader_chars / len(text) > _TOC_LEADER_FRACTION


# Bare URLs (e.g. a code-release link inline in a footnote) and numeric
# citation markers (e.g. "[27, 10, 53, 30, 48]" or "[1-3]") are noise for
# retrieval/embedding -- they add tokens without adding meaning. URLs are
# swapped for a placeholder rather than deleted outright so a lead-in phrase
# like "Code available at ..." still reads as a complete sentence.
_URL_RE = re.compile(r"https?://\S+")
_CITATION_RE = re.compile(r"\[\d+(?:\s*[-,]\s*\d+)*\]")
_EXTRA_SPACE_RE = re.compile(r"[ \t]{2,}")


def _clean_text(text: str) -> str:
    text = _URL_RE.sub("<url>", text)
    text = _CITATION_RE.sub("", text)
    text = _EXTRA_SPACE_RE.sub(" ", text)
    return text.strip()


def _first_heading_index(raw_elements: list, page_number: int) -> int | None:
    """Index of the first section-heading-like element on `page_number`.

    Front matter above the first heading (title, author/affiliation block) is
    where the hi_res layout model most often misfires -- e.g. classifying a
    multi-column author/affiliation grid as a Table, then table-structure
    inference shreds it into single-word cells with no real row/column
    structure. Category alone isn't reliable here (an author name can itself
    get tagged "Title"), so this matches on heading-shaped text instead.
    """
    for i, el in enumerate(raw_elements):
        if (el.metadata.page_number or 0) != page_number:
            continue
        text = (el.text or "").strip()
        if HEADING_RE.match(text):
            return i
    return None


# Acknowledgements/References/Bibliography headings aren't numbered, so they
# never match HEADING_RE and never break the running section -- without this,
# the whole citation list rides along as ordinary body text into the final
# chunks. Unlike the front-matter case, unstructured often fuses this heading
# into the same element as the paragraph that follows it (e.g. one element
# reading "Acknowledgements We are grateful to..."), so matching only at the
# very start of an element's text is what makes this reliable.
_BACK_MATTER_RE = re.compile(r"^(acknowledge?ments?|references|bibliography)\b", re.IGNORECASE)


def _first_back_matter_index(raw_elements: list) -> int | None:
    """Index of the first back-matter-heading-like element in the whole document."""
    for i, el in enumerate(raw_elements):
        text = (el.text or "").strip()
        if _BACK_MATTER_RE.match(text):
            return i
    return None


def _pair_captions(raw_elements: list) -> dict[int, tuple[str, int]]:
    """{float index: (caption kind, caption element index)}, matched by position
    on each page (see rag.parsing.layout.match_captions).

    A caption is the authors' own words and free, unlike a VLM description of
    the crop, so every table/figure that has one should get it. Matching by
    position rather than reading order copes with fragments the layout model
    shears off a table landing between it and its caption, and lets a chart
    the layout model called a Table take its "Figure N" caption.
    """
    by_page: dict[int, tuple[list, list]] = {}
    for i, el in enumerate(raw_elements):
        bbox = _bbox_from_coordinates(el.metadata.coordinates)
        if bbox is None:
            continue
        floats, captions = by_page.setdefault(el.metadata.page_number or 0, ([], []))
        if el.category in ("Table", "Image"):
            floats.append((i, el.category, bbox))
        elif el.category in _CAPTION_CATEGORIES and (kind := caption_kind(el.text or "")):
            captions.append((i, kind, bbox))
    pairs: dict[int, tuple[str, int]] = {}
    for floats, captions in by_page.values():
        matched = match_captions([(c, b) for _, c, b in floats], [(k, b) for _, k, b in captions])
        for fi, ci in matched.items():
            pairs[floats[fi][0]] = (captions[ci][1], captions[ci][0])
    return pairs


def _clip(page, bbox: BBox, margin: float = _CLIP_MARGIN):
    w, h = page.rect.width, page.rect.height
    return fitz.Rect(bbox.x1 * w - margin, bbox.y1 * h - margin, bbox.x2 * w + margin, bbox.y2 * h + margin)


def _words_in(pdf, page_number: int, bbox: BBox | None, cache: dict) -> list[tuple[int, tuple]]:
    """(index on the page, word) for the text-layer words whose centre lies in
    `bbox`. Selecting whole words rather than clipping keeps a word at the
    box's edge from being cut."""
    if bbox is None or not 1 <= page_number <= len(pdf):
        return []
    if page_number not in cache:
        cache[page_number] = pdf[page_number - 1].get_text("words")
    rect = _clip(pdf[page_number - 1], bbox)
    return [
        (i, w)
        for i, w in enumerate(cache[page_number])
        if rect.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    ]


def _table_cells(pdf, page_number: int, bbox: BBox | None, cache: dict) -> list[list[str]] | None:
    """The table's grid read from the text layer, first row = header; None when
    there's no text layer there or the grid is too broken to trust."""
    if bbox is None or not 1 <= page_number <= len(pdf):
        return None
    page = pdf[page_number - 1]
    try:
        found = page.find_tables(clip=_clip(page, bbox, margin=4.0), strategy="text").tables
    except Exception:  # a malformed page shouldn't sink the whole paper
        return None
    if not found:
        return None
    table = max(found, key=lambda t: t.row_count * t.col_count)
    rows = table.extract()
    if table.header.external:  # header row sits outside the table's own box
        rows = [table.header.names] + rows
    # find_tables guesses columns from gaps in the text, and sometimes cuts a word
    # in two; mend that, and give up on grids where it can't be mended
    words = {w[4] for _, w in _words_in(pdf, page_number, bbox, cache)}
    rows = repair_splits(rows, words)
    return rows if fragment_rate(rows, words) <= MAX_FRAGMENT_RATE else None


def _bbox_from_coordinates(coordinates) -> BBox | None:
    """Build a relative (0-1) BBox from unstructured's element coordinates.

    unstructured reports coordinates in whatever space `coordinates.system`
    declares -- PixelSpace at the hi_res layout model's internal resolution
    for Table/Image elements, PointSpace at 72 DPI for text -- never
    consistently PDF points. Normalizing by the system's own width/height
    here keeps BBox meaningful regardless of which space a given element
    came from; see BBox's docstring for how callers should use it.
    """
    if coordinates is None:
        return None
    sys_w, sys_h = coordinates.system.width, coordinates.system.height
    points = coordinates.points  # ((x1,y1), (x2,y2), (x3,y3), (x4,y4))
    xs = [p[0] / sys_w for p in points]
    ys = [p[1] / sys_h for p in points]
    return BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))


def _render_region(pdf_path: str | Path, page_number: int, bbox: BBox, out_path: Path) -> None:
    with fitz.open(pdf_path) as doc:
        page = doc[page_number - 1]
        w, h = page.rect.width, page.rect.height
        clip = fitz.Rect(bbox.x1 * w, bbox.y1 * h, bbox.x2 * w, bbox.y2 * h)
        page.get_pixmap(clip=clip, dpi=200).save(out_path)


def parse_pdf(
    pdf_path: str | Path,
    strategy: str = "hi_res",
    image_output_dir: str | Path | None = None,
) -> list[ParsedElement]:
    """Parse a PDF into text/table/figure elements with page + bbox metadata.

    `image_output_dir` is where unstructured writes cropped table/figure images;
    defaults to a temp dir that the caller should move images out of (e.g. into
    the ObjectStore) before it's cleaned up.
    """
    image_output_dir = Path(image_output_dir) if image_output_dir else Path(tempfile.mkdtemp(prefix="rag_pdf_"))
    image_output_dir.mkdir(parents=True, exist_ok=True)

    raw_elements = partition_pdf(
        filename=str(pdf_path),
        strategy=strategy,
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_output_dir=str(image_output_dir),
    )

    with fitz.open(pdf_path) as pdf:
        return _build_elements(raw_elements, pdf, pdf_path, image_output_dir)


def _build_elements(raw_elements: list, pdf, pdf_path: str | Path, image_output_dir: Path) -> list[ParsedElement]:
    page1_heading_index = _first_heading_index(raw_elements, page_number=1)
    back_matter_index = _first_back_matter_index(raw_elements)
    keep_hyphen = hyphenated_words([page.get_text() for page in pdf])
    word_cache: dict[int, list[tuple]] = {}
    used_words: set[tuple[int, int]] = set()  # (page, word index) already given to a text element

    def best_text(el) -> str:
        """The element's text from the PDF text layer when it agrees with what
        unstructured read (fixing lost spaces and line-break hyphens), else
        unstructured's own text (e.g. a scanned page with no text layer).

        Layout boxes can overlap, so each text-layer word goes to the first
        element (in reading order) that takes it; otherwise the overlap would
        appear twice in the chunks."""
        raw = el.text or ""
        page_number = el.metadata.page_number or 0
        words = [
            (i, w)
            for i, w in _words_in(pdf, page_number, _bbox_from_coordinates(el.metadata.coordinates), word_cache)
            if (page_number, i) not in used_words
        ]
        layer = words_to_text([w for _, w in words], keep_hyphen)
        if layer and agreement(layer, raw) >= MIN_AGREEMENT:
            used_words.update((page_number, i) for i, _ in words)
            return layer
        return raw

    def page_elements(page_number: int) -> list[tuple[str, BBox]]:
        return [
            (other.category, b)
            for other in raw_elements
            if (other.metadata.page_number or 0) == page_number
            and (b := _bbox_from_coordinates(other.metadata.coordinates)) is not None
        ]

    def whole_figure(i: int, caption_index: int) -> tuple[BBox, str] | None:
        """Crop the whole figure above a caption, for when the layout model only
        found icons and labels of it (or nothing at all)."""
        page_number = raw_elements[caption_index].metadata.page_number or 0
        caption_bbox = _bbox_from_coordinates(raw_elements[caption_index].metadata.coordinates)
        region = composite_figure_region(caption_bbox, page_elements(page_number)) if caption_bbox else None
        if region is None:
            return None
        path = image_output_dir / f"figure-{page_number}-{i}-full.jpg"
        _render_region(pdf_path, page_number, region, path)
        return region, str(path)

    # Pre-pass: attach PDF-native captions to table/figure floats. This can't
    # happen inside the main loop -- a table's caption sits *above* it in
    # reading order, so the loop would have already emitted it as a text
    # element by the time it reaches the table.
    captions: dict[int, tuple[str, str]] = {}  # float element index -> (kind, caption text)
    consumed_caption_indices: set[int] = set()
    regions: dict[int, tuple[BBox, str]] = {}  # float index -> whole-figure bbox + crop
    for i, (kind, j) in _pair_captions(raw_elements).items():
        el = raw_elements[i]
        if kind == "Figure" and el.category == "Image" and is_fragment(_bbox_from_coordinates(el.metadata.coordinates)):
            # The layout model split a composite figure into icons and labels;
            # crop the whole figure from the page instead of passing one icon off as it.
            region = whole_figure(i, j)
            if region is None:
                continue  # no usable figure; the caption stays in the text
            regions[i] = region
        captions[i] = (kind, best_text(raw_elements[j]).strip())
        consumed_caption_indices.add(j)

    # A "Figure N" caption no float claimed: the layout model missed the figure,
    # or found only pieces of it. Crop whatever sits above the caption.
    orphan_figures: list[ParsedElement] = []
    for j, el in enumerate(raw_elements):
        if j in consumed_caption_indices or el.category not in _CAPTION_CATEGORIES:
            continue
        if caption_kind(el.text or "") != "Figure":
            continue
        if back_matter_index is not None and j >= back_matter_index:
            continue
        region = whole_figure(j, j)
        if region is None:
            continue
        consumed_caption_indices.add(j)
        orphan_figures.append(
            ParsedElement(
                modality="figure",
                page_number=el.metadata.page_number or 0,
                bbox=region[0],
                text=best_text(el).strip(),
                image_path=region[1],
            )
        )

    elements: list[ParsedElement] = []
    for i, el in enumerate(raw_elements):
        if i in consumed_caption_indices:
            continue

        category = el.category
        page_number = el.metadata.page_number or 0
        bbox = _bbox_from_coordinates(el.metadata.coordinates)
        kind, caption = captions.get(i, (None, None))
        if category == "Table" and kind == "Figure":
            category = "Image"  # a chart the layout model took for a table
        elif category == "Image" and kind == "Table":
            category = "Table"  # a table the layout model took for an image

        if page_number == 1 and page1_heading_index is not None and i < page1_heading_index:
            # front matter above the first heading (title, author/affiliation
            # block) -- Document.title already comes from source metadata
            # (ArxivPaper.title), not from this parse, so none of it is
            # chunk-worthy regardless of category (Table misclassification,
            # author names tagged Title, the paper's own title, ...)
            continue

        if back_matter_index is not None and i >= back_matter_index:
            # acknowledgements/references/bibliography onward -- not
            # retrieval-worthy content, and citation entries have no bbox/page
            # structure worth preserving anyway
            continue

        if category == "Table":
            if _is_toc_like(el.text or ""):
                # a table of contents, not a data table -- the sections it
                # lists are already chunked as text, so this is pure noise
                continue
            elements.append(
                ParsedElement(
                    modality="table",
                    page_number=page_number,
                    bbox=bbox,
                    text=el.text,
                    html=getattr(el.metadata, "text_as_html", None),
                    cells=_table_cells(pdf, page_number, bbox, word_cache),
                    caption=caption,
                    # cropped table image (extract_image_block_types includes
                    # "Table") -- shown to the LLM next to the grid, and the VLM's
                    # input when the table has no caption
                    image_path=getattr(el.metadata, "image_path", None),
                )
            )
        elif category == "Image":
            image_path = getattr(el.metadata, "image_path", None)
            if i in regions:
                bbox, image_path = regions[i]
            if image_path is None:
                continue
            # empty caption -> the figure is skipped at ingestion
            elements.append(
                ParsedElement(
                    modality="figure",
                    page_number=page_number,
                    bbox=bbox,
                    text=caption or "",
                    image_path=image_path,
                )
            )
        else:
            if category in _NOISE_CATEGORIES:
                continue
            text = _clean_text(best_text(el))
            if len(text) < _MIN_TEXT_LEN:
                continue
            elements.append(
                ParsedElement(
                    modality="text",
                    page_number=page_number,
                    bbox=bbox,
                    text=text,
                    category=category,
                )
            )

    return elements + orphan_figures
