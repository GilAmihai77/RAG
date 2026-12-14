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

# Caption prefixes: "Figure 2", "Fig. 3", "FIG 4", "Image 2", "Figure S1",
# "Fig. A.2" (appendix/supplementary ids), "TABLE II" (IEEE roman numerals).
# Still anchored to the element start and requiring a number, so a body
# paragraph mentioning "in Figure 3" or starting "Image quality..." never
# matches. This matters more now that a PDF-native caption is the only way a
# figure gets ingested (no VLM fallback -- see rag.pipeline.ingest).
_CAPTION_RES = {
    # "Image N" needs a delimiter after it: "Image 1 shows an ancient..." is
    # text inside a figure, not a caption
    "Figure": re.compile(
        r"^(?:fig(?:ure)?\.?\s*(?:[A-Z]\.?)?(?:\d+|[IVXLC]+\b)|image\s*(?:[A-Z]\.?)?(?:\d+|[IVXLC]+)\s*[:.|])",
        re.IGNORECASE,
    ),
    "Table": re.compile(r"^tab(?:le)?\.?\s*(?:[A-Z]\.?)?(?:\d+|[IVXLC]+\b)", re.IGNORECASE),
}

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


# How many elements away from a float to look for its caption. Immediate
# adjacency isn't enough: hi_res sometimes shears fragments off a table (e.g.
# column headers as standalone UncategorizedText elements) that land between
# the caption and the Table element in reading order.
_CAPTION_SEARCH_WINDOW = 5


def _adjacent_caption(raw_elements: list, index: int, page_number: int, kind: str) -> tuple[str, int] | None:
    """Look near a float element for a PDF-native caption like
    "Figure 2: ..." / "Table 3: ...".

    Academic convention puts figure captions below the figure and table
    captions above the table, so the preferred direction depends on `kind`
    ("Figure" or "Table") -- but both sides are tried, since layouts vary.
    The caption itself is frequently misclassified by the layout model (e.g.
    a table caption tagged NarrativeText), so category alone can't be
    trusted; requiring the kind-specific "<kind> N" prefix is what keeps a
    plain body paragraph ("In Table 3 rows (A), ...") from being swallowed as
    a caption. The scan in each direction stops at a page change or another
    Table/Image, so a caption is never stolen across a neighboring float.
    When a caption is found it's ground truth (the authors' own words) and
    free, unlike a VLM re-describing the cropped image -- so prefer it over
    calling out to caption_figure() when we can find one.
    """
    caption_re = _CAPTION_RES[kind]
    before = range(index - 1, max(index - 1 - _CAPTION_SEARCH_WINDOW, -1), -1)
    after = range(index + 1, min(index + 1 + _CAPTION_SEARCH_WINDOW, len(raw_elements)))
    directions = (after, before) if kind == "Figure" else (before, after)
    for direction in directions:
        for j in direction:
            el = raw_elements[j]
            if (el.metadata.page_number or 0) != page_number:
                break
            if el.category in ("Table", "Image"):
                break
            if el.category not in ("FigureCaption", "Caption", "NarrativeText"):
                continue
            text = (el.text or "").strip()
            if caption_re.match(text):
                return text, j
    return None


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

    page1_heading_index = _first_heading_index(raw_elements, page_number=1)
    back_matter_index = _first_back_matter_index(raw_elements)

    # Pre-pass: attach PDF-native captions to table/figure floats. This can't
    # happen inside the main loop -- a table's caption sits *above* it in
    # reading order, so the loop would have already emitted it as a text
    # element by the time it reaches the table.
    captions: dict[int, str] = {}  # float element index -> caption text
    consumed_caption_indices: set[int] = set()
    regions: dict[int, tuple[BBox, str]] = {}  # fragment index -> whole-figure bbox + crop
    for i, el in enumerate(raw_elements):
        if el.category not in ("Table", "Image"):
            continue
        kind = "Table" if el.category == "Table" else "Figure"
        found = _adjacent_caption(raw_elements, i, el.metadata.page_number or 0, kind)
        if found is not None and found[1] not in consumed_caption_indices:
            if kind == "Figure" and is_fragment(_bbox_from_coordinates(el.metadata.coordinates)):
                # The layout model split a composite figure into icons and
                # labels; crop the whole figure from the page instead of
                # passing one icon off as it.
                page_number = el.metadata.page_number or 0
                caption_bbox = _bbox_from_coordinates(raw_elements[found[1]].metadata.coordinates)
                page_elements = [
                    (other.category, b)
                    for other in raw_elements
                    if (other.metadata.page_number or 0) == page_number
                    and (b := _bbox_from_coordinates(other.metadata.coordinates)) is not None
                ]
                region = composite_figure_region(caption_bbox, page_elements) if caption_bbox else None
                if region is None:
                    continue  # no usable figure; the caption stays in the text
                path = image_output_dir / f"figure-{page_number}-{i}-full.jpg"
                _render_region(pdf_path, page_number, region, path)
                regions[i] = (region, str(path))
            captions[i] = found[0]
            consumed_caption_indices.add(found[1])

    elements: list[ParsedElement] = []
    for i, el in enumerate(raw_elements):
        if i in consumed_caption_indices:
            continue

        category = el.category
        page_number = el.metadata.page_number or 0
        bbox = _bbox_from_coordinates(el.metadata.coordinates)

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
                    caption=captions.get(i),
                    # cropped table image (extract_image_block_types includes
                    # "Table") -- used as VLM input when the table has no
                    # caption and no parseable headers to embed
                    image_path=getattr(el.metadata, "image_path", None),
                )
            )
        elif category == "Image":
            image_path = getattr(el.metadata, "image_path", None)
            if i in regions:
                bbox, image_path = regions[i]
            if image_path is None:
                continue
            # empty caption -> filled in later by rag.captioning.vlm_caption
            caption_text = captions.get(i, "")
            elements.append(
                ParsedElement(
                    modality="figure",
                    page_number=page_number,
                    bbox=bbox,
                    text=caption_text,
                    image_path=image_path,
                )
            )
        else:
            if category in _NOISE_CATEGORIES:
                continue
            text = _clean_text(el.text or "")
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

    return elements
