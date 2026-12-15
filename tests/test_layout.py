"""Text-layer reading, caption pairing, text-layer table grids and headings."""
from rag.parsing.elements import HEADING_RE, BBox, ParsedElement
from rag.parsing.layout import (
    agreement,
    caption_kind,
    fragment_rate,
    match_captions,
    repair_splits,
    words_to_text,
)
from rag.parsing.tables import grid_to_json, table_to_json
from rag.pipeline.chunking import TextChunk, coverage


def _words(*lines: str) -> list[tuple]:
    """PyMuPDF-style word tuples, one block, one entry per line."""
    out = []
    for line_no, line in enumerate(lines):
        for word_no, word in enumerate(line.split()):
            out.append((0, 0, 0, 0, word, 0, line_no, word_no))
    return out


# -- captions ---------------------------------------------------------------


def test_caption_kinds():
    assert caption_kind("Table 1: Results on S2D") == "Table"
    assert caption_kind("Table 1 A software task and a task") == "Table"
    assert caption_kind("TABLE II. Top-1 accuracy") == "Table"
    assert caption_kind("Figure 3: The pipeline") == "Figure"
    assert caption_kind("Fig. S2 Second campaign") == "Figure"


def test_sentences_that_mention_a_table_are_not_captions():
    assert caption_kind("Table 2 gives the leaderboard, ranked by rate") is None
    assert caption_kind("In Table 3 rows (A), we see") is None
    assert caption_kind("Figure 4 shows the result") is None


# -- text layer -------------------------------------------------------------


def test_line_break_hyphens_are_joined():
    assert words_to_text(_words("the exem-", "plars are")) == "the exemplars are"


def test_compounds_used_elsewhere_keep_their_hyphen():
    assert words_to_text(_words("an agent-", "planned batch."), keep_hyphen={"agent-planned"}) == "an agent-planned batch."


def test_hyphen_before_a_capital_is_kept():
    # "GPT-" + "4o" on the next line isn't a syllable split worth guessing at
    assert words_to_text(_words("the Sonnet-", "Haiku pair")) == "the Sonnet- Haiku pair"


def test_words_keep_their_spaces_and_order():
    words = _words("fold at a time,", "from F0")
    assert words_to_text(list(reversed(words))) == "fold at a time, from F0"


def test_agreement_ignores_spacing():
    assert agreement("fold at a time, from F0", "foldatatime,fromF0") == 1.0
    assert agreement("completely different text", "foldatatime") < 0.5
    assert agreement("", "x") == 0.0


# -- caption pairing --------------------------------------------------------


def test_each_float_gets_its_closest_caption():
    floats = [("Table", BBox(0.1, 0.20, 0.9, 0.40)), ("Image", BBox(0.1, 0.55, 0.9, 0.75))]
    captions = [("Table", BBox(0.1, 0.15, 0.9, 0.19)), ("Figure", BBox(0.1, 0.76, 0.9, 0.80))]
    assert match_captions(floats, captions) == {0: 0, 1: 1}


def test_a_chart_called_a_table_takes_its_figure_caption():
    floats = [("Table", BBox(0.1, 0.20, 0.9, 0.40))]
    captions = [("Figure", BBox(0.1, 0.41, 0.9, 0.45))]
    assert match_captions(floats, captions) == {0: 0}


def test_a_caption_is_used_once():
    floats = [("Table", BBox(0.1, 0.20, 0.9, 0.30)), ("Table", BBox(0.1, 0.31, 0.9, 0.40))]
    captions = [("Table", BBox(0.1, 0.15, 0.9, 0.19))]
    assert match_captions(floats, captions) == {0: 0}


def test_distant_or_other_column_captions_are_ignored():
    floats = [("Table", BBox(0.1, 0.20, 0.45, 0.30))]
    far = ("Table", BBox(0.1, 0.60, 0.45, 0.65))
    other_column = ("Table", BBox(0.55, 0.15, 0.9, 0.19))
    assert match_captions(floats, [far, other_column]) == {}


def test_table_captions_prefer_the_table_below_them():
    # caption between two tables: it belongs to the one below
    floats = [("Table", BBox(0.1, 0.10, 0.9, 0.29)), ("Table", BBox(0.1, 0.35, 0.9, 0.5))]
    captions = [("Table", BBox(0.1, 0.30, 0.9, 0.34))]
    assert match_captions(floats, captions) == {1: 0}


# -- text-layer table grids -------------------------------------------------


def test_grid_drops_empty_rows_and_columns_and_cleans_cells():
    cells = [
        ["Agent", "", "Mean"],
        ["", "", ""],
        ["gpt-6-2-astra", None, "+0.5"],
        ["Opus 5.5", "", "−3.3"],
        ["Grok\n4.7", "", "−2.5"],
    ]
    assert grid_to_json(cells) == {
        "columns": ["Agent", "Mean"],
        "rows": [["gpt-6-2-astra", "+0.5"], ["Opus 5.5", "-3.3"], ["Grok 4.7", "-2.5"]],
    }


def test_a_mostly_empty_grid_is_not_a_table():
    cells = [["a", "", "", ""], ["", "b", "", ""], ["", "", "c", ""], ["", "", "", "d"]]
    assert grid_to_json(cells) is None
    assert grid_to_json([["only one row", "x"]]) is None


def test_words_cut_by_a_column_boundary_are_mended():
    words = {"improve", "a", "held-out", "metric", "Median", "per", "trial"}
    rows = [["improve a held-o", "ut metric"], ["M", "edian pe", "r trial"]]
    fixed = repair_splits(rows, words)
    assert fixed == [["improve a held-out", "metric"], ["Median", "per", "trial"]]
    assert fragment_rate(rows, words) > 0.3
    assert fragment_rate(fixed, words) == 0.0


def test_whole_words_are_left_alone():
    words = {"Opus", "5.5", "-24.3"}
    assert repair_splits([["Opus 5.5", "-24.3"]], words) == [["Opus 5.5", "-24.3"]]


def test_table_to_json_prefers_the_text_layer_grid():
    el = ParsedElement(
        modality="table",
        page_number=1,
        bbox=None,
        text="405",
        html="<table><tr><th>Mean</th></tr><tr><td>405</td></tr></table>",
        cells=[["Agent", "Mean"], ["gpt-6-2-astra", "+0.5"]],
    )
    assert table_to_json(el)["rows"] == [["gpt-6-2-astra", "+0.5"]]
    el.cells = [["a", ""], ["", ""]]  # unusable grid: OCR HTML instead
    assert table_to_json(el)["rows"] == [["405"]]


# -- headings and abstract --------------------------------------------------


def test_ieee_roman_numeral_headings():
    assert HEADING_RE.match("I. INTRODUCTION")
    assert HEADING_RE.match("IV. Experimental Results")
    assert not HEADING_RE.match("In this paper we")


def test_abstract_coverage():
    abstract = "We present a benchmark of twenty nine long horizon research tasks for agents."
    assert coverage(abstract, [TextChunk(text="Intro. " + abstract, page_number=1, section_title=None)]) == 1.0
    assert coverage(abstract, [TextChunk(text="Something else entirely.", page_number=1, section_title=None)]) == 0.0
    assert coverage(abstract, []) == 0.0
