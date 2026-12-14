"""Which tables get a VLM summary, and what happens when it fails."""
import pytest

from rag.captioning import vlm_caption
from rag.pipeline.ingest import _table_text

TABLE = {"columns": ["Agent", "Runs"], "rows": [["A", "31"]]}


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "t.jpg"
    path.write_bytes(b"img")
    return str(path)


def test_uncaptioned_table_is_summarized(monkeypatch, image):
    monkeypatch.setattr(vlm_caption, "caption_table", lambda _: "Evaluator runs per agent.")
    text, caption = _table_text(None, TABLE, image, "p1")
    assert text == "Evaluator runs per agent.\nColumns: Agent, Runs\nRows: A"
    assert caption == "(Auto-generated description) Evaluator runs per agent."


def test_captioned_table_makes_no_model_call(monkeypatch, image):
    monkeypatch.setattr(vlm_caption, "caption_table", lambda _: pytest.fail("called the VLM"))
    assert _table_text("Table 1: Runs", TABLE, image, "p1")[1] == "Table 1: Runs"


def test_failed_summary_falls_back_to_headers(monkeypatch, image):
    def fail(_):
        raise RuntimeError("402")

    monkeypatch.setattr(vlm_caption, "caption_table", fail)
    assert _table_text(None, TABLE, image, "p1") == ("Columns: Agent, Runs\nRows: A", None)
