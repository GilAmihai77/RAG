"""Recovering a whole figure when the layout model only found its icons."""
import pytest

from rag.parsing.elements import BBox
from rag.parsing.figures import composite_figure_region, is_fragment

ICON = ("Image", BBox(0.2, 0.40, 0.23, 0.42))
CAPTION = BBox(0.1, 0.6, 0.9, 0.65)


def test_only_icon_sized_images_are_fragments():
    assert is_fragment(ICON[1])
    assert not is_fragment(BBox(0.1, 0.1, 0.5, 0.3))
    assert not is_fragment(None)


def test_region_stops_at_body_text_but_not_at_labels_inside_the_figure():
    body = ("NarrativeText", BBox(0.1, 0.1, 0.9, 0.3))
    label = ("NarrativeText", BBox(0.5, 0.45, 0.8, 0.5))
    region = composite_figure_region(CAPTION, [body, ICON, label])
    assert (region.y1, region.y2) == (0.3, 0.6)


def test_region_widens_past_a_narrow_caption():
    icons = [("Image", BBox(x, 0.4, x + 0.03, 0.42)) for x in (0.5, 0.55, 0.62, 0.69)]
    region = composite_figure_region(BBox(0.1, 0.6, 0.5, 0.62), icons)
    assert region.x2 == pytest.approx(0.75)


def test_no_region_when_the_figure_is_below_its_caption():
    assert composite_figure_region(BBox(0.1, 0.2, 0.9, 0.25), [ICON]) is None
