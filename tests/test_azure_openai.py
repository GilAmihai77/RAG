"""Live checks for the Azure OpenAI backend (LLM_PROVIDER=azure).

These call the real deployment, so they are skipped unless AZURE_OPENAI_ENDPOINT
and AZURE_OPENAI_API_KEY are set. A run costs a fraction of a cent.
"""
import base64

import pytest

from rag.config import get_settings
from rag.generation import _generate_azure

_settings = get_settings()

pytestmark = pytest.mark.skipif(
    not (_settings.azure_openai_endpoint and _settings.azure_openai_api_key),
    reason="AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY not set",
)

# 64x64 solid red PNG -- inlined so the test needs no image library
_RED_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAUElEQVR42u3PQREAAAQAMGTQP5kwUni42xos"
    "pzs+q3hOQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4N4CQ5MBhMgt2OkA"
    "AAAASUVORK5CYII="
)


def test_azure_answers_a_question():
    text = _generate_azure([("text", "Question: reply with exactly the word OK")])

    assert "OK" in text.upper()


def test_azure_reads_figure_images():
    # Figure crops go into the prompt as images, so a deployment that ignored
    # them would still answer plausibly from the caption alone. Ask for
    # something that is only in the pixels.
    parts = [
        ("text", "[1] (figure | test doc) A solid color swatch."),
        ("image", _RED_PNG, "image/png"),
        ("text", "Question: what single color fills the image in block [1]? Answer with one word."),
    ]

    assert "RED" in _generate_azure(parts).upper()
