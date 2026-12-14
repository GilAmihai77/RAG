from datetime import datetime
from types import SimpleNamespace

import pytest

from rag.sources import huggingface as hf


def _model(id, task=None, tags=(), downloads=5000):
    return SimpleNamespace(
        id=id, modelId=id, pipeline_tag=task, tags=list(tags), downloads=downloads, likes=0,
        cardData={"description": "A model card description that is long enough to keep."},
        created_at=datetime(2026, 1, 1), lastModified=None,
    )


@pytest.mark.parametrize("model, expected", [
    (_model("Qwen/Qwen3-8B", "text-generation"), "llm"),
    (_model("Qwen/Qwen3-Embedding-8B", "feature-extraction"), "embedding"),
    (_model("BAAI/bge-base-en-v1.5", "feature-extraction", ["mteb"]), "embedding"),
    (_model("BAAI/bge-m3", "sentence-similarity"), "embedding"),
    (_model("Qwen/Qwen3-Reranker-8B", "text-ranking"), "reranker"),
    (_model("BAAI/bge-reranker-v2-m3", "text-classification"), "reranker"),
    (_model("microsoft/wavlm-large", "feature-extraction", ["transformers"]), None),
    (_model("ProsusAI/finbert", "text-classification", ["sentence-transformers"]), None),
    (_model("ResembleAI/chatterbox", "text-to-speech"), None),
    (_model("a/my-chat-model"), "llm"),
    (_model("a/dragon-storage", tags=["transformers", "vllm"]), None),
])
def test_model_type(model, expected):
    assert hf.model_type(model) == expected


def _discover(monkeypatch, models, limit):
    monkeypatch.setattr(hf, "HfApi", lambda: SimpleNamespace(list_models=lambda **kw: iter(models)))
    monkeypatch.setattr(hf.ModelCard, "load", lambda id: SimpleNamespace(text=""))
    return [c.hf_id for c in hf.discover_models(datetime(2025, 1, 1), limit=limit)]


def test_limit_is_split_by_type(monkeypatch):
    models = [_model(f"org{i}/llm", "text-generation") for i in range(5)]
    models += [_model(f"org{i}/embed", "sentence-similarity") for i in range(3)] + [_model("x/rerank", "text-ranking")]
    assert _discover(monkeypatch, models, 4) == ["org0/llm", "org1/llm", "org0/embed", "x/rerank"]


def test_copies_prolific_authors_and_unpopular_models_are_skipped(monkeypatch):
    models = [_model("a/m1-GGUF", "text-generation")] + [_model(f"a/m{i}", "text-generation") for i in range(1, 5)]
    # the cap is per type, so "a" can still add an embedding model
    models += [_model("a/embed", "sentence-similarity"), _model("b/m", "text-generation", downloads=10)]
    assert _discover(monkeypatch, models, 8) == ["a/m1", "a/m2", "a/embed"]
