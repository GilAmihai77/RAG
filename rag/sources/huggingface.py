"""Discover LLM-related Hugging Face model cards.

Ported from notebooks/get_HF_data.ipynb. HF model cards are text-only (no PDFs,
tables, or figures to extract), so this feeds straight into the text chunking
path in rag.parsing rather than through rag.parsing.pdf_parser.

Cleaning philosophy mirrors the table-embedding change in rag.parsing.tables:
embed the card's semantic content (task, tags, base model, datasets, cleaned
prose) and keep markup/plumbing noise out of the vector space.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime

from huggingface_hub import HfApi, ModelCard
from huggingface_hub.utils import HfHubHTTPError

KEYWORDS = ["llm", "large language model", "small language model", "slm", "vlm", "transformer", "rag", "chat"]

# --- README cleaning -------------------------------------------------------
# Order matters: HTML comments and image/badge markup must be stripped before
# link unwrapping (a badge is a link wrapping an image), and truncation runs
# only after cleaning so a slice can never cut a URL or word in half.
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"http[s]?://\S+")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s*", re.M)
_HRULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$", re.M)
_EMPHASIS_RE = re.compile(r"[*_`]+")
# Emoji / dingbat / arrow blocks only -- never letters, so multilingual cards
# are unaffected.
_EMOJI_RE = re.compile(r"[←-⯿⸀-⹿️\U0001F000-\U0001FAFF]")

_ARXIV_ID_RE = re.compile(r"arxiv[:\s]?(\d{4}\.\d{4,5})", re.I)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# README section headings worth extracting as structured fields -- HF's
# cardData almost never carries intended_use/limitations/training_data as
# YAML keys; that content lives in the README body under (loosely) standard
# headings.
_SECTION_PATTERNS: dict[str, re.Pattern] = {
    "intended_use": re.compile(r"intended use|^uses\b|use case|how to use", re.I),
    "limitations": re.compile(r"limitation|bias|risk|out-of-scope", re.I),
    "training_summary": re.compile(r"training|fine-?tun|dataset|evaluation", re.I),
}
_MD_HEADING_LINE_RE = re.compile(r"^(#{1,4}\s+.+)$", re.M)

# Tags that describe packaging/serving plumbing, not what the model *is* --
# they'd add tokens to the embedding without adding meaning.
_TAG_DROP_EXACT = {
    "safetensors", "transformers", "pytorch", "tf", "jax", "rust", "gguf", "onnx",
    "tensorboard", "endpoints_compatible", "custom_code", "compressed-tensors",
    "autotrain_compatible", "text-generation-inference", "vllm",
}
_TAG_DROP_PREFIXES = ("base_model:", "license:", "dataset:", "arxiv:", "region:", "doi:")

# Below this many chars of cleaned prose, a description is boilerplate/junk
# ("Now archived - See"); the metadata header alone carries the retrieval
# signal, and a card with no semantic tags either is skipped outright.
_MIN_DESCRIPTION_CHARS = 40
_MAX_DESCRIPTION_CHARS = 800
_MAX_SECTION_CHARS = 1200


@dataclass
class HFModelCard:
    hf_id: str
    title: str
    tags: list[str]
    downloads: int
    likes: int
    paper_arxiv_id: str | None
    description: str
    intended_use: str
    limitations: str
    training_summary: str
    created_at: datetime | None
    last_modified: datetime | None
    pipeline_tag: str | None = None
    base_model: str | None = None
    datasets: list[str] = field(default_factory=list)
    retrieval_text: str = field(init=False)

    def __post_init__(self):
        # Metadata header first: task/tags/base-model/datasets are the
        # strongest retrieval signals a card has (and for junk-prose cards,
        # the only ones). Prose follows, already cleaned + sentence-truncated.
        parts = [self.hf_id]
        if self.pipeline_tag:
            parts.append(f"task: {self.pipeline_tag}")
        semantic = semantic_tags(self.tags)
        if semantic:
            parts.append("tags: " + ", ".join(semantic[:20]))
        if self.base_model:
            parts.append(f"base model: {self.base_model}")
        if self.datasets:
            parts.append("datasets: " + ", ".join(self.datasets[:5]))
        header = " | ".join(parts)
        self.retrieval_text = f"{header}\n{self.description}" if self.description else header


def _contains_keyword(text: str) -> bool:
    text = (text or "").lower()
    return any(k in text for k in KEYWORDS)


def _clean_text(text: str) -> str:
    if not text:
        return ""
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _IMAGE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _HRULE_RE.sub(" ", text)
    text = _EMPHASIS_RE.sub("", text)
    text = _EMOJI_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _truncate_sentences(text: str, max_chars: int) -> str:
    """Cut at a sentence boundary; fall back to the last word boundary when a
    single 'sentence' (e.g. an all-bullets card) exceeds the budget."""
    if len(text) <= max_chars:
        return text
    kept: list[str] = []
    total = 0
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if kept and total + len(sentence) > max_chars:
            break
        kept.append(sentence)
        total += len(sentence) + 1
    out = " ".join(kept)
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0]
    return out.strip()


def _extract_sections(readme: str) -> dict[str, str]:
    """Pull intended-use/limitations/training sections out of the README body
    by heading. First matching heading per field wins."""
    if not readme:
        return {}
    parts = _MD_HEADING_LINE_RE.split(readme)
    # parts = [preamble, heading, body, heading, body, ...]
    sections: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        heading = parts[i].lstrip("#").strip()
        body = _clean_text(parts[i + 1])
        if len(body) < _MIN_DESCRIPTION_CHARS:
            continue
        for key, pattern in _SECTION_PATTERNS.items():
            if key not in sections and pattern.search(heading):
                sections[key] = _truncate_sentences(body, _MAX_SECTION_CHARS)
    return sections


def semantic_tags(tags: list[str]) -> list[str]:
    """Tags that say what the model is (task/domain/architecture), with
    packaging/serving plumbing dropped."""
    return [
        t for t in tags
        if t.lower() not in _TAG_DROP_EXACT and not t.lower().startswith(_TAG_DROP_PREFIXES)
    ]


def _extract_arxiv_id(text: str) -> str | None:
    match = _ARXIV_ID_RE.search(text or "")
    return match.group(1) if match else None


def _is_llm_model(model) -> bool:
    if _contains_keyword(model.modelId) or any(_contains_keyword(t) for t in model.tags or []):
        return True
    card = model.cardData or {}
    fields = [card.get("description", ""), card.get("intended_use", ""), card.get("limitations", ""), card.get("training_data", "")]
    return any(_contains_keyword(f) for f in fields)


def _as_list(value) -> list[str]:
    if not value:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def discover_models(
    cutoff_date: datetime,
    min_downloads: int = 10,
    limit: int = 50,
    max_scan: int = 5000,
    skip_ids: set[str] | None = None,
) -> list[HFModelCard]:
    """Scan the HF hub (most recently modified first) until `limit` cards pass
    all filters.

    `limit` counts cards the caller will actually ingest, not raw hub entries --
    the filters (date, downloads, LLM keywords, junk floor) reject the vast
    majority of hub listings, so the scan is lazy and `max_scan` caps how many
    raw entries it may consume. `skip_ids` (bare hf ids, e.g. "org/model") are
    already-ingested cards, dropped before counting toward `limit` -- so a
    re-run with an overlapping --since window still finds `limit` new cards.
    """
    api = HfApi()
    # cardData=True is required on top of full=True -- without it the list
    # endpoint omits card metadata entirely and every card parses as {}
    # (no base_model/datasets/pipeline_tag, title falls back to repo id).
    models = api.list_models(full=True, cardData=True, sort="lastModified", direction=-1, limit=max_scan)

    results: list[HFModelCard] = []
    try:
        for m in models:
            if len(results) >= limit:
                break
            created = m.created_at.replace(tzinfo=None) if m.created_at else None
            if not created or created < cutoff_date:
                continue
            if m.downloads is not None and m.downloads < min_downloads:
                continue
            if skip_ids and m.modelId in skip_ids:
                continue
            if not _is_llm_model(m):
                continue

            card = m.cardData or {}
            readme_text = ""
            try:
                readme_text = ModelCard.load(m.modelId).text
            except Exception:
                pass

            description = _clean_text(card.get("description", "") or readme_text)
            if len(description) < _MIN_DESCRIPTION_CHARS:
                description = ""
            description = _truncate_sentences(description, _MAX_DESCRIPTION_CHARS)
            sections = _extract_sections(readme_text)

            tags = m.tags or []
            if not description and not semantic_tags(tags):
                # nothing semantic to embed at all -- prefer losing the card to
                # embedding markup noise (same policy as caption-less tables)
                continue

            base_models = _as_list(card.get("base_model"))
            results.append(
                HFModelCard(
                    hf_id=m.modelId,
                    title=card.get("model_name", m.modelId),
                    tags=tags,
                    downloads=m.downloads or 0,
                    likes=m.likes or 0,
                    # HF auto-tags a repo with "arxiv:XXXX.XXXXX" whenever its README links an
                    # arXiv paper -- cardData.paper/citation are rarely filled in, so check tags too.
                    paper_arxiv_id=_extract_arxiv_id(f"{card.get('paper', '')} {card.get('citation', '')} {' '.join(tags)}"),
                    description=description,
                    intended_use=sections.get("intended_use", "") or _clean_text(card.get("intended_use", "")),
                    limitations=sections.get("limitations", "") or _clean_text(card.get("limitations", "")),
                    training_summary=sections.get("training_summary", "") or _clean_text(card.get("training_data", "")),
                    created_at=created,
                    last_modified=m.lastModified,
                    pipeline_tag=card.get("pipeline_tag") or getattr(m, "pipeline_tag", None),
                    base_model=base_models[0] if base_models else None,
                    datasets=_as_list(card.get("datasets")),
                )
            )
    except HfHubHTTPError as e:
        # list_models is a lazy generator, so HTTP errors surface here during
        # iteration, not at the call above
        raise RuntimeError(f"HF API error: {e}") from e
    return results
