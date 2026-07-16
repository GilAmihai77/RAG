"""Discover LLM-related Hugging Face model cards.

Ported from notebooks/get_HF_data.ipynb. HF model cards are text-only (no PDFs,
tables, or figures to extract), so this feeds straight into the text chunking
path in rag.parsing rather than through rag.parsing.pdf_parser.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime

from huggingface_hub import HfApi, ModelCard
from huggingface_hub.utils import HfHubHTTPError

KEYWORDS = ["llm", "large language model", "small language model", "slm", "vlm", "transformer", "rag", "chat"]

_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"http[s]?://\S+")
_ARXIV_ID_RE = re.compile(r"arxiv[:\s]?(\d{4}\.\d{5})", re.I)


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
    retrieval_text: str = field(init=False)

    def __post_init__(self):
        self.retrieval_text = " ".join(
            part for part in [self.title, self.description, self.intended_use, self.limitations] if part
        )


def _contains_keyword(text: str) -> bool:
    text = (text or "").lower()
    return any(k in text for k in KEYWORDS)


def _clean_text(text: str) -> str:
    if not text:
        return ""
    text = _LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub("", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _extract_arxiv_id(text: str) -> str | None:
    match = _ARXIV_ID_RE.search(text or "")
    return match.group(1) if match else None


def _is_llm_model(model) -> bool:
    if _contains_keyword(model.modelId) or any(_contains_keyword(t) for t in model.tags or []):
        return True
    card = model.cardData or {}
    fields = [card.get("description", ""), card.get("intended_use", ""), card.get("limitations", ""), card.get("training_data", "")]
    return any(_contains_keyword(f) for f in fields)


def discover_models(
    cutoff_date: datetime,
    min_downloads: int = 10,
    limit: int = 10000,
) -> list[HFModelCard]:
    api = HfApi()
    try:
        models = list(api.list_models(full=True, sort="lastModified", direction=-1, limit=limit))
    except HfHubHTTPError as e:
        raise RuntimeError(f"HF API error: {e}") from e

    results: list[HFModelCard] = []
    for m in models:
        created = m.created_at.replace(tzinfo=None) if m.created_at else None
        if not created or created < cutoff_date:
            continue
        if m.downloads is not None and m.downloads < min_downloads:
            continue
        if not _is_llm_model(m):
            continue

        card = m.cardData or {}
        readme_text = ""
        try:
            readme_text = ModelCard.load(m.modelId).text
        except Exception:
            pass

        description = _clean_text(card.get("description", "") or readme_text[:500])
        results.append(
            HFModelCard(
                hf_id=m.modelId,
                title=card.get("model_name", m.modelId),
                tags=m.tags or [],
                downloads=m.downloads or 0,
                likes=m.likes or 0,
                # HF auto-tags a repo with "arxiv:XXXX.XXXXX" whenever its README links an
                # arXiv paper -- cardData.paper/citation are rarely filled in, so check tags too.
                paper_arxiv_id=_extract_arxiv_id(f"{card.get('paper', '')} {card.get('citation', '')} {' '.join(m.tags or [])}"),
                description=description,
                intended_use=_clean_text(card.get("intended_use", "")),
                limitations=_clean_text(card.get("limitations", "")),
                training_summary=_clean_text(card.get("training_data", "")),
                created_at=created,
                last_modified=m.lastModified,
            )
        )
    return results
