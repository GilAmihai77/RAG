"""Answer generation: the final RAG stage (question + retrieved context -> LLM).

The answering model is a vision-language model, so context is
assembled multimodally (rag.retrieval.context.build_context with images):

- text chunk   -> its text
- table chunk  -> caption + full markdown grid + the cropped table image
- figure chunk -> PDF-native caption + the cropped image itself

Three interchangeable backends behind one `answer()` call, selected by
Settings.llm_provider:

- "azure" (default): GPT-5.x on Azure OpenAI, via the stock `openai` client
  pointed at the resource's v1 endpoint. A hosted
  multimodal model, so figures still enter the prompt as images.
- "hf": Hugging Face Inference Providers, via the stock `openai` client
  pointed at HF's OpenAI-compatible router (uses prepaid HF credits).
- "bedrock" (AWS option): the Bedrock converse API, so the deployed service
  authenticates with its IAM role instead of shipping an HF token.

"hf" and "azure" both speak the OpenAI chat schema and share
`_openai_content`; Bedrock's converse API has its own message shape.
"""
import base64
import logging
import mimetypes
import re
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Literal

from rag.config import get_settings
from rag.hf_router import hf_chat
from rag.parsing.tables import AUTO_DESCRIPTION_PREFIX
from rag.retrieval.context import ContextBlock, build_context
from rag.retrieval.retriever import RetrievedChunk, retrieve

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a research assistant answering questions about machine-learning "
    "papers and model cards. Answer using ONLY the numbered context blocks "
    "provided: paper text, tables (as markdown), and figures. The image of a "
    "table or figure is attached immediately after its block. Table markdown "
    "comes from OCR and can have wrong or missing headers and cells, so when "
    "it differs from the table's image, trust the image. Cite the blocks you "
    "used inline, like [1] or [2][3]. If the context does not contain the "
    "answer, say so plainly instead of guessing."
)

# ("text", str) | ("image", bytes, media_type) -- an ordered, backend-neutral
# prompt; each backend renders it into its own message schema
_Part = tuple


@dataclass
class Answer:
    question: str
    answer: str
    chunks: list[RetrievedChunk]  # provenance; rank order == block numbering
    blocks: list[ContextBlock]  # the exact context the LLM saw
    searches: list[str] = field(default_factory=list)  # extra searches, by rag.agent only


def prompt_parts(question: str, chunks: list[RetrievedChunk], blocks: list[ContextBlock]) -> list[_Part]:
    parts: list[_Part] = []
    for i, (chunk, block) in enumerate(zip(chunks, blocks), start=1):
        where = chunk.doc_id + (f", p.{chunk.page_number}" if chunk.page_number else "")
        if chunk.section_title:
            where += f", {chunk.section_title}"
        parts.append(("text", f"[{i}] ({block.modality} | {where})\n{block.text}"))
        if block.image_bytes:
            media_type = mimetypes.guess_type(block.image_uri or "")[0] or "image/jpeg"
            parts.append(("image", block.image_bytes, media_type))
    parts.append(("text", f"Question: {question}"))
    return parts


def _openai_content(parts: list[_Part]) -> list[dict]:
    """Render prompt parts into OpenAI-style chat content (used by both the HF
    Inference API, which speaks the OpenAI schema, and Azure OpenAI)."""
    content: list[dict] = []
    for part in parts:
        if part[0] == "text":
            content.append({"type": "text", "text": part[1]})
        else:
            data_uri = f"data:{part[2]};base64,{base64.standard_b64encode(part[1]).decode('utf-8')}"
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
    return content


def _generate_hf(parts: list[_Part], system: str = _SYSTEM_PROMPT) -> str:
    settings = get_settings()
    return hf_chat(
        settings.llm_model,
        settings.llm_hf_provider,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": _openai_content(parts)},
        ],
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )


def _generate_bedrock(parts: list[_Part], system: str = _SYSTEM_PROMPT) -> str:
    import boto3

    settings = get_settings()
    client = boto3.client("bedrock-runtime", region_name=settings.aws_region)

    content: list[dict] = []
    for part in parts:
        if part[0] == "text":
            content.append({"text": part[1]})
        else:
            image_format = part[2].removeprefix("image/")
            if image_format == "jpg":
                image_format = "jpeg"  # converse API only knows "jpeg"
            content.append({"image": {"format": image_format, "source": {"bytes": part[1]}}})

    response = client.converse(
        modelId=settings.bedrock_llm_model_id,
        system=[{"text": system}],
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": settings.llm_max_tokens, "temperature": settings.llm_temperature},
    )
    return response["output"]["message"]["content"][0]["text"]


def _generate_azure(parts: list[_Part], system: str = _SYSTEM_PROMPT) -> str:
    from openai import OpenAI

    settings = get_settings()
    if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
        raise RuntimeError("LLM_PROVIDER=azure requires AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY")

    # A Foundry project exposes two different URLs and the portal shows the
    # wrong one first: the *project* endpoint (.../api/projects/<name>) is for
    # the agents/projects SDK, not for inference. Catch it here -- otherwise
    # the mistake surfaces as an opaque 404 on the first question.
    endpoint = settings.azure_openai_endpoint.rstrip("/")
    if "/api/projects" in endpoint:
        raise RuntimeError(
            f"AZURE_OPENAI_ENDPOINT is a Foundry project endpoint ({endpoint}); "
            "use the resource's Azure OpenAI endpoint instead "
            "(https://<resource>.openai.azure.com or https://<resource>.services.ai.azure.com)"
        )
    endpoint = endpoint.removesuffix("/openai/v1").removesuffix("/openai")

    # Azure's "v1" surface speaks plain OpenAI, so the stock client works with
    # no api-version pinning; `model` carries the deployment name.
    client = OpenAI(api_key=settings.azure_openai_api_key, base_url=f"{endpoint}/openai/v1/")

    response = client.chat.completions.create(
        model=settings.azure_openai_deployment,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": _openai_content(parts)},
        ],
        # No temperature/max_tokens: GPT-5.x reasoning models reject both (see
        # Settings.azure_max_completion_tokens for why the cap is separate).
        max_completion_tokens=settings.azure_max_completion_tokens,
        reasoning_effort=settings.azure_reasoning_effort,
    )
    choice = response.choices[0]
    if not choice.message.content:
        # Reasoning burned the whole budget before emitting an answer -- the
        # API returns 200 with an empty message, which would otherwise surface
        # as a blank answer with no explanation.
        raise RuntimeError(
            f"Azure returned no answer text (finish_reason={choice.finish_reason!r}); "
            "raise AZURE_MAX_COMPLETION_TOKENS or lower AZURE_REASONING_EFFORT"
        )
    return choice.message.content


def generate(parts: list[_Part], system: str = _SYSTEM_PROMPT) -> str:
    """Send the prompt to the configured LLM backend."""
    provider = get_settings().llm_provider
    if provider == "bedrock":
        return _generate_bedrock(parts, system)
    if provider == "azure":
        return _generate_azure(parts, system)
    return _generate_hf(parts, system)


# Charts that the layout model took for tables: the table VLM says so in its
# description. Not worth adding -- the LLM matches bar segments to the wrong
# legend entries and states wrong numbers.
_CHART_RE = re.compile(r"\b(charts?|plots?)\b", re.IGNORECASE)
_MAX_EXTRA_TABLES = 2
# Both thresholds are ms-marco-MiniLM-L-6-v2 logits (settings.reranker_model):
# change the reranker and they need setting again.
# Reranker score below which a table is clearly unrelated. Well under 0 because
# captions say little: tables that held the answer scored as low as -4.2.
_MIN_TABLE_SCORE = -5.0
# From this score up, a table in the top k is taken to be the right one. Adding
# others from its paper then only hurts: with a second table in the prompt the
# LLM read the wrong row of the first, 6 times out of 6.
_STRONG_TABLE_SCORE = 3.0


def _is_chart(table: RetrievedChunk) -> bool:
    caption = table.caption or ""
    return caption.startswith(AUTO_DESCRIPTION_PREFIX) and bool(_CHART_RE.search(caption))


def retrieve_context(
    question: str, k: int, modality: Literal["text", "table", "figure"] | None
) -> list[RetrievedChunk]:
    """Top k chunks, plus the best-matching other tables from the same documents.

    Prose about a table usually outranks the table itself, yet often leaves out
    the numbers asked for. A table already in the top k stops the search in its
    paper only if it matches strongly, since it can be the wrong one. Only documents in the top k are searched:
    a table from another paper invites crediting its numbers to the wrong one.
    Documents take turns (each one's best table first), so a question comparing
    two papers gets a table from both. The tables go after the top k rather than
    displacing it.
    """
    chunks = retrieve(question, k=k, modality=modality)
    if not chunks or modality is not None:
        return chunks
    seen = {c.chunk_id for c in chunks}
    answered = {c.doc_id for c in chunks if c.modality == "table" and (c.rerank_score or 0) >= _STRONG_TABLE_SCORE}
    doc_ids = sorted({c.doc_id for c in chunks} - answered)
    if not doc_ids:
        return chunks
    candidates = retrieve(question, k=get_settings().rerank_candidates, modality="table", doc_ids=doc_ids)

    by_doc: dict[str, list[RetrievedChunk]] = {}
    for table in candidates:  # best first
        if table.chunk_id not in seen and not _is_chart(table) and (table.rerank_score or 0) >= _MIN_TABLE_SCORE:
            by_doc.setdefault(table.doc_id, []).append(table)
    in_turns = [t for same_rank in zip_longest(*by_doc.values()) for t in same_rank if t]
    return chunks + in_turns[:_MAX_EXTRA_TABLES]


def answer(
    question: str,
    k: int = 6,
    modality: Literal["text", "table", "figure"] | None = None,
) -> Answer:
    """Full RAG turn: hybrid retrieval -> multimodal context -> LLM answer."""
    return answer_from_chunks(question, retrieve_context(question, k, modality))


def answer_from_chunks(question: str, chunks: list[RetrievedChunk]) -> Answer:
    """Answer from chunks that are already retrieved."""
    if not chunks:
        return Answer(question=question, answer="No relevant documents found for this question.", chunks=[], blocks=[])

    # include_images=True: figure bytes are fetched from the object store and
    # attached to the prompt -- the answering model is a VLM
    blocks = build_context(chunks, include_images=True)
    text = generate(prompt_parts(question, chunks, blocks))
    return Answer(question=question, answer=text, chunks=chunks, blocks=blocks)
