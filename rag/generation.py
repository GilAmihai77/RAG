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
from dataclasses import dataclass
from typing import Literal

from rag.config import get_settings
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


def _prompt_parts(question: str, chunks: list[RetrievedChunk], blocks: list[ContextBlock]) -> list[_Part]:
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


def _generate_hf(parts: list[_Part]) -> str:
    from openai import OpenAI

    settings = get_settings()
    if not settings.hf_token:
        raise RuntimeError("LLM_PROVIDER=hf requires HF_TOKEN")

    # The router rather than InferenceClient: huggingface_hub hardcodes its
    # provider list and URLs per release, so a pinned version can't reach
    # newer providers. "model:provider" pins the provider.
    client = OpenAI(api_key=settings.hf_token, base_url="https://router.huggingface.co/v1")

    content = _openai_content(parts)

    response = client.chat.completions.create(
        model=f"{settings.llm_model}:{settings.llm_hf_provider}",
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
    return response.choices[0].message.content


def _generate_bedrock(parts: list[_Part]) -> str:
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
        system=[{"text": _SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": settings.llm_max_tokens, "temperature": settings.llm_temperature},
    )
    return response["output"]["message"]["content"][0]["text"]


def _generate_azure(parts: list[_Part]) -> str:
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
            {"role": "system", "content": _SYSTEM_PROMPT},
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


def answer(
    question: str,
    k: int = 6,
    modality: Literal["text", "table", "figure"] | None = None,
) -> Answer:
    """Full RAG turn: hybrid retrieval -> multimodal context -> LLM answer."""
    chunks = retrieve(question, k=k, modality=modality)
    if not chunks:
        return Answer(question=question, answer="No relevant documents found for this question.", chunks=[], blocks=[])

    # include_images=True: figure bytes are fetched from the object store and
    # attached to the prompt -- the answering model is a VLM
    blocks = build_context(chunks, include_images=True)
    parts = _prompt_parts(question, chunks, blocks)
    provider = get_settings().llm_provider
    if provider == "bedrock":
        text = _generate_bedrock(parts)
    elif provider == "azure":
        text = _generate_azure(parts)
    else:
        text = _generate_hf(parts)
    return Answer(question=question, answer=text, chunks=chunks, blocks=blocks)
