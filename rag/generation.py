"""Answer generation: the final RAG stage (question + retrieved context -> LLM).

The answering model is Qwen2.5-VL -- a vision-language model -- so context is
assembled multimodally (rag.retrieval.context.build_context with images):

- text chunk   -> its text
- table chunk  -> caption + full markdown grid
- figure chunk -> PDF-native caption + the cropped image itself

Two interchangeable backends behind one `answer()` call, selected by
Settings.llm_provider:

- "hf" (local dev default): HF Inference API via InferenceClient -- the same
  mechanism as figure/table captioning, no local download (32B doesn't fit a
  dev machine).
- "bedrock" (AWS option): the Bedrock converse API, so the deployed service
  authenticates with its IAM role instead of shipping an HF token.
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
    "provided: paper text, tables (as markdown), and figures (attached as "
    "images, each immediately after its caption block). Cite the blocks you "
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
        if block.modality == "figure" and block.image_bytes:
            media_type = mimetypes.guess_type(block.image_uri or "")[0] or "image/jpeg"
            parts.append(("image", block.image_bytes, media_type))
    parts.append(("text", f"Question: {question}"))
    return parts


def _generate_hf(parts: list[_Part]) -> str:
    from huggingface_hub import InferenceClient

    settings = get_settings()
    client = InferenceClient(model=settings.llm_model, provider=settings.llm_hf_provider, token=settings.hf_token)

    content: list[dict] = []
    for part in parts:
        if part[0] == "text":
            content.append({"type": "text", "text": part[1]})
        else:
            data_uri = f"data:{part[2]};base64,{base64.standard_b64encode(part[1]).decode('utf-8')}"
            content.append({"type": "image_url", "image_url": {"url": data_uri}})

    response = client.chat_completion(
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
    if get_settings().llm_provider == "bedrock":
        text = _generate_bedrock(parts)
    else:
        text = _generate_hf(parts)
    return Answer(question=question, answer=text, chunks=chunks, blocks=blocks)
