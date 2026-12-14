"""LLM check that a paper is really about LLMs.

The keyword filter in rag.sources.arxiv passes any abstract that mentions LLMs
once, or that says "foundation model" about vision or physics. This reads the
title and abstract and drops those.
"""
import logging

from rag.config import get_settings
from rag.hf_router import hf_chat

log = logging.getLogger(__name__)

# Asking for the paper's contribution before the verdict matters, and so does
# the model: Qwen3-VL-30B called nearly everything CORE with this prompt, and
# with a plain yes/no one it kept a paper that lists LLMs among many tools.
_PROMPT = (
    "You select papers for a knowledge base about large language models (LLMs), including multimodal LLMs and LLM "
    "agents. Given a title and abstract, first write one sentence saying what the paper's main contribution is and "
    "what role LLMs play in it. Then, on a new line, write the role as one word:\n"
    "CORE - the contribution studies, builds, evaluates, speeds up or runs on LLMs or LLM agents, also when applied "
    "to another field\n"
    "MENTION - the contribution would be essentially the same if the words about LLMs were deleted from the "
    "abstract, for example when LLMs are one item in a list of technologies, background or future work"
)


def is_about_llms(title: str, abstract: str) -> bool:
    """True unless the model says LLMs are only mentioned. Errors and unclear
    replies keep the paper: it already passed the keyword filter."""
    settings = get_settings()
    try:
        reply = hf_chat(
            settings.llm_model,
            settings.llm_hf_provider,
            messages=[
                {"role": "system", "content": _PROMPT},
                {"role": "user", "content": f"Title: {title}\n\nAbstract: {abstract}"},
            ],
            max_tokens=200,
            temperature=0,
        )
    except Exception as e:
        log.warning("Relevance check failed, keeping '%s': %s", title[:60], e)
        return True
    words = reply.split()
    verdict = words[-1].strip("*.").upper() if words else ""
    if verdict not in ("CORE", "MENTION"):
        log.warning("Unclear relevance verdict, keeping '%s': %r", title[:60], reply[-80:])
    return verdict != "MENTION"
