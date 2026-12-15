"""Agentic RAG: check the retrieved context, search again for what is missing, answer.

    1. Retrieve exactly as the simple pipeline does.
    2. Ask the LLM whether the context answers the whole question. It replies
       ENOUGH, or with up to MAX_QUERIES searches for what is missing.
    3. Run the searches, append the new chunks and go back to 2.
    4. Answer with the simple pipeline's prompt.

The LLM only suggests searches. The code decides when to stop: after MAX_ROUNDS
rounds, when the LLM asks for nothing new, when the searches find nothing new,
or when a check fails. Every path ends in an answer, and one question costs at
most MAX_ROUNDS + 1 LLM calls.
"""
import logging
import re
from typing import Literal

from rag.generation import Answer, answer_from_chunks, generate, prompt_parts, retrieve_context
from rag.retrieval.context import build_context
from rag.retrieval.retriever import RetrievedChunk, retrieve

log = logging.getLogger(__name__)

MAX_ROUNDS = 2
MAX_QUERIES = 2  # per round
MAX_NEW_CHUNKS = 3  # per query
_SEARCH_DEPTH = 10  # results looked at per query to find that many new ones

_CHECK_PROMPT = (
    "You check whether numbered context blocks (text, tables and figures from "
    "machine-learning papers and model cards) are enough to answer a question. "
    "Do not answer the question. First write one short sentence saying which "
    "part of the question, if any, the blocks leave unanswered. Then write "
    "either\n"
    "ENOUGH\n"
    f"or up to {MAX_QUERIES} lines of the form\n"
    "SEARCH: <query>\n"
    "Each query looks for one missing fact about one paper, method or model, "
    "named in the query, and is worded like the passage that would state it. "
    "Never restate the question or put two compared things in one query. For "
    "example, if the blocks do not say why model A is slower than model B, "
    "search for 'A spends most of its time on', not for 'A vs B speed "
    "difference'. A general description is not enough when the question asks "
    "how or why: look for the concrete steps or the stated reason. "
    "Reply ENOUGH if every part is covered."
)
_SEARCH_RE = re.compile(r"^\W*SEARCH:\s*(.+?)\W*$", re.MULTILINE)


def _missing(question: str, chunks: list[RetrievedChunk], searches: list[str]) -> list[str]:
    """Searches the LLM asks for, minus repeats; empty when the context is enough."""
    parts = prompt_parts(question, chunks, build_context(chunks, include_images=True))
    if searches:
        # without being told that they failed, the LLM repeats them word for word
        parts.append((
            "text",
            "These searches were already run and their results are in the blocks above:\n" + "\n".join(searches)
            + "\nIf something is still missing, search for it in clearly different words, such as the technical terms "
            "the authors would use.",
        ))
    try:
        reply = generate(parts, _CHECK_PROMPT)
    except Exception as e:
        log.warning("Context check failed, answering with what was found: %s", e)
        return []
    log.info("Context check: %s", reply)
    done = {s.lower() for s in (question, *searches)}
    queries = []
    for query in _SEARCH_RE.findall(reply):
        if query.lower() not in done:
            done.add(query.lower())
            queries.append(query)
    return queries[:MAX_QUERIES]


def agentic_answer(
    question: str,
    k: int = 6,
    modality: Literal["text", "table", "figure"] | None = None,
) -> Answer:
    """Like rag.generation.answer, with extra searches when the context falls short."""
    chunks = retrieve_context(question, k, modality)
    searches: list[str] = []
    for _ in range(MAX_ROUNDS if chunks else 0):
        queries = _missing(question, chunks, searches)
        seen = {c.chunk_id for c in chunks}
        found_new = False
        for query in queries:
            searches.append(query)
            results = retrieve(query, k=_SEARCH_DEPTH, modality=modality)
            new = [c for c in results if c.chunk_id not in seen][:MAX_NEW_CHUNKS]
            seen.update(c.chunk_id for c in new)
            chunks = chunks + new
            found_new = found_new or bool(new)
        if not found_new:
            break
    result = answer_from_chunks(question, chunks)
    result.searches = searches
    return result
