"""Generate a retrieval test set: one question per sampled chunk, with that
chunk as the gold answer passage.

Chunks are sampled from the arXiv papers that eval/questions.json does not
cite (the 100-paper batch), by modality, with a fixed seed. For each, the LLM
writes a question the chunk answers plus a short verbatim span holding the
answer; a question is kept only if that span really is in the chunk. The
output has the questions.json shape, so eval/retrieval_recall.py can score it
(--questions), with each source also carrying its chunk_id.

Generated questions borrow words from their passage more than real ones do,
which favours keyword ranking; the prompt asks for paraphrase to limit that.

Run:  python eval/make_retrieval_questions.py   (writes eval/retrieval_questions.json)
"""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from ingestion_eval import chunk_text, tokens  # noqa: E402

from rag.generation import generate  # noqa: E402
from rag.storage.db import get_session  # noqa: E402

QUOTA = {"text": 140, "table": 30, "figure": 30}  # 200; tables and figures above their 10% share
OVERSAMPLE = 1.4  # some chunks yield no usable question
MIN_CHARS = {"text": 400, "table": 60, "figure": 60}
MAX_CHARS = 3000

_SYSTEM = (
    "You write test questions for a search engine over machine-learning papers. "
    "Reply with JSON only."
)

_PROMPT = """Paper: {title}
Passage ({modality}):
\"\"\"
{passage}
\"\"\"

Write one question that a researcher might ask a search engine over hundreds of
ML papers, and that this passage answers on its own.
- Ask about a specific fact, number, design choice or finding in the passage.
- Name the method, model, dataset or benchmark it concerns, so the question can
  be told apart from questions about other papers. Do not write "this paper",
  "the passage", "the table" or "the figure", do not cite figure, table or
  section numbers, and do not quote the paper title.
- Paraphrase: do not copy more than three consecutive words from the passage.
Also give "evidence": a span of 4 to 15 words copied exactly from the passage
that contains the answer.
If the passage holds no answerable fact (author lists, references, boilerplate),
reply {{"skip": true}}.

Reply as: {{"question": "...", "evidence": "..."}}"""


def _norm(s: str) -> str:
    return " ".join(tokens(s))


def _sample(seed: int) -> list[dict]:
    cited = {
        s["doc_id"]
        for q in json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
        for s in q.get("sources", [])
    }
    with get_session() as s:
        rows = [
            dict(r._mapping)
            for r in s.execute(
                text(
                    "select c.chunk_id, c.doc_id, c.modality, c.page_number, c.text_for_embedding, "
                    "c.caption, c.table_json, d.title "
                    "from chunks c join documents d using (doc_id) where d.source = 'arxiv' "
                    "order by c.doc_id, c.page_number, c.chunk_id"
                )
            )
        ]
    rng = random.Random(seed)
    picked = []
    for modality, n in QUOTA.items():
        pool = [
            r
            for r in rows
            if r["doc_id"] not in cited
            and r["modality"] == modality
            and len(chunk_text(r)) >= MIN_CHARS[modality]
        ]
        picked += rng.sample(pool, min(len(pool), round(n * OVERSAMPLE)))
    return picked


def _ask(row: dict) -> dict | None:
    prompt = _PROMPT.format(title=row["title"], modality=row["modality"], passage=chunk_text(row)[:MAX_CHARS])
    try:
        reply = generate([("text", prompt)], system=_SYSTEM)
    except Exception as e:  # one failed call should not end the run
        print(f"  {row['chunk_id']}: {e}", flush=True)
        return None
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return None
    question, evidence = data.get("question"), data.get("evidence")
    if data.get("skip") or not question or not evidence:
        return None
    if _norm(evidence) not in _norm(chunk_text(row)):
        return None  # span not in the chunk: the gold would be wrong
    return {"question": question.strip(), "evidence": evidence.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="retrieval_questions.json")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    rows = _sample(args.seed)
    print(f"asking about {len(rows)} sampled chunks", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        replies = list(pool.map(_ask, rows))

    out, kept = [], {m: 0 for m in QUOTA}
    for row, reply in zip(rows, replies):
        if reply is None or kept[row["modality"]] >= QUOTA[row["modality"]]:
            continue
        kept[row["modality"]] += 1
        out.append(
            {
                "id": f"r{len(out) + 1:03}",
                "category": row["modality"],
                "question": reply["question"],
                "sources": [
                    {
                        "doc_id": row["doc_id"],
                        "chunk_id": str(row["chunk_id"]),
                        "page": row["page_number"],
                        "evidence": reply["evidence"],
                    }
                ],
            }
        )
    (ROOT / args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"kept {len(out)}: {kept} (asked {len(rows)}, usable {sum(r is not None for r in replies)})")


if __name__ == "__main__":
    main()
