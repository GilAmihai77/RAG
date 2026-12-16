"""Rewrite the generated retrieval questions the way a user who has not read
the paper would ask them, keeping each question's gold passage.

Questions written while looking at a passage reuse its rare words (method
names, dataset names, numbers), which lets BM25 find the passage alone. Here
the LLM rewrites each question with generic descriptions and its own wording.
A rewrite is checked against the BM25 index: the rare lexemes (in at most
RARE_DF chunks) it shares with its gold chunk are counted, and with more than
MAX_SHARED the LLM is told which words to drop and tries again (up to
RETRIES times). The rewrite with the fewest shared rare words is kept;
"shared_rare" in the output records them.

Run:  python eval/harden_retrieval_questions.py
      (reads eval/retrieval_questions.json, writes eval/retrieval_questions_hard.json)
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from ingestion_eval import chunk_text  # noqa: E402

from rag.generation import generate  # noqa: E402
from rag.retrieval.bm25 import get_index  # noqa: E402
from rag.storage.db import get_session  # noqa: E402

RARE_DF = 50  # ~1% of the 4,854 chunks
MAX_SHARED = 1
RETRIES = 2

_SYSTEM = "You rewrite search questions about machine-learning papers. Reply with JSON only."

_PROMPT = """A researcher wants the answer to this question, which was written by
someone reading the passage below:

Question: {question}

Passage:
\"\"\"
{passage}
\"\"\"

Rewrite the question the way a researcher would type it into a search engine
over hundreds of ML papers WITHOUT having read this paper:
- Replace names the paper coined (methods, systems, benchmarks, datasets it
  introduces) with a short generic description of what they are or do.
  Widely known names (GPT-4, Llama, ImageNet, BERT) may stay.
- Do not include any number from the passage.
- Use your own wording instead of the passage's terms where a common synonym
  exists.
- Keep enough detail (task, setting, what is measured or chosen) that the
  passage still answers it and it is not a generic question.
{feedback}
Reply as: {{"question": "..."}}"""


def _lexemes(session, s: str) -> set[str]:
    return {r[0] for r in session.execute(text("select unnest(tsvector_to_array(to_tsvector('english', :q)))"), {"q": s})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="retrieval_questions.json")
    parser.add_argument("--out", default="retrieval_questions_hard.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    questions = json.loads((ROOT / args.src).read_text(encoding="utf-8"))
    with get_session() as s:
        index = get_index(s)
        # the same text the question was written from (table rows included)
        passages = {
            str(r.chunk_id): chunk_text(r._mapping)
            for r in s.execute(
                text(
                    "select chunk_id, text_for_embedding, caption, table_json from chunks "
                    "where chunk_id = any((:ids)::uuid[])"
                ),
                {"ids": [q["sources"][0]["chunk_id"] for q in questions]},
            )
        }
    df = {w: sum(1 for t in index.tf.values() if w in t) for w in index.idf}

    def shared_rare(question: str, chunk_id: str) -> list[str]:
        with get_session() as s:
            terms = _lexemes(s, question)
        return sorted(w for w in terms if w in index.tf[chunk_id] and df.get(w, 0) <= RARE_DF)

    def rewrite(q: dict) -> dict:
        chunk_id = q["sources"][0]["chunk_id"]
        best, feedback = None, ""
        for _ in range(1 + RETRIES):
            prompt = _PROMPT.format(question=q["question"], passage=passages[chunk_id][:3000], feedback=feedback)
            try:
                reply = generate([("text", prompt)], system=_SYSTEM)
                m = re.search(r"\{.*\}", reply, re.DOTALL)
                new = json.loads(m.group(0))["question"].strip() if m else None
            except Exception as e:  # a failed call or bad JSON: try again
                print(f"  {q['id']}: {e}", flush=True)
                new = None
            if not new:
                continue
            words = shared_rare(new, chunk_id)
            if best is None or len(words) < len(best[1]):
                best = (new, words)
            if len(words) <= MAX_SHARED:
                break
            feedback = f"- Your last rewrite still used these words from the passage; avoid them: {', '.join(words)}\n"
        out = dict(q)
        out["original_question"] = q["question"]
        out["question"], out["shared_rare"] = best if best else (q["question"], shared_rare(q["question"], chunk_id))
        out["original_shared_rare"] = shared_rare(q["question"], chunk_id)
        return out

    with ThreadPoolExecutor(args.workers) as pool:
        out = list(pool.map(rewrite, questions))
    (ROOT / args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    n = len(out)
    before = sum(len(r["original_shared_rare"]) for r in out) / n
    after = sum(len(r["shared_rare"]) for r in out) / n
    unchanged = sum(r["question"] == r["original_question"] for r in out)
    print(f"rare words shared with the gold passage, per question: {before:.2f} -> {after:.2f}")
    print(f"within the limit ({MAX_SHARED}): {sum(len(r['shared_rare']) <= MAX_SHARED for r in out)}/{n}; not rewritten: {unchanged}")


if __name__ == "__main__":
    main()
