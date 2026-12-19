"""Would a different context bring the evidence to the LLM? Ranking only, no answers.

Tests two ideas from eval/research_notes.txt on the 26 eval questions, by counting
the evidence passages (as in eval/retrieval_recall.py) that end up in the context:

  current      retrieve_context(question, 6): top 6 plus up to 2 extra tables
  top k        retrieve_context(question, k) for k = 8, 10, 12          (idea 3)
  same page    current, plus every other text chunk on the page of a top-6
               text chunk. Chunks don't store their position in the paper, so
               this stands in for "the passages next to the top hits"    (idea 3)
  split n      the LLM splits the question into sub-questions; each is
               retrieved and the result lists are interleaved, first hits first,
               until n chunks                                            (idea 1)
  q+split n    the same with the original question's list first in the rotation

The splits are saved to eval/context_ideas_splits.json and reused on later runs,
so a rerun measures the same sub-questions.

Run:  python eval/context_ideas.py
"""
import json
import re
import sys
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from ingestion_eval import chunk_text, tokens  # noqa: E402

from rag.generation import generate, retrieve_context  # noqa: E402
from rag.retrieval.retriever import retrieve  # noqa: E402
from rag.storage.db import get_session  # noqa: E402

SPLITS = ROOT / "context_ideas_splits.json"
OUT = ROOT / "context_ideas_results.json"
TOP_KS = (6, 8, 10, 12)
SPLIT_SIZES = (6, 8, 10)
PER_QUERY = 12  # results kept per sub-question before interleaving

_SPLIT_SYSTEM = "You turn questions into search queries for a search engine over machine-learning papers and model cards. Reply with JSON only."
_SPLIT_PROMPT = """Question: {question}

If the question asks for more than one thing (several facts, a comparison of two
papers or models, a result and its reason), split it into one search query per
thing, at most 3. Each query must make sense on its own: repeat the names of the
paper, method or model it is about. If the question asks for one thing, reply
with the question itself as the only query.

Reply as: {{"queries": ["...", "..."]}}"""


def _norm(s: str) -> str:
    return " ".join(tokens(s))


def split(question: str) -> list[str]:
    for _ in range(3):
        try:
            reply = generate([("text", _SPLIT_PROMPT.format(question=question))], _SPLIT_SYSTEM)
            m = re.search(r"\{.*\}", reply, re.DOTALL)
            queries = [q.strip() for q in json.loads(m.group(0))["queries"] if q.strip()] if m else []
            if queries:
                return queries[:3]
        except Exception as e:  # bad JSON or a failed call: try again
            print(f"  split failed: {e}", flush=True)
    return [question]


def interleave(lists: list[list[str]], n: int) -> list[str]:
    out = []
    for rank in range(max(map(len, lists), default=0)):
        for ids in lists:
            if rank < len(ids) and ids[rank] not in out:
                out.append(ids[rank])
                if len(out) == n:
                    return out
    return out


def main():
    questions = [q for q in json.loads((ROOT / "questions.json").read_text(encoding="utf-8")) if q["sources"]]
    splits = json.loads(SPLITS.read_text(encoding="utf-8")) if SPLITS.exists() else {}
    for q in questions:
        if q["id"] not in splits:
            splits[q["id"]] = split(q["question"])
            print(f"{q['id']} split: {splits[q['id']]}", flush=True)
    SPLITS.write_text(json.dumps(splits, indent=1, ensure_ascii=False), encoding="utf-8")

    with get_session() as s:
        chunks = [
            {**dict(r._mapping), "chunk_id": str(r.chunk_id)}
            for r in s.execute(text("select chunk_id, doc_id, modality, page_number, text_for_embedding, caption, table_json from chunks"))
        ]
    by_id = {c["chunk_id"]: c for c in chunks}
    by_page = {}
    for c in chunks:
        if c["modality"] == "text" and c["page_number"]:
            by_page.setdefault((c["doc_id"], c["page_number"]), []).append(c["chunk_id"])

    out = []
    for q in questions:
        contexts = {}
        for k in TOP_KS:
            contexts[f"top {k}"] = [c.chunk_id for c in retrieve_context(q["question"], k, None)]
        current = contexts["top 6"]
        same_page = list(current)
        for cid in current[:6]:
            c = by_id[cid]
            if c["modality"] == "text":
                same_page += [x for x in by_page.get((c["doc_id"], c["page_number"]), []) if x not in same_page]
        contexts["same page"] = same_page

        question_list = [c.chunk_id for c in retrieve(q["question"], k=PER_QUERY)]
        sub_lists = [[c.chunk_id for c in retrieve(sub, k=PER_QUERY)] for sub in splits[q["id"]]]
        for n in SPLIT_SIZES:
            contexts[f"split {n}"] = interleave(sub_lists, n)
            contexts[f"q+split {n}"] = interleave([question_list, *sub_lists], n)

        for src in q["sources"]:
            ev = _norm(src["evidence"])
            gold = {c["chunk_id"] for c in chunks if c["doc_id"] == src["doc_id"] and ev in _norm(chunk_text(c))}
            pos = {name: next((i for i, cid in enumerate(ids, 1) if cid in gold), None) for name, ids in contexts.items()}
            out.append({"q": q["id"], "category": q["category"], "evidence": src["evidence"], "position": pos,
                        "size": {name: len(ids) for name, ids in contexts.items()}, "queries": splits[q["id"]]})
        missing = [f"{r['evidence'][:30]!r}" for r in out if r["q"] == q["id"] and r["position"]["top 6"] is None]
        print(f"{q['id']} {len(splits[q['id']])} queries; not in current context: {', '.join(missing) or '-'}", flush=True)

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    names = list(out[0]["position"])
    n_q = len({r["q"] for r in out})
    print(f"\n{'context':12} {'passages':>9} {'questions':>10} {'mean size':>10}   (of {len(out)} passages, {n_q} questions)")
    for name in names:
        found = sum(r["position"][name] is not None for r in out)
        full = sum(all(r["position"][name] is not None for r in out if r["q"] == qid) for qid in {r["q"] for r in out})
        size = sum(r["size"][name] for r in out) / len(out)
        print(f"{name:12} {found:>9} {full:>10} {size:>10.1f}")
    print("\nevidence not in the current context, and where each context puts it:")
    for r in out:
        if r["position"]["top 6"] is None:
            where = " ".join(f"{name}={r['position'][name] or '-'}" for name in names if name != "top 6")
            print(f"  {r['q']} {r['evidence'][:32]:32} {where}")


if __name__ == "__main__":
    main()
