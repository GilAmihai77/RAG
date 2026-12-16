"""Where does each eval question's evidence rank at every retrieval stage?

For every question source with an evidence string, the gold chunks are the
chunks of that document whose text contains the evidence. For each question the
script ranks the whole store the way rag.retrieval.retriever does and reports
the best gold rank:

  lexical  - Postgres full-text ranking (OR query, ts_rank_cd), alone
  bm25     - Okapi BM25 over the same Postgres lexemes, alone
  vector   - e5 cosine ranking, alone
  fused    - weighted RRF of vector + lexical, each branch cut at 200 (as in the retriever)
  fused_bm25 - the same with BM25 in place of the lexical ranking
  rerank   - cross-encoder rank within the fused top rerank_candidates (30);
             None when the gold chunk never reaches the cross-encoder
  rerank_bm25 - the same over the fused_bm25 pool
  rerank[model] - the same with another cross-encoder (--reranker, repeatable)
  context  - position of a gold chunk in what the LLM sees (retrieve_context)

A gold chunk whose evidence sits only in a table grid is flagged grid_only:
no stage searches grids, so no stage can find it by that text.

A source may also name its chunk_id (eval/make_retrieval_questions.py writes
one per question): that chunk is gold too, whatever its text.

Run:  python eval/retrieval_recall.py   (writes eval/retrieval_recall_results.json)
      python eval/retrieval_recall.py --questions retrieval_questions.json --bm25-only --no-context
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from ingestion_eval import chunk_text, tokens  # noqa: E402

from rag.config import get_settings  # noqa: E402
from rag.embeddings import get_embedder  # noqa: E402
from rag.generation import retrieve_context  # noqa: E402
from rag.retrieval.reranker import get_reranker  # noqa: E402
from rag.retrieval.retriever import _vector_literal  # noqa: E402
from rag.storage.db import get_session  # noqa: E402

CANDIDATE_K = 200  # retrieve()'s default per-branch cut
K = 6

_SCORE_SQL = text(
    """
    WITH or_query AS (
        SELECT CASE WHEN raw.q = ''::tsquery THEN raw.q
                    ELSE to_tsquery('english', replace(raw.q::text, ' & ', ' | '))
               END AS tsq
        FROM (SELECT plainto_tsquery('english', :query_text) AS q) raw
    )
    SELECT chunk_id, doc_id, modality, page_number, text_for_embedding, caption, table_json,
           embedding <=> (:query_embedding)::vector AS dist,
           CASE WHEN to_tsvector('english', text_for_embedding) @@ or_query.tsq
                THEN ts_rank_cd(to_tsvector('english', text_for_embedding), or_query.tsq) END AS ts
    FROM chunks, or_query
    """
)


def _norm(s: str) -> str:
    return " ".join(tokens(s))


def _ranks(rows: list[dict], key, reverse: bool) -> dict[str, int]:
    ordered = sorted((r for r in rows if key(r) is not None), key=key, reverse=reverse)
    return {r["chunk_id"]: i + 1 for i, r in enumerate(ordered)}


def _best(ranks: dict[str, int], ids: list[str]) -> int | None:
    found = [ranks[i] for i in ids if i in ranks]
    return min(found) if found else None


class _Bm25:
    """Okapi BM25 over the same Postgres English lexemes the full-text search uses,
    so only the scoring differs from ts_rank_cd."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf: dict[str, dict[str, int]] = {}
        with get_session() as s:
            for cid, lexeme, n in s.execute(
                text(
                    "select chunk_id, t.lexeme, coalesce(array_length(t.positions, 1), 1) "
                    "from chunks, unnest(to_tsvector('english', text_for_embedding)) t"
                )
            ):
                self.tf.setdefault(cid, {})[lexeme] = n
            for (cid,) in s.execute(text("select chunk_id from chunks")):
                self.tf.setdefault(cid, {})
        self.length = {c: sum(t.values()) for c, t in self.tf.items()}
        self.avg = sum(self.length.values()) / max(len(self.length), 1)
        df: dict[str, int] = {}
        for t in self.tf.values():
            for lexeme in t:
                df[lexeme] = df.get(lexeme, 0) + 1
        n = len(self.tf)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        with get_session() as s:
            terms = [r[0] for r in s.execute(text("select unnest(tsvector_to_array(to_tsvector('english', :q)))"), {"q": query})]
        out = {}
        for cid, t in self.tf.items():
            norm = self.k1 * (1 - self.b + self.b * self.length[cid] / self.avg)
            sc = sum(self.idf[w] * t[w] * (self.k1 + 1) / (t[w] + norm) for w in terms if w in t)
            if sc > 0:
                out[cid] = sc
        return out


def _fuse(vec: dict[str, int], lex: dict[str, int], settings) -> dict[str, int]:
    """Weighted RRF as in the retriever SQL, each branch cut at CANDIDATE_K."""
    a, rk = settings.hybrid_alpha, settings.rrf_k
    score = {}
    for cid in set(vec) | set(lex):
        v = a / (rk + vec[cid]) if vec.get(cid, 1e9) <= CANDIDATE_K else 0
        t = (1 - a) / (rk + lex[cid]) if lex.get(cid, 1e9) <= CANDIDATE_K else 0
        if v + t > 0:
            score[cid] = v + t
    return {cid: i + 1 for i, cid in enumerate(sorted(score, key=score.get, reverse=True))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="retrieval_recall_results.json")
    parser.add_argument("--questions", default="questions.json", help="question file in eval/")
    parser.add_argument("--reranker", action="append", default=[], help="extra cross-encoder to compare (repeatable)")
    parser.add_argument("--bm25-only", action="store_true", help="skip reranking the old ts_rank_cd pool")
    parser.add_argument("--no-context", action="store_true", help="skip the context stage (a second retrieval)")
    args = parser.parse_args()

    settings = get_settings()
    questions = json.loads((ROOT / args.questions).read_text(encoding="utf-8"))
    grades = {}
    graded = ROOT / "simple_reingest_results.json"
    if graded.exists():
        grades = {r["id"]: r.get("grade") for r in json.loads(graded.read_text(encoding="utf-8"))}
    embedder, reranker = get_embedder(), get_reranker()
    from sentence_transformers import CrossEncoder

    import torch

    def load(spec):  # "model" or "model@max_length"
        name, _, length = spec.partition("@")
        return CrossEncoder(name, max_length=int(length) if length else None, activation_fn=torch.nn.Identity())

    extra = {spec: load(spec) for spec in args.reranker}
    seconds = {spec: 0.0 for spec in ["default", *extra]}
    bm25 = _Bm25()
    with get_session() as s:
        n_chunks = s.execute(text("select count(*) from chunks")).scalar()
        n_docs = s.execute(text("select count(*) from documents")).scalar()
    print(f"store: {n_docs} documents, {n_chunks} chunks", flush=True)

    out = []
    for q in questions:
        sources = [s for s in q.get("sources", []) if s.get("evidence")]
        if not sources:
            continue
        qe = embedder.embed_text([q["question"]], is_query=True)[0]
        with get_session() as s:
            rows = [
                dict(r._mapping)
                for r in s.execute(_SCORE_SQL, {"query_text": q["question"], "query_embedding": _vector_literal(qe)})
            ]
        bm = bm25.scores(q["question"])
        lex = _ranks(rows, lambda r: r["ts"], reverse=True)
        bmr = _ranks(rows, lambda r: bm.get(r["chunk_id"]), reverse=True)
        vec = _ranks(rows, lambda r: r["dist"], reverse=False)
        fused = _fuse(vec, lex, settings)
        fused_bm = _fuse(vec, bmr, settings)

        by_id = {r["chunk_id"]: r for r in rows}

        def rerank_pool(model, ranking, key):
            pool = sorted(ranking, key=ranking.get)[: settings.rerank_candidates]
            started = time.time()
            scores = model.predict([(q["question"], by_id[c]["text_for_embedding"]) for c in pool])
            seconds[key] += time.time() - started
            ce = dict(zip(pool, map(float, scores)))
            return {cid: i + 1 for i, cid in enumerate(sorted(pool, key=ce.get, reverse=True))}

        rerank = {} if args.bm25_only else rerank_pool(reranker, fused, "default")
        rerank_bm = rerank_pool(reranker, fused_bm, "default")
        extra_ranks = {}
        for name, model in extra.items():
            if not args.bm25_only:
                extra_ranks[f"rerank[{name}]"] = rerank_pool(model, fused, name)
            extra_ranks[f"rerank_bm25[{name}]"] = rerank_pool(model, fused_bm, name)

        # the retriever returns string ids; rows here carry the driver's UUIDs
        row_id = {str(r["chunk_id"]): r["chunk_id"] for r in rows}
        context_ids = (
            [] if args.no_context else [row_id[str(c.chunk_id)] for c in retrieve_context(q["question"], K, None)]
        )

        for src in sources:
            ev = _norm(src["evidence"])
            gold = [
                r
                for r in rows
                if r["doc_id"] == src["doc_id"]
                and (str(r["chunk_id"]) == src.get("chunk_id") or ev in _norm(chunk_text(r)))
            ]
            ids = [r["chunk_id"] for r in gold]
            searchable = [r["chunk_id"] for r in gold if ev in _norm(r["text_for_embedding"] or "")]
            ctx_pos = [context_ids.index(i) + 1 for i in ids if i in context_ids]
            out.append(
                {
                    "q": q["id"],
                    "category": q["category"],
                    "grade": grades.get(q["id"]),
                    "doc": src["doc_id"],
                    "evidence": src["evidence"],
                    "gold_chunks": [f"{by_id[i]['modality']} p{by_id[i]['page_number']}" for i in ids],
                    "grid_only": bool(ids) and not searchable,
                    "lexical": _best(lex, ids),
                    "bm25": _best(bmr, ids),
                    "vector": _best(vec, ids),
                    "fused": _best(fused, ids),
                    "fused_bm25": _best(fused_bm, ids),
                    "rerank": _best(rerank, ids),
                    "rerank_bm25": _best(rerank_bm, ids),
                    **{k: _best(v, ids) for k, v in extra_ranks.items()},
                    "context": min(ctx_pos) if ctx_pos else None,
                }
            )
            r = out[-1]
            if args.bm25_only:
                del r["rerank"]
            if args.no_context:
                del r["context"]
            stages = " ".join(f"{k}={v}" for k, v in r.items() if k not in ("q", "category", "grade", "doc", "evidence", "gold_chunks"))
            print(f"{r['q']:4} {str(r['grade']):8} {stages} | {r['evidence'][:40]}", flush=True)

    (ROOT / args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    n = len(out)
    stages = [k for k in out[0] if k not in ("q", "category", "grade", "doc", "evidence", "gold_chunks", "grid_only", "context")]
    print(f"\n{'stage':40} " + " ".join(f"top{c:<3}" for c in (1, 3, 6, 10, 30)))
    for stage in stages:
        print(f"{stage:40} " + " ".join(f"{sum(1 for r in out if r[stage] and r[stage] <= c):<6}" for c in (1, 3, 6, 10, 30)))
    categories = sorted({r["category"] for r in out})
    print(f"\ntop6 by category ({', '.join(f'{c} n={sum(r['category'] == c for r in out)}' for c in categories)})")
    for stage in stages:
        print(f"{stage:40} " + " ".join(f"{c}={sum(1 for r in out if r['category'] == c and r[stage] and r[stage] <= K)}" for c in categories))
    if not args.no_context:
        print(f"context: gold shown to LLM {sum(1 for r in out if r['context'])}/{n}")
    calls = (1 if args.bm25_only else 2) * len({r["q"] for r in out})  # pools reranked per question
    for key, total in seconds.items():
        print(f"rerank seconds per 30 candidates [{key}]: {total / calls:.1f}")


if __name__ == "__main__":
    main()
