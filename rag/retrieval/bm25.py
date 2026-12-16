"""Okapi BM25 over the chunk store: the lexical half of hybrid retrieval.

Postgres's ts_rank_cd has no IDF and no length normalisation, so every query
term counts the same: "model" (in most chunks) weighs as much as a rare name
such as "PolyCoSci". On a store of 106 papers that buried answer passages
hundreds of ranks deep; BM25 kept them in the candidate pool
(eval/retrieval_recall.py).

Terms are Postgres's own English lexemes (to_tsvector), so stemming and
stopwords are the same as the full-text index's. The index lives in memory,
one per process, and is rebuilt when the store changes: a few thousand chunks
build in about a second. Past a few hundred thousand chunks, move this into a
Postgres BM25 extension instead.
"""
import math
import threading
from dataclasses import dataclass, field

from sqlalchemy import text

from rag.storage.db import get_session

K1 = 1.2
B = 0.75

_LEXEMES_SQL = text(
    "SELECT c.chunk_id, c.doc_id, c.modality, t.lexeme, COALESCE(array_length(t.positions, 1), 1) AS n "
    "FROM chunks c LEFT JOIN LATERAL unnest(to_tsvector('english', c.text_for_embedding)) t ON true"
)
# changes whenever chunks are added, deleted or replaced (re-ingest inserts new rows)
_SIGNATURE_SQL = text("SELECT count(*), max(created_at) FROM chunks")
_QUERY_TERMS_SQL = text("SELECT unnest(tsvector_to_array(to_tsvector('english', :q)))")


@dataclass
class Bm25Index:
    tf: dict[str, dict[str, int]] = field(default_factory=dict)  # chunk_id -> lexeme -> count
    doc_id: dict[str, str] = field(default_factory=dict)
    modality: dict[str, str] = field(default_factory=dict)
    idf: dict[str, float] = field(default_factory=dict)
    norm: dict[str, float] = field(default_factory=dict)  # K1 * (1 - B + B * len / avg_len)

    @classmethod
    def build(cls, rows) -> "Bm25Index":
        """rows: (chunk_id, doc_id, modality, lexeme or None, count)."""
        index = cls()
        for chunk_id, doc_id, modality, lexeme, n in rows:
            chunk_id = str(chunk_id)  # the driver returns UUIDs; the retriever uses strings
            terms = index.tf.setdefault(chunk_id, {})
            index.doc_id[chunk_id], index.modality[chunk_id] = doc_id, modality
            if lexeme is not None:
                terms[lexeme] = n
        lengths = {c: sum(t.values()) for c, t in index.tf.items()}
        avg = sum(lengths.values()) / len(lengths) if lengths else 1.0
        index.norm = {c: K1 * (1 - B + B * n / (avg or 1.0)) for c, n in lengths.items()}
        df: dict[str, int] = {}
        for terms in index.tf.values():
            for lexeme in terms:
                df[lexeme] = df.get(lexeme, 0) + 1
        total = len(index.tf)
        index.idf = {w: math.log(1 + (total - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        return index

    def search(
        self, terms: list[str], k: int, modality: str | None = None, doc_ids: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """Top k (chunk_id, score), best first; only chunks containing a query term."""
        terms = [w for w in dict.fromkeys(terms) if w in self.idf]
        allowed = set(doc_ids) if doc_ids is not None else None
        scores = []
        for chunk_id, tf in self.tf.items():
            if modality and self.modality[chunk_id] != modality:
                continue
            if allowed is not None and self.doc_id[chunk_id] not in allowed:
                continue
            score = sum(self.idf[w] * tf[w] * (K1 + 1) / (tf[w] + self.norm[chunk_id]) for w in terms if w in tf)
            if score > 0:
                scores.append((chunk_id, score))
        scores.sort(key=lambda s: s[1], reverse=True)
        return scores[:k]


_lock = threading.Lock()
_cached: tuple[tuple, Bm25Index] | None = None


def get_index(session) -> Bm25Index:
    """The index for the store as it is now, rebuilt only when chunks changed."""
    global _cached
    signature = tuple(session.execute(_SIGNATURE_SQL).one())
    with _lock:
        if _cached is None or _cached[0] != signature:
            _cached = (signature, Bm25Index.build(session.execute(_LEXEMES_SQL).all()))
        return _cached[1]


def bm25_search(
    query: str, k: int, modality: str | None = None, doc_ids: list[str] | None = None
) -> list[tuple[str, float]]:
    with get_session() as session:
        index = get_index(session)
        terms = [r[0] for r in session.execute(_QUERY_TERMS_SQL, {"q": query})]
    return index.search(terms, k, modality, doc_ids)
