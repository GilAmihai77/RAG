"""Evaluate ingestion: how much of each source ends up in the chunk store, and how faithfully.

Reference: the original PDF's own text layer (PyMuPDF), and for model cards the
README on the Hugging Face Hub. Text is compared as lowercase word 6-grams, so
small differences (removed citation markers, hyphenation) barely count.

Checks:
  1. coverage   - share of the PDF's word 6-grams found in some chunk, for the body
                  (before the references), the appendix (after them) and page 1
  2. fidelity   - share of each chunk's 6-grams found in the PDF (low = OCR noise),
                  line-break hyphens kept ("exem- plars"), words glued together,
                  text repeated inside a chunk
  3. chunks     - sizes, e5 token counts over 512 (truncated), missing section titles
  4. tables     - each "Table N" captioned in the PDF body: stored with its caption,
                  stored without it, or missing; numbers in cells found in the PDF
                  page's text; auto-described "tables" that are really charts
  5. figures    - the same for "Figure N"
  6. gold       - is each eval question's evidence string in the PDF and in a chunk
  7. hf cards   - share of the README kept in chunks

Usage: python eval/ingestion_eval.py [out.json]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import fitz
import requests
from sqlalchemy import text
from transformers import AutoTokenizer

from rag.config import get_settings
from rag.parsing.tables import AUTO_DESCRIPTION_PREFIX
from rag.storage.db import get_session

N = 6
ROOT = Path(__file__).resolve().parent
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_REFS_RE = re.compile(r"^\s*(references|bibliography)\s*$", re.I | re.M)
# first appendix heading after the references: "Appendix", "A\nThe tasks", "S1\nCampaign workflow"
_APPENDIX_RE = re.compile(r"^\s*(appendix|supplementary\b|A\s*\n\s*[A-Z]|S1\s*\n\s*[A-Z])", re.I | re.M)
# A caption: "Table 1: ...", "Table 1 A software task", "TABLE II. Top-1 ..." -- the next word
# is capitalised, so a sentence such as "Table 2 gives the leaderboard" doesn't count
_ID = r"([A-Z]?\.?\d+|[IVXLC]+)"
_TABLE_CAP_RE = re.compile(rf"^\s*(?i:table)\s+{_ID}\s*[:.|]?\s+[A-Z(]", re.M)
_FIG_CAP_RE = re.compile(rf"^\s*(?i:fig(?:ure)?)\.?\s+{_ID}\s*[:.|]?\s+[A-Z(]", re.M)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_BROKEN_HYPHEN_RE = re.compile(r"[a-z]- [a-z]")  # "exem- plars": a line-break hyphen kept in the chunk
_GLUED_RE = re.compile(r"[A-Za-z]{25,}")
_CHART_WORDS_RE =re.compile(r"\b(chart|plot|graph|diagram|scatter|histogram|line graph)s?\b", re.I)


def tokens(s: str) -> list[str]:
    s = re.sub(r"-\s*\n\s*", "", s)  # join hyphenated line breaks
    return _TOKEN_RE.findall(s.lower())


def grams(toks: list[str]) -> list[tuple]:
    return [tuple(toks[i : i + N]) for i in range(len(toks) - N + 1)]


def share(gs, ref: set) -> float | None:
    return round(sum(g in ref for g in gs) / len(gs), 3) if gs else None


def _has_repeat(s: str, n: int = 10) -> bool:
    toks = tokens(s)
    seen = set()
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i : i + n])
        if g in seen:
            return True
        seen.add(g)
    return False


def missing_spans(toks: list[str], ref: set, min_len: int = 25, limit: int = 4) -> list[str]:
    """Longest runs of PDF text not found in any chunk."""
    hit = [False] * len(toks)
    for i, g in enumerate(grams(toks)):
        if g in ref:
            for j in range(i, i + N):
                hit[j] = True
    runs, start = [], None
    for i, h in enumerate(hit + [True]):
        if not h and start is None:
            start = i
        elif h and start is not None:
            if i - start >= min_len:
                runs.append((i - start, " ".join(toks[start:i])))
            start = None
    return [f"[{n} words] {s[:220]}" for n, s in sorted(runs, reverse=True)[:limit]]


def chunk_text(c: dict) -> str:
    parts = [c["text_for_embedding"] or "", c["caption"] or ""]
    if c["table_json"]:
        parts += [" ".join(map(str, c["table_json"].get("columns", [])))]
        parts += [" ".join(map(str, row)) for row in c["table_json"].get("rows", [])]
    return "\n".join(parts)


def load():
    with get_session() as s:
        docs = [dict(r._mapping) for r in s.execute(text("select doc_id, source, title, raw_object_uri from documents order by doc_id"))]
        chunks = [
            dict(r._mapping)
            for r in s.execute(
                text(
                    "select doc_id, modality, page_number, section_title, text_for_embedding, caption, table_json, image_uri "
                    "from chunks"
                )
            )
        ]
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)
    return docs, by_doc


def eval_paper(doc: dict, chunks: list[dict], tok) -> dict:
    pdf = fitz.open(doc["raw_object_uri"].removeprefix("file://"))
    pages = [p.get_text() for p in pdf]
    full = "\n".join(pages)

    # split the text into body / references / appendix, keeping the page of each part
    regions = {"body": [], "references": [], "appendix": []}  # lists of (page, text)
    where = "body"
    for i, p in enumerate(pages):
        rest, skip = p, 0
        while rest:
            if where == "body" and (m := _REFS_RE.search(rest)):
                regions["body"].append((i + 1, rest[: m.start()]))
                rest, where, skip = rest[m.start() :], "references", 1  # don't match the heading itself
            elif where == "references" and (m := _APPENDIX_RE.search(rest, skip)) and m.start() >= skip:
                regions["references"].append((i + 1, rest[: m.start()]))
                rest, where = rest[m.start() :], "appendix"
            else:
                regions[where].append((i + 1, rest))
                rest = ""

    def region_text(name: str) -> str:
        return "\n".join(t for _, t in regions[name])

    chunk_toks = [tokens(chunk_text(c)) for c in chunks]
    ref_chunks = {g for t in chunk_toks for g in grams(t)}
    pdf_grams = set(grams(tokens(full)))

    body_toks = tokens(region_text("body"))
    appendix_toks = tokens(region_text("appendix"))
    page_cov = [share(grams(tokens(p)), ref_chunks) for p in pages]

    out = {
        "doc_id": doc["doc_id"],
        "title": doc["title"][:80],
        "pages": len(pages),
        "appendix_from_page": regions["appendix"][0][0] if regions["appendix"] else None,
        "chunks": {m: sum(c["modality"] == m for c in chunks) for m in ("text", "table", "figure")},
        "words": {k: len(tokens(region_text(k))) for k in regions},
        "coverage_body": share(grams(body_toks), ref_chunks),
        "coverage_appendix": share(grams(appendix_toks), ref_chunks),
        "coverage_page1": page_cov[0],
        "coverage_by_page": page_cov,
        "missing_body_examples": missing_spans(body_toks, ref_chunks),
        "text_chunks_with_broken_hyphens": sum(
            bool(_BROKEN_HYPHEN_RE.search(c["text_for_embedding"])) for c in chunks if c["modality"] == "text"
        ),
        # the same 10 words twice in one chunk: overlapping layout boxes read twice
        "text_chunks_with_internal_repeat": sum(
            _has_repeat(c["text_for_embedding"]) for c in chunks if c["modality"] == "text"
        ),
        # "foldatatime,fromF0": spaces lost in extraction (the PDF's text layer has them)
        "text_chunks_with_glued_words": sum(
            bool(_GLUED_RE.search(c["text_for_embedding"])) for c in chunks if c["modality"] == "text"
        ),
    }

    # fidelity of text chunks
    fid = []
    for c, t in zip(chunks, chunk_toks):
        if c["modality"] == "text":
            fid.append((share(grams(tokens(c["text_for_embedding"])), pdf_grams), c["text_for_embedding"]))
    fid = [(f, t) for f, t in fid if f is not None]
    out["text_fidelity_mean"] = round(sum(f for f, _ in fid) / len(fid), 3) if fid else None
    out["text_chunks_fidelity_below_0.7"] = [f"{f:.2f} | {t[:160]}" for f, t in sorted(fid)[:5] if f < 0.7]

    # chunk shape
    texts = [c["text_for_embedding"] for c in chunks if c["modality"] == "text"]
    ntok = [len(tok("passage: " + t)["input_ids"]) for t in texts]
    out["text_chunk_chars"] = _dist([len(t) for t in texts])
    out["text_chunk_tokens"] = _dist(ntok)
    out["text_chunks_over_512_tokens"] = sum(n > 512 for n in ntok)
    out["text_chunks_under_200_chars"] = sum(len(t) < 200 for t in texts)
    out["text_chunks_no_section"] = sum(c["section_title"] is None for c in chunks if c["modality"] == "text")
    out["sections"] = sorted({c["section_title"] for c in chunks if c["section_title"]})[:40]

    tab_chunks = [c for c in chunks if c["modality"] == "table"]
    fig_chunks = [c for c in chunks if c["modality"] == "figure"]
    auto = [c for c in tab_chunks if (c["caption"] or "").startswith(AUTO_DESCRIPTION_PREFIX)]
    out["tables"] = {
        "body": _match_floats(_TABLE_CAP_RE, regions["body"], tab_chunks, tab_chunks),
        "appendix_captions": len(_captions(_TABLE_CAP_RE, regions["appendix"])),
        "chunks": len(tab_chunks),
        "auto_described": len(auto),
        "auto_described_as_chart": sum(bool(_CHART_WORDS_RE.search(c["caption"])) for c in auto),
        # caption text that isn't a caption, e.g. a body sentence "Table 2 gives the leaderboard"
        "odd_captions": [
            c["caption"][:70]
            for c in tab_chunks
            if c["caption"] and not c["caption"].startswith(AUTO_DESCRIPTION_PREFIX) and not _TABLE_CAP_RE.match(c["caption"])
        ],
        "detail": [_table_detail(c, pages) for c in tab_chunks],
    }
    out["figures"] = {
        "body": _match_floats(_FIG_CAP_RE, regions["body"], fig_chunks, tab_chunks),
        "appendix_captions": len(_captions(_FIG_CAP_RE, regions["appendix"])),
        "chunks": len(fig_chunks),
    }
    return out


def _captions(rx, region: list[tuple[int, str]]) -> dict[str, int]:
    """caption id -> page of its first caption-shaped line"""
    found = {}
    for page, t in region:
        for m in rx.finditer(t):
            found.setdefault(m.group(1).upper(), page)
    return found


def _match_floats(rx, region, own_chunks, table_chunks) -> dict:
    """For each table/figure captioned in the PDF body: stored with its caption, stored
    on that page without its caption, (figures) stored as a chart-like table, or not stored."""
    is_figure = own_chunks is not table_chunks
    status = {}
    for fid, page in sorted(_captions(rx, region).items()):
        on_page = [c for c in own_chunks if c["page_number"] == page]
        if any(c["caption"] and (m := rx.match(c["caption"])) and m.group(1).upper() == fid for c in own_chunks):
            status[fid] = "with caption"
        elif any(not (c["caption"] and rx.match(c["caption"])) for c in on_page):
            status[fid] = "on its page, caption not attached"
        elif is_figure and any(
            c["page_number"] == page and _CHART_WORDS_RE.search(c["caption"] or "") for c in table_chunks
        ):
            status[fid] = "stored as a table"
        else:
            status[fid] = f"not stored (p.{page})"
    return status


def _table_detail(c: dict, pages: list[str]) -> dict:
    tj = c["table_json"] or {}
    cells = [str(x).strip() for row in tj.get("rows", []) for x in row]
    nums = [n for x in cells for n in _NUM_RE.findall(x)]
    page_text = pages[c["page_number"] - 1] if c["page_number"] and c["page_number"] <= len(pages) else ""
    page_nums = set(_NUM_RE.findall(page_text))
    return {
        "page": c["page_number"],
        "caption": (c["caption"] or "")[:70],
        "shape": [len(tj.get("rows", [])), len(tj.get("columns", []))],
        "empty_cells": round(sum(not x for x in cells) / len(cells), 2) if cells else None,
        "numbers_found_on_page": round(sum(n in page_nums for n in nums) / len(nums), 2) if nums else None,
        "numbers_not_on_page": [n for n in nums if n not in page_nums][:8],
        "has_image": bool(c["image_uri"]),
    }


def _dist(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return {"min": xs[0], "median": xs[len(xs) // 2], "p90": xs[int(len(xs) * 0.9)], "max": xs[-1]}


def eval_gold(by_doc, paper_text) -> list[dict]:
    qs = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for q in qs:
        for src in q.get("sources", []):
            ev, doc = src.get("evidence"), src["doc_id"]
            if not ev:
                continue
            ev_n = " ".join(tokens(ev))
            chunks = by_doc.get(doc, [])
            hits = [c for c in chunks if ev_n in " ".join(tokens(chunk_text(c)))]
            rows.append(
                {
                    "q": q["id"],
                    "doc": doc,
                    "page": src.get("page"),
                    "modality": src.get("modality"),
                    "evidence": ev,
                    "in_pdf_text": ev_n in " ".join(tokens(paper_text.get(doc, ""))) if doc.startswith("arxiv") else None,
                    "in_chunk": bool(hits),
                    "chunk_modalities": sorted({c["modality"] for c in hits}),
                }
            )
    return rows


def eval_hf(docs, by_doc, tok) -> list[dict]:
    rows = []
    for d in docs:
        if d["source"] != "huggingface":
            continue
        hf_id = d["doc_id"].removeprefix("hf:")
        chunks = by_doc[d["doc_id"]]
        ref = {g for c in chunks for g in grams(tokens(chunk_text(c)))}
        try:
            r = requests.get(f"https://huggingface.co/{hf_id}/raw/main/README.md", timeout=20)
            readme = r.text if r.ok else ""
        except requests.RequestException:
            readme = ""
        body = re.sub(r"^---.*?---", "", readme, flags=re.S)  # YAML front matter
        rt = tokens(body)
        rows.append(
            {
                "doc_id": d["doc_id"],
                "chunks": len(chunks),
                "sections": [c["section_title"] for c in chunks if c["section_title"]],
                "chars": sum(len(c["text_for_embedding"]) for c in chunks),
                "readme_words": len(rt),
                "readme_kept": share(grams(rt), ref),
                "max_tokens": max(len(tok("passage: " + c["text_for_embedding"])["input_ids"]) for c in chunks),
            }
        )
    return rows


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ingestion_eval_results.json"
    tok = AutoTokenizer.from_pretrained(get_settings().local_embedding_model)
    docs, by_doc = load()
    papers, paper_text = [], {}
    for d in docs:
        if d["source"] == "arxiv":
            papers.append(eval_paper(d, by_doc[d["doc_id"]], tok))
            with fitz.open(d["raw_object_uri"].removeprefix("file://")) as pdf:
                paper_text[d["doc_id"]] = "\n".join(p.get_text() for p in pdf)
    result = {"papers": papers, "gold_evidence": eval_gold(by_doc, paper_text), "hf_cards": eval_hf(docs, by_doc, tok)}
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
