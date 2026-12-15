"""Same retrieved context per question, table blocks shown three ways: both / image only / grid only."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

sys.path.insert(0, ".")
from rag import generation as g
from rag.retrieval.context import build_context

RUNS = 4
# key facts an answer must contain (all must appear)
KEYS = {
    "q05": ["14.74"],
    "q06": ["Opus 5.5", "24.3"],
    "q07": ["77.4"],
    "q08": ["79.98", "75.95"],
    "q15": ["29", "3.4", "339", "72.27"],
    "q17": ["37.4", "0.5"],
}
Q = {q["id"]: q for q in json.load(open("eval/questions.json", encoding="utf-8"))}


def variants(blocks):
    out = {"both": blocks}
    out["image"] = [replace(b, text=b.source.caption or "(table shown in the image)") if b.modality == "table" else b for b in blocks]
    out["grid"] = [replace(b, image_bytes=None) if b.modality == "table" else b for b in blocks]
    return out


parts, info = {}, {}
for qid in KEYS:
    q = Q[qid]["question"]
    chunks = g.retrieve_context(q, 6, None)
    blocks = build_context(chunks, include_images=True)
    info[qid] = [f"{b.modality} p{b.source.page_number} {(b.source.caption or '')[:50]} img={b.image_bytes is not None}" for b in blocks]
    for v, bl in variants(blocks).items():
        parts[(qid, v)] = g.prompt_parts(q, chunks, bl)


def run(a):
    qid, v, n = a
    for _ in range(3):
        try:
            ans = g.generate(parts[(qid, v)])
            break
        except Exception as e:
            ans = "ERR " + repr(e)
    ok = all(k.lower() in ans.lower() for k in KEYS[qid])
    return dict(q=qid, v=v, n=n, ok=ok, a=ans)


with ThreadPoolExecutor(4) as ex:
    R = list(ex.map(run, [(q, v, n) for q in KEYS for v in ("both", "image", "grid") for n in range(RUNS)]))
json.dump({"context": info, "runs": R}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for qid in KEYS:
    print(qid, {v: sum(r["ok"] for r in R if r["q"] == qid and r["v"] == v) for v in ("both", "image", "grid")}, "/", RUNS)
    for line in info[qid]:
        print("    ", line)
