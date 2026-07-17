"""Inspect a handful of Hugging Face model cards: run the same
rag.sources.huggingface.discover_models() filter+parse the ingestion pipeline
uses, then print each result's raw HfApi model info alongside the parsed
HFModelCard fields (title, description, retrieval_text, ...).

Mirrors data/inspect_page.py's "raw source output next to what the pipeline
derives from it" -- there it's unstructured's raw elements vs. ParsedElement;
here it's HfApi's raw model info vs. HFModelCard.

Usage:
    python data/inspect_model_cards.py [--n N] [--min-downloads N] [--cutoff-year Y]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi

from rag.sources.huggingface import discover_models, semantic_tags

OUT_DIR = Path(__file__).parent / "objects" / "model_card_inspections"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5, help="number of model cards to inspect")
    parser.add_argument("--min-downloads", type=int, default=1000)
    parser.add_argument("--cutoff-year", type=int, default=2023, help="only consider models created on/after Jan 1 of this year")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = datetime(args.cutoff_year, 1, 1)

    print(f"Running discover_models() (min_downloads={args.min_downloads}, created>={args.cutoff_year})...", flush=True)
    cards = discover_models(cutoff_date=cutoff, min_downloads=args.min_downloads, limit=2000)
    sample = cards[: args.n]
    print(f"discover_models found {len(cards)} matching models; inspecting first {len(sample)}\n", flush=True)

    api = HfApi()
    dump_path = OUT_DIR / "sample_model_cards.txt"
    with open(dump_path, "w", encoding="utf-8") as f:
        def w(line):
            f.write(line + "\n")
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)

        for card in sample:
            info = api.model_info(card.hf_id)
            w(f"=== {card.hf_id} ===")
            w(f"[raw] downloads={info.downloads} likes={info.likes} tags={info.tags}")
            w(f"[raw] created_at={info.created_at} last_modified={info.lastModified}")
            w(f"[raw] cardData={json.dumps(info.cardData or {}, indent=2, default=str)[:2000]}")
            w("")
            w(f"[parsed] title={card.title!r}")
            w(f"[parsed] pipeline_tag={card.pipeline_tag!r} base_model={card.base_model!r} datasets={card.datasets}")
            w(f"[parsed] semantic_tags={semantic_tags(card.tags)}")
            w(f"[parsed] paper_arxiv_id={card.paper_arxiv_id}")
            w(f"[parsed] description={card.description!r}")
            w(f"[parsed] intended_use={card.intended_use!r}")
            w(f"[parsed] limitations={card.limitations!r}")
            w(f"[parsed] training_summary={card.training_summary!r}")
            w(f"[parsed] retrieval_text={card.retrieval_text!r}")
            w("")

    print(f"saved raw+parsed dump: {dump_path}", flush=True)


if __name__ == "__main__":
    main()
