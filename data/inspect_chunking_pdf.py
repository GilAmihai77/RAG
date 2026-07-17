"""Inspect how a PDF turns into retrievable chunks: run the same
rag.parsing.pdf_parser.parse_pdf() + rag.pipeline.chunking.chunk_text_elements()
the ingestion pipeline uses, then print every resulting text chunk (section
title, page, char count, full text) plus a summary of table/figure elements.

Lets front-matter/noise-filtering changes (Header/Footer/Formula drop, short-
OCR-fragment drop, front-matter skip, heading-gated section tracking) be
verified against real output instead of re-reading code.

Usage:
    python data/inspect_chunking_pdf.py [--pdf PATH]
"""
import argparse
import textwrap
from pathlib import Path

import fitz  # pymupdf -- unused directly, but must be imported before unstructured's
# onnxruntime-backed layout model or its DLL init fails on this machine (see
# data/inspect_page.py, which hits the same ordering requirement)

from rag.parsing.pdf_parser import parse_pdf
from rag.parsing.tables import table_embedding_text, table_to_json
from rag.pipeline.chunking import chunk_text_elements

DEFAULT_PDF = Path(__file__).parent / "objects" / "sample_5pages.pdf"
OUT_DIR = Path(__file__).parent / "objects" / "chunking_inspections"
WRAP_WIDTH = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF path (default: sample_5pages.pdf)")
    parser.add_argument("--width", type=int, default=WRAP_WIDTH, help="wrap chunk text to this many columns")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {args.pdf} with parse_pdf()...", flush=True)
    elements = parse_pdf(args.pdf)

    text_elements = [e for e in elements if e.modality == "text"]
    table_elements = [e for e in elements if e.modality == "table"]
    figure_elements = [e for e in elements if e.modality == "figure"]
    chunks = chunk_text_elements(elements)

    dump_path = OUT_DIR / f"{args.pdf.stem}_chunks.txt"
    with open(dump_path, "w", encoding="utf-8") as f:
        def w(line):
            f.write(line + "\n")
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)

        w(f"=== summary ===")
        w(f"text elements: {len(text_elements)}  table elements: {len(table_elements)}  figure elements: {len(figure_elements)}")
        w(f"text chunks (after chunk_text_elements): {len(chunks)}")
        w("")

        for i, c in enumerate(chunks):
            w(f"=== chunk[{i}] page={c.page_number} section_title={c.section_title!r} chars={len(c.text)} ===")
            w(textwrap.fill(c.text, width=args.width))
            w("")

        for i, el in enumerate(table_elements):
            w(f"=== table[{i}] page={el.page_number} caption={el.caption!r} ===")
            embed_text = table_embedding_text(el.caption, table_to_json(el))
            w(f"--- embedding text ({'VLM-summary fallback at ingest' if not embed_text else 'semantic'}) ---")
            for line in embed_text.splitlines():
                w(textwrap.fill(line, width=args.width))
            w("--- raw grid text (context-only, never embedded) ---")
            w(textwrap.fill(el.text, width=args.width))
            w("")

        for i, el in enumerate(figure_elements):
            w(f"=== figure[{i}] page={el.page_number} caption={el.text!r} image_path={el.image_path} ===")
            w("")

    print(f"saved chunk dump: {dump_path}", flush=True)


if __name__ == "__main__":
    main()
