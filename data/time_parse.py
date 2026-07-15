import time, tempfile
from pathlib import Path
from rag.parsing.pdf_parser import parse_pdf

tmp_dir = Path(tempfile.mkdtemp(prefix="timing_"))
pdf_path = Path("/data/objects/sample_5pages.pdf")

start = time.perf_counter()
elements = parse_pdf(pdf_path, strategy="hi_res", image_output_dir=tmp_dir / "images" / "cold")
cold_elapsed = time.perf_counter() - start

start = time.perf_counter()
elements2 = parse_pdf(pdf_path, strategy="hi_res", image_output_dir=tmp_dir / "images" / "warm")
warm_elapsed = time.perf_counter() - start

print(f"COLD_TOTAL_SECONDS={cold_elapsed:.2f}")
print(f"WARM_TOTAL_SECONDS={warm_elapsed:.2f}")
print(f"PAGES=5")
print(f"WARM_AVG_PER_PAGE={warm_elapsed/5:.2f}")
print(f"MODEL_LOAD_OVERHEAD={cold_elapsed - warm_elapsed:.2f}")
print(f"ELEMENTS={len(elements)} {len(elements2)}")
