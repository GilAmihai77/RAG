import time, tempfile
from pathlib import Path
from rag.parsing.pdf_parser import parse_pdf

tmp_dir = Path(tempfile.mkdtemp(prefix="timing2_"))
pdf_path = Path("/data/objects/sample_5pages.pdf")

start = time.perf_counter()
elements = parse_pdf(pdf_path, strategy="hi_res", image_output_dir=tmp_dir / "images")
elapsed = time.perf_counter() - start

print(f"SEPARATE_RUN_TOTAL_SECONDS={elapsed:.2f}")
print(f"PAGES=5")
print(f"AVG_PER_PAGE={elapsed/5:.2f}")
