import fitz  # pymupdf
src = fitz.open("/data/objects/arxiv/2607.11883v1.pdf")
out = fitz.open()
out.insert_pdf(src, from_page=0, to_page=4)
out.save("/data/objects/sample_5pages.pdf")
print("pages:", out.page_count)
