FROM python:3.11-slim

# unstructured's hi_res PDF strategy shells out to poppler/tesseract; libgl1 is
# needed by opencv (a transitive dep of unstructured's table/figure detection).
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY rag/ ./rag/
COPY alembic/ ./alembic/
COPY alembic.ini ./

# Plain `pip install torch` on Linux pulls the CUDA build by default (several
# GB of bundled nvidia-* wheels) even though this container has no GPU --
# install the CPU-only wheels first so the later `pip install .` finds them
# already satisfied instead of replacing them. torchvision must come from the
# same CPU index as torch: a default (CUDA-targeted) torchvision wheel paired
# with a +cpu torch build breaks at import with "operator torchvision::nms
# does not exist" (ABI mismatch), even when their version numbers match.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir .

ENTRYPOINT ["rag"]
CMD ["--help"]
