FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY docproof docproof
COPY data data
COPY scripts scripts
RUN python scripts/build_index.py /app/index.pkl && useradd -m app
USER app
# Sized for a 512 MB server: LSA search, one thread, few and short uploads.
ENV PORT=8000 EMBEDDER=lsa PREBUILT_INDEX=/app/index.pkl MAX_CHUNKS=600 MAX_COLLECTIONS=3 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
CMD ["sh", "-c", "exec uvicorn docproof.api:app --host 0.0.0.0 --port $PORT"]
