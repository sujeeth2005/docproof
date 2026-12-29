FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY docproof docproof
COPY data data
RUN useradd -m app
USER app
ENV PORT=8000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "exec uvicorn docproof.api:app --host 0.0.0.0 --port $PORT"]
