"""HTTP API and web page.   uvicorn docproof.api:app"""
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import llm
from .answer import answer
from .ingest import IngestError, from_bytes, load_folder
from .search import BgeEmbedder, Index, make_embedder

log = logging.getLogger("docproof")
ROOT = Path(__file__).resolve().parent.parent
MAX_MB = int(os.getenv("MAX_MB", "10"))
MAX_FILES, MAX_BYTES = 3, MAX_MB * 1024 * 1024
# Lower these on a small server: every upload is held in memory.
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "4000"))
MAX_COLLECTIONS, TTL = int(os.getenv("MAX_COLLECTIONS", "10")), 3600


def demo_index(embedder) -> Index:
    ready = os.getenv("PREBUILT_INDEX")
    if ready and embedder.name == "lsa" and Path(ready).is_file():
        return Index.load(Path(ready))
    return Index(load_folder(Path(os.getenv("CORPUS", ROOT / "data/corpus"))), embedder, cache=True)


class Limiter:
    """Protects a free model quota. Past the limit, answers fall back to quotes."""

    def __init__(self, per_minute: int, per_day: int):
        self.limits, self.calls, self.lock = ((60, per_minute), (86400, per_day)), deque(), threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] > 86400:
                self.calls.popleft()
            if any(sum(now - t < span for t in self.calls) >= n for span, n in self.limits):
                return False
            self.calls.append(now)
            return True


class Collections:
    """Uploaded documents live in memory only, for an hour, behind a random id."""

    def __init__(self):
        self.items: OrderedDict[str, tuple[float, Index, list[str]]] = OrderedDict()
        self.lock = threading.Lock()

    def add(self, index: Index, names: list[str]) -> str:
        cid = secrets.token_urlsafe(16)
        with self.lock:
            self.items[cid] = (time.monotonic(), index, names)
            while len(self.items) > MAX_COLLECTIONS:
                self.items.popitem(last=False)
        return cid

    def get(self, cid: str) -> Index:
        with self.lock:
            for k in [k for k, (t, *_) in self.items.items() if time.monotonic() - t > TTL]:
                del self.items[k]
            if cid not in self.items:
                raise HTTPException(404, "These documents have expired. Please upload them again.")
            return self.items[cid][1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state
    llm.load_env_file()
    s.model = llm.from_env()
    s.embedder = make_embedder()
    s.demo = demo_index(s.embedder)
    s.uploads = Collections()
    s.limiter = Limiter(int(os.getenv("MODEL_PER_MINUTE", "10")), int(os.getenv("MODEL_PER_DAY", "200")))
    s.build = threading.Semaphore(1)  # one upload is indexed at a time, to bound memory
    yield


app = FastAPI(title="DocProof", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    collection: str | None = Field(None, max_length=64)


@app.get("/api/health")
def health(request: Request):
    s = request.app.state
    return {"ok": True, "chunks": len(s.demo.chunks), "pages": len({c.doc for c in s.demo.chunks}),
            "embedder": s.embedder.name, "max_mb": MAX_MB, "model": s.model.model if s.model else None}


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    s = request.app.state
    index = s.uploads.get(body.collection) if body.collection else s.demo
    start, notice = time.perf_counter(), None
    model = s.model
    if model and not s.limiter.allow():
        model, notice = None, "Model limit reached, so these are direct quotes."
    try:
        result = answer(index, body.question, model)
    except llm.ModelError as e:
        log.warning("%s", e)
        notice = "The model is unavailable, so these are direct quotes."
        result = answer(index, body.question)
    return {**vars(result), "notice": notice, "ms": round(1000 * (time.perf_counter() - start))}


@app.post("/api/upload")
def upload(request: Request, files: list[UploadFile] = File(...)):
    s = request.app.state
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Upload up to {MAX_FILES} files at a time.")
    chunks, names, total = [], [], 0
    if not s.build.acquire(timeout=30):
        raise HTTPException(503, "Busy with another upload. Try again in a moment.")
    try:
        for f in files:
            data = f.file.read(MAX_BYTES + 1 - total)
            total += len(data)
            if total > MAX_BYTES:
                raise HTTPException(413, f"The upload limit is {MAX_MB} MB in total.")
            name = Path((f.filename or "document").replace("\\", "/")).name[:120]
            try:
                chunks += from_bytes(name, data)
            except IngestError as e:
                raise HTTPException(400, f"{name}: {e}") from e
            names.append(name)
        if len(chunks) > MAX_CHUNKS:
            raise HTTPException(413, "These documents are too long for this demo. Try a shorter file.")
        # LSA learns from its documents, so each collection needs its own.
        index = Index(chunks, s.embedder if isinstance(s.embedder, BgeEmbedder) else make_embedder("lsa"))
    finally:
        s.build.release()
    return {"collection": s.uploads.add(index, names), "files": names, "chunks": len(chunks)}


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "web/index.html")
