"""Hybrid search: BM25 for exact words, vectors for meaning, then a reranker."""
import hashlib
import importlib.util
import logging
import math
import os
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .ingest import Chunk
from .text import tokens

log = logging.getLogger("docproof")
CACHE = Path(__file__).resolve().parent.parent / ".cache"


class LsaEmbedder:
    """Vectors learned from the documents themselves. No download, no GPU."""
    name = "lsa"

    def __init__(self, dims: int = 256):
        self.dims = dims

    def fit(self, texts: list[str], cache: bool = False) -> np.ndarray:
        self.tfidf = TfidfVectorizer(analyzer=tokens, sublinear_tf=True)
        m = self.tfidf.fit_transform(texts)
        # With few chunks, squeezing the vectors only loses information.
        self.svd = TruncatedSVD(self.dims, random_state=0) if min(m.shape) > self.dims else None
        return self._out(self.svd.fit_transform(m) if self.svd else m.toarray())

    def query(self, text: str) -> np.ndarray:
        m = self.tfidf.transform([text])
        return self._out(self.svd.transform(m) if self.svd else m.toarray())

    @staticmethod
    def _out(x):
        return normalize(x).astype("float32")


class BgeEmbedder:
    """Neural sentence vectors through fastembed (downloads the model once)."""
    name = "bge"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.model_name, self.model = model, TextEmbedding(model)

    def fit(self, texts: list[str], cache: bool = False) -> np.ndarray:
        """With cache, vectors are kept on disk so the next start is quick.
        Never used for uploads, which must stay in memory only."""
        key = hashlib.sha256("\0".join([self.model_name, *texts]).encode()).hexdigest()[:24]
        file = CACHE / f"{key}.npy"
        if cache and file.is_file():
            try:
                vecs = np.load(file)
                if len(vecs) == len(texts):
                    return vecs
            except (OSError, ValueError, EOFError):
                log.warning("ignoring a damaged cache file: %s", file.name)
        vecs = normalize(np.array(list(self.model.embed(texts)))).astype("float32")
        if cache:
            CACHE.mkdir(exist_ok=True)
            tmp = file.with_suffix(".tmp.npy")
            np.save(tmp, vecs)
            os.replace(tmp, file)
        return vecs

    def query(self, text: str) -> np.ndarray:
        return normalize(np.array(list(self.model.query_embed(text)))).astype("float32")


def make_embedder(kind: str | None = None):
    """'auto' uses neural vectors when fastembed is installed, else LSA."""
    kind = (kind or os.getenv("EMBEDDER") or "auto").lower()
    if kind not in ("auto", "lsa", "bge"):
        raise ValueError(f"EMBEDDER must be 'auto', 'lsa' or 'bge', not {kind!r}")
    if kind == "lsa" or (kind == "auto" and not importlib.util.find_spec("fastembed")):
        return LsaEmbedder()
    try:
        return BgeEmbedder()
    except Exception as e:  # usually no internet for the first download
        if kind == "bge":
            raise
        log.warning("neural model unavailable (%s), using LSA", type(e).__name__)
        return LsaEmbedder()


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float   # share of the question's meaning-bearing words found here


class Index:
    K1, B = 1.2, 0.6
    POOL, RRF_K, COVER = 40, 60, 0.4   # chosen on the dev split

    def __init__(self, chunks: list[Chunk], embedder=None, cache: bool = False):
        if not chunks:
            raise ValueError("cannot index zero chunks")
        self.chunks = chunks
        self.embedder = embedder or make_embedder()
        texts = [c.searchable for c in chunks]
        toks = [tokens(t) for t in texts]
        self.sets = [set(t) for t in toks]
        self.vocab: dict[str, int] = {}
        df, rows, cols, vals = Counter(), [], [], []
        avg = sum(map(len, toks)) / len(toks) or 1
        for i, t in enumerate(toks):
            norm = self.K1 * (1 - self.B + self.B * len(t) / avg)
            for w, f in Counter(t).items():
                df[w] += 1
                rows.append(i)
                cols.append(self.vocab.setdefault(w, len(self.vocab)))
                vals.append(f * (self.K1 + 1) / (f + norm))
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
        self.max_idf = math.log(1 + (n + .5) / .5)
        self.bm = csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab))).tocsc()
        vecs = self.embedder.fit(texts, cache)
        self.faiss = faiss.IndexFlatIP(vecs.shape[1])
        self.faiss.add(vecs)

    # --- saving a ready-made index, used by the Docker image ----------------
    def __getstate__(self):
        return {**self.__dict__, "faiss": faiss.serialize_index(self.faiss)}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.faiss = faiss.deserialize_index(state["faiss"])

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "Index":
        """Only for a file this project built itself: pickle can run code."""
        return pickle.loads(path.read_bytes())

    # --- the two retrievers -------------------------------------------------
    def bm25(self, q: str, k: int) -> list[int]:
        s = np.zeros(len(self.chunks))
        for w in set(tokens(q)):
            if w in self.vocab:
                s += self.idf[w] * self.bm[:, self.vocab[w]].toarray().ravel()
        top = np.argsort(-s, kind="stable")[:k]
        return [int(i) for i in top if s[i] > 0]

    def dense(self, q: str, k: int) -> list[int]:
        s, ids = self.faiss.search(self.embedder.query(q), min(k, len(self.chunks)))
        return [int(i) for v, i in zip(s[0], ids[0]) if i >= 0 and v > 0]

    # --- fusion and reranking -----------------------------------------------
    def weight(self, w: str) -> float:
        # A word the documents never use is the strongest sign that the
        # answer is not in them, so it gets the highest weight.
        return self.idf.get(w, self.max_idf)

    def coverage(self, q_words: set[str], found: set[str]) -> float:
        total = sum(map(self.weight, q_words))
        return sum(self.weight(w) for w in q_words if w in found) / total if total else 0.0

    def search(self, q: str, k: int = 5, mode: str = "rerank") -> list[Hit]:
        qw = set(tokens(q))
        if not qw:
            return []
        lists = {"bm25": [self.bm25(q, self.POOL)], "dense": [self.dense(q, self.POOL)]}.get(
            mode) or [self.bm25(q, self.POOL), self.dense(q, self.POOL)]
        fused: dict[int, float] = {}
        for ids in lists:
            for r, i in enumerate(ids):
                fused[i] = fused.get(i, 0) + 1 / (self.RRF_K + r)
        cov = {i: self.coverage(qw, self.sets[i]) for i in fused}
        if mode == "rerank" and fused:
            top = max(fused.values())
            fused = {i: s / top + self.COVER * cov[i] for i, s in fused.items()}
        order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [Hit(self.chunks[i], fused[i], cov[i]) for i in order]
