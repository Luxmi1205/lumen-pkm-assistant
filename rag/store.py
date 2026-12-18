"""Steps 2-3: indexing, persistence and advanced retrieval."""
import hashlib, json, math, re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import numpy as np
from .ingest import extract, chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)

@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def bm25(query, texts, k1=1.5, b=0.75):
    """Keyword relevance: rare words count more, long chunks are penalised."""
    docs = [Counter(tokenize(t)) for t in texts]
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    scores = []
    for d in docs:
        s = 0.0
        for w in set(tokenize(query)):
            df = sum(w in x for x in docs)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            s += idf * d[w] * (k1 + 1) / (d[w] + k1 * (1 - b + b * sum(d.values()) / avg))
        scores.append(s)
    return scores

def rrf(rankings, c=60):
    """Reciprocal Rank Fusion: merge ranked lists using positions, not raw scores."""
    total = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            total[i] += 1 / (c + rank)
    return [i for i, _ in total.most_common()]

class KnowledgeBase:
    def __init__(self, folder="storage", use_dense=True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.use_dense = use_dense
        self.chunks, self.vectors = [], None
        meta = self.folder / "chunks.json"
        if meta.exists():  # survives restarts
            self.chunks = json.loads(meta.read_text())
            if use_dense and self.chunks:
                self.vectors = np.load(self.folder / "vectors.npy")

    def _encode(self, texts):
        return np.asarray(embedder().encode(texts, normalize_embeddings=True), dtype="float32")

    def _save(self):
        (self.folder / "chunks.json").write_text(json.dumps(self.chunks))
        if self.vectors is not None:
            np.save(self.folder / "vectors.npy", self.vectors)

    def files(self):
        return sorted({c["filename"] for c in self.chunks})

    def add(self, filename, data):
        """Index one file. Returns number of new chunks (0 = already indexed)."""
        doc_id = hashlib.sha256(data).hexdigest()[:12]
        if any(c["doc_id"] == doc_id and c["filename"] == filename for c in self.chunks):
            return 0
        new = chunk(extract(filename, data))
        now = datetime.now(timezone.utc).isoformat()
        for n, c in enumerate(new):
            c.update(doc_id=doc_id, filename=filename, chunk_id=f"{doc_id}-{n}", uploaded=now)
        vecs = self._encode([c["text"] for c in new]) if self.use_dense else None
        self.delete(filename)  # a changed file replaces its old version
        self.chunks += new
        if vecs is not None:
            self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        self._save()
        return len(new)

    def delete(self, filename):
        keep = [i for i, c in enumerate(self.chunks) if c["filename"] != filename]
        if self.vectors is not None:
            self.vectors = self.vectors[keep] if keep else None
        self.chunks = [self.chunks[i] for i in keep]
        self._save()

    def search(self, query, mode="rerank", k=5):
        """mode: dense | bm25 | hybrid | rerank. Returns (chunks, best cosine)."""
        if not self.chunks:
            return [], 0.0
        texts = [c["text"] for c in self.chunks]
        n = min(20, len(texts))  # candidates per retriever
        rankings, best = [], None
        if mode != "bm25":
            import faiss
            index = faiss.IndexFlatIP(self.vectors.shape[1])  # inner product = cosine here
            index.add(self.vectors)
            sims, ids = index.search(self._encode([query]), n)
            rankings.append(ids[0].tolist())
            best = float(sims[0][0])
        if mode != "dense":
            s = bm25(query, texts)
            rankings.append([i for i in np.argsort(s)[::-1][:n].tolist() if s[i] > 0])
        ids = rrf(rankings)[:n]
        if mode == "rerank" and ids:
            scores = reranker().predict([(query, texts[i]) for i in ids])
            ids = [ids[j] for j in np.argsort(scores)[::-1]]
        return [self.chunks[i] for i in ids[:k]], best
