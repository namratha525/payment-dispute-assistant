"""Steps 2b-3: embed and store the sections in Chroma, then search them three ways."""
import hashlib
import os
import re
from pathlib import Path

import chromadb
import snowballstemmer
from rank_bm25 import BM25Okapi

from .chunking import load_chunks

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DB_DIR = Path(os.getenv("CHROMA_DIR", Path(__file__).resolve().parent.parent / ".chroma"))
METHODS = ("keyword", "embeddings", "hybrid")
RRF_K = 60  # standard reciprocal-rank-fusion constant, not tuned on the test set
POOL = 20   # how many results each method hands to the fusion step
STOPWORDS = set("a an and are as at be by can do does for from has have how i if in is it its me my "
                "of on or so that the their they this to was what when which will with you your".split())


STEMMER = snowballstemmer.stemmer("english")  # so "refunded" matches "refund"


def tokenize(text):
    words = re.findall(r"\$?[a-z0-9]+", text.lower())
    return STEMMER.stemWords([w for w in words if w not in STOPWORDS])


class Retriever:
    def __init__(self, chunks=None, db_dir=DB_DIR, model=EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # slow import

        self.chunks = chunks or load_chunks()
        self.by_id = {c.id: c for c in self.chunks}
        self.model = SentenceTransformer(model, device="cpu")
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in self.chunks])
        self.collection = self._index(db_dir, model)

    def _embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def _index(self, db_dir, model):
        """Open the stored index, building it only when the text or model has changed."""
        text = model + "".join(c.id + c.search_text for c in self.chunks)
        name = "policies-" + hashlib.sha256(text.encode()).hexdigest()[:16]
        client = chromadb.PersistentClient(path=str(db_dir))
        col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        if col.count() != len(self.chunks):
            col.upsert(
                ids=[c.id for c in self.chunks],
                documents=[c.text for c in self.chunks],
                metadatas=[{"cite": c.cite, "title": c.title, "url": c.url} for c in self.chunks],
                embeddings=self._embed([c.search_text for c in self.chunks]),
            )
        return col

    def keyword(self, question, k):
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i].id, float(scores[i])) for i in order if scores[i] > 0]

    def embeddings(self, question, k):
        r = self.collection.query(query_embeddings=self._embed([question]), n_results=k)
        return [(i, 1 - d) for i, d in zip(r["ids"][0], r["distances"][0])]

    def hybrid(self, question, k):
        fused = {}
        for results in (self.keyword(question, POOL), self.embeddings(question, POOL)):
            for rank, (cid, _) in enumerate(results, 1):
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def search(self, question, k=5, method="embeddings"):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        return [self.by_id[cid] for cid, _ in getattr(self, method)(question, k)]
