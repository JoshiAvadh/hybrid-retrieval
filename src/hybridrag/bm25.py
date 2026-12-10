"""S1: BM25 with bm25s (lowercase, English stop words, Snowball stemming), optional identifier normalization (P8)."""
from __future__ import annotations

import bm25s

from .preprocess import normalize_identifiers


def _stemmer():
    try:
        import Stemmer
        return Stemmer.Stemmer("english")
    except ImportError:
        print("PyStemmer not installed: BM25 runs without stemming")
        return None


class BM25Retriever:
    def __init__(self, k1: float = 1.2, b: float = 0.75, normalize_ids: bool = False):
        self.k1, self.b, self.normalize_ids = k1, b, normalize_ids
        self.stemmer = _stemmer()
        self.model = None
        self.doc_ids: list[str] = []

    def _tokenize(self, texts):
        if self.normalize_ids:
            texts = [normalize_identifiers(t) for t in texts]
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def index(self, doc_ids: list[str], texts: list[str]) -> "BM25Retriever":
        self.doc_ids = list(doc_ids)
        self.model = bm25s.BM25(k1=self.k1, b=self.b)
        self.model.index(self._tokenize(texts), show_progress=False)
        return self

    def search(self, qids: list[str], qtexts: list[str], k: int = 100) -> dict:
        k = min(k, len(self.doc_ids))
        idx, scores = self.model.retrieve(self._tokenize(qtexts), k=k, show_progress=False)
        # Passages with score 0 share no term with the query; they are dropped so they cannot
        # earn rank-based credit in fusion.
        return {
            q: [(self.doc_ids[int(i)], float(s)) for i, s in zip(idx[j], scores[j]) if s > 0]
            for j, q in enumerate(qids)
        }
