"""S2 / S3: dense retrieval with a sentence-transformers bi-encoder (bge-small or a fine-tuned copy).

Corpus embeddings are normalized, stored as float16 .npy files in cache/ and reused, so each model is
encoded once (the expensive step: ~54 min on a 2-thread CPU, a few minutes on a Colab T4).
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import numpy as np

from . import config as C


def _cache_name(model_name: str, max_len: int, doc_ids: list[str]) -> Path:
    tag = re.sub(r"[^a-zA-Z0-9]+", "_", str(model_name)).strip("_")[-60:]
    key = "\n".join(doc_ids)
    weights = sorted(Path(model_name).glob("*.safetensors")) if Path(model_name).is_dir() else []
    if weights:                                     # local (fine-tuned) model: retraining it invalidates the cache
        key += "".join(f"\n{w.name}:{w.stat().st_mtime_ns}" for w in weights)
    ids_hash = hashlib.md5(key.encode()).hexdigest()[:10]
    return C.CACHE / f"emb_{tag}_len{max_len}_{len(doc_ids)}_{ids_hash}.npy"


class DenseRetriever:
    def __init__(self, model_name: str = C.EMBED_MODEL, max_len: int = 256, query_prefix: str = C.BGE_QUERY_PREFIX,
                 batch_size: int = 128):
        from sentence_transformers import SentenceTransformer

        self.device = C.device()
        self.model_name = str(model_name)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.model.max_seq_length = max_len
        if self.device == "cuda":
            self.model.half()
        self.max_len, self.prefix, self.batch_size = max_len, query_prefix, batch_size
        self.doc_ids: list[str] = []
        self.emb = None
        self.encode_seconds = None

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        e = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=show_progress)
        return e.astype(np.float16)

    def index(self, doc_ids: list[str], texts: list[str], use_cache: bool = True) -> "DenseRetriever":
        self.doc_ids = list(doc_ids)
        path = _cache_name(self.model_name, self.max_len, self.doc_ids)
        if use_cache and path.exists():
            self.emb = np.load(path)
            print(f"Loaded cached embeddings {path.name}")
        else:
            t0 = time.time()
            self.emb = self.encode(texts, show_progress=True)
            self.encode_seconds = round(time.time() - t0, 1)
            if use_cache:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.emb)
            print(f"Encoded {len(texts):,} passages in {self.encode_seconds}s on {self.device}")
        return self

    def search(self, qids: list[str], qtexts: list[str], k: int = 100) -> dict:
        import torch

        q = self.encode([self.prefix + t for t in qtexts])
        dev = self.device if self.device == "cuda" else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        E = torch.from_numpy(self.emb).to(dev, dtype=dtype)
        k = min(k, len(self.doc_ids))
        out = {}
        for start in range(0, len(qids), 256):
            Q = torch.from_numpy(q[start:start + 256]).to(dev, dtype=dtype)
            scores, idx = torch.topk(Q @ E.T, k=k, dim=1)
            scores, idx = scores.float().cpu().numpy(), idx.cpu().numpy()
            for j in range(len(Q)):
                out[qids[start + j]] = [(self.doc_ids[i], float(s)) for i, s in zip(idx[j], scores[j])]
        return out
