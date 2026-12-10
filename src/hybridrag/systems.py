"""Build the six systems from their frozen settings, so dev scripts, the test script and the demo
all run exactly the same code."""
from __future__ import annotations

from . import config as C
from .bm25 import BM25Retriever
from .data import Dataset
from .fusion import fuse

_cache: dict = {}


def bm25(data: Dataset, cfg: dict | None = None) -> BM25Retriever:
    cfg = cfg or C.load_frozen("bm25")
    key = ("bm25", cfg["k1"], cfg["b"], cfg["normalize_identifiers"], len(data.doc_ids))
    if key not in _cache:
        _cache[key] = BM25Retriever(cfg["k1"], cfg["b"], cfg["normalize_identifiers"]).index(data.doc_ids, data.texts())
    return _cache[key]


def dense(data: Dataset, cfg: dict):
    from .dense import DenseRetriever

    key = ("dense", cfg["model"], cfg["max_len"], len(data.doc_ids))
    if key not in _cache:
        local = C.ROOT / cfg["model"]          # fine-tuned models are stored relative to the repo root
        model = str(local) if local.exists() else cfg["model"]
        _cache[key] = DenseRetriever(model, max_len=cfg["max_len"]).index(data.doc_ids, data.texts())
    return _cache[key]


def reranker(cfg: dict | None = None):
    from .rerank import CrossEncoderReranker

    cfg = cfg or C.load_frozen("rerank")
    key = ("rerank", cfg["model"], cfg["max_len"])
    if key not in _cache:
        _cache[key] = CrossEncoderReranker(cfg["model"], max_len=cfg["max_len"])
    return _cache[key]


def run_all(data: Dataset, qids: list[str], qtexts: list[str], systems=None, k: int = C.TOPK) -> dict:
    """Run the requested systems (default: all six) from frozen configs. Returns {system: run}."""
    systems = systems or [C.S1, C.S2, C.S3, C.S4P, C.S4, C.S5]
    need = set(systems)
    if C.S5 in need:
        need.add(C.S4)
    if C.S4 in need:
        need |= {C.S1, C.S3}
    if C.S4P in need:
        need |= {C.S1, C.S2}
    out = {}
    if C.S1 in need:
        out[C.S1] = bm25(data).search(qids, qtexts, k)
    if C.S2 in need:
        out[C.S2] = dense(data, C.load_frozen("dense_s2")).search(qids, qtexts, k)
    if C.S3 in need:
        out[C.S3] = dense(data, C.load_frozen("dense_s3")).search(qids, qtexts, k)
    if C.S4P in need:
        out[C.S4P] = fuse(out[C.S1], out[C.S2], C.load_frozen("fusion_s4p"), k)
    if C.S4 in need:
        out[C.S4] = fuse(out[C.S1], out[C.S3], C.load_frozen("fusion_s4"), k)
    if C.S5 in need:
        cfg = C.load_frozen("rerank")
        qmap = dict(zip(qids, qtexts))
        out[C.S5] = reranker(cfg).rerank(out[C.S4], qmap, data.docs, depth=cfg["depth"],
                                             alpha=cfg.get("alpha", 0.0))
    return {s: out[s] for s in systems}
