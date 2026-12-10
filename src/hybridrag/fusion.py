"""S4 / S4': fusion of a BM25 list and a dense list.

Two families, both tuned on dev only:
  * weighted reciprocal rank fusion  score(d) = w / (k + rank_dense) + (1 - w) / (k + rank_bm25)   [8]
  * convex combination of per-query min-max normalized scores  alpha * dense + (1 - alpha) * bm25   [9]
A passage missing from one list gets no contribution from that list.
"""
from __future__ import annotations

from collections import defaultdict


def rrf(bm25_run: dict, dense_run: dict, k: int = 60, w_dense: float = 0.5, topk: int = 100) -> dict:
    out = {}
    for q in set(bm25_run) | set(dense_run):
        s = defaultdict(float)
        for r, (d, _) in enumerate(dense_run.get(q, []), 1):
            s[d] += w_dense / (k + r)
        for r, (d, _) in enumerate(bm25_run.get(q, []), 1):
            s[d] += (1 - w_dense) / (k + r)
        out[q] = sorted(s.items(), key=lambda x: -x[1])[:topk]
    return out


def _minmax(ranked):
    if not ranked:
        return {}
    vals = [s for _, s in ranked]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {d: 1.0 for d, _ in ranked}
    return {d: (s - lo) / (hi - lo) for d, s in ranked}


def convex(bm25_run: dict, dense_run: dict, alpha: float = 0.5, topk: int = 100) -> dict:
    out = {}
    for q in set(bm25_run) | set(dense_run):
        nb, nd = _minmax(bm25_run.get(q, [])), _minmax(dense_run.get(q, []))
        keys = list(nd) + [d for d in nb if d not in nd]      # fixed order, so ties break reproducibly
        s = {d: alpha * nd.get(d, 0.0) + (1 - alpha) * nb.get(d, 0.0) for d in keys}
        out[q] = sorted(s.items(), key=lambda x: -x[1])[:topk]
    return out


def fuse(bm25_run: dict, dense_run: dict, cfg: dict, topk: int = 100) -> dict:
    if cfg["method"] == "rrf":
        return rrf(bm25_run, dense_run, k=cfg["k"], w_dense=cfg["w_dense"], topk=topk)
    if cfg["method"] == "convex":
        return convex(bm25_run, dense_run, alpha=cfg["alpha"], topk=topk)
    raise ValueError(f"unknown fusion method {cfg['method']}")


def grid():
    """The dev grid promised in the Phase 3 report (Section 4.3)."""
    for k in (10, 20, 60, 100):
        for w in (0.5, 0.6, 0.7, 0.8, 0.9):
            yield {"method": "rrf", "k": k, "w_dense": w}
    for a in [round(0.1 * i, 1) for i in range(11)]:
        yield {"method": "convex", "alpha": a}
