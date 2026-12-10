"""Per-query metrics (binary relevance), bootstrap confidence intervals, paired randomization tests, Holm correction."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as C

METRICS = ["ndcg@10", "mrr@10", "recall@10", "recall@100"]


def per_query(run: dict, qrels: dict[str, dict[str, int]]) -> pd.DataFrame:
    """One row per labelled query. A query missing from the run scores 0 on every metric."""
    rows = {}
    for qid, rel in qrels.items():
        relevant = {d for d, s in rel.items() if s > 0}
        if not relevant:
            continue
        ranked = [d for d, _ in run.get(qid, [])]
        gains = [1.0 if d in relevant else 0.0 for d in ranked[:10]]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), 10)))
        rr = next((1 / (i + 1) for i, g in enumerate(gains) if g), 0.0)
        rows[qid] = {
            "ndcg@10": dcg / idcg,
            "mrr@10": rr,
            "recall@10": len(relevant & set(ranked[:10])) / len(relevant),
            "recall@100": len(relevant & set(ranked[:100])) / len(relevant),
        }
    return pd.DataFrame.from_dict(rows, orient="index")[METRICS]


def bootstrap_ci(x, n: int = 1000, seed: int = C.SEED, level: float = 0.95):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    a = (1 - level) / 2 * 100
    return float(np.percentile(means, a)), float(np.percentile(means, 100 - a))


def summarize(pq: pd.DataFrame, n_boot: int = 1000) -> dict:
    lo, hi = bootstrap_ci(pq["ndcg@10"], n=n_boot)
    out = {m: round(float(pq[m].mean()), 4) for m in METRICS}
    out.update({"ndcg@10_ci_low": round(lo, 4), "ndcg@10_ci_high": round(hi, 4), "n_queries": len(pq)})
    return out


def paired_randomization(a, b, n: int = 10000, seed: int = C.SEED) -> dict:
    """Two-sided paired randomization (sign-flip) test on the mean per-query difference a - b."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = diff.mean()
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, n, 1000):
        m = min(1000, n - start)
        signs = rng.choice([-1.0, 1.0], size=(m, len(diff)))
        count += int((np.abs((signs * diff).mean(axis=1)) >= abs(obs) - 1e-12).sum())
    return {"mean_diff": float(obs), "p_value": (count + 1) / (n + 1)}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvalues, key=pvalues.get)
    m = len(order)
    adjusted, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted
