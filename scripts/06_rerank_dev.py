"""S5: rerank S4 with the cross-encoder, tuned on dev, freeze its setting, and write the dev summary table
for all systems (with 95% bootstrap CIs).

Grid (dev only): reranking depth {10, 20, 50, 100} x blend weight alpha {0, 0.1, ..., 0.9}, where
final = alpha * S4 score + (1 - alpha) * cross-encoder score (both min-max normalized over the top depth).
alpha = 0 is plain reranking; alpha = 1 would just be S4, so it is not in the grid.
The cross-encoder scores the top 100 once; smaller depths reuse those scores (they are pointwise).
"""
import argparse
import itertools
import time

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.rerank import combine
from hybridrag.runs import load_run, run_path, save_run
from hybridrag.systems import reranker

p = _common.subset_arg(argparse.ArgumentParser())
args = p.parse_args()
C.ensure_dirs()
data = load_dataset(args.subset)
base = {"model": C.RERANK_MODEL, "max_len": 512, "input": C.S4}

s4 = load_run(run_path("dev", C.S4))
dev_q, dev_t = data.split("dev")
t0 = time.time()
ce = reranker(base).score(s4, dict(zip(dev_q, dev_t)), data.docs, depth=100)
ms = 1000 * (time.time() - t0) / len(s4)
C.save_json({"ms_per_query_depth100": round(ms, 1), "device": C.device()}, C.TABLES / "cost_rerank.json")

s4_ndcg = float(M.per_query(s4, data.qrels["dev"])["ndcg@10"].mean())
rows, best = [], None
for depth, alpha in itertools.product((10, 20, 50, 100), [round(0.1 * i, 1) for i in range(10)]):
    pq = M.per_query(combine(s4, ce, depth, alpha), data.qrels["dev"])
    row = {"depth": depth, "alpha": alpha, "dev_ndcg@10": round(float(pq["ndcg@10"].mean()), 4),
           "dev_mrr@10": round(float(pq["mrr@10"].mean()), 4), "dev_recall@10": round(float(pq["recall@10"].mean()), 4)}
    rows.append(row)
    if best is None or row["dev_ndcg@10"] > best["dev_ndcg@10"]:
        best = row
grid = pd.DataFrame(rows)
grid.to_csv(C.TABLES / "dev_rerank_grid.csv", index=False)
print(grid.pivot(index="alpha", columns="depth", values="dev_ndcg@10").to_string())
print(f"S4 without reranking: {s4_ndcg:.4f}")

cfg = {**base, "depth": best["depth"], "alpha": best["alpha"], "dev_ndcg@10": best["dev_ndcg@10"],
       "plain_rerank_depth100_dev_ndcg@10": float(grid.query("depth == 100 and alpha == 0")["dev_ndcg@10"].iloc[0]),
       "s4_dev_ndcg@10": round(s4_ndcg, 4)}
C.save_json(cfg, C.FROZEN / "rerank.json")
print("frozen:", cfg)
save_run(combine(s4, ce, cfg["depth"], cfg["alpha"]), run_path("dev", C.S5))

tab, _ = _common.eval_table(_common.load_runs("dev", [C.S1, C.S2, C.S3, C.S4P, C.S4, C.S5]), data.qrels["dev"])
tab.to_csv(C.TABLES / "dev_results.csv", index=False)
print(tab.to_string(index=False))
