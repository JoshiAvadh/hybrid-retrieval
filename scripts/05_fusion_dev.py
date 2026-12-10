"""S4' and S4: tune fusion on dev (weighted RRF grid and convex min-max grid) and freeze the best of each.

S4' fuses S1 + S2 (pretrained); S4 fuses S1 + S3 (fine-tuned). Both are tuned the same way, so the
S4 vs S4' comparison isolates fine-tuning.
"""
import _common
import numpy as np
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.fusion import fuse, grid
from hybridrag.runs import load_run, run_path, save_run

C.ensure_dirs()
data = load_dataset()   # qrels only; the runs come from earlier scripts
qrels = data.qrels["dev"]
s1 = load_run(run_path("dev", C.S1))
pq1 = M.per_query(s1, qrels)["ndcg@10"]

for name, dense_sys, frozen in [(C.S4P, C.S2, "fusion_s4p"), (C.S4, C.S3, "fusion_s4")]:
    if not run_path("dev", dense_sys).exists():
        print(f"skip {name}: {dense_sys} dev run missing")
        continue
    sd = load_run(run_path("dev", dense_sys))
    pqd = M.per_query(sd, qrels)["ndcg@10"]
    best_single = np.maximum(pq1, pqd)
    rows, best = [], None
    for cfg in grid():
        pq = M.per_query(fuse(s1, sd, cfg, C.TOPK), qrels)
        row = {**cfg, "dev_ndcg@10": round(pq["ndcg@10"].mean(), 4), "dev_recall@100": round(pq["recall@100"].mean(), 4),
               "pct_queries_ge_best_single": round(100 * (pq["ndcg@10"] >= best_single - 1e-9).mean(), 1)}
        rows.append(row)
        if best is None or row["dev_ndcg@10"] > best[1]["dev_ndcg@10"]:
            best = (cfg, row)
    pd.DataFrame(rows).sort_values("dev_ndcg@10", ascending=False).to_csv(C.TABLES / f"dev_{frozen}_grid.csv", index=False)
    cfg, row = best
    C.save_json({**cfg, "dev_ndcg@10": row["dev_ndcg@10"], "dense_ndcg@10": round(pqd.mean(), 4),
                 "bm25_ndcg@10": round(pq1.mean(), 4)}, C.FROZEN / f"{frozen}.json")
    save_run(fuse(s1, sd, cfg, C.TOPK), run_path("dev", name))
    print(f"{name}: best {cfg} -> dev nDCG@10 {row['dev_ndcg@10']} (dense alone {pqd.mean():.4f})")
    if row["dev_ndcg@10"] < pqd.mean():
        print("  Risk R1 trigger: tuned hybrid is below dense alone on dev.")
