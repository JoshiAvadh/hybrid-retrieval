"""S2: pretrained bge-small on dev at max length 256 and 512 (P6); freeze the better length.

Corpus embeddings are cached in cache/, so later scripts and the test run reuse them.
"""
import argparse
import os
import time

import _common
import numpy as np
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.dense import DenseRetriever
from hybridrag.runs import run_path, save_run

p = _common.subset_arg(argparse.ArgumentParser())
p.add_argument("--lengths", type=int, nargs="+", default=[256, 512])
args = p.parse_args()
C.ensure_dirs()
data = load_dataset(args.subset)
dev_q, dev_t = data.split("dev")

rows, runs = [], {}
for L in args.lengths:
    r = DenseRetriever(C.EMBED_MODEL, max_len=L).index(data.doc_ids, data.texts())
    t0 = time.time()
    run = r.search(dev_q, dev_t, C.TOPK)
    ms = 1000 * (time.time() - t0) / len(dev_q)
    pq = M.per_query(run, data.qrels["dev"])
    runs[L] = run
    rows.append({"max_len": L, "dev_ndcg@10": round(float(pq["ndcg@10"].mean()), 4),
                 "dev_recall@100": round(float(pq["recall@100"].mean()), 4),
                 "encode_s": r.encode_seconds, "device": r.device, "ms_per_query": round(ms, 2),
                 "index_mb_fp32": round(r.emb.shape[0] * r.emb.shape[1] * 4 / 1e6, 1)})
    print(rows[-1])

tab = pd.DataFrame(rows)
tab.to_csv(C.TABLES / "dev_dense_length.csv", index=False)
best = tab.loc[tab["dev_ndcg@10"].idxmax()]
L = int(best["max_len"])
cfg = {"model": C.EMBED_MODEL, "max_len": L, "dev_ndcg@10": float(best["dev_ndcg@10"])}
C.save_json(cfg, C.FROZEN / "dense_s2.json")
save_run(runs[L], run_path("dev", C.S2))
print("frozen:", cfg)
