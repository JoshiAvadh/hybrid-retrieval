"""S1: tune BM25 (k1, b, identifier normalization P8) on dev and freeze the best setting.

Also writes the BM25 train run, which 04_finetune_s3.py uses to mine hard negatives.
"""
import argparse
import itertools
import time

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.bm25 import BM25Retriever
from hybridrag.data import load_dataset
from hybridrag.runs import run_path, save_run

args = _common.subset_arg(argparse.ArgumentParser()).parse_args()
C.ensure_dirs()
data = load_dataset(args.subset)
dev_q, dev_t = data.split("dev")
feats = pd.read_csv(C.TABLES / "query_features.csv", dtype={"qid": str}).set_index("qid")
dev_ident = [q for q in dev_q if q in feats.index and bool(feats.loc[q, "identifier"])]

rows, best = [], None
for k1, b, norm in itertools.product((0.9, 1.2, 1.5, 2.0), (0.5, 0.75, 0.9), (False, True)):
    t0 = time.time()
    r = BM25Retriever(k1, b, norm).index(data.doc_ids, data.texts())
    index_s = time.time() - t0
    run = r.search(dev_q, dev_t, C.TOPK)
    pq = M.per_query(run, data.qrels["dev"])
    row = {"k1": k1, "b": b, "normalize_identifiers": norm, "dev_ndcg@10": round(float(pq["ndcg@10"].mean()), 4),
           "dev_ndcg@10_identifier_queries": round(float(pq.loc[pq.index.intersection(dev_ident), "ndcg@10"].mean()), 4),
           "dev_recall@100": round(float(pq["recall@100"].mean()), 4), "index_s": round(index_s, 1)}
    rows.append(row)
    print(row)
    if best is None or row["dev_ndcg@10"] > best["dev_ndcg@10"]:
        best = row

grid = pd.DataFrame(rows).sort_values("dev_ndcg@10", ascending=False)
grid.to_csv(C.TABLES / "dev_bm25_grid.csv", index=False)
cfg = {"k1": best["k1"], "b": best["b"], "normalize_identifiers": best["normalize_identifiers"],
       "dev_ndcg@10": best["dev_ndcg@10"], "n_dev_identifier_queries": len(dev_ident)}
C.save_json(cfg, C.FROZEN / "bm25.json")
print("frozen:", cfg)

# Dev and train runs with the frozen setting
r = BM25Retriever(cfg["k1"], cfg["b"], cfg["normalize_identifiers"]).index(data.doc_ids, data.texts())
t0 = time.time()
save_run(r.search(dev_q, dev_t, C.TOPK), run_path("dev", C.S1))
ms = 1000 * (time.time() - t0) / len(dev_q)
tr_q, tr_t = data.split("train")
save_run(r.search(tr_q, tr_t, C.TOPK), run_path("train", C.S1))
C.save_json({"ms_per_query": round(ms, 2)}, C.TABLES / "cost_bm25.json")
