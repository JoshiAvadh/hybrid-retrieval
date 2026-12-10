"""CSULB domain-transfer test (RQ3). All settings come from FiQA dev or CSULB dev; nothing is tuned here.

Systems: S1, S2, S3 (FiQA fine-tuned), S3-CSULB (adapted), and the hybrid of S1 with each dense model,
using the fusion setting frozen on FiQA dev. RQ3 asks whether the hybrid's gain over its own dense model
shrinks once the dense model is adapted to the domain.
"""
import argparse

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.csulb_data import load_csulb
from hybridrag.fusion import fuse
from hybridrag.runs import run_path, save_run
from hybridrag.systems import bm25, dense

p = argparse.ArgumentParser()
p.add_argument("--split", default="test", choices=["dev", "test"])
args = p.parse_args()

size = C.load_frozen("csulb_chunk")["chunk_size"]
d = load_csulb(size)
qids, texts = d.split(args.split)
qrels = d.qrels[args.split]
fusion_cfg = C.load_frozen("fusion_s4")

runs = {"S1_bm25": bm25(d).search(qids, texts, C.TOPK)}
dense_models = {"S2_dense": "dense_s2", "S3_finetuned": "dense_s3", "S3_csulb_adapted": "dense_csulb"}
for name, frozen in dense_models.items():
    if not (C.FROZEN / f"{frozen}.json").exists():
        print(f"skip {name}: {frozen}.json missing")
        continue
    runs[name] = dense(d, C.load_frozen(frozen)).search(qids, texts, C.TOPK)
    runs[f"hybrid_S1+{name}"] = fuse(runs["S1_bm25"], runs[name], fusion_cfg, C.TOPK)

rows, per_q = [], {}
for name, run in runs.items():
    save_run(run, run_path(f"csulb_{args.split}", name))
    pq = M.per_query(run, qrels)
    per_q[name] = pq["ndcg@10"]
    ident = [q for q in pq.index if d.flags["identifier"].get(q)]
    rows.append({"system": name, **M.summarize(pq),
                 "ndcg@10_identifier": round(pq.loc[ident, "ndcg@10"].mean(), 4) if ident else None,
                 "n_identifier": len(ident)})
tab = pd.DataFrame(rows)
tab.to_csv(C.TABLES / f"csulb_{args.split}_results.csv", index=False)

# RQ3: gain of each hybrid over its own dense model, with a paired randomization test
gains = []
for name in dense_models:
    h = f"hybrid_S1+{name}"
    if h in per_q:
        t = M.paired_randomization(per_q[h], per_q[name])
        lo, hi = M.bootstrap_ci(per_q[h] - per_q[name])
        gains.append({"dense_model": name, "hybrid_minus_dense_ndcg@10": round(t["mean_diff"], 4),
                      "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p_value": round(t["p_value"], 5)})
pd.DataFrame(gains).to_csv(C.TABLES / f"csulb_{args.split}_hybrid_gain.csv", index=False)
print(tab.to_string(index=False))
print(pd.DataFrame(gains).to_string(index=False))
