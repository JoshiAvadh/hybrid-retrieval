"""Second CSULB question set, written blind (added after the main study; see csulb/blind/PROTOCOL.md).

Same frozen systems and settings as csulb_04 (chunk size, BM25, FiQA-dev fusion); nothing is tuned here.
Dense models: S2, S3 (FiQA fine-tuned), the CSULB-adapted model trained on synthetic questions from all pages,
and the one trained on dev pages only (no test page seen in training). For each, the hybrid's gain over its own
dense model is tested with a paired randomization test, Holm-corrected across the four.

Writes results/tables/csulb_blind_<split>_results.csv and csulb_blind_<split>_hybrid_gain.csv.
"""
import argparse

import _common  # noqa: F401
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
d = load_csulb(size, C.ROOT / "csulb" / "questions_blind.csv")
qids, texts = d.split(args.split)
qrels = d.qrels[args.split]
fusion_cfg = C.load_frozen("fusion_s4")

runs = {"S1_bm25": bm25(d).search(qids, texts, C.TOPK)}
dense_models = {"S2_dense": "dense_s2", "S3_finetuned": "dense_s3",
                "adapted_all_pages": "dense_csulb", "adapted_dev_pages_only": "dense_csulb_devpages"}
for name, frozen in dense_models.items():
    runs[name] = dense(d, C.load_frozen(frozen)).search(qids, texts, C.TOPK)
    runs[f"hybrid_S1+{name}"] = fuse(runs["S1_bm25"], runs[name], fusion_cfg, C.TOPK)

rows, per_q = [], {}
for name, run in runs.items():
    save_run(run, run_path(f"csulb_blind_{args.split}", name))
    pq = M.per_query(run, qrels)
    per_q[name] = pq["ndcg@10"]
    ident = [q for q in pq.index if d.flags["identifier"].get(q)]
    rows.append({"system": name, **M.summarize(pq),
                 "ndcg@10_identifier": round(pq.loc[ident, "ndcg@10"].mean(), 4) if ident else None,
                 "n_identifier": len(ident)})
tab = pd.DataFrame(rows)
tab.to_csv(C.TABLES / f"csulb_blind_{args.split}_results.csv", index=False)

tests = {}
for name in dense_models:
    h = per_q[f"hybrid_S1+{name}"]
    t = M.paired_randomization(h, per_q[name])
    lo, hi = M.bootstrap_ci(h - per_q[name])
    tests[name] = {"diff": t["mean_diff"], "lo": lo, "hi": hi, "p": t["p_value"]}
adj = M.holm({k: v["p"] for k, v in tests.items()})
gain = pd.DataFrame([{"dense_model": k, "hybrid_minus_dense_ndcg@10": round(v["diff"], 4), "ci_low": round(v["lo"], 4),
                      "ci_high": round(v["hi"], 4), "p_value": round(v["p"], 5), "p_holm": round(adj[k], 5)}
                     for k, v in tests.items()])
gain.to_csv(C.TABLES / f"csulb_blind_{args.split}_hybrid_gain.csv", index=False)
print(tab.to_string(index=False))
print(gain.to_string(index=False))
