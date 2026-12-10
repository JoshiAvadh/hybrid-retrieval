"""Post hoc sensitivity check for RQ3 (run after the original CSULB test results were seen).

The original adaptation (csulb_03) trained on synthetic questions generated from all chunks, including the
test pages. Here the adapted model sees synthetic questions from dev pages only, so no test page is used
for training. Same generator output, loss, settings and dev-based checkpoint selection; only the training
pages differ. The original result is kept; this writes separate files:

    models/csulb_adapted_devpages/, configs/frozen/dense_csulb_devpages.json,
    results/tables/csulb_test_heldout_adaptation.csv
"""
import _common  # noqa: F401
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.csulb_data import QUESTIONS, load_csulb
from hybridrag.data import read_jsonl
from hybridrag.csulb_data import chunks_path
from hybridrag.finetune import train
from hybridrag.fusion import fuse
from hybridrag.systems import bm25, dense

C.set_seed()
size = C.load_frozen("csulb_chunk")["chunk_size"]
s2 = C.load_frozen("dense_s2")
d = load_csulb(size)

qs = pd.read_csv(QUESTIONS, dtype=str)
dev_pages = set(qs.loc[qs.split == "dev", "gold_url"])
test_pages = set(qs.loc[qs.split == "test", "gold_url"])
assert not dev_pages & test_pages, "a page has both dev and test questions"
chunk_url = {c["chunk_id"]: c["url"] for c in read_jsonl(chunks_path(size))}

syn = pd.read_csv(C.ROOT / "csulb" / f"synthetic_questions_{size}.csv", dtype=str)
keep = syn[syn.chunk_id.map(chunk_url).isin(dev_pages)]
assert not keep.chunk_id.map(chunk_url).isin(test_pages).any()
print(f"synthetic questions: {len(syn)} total -> {len(keep)} from {len(dev_pages)} dev pages "
      f"({keep.chunk_id.nunique()} chunks); test pages excluded: {len(test_pages)}")

examples = [{"anchor": C.BGE_QUERY_PREFIX + r.question, "positive": d.docs[r.chunk_id]} for r in keep.itertuples()]
dev_q, _ = d.split("dev")
dev = {"queries": {q: d.queries[q] for q in dev_q}, "corpus": d.docs, "qrels": d.qrels["dev"]}
log = train(examples, C.MODELS / "csulb_adapted_devpages", base_model=C.EMBED_MODEL, max_len=s2["max_len"], dev=dev)
cfg = {"model": "models/csulb_adapted_devpages/final", "max_len": s2["max_len"], "chunk_size": size,
       "synthetic_questions": len(keep), "training_pages": "dev pages only", "best_dev_ndcg@10": log["best_metric"]}
C.save_json(cfg, C.FROZEN / "dense_csulb_devpages.json")

# Test: both adapted models, each alone and in the hybrid with BM25 (fusion frozen on FiQA dev)
qids, texts = d.split("test")
qrels = d.qrels["test"]
fusion_cfg = C.load_frozen("fusion_s4")
r1 = bm25(d).search(qids, texts, C.TOPK)
rows = []
for name, frozen in (("adapted_all_pages (original)", "dense_csulb"), ("adapted_dev_pages_only", "dense_csulb_devpages")):
    rd = dense(d, C.load_frozen(frozen)).search(qids, texts, C.TOPK)
    rh = fuse(r1, rd, fusion_cfg, C.TOPK)
    pd_, ph = M.per_query(rd, qrels)["ndcg@10"], M.per_query(rh, qrels)["ndcg@10"]
    t = M.paired_randomization(ph, pd_)
    lo, hi = M.bootstrap_ci(ph - pd_)
    rows.append({"adaptation": name, "dense_ndcg@10": round(pd_.mean(), 4), "hybrid_ndcg@10": round(ph.mean(), 4),
                 "hybrid_minus_dense": round(t["mean_diff"], 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                 "p_value": round(t["p_value"], 5), "n_queries": len(pd_)})
out = pd.DataFrame(rows)
out.to_csv(C.TABLES / "csulb_test_heldout_adaptation.csv", index=False)
print(out.to_string(index=False))
