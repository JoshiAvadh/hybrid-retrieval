"""Quality vs cost for the six FiQA systems, measured under the same conditions (one machine, nothing else running
on the GPU, one query at a time as in an interactive RAG system).

  index build time   BM25: timed here. Dense: corpus encoding time measured in step 03 (same machine, same length).
  index size         BM25: bm25s index saved to disk. Dense: 57,628 x 384 float32 vectors (float16 cache = half).
  model memory       parameter memory of the query-time models (float32).
  query latency      wall time per query, median and 95th percentile over 200 dev queries, end to end:
                     S1 search; S2/S3 query encoding + exact search; S4/S4' = BM25 + dense + fusion;
                     S5 = S4 + cross-encoder scoring of the top 20 and blending.
Quality is FiQA test nDCG@10 from the locked test run (results/tables/test_results.csv).
Writes results/tables/cost_quality.csv and results/figures/cost_vs_quality.png.
"""
import shutil
import tempfile
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from hybridrag import config as C
from hybridrag.bm25 import BM25Retriever
from hybridrag.data import load_dataset
from hybridrag.fusion import fuse
from hybridrag.systems import bm25, dense, reranker

N_Q = 200
data = load_dataset()
dev_q, dev_t = data.split("dev")
dev_q, dev_t = dev_q[:N_Q], dev_t[:N_Q]
cfg_b, cfg_s2, cfg_s3 = C.load_frozen("bm25"), C.load_frozen("dense_s2"), C.load_frozen("dense_s3")
cfg_f4, cfg_f4p, cfg_r = C.load_frozen("fusion_s4"), C.load_frozen("fusion_s4p"), C.load_frozen("rerank")

# Index build time and size
t0 = time.time()
b = BM25Retriever(cfg_b["k1"], cfg_b["b"], cfg_b["normalize_identifiers"]).index(data.doc_ids, data.texts())
bm25_build = time.time() - t0
tmp = Path(tempfile.mkdtemp())
try:
    b.model.save(str(tmp / "bm25"))
    bm25_mb = sum(f.stat().st_size for f in (tmp / "bm25").rglob("*") if f.is_file()) / 1e6
except Exception as e:  # noqa: BLE001
    print("could not save bm25 index:", e)
    bm25_mb = float("nan")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
dense_len = pd.read_csv(C.TABLES / "dev_dense_length.csv")
enc_s = float(dense_len.loc[dense_len.max_len == cfg_s2["max_len"], "encode_s"].iloc[0])
dense_mb = len(data.doc_ids) * 384 * 4 / 1e6

# Query-time objects (warm)
r1, r2, r3, ce = bm25(data), dense(data, cfg_s2), dense(data, cfg_s3), reranker(cfg_r)
for r in (r1, r2, r3):
    r.search(["w"], ["warm up"], C.TOPK)


def params_mb(m) -> float:
    return sum(p.numel() for p in m.parameters()) * 4 / 1e6


dense_model_mb = params_mb(r2.model)
ce_mb = params_mb(ce.model)

lat = {s: [] for s in (C.S1, C.S2, C.S3, C.S4P, C.S4, C.S5)}
for q, t in zip(dev_q, dev_t):
    t0 = time.perf_counter(); rb = r1.search([q], [t], C.TOPK); tb = time.perf_counter() - t0
    t0 = time.perf_counter(); rd2 = r2.search([q], [t], C.TOPK); td2 = time.perf_counter() - t0
    t0 = time.perf_counter(); rd3 = r3.search([q], [t], C.TOPK); td3 = time.perf_counter() - t0
    t0 = time.perf_counter(); f4p = fuse(rb, rd2, cfg_f4p, C.TOPK); tf4p = time.perf_counter() - t0
    t0 = time.perf_counter(); f4 = fuse(rb, rd3, cfg_f4, C.TOPK); tf4 = time.perf_counter() - t0
    t0 = time.perf_counter(); ce.rerank(f4, {q: t}, data.docs, depth=cfg_r["depth"], alpha=cfg_r["alpha"])
    tr = time.perf_counter() - t0
    lat[C.S1].append(tb); lat[C.S2].append(td2); lat[C.S3].append(td3)
    lat[C.S4P].append(tb + td2 + tf4p); lat[C.S4].append(tb + td3 + tf4); lat[C.S5].append(tb + td3 + tf4 + tr)

quality = pd.read_csv(C.TABLES / "test_results.csv").set_index("id")
build = {C.S1: bm25_build, C.S2: enc_s, C.S3: enc_s, C.S4P: bm25_build + enc_s, C.S4: bm25_build + enc_s,
         C.S5: bm25_build + enc_s}
size = {C.S1: bm25_mb, C.S2: dense_mb, C.S3: dense_mb, C.S4P: bm25_mb + dense_mb, C.S4: bm25_mb + dense_mb,
        C.S5: bm25_mb + dense_mb}
model = {C.S1: 0.0, C.S2: dense_model_mb, C.S3: dense_model_mb, C.S4P: dense_model_mb, C.S4: dense_model_mb,
         C.S5: dense_model_mb + ce_mb}
rows = [{"system": C.SYSTEM_LABELS[s], "id": s, "test_ndcg@10": quality.loc[s, "ndcg@10"],
         "latency_ms_median": round(1000 * np.median(v), 1), "latency_ms_p95": round(1000 * np.percentile(v, 95), 1),
         "index_build_s": round(build[s], 1), "index_mb": round(size[s], 1), "model_mb": round(model[s], 1)}
        for s, v in lat.items()]
out = pd.DataFrame(rows)
out.to_csv(C.TABLES / "cost_quality.csv", index=False)
print(out.to_string(index=False))
print(f"device {C.device()}, {N_Q} dev queries, one at a time; dense encoding time from step 03")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
for r in out.itertuples():
    ax.scatter(r.latency_ms_median, r._3, s=40, color="#2a6fdb" if r.id != C.S1 else "#888")
    ax.annotate(r.system, (r.latency_ms_median, r._3), textcoords="offset points", xytext=(6, -3), fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("Median latency per query (ms, log scale)")
ax.set_ylabel("FiQA test nDCG@10")
ax.grid(alpha=0.3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(C.FIGURES / "cost_vs_quality.png")
print("figure ->", C.FIGURES / "cost_vs_quality.png")
