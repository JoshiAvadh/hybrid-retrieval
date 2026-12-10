"""C3: choose the CSULB chunk size on dev questions only (mean Recall@10 of S1 and S2), and freeze it."""
import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.bm25 import BM25Retriever
from hybridrag.csulb_data import load_csulb
from hybridrag.dense import DenseRetriever

bm = C.load_frozen("bm25")
s2 = C.load_frozen("dense_s2")
rows = []
for size in (200, 300, 400):
    d = load_csulb(size)
    qids, texts = d.split("dev")
    r1 = BM25Retriever(bm["k1"], bm["b"], bm["normalize_identifiers"]).index(d.doc_ids, d.texts()).search(qids, texts, C.TOPK)
    r2 = DenseRetriever(s2["model"], s2["max_len"]).index(d.doc_ids, d.texts(), use_cache=False).search(qids, texts, C.TOPK)
    rec = {name: M.per_query(r, d.qrels["dev"])["recall@10"].mean() for name, r in (("bm25", r1), ("dense", r2))}
    rows.append({"chunk_size": size, "chunks": len(d.doc_ids), "dev_questions": len(qids),
                 "recall@10_bm25": round(rec["bm25"], 4), "recall@10_dense": round(rec["dense"], 4),
                 "recall@10_mean": round((rec["bm25"] + rec["dense"]) / 2, 4)})
    print(rows[-1])
tab = pd.DataFrame(rows)
tab.to_csv(C.TABLES / "csulb_dev_chunk_size.csv", index=False)
best = int(tab.loc[tab["recall@10_mean"].idxmax(), "chunk_size"])
C.save_json({"chunk_size": best, "overlap_tokens": 50, "selected_by": "mean dev Recall@10 of S1 and S2"},
            C.FROZEN / "csulb_chunk.json")
print("frozen chunk size:", best)
