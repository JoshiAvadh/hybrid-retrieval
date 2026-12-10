"""Preprocess FiQA (P1-P5) and compute the RQ2 query features.

Writes data/processed/ (cleaned corpus, queries, remapped qrels, flags), results/tables/query_features.csv,
and configs/frozen/terciles.json (overlap cut-offs fitted on dev only).
"""
import time

import _common  # noqa: F401
import numpy as np

from hybridrag import config as C
from hybridrag.analysis import query_features, terciles
from hybridrag.data import SPLITS, load_raw_fiqa, write_jsonl, write_qrels
from hybridrag.preprocess import clean_text, merge_duplicates, near_duplicate_pairs, short_passages

C.ensure_dirs()
t0 = time.time()
docs, queries, qrels = load_raw_fiqa()
raw_labels = {s: sum(len(v) for v in q.values()) for s, q in qrels.items()}
print(f"raw: {len(docs):,} passages, {len(queries):,} queries")

# P1 + P2 on passages and queries
docs = {d: clean_text(t) for d, t in docs.items()}
queries = {q: clean_text(t) for q, t in queries.items()}

# P3: merge exact duplicates, moving their labels to the kept copy
docs, qrels, dup_map = merge_duplicates(docs, qrels)

# P4 / P5: flags only; the corpus is not reduced
empty, short = short_passages(docs)
print("finding near-duplicates (MinHash) ...")
pairs = near_duplicate_pairs(docs, seed=C.SEED)

P = C.PROCESSED
write_jsonl(({"_id": d, "text": t} for d, t in docs.items()), P / "corpus.jsonl")
write_jsonl(({"_id": q, "text": t} for q, t in queries.items()), P / "queries.jsonl")
for s in SPLITS:
    write_qrels(qrels[s], P / "qrels" / f"{s}.tsv")
flags = {"empty": empty, "short_lt5_words": short, "near_duplicate_pairs": pairs, "duplicate_map": dup_map}
C.save_json(flags, P / "flags.json")

# RQ2 features; tercile cut-offs fitted on dev and applied unchanged to every split
feats = []
for s in SPLITS:
    f = query_features(qrels[s], queries, docs)
    f["split"] = s
    feats.append(f)
import pandas as pd  # noqa: E402

feats = pd.concat(feats)
cut = [float(x) for x in np.quantile(feats.loc[feats.split == "dev", "jaccard"], [1 / 3, 2 / 3])]
feats["tercile"] = terciles(feats["jaccard"], cut)
feats.index.name = "qid"
feats.to_csv(C.TABLES / "query_features.csv")
C.save_json({"cutoffs": cut, "fitted_on": "dev", "measure": "max content-word Jaccard"}, C.FROZEN / "terciles.json")

summary = {
    "passages_after_merge": len(docs),
    "duplicates_merged": len(dup_map),
    "labels_raw": raw_labels,
    "labels_after_merge": {s: sum(len(v) for v in q.values()) for s, q in qrels.items()},
    "empty_passages": len(empty),
    "short_passages_lt5_words": len(short),
    "near_duplicate_pairs": len(pairs),
    "tercile_cutoffs_dev": cut,
    "tercile_counts": feats.groupby(["split", "tercile"], observed=False).size().unstack().to_dict(orient="index"),
    "identifier_queries": feats.groupby("split").identifier.sum().astype(int).to_dict(),
    "seconds": round(time.time() - t0, 1),
}
C.save_json(summary, C.TABLES / "prep_summary.json")
print(summary)
