"""RQ2, post hoc refinement: model the per-query gain of the hybrid over its dense component directly.

Outcome per query: gain = nDCG@10(hybrid) - nDCG@10(dense), a continuous difference (no win/loss threshold).
  FiQA test:         S4 (BM25 + fine-tuned dense) - S2 (pretrained dense), the main hybrid-vs-dense question
  CSULB main test:   (BM25 + S2) - S2
  CSULB blind test:  (BM25 + S2) - S2
Predictors (standardized within each collection): content-word Jaccard overlap with the gold passage, an
identifier in the query (0/1, not standardized), log gold-passage length in words, and query length in words.
Coefficients are in nDCG@10 points per 1 SD (per 0/1 for the identifier), with 95% bootstrap CIs over queries
(1,000 resamples) and HC3 robust p-values.

Also for FiQA: mean gain per overlap tercile (dev cut-offs) with bootstrap CI and median gold-passage length
per tercile (risk R7 in Phase 3). Reads saved runs only; retrieves nothing. Writes results/tables/
hybrid_gain_regression.csv and hybrid_gain_by_tercile.csv.
"""
import _common  # noqa: F401
import numpy as np
import pandas as pd
import statsmodels.api as sm

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.analysis import query_features
from hybridrag.csulb_data import load_csulb
from hybridrag.data import load_dataset
from hybridrag.runs import load_run, run_path

PRED = ["jaccard", "identifier", "log_gold_words", "query_words"]
rng = np.random.default_rng(C.SEED)


def gain(split: str, hybrid: str, dense_: str, qrels: dict) -> pd.Series:
    h = M.per_query(load_run(run_path(split, hybrid)), qrels)["ndcg@10"]
    dn = M.per_query(load_run(run_path(split, dense_)), qrels)["ndcg@10"]
    return (h - dn).rename("gain")


def fit(df: pd.DataFrame, label: str) -> list[dict]:
    X = df[PRED].astype(float).copy()
    for c in ("jaccard", "log_gold_words", "query_words"):
        X[c] = (X[c] - X[c].mean()) / X[c].std()
    X = sm.add_constant(X)
    y = df["gain"].astype(float)
    res = sm.OLS(y, X).fit(cov_type="HC3")
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        boots.append(sm.OLS(y.iloc[i].values, X.iloc[i].values).fit().params)
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return [{"collection": label, "n": len(y), "mean_gain": round(y.mean(), 4), "term": t,
             "coef": round(res.params[t], 4), "ci_low": round(lo[k], 4), "ci_high": round(hi[k], 4),
             "p_hc3": round(res.pvalues[t], 5)} for k, t in enumerate(X.columns)]


rows = []

# FiQA test
fiqa = load_dataset()
feats = pd.read_csv(C.TABLES / "query_features.csv", dtype={"qid": str}).set_index("qid")
g = gain("test", C.S4, C.S2, fiqa.qrels["test"])
df = feats.loc[g.index].join(g)
df["identifier"] = df["identifier"].astype(int)
df["log_gold_words"] = np.log1p(df["gold_words"])
rows += fit(df, "FiQA test: S4 - S2")

terc = []
for grp in ("low", "medium", "high"):
    s = df[df.tercile == grp]
    lo, hi = M.bootstrap_ci(s["gain"])
    terc.append({"tercile": grp, "n": len(s), "mean_gain_S4_minus_S2": round(s["gain"].mean(), 4),
                 "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                 "share_gain_pos": round((s["gain"] > 0).mean(), 3), "share_gain_neg": round((s["gain"] < 0).mean(), 3),
                 "median_gold_words": float(s["gold_words"].median()), "median_jaccard": round(s["jaccard"].median(), 4)})
pd.DataFrame(terc).to_csv(C.TABLES / "hybrid_gain_by_tercile.csv", index=False)
print(pd.DataFrame(terc).to_string(index=False))

# CSULB (main and blind test sets)
size = C.load_frozen("csulb_chunk")["chunk_size"]
for label, qfile, split in (("CSULB main test: (BM25+S2) - S2", "questions.csv", "csulb_test"),
                            ("CSULB blind test: (BM25+S2) - S2", "questions_blind.csv", "csulb_blind_test")):
    d = load_csulb(size, C.ROOT / "csulb" / qfile)
    qr = d.qrels["test"]
    g = gain(split, "hybrid_S1+S2_dense", "S2_dense", qr)
    f = query_features(qr, d.queries, d.docs)          # indexed by qid
    df = f.loc[g.index].join(g)
    df["identifier"] = [int(d.flags["identifier"].get(q, False)) for q in df.index]   # writer's tag, not regex
    df["log_gold_words"] = np.log1p(df["gold_words"])
    rows += fit(df, label)

out = pd.DataFrame(rows)
out.to_csv(C.TABLES / "hybrid_gain_regression.csv", index=False)
print(out.to_string(index=False))
