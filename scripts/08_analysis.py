"""RQ2: which queries benefit from BM25 or fusion? Uses saved runs only (no new retrieval).

Writes, for the chosen split (default test):
  results/tables/{split}_by_tercile.csv      nDCG@10 per overlap group with 95% CIs
  results/tables/{split}_by_identifier.csv   identifier vs other queries
  results/tables/{split}_winner_counts.csv   per-query winner between BM25 and dense
  results/tables/{split}_logit.csv           per-query logistic model: does BM25 or the hybrid beat dense?
  results/figures/{split}_ndcg_by_tercile.png, {split}_ndcg_by_identifier.png
"""
import argparse

import _common
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from hybridrag import config as C  # noqa: E402
from hybridrag import metrics as M  # noqa: E402
from hybridrag.data import load_dataset  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", default="test", choices=["dev", "test"])
args = p.parse_args()
S = args.split

data = load_dataset()
systems = [C.S1, C.S2, C.S3, C.S4P, C.S4, C.S5]
runs = _common.load_runs(S, systems)
if not runs:
    raise SystemExit(f"No {S} runs found. Run the earlier scripts first.")
per_q = {s: M.per_query(r, data.qrels[S])["ndcg@10"] for s, r in runs.items()}
nd = pd.DataFrame(per_q)
feats = pd.read_csv(C.TABLES / "query_features.csv", dtype={"qid": str}).set_index("qid")
feats = feats[feats.split == S]
df = nd.join(feats, how="inner")


def group_table(col: str, order) -> pd.DataFrame:
    rows = []
    for g in order:
        sub = df[df[col] == g]
        for s in runs:
            lo, hi = M.bootstrap_ci(sub[s]) if len(sub) else (np.nan, np.nan)
            rows.append({"group": g, "system": C.SYSTEM_LABELS[s], "n": len(sub),
                         "ndcg@10": round(sub[s].mean(), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    return pd.DataFrame(rows)


ter = group_table("tercile", ["low", "medium", "high"])
ter.to_csv(C.TABLES / f"{S}_by_tercile.csv", index=False)
ident = group_table("identifier", [True, False]).replace({"group": {True: "identifier", False: "other"}})
ident.to_csv(C.TABLES / f"{S}_by_identifier.csv", index=False)

# Per-query winner between the lexical and the semantic side
dense_sys = C.S3 if C.S3 in runs else C.S2
a, b = df[C.S1], df[dense_sys]
pd.DataFrame([{"dense_system": dense_sys, "bm25_better": int((a > b).sum()), "dense_better": int((b > a).sum()),
               "tie_both_gt0": int(((a == b) & (a > 0)).sum()), "both_zero": int(((a == 0) & (b == 0)).sum())}]
             ).to_csv(C.TABLES / f"{S}_winner_counts.csv", index=False)

# Logistic model: P(BM25 or the hybrid beats the dense system) from standardized query features
hyb = C.S4 if dense_sys == C.S3 else C.S4P
y = ((df[C.S1] > df[dense_sys]) | (df[hyb] > df[dense_sys])).astype(int)
X = pd.DataFrame({
    "jaccard": df["jaccard"],
    "identifier": df["identifier"].astype(float),
    "log_gold_words": np.log1p(df["gold_words"]),
    "query_words": df["query_words"].astype(float),
})
Xz = (X - X.mean()) / X.std()
fit = sm.Logit(y, sm.add_constant(Xz)).fit(disp=False)
ci = fit.conf_int()
logit = pd.DataFrame({"coef": fit.params.round(4), "ci_low": ci[0].round(4), "ci_high": ci[1].round(4),
                      "p_value": fit.pvalues.round(5)})
logit["outcome"] = f"{C.S1} or {hyb} beats {dense_sys} (rate {y.mean():.3f}, n={len(y)})"
logit.to_csv(C.TABLES / f"{S}_logit.csv")
print(ter.pivot(index="group", columns="system", values="ndcg@10").loc[["low", "medium", "high"]].to_string())
print(ident.pivot(index="group", columns="system", values="ndcg@10").to_string())
print(logit.to_string())

# Figures: grouped bars with 95% CI whiskers; fixed colour per system
COLORS = {C.S1: "#2a78d6", C.S2: "#eb6834", C.S3: "#b5651d", C.S4P: "#7fd1b1", C.S4: "#1baf7a", C.S5: "#6b4fbb"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e3df"})


def bars(tab: pd.DataFrame, order, fname: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    sys_present = [s for s in systems if s in runs]
    w = 0.8 / len(sys_present)
    x = np.arange(len(order))
    for i, s in enumerate(sys_present):
        t = tab[tab.system == C.SYSTEM_LABELS[s]].set_index("group").loc[order]
        ax.bar(x + (i - (len(sys_present) - 1) / 2) * w, t["ndcg@10"], width=w * 0.92, color=COLORS[s],
               label=C.SYSTEM_LABELS[s], yerr=[t["ndcg@10"] - t["ci_low"], t["ci_high"] - t["ndcg@10"]],
               error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": "#52514e"})
    n = tab.drop_duplicates("group").set_index("group")["n"]
    ax.set_xticks(x, [f"{g}\n(n={n[g]})" for g in order])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"nDCG@10 ({S})")
    ax.legend(ncol=3, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    fig.savefig(C.FIGURES / fname)
    plt.close(fig)


C.FIGURES.mkdir(parents=True, exist_ok=True)
bars(ter, ["low", "medium", "high"], f"{S}_ndcg_by_tercile.png", "Query-answer lexical overlap (terciles fitted on dev)")
bars(ident, ["identifier", "other"], f"{S}_ndcg_by_identifier.png", "Query type")
