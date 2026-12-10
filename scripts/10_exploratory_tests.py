"""Post hoc, after the locked test run: add the exploratory comparison S4 vs S2 (main hybrid vs pretrained
dense, RQ1) to the four planned comparisons and Holm-correct across all five.

Reads only the saved test runs (results/runs/test/); retrieves nothing and does not touch
test_significance.csv, which keeps the original four planned comparisons.
"""
import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.runs import load_run, run_path

COMPARISONS = [  # (label, a, b, kind)
    ("S4 vs S1", C.S4, C.S1, "planned"),
    ("S3 vs S2", C.S3, C.S2, "planned"),
    ("S4 vs S4'", C.S4, C.S4P, "planned"),
    ("S5 vs S4", C.S5, C.S4, "planned"),
    ("S4 vs S2", C.S4, C.S2, "exploratory (post hoc)"),
]

data = load_dataset()
qrels = data.qrels["test"]
per_q = {s: M.per_query(load_run(run_path("test", s)), qrels)["ndcg@10"]
         for s in {x for _, a, b, _ in COMPARISONS for x in (a, b)}}

tests = {}
for label, a, b, _ in COMPARISONS:
    j = pd.concat([per_q[a].rename("a"), per_q[b].rename("b")], axis=1, join="inner")
    t = M.paired_randomization(j["a"], j["b"], n=10000)
    lo, hi = M.bootstrap_ci(j["a"] - j["b"])
    tests[label] = {**t, "ci_low": lo, "ci_high": hi, "n": len(j)}
adj = M.holm({k: v["p_value"] for k, v in tests.items()})

out = pd.DataFrame([{"comparison": label, "kind": kind, "mean_ndcg@10_diff": round(tests[label]["mean_diff"], 4),
                     "diff_ci_low": round(tests[label]["ci_low"], 4), "diff_ci_high": round(tests[label]["ci_high"], 4),
                     "p_value": round(tests[label]["p_value"], 5), "p_holm_5_comparisons": round(adj[label], 5),
                     "significant_at_0.05": adj[label] < 0.05, "n_queries": tests[label]["n"]}
                    for label, _, _, kind in COMPARISONS])
out.to_csv(C.TABLES / "test_significance_with_exploratory.csv", index=False)
print(out.to_string(index=False))
