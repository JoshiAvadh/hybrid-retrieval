"""Final FiQA test run. This is the ONLY script that touches the test split.

It reads nothing but the frozen settings in configs/frozen/, runs all six systems once, and writes
test runs, the results table (95% bootstrap CIs) and the paired randomization tests with Holm correction.
A lock file records the run; a second run is refused unless --rerun is given (and is then logged).
"""
import argparse
import datetime as dt
import time

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.runs import run_path, save_run
from hybridrag.systems import run_all

p = argparse.ArgumentParser()
p.add_argument("--rerun", action="store_true", help="allow a repeat test run (recorded in the lock file)")
args = p.parse_args()

REQUIRED = ["bm25", "dense_s2", "dense_s3", "fusion_s4p", "fusion_s4", "rerank"]
missing = [n for n in REQUIRED if not (C.FROZEN / f"{n}.json").exists()]
if missing:
    raise SystemExit(f"Frozen settings missing: {missing}. Finish the dev scripts (02-06) first.")

lock = C.RESULTS / "TEST_RUN_LOCK.json"
history = C.load_json(lock)["runs"] if lock.exists() else []
if history and not args.rerun:
    raise SystemExit(f"The test split was already run on {history[-1]['at']}. Use --rerun only if a frozen "
                     "setting had a bug, and say so in the paper.")

C.set_seed()
data = load_dataset()
qids, qtexts = data.split("test")
t0 = time.time()
runs = run_all(data, qids, qtexts)
for name, run in runs.items():
    save_run(run, run_path("test", name))

qrels = data.qrels["test"]
tab, per_q = _common.eval_table(runs, qrels)
tab.to_csv(C.TABLES / "test_results.csv", index=False)

# Robustness check promised in Section 5.3: drop queries whose gold set includes an empty passage
empty = set(data.flags.get("empty", []))
clean_q = {q: r for q, r in qrels.items() if not any(d in empty for d in r)}
tab_clean, _ = _common.eval_table(runs, clean_q)
tab_clean.to_csv(C.TABLES / "test_results_without_empty_gold.csv", index=False)

# Planned comparisons (Section 5.4), paired over the same queries, Holm-corrected across the four
pairs = {"S4 vs S1": (C.S4, C.S1), "S3 vs S2": (C.S3, C.S2), "S4 vs S4'": (C.S4, C.S4P), "S5 vs S4": (C.S5, C.S4)}
tests = {}
for label, (a, b) in pairs.items():
    j = per_q[a][["ndcg@10"]].join(per_q[b][["ndcg@10"]], lsuffix="_a", rsuffix="_b")
    tests[label] = M.paired_randomization(j["ndcg@10_a"], j["ndcg@10_b"], n=10000)
adj = M.holm({k: v["p_value"] for k, v in tests.items()})
sig = pd.DataFrame([{"comparison": k, "mean_ndcg@10_diff": round(v["mean_diff"], 4), "p_value": round(v["p_value"], 5),
                     "p_holm": round(adj[k], 5), "significant_at_0.05": adj[k] < 0.05} for k, v in tests.items()])
sig.to_csv(C.TABLES / "test_significance.csv", index=False)

history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1),
                "device": C.device(), "frozen": {n: C.load_frozen(n) for n in REQUIRED}})
C.save_json({"runs": history}, lock)
print(tab.to_string(index=False))
print(sig.to_string(index=False))
