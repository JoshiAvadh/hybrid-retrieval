"""Risk R6: how much do missing FiQA labels favour one system?

Step 1 (export):  python scripts/09_false_negative_audit.py export
    Writes results/tables/fn_audit_sheet.csv: for 30 random dev queries, the top-2 unlabelled passages of
    S1 (BM25) and S2 (dense) = 120 rows. Two team members fill `label_a` and `label_b` (1 = answers the question).
Step 2 (score):   python scripts/09_false_negative_audit.py score
    Reports the false-negative rate per system and Cohen's kappa between the two labellers.
"""
import argparse
import random

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag.data import load_dataset
from hybridrag.runs import load_run, run_path

p = argparse.ArgumentParser()
p.add_argument("step", choices=["export", "score"])
p.add_argument("--queries", type=int, default=30)
args = p.parse_args()
sheet = C.TABLES / "fn_audit_sheet.csv"

if args.step == "export":
    data = load_dataset()
    rng = random.Random(C.SEED)
    qrels = data.qrels["dev"]
    runs = {s: load_run(run_path("dev", s)) for s in (C.S1, C.S2)}
    rows = []
    for q in rng.sample(sorted(qrels), args.queries):
        for s, run in runs.items():
            for d in [d for d, _ in run.get(q, []) if d not in qrels[q]][:2]:
                rows.append({"qid": q, "query": data.queries[q], "system": s, "doc_id": d,
                             "passage": data.docs[d][:800], "label_a": "", "label_b": ""})
    pd.DataFrame(rows).sample(frac=1, random_state=C.SEED).to_csv(sheet, index=False)   # shuffled: labellers can't see the system
    print(f"{len(rows)} rows -> {sheet}")
else:
    from sklearn.metrics import cohen_kappa_score

    df = pd.read_csv(sheet).dropna(subset=["label_a"])
    two = df["label_b"].notna()
    if two.any():
        # relevant if either labeller says so; kappa on the rows both labelled
        df["label"] = df.label_a.astype(int) | df.label_b.fillna(0).astype(int)
    else:                                                              # single labeller
        df["label"] = df.label_a.astype(int)
    out = df.groupby("system").label.agg(["mean", "count"]).rename(columns={"mean": "false_negative_rate"})
    out["n_labellers"] = 2 if two.all() else 1
    out["kappa_between_labellers"] = (round(cohen_kappa_score(df.loc[two, "label_a"].astype(int),
                                                              df.loc[two, "label_b"].astype(int)), 3)
                                      if two.sum() >= 10 else None)
    out.to_csv(C.TABLES / "fn_audit_result.csv")
    print(out)
    rates = out["false_negative_rate"]
    if len(rates) == 2 and abs(rates.iloc[0] - rates.iloc[1]) > 0.10:
        print("Risk R6 trigger: rates differ by more than 10 points; state which system the labels favour.")
