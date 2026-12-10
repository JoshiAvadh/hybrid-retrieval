"""S3: fine-tune bge-small on FiQA train (MNRL + 1 BM25 hard negative from ranks 10-50), select the
checkpoint on dev nDCG@10, write the S3 dev run and freeze its setting.

    python scripts/04_finetune_s3.py                                   # plan: lr 2e-5, 3 epochs -> models/s3
    python scripts/04_finetune_s3.py --resume                          # continue a stopped run from its last epoch
    python scripts/04_finetune_s3.py --lr 1e-5 --out models/s3_lr1e-5  # learning-rate comparison (risk R3)

Each run adds its per-epoch dev scores to results/tables/s3_lr_comparison.csv. configs/frozen/dense_s3.json
is (re)written only when a run's best epoch beats the S3 frozen so far, so S3 is always the best dev
checkpoint across all runs; the test set is never used for this choice.
"""
import argparse
from pathlib import Path

import _common
import pandas as pd

from hybridrag import config as C
from hybridrag import metrics as M
from hybridrag.data import load_dataset
from hybridrag.finetune import hard_negative_examples, train
from hybridrag.preprocess import neighbours
from hybridrag.runs import load_run, run_path, save_run
from hybridrag.systems import dense

p = _common.subset_arg(argparse.ArgumentParser())
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--max-len", type=int, default=None, help="default: the length frozen for S2 (P6)")
p.add_argument("--out", default="models/s3")
p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --out")
args = p.parse_args()
C.ensure_dirs()
C.set_seed()

data = load_dataset(args.subset)
s2 = C.load_frozen("dense_s2")
max_len = args.max_len or s2["max_len"]
bm25_train = load_run(run_path("train", C.S1))
near = neighbours(data.flags.get("near_duplicate_pairs", []))
examples = hard_negative_examples(data.qrels["train"], data.queries, data.docs, bm25_train, near)
print(f"{len(examples):,} training triples from {len(data.qrels['train']):,} train queries")

dev_q, _ = data.split("dev")
dev = {"queries": {q: data.queries[q] for q in dev_q}, "corpus": data.docs, "qrels": data.qrels["dev"]}
out_dir = C.ROOT / args.out
log = train(examples, out_dir, base_model=C.EMBED_MODEL, max_len=max_len, epochs=args.epochs, lr=args.lr,
            batch_size=args.batch_size, dev=dev, resume=args.resume)

# Learning curve for the paper: training loss and dev nDCG@10 per logged step / epoch
tag = f"lr{args.lr:g}"
hist = pd.DataFrame(log["history"])
hist.to_csv(C.TABLES / f"s3_training_curve_{tag}.csv", index=False)

# Per-epoch dev scores of this run, added to the learning-rate comparison table
key = f"eval_{log['metric']}"
evals = hist.dropna(subset=[key]) if key in hist else hist.iloc[0:0]
rows = pd.DataFrame({"lr": args.lr, "epoch": evals["epoch"].round().astype(int), "dev_ndcg@10": evals[key].round(4),
                     "s2_dev_ndcg@10": s2["dev_ndcg@10"], "out": args.out})
comp_path = C.TABLES / "s3_lr_comparison.csv"
comp = pd.read_csv(comp_path) if comp_path.exists() else rows.iloc[0:0]
comp = pd.concat([comp[comp["out"] != args.out], rows]).sort_values(["lr", "epoch"], ascending=[False, True])
comp.to_csv(comp_path, index=False)
print(comp.to_string(index=False))

# Freeze this run as S3 only if its best epoch beats the S3 frozen so far
prev = C.load_frozen("dense_s3") if (C.FROZEN / "dense_s3.json").exists() else None
prev_best = prev["best_checkpoint_dev_ndcg@10"] if prev and prev.get("model") != args.out + "/final" else -1
if log["best_metric"] <= prev_best:
    print(f"Not frozen: best epoch {log['best_metric']:.4f} <= current S3 {prev_best:.4f} ({prev['model']})")
    raise SystemExit
cfg = {"model": args.out + "/final", "max_len": max_len, "base_model": C.EMBED_MODEL,
       "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
       "best_checkpoint": str(Path(log["best_checkpoint"]).relative_to(C.ROOT)) if log["best_checkpoint"] else None, "best_checkpoint_dev_ndcg@10": log["best_metric"]}
C.save_json(cfg, C.FROZEN / "dense_s3.json")

dev_q, dev_t = data.split("dev")
run = dense(data, cfg).search(dev_q, dev_t, C.TOPK)
save_run(run, run_path("dev", C.S3))
s3 = float(M.per_query(run, data.qrels["dev"])["ndcg@10"].mean())
gain = s3 - s2["dev_ndcg@10"]
print(f"S3 frozen: {cfg['model']}  dev nDCG@10 = {s3:.4f} (S2 {s2['dev_ndcg@10']:.4f}, gain {gain:+.4f})")
if gain < 0.01:
    print("Risk R3: gain < 0.01 over S2. Report it as an RQ3 result.")
