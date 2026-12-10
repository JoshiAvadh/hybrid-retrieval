"""S3: fine-tune bge-small with Multiple Negatives Ranking Loss plus one BM25 hard negative [3], [16].

Also used for the CSULB adaptation (RQ3) with synthetic questions instead of FiQA train pairs.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from . import config as C


def hard_negative_examples(qrels: dict, queries: dict, docs: dict, bm25_run: dict, near_dup: dict,
                           lo: int = 10, hi: int = 50, seed: int = C.SEED) -> list[dict]:
    """One (query, positive, hard negative) triple per labelled pair. The negative is drawn from the query's
    BM25 ranks lo..hi, excluding labelled passages and near-duplicates of them (likely unlabelled answers)."""
    rng = random.Random(seed)
    all_ids = list(docs)
    rows, no_pool = [], 0
    for qid, rel in qrels.items():
        if qid not in queries:
            continue
        gold = {d for d, s in rel.items() if s > 0 and d in docs}
        if not gold:
            continue
        banned = set(gold)
        for g in gold:
            banned |= set(near_dup.get(g, ()))
        pool = [d for d, _ in bm25_run.get(qid, [])[lo - 1:hi] if d not in banned and d in docs]
        for pos in sorted(gold):
            if pool:
                neg = rng.choice(pool)
            else:                                   # rare: BM25 found almost nothing; use a random passage
                no_pool += 1
                neg = rng.choice(all_ids)
                while neg in banned:
                    neg = rng.choice(all_ids)
            rows.append({"anchor": C.BGE_QUERY_PREFIX + queries[qid], "positive": docs[pos], "negative": docs[neg]})
    if no_pool:
        print(f"{no_pool} pairs had no BM25 hard-negative pool and used a random negative")
    return rows


def train(examples: list[dict], out_dir: Path, base_model: str = C.EMBED_MODEL, max_len: int = 512,
          epochs: int = 3, lr: float = 2e-5, batch_size: int = 32, warmup_ratio: float = 0.1,
          dev: dict | None = None, seed: int = C.SEED, mini_batch_size: int = 8, resume: bool = False) -> dict:
    """Train and save the best checkpoint (by dev nDCG@10 when `dev` is given) to out_dir/final.

    dev = {"queries": {qid: text}, "corpus": {doc_id: text}, "qrels": {qid: {doc_id: score}}}
    """
    from datasets import Dataset as HFDataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    C.set_seed(seed)
    dev_name = C.device()
    # MPS's fused attention kernel (SDPA) does not support attention dropout in training. Turning off only the
    # attention-probability dropout keeps the fast kernel (the eager fallback encodes ~50x slower); hidden-layer
    # dropout stays at its default.
    ck = {"attention_probs_dropout_prob": 0.0} if dev_name == "mps" else {}
    model = SentenceTransformer(base_model, device=dev_name, config_kwargs=ck)
    model.max_seq_length = max_len
    cols = ["anchor", "positive"] + (["negative"] if examples and "negative" in examples[0] else [])
    train_ds = HFDataset.from_dict({c: [e[c] for e in examples] for c in cols})
    # Cached MNRL (GradCache): same loss and gradients as MNRL with the full batch of in-batch negatives,
    # but encodes in mini-batches so batch 32 x 512 tokens fits on a laptop GPU.
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size)

    evaluator, metric = None, None
    if dev:
        from sentence_transformers.evaluation import InformationRetrievalEvaluator

        evaluator = InformationRetrievalEvaluator(
            queries={q: C.BGE_QUERY_PREFIX + t for q, t in dev["queries"].items()},
            corpus=dev["corpus"],
            relevant_docs={q: {d for d, s in r.items() if s > 0} for q, r in dev["qrels"].items()},
            name="dev", ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[10], precision_recall_at_k=[10, 100],
            map_at_k=[100], batch_size=128, show_progress_bar=False,
        )
        if resume:                                  # already measured in the first part of the run
            before, metric = None, "dev_cosine_ndcg@10"
        else:
            before = evaluator(model)
            metric = next(k for k in before if k.endswith("ndcg@10"))
            print(f"dev nDCG@10 before training: {before[metric]:.4f}")

    out_dir = Path(out_dir)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        # warm-up given in steps (works with transformers v4 and v5; v5 deprecates warmup_ratio)
        warmup_steps=int(warmup_ratio * epochs * math.ceil(len(examples) / batch_size)),
        fp16=(dev_name == "cuda"),
        batch_sampler=BatchSamplers.NO_DUPLICATES,      # no repeated query/passage inside a batch (false in-batch negatives)
        eval_strategy="epoch" if evaluator else "no",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=bool(evaluator),
        metric_for_best_model=f"eval_{metric}" if evaluator else None,
        greater_is_better=True,
        logging_steps=25,
        seed=seed,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss, evaluator=evaluator)
    # resume=True continues from the latest epoch checkpoint (weights, optimizer, scheduler, data order)
    trainer.train(resume_from_checkpoint=True if resume else None)
    final = out_dir / "final"
    model.save(str(final))
    log = {"history": trainer.state.log_history, "best_metric": trainer.state.best_metric,
           "best_checkpoint": trainer.state.best_model_checkpoint, "metric": metric,
           "dev_ndcg@10_before": before[metric] if before else None, "resumed": resume,
           "settings": {"base_model": base_model, "max_len": max_len, "epochs": epochs, "lr": lr,
                        "batch_size": batch_size, "mini_batch_size": mini_batch_size,
                        "loss": "CachedMultipleNegativesRankingLoss",
                        "attention_dropout_off": dev_name == "mps", "warmup_ratio": warmup_ratio, "seed": seed,
                        "n_examples": len(examples), "hard_negative": "negative" in cols}}
    C.save_json(log, out_dir / "training_log.json")
    return log
