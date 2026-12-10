"""RQ3: adapt a copy of S2 to CSULB with synthetic questions [16], [17].

1. Generate 3 questions per chunk with a T5 query-generation model (sampling, seed 42).
2. Fine-tune bge-small with the same loss and settings as S3 (MNRL). Only synthetic questions are used;
   the team-written test questions are never shown to the model. Checkpoints are selected on the
   CSULB dev questions.
"""
import argparse

import _common  # noqa: F401
import pandas as pd

from hybridrag import config as C
from hybridrag.csulb_data import load_csulb
from hybridrag.finetune import train

p = argparse.ArgumentParser()
p.add_argument("--per-chunk", type=int, default=3)
p.add_argument("--epochs", type=int, default=3)
args = p.parse_args()
C.set_seed()

size = C.load_frozen("csulb_chunk")["chunk_size"]
s2 = C.load_frozen("dense_s2")
d = load_csulb(size)

out_q = C.ROOT / "csulb" / f"synthetic_questions_{size}.csv"
if out_q.exists():
    syn = pd.read_csv(out_q, dtype=str)
    print(f"Reusing {len(syn)} synthetic questions from {out_q.name}")
else:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev = C.device()
    tok = AutoTokenizer.from_pretrained(C.QGEN_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(C.QGEN_MODEL).to(dev).eval()
    rows = []
    for start in range(0, len(d.doc_ids), 16):
        ids = d.doc_ids[start:start + 16]
        enc = tok([d.docs[i] for i in ids], max_length=384, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=64, do_sample=True, top_p=0.95, num_return_sequences=args.per_chunk)
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for j, cid in enumerate(ids):
            for q in dict.fromkeys(texts[j * args.per_chunk:(j + 1) * args.per_chunk]):   # drop exact repeats
                rows.append({"chunk_id": cid, "question": q})
    syn = pd.DataFrame(rows)
    syn.to_csv(out_q, index=False)
    print(f"Generated {len(syn)} synthetic questions -> {out_q.name}")

examples = [{"anchor": C.BGE_QUERY_PREFIX + r.question, "positive": d.docs[r.chunk_id]} for r in syn.itertuples()]
dev_q, _ = d.split("dev")
dev = {"queries": {q: d.queries[q] for q in dev_q}, "corpus": d.docs, "qrels": d.qrels["dev"]} if dev_q else None
log = train(examples, C.MODELS / "csulb_adapted", base_model=C.EMBED_MODEL, max_len=s2["max_len"],
            epochs=args.epochs, dev=dev)
C.save_json({"model": "models/csulb_adapted/final", "max_len": s2["max_len"], "chunk_size": size,
             "synthetic_questions": len(syn), "best_dev_ndcg@10": log["best_metric"]}, C.FROZEN / "dense_csulb.json")
