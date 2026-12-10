"""Secondary outcome (Phases 1-2): does better retrieval give better generated answers? CSULB only, because
every CSULB question has an exact answer quote, so correctness can be checked; FiQA answers are opinions.

Step 1 (generate):
    python scripts/csulb_06_rag_answers.py generate [--questions csulb/questions.csv] [--split test]
  A fixed generator (Qwen2.5-3B-Instruct, greedy decoding, same prompt and passage budget for every system)
  answers each question from the top-k passages of each retrieval condition:
    closed_book (no passages), bm25, dense (S2), hybrid (BM25 + S2, FiQA-frozen fusion), oracle (gold chunk only).
  Writes results/rag/answers_<tag>.jsonl with automatic measures: gold passage in context, abstention,
  cited passages, and whether a cited passage is a gold passage.

Step 2 (judge sheet): `export` writes results/rag/judge_sheet_<tag>.csv, shuffled, with the condition hidden:
  question, reference answer quote, generated answer and the text of the passages it cites. A judge fills
    correct    1 = the answer states the fact in the reference quote (and does not contradict it), else 0
    supported  1 = every claim in the answer is supported by the passages it cites, else 0
               (blank for closed_book and for abstentions)

Step 3 (score): `score` joins the judgments back and writes results/rag/rag_summary_<tag>.csv.
"""
import argparse
import json
import re
import time

import _common  # noqa: F401
import pandas as pd

from hybridrag import config as C
from hybridrag.csulb_data import QUESTIONS, chunks_path, load_csulb
from hybridrag.data import read_jsonl
from hybridrag.fusion import fuse
from hybridrag.systems import bm25, dense

GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ABSTAIN = "I cannot find this in the provided passages."
SYSTEM_RAG = ("You answer questions about California State University, Long Beach (CSULB) policies using only "
              "the numbered passages provided. Cite the passage numbers you used in square brackets, like [2]. "
              f"If the passages do not contain the answer, reply exactly: {ABSTAIN} "
              "Answer in at most three sentences.")
SYSTEM_CLOSED = ("Answer the question about California State University, Long Beach (CSULB) policies in at most "
                 "three sentences. If you do not know, reply exactly: I don't know.")
CONDITIONS = ["closed_book", "bm25", "dense", "hybrid", "oracle"]
OUT = C.RESULTS / "rag"

p = argparse.ArgumentParser()
p.add_argument("step", choices=["generate", "export", "score"])
p.add_argument("--questions", default=str(QUESTIONS))
p.add_argument("--split", default="test", choices=["dev", "test"])
p.add_argument("--k", type=int, default=5, help="passages given to the generator")
p.add_argument("--max-new-tokens", type=int, default=160)
args = p.parse_args()
tag = f"{'blind' if 'blind' in args.questions else 'main'}_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)
answers_path, sheet_path = OUT / f"answers_{tag}.jsonl", OUT / f"judge_sheet_{tag}.csv"

size = C.load_frozen("csulb_chunk")["chunk_size"]
d = load_csulb(size, args.questions)
url = {c["chunk_id"]: c["url"] for c in read_jsonl(chunks_path(size))}
qs = pd.read_csv(args.questions, dtype=str).set_index("qid")


def passage_block(ids: list[str]) -> str:
    return "\n\n".join(f"[{i + 1}] (source: {url[c].replace('https://www.', '')})\n{d.docs[c]}" for i, c in enumerate(ids))


if args.step == "generate":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qids, texts = d.split(args.split)
    qrels = d.qrels[args.split]
    r1 = bm25(d).search(qids, texts, 100)
    r2 = dense(d, C.load_frozen("dense_s2")).search(qids, texts, 100)
    rh = fuse(r1, r2, C.load_frozen("fusion_s4"), 100)
    contexts = {"bm25": r1, "dense": r2, "hybrid": rh}

    dev_name = C.device()
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, dtype=torch.float16 if dev_name != "cpu" else torch.float32)
    model = model.to(dev_name).eval()
    done = set()
    if answers_path.exists():
        done = {(r["qid"], r["condition"]) for r in read_jsonl(answers_path)}
    t0, n = time.time(), 0
    with open(answers_path, "a") as f:
        for qid, q in zip(qids, texts):
            gold = set(qrels.get(qid, {}))
            for cond in CONDITIONS:
                if (qid, cond) in done:
                    continue
                if cond == "closed_book":
                    ids, msgs = [], [{"role": "system", "content": SYSTEM_CLOSED}, {"role": "user", "content": q}]
                else:
                    ids = sorted(gold)[:args.k] if cond == "oracle" else [c for c, _ in contexts[cond][qid][:args.k]]
                    msgs = [{"role": "system", "content": SYSTEM_RAG},
                            {"role": "user", "content": f"Passages:\n\n{passage_block(ids)}\n\nQuestion: {q}"}]
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                              return_dict=True).to(dev_name)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
                ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", ans) if 1 <= int(m) <= len(ids)})
                rec = {"qid": qid, "condition": cond, "question": q, "passages": ids, "answer": ans,
                       "gold_in_context": bool(gold & set(ids)) if ids else None,
                       "abstained": ans.startswith(ABSTAIN[:25]) or ans.lower().startswith("i don't know"),
                       "cited": [ids[i - 1] for i in cited],
                       "cites_gold": bool(gold & {ids[i - 1] for i in cited}) if ids else None}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 20 == 0:
                    print(f"{n} answers, {(time.time() - t0) / n:.1f}s each")
    print(f"wrote {answers_path}")

elif args.step == "export":
    rows = []
    for r in read_jsonl(answers_path):
        cited_text = "\n\n".join(f"[{r['passages'].index(c) + 1}] {d.docs[c]}" for c in r["cited"])
        rows.append({"qid": r["qid"], "condition": r["condition"], "question": r["question"],
                     "reference_quote": qs.loc[r["qid"], "answer_span"], "answer": r["answer"],
                     "abstained": r["abstained"], "cited_passages": cited_text, "correct": "", "supported": ""})
    df = pd.DataFrame(rows).sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    df.insert(0, "row", range(len(df)))
    df.to_csv(sheet_path, index=False)
    print(f"{len(df)} rows -> {sheet_path} (the condition column is for scoring; hide it while judging)")

else:
    ans = pd.DataFrame(list(read_jsonl(answers_path)))
    ans = ans[ans.qid.isin(qs.index)]          # questions removed after author verification are excluded
    j = pd.read_csv(sheet_path, dtype={"qid": str})[["qid", "condition", "correct", "supported"]]
    df = ans.merge(j, on=["qid", "condition"], how="left")
    rows = []
    for cond in CONDITIONS:
        s = df[df.condition == cond]
        if s.empty:
            continue
        answered = s[~s.abstained]
        rows.append({"condition": cond, "n": len(s),
                     "gold_in_context": round(s.gold_in_context.astype(float).mean(), 3) if cond != "closed_book" else None,
                     "correct": round(s.correct.astype(float).mean(), 3),
                     "abstained": round(s.abstained.mean(), 3),
                     "cites_gold": round(s.cites_gold.astype(float).mean(), 3) if cond != "closed_book" else None,
                     "supported_of_answered": round(answered.supported.astype(float).mean(), 3)
                     if cond != "closed_book" and answered.supported.notna().any() else None})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"rag_summary_{tag}.csv", index=False)
    print(out.to_string(index=False))
