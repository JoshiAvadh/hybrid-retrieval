"""Load CSULB chunks and team-written questions as a Dataset, with chunk-size-independent labels."""
from __future__ import annotations

import pandas as pd

from . import config as C
from .csulb import relevant_chunks
from .data import Dataset, read_jsonl

QUESTIONS = C.ROOT / "csulb" / "questions.csv"


def chunks_path(size: int):
    return C.ROOT / "csulb" / f"chunks_{size}.jsonl"


def load_csulb(size: int, questions=QUESTIONS) -> Dataset:
    """`questions` is the question file: csulb/questions.csv (main set) or csulb/questions_blind.csv."""
    chunks = list(read_jsonl(chunks_path(size)))
    if not chunks:
        raise SystemExit(f"{chunks_path(size)} is empty; run scripts/csulb_01_crawl.py first.")
    qs = pd.read_csv(questions, dtype=str).dropna(subset=["question", "gold_url", "answer_span", "split"])
    if qs.empty:
        raise SystemExit(f"No questions in {questions} yet.")
    qrels: dict = {"dev": {}, "test": {}}
    unlabelled = []
    for r in qs.itertuples():
        rel = relevant_chunks(chunks, r.gold_url, r.answer_span)
        if not rel:
            unlabelled.append(r.qid)
            continue
        split = r.split.strip().lower()
        if split not in qrels:
            raise SystemExit(f"Question {r.qid}: split must be 'dev' or 'test', got {r.split!r}")
        qrels[split][r.qid] = {c: 1 for c in rel}
    if unlabelled:
        print(f"Warning: answer span not found for {len(unlabelled)} question(s): {unlabelled[:10]}")
    docs = {c["chunk_id"]: c["text"] for c in chunks}
    queries = dict(zip(qs.qid, qs.question))
    flags = {"identifier": dict(zip(qs.qid, qs.has_identifier.fillna("0").str.strip().isin(["1", "true", "True", "yes"])))}
    return Dataset(doc_ids=list(docs), docs=docs, queries=queries, qrels=qrels, flags=flags)
