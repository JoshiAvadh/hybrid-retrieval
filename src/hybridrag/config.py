"""Paths and fixed settings shared by every script.

All paths are relative to the repository root. Set HR_ROOT to run the pipeline in another folder
(for example a scratch copy used for a quick smoke test).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("HR_ROOT", Path(__file__).resolve().parents[2]))

DATA = ROOT / "data"
FIQA_RAW = DATA / "fiqa"                 # BEIR files as downloaded
PROCESSED = DATA / "processed"           # output of scripts/01_prepare_data.py
CSULB = DATA / "csulb"                   # crawl snapshots, chunks, questions
CACHE = ROOT / "cache"                   # corpus embeddings
MODELS = ROOT / "models"                 # fine-tuned checkpoints
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"                  # ranked lists, one TSV per system and split
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
FROZEN = ROOT / "configs" / "frozen"     # settings chosen on dev; the test script reads only these

SEED = 42
TOPK = 100                               # depth of every saved ranked list

FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
FIQA_MD5 = "17918ed23cd04fb15047f73e6c3bd9d9"   # value published in the BEIR repository

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QGEN_MODEL = "BeIR/query-gen-msmarco-t5-base-v1"

# System names used in file names, tables and figures
S1, S2, S3, S4P, S4, S5 = "S1_bm25", "S2_dense", "S3_finetuned", "S4p_hybrid_pretrained", "S4_hybrid", "S5_rerank"
SYSTEM_LABELS = {
    S1: "S1 BM25",
    S2: "S2 bge-small",
    S3: "S3 fine-tuned",
    S4P: "S4′ hybrid (S1+S2)",
    S4: "S4 hybrid (S1+S3)",
    S5: "S5 S4 + reranker",
}


def ensure_dirs() -> None:
    for d in (DATA, PROCESSED, CSULB, CACHE, MODELS, RUNS, TABLES, FIGURES, FROZEN):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def load_frozen(name: str) -> dict:
    """Read a setting frozen on dev. Fails loudly if the dev step that writes it has not been run."""
    path = FROZEN / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run the dev-tuning script that writes it before using this setting."
        )
    return load_json(path)
