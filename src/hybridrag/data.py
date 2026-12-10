"""Download, verify and load FiQA (BEIR version), raw or preprocessed."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C

SPLITS = ("train", "dev", "test")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_fiqa(zip_path: Path | None = None) -> dict:
    """Get fiqa.zip (or use a local copy), check its MD5 against BEIR's value, and unzip it to data/fiqa."""
    info = {}
    if (C.FIQA_RAW / "corpus.jsonl").exists():
        info["source"] = "already extracted"
        return info
    C.DATA.mkdir(parents=True, exist_ok=True)
    target = C.DATA / "fiqa.zip"
    if zip_path is not None:
        shutil.copy(zip_path, target)
        info["source"] = f"local copy of {Path(zip_path).name}"
    elif not target.exists():
        print(f"Downloading {C.FIQA_URL} ...")
        urllib.request.urlretrieve(C.FIQA_URL, target)
        info["source"] = "BEIR/UKP mirror"
    else:
        info["source"] = "existing data/fiqa.zip"
    got = md5(target)
    info.update({"md5": got, "md5_expected": C.FIQA_MD5, "md5_ok": got == C.FIQA_MD5})
    if not info["md5_ok"]:
        raise ValueError(f"MD5 mismatch for fiqa.zip: got {got}, expected {C.FIQA_MD5}")
    with zipfile.ZipFile(target) as z:
        z.extractall(C.DATA)
    return info


def read_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path) as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        if header and header[0].isdigit():      # file without a header row
            qrels[header[0]][header[1]] = int(header[2])
        for row in reader:
            if len(row) >= 3:
                qrels[row[0]][row[1]] = int(row[2])
    return dict(qrels)


def write_qrels(qrels: dict[str, dict[str, int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, rel in qrels.items():
            for did, s in rel.items():
                f.write(f"{qid}\t{did}\t{s}\n")


def load_raw_fiqa(root: Path = C.FIQA_RAW):
    docs = {}
    for d in read_jsonl(root / "corpus.jsonl"):
        docs[str(d["_id"])] = ((d.get("title") or "") + " " + (d.get("text") or "")).strip()
    queries = {str(d["_id"]): d["text"] for d in read_jsonl(root / "queries.jsonl")}
    qrels = {s: read_qrels(root / "qrels" / f"{s}.tsv") for s in SPLITS}
    return docs, queries, qrels


@dataclass
class Dataset:
    """Preprocessed FiQA as written by scripts/01_prepare_data.py."""
    doc_ids: list[str]
    docs: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]]
    flags: dict = field(default_factory=dict)

    def split(self, name: str) -> tuple[list[str], list[str]]:
        """Query ids and texts of a split (only queries that have both text and labels)."""
        qids = [q for q in self.qrels[name] if q in self.queries]
        return qids, [self.queries[q] for q in qids]

    def texts(self) -> list[str]:
        return [self.docs[d] for d in self.doc_ids]


def load_dataset(subset: int | None = None, seed: int = C.SEED) -> Dataset:
    """Load data/processed. `subset` keeps every gold passage of dev/test plus `subset` random passages;
    it exists only for quick smoke tests on a laptop and must not be used for reported numbers."""
    P = C.PROCESSED
    if not (P / "corpus.jsonl").exists():
        raise FileNotFoundError("data/processed is empty. Run scripts/00_download_data.py and 01_prepare_data.py first.")
    docs = {r["_id"]: r["text"] for r in read_jsonl(P / "corpus.jsonl")}
    queries = {r["_id"]: r["text"] for r in read_jsonl(P / "queries.jsonl")}
    qrels = {s: read_qrels(P / "qrels" / f"{s}.tsv") for s in SPLITS}
    flags = json.load(open(P / "flags.json")) if (P / "flags.json").exists() else {}
    if subset:
        rng = random.Random(seed)
        keep = {d for s in ("dev", "test") for rel in qrels[s].values() for d in rel}
        train_q = list(qrels["train"])[:600]
        keep |= {d for q in train_q for d in qrels["train"][q]}
        others = [d for d in docs if d not in keep]
        keep |= set(rng.sample(others, min(subset, len(others))))
        docs = {d: t for d, t in docs.items() if d in keep}
        qrels["train"] = {q: qrels["train"][q] for q in train_q}
        print(f"[subset mode] {len(docs):,} passages kept; numbers are NOT comparable to full runs")
    return Dataset(doc_ids=list(docs), docs=docs, queries=queries, qrels=qrels, flags=flags)
