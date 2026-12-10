"""Ranked lists ("runs"): {query_id: [(doc_id, score), ...]} sorted by score, best first.
Saved as TSV with columns qid, doc_id, rank (1-based), score."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from . import config as C

Run = dict  # dict[str, list[tuple[str, float]]]


def run_path(split: str, system: str, root: Path | None = None) -> Path:
    return (root or C.RUNS) / split / f"{system}.tsv"


def save_run(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("qid\tdoc_id\trank\tscore\n")
        for qid, ranked in run.items():
            for r, (d, s) in enumerate(ranked, 1):
                f.write(f"{qid}\t{d}\t{r}\t{s:.6f}\n")


def load_run(path: Path) -> Run:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run the script that produces it first.")
    run = defaultdict(list)
    with open(path) as f:
        next(f)
        for line in f:
            qid, d, _, s = line.rstrip("\n").split("\t")
            run[qid].append((d, float(s)))
    return dict(run)


def doc_lists(run: Run) -> dict[str, list[str]]:
    return {q: [d for d, _ in ranked] for q, ranked in run.items()}
