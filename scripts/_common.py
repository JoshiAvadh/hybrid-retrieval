"""Shared helpers for the numbered scripts. Importing this module puts src/ on the path,
so the scripts also run without `pip install -e .`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from hybridrag import config as C  # noqa: E402
from hybridrag import metrics as M  # noqa: E402
from hybridrag.runs import load_run, run_path  # noqa: E402


def eval_table(runs: dict, qrels: dict, n_boot: int = 1000) -> tuple[pd.DataFrame, dict]:
    """Summary row per system plus the per-query frames (for significance tests and analysis)."""
    rows, per_q = [], {}
    for name, run in runs.items():
        pq = M.per_query(run, qrels)
        per_q[name] = pq
        rows.append({"system": C.SYSTEM_LABELS.get(name, name), "id": name, **M.summarize(pq, n_boot)})
    return pd.DataFrame(rows), per_q


def load_runs(split: str, systems) -> dict:
    return {s: load_run(run_path(split, s)) for s in systems if run_path(split, s).exists()}


def subset_arg(parser):
    parser.add_argument("--subset", type=int, default=None,
                        help="smoke test only: keep dev/test gold passages + N random passages")
    return parser
