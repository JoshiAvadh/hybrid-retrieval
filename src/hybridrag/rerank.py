"""S5: rerank the top `depth` passages of a run with a cross-encoder [10].

The final score of a reranked passage is  alpha * first_stage + (1 - alpha) * cross_encoder,  with both
min-max normalized over the query's top `depth`. alpha = 0 is plain reranking. Passages below `depth`
keep their first-stage order underneath the reranked ones, so Recall@100 is unchanged.
"""
from __future__ import annotations

from . import config as C


def _minmax(pairs):
    vals = [s for _, s in pairs]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {d: 1.0 for d, _ in pairs}
    return {d: (s - lo) / (hi - lo) for d, s in pairs}


def combine(run: dict, ce: dict, depth: int, alpha: float = 0.0) -> dict:
    """Merge first-stage `run` and cross-encoder scores `ce` ({qid: {doc_id: score}}) for the top `depth`."""
    out = {}
    for q, ranked in run.items():
        top, rest = ranked[:depth], ranked[depth:]
        if not top:
            out[q] = []
            continue
        first = _minmax(top)
        cross = _minmax([(d, ce[q][d]) for d, _ in top])
        new = sorted(((d, alpha * first[d] + (1 - alpha) * cross[d]) for d, _ in top), key=lambda x: -x[1])
        # passages below the reranking depth follow in first-stage order, scored below every reranked one
        out[q] = new + [(d, -1.0 - i) for i, (d, _) in enumerate(rest)]
    return out


class CrossEncoderReranker:
    def __init__(self, model_name: str = C.RERANK_MODEL, max_len: int = 512, batch_size: int = 64):
        from sentence_transformers import CrossEncoder

        self.device = C.device()
        self.model = CrossEncoder(model_name, max_length=max_len, device=self.device)
        if self.device == "cuda":
            self.model.model.half()
        self.batch_size = batch_size

    def score(self, run: dict, queries: dict[str, str], docs: dict[str, str], depth: int = 100) -> dict:
        """Cross-encoder score for each of the top `depth` passages: {qid: {doc_id: score}}."""
        out = {}
        for n, q in enumerate(run):
            cands = [d for d, _ in run[q][:depth]]
            if cands:
                s = self.model.predict([(queries[q], docs[d]) for d in cands], batch_size=self.batch_size,
                                       show_progress_bar=False)
                out[q] = dict(zip(cands, map(float, s)))
            else:
                out[q] = {}
            if (n + 1) % 100 == 0:
                print(f"  reranked {n + 1}/{len(run)} queries")
        return out

    def rerank(self, run: dict, queries: dict[str, str], docs: dict[str, str], depth: int = 100,
               alpha: float = 0.0) -> dict:
        return combine(run, self.score(run, queries, docs, depth), depth, alpha)
