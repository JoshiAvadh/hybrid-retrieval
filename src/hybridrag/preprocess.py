"""FiQA preprocessing steps P1-P5 and P8 from the Phase 3 plan.

P1 decode HTML entities, P2 replace URLs with their domain, P3 merge exact duplicates (keeping labels),
P4 flag empty / very short passages, P5 flag near-duplicates (evaluation and hard-negative filtering only),
P8 identifier normalization for BM25 (applied at indexing time, see bm25.py).
The same cleaned text goes to every system.
"""
from __future__ import annotations

import html
import re
from collections import defaultdict

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\])]+", re.I)
WS_RE = re.compile(r"\s+")


def _url_to_domain(m: re.Match) -> str:
    u = re.sub(r"^https?://", "", m.group(0), flags=re.I)
    u = re.sub(r"^www\.", "", u, flags=re.I)
    domain = re.split(r"[/?#:]", u, maxsplit=1)[0].rstrip(".,;")
    return f" {domain.lower()} " if domain else " "


def clean_text(text: str) -> str:
    """P1 + P2: decode HTML entities (twice, for double-escaped text), keep only a URL's domain,
    then normalize whitespace."""
    for _ in range(2):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = URL_RE.sub(_url_to_domain, text)
    return WS_RE.sub(" ", text).strip()


# P8: join identifier parts that the default bm25s tokenizer would split or drop.
# "401(k)" -> "401k", "W-2" -> "W2", "W-8BEN" -> "W8BEN", "1099-MISC" -> "1099MISC", "1040-ES" -> "1040ES"
_ID_RULES = [
    (re.compile(r"\b(\d{3})\s?\(\s?([a-z])\s?\)", re.I), r"\1\2"),
    (re.compile(r"\b([a-z]{1,2})-(\d[\da-z]*)\b", re.I), r"\1\2"),
    (re.compile(r"\b(\d{3,4})-(misc|nec|int|div|oid|sa|ez|es|sr|nr|[a-z])\b", re.I), r"\1\2"),
]


def normalize_identifiers(text: str) -> str:
    for pattern, repl in _ID_RULES:
        text = pattern.sub(repl, text)
    return text


def exact_duplicate_groups(docs: dict[str, str]) -> list[list[str]]:
    groups = defaultdict(list)
    for d, t in docs.items():
        if t:
            groups[WS_RE.sub(" ", t.lower()).strip()].append(d)
    return [g for g in groups.values() if len(g) > 1]


def merge_duplicates(docs, qrels):
    """P3: keep the first passage of each exact-duplicate group and move every label to it,
    so a relevant copy is never dropped. Returns (docs, qrels, mapping removed_id -> kept_id)."""
    mapping = {}
    for g in exact_duplicate_groups(docs):
        for d in g[1:]:
            mapping[d] = g[0]
    new_docs = {d: t for d, t in docs.items() if d not in mapping}
    new_qrels = {}
    for split, q in qrels.items():
        out = {}
        for qid, rel in q.items():
            merged: dict[str, int] = {}
            for d, s in rel.items():
                k = mapping.get(d, d)
                merged[k] = max(merged.get(k, 0), s)
            out[qid] = merged
        new_qrels[split] = out
    return new_docs, new_qrels, mapping


def short_passages(docs: dict[str, str], min_words: int = 5):
    """P4: ids of empty and very short passages (kept in the corpus, flagged for robustness checks)."""
    empty = [d for d, t in docs.items() if not t.strip()]
    short = [d for d, t in docs.items() if t.strip() and len(t.split()) < min_words]
    return empty, short


def near_duplicate_pairs(docs: dict[str, str], threshold: float = 0.9, num_perm: int = 64, seed: int = 42):
    """P5: MinHash-LSH over word 5-shingles; pairs with estimated Jaccard >= threshold (exact copies excluded)."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    sigs = {}
    for d, t in docs.items():
        toks = t.lower().split()
        if len(toks) < 10:
            continue
        m = MinHash(num_perm=num_perm, seed=seed)
        for i in range(len(toks) - 4):
            m.update(" ".join(toks[i:i + 5]).encode())
        sigs[d] = m
        lsh.insert(d, m)
    pairs = set()
    for d, m in sigs.items():
        for o in lsh.query(m):
            if o != d and WS_RE.sub(" ", docs[o].lower()) != WS_RE.sub(" ", docs[d].lower()):
                pairs.add(tuple(sorted((d, o))))
    return sorted(pairs)


def neighbours(pairs) -> dict[str, set[str]]:
    nb = defaultdict(set)
    for a, b in pairs:
        nb[a].add(b)
        nb[b].add(a)
    return nb
