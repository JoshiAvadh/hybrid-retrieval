"""Query features for RQ2: lexical overlap with the gold passage, identifier presence, lengths."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

FORM = re.compile(
    r"\b(?:401\s?\(?k\)?|403\s?\(?b\)?|457\s?\(?b\)?|529|1099(?:-[a-z]+)?|1040(?:[a-z]+)?|1098|w-?[249]|w-?8ben|8606"
    r"|hsa|fsa|roth|ira|sep|ssn|ein|itin|tfsa|rrsp|isa|sipp)\b", re.I)
TICKER = re.compile(r"(?<![A-Za-z])\$?[A-Z]{2,5}(?![A-Za-z])")
ACRONYM_STOP = {"I", "A", "US", "USA", "UK", "EU", "OK", "CEO", "CFO", "LLC", "INC", "ETF", "ETFS", "IRS", "FAQ", "TV",
                "PC", "ID", "AM", "PM", "NYC", "GDP", "CPA", "ATM", "DIY", "USD", "EUR", "GBP", "CAD", "AUD", "INR",
                "FYI", "IMO", "TL", "DR", "USPS", "LTD", "PLC", "LLP", "IPO", "IPOS", "CD", "CDS", "APR", "APY",
                "HELOC", "LOL"}


def content_words(text: str) -> set[str]:
    return {w for w in TOKEN.findall(text.lower()) if w not in SW and len(w) > 1}


def has_identifier(text: str) -> bool:
    """Tax form, account type or ticker-like token (same heuristic as the Phase 3 EDA)."""
    if FORM.search(text):
        return True
    return any(m.strip("$") not in ACRONYM_STOP for m in TICKER.findall(text))


def query_features(qrels: dict, queries: dict, docs: dict) -> pd.DataFrame:
    rows = {}
    cache: dict[str, set] = {}
    for qid, rel in qrels.items():
        if qid not in queries:
            continue
        gold = [d for d, s in rel.items() if s > 0 and d in docs]
        if not gold:
            continue
        qc = content_words(queries[qid])
        jac, cov = [], []
        for d in gold:
            if d not in cache:
                cache[d] = content_words(docs[d])
            dc = cache[d]
            union = qc | dc
            jac.append(len(qc & dc) / len(union) if union else 0.0)
            cov.append(len(qc & dc) / len(qc) if qc else 0.0)
        rows[qid] = {
            "jaccard": max(jac),
            "coverage": max(cov),
            "identifier": has_identifier(queries[qid]),
            "query_words": len(queries[qid].split()),
            "gold_words": float(np.mean([len(docs[d].split()) for d in gold])),
            "has_empty_gold": any(not docs[d].strip() for d in gold),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def terciles(values: pd.Series, cutoffs) -> pd.Series:
    c1, c2 = cutoffs
    # low <= c1 < medium <= c2 < high (same binning as the Phase 3 EDA, which gave 204 / 210 / 234 on test)
    return pd.cut(values, [-np.inf, c1, c2, np.inf], labels=["low", "medium", "high"], right=True)
