"""Crawl the CSULB pages in csulb/urls.txt (robots.txt checked, 2 s between requests), save a dated HTML
snapshot with manifest.csv (url, fetch time, file, sha256), then extract main content and chunk it
at 200 / 300 / 400 tokens.

    python scripts/csulb_01_crawl.py                      # crawl now
    python scripts/csulb_01_crawl.py --snapshot data/csulb/snapshot_2026-11-20   # re-chunk a saved snapshot
"""
import argparse
import csv
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

from hybridrag import config as C
from hybridrag.csulb import chunk_sections, crawl, extract_sections
from hybridrag.csulb_data import chunks_path
from hybridrag.data import write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--snapshot", type=Path, default=None, help="use an existing snapshot folder instead of crawling")
p.add_argument("--sizes", type=int, nargs="+", default=[200, 300, 400])
args = p.parse_args()

urls = [u.strip() for u in open(C.ROOT / "csulb" / "urls.txt") if u.strip() and not u.startswith("#")]
snap = args.snapshot or crawl(urls, C.CSULB)
manifest = list(csv.DictReader(open(snap / "manifest.csv")))
C.ROOT.joinpath("csulb").mkdir(exist_ok=True)
pd.DataFrame(manifest).to_csv(C.ROOT / "csulb" / "manifest.csv", index=False)   # small; committed for provenance

pages, chunks = [], {s: [] for s in args.sizes}
for m in manifest:
    if not m["file"]:
        continue
    title, page_text, sections = extract_sections((snap / m["file"]).read_text(errors="ignore"))
    main_words = sum(len(t.split()) for _, t in sections)
    page_words = len(page_text.split())
    pages.append({"url": m["url"], "title": title, "page_words": page_words, "main_words": main_words,
                  "boilerplate_pct": round(100 * (1 - main_words / page_words), 1) if page_words else None,
                  "sections": len(sections)})
    for s in args.sizes:
        for c in chunk_sections(sections, s):
            chunks[s].append({"chunk_id": f"c{s}_{len(chunks[s]):05d}", "url": m["url"], **c})

for s in args.sizes:
    write_jsonl(chunks[s], chunks_path(s))
tab = pd.DataFrame(pages)
C.TABLES.mkdir(parents=True, exist_ok=True)
tab.to_csv(C.TABLES / "csulb_pages.csv", index=False)
print(tab.to_string(index=False))
print({s: len(v) for s, v in chunks.items()}, "chunks per size")
