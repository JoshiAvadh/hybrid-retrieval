"""CSULB policy pages: polite crawl with a dated snapshot and manifest, main-content extraction,
heading-aware chunking, and answer-span relevance labels."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import re
import time
import urllib.robotparser
from pathlib import Path

USER_AGENT = "CECS551-student-research (non-commercial course project)"
STRIP_TAGS = ["nav", "header", "footer", "script", "style", "aside", "form", "noscript"]


def url_to_filename(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", url.lower()).strip("_")[-80:] + ".html"


def crawl(urls: list[str], out_root: Path, delay: float = 2.0) -> Path:
    """Fetch each allowed URL once, save the HTML in a dated snapshot folder and write manifest.csv
    (url, fetched_at, file, sha256, status, robots_allowed)."""
    import requests

    snap = Path(out_root) / f"snapshot_{dt.date.today().isoformat()}"
    snap.mkdir(parents=True, exist_ok=True)
    rp = urllib.robotparser.RobotFileParser("https://www.csulb.edu/robots.txt")
    rp.read()
    rows = []
    for i, url in enumerate(urls):
        row = {"url": url, "fetched_at": "", "file": "", "sha256": "", "status": "", "robots_allowed": rp.can_fetch(USER_AGENT, url)}
        if row["robots_allowed"]:
            try:
                r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
                row["status"] = r.status_code
                row["fetched_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                if r.ok:
                    name = url_to_filename(url)
                    (snap / name).write_bytes(r.content)
                    row["file"] = name
                    row["sha256"] = hashlib.sha256(r.content).hexdigest()
            except Exception as e:  # network errors are recorded, not fatal
                row["status"] = f"error: {str(e)[:100]}"
        rows.append(row)
        print(f"[{i + 1}/{len(urls)}] {row['status']} {url}")
        if i + 1 < len(urls):
            time.sleep(delay)
    with open(snap / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return snap


def extract_sections(html: str):
    """Keep <main> (C1), drop navigation and other boilerplate; return title, full-page text and
    (heading, text) sections."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    page_text = soup.get_text(" ", strip=True)
    main = soup.find("main") or soup.find(id=re.compile("main", re.I)) or soup.body or soup
    for tag in main.find_all(STRIP_TAGS):
        tag.decompose()
    sections, heading, buf = [], "", []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "dd", "dt"]):
        if el.name in ("h1", "h2", "h3", "h4"):
            if buf:
                sections.append((heading, " ".join(buf)))
            heading, buf = el.get_text(" ", strip=True), []
        else:
            t = el.get_text(" ", strip=True)
            if t and (not buf or t != buf[-1]):
                buf.append(t)
    if buf:
        sections.append((heading, " ".join(buf)))
    title = soup.title.get_text(strip=True) if soup.title else ""
    return title, page_text, sections


def chunk_sections(sections, size_tokens: int, overlap_tokens: int = 50, words_per_token: float = 1 / 1.3):
    """C2: split each section into overlapping windows; every chunk starts with its section heading.
    Window sizes are given in tokens and converted with ~1.3 tokens per word."""
    win = max(1, int(size_tokens * words_per_token))
    step = max(1, int((size_tokens - overlap_tokens) * words_per_token))
    chunks = []
    for heading, text in sections:
        words = text.split()
        prefix = (heading + ". ") if heading else ""
        for i in range(0, max(1, len(words)), step):
            piece = words[i:i + win]
            if piece:
                chunks.append({"heading": heading, "text": prefix + " ".join(piece)})
            if i + win >= len(words):
                break
    return chunks


def _norm(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def relevant_chunks(chunks: list[dict], gold_url: str, answer_span: str) -> list[str]:
    """Chunks of the gold page that contain the whole answer span. If the span crosses a chunk boundary,
    the chunk(s) holding most of its words are relevant. Labels stay valid whatever the chunk size."""
    span = _norm(answer_span)
    cands = [c for c in chunks if c["url"] == gold_url]
    if not span or not cands:
        return []
    span_str = " ".join(span)
    full = [c["chunk_id"] for c in cands if span_str in " ".join(_norm(c["text"]))]
    if full:
        return full
    span_set = set(span)
    overlap = {c["chunk_id"]: len(span_set & set(_norm(c["text"]))) for c in cands}
    best = max(overlap.values())
    return [cid for cid, v in overlap.items() if v == best and v > 0]
