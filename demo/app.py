"""Live demo: ask a question and see which search system puts a correct answer near the top.

    python demo/app.py            # needs data/processed, configs/frozen, cached embeddings and models/
    python demo/app.py --share    # public link (useful from Colab)
    python demo/app.py --no-rerank   # skip S5 (faster on CPU)

Tab 1 (FiQA): S1 BM25, S2 dense, S3 fine-tuned dense, S4 hybrid and S5 hybrid + reranker, exactly as frozen
for the paper. The example questions come from the FiQA dev split (never the test split), chosen to show the
paper's findings: questions where the hybrid wins, where dense wins, identifier questions and questions
where the reranker helps. Labelled answers are marked, with each system's nDCG@10 for that question.

Tab 2 (CSULB): BM25, dense, their hybrid, the CSULB-adapted dense model and its hybrid over the 30 crawled CSULB policy pages, the setting where
the hybrid's gain is largest (paper, CSULB results table). Examples are the CSULB dev questions.

Layout, top to bottom: question box and one-click examples, a one-sentence verdict, a scoreboard (each
system's top 5 as boxes, green = labelled answer), then the passages of one chosen system with the
question's words highlighted.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402

from hybridrag import config as C  # noqa: E402
from hybridrag import metrics as M  # noqa: E402
from hybridrag.csulb_data import chunks_path, load_csulb  # noqa: E402
from hybridrag.data import load_dataset, read_jsonl  # noqa: E402
from hybridrag.fusion import fuse  # noqa: E402
from hybridrag.systems import bm25, dense, run_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--share", action="store_true")
p.add_argument("--no-rerank", action="store_true", help="skip S5 (faster on CPU)")
p.add_argument("--port", type=int, default=7860)
args = p.parse_args()

SHOW = 5  # passages shown per system

# Plain-language names first; the technical name is shown small underneath.
NAMES = {
    C.S1: ("Keyword search", "BM25 · matches exact words"),
    C.S2: ("Meaning-based search", "bge-small · matches meaning"),
    C.S3: ("Fine-tuned meaning-based", "bge-small trained on FiQA"),
    C.S4: ("Hybrid", "keyword + fine-tuned meaning-based"),
    C.S5: ("Hybrid + reranker", "hybrid, re-sorted by a MiniLM cross-encoder"),
    "c_bm25": ("Keyword search", "BM25 · matches exact words"),
    "c_dense": ("Meaning-based search", "bge-small · matches meaning"),
    "c_hybrid": ("Hybrid", "keyword + meaning-based"),
    "c_adapted": ("CSULB-adapted meaning-based", "bge-small trained on questions about these pages"),
    "c_hybrid_adapted": ("Hybrid with adapted model", "keyword + CSULB-adapted meaning-based"),
}

# ---------------------------------------------------------------- FiQA
fiqa = load_dataset()
FIQA_SYSTEMS = [C.S1, C.S2, C.S3, C.S4] + ([] if args.no_rerank else [C.S5])
FIQA_EXAMPLES = {   # FiQA dev qids, grouped by what they illustrate
    "Hybrid wins": ["1031", "600", "1983", "8715"],
    "Meaning-based wins": ["1131", "4039"],
    "Question contains a code": ["616", "7257", "7288"],
    "Reranker helps": ["10117", "1554", "5625"],
}
FIQA_QID = {fiqa.queries[q]: q for qs in FIQA_EXAMPLES.values() for q in qs}

# ---------------------------------------------------------------- CSULB
csulb_size = C.load_frozen("csulb_chunk")["chunk_size"]
csulb = load_csulb(csulb_size)
CHUNK_URL = {c["chunk_id"]: c["url"] for c in read_jsonl(chunks_path(csulb_size))}
CSULB_FUSION = C.load_frozen("fusion_s4")          # the FiQA-dev fusion setting, used unchanged on CSULB
CSULB_DEV, _ = csulb.split("dev")
CSULB_QID = {csulb.queries[q]: q for q in CSULB_DEV}
CSULB_SYSTEMS = ["c_bm25", "c_dense", "c_hybrid", "c_adapted", "c_hybrid_adapted"]
CSULB_EXAMPLES = {  # CSULB dev qids, grouped by what they show (see the per-question scores in the paper's dev runs)
    "Hybrid wins": ("Meaning-based search misses; the page uses the question's own words.",
                    ["cq021", "cq068", "cq003"]),
    "Keyword misses, hybrid still finds it": ("The hybrid keeps meaning-based search's correct answer.",
                                              ["cq058", "cq075", "cq042"]),
    "Question contains a code": ("A course code; every system finds it.", ["cq056"]),
    "Adapted model helps": ("Training on these pages moves the answer up.", ["cq076"]),
    "Hard for every system": ("No system finds the answer in its top 5.", ["cq035", "cq069"]),
}

print("Warming up models (indexes and embeddings load from cache) ...")
t0 = time.time()
run_all(fiqa, ["warmup"], ["warm up"], systems=FIQA_SYSTEMS, k=5)
bm25(csulb).search(["w"], ["warm up"], 5)
dense(csulb, C.load_frozen("dense_s2")).search(["w"], ["warm up"], 5)
dense(csulb, C.load_frozen("dense_csulb")).search(["w"], ["warm up"], 5)
print(f"ready in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------- rendering helpers
STOP = set("""a an and are as at be but by can do does for from how i if in into is it its my of on or so
that the their them then there these they this to was we what when where which who why will with you your
me am have has had not no yes get any all should would could off out own one use myself""".split())


def keywords(question: str) -> list[str]:
    words = {w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", question.lower()) if len(w) > 2 and w not in STOP}
    return sorted(words, key=len, reverse=True)


def highlight(text: str, words: list[str]) -> str:
    out = html.escape(text)
    if words:
        pat = re.compile(r"\b(" + "|".join(re.escape(html.escape(w)) for w in words) + r")(?:s|es|ed|ing|ment|ments)?\b", re.I)
        out = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", out)
    return out


def ordinal_rank(ranked: list, gold: set):
    for i, (d, _) in enumerate(ranked[:SHOW]):
        if d in gold:
            return i + 1
    return None


def verdict(results: dict, gold: set, order: list) -> str:
    if not gold:
        return ("<div class='verdict neutral'><b>Your own question:</b> there is no answer key, so nothing is "
                "marked correct. Compare the passages below and judge for yourself.</div>")
    first = {s: ordinal_rank(results[s]["ranked"], gold) for s in order}
    found = {s: r for s, r in first.items() if r}
    if not found:
        return ("<div class='verdict bad'>None of the systems found a known correct answer in its top "
                f"{SHOW}.</div>")
    best = min(found.values())
    winners = [NAMES[s][0] for s in order if first[s] == best]
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    who = join(winners)
    missed = [NAMES[s][0] for s in order if not first[s]]
    miss = f" {join(missed)} missed it." if missed else ""
    where = " · ".join(f"{NAMES[s][0]}: {'number ' + str(first[s]) if first[s] else 'not in top ' + str(SHOW)}"
                       for s in order)
    return (f"<div class='verdict good'><span class='big'>{html.escape(who)}</span> put a correct answer "
            f"at <b>number {best}</b>.{html.escape(miss)}<div class='where'>First correct answer · "
            f"{html.escape(where)}</div></div>")


def scoreboard(results: dict, gold: set, order: list, elapsed_ms: float, corpus: str) -> str:
    rows = []
    for s in order:
        name, tech = NAMES[s]
        ranked = results[s]["ranked"]
        boxes = "".join(
            f"<span class='box {'hit' if d in gold else ''}' title='Result {i + 1}'>{'✓' if d in gold else i + 1}</span>"
            for i, (d, _) in enumerate(ranked[:SHOW]))
        if gold:
            q = results[s]["ndcg"]
            score = (f"<div class='meter'><div class='fill' style='width:{q * 100:.0f}%'></div></div>"
                     f"<span class='num'>{q:.2f}</span>")
        else:
            score = "<span class='muted'>no answer key</span>"
        rows.append(f"<div class='row'><div class='name'><b>{name}</b><small>{tech}</small></div>"
                    f"<div class='boxes'>{boxes}</div><div class='score'>{score}</div></div>")
    head = ("<div class='row head'><div class='name'>System</div><div class='boxes'>Its top 5 results "
            "<span class='legend'><span class='box hit'>✓</span> = correct answer</span></div>"
            "<div class='score'>Ranking score (0–1)</div></div>")
    foot = (f"<p class='foot'>{len(order)} systems searched {corpus} in {elapsed_ms:.0f} milliseconds. "
            "The ranking score is 1 when a correct answer is first, and lower the further down it appears.</p>")
    return "<div class='board'>" + head + "".join(rows) + "</div>" + foot


def passages(state: dict, choice: str) -> str:
    if not state:
        return ""
    s = next(k for k in state["order"] if NAMES[k][0] == choice)
    gold, words, src = set(state["gold"]), state["words"], state.get("src", {})
    cards = []
    for i, (d, _) in enumerate(state["results"][s]["ranked"][:SHOW]):
        text = state["docs"][d]
        body = highlight(text[:700] + ("…" if len(text) > 700 else ""), words)
        tag = "<span class='tag'>✓ Correct answer</span>" if d in gold else ""
        link = (f"<a class='src' href='{html.escape(src[d])}' target='_blank'>"
                f"{html.escape(src[d].replace('https://www.csulb.edu/', 'csulb.edu/'))}</a>") if src.get(d) else ""
        cards.append(f"<div class='card {'hit' if d in gold else ''}'><div class='top'><span class='rank'>{i + 1}</span>"
                     f"{tag}{link}</div><p>{body}</p></div>")
    note = ("<p class='hint'>Highlighted words also appear in the question. Keyword search relies on these; "
            "meaning-based search can find answers that use different words.</p>")
    return note + "".join(cards)


def package(results, gold, order, docs, words, src=None):
    return {"results": results, "gold": sorted(gold), "order": order, "words": words, "src": src or {},
            "docs": {d: docs[d] for s in order for d, _ in results[s]["ranked"][:SHOW]}}


# ---------------------------------------------------------------- search
def search_fiqa(question: str, choice: str):
    question = (question or "").strip()
    if not question:
        return "", "", None, ""
    qid = FIQA_QID.get(question, "live")
    gold = set(fiqa.qrels["dev"].get(qid, {}))
    t0 = time.time()
    runs = run_all(fiqa, [qid], [question], systems=FIQA_SYSTEMS, k=C.TOPK)
    ms = 1000 * (time.time() - t0)
    results = {}
    for s in FIQA_SYSTEMS:
        ranked = runs[s].get(qid, [])
        nd = M.per_query({qid: ranked}, {qid: fiqa.qrels["dev"][qid]})["ndcg@10"].iloc[0] if gold else None
        results[s] = {"ranked": ranked[:10], "ndcg": nd}
    state = package(results, gold, FIQA_SYSTEMS, fiqa.docs, keywords(question))
    return (verdict(results, gold, FIQA_SYSTEMS), scoreboard(results, gold, FIQA_SYSTEMS, ms, "57,638 finance passages"),
            state, passages(state, choice))


def search_csulb(question: str, choice: str):
    question = (question or "").strip()
    if not question:
        return "", "", None, ""
    qid = CSULB_QID.get(question, "live")
    gold = set(csulb.qrels["dev"].get(qid, {}))
    t0 = time.time()
    r1 = bm25(csulb).search([qid], [question], C.TOPK)
    r2 = dense(csulb, C.load_frozen("dense_s2")).search([qid], [question], C.TOPK)
    rh = fuse(r1, r2, CSULB_FUSION, C.TOPK)
    ra = dense(csulb, C.load_frozen("dense_csulb")).search([qid], [question], C.TOPK)
    rha = fuse(r1, ra, CSULB_FUSION, C.TOPK)
    ms = 1000 * (time.time() - t0)
    results = {}
    for s, r in zip(CSULB_SYSTEMS, (r1, r2, rh, ra, rha)):
        ranked = r.get(qid, [])
        nd = M.per_query({qid: ranked}, {qid: csulb.qrels["dev"][qid]})["ndcg@10"].iloc[0] if gold else None
        results[s] = {"ranked": ranked[:10], "ndcg": nd}
    src = {d: CHUNK_URL.get(d, "") for s in CSULB_SYSTEMS for d, _ in results[s]["ranked"][:SHOW]}
    state = package(results, gold, CSULB_SYSTEMS, csulb.docs, keywords(question), src)
    return (verdict(results, gold, CSULB_SYSTEMS), scoreboard(results, gold, CSULB_SYSTEMS, ms, "30 CSULB policy pages"),
            state, passages(state, choice))


# ---------------------------------------------------------------- page
CSS = """
.gradio-container { max-width: 1240px !important; margin: auto; }
#hero h1 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; font-size: 40px; margin: 8px 0 4px; color: #14213D; }
#hero p { font-size: 18px; color: #46506A; margin: 0; }
.section-label { font-size: 15px; font-weight: 600; color: #14213D; margin: 18px 0 2px; }
.excards { gap: 16px !important; align-items: stretch !important; }
.excard { background: #fff !important; border: 1px solid #E2DCCD !important; border-radius: 14px !important; padding: 16px 16px 10px !important; gap: 0 !important; }
.excard { justify-content: flex-start !important; }
.excard > * { flex: 0 0 auto !important; }
.excard .ex-title { font-size: 16px; font-weight: 700; color: #B04E17; }
.excard .ex-desc { font-size: 13.5px; color: #6B7280; margin: 2px 0 8px; line-height: 1.4; }
button.exq { justify-content: flex-start !important; text-align: left !important; white-space: normal !important;
  background: transparent !important; border: 0 !important; border-top: 1px solid #EEE9DD !important; border-radius: 0 !important;
  box-shadow: none !important; padding: 10px 4px !important; font-size: 15px !important; font-weight: 400 !important;
  color: #14213D !important; line-height: 1.35 !important; min-height: 0 !important; }
button.exq:hover { color: #B04E17 !important; background: #FBF7F1 !important; }
.verdict { border-radius: 14px; padding: 18px 22px; font-size: 20px; line-height: 1.4; margin-top: 6px; }
.verdict .big { font-weight: 700; }
.verdict .where { font-size: 15px; margin-top: 6px; opacity: .85; }
.verdict.good { background: #E6F4EC; color: #14532D; border: 1px solid #A7D8B9; }
.verdict.bad { background: #FDECEC; color: #7F1D1D; border: 1px solid #F3B7B7; }
.verdict.neutral { background: #EEF2F8; color: #14213D; border: 1px solid #C9D2E3; }
.board { border: 1px solid #E2DCCD; border-radius: 14px; overflow: hidden; background: #fff; }
.board .row { display: grid; grid-template-columns: 300px 1fr 260px; align-items: center; gap: 16px; padding: 14px 20px; border-top: 1px solid #EEE9DD; }
.board .row.head { border-top: 0; background: #F6F4EE; font-size: 13px; font-weight: 600; color: #46506A; }
.board .name b { display: block; font-size: 18px; color: #14213D; }
.board .name small { color: #8A8F9C; font-size: 13px; }
.box { display: inline-flex; width: 44px; height: 44px; margin-right: 8px; border-radius: 10px; align-items: center; justify-content: center; background: #EEF0F4; color: #8A8F9C; font-weight: 700; font-size: 17px; }
.box.hit { background: #1F9D55; color: #fff; }
.legend { margin-left: 12px; font-weight: 400; }
.legend .box { width: 22px; height: 22px; font-size: 12px; border-radius: 6px; margin: 0 4px 0 0; vertical-align: middle; }
.meter { display: inline-block; width: 150px; height: 10px; border-radius: 99px; background: #EEF0F4; vertical-align: middle; margin-right: 10px; }
.meter .fill { height: 100%; border-radius: 99px; background: #B04E17; }
.num { font-weight: 700; font-size: 18px; color: #14213D; }
.muted, .foot, .hint { color: #8A8F9C; font-size: 14px; }
.foot { margin: 8px 4px 0; }
.card { border: 1px solid #E2DCCD; border-radius: 14px; padding: 16px 20px; margin: 10px 0; background: #fff; }
.card.hit { border: 2px solid #1F9D55; background: #F3FBF6; }
.card .top { display: flex; align-items: center; gap: 12px; margin-bottom: 6px; }
.card .rank { display: inline-flex; width: 32px; height: 32px; border-radius: 8px; background: #14213D; color: #fff; font-weight: 700; align-items: center; justify-content: center; }
.card .tag { background: #1F9D55; color: #fff; font-weight: 700; font-size: 13px; padding: 4px 10px; border-radius: 99px; }
.card .src { font-size: 13px; color: #2F6DB5; }
.card p { font-size: 16px; line-height: 1.55; color: #1D2433; margin: 0; }
.empty { margin-top: 18px; padding: 28px; border: 2px dashed #D8D1C0; border-radius: 14px; text-align: center; color: #6B7280; font-size: 17px; }
mark { background: #FCE7C8; color: inherit; padding: 0 2px; border-radius: 3px; }
"""

HEAD = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600'
        '&display=swap">')

SYSTEM_FONT = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#FBEFE7", c100="#F6DCCB", c200="#EDB998", c300="#E39565", c400="#D27237",
                                c500="#B04E17", c600="#9A4413", c700="#7F3810", c800="#642C0D", c900="#4A210A",
                                c950="#311606"),
    neutral_hue="slate",
    font=SYSTEM_FONT,
).set(body_background_fill="#F6F4EE", block_radius="14px", button_large_radius="12px")


def short(q: str, n: int = 80) -> str:
    return q if len(q) <= n else q[: n - 1].rstrip() + "…"


def build_tab(label, examples, search_fn, order, placeholder, intro):
    """examples: {group: (description, [questions])}"""
    with gr.Tab(label):
        gr.Markdown(intro)
        with gr.Row(equal_height=True):
            q = gr.Textbox(show_label=False, placeholder=placeholder, scale=5, lines=1, max_lines=2, autofocus=True)
            go = gr.Button("Search", variant="primary", scale=1, size="lg")
        gr.HTML("<div class='section-label'>Or click an example to run it</div>")
        chips = []
        with gr.Row(elem_classes="excards", equal_height=True):
            for group, (desc, questions) in examples.items():
                with gr.Column(elem_classes="excard", min_width=220):
                    gr.HTML(f"<div class='ex-title'>{html.escape(group)}</div>"
                            f"<div class='ex-desc'>{html.escape(desc)}</div>")
                    for text in questions:
                        chips.append((gr.Button(short(text), size="sm", elem_classes="exq"), text))
        empty = gr.HTML("<div class='empty'>Results will appear here. Click a question above, or type your own "
                        "and press Search.</div>")
        with gr.Column(visible=False) as results:
            verdict_html = gr.HTML()
            board_html = gr.HTML()
            pick = gr.Radio([NAMES[s][0] for s in order], value="Hybrid", label="Read the top 5 passages from",
                            interactive=True)
            cards_html = gr.HTML()
        state = gr.State(None)

        def run(question, choice):
            out = search_fn(question, choice)
            shown = bool((question or "").strip())
            return (*out, gr.Column(visible=shown), gr.HTML(visible=not shown))

        outs = [verdict_html, board_html, state, cards_html, results, empty]
        go.click(run, inputs=[q, pick], outputs=outs, scroll_to_output=True)
        q.submit(run, inputs=[q, pick], outputs=outs, scroll_to_output=True)
        for btn, text in chips:
            btn.click(lambda t=text: t, outputs=q).then(run, inputs=[q, pick], outputs=outs, scroll_to_output=True)
        pick.change(passages, inputs=[state, pick], outputs=cards_html)


with gr.Blocks(title="When does hybrid search help?") as demo:
    gr.HTML("<div id='hero'><h1>When does hybrid search help?</h1><p>Ask a question and see which search "
            "system puts a correct answer near the top: keyword search, meaning-based search, or a hybrid of "
            "both.</p></div>")
    with gr.Tabs():
        fq = lambda key: [fiqa.queries[q] for q in FIQA_EXAMPLES[key]]  # noqa: E731
        build_tab(
            "Finance forum (FiQA)",
            {"Hybrid wins": ("Each half finds something; combined, the answer rises to the top.", fq("Hybrid wins")),
             "Meaning-based wins": ("Mixing in keyword search pushes the answer down.", fq("Meaning-based wins")),
             "Question contains a code": ("Tax terms and tickers, such as VAT, AGI or PWT.TO.",
                                          fq("Question contains a code")),
             "Reranker helps": ("A slower, careful model moves the answer up.", fq("Reranker helps"))},
            search_fiqa, FIQA_SYSTEMS,
            "Ask a personal-finance question, e.g. Can I contribute to a Roth IRA and a 401(k) in the same year?",
            "Searching **57,638** passages from a public personal-finance forum. Example questions have an "
            "answer key, so correct answers are marked in green.")
        build_tab(
            "CSULB policy pages",
            {g: (d, [csulb.queries[q] for q in qs if q in CSULB_DEV]) for g, (d, qs) in CSULB_EXAMPLES.items()},
            search_csulb, CSULB_SYSTEMS,
            "Ask about a CSULB policy, e.g. How many units can I take in winter?",
            "Searching **30 CSULB policy pages**. Students' questions share many words with these pages, which "
            "is where the hybrid helps most.")

demo.launch(share=args.share, server_port=args.port, theme=THEME, css=CSS, head=HEAD)
