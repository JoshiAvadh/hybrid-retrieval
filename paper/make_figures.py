"""Generate every data figure used in paper/final_paper.tex from results/tables.

Run from the repo root:  .venv/bin/python paper/make_figures.py
Figures are written to paper/figures/ (PNG, 300 dpi, sized for an IEEE column).
Also prints the dataset statistics quoted in Table I of the paper.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
R = ROOT / "results" / "rag"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)

# One fixed colour per system family (validated categorical palette, light mode).
C_BM25, C_DENSE, C_HYB, C_RR = "#f47230", "#257de0", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL_W = 3.45      # IEEE single column (in)
FULL_W = 7.16     # IEEE two-column width (in)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def bar(ax, x, h, color, width, **kw):
    return ax.bar(x, h, width=width, color=color, edgecolor="white", linewidth=1.0, **kw)


def err(ax, x, y, lo, hi):
    ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)],
                fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- dataset statistics
def dataset_stats():
    qf = pd.read_csv(T / "query_features.csv")
    corpus_len = []
    with open(ROOT / "data/processed/corpus.jsonl") as f:
        for line in f:
            corpus_len.append(len(json.loads(line)["text"].split()))
    corpus_len = np.array(corpus_len)
    print(f"passages {len(corpus_len)}  mean words {corpus_len.mean():.1f}  median {np.median(corpus_len):.0f}"
          f"  >256w {np.mean(corpus_len > 256)*100:.1f}%")
    for s in ["train", "dev", "test"]:
        d = qf[qf.split == s]
        print(f"{s}: n={len(d)} query words mean {d.query_words.mean():.1f} median jaccard {d.jaccard.median():.3f}"
              f" identifier {d.identifier.sum()}")
    ch = [json.loads(l) for l in open(ROOT / "csulb/chunks_400.jsonl")]
    print("csulb chunks@400:", len(ch))
    return qf, corpus_len


# ---------------------------------------------------------------- Fig: data characteristics
def fig_data(qf, corpus_len):
    cut = json.load(open(ROOT / "configs/frozen/terciles.json"))["cutoffs"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55))
    ax = axes[0]
    d = qf[qf.split == "test"].jaccard.clip(upper=0.3)
    ax.hist(d, bins=np.linspace(0, 0.3, 31), color=C_DENSE, edgecolor="white", linewidth=0.6)
    for c in cut:
        ax.axvline(c, color=INK, lw=0.9, ls="--")
    ymax = ax.get_ylim()[1] * 1.15
    ax.set_ylim(0, ymax)
    ax.annotate("tercile cut-offs\n(0.036, 0.068)", xy=(cut[1], ymax * 0.80), xytext=(0.12, ymax * 0.80),
                fontsize=6.3, color=INK, va="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6))
    ax.set_xlabel("Query–answer overlap (Jaccard)")
    ax.set_ylabel("Test queries")
    ax.set_title("(a) Overlap and tercile cut-offs", loc="left")
    ax = axes[1]
    ax.hist(np.clip(corpus_len, 0, 800), bins=np.linspace(0, 800, 33), color=C_BM25,
            edgecolor="white", linewidth=0.6)
    ax.axvline(256, color=INK, lw=0.9, ls="--")
    ax.text(270, ax.get_ylim()[1] * 0.85, "256", fontsize=6.5, color=INK)
    ax.set_xlabel("Passage length (words, clipped at 800)")
    ax.set_ylabel("Passages")
    ax.set_title("(b) FiQA passage length", loc="left")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_data.png")


# ---------------------------------------------------------------- Fig: dev tuning (3 panels)
def fig_dev_tuning():
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.85))
    # (a) fusion weight sweep
    ax = axes[0]
    for fname, lab, col, mk in [("dev_fusion_s4_grid.csv", "S4 (BM25+S3)", C_HYB, "o"),
                                ("dev_fusion_s4p_grid.csv", "S4$'$ (BM25+S2)", C_DENSE, "s")]:
        g = pd.read_csv(T / fname)
        cv = g[g.method == "convex"].sort_values("alpha")
        ax.plot(cv.alpha, cv["dev_ndcg@10"], color=col, lw=1.6, marker=mk, ms=3.5, label=lab)
        best_rrf = g[g.method == "rrf"]["dev_ndcg@10"].max()
        ax.axhline(best_rrf, color=col, lw=0.8, ls=":")
    ax.text(0.0, 0.452, "dotted: best RRF setting", fontsize=6.5, color=INK2)
    ax.annotate(r"$\alpha$=0.6", xy=(0.6, 0.4393), xytext=(0.33, 0.405), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel(r"Dense weight $\alpha$ (0 = BM25 only, 1 = dense only)")
    ax.set_ylabel("Dev nDCG@10")
    ax.set_ylim(0.25, 0.465)
    ax.set_title("(a) Convex fusion weight", loc="left")
    ax.legend(loc="lower right")
    # (b) reranker depth x blend
    ax = axes[1]
    g = pd.read_csv(T / "dev_rerank_grid.csv")
    shades = {10: "#b6d5f8", 20: C_RR, 50: "#6aabf1", 100: "#1757ac"}
    for depth in [10, 20, 50, 100]:
        d = g[g.depth == depth]
        ax.plot(d.alpha, d["dev_ndcg@10"], color=shades[depth], lw=2.0 if depth == 20 else 1.2,
                marker="o", ms=3 if depth == 20 else 2, label=f"top {depth}")
    ax.axhline(0.4393, color=C_HYB, lw=0.9, ls="--")
    ax.text(0.9, 0.431, "S4 without reranker", ha="right", fontsize=6.5, color=INK2)
    ax.set_xlabel(r"Blend weight $\beta$ on hybrid score")
    ax.set_ylim(0.36, 0.455)
    ax.set_title("(b) Reranker depth and blend", loc="left")
    ax.legend(loc="lower right", ncol=2, columnspacing=0.8)
    # (c) S3 fine-tuning
    ax = axes[2]
    s3 = pd.read_csv(T / "s3_lr_comparison.csv")
    for lr, col, mk in [(2e-5, C_BM25, "s"), (1e-5, C_HYB, "o")]:
        d = s3[np.isclose(s3.lr, lr)]
        ep = [0] + list(d.epoch)
        val = [0.4089] + list(d["dev_ndcg@10"])
        ax.plot(ep, val, color=col, lw=1.6, marker=mk, ms=3.5, label=f"lr {lr:.0e}".replace("e-0", "e-"))
    ax.axhline(0.4089, color=C_DENSE, lw=0.9, ls="--")
    ax.text(1.55, 0.4093, "S2 pretrained", fontsize=6.5, color=INK2)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Fine-tuning epoch")
    ax.set_ylim(0.398, 0.412)
    ax.set_title("(c) S3 fine-tuning on FiQA", loc="left")
    ax.legend(loc="lower left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_dev_tuning.png")


# ---------------------------------------------------------------- Fig: main test results
def fig_test():
    t = pd.read_csv(T / "test_results.csv")
    labels = ["S1\nBM25", "S2\nDense", "S3\nDense-FT", "S4$'$\nHybrid", "S4\nHybrid", "S5\n+Rerank"]
    cols = [C_BM25, C_DENSE, C_DENSE, C_HYB, C_HYB, C_RR]
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    x = np.arange(len(t))
    bar(ax, x, t["ndcg@10"], cols, 0.62)
    err(ax, x, t["ndcg@10"], t["ndcg@10_ci_low"], t["ndcg@10_ci_high"])
    for xi, v, hi in zip(x, t["ndcg@10"], t["ndcg@10_ci_high"]):
        ax.text(xi, hi + 0.008, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Test nDCG@10")
    ax.set_ylim(0, 0.52)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_test_results.png")


# ---------------------------------------------------------------- Fig: RQ2 terciles + gain
def fig_rq2():
    tt = pd.read_csv(T / "test_by_tercile.csv")
    gain = pd.read_csv(T / "hybrid_gain_by_tercile.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    groups = ["low", "medium", "high"]
    systems = [("S1 BM25", "BM25", C_BM25), ("S2 bge-small", "Dense (S2)", C_DENSE),
               ("S4 hybrid (S1+S3)", "Hybrid (S4)", C_HYB)]
    w = 0.26
    for i, (sname, lab, col) in enumerate(systems):
        d = tt[tt.system == sname].set_index("group").loc[groups]
        xs = np.arange(3) + (i - 1) * w
        bar(ax, xs, d["ndcg@10"], col, w, label=lab)
        err(ax, xs, d["ndcg@10"], d.ci_low, d.ci_high)
    ax.set_xticks(range(3), ["Low", "Medium", "High"])
    ax.set_xlabel("Overlap tercile")
    ax.set_ylabel("Test nDCG@10")
    ax.set_title("(a) Effectiveness by overlap", loc="left")
    ax.legend(loc="upper left", fontsize=6.3, handlelength=1.0)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    xs = np.arange(3)
    bar(ax, xs, gain.mean_gain_S4_minus_S2, C_HYB, 0.55)
    err(ax, xs, gain.mean_gain_S4_minus_S2, gain.ci_low, gain.ci_high)
    ax.axhline(0, color=INK, lw=0.8)
    for xi, v, hi in zip(xs, gain.mean_gain_S4_minus_S2, gain.ci_high):
        ax.text(xi, hi + 0.004, f"{v + 1e-6:+.3f}", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(xs, ["Low", "Medium", "High"])
    ax.set_xlabel("Overlap tercile")
    ax.set_ylabel("Gain over S2 (nDCG@10)")
    ax.set_title("(b) Hybrid gain", loc="left")
    ax.set_ylim(-0.045, 0.085)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_rq2_overlap.png")


def fig_identifier():
    t = pd.read_csv(T / "test_by_identifier.csv")
    systems = [("S1 BM25", "BM25", C_BM25), ("S2 bge-small", "Dense (S2)", C_DENSE),
               ("S4 hybrid (S1+S3)", "Hybrid (S4)", C_HYB), ("S5 S4 + reranker", "S5", C_RR)]
    fig, ax = plt.subplots(figsize=(COL_W, 1.6))
    w = 0.2
    for i, (sname, lab, col) in enumerate(systems):
        d = t[t.system == sname].set_index("group").loc[["identifier", "other"]]
        xs = np.arange(2) + (i - 1.5) * w
        bar(ax, xs, d["ndcg@10"], col, w, label=lab)
        err(ax, xs, d["ndcg@10"], d.ci_low, d.ci_high)
    ax.set_xticks([0, 1], ["Query has identifier (n=85)", "No identifier (n=563)"])
    ax.set_ylabel("Test nDCG@10")
    ax.set_ylim(0, 0.74)
    ax.legend(ncol=4, loc="upper right", fontsize=6.5, handlelength=1.0, columnspacing=0.8)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_identifier.png")


# ---------------------------------------------------------------- Fig: quality vs cost
def fig_cost():
    c = pd.read_csv(T / "cost_quality.csv")
    lab = {"S1_bm25": ("S1 BM25", C_BM25), "S2_dense": ("S2 Dense", C_DENSE),
           "S3_finetuned": ("S3 Dense-FT", C_DENSE), "S4p_hybrid_pretrained": ("S4$'$", C_HYB),
           "S4_hybrid": ("S4 Hybrid", C_HYB), "S5_rerank": ("S5 +Rerank", C_RR)}
    off = {"S1_bm25": (7, -3), "S2_dense": (14, -2), "S3_finetuned": (-62, -16),
           "S4p_hybrid_pretrained": (16, 3), "S4_hybrid": (-62, 12), "S5_rerank": (-18, -12)}
    leader = {"S2_dense", "S3_finetuned", "S4p_hybrid_pretrained", "S4_hybrid"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for _, r in c.iterrows():
        name, col = lab.get(r.id, (r.system, INK))
        ax.errorbar(r.latency_ms_median, r["test_ndcg@10"],
                    xerr=[[0], [r.latency_ms_p95 - r.latency_ms_median]],
                    fmt="o", ms=6, color=col, mec="white", mew=1.2, ecolor=col, elinewidth=0.8, capsize=0)
        ax.annotate(name, (r.latency_ms_median, r["test_ndcg@10"]), textcoords="offset points",
                    xytext=off.get(r.id, (5, 3)), fontsize=6.8, color=INK, va="center",
                    arrowprops=(dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=4)
                                if r.id in leader else None))
    ax.set_xscale("log")
    ax.set_xlim(0.4, 300)
    ax.set_ylim(0.22, 0.465)
    ax.set_xlabel("Median latency per query, ms (log scale; whisker to p95)")
    ax.set_ylabel("Test nDCG@10")
    ax.annotate("", xy=(134, 0.433), xytext=(11.5, 0.424),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.7, ls="--"))
    ax.text(16, 0.444, "+0.010 nDCG for 13× latency", fontsize=6.5, color=INK2)
    save(fig, "fig_cost.png")


# ---------------------------------------------------------------- Fig: CSULB
def fig_csulb():
    a = pd.read_csv(T / "csulb_test_results.csv").set_index("system")
    b = pd.read_csv(T / "csulb_blind_test_results.csv").set_index("system")
    sets = [
        ("(a) Set A (61 test questions)", a, [("S2_dense", "hybrid_S1+S2_dense", "S2\npretrained"),
                                              ("S3_finetuned", "hybrid_S1+S3_finetuned", "S3\nFiQA-FT"),
                                              ("S3_csulb_adapted", "hybrid_S1+S3_csulb_adapted", "Adapted\n(all)")]),
        ("(b) Set B (84 test questions)", b, [("S2_dense", "hybrid_S1+S2_dense", "S2\npretrained"),
                                              ("S3_finetuned", "hybrid_S1+S3_finetuned", "S3\nFiQA-FT"),
                                              ("adapted_all_pages", "hybrid_S1+adapted_all_pages", "Adapted\n(all)"),
                                              ("adapted_dev_pages_only", "hybrid_S1+adapted_dev_pages_only", "Adapted\n(dev only)")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.5))
    for ax, (title, df, pairs) in zip(axes, sets):
        w = 0.36
        for i, (dk, hk, lab) in enumerate(pairs):
            for j, (key, col) in enumerate([(dk, C_DENSE), (hk, C_HYB)]):
                xpos = i + (j - 0.5) * w
                r = df.loc[key]
                bar(ax, [xpos], [r["ndcg@10"]], col, w,
                    label=(["Dense alone", "Hybrid (BM25 + dense)"][j] if i == 0 else None))
                err(ax, [xpos], [r["ndcg@10"]], [r["ndcg@10_ci_low"]], [r["ndcg@10_ci_high"]])
            gain = df.loc[hk, "ndcg@10"] - df.loc[dk, "ndcg@10"]
            ax.text(i, 0.985, f"Δ {gain + 1e-6:+.3f}", ha="center", fontsize=6.5, color=INK, fontweight="bold")
        bm = df.loc["S1_bm25", "ndcg@10"]
        ax.axhline(bm, color=C_BM25, lw=1.1, ls="--", label="BM25 alone")
        ax.set_xticks(range(len(pairs)), [p[2] for p in pairs], fontsize=6.8)
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(0.4, 1.05)
        ax.set_ylabel("Test nDCG@10")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), fontsize=6.5,
               handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig_csulb.png")


# ---------------------------------------------------------------- Fig: RAG answers
def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_rag():
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
    conds = [("closed_book", "Closed\nbook", "#9c9c9c"), ("bm25", "BM25", C_BM25),
             ("dense", "Dense", C_DENSE), ("hybrid", "Hybrid", C_HYB), ("oracle", "Oracle", "#383838")]
    for ax, (fname, title) in zip(axes, [("rag_summary_main_test.csv", "(a) Set A (n=61)"),
                                         ("rag_summary_blind_test.csv", "(b) Set B (n=84)")]):
        s = pd.read_csv(R / fname).set_index("condition")
        n = int(s.n.iloc[0])
        for i, (k, lab, col) in enumerate(conds):
            p = s.loc[k, "correct"]
            lo, hi = wilson(p, n)
            bar(ax, [i], [p * 100], col, 0.65)
            err(ax, [i], [p * 100], [lo * 100], [hi * 100])
            ax.text(i, hi * 100 + 2, f"{p*100:.1f}", ha="center", fontsize=5.8, color=INK)
        ax.set_xticks(range(len(conds)), [c[1] for c in conds], fontsize=6.3)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 108)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Correct answers (%)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_rag.png")


if __name__ == "__main__":
    qf, corpus_len = dataset_stats()
    fig_data(qf, corpus_len)
    fig_dev_tuning()
    fig_test()
    fig_rq2()
    fig_identifier()
    fig_cost()
    fig_csulb()
    fig_rag()
