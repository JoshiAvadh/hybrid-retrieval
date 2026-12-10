"""Figure: quality vs cost for the six FiQA systems (paper Fig. "cost").

Two aligned panels, one row per system: FiQA test nDCG@10 with its 95% bootstrap CI (left) and median query
latency with the 95th percentile (right, log scale). Reads results/tables/cost_quality.csv (step 12) and
test_results.csv (step 07); writes results/figures/cost_vs_quality.png. Colours match the other figures.
"""
import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hybridrag import config as C  # noqa: E402

COLORS = {C.S1: "#2a78d6", C.S2: "#eb6834", C.S3: "#b5651d", C.S4P: "#7fd1b1", C.S4: "#1baf7a", C.S5: "#6b4fbb"}
LABELS = {C.S1: "S1  BM25", C.S2: "S2  Dense", C.S3: "S3  Dense, fine-tuned", C.S4P: "S4′ Hybrid (S1+S2)",
          C.S4: "S4  Hybrid (S1+S3)", C.S5: "S5  S4 + reranker"}
ORDER = [C.S1, C.S2, C.S3, C.S4P, C.S4, C.S5]

cost = pd.read_csv(C.TABLES / "cost_quality.csv").set_index("id")
qual = pd.read_csv(C.TABLES / "test_results.csv").set_index("id")

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#262624", "font.family": "DejaVu Sans"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.05), dpi=300, sharey=True,
                             gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.12})
y = list(range(len(ORDER)))[::-1]

for yi, s in zip(y, ORDER):
    c = COLORS[s]
    v, lo, hi = qual.loc[s, "ndcg@10"], qual.loc[s, "ndcg@10_ci_low"], qual.loc[s, "ndcg@10_ci_high"]
    a1.plot([lo, hi], [yi, yi], color=c, lw=1.4, alpha=0.45, solid_capstyle="round")
    a1.scatter(v, yi, s=22, color=c, zorder=3, edgecolor="white", linewidth=0.6)
    a1.text(hi + 0.006, yi, f"{v:.3f}", va="center", fontsize=6, color="#262624")

    med, p95 = cost.loc[s, "latency_ms_median"], cost.loc[s, "latency_ms_p95"]
    a2.plot([med, p95], [yi, yi], color=c, lw=1.4, alpha=0.45, solid_capstyle="round")
    a2.scatter(med, yi, s=22, color=c, zorder=3, edgecolor="white", linewidth=0.6)
    a2.text(p95 * 1.25, yi, f"{med:g} ms", va="center", fontsize=6, color="#262624")

a1.set_yticks(y)
a1.set_yticklabels([LABELS[s] for s in ORDER])
a1.set_xlim(0.2, 0.5)
a1.set_xlabel("nDCG@10 (95% CI)")
a2.set_xscale("log")
a2.set_xlim(0.4, 900)
a2.set_xlabel("Latency, ms (median–p95)")
a2.set_xticks([1, 10, 100])
a2.set_xticklabels(["1", "10", "100"])
a2.minorticks_off()
for ax in (a1, a2):
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)
a2.tick_params(axis="y", length=0)
fig.savefig(C.FIGURES / "cost_vs_quality.png", bbox_inches="tight", pad_inches=0.02)
print("->", C.FIGURES / "cost_vs_quality.png")
