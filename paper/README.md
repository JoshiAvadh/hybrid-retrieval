# Paper

Final deliverables (Phase 4):

| File | What it is |
|---|---|
| `final_paper.tex` | final IEEE conference paper (IEEEtran); compiles with pdfLaTeX (Overleaf) or tectonic |
| `final_paper.pdf` | compiled final paper |
| `make_figures.py` | regenerates the data figures in `figures/` from `results/tables/` |
| `figures/` | every figure used by `final_paper.tex` (the two `fig_demo_*` images are demo screenshots) |

To rebuild: `python paper/make_figures.py`, then compile `final_paper.tex`.
Page count differs by one between engines (12 pages on Overleaf pdfLaTeX, 13 with tectonic); content is identical.

`archive/` holds earlier drafts (`main*.tex`, `main.pdf`, `AI_Project (5).pdf`) and figures no longer used by the
final paper. They are kept for history only and are not part of the submission.
