# When Does Hybrid Search Help?

**A query-level analysis of keyword, meaning-based and hybrid retrieval for RAG**
CECS 551, Team Meta: Eva Mewada, Varun Trivedi, Avadh Joshi

We compare six retrieval systems on FiQA (finance Q&A) and test whether the findings carry over to CSULB policy pages:

| ID | System | What it is |
|---|---|---|
| S1 | BM25 | `bm25s`, stemming + stop words, k1/b and identifier normalization tuned on dev |
| S2 | Dense | `BAAI/bge-small-en-v1.5`, pretrained |
| S3 | Fine-tuned dense | S2 fine-tuned on FiQA train (MNRL + 1 BM25 hard negative) |
| S4′ | Hybrid, pretrained | S1 + S2, fusion tuned on dev |
| S4 | Hybrid, main system | S1 + S3, fusion tuned on dev |
| S5 | Full pipeline | S4 + cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`): reranks the top 20, final score = 0.7·fusion + 0.3·CE, both min-max normalized (depth chosen on dev from 10/20/50/100, weight from 0-0.9; plain reranking with weight 0 scored below S4) |

Research questions: **RQ1**: does hybrid retrieval beat BM25 and dense alone, and does reranking add to it? **RQ2**: which queries benefit (lexical overlap, identifiers)? **RQ3**: does adapting the dense model to the domain remove the benefit of BM25?

## Repository layout

```
src/hybridrag/        library code
  config.py           paths, model names, seed, system ids
  data.py             FiQA download (MD5 check) and loading
  preprocess.py       P1-P5, P8 cleaning steps
  bm25.py dense.py    S1 and S2/S3 retrievers
  fusion.py rerank.py S4/S4' fusion, S5 reranker
  finetune.py         S3 training (also used for the CSULB adaptation)
  metrics.py          nDCG/MRR/Recall, bootstrap CIs, randomization tests, Holm
  analysis.py         RQ2 query features (overlap, identifiers)
  csulb.py            crawler (robots.txt, manifest), chunking, answer-span labels
  systems.py          builds every system from its frozen setting
scripts/              numbered pipeline steps (run in order)
configs/frozen/       settings chosen on dev; the test script reads only these
csulb/                URL list, question sets A and B, crawl manifest, chunks
  blind/              how question set B was written (PROTOCOL.md, PROMPTS.md, raw files)
demo/app.py           side-by-side search demo (Gradio)
notebooks/            Phase 3 EDA notebook
results/tables, results/figures   outputs used in the paper
results/rag/          RAG answers, judge sheets and summaries (csulb_06)
results/agreement/    second-judge labels and agreement (kappa)
validation/           author verification sheets for AI-produced labels
paper/                final paper (see paper/README.md)
```

`data/`, `cache/` and `models/` are created by the scripts and are not committed (see `.gitignore`).
The saved rankings in `results/runs/` (every system, dev and test, FiQA and CSULB) **are** committed, so steps 08-14
can be rerun without a GPU or a new test run.

## Setup

Python 3.10+ (tested on 3.11). A GPU (CUDA or Apple MPS) is strongly recommended for steps 03, 04, 06, 07 and csulb_03/05/06.

```bash
git clone https://github.com/JoshiAvadh/hybrid-retrieval.git && cd hybrid-retrieval
pip install -r requirements.txt
```

## Data

* **FiQA (BEIR version)**: `scripts/00_download_data.py` downloads `fiqa.zip` from the BEIR mirror
  (`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip`) and checks its MD5
  (`17918ed23cd04fb15047f73e6c3bd9d9`). With a local copy: `--zip path/to/fiqa.zip`.
  57,638 passages; 5,500 train / 500 dev / 648 test queries.
* **CSULB pages**: `scripts/csulb_01_crawl.py` fetches the pages in `csulb/urls.txt` (robots.txt checked, 2 s delay),
  saves a dated HTML snapshot under `data/csulb/` and writes `csulb/manifest.csv` (URL, fetch time, file, SHA-256).
  Two question sets share the 30 pages and the same page-level dev/test split (details in `csulb/blind/PROTOCOL.md`):
  * **Set A**, `csulb/questions.csv` (80 questions; 19 dev, 61 test): written by an LLM (Claude) after reading the
    pages, so **not blind**. This is the set used in the main CSULB results (`csulb_04`).
  * **Set B**, `csulb/questions_blind.csv`: written after the main study with the two-person protocol, each role
    played by a separate LLM agent (summary author → question writer who saw only the summaries → labeller).
    Prompts are in `csulb/blind/PROMPTS.md`. Used by `csulb_07` and `csulb_06 --questions csulb/questions_blind.csv`.

  Columns of both files:

  | column | meaning |
  |---|---|
  | `qid` | unique id, e.g. `cq001` |
  | `question` | the question (set B: written from a page summary, without seeing the page) |
  | `gold_url` | page that answers it |
  | `answer_span` | a short exact quote from that page that answers it (used to find the relevant chunk at any chunk size) |
  | `split` | `dev` or `test`; all questions from one page go to the same split |
  | `has_identifier` | 1 if the question names a policy number, form or course code |

## Running the pipeline

Each step writes its outputs to `results/` and, for dev-tuned settings, to `configs/frozen/`.

Time is approximate on one GPU.

**Main study (planned steps).**

| Step | Command | Output | Time | Uses test? |
|---|---|---|---|---|
| Download | `python scripts/00_download_data.py` | `data/fiqa/` | 1 min | no |
| Preprocess | `python scripts/01_prepare_data.py` | `data/processed/`, `query_features.csv`, `terciles.json` | 1 min | no |
| S1 BM25 (dev) | `python scripts/02_bm25_dev.py` | `bm25.json`, `dev_bm25_grid.csv` | 2 min | no |
| S2 dense (dev) | `python scripts/03_dense_dev.py` | `dense_s2.json`, `dev_dense_length.csv` | ~10 min | no |
| S3 fine-tune | `python scripts/04_finetune_s3.py` | `models/s3/final`, `dense_s3.json`, `s3_training_curve.csv` | ~30-45 min | no |
| S4/S4′ fusion (dev) | `python scripts/05_fusion_dev.py` | `fusion_s4.json`, `fusion_s4p.json`, grids | 1 min | no |
| S5 rerank (dev) | `python scripts/06_rerank_dev.py` | `rerank.json`, `dev_results.csv` | ~5 min | no |
| **Final test (FiQA)** | `python scripts/07_test_run.py` | `test_results.csv`, `test_significance.csv`, saved runs | ~15 min | **yes, locked** |
| RQ2 analysis | `python scripts/08_analysis.py` | per-tercile / identifier tables, logistic model, figures | 1 min | reads saved runs |
| FN audit (R6) | `python scripts/09_false_negative_audit.py export`, label, then `... score` | `fn_audit_*.csv` | manual | reads saved runs |
| CSULB crawl | `python scripts/csulb_01_crawl.py` | snapshot, manifest, `csulb/chunks_*.jsonl` | 2 min | no |
| CSULB chunk size | `python scripts/csulb_02_select_chunk_size.py` | `csulb_chunk.json` | 2 min | dev only |
| CSULB adaptation | `python scripts/csulb_03_adapt.py` | synthetic questions, `models/csulb_adapted/` | ~15 min | no |
| CSULB test (RQ3, set A) | `python scripts/csulb_04_eval.py` | `csulb_test_results.csv`, `csulb_test_hybrid_gain.csv` | 2 min | **yes** |

**Post hoc steps** (added after the test run; reported as exploratory in the paper; none changes an existing frozen setting).

| Step | Command | Output | Uses test? |
|---|---|---|---|
| Exploratory tests | `python scripts/10_exploratory_tests.py` | extra paired tests (e.g. S4 vs S2) | reads saved runs |
| Hybrid-gain analysis | `python scripts/11_hybrid_gain_analysis.py` | `hybrid_gain_regression.csv`, `hybrid_gain_by_tercile.csv` | reads saved runs |
| Cost vs quality | `python scripts/12_cost_quality.py` then `13_plot_cost_quality.py` | `cost_quality.csv`, figure | times queries on 200 dev queries; quality read from the locked test results |
| Verification summary | `python scripts/14_verification_summary.py` | `validation/verification_summary.csv` | no (reads `validation/`) |
| CSULB held-out adaptation | `python scripts/csulb_05_heldout_adaptation.py` | `models/csulb_adapted_devpages/`, `dense_csulb_devpages.json`, `csulb_test_heldout_adaptation.csv` | **yes** (adapts on dev pages only, then one test evaluation) |
| RAG answers, set A | `python scripts/csulb_06_rag_answers.py generate` → `export` → `score` (default `--split test --k 5`) | `results/rag/answers_main_test.jsonl`, `judge_sheet_main_test.csv`, `rag_summary_main_test.csv` | **yes** |
| RAG answers, set B | same three commands with `--questions csulb/questions_blind.csv` | `results/rag/*_blind_test.*` | **yes** |
| CSULB blind retrieval (set B) | `python scripts/csulb_07_blind_eval.py --split test` | `csulb_blind_test_results.csv`, `csulb_blind_test_hybrid_gain.csv` | **yes** |
| Judge agreement | manual: a second judge relabelled 50 answers and 30 audit rows | `results/agreement/` (kappa in `judge_agreement.csv`) | labels only |

`csulb_06` and `csulb_07` also accept `--split dev`; run that first when trying changes.

**Test-set rule.**
* FiQA test questions are scored by `07_test_run.py` exactly once. It refuses to start until every dev setting is
  frozen in `configs/frozen/`, and records the run in `results/TEST_RUN_LOCK.json`; a second run needs `--rerun` and
  must be reported. Steps 08-12 only read the saved test runs or re-time the frozen systems; they never tune anything.
* CSULB test questions are scored by `csulb_04` (set A, planned), and post hoc by `csulb_05`, `csulb_06` and `csulb_07`.
  All of them read settings frozen on FiQA dev / CSULB dev; none feeds a test result back into a setting.
  The post hoc results are labelled as such in the paper.

**Smoke test on a laptop.** Steps 02-06 accept `--subset N` (keeps dev/test gold passages plus N random passages),
e.g. `python scripts/03_dense_dev.py --subset 1500 --lengths 128`. Subset numbers are not comparable to real runs;
use a separate copy of the repo (`HR_ROOT=/tmp/copy`) so they do not overwrite real results.

## Demo

```bash
python demo/app.py            # after steps 00-06; add --share for a public link
```

Type a question (or pick a FiQA dev question) and see the top 5 passages from S1, S2, S3, S4 and S5 side by side;
labelled answers are marked ✓.

## Evaluation

* Metrics: nDCG@10 (primary), MRR@10, Recall@10, Recall@100, computed per query (`metrics.py`). Our nDCG@10 matches
  the sentence-transformers `InformationRetrievalEvaluator` on the same run.
* 95% bootstrap CIs (1,000 resamples of queries) for every headline number.
* Paired randomization tests (10,000 sign flips) for S4 vs S1, S3 vs S2, S4 vs S4′, S5 vs S4, Holm-corrected.
* Robustness: results without queries whose labelled answer is an empty passage.

## Reproducibility notes

* Seed 42 everywhere (`config.SEED`); package versions in `requirements.txt`.
* Preprocessing merges 10 exact-duplicate passages (after HTML decoding and URL normalization) and moves their labels
  to the kept copy; no label is lost.
* Corpus embeddings are cached in `cache/` (float16), so each model encodes the corpus once.
