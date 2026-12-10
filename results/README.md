# Results: what each file is and when it was produced

The study used a locked test protocol: every setting was chosen on dev, then `07_test_run.py` evaluated the FiQA test split once, recorded in `TEST_RUN_LOCK.json`. Files are grouped below by stage, so you can tell the original test run apart from analyses added afterwards.

`log_*.txt` files are local run logs and are git-ignored. `runs/` holds the saved ranked lists per split and system (TSV); they are committed so the analyses can be rerun without re-running retrieval.

## 1. Development (dev split only; used to choose every setting)

| File | Contents | Script |
|---|---|---|
| `tables/prep_summary.json`, `download_info.json`, `query_features.csv` | preprocessing counts, MD5 check, per-query features (overlap, identifier, lengths) | 00, 01 |
| `tables/dev_bm25_grid.csv` | BM25 k1 × b × identifier normalization | 02 |
| `tables/dev_dense_length.csv` | dense max length 256 vs 512 | 03 |
| `tables/s3_lr_comparison.csv`, `s3_training_curve_*.csv` | S3 fine-tuning, both learning rates, per epoch | 04 |
| `tables/dev_fusion_s4_grid.csv`, `dev_fusion_s4p_grid.csv` | fusion grids (RRF and convex) | 05 |
| `tables/dev_rerank_grid.csv`, `dev_results.csv` | reranker depth × blend; dev results for all systems | 06 |
| `tables/dev_by_*.csv`, `dev_logit.csv`, `dev_winner_counts.csv`, `figures/dev_*.png` | RQ2 analysis on dev | 08 `--split dev` |
| `tables/csulb_dev_chunk_size.csv` | CSULB chunk size on dev questions | csulb_02 |

## 2. Original locked test run (planned before testing)

| File | Contents | Script |
|---|---|---|
| `TEST_RUN_LOCK.json` | record of the single FiQA test run | 07 |
| `tables/test_results.csv`, `test_results_without_empty_gold.csv` | FiQA test results, 95% bootstrap CIs | 07 |
| `tables/test_significance.csv` | the 4 planned paired tests, Holm-corrected over 4 | 07 |
| `tables/test_by_tercile.csv`, `test_by_identifier.csv`, `test_logit.csv`, `test_winner_counts.csv`, `figures/test_*.png` | RQ2 on test | 08 `--split test` |
| `tables/csulb_test_results.csv`, `csulb_test_hybrid_gain.csv` | CSULB main question set (61 test questions); p-values unadjusted | csulb_04 |
| `tables/fn_audit_sheet.csv`, `fn_audit_result.csv` | FiQA false-negative audit (120 rows, one LLM labeller, system names hidden) | 09 |

## 3. Post hoc analyses (added after the test results were seen)

These are extensions or sensitivity checks. They do not change any file in section 2.

| File | Contents | Script |
|---|---|---|
| `tables/test_significance_with_exploratory.csv` | the 4 planned tests plus exploratory S4 vs S2, Holm over 5 | 10 |
| `tables/csulb_test_heldout_adaptation.csv` | CSULB adaptation trained on dev pages only (sensitivity check) | csulb_05 |
| `tables/csulb_blind_test_results.csv`, `csulb_blind_test_hybrid_gain.csv` | second, blind-written CSULB question set (85 test questions); Holm over 4 | csulb_07 |
| `tables/hybrid_gain_regression.csv`, `hybrid_gain_by_tercile.csv` | per-query hybrid − dense gain vs overlap, identifier and length; effect sizes with CIs | 11 |
| `tables/cost_quality.csv`, `figures/cost_vs_quality.png` | latency, index size, build time and model memory vs test nDCG@10 | 12 |
| `rag/answers_*.jsonl` | generated answers (Qwen2.5-3B-Instruct, greedy, top 5 passages) per condition | csulb_06 `generate` |
| `rag/judge_sheet_*.csv` | correctness and support labels (LLM judge, condition hidden while judging) | csulb_06 `export` |
| `rag/judge_labels_blind_test_blocks.txt` | the blind-set correctness labels as entered, in blocks of 10 rows | (judging record) |
| `rag/rag_summary_*.csv`, `rag_answer_significance.csv` | answer quality per condition; paired tests between retrieval conditions | csulb_06 `score` |
| `rag/human_check_sheet_main_test.csv` | 50 answers prepared for a second, independent judge (agreement / kappa) | csulb_06 |
| `agreement/answers_50_judge2.csv`, `audit_30_judge2.csv`, `judge_agreement.csv` | labels from a second, independent LLM judge (blind to the first judge's labels and to system names), with Cohen's kappa | (separate agent) |

## 4. Author verification (2026-11-23)

`../validation/` holds the authors' row-by-row checks of AI labels: 50 answer judgments, 30 FiQA audit rows and the 85 set-B test questions. The corrections are applied in `tables/fn_audit_sheet.csv` (its `author_verified` column marks the checked rows) and in `csulb/questions_blind.csv` (bq069 removed). Every table derived from them was recomputed: `fn_audit_result.csv`, `csulb_blind_test_*.csv`, `hybrid_gain_regression.csv`, `rag/rag_summary_blind_test.csv` and `rag/rag_answer_significance.csv`.
