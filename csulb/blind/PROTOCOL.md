# CSULB question sets: how they were written

Both question sets use the same 30 crawled pages (`csulb/urls.txt`, snapshot of 2026-11-21) and the same split by page. Questions from the 8 pages p02, p08, p12, p14, p17, p22, p26 and p29 are dev; all other pages are test. No page contributes to both splits.

## Main set: `csulb/questions.csv` (80 questions; 19 dev, 61 test)

- Written by Claude (Anthropic, model `claude-opus-5-5`) in one interactive session on 2026-11-21, after it had read the page texts.
- Rules followed:
  - 2–3 questions per page, in everyday student wording, paraphrasing rather than copying the page.
  - Facts that appear on more than one page are avoided.
  - Each question has an exact answer quote from the page (`answer_span`).
- No separate summaries were written: the questions were written directly after reading each page's text, with no separate prompt or script. The question writer had seen the pages, so this set is **not** blind.

## Blind set: `csulb/questions_blind.csv` (117 questions; 32 dev, 85 test)

Written after the main study, following the two-person protocol from Phase 2. Each role was played by a separate Claude agent with its own context.

1. **Summary author (agent A).**
   - Read all 30 page texts.
   - Wrote 8–10 facts per page in its own words, 299 facts in total. Numbers, dates, form names, policy numbers and course codes were kept exact.
   - Output: `summaries.json`.
2. **Question writer (agent B).**
   - Was given only `summaries.json`. It was never told where the pages were, and was instructed not to open any other file or use the web.
   - Wrote 4 student-style questions per page, 120 in total. Each question targets one fact, is paraphrased, and does not contain its answer.
   - 18 questions use an identifier a student would naturally type (for example PS 17-17, CHEM 223A, SAP, CR/NC).
   - Output: `questions_raw.json`.
3. **Labeller (agent A again, who saw the pages).**
   - For each question, copied the shortest verbatim passage that answers it as written, or marked it unanswerable with a reason.
   - Output: `questions_labelled.json`, which includes the labeller's notes.
4. **Filtering (main session).**
   - Dropped 3 questions:
     - 1 is unanswerable from its page (raw index 43).
     - 2 are, by the labeller's own note, not actually answered by the page as written (raw indices 69 and 79).
   - The other 117 keep their quotes.
   - Every quote was checked to occur within a single chunk at chunk sizes 200, 300 and 400.

The prompts given to agents A and B are reproduced in `PROMPTS.md`.

**Limitation:** all three roles are LLM agents, not people. Agent B never saw the page text, but its wording comes from agent A's paraphrases. The set is therefore blind to the page wording, but it is still not a set of natural student questions.

## Author review (2026-11-23)

The authors reviewed all 85 set-B test questions against the pages (`validation/3_questions_setB_verify.csv`). They removed bq069 ("can I cancel my add request after the professor already said yes"), because the quote only covers cancelling before approval. Set B now has 116 questions: 32 dev and 84 test.
