# Author verification of AI-produced labels and questions

Some labels and questions in this project were produced by an LLM (Claude). Here the authors check them. The paper will report the result as **"verified by the authors"**: how many items you confirmed and how many you corrected.

Rules for honest verification:
- Check every row yourself. Don't skim or accept rows in bulk.
- You can see the AI's label. When you disagree, say so: corrections are the whole point.
- Each reviewer writes their initials in the `note` column of at least the first row, so we know who checked which sheet.
- Open the files in Excel or Google Sheets, fill in the empty columns, and save as CSV with the same file name.

Time: about 2 hours for one person, or split the sheets between you.

---

## Sheet 1: `1_answers_verify.csv` (50 rows, about 50 min)

Each row is an answer that a small AI model wrote to a CSULB student question. `reference_quote` is the official sentence from the CSULB page that answers it. `ai_correct` and `ai_supported` are the AI judge's labels.

**Correct = 1** when the answer states the fact in `reference_quote` (the key number, date, rule or yes/no conclusion) and does not contradict it.
- An answer that gives the main fact counts as correct, even if it is incomplete.
- A wrong number, a wrong date or the opposite conclusion is 0.
- Any abstention ("I don't know", "I cannot find this…") is 0, even if it adds a guess.

**Supported = 1** when every factual claim in the answer appears in `cited_passages`. It is blank when the answer abstained or cites nothing.

Fill in:
- `verdict`: `agree` or `disagree`.
- `corrected_correct` and `corrected_supported`: only if you disagree, give the right value (0 or 1).
- `note`: optional; say why when you disagree.

Examples:

| Answer | Reference | Correct |
|---|---|---|
| "Out-of-state students pay an extra $471.00 per unit." | "...you must add $471.00 for each unit..." | 1 |
| "The SOAR fee is $150." | "SOAR Fee ... $95" | 0: wrong fee |
| "I don't know. It is probably 4 units." | "the maximum unit load is 4 units" | 0: abstention |

## Sheet 2: `2_audit_verify.csv` (30 rows, about 25 min)

Each row is a question from a personal-finance forum, and a passage a search system returned that the benchmark did **not** mark as an answer. `ai_relevant` is the AI judge's label.

**Relevant = 1** when the passage actually answers or substantially addresses the question: it would be useful to show the person who asked. It is 0 when the passage is off-topic, only shares some words, or answers a different question.

Fill in `verdict` (`agree` or `disagree`), `corrected_relevant` (only if you disagree) and `note`.

## Sheet 3: `3_questions_setB_verify.csv` (85 rows, about 45 min)

These are the AI-generated CSULB test questions (set B). Open `gold_url` in a browser when you need to.

For each row fill in:
- `answerable_from_quote`: `yes` if `answer_span` really answers the question as written, else `no`.
- `natural_student_wording`: `yes` if a real CSULB student could plausibly ask it this way, else `no`.
- `keep`: `yes`, or `no` if the question is wrong, ambiguous or unanswerable.
- `note`: optional.

This sheet makes set B **author-reviewed**. It does **not** make the questions human-written, and the paper will keep calling them AI-generated.

---

When you're done, tell Claude. It will run `python scripts/14_verification_summary.py` and update the paper with:
- the share of AI labels confirmed and corrected;
- any label corrections applied to the results;
- set B results recomputed without the questions you marked `keep = no`.
