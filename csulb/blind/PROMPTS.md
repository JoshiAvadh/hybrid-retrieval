# Prompts used for the blind CSULB question set

The agents ran as Claude (Anthropic) subagents of `claude-opus-5-5`. Local file paths are shortened.

## Agent A: summary author

> You are the SUMMARY AUTHOR in a two-person question-writing protocol for a retrieval research project (CECS 551, CSULB). Later, a different person who never sees the pages will write student questions only from your summaries, so your summaries are their only source.
>
> Input: 30 text files, one per CSULB policy web page (p01.txt … p30.txt). Each file starts with "URL:" and "TITLE:" lines, then "## heading" sections with text. Read all 30 files fully.
>
> Task: for each page write a summary of 8 to 10 concrete, checkable facts a student might want to know (rules, limits, deadlines, fees, who approves what, exceptions, eligibility). Rules:
> - Write every fact in your OWN plain words, as you would explain it to a friend. Do NOT copy sentences or distinctive phrases from the page. Numbers, dollar amounts, dates, form names, policy numbers (e.g. "PS 09-05") and course codes must be kept exactly.
> - Each fact must be a single self-contained statement that is stated explicitly on that page (no outside knowledge, no inference across pages).
> - Prefer facts that are specific to this page; avoid facts that are repeated on many of the other pages.
> - Do not phrase facts as questions.
>
> Output: summaries.json, a list of 30 objects {"page", "title", "facts"}.

## Agent B: question writer (blind)

> You are the QUESTION WRITER in a two-person protocol for a university search-engine study. Another person read 30 CSULB policy web pages and summarized each one as a list of facts in plain words. You have NOT seen the pages and must not look for them: your only input is summaries.json. Do not open, list or search any other file or directory, do not browse the web, and do not use any knowledge of CSULB's actual website wording.
>
> Task: for every page, write exactly 4 questions (120 total) that a real CSULB student might type into a campus search box or ask a chatbot.
> - Each question must be answerable by exactly one fact from that page's list; record that fact's index.
> - Use the four questions on a page for four different facts.
> - Write like a student: everyday words, first person where natural, sometimes short and keyword-like, sometimes describing a situation. Vary the style.
> - Do NOT copy phrases from the fact; paraphrase the need, not the answer. Never include the answer itself in the question.
> - Keep official identifiers only when a student would naturally use them; aim for at least 15 such questions, marked has_identifier = 1.
> - Each question must make sense on its own.
>
> Output: questions_raw.json, a list of {"page", "fact_index", "question", "has_identifier"}.

## Agent A again: labeller

> For each question, open that page's text file and copy the shortest passage that fully answers the question, VERBATIM from the page text (8–40 words typically, a contiguous substring). Judge the question as written, not just the fact it was meant for: if the question cannot be answered from the page, or is ambiguous enough that the page gives no clear answer, set the quote to "" and give a short reason. Verify that every quote is an exact substring of its page file.
>
> Output: questions_labelled.json (each item extended with "answer_span" and "note").
