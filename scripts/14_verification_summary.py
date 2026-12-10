"""Summarize the authors' verification of AI-produced labels and questions (validation/*.csv).

Reports, per sheet, how many AI labels the authors confirmed and corrected, and the corrected label
distribution. Because the reviewers saw the AI labels, this is verification, not independent annotation;
no inter-annotator kappa is computed. Writes validation/verification_summary.csv.

Applying the corrections to the results (relabelling answers, dropping set-B questions marked keep = no and
re-running csulb_07 / csulb_06 score) is a separate, deliberate step done after reviewing this summary.
"""
from pathlib import Path

import pandas as pd

V = Path(__file__).resolve().parents[1] / "validation"


def done(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[df[col].astype(str).str.strip().str.lower().isin(["agree", "disagree", "yes", "no"])]


rows = []
a = pd.read_csv(V / "1_answers_verify.csv")
a = done(a, "verdict")
if len(a):
    rows.append({"sheet": "answer judgments (correct/supported)", "checked": len(a),
                 "confirmed": int((a.verdict.str.lower() == "agree").sum()),
                 "corrected": int((a.verdict.str.lower() == "disagree").sum())})
f = pd.read_csv(V / "2_audit_verify.csv")
f = done(f, "verdict")
if len(f):
    rows.append({"sheet": "FiQA audit relevance", "checked": len(f),
                 "confirmed": int((f.verdict.str.lower() == "agree").sum()),
                 "corrected": int((f.verdict.str.lower() == "disagree").sum())})
q = pd.read_csv(V / "3_questions_setB_verify.csv")
q = done(q, "keep")
if len(q):
    rows.append({"sheet": "set B test questions", "checked": len(q),
                 "confirmed": int((q.keep.str.lower() == "yes").sum()),
                 "corrected": int((q.keep.str.lower() == "no").sum()),
                 "answerable_yes": int((q.answerable_from_quote.astype(str).str.lower() == "yes").sum()),
                 "natural_yes": int((q.natural_student_wording.astype(str).str.lower() == "yes").sum())})
out = pd.DataFrame(rows)
if out.empty:
    print("No verification filled in yet.")
else:
    out["confirmed_pct"] = (100 * out.confirmed / out.checked).round(1)
    out.to_csv(V / "verification_summary.csv", index=False)
    print(out.to_string(index=False))
