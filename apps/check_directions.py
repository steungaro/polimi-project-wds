"""Check the direction labels of the flagship issues against the official bill pages.

Run from the project folder:
    .venv/bin/streamlit run apps/check_directions.py

Unlike apps/validate.py this is not blind: for each bill of reference/validation/direction_sample.csv
it shows the label, the labeller's reason and the link to the official page of the bill, and asks
whether the direction is right. Answers go to reference/validation/direction_checks.csv.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "reference" / "validation" / "direction_sample.csv"
ANSWERS = ROOT / "reference" / "validation" / "direction_checks.csv"
ISSUES = ROOT / "reference" / "issues.csv"
COLUMNS = ["house", "bill_id", "issue", "verdict", "comment"]
VERDICTS = {"right": "Right", "wrong": "Wrong: it goes the other way", "not_this_issue": "Wrong: not about this issue",
            "cannot_tell": "Can't tell, even from the official page"}

st.set_page_config(page_title="Direction check", layout="centered")
sample = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
issues = pd.read_csv(ISSUES, dtype=str, keep_default_na=False).set_index("issue_id")
answers = pd.read_csv(ANSWERS, dtype=str, keep_default_na=False) if ANSWERS.exists() else pd.DataFrame(columns=COLUMNS)
done = set(answers["house"] + "/" + answers["bill_id"] + "/" + answers["issue"])
todo = sample[~(sample["house"] + "/" + sample["bill_id"] + "/" + sample["issue"]).isin(done)]

st.title("Is the direction right?")
st.progress(len(done) / len(sample), text=f"{len(done)} of {len(sample)} done")
if todo.empty:
    st.success("All done, thank you.")
    st.stop()

bill = todo.iloc[0]
issue = issues.loc[bill["issue"]]
house = {"chamber": "Chamber", "senate": "Senate"}[bill["house"]]
st.caption(f"{house}, {bill['leg']}th legislature · {bill['bill_id']}")
st.markdown(f"### {bill['title']}")
st.markdown(f"[Open the official page of the bill]({bill['link']}) (summary under *Dati generali* or *Testi*)")
st.divider()

side = issue["pro"] if bill["direction"] == "pro" else issue["contra"]
st.markdown(f"**Issue:** {issue['name']}  \n"
            f"**Label:** the bill moves towards **{side}** (compared with the law before it)")
st.caption(f"Axis of this issue: pro = {issue['pro']} · contra = {issue['contra']}")
st.markdown(f"**Reason given:** {bill['note']}")
if bill["basis"] == "knowledge":
    st.info("This label relies on the labeller's knowledge of the law, not on the title alone.")

with st.form("answer", clear_on_submit=True):
    verdict = st.radio("Your verdict", list(VERDICTS), format_func=VERDICTS.get, index=None)
    comment = st.text_input("Comment (optional)")
    submitted = st.form_submit_button("Save and next", type="primary")

if submitted:
    if not verdict:
        st.error("Choose a verdict first.")
    else:
        row = pd.DataFrame([[bill["house"], bill["bill_id"], bill["issue"], verdict, comment]], columns=COLUMNS)
        pd.concat([answers, row], ignore_index=True).to_csv(ANSWERS, index=False)
        st.rerun()
