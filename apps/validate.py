"""Blind validation of the bill issue labels.

Run from the project folder:
    .venv/bin/streamlit run apps/validate.py

Shows the bills of reference/validation/sample.csv one at a time, with the title only (never the
labels in reference/bill_issues.csv), and saves your answers to
reference/validation/user_labels.csv. You can stop and resume at any time.
Compare the two with `python -m parliament.analysis.validate_issues`.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "reference" / "validation" / "sample.csv"
ANSWERS = ROOT / "reference" / "validation" / "user_labels.csv"
ISSUES = ROOT / "reference" / "issues.csv"
COLUMNS = ["house", "bill_id", "issue", "direction", "other_issues", "comment"]

st.set_page_config(page_title="Label validation", layout="centered")
sample = pd.read_csv(SAMPLE, dtype=str)
issues = pd.read_csv(ISSUES, dtype=str, keep_default_na=False).sort_values(["area", "name"])
answers = pd.read_csv(ANSWERS, dtype=str, keep_default_na=False) if ANSWERS.exists() else pd.DataFrame(columns=COLUMNS)
done = set(answers["house"] + "/" + answers["bill_id"])
todo = sample[~(sample["house"] + "/" + sample["bill_id"]).isin(done)]

st.title("Which issue is this bill about?")
st.progress(len(done) / len(sample), text=f"{len(done)} of {len(sample)} done")
if todo.empty:
    st.success("All done, thank you. Run `python -m parliament.analysis.validate_issues` to see the results.")
    st.stop()

bill = todo.iloc[0]
house = {"chamber": "Chamber", "senate": "Senate"}[bill["house"]]
st.caption(f"{house}, {bill['leg']}th legislature · {bill['bill_id']}")
st.markdown(f"### {bill['text']}")
st.divider()

label = {r.issue_id: f"{r.name} ({r.area.replace('_', ' ')})" for r in issues.itertuples()}
with st.form("answer", clear_on_submit=True):
    issue = st.selectbox("Main issue", list(label), format_func=label.get, index=None,
                         placeholder="Choose the issue that best describes the bill")
    if issue:
        st.caption(issues.set_index("issue_id").at[issue, "definition"])
    other = st.multiselect("Other issues it clearly covers (optional, at most 2)", list(label),
                           format_func=label.get, max_selections=2)
    st.markdown("**Direction on the main issue** (compared with the law before it)")
    st.caption("Only for issues with an axis, see the table below. Otherwise choose 'none'.")
    direction = st.radio("Direction", ["pro", "contra", "none", "unclear"], horizontal=True, index=2,
                         label_visibility="collapsed")
    comment = st.text_input("Comment (optional)")
    submitted = st.form_submit_button("Save and next", type="primary")

if submitted:
    if not issue:
        st.error("Choose a main issue first.")
    else:
        row = pd.DataFrame([[bill["house"], bill["bill_id"], issue, direction, ";".join(other), comment]],
                           columns=COLUMNS)
        pd.concat([answers, row], ignore_index=True).to_csv(ANSWERS, index=False)
        st.rerun()

with st.expander("What pro and contra mean for each issue"):
    axis = issues[issues["pro"] != ""][["name", "pro", "contra"]]
    st.dataframe(axis, hide_index=True)
