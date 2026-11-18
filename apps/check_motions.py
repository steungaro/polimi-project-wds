"""Check the motion labels against the motion texts.

Run from the project folder:
    .venv/bin/streamlit run apps/check_motions.py

Not blind: for each document of reference/validation/motion_sample.csv it shows the labels
(summary, issues, directions) next to the text of the motion (Chamber) or the roll-call title
(Senate), and asks whether they are right. Answers go to reference/validation/motion_checks.csv.

The sample (40 documents) has three strata: Chamber motions with a direction on a flagship issue
(2 per issue, about half with commitments longer than the 1,800 characters the labellers read),
other Chamber motions, and Senate documents labelled from the title.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "reference" / "validation" / "motion_sample.csv"
ANSWERS = ROOT / "reference" / "validation" / "motion_checks.csv"
ISSUES = ROOT / "reference" / "issues.csv"
MOTIONS = ROOT / "data" / "clean" / "motions.parquet"
COLUMNS = ["house", "motion_id", "summary_ok", "issues_ok", "direction_ok", "comment"]
SUMMARY = {"right": "Right", "partly": "Partly (misses or distorts something important)", "wrong": "Wrong"}
ISSUES_OK = {"right": "Right", "missing": "Right, but an important issue is missing",
             "main_wrong": "The main issue is wrong", "wrong": "Wrong"}
DIRECTION = {"right": "Right", "opposite": "Wrong: it goes the other way", "none": "Wrong: it takes no clear side",
             "cannot_tell": "Can't tell, even from the text"}

st.set_page_config(page_title="Motion check", layout="centered")
sample = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
issues = pd.read_csv(ISSUES, dtype=str, keep_default_na=False).set_index("issue_id")
texts = pd.read_parquet(MOTIONS, columns=["motion_id", "signer", "premise", "commitments"]).set_index("motion_id")
answers = pd.read_csv(ANSWERS, dtype=str, keep_default_na=False) if ANSWERS.exists() else pd.DataFrame(columns=COLUMNS)
done = set(answers["motion_id"])
todo = sample[~sample["motion_id"].isin(done)]

st.title("Are the motion labels right?")
st.progress(len(done) / len(sample), text=f"{len(done)} of {len(sample)} done")
if todo.empty:
    st.success("All done, thank you.")
    st.stop()

doc = todo.iloc[0]
house = {"chamber": "Chamber", "senate": "Senate"}[doc["house"]]
st.caption(f"{house}, {doc['leg']}th legislature · {doc['date']} · {doc['motion_id']}")

# --- the document
if doc["house"] == "chamber":
    t = texts.loc[doc["motion_id"]]
    st.markdown(f"First signer: **{t['signer']}** · [Open the official text (PDF)]({doc['link']})")
    st.markdown("**What it asks** (operative part):")
    with st.container(height=320):
        st.write(t["commitments"] or t["premise"][-3000:])
    with st.expander("Premise"):
        st.write(t["premise"])
else:
    st.markdown(f"### {doc['title']}")
    st.caption("The Senate texts cannot be downloaded: this label rests on the roll-call title only.")
st.divider()

# --- the labels
st.markdown(f"**Summary given:** {doc['summary']}")
lines = []
for i, d in zip(doc["issues"].split(";"), doc["directions"].split(";")):
    row = issues.loc[i]
    side = {"pro": f" → **pro**: {row['pro']}", "contra": f" → **contra**: {row['contra']}"}.get(d, f" ({d})")
    lines.append(f"- {row['name']}{side}")
st.markdown("**Issues** (main first):\n" + "\n".join(lines))
has_direction = any(d in ("pro", "contra") for d in doc["directions"].split(";"))
if has_direction:
    st.caption("Direction = which way the document pushes compared with the government policy at the time.")

with st.form("answer", clear_on_submit=True):
    summary_ok = st.radio("Is the summary right?", list(SUMMARY), format_func=SUMMARY.get, index=None)
    issues_ok = st.radio("Are the issues right?", list(ISSUES_OK), format_func=ISSUES_OK.get, index=None)
    direction_ok = (st.radio("Is the direction right? (the pro/contra issues above)", list(DIRECTION),
                             format_func=DIRECTION.get, index=None) if has_direction else "")
    comment = st.text_input("Comment (optional)")
    submitted = st.form_submit_button("Save and next", type="primary")

if submitted:
    if not summary_ok or not issues_ok or (has_direction and not direction_ok):
        st.error("Answer every question first.")
    else:
        row = pd.DataFrame([[doc["house"], doc["motion_id"], summary_ok, issues_ok, direction_ok or "", comment]],
                           columns=COLUMNS)
        pd.concat([answers, row], ignore_index=True).to_csv(ANSWERS, index=False)
        st.rerun()
