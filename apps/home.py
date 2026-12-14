"""The project's pages in one place, with a menu.

Run from the project folder:
    .venv/bin/streamlit run apps/home.py

The first page says what the project is and what each page shows; the menu at the top opens the
four studies of the report (static exploration, majority cohesion, question answering, Digital
Parliament) and the checks of the issue labels. Each page can still be run alone.

Every page works on the data already computed: without a Gemini key, question answering shows
the 100 evaluation answers and the saved ones, and the Digital Parliament the predictions
of the 765 motions it is evaluated on. The key is needed only for new questions and new predictions.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apps.checks import has_key  # noqa: E402

STUDIES = [
    ("Static exploration", "The roll calls, members, groups and bills; how often party families vote "
     "together, and their positions on each issue."),
    ("Majority cohesion", "Monthly signals that a governing majority is dividing, the thermometer of "
     "each government and the members who left the majority."),
    ("Question answering", "Questions in plain language answered from the speeches, the motions and the "
     "votes, with the source of every claim. The 100 evaluation questions with their answers and grades: "
     "99 correct, 1 partial."),
    ("Digital Parliament", "How each party family, and each member, would vote on a motion, from what was "
     "known before the vote. On 765 motions with their votes hidden: 84.5% of the families' votes right "
     "knowing the sponsor, 86.4% knowing also the government's opinion."),
]


def home() -> None:
    st.title("The Italian Parliament: votes, speeches and predictions")
    st.write("The roll-call votes of the Chamber of Deputies (from 2013) and the Senate (from 1996), the "
             "motions and the reports of the sittings, from the official open data. Four studies:")
    for (name, text), page in zip(STUDIES, [EXPLORER, COHESION, ASK, TWIN]):
        with st.container(border=True):
            st.page_link(page, label=f"**{name}**", icon=":material/arrow_forward:")
            st.write(text)
    st.caption("The checks by hand of the issue labels are under *Issue labels* in the menu.")
    if has_key():
        st.success("Gemini key found: new questions and new predictions can be computed.")
    else:
        st.info("No Gemini key: every page shows the results already computed (the 100 evaluation answers, "
                "the saved answers, the predictions of the 765 evaluated motions). New questions and predictions "
                "need `GEMINI_API_KEY=...` in the `.env` file.")
    st.caption("Method and results: the report, and `docs/` in the repository.")


HOME = st.Page(home, title="Home", icon=":material/home:", default=True)
EXPLORER = st.Page("explorer.py", title="Static exploration", icon=":material/table_view:")
COHESION = st.Page("cohesion.py", title="Majority cohesion", icon=":material/groups:")
ASK = st.Page("ask.py", title="Question answering", icon=":material/question_answer:")
TWIN = st.Page("twin.py", title="Digital Parliament", icon=":material/how_to_vote:")
LABELS = [st.Page("validate.py", title="Bill issues (blind check)", icon=":material/fact_check:"),
          st.Page("check_directions.py", title="Directions", icon=":material/fact_check:"),
          st.Page("check_motions.py", title="Motion labels", icon=":material/fact_check:")]

st.navigation({"": [HOME, EXPLORER, COHESION, ASK, TWIN], "Issue labels": LABELS}, position="top").run()
