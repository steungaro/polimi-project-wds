"""The government's opinion on each motion, read from the speeches of the day it was voted.

Usage (needs GEMINI_API_KEY in .env; one Decision 1 request per day and house):
    python -m parliament.twin.opinion                  # every day with a motion vote
    python -m parliament.twin.opinion --sample 300     # only the days of the evaluation sample
    python -m parliament.twin.opinion --show 2015-02-27 chamber   # the input of one day

Before the vote on a motion a member of the government says whether the government is in favour
("parere favorevole"), in favour if the text is reworded ("favorevole con riformulazione"),
against, or leaves it to the house ("si rimette all'Aula"). The speech often names the motions by
number or by first signer, or says "contrario su tutte le altre". For each day and house with a
motion vote the input is the part of each item where the opinions are given (see speeches()):
short speeches whole, and around each "parere" in the long ones (replies to the debate).
Decision 1 then answers one question per motion voted that day.

Writes data/twin/opinions/<house>_<date>.json (so a run can stop and resume) and
data/twin/opinions.parquet: motion_id, house, date, opinion, confidence, probabilities (JSON),
speeches (how many speeches the input had).

The opinion is given before the vote, so the simulator may see it. For an invented text it is a
scenario ("and if the government were in favour?").
"""

import argparse
import json
import logging
import re

import pandas as pd

from parliament.analysis.issues import CLEAN
from parliament.rag import llm
from parliament.twin.data import OUT, VOTES

log = logging.getLogger("twin.opinion")

DAYS = OUT / "opinions"
OPINIONS = OUT / "opinions.parquet"
GOVERNMENT_ROLE = re.compile(r"sottosegretari|ministr|presidente del consiglio", re.I)
PARERE = re.compile(r"parer[ei]", re.I)
QUESTIONS = re.compile(r"interpellanz|interrogazion|question time", re.I)  # answers, not opinions on motions
RAPPORTEUR = re.compile(r"relat", re.I)
RESULT = re.compile(r"\b(?:approva|respinge|non approva)\b|chiusa la votazione|comunico il risultato", re.I)
LINK = 600        # a short speech between two opinions: mostly the President naming the next motion
WHOLE = 3000      # speeches up to this length go in whole
BEFORE, AFTER = 400, 1200   # around each "parere" in the longer ones
MAX_INPUT = 40_000

OPINIONS_CHOICES = {
    "favourable": "the government is in favour of this motion as it is",
    "reworded": "the government is in favour only if the text is reworded or a part is removed "
                "(favorevole con riformulazione, a condizione che, se accetta la riformulazione)",
    "against": "the government is against this motion (also when it says 'contrario su tutte le altre' "
               "and this motion is not among those it named in favour)",
    "house": "the government leaves it to the house (si rimette all'Aula)",
    "mixed": "in favour of some parts and against others (votes by parts)",
    "none": "the text does not say the government's opinion on this motion",
}
POSITION = {"favourable": "favorevole", "reworded": "favorevole con riformulazione", "against": "contrario",
            "house": "si rimette all'Aula", "mixed": "favorevole su alcune parti, contrario su altre",
            "none": None}


def speeches(house: str, dates: pd.Series) -> pd.DataFrame:
    """The speeches on opinions, for each item of the day where the government gave one: from the
    first speech with an opinion to the last, the government's and the rapporteurs' ("parere
    conforme a quello della relatrice") and the short ones between them. These are mostly the
    President's ("Sulla mozione Grippo?"): in the Chamber the government often gives the
    opinions one motion at a time without naming it. Speeches that announce a result are left out,
    so that the opinion is read without the outcome of the votes."""
    f = CLEAN / ("speeches.parquet" if house == "chamber" else "senate_speeches.parquet")
    sp = pd.read_parquet(f, columns=["date", "speech_id", "item", "speaker", "role", "text"])
    sp = sp[sp["date"].dt.normalize().isin(set(dates)) & ~sp["item"].fillna("").str.contains(QUESTIONS)]
    sp = sp.assign(day=sp["date"].dt.normalize(), role=sp["role"].fillna(""),
                   item=sp["item"].fillna("")).sort_values("speech_id")
    says = sp["text"].str.contains(PARERE)
    government = sp["role"].str.contains(GOVERNMENT_ROLE) & says
    opinion = government | (sp["role"].str.contains(RAPPORTEUR) & says)
    keep = []
    for _, g in sp.groupby(["day", "item"], sort=False):
        if not government[g.index].any():
            continue
        marked = g.index[opinion[g.index]]
        span = g.loc[marked[0]:marked[-1]]
        link = (span["text"].str.len() <= LINK) & ~span["text"].str.contains(RESULT)
        keep.append(span[opinion[span.index] | link])
    return pd.concat(keep) if keep else sp.iloc[:0]


def excerpt(text: str) -> str:
    """The whole text when short, else the passages around each "parere", merged when they overlap."""
    if len(text) <= WHOLE:
        return text
    spans = []
    for m in PARERE.finditer(text):
        a, b = max(0, m.start() - BEFORE), min(len(text), m.end() + AFTER)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return " [...] ".join(text[a:b] for a, b in spans)


def label(m: pd.Series) -> str:
    """How the speeches may name the motion: its number and first signer, or the Senate title."""
    if m["house"] == "chamber":
        number = str(m["number"]).replace("/", "-")
        kind = "risoluzione" if m["kind"] == "resolution" else "mozione"
        return f"{kind} {number} (prima firma: {str(m['signer']).title()})"
    return m["title"]


def day_input(sp: pd.DataFrame, motions: pd.DataFrame) -> str:
    voted = "\n".join(f"- {label(m)}" for _, m in motions.iterrows())
    parts, item = [], None
    for r in sp.itertuples():
        if r.item != item:
            parts.append(f"### Punto: {r.item[:200]}")
            item = r.item
        who = f"{r.speaker} ({r.role})" if r.role else r.speaker
        parts.append(f"{who}: {excerpt(r.text)}")
    return (f"Mozioni e risoluzioni votate nella seduta:\n{voted}\n\n"
            "Interventi sui pareri, nell'ordine della seduta:\n\n" + "\n\n".join(parts))[:MAX_INPUT]


def questions(motions: pd.DataFrame) -> dict:
    """One question per motion, keyed q1, q2... (the API refuses keys like the Senate's "19508:resolution:1")."""
    return {f"q{i}": {"type": "choice", "criteria": OPINIONS_CHOICES,
                      "instructions": f"What opinion does the government give on the {label(m)}?"}
            for i, (_, m) in enumerate(motions.iterrows(), 1)}


def by_motion(answers: dict, motions: pd.DataFrame) -> dict:
    return {m["motion_id"]: answers[f"q{i}"] for i, (_, m) in enumerate(motions.iterrows(), 1) if f"q{i}" in answers}


def path(house: str, day: pd.Timestamp):
    return DAYS / f"{house}_{day:%Y-%m-%d}.json"


def days_to_read(sample: int | None) -> pd.DataFrame:
    votes = pd.read_parquet(VOTES).drop_duplicates("motion_id")
    motions = pd.read_parquet(CLEAN / "motions.parquet")[["motion_id", "number", "signer"]]
    m = votes[["motion_id", "house", "date", "kind", "title"]].merge(motions, on="motion_id", how="left")
    m["day"] = m["date"].dt.normalize()
    if sample:
        from parliament.twin.evaluate import sample as eval_sample
        keep = m[m["motion_id"].isin(eval_sample(sample))][["house", "day"]].drop_duplicates()
        m = m.merge(keep, on=["house", "day"])
    return m


def run(sample: int | None) -> None:
    DAYS.mkdir(parents=True, exist_ok=True)
    m = days_to_read(sample)
    for house, mh in m.groupby("house"):
        sp = speeches(house, mh["day"].drop_duplicates())
        days = mh.groupby("day")
        for i, (day, motions) in enumerate(days, 1):
            f = path(house, day)
            if f.exists() and not json.loads(f.read_text())["error"]:
                continue
            got = sp[sp["day"] == day]
            out = {"house": house, "date": f"{day:%Y-%m-%d}", "speeches": len(got), "answers": {}, "error": ""}
            if len(got):
                try:
                    r = llm.decide(day_input(got, motions), questions(motions))
                    out["answers"] = by_motion(r["answers"], motions)
                except llm.LLMError as e:
                    out["error"] = str(e)
            f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            log.info("%s %d/%d %s: %d speeches, %d motions %s", house, i, len(days), f"{day:%Y-%m-%d}", len(got),
                     len(motions), "ERROR " + out["error"][:80] if out["error"] else "ok")
    collect()


def collect() -> pd.DataFrame:
    rows = []
    for f in sorted(DAYS.glob("*.json")):
        r = json.loads(f.read_text())
        for mid, a in r["answers"].items():
            probs = a.get("probabilities", {})
            rows.append({"motion_id": mid, "house": r["house"], "date": r["date"], "opinion": a.get("choice"),
                         "confidence": probs.get(a.get("choice")), "probabilities": json.dumps(probs),
                         "speeches": r["speeches"]})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(OPINIONS, index=False)
        log.info("opinions: %s", df["opinion"].value_counts().to_dict())
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, help="only the days of the evaluation sample of this size")
    p.add_argument("--show", nargs=2, metavar=("DATE", "HOUSE"))
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.show:
        day, house = pd.Timestamp(a.show[0]), a.show[1]
        m = days_to_read(None)
        motions = m[(m["house"] == house) & (m["day"] == day)]
        print(day_input(speeches(house, pd.Series([day])), motions))
        print("\n".join(q["instructions"] for q in questions(motions).values()))
        return
    run(a.sample)


if __name__ == "__main__":
    main()
