"""Short titles of the motions, in Italian and English, for the lists of the demo page.

Usage (needs GEMINI_API_KEY in .env; about 40 requests to Gemini 3.5 Flash Lite):
    python -m parliament.twin.titles

The official titles say little ("MOZIONE 1/00675 presentata da ...") and the summaries of
reference/motion_issues.csv are sentences ("Majority resolution before the October European
Council asking the government to ..."). This writes reference/motion_titles.csv: motion_id,
title_it, title_en, a few words on what each motion asks ("Riconoscimento dello Stato di
Palestina"). Motions already in the file are kept, so a run can stop and resume.
"""

import json
import logging

import pandas as pd

from parliament.analysis.issues import CLEAN, REFERENCE
from parliament.rag import llm
from parliament.twin.data import VOTES

log = logging.getLogger("twin.titles")

TITLES = REFERENCE / "motion_titles.csv"
BATCH = 60

SYSTEM = """You write short titles for motions of the Italian Parliament, for a list people pick from.

For each motion you get its id, its summary and the start of its commitments. Write a title of
3 to 9 words saying what the motion asks, in Italian and in English, as a noun phrase (no "Asks
the government to", no "Mozione", no date, no party unless the motion is about a party). Keep
names, places and acronyms (Palestina, Ilva, PNRR). Resolutions on the government's statements
before a European Council get "Consiglio europeo del <month year>" / "European Council of <month
year>" when they cover many subjects.

Answer with JSON only: {"<id>": {"it": "...", "en": "..."}, ...}"""


def todo() -> pd.DataFrame:
    ids = pd.read_parquet(VOTES, columns=["motion_id"])["motion_id"].unique()
    labels = pd.read_csv(REFERENCE / "motion_issues.csv", dtype=str, keep_default_na=False).set_index("motion_id")
    motions = pd.read_parquet(CLEAN / "motions.parquet", columns=["motion_id", "commitments"]).set_index("motion_id")
    m = pd.DataFrame({"motion_id": ids})
    m["summary"] = labels["summary"].reindex(m["motion_id"]).fillna("").to_numpy()
    m["commitments"] = motions["commitments"].reindex(m["motion_id"]).fillna("").str[:300].to_numpy()
    done = set(pd.read_csv(TITLES, dtype=str)["motion_id"]) if TITLES.exists() else set()
    return m[~m["motion_id"].isin(done)]


def run() -> None:
    m = todo()
    log.info("%d motions to title", len(m))
    for start in range(0, len(m), BATCH):
        batch = m.iloc[start:start + BATCH]
        keys = {f"m{i}": mid for i, mid in enumerate(batch["motion_id"])}  # short keys, ids have colons
        prompt = "\n\n".join(f"[{k}] {r.summary}\nImpegni: {r.commitments}"
                             for k, r in zip(keys, batch.itertuples()))
        try:
            got = llm.parse_json(llm.generate(prompt, system=SYSTEM, json_output=True, temperature=0.1,
                                              max_tokens=8000)["text"])
        except (llm.LLMError, json.JSONDecodeError) as e:
            log.error("batch at %d: %s", start, e)
            continue
        rows = [{"motion_id": mid, "title_it": got[k]["it"].strip(), "title_en": got[k]["en"].strip()}
                for k, mid in keys.items() if isinstance(got.get(k), dict) and got[k].get("it") and got[k].get("en")]
        new = pd.DataFrame(rows)
        old = pd.read_csv(TITLES, dtype=str) if TITLES.exists() else new.iloc[:0]
        pd.concat([old, new]).sort_values("motion_id").to_csv(TITLES, index=False)
        log.info("%d/%d titled", start + len(batch), len(m))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    run()


if __name__ == "__main__":
    main()
