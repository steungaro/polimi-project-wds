"""Split the Chamber stenographic reports into single speeches.

Usage (after parliament.download_speeches and parliament.clean):
    python -m parliament.speeches

Reads data/raw/chamber/leg<N>/speeches/sed<NNNN>.htm and writes data/clean/speeches.parquet,
one row per speech:
    house, leg, sitting, date, speech_id, item, subitem, speaker, person_id, member_id, role,
    group_label, group_id, family, is_president, is_vote_statement, text, n_chars

How a report is read (HTML from documenti.camera.it):
- `p.titolo` is an item of the agenda ("Comunicazioni del Governo sulla situazione in Medio
  Oriente..."), `p.sottotitolo` a phase of it ("(Discussione)", "(Dichiarazioni di voto)").
- `p.intervento` starts a speech. Its first link is the speaker, pointing to the deputy's page
  with idPersona, the person id of our tables (member_id = d<idPersona>_<leg>). After the name
  comes either the group as printed, "(M5S)", or a role in italics ("Ministro degli Affari
  esteri", "Relatore per la maggioranza"). The chair is printed as "PRESIDENTE".
- `p.interventoVirtuale` continues the current speech (a new paragraph of the same speaker).

group_id and family are those of the speaker's group on the day, from the memberships (as for
the votes), so a deputy who changed group is attributed correctly. Members of the government who
are not deputies have a member_id that matches no deputy; those who are senators (Urso, Sisto,
Ciriani...) get the group and family of their Senate group that day, found through the list of
government members (same surname and birth date); the others (Conte in 2018, Padoan...) none. `is_vote_statement` marks speeches under a "Dichiarazioni di
voto" phase: they announce how a group votes, so the Digital Parliament must not use them as sources.
"""

import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from parliament.download import DATA_DIR

log = logging.getLogger("speeches")

CLEAN = DATA_DIR.parent / "clean"
PERSON = re.compile(r"idPersona=(\d+)")
SPACES = re.compile(r"\s+")


def clean_text(s: str) -> str:
    return SPACES.sub(" ", s.replace("​", "")).strip()


def parse_report(path: Path, leg: int, sitting: int) -> list[dict]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for hidden in soup.select("span.numeroPagina"):
        hidden.decompose()
    rows, current = [], None
    item = subitem = ""
    for p in soup.find_all("p"):
        cls = (p.get("class") or [""])[0]
        if cls == "titolo":
            item, subitem = clean_text(p.get_text(" ")), ""
        elif cls == "sottotitolo":
            subitem = clean_text(p.get_text(" ")).strip("() ")
        elif cls == "intervento":
            link = p.find("a")
            speaker = clean_text(link.get_text(" ")) if link else ""
            person = PERSON.search(link.get("href", "")) if link else None
            # what follows the name: "(M5S). Text..." or ", Ministro ... . Text..."
            if link:
                link.extract()
            head = clean_text(p.get_text(" "))
            group_label, role = "", ""
            if m := re.match(r"^\(\s*(.+?)\s*\)\s*\.\s*", head) or re.match(r"^\(\s*([^)]+?)\s*\)\s*", head):
                group_label, head = m.group(1), head[m.end():]
            elif m := re.match(r"^,\s*([^.]{2,160}?)\s*[.,]\s+", head):
                role, head = m.group(1), head[m.end():]
            elif head.startswith("."):
                head = head[1:].strip()
            current = {"house": "chamber", "leg": leg, "sitting": sitting, "seq": len(rows),
                       "item": item, "subitem": subitem, "speaker": speaker,
                       "person_id": person.group(1) if person else None,
                       "role": role, "group_label": group_label, "text": [head]}
            rows.append(current)
        elif cls == "interventoVirtuale" and current is not None:
            current["text"].append(clean_text(p.get_text(" ")))
    for r in rows:
        r["text"] = "\n".join(t for t in r["text"] if t)
    return rows


def attach_groups(df: pd.DataFrame) -> pd.DataFrame:
    """group_id and family of each speaker on the day of the sitting, from the memberships."""
    memberships = pd.read_parquet(CLEAN / "group_memberships.parquet").astype({"house": str})
    groups = pd.read_parquet(CLEAN / "groups.parquet").astype({"house": str})
    families = groups.drop_duplicates(["house", "group_id"]).set_index(["house", "group_id"])["family"]
    m = df[["house", "member_id", "date"]].drop_duplicates().dropna(subset=["member_id"])
    m = m.merge(memberships[["house", "member_id", "group_id", "start", "end"]], on=["house", "member_id"])
    m = m[(m["start"] <= m["date"]) & (m["end"].isna() | (m["date"] < m["end"]))]
    m = m.drop_duplicates(["house", "member_id", "date"])
    m["family"] = m.set_index(["house", "group_id"]).index.map(families)
    return df.merge(m[["house", "member_id", "date", "group_id", "family"]],
                    on=["house", "member_id", "date"], how="left")


def _key(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return re.sub(r"[^A-Z]", "", "".join(c for c in s if not unicodedata.combining(c)).upper())


def attach_senate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Members of the government who are senators also speak in the Chamber: give those speeches
    the group and family of the senator's Senate group on the day. The person is found in the list
    of government members (data/raw/chamber/government_members.parquet) and matched to the senator
    with the same surname and birth date (same first name when the birth date is missing)."""
    members = pd.read_parquet(CLEAN / "members.parquet").astype({"house": str})
    deputies = set(members.loc[members["house"] == "chamber", "member_id"])
    need = df["family"].isna() & df["person_id"].notna() & ~df["member_id"].isin(deputies) & ~df["is_president"]
    gov_file = DATA_DIR / "chamber" / "government_members.parquet"
    if not need.any() or not gov_file.exists():
        return df
    gov = pd.read_parquet(gov_file).drop_duplicates("person_id")
    gov = pd.DataFrame({"person_id": gov["person_id"].str[1:], "key": gov["last_name"].map(_key),
                        "first": gov["first_name"].map(_key),
                        "birth": pd.to_datetime(gov["birth_date"], format="%Y%m%d", errors="coerce")})
    sen = members[members["house"] == "senate"].assign(key=lambda d: d["last_name"].map(_key),
                                                       first=lambda d: d["first_name"].map(_key))
    found = {}
    for person, leg in df.loc[need, ["person_id", "leg"]].drop_duplicates().itertuples(index=False):
        g = gov[gov["person_id"] == person]
        if g.empty:
            continue
        g = g.iloc[0]
        c = sen[(sen["leg"] == leg) & ((sen["key"] == g["key"]) | sen["key"].str.startswith(g["key"]))]
        c = c[c["birth_date"] == g["birth"]] if pd.notna(g["birth"]) else c[c["first"] == g["first"]]
        if c["member_id"].nunique() == 1:
            found[(person, leg)] = c["member_id"].iloc[0]
    rows = df[need].copy()
    rows["member_id"] = [found.get((p, lg)) for p, lg in zip(rows["person_id"], rows["leg"])]
    rows = rows.dropna(subset=["member_id"])
    if rows.empty:
        return df
    groups = attach_groups(rows[["date", "member_id"]].assign(house="senate"))
    df.loc[rows.index, "group_id"] = groups["group_id"].to_numpy()
    df.loc[rows.index, "family"] = groups["family"].to_numpy()
    log.info("%d speeches by %d senators in the government: group and family from the Senate",
             len(rows), rows["member_id"].nunique())
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    frames = []
    for leg_dir in sorted((DATA_DIR / "chamber").glob("leg*/speeches")):
        leg = int(leg_dir.parent.name[3:])
        dates = pd.read_csv(leg_dir / "sittings.csv", dtype={"date": str}).set_index("number")["date"]
        rows = []
        for path in sorted(leg_dir.glob("sed*.htm")):
            sitting = int(path.stem[3:])
            for r in parse_report(path, leg, sitting):
                r["date"] = dates.get(sitting)
                rows.append(r)
        df = pd.DataFrame(rows)
        log.info("leg%d: %d sittings, %d speeches", leg, df["sitting"].nunique(), len(df))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["speech_id"] = ("c" + df["leg"].astype(str) + "-" + df["sitting"].astype(str).str.zfill(4)
                       + "-" + df["seq"].astype(str).str.zfill(4))
    df["member_id"] = ("d" + df["person_id"] + "_" + df["leg"].astype(str)).where(df["person_id"].notna())
    df["is_president"] = df["speaker"].str.upper().eq("PRESIDENTE")
    # a few reports print the phase in brackets after the name instead of as a heading (59 speeches)
    phase = df["group_label"].str.contains(r"dichiarazion", case=False, na=False)
    df.loc[phase, "group_label"] = ""
    df["is_vote_statement"] = phase | df["subitem"].str.contains(r"dichiarazion[ei] di voto", case=False, na=False)
    df["n_chars"] = df["text"].str.len()
    df = attach_groups(df)
    df = attach_senate_groups(df)
    cols = ["house", "leg", "sitting", "date", "speech_id", "item", "subitem", "speaker", "person_id",
            "member_id", "role", "group_label", "group_id", "family", "is_president", "is_vote_statement",
            "text", "n_chars"]
    df = df[cols]
    df.to_parquet(CLEAN / "speeches.parquet", index=False)
    deputies = df[~df["is_president"]]
    log.info("%d speeches, %d by the chair; others: %.0f%% with a member_id, %.0f%% with a family; "
             "%.0fM characters", len(df), df["is_president"].sum(), 100 * deputies["member_id"].notna().mean(),
             100 * deputies["family"].notna().mean(), df["n_chars"].sum() / 1e6)


if __name__ == "__main__":
    main()
