"""Split the Senate stenographic reports into single speeches.

Usage (after parliament.clean; the reports are saved by hand, see data/raw/senate/check_speeches.py):
    python -m parliament.senate_speeches

Reads data/raw/senate/speeches/sen_leg<L>_s<NNN>.txt and writes data/clean/senate_speeches.parquet
with the columns of data/clean/speeches.parquet (Chamber), one row per speech.

The files are the visible text of the report pages of senato.it (no HTML classes), so the
structure is read from the text:
- the body runs from the "Legislatura ... seduta n. N del dd/mm/yyyy" line to the end of the
  sitting ("La seduta è tolta") or the site footer;
- a speech starts with a line "SURNAME (Group). text", "SURNAME Name (Group). text" (homonyms),
  "SURNAME, role. text" (relatore, ministro, sottosegretario) or "PRESIDENTE. text"; the next
  lines up to the next speaker or heading are the same speech;
- the items of the agenda are listed in the table of contents at the top. In the body a heading
  starts with a line that begins like the next entries of that list and does not end with a
  full stop; the lines after it, up to the next speaker, describe the item (bills, phases);
- "Presidenza del vice presidente X" lines and stage notes such as "(Applausi)" are dropped.

Speakers are matched to senators by surname (and first name or group for homonyms) among the
members of the legislature in office on the day, so member_id, group_id and family are those of
the day, as for the Chamber. `is_vote_statement` marks the speech that follows a request "Domando
di parlare per dichiarazione di voto": it announces how a group votes, so block B must not use it.
"""

import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

from parliament.download import DATA_DIR
from parliament.speeches import CLEAN, attach_groups

log = logging.getLogger("senate_speeches")

REPORTS = DATA_DIR / "senate" / "speeches"
TITLE = re.compile(r"^Legislatura (\d+)ª - Aula - Resoconto stenografico della seduta n\. (\d+) del (\d\d/\d\d/\d{4})")
UPPER = "A-ZÀ-ÖØ-Ý"
SPEAKER = re.compile(
    rf"^(?P<name>[{UPPER}][{UPPER}'’\-]+(?:\s+[{UPPER}][{UPPER}'’\-]*)*(?:\s+[A-Z][a-zà-ÿ'’]+)*)"
    r"\s*(?:\((?P<group>(?:[^()]|\([^()]*\))+)\))?"
    r"\s*(?:,\s*(?P<role>[^.()]{2,160}?))?"
    r"\s*\.\s*(?P<text>.*)$"
)
STAGE = re.compile(r"\s*\((?:Applausi|Commenti|Brusio|Proteste|Ilarità|Interruzion|Vivaci|Il senatore|"
                   r"La senatrice|I senatori|Si ride|Segue la votazione|Richiami del Presidente)[^()]*\)\.?")
END = ("La seduta è tolta", "Servizio - Bottom Footer")
TOC_SKIP = {"PRESIDENTE", "ALLEGATO A", "ALLEGATO B", "Documento completo", "Frontespizio",
            "RESOCONTO STENOGRAFICO"}
SPACES = re.compile(r"\s+")
CHAIR = {"PRESIDENTE", "PRESIDNTE", "PRESIDENET", "PRESDIENTE", "RESIDENTE", "PRESENTE", "PRESIDENZA"}
# headings missing from the table of contents (the question time is listed question by question)
VOTE_HEADING = re.compile(r"^Votazione nominale con (scrutinio simultaneo|appello)( \(ore [\d,.]+\))?$")
DEBATE = {"Discussione", "Seguito", "Ripresa", "Svolgimento"}
AGENDA = ("Svolgimento di interrogazioni", "Svolgimento di interpellanze", "Interrogazioni a risposta immediata",
          "Ripresa della discussione", "Seguito della discussione")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"[^A-Z]", "", "".join(c for c in s if not unicodedata.combining(c)).upper())


def words(s: str, n: int) -> list[str]:
    return [norm(w) for w in s.split()[:n]]


def is_speaker(line: str):
    m = SPEAKER.match(line)
    if not m or len(norm(m["name"])) < 3:
        return None
    # "(607) CATALDI ed altri. - Delega ..." and similar bill lines are not speeches
    if m["text"].startswith("-"):
        return None
    return m


def heading(line: str, toc: list[str], pointer: int):
    """(item, new pointer) if the line starts an item of the agenda, else None.

    The heading in the body is often worded differently from the table of contents
    ("Seguito della discussione dei disegni di legge:" for "Seguito della discussione e
    approvazione del disegno di legge: (571) - ..."), so the first words are compared: three
    words with the next few entries, four with any later one (an entry may be missing from the
    body, as the single questions of a question time).
    """
    # a heading has no final full stop, except an abbreviation cut by a line break ("... di legge nn.")
    if (line.endswith(".") and not re.search(r"\bnn?\.$", line)) or len(line) >= 400:
        return None
    for j in range(pointer, min(pointer + 4, len(toc))):
        n = min(3, len(toc[j].split()))
        if words(line, n) == words(toc[j], n):
            return toc[j], j + 1
    # "Discussione del disegno di legge:" for "Discussione e approvazione, con modificazioni, del
    # disegno di legge: (1337) - ...", possibly after a question time listed question by question
    first = line.split()[0] if line.split() else ""
    if first in DEBATE:
        for j in range(pointer, min(pointer + 20, len(toc))):
            if toc[j].split()[0] == first:
                return toc[j], j + 1
    for j in range(pointer + 4, len(toc)):
        if len(toc[j].split()) >= 4 and words(line, 4) == words(toc[j], 4):
            return toc[j], j + 1
    if line.startswith(AGENDA):
        return line, pointer
    return None


def parse_report(path: Path) -> tuple[dict, list[dict]]:
    lines = [SPACES.sub(" ", x).strip() for x in path.read_text(encoding="utf-8").splitlines()]
    title = next((i for i, x in enumerate(lines) if TITLE.match(x)), None)
    if title is None:
        raise ValueError("no title line")
    leg, sitting, date = TITLE.match(lines[title]).groups()
    meta = {"leg": int(leg), "sitting": int(sitting), "date": pd.to_datetime(date, format="%d/%m/%Y")}
    toc_start = next(i for i, x in enumerate(lines[:title]) if x == "RESOCONTO STENOGRAFICO")
    toc = [x for x in lines[toc_start + 1:title] if x and x not in TOC_SKIP]
    body = lines[title + 1:]

    rows, current, item = [], None, ""
    pointer, in_heading, pending_vote = 0, False, set()
    for line in body:
        if not line or line in ("AZIONI DISPONIBILI", "Copia questo link", "Attiva riferimenti normativi",
                                "RESOCONTO STENOGRAFICO"):
            continue
        if line.startswith(END):
            break
        if line.startswith(("Presidenza del ", "Presidenza della ")) or VOTE_HEADING.match(line):
            continue
        m = is_speaker(line)
        if m and m["name"].startswith(("VOCI", "VOCE", "CORO", "CORI")):  # "VOCI DAL GRUPPO PD. Bravo!"
            continue
        if m:
            in_heading = False
            speaker = SPACES.sub(" ", m["name"]).strip()
            # "PRESIDENTE Senatore Airola." and misprints such as "PRESIDNTE"
            if speaker.split()[0] in CHAIR:
                speaker = "PRESIDENTE"
            text = STAGE.sub("", m["text"]).strip()
            key = norm(speaker)
            request = text.startswith("Domando di parlare")
            vote = key in pending_vote and not request
            if request and "dichiarazione di voto" in text:
                pending_vote.add(key)
            elif vote:
                pending_vote = {key}  # still a vote statement if the chair interrupts and they go on
            elif not request and speaker != "PRESIDENTE":
                pending_vote.discard(key)
            current = {"seq": len(rows), "item": item, "speaker": speaker, "group_label": m["group"] or "",
                       "role": (m["role"] or "").strip(), "is_vote_statement": vote, "text": [text]}
            rows.append(current)
            continue
        found = heading(line, toc, pointer)
        if found:
            item, pointer = found
            in_heading, current = True, None
            pending_vote.clear()
            continue
        if in_heading:
            continue
        if current is not None:
            text = STAGE.sub("", line).strip()
            if text:
                current["text"].append(text)
    for r in rows:
        r["text"] = "\n".join(t for t in r["text"] if t)
    meta["toc"], meta["toc_found"] = len(toc), pointer
    return meta, rows


class Senators:
    """Find the senator who spoke from the printed surname, on the day of the sitting."""

    def __init__(self):
        members = pd.read_parquet(CLEAN / "members.parquet").astype({"house": str})
        self.members = members[members["house"] == "senate"].copy()
        self.members["key"] = self.members["last_name"].map(norm)
        self.members["first"] = self.members["first_name"].fillna("").map(norm)
        memberships = pd.read_parquet(CLEAN / "group_memberships.parquet").astype({"house": str})
        groups = pd.read_parquet(CLEAN / "groups.parquet").astype({"house": str})
        acr = groups[groups["house"] == "senate"].drop_duplicates("group_id").set_index("group_id")["acronym"]
        self.memberships = memberships[memberships["house"] == "senate"].assign(
            acronym=lambda d: d["group_id"].map(acr).fillna("").map(norm))
        self.cache = {}

    def find(self, leg: int, date, speaker: str, group: str):
        k = (leg, date, speaker, group)
        if k not in self.cache:
            self.cache[k] = self._find(leg, date, speaker, group)
        return self.cache[k]

    def _find(self, leg, date, speaker, group):
        upper = " ".join(w for w in speaker.split() if not re.match(r"^[A-Z][a-zà-ÿ'’]+$", w))
        first = norm(speaker[len(upper):])
        leg_members = self.members[self.members["leg"] == leg]
        c = leg_members[leg_members["key"] == norm(upper)]
        if c.empty:  # the report prints one of two surnames: "SCILIPOTI" for Scilipoti Isgrò
            c = leg_members[leg_members["key"].str.startswith(norm(upper))]
        if len(c) > 1:
            c = c[(c["term_start"] <= date) & (c["term_end"].isna() | (date <= c["term_end"]))]
        if len(c) > 1 and first:
            c = c[c["first"].str.startswith(first)]
        if len(c) > 1 and group:
            ms = self.memberships[self.memberships["member_id"].isin(c["member_id"])
                                  & (self.memberships["start"] <= date)
                                  & (self.memberships["end"].isna() | (date < self.memberships["end"]))]
            ids = set(ms.loc[ms["acronym"] == norm(group), "member_id"])
            c = c[c["member_id"].isin(ids)]
        ids = c["member_id"].unique()
        return ids[0] if len(ids) == 1 else None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rows, stats = [], []
    for path in sorted(REPORTS.glob("sen_leg*_s*.txt")):
        try:
            meta, speeches = parse_report(path)
        except Exception as e:  # noqa: BLE001 - one broken file must not stop the others
            log.warning("%s: %s", path.name, e)
            continue
        stats.append({"file": path.name, "toc": meta.pop("toc"), "toc_found": meta.pop("toc_found"),
                      "speeches": len(speeches)})
        rows.extend({**meta, **r} for r in speeches)
    df = pd.DataFrame(rows)
    df["house"] = "senate"
    df["subitem"] = ""
    df["speech_id"] = ("s" + df["leg"].astype(str) + "-" + df["sitting"].astype(str).str.zfill(4)
                       + "-" + df["seq"].astype(str).str.zfill(4))
    df["is_president"] = df["speaker"].eq("PRESIDENTE")
    senators = Senators()
    df["member_id"] = [None if p else senators.find(leg, date, sp, g) for p, leg, date, sp, g in
                       zip(df["is_president"], df["leg"], df["date"], df["speaker"], df["group_label"])]
    df["person_id"] = ("S" + df["member_id"]).where(df["member_id"].notna())
    df["n_chars"] = df["text"].str.len()
    df["date"] = df["date"].astype("datetime64[us]")
    df = attach_groups(df)
    cols = ["house", "leg", "sitting", "date", "speech_id", "item", "subitem", "speaker", "person_id",
            "member_id", "role", "group_label", "group_id", "family", "is_president", "is_vote_statement",
            "text", "n_chars"]
    df = df[cols]
    df.to_parquet(CLEAN / "senate_speeches.parquet", index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(CLEAN.parent / "raw" / "senate" / "speeches_parse_stats.csv", index=False)
    others = df[~df["is_president"]]
    log.info("%d sittings, %d speeches, %d by the chair; others: %.1f%% with a member_id, %.1f%% with a family, "
             "%d vote statements; %.0fM characters; agenda headings found %.1f%%",
             len(stats), len(df), df["is_president"].sum(), 100 * others["member_id"].notna().mean(),
             100 * others["family"].notna().mean(), others["is_vote_statement"].sum(), df["n_chars"].sum() / 1e6,
             100 * stats["toc_found"].sum() / max(stats["toc"].sum(), 1))


if __name__ == "__main__":
    main()
