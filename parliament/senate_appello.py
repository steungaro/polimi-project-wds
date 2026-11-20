"""Recover the Senate roll calls by name ("votazione nominale con appello") from the reports.

Usage (after parliament.senate_speeches has its inputs, before parliament.clean):
    python -m parliament.senate_appello

Confidence votes in the Senate are taken by calling each senator by name. The open data have
these roll calls only from 2021: before, there is neither the roll call nor any vote, so
confidence_support had no Senate data for the 17th legislature and most of the 18th. The
stenographic reports (data/raw/senate/speeches/, saved by hand) print every such vote in full:

    Rispondono sì i senatori:
    Abate, Accoto, Agostinelli, ...
    Rispondono no i senatori:
    ...
    Si astengono i senatori:
    ...
    PRESIDENTE. Proclamo il risultato della votazione nominale con appello sulla mozione di
    fiducia n. 14, ...: Senatori presenti 314, votanti 313, maggioranza 145, favorevoli 171,
    contrari 117, astenuti 25. Il Senato approva.

For each one we keep the subject (from the "Proclamo il risultato" sentence), the official
totals and the senators of each list, matched by surname (and first name, printed after the
surname for homonyms: "Bossi Simone") to the senators in office on the day. Roll calls already
in the open data (same sitting, same number of yes votes) are left out.

Writes data/raw/senate/leg<L>/appello/rollcalls.parquet (same columns as the downloaded
rollcalls.parquet, ids "<leg>-<sitting>-A<k>", plus the date) and votes.parquet (rollcall_id,
member_id, choice), which parliament.clean reads with the downloaded ones.
"""

import logging
import re

import pandas as pd

from parliament.download import DATA_DIR
from parliament.senate_speeches import REPORTS, TITLE, norm
from parliament.speeches import CLEAN

log = logging.getLogger("senate_appello")

# the lists start after "Votazione nominale con appello" (heading) or "indìco la votazione nominale
# con appello", not always both; a block ends with the "Proclamo il risultato" sentence
START = re.compile(r"^Votazione nominale con appello$|ind[iì]co la votazione nominale con appello", re.IGNORECASE)
PROCLAIM = re.compile(r"Proclamo il risultato della votazione nominale con appello\s*(.*?):?\s*$")
HEADER = re.compile(r"^(?:Rispond(?:ono|e)\s*(sì|si|no)\s*(?:i|il|la)?\s*senat\w*|(Si aste\w+)\s*(?:i|il|la)?\s*senat\w*)\s*:\s*$")
COUNTS = {"Senatori presenti": "present", "Senatori votanti": "voting", "Maggioranza": "majority",
          "Favorevoli": "yes", "Contrari": "no", "Astenuti": "abstain"}
# a name: one to five capitalised words, or particles ("de Bertoldi" is printed lower case)
WORD = r"(?:[A-ZÀ-Ý][\w'’À-ÿ-]*|de|di|del|della|d'[\w'’À-ÿ-]+)"
NAME = rf"{WORD}(?: {WORD}){{0,4}}"
NAME_LINE = re.compile(rf"^{NAME}(?:\s*,\s*{NAME})*\s*[.,]?$")  # a list may end with a full stop or a comma


def parse_report(path):
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines()]
    title = next(TITLE.match(x) for x in lines if TITLE.match(x))
    leg, sitting, date = int(title[1]), int(title[2]), pd.to_datetime(title[3], format="%d/%m/%Y")
    out, lists, current = [], {}, None
    for i, line in enumerate(lines):
        if START.search(line):
            lists, current = {}, None
            continue
        if m := HEADER.match(line):
            current = "abstain" if m[2] else ("yes" if m[1] in ("sì", "si") else "no")
            lists.setdefault(current, [])
            continue
        if current and line and NAME_LINE.match(line) and len(line) < 600 and not line.isupper():
            lists[current].extend(n.strip() for n in line.rstrip(".,").split(",") if n.strip())
            continue
        if line:
            current = None
        if m := PROCLAIM.search(line):
            counts, j = {}, i + 1
            while j < len(lines) and j < i + 60 and not lines[j].startswith("Il Senato"):
                if lines[j] in COUNTS:
                    value = next(x for x in lines[j + 1:j + 8] if x)
                    counts[COUNTS[lines[j]]] = value if value.isdigit() else None
                j += 1
            outcome = lines[j] if j < len(lines) else ""
            out.append({"leg": leg, "sitting": sitting, "date": date, "subject": m[1].strip(" :"),
                        "outcome": "approvato" if outcome.startswith("Il Senato approva") else
                        "respinto" if outcome.startswith("Il Senato non approva") else "",
                        **counts, "lists": lists})
            lists, current = {}, None
    return out


class Roster:
    """Senators in office on a day, found from the name printed in the lists."""

    def __init__(self):
        m = pd.read_parquet(CLEAN / "members.parquet").astype({"house": str})
        m = m[m["house"] == "senate"].copy()
        m["last"] = m["last_name"].map(norm)
        m["first"] = m["first_name"].fillna("").map(norm)
        self.m = m

    def find(self, leg, date, name):
        c = self.m[(self.m["leg"] == leg) & (self.m["term_start"] <= date)
                   & (self.m["term_end"].isna() | (date <= self.m["term_end"]))]
        member = self._one(c, name)
        if member is None:
            # a comma missing in the report: "Gotor Facello", "Guerrieri Paleotti Ichino"
            parts = self._split(c, name.split())
            return parts
        return member

    @staticmethod
    def _one(c, name):
        key = norm(name)
        exact = c[c["last"] == key]
        if len(exact) == 1:
            return exact["member_id"].iloc[0]
        words = name.split()
        # surname then first name for homonyms ("Bossi Simone", "Messina Assunta Carmela" for
        # Assuntela, "Borghi Claudio" for Borghi Aquilini), rarely the other way ("Aurora Floridia")
        for k in range(len(words) - 1, 0, -1):
            for last, first in ((words[:k], words[k:]), (words[k:], words[:k])):
                last, first = norm(" ".join(last)), norm(" ".join(first))
                same = c[(c["last"] == last) | c["last"].str.startswith(last)]
                hit = same[same["first"].map(lambda f: f[:3] == first[:3])]
                if len(hit) == 1:
                    return hit["member_id"].iloc[0]
        if exact.empty:  # one of two surnames: "Scilipoti" for Scilipoti Isgrò, "Gotor Facello" for Gotor
            part = c[c["last"].str.startswith(key) | c["last"].map(lambda x: len(x) >= 4 and key.startswith(x))]
            if len(part) == 1:
                return part["member_id"].iloc[0]
        return None

    def _split(self, c, words):
        """Several senators in one item, as a list of member ids, or None."""
        if len(words) < 2:
            return None
        for k in range(len(words) - 1, 0, -1):
            head = self._one(c, " ".join(words[:k]))
            if head is None:
                continue
            tail = self._one(c, " ".join(words[k:]))
            if tail is not None:
                return [head, tail]
            rest = self._split(c, words[k:])
            if rest:
                return [head, *rest]
        return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    found = [r for path in sorted(REPORTS.glob("sen_leg*_s*.txt")) for r in parse_report(path)]
    roster = Roster()
    for leg in sorted({r["leg"] for r in found}):
        folder = DATA_DIR / "senate" / f"leg{leg}"
        raw = pd.read_parquet(folder / "rollcalls.parquet")
        sittings = pd.read_parquet(folder / "sittings.parquet").drop_duplicates("number")
        sitting_ids = dict(zip(sittings["number"].astype(int), sittings["sitting_id"]))
        # roll calls by name the open data already have: (sitting number, yes votes)
        known = raw[raw["type"].eq("nominale con appello")]
        known = set(zip(known["rollcall_id"].str.split("-").str[1].astype(int), known["yes"]))
        rollcalls, votes, per_sitting = [], [], {}
        for r in (r for r in found if r["leg"] == leg):
            if (r["sitting"], r.get("yes")) in known:
                continue
            k = per_sitting[r["sitting"]] = per_sitting.get(r["sitting"], 0) + 1
            rid = f"{leg}-{r['sitting']}-A{k}"
            unmatched = []
            for choice, names in r["lists"].items():
                for name in names:
                    member = roster.find(leg, r["date"], name)
                    if member is None:
                        unmatched.append(name)
                    for one in member if isinstance(member, list) else [member] if member else []:
                        votes.append({"rollcall_id": rid, "member_id": one, "choice": choice})
            parsed = {c: sum(1 for v in votes if v["rollcall_id"] == rid and v["choice"] == c)
                      for c in ("yes", "no", "abstain")}
            official = {c: r.get(c) for c in ("yes", "no", "abstain")}
            if unmatched or any(official[c] is not None and int(official[c]) != parsed[c] for c in parsed):
                log.warning("%s: parsed %s, official %s, unmatched %s", rid, parsed, official, unmatched)
            rollcalls.append({"rollcall_id": rid, "sitting_id": sitting_ids.get(r["sitting"]), "number": f"A{k}",
                              "title": r["subject"][:500], "type": "nominale con appello", "outcome": r["outcome"],
                              **{c: r.get(c) for c in COUNTS.values()}, "item_id": None, "bill_id": None,
                              "date": r["date"].strftime("%Y-%m-%d")})
        if not rollcalls:
            log.info("leg%d: no roll call by name missing from the open data", leg)
            continue
        out = folder / "appello"
        out.mkdir(exist_ok=True)
        rc = pd.DataFrame(rollcalls).astype(str).replace({"None": None})
        v = pd.DataFrame(votes)
        dup = v.duplicated(["rollcall_id", "member_id"], keep=False)
        if dup.any():
            log.warning("leg%d: %d senators listed twice in the same roll call, dropped", leg, dup.sum())
            v = v[~dup]
        v["choice"] = v["choice"].astype("category")
        rc.to_parquet(out / "rollcalls.parquet", index=False)
        v.to_parquet(out / "votes.parquet", index=False)
        conf = rc["title"].str.contains(r"\bfiducia\b", case=False) & ~rc["title"].str.contains("sfiducia", case=False)
        log.info("leg%d: %d roll calls by name recovered (%d on confidence), %d votes -> %s",
                 leg, len(rc), conf.sum(), len(v), out.relative_to(DATA_DIR.parent.parent))


if __name__ == "__main__":
    main()
