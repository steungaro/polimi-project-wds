"""Questions about votes, answered with SQL on the clean data. No LLM.

Usage:
    python -m parliament.rag.votes members "meloni"
    python -m parliament.rag.votes rollcalls "reddito di cittadinanza" --house senate --final
    python -m parliament.rag.votes families vs18_123_004 vs18_123_005
    python -m parliament.rag.votes member d302124_18 --text "decreto rilancio"
    python -m parliament.rag.votes rebels vs18_123_004
    python -m parliament.rag.votes confidence --house chamber --leg 19
    python -m parliament.rag.votes agreement pd --house senate
    python -m parliament.rag.votes issue migration --house chamber
    python -m parliament.rag.votes sql "SELECT family, count(*) FROM family_positions GROUP BY 1"
    python -m parliament.rag.votes schema

    from parliament.rag.votes import Votes
    v = Votes()
    v.rollcalls("superbonus", house="chamber", final=True)

The RAG answers "what did they say" from the speeches; these queries answer "how did they vote"
from the roll calls, where the text of the debates is the wrong source. DuckDB reads the parquet
files of data/clean and data/analysis in place (nothing is copied, the 40 million individual
votes are read only when a query needs them) and every table is a view with the name of its file.

There are two ways in:
- ready-made queries (members, bills, rollcalls, families, member, rebels, confidence, agreement,
  issue): parameters only, so they cannot go wrong. The LLM will call them as tools;
- `sql()`: any read-only query (one SELECT or WITH statement, at most MAX_ROWS rows), for
  questions the ready-made ones do not cover. `schema()` describes the tables for whoever writes
  it, person or LLM.

Every result is a DataFrame. Words in text searches are matched without accents or case, all of
them, anywhere in the title.
"""

import argparse
import re
import threading
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
ANALYSIS = ROOT / "data" / "analysis"
REFERENCE = ROOT / "reference"
MAX_ROWS = 1000

# what each table holds, for schema(); the columns are read from the files
TABLES = {
    "rollcalls": (CLEAN, "One row per roll call (Chamber: vs<leg>_<sitting>_<n>; Senate: numeric ids, or "
                         "<leg>-<sitting>-A<k> for confidence votes by name recovered from the reports). "
                         "title = what was voted; is_final = final vote on a bill; is_confidence = vote of "
                         "confidence; confidence_on_rejection = confidence asked on rejecting a text (yes and no "
                         "swap meaning); approved; yes/no/abstain counts."),
    "votes": (CLEAN, "One row per member and roll call: choice (yes, no, abstain, not_voting, absent, on_leave...), "
                     "group_id at the time. 40 million rows: always filter on house, leg and rollcall_id or member_id."),
    "members": (CLEAN, "One row per member and legislature (member_id differs by legislature, person_id does not). "
                       "name = first_name + last_name."),
    "groups": (CLEAN, "Parliamentary groups by house and legislature, with acronym, name and party family."),
    "group_memberships": (CLEAN, "Which group a member belonged to, from start to end."),
    "governments": (CLEAN, "Governments with start and end dates."),
    "bills": (CLEAN, "Bills: title, short_title, kind (ordinary, decree_conversion, constitutional, budget), status, "
                     "law_number and law_date if it became law."),
    "rollcall_bills": (CLEAN, "Which roll calls were on which bill."),
    "motions": (CLEAN, "Motions and resolutions: title, signer, outcome, premise and commitments (long texts)."),
    "rollcall_motions": (CLEAN, "Which roll calls were on which motion, and on which part (whole, premise, part)."),
    "confidence_support": (CLEAN, "For each confidence vote and party family: yes, no, abstain and supports "
                                  "(the family backed the government)."),
    "family_positions": (ANALYSIS, "For each roll call and party family: position (yes, no, abstain, split), voters, "
                                   "cohesion (share of the family's voters who followed its position), government, "
                                   "contested (the main families did not all vote the same way)."),
    "family_agreement": (ANALYSIS, "How often two families took the same position, by house and period (a government "
                                   "or a year): agree on all roll calls, agree_contested on contested ones."),
    "rollcall_issues": (ANALYSIS, "Concrete issues (reference/issues.csv) of the bill or motion of each roll call, "
                                  "with the direction of the document (pro / contra) and whether the vote carries it."),
    "issue_positions": (ANALYSIS, "For roll calls that carry a direction, each family's position and pro_side (yes on "
                                  "a pro document or no on a contra one). weight makes each document count once: "
                                  "shares are sum(pro_side * weight) / sum(weight). headline = the main issue."),
    "rollcall_topics": (ANALYSIS, "Topic of each roll call, from the bill it was on."),
    "issues": (REFERENCE, "The issue codebook: issue_id, name, definition, and what pro and contra mean."),
    "party_families": (REFERENCE, "The party family of each parliamentary group, with the reasons."),
}
FAMILY_ORDER = ["left", "pd", "democratic_centre", "liberal_centre", "centre_left_centrists", "m5s", "m5s_splinters",
                "autonomies", "moderate_centre_right", "fi", "lega", "fdi", "mixed"]
WRITE = re.compile(r"\b(insert|update|delete|create|drop|alter|attach|detach|copy|export|import|install|load|"
                   r"pragma|set|call|checkpoint|vacuum)\b", re.I)


class Votes:
    def __init__(self):
        self.con = duckdb.connect()
        self.lock = threading.Lock()  # one query at a time: a page may answer in a background thread
        self.con.execute("SET enable_progress_bar = false")
        for name, (folder, _) in TABLES.items():
            if name == "votes":
                src = f"read_parquet('{CLEAN / 'votes'}/**/*.parquet', hive_partitioning = true)"
            elif folder == REFERENCE:
                src = f"read_csv_auto('{folder / name}.csv', header = true, all_varchar = true)"
            else:
                src = f"read_parquet('{folder / name}.parquet')"
            if name == "members":
                src = f"(SELECT *, first_name || ' ' || last_name AS name FROM {src})"
            if name == "votes":  # house and leg come from the folder names
                src = f"(SELECT * REPLACE (CAST(leg AS INTEGER) AS leg) FROM {src})"
            self.con.execute(f"CREATE VIEW {name} AS SELECT * FROM {src}")
        # accent- and case-insensitive text match
        self.con.execute("CREATE MACRO norm(s) AS lower(strip_accents(coalesce(s, '')))")

    def q(self, sql: str, params: list | None = None) -> pd.DataFrame:
        with self.lock:
            return self.con.execute(sql, params or []).df()

    # ------------------------------------------------------------ free SQL

    def sql(self, query: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
        """Any read-only query: one SELECT (or WITH ... SELECT) statement; at most max_rows rows."""
        statements = duckdb.extract_statements(query)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("only one SELECT statement is allowed")
        if WRITE.search(re.sub(r"'[^']*'", "''", query)):
            raise ValueError("the query contains a statement that is not a read")
        with self.lock:
            return self.con.execute(f"SELECT * FROM ({query.strip().rstrip(';')}) LIMIT {int(max_rows)}").df()

    def schema(self) -> str:
        """Tables, what they hold and their columns: the context for writing a query."""
        out = []
        for name, (_, about) in TABLES.items():
            cols = self.q(f"DESCRIBE {name}")
            out.append(f"{name}: {about}\n  " + ", ".join(f"{c} {t}" for c, t in zip(cols["column_name"],
                                                                                     cols["column_type"])))
        families = ", ".join(FAMILY_ORDER)
        return "\n\n".join(out) + (f"\n\nhouse is 'chamber' or 'senate'; leg is 17, 18 or 19. Party families: {families}."
                                   " Text matches: use norm(column) LIKE '%word%' (no accents, lower case).")

    # ------------------------------------------------------------ finding things

    @staticmethod
    def _words(column: str, text: str | None, start: bool = False) -> tuple[str, list]:
        """A condition: every word of text appears in the column (accents and case ignored); with
        start, at the start of a word ("zan" finds "Zan" but not "Zanella" nor "Bonzani")."""
        words = [w for w in re.findall(r"\w+", text or "")]
        if not words:
            return "TRUE", []
        if start:
            cond = " AND ".join(f"regexp_matches(norm({column}), '(^|[^a-z0-9])' || norm(?))" for _ in words)
        else:
            cond = " AND ".join(f"norm({column}) LIKE '%' || norm(?) || '%'" for _ in words)
        return cond, words

    @staticmethod
    def _where(**filters) -> tuple[str, list]:
        """Conditions for the usual filters: house, leg, date_from, date_to (prefix t. for the table)."""
        where, params = [], []
        if filters.get("house"):
            where.append("t.house = ?")
            params.append(filters["house"])
        if filters.get("leg"):
            where.append("t.leg = ?")
            params.append(int(filters["leg"]))
        if filters.get("date_from"):
            where.append("t.date >= CAST(? AS TIMESTAMP)")
            params.append(filters["date_from"])
        if filters.get("date_to"):
            where.append("t.date < CAST(? AS TIMESTAMP) + INTERVAL 1 DAY")
            params.append(filters["date_to"])
        return " AND ".join(where) or "TRUE", params

    def members(self, name: str, house: str | None = None, leg: int | None = None) -> pd.DataFrame:
        """Members whose name contains all the words, with their groups and families."""
        cond, params = self._words("t.name", name)
        where, p2 = self._where(house=house, leg=leg)
        return self.q(f"""
            SELECT t.member_id, t.name, t.house, t.leg, t.term_start, t.term_end,
                   string_agg(DISTINCT g.acronym, ', ') AS groups, string_agg(DISTINCT g.family, ', ') AS families
            FROM members t
            LEFT JOIN group_memberships gm ON gm.house = t.house AND gm.leg = t.leg AND gm.member_id = t.member_id
            LEFT JOIN groups g ON g.house = gm.house AND g.leg = gm.leg AND g.group_id = gm.group_id
            WHERE {cond} AND {where}
            GROUP BY ALL ORDER BY t.leg, t.house, t.name""", params + p2)

    def bills(self, text: str, house: str | None = None, leg: int | None = None, became_law: bool = False) -> pd.DataFrame:
        """Bills whose title or short title contains all the words."""
        cond, params = self._words("coalesce(t.short_title, '') || ' ' || t.title", text)
        where, p2 = self._where(house=house, leg=leg)
        law = "AND t.law_number IS NOT NULL" if became_law else ""
        return self.q(f"""
            SELECT t.house, t.leg, t.bill_id, t.number, t.kind, t.short_title, t.title, t.presented_on, t.status,
                   t.law_number, t.law_date
            FROM bills t WHERE {cond} AND {where} {law}
            ORDER BY t.presented_on DESC LIMIT {MAX_ROWS}""", params + p2)

    def rollcalls(self, text: str | None = None, house: str | None = None, leg: int | None = None,
                  date_from: str | None = None, date_to: str | None = None, bill_id: str | None = None,
                  motion_id: str | None = None, final: bool = False, confidence: bool = False,
                  limit: int = 100) -> pd.DataFrame:
        """Roll calls by words of their title, by bill or motion, by date; final votes or confidence votes only.
        The words are looked for in the roll call's title and description and in the titles of the bills
        and motions it is linked to (Senate final votes are titled only "Votazione finale")."""
        cond, params = self._words("t.title || ' ' || coalesce(t.description, '')", text, start=True)
        if text:
            cb, pb = self._words("coalesce(b.short_title, '') || ' ' || b.title", text, start=True)
            cm, pm = self._words("m.title", text, start=True)
            cond = (f"(({cond}) OR t.rollcall_id IN (SELECT rb.rollcall_id FROM rollcall_bills rb JOIN bills b "
                    f"ON b.house = rb.house AND b.bill_id = rb.bill_id WHERE rb.house = t.house AND {cb}) "
                    f"OR t.rollcall_id IN (SELECT rm.rollcall_id FROM rollcall_motions rm JOIN motions m "
                    f"ON m.house = rm.house AND m.motion_id = rm.motion_id WHERE rm.house = t.house AND {cm}))")
            params = params + pb + pm
        where, p2 = self._where(house=house, leg=leg, date_from=date_from, date_to=date_to)
        extra, p3 = [], []
        if bill_id:
            extra.append("t.rollcall_id IN (SELECT rollcall_id FROM rollcall_bills WHERE bill_id = ?)")
            p3.append(bill_id)
        if motion_id:
            extra.append("t.rollcall_id IN (SELECT rollcall_id FROM rollcall_motions WHERE motion_id = ?)")
            p3.append(motion_id)
        if final:
            extra.append("t.is_final")
        if confidence:
            extra.append("t.is_confidence")
        extra_sql = " AND ".join(extra) or "TRUE"
        return self.q(f"""
            SELECT t.house, t.leg, t.rollcall_id, t.date, t.title, t.subject_type, t.approved, t.yes, t.no, t.abstain,
                   t.is_final, t.is_confidence, t.confidence_on_rejection
            FROM rollcalls t WHERE {cond} AND {where} AND {extra_sql}
            ORDER BY t.date DESC, t.rollcall_id LIMIT {int(limit)}""", params + p2 + p3)

    # ------------------------------------------------------------ how they voted

    def families(self, rollcall_ids: list[str], house: str | None = None) -> pd.DataFrame:
        """How each party family voted on these roll calls: one row per roll call, one column per
        family with its position and cohesion, e.g. "yes (98%)"."""
        if not rollcall_ids:
            return pd.DataFrame()
        where, params = self._where(house=house)
        p = self.q(f"""
            SELECT t.house, t.rollcall_id, t.family, t.position, t.voters, t.cohesion
            FROM family_positions t WHERE t.rollcall_id IN ({', '.join('?' * len(rollcall_ids))}) AND {where}""",
                   list(rollcall_ids) + params)
        if p.empty:
            return p
        p["vote"] = p["position"] + " (" + (100 * p["cohesion"]).round().astype(int).astype(str) + "%, " \
            + p["voters"].astype(str) + ")"
        wide = p.pivot_table(index=["house", "rollcall_id"], columns="family", values="vote", aggfunc="first")
        wide = wide.reindex(columns=[f for f in FAMILY_ORDER if f in wide.columns]).reset_index()
        info = self.rollcalls_by_id(rollcall_ids)
        return info.merge(wide, on=["house", "rollcall_id"], how="right")

    def rollcalls_by_id(self, rollcall_ids: list[str]) -> pd.DataFrame:
        return self.q(f"""
            SELECT house, leg, rollcall_id, date, title, approved, yes, no, abstain, is_confidence,
                   confidence_on_rejection
            FROM rollcalls WHERE rollcall_id IN ({', '.join('?' * len(rollcall_ids))})""", list(rollcall_ids))

    def member(self, member_id: str, rollcall_ids: list[str] | None = None, text: str | None = None,
               limit: int = 200) -> pd.DataFrame:
        """How one member voted: on given roll calls, or on roll calls whose title has the words,
        with the position of the member's family on the same roll call."""
        house, leg = self.q("SELECT house, leg FROM members WHERE member_id = ? LIMIT 1", [member_id]).iloc[0]
        cond, params = self._words("r.title", text)
        ids = ""
        if rollcall_ids:
            ids = f"AND v.rollcall_id IN ({', '.join('?' * len(rollcall_ids))})"
            params = params + list(rollcall_ids)
        return self.q(f"""
            SELECT v.rollcall_id, r.date, r.title, v.choice, g.acronym AS "group", g.family,
                   fp.position AS family_position, r.approved
            FROM votes v
            JOIN rollcalls r ON r.house = v.house AND r.rollcall_id = v.rollcall_id
            LEFT JOIN groups g ON g.house = v.house AND g.leg = v.leg AND g.group_id = v.group_id
            LEFT JOIN family_positions fp ON fp.house = v.house AND fp.rollcall_id = v.rollcall_id AND fp.family = g.family
            WHERE v.house = ? AND v.leg = ? AND v.member_id = ? AND {cond} {ids}
            QUALIFY row_number() OVER (PARTITION BY v.rollcall_id ORDER BY g.start DESC NULLS LAST) = 1
            ORDER BY r.date DESC, v.rollcall_id LIMIT {int(limit)}""", [house, int(leg), member_id] + params)

    def rebels(self, rollcall_id: str) -> pd.DataFrame:
        """Members who voted yes, no or abstain against the position of their family."""
        return self.q("""
            WITH r AS (SELECT house, leg FROM rollcalls WHERE rollcall_id = ? LIMIT 1)
            SELECT m.name, m.member_id, g.acronym AS "group", g.family, v.choice, fp.position AS family_position
            FROM votes v JOIN r ON v.house = r.house AND v.leg = r.leg
            JOIN members m ON m.house = v.house AND m.leg = v.leg AND m.member_id = v.member_id
            JOIN groups g ON g.house = v.house AND g.leg = v.leg AND g.group_id = v.group_id
            JOIN family_positions fp ON fp.house = v.house AND fp.rollcall_id = v.rollcall_id AND fp.family = g.family
            WHERE v.rollcall_id = ? AND v.choice IN ('yes', 'no', 'abstain') AND fp.position IN ('yes', 'no', 'abstain')
              AND v.choice <> fp.position
            QUALIFY row_number() OVER (PARTITION BY v.member_id ORDER BY g.start DESC NULLS LAST) = 1
            ORDER BY g.family, m.name""", [rollcall_id, rollcall_id])

    def confidence(self, house: str | None = None, leg: int | None = None, government: str | None = None) -> pd.DataFrame:
        """For each government and family: confidence votes, how many the family supported, and
        its yes / no / abstain."""
        where, params = self._where(house=house, leg=leg)
        cond, p2 = self._words("gv.name", government)
        return self.q(f"""
            SELECT t.house, gv.name AS government, t.family, count(*) AS confidence_votes,
                   sum(t.supports::INT) AS supported, round(avg(t.supports::INT), 2) AS share_supported,
                   sum(t.yes) AS yes, sum(t.no) AS no, sum(t.abstain) AS abstain,
                   min(t.date) AS first, max(t.date) AS last
            FROM confidence_support t JOIN governments gv USING (government_id)
            WHERE {where} AND {cond}
            GROUP BY ALL ORDER BY min(gv.start), t.house, share_supported DESC""", params + p2)

    def agreement(self, family: str, other: str | None = None, house: str | None = None,
                  period_type: str = "government", contested: bool = True) -> pd.DataFrame:
        """How often a family voted like the others, by government (or by year). Family ids are
        lowercase (pd, m5s, fi...): see reference/party_families.csv."""
        family, other = family.strip().lower(), other.strip().lower() if other else None
        col ="agree_contested" if contested else "agree"
        n = "n_contested" if contested else "n_rollcalls"
        params = [family, family]
        cond = ""
        if other:
            cond = "AND ? IN (family_a, family_b)"
            params.append(other)
        if house:
            cond += " AND house = ?"
            params.append(house)
        return self.q(f"""
            SELECT house, period, CASE WHEN family_a = ? THEN family_b ELSE family_a END AS other_family,
                   round({col}, 3) AS agree, {n} AS rollcalls
            FROM family_agreement
            WHERE ? IN (family_a, family_b) AND period_type = '{'government' if period_type == 'government' else 'year'}'
                  {cond}
            ORDER BY house, period, agree DESC""", params)

    def issue(self, issue: str, house: str | None = None, leg: int | None = None, contested: bool = False,
              headline: bool = True) -> pd.DataFrame:
        """Share of each family's documents on the pro side of an issue (see docs/analysis.md, section 5),
        by legislature. issue is an issue_id or words of its name."""
        found = self.q("SELECT issue_id, name, pro, contra FROM issues WHERE issue_id = ? OR norm(name) LIKE "
                       "'%' || norm(?) || '%'", [issue, issue])
        if found.empty:
            raise ValueError(f"no issue matches {issue!r}: see reference/issues.csv")
        where, params = self._where(house=house, leg=leg)
        out = self.q(f"""
            SELECT t.issue, t.house, t.leg, t.family, round(sum(t.pro_side::INT * t.weight) / sum(t.weight), 3) AS pro_share,
                   round(sum(t.weight), 1) AS documents
            FROM issue_positions t
            WHERE t.issue IN ({', '.join('?' * len(found))}) AND {where}
                  {'AND t.headline' if headline else ''} {'AND t.contested' if contested else ''}
            GROUP BY ALL ORDER BY t.issue, t.house, t.leg, pro_share DESC""", found["issue_id"].tolist() + params)
        return found.merge(out, left_on="issue_id", right_on="issue").drop(columns="issue")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("members", "bills", "rollcalls"):
        s = sub.add_parser(name)
        s.add_argument("text", nargs="?" if name == "rollcalls" else None)
        s.add_argument("--house", choices=["chamber", "senate"])
        s.add_argument("--leg", type=int)
        if name == "rollcalls":
            s.add_argument("--from", dest="date_from")
            s.add_argument("--to", dest="date_to")
            s.add_argument("--bill")
            s.add_argument("--motion")
            s.add_argument("--final", action="store_true")
            s.add_argument("--confidence", action="store_true")
    s = sub.add_parser("families")
    s.add_argument("rollcall_ids", nargs="+")
    s = sub.add_parser("member")
    s.add_argument("member_id")
    s.add_argument("--text")
    s.add_argument("--rollcalls", nargs="+")
    s = sub.add_parser("rebels")
    s.add_argument("rollcall_id")
    s = sub.add_parser("confidence")
    s.add_argument("--house", choices=["chamber", "senate"])
    s.add_argument("--leg", type=int)
    s.add_argument("--government")
    s = sub.add_parser("agreement")
    s.add_argument("family")
    s.add_argument("--other")
    s.add_argument("--house", choices=["chamber", "senate"])
    s.add_argument("--by-year", action="store_true")
    s.add_argument("--all", action="store_true", help="all roll calls, not only contested ones")
    s = sub.add_parser("issue")
    s.add_argument("issue")
    s.add_argument("--house", choices=["chamber", "senate"])
    s.add_argument("--leg", type=int)
    s.add_argument("--contested", action="store_true")
    s = sub.add_parser("sql")
    s.add_argument("query")
    sub.add_parser("schema")
    a = p.parse_args()

    v = Votes()
    if a.cmd == "schema":
        print(v.schema())
        return
    if a.cmd == "members":
        df = v.members(a.text, a.house, a.leg)
    elif a.cmd == "bills":
        df = v.bills(a.text, a.house, a.leg)
    elif a.cmd == "rollcalls":
        df = v.rollcalls(a.text, a.house, a.leg, a.date_from, a.date_to, a.bill, a.motion, a.final, a.confidence)
    elif a.cmd == "families":
        df = v.families(a.rollcall_ids)
    elif a.cmd == "member":
        df = v.member(a.member_id, a.rollcalls, a.text)
    elif a.cmd == "rebels":
        df = v.rebels(a.rollcall_id)
    elif a.cmd == "confidence":
        df = v.confidence(a.house, a.leg, a.government)
    elif a.cmd == "agreement":
        df = v.agreement(a.family, a.other, a.house, "year" if a.by_year else "government", not a.all)
    elif a.cmd == "issue":
        df = v.issue(a.issue, a.house, a.leg, a.contested)
    else:
        df = v.sql(a.query)
    with pd.option_context("display.max_rows", 200, "display.max_columns", 30, "display.width", 250,
                           "display.max_colwidth", 70):
        print(df.to_string(index=False) if len(df) else "(no rows)")


if __name__ == "__main__":
    main()
