"""Draw one roll call as a hemicycle: one dot per member, coloured by how they voted.

Usage:
    python -m parliament.rag.hemicycle ROLLCALL_ID [--house chamber|senate] [--out file.html]

Writes a standalone HTML page (default data/charts/<house>_<rollcall_id>.html) with the
hemicycle, a legend with the counts, a table by group and notes on the data.

The seats are not the real seats of the chamber: the number of dots is the number of members
recorded for that roll call (so it follows the changes during a legislature: resignations,
replacements, senators for life), and the dots are laid out on concentric rows. Groups are
ordered from left to right by party family (FAMILY_ORDER below, our choice: see
docs/analysis.md) and within a group by vote, so each group is a wedge.

The official totals of the roll call (yes, no, abstain) are compared with the counts from the
individual votes: when they differ the page says so, rather than hiding it.
"""

import argparse
import html
import math
from pathlib import Path

import pandas as pd

from parliament.rag.votes import Votes, FAMILY_ORDER

CHARTS = Path(__file__).resolve().parents[2] / "data" / "charts"

# left to right; the mixed group and members without a group at the right end, apart
SEAT_ORDER = [f for f in FAMILY_ORDER if f != "mixed"] + ["mixed", "none"]

# raw choice -> category shown; the categories in the order they fill each group's wedge
CATEGORY = {"yes": "yes", "no": "no", "abstain": "abstain", "voted_secret": "voted",
            "present_not_voting": "present", "requester_not_voting": "present",
            "not_voting": "away", "absent": "away", "on_leave": "on_leave"}
CATEGORIES = {  # category: (label, css class)
    "yes": ("Sì", "yes"),
    "no": ("No", "no"),
    "abstain": ("Astenuti", "abs"),
    "voted": ("Votanti (voto segreto)", "voted"),
    "present": ("Presenti non votanti", "present"),
    "on_leave": ("In missione", "leave"),
    "away": ("Non hanno votato / assenti", "away"),
}
HOUSE = {"chamber": "Camera", "senate": "Senato"}
NO_GROUP = "Senza gruppo"
# the words of the page, in Italian (default) and English
WORDS = {
    "it": {"cat": {c: label for c, (label, _) in CATEGORIES.items()}, "house": HOUSE, "no_group": NO_GROUP,
           "approved": "approvata", "rejected": "respinta", "confidence": "Fiducia", "final": "Voto finale",
           "rollcall": "Votazione", "leg": "legislatura", "group": "Gruppo", "family": "Famiglia", "total": "Totale",
           "aria": "Emiciclo: un punto per parlamentare", "title": "Emiciclo",
           "diff": "I totali ufficiali non coincidono con i voti nominativi: {d}.",
           "diff_item": "{c} {o} ufficiali, {n} nei voti nominativi",
           "rejection": "Fiducia posta sulla reiezione di un testo: qui votare no significa sostenere il governo.",
           "secret": "Voto segreto: si sa chi ha votato, non come.",
           "none": "{n} membri senza gruppo (per esempio senatori a vita).",
           "seats": "{n} membri registrati per questa votazione: il numero cambia nella legislatura (dimissioni, "
                    "subentri, senatori a vita). I posti non sono quelli reali dell'aula."},
    "en": {"cat": {"yes": "Yes", "no": "No", "abstain": "Abstained", "voted": "Voted (secret ballot)",
                   "present": "Present, not voting", "on_leave": "On official leave", "away": "Did not vote / absent"},
           "house": {"chamber": "Chamber of Deputies", "senate": "Senate"}, "no_group": "No group",
           "approved": "passed", "rejected": "rejected", "confidence": "Confidence vote", "final": "Final vote",
           "rollcall": "Roll call", "leg": "legislature", "group": "Group", "family": "Family", "total": "Total",
           "aria": "Hemicycle: one dot per member", "title": "Hemicycle",
           "diff": "The official totals differ from the individual votes: {d}.",
           "diff_item": "{c} {o} official, {n} in the individual votes",
           "rejection": "Confidence asked on rejecting a text: here voting no means supporting the government.",
           "secret": "Secret ballot: who voted is known, not how.",
           "none": "{n} members without a group (senators for life, for example).",
           "seats": "{n} members recorded for this roll call: the number changes during a legislature (resignations, "
                    "replacements, senators for life). The seats are not the real ones of the chamber."},
}


# ------------------------------------------------------------------ data

def load(v: Votes, rollcall_id: str, house: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """The roll call and one row per member recorded for it, with name, group and family."""
    where = "rollcall_id = ?" + (" AND house = ?" if house else "")
    rc = v.q(f"SELECT * FROM rollcalls WHERE {where}", [rollcall_id] + ([house] if house else []))
    if rc.empty:
        raise ValueError(f"no roll call {rollcall_id!r}")
    if len(rc) > 1:
        raise ValueError(f"{rollcall_id!r} exists in both houses: pass house")
    rc = rc.iloc[0]
    members = v.q("""
        WITH g AS (
            SELECT group_id, acronym, family FROM groups
            WHERE house = $house AND leg = $leg
            QUALIFY row_number() OVER (PARTITION BY group_id ORDER BY
                ($date BETWEEN coalesce(start, $date) AND coalesce("end", $date)) DESC, start DESC) = 1),
        m AS (SELECT member_id, any_value(name) AS name FROM members
              WHERE house = $house AND leg = $leg GROUP BY member_id)
        SELECT v.member_id, v.choice, v.group_id, m.name, g.acronym, g.family
        FROM votes v LEFT JOIN m USING (member_id) LEFT JOIN g USING (group_id)
        WHERE v.house = $house AND v.leg = $leg AND v.rollcall_id = $id""",
        {"house": rc["house"], "leg": int(rc["leg"]), "date": rc["date"], "id": rollcall_id})
    members["category"] = members["choice"].map(CATEGORY).fillna("away")
    members["family"] = members["family"].fillna("none")
    members["acronym"] = members["acronym"].fillna(NO_GROUP)
    members["name"] = members["name"].fillna(members["member_id"])
    return rc, members


def order(members: pd.DataFrame) -> pd.DataFrame:
    """Members in seat order: family left to right, then group (largest first), then vote."""
    fam = {f: i for i, f in enumerate(SEAT_ORDER)}
    cat = {c: i for i, c in enumerate(CATEGORIES)}
    size = members.groupby("acronym")["member_id"].transform("size")
    m = members.assign(_f=members["family"].map(fam).fillna(len(SEAT_ORDER) - 2),  # unknown family: before mixed
                       _s=-size, _c=members["category"].map(cat))
    return m.sort_values(["_f", "_s", "acronym", "_c", "name"]).drop(columns=["_f", "_s", "_c"]).reset_index(drop=True)


# ------------------------------------------------------------------ layout

def seats(n: int, inner: float = 0.4) -> tuple[list[tuple[float, float, float]], float]:
    """n seats on concentric half rings of radius inner..1, as (angle, radius) sorted from left
    to right, and the dot radius. Rows get seats in proportion to their length, so the spacing
    is about the same everywhere; the number of rows grows with n."""
    rows = 2
    while 3.67 * rows * (rows - 1) * (1 - inner) / 0.6 < n:  # about pi * mean radius * rows / gap
        rows += 1
    radii = [inner + i * (1 - inner) / (rows - 1) for i in range(rows)]
    raw = [n * r / sum(radii) for r in radii]
    k = [int(x) for x in raw]
    for i in sorted(range(rows), key=lambda i: raw[i] - k[i], reverse=True)[: n - sum(k)]:
        k[i] += 1
    out = []
    for r, ki in zip(radii, k):
        for j in range(ki):
            out.append((math.pi * (1 - j / (ki - 1)) if ki > 1 else math.pi / 2, r, 0))
    out.sort(key=lambda s: (-round(s[0], 9), s[1]))
    gap = min((1 - inner) / (rows - 1), math.pi * inner / max(k[0] - 1, 1))
    return [(a, r, i) for i, (a, r, _) in enumerate(out)], 0.42 * gap


# ------------------------------------------------------------------ drawing

def svg(members: pd.DataFrame, width: int = 760, lang: str = "it") -> str:
    w_ = WORDS[lang]
    m = order(members)
    m["acronym"] = m["acronym"].replace(NO_GROUP, w_["no_group"])
    pos, dot = seats(len(m))
    w, h, pad = width, width * 0.5, width * 0.18  # side room for the group labels
    R = (w - 2 * pad) / 2
    cx, cy = w / 2, h - 12

    def xy(a, r):
        return cx + R * r * math.cos(a), cy - R * r * math.sin(a)

    parts = []
    for (a, r, _), row in zip(pos, m.itertuples()):
        x, y = xy(a, r)
        label, cls = w_["cat"][row.category], CATEGORIES[row.category][1]
        tip = html.escape(f"{row.name} · {row.acronym} · {label} ({row.choice})")
        parts.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{R * dot:.2f}"><title>{tip}</title></circle>')

    # a thin line and a label at the edge of each group's wedge
    m["angle"] = [a for a, _, _ in pos]
    groups = m.groupby("acronym", sort=False)["angle"].agg(["max", "min", "size"])
    lines, labels = [], []
    for i, (acr, g) in enumerate(groups.iterrows()):
        if i:
            a = (g["max"] + prev) / 2
            (x0, y0), (x1, y1) = xy(a, 0.4 - dot * 1.5), xy(a, 1 + dot * 1.5)
            lines.append(f'<line class="sep" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}"/>')
        prev = g["min"]
        if g["size"] / len(m) >= 0.025:
            a = (g["max"] + g["min"]) / 2
            x, y = xy(a, 1 + dot * 1.5 + 0.05)
            anchor = "end" if a > math.pi * 0.6 else "start" if a < math.pi * 0.4 else "middle"
            labels.append(f'<text class="grp" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">'
                          f'{html.escape(acr)} <tspan class="n">{int(g["size"])}</tspan></text>')
    return (f'<svg viewBox="0 0 {w} {h:.0f}" role="img" aria-label="{w_["aria"]}">'
            + "".join(lines) + "".join(parts) + "".join(labels) + "</svg>")


def table(members: pd.DataFrame, lang: str = "it") -> str:
    w_ = WORDS[lang]
    m = order(members)
    m["acronym"] = m["acronym"].replace(NO_GROUP, w_["no_group"])
    t = (m.groupby(["acronym", "family"], sort=False)["category"].value_counts().unstack(fill_value=0)
         .reindex(columns=list(CATEGORIES), fill_value=0))
    t = t.loc[:, (t.sum() > 0) | t.columns.isin(["yes", "no", "abstain"])]
    head = "".join(f"<th>{w_['cat'][c]}</th>" for c in t.columns)
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td class='fam'>{html.escape(f)}</td>"
                   + "".join(f"<td>{n}</td>" for n in r) + f"<td>{sum(r)}</td></tr>"
                   for (a, f), r in zip(t.index, t.values.tolist()))
    tot = "".join(f"<td>{n}</td>" for n in t.sum()) + f"<td>{int(t.values.sum())}</td>"
    return (f"<table><thead><tr><th>{w_['group']}</th><th>{w_['family']}</th>{head}<th>{w_['total']}</th></tr></thead>"
            f"<tbody>{rows}</tbody><tfoot><tr><td>{w_['total']}</td><td></td>{tot}</tr></tfoot></table>")


def notes(rc: pd.Series, members: pd.DataFrame, lang: str = "it") -> list[str]:
    w_ = WORDS[lang]
    out = []
    counted = members["category"].value_counts()
    diffs = [w_["diff_item"].format(c=w_["cat"][c].lower(), o=int(rc[c]), n=int(counted.get(c, 0)))
             for c in ("yes", "no", "abstain") if pd.notna(rc.get(c)) and int(rc[c]) != int(counted.get(c, 0))]
    if diffs:
        out.append(w_["diff"].format(d="; ".join(diffs)))
    if rc.get("confidence_on_rejection"):
        out.append(w_["rejection"])
    if rc.get("is_secret"):
        out.append(w_["secret"])
    if (members["family"] == "none").any():
        out.append(w_["none"].format(n=int((members["family"] == "none").sum())))
    out.append(w_["seats"].format(n=len(members)))
    return out


CSS = """
:root { --bg:#fcfcfb; --ink:#1f1f1e; --muted:#6b6b68; --line:#d8d8d4;
  --yes:#009E73; --no:#D55E00; --abs:#5B6CC9; --voted:#4a4a48; --present:#9a9a96; --leave:#cfcfca; --away:#c4c4bf; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#1a1a19; --ink:#ececea; --muted:#a3a39f;
  --line:#3a3a38; --yes:#21A67C; --no:#E06A2A; --abs:#7383E0; --voted:#d0d0cc; --present:#7d7d79; --leave:#4a4a47; --away:#5c5c59; } }
body { background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, sans-serif; margin:0; padding:24px 16px; }
main { max-width:820px; margin:0 auto; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 16px; }
svg { width:100%; height:auto; display:block; }
circle.yes { fill:var(--yes); } circle.no { fill:var(--no); } circle.abs { fill:var(--abs); }
circle.voted { fill:var(--voted); } circle.present { fill:var(--present); } circle.leave { fill:var(--leave); }
circle.away { fill:none; stroke:var(--away); stroke-width:1.2; }
circle:hover { stroke:var(--ink); stroke-width:2; }
line.sep { stroke:var(--line); stroke-width:1; }
text.grp { font-size:12px; fill:var(--ink); } text.grp .n { fill:var(--muted); }
.legend { display:flex; flex-wrap:wrap; gap:6px 18px; margin:8px 0 18px; padding:0; list-style:none; }
.legend li { display:flex; align-items:center; gap:6px; } .legend b { font-variant-numeric:tabular-nums; }
.legend svg { width:12px; height:12px; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:4px 8px; border-bottom:1px solid var(--line); text-align:right; }
th:first-child, td:first-child, td.fam, th:nth-child(2) { text-align:left; } td.fam { color:var(--muted); }
tfoot td { font-weight:600; } .notes { color:var(--muted); font-size:13px; padding-left:18px; }
.wrap { overflow-x:auto; }
"""


def page(rc: pd.Series, members: pd.DataFrame, lang: str = "it") -> str:
    """The whole page; lang "it" (default) or "en" for its words (titles of the votes stay as recorded)."""
    w_ = WORDS[lang]
    counted = members["category"].value_counts()
    legend = "".join(
        f'<li><svg viewBox="0 0 12 12"><circle class="{cls}" cx="6" cy="6" r="5"/></svg>{w_["cat"][c]} <b>{counted[c]}</b></li>'
        for c, (_, cls) in CATEGORIES.items() if counted.get(c, 0))
    outcome = {True: w_["approved"], False: w_["rejected"]}.get(rc.get("approved"), "")
    kind = w_["confidence"] if rc.get("is_confidence") else w_["final"] if rc.get("is_final") else w_["rollcall"]
    # the Chamber has a short title ("Votazione finale PDL n.3785") and the subject in the
    # description; the Senate has the subject in the title: show the longer, then the shorter
    texts = sorted({str(t) for t in (rc.get("title"), rc.get("description")) if isinstance(t, str) and t.strip()},
                   key=len, reverse=True)
    title = texts[0] if texts else ""
    sub = (f"{w_['house'][rc['house']]}, {pd.Timestamp(rc['date']):%d/%m/%Y}, {w_['leg']} {int(rc['leg'])} · "
           f"{kind} {outcome} · " + (f"{texts[1]} · " if len(texts) > 1 else "") + str(rc["rollcall_id"]))
    return f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{w_['title']} {html.escape(str(rc['rollcall_id']))}</title>
<style>{CSS}</style></head><body><main>
<h1>{html.escape(title[:220])}{'…' if len(title) > 220 else ''}</h1><p class="sub">{html.escape(sub)}</p>
{svg(members, lang=lang)}
<ul class="legend">{legend}</ul>
<div class="wrap">{table(members, lang)}</div>
<ul class="notes">{''.join(f'<li>{html.escape(n)}</li>' for n in notes(rc, members, lang))}</ul>
</main></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rollcall_id")
    p.add_argument("--house", choices=["chamber", "senate"])
    p.add_argument("--out", type=Path)
    p.add_argument("--lang", choices=["it", "en"], default="it")
    a = p.parse_args()
    rc, members = load(Votes(), a.rollcall_id, a.house)
    out = a.out or CHARTS / f"{rc['house']}_{a.rollcall_id}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(rc, members, a.lang), encoding="utf-8")
    print(f"{len(members)} members -> {out}")


if __name__ == "__main__":
    main()
