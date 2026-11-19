"""Motions and resolutions voted in the Assembly of both houses, and their texts.

Usage (after parliament.clean and parliament.download_motions):
    python -m parliament.motions

Writes to data/clean/:
    motions.parquet           one row per document (motion, resolution, or order of the day on motions)
        house, leg, motion_id, kind, number, sitting_id, date, signer, outcome, title, premise, commitments
    rollcall_motions.parquet  one row per roll call on a document
        house, rollcall_id, motion_id, part (whole, premise, part, amendment)

Chamber: roll calls are linked to their act by the open data (rif_aic). The text comes from the
PDF of the act (data/raw/chamber/leg<N>/motions/), which holds the co-signers, the steps of the
procedure and then the text ("TESTO ATTO"): a premise ("La Camera, premesso che: ...") and the
operative part, which starts at "impegna il Governo". When the text was amended, only the last
version is kept.

Senate: the title of each roll call names the document and usually its subject (e.g. "Mozione
n. 76, Boccia e altri, (prem.) su situazione Medio Oriente..."). A document is identified by its
sitting and number, since the numbers of resolution proposals restart in every debate. Its title
is the longest title of its roll calls. senato.it answers scripts with a bot challenge, so the
texts cannot be downloaded; the texts of the motions on flagship issues were read from pages
opened by hand in a browser and saved as data/raw/senate/motions/leg<N>_1-<number>.txt (see
docs/data.md). When such a file exists it gives the signers, premise and commitments; otherwise
the motion rests on its title. Resolutions are printed in the Allegato A of the sitting report,
saved the same way as data/raw/senate/resolutions/res_leg<N>_s<sitting>.txt: each proposal starts
with its number ("(6-00043) n. 1 (12 febbraio 2019)"), then the signers, the outcome and the text.
When a proposal was rewritten ("testo 2"), the last version is kept.

`part` tells what was voted: the whole text, only the premise, a part of it (some commitments, or
all but some), or an amendment to it. Many motions are voted by parts.
Needs pdftotext (poppler-utils).
"""

import logging
import re
import subprocess
from pathlib import Path

import pandas as pd

from parliament.download import DATA_DIR

log = logging.getLogger("motions")

CLEAN_DIR = DATA_DIR.parent / "clean"
KINDS = {"1": "motion", "6": "resolution"}
PAGE_NOISE = re.compile(r"^(Stampato il|Pagina \d+ di \d+|(MOZIONE|RISOLUZIONE IN ASSEMBLEA) \d/\d+ CAMERA)\s*$")
OUTCOMES = ["APPROVATO", "RESPINTO", "ACCOLTO", "RITIRATO", "DECADUTO", "ASSORBITO", "PRECLUSO"]
OPERATIVE = re.compile(r"(impegna|impegnano|chiede al|invita il) (il )?Governo|^La Camera,? (autorizza|delibera|"
                       r"non autorizza|approva)", re.IGNORECASE)

AMENDMENT = r"emendament|\bEm\.|\bEmend"
PREMISE = r"premess|\bprem\b|\bprem\."
OPERATIVE_PART = r"dispositiv|\bdisp\b|\bdisp\.|impegn"
PART = (r"limitatamente|capovers|lettera|lett\.|ad eccezione|tranne|scheda|paragraf|per le parti|punt[oi]\b|"
        r"parte restante|restante parte|\(prem|\(disp|dispositivo n|nn\.")

SENATE_TEXTS = DATA_DIR / "senate" / "motions"
SENATE_RESOLUTIONS = DATA_DIR / "senate" / "resolutions"
RESOLUTION_HEAD = re.compile(r"^\((6-\d{5,6})\)\s*(.*)$", re.MULTILINE)
# a heading in capitals (next debate, amendments, orders of the day) closes the last proposal
SECTION = re.compile(r"^[A-ZÀÈÉÌÒÙ'’ ,.\d()-]{20,}$", re.MULTILINE)
SENATE_OPERATIVE = re.compile(r"^\s*(esprime (?:la propria )?sfiducia|si impegna|impegna|impegnano|invita il Governo|chiede al Governo|delibera)\b",
                              re.IGNORECASE | re.MULTILINE)
SENATE_HEADER = re.compile(r"^(url:|Atto n\.|Pubblicato|Esame|Riformulat|Ritirat|Decadut|Trasformat)", re.IGNORECASE)
SENATE_ODG = re.compile(r"(?:Ordine del giorno|ODG)\s*(G\d+)", re.IGNORECASE)
SENATE_MOTION = re.compile(r"Mozion[ei]\s*(?:n\.\s*)?(?:1-0*)?(\d+)", re.IGNORECASE)
SENATE_RESOLUTION = re.compile(r"(?:risoluz\w*|ris\.)\s*(?:\(6-\d+\)\s*)?(?:nn?\.\s*)?(\d+)", re.IGNORECASE)


# --- Chamber ---------------------------------------------------------------------------------

def pdf_text(path: Path) -> str:
    out = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if not PAGE_NOISE.match(l.strip())]
    return "\n".join(lines)


def parse(text: str) -> dict:
    head, _, body = text.partition("TESTO ATTO")
    signer = re.search(r"presentata da (.+?) il (\d{2}/\d{2}/\d{4})", head)
    steps = re.findall(r"^(" + "|".join(OUTCOMES) + r") IL (\d{2}/\d{2}/\d{4})", head, re.MULTILINE)
    # An amended text is printed after the original, introduced again by "La Camera,"
    versions = re.split(r"\n(?=La Camera,\s*\n)", body)
    last = versions[-1] if len(versions) > 1 else body
    last = re.sub(r"\s*\n\s*", " ", last).strip()
    last = last[last.find("La Camera"):] if "La Camera" in last else last
    match = OPERATIVE.search(last)
    premise, commitments = (last[:match.start()], last[match.start():]) if match else (last, "")
    premise = re.sub(r"^.*?La Camera,?\s*", "", premise)
    return {
        "signer": signer.group(1).strip() if signer else None,
        "outcome": steps[-1][0].lower() if steps else None,
        "premise": premise.strip(),
        "commitments": commitments.strip(),
    }


def chamber_part(description: pd.Series) -> pd.Series:
    d = description.fillna("")
    part = pd.Series("whole", index=d.index)
    part[d.str.contains(PART, case=False)] = "part"
    part[d.str.contains(PREMISE, case=False) & ~d.str.contains(OPERATIVE_PART, case=False)] = "premise"
    part[d.str.contains(AMENDMENT, case=False)] = "amendment"
    return part


def chamber_motions(rollcalls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    links = pd.concat([pd.read_parquet(p) for p in sorted((DATA_DIR / "chamber").glob("leg*/rollcall_motions.parquet"))])
    links = links[links["motion_id"].str.match(r"aic[16]_\d{5}_\d+$")]
    rc = rollcalls[rollcalls["house"] == "chamber"]
    links = links.merge(rc[["rollcall_id", "leg", "date", "sitting_id", "description"]], on="rollcall_id")
    links["part"] = chamber_part(links["description"])

    first = links.sort_values("date").drop_duplicates("motion_id")
    rows = []
    for d in first.itertuples():
        kind, number = re.match(r"aic(\d)_(\d{5})_", d.motion_id).groups()
        path = DATA_DIR / "chamber" / f"leg{d.leg}" / "motions" / f"{kind}_{number}.pdf"
        text = parse(pdf_text(path)) if path.exists() else {}
        rows.append({"house": "chamber", "leg": d.leg, "motion_id": d.motion_id, "kind": KINDS[kind],
                     "number": f"{kind}/{number}", "sitting_id": d.sitting_id, "date": d.date,
                     "title": d.motion_title, **text})
    motions = pd.DataFrame(rows)
    missing = motions["commitments"].isna().sum()
    if missing:
        log.warning("chamber: %d documents have no PDF yet", missing)
    return motions, links.assign(house="chamber")[["house", "rollcall_id", "motion_id", "part"]]


# --- Senate ----------------------------------------------------------------------------------

def senate_document(title: str) -> tuple[str, str] | None:
    """(kind, number) of the document a Senate roll call is about, or None."""
    if m := SENATE_ODG.search(title):
        return "order_of_the_day", m.group(1)
    if m := SENATE_RESOLUTION.search(title):
        return "resolution", m.group(1)
    if m := SENATE_MOTION.search(title):
        return "motion", m.group(1)
    if re.search(r"sfiducia", title, re.IGNORECASE) and re.search(r"mozion", title, re.IGNORECASE):
        return "motion", "no_confidence"
    if re.search(r"risoluzione|mozione", title, re.IGNORECASE):
        return ("resolution" if re.search("risoluz", title, re.IGNORECASE) else "motion"), "text"
    return None


def senate_text(path: Path) -> dict:
    """Signers, premise and commitments of a Senate motion saved from its page on senato.it."""
    text = path.read_text(encoding="utf-8")
    if "\nsigners: " in text[:3000]:  # short format: header lines, then the operative part only
        fields = dict(re.findall(r"^(signer|signers): (.*)$", text, re.MULTILINE))
        body = text.split("\n\n", 1)[1]
        signers, premise = fields.get("signers", ""), ""
    else:
        head, _, body = text.partition("Il Senato")
        lines = [l.strip() for l in head.splitlines() if l.strip() and not SENATE_HEADER.match(l.strip())]
        signers = lines[-1] if lines else ""
        premise = ""
    match = SENATE_OPERATIVE.search(body)
    premise_part, commitments = (body[:match.start()], body[match.start():]) if match else (body, "")
    premise = premise or re.sub(r"^\s*,?\s*", "", premise_part)
    first = re.split(r"\s*,\s*", signers)[0].strip()
    return {"signer": first or None, "premise": re.sub(r"\s+", " ", premise).strip(),
            "commitments": re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n", "\n", commitments)).strip()}


def senate_resolutions_in(path: Path) -> dict:
    """The resolution proposals printed in a saved Allegato A, keyed by their number in the debate
    ("1", "2", ... or "" when the only proposal has no number)."""
    text = path.read_text(encoding="utf-8")
    heads = list(RESOLUTION_HEAD.finditer(text))
    found = {}
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        block = text[h.end():end]
        start = block.find("Il Senato")  # the signers line is in capitals too: look after it
        if start >= 0 and (section := SECTION.search(block, start)):
            block = block[:section.start()]
        number = re.search(r"n\.\s?(\d+)", h.group(2))
        lines = [l.strip() for l in block.split("Il Senato", 1)[0].splitlines() if l.strip()]
        outcome = next((l.lower() for l in lines if re.fullmatch(r"(Approvat|Respint|Preclus|Ritirat|Decadut|Assorbit)[ao]", l)), None)
        body = "Il Senato" + block.split("Il Senato", 1)[1] if "Il Senato" in block else block
        match = SENATE_OPERATIVE.search(body)
        premise, commitments = (body[:match.start()], body[match.start():]) if match else (body, "")
        found[number.group(1) if number else ""] = {  # a later "testo 2" overwrites the first version
            "signer": re.split(r"\s*,\s*", lines[0])[0].strip() if lines else None,
            "outcome": outcome,
            "premise": re.sub(r"\s+", " ", re.sub(r"^Il Senato[^,]*,?", "", premise.strip())).strip(),
            "commitments": re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n", "\n", commitments)).strip()}
    return found


def senate_part(title: pd.Series) -> pd.Series:
    t = title.fillna("")
    part = pd.Series("whole", index=t.index)
    part[t.str.contains(PART, case=False)] = "part"
    part[t.str.contains(PREMISE, case=False) & ~t.str.contains(OPERATIVE_PART, case=False)] = "premise"
    part[t.str.contains(AMENDMENT, case=False)] = "amendment"
    return part


def senate_motions(rollcalls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rc = rollcalls[(rollcalls["house"] == "senate")
                   & rollcalls["title"].str.contains(r"mozion|risoluz|\bris\.", case=False, na=False)].copy()
    # skip votes on whether to put a motion on the agenda
    rc = rc[~rc["title"].str.contains(r"inserimento all'ordine del giorno|calendario", case=False)]
    docs = rc["title"].map(senate_document)
    rc = rc[docs.notna()]
    rc["kind"], rc["number"] = zip(*docs.dropna())
    rc["motion_id"] = rc["sitting_id"].astype(str) + ":" + rc["kind"] + ":" + rc["number"]
    rc["part"] = senate_part(rc["title"])
    rc["title_len"] = rc["title"].str.len()
    first = (rc.sort_values(["date", "title_len"], ascending=[True, False]).drop_duplicates("motion_id"))
    longest = rc.sort_values("title_len", ascending=False).drop_duplicates("motion_id").set_index("motion_id")["title"]
    motions = first.assign(house="senate", title=first["motion_id"].map(longest))[
        ["house", "leg", "motion_id", "kind", "number", "sitting_id", "date", "title", "rollcall_id"]]
    texts = {}
    for m in motions[motions["kind"] == "motion"].itertuples():
        number = m.number if m.number.isdigit() else (re.findall(r"1-0*(\d+)", m.title) or [None])[0]
        path = SENATE_TEXTS / f"leg{m.leg}_1-{int(number):05d}.txt" if number else None
        if path and path.exists():
            texts[m.motion_id] = senate_text(path)
    log.info("senate: %d motions with a text", len(texts))
    n_motions = len(texts)
    for m in motions[motions["kind"] == "resolution"].itertuples():
        sitting = int(m.rollcall_id.split("-")[1])
        path = SENATE_RESOLUTIONS / f"res_leg{m.leg}_s{sitting:03d}.txt"
        if not path.exists():
            continue
        found = senate_resolutions_in(path)
        # the number in the record, then the one after "n." in the title, then a lone unnumbered one
        keys = [m.number, *re.findall(r"\bn\.\s?(\d+)", m.title)] + ([""] if list(found) == [""] else [])
        key = next((k for k in keys if k in found), None)
        if key is not None:
            texts[m.motion_id] = found[key]
    log.info("senate: %d resolutions with a text", len(texts) - n_motions)
    motions = motions.join(pd.DataFrame.from_dict(texts, orient="index"), on="motion_id").drop(columns="rollcall_id")
    return motions, rc.assign(house="senate")[["house", "rollcall_id", "motion_id", "part"]]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rollcalls = pd.read_parquet(CLEAN_DIR / "rollcalls.parquet")
    cm, cl = chamber_motions(rollcalls)
    sm, sl = senate_motions(rollcalls)
    motions = pd.concat([cm, sm], ignore_index=True)
    links = pd.concat([cl, sl], ignore_index=True)
    assert links["motion_id"].isin(motions["motion_id"]).all()
    motions.to_parquet(CLEAN_DIR / "motions.parquet", index=False)
    links.to_parquet(CLEAN_DIR / "rollcall_motions.parquet", index=False)
    for house, df in motions.groupby("house"):
        log.info("%s: %d documents, %d roll calls", house, len(df), (links["house"] == house).sum())
    log.info("parts voted: %s", links.groupby("house")["part"].value_counts().to_dict())


if __name__ == "__main__":
    main()
