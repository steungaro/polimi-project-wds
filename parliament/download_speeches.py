"""Download the stenographic reports (HTML) of the Chamber Assembly sittings.

Usage:
    python -m parliament.download_speeches --leg 17 18 19
    python -m parliament.download_speeches --leg 19 --limit 5     # a quick test

The list of sittings comes from dati.camera.it (ocd:seduta of the Assembly, with its number and
date). Each report is one HTML page:
    https://documenti.camera.it/leg<N>/resoconti/assemblea/html/sed<NNNN>/stenografico.htm
in which every speech is a paragraph of class "intervento" whose speaker links to the deputy's
page (idPersona = the person id of our tables), and every item of the agenda is a "titolo".
Output: data/raw/chamber/leg<N>/speeches/sed<NNNN>.htm, plus sittings.csv with number and date.

One request at a time with a pause, to be gentle with the server. The server sometimes answers
with a short error page that works a moment later, so every report is retried with a growing
pause. After many failures in a row the download stops (the server may be refusing us).
Restartable: reports already on disk are skipped.
"""

import argparse
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

from parliament.download import DATA_DIR
from parliament.sparql import run_query

log = logging.getLogger("speeches")

URL = "https://documenti.camera.it/leg{leg}/resoconti/assemblea/html/sed{number:04d}/stenografico.htm"
HEADERS = {"User-Agent": "Mozilla/5.0 (research project on parliamentary votes)"}
PAUSE = 1.0  # seconds between requests
ATTEMPTS = 5
MAX_FAILURES_IN_A_ROW = 15

SITTINGS = """
PREFIX ocd: <http://dati.camera.it/ocd/>
PREFIX dc: <http://purl.org/dc/elements/1.1/>
SELECT DISTINCT ?number ?date WHERE {{
  ?s a ocd:seduta ;
     ocd:rif_assemblea ?a ;
     ocd:rif_leg <http://dati.camera.it/ocd/legislatura.rdf/repubblica_{leg}> ;
     dc:identifier ?number ;
     dc:date ?date .
}}
"""


def sittings(leg: int) -> pd.DataFrame:
    df = run_query("chamber", SITTINGS.format(leg=leg))
    df["number"] = pd.to_numeric(df["number"], errors="coerce")
    df = df.dropna(subset=["number"]).astype({"number": int})
    return df.drop_duplicates("number").sort_values("number").reset_index(drop=True)


MONTHS = {m: i for i, m in enumerate(["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
                                       "agosto", "settembre", "ottobre", "novembre", "dicembre"], 1)}
TITLE_DATE = re.compile(r"Sed\. n\. (\d+) di \w+ (\d{1,2})°? (\w+) (\d{4})")  # "1° marzo"
PROBE_AFTER_LAST = 5  # sittings tried after the last one listed, for the newest reports


def date_from_report(path: Path) -> str | None:
    """yyyymmdd from the page title: "Stenografico Assemblea - Sed. n. 742 di martedì 10 novembre 2026"."""
    head = path.read_bytes()[:4000].decode("utf-8", errors="replace")
    m = TITLE_DATE.search(head)
    if not m or m[3].lower() not in MONTHS:
        return None
    return f"{m[4]}{MONTHS[m[3].lower()]:02d}{int(m[2]):02d}"


def fetch(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 404:
                return None
            if r.ok and b'class="intervento' in r.content:
                return r.content
        except requests.RequestException as e:
            log.debug("%s: %s", url, e)
        time.sleep(PAUSE * 2 * attempt)
    return None


def download_leg(session: requests.Session, leg: int, limit: int | None) -> bool:
    """Download the reports of one legislature. False if it stopped after too many failures."""
    out = DATA_DIR / "chamber" / f"leg{leg}" / "speeches"
    out.mkdir(parents=True, exist_ok=True)
    sit = sittings(leg)
    # The open data miss some sittings (in the 19th legislature 108, almost all of July-October
    # 2026), whose reports are online all the same: try every number up to the last one listed,
    # and a few after it.
    last = int(sit["number"].max())
    numbers = range(1, last + PROBE_AFTER_LAST + 1)
    todo = [n for n in numbers if not (out / f"sed{n:04d}.htm").exists()]
    if limit:
        todo = todo[:limit]
    log.info("leg%d: %d sittings, %d to download", leg, len(sit), len(todo))
    missing, in_a_row = [], 0
    for i, n in enumerate(todo, 1):
        html = fetch(session, URL.format(leg=leg, number=n))
        time.sleep(PAUSE)
        if html is None:
            missing.append(n)
            in_a_row += 1
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                log.error("leg%d: %d failures in a row, stopping (last sitting %d)", leg, in_a_row, n)
                return False
            continue
        in_a_row = 0
        (out / f"sed{n:04d}.htm").write_bytes(html)
        if i % 50 == 0:
            log.info("leg%d: %d/%d", leg, i, len(todo))
    log.info("leg%d: done, %d not available: %s", leg, len(missing), missing[:30])
    # sittings.csv: number and date of every report on disk, the date from the open data or,
    # where they miss the sitting, from the report's title
    listed = dict(zip(sit["number"].astype(int), sit["date"].astype(str)))
    rows = []
    for path in sorted(out.glob("sed*.htm")):
        n = int(path.stem[3:])
        rows.append({"number": n, "date": listed.get(n) or date_from_report(path)})
    pd.DataFrame(rows).to_csv(out / "sittings.csv", index=False)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leg", type=int, nargs="+", default=[17, 18, 19])
    parser.add_argument("--limit", type=int, help="download at most this many reports per legislature")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    session = requests.Session()
    for leg in args.leg:
        if not download_leg(session, leg, args.limit):
            break


if __name__ == "__main__":
    main()
