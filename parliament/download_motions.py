"""Download the full texts (PDF) of the Chamber motions and resolutions voted in the Assembly.

Usage:
    python -m parliament.download_motions --leg 17 18 19

Needs data/raw/chamber/leg<N>/rollcall_motions.parquet (from parliament.download_chamber).
Only motions (1/...) and resolutions (6/...) are downloaded: orders of the day (9/...) are
already linked to their bill. Output: data/raw/chamber/leg<N>/motions/<kind>_<number>.pdf

The document server often answers "Documento non disponibile" (a small HTML page) to a request
that works a moment later, so every document is retried with a growing pause.
Restartable: documents already on disk are skipped.
"""

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from parliament.download import DATA_DIR

log = logging.getLogger("motions")

URL = ("https://documenti.camera.it/apps/commonServices/getDocumento.ashx?sezione=lavori&tipoDoc=sicross"
       "&idlegislatura={leg}&ramo=camera&stile=9&idDocumento={kind}/{number}")
HEADERS = {"User-Agent": "Mozilla/5.0 (research project on parliamentary votes)"}
ATTEMPTS = 10
PAUSE = 0.5  # seconds between requests of one worker
WORKERS = 3


def voted_motions(leg: int) -> pd.DataFrame:
    """Motions and resolutions linked to at least one roll call, one row per document."""
    links = pd.read_parquet(DATA_DIR / "chamber" / f"leg{leg}" / "rollcall_motions.parquet")
    parts = links["motion_id"].str.extract(r"^aic(?P<kind>[16])_(?P<number>\d{5})_\d+$")
    docs = pd.concat([links, parts], axis=1).dropna(subset=["kind"])
    return docs.drop_duplicates("motion_id")[["motion_id", "kind", "number", "motion_title"]]


def fetch(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=60)
            if r.ok and r.content.startswith(b"%PDF") and len(r.content) > 1000:
                return r.content
        except requests.RequestException as e:
            log.debug("%s: %s", url, e)
        time.sleep(PAUSE * attempt)
    return None


def download_leg(session: requests.Session, leg: int, workers: int) -> None:
    docs = voted_motions(leg)
    out = DATA_DIR / "chamber" / f"leg{leg}" / "motions"
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for d in docs.itertuples() if not (out / f"{d.kind}_{d.number}.pdf").exists()]

    def get(d) -> str | None:
        pdf = fetch(session, URL.format(leg=leg, kind=d.kind, number=d.number))
        time.sleep(PAUSE)
        if pdf is None:
            return d.motion_id
        (out / f"{d.kind}_{d.number}.pdf").write_bytes(pdf)
        return None

    missing = []
    with ThreadPoolExecutor(workers) as pool:
        for i, m in enumerate(pool.map(get, todo), 1):
            if m:
                missing.append(m)
            if i % 100 == 0:
                log.info("leg%d: %d/%d documents", leg, i, len(todo))
    log.info("leg%d: %d documents, %d downloaded now, %d not available: %s",
             leg, len(docs), len(todo) - len(missing), len(missing), missing[:20])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leg", type=int, nargs="+", default=[17, 18, 19])
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    session = requests.Session()
    for leg in args.leg:
        download_leg(session, leg, args.workers)


if __name__ == "__main__":
    main()
