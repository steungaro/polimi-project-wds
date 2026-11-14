"""Shared download logic: metadata tables plus vote files fetched in parallel."""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import pandas as pd
from tqdm import tqdm

from parliament.sparql import Blocked, load_query, run_paged, save, short_ids

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def download_metadata(source: str, tables: dict, out: Path, force: bool = False, **params) -> None:
    """Download each metadata table.

    tables maps table name -> (ORDER BY variables, columns holding URIs to shorten).
    The query file has the same name as the table.
    """
    for name, (order_by, uri_cols) in tables.items():
        path = out / f"{name}.parquet"
        if path.exists() and not force:
            log.info("%s: %s already present, skipping", out.name, name)
            continue
        df = short_ids(run_paged(source, load_query(source, name, **params), order_by), uri_cols)
        save(df, path)
        log.info("%s: %s -> %d rows", out.name, name, len(df))


def download_votes(units: list[str], fetch: Callable[[str], pd.DataFrame], folder: Path,
                   workers: int, label: str) -> list[str]:
    """Fetch one vote file per unit (a sitting day or a sitting) on a small thread pool.

    Files already on disk are skipped, so an interrupted download can simply be restarted.
    A unit that keeps failing is logged and skipped; re-running the script retries it.
    Returns the list of failed units.
    """
    missing = [u for u in units if not (folder / f"{u}.parquet").exists()]
    log.info("%s: %d units, %d to download", label, len(units), len(missing))

    def job(unit: str) -> None:
        save(fetch(unit), folder / f"{unit}.parquet")

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, u): u for u in missing}
        for f in tqdm(as_completed(futures), total=len(futures), desc=label, unit="unit"):
            try:
                f.result()
            except Blocked:
                # the firewall blocks the whole IP: stop now instead of hammering it
                for other in futures:
                    other.cancel()
                log.error("%s: blocked by the server firewall (HTTP 403); stopping. "
                          "Wait a while and re-run.", label)
                raise
            except Exception as e:  # keep going: one bad unit must not stop the whole run
                log.error("%s: unit %s failed: %s", label, futures[f], str(e)[:200])
                failed.append(futures[f])
    if failed:
        log.error("%s: %d units failed, re-run to retry: %s", label, len(failed), failed)
    return failed


def map_choices(raw: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Translate source vote labels into English codes; unknown labels are kept and logged."""
    unknown = set(raw.dropna().unique()) - set(mapping)
    if unknown:
        log.warning("Unmapped vote labels kept as-is: %s", unknown)
    return raw.map(lambda v: mapping.get(v, v)).astype("category")
