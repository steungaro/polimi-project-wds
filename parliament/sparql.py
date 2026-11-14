"""Minimal SPARQL client for the Chamber of Deputies and Senate endpoints.

Main functions:
- load_query: read queries/<source>/<name>.rq and fill in the $placeholders
- run_query:  run a SELECT and return a DataFrame (retries on network/server errors)
- run_paged:  run a SELECT in pages of 10,000 rows (the endpoints' maximum)
"""

import threading
import time
from pathlib import Path
from string import Template

import pandas as pd
import requests

QUERIES_DIR = Path(__file__).resolve().parent.parent / "queries"
ENDPOINTS = {
    "chamber": "https://dati.camera.it/sparql",
    "senate": "https://dati.senato.it/sparql",
}
PAGE_SIZE = 10_000  # maximum number of rows returned per response by both endpoints
USER_AGENT = "polimi-wds-parliament/0.1 (university project)"

# one HTTP session per thread: downloads run on a small thread pool
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = USER_AGENT
    return _local.session


class SparqlError(Exception):
    pass


class Blocked(SparqlError):
    """HTTP 403: the server's firewall is refusing us (too many requests, or a rejected query)."""


# Minimum seconds between two requests to the same endpoint, shared by all threads.
# The Senate firewall blocks the whole IP for a while when requests come too fast.
MIN_INTERVAL = {"chamber": 0.0, "senate": 4.0}
_throttle_lock = threading.Lock()
_last_request = {source: 0.0 for source in ENDPOINTS}


def _throttle(source: str) -> None:
    with _throttle_lock:
        wait = _last_request[source] + MIN_INTERVAL[source] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[source] = time.monotonic()


def load_query(source: str, name: str, **params) -> str:
    """Read queries/<source>/<name>.rq, drop comment lines and substitute the $name placeholders.

    Comments are dropped because the Senate firewall rejects long requests.
    """
    text = (QUERIES_DIR / source / f"{name}.rq").read_text(encoding="utf-8")
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return Template(text).substitute(**params)


def run_query(source: str, query: str, retries: int = 7, timeout: tuple[int, int] = (15, 180)) -> pd.DataFrame:
    """Run a SELECT query and return a DataFrame of strings (NaN where a value is unbound).

    Network errors and 5xx responses (the Senate gateway returns 502 under load) are retried
    with exponential backoff: 1, 2, 4, ... seconds, capped at 60, about 2 minutes in total.
    """
    last_error = ""
    for attempt in range(retries):
        _throttle(source)
        try:
            r = _session().get(
                ENDPOINTS[source],
                params={"query": query},
                headers={"Accept": "application/sparql-results+json"},
                timeout=timeout,
            )
            if r.status_code == 200:
                data = r.json()
                columns = data["head"]["vars"]
                rows = [
                    {c: b[c]["value"] for c in columns if c in b}
                    for b in data["results"]["bindings"]
                ]
                return pd.DataFrame(rows, columns=columns)
            last_error = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 400:  # syntax error: retrying will not help
                raise SparqlError(last_error)
            if r.status_code == 403:  # firewall: retrying makes the block worse
                raise Blocked(f"HTTP 403 from {source}: blocked by the firewall")
        except (requests.RequestException, ValueError) as e:
            last_error = str(e)
        if attempt < retries - 1:
            time.sleep(min(2**attempt, 60))
    raise SparqlError(last_error[:500])


def _split_prologue(query: str) -> tuple[str, str]:
    """Split the leading PREFIX/comment lines from the SELECT."""
    lines = query.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().upper().startswith("SELECT"):
            return "\n".join(lines[:i]), "\n".join(lines[i:])
    raise ValueError("Query has no SELECT")


def run_paged(source: str, query: str, order_by: str, page_size: int = PAGE_SIZE) -> pd.DataFrame:
    """Run the query in pages of page_size rows and concatenate the results.

    Fast path: sorting is expensive, so we first try a single request without ORDER BY.
    If it returns fewer than page_size rows, it already is the complete result.

    Otherwise we paginate. Virtuoso rejects ORDER BY with OFFSET + LIMIT above 10,000 rows
    (error SR353), so we sort inside a subquery and apply LIMIT/OFFSET outside:
        SELECT * WHERE { { <query> ORDER BY ... } } LIMIT n OFFSET k
    Sorting keeps pages stable, i.e. no rows lost or duplicated between pages.
    """
    first = run_query(source, f"{query}\nLIMIT {page_size}")
    if len(first) < page_size:
        return first

    prologue, body = _split_prologue(query)
    pages, offset = [], 0
    while True:
        q = f"{prologue}\nSELECT * WHERE {{ {{\n{body}\nORDER BY {order_by}\n}} }}\nLIMIT {page_size} OFFSET {offset}"
        page = run_query(source, q)
        pages.append(page)
        if len(page) < page_size:
            break
        offset += page_size
    return pd.concat(pages, ignore_index=True)


def short_ids(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace URIs with their last path segment (e.g. .../deputato.rdf/d307822_19 -> d307822_19)."""
    for c in columns:
        if c in df:
            df[c] = df[c].str.rsplit("/", n=1).str[-1]
    return df


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
