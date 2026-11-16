"""Download Senate data: members, groups, sittings, roll calls, bills (with TESEO topics), votes.

Usage:
    python -m parliament.download_senate --leg 19
    python -m parliament.download_senate --leg 13 14 15 16 17 18 19 --metadata-only

Output in data/raw/senate/leg<N>/:
    members, group_memberships, groups, sittings, rollcalls, bills, bill_topics, bill_committees  (.parquet)
    votes/<sitting id>.parquet  one file per sitting with roll calls

Restartable: sittings already on disk are skipped.
"""

import argparse
import logging

import pandas as pd

from parliament.download import DATA_DIR, download_metadata, download_votes, map_choices
from parliament.sparql import PAGE_SIZE, load_query, run_query, save, short_ids

log = logging.getLogger("senate")

SITTING_URI = "http://dati.senato.it/sedutaassemblea/{}"
ROLLCALL_URI = "http://dati.senato.it/votazione/{}"
BATCH_SIZE = 15  # roll calls per request for heavy sittings (~320 votes each, short enough URL)
LEGISLATURES_WITH_VOTES = [13, 14, 15, 16, 17, 18, 19]  # the Senate publishes votes from the 13th

# table -> (ORDER BY variables, columns holding URIs to shorten)
TABLES = {
    "members": ("?member_id ?term_id", ["member_id", "term_id"]),
    "group_memberships": ("?member_id ?group_id ?start", ["member_id", "group_id"]),
    "groups": ("?group_id ?start ?name", ["group_id"]),
    "sittings": ("?sitting_id", ["sitting_id"]),
    "rollcalls": ("?rollcall_id", ["rollcall_id", "sitting_id", "item_id", "bill_id"]),
    "bills": ("?bill_id", ["bill_id"]),
}
BILL_URI = "http://dati.senato.it/ddl/{}"
TOPIC_BATCH_SIZE = 15  # bills per request (topics, committees): keeps the request short for the firewall

# OSR vote predicate -> English code (same codes as the Chamber where they overlap)
CHOICES = {
    "favorevole": "yes",
    "contrario": "no",
    "astenuto": "abstain",
    "presenteNonVotante": "present_not_voting",
    "richiedenteNonVotante": "requester_not_voting",
    "inCongedoMissione": "on_leave",
}


def fetch_sitting(sitting: str, rollcall_ids: list[str]) -> pd.DataFrame:
    """Fetch all votes of one sitting.

    Most sittings fit in one response (< 10,000 rows). Heavy sittings would need sorted
    pagination, which times out at the Senate gateway (HTTP 502): for those we query the
    roll calls in small batches instead, each batch well under 10,000 rows.
    """
    query = load_query("senate", "votes_by_sitting", sitting_uri=SITTING_URI.format(sitting))
    df = run_query("senate", f"{query}\nLIMIT {PAGE_SIZE}")
    if len(df) >= PAGE_SIZE:
        batches = [rollcall_ids[i:i + BATCH_SIZE] for i in range(0, len(rollcall_ids), BATCH_SIZE)]
        df = pd.concat([fetch_rollcalls(b) for b in batches], ignore_index=True)
    df = short_ids(df, ["rollcall_id", "member_id", "p"])
    df["choice"] = map_choices(df.pop("p"), CHOICES)
    return df


def fetch_rollcalls(rollcall_ids: list[str]) -> pd.DataFrame:
    rollcall_filter = " || ".join(f"?rollcall_id = <{ROLLCALL_URI.format(r)}>" for r in rollcall_ids)
    df = run_query("senate", load_query("senate", "votes_by_rollcalls", rollcall_filter=rollcall_filter))
    assert len(df) < PAGE_SIZE, "batch too large: lower BATCH_SIZE"
    return df


def download_by_bills(out, table: str, query: str, id_cols: list[str], force: bool = False) -> None:
    """Download a per-bill table (TESEO topics, committees) a few bills per request.

    A single query over the whole legislature joins every roll call to its bills and times out
    at the Senate gateway (HTTP 502) for the 17th legislature, so we query by bill instead.
    """
    path = out / f"{table}.parquet"
    if path.exists() and not force:
        log.info("%s: %s already present, skipping", out.name, table)
        return
    bill_ids = pd.read_parquet(out / "bills.parquet")["bill_id"].drop_duplicates().tolist()
    parts = []
    for i in range(0, len(bill_ids), TOPIC_BATCH_SIZE):
        batch = bill_ids[i:i + TOPIC_BATCH_SIZE]
        bill_filter = " || ".join(f"?bill_id = <{BILL_URI.format(b)}>" for b in batch)
        df = run_query("senate", load_query("senate", query, bill_filter=bill_filter))
        assert len(df) < PAGE_SIZE, "batch too large: lower TOPIC_BATCH_SIZE"
        parts.append(df)
    df = short_ids(pd.concat(parts, ignore_index=True), id_cols)
    save(df, path)
    log.info("%s: %s -> %d rows", out.name, table, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leg", type=int, nargs="+", default=LEGISLATURES_WITH_VOTES)
    parser.add_argument("--metadata-only", action="store_true", help="skip individual votes")
    parser.add_argument("--force", action="store_true", help="re-download metadata already on disk")
    # one worker by default: the Senate firewall blocks the IP when requests come too fast
    parser.add_argument("--workers", type=int, default=1, help="parallel requests for votes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    for leg in args.leg:
        out = DATA_DIR / "senate" / f"leg{leg}"
        download_metadata("senate", TABLES, out, args.force, leg=leg)
        download_by_bills(out, "bill_topics", "bill_topics_by_bills", ["bill_id", "topic_id"], args.force)
        download_by_bills(out, "bill_committees", "bill_committees_by_bills", ["bill_id", "committee_id"],
                          args.force)
        if args.metadata_only:
            continue
        rollcalls = pd.read_parquet(out / "rollcalls.parquet").drop_duplicates("rollcall_id")
        by_sitting = rollcalls.groupby("sitting_id")["rollcall_id"].apply(sorted).to_dict()
        download_votes(sorted(by_sitting), lambda s: fetch_sitting(s, by_sitting[s]),
                       out / "votes", args.workers, f"Senate leg {leg}")


if __name__ == "__main__":
    main()
