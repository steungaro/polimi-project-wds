"""Download Chamber of Deputies data: members, groups, roll calls, bills and individual votes.

Usage:
    python -m parliament.download_chamber --leg 19
    python -m parliament.download_chamber --leg 17 18 19 --metadata-only

Output in data/raw/chamber/leg<N>/:
    members, groups, group_memberships, rollcalls, rollcall_bills, bills, bill_committees,
    rollcall_motions  (.parquet)
    votes/<YYYYMMDD>.parquet  one file per sitting day

Restartable: days already on disk are skipped.
"""

import argparse
import logging

import pandas as pd

from parliament.download import DATA_DIR, download_metadata, download_votes, map_choices
from parliament.sparql import load_query, run_paged, short_ids

log = logging.getLogger("chamber")

LEG_URI = "http://dati.camera.it/ocd/legislatura.rdf/repubblica_{}"
LEGISLATURES_WITH_VOTES = [17, 18, 19]  # before the 17th the Chamber publishes no individual votes

# table -> (ORDER BY variables, columns holding URIs to shorten)
TABLES = {
    "members": ("?member_id", ["member_id"]),
    "groups": ("?group_id", ["group_id"]),
    "group_memberships": ("?member_id ?group_id", ["member_id", "group_id"]),
    "rollcalls": ("?rollcall_id", ["rollcall_id", "sitting_id"]),
    "rollcall_bills": ("?rollcall_id", ["rollcall_id", "bill_id"]),
    "bills": ("?bill_id", ["bill_id", "nature", "government_id"]),
    "bill_committees": ("?bill_id ?committee_id ?seat", ["bill_id", "committee_id"]),
    "rollcall_motions": ("?rollcall_id ?motion_id", ["rollcall_id", "motion_id"]),
}

CHOICES = {
    "Favorevole": "yes",
    "Contrario": "no",
    "Astensione": "abstain",
    "Non ha votato": "not_voting",  # includes absent deputies
    "Ha votato": "voted_secret",  # secret ballot: participation is known, the choice is not
}


def fetch_day(leg: int, day: str) -> pd.DataFrame:
    query = load_query("chamber", "votes_by_day", leg_uri=LEG_URI.format(leg), day=day)
    df = run_paged("chamber", query, "?vote").drop(columns="vote")
    df = short_ids(df, ["rollcall_id", "member_id", "group_id"])
    df["choice"] = map_choices(df["choice"], CHOICES)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leg", type=int, nargs="+", default=LEGISLATURES_WITH_VOTES)
    parser.add_argument("--metadata-only", action="store_true", help="skip individual votes")
    parser.add_argument("--force", action="store_true", help="re-download metadata already on disk")
    parser.add_argument("--workers", type=int, default=3, help="parallel requests for votes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Governments (all of them, not per legislature): used to tell majority from opposition
    download_metadata("chamber", {"governments": ("?government_id", ["government_id"])},
                      DATA_DIR / "chamber", args.force)
    # Members of the governments (also those who are not deputies): who speaks "SURNAME, ministro"
    # in the Senate reports (parliament.senate_speeches)
    download_metadata("chamber", {"government_members": ("?membership_id",
                                                         ["membership_id", "person_id", "government_id"])},
                      DATA_DIR / "chamber", args.force)

    for leg in args.leg:
        out = DATA_DIR / "chamber" / f"leg{leg}"
        download_metadata("chamber", TABLES, out, args.force, leg_uri=LEG_URI.format(leg))
        if args.metadata_only:
            continue
        if leg not in LEGISLATURES_WITH_VOTES:
            log.warning("leg %d: the Chamber has no individual votes, skipping", leg)
            continue
        days = sorted(pd.read_parquet(out / "rollcalls.parquet")["date"].dropna().unique())
        download_votes(days, lambda d: fetch_day(leg, d), out / "votes", args.workers, f"Chamber leg {leg}")


if __name__ == "__main__":
    main()
