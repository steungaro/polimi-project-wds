# Parliament: votes, topics and polarisation (W&DS, PoliMi)

Analysis of the roll-call votes of the Italian Chamber of Deputies and Senate from the official
Linked Open Data, with an "Ask the Parliament" RAG evaluated on misattribution errors.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Downloading the data

```bash
# Chamber: individual votes available from the 17th legislature (2013) only
.venv/bin/python -m parliament.download_chamber --leg 17 18 19

# Senate: individual votes available from the 13th legislature (1996)
.venv/bin/python -m parliament.download_senate --leg 13 14 15 16 17 18 19

# Full texts (PDF) of the Chamber motions and resolutions voted in the Assembly (about 2,600)
.venv/bin/python -m parliament.download_motions --leg 17 18 19

# Completeness checks
.venv/bin/python -m parliament.verify
```

Downloads are restartable: re-running the same command only fetches the missing days or
sittings. Data goes to `data/raw/` (not versioned), about 50 MB in total.

## Cleaning and exploring

```bash
# Build the clean tables in data/clean/ from data/raw/ (re-run after new downloads)
.venv/bin/python -m parliament.clean
# Motions and resolutions of both houses, their texts and the roll calls on them
.venv/bin/python -m parliament.motions
# Analyses (data/analysis/, see docs/analysis.md)
.venv/bin/python -m parliament.analysis.agreement
.venv/bin/python -m parliament.analysis.topics
# Issues of every roll call (bills and motions together) and party positions on them
.venv/bin/python -m parliament.analysis.issues

# Temporary data explorer (opens in the browser)
.venv/bin/streamlit run apps/explorer.py

# Blind check of the bill issue labels, then the comparison
.venv/bin/streamlit run apps/validate.py
.venv/bin/python -m parliament.analysis.validate_issues
# Check of the flagship directions against the official bill pages
.venv/bin/streamlit run apps/check_directions.py
# Check of the motion labels against the motion texts
.venv/bin/streamlit run apps/check_motions.py
```

## Layout

- `queries/chamber/`, `queries/senate/`: SPARQL queries (`.rq`) with `$leg`, `$day`, ... placeholders
- `parliament/sparql.py`: SPARQL client with retries and pagination
- `parliament/download.py`: shared download logic (metadata, parallel vote download)
- `parliament/download_chamber.py`, `parliament/download_senate.py`: download to Parquet
- `parliament/verify.py`: completeness checks
- `parliament/download_motions.py`: downloads the texts of the Chamber motions and resolutions
- `parliament/motions.py`: motions and resolutions of both houses, their texts and the roll calls on them
- `parliament/clean.py`: builds the harmonised Chamber + Senate tables in `data/clean/`
- `parliament/analysis/agreement.py`: how often party families vote the same way, by government and year
- `parliament/analysis/topics.py`: topic of each roll call (from the committee in charge) and topics by month
- `parliament/analysis/issues.py`: issues of every roll call from bills and motions, and party positions on them
- `reference/issues.csv`, `reference/bill_issues.csv`, `reference/motion_issues.csv`: issue codebook and the issues of each bill and motion
- `apps/validate.py`, `parliament/analysis/validate_issues.py`, `apps/check_directions.py`, `apps/check_motions.py`: validation of the issue and direction labels
- `apps/explorer.py`: temporary explorer of the clean data (Streamlit)
- `docs/data.md`: what the endpoints contain, coverage, quirks, vote codes

## Data licence

- Chamber of Deputies: CC BY-SA 4.0 (dati.camera.it).
- Senate: see the terms of use on dati.senato.it (to be checked before publishing the repo).
