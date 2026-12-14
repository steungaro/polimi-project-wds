"""The data package published with the release: every result already computed, without the inputs
that are needed only to compute new ones.

    .venv/bin/python -m parliament.package            # writes dist/demo-data.zip

Extracted in the project folder, it fills data/ so that every page of apps/home.py works without a
Gemini key: the clean tables, the analyses, the Digital Parliament's tables and saved predictions,
the 100 evaluation answers and the saved answers. Left out, as they only serve to compute: the raw
downloads (data/raw/), the speeches (data/clean/*speeches.parquet), the retrieval index
(data/rag/chunks.parquet, embeddings/, search.sqlite) and the charts written by the scripts
(data/charts/). With them a new question or a new prediction can be computed: see the README.
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "dist" / "demo-data.zip"

INCLUDE = ["clean", "analysis", "twin", "rag/eval", "rag/eval_gemma", "rag/answer_cache"]
EXCLUDE = {"clean/speeches.parquet", "clean/senate_speeches.parquet"}

NOTE = """Data of the project "Parliament: votes, topics and polarisation" (W&DS, Politecnico di Milano).

Extract this archive in the project folder: it creates data/ with the results already computed,
which every page of `streamlit run apps/home.py` shows without a Gemini key.

Sources: the open data of the Chamber of Deputies (dati.camera.it, CC BY-SA 4.0) and of the Senate
of the Republic (dati.senato.it, CC BY 3.0). These derived data are released under the Creative
Commons Attribution-ShareAlike 4.0 licence (https://creativecommons.org/licenses/by-sa/4.0/),
with attribution to the Chamber of Deputies and the Senate of the Republic as the sources.
"""


def files() -> list[Path]:
    out = []
    for part in INCLUDE:
        base = DATA / part
        if not base.exists():
            raise SystemExit(f"missing: {base.relative_to(ROOT)}")
        for f in sorted(base.rglob("*")):
            rel = f.relative_to(DATA).as_posix()
            if f.is_file() and rel not in EXCLUDE and not f.name.startswith("."):
                out.append(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    found = files()
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/README.txt", NOTE)
        for f in found:
            z.write(f, f.relative_to(ROOT).as_posix())
    size = sum(f.stat().st_size for f in found)
    print(f"{a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}: {len(found)} files, "
          f"{size / 1e6:.0f} MB of data, {a.out.stat().st_size / 1e6:.0f} MB zipped")


if __name__ == "__main__":
    main()
