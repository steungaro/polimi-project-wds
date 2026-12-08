"""Invented motions: their bge-m3 vectors, computed on Colab, for the simulator and the demo page.

Usage:
    python -m parliament.twin.invented chunks                   # data/twin/invented_chunks.csv
    (upload it to MyDrive/parliament_invented/ and run parliament/twin/embed_invented.ipynb on Colab)
    python -m parliament.twin.invented collect invented_chunk_vectors.npz   # reference/invented_vectors.parquet

The texts are in reference/invented_motions.csv: id, house, title_it, title_en, premise,
commitments. The simulator finds the precedents of a text by its bge-m3 vector, and the vector of
a real motion is the mean of the vectors of its chunks (parliament.twin.baselines.motion_vectors).
An invented motion gets the same: it is cut into chunks as the real ones (parliament.rag.chunks),
each chunk is encoded on Colab, and the mean is normalised here. So the precedents are found as in
the evaluation, without the model on this computer.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from parliament.analysis.issues import REFERENCE
from parliament.rag.chunks import cut
from parliament.twin.data import OUT

log = logging.getLogger("twin.invented")

TEXTS = REFERENCE / "invented_motions.csv"
CHUNKS = OUT / "invented_chunks.csv"
VECTORS = REFERENCE / "invented_vectors.parquet"  # small (a row per text): kept in git with the texts


def texts() -> pd.DataFrame:
    """The invented motions, with their body as the real ones are chunked ("Premessa: ...\\nImpegni: ...")."""
    m = pd.read_csv(TEXTS, dtype=str, keep_default_na=False).set_index("id")
    m["body"] = ("Premessa: " + m["premise"] + "\nImpegni: " + m["commitments"]).str.strip()
    return m


def text(m: pd.Series) -> str:
    """The text the simulator reads, as for a real motion (Twin.motion_text)."""
    return f"Impegni: {m['commitments']}\n\nPremessa: {m['premise']}".strip()


def chunks() -> pd.DataFrame:
    m = texts()
    rows = [{"id": i, "chunk_no": n, "text": c} for i, body in m["body"].items() for n, c in enumerate(cut(body))]
    df = pd.DataFrame(rows)
    df.to_csv(CHUNKS, index=False)
    log.info("%d chunks of %d texts in %s", len(df), len(m), CHUNKS)
    return df


def collect(npz: Path) -> pd.DataFrame:
    """Mean of the normalised chunk vectors of each text, normalised again."""
    z = np.load(npz, allow_pickle=False)
    v = pd.DataFrame(z["vectors"].astype(np.float32), index=z["ids"].astype(str))
    v = v.groupby(level=0).mean()
    v = v.div(np.linalg.norm(v.to_numpy(), axis=1), axis=0)
    v.columns = v.columns.astype(str)
    v.to_parquet(VECTORS)
    log.info("%d vectors in %s", len(v), VECTORS)
    return v


def vectors() -> pd.DataFrame:
    """The vectors collected so far (one row per text, columns 0..1023 as motion_vectors)."""
    if not VECTORS.exists():
        return pd.DataFrame()
    v = pd.read_parquet(VECTORS)
    v.columns = v.columns.astype(int)
    return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["chunks", "collect"])
    p.add_argument("npz", nargs="?", type=Path, help="for collect: the file written by the notebook")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.step == "chunks":
        chunks()
    else:
        if not a.npz:
            p.error("collect needs the .npz written by the notebook")
        collect(a.npz)


if __name__ == "__main__":
    main()
