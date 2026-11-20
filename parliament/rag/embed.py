"""Compute the embeddings of the chunks, on one or more computers, unattended overnight.

Usage (after parliament.rag.chunks; needs requirements-rag.txt):
    # quick speed test on this computer: embeds 200 chunks and prints the expected duration
    python -m parliament.rag.embed --benchmark 200

    # split the work: each computer takes a share of the chunks
    python -m parliament.rag.embed --share 0 0.3       # on the slower PC
    python -m parliament.rag.embed --share 0.3 1       # on the faster PC

    # when all parts are in data/rag/embeddings/<model>/, join them (on one computer)
    python -m parliament.rag.embed --merge

Made to run all night without help:
- a supervisor process starts the worker and starts it again if it dies (out of memory, a crash
  of the model runtime...), up to MAX_RESTARTS times; Ctrl+C stops everything;
- the computer is kept awake while it runs (Windows, macOS, Linux with systemd);
- work is saved every PART_SIZE chunks; a new run continues where the last one stopped;
- a batch that fails is tried again with smaller batches, down to one chunk at a time; a chunk
  that still fails is written to failed.tsv and skipped, never blocking the rest;
- progress (done, speed, time left, expected end) is printed and written to embed.log in the
  output folder, so in the morning the log tells what happened.

Vectors are stored by chunk, not by row: every part file holds the chunk_id, a checksum of the
chunk text and the vector of each chunk it covers. So new chunks (e.g. Senate speeches added
later) are embedded alone, a chunk whose text changed is embedded again, and a chunk that no
longer exists is ignored.

A share is a range of a fixed hash of the chunk_id (0 to 1), not of the table rows: the same
chunk always falls in the same share, on any computer and whatever chunks are added, so two
computers with --share 0 0.3 and --share 0.3 1 never do the same work twice.

Every computer must use the same model. Copy all part files into one folder before --merge,
which checks that every chunk of data/rag/chunks.parquet has a vector.

Output of --merge: data/rag/embeddings/<model>/vectors.npy (float16, normalised, one row per
chunk in the order of chunks.parquet) and chunk_ids.parquet.
"""

import argparse
import datetime as dt
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
import zlib

import numpy as np
import pandas as pd

from parliament.download import DATA_DIR

log = logging.getLogger("embed")

RAG = DATA_DIR.parent / "rag"
PART_SIZE = 500  # chunks saved together: a crash loses at most a few minutes of work
MAX_RESTARTS = 20
RESTART_WAIT = 60  # seconds before starting a dead worker again
MIN_FREE_DISK = 3e9  # bytes: vectors and model need about 1.5 GB per computer
WORKER_ENV = "PARLIAMENT_EMBED_WORKER"
# prefixes some models expect in front of a passage (and of a query, see parliament.rag.search)
PASSAGE_PREFIX = {"intfloat/multilingual-e5-small": "passage: ", "intfloat/multilingual-e5-base": "passage: ",
                  "intfloat/multilingual-e5-large": "passage: "}
DEFAULT_MODEL = "BAAI/bge-m3"


def model_dir(model: str):
    return RAG / "embeddings" / model.replace("/", "__")


def crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def load_chunks() -> pd.DataFrame:
    """chunk_id, text, the text checksum and the position of the chunk in the hash range [0, 1)."""
    chunks = pd.read_parquet(RAG / "chunks.parquet", columns=["chunk_id", "text"])
    chunks["text_crc"] = chunks["text"].map(crc).astype("int64")
    chunks["bucket"] = chunks["chunk_id"].map(crc) / 2 ** 32
    return chunks


def load_model(model: str, backend: str, device: str = "cpu"):
    """The model, for onnx/openvino exported once from the original weights and kept in
    data/rag/models/ (the ONNX files some authors publish, e.g. for bge-m3, have other outputs
    than sentence-transformers expects). The exported folder can be copied to another computer.
    On a GPU (device cuda, backend torch) the model runs in half precision: twice as fast, and
    the vectors are stored in float16 anyway."""
    from sentence_transformers import SentenceTransformer
    if backend == "torch":
        m = SentenceTransformer(model, device=device)
        if device.startswith("cuda"):
            m.half()
    else:
        local = RAG / "models" / f"{model.replace('/', '__')}-{backend}"
        if local.exists():
            m = SentenceTransformer(str(local), backend=backend, device="cpu")
        else:
            log.info("first run: downloading %s and converting it to %s (once, a few minutes)", model, backend)
            m = SentenceTransformer(model, backend=backend, device="cpu", model_kwargs={"export": True})
            tmp = local.with_name(local.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            m.save(str(tmp))
            tmp.rename(local)  # only a complete conversion gets the final name
    m.max_seq_length = 512  # chunks are ~1,500 characters, well within it
    return m


def encode(model, name: str, texts: list[str], batch: int) -> np.ndarray:
    prefix = PASSAGE_PREFIX.get(name, "")
    vectors = model.encode([prefix + t for t in texts], batch_size=batch, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
    return vectors.astype(np.float16)


def encode_safely(model, name: str, texts: list[str], batch: int, ids: list[str], out):
    """Vectors of the texts, or None for a text that cannot be embedded. A failing batch is split
    in two and tried again, down to single texts; those that still fail go to failed.tsv."""
    try:
        return list(encode(model, name, texts, batch))
    except Exception as e:  # noqa: BLE001 - any error of the model runtime
        if len(texts) == 1:
            log.error("chunk %s cannot be embedded, skipped: %r", ids[0], e)
            with open(out / "failed.tsv", "a", encoding="utf-8") as f:
                f.write(f"{ids[0]}\t{e!r}\n")
            return [None]
        log.warning("a batch of %d chunks failed (%r): trying again in smaller batches", len(texts), e)
        half = len(texts) // 2
        small = max(1, batch // 2)
        return (encode_safely(model, name, texts[:half], small, ids[:half], out)
                + encode_safely(model, name, texts[half:], small, ids[half:], out))


def iter_parts(out, vectors: bool = True):
    """The part files of a model folder, one at a time: chunk ids, text checksums and (if asked)
    vectors, so that a folder of a million vectors is never all in memory twice."""
    for path in sorted(out.glob("part_*.npz")):
        if path.name.endswith(".tmp.npz"):  # left by a run stopped while writing
            continue
        try:
            with np.load(path) as z:
                part = {"path": path, "chunk_id": z["chunk_id"], "text_crc": z["text_crc"]}
                if vectors:
                    part["vectors"] = z["vectors"]
        except Exception as e:  # noqa: BLE001 - a damaged file must not stop the run
            log.warning("unreadable part %s (%r): ignored, its chunks will be embedded again", path.name, e)
            continue
        yield part


def done_keys(out) -> set[tuple[str, int]]:
    """(chunk_id, text checksum) of every chunk that already has a vector in this folder."""
    keys = set()
    for p in iter_parts(out, vectors=False):
        keys.update(zip(p["chunk_id"].tolist(), p["text_crc"].tolist()))
    return keys


def failed_ids(out) -> set[str]:
    path = out / "failed.tsv"
    if not path.exists():
        return set()
    return {line.split("\t", 1)[0] for line in path.read_text(encoding="utf-8").splitlines() if line}


def write_part(out, ids, crcs, vectors) -> None:
    """One part file, written under a temporary name and then renamed, so that a run stopped
    halfway never leaves a broken part. The random name never collides between computers."""
    name = f"part_{uuid.uuid4().hex[:12]}"
    tmp = out / f"{name}.tmp.npz"
    np.savez(tmp, chunk_id=np.asarray(ids, dtype=str), text_crc=np.asarray(crcs, dtype=np.int64),
             vectors=np.asarray(vectors, dtype=np.float16))
    tmp.rename(out / f"{name}.npz")


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def benchmark(args) -> None:
    chunks = load_chunks()
    texts = chunks.sample(args.benchmark, random_state=0)["text"].tolist()
    model = load_model(args.model, args.backend, args.device)
    encode(model, args.model, texts[:8], args.batch)  # warm-up
    start = time.perf_counter()
    encode(model, args.model, texts, args.batch)
    seconds = time.perf_counter() - start
    chars_per_s = sum(map(len, texts)) / seconds
    total = chunks["text"].str.len().sum() / chars_per_s
    print(f"\n{args.model} ({args.backend}): {len(texts) / seconds:.1f} chunks/s")
    print(f"all {len(chunks):,} chunks on this computer: about {duration(total)}")
    for share in (0.3, 0.5, 0.7):
        print(f"  a share of {share:.0%}: about {duration(total * share)}")


def run(args) -> None:
    """The worker: embeds what is left of its share, part by part."""
    low, high = args.share
    out = model_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    share = chunks[(chunks["bucket"] >= low) & ((chunks["bucket"] < high) | (high >= 1))]
    done, failed = done_keys(out), failed_ids(out)
    todo = share[[k not in done and k[0] not in failed for k in zip(share["chunk_id"], share["text_crc"])]]
    log.info("share %.2f-%.2f: %d chunks, %d already embedded, %d skipped as failing, %d to do",
             low, high, len(share), len(share) - len(todo) - len(failed & set(share["chunk_id"])),
             len(failed & set(share["chunk_id"])), len(todo))
    if todo.empty:
        log.info("nothing left to do in this share")
        return
    # longest first: batches of similar length waste less time on padding, and if memory runs
    # out it happens in the first minutes, not at 4 in the morning
    todo = todo.assign(n=todo["text"].str.len()).sort_values("n", ascending=False)
    total_chars = todo["n"].sum()
    model = load_model(args.model, args.backend, args.device)
    t0, chars_done = time.perf_counter(), 0
    for first in range(0, len(todo), PART_SIZE):
        part = todo.iloc[first:first + PART_SIZE]
        ids = part["chunk_id"].tolist()
        vectors = encode_safely(model, args.model, part["text"].tolist(), args.batch, ids, out)
        keep = [i for i, v in enumerate(vectors) if v is not None]
        if keep:
            write_part(out, [ids[i] for i in keep], part["text_crc"].iloc[keep].tolist(),
                       np.stack([vectors[i] for i in keep]))
        chars_done += part["n"].sum()
        elapsed = time.perf_counter() - t0
        left = elapsed / chars_done * (total_chars - chars_done)
        end = dt.datetime.now() + dt.timedelta(seconds=left)
        log.info("%5.1f%% | %d/%d chunks | %.1f chunks/s | %s left | ends about %s",
                 100 * chars_done / total_chars, first + len(part), len(todo),
                 (first + len(part)) / elapsed, duration(left), end.strftime("%a %H:%M"))
    log.info("share %.2f-%.2f finished in %s", low, high, duration(time.perf_counter() - t0))


def keep_awake():
    """Stop the computer from sleeping while the supervisor runs; returns a cleanup function."""
    system = platform.system()
    if system == "Windows":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
        return lambda: ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
    command = None
    if system == "Darwin" and shutil.which("caffeinate"):
        command = ["caffeinate", "-i", "-w", str(os.getpid())]
    elif system == "Linux" and shutil.which("systemd-inhibit"):
        command = ["systemd-inhibit", "--what=sleep:idle", "--who=parliament.rag.embed",
                   "--why=computing embeddings", "sleep", "infinity"]
    if command is None:
        log.warning("cannot keep the computer awake here: disable sleep in the power settings")
        return lambda: None
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.terminate


def supervise(args) -> None:
    """Start the worker and start it again if it dies, until its share is done."""
    out = model_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free < MIN_FREE_DISK:
        raise SystemExit(f"only {free / 1e9:.1f} GB free on disk: at least {MIN_FREE_DISK / 1e9:.0f} GB needed")
    release = keep_awake()
    command = [sys.executable, "-m", "parliament.rag.embed", *sys.argv[1:]]
    env = {**os.environ, WORKER_ENV: "1"}
    try:
        for attempt in range(MAX_RESTARTS + 1):
            code = subprocess.call(command, env=env)
            if code == 0:
                log.info("done. The parts are in %s", out)
                return
            if attempt == MAX_RESTARTS:
                break
            log.error("the worker stopped with code %s: starting again in %d s (restart %d of %d)",
                      code, RESTART_WAIT, attempt + 1, MAX_RESTARTS)
            time.sleep(RESTART_WAIT)
        raise SystemExit(f"stopped after {MAX_RESTARTS} restarts: see {out / 'embed.log'}")
    except KeyboardInterrupt:
        log.info("stopped by hand: run the same command to continue")
    finally:
        release()


def merge(args) -> None:
    chunks = load_chunks()
    out = model_dir(args.model)
    position = {(cid, c): i for i, (cid, c) in enumerate(zip(chunks["chunk_id"], chunks["text_crc"]))}
    vectors = dim = None
    covered = np.zeros(len(chunks), dtype=bool)
    n_parts = stale = repeated = 0
    for p in iter_parts(out):
        n_parts += 1
        if vectors is None:
            dim = p["vectors"].shape[1]
            vectors = np.zeros((len(chunks), dim), dtype=np.float16)
        assert p["vectors"].shape[1] == dim, f"{p['path']}: dimension {p['vectors'].shape[1]}, not {dim}"
        for cid, c, v in zip(p["chunk_id"].tolist(), p["text_crc"].tolist(), p["vectors"]):
            i = position.get((cid, c))
            if i is None:  # the chunk is gone or its text changed
                stale += 1
            elif covered[i]:  # embedded twice (overlapping shares): keep the first
                repeated += 1
            else:
                vectors[i], covered[i] = v, True
    if not n_parts:
        raise SystemExit(f"no part files in {out}")
    failed = failed_ids(out)
    missing = ~covered & ~chunks["chunk_id"].isin(failed).to_numpy()
    log.info("%d part files; %d vectors of chunks no longer in chunks.parquet ignored, %d repeated, "
             "%d chunks that could not be embedded (failed.tsv) left as zero vectors",
             n_parts, stale, repeated, int((~covered).sum() - missing.sum()))
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} chunks without a vector: copy all part files into {out}, "
                         f"or run --share 0 1 to embed the missing ones")
    np.save(out / "vectors.npy", vectors)
    chunks[["chunk_id"]].to_parquet(out / "chunk_ids.parquet", index=False)
    log.info("merged: %d vectors of dimension %d", *vectors.shape)


def setup_logging(args) -> None:
    handlers = [logging.StreamHandler()]
    if args.share or args.merge:
        out = model_dir(args.model)
        out.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(out / "embed.log", encoding="utf-8"))
    who = "worker" if os.environ.get(WORKER_ENV) else "embed"
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format=f"%(asctime)s {who} %(levelname)s %(message)s", datefmt="%a %H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "optimum", "httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", default="onnx", choices=["torch", "onnx", "openvino"],
                        help="onnx and openvino are faster on a CPU than torch")
    parser.add_argument("--device", default="cpu",
                        help="cpu, or cuda for an NVIDIA GPU (e.g. Kaggle); cuda needs --backend torch")
    parser.add_argument("--batch", type=int, default=16, help="chunks per batch; on a GPU 64-128")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", type=int, metavar="N", help="time N chunks and stop")
    group.add_argument("--share", type=float, nargs=2, metavar=("FROM", "TO"),
                       help="share of the chunks to embed on this computer, e.g. 0 0.3")
    group.add_argument("--merge", action="store_true", help="join the parts of all computers")
    args = parser.parse_args()
    if args.device != "cpu" and args.backend != "torch":
        parser.error("--device cuda needs --backend torch")
    setup_logging(args)
    if args.benchmark:
        benchmark(args)
    elif args.merge:
        merge(args)
    elif os.environ.get(WORKER_ENV):
        run(args)
    else:
        supervise(args)


if __name__ == "__main__":
    main()
