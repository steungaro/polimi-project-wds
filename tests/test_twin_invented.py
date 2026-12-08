import numpy as np
import pandas as pd

from parliament.twin import invented


def test_texts_have_body_as_real_motions():
    m = invented.texts()
    assert m.index.is_unique and set(m["house"]) <= {"chamber", "senate"}
    assert m["body"].str.startswith("Premessa: ").all() and m["body"].str.contains("\nImpegni: ").all()
    assert (m["title_it"] != "").all() and (m["title_en"] != "").all()


def test_collect_averages_chunks_and_normalises(tmp_path, monkeypatch):
    monkeypatch.setattr(invented, "VECTORS", tmp_path / "v.parquet")
    a, b = np.eye(1024, dtype=np.float32)[:2]
    np.savez(tmp_path / "c.npz", ids=np.array(["x", "x", "y"]), chunk_no=np.array([0, 1, 0]),
             vectors=np.stack([a, b, a]))
    invented.collect(tmp_path / "c.npz")
    v = invented.vectors()
    assert list(v.columns[:2]) == [0, 1]
    assert np.allclose(np.linalg.norm(v.to_numpy(), axis=1), 1)
    assert np.allclose(v.loc["x", [0, 1]], [2 ** -0.5, 2 ** -0.5]) and v.loc["y", 0] == 1


def test_no_vectors_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(invented, "VECTORS", tmp_path / "missing.parquet")
    assert invented.vectors().empty


def test_motion_words_leave_the_subject():
    from parliament.twin.twin import MOTION_WORDS
    out = MOTION_WORDS.sub(" ", "La Camera impegna il Governo a ridurre l'IVA sui prodotti per l'infanzia").split()
    assert "l'IVA" in out and "l'infanzia" in out
    assert not {"Camera", "impegna", "Governo"} & set(out)
    assert "governance" in MOTION_WORDS.sub(" ", "la governance europea")  # whole words only
