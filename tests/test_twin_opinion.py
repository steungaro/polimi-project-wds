import pandas as pd

from parliament.twin.opinion import AFTER, BEFORE, WHOLE, excerpt, label


def test_short_speech_whole():
    text = "Il Governo esprime parere favorevole sulla mozione Speranza 1-00745."
    assert excerpt(text) == text


def test_long_speech_keeps_passages_around_parere():
    filler = "x" * (WHOLE + 2000)
    text = filler + " parere contrario su tutte le altre." + filler
    out = excerpt(text)
    assert "parere contrario" in out
    assert len(out) <= BEFORE + AFTER + len("parere")


def test_close_passages_are_merged():
    text = "y" * WHOLE + " parere favorevole " + "z" * 100 + " parere contrario " + "y" * WHOLE
    assert excerpt(text).count("[...]") == 0


def test_far_passages_are_separated():
    gap = "z" * (BEFORE + AFTER + 100)
    text = "y" * WHOLE + " parere favorevole " + gap + " parere contrario " + "y" * WHOLE
    assert excerpt(text).count("[...]") == 1


def test_label_names_chamber_motion_by_number_and_signer():
    m = pd.Series({"house": "chamber", "number": "1/00675", "kind": "motion", "signer": "PALAZZOTTO ERASMO",
                   "title": "MOZIONE 1/00675 presentata da ..."})
    assert label(m) == "mozione 1-00675 (prima firma: Palazzotto Erasmo)"


def test_label_uses_senate_title():
    m = pd.Series({"house": "senate", "number": "1", "kind": "resolution", "signer": "TOCCI",
                   "title": "Proposta di risoluzione n.1(testo 2), Tocci e altri"})
    assert label(m) == m["title"]
