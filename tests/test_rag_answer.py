"""Rules of parliament.rag.answer that do not need the data or the model."""

from parliament.rag.answer import degenerate_at, fix_plan, rewritten, split_sentences, topic, without_names

ANSWER = "Il Movimento 5 Stelle ha presentato diverse risoluzioni riguardanti la crisi in Ucraina: "


def plan(texts=None, votes=None):
    return {"language": "it", "in_scope": True, "texts": texts, "votes": votes}


def test_rewritten_keeps_the_longest_copy_after_the_first():
    first = ANSWER + "una bozza [1]. QUALITY CHECK: I must not invent."
    second = ANSWER + "la risposta completa, con tutte le fonti [1], [2]."
    third = ANSWER + "la risposta tagl"
    assert rewritten(first + "\n" + second + third) == second
    assert rewritten(second) is None


def test_degenerate_at_finds_loops():
    assert degenerate_at("La Lega ha votato no [1].") is None
    assert degenerate_at("own own own own own own own") == 0
    assert degenerate_at("Testo. " + "**} " * 12) is not None


def test_party_and_house_names_leave_the_query():
    assert without_names("Fratelli d'Italia premierato") == "premierato"
    assert without_names("Movimento 5 Stelle legittima difesa") == "legittima difesa"
    assert topic("Cosa diceva Fratelli d'Italia sul premierato in Senato?") == "premierato"


def test_split_sentences_keeps_abbreviations():
    text = "Il ddl A.C. 1346 è passato [V1]. Il gruppo Centro dem. ha votato sì [V1]. Poi n. 3 voti."
    assert len(split_sentences(text)) == 3


def test_fix_plan_drops_a_guessed_party_for_a_speaker():
    p = fix_plan(plan(texts={"query": "fiducia", "families": ["m5s"], "speaker": "Conte"}),
                 "Cosa ha detto Giuseppe Conte alla Camera nel discorso per la fiducia del settembre 2019?")
    assert p["texts"]["families"] == []
    p = fix_plan(plan(texts={"query": "fiducia", "families": [], "speaker": "Conte"}),
                 "Cosa ha detto Conte del M5S sulla fiducia nel 2019?")
    assert p["texts"]["families"] == ["m5s"]


def test_fix_plan_vote_title_words():
    q = "Come ha votato Fratelli d'Italia sulla fiducia a Draghi?"
    assert fix_plan(plan(votes={"text": "fiducia", "confidence": True}), q)["votes"]["text"] is None
    q = "Come hanno votato i partiti sulla tagliola al ddl Zan?"
    p = fix_plan(plan(votes={"text": "dichiarazione dei diritti", "confidence": False}), q)
    assert p["votes"]["text"] == "orientamento sessuale"
    q = "Come hanno votato i partiti sul voto finale del taglio dei parlamentari alla Camera?"
    p = fix_plan(plan(votes={"text": "riduzione del numero dei parlamentari", "confidence": False}), q)
    assert p["votes"]["text"] == "riduzione del numero dei parlamentari"
    p = fix_plan(plan(votes={"text": "dichiarazione di non passare all'esame degli articoli"}), "Com'è finita?")
    assert p["votes"]["text"] is None
