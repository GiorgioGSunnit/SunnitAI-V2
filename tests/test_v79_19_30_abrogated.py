"""v79.19.30 (1 Dec): the plain article path's abrogated-article guard (src/rag/abrogated_answer.py) -- an article whose
Section is a repeal note is answered by the note alone: abrogated, the note quoted, what replaced it when the note says,
no synthesis from the other rows, no model call. The codes' own note wordings; synthetic rulings; the model stubbed.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import abrogated_answer as AB  # noqa: E402
from src.rag import article_text  # noqa: E402
from src.rag.nodes import synthesis  # noqa: E402

NOTE_100 = ("(1) L’articolo che recitava: “Recidiva facoltativa. Il giudice, salvo che si tratti \ndi reati della stessa "
            "indole, ha facoltà di escludere la recidiva fra delitti e \ncontravvenzioni.” è stato abrogato dall'art. 10, "
            "D.L. n. \n99/1974.")
TEXT_2043 = ("Qualunque fatto doloso o colposo, che cagiona ad altri un danno ingiusto, obbliga colui che ha commesso il fatto "
             "a risarcire il danno.")
CP = {"id": "doc-cp", "name": "Codice Penale 2026", "document_type": "primary"}
CC = {"id": "doc-cc", "name": "Codice Civile 2026", "document_type": "primary"}
RULING = {"d": {"id": "doc-r1", "name": "Sentenza n. 1/2026 (sintetica)", "document_type": "interpretation"},
          "s": {"name": "1", "plain_text": "Caso inventato: il concorso di persone richiede la coscienza e volontà ..."},
          "_source": "ruling_support"}


def _router_rows(doc, number, text):
    """The article router's rows for article N of one code, as read (before fill_from_rows)."""
    return [{"d": dict(doc), "s": {"name": name, "plain_text": text, "type": kind}, "_source": "bm25"}
            for name, kind in ((number, "Articolo"), (f"{number}.0.0", "Sottocomma"))]


def _routed(doc, number, text):
    """(state as synthesis sees it, the router's repeals): the router's order -- repeals, then fill_from_rows,
    canonical_only -- then the rulings source_tiers adds beside the rows."""
    rows = _router_rows(doc, number, text)
    reps = AB.repeals(number, rows)
    article_text.fill_from_rows(number, rows)
    rows = article_text.canonical_only(number, rows)
    return {"query": f"articolo {number}", "session_language": "it", "deliverable": "cenni",
            "article_router_fired": True, "bm25_from_article_lookup": True, "abrogated_articles": reps,
            "raw_result": rows + [dict(RULING)]}, reps


@pytest.fixture
def no_model(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the model was called")
    monkeypatch.setattr(synthesis, "_call_chat", refuse)
    monkeypatch.setattr(synthesis, "rerank_results", refuse)


def test_articolo_100_codice_penale_is_answered_abrogated_with_its_note_only(no_model):
    state, reps = _routed(CP, "100", NOTE_100)
    assert state["raw_result"][0]["s"]["plain_text"] == "(abrogato)"     # what the router's fill leaves: the note kept apart
    out = synthesis.synthesize_answer(state)
    answer = out["answer"]
    assert answer.startswith("L'art. 100 c.p. è abrogato.")
    assert "La nota del codice: «L’articolo che recitava: “Recidiva facoltativa." in answer
    assert "è stato abrogato dall'art. 10, D.L. n. 99/1974.»" in answer
    assert "concorso" not in answer and "Sentenza" not in answer         # nothing from the rulings beside it
    assert [c["document_name"] for c in out["citations"]] == ["Codice Penale 2026"]
    assert reps[0]["by"] == "dall'art. 10, D.L. n. 99/1974" and reps[0]["replaced_by"] == ""


def test_art_2043_cc_is_unchanged():
    state, reps = _routed(CC, "2043", TEXT_2043)
    assert reps == [] and AB.guard(state) is None
    assert state["raw_result"][0]["s"]["plain_text"].startswith("Qualunque fatto doloso")


def test_what_replaced_it_when_the_note_says():
    note = ("(1) L'articolo che recitava: “Il giudice sostituito provvede ...” è stato abrogato dall'art. 3 della L. 1/2000 "
            "e sostituito dall'art. 5 della medesima legge.")
    rep = AB.repeal_of(AB.note_of(note))
    assert rep["by"].startswith("dall'art. 3 della L. 1/2000")
    assert rep["replaced_by"] == "sostituito dall'art. 5 della medesima legge"     # never the quoted old text's «sostituito»
    text = AB.answer_text([{"doc_name": "Codice Penale 2026", "article": "9", "note": AB.note_of(note), **rep}])
    assert text.endswith("Secondo la nota, la disciplina è stata sostituita: «sostituito dall'art. 5 della medesima legge».")


@pytest.mark.parametrize("text", [
    NOTE_100,
    "(1) L’articolo: “Divieto di adozione ...” è stato abrogato dal D.Lgs.Lgt. 14 settembre 1944, n. 287.",
    "(1) L’articolo “Nuove nozze ...” è stato abrogato dal D.Lgs.Lgt. 14 settembre 1944, n. 287.",
    "(1) Articolo abrogato dall’art. 44 della L 16 dicembre 1999, n. 479.",
    "(1) “Durata dell’ipoteca ... del medesimo.” Articolo abrogato dall'art. 209, L. 19 maggio 1975, n. 151.",
    "(1) (1) L'articolo che così recitava: \"La sezione ...\" è stato abrogato dall'art. 1 della L. 2/2000.",
    "(abrogato)",
])
def test_the_codes_repeal_notes(text):
    assert AB.note_of(text)


@pytest.mark.parametrize("text", [
    TEXT_2043,
    "1. La parte che ha diritto di appellare ... (1) Il comma 3 è stato abrogato dall'art. 2 della L. 3/2001.",
    "[Chiunque omette di impartire l'istruzione ...] (1) Vedi gli artt. 1 e 8, L. 31 dicembre 1962.",
    "(1) Le parole «entro tre giorni» sono state sostituite dalle seguenti: «entro cinque giorni».",
])
def test_a_live_article_or_a_note_that_only_mentions_a_repeal_is_none(text):
    assert AB.note_of(text) == ""


def test_one_live_article_among_those_looked_up_means_no_guard():
    s100, reps = _routed(CP, "100", NOTE_100)
    s2043, _ = _routed(CC, "2043", TEXT_2043)
    state = {**s100, "raw_result": s100["raw_result"] + s2043["raw_result"]}
    assert AB.guard(state) is None


def test_the_router_keeps_the_note_before_its_fill():
    src = (ROOT / "src" / "rag" / "nodes" / "retrieval.py").read_text(encoding="utf-8")
    assert src.index("abrogated_answer.repeals(article_number, data)") < src.index("fill_from_rows(article_number, data)")
    assert '"abrogated_articles": abrogated,' in src


def test_the_repealing_act_is_read_past_its_abbreviations():
    note = AB.note_of("(1) L’articolo “Nuove nozze ...” è stato abrogato dal D.Lgs.Lgt. 14 settembre 1944, n. 287.")
    assert AB.repeal_of(note)["by"] == "dal D.Lgs.Lgt. 14 settembre 1944, n. 287"


@pytest.mark.parametrize("note", [
    "(1) L'articolo che recitava: “...” è stato abrogato dall'art. 2 della L. 9/2000. La rubrica è stata sostituita dall'art. 3.",
    "(1) L'articolo che recitava: “...” è stato abrogato dall'art. 1 della L. 1/1948, che ha sostituito la pena di morte con "
    "l'ergastolo.",
])
def test_only_what_replaced_the_article_is_a_replacement(note):
    assert AB.repeal_of(AB.note_of(note))["replaced_by"] == ""


def test_a_note_cut_across_the_articles_sections_is_read_whole(no_model):
    rows = [{"d": dict(CP), "s": {"name": "688.0.0", "plain_text": "(1) L’articolo che recitava: “Certificati del casellario."},
             "_source": "bm25"},
            {"d": dict(CP), "s": {"name": "688.1.0", "plain_text": "Ogni organo avente giurisdizione penale ...” è stato "
                                                                   "abrogato dall'art. 52 del D.P.R. 14 novembre 2002, n. 313."},
             "_source": "bm25"}]
    reps = AB.repeals("688", rows)
    assert reps and reps[0]["by"] == "dall'art. 52 del D.P.R. 14 novembre 2002, n. 313"
