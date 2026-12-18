"""79.19.40.35, part 8: the defects repaired with no switch -- grade words (8a), a removal that damages a sentence (8b),
half a citation (8c), the edition year in a law's name (8d), the line step's fallback (8e), the assisted party (8f), the
computed block on an offence whose event is a death (8g). Synthetic sentences, invented rulings and laws; no model, no
graph."""

import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.rag import analysis_step as A  # noqa: E402
from src.rag import corpus_laws as CL  # noqa: E402
from src.rag import followup as F  # noqa: E402
from src.rag import interactive_flow as IF  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

COPY_MD = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
GRADE = re.compile(r"\bgrad[oi]\s+\d")
HANDED = "Cass. pen., Sez. II, n. 12345/2025"


# --- 8a: no grade word in the writer's message, none attached to an article after the draft ----------------------------

def test_8a_the_status_lines_carry_no_grade_word():
    for status, shown in (("grado 3", "applicabile"), ("grado 2", "ipotesi possibile"),
                          ("grado 2, legge di una linea", "ipotesi possibile, legge di una linea"),
                          ("parte generale, grado 2", "parte generale, ipotesi possibile"),
                          ("parte generale, non graduato", "parte generale, non valutato"),
                          ("linea verificata (principale)", "linea verificata (principale)")):
        assert O.writer_status(status) == shown
    block = O.article_block({"label": "901 c.c.", "rubrica": "Rubrica inventata", "status": "grado 3",
                             "text": "Testo inventato."})
    assert "STATO: applicabile" in block and not GRADE.search(block)
    assert not GRADE.search(O.VERDICTS_RULE) and "«ipotesi possibile»" in O.VERDICTS_RULE


def test_8a_a_grade_attached_to_an_article_is_taken_out_after_the_draft():
    text, removed = O.grade_words_out("Il contratto è nullo (grado 3) e l'art. 1419 c.c. grado 2 si applica; vale "
                                      "anche l'art. 640 c.p., grado 3.")
    assert text == "Il contratto è nullo e l'art. 1419 c.c. si applica; vale anche l'art. 640 c.p."
    assert removed == ["(grado 3)", "grado 2", ", grado 3"]
    text, removed = O.grade_words_out("Il danno è di grado 2 secondo la tabella.")      # no article: untouched
    assert removed == [] and text == "Il danno è di grado 2 secondo la tabella."


# --- 8b: a removal takes a whole clause or the whole sentence -------------------------------------------------------------

def test_8b_the_joined_words_case_drops_the_whole_sentence():
    text, log = O.checks("Premessa. La Corte di Cassazione n. 99999/2024 ha confermato che il fatto sussiste.", [], "",
                         None)
    assert text == "Premessa." and "diha" not in text and "di ha" not in text
    assert log["unbounded_removed"][0]["why"] == O.UNBOUNDED_MIDDLE


def test_8b_an_ungrounded_handed_ruling_never_joins_two_words():
    sentence = f"La Corte di {HANDED} ha confermato che il fatto sussiste."
    text, log = O.checks(sentence, [], "", None, rulings=[HANDED], passages={HANDED: "Passaggio inventato sul pegno."})
    assert "diha" not in text and "di ha" not in text and log["rulings_ungrounded"]
    assert O.unbounded("La Corte di X ha confermato.", "La Corte diha confermato.") == O.UNBOUNDED_JOINED


def test_8b_bounded_removals_keep_the_sentence():
    for sentence, now in (("Il contratto è nullo (Cass. n. 1/2020).", "Il contratto è nullo."),
                          ("Secondo Cass. n. 1/2020 il contratto è nullo.", "Il contratto è nullo."),
                          ("Il contratto è nullo, come affermato da Cass. n. 1/2020.", "Il contratto è nullo.")):
        text, log = O.checks(sentence, [], "", None)
        assert text == now and not log["unbounded_removed"]


# --- 8c: half a citation --------------------------------------------------------------------------------------------------

def test_8c_the_ruling_that_stays_gets_its_full_estremi_and_the_bracket_is_repaired():
    whole = f"Il fatto integra il reato ({HANDED})."
    for sentence in ("Il fatto integra il reato (Cass. pen., Sez. V, n. 1/2020; n. 12345/2025).",
                     "Il fatto integra il reato (v. Cass. n. 1/2020, Sez. V; n. 12345/2025).",
                     "Il fatto integra il reato (Cass. pen. Sez. V n. 1/2020; n. 12345/2025).",
                     f"Il fatto integra il reato ({HANDED}; n. 1/2020)."):
        text, log = O.checks(sentence, [], "", None, rulings=[HANDED])
        assert text == whole and HANDED in log["rulings_cited"]


def test_8c_a_bare_number_alone_in_a_bracket_is_not_touched():
    text = O.ruling_brackets("La legge (n. 3/2020) si applica.", [HANDED], {"rulings_stripped": []})
    assert text == "La legge (n. 3/2020) si applica."


# --- 8d: the law's name without the edition year ---------------------------------------------------------------------------

def test_8d_an_unmapped_name_loses_its_edition_year():
    assert CL.cited_label("12 Legge Inventata sulle Cose 2026") == "12 Legge Inventata sulle Cose"
    assert CL.cited_label("12 Legge Inventata sulle Cose EDIZIONE 2023 co. 2") == "12 Legge Inventata sulle Cose co. 2"
    assert CL.cited_label("5 Circolare n. 9 del 17 dicembre 2013") == "5 Circolare n. 9 del 17 dicembre 2013"
    assert CL.cited_label("908 D.Lgs. 41/2031") == "908 D.Lgs. 41/2031"
    block = O.article_block({"label": "12 Legge Inventata sulle Cose 2026", "rubrica": "", "text": "Testo."})
    assert "2026" not in block


# --- 8e: never a non-candidate as the line ---------------------------------------------------------------------------------

def _failed(cands):
    return {"status": "malformed", "analysis": None, "line_step": {"candidates": [{"id": f"C{i + 1}", "article": a}
                                                                                   for i, a in enumerate(cands)]}}


def test_8e_a_line_that_is_not_a_candidate_is_never_the_line(monkeypatch):
    logged = []
    monkeypatch.setattr(A, "_log", lambda event, data: logged.append((event, data)))
    monkeypatch.setattr(A, "settled_line", lambda inp: {"articolo": "999 c.p.", "regola": A.SETTLED_RULE})
    line = A.view(_failed(["901 c.p.", "902 c.p."]), {"settled_charge": "999 c.p."})["analysis"]["linea_principale"]
    assert line["articolo"] is None and line["stato"] == A.UNDETERMINED
    event = next(d for e, d in logged if e == "analysis_step_fallback")
    assert event["not_a_candidate"] and event["candidates"] == ["901 c.p.", "902 c.p."]
    line = A.view(_failed(["999 c.p.", "902 c.p."]), {"settled_charge": "999 c.p."})["analysis"]["linea_principale"]
    assert line["articolo"] == "999 c.p."           # a candidate: as before
    line = A.view({"status": "malformed"}, {"settled_charge": "999 c.p."})["analysis"]["linea_principale"]
    assert line["articolo"] == "999 c.p."           # the old step (no candidates listed): as before


# --- 8f: the assisted party -------------------------------------------------------------------------------------------------

def _frame(monkeypatch, role, rito=None):
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "bound", lambda state, field, posture=None: {"ruolo": role, "rito": rito}.get(field))


def test_8f_a_verified_role_of_the_case_s_rito_settles_the_side(monkeypatch):
    _frame(monkeypatch, "imputato")
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "penale", "role": "imputato"}}
    cs = F.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "imputato" and not cs["unfit"] and "penale" in cs["views"]
    assert cs["by_role"]["added"] == ["penale"]


def test_8f_a_role_of_another_rito_does_not(monkeypatch):
    _frame(monkeypatch, "imputato", rito="civile")
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "civile"}}
    cs = F.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "" and cs["unfit"] == "imputato"


def test_8f_a_rule_s_guess_is_not_a_verified_role(monkeypatch):
    _frame(monkeypatch, None)
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "penale", "role": "imputato"}}
    cs = F.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "" and cs["unfit"] == "imputato"           # as before


def test_8f_the_question_offers_only_parties_who_can_have_a_lawyer():
    facts = {"parties": [{"name": "Alfa", "role": "indagato"}, {"name": "Beta", "role": "persona offesa"},
                         {"name": "Gamma", "role": "testimone"}, {"name": "Delta", "role": "pubblico ministero"},
                         {"name": "Epsilon", "role": "consulente tecnico d'ufficio"}]}
    q = IF.client_question(facts, case="Caso inventato.")
    assert q and q[0]["names"] == ["Alfa", "Beta"]
    civil = {"parties": [{"name": "Alfa", "role": "attore"}, {"name": "Beta", "role": "convenuto"},
                         {"name": "Gamma", "role": "testimone"}]}
    assert IF.client_question(civil, case="Caso inventato.")[0]["names"] == ["Alfa", "Beta"]


# --- 8g: no tenuità for an offence whose event is a death -----------------------------------------------------------------

def _tenuita(number):
    return next(r for r in LM.rite_statuses("reclusione da sei mesi a cinque anni", number)
                if r["id"] == "particolare_tenuita")


def test_8g_an_offence_whose_event_is_a_death_excludes_the_tenuita():
    got = _tenuita("589")
    assert got["status"] == LM.PRECLUDED and got["why"] == "excluded_event"
    assert "art. 131-bis, co. 2, c.p." in got["line"] and "possibile" not in got["line"]
    assert _tenuita("640")["status"] == LM.POSSIBLE           # another offence: as before
    row = next(r for r in LM.data()["riti_alternativi"] if r["id"] == "particolare_tenuita")
    assert row["excluded_by_event"]["status"] == "bozza — da approvare dall'avvocato"
    assert "excluded_by_event" in COPY_MD
