"""79.19.40.70: fixes to the line-choice slice -- the client check on the frame's list of sentences (CLIENT_LINE), the
wide plan's message, its lines and their sentences (LINE_WIDE), a typed article prepared as the candidates were
(LINE_CHOICE), the computed procedural items in the writer's message (PROCEDURAL_NOTE). Invented articles (9100-9103
c.c., 9200 c.p., 9300 c.p.p.), invented names and facts only: no real article text, no case tried before, no graph, no
model (every call a stub)."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import applicability  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_wide as LW  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402

S1 = "Tizio Neri ha concesso un prestito a Banca Gamma il 4 aprile 2031."                                    # invented
S2 = "Banca Gamma chiede la restituzione delle somme."                                                       # invented
S3 = "Il candidato, assunte le vesti del legale dell’istituto di credito, illustri le questioni."           # invented
CASE = f"{S1} {S2} {S3}"
SENTS = [{"id": "S1", "text": S1}, {"id": "S2", "text": S2}, {"id": "S3", "text": S3}]


@pytest.fixture(autouse=True)
def frame_on(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _framed(cliente, parti=None, ruolo=None):
    frame = {"cliente": cliente, "ruolo": ruolo if ruolo is not None else
             {"valore": "parte_attrice", "intake": "attore", "perche": "…", "citazione": ["…"]}}
    if parti is not None:
        frame["parti"] = parti
    return {"frame": {"frame": frame, case_frame.SETTLED: True}}


def _bank_state(cliente=None, parti=None, **extra):
    st = {"text": CASE, "request": "", "mode": "single_shot", "lang": "it", "sentences": copy.deepcopy(SENTS)}
    st.update(_framed(cliente if cliente is not None else {"nome": "Banca Gamma", "citazione": [S3]},
                      parti if parti is not None else [{"nome": "Banca Gamma", "lato": "cliente"},
                                                       {"nome": "Tizio Neri", "lato": "controparte"}]))
    st.update(extra)
    return st


# --- 1. CLIENT_LINE: the check ----------------------------------------------------------------------------------------

def test_a_list_of_sentences_one_in_the_case_with_the_name_passes(monkeypatch, logs):
    st = T69._state(**T69._framed({"nome": "Alfa Rossi", "citazione": [
        "Alfa Rossi non ha mai detto questo.", "assisto alfa rossi, che vuole essere risarcita"]}))
    rec = CL.check(st)
    assert rec["passed"] and rec["rule"] == CL.RULE_NAME and rec["sid"] == "S3"
    assert rec["frase"] == "assisto alfa rossi, che vuole essere risarcita"
    assert any(e == CL.EVENT and d.get("rule") == CL.RULE_NAME for e, d in logs)


def test_the_quote_folded_for_apostrophes_quote_marks_and_case():
    st = _bank_state(cliente={"nome": "Banca Gamma", "citazione": ["«Banca Gamma chiede la restituzione delle somme.»"]})
    assert CL.check(st)["passed"]
    st = _bank_state(cliente={"nome": "Tizio Neri", "citazione": [S3.replace("’", "'").upper()]},
                     parti=[{"nome": "Tizio Neri", "lato": "cliente"}, {"nome": "Banca Gamma", "lato": "controparte"}])
    assert CL.check(st)["passed"]       # the marker, no other party named in it


def test_the_assistance_marker_shows_the_client_the_sentence_refers_to(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = _bank_state()
    rec = CL.check(st)
    assert rec["passed"] and rec["rule"] == CL.RULE_SIGNAL and rec["ruolo"] == "parte attrice"
    assert CL.writer_line(st) == f"ASSISTITO: Banca Gamma, parte attrice — dal caso: «{' '.join(S3.split())}»"


@pytest.mark.parametrize("parti, passed", [
    ([{"nome": "Banca Gamma", "lato": "cliente"}, {"nome": "Tizio Neri", "lato": "cliente"}], True),  # two on its side
    ([], False),                                                                                    # no parties
])
def test_the_marker_needs_the_client_alone_on_its_side(parti, passed):
    rec = CL.check(_bank_state(parti=parti))     # 79.19.40.71 (2): the frame's side is no longer read; no party known
    assert rec["passed"] is passed and (rec["rule"] == CL.RULE_SIGNAL if passed else rec["why"] == CL.WHY_NOT_SHOWN)


def test_the_marker_fails_when_the_sentence_names_another_party():
    s = "Assunte le vesti del legale di Tizio Neri, il candidato illustri le questioni."            # invented
    st = _bank_state(cliente={"nome": "Banca Gamma", "citazione": [s]}, text=f"{CASE} {s}")
    rec = CL.check(st)
    assert not rec["passed"] and rec["why"] == CL.WHY_NOT_SHOWN


def test_none_of_the_sentences_in_the_case():
    rec = CL.check(_bank_state(cliente={"nome": "Banca Gamma", "citazione": ["Banca Gamma vince sempre."]}))
    assert not rec["passed"] and rec["why"] == CL.WHY_NOT_VERBATIM and rec["frame_client"]


def test_no_non_accertato_when_the_frame_has_a_client_and_nobody_asked(monkeypatch, logs):
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = _bank_state(cliente={"nome": "Banca Gamma", "citazione": ["Banca Gamma vince sempre."]})
    assert CL.writer_line(st) == ""
    assert any(e == CL.EVENT and d.get("step") == "writer_line_left_out" for e, d in logs)
    st = _bank_state(cliente={})        # the frame names no client: not established
    assert CL.writer_line(st) == ""     # 79.19.40.75 (2): and nobody asked -- no line
    st[CL.KEY] = {**st[CL.KEY], "how": CL.HOW_ASKED_UNSET}
    assert CL.writer_line(st) == "ASSISTITO: non accertato"


def test_asked_over_the_parties_when_the_facts_tag_one_the_client(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = _bank_state(cliente={"nome": "Banca Gamma", "citazione": ["Banca Gamma vince sempre."]})
    facts = {"parties": [{"name": "Banca Gamma", "role": "cliente, impresa"}, {"name": "Tizio Neri", "role": "privato"}]}
    monkeypatch.setattr(flow, "_facts", lambda analysis: facts)
    CL.check(st)
    q = CL._question(st)
    assert q and q["id"] == "parte_assistita" and set(q["names"]) == {"Banca Gamma", "Tizio Neri"}


def test_a_reply_naming_no_party_asked_once_then_the_answer_says_so(monkeypatch, logs):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = _bank_state(cliente={})
    st[LC.KEY] = {"status": LC.STATUS_CLIENT, "numbers": [1], "client_asked": 0,
                  "client_question": {"id": "parte_assistita", "text": "Chi assisti: Banca Gamma o Tizio Neri?",
                                      "names": ["Banca Gamma", "Tizio Neri"]}}
    first = CL.reply("procedi", st, 0.0)
    assert first["kind"] == LC.KIND_OFFER and first["answer"].startswith(CL.REASK)
    monkeypatch.setattr(flow, "write_answer", lambda s, n: ("PARERE", []))
    monkeypatch.setattr(flow, "single_shot_done", lambda s, t, c, n, t0, t1: {"answer": t, "kind": "answer"})
    out = CL.reply("procedi", st, 0.0)
    assert out["answer"] == f"{CL.NOT_SET_SAID}\n\nPARERE" and st[CL.KEY]["how"] == CL.HOW_ASKED_UNSET
    assert CL.writer_line(st) == "ASSISTITO: non accertato"
    assert CL.said(st, "ANCORA") == "ANCORA"            # said once
    assert any(e == CL.EVENT and d.get("step") == "not_established" for e, d in logs)


def test_the_client_said_once_after_the_lines_too(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = {CL.KEY: {"how": CL.HOW_ASKED_UNSET, "said": False}}
    assert CL.said(st, "PARERE").startswith(CL.NOT_SET_SAID) and CL.said(st, "PARERE") == "PARERE"
    monkeypatch.delenv("CLIENT_LINE")
    assert CL.said({CL.KEY: {"how": CL.HOW_ASKED_UNSET}}, "PARERE") == "PARERE"


# --- 2. LINE_WIDE: the message, the lines -----------------------------------------------------------------------------

def test_the_message_is_the_replay_s(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9101 c.c."], "general_part": [],
                                                      "grade3": ["9100 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})
    st = T69._state(questions=[{"id": "q1", "text": "Il caso non dice la data: puoi precisarla?"}])
    monkeypatch.setattr(O, "asked_questions", lambda s: ["Il depositario risponde?"])
    arts = LW.articles(st, T69._ctx(all_rows=copy.deepcopy(T69.ROWS)))
    human = LW.user_text(st, arts)
    lines = human.split("\n")
    assert lines[0] == "CASO:" and lines[1] == f"S1 {T69.S1}"
    assert "Domande poste: 1) Il depositario risponde?" in human
    assert "puoi precisarla" not in human                # the engine's open points are not the questions
    i = lines.index("ARTICOLI FORNITI (2):")
    assert lines[i + 1:i + 5] == ["", "ARTICOLO: 9100 c.c. — Custodia", "giudizio: sì", T69.TEXT_A]
    assert "giudizio: dipende" in human


def test_the_instruction_asks_two_entries_on_different_articles():
    assert "almeno due voci con ruolo «principale» o «subordinata», ciascuna su un articolo diverso" in LW.SYSTEM


@pytest.fixture
def labels_kind(monkeypatch):
    """9300 c.p.p. procedural, 9103 c.c. a remedy, 9200 c.p. an offence (invented)."""
    from src.rag import analysis_step as A, line_step as LS
    monkeypatch.setattr(LS, "procedural", lambda label: str(label).endswith("c.p.p."))
    monkeypatch.setattr(A, "is_remedy", lambda label, contractual=False: label == "9103 c.c.")
    monkeypatch.setattr(LS, "offence", lambda label: label == "9200 c.p.")


def test_procedural_remedy_and_rito_entries_are_no_line(labels_kind):
    st = T69._state(rito_procedure={"articles": ["9102 c.c."]})
    plan = [{"articolo": "9100 c.c.", "ruolo": "principale", "frase": "S2", "fatto": "perso"},
            {"articolo": "9300 c.p.p.", "ruolo": "subordinata", "frase": "S1", "fatto": "a"},
            {"articolo": "9103 c.c.", "ruolo": "subordinata", "frase": "S1", "fatto": "b"},
            {"articolo": "9102 c.c.", "ruolo": "subordinata", "frase": "S1", "fatto": "c"},
            {"articolo": "9101 c.c.", "ruolo": "subordinata", "frase": "S1", "fatto": "d"}]
    skipped = []
    got = LW.lines_of(st, plan, skipped)
    assert [x["articles"] for x in got] == [["9100 c.c."], ["9101 c.c."]]
    assert {x["articolo"]: x["why"] for x in skipped} == {"9300 c.p.p.": LW.NOT_LINE_PROCEDURAL,
                                                          "9103 c.c.": LW.NOT_LINE_REMEDY,
                                                          "9102 c.c.": LW.NOT_LINE_RITO}


def test_in_a_penal_view_only_offences_are_lines(labels_kind, monkeypatch):
    st = T69._state(frame={"frame": {"rito": {"valore": "penale", "intake": "penale"}}, case_frame.SETTLED: True})
    monkeypatch.setattr(case_frame, "enabled", lambda: True)
    monkeypatch.setattr(case_frame, "PENAL_RITI", ("penale",))
    plan = [{"articolo": "9200 c.p.", "ruolo": "principale", "frase": "S2"},
            {"articolo": "9101 c.c.", "ruolo": "subordinata", "frase": "S1"}]
    skipped = []
    assert [x["articles"] for x in LW.lines_of(st, plan, skipped)] == [["9200 c.p."]]
    assert skipped == [{"articolo": "9101 c.c.", "why": LW.NOT_LINE_NON_OFFENCE}]


def test_each_line_its_own_sentence_else_its_fact_as_plain_text():
    st = T69._state()
    plan = [{"articolo": "9100 c.c.", "ruolo": "principale", "frase": "S2", "fatto": "perso"},
            {"articolo": "9101 c.c.", "ruolo": "subordinata", "frase": "S2", "fatto": "Il depositante chiede"},
            {"articolo": "9102 c.c.", "ruolo": "subordinata", "frase": "", "fatto": "Ricevuto per errore."}]
    got = LW.lines_of(st, plan)
    assert got[0]["sentence"]["id"] == "S2" and got[1]["sentence"] is None and got[1]["fact"] == "Il depositante chiede"
    assert got[2]["sentence"] is None and got[2]["fact"] == "Ricevuto per errore."
    lines = [{**x, "id": f"L{i}", "rubriche": {}} for i, x in enumerate(got, 1)]
    text = LC.offer_text(lines)
    assert "— Il depositante chiede." in text and "«Il depositante chiede" not in text
    assert "— Ricevuto per errore." in text and text.count("«") == 1


def test_one_line_from_the_plan_topped_up_from_today_s_step(monkeypatch, logs):
    monkeypatch.setenv("LINE_WIDE", "true")
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9101 c.c."], "general_part": [],
                                                      "grade3": ["9100 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})
    monkeypatch.setattr(LW, "_default_call", lambda m, k: '{"piano": [{"articolo": "9100 c.c.", "ruolo": "principale",'
                                                          ' "frase": "S2"}]}')
    st = T69._state()
    lines, source, meta = LC.offered_lines(st, T69._ctx(all_rows=copy.deepcopy(T69.ROWS)))
    assert source == LC.SOURCE_WIDE and [x["articles"] for x in lines] == [["9100 c.c."], ["9101 c.c."]]
    assert meta["filled"] == [["9101 c.c."]]
    wide = next(d for e, d in logs if e == LW.EVENT)
    assert wide["replies"] and wide["not_offered"] == []


def test_a_sentence_repeated_by_today_s_step_shown_once(monkeypatch):
    st = T69._state()
    monkeypatch.setattr(LC, "fit_sentence", lambda state, a: {"id": "S2", "text": T69.S2})
    lines, source, _ = LC.offered_lines(st, T69._ctx())
    assert source == LC.SOURCE_OLD and lines[0]["sentence"]["id"] == "S2" and lines[1]["sentence"] is None


def test_the_slice_s_events_are_logged_whole():
    for e in ("line_wide", "line_choice", "client_line", "client_line_log_only", "intervals", "line_hint_departure"):
        assert e in verbose_logger.JSON_EVENTS


# --- 3. LINE_CHOICE: the typed article --------------------------------------------------------------------------------

def test_a_reply_of_only_references_carries_no_words():
    lines = [{"id": "L1", "articles": ["9100 c.c."]}]
    assert LC.read_reply("art. 9102 c.c.", lines)["words"] == ""
    assert LC.read_reply("artt. 9101 e 9102 c.c.", lines)["words"] == ""
    assert LC.read_reply("art. 9102 c.c., il quadro va restituito", lines)["words"] == \
        "art. 9102 c.c., il quadro va restituito"


def test_a_typed_article_gets_the_fit_as_the_candidates(monkeypatch):
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    st = T69._state()
    asked = []

    def judge(state, posture, labels, have):
        asked.append((labels, sorted(have)))
        return {"9102 c.c.": {"fit": "dipende", "state": "verified"}}
    got = LC.typed_fit(st, T69._ctx(all_rows=copy.deepcopy(T69.ROWS)), "9102 c.c.", judge)
    assert got["fit"] == "dipende" and got["calls"] == 1 and asked[0][0] == ["9102 c.c."]
    assert st["applicability"]["verdicts"]["9102 c.c."]["fit"] == "dipende"
    again = LC.typed_fit(st, T69._ctx(), "9102 c.c.", lambda *a: pytest.fail("judged twice"))
    assert again["fit"] is None and again["why"] == "già giudicato"


def test_a_procedural_typed_article_is_not_judged(monkeypatch):
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    monkeypatch.setattr(O, "procedure_article", lambda label, rec=None: True)
    got = LC.typed_fit(T69._state(), T69._ctx(), "9300 c.p.p.", lambda *a: pytest.fail("judged"))
    assert got["calls"] == 0 and got["why"] == "articolo processuale: non giudicato"


def test_the_resume_prepares_the_typed_article(monkeypatch, logs):
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [copy.deepcopy(T69.ROWS[2])])

    def build(state, label, row, seconds):
        state["records"][label] = {"grade": 2, "rubrica": "Cosa ricevuta per errore", "requisites": []}
        return state["records"][label], ""
    monkeypatch.setattr(flow, "line_record", build)
    monkeypatch.setattr(flow, "_co_cited_judge", lambda s, p, labels, have: {labels[0]: {"fit": "si",
                                                                                         "state": "verified"}})
    monkeypatch.setattr(flow, "_answer_finish", lambda st, n, ctx: ("PARERE", []))
    monkeypatch.setattr(flow, "single_shot_done", lambda st, t, c, n, t0, t1: {"answer": t})
    st, _ = T69._paused()
    LC.reply("art. 9102 c.c.", st, 0.0)
    applied = next(d for e, d in logs if e == LC.EVENT and d.get("step") == "applied")
    entry = applied["added"][0]
    assert entry["article"] == "9102 c.c." and entry["record"] and entry["fit"]["fit"] == "si"
    assert st["applicability"]["verdicts"]["9102 c.c."]["state"] == "verified"
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert LC.writer_block(st) == "LINEA SCELTA DALL'AVVOCATO (vincolante): art. 9102 c.c."


# --- 4. PROCEDURAL_NOTE: the computed items in the writer's message ---------------------------------------------------

BLOCK = "**Termini**\n\n- prescrizione: termine di 10 anni DECORSO (dal 2031), art. 9101 c.c.\n- altro: NON DECORSO"


def test_off_the_block_and_the_rules_unchanged():
    assert O.procedural_shown(BLOCK) == BLOCK and O.procedural_rule(BLOCK) == ""


def test_on_each_term_status_to_verify_and_the_rule(monkeypatch):
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    shown = O.procedural_shown(BLOCK)
    assert "10 anni DECORSO (da verificare) (dal 2031)" in shown and shown.endswith("NON DECORSO (da verificare)")
    assert O.procedural_shown(shown) == shown            # never twice
    assert O.procedural_rule(BLOCK) == O.PROCEDURAL_RULE and O.procedural_rule("") == ""
    assert "non fondarvi consigli" in O.PROCEDURAL_RULE and "punti da verificare" in O.PROCEDURAL_RULE


def test_the_writer_gets_the_rule_and_the_marked_block_the_section_unchanged(monkeypatch):
    import inspect
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    src = inspect.getsource(O.write)
    # 79.19.40.72 (4): the block shown is proc_shown -- .70's marked block, or procedure_out's with PROCEDURAL_NOTE on
    assert "proc_shown = procedural_shown(rendered)" in src and "human_message(case, ts, proc_shown" in src \
        and "rules59 += procedural_rule(rendered)" in src
    final = O.final_text("Corpo del parere.", BLOCK)
    assert "DECORSO (da verificare)" not in final and O.PROCEDURAL_NOTE_TEXT in final and "10 anni DECORSO" in final


def test_copy_rows_for_the_new_strings():
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("NOT_SET_SAID", "WHY_NOT_SHOWN", "OFFER_WHY_FACT", "PROCEDURAL_RULE", "TERM_UNVERIFIED",
                 "NOT_LINE_PROCEDURAL", "NO_TEXT"):
        assert name in copy_doc
