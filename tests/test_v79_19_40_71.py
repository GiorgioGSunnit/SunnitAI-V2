"""79.19.40.71: the offered lines by code from retrieval's ranking (LINE_RANKED), the client named only by a description
(CLIENT_LINE), the intervals in years, months and days and the opinion's terms checked against them
(INTERVALS_COMPUTED). Invented articles (9100-9106 c.c., 9200-9201 c.p., 9300 c.p.p.), invented names, dates and facts
only: no real article text, no case tried before, no graph, no model (every call a stub)."""
import copy
import datetime as dt
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import intervals as IV  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_step as LS  # noqa: E402
from src.rag import line_wide as LW  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_70 as T70  # noqa: E402


@pytest.fixture(autouse=True)
def frame_on(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


@pytest.fixture
def ranked_on(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("LINE_RANKED", "true")


def _ranked_state(**extra):
    """The lead 9100 with 9103 charged (the settled charge's road), subordinates 9103 and 9106; grade-3 records 9100,
    9101, 9102, 9104, 9105 (9105 dropped); retrieval's order 9102, 9104, 9100, 9101, 9105."""
    st = T69._state()
    st["records"] = {"9100 c.c.": {"grade": 3}, "9101 c.c.": {"grade": 3, "rubrica": "Restituzione"},
                     "9102 c.c.": {"grade": 3, "rubrica": "Cosa ricevuta per errore"}, "9103 c.c.": {"grade": 2},
                     "9104 c.c.": {"grade": 3}, "9105 c.c.": {"grade": 3, "dropped": True}, "9106 c.c.": {"grade": 2}}
    st["retrieved"] = ["9102 c.c.", "9104 c.c.", "9100 c.c.", "9101 c.c.", "9105 c.c."]
    st["applicability"]["judgments"] += [
        {"article": "9102 c.c.", "fit": "si", "state": "verified", "cita_fatti": ["S2", "S3"]},
        {"article": "9104 c.c.", "fit": "si", "state": "verified", "cita_fatti": ["S2"]}]
    st.update(extra)
    return st


def _ranked_verified(subs=None):
    settled = str((LS.config().get("roads") or {}).get("settled_charge") or "addebito definito")
    return {"status": "ok", "analysis": {
        "linea_principale": {"articolo": "9100 c.c."},
        "linee_subordinate": subs if subs is not None else [{"articolo": "9103 c.c.", "strada": settled},
                                                            {"articolo": "9106 c.c.", "strada": "grado 2"}]}}


# --- 1. LINE_RANKED ---------------------------------------------------------------------------------------------------

def test_off_by_default_and_needs_line_choice(monkeypatch):
    assert LC.ranked() is False
    monkeypatch.setenv("LINE_RANKED", "true")
    assert LC.ranked() is False             # without LINE_CHOICE
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert LC.ranked() is True


def test_the_lead_with_its_charged_then_grade_3_by_rank(ranked_on):
    got = LC.ranked_lines(_ranked_state(), _ranked_verified())
    assert [x["articles"] for x in got] == [["9100 c.c.", "9103 c.c."], ["9102 c.c."], ["9104 c.c."], ["9101 c.c."]]
    assert [x["from"] for x in got] == [LC.FROM_LEAD, LC.FROM_GRADE3, LC.FROM_GRADE3, LC.FROM_GRADE3]
    assert [x["rank"] for x in got] == [3, 1, 2, 4] and [x["grade"] for x in got] == [3, 3, 3, 3]
    assert all(x["why"] == "" and not x.get("fact") for x in got)      # never a generated reason


def test_subordinates_fill_the_room_left(ranked_on):
    st = _ranked_state()
    for label in ("9102 c.c.", "9104 c.c."):
        st["records"][label]["grade"] = 2
    got = LC.ranked_lines(st, _ranked_verified())
    assert [x["articles"] for x in got] == [["9100 c.c.", "9103 c.c."], ["9101 c.c."], ["9106 c.c."]]
    assert got[2]["from"] == LC.FROM_SUB and got[2]["grade"] == 2


def test_four_lines_at_most_three_by_rank():
    st = _ranked_state()
    st["records"].update({"9107 c.c.": {"grade": 3}, "9108 c.c.": {"grade": 3}})
    got = LC.ranked_lines(st, _ranked_verified(subs=[]))
    assert len(got) == 4 and [x["from"] for x in got].count(LC.FROM_GRADE3) == 3


def test_an_unranked_grade_3_comes_after_the_ranked():
    st = _ranked_state()
    st["records"] = {"9100 c.c.": {"grade": 3}, "9109 c.c.": {"grade": 3}, "9101 c.c.": {"grade": 3}}
    got = LC.ranked_lines(st, _ranked_verified(subs=[]))
    assert [x["articles"][0] for x in got] == ["9100 c.c.", "9101 c.c.", "9109 c.c."] and got[2]["rank"] is None


def test_procedural_and_remedy_articles_are_offered(monkeypatch):
    from src.rag import analysis_step as A
    monkeypatch.setattr(LS, "procedural", lambda label: str(label).endswith("c.p.p."))
    monkeypatch.setattr(A, "is_remedy", lambda label, contractual=False: label == "9104 c.c.")
    st = _ranked_state()
    st["records"]["9300 c.p.p."] = {"grade": 3}
    st["retrieved"] = ["9300 c.p.p."] + st["retrieved"]
    got = LC.ranked_lines(st, _ranked_verified(subs=[]))
    assert ["9300 c.p.p."] in [x["articles"] for x in got] and ["9104 c.c."] in [x["articles"] for x in got]


def test_in_a_penal_frame_an_article_not_an_offence_is_not_offered(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)
    monkeypatch.setattr(case_frame, "PENAL_RITI", ("penale",))
    monkeypatch.setattr(LS, "offence", lambda label: str(label).endswith("c.p."))
    st = _ranked_state(frame={"frame": {"rito": {"valore": "penale", "intake": "penale"}}, case_frame.SETTLED: True})
    st["records"] = {"9200 c.p.": {"grade": 3}, "9201 c.p.": {"grade": 3}, "9101 c.c.": {"grade": 3}}
    verified = {"analysis": {"linea_principale": {"articolo": "9200 c.p."},
                             "linee_subordinate": [{"articolo": "9102 c.c."}]}}
    skipped = []
    got = LC.ranked_lines(st, verified, skipped)
    assert [x["articles"] for x in got] == [["9200 c.p."], ["9201 c.p."]]
    assert {x["articolo"] for x in skipped} == {"9101 c.c.", "9102 c.c."}
    assert all(x["why"] == LC.NOT_OFFERED_NON_OFFENCE for x in skipped)


def test_each_line_the_first_fit_cited_sentence_not_used_else_none():
    got = LC.ranked_lines(_ranked_state(), _ranked_verified())
    by = {x["articles"][0]: x["sentence"] for x in got}
    assert by["9100 c.c."]["id"] == "S2"                         # the lead's fit cites S2
    assert by["9102 c.c."]["id"] == "S3"                         # S2 used: its next cited id
    assert by["9104 c.c."] is None                               # only S2, used: article and rubrica only
    assert by["9101 c.c."]["id"] == "S1"                         # S9 is no case sentence
    assert by["9101 c.c."]["text"] == T69.S1


def test_the_offer_is_built_without_the_wide_call(ranked_on, monkeypatch, logs):
    monkeypatch.setenv("LINE_WIDE", "true")
    monkeypatch.setattr(LW, "plan", lambda *a, **k: pytest.fail("LINE_WIDE called"))
    st = _ranked_state()
    lines, source, meta = LC.offered_lines(st, T69._ctx(verified=_ranked_verified(), all_rows=copy.deepcopy(T69.ROWS)))
    assert source == LC.SOURCE_RANKED and len(lines) == 4 and [x["id"] for x in lines] == ["L1", "L2", "L3", "L4"]
    assert lines[0]["rubriche"] == {"9100 c.c.": "Custodia"} and lines[1]["rubriche"] == {"9102 c.c.":
                                                                                           "Cosa ricevuta per errore"}
    text = LC.offer_text(lines)
    assert text.startswith("Il caso può reggersi su quattro linee.") and "Oppure l'art. 9101 c.c. (Restituzione)" in text
    assert "l'art. 9104 c.c." in text and text.count("«") == 3       # three lines a sentence, 9104 none


def test_the_offered_lines_logged_with_source_rank_and_grade(ranked_on, monkeypatch, logs):
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])
    st = _ranked_state()
    assert LC.after_step(st, [1], T69._ctx(verified=_ranked_verified())) == ("", [])
    offered = next(d for e, d in logs if e == LC.EVENT and d.get("step") == "offered")
    assert offered["source"] == LC.SOURCE_RANKED
    assert [(x["from"], x["rank"], x["grade"]) for x in offered["lines"]] == [
        (LC.FROM_LEAD, 3, 3), (LC.FROM_GRADE3, 1, 3), (LC.FROM_GRADE3, 2, 3), (LC.FROM_GRADE3, 4, 3)]


def test_off_the_lines_carry_no_new_keys(monkeypatch):
    lines, source, _ = LC.offered_lines(T69._state(), T69._ctx())
    assert source == LC.SOURCE_OLD and all(set(x) == {"id", "articles", "rubriche", "sentence", "fact", "why"}
                                           for x in lines)


def test_the_fourth_line_read_only_when_offered():
    four = [{"id": f"L{i}", "articles": [f"910{i} c.c."]} for i in range(1, 5)]
    assert LC.read_reply("la quarta", four)["line"] == "L4" and LC.read_reply("la quarta", four)["words"] == ""
    assert LC.read_reply("linea:L4", four)["line"] == "L4"
    three = four[:3]
    assert LC.read_reply("la quarta", three)["line"] == "" and LC.read_reply("la quarta", three)["how"] == "unclear"


def test_the_chosen_fourth_line_is_applied(monkeypatch):
    four = [{"id": f"L{i}", "articles": [f"910{i} c.c."]} for i in range(1, 5)]
    st = {LC.KEY: {"lines": four}}
    assert LC.chosen_articles(st, {"line": "L4", "articles": []}) == ["9104 c.c."]


# --- 2. CLIENT_LINE: a client named only by a description -------------------------------------------------------------

def _described(monkeypatch, facts_parties, parti=None):
    st = T70._bank_state(parti=parti)
    monkeypatch.setattr(flow, "_facts", lambda analysis: {"parties": facts_parties})
    return st


def test_the_client_by_its_description_in_the_facts_passes(monkeypatch):
    """k2's r0871 failure, invented: the facts list the client's description as a party of its own."""
    st = _described(monkeypatch, [{"name": "Tizio Neri", "role": "privato"},
                                  {"name": "Banca Gamma", "role": "controparte, impresa"},
                                  {"name": "l'istituto di credito", "role": "cliente, consumatore"}])
    rec = CL.check(st)
    assert rec["passed"] and rec["rule"] == CL.RULE_SIGNAL and rec["sid"] == "S3"


def test_the_frame_side_is_not_read(monkeypatch):
    st = _described(monkeypatch, [], parti=[{"nome": "Banca Gamma", "lato": "cliente"},
                                            {"nome": "Tizio Neri", "lato": "cliente"}])
    assert CL.check(st)["passed"]


def test_another_party_named_in_the_sentence_still_fails(monkeypatch):
    s = "Il candidato, assunte le vesti del legale di Tizio Neri, illustri le questioni."           # invented
    st = _described(monkeypatch, [{"name": "Tizio Neri", "role": "privato"}])
    st["frame"]["frame"]["cliente"] = {"nome": "Banca Gamma", "citazione": [s]}
    st["text"] = f"{T70.CASE} {s}"
    rec = CL.check(st)
    assert not rec["passed"] and rec["why"] == CL.WHY_NOT_SHOWN


def test_a_party_known_only_from_the_facts_named_fails(monkeypatch):
    s = "Il candidato, assunte le vesti del legale di Caio Verdi, illustri le questioni."           # invented
    st = _described(monkeypatch, [{"name": "Caio Verdi", "role": "privato"}], parti=[])
    st["frame"]["frame"]["cliente"] = {"nome": "Banca Gamma", "citazione": [s]}
    st["text"] = f"{T70.CASE} {s}"
    assert not CL.check(st)["passed"]


def test_no_party_known_at_all_is_not_shown(monkeypatch):
    st = _described(monkeypatch, [], parti=[])
    rec = CL.check(st)
    assert not rec["passed"] and rec["why"] == CL.WHY_NOT_SHOWN


def test_a_name_is_a_capitalised_word():
    assert CL._proper("Tizio") and CL._proper("Banca Alfa") and CL._proper("L'Istituto Beta")
    assert not CL._proper("l'istituto di credito") and not CL._proper("il candidato") and not CL._proper("L'ente")


# --- 3. INTERVALS_COMPUTED: the wording ------------------------------------------------------------------------------

def test_years_months_and_days_with_a_plain_comparison():
    day = lambda *a: (dt.date(*a),) * 2       # noqa: E731
    assert IV.span(day(2030, 3, 3), day(2031, 5, 30)) == "1 anno, 2 mesi e 27 giorni (453 giorni): più di un anno"
    assert IV.span(day(2030, 3, 3), day(2032, 3, 3)) == "2 anni (731 giorni): esattamente 2 anni"
    assert IV.span(day(2030, 3, 3), day(2030, 6, 10)) == "3 mesi e 7 giorni (99 giorni): più di 3 mesi"
    assert IV.span(day(2030, 1, 31), day(2030, 2, 28)) == "28 giorni (28 giorni): meno di un mese"
    assert IV.span(day(2030, 3, 3), day(2030, 4, 3)) == "1 mese (31 giorni): esattamente un mese"
    assert "mesi interi" not in IV.span(day(2030, 3, 3), day(2031, 5, 30))


def test_a_range_both_ends_and_the_comparison_when_they_agree():
    a = (dt.date(2030, 3, 3),) * 2
    got = IV.span(a, (dt.date(2031, 6, 1), dt.date(2031, 6, 30)))
    assert got == ("tra 1 anno, 2 mesi e 29 giorni (455 giorni) e 1 anno, 3 mesi e 27 giorni (484 giorni): "
                   "più di un anno (data nota solo al mese o all'anno)")
    got = IV.span(a, (dt.date(2031, 1, 1), dt.date(2031, 12, 31)))     # «più di 9 mesi» / «più di un anno»: none
    assert got == ("tra 9 mesi e 29 giorni (304 giorni) e 1 anno, 9 mesi e 28 giorni (668 giorni) "
                   "(data nota solo al mese o all'anno)")


# --- 3. INTERVALS_COMPUTED: the term check --------------------------------------------------------------------------

EVENTS = {"events": [{"sid": "S4", "written": "3 marzo 2030", "earliest": "2030-03-03", "latest": "2030-03-03"},
                     {"sid": "S4", "written": "30 maggio 2031", "earliest": "2031-05-30", "latest": "2031-05-30"},
                     {"sid": "S5", "written": "giugno 2030", "earliest": "2030-06-01", "latest": "2030-06-30"}],
          "reference": "2032-01-10"}
KEPT = ("- **Azione:** la richiesta va presentata entro il termine di un anno dall'iscrizione (art. 9300 c.p.p.). "
        "Il termine è rispettato (iscrizione il 3 marzo 2030, richiesta il 30 maggio 2031). Altro.")
NOTE = "[verifica: tra il 3 marzo 2030 e il 30 maggio 2031 corrono 453 giorni, più di un anno]"


@pytest.fixture
def iv_on(monkeypatch):
    monkeypatch.setenv("INTERVALS_COMPUTED", "true")


def _st():
    return {"intervals": copy.deepcopy(EVENTS)}


def test_off_nothing_read():
    assert IV.term_notes(KEPT, _st()) == (KEPT, [])


def test_a_term_said_respected_against_the_interval_gets_the_note(iv_on, logs):
    text = f"Premessa.\n\n{KEPT}\n- Un altro punto, entro sei mesi."
    got, notes = IV.term_notes(text, _st())
    assert got == f"Premessa.\n\n{KEPT} {NOTE}\n- Un altro punto, entro sei mesi."
    assert notes[0]["said"] == IV.KEPT and notes[0]["computed"] == IV.LAPSED
    assert any(e == IV.EVENT and d.get("step") == IV.TERM_EVENT for e, d in logs)


def test_a_term_said_lapsed_against_the_interval(iv_on):
    text = "Il ricorso andava proposto entro due anni: il termine è scaduto (atto del 3 marzo 2030, ricorso del 30 maggio 2031)."
    got, _ = IV.term_notes(text, _st())
    assert got.endswith("[verifica: tra il 3 marzo 2030 e il 30 maggio 2031 corrono 453 giorni, non più di due anni]")


@pytest.mark.parametrize("text", [
    "Il termine di un anno è decorso: iscrizione il 3 marzo 2030, richiesta il 30 maggio 2031.",          # agrees
    "Entro quindici mesi il termine è rispettato: il 3 marzo 2030 e il 30 maggio 2031.",                 # agrees
    "Entro un anno. Il termine è rispettato.\n\nIscrizione il 3 marzo 2030, richiesta il 30 maggio 2031.",  # two paragraphs
    "Entro un anno il termine è rispettato: il 3 marzo 2030 e il 30 maggio 2031, poi il 4 aprile 2031.",   # a third date
    "Entro un anno il termine è rispettato: il 3 marzo 2030 e il 5 maggio 2031.",                          # not an event
    "Entro un anno o entro sei mesi è rispettato: il 3 marzo 2030 e il 30 maggio 2031.",                  # two terms
    "Entro un anno: il termine non è rispettato ma non è decorso (3 marzo 2030, 30 maggio 2031).",        # both sides
    "Entro un anno dal 3 marzo 2030 la richiesta del 30 maggio 2031.",                                    # no claim
])
def test_anything_less_certain_is_left_alone(iv_on, text):
    assert IV.term_notes(text, _st()) == (text, [])


def test_the_negations_read():
    assert IV.claim("Il termine non è decorso.") == IV.KEPT
    assert IV.claim("Il termine non è stato rispettato.") == IV.LAPSED
    assert IV.claim("La richiesta è tempestiva.") == IV.KEPT
    assert IV.claim("La richiesta è tardiva.") == IV.LAPSED
    assert IV.claim("Nulla sul termine.") == ""


def test_a_range_only_when_the_whole_range_is_on_the_other_side(iv_on):
    over = "Entro due mesi il ricorso è tempestivo: atto del 3 marzo 2030, ricorso a giugno 2030."
    got, notes = IV.term_notes(over, _st())
    assert notes and got.endswith("[verifica: tra il 3 marzo 2030 e giugno 2030 corrono tra 90 e 119 giorni, "
                                  "più di due mesi]")
    within = "Entro centoventi giorni il ricorso è tardivo: atto del 3 marzo 2030, ricorso a giugno 2030."
    assert IV.term_notes(within, _st())[0].endswith("non più di centoventi giorni]")
    straddle = "Entro cento giorni il ricorso è tardivo: atto del 3 marzo 2030, ricorso a giugno 2030."
    assert IV.term_notes(straddle, _st()) == (straddle, [])          # «cento» is not read: no term


def test_a_range_straddling_the_term_is_left_alone(iv_on):
    text = "Il ricorso va proposto entro 100 giorni ed è tardivo: atto del 3 marzo 2030, ricorso a giugno 2030."
    assert IV.term_notes(text, _st()) == (text, [])


def test_the_writer_runs_the_check_after_its_checks(monkeypatch):
    import inspect
    src = inspect.getsource(O.write)
    assert src.index("heading_tidy(text, log)") < src.index("intervals.term_notes(text, state)") < \
        src.index('log["removals"] = removal_entries(log)')
    assert "if iv_block and text:" in src


# --- copy rows --------------------------------------------------------------------------------------------------------

def test_every_new_string_has_a_copy_row():
    sys.path.insert(0, str(ROOT / "scripts"))
    import copy_export
    rows = {(r[0], r[1]) for r in copy_export.EXTRA}
    for name in ("SPAN", "SPAN_RANGE", "SPAN_RANGE_CMP", "UNIT_WORDS", "ONE_WORDS", "CMP_MORE", "CMP_EXACT",
                 "CMP_UNDER_MONTH", "TERM_NOTE", "TERM_NOTE_DAYS", "TERM_NOTE_RANGE_DAYS", "TERM_MORE", "TERM_NOT_MORE"):
        assert ("intervals", name) in rows, name
    assert ("line_choice", "NOT_OFFERED_NON_OFFENCE") in rows and ("line_choice", "COUNT_WORDS") in rows
