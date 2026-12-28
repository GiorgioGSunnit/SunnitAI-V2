"""79.19.40.69: the line chosen by the lawyer (LINE_CHOICE), the wide plan (LINE_WIDE), the client shown from the case
(CLIENT_LINE), the fixed line as a hint (LINE_FIXED_AS_HINT), the intervals computed (INTERVALS_COMPUTED), the
procedural note (PROCEDURAL_NOTE). Invented articles (9100-9103 c.c.), invented names and facts only: no real article
text, no case tried before, no graph, no model (every call a stub)."""
import copy
import datetime as dt
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import analysis_step as A  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import fact_signals as fs  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import intervals as IV  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_step as LS  # noqa: E402
from src.rag import line_wide as LW  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

TEXT_A = "1. Il depositario custodisce la cosa con diligenza. 2. Risponde della perdita salvo il caso fortuito."  # invented
TEXT_B = "1. Il depositante può chiedere la restituzione in ogni momento."                                    # invented
TEXT_C = "1. Chi riceve una cosa per errore la restituisce entro trenta giorni."                              # invented
S1 = "Alfa Rossi ha consegnato un quadro a Beta Bianchi il 3 marzo 2030."                                    # invented
S2 = "Beta Bianchi ha perso il quadro nel trasloco di giugno 2031."                                          # invented
S3 = "Assisto Alfa Rossi, che vuole essere risarcita."                                                       # invented
CASE = f"{S1} {S2} {S3}"
ROWS = [{"_article": ("9100", "c.c."), "s": {"plain_text": TEXT_A, "titolo_articolo": "Custodia"}},
        {"_article": ("9101", "c.c."), "s": {"plain_text": TEXT_B, "titolo_articolo": "Restituzione"}},
        {"_article": ("9102", "c.c."), "s": {"plain_text": TEXT_C, "titolo_articolo": "Cosa ricevuta per errore"}}]


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _state(**extra):
    st = {"text": CASE, "request": "", "mode": "single_shot", "lang": "it",
          "sentences": [{"id": "S1", "text": S1}, {"id": "S2", "text": S2}, {"id": "S3", "text": S3},
                        {"id": "S4", "text": "Parte assistita assunta: Alfa Rossi"}],
          "records": {"9100 c.c.": {"grade": 3, "rubrica": "Custodia"}, "9101 c.c.": {"grade": 3, "rubrica":
                                                                                         "Restituzione"}},
          "rows": [copy.deepcopy(r) for r in ROWS[:2]],
          "applicability": {"judgments": [
              {"article": "9100 c.c.", "fit": "si", "state": "verified", "cita_fatti": ["S2"]},
              {"article": "9101 c.c.", "fit": "dipende", "state": "verified", "cita_fatti": ["S9", "S1"]}],
              "verdicts": {"9100 c.c.": {"fit": "si", "state": "verified"},
                           "9101 c.c.": {"fit": "dipende", "state": "verified"}}},
          "analysis_step": {"status": "ok", "analysis": {
              "linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"},
              "linee_subordinate": [{"articolo": "9101 c.c."}]},
              "line_step": {"candidates": [
                  {"id": "C1", "article": "9100 c.c.", "rubrica": "Custodia", "grade": 3, "road": "grado 3"},
                  {"id": "C2", "article": "9101 c.c.", "rubrica": "Restituzione", "grade": 3, "road": "grado 3"}],
                  "others": [], "roles": [{"id": "C1", "ruolo": "linea", "perche": "ha perso il quadro"}]}}}
    st.update(extra)
    return st


def _verified():
    return {"status": "ok", "analysis": {"linea_principale": {"articolo": "9100 c.c."},
                                         "linee_subordinate": [{"articolo": "9101 c.c."}]},
            "frame_matters": [{"matter": "civile"}]}


def _ctx(**extra):
    c = {k: None for k in flow.ANSWER_CARRIED}
    c.update(all_rows=[copy.deepcopy(r) for r in ROWS[:2]], rows=[], tool_rows=[], analysis={}, analysis_p={},
             offences=[("9100", "Custodia")], dead={("9999", "c.c.")}, refs=[("9100", "c.c.")], cap_dropped=[],
             beyond=[(("9101", "c.c."), "Tema")], t0=0.0, verified=_verified(), case=CASE, records={})
    c.update(extra)
    return c


@pytest.fixture
def opinion_path(monkeypatch):
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])


# --- the split: with the switches off, the two halves in a row ------------------------------------------------------

def test_off_the_two_halves_in_a_row(monkeypatch):
    seen = {}
    ctx = _ctx()
    monkeypatch.setattr(flow, "_answer_prepare", lambda st, n: ctx)
    monkeypatch.setattr(flow, "_answer_finish", lambda st, n, c: seen.setdefault("ctx", c) and ("TESTO", ["c"]))
    assert flow._write_answer({}, [1]) == ("TESTO", ["c"]) and seen["ctx"] is ctx


def test_off_an_early_end_returned_as_it_is(monkeypatch):
    monkeypatch.setattr(flow, "_answer_prepare", lambda st, n: {"done": ("NIENTE", [])})
    monkeypatch.setattr(flow, "_answer_finish", lambda *a: pytest.fail("finish run"))
    assert flow._write_answer({}, [1]) == ("NIENTE", [])


def test_the_carried_values_are_the_prepare_return():
    import inspect
    src = inspect.getsource(flow._answer_prepare)
    for k in flow.ANSWER_CARRIED:
        assert f'"{k}": {k}' in src
    fin = inspect.getsource(flow._answer_finish)
    assert fin.index("step_aside_if_no_line") < fin.index("opinion_writer.write(")


# --- the offer -------------------------------------------------------------------------------------------------------

def test_the_sentence_quoted_only_when_the_case_holds_it():
    st = _state()
    assert LC.case_sentence(st, "S2") == {"id": "S2", "text": S2}
    assert LC.case_sentence(st, "S9") is None
    assert LC.case_sentence(st, "S4") is None          # an assumption, not the case's words
    assert LC.fit_sentence(st, "9101 c.c.") == {"id": "S1", "text": S1}     # S9 unknown, the next id


def test_the_offer_text_in_a_colleague_s_voice():
    lines = [{"id": "L1", "articles": ["9100 c.c."], "rubriche": {"9100 c.c.": "Custodia"},
              "sentence": {"id": "S2", "text": S2}},
             {"id": "L2", "articles": ["9101 c.c.", "9102 c.c."], "rubriche": {"9101 c.c.": "Restituzione"},
              "sentence": None}]
    text = LC.offer_text(lines)
    assert text.startswith("Il caso può reggersi su due linee. La prima è l'art. 9100 c.c. (Custodia), perché nel "
                           f"caso «{S2[:-1]}».")
    assert "In alternativa gli artt. 9101 c.c. (Restituzione) e 9102 c.c.." in text
    assert text.endswith(LC.OFFER_ASK)
    q = LC.question(lines, text)
    assert q["id"] == q["kind"] == "linea" and q["free_text"] is True and q["text"] == text
    assert [c["id"] for c in q["choices"]] == ["L1", "L2"]
    assert q["choices"][0]["articles"] == ["9100 c.c."] and q["choices"][0]["sentence"]["id"] == "S2"
    one = LC.offer_text(lines[:1])
    assert one.startswith("Il caso può reggersi su una linea. È l'art. 9100 c.c. (Custodia)")


def test_the_old_step_s_lead_and_two_subordinates():
    st = _state()
    v = {"analysis": {"linea_principale": {"articolo": "9100 c.c."},
                      "linee_subordinate": [{"articolo": "9101 c.c."}, {"articolo": "9102 c.c."},
                                            {"articolo": "9103 c.c."}]}}
    got = LC.old_step_lines(st, v)
    assert [x["articles"] for x in got] == [["9100 c.c."], ["9101 c.c."], ["9102 c.c."]]
    assert got[0]["sentence"]["id"] == "S2"


def test_after_step_offers_and_pauses(opinion_path, logs):
    st = _state()
    ctx = _ctx()
    assert LC.after_step(st, [1], ctx) == ("", [])
    rec = st[LC.KEY]
    assert rec["status"] == LC.STATUS_OFFERED and rec["source"] == LC.SOURCE_OLD and rec["numbers"] == [1]
    assert [x["articles"] for x in rec["lines"]] == [["9100 c.c."], ["9101 c.c."]]
    assert rec["token"] in LC._MEMORY and rec["carry"]["all_rows"][0]["_article"] == ["9100", "c.c."]
    assert LC.pending(st)
    ev = [d for e, d in logs if e == LC.EVENT]
    assert ev[-1]["step"] == "offered" and ev[-1]["source"] == "old_step"


def test_no_offer_off_the_opinion_path_or_after_the_first_answer(opinion_path, monkeypatch):
    assert LC.after_step(_state(last_answer="già scritto"), [1], _ctx()) is None
    assert LC.after_step(_state(mode="rounds"), [1], _ctx()) is None
    assert LC.after_step(_state(request_form=flow.FORM_ATTO), [1], _ctx()) is None
    monkeypatch.setattr(flow, "opinion_flag", lambda: False)
    assert LC.after_step(_state(), [1], _ctx()) is None


def test_the_request_naming_articles_is_offered_not_the_choice(opinion_path, monkeypatch, logs):
    # 79.19.40.74 (6): the request's articles no longer skip the question -- one line among the others; the lawyer
    # chooses (this case states no charge or claim: the named line first)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: ["Valuta l'art. 9102 c.c. per Alfa Rossi."])
    st = _state()
    ctx = _ctx()
    assert LC.after_step(st, [1], ctx) is not None
    assert st[LC.KEY]["status"] == LC.STATUS_OFFERED and "choice" not in st[LC.KEY]
    assert [x["articles"] for x in st[LC.KEY]["lines"]] == [["9102 c.c."], ["9100 c.c."], ["9101 c.c."]]
    assert st[LC.KEY]["lines"][0]["fact"] == LC.NAMED_FACT
    assert not any(e == LC.EVENT and d.get("step") == "skipped" for e, d in logs)


def test_a_choice_made_binds_the_rewrite(opinion_path):
    st = _state()
    st[LC.KEY] = {"status": LC.STATUS_CHOSEN, "choice": {"how": "typed", "line": "", "articles": ["9101 c.c."],
                                                         "words": "", "conclusion": ""}}
    ctx = _ctx()
    assert LC.after_step(st, [1], ctx) is None
    assert ctx["verified"]["analysis"]["linea_principale"]["articolo"] == "9101 c.c."


# --- the reply ---------------------------------------------------------------------------------------------------------

LINES = [{"id": "L1", "articles": ["9100 c.c."]}, {"id": "L2", "articles": ["9101 c.c."]},
         {"id": "L3", "articles": ["9102 c.c."]}]


@pytest.mark.parametrize("msg, how, line, words", [
    ("linea:L2", "clicked", "L2", ""),
    ("2", "typed", "L2", ""),
    ("la seconda", "typed", "L2", ""),
    ("la terza, puntando sulla restituzione", "typed", "L3", "la terza, puntando sulla restituzione"),
    ("procedi", "typed", "L1", ""),
    ("Va bene", "typed", "L1", ""),
    ("boh", "unclear", "", "boh"),
    ("quale mi consigli?", "unclear", "", "quale mi consigli?"),
    ("imposta il parere sulla buona fede del depositario", "typed", "",
     "imposta il parere sulla buona fede del depositario"),
])
def test_the_reply_read_by_code(msg, how, line, words):
    got = LC.read_reply(msg, LINES)
    assert (got["how"], got["line"], got["words"]) == (how, line, words)


def test_typed_articles_and_the_conclusion():
    got = LC.read_reply("Preferisco l'art. 9102 c.c. e l'art. 9100 c.c., conclusione: restituzione del valore", LINES)
    assert got["how"] == "typed" and got["articles"] == ["9102 c.c.", "9100 c.c."]
    assert got["conclusion"] == "restituzione del valore" and got["words"].startswith("Preferisco")


def test_a_reference_the_parser_does_not_read():
    got = LC.read_reply("imposta sull'art. 12 del testo unico depositi", LINES)
    assert got["how"] == "unknown_article" and got["unknown"][0]["why"] == LC.UNKNOWN_WHY_READ


def _paused(opinion_path=None):
    st = _state()
    ctx = _ctx()
    LC.after_step(st, [1], ctx)
    st["state"] = flow.LINE_OFFERED
    return st, ctx


@pytest.fixture
def finish(monkeypatch):
    seen = {}

    def fin(st, numbers, ctx):
        seen["ctx"], seen["numbers"] = ctx, numbers
        return "PARERE SCRITTO", []
    monkeypatch.setattr(flow, "_answer_finish", fin)
    monkeypatch.setattr(flow, "single_shot_done", lambda st, text, cit, numbers, t0, t1: {"answer": text,
                                                                                        "kind": "answer"})
    return seen


def test_clicked_resumes_on_the_values_kept(opinion_path, finish, logs):
    st, ctx = _paused()
    out = LC.reply("linea:L2", st, 0.0)
    assert out == {"answer": "PARERE SCRITTO", "kind": "answer"}
    assert finish["ctx"]["verified"]["analysis"]["linea_principale"]["articolo"] == "9101 c.c."
    assert finish["ctx"]["all_rows"] is ctx["all_rows"]               # this process: the same values
    assert st[LC.KEY]["status"] == LC.STATUS_CHOSEN and "carry" not in st[LC.KEY]
    assert any(e == LC.EVENT and d.get("step") == "resume" and d["values"] == "memory" for e, d in logs)


def test_resumed_from_the_state_s_copy_after_a_restart(opinion_path, finish, logs):
    st, _ = _paused()
    st = flow._jsonable(st)                     # the session's anchors
    LC._MEMORY.clear()                          # another process
    LC.reply("1", st, 0.0)
    c = finish["ctx"]
    assert c["offences"] == [("9100", "Custodia")] and c["dead"] == {("9999", "c.c.")}
    assert c["refs"] == [("9100", "c.c.")] and c["beyond"] == [(("9101", "c.c."), "Tema")]
    assert c["all_rows"][0]["_article"] == ("9100", "c.c.")
    assert c["verified"]["analysis"]["linea_principale"]["articolo"] == "9100 c.c."
    assert any(e == LC.EVENT and d.get("step") == "resume" and d["values"] == "state" for e, d in logs)


def test_unclear_asked_once_then_the_first_said(opinion_path, finish):
    st, _ = _paused()
    again = LC.reply("boh", st, 0.0)
    assert again["kind"] == LC.KIND_OFFER and again["answer"].startswith(LC.REASK)
    assert again["interaction"]["questions"][0]["id"] == "linea"
    out = LC.reply("mah", st, 0.0)
    assert out["answer"].startswith("Non avendo un'indicazione sulla linea, ho impostato il parere sulla prima "
                                    "proposta: l'art. 9100 c.c. (Custodia).")
    assert st[LC.KEY]["choice"]["how"] == LC.HOW_DEFAULT


def test_an_article_not_in_the_corpus_said_and_asked_again(opinion_path, finish, monkeypatch):
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [])
    st, _ = _paused()
    out = LC.reply("art. 9103 c.c.", st, 0.0)
    assert out["kind"] == LC.KIND_OFFER
    assert out["answer"].startswith("Non trovo l'art. 9103 c.c. tra i testi che ho: non è nel corpus.")
    assert "ctx" not in finish


def test_a_typed_article_off_the_candidates_joins_the_user_named_path(opinion_path, finish, monkeypatch):
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [copy.deepcopy(ROWS[2])])
    built = []

    def build(state, label, row, seconds):
        built.append(label)
        state["records"][label] = {"grade": 2, "rubrica": "Cosa ricevuta per errore", "requisites": []}
        return state["records"][label], ""
    monkeypatch.setattr(flow, "line_record", build)
    st, _ = _paused()
    LC.reply("art. 9102 c.c., conclusione: restituzione del quadro", st, 0.0)
    lead = finish["ctx"]["verified"]["analysis"]["linea_principale"]
    assert lead["articolo"] == "9102 c.c." and lead["strada"] == LC.ROAD and lead["scelta_avvocato"]
    assert built == ["9102 c.c."]
    assert {"article": "9102 c.c.", "from": LC.ROAD} in st["intake"]["named_articles"]
    assert any(r["_article"] == ("9102", "c.c.") for r in finish["ctx"]["all_rows"])
    assert st[LC.KEY]["choice"]["conclusion"] == "restituzione del quadro"


def test_three_articles_three_outcomes_none_dropped(opinion_path):
    st = _state()
    st["records"]["9102 c.c."] = {"grade": 2}
    st["rows"].append(copy.deepcopy(ROWS[2]))
    st["analysis_step"]["line_step"]["others"] = [{"id": "R1", "article": "9102 c.c.", "grade": 2}]
    ctx = _ctx()
    LC.apply(st, ctx, {"how": "typed", "articles": ["9100 c.c.", "9101 c.c.", "9102 c.c."], "words": "",
                       "conclusion": ""})
    an = ctx["verified"]["analysis"]
    assert an["linea_principale"]["articolo"] == "9100 c.c."
    assert [x["articolo"] for x in an["linee_subordinate"]] == ["9101 c.c.", "9102 c.c."]


def test_the_frame_charge_never_replaces_the_choice(logs):
    inp = {"frame_charge": ["9100 c.c."], "side": A.SIDE_DEFENCE, "frame": {"rito": "penale"},
           "norms": [{"article": "9100 c.c.", "rubrica": "Custodia"}], LC.CHOICE_INPUT: True}
    res = {"status": A.OK, "line_step": {}, "analysis": {"linea_principale": {"articolo": "9101 c.c."}}}
    import unittest.mock as um
    with um.patch.object(A, "penal_frame", lambda *a, **k: True):
        v = A.view(res, inp)
        assert v["analysis"]["linea_principale"]["articolo"] == "9101 c.c."
        inp.pop(LC.CHOICE_INPUT)
        assert A.view(res, inp)["analysis"]["linea_principale"]["articolo"] == "9100 c.c."
    assert any(e == LS.HINT_EVENT and d["by"] == "lawyer_choice" for e, d in logs)


# --- the writer -------------------------------------------------------------------------------------------------------

def test_the_writer_block_and_rule(monkeypatch):
    st = {LC.KEY: {"status": LC.STATUS_CHOSEN, "choice": {"how": "typed", "articles": ["9100 c.c."],
                                                          "words": "la custodia mancata", "conclusion": "risarcimento"}}}
    assert LC.writer_block(st) == "" and LC.writer_rule(st) == "" and LC.protected(st) is None    # off
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert LC.writer_block(st) == ("LINEA SCELTA DALL'AVVOCATO (vincolante): art. 9100 c.c. — la custodia mancata\n"
                                   "CONCLUSIONE INDICATA: risarcimento")
    assert LC.writer_rule(st) == LC.WRITER_RULE and LC.protected(st) == {("9100", "c.c.")}
    st[LC.KEY]["choice"] = {"how": "typed", "articles": [], "words": "sulla buona fede", "conclusion": ""}
    assert LC.writer_block(st) == "LINEA SCELTA DALL'AVVOCATO (vincolante): sulla buona fede"


@pytest.fixture
def material(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [],
                                                      "grade3": ["9101 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})


def _write(state, prose="Il depositario risponde (art. 9100 c.c.)."):
    seen = []

    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "human": messages[-1].content})
        return prose
    out = O.write(state, {"analysis": {"linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"}}},
                  ROWS[:2], CASE, "", call=call)
    return out, seen


def test_the_writer_gets_the_three_blocks_only_with_their_switches(material, monkeypatch):
    base = _state()
    base[LC.KEY] = {"status": LC.STATUS_CHOSEN, "choice": {"how": "clicked", "line": "", "articles": ["9100 c.c."],
                                                           "words": "", "conclusion": ""}}
    _, off = _write(copy.deepcopy(base))
    assert "LINEA SCELTA" not in off[0]["human"] and "ASSISTITO" not in off[0]["human"]
    assert "INTERVALLI" not in off[0]["human"]
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setenv("INTERVALS_COMPUTED", "true")
    monkeypatch.setenv(fs.TODAY_ENV, "2032-01-10")
    _, on = _write(copy.deepcopy(base))
    human = on[0]["human"]
    assert "LINEA SCELTA DALL'AVVOCATO (vincolante): art. 9100 c.c." in human
    # 79.19.40.75 (2): «non accertato» reaches the writer only after the question was put
    assert "ASSISTITO" not in human
    assert "INTERVALLI (calcolati):" in human and "- dal 3 marzo 2030 (S1) al giugno 2031 (S2):" in human
    assert on[0]["system"].endswith(LC.WRITER_RULE) or LC.WRITER_RULE in on[0]["system"]
    asked = copy.deepcopy(base)
    asked[CL.KEY] = {"passed": False, "how": CL.HOW_ASKED_UNSET}
    _, after = _write(asked)
    assert after[0]["human"].index("ASSISTITO: non accertato") < after[0]["human"].index("ARTICOLI")


def test_human_message_unchanged_without_a_client_line():
    assert O.human_message("C", [], "") == O.human_message("C", [], "", client_line="")
    got = O.human_message("Il caso.", [], "", client_line="ASSISTITO: Alfa Rossi")
    assert got.startswith("CASO:\nIl caso.\n\nASSISTITO: Alfa Rossi")


def test_a_check_never_deletes_a_sentence_citing_a_chosen_article():
    prose = "Si applica anche l'art. 9102 c.c. al deposito."
    gone, log = O.checks(prose, ["9100 c.c."], "", None)
    assert "9102" not in gone and log["articles_removed"]
    kept, log2 = O.checks(prose, ["9100 c.c."], "", None, protect={("9102", "c.c.")})
    assert "art. 9102 c.c." in kept and not log2["articles_removed"]
    assert log2["chosen_kept"][0]["check"] == "articles_removed"


# --- LINE_WIDE -------------------------------------------------------------------------------------------------------

LABELS = ["9100 c.c.", "9101 c.c.", "9102 c.c."]


def test_the_wide_reply_parsed_strictly():
    with pytest.raises(LW.Malformed):
        LW.parse("nessun json", LABELS)
    with pytest.raises(LW.Malformed):
        LW.parse('{"piano": [{"articolo": "9999 c.c.", "ruolo": "principale"}]}', LABELS)
    got = LW.parse('```json\n{"piano": [{"articolo": "9100 c.c.", "ruolo": "principale", "frase": "S2"},'
                   ' {"articolo": "9888 c.c.", "ruolo": "subordinata"},'
                   ' {"articolo": "9101 c.c.", "ruolo": "boh"}], "esclusi": [{"articolo": "9102 c.c."}]}\n```', LABELS)
    assert [e["articolo"] for e in got["plan"]] == ["9100 c.c."] and got["dropped"] == ["9888 c.c.", "9101 c.c."]


def test_the_lines_from_the_plan():
    st = _state()
    plan = [{"articolo": "9100 c.c.", "ruolo": "principale", "frase": "S2", "fatto": "perso"},
            {"articolo": "9102 c.c.", "ruolo": "tesi_avversaria", "frase": "S1"},
            {"articolo": "9101 c.c.", "ruolo": "principale", "frase": "S9"},
            {"articolo": "9103 c.c.", "ruolo": "subordinata", "frase": "S4"}]
    got = LW.lines_of(st, plan)
    assert [x["articles"] for x in got] == [["9100 c.c.", "9101 c.c."], ["9103 c.c."]]
    assert got[0]["sentence"]["id"] == "S2" and got[1]["sentence"] is None      # S4 not the case's words


@pytest.fixture
def wide_material(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9101 c.c."], "general_part": [],
                                                      "grade3": ["9100 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})


def test_the_wide_call_sees_every_shelf_article_alphabetical_with_verdicts(wide_material):
    st = _state()
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return '{"piano": [{"articolo": "9101 c.c.", "ruolo": "principale", "frase": "S1"}], "esclusi": []}'
    got = LW.plan(st, _ctx(all_rows=copy.deepcopy(ROWS)), call=call)
    human = seen[0][0][1].content
    assert human.index("ARTICOLO: 9100 c.c. — Custodia") < human.index("ARTICOLO: 9101 c.c. — Restituzione")
    assert "giudizio: sì" in human and "giudizio: dipende" in human and TEXT_A in human
    assert "S2 " + S2 in human
    assert seen[0][1]["max_tokens"] == LW.BUDGET and seen[0][1]["temperature"] == 0
    assert seen[0][1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert got["status"] == "ok" and got["lines"][0]["articles"] == ["9101 c.c."] and got["calls"] == 1


def test_the_wide_call_retried_once_then_today_s_step(wide_material, opinion_path, monkeypatch):
    monkeypatch.setenv("LINE_WIDE", "true")
    st = _state()
    replies = iter(["rotto", '{"piano": [{"articolo": "9100 c.c.", "ruolo": "principale"}]}'])
    monkeypatch.setattr(LW, "_default_call", lambda m, k: next(replies))
    lines, source, meta = LC.offered_lines(st, _ctx(all_rows=copy.deepcopy(ROWS)))
    assert source == LC.SOURCE_WIDE and meta["calls"] == 2 and lines[0]["articles"] == ["9100 c.c."]
    monkeypatch.setattr(LW, "_default_call", lambda m, k: "rotto")
    lines, source, meta = LC.offered_lines(st, _ctx(all_rows=copy.deepcopy(ROWS)))
    assert source == LC.SOURCE_FALLBACK and meta["calls"] == 2
    assert [x["articles"] for x in lines] == [["9100 c.c."], ["9101 c.c."]]     # the step's lead and subordinate


# --- CLIENT_LINE ------------------------------------------------------------------------------------------------------

def _framed(cliente, ruolo="persona offesa"):
    return {"frame": {"frame": {"cliente": cliente, "ruolo": ruolo}, case_frame.SETTLED: True}}


def test_the_client_shown_by_the_case(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)
    st = _state(**_framed({"nome": "Alfa Rossi", "citazione": "Assisto Alfa Rossi, che vuole essere risarcita."}))
    rec = CL.check(st)
    assert rec["passed"] and rec["sid"] == "S3"
    monkeypatch.setenv("CLIENT_LINE", "true")
    assert CL.writer_line(st) == ("ASSISTITO: Alfa Rossi, persona offesa — dal caso: «Assisto Alfa Rossi, che vuole "
                                  "essere risarcita.»")


@pytest.mark.parametrize("cliente, why", [
    ({"nome": "Alfa Rossi", "citazione": "Assisto Alfa Rossi nel giudizio."}, CL.WHY_NOT_VERBATIM),
    ({"nome": "Gamma Verdi", "citazione": "Assisto Alfa Rossi, che vuole essere risarcita."}, CL.WHY_NOT_SHOWN),
    ({"nome": "Alfa Rossi", "citazione": ""}, CL.WHY_NO_QUOTE),
    (None, CL.WHY_NO_CLIENT),
])
def test_the_client_check_fails(monkeypatch, cliente, why):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)
    st = _state(**_framed(cliente))
    rec = CL.check(st)
    assert not rec["passed"] and rec["why"] == why
    monkeypatch.setenv("CLIENT_LINE", "true")
    # 79.19.40.70 (1): a frame with a client the check could not show, nobody asked -- no line, never «non accertato»;
    # 79.19.40.75 (2): with no frame client either -- «non accertato» only after the question was put
    assert CL.writer_line(st) == ""
    st[CL.KEY] = {**st[CL.KEY], "how": CL.HOW_ASKED_UNSET}
    assert CL.writer_line(st) == "ASSISTITO: non accertato"


def test_the_frame_call_reasons_only_with_the_switch(monkeypatch):
    off = case_frame.request_kwargs()
    assert off["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    monkeypatch.setenv("CLIENT_LINE", "true")
    on = case_frame.request_kwargs()
    assert on["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert on["max_tokens"] > off["max_tokens"] and on["temperature"] == 0


def test_the_assumptions_log_only(monkeypatch, logs):
    from src.rag import intake
    text = "Il signor Alfa Rossi mi chiede un parere sul deposito."
    assert intake.derive_role(text, "civile")[0] != intake.UNKNOWN
    monkeypatch.setenv("CLIENT_LINE", "true")
    assert intake.derive_role(text, "civile") == (intake.UNKNOWN, "", "")
    assert any(e == CL.LOG_ONLY_EVENT and d["where"] == "derive_role" for e, d in logs)


def test_the_client_asked_before_the_lines_and_the_answer_resumed(monkeypatch, opinion_path):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setattr(CL, "_question", lambda st: {"id": "parte_assistita", "kind": "party", "free_text": True,
                                                    "text": "Chi assisti in questo caso: Alfa Rossi o Beta Bianchi?",
                                                    "choices": [], "names": ["Alfa Rossi", "Beta Bianchi"]})
    st = _state()
    assert flow._write_answer(st, [1]) == ("", [])
    assert LC.pending(st) and st[LC.KEY]["status"] == LC.STATUS_CLIENT
    shown = LC.offer_result(st, 0.0)
    assert shown["answer"] == "Chi assisti in questo caso: Alfa Rossi o Beta Bianchi?"
    assert shown["interaction"]["questions"][0]["id"] == "parte_assistita" and shown["kind"] == LC.KIND_OFFER
    calls = []
    monkeypatch.setattr(flow, "write_answer", lambda s, n: calls.append(n) or ("PARERE", []))
    monkeypatch.setattr(flow, "single_shot_done", lambda s, t, c, n, t0, t1: {"answer": t, "kind": "answer"})
    out = LC.reply("Beta Bianchi", st, 0.0)
    assert out == {"answer": "PARERE", "kind": "answer"} and calls == [[1]]
    assert st["answered"]["parte_assistita"] == "Beta Bianchi" and st[CL.KEY]["how"] == "avvocato"
    assert CL.writer_line(st) == "ASSISTITO: Beta Bianchi — indicato dall'avvocato"


# --- LINE_FIXED_AS_HINT -----------------------------------------------------------------------------------------------

def _roles(**kw):
    cands = [{"id": "C1", "article": "9100 c.c."}, {"id": "C2", "article": "9101 c.c."}]
    items = [{"id": "C2", "ruolo": "linea", "perche": "più aderente"}, {"id": "C1", "ruolo": "subordinata",
                                                                          "perche": "addebito"}]
    return LS.check_roles(items, cands, [], fixed_id="C1", **kw)


def test_the_fixed_charge_demotes_without_the_hint_and_is_a_hint_with_it(logs):
    off = _roles()
    assert [(r["id"], r["ruolo"]) for r in off["roles"]][0] == ("C1", "linea")
    on = _roles(hint=True)
    assert [(r["id"], r["ruolo"]) for r in on["roles"]] == [("C2", "linea"), ("C1", "subordinata")]
    assert any(e == LS.HINT_EVENT and d["lead"] == "9101 c.c." and d["fixed"] == "9100 c.c." for e, d in logs)


def test_the_hint_reaches_check_roles_only_with_the_switch(monkeypatch):
    import inspect
    assert '**({"hint": True} if fixed_as_hint() else {})' in inspect.getsource(LS.analyse)
    assert LS.fixed_as_hint() is False
    monkeypatch.setenv("LINE_FIXED_AS_HINT", "true")
    assert LS.fixed_as_hint() is True


# --- INTERVALS_COMPUTED -----------------------------------------------------------------------------------------------

def test_the_dates_of_a_sentence():
    got = IV.dates_in("Il 3 marzo 2030 e poi a giugno 2031, art. 2043 c.c., l. 241/1990, nel 2029.", 2032)
    assert [w for _, _, _, w in got] == ["3 marzo 2030", "giugno 2031", "2029"]


def test_the_spans():
    a, b = (dt.date(2030, 3, 3),) * 2, (dt.date(2031, 6, 15),) * 2
    assert IV.span(a, b) == "1 anno, 3 mesi e 12 giorni (469 giorni): più di un anno"     # 79.19.40.71 (3): the wording
    got = IV.span(a, (dt.date(2031, 6, 1), dt.date(2031, 6, 30)))
    assert got.startswith("tra 1 anno, 2 mesi e 29 giorni (455 giorni) e 1 anno, 3 mesi e 27 giorni (484 giorni)")


def test_the_block_and_the_present_aligned(monkeypatch, logs):
    monkeypatch.setenv(fs.TODAY_ENV, "2032-01-10")
    st = _state()
    assert IV.block(st) == ""
    assert fs.present({"present_date": "marzo 2031"})[0] == "data attuale del caso"
    monkeypatch.setenv("INTERVALS_COMPUTED", "true")
    text = IV.block(st)
    assert text.splitlines()[0] == "INTERVALLI (calcolati):"
    assert "- dal 3 marzo 2030 (S1) alla data di riferimento (10 gennaio 2032): 1 anno, 10 mesi e 7 giorni " \
           "(678 giorni): più di un anno" in text           # 79.19.40.71 (3): the wording
    assert st["intervals"]["reference"] == "2032-01-10"
    assert fs.present({"present_date": "marzo 2031"}) == ("data della richiesta", (dt.date(2032, 1, 10),) * 2)
    assert fs.present({"present_date": "5 marzo 2031"})[0] == "data attuale del caso"


def test_the_block_s_figures_are_known_to_the_checks():
    block = "INTERVALLI (calcolati):\n- dal 3 marzo 2030 (S1) al 15 giugno 2031 (S2): 469 giorni"
    sentence = "Il termine è decorso il 15 giugno 2031, entro 469 giorni."
    assert O.invented_dates(sentence, O.date_context(CASE))
    assert not O.invented_dates(sentence, O.date_context(CASE + "\n" + block))


# --- PROCEDURAL_NOTE --------------------------------------------------------------------------------------------------

def test_the_procedural_note(monkeypatch):
    off = O.final_text("Parere.", "Termini: 30 giorni.")
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    on = O.final_text("Parere.", "Termini: 30 giorni.")
    assert on == off.replace("**\n\nTermini", f"**\n\n{O.PROCEDURAL_NOTE_TEXT}\n\nTermini")
    assert O.PROCEDURAL_NOTE_TEXT not in O.final_text("Parere.", "", "Sezione non disponibile.")


# --- the flow: the phase and the response ------------------------------------------------------------------------------

def test_single_shot_returns_the_offer_and_follow_up_reads_the_reply(monkeypatch, opinion_path, finish):
    monkeypatch.setenv("LINE_CHOICE", "true")
    st, _ = _paused()
    st["state"] = flow.FRAME_CONFIRMED
    out = LC.offer_result(st, 0.0)
    assert out["kind"] == LC.KIND_OFFER and st["state"] == flow.LINE_OFFERED
    assert out["interaction"]["questions"][0]["choices"][0]["articles"] == ["9100 c.c."]
    assert out["answer"] == st[LC.KEY]["text"]
    monkeypatch.setattr(flow, "is_new_case", lambda m: False)
    got = flow.follow_up("art. 9101 c.c.", st)
    assert got == {"answer": "PARERE SCRITTO", "kind": "answer"}
    assert finish["ctx"]["verified"]["analysis"]["linea_principale"]["articolo"] == "9101 c.c."


def test_the_offer_is_not_recorded_as_an_answer():
    import inspect
    from src.chatbot import api
    src = inspect.getsource(api._interactive_reply)
    assert 'offer = result.get("kind") == "line_offer"' in src
    assert "_legal_check.enabled() and not offer" in src and "_run_record.enabled() and not offer" in src
    assert LC.KIND_OFFER not in api._INTERACTIVE_ANSWER_KINDS
