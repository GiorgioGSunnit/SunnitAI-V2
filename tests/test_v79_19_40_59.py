"""79.19.40.59: CLIENT_POSITION, CASE_GETS_OPINION, FACTS_ESTABLISHED, ARTICLES_IN_GROUPS, WRITER_PLAN, FOUND_LISTED --
each behind its own switch, default off. Invented parties, cases, notes, rulings and drafts: no real note, no test case."""
import json
import re

import pytest

from src.rag import analysis_step as AS
from src.rag import article_groups as AG
from src.rag import case_frame as CF
from src.rag import client_position as CP
from src.rag import distinction_notes as DN
from src.rag import facts_established as FE
from src.rag import found_listed as FL
from src.rag import opinion_writer as O
from src.rag import posture as PO
from src.rag import procedural_facts as PF
from src.rag import request_blueprint as RB
from src.rag import secondary_argued as SA
from src.rag import verbose_logger
from src.rag import writer_context as WC
from src.rag import writer_plan as WP

FLAGS = ("CLIENT_POSITION", "CASE_GETS_OPINION", "FACTS_ESTABLISHED", "ARTICLES_IN_GROUPS", "WRITER_PLAN",
         "FOUND_LISTED")
EVENTS = {"CLIENT_POSITION": CP.EVENT, "CASE_GETS_OPINION": RB.CASE_OPINION_EVENT, "FACTS_ESTABLISHED": FE.EVENT,
          "ARTICLES_IN_GROUPS": AG.EVENT, "WRITER_PLAN": WP.EVENT, "FOUND_LISTED": FL.EVENT}

# an invented case: Ugo Ferri was sued by Lia Neri, who asks for the price of a boat
SENTS = [("S1", "Lia Neri ha citato in giudizio Ugo Ferri davanti al Tribunale per il prezzo di una barca."),
         ("S2", "La causa è pendente e la prima udienza è fissata."),
         ("S3", "Ugo Ferri vuole difendersi e sapere se può opporre la garanzia per i vizi.")]
PARTIES = [{"nome": "Lia Neri", "lato": "controparte"}, {"nome": "Ugo Ferri", "lato": "cliente"}]
REPLY = {"procedimenti": [{"id": "P1", "tipo": "causa_civile", "promosso_da": "Lia Neri", "contro": "Ugo Ferri",
                           "stato": "pendente", "frase": "S1"}],
         "assistito": [{"procedimento": "P1", "posizione": "promosso_contro", "frase": "S1"}],
         "vuole": {"cosa": "resistere", "frase": "S3"}}


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _one(vlogged, event):
    got = [d for e, d in vlogged if e == event]
    assert len(got) == 1, (event, [e for e, _ in vlogged])
    return got[0]


# --- part 1: CLIENT_POSITION ------------------------------------------------------------------------------------------

def test_cp_check_verified_resistente():
    rec, checks, dropped = CP.check(REPLY, "Ugo Ferri", SENTS, PARTIES)
    assert rec["verified"] and not dropped
    assert rec["primary"]["client_is"] == "resistente" and rec["primary"]["kind"] == "causa_civile"
    assert rec["wants"] == ["resistere"]
    assert CP.of_record(rec) == ("convenuto", "difesa")
    assert all(c["ok"] for c in checks)


@pytest.mark.parametrize("change,why", [
    ({"frase": "S2"}, CP.DROP_STARTER),                       # S2 does not name Lia Neri
    ({"contro": "Lia Neri"}, CP.DROP_SAME),
    ({"tipo": "causa_strana"}, CP.DROP_KIND),
    ({"stato": "forse"}, CP.DROP_STATE),
    ({"frase": "S9"}, CP.DROP_SENTENCE)])
def test_cp_proceeding_check_drops(change, why):
    reply = json.loads(json.dumps(REPLY))
    reply["procedimenti"][0].update(change)
    rec, _, dropped = CP.check(reply, "Ugo Ferri", SENTS, PARTIES)
    assert not rec["verified"] and rec["primary"] is None
    assert dropped[0]["why"] == why
    assert CP.of_record(rec) == ("", "neutro")


def test_cp_client_must_be_target_and_present():
    rec, _, dropped = CP.check(REPLY, "Carlo Bassi", SENTS, PARTIES)
    assert not rec["verified"] and dropped[0]["why"] == CP.DROP_CLIENT_TARGET
    rec, _, dropped = CP.check(REPLY, "", SENTS, PARTIES)
    assert not rec["verified"] and dropped[0]["why"] == CP.DROP_NO_CLIENT


def test_cp_alias_from_frame_party():
    reply = json.loads(json.dumps(REPLY))
    reply["procedimenti"][0]["promosso_da"] = "la signora Neri"
    rec, _, dropped = CP.check(reply, "Ugo Ferri", SENTS, PARTIES)
    assert rec["verified"], dropped


def test_cp_penal_accused_and_primary_order():
    reply = {"procedimenti": [
        {"id": "P1", "tipo": "causa_civile", "promosso_da": "Lia Neri", "contro": "Ugo Ferri", "stato": "deciso",
         "frase": "S1"},
        {"id": "P2", "tipo": "procedimento_penale", "promosso_da": "Lia Neri", "contro": "Ugo Ferri",
         "stato": "pendente", "frase": "S1"}],
        "assistito": [{"procedimento": "P1", "posizione": "promosso_contro", "frase": "S1"},
                      {"procedimento": "P2", "posizione": "promosso_contro", "frase": "S1"}]}
    rec, _, _ = CP.check(reply, "Ugo Ferri", SENTS, PARTIES)
    assert rec["primary"]["client_is"] == "accusato"          # pending before decided
    assert CP.of_record(rec) == ("imputato", "difesa")


def _state():
    return {"sentences": [{"id": i, "text": t} for i, t in SENTS], "intake": {"blueprint": {"client": "Ugo Ferri"}},
            "frame": {CF.SETTLED: True, "frame": {"parti": PARTIES}}, "posture": {"role": "attore"}}


def test_cp_run_logs_stamps_and_settles(monkeypatch, vlogged):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    st = _state()
    calls = []
    rec = CP.run(st, call=lambda m, t: calls.append(m) or json.dumps(REPLY))
    assert len(calls) == 1 and rec["verified"]
    got = _one(vlogged, CP.EVENT)
    assert set(got) >= {"record", "answers", "checks", "dropped", "seconds"}
    assert got["answers"]["procedimenti"][0]["frase"] == "S1"
    assert st["frame"]["frame"][CP.FRAME_STAMP]["side"] == "difesa"
    CP.settle(st)
    assert st["role_settled"]["by"] == CP.EVENT and st["posture"]["role"] == "convenuto"
    assert RB.settled_role(st)["side"] == "difesa"
    assert CF.bound(st, "ruolo") == "convenuto"
    assert AS.client_side(st["frame"]["frame"])[0] == AS.SIDE_DEFENCE
    assert CP.not_established_line(st) == ""


def test_cp_not_established(monkeypatch, vlogged):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    st = _state()
    CP.run(st, call=lambda m, t: "non è json")
    assert _one(vlogged, CP.EVENT)["dropped"][0]["why"] == CP.DROP_JSON
    assert CP.not_established_line(st) == CP.NOT_ESTABLISHED
    assert CP.role_side(st) == ("", "neutro")
    assert CF.bound(st, "ruolo") is None
    assert AS.client_side(st["frame"]["frame"])[0] == AS.SIDE_NEUTRAL
    CP.settle(st)
    assert st["posture"]["role"] == ""


def test_cp_request_sentences_numbered_r(monkeypatch):
    st = _state()
    st["intake"]["requested_blocks"] = [{"kind": "quesito", "subject": "Ugo Ferri può opporre i vizi?"},
                                        {"kind": "altro", "subject": "no"}]
    assert CP.sentences(st)[-1] == ("R1", "Ugo Ferri può opporre i vizi?")
    assert [i for i, _ in CP.sentences(st)] == ["S1", "S2", "S3", "R1"]


def test_cp_failed_call_logged(monkeypatch, vlogged):
    monkeypatch.setenv("CLIENT_POSITION", "true")

    def boom(m, t):
        raise RuntimeError("giù")
    CP.run(_state(), call=boom)
    assert _one(vlogged, CP.EVENT)["dropped"][0]["why"].startswith(CP.DROP_CALL)


def test_cp_off_changes_nothing(monkeypatch, vlogged):
    monkeypatch.delenv("CLIENT_POSITION", raising=False)
    st = _state()
    assert CP.run(st, call=lambda m, t: json.dumps(REPLY)) is None and not vlogged
    st[CP.KEY] = {"verified": True}
    assert CP.role_side(st) is None and CP.not_established_line(st) == "" and CP.settle(st) is None
    st["frame"]["frame"][CP.FRAME_STAMP] = {"side": "difesa", "client_is": "resistente"}
    assert CP.frame_side(st["frame"]["frame"]) is None


def test_cp_offender_side_by_stamp(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    frame = {"ruolo": {"valore": "persona offesa"}, "parti": PARTIES,
             CP.FRAME_STAMP: {"client_is": "accusato", "side": "difesa"}}
    assert [p["nome"] for p in PF._offender_side(frame)] == ["Ugo Ferri"]


def test_cp_opponent_leads_and_material(monkeypatch, vlogged):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    st = _state()
    st[CP.KEY] = CP.check(REPLY, "Ugo Ferri", SENTS, PARTIES)[0]
    assert CP.opponent_leads(st, ["645 c.p.c.", "1490 c.c."]) == ["645 c.p.c."]
    inp = {"distinction": {"lead": ["645 c.p.c.", "1490 c.c."]}}
    assert CP.take_opponent_leads(st, inp) == ["645 c.p.c."]
    assert inp["distinction"]["lead"] == ["1490 c.c."]
    assert _one(vlogged, "client_position_opponent_action")["status"] == CP.OPPONENT_STATUS
    given = CP.material(st, {"lines": ["1490 c.c."]}, ("lines",))
    assert given["opponent_action"] == ["645 c.p.c."]
    assert O.status_line("645 c.p.c.", given, None, st) == CP.OPPONENT_STATUS
    assert O.tier_of("645 c.p.c.", given) == O.TIER_CONFIRMED


def test_cp_promotore_keeps_procedure_lead(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    reply = json.loads(json.dumps(REPLY))
    reply["assistito"][0]["posizione"] = "lo_ha_promosso"
    st = _state()
    st["intake"]["blueprint"]["client"] = "Lia Neri"
    st[CP.KEY] = CP.check(reply, "Lia Neri", SENTS, PARTIES)[0]
    assert st[CP.KEY]["primary"]["client_is"] == "promotore"
    assert CP.opponent_leads(st, ["645 c.p.c."]) == []


# --- part 2: CASE_GETS_OPINION ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("asked,parts,also", [("istituti", [], ["istituti"]), ("atto", [], []),
                                              ("parere", ["istituti"], ["istituti"]), ("parere", [], [])])
def test_case_gets_opinion(asked, parts, also, vlogged):
    bp = {"asked": asked, "given": "caso", "also": ["parere"], "parts": parts}
    out = RB.case_opinion(bp)
    assert out["asked"] == "parere" and out["also"] == also
    got = _one(vlogged, RB.CASE_OPINION_EVENT)
    assert set(got) == {"asked", "given", "recipe_before", "recipe_after"} and got["asked"] == asked


def test_no_case_keeps_form(vlogged):
    bp = {"asked": "istituti", "given": "nulla", "also": []}
    assert RB.case_opinion(bp) is bp and not vlogged


def test_case_opinion_switch(monkeypatch):
    monkeypatch.delenv("CASE_GETS_OPINION", raising=False)
    assert not RB.case_opinion_on()
    monkeypatch.setenv("CASE_GETS_OPINION", "true")
    assert RB.case_opinion_on()


# --- part 3: FACTS_ESTABLISHED ----------------------------------------------------------------------------------------

CASE3 = "Il 3 marzo 2024 Alfa ha consegnato le merci a Beta. Beta doveva pagare entro 30 giorni. Beta non ha pagato."


def test_facts_and_block():
    found = FE.facts({}, CASE3)
    assert [s["text"] for s in found] == ["Il 3 marzo 2024 Alfa ha consegnato le merci a Beta.",
                                          "Beta doveva pagare entro 30 giorni."]
    results = FE.computed("Termine per l'opposizione: 40 giorni dalla notifica (art. 641 c.p.c.).\nAltro senza cifre")
    assert results == [{"result": "Termine per l'opposizione: 40 giorni dalla notifica (art. 641 c.p.c.).",
                        "source": "art. 641 c.p.c."}]
    text = FE.block(found, results)
    assert text.startswith(FE.FACTS_HEAD) and FE.COMPUTED_HEAD in text and "(fonte: art. 641 c.p.c.)" in text


def test_checks_keep_established_figures():
    draft = ("## 1. Fatti\n\nLe merci sono state consegnate il 3.3.2024 e Beta doveva pagare entro trenta giorni. "
             "Il termine per agire scade entro 60 giorni dalla notifica.")
    plain, _ = O.checks(draft, [], "", None, known=CASE3, dated=CASE3)
    assert plain.count("[da verificare]") == 2
    text, log = O.checks(draft, [], "", None, known=CASE3, dated=CASE3, established=FE.known([CASE3, ""]))
    assert text.count("[da verificare]") == 1 and "60 giorni dalla notifica. [da verificare]" in text
    assert log["established_tags"] == {"before": 2, "after": 1}


def test_figure_known():
    have = FE.known(["Il prezzo era di 1.200 euro, pagato il 5 aprile 2023."])
    assert FE.figure_known("Pagati 1.200 euro il 5 aprile.", have)
    assert not FE.figure_known("Pagati 1.500 euro.", have)
    assert not FE.figure_known("Nessuna cifra.", have)


def test_facts_log(vlogged):
    rec = FE.record([{"id": "S1", "text": "x"}], [])
    FE.log(rec, {"established_tags": {"before": 3, "after": 1}})
    assert _one(vlogged, FE.EVENT) == {"facts": ["S1"], "computed_given": [], "tags_before": 3, "tags_after": 1}


# --- part 4: ARTICLES_IN_GROUPS ---------------------------------------------------------------------------------------

NOTE4 = {"id": "nota_x", "lead": ["1490 c.c."], "fetch": ["1495 c.c.", "1492 c.c."], "text": "Nota inventata."}


@pytest.fixture
def groups_on(monkeypatch):
    monkeypatch.setenv("ARTICLES_IN_GROUPS", "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [dict(NOTE4)])
    import src.rag.must_use as MU
    monkeypatch.setattr(MU, "client_line", lambda verified, state=None: ("1490 c.c.", "test"))
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: ["1453 c.c."])


def _state4(**more):
    st = {"co_cited_lines": [{"lead": "1490 c.c.", "rulings": 20, "anchors": [
        ["1491 c.c.", 10], ["1495 c.c.", 9], ["2697 c.c.", 9], ["640 c.p.", 8], ["1497 c.c.", 2], ["1494 c.c.", 4]]}],
          "analysis": {"area": "civile"}}
    st.update(more)
    return st


def test_groups_sources_and_filters(groups_on):
    got = AG.groups(_state4(), None)
    assert got["mains"] == ["1490 c.c.", "1453 c.c."]
    arts = [(e["article"], e["from"]) for e in got["companions"]]
    # the note first (fetch), co-cited at 15% or more: 2697 c.c. boilerplate out, 640 c.p. other area out, 1497 below,
    # 1495 already the note's
    assert arts == [("1495 c.c.", "nota"), ("1492 c.c.", "nota"), ("1491 c.c.", "co_citato"),
                    ("1494 c.c.", "co_citato")]
    co = next(e for e in got["companions"] if e["article"] == "1491 c.c.")
    assert co["reason"] == "citato insieme in 10 pronunce su 20" and co["share"] == 0.5


def test_groups_cap_and_share_settings(groups_on, monkeypatch):
    monkeypatch.setenv("COMPANION_MAX", "1")
    monkeypatch.setenv("COMPANION_MIN_SHARE", "0.4")
    arts = [e["article"] for e in AG.groups(_state4(), None)["companions"] if e["from"] == "co_citato"]
    assert arts == ["1491 c.c."]


def test_groups_remedy_with_position(groups_on, monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    from src.rag import remedy_by_stage as RS
    st = _state4(**{CP.KEY: CP.check(REPLY, "Ugo Ferri", SENTS, PARTIES)[0],
                    RS.KEY: {"articles": ["645 c.p.c."]}})
    got = AG.groups(st, None)
    rem = [e for e in got["companions"] if e["from"] == "rimedio"]
    assert rem == [{"main": "1490 c.c.", "article": "645 c.p.c.", "from": "rimedio", "reason": "rimedio",
                    "exempted_from": []}]


def test_groups_exempted_traces(groups_on):
    st = _state4(records={"1491 c.c.": {"grade": 2, "dropped": "grade_cap"}},
                 applicability={"verdicts": {"1491 c.c.": {"fit": "no"}}})
    co = next(e for e in AG.groups(st, None)["companions"] if e["article"] == "1491 c.c.")
    assert co["exempted_from"] == ["grade_cap", "applicability_fit"]


def test_groups_off(monkeypatch):
    monkeypatch.delenv("ARTICLES_IN_GROUPS", raising=False)
    assert AG.groups(_state4(), None) is None


def test_material_status_tier_order(groups_on):
    got = AG.groups(_state4(), None)
    given = AG.into_material({"lines": ["1490 c.c."], "grade3": ["1492 c.c."]}, got, ("lines", "grade3"))
    assert given["companion"] == ["1495 c.c.", "1491 c.c.", "1494 c.c."]
    assert next(e for e in got["companions"] if e["article"] == "1492 c.c.")["road"] == "grade3"
    assert O.status_line("1491 c.c.", given, None, {}) == \
        "articolo collegato a art. 1490 c.c. (citato insieme in 10 pronunce su 20)"
    assert O.tier_of("1491 c.c.", given) == O.TIER_LINES
    texts = [{"label": x, "text": "t"} for x in ("1491 c.c.", "1453 c.c.", "1490 c.c.", "1495 c.c.")]
    assert [t["label"] for t in AG.order_texts(texts, given)] == ["1453 c.c.", "1490 c.c.", "1491 c.c.",
                                                                  "1495 c.c."]


def test_trim_reduces_companions_first():
    texts = [{"label": "1490 c.c.", "text": "L " * 400}, {"label": "1491 c.c.", "text": "Il venditore, " + "x " * 600},
             {"label": "1453 c.c.", "text": "y " * 500}]

    def compose(ts, n, p):
        return [" ".join(t["text"] for t in ts)]
    full = WC.measure(compose(texts, "", ""))
    out, _, _, cuts, _ = WC.trim(texts, "", "", compose, full - 100, {"lines": ["1490 c.c."], "companion": ["1491 c.c."]},
                                 {}, "", "")
    assert cuts[0]["what"] == WC.CUT_COMPANION and cuts[0]["article"] == "1491 c.c."
    assert next(t for t in out if t["label"] == "1491 c.c.")["text"] == "Il venditore,"


def test_groups_log(groups_on, vlogged):
    got = AG.groups(_state4(), None)
    texts = [{"label": "1495 c.c.", "text": "t"}, {"label": "1491 c.c.", "text": "", "omitted": "no_text"}]
    AG.log({}, got, texts, {"1494 c.c.": AG.CUT_NOT_IN_FORCE}, [])
    per = _one(vlogged, AG.EVENT)["per_main"]["1490 c.c."]
    by = {e["article"]: e for e in per}
    assert by["1495 c.c."]["handed"] and by["1491 c.c."]["cut_by"] == AG.CUT_NO_TEXT
    assert by["1494 c.c."]["cut_by"] == AG.CUT_NOT_IN_FORCE
    assert set(by["1491 c.c."]) >= {"article", "from", "share", "exempted_from", "handed", "cut_by"}


def test_groups_log_handed_by_text_on_any_road(groups_on, vlogged):
    got = AG.groups(_state4(), None)
    next(e for e in got["companions"] if e["article"] == "1495 c.c.")["road"] = "distinction_note"
    AG.log({}, got, [{"label": "1495 c.c.", "text": "", "omitted": "no_text"}], {}, [])
    by = {e["article"]: e for e in _one(vlogged, AG.EVENT)["per_main"]["1490 c.c."]}
    assert by["1495 c.c."]["handed"] is False and by["1495 c.c."]["cut_by"] == AG.CUT_NO_TEXT
    assert by["1495 c.c."]["road"] == "distinction_note"


# --- part 5: WRITER_PLAN ----------------------------------------------------------------------------------------------

def _branch(bid, when, lead, label):
    return {"id": bid, "label": label, "when": when, "lead": lead}


NOTE5 = {"id": "nota_p", "lead": [], "fetch": [], "text": "Nota inventata.",
         "branches": [_branch("a", ["Fatto A1.", "Fatto A2."], "640 c.p.", "Truffa"),
                      _branch("b", ["Fatto B1."], "646 c.p.", "Appropriazione"),
                      _branch("c", ["Fatto C1.", "Fatto C2."], "624 c.p.", "Furto")]}


@pytest.fixture
def plan_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [dict(NOTE5)])
    monkeypatch.setattr(DN, "branches_of", lambda note: list(note.get("branches") or []))


def _state5(chosen=None, met=None):
    met = met or {"a": {"W1": "S1", "W2": "no"}, "b": {"W1": "S2"}, "c": {"W1": "S1", "W2": "S3"}}
    return {DN.BRANCHES_KEY: {"per_note": {"nota_p": {"chosen": chosen, "branches": {
        b: {"when": w} for b, w in met.items()}}}}}


def test_plan_outcomes_by_facts(plan_on):
    plan = WP.build(_state5(), None, [])
    # every fact met first (by the facts met: 624 two, 646 one), then the others
    assert [o["lead"] for o in plan["outcomes"]] == ["624 c.p.", "646 c.p.", "640 c.p."]
    assert plan["order_by"] == [WP.BY_FACTS]
    first = plan["outcomes"][2]["facts"]
    assert first == [{"fact": "Fatto A1.", "state": "accertato", "sentence": "S1"},
                     {"fact": "Fatto A2.", "state": "non indicato", "sentence": ""}]


def test_plan_chosen_orders_not_removes(plan_on):
    plan = WP.build(_state5(chosen="a"), None, [])
    assert [o["lead"] for o in plan["outcomes"]] == ["640 c.p.", "624 c.p.", "646 c.p."]
    assert plan["order_by"][0] == WP.BY_CHOSEN


def test_plan_accused_lighter_first(plan_on, monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    pena = {"640 c.p.": 3.0, "646 c.p.": 5.0, "624 c.p.": None}
    monkeypatch.setattr(PO, "max_pena", lambda label, rows: pena.get(label))
    st = _state5()
    st[CP.KEY] = {"verified": True, "primary": {"client_is": "accusato", "kind": "procedimento_penale",
                                                "state": "pendente"}}
    plan = WP.build(st, None, [])
    assert [o["lead"] for o in plan["outcomes"]] == ["640 c.p.", "646 c.p.", "624 c.p."]
    assert plan["order_by"] == [WP.BY_PENA]


def test_plan_cap_and_block(plan_on, monkeypatch):
    monkeypatch.setenv("OUTCOMES_MAX", "2")
    plan = WP.build(_state5(), None, [])
    assert len(plan["outcomes"]) == 2
    plan["outcomes"][0]["risk"] = {"pena": "reclusione fino a tre anni"}
    plan["outcomes"][0]["companions"] = ["62-bis c.p."]
    text = WP.block(plan)
    assert text.startswith(WP.BLOCK_HEAD)
    assert "ESITO 2 — Appropriazione — art. 646 c.p." in text and "- fatti: Fatto B1: accertato (S2)" in text
    assert "- articoli collegati: art. 62-bis c.p." in text and "- rischio: pena reclusione fino a tre anni" in text


def test_plan_line_outcomes(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [])
    import src.rag.must_use as MU
    monkeypatch.setattr(MU, "client_line", lambda verified, state=None: ("1490 c.c.", "test"))
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: ["1453 c.c."])
    view = {"analysis": {"elementi": {"1490 c.c.": [{"elemento": "vizio della cosa", "esito": "provato",
                                                     "cita_fatti": ["S2"]}]}}}
    plan = WP.build({}, view, [])
    assert [(o["lead"], o["label"]) for o in plan["outcomes"]] == [("1490 c.c.", "linea principale"),
                                                                  ("1453 c.c.", "linea subordinata")]
    assert plan["outcomes"][0]["facts"] == [{"fact": "vizio della cosa", "state": "accertato", "sentence": "S2"}]


def test_plan_reask_once_naming_missing(plan_on):
    from langchain_core.messages import HumanMessage, SystemMessage
    plan = WP.build(_state5(), None, [])
    draft = "## 1. Furto\n\nL'art. 624 c.p. si applica.\n\n## 2. Appropriazione\n\nL'art. 646 c.p. no."
    asked = []

    def call(m, t):
        asked.append(m)
        return draft + "\n\n## 3. Truffa\n\nL'art. 640 c.p. è escluso."
    got = WP.run_check(plan, draft, [SystemMessage(content="s"), HumanMessage(content="h")], 100, call)
    assert got["reasked"] and len(asked) == 1 and got["sections_found"] == [1, 2, 3]
    assert "ESITO 3 — Truffa (art. 640 c.p.)" in asked[0][-1].content
    again = WP.run_check(plan, got["raw"], [HumanMessage(content="h")], 100, call)
    assert not again["reasked"] and len(asked) == 1


def test_plan_reask_still_missing_goes_out(plan_on):
    from langchain_core.messages import HumanMessage
    plan = WP.build(_state5(), None, [])
    got = WP.run_check(plan, "## 1. Solo\n\nL'art. 646 c.p.", [HumanMessage(content="h")], 100, lambda m, t: "")
    assert got["reasked"] and got["raw"] == "## 1. Solo\n\nL'art. 646 c.p." and got["missing_after"] == [1, 3]


def test_plan_log_and_skipped(plan_on, monkeypatch, vlogged):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setenv("SECONDARY_ARGUED", "true")
    plan = WP.build(_state5(), None, [])
    WP.log({}, plan, {"sections_found": [1], "reasked": True}, WP.skipped())
    got = _one(vlogged, WP.EVENT)
    assert got["rewrites_skipped"] == ["WRITER_MUST_USE", "SECONDARY_ARGUED"]
    assert set(got) >= {"outcomes", "order_by", "sections_found", "reasked", "rewrites_skipped"}
    assert set(got["outcomes"][0]) == {"lead", "label", "facts", "companions", "risk"}


def test_plan_off(monkeypatch):
    monkeypatch.delenv("WRITER_PLAN", raising=False)
    assert WP.build(_state5(), None, []) is None and WP.block(None) == ""


# --- part 6: FOUND_LISTED ---------------------------------------------------------------------------------------------

def _ruling(n, passage=""):
    return {"id": f"r{n}", "estremi": f"Cass. civ., Sez. 2, n. {n}/2021 (01.02.2021)", "passage": passage}


def test_rulings_block_cap_rank_dedupe(monkeypatch):
    monkeypatch.setenv("RULINGS_LISTED_PER_ARTICLE", "2")
    after = {"1490 c.c.": [_ruling(11, "Il  vizio\nva denunciato."), _ruling(12), _ruling(13, "x")],
             "1491 c.c.": [_ruling(11, "doppione"), _ruling(21, "Passo inventato.")]}
    work = {"mains": ["1490 c.c."], "companions": {"1490 c.c.": ["1491 c.c."]}}
    got = FL.rulings_block(after, work, ["Cass. civ., Sez. 2, n. 12/2021"])
    text = got["text"]
    assert text.startswith(FL.RULINGS_HEAD + "\n\n" + FL.OPENING)
    assert "- Cass. civ., Sez. 2, n. 11/2021: «Il vizio va denunciato.»" in text
    assert "n. 12/2021" not in text and "n. 13/2021" in text            # printed already: the next in rank
    assert "doppione" not in text and "n. 21/2021" in text
    assert "(01.02.2021)" not in text                                    # row 141: no date while PRINT_DATES is off
    assert got["per_article"] == {"1490 c.c.": 2, "1491 c.c.": 1} and got["with_passage"] == 3


def test_norms_block_grouped_and_argued():
    work = {"mains": ["1490 c.c."], "companions": {"1490 c.c.": ["1491 c.c."]},
            "outcomes": [{"title": "Garanzia", "lead": "1490 c.c."}]}
    texts = [{"label": "1490 c.c.", "rubrica": "Garanzia per i vizi della cosa venduta"}]
    got = FL.norms_block("Si applica l'art. 1490 c.c.", ["1490 c.c.", "1491 c.c.", "2043 c.c."], work, texts, {})
    assert got["text"].splitlines()[:4] == [FL.NORMS_HEAD, "", "**Garanzia — art. 1490 c.c.**",
                                            "- art. 1490 c.c. (Garanzia per i vizi della cosa venduta) — "
                                            + FL.ARGUED]
    assert f"- art. 1491 c.c. — {FL.NOT_ARGUED}" in got["text"] and f"**{FL.GROUP_OTHER}**" in got["text"]


def test_found_listed_apply_and_log(monkeypatch, vlogged):
    monkeypatch.setenv("FOUND_LISTED", "true")
    st = {"opinion_writer": {"articles": ["1490 c.c."], "text": "Art. 1490 c.c.", "texts": []},
          FL.WORK: {"mains": ["1490 c.c."], "companions": {}}}
    out = FL.apply(st, "Corpo.", {"1490 c.c.": [_ruling(31, "Passo.")]})
    assert out.index(FL.NORMS_HEAD) < out.index(FL.RULINGS_HEAD)
    got = _one(vlogged, FL.EVENT)
    assert got["rulings_listed"] == 1 and got["with_passage"] == 1 and got["without_passage"] == 0
    monkeypatch.delenv("FOUND_LISTED")
    assert FL.apply(st, "Corpo.", {}) == "Corpo."


# --- end to end: the fixture's answer, each switch alone, all six, all off ----------------------------------------------

import _fixture_79_15_0 as H                       # noqa: E402
import test_v79_15_0_fixture_civil as CIVIL        # noqa: E402
import test_v79_15_0_fixture_penal as PENAL        # noqa: E402

E2E_NOTES = {"civil": [{"id": "caparra", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Caparra",
                        "groups": [["1385 c.c."]], "fetch": ["1453 c.c."], "facts": ["Una caparra fu versata."],
                        "branches": [_branch("recesso", ["Si recede."], "1385 c.c.", "Recesso"),
                                     _branch("risoluzione", ["Si chiede la risoluzione."], "1453 c.c.", "Risoluzione")],
                        "text": "Testo inventato."}],
             "penal": [{"id": "cassa", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "Cassa",
                        "groups": [["646 c.p.", "624 c.p."]], "fetch": ["62-bis c.p."], "facts": ["Denaro trattenuto."],
                        "branches": [_branch("app", ["Lo aveva già."], "646 c.p.", "Appropriazione"),
                                     _branch("furto", ["Lo ha preso."], "624 c.p.", "Furto")],
                        "text": "Linea principale: art. 646 c.p."}]}
BASE = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "NOTE_BRANCHES": "true", "LINE_STEP": "true",
        "NOTES_DIR_LOAD": "true", "OPINION_WRITER": "true", "REQUEST_TYPES": "true"}
NEW_STRINGS = (CP.NOT_ESTABLISHED, FL.NORMS_HEAD, FL.RULINGS_HEAD)


def _judge(messages, max_tokens):
    h = messages[-1].content
    sid = re.search(r"^(S\d+) ", h, re.MULTILINE).group(1)
    out = []
    for block in h.split("\n\n[")[1:]:
        obj = {"nota": re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)}
        for key, _ in re.findall(r"^([FN]\d|B\d+\.W\d+) (.+)$", block, re.MULTILINE):
            obj[key] = "no" if key.startswith("N") else sid
        out.append(obj)
    return json.dumps(out)


def _run(name, flags, monkeypatch, tmp_path):
    where = tmp_path / "note"
    where.mkdir()
    (where / "a.json").write_text(json.dumps(E2E_NOTES[name], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    DN._DIR_MERGED.clear()
    monkeypatch.setattr(DN, "data_notes", lambda: [])
    monkeypatch.setattr(DN, "_facts_call", _judge)
    asked = []

    def call(m, t):
        asked.append([x.content for x in m])
        return "## 1. Linea principale\n\nTesto inventato sul caso. " * 3
    monkeypatch.setattr(O, "_default_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "none"))
    case = CIVIL if name == "civil" else PENAL

    class C:
        pass
    c = C()
    for k in dir(case):
        if not k.startswith("__"):
            setattr(c, k, getattr(case, k))
    c.ENV = {**dict(getattr(case, "ENV", None) or {}), **BASE, **{f: "true" for f in flags}}
    run = H.run(monkeypatch, tmp_path, c)
    return run, asked


@pytest.mark.parametrize("name", ["civil", "penal"])
@pytest.mark.parametrize("flags", [()] + [(f,) for f in FLAGS] + [FLAGS])
def test_e2e_each_switch(name, flags, monkeypatch, tmp_path):
    run, asked = _run(name, flags, monkeypatch, tmp_path)
    seen = [e for e, _, _ in run["events"]]
    for f, event in EVENTS.items():
        if f in flags:
            assert seen.count(event) == 1, (f, event)
        else:
            assert event not in seen, (f, event)
    answer = str(run["answer"])
    if not flags:
        assert not any(s in answer for s in NEW_STRINGS)
        assert all(WP.BLOCK_HEAD not in "".join(a) and FE.FACTS_HEAD not in "".join(a) for a in asked)
    if "WRITER_PLAN" in flags:
        assert any(WP.BLOCK_HEAD in a[-1] for a in asked)
    if "FACTS_ESTABLISHED" in flags:
        assert any(FE.FACTS_HEAD in a[-1] for a in asked)
    if "FOUND_LISTED" in flags:
        assert FL.NORMS_HEAD in answer
    if "CLIENT_POSITION" in flags:          # the fixture has no model: not established, said in one line
        assert answer.count(CP.NOT_ESTABLISHED) == 1
