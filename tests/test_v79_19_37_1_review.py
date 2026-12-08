"""Review of 79.19.37.1 (Antonelo, 4 Dec 2026, afternoon) -- on 76d868b; rows 176-177 of
strategy_review_v7919371_4dec.md:

  176  the «addebito definito» candidate is fixed as the «linea» only when it is a charge someone made (the user's
       article, the charge named in the text); one the first reading supposed (read_hypothesis, case_frame) is a
       candidate as on 79.19.37 -- the step chooses, row 168 still makes it the «linea» for an accused naming none;
  177  the «difesa» candidates ship off («max_defences» 0): an accused's step is offered no D id, names no «linea
       difensiva», and the general-part records reach the writer as «parte generale» as before; the mechanism stays
       (the value 3 brings it back, as the tests of 79.19.36.1 and 79.19.37.1 set it).

Synthetic fixtures only (invented parties and facts); no model, no graph.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_step as L  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402
import test_v79_19_36_1 as T361  # noqa: E402
import test_v79_19_37_1 as T371  # noqa: E402


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


def _supposed(inp, rule="read_hypothesis"):
    inp["settled_charge_rule"] = rule
    return inp


# --- 176. a charge the first reading supposed is a candidate, not the fixed «linea» ----------------------------------------

def test_a_supposed_charge_is_not_fixed_and_the_step_chooses(events):
    inp = _supposed(T371._victim_inp())
    cands, others = L.line_candidates(inp)
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "646 c.p.", "fixed": False, "why": "hypothesis"}
    assert "già fissato" not in L.human_text(inp, cands, others)
    reply = [{"id": "C1", "ruolo": "subordinata", "perché": "Resta l'ipotesi alternativa."},
             {"id": "C2", "ruolo": "linea", "perché": "Il collega ha sottratto la bicicletta."}]
    call, seen = T36._replies(json.dumps(reply))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and res["status"] == "ok" and not res["line_step"]["fallback"]
    a = res["analysis"]
    assert a["linea_principale"]["articolo"] == "624 c.p."                      # the reply's «linea», not demoted
    assert [x["articolo"] for x in a[A.SUBORDINATES]] == ["646 c.p."]
    fixed = next(d for e, d in events if e == "charge_fixed")
    assert (fixed["fixed"], fixed["why"], fixed["demoted"], fixed["forced"]) == (False, "hypothesis", [], False)
    assert res["counters"]["line_step_charge_fixed"] == 0 and res["counters"]["line_step_demoted"] == 0


@pytest.mark.parametrize("rule", ["user_article", ""])      # 79.19.39.2: «rubrica_match» is supposed (test_v79_19_39_2)
def test_a_charge_someone_made_is_fixed_as_before(rule):
    inp = _supposed(T371._victim_inp(), rule)
    cands, others = L.line_candidates(inp)
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "646 c.p.", "fixed": True, "why": ""}
    assert L.human_text(inp, cands, others).endswith(L.config()["labels"]["charge_fixed"].format(id="C1",
                                                                                                    article="646 c.p."))


def test_the_frame_s_reading_is_a_supposed_charge_too():
    inp = _supposed(T371._victim_inp(), "case_frame")
    assert L.fixed_charge(inp, L.line_candidates(inp)[0])["why"] == "hypothesis"


def test_an_accused_s_supposed_charge_is_still_the_linea_when_the_reply_names_none(events):
    """Row 168 unchanged: «linea» is the charge by the prompt's own rule for an accused."""
    inp = _supposed(T361._accused_inp())
    reply = [{"id": "C1", "ruolo": "esclusa", "perché": "Ha solo reagito."},
             {"id": "C2", "ruolo": "subordinata", "perché": "La minaccia resta da valutare."}]
    call, _ = T36._replies(json.dumps(reply))
    res = L.analyse(inp, call=call)
    assert res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "582 c.p."
    assert res["line_step"]["charge_forced"] == "C1" and res["line_step"]["charge_fixed"]["fixed"] is False


def test_the_step_s_input_carries_how_the_charge_was_settled():
    state = {"charge": {"article": "646 c.p.", "rule": "read_hypothesis"}, "records": {}}
    assert A.settled_charge_rule(state) == "read_hypothesis"
    assert A.settled_charge_rule({"charge": {"article": "572 c.p.", "rule": "user_article"}}) == "user_article"
    assert A.settled_charge_rule({}) == "" and A.settled_charge_rule({"charge": None}) == ""
    # the function the flow calls (interactive_flow.analyse_case -> analysis_step.inputs -> line_step.analyse)
    inp = A.inputs({"charge": {"article": "646 c.p.", "rule": "read_hypothesis"}, "records": {}})
    assert (inp["settled_charge"], inp["settled_charge_rule"]) == ("646 c.p.", "read_hypothesis")
    assert A.inputs({"records": {}})["settled_charge_rule"] == ""
    # every rule posture.choose_charge writes is on one side or the other -- 79.19.39.2 (Flav, 8 Dec): the fixed side is
    # the user's text alone («rubrica_match», the first read's hypothesis by its rubrica, is supposed); the method's
    # step-aside (interactive_flow.CHARGE_STOPS_METHOD) is not the line step's rule and is left as it was
    from src.rag import posture
    rules = set(posture.CHARGE_RULES) | {posture.FRAME_CHARGE_RULE}
    assert posture.FRAME_CHARGE_RULE in L.HYPOTHESIS_RULES and rules - set(L.HYPOTHESIS_RULES) == {"user_article"}


# --- 177. the «difesa» candidates ship off --------------------------------------------------------------------------------

def test_the_defence_candidates_ship_off_and_an_accused_s_step_names_no_defence_line(events):
    assert L.config()["max_defences"] == 0
    inp = _supposed(T361._accused_inp(), "user_article")
    cands, others = L.line_candidates(inp)
    assert L.defence_candidates(inp, cands) == []
    human = L.human_text(inp, cands, others, [])
    assert "ARTICOLI PER LA DIFESA" not in human and "puoi indicare una «linea difensiva»" not in human
    # a reply that still writes a D id: an unknown id, dropped -- the charge is the «linea», no defence line made up
    reply = [{"id": "C1", "ruolo": "linea", "perché": "È l'addebito."},
             {"id": "C2", "ruolo": "subordinata", "perché": "La minaccia resta da valutare."},
             {"id": "D1", "ruolo": "linea difensiva", "perché": "Ha reagito a un'aggressione in atto."}]
    call, _ = T36._replies(json.dumps(reply))
    res = L.analyse(inp, call=call)
    assert res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "582 c.p."
    assert [x["articolo"] for x in res["analysis"][A.SUBORDINATES]] == ["612 c.p."]
    assert not res["analysis"].get(A.DEFENCE_LINE) and res["line_step"]["defence"] == ""
    assert res["counters"]["line_step_defences"] == 0 and res["line_step"]["bad_ids"] == ["D1"]


def test_the_value_three_brings_the_defence_candidates_back(monkeypatch):
    monkeypatch.setitem(L.config(), "max_defences", 3)
    inp = T361._accused_inp()
    assert [d["id"] for d in L.defence_candidates(inp, L.line_candidates(inp)[0])][:1] == ["D1"]
