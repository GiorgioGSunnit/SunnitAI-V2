"""Review of 79.19.37 (Antonelo, 4 Dec 2026) -- on 44c6e5e; rows 168-171 of strategy_review_v791937_4dec.md:

  168  an accused's reply naming no «linea» (the charge «esclusa», a D id given «linea») no longer fails the step: the
       settled charge is the «linea» by the prompt's own rule, the reply's other roles kept («charge_forced»);
  169  a reply with no single «linea» is retried with one line saying so, and the error carries the reply's roles;
  170  the procedure block reads an offence's facts from its own row when it is no planned reference;
  171  on a penal frame with a civil matter beside it, the penal view takes no c.c. / c.p.c. article: they are the
       civil step's.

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
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import procedural_facts as pf  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402
import test_v79_19_36_1 as T361  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")



@pytest.fixture(autouse=True)
def _defences_on(monkeypatch):
    """4 Dec review (row 177): the «difesa» candidates ship off (max_defences 0); these tests are of the mechanism."""
    monkeypatch.setitem(L.config(), "max_defences", 3)


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


# --- 168. an accused: the charge is the «linea» ---------------------------------------------------------------------------

NO_LINE = [{"id": "C1", "ruolo": "esclusa", "perché": "Ha solo reagito a un'aggressione."},
           {"id": "C2", "ruolo": "subordinata", "perché": "La minaccia resta da valutare."},
           {"id": "D1", "ruolo": "linea", "perché": "Ha reagito a un'aggressione in atto."}]


def test_an_accused_s_reply_naming_no_linea_keeps_its_roles_and_the_charge_is_the_linea(events):
    call, seen = T36._replies(json.dumps(NO_LINE))
    res = L.analyse(T361._accused_inp(), call=call)
    assert len(seen) == 1 and res["status"] == "ok" and not res["line_step"]["fallback"]
    a = res["analysis"]
    assert a["linea_principale"]["articolo"] == "582 c.p." and a["linea_principale"]["stato"] == A.VERIFIED
    assert a[A.DEFENCE_LINE]["articolo"] == "52 c.p."
    assert [x["articolo"] for x in a[A.SUBORDINATES]] == ["612 c.p."]
    assert res["line_step"]["charge_forced"] == "C1"
    assert [d["charge_forced"] for e, d in events if e == "line_step"] == ["C1"]
    roles = {r["id"]: r["ruolo"] for r in res["line_step"]["roles"]}
    assert roles == {"C1": "linea", "C2": "subordinata", "D1": "linea difensiva"}


def test_the_charge_is_not_forced_for_a_claimant_nor_on_a_verified_no_nor_over_a_named_linea():
    cands, others = L.line_candidates(T36._inp())
    items = L.parse_roles(json.dumps([{"id": "C1", "ruolo": "esclusa", "perché": "x"}]))
    assert L.charge_candidate(T36._inp(), cands) == ""                                   # a claimant: no charge id
    with pytest.raises(ValueError):
        L.check_roles(items, cands, others)
    inp = T361._accused_inp()
    cands, _ = L.line_candidates(inp)
    defences = L.defence_candidates(inp, cands)
    assert L.charge_candidate(inp, cands) == "C1"
    named = L.parse_roles(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "x"}]))
    got = L.check_roles(named, cands, [], defences, charge_id="C1")
    assert got["charge_forced"] == "" and [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C2", "linea")]
    no = [dict(c, fit_no=True) if c["id"] == "C1" else c for c in cands]             # the fit's verified «no»: row 125
    with pytest.raises(ValueError):
        L.check_roles(L.parse_roles(json.dumps(NO_LINE)), no, [], defences, charge_id="C1")


# --- 169. the retry says what was wrong; the error carries the roles ---------------------------------------------------------

def test_a_reply_with_no_single_linea_is_retried_with_one_line_saying_so():
    two = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}, {"id": "C2", "ruolo": "linea", "perché": "y"}])
    good = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "y"}])
    call, seen = T36._replies(two, good)
    res = L.analyse(T36._inp(), call=call)
    assert len(seen) == 2 and res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "902 c.c."
    error = res["calls"][0]["error"]
    assert error.startswith("2 linee valide (una sola richiesta)") and error.endswith("ruoli: C1=linea, C2=linea")
    note = res["line_step"]["retry_note"]
    assert note == L.config()["labels"]["retry_one_line"].format(n=2) and "esattamente una «linea»" in note
    first, second = seen[0][0], seen[1][0]
    assert second[0].content == first[0].content and second[1].content == first[1].content + "\n\n" + note


def test_any_other_failure_is_retried_on_the_same_input():
    call, seen = T36._replies("nessun JSON", json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(T36._inp(), call=call)
    assert len(seen) == 2 and seen[1][0][1].content == seen[0][0][1].content and res["line_step"]["retry_note"] == ""


# --- 170. the procedure block's facts ------------------------------------------------------------------------------------------

FRAUD = ("Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto profitto "
         "con altrui danno, è punito con la reclusione da sei mesi a tre anni e con la multa da euro 51 a euro 1.032. "
         "Il delitto è punibile a querela della persona offesa, salvo che ricorra taluna delle circostanze previste dal "
         "capoverso precedente.")


def _row(number, code, text):
    return {"_article": (number, code), "s": {"plain_text": text}}


def test_an_offence_that_is_no_planned_reference_takes_its_facts_from_its_own_row(events, monkeypatch):
    monkeypatch.setattr(flow, "_log", lambda event, data: events.append((event, data)))
    charged, other = _row("640", "c.p.", FRAUD), _row("1398", "c.c.", "Colui che ha contrattato come rappresentante …")
    offences = [("640", "Truffa")]
    # today's reading (the planned rows only): no facts for the charged offence -> «da verificare (non lette …)»
    assert "640" not in pf.by_number([other])
    got = flow.offence_facts_of(offences, [other], [other, charged])
    assert set(got) == {"640"} and got["640"].get("querela")
    assert [d for e, d in events if e == "procedure_facts_own_row"] == [{"articles": ["640 c.p."]}]
    events.clear()
    assert flow.offence_facts_of(offences, [charged], [other, charged]) == got           # a planned one: as before
    assert not [e for e, _ in events if e == "procedure_facts_own_row"]
    assert flow.offence_facts_of([("999", "x")], [other], [other, charged]) == {}        # no row at all: none


# --- 171. the penal view beside a civil step ---------------------------------------------------------------------------------

def _victim_inp(pretesa=True):
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "persona offesa"}, "cliente": {"nome": "Anna Riva"}}
    if pretesa:
        frame["quesiti"] = [{"testo": "Come posso ottenere la restituzione del bene?"}]
    arts = ("646 c.p.", "624 c.p.", "948 c.c.", "2920 c.c.", "1803 c.c.", "700 c.p.c.")
    norms = [{"article": a, "rubrica": f"Rubrica {a}", "text": f"Testo dell'art. {a}."} for a in arts]
    facts = [{"id": "S1", "text": "Anna Riva ha prestato un bene a un conoscente, che lo ha venduto a un terzo."},
             {"id": "S2", "text": "Anna Riva ha sporto denuncia e chiede la restituzione del bene."}]
    inp = A.make_input(frame, norms, facts, ["Come posso ottenere la restituzione del bene?"], "Anna Riva")
    inp.update(graded=[{"article": a, "grade": 3} for a in arts[:4]] + [{"article": a, "grade": 2} for a in arts[4:]],
               places={a: {"rerank": i + 1} for i, a in enumerate(arts)}, settled_charge="646 c.p.", aliases={},
               contract_type={})
    return inp


def test_the_penal_view_beside_a_civil_step_takes_no_civil_code_article(events):
    inp = _victim_inp()
    inp["frame_matters"] = [{"matter": "penale", "charge": "646 c.p."}, {"matter": "civile", "pretesa": "restituzione"}]
    cands, others = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["646 c.p.", "624 c.p."] and others == []
    left = [d for e, d in events if e == "line_civil_to_its_step"]
    assert left == [{"left_out": ["948 c.c.", "2920 c.c.", "1803 c.c.", "700 c.p.c."]}]
    # the civil step's own input is untouched: its frame is the civil view, one matter
    civ = A.civil_input(inp, inp["frame_matters"])
    assert civ is not None and [c["article"] for c in L.line_candidates(civ)[0]][:2] == ["948 c.c.", "2920 c.c."]


def test_a_penal_frame_with_no_civil_matter_keeps_its_civil_articles(events):
    inp = _victim_inp()
    inp["frame_matters"] = [{"matter": "penale", "charge": "646 c.p."}]
    cands, others = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["646 c.p.", "624 c.p.", "948 c.c.", "2920 c.c."]
    assert [o["article"] for o in others] == ["1803 c.c.", "700 c.p.c."]
    assert not [e for e, _ in events if e == "line_civil_to_its_step"]
