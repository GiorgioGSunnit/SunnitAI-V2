"""79.19.40, row 200 (src/rag/line_step.py): (a) check_roles refuses a «linea» on any norm whose fit is «no», verified
or not, a C or an R id alike, as it does for the verified «no» -- the retry's note on the first attempt, «esclusa» on
the retry; (b) the R list leaves out an unverified «no». Invented articles (902-907 c.c. of the 79.19.36 fixture) and
sentences; no model, no graph."""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from src.rag import line_step as L  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")


CIVIL = {"rito": {"valore": "civile"}}
SENTENCES = [{"id": "S1", "text": "La fornitura è stata consegnata il 3 marzo con tre macchine su cinque."}]
REASON = "Il venditore non ha promesso alcun risultato"


@pytest.fixture
def events(monkeypatch):
    seen = []
    monkeypatch.setattr(L, "_log", lambda event, data: seen.append((event, data)))
    return seen


def _inp(state="unverified", **over):
    """902 c.c. the claim's article, 903 c.c. a grade-3 record the fit said «no» to without verifying it, 905 c.c."""
    norms = [T36._norm("902 c.c."), T36._norm("903 c.c."), T36._norm("905 c.c.")]
    norms[1]["fit_check"] = {"fit": "no", "state": state, "cita_fatti": [], "perche": REASON + "."}
    inp = T36._inp(frame=CIVIL, norms=norms, graded=[{"article": n["article"], "grade": 3} for n in norms],
                   places={"903 c.c.": {"rerank": 1}, "905 c.c.": {"rerank": 2}}, settled_charge="",
                   institution_claim={"articles": ["902 c.c."]}, contract_type={}, sentences=SENTENCES, charge="")
    inp.update(over)
    return inp


def test_said_no_reads_any_no_of_the_fit():
    for state in ("unverified", "verified_weak", "verified"):
        assert L.said_no({"fit_check": {"fit": "no", "state": state}})
    assert L.said_no({"fit_no_verified": True})
    assert not L.said_no({"fit_check": {"fit": "si", "state": "unverified"}})
    assert not L.said_no({"fit_check": {"fit": "dipende", "state": "verified"}})
    assert not L.said_no({}) and not L.said_no(None)


def test_an_unverified_no_candidate_is_marked_and_keeps_its_reason():
    cands, _ = L.line_candidates(_inp())
    no = next(c for c in cands if c["article"] == "903 c.c.")
    assert (no["fit_no"], no["fit_said_no"], no["fit_reason"]) == (False, True, REASON + ".")
    assert all(not c["fit_said_no"] for c in cands if c["article"] != "903 c.c.")


@pytest.mark.parametrize("state", ["unverified", "verified_weak"])
def test_a_linea_on_an_unverified_no_is_refused_then_read_as_esclusa(events, state):
    over = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il risultato era pattuito."},
                       {"id": "C3", "ruolo": "linea", "perché": "La fornitura è difforme."}])
    call, seen = T36._replies(over, over)
    res = L.analyse(_inp(state), call=call)
    assert len(seen) == 2 and res["status"] == "ok" and res["counters"]["line_step_retried"] == 1
    assert res["calls"][0]["status"] == "malformed" and "giudizio «no», al più «subordinata»" in res["calls"][0]["error"]
    assert res["analysis"]["linea_principale"]["articolo"] == "905 c.c."
    assert {r["id"]: r["ruolo"] for r in res["line_step"]["roles"]} == {"C2": "esclusa", "C3": "linea"}
    logged = [d for e, d in events if e == "line_over_fit_no"]
    assert [(d["outcome"], d["verified"], d["fit_reason"]) for d in logged] == [
        ("refused", False, REASON + "."), ("esclusa", False, REASON + ".")]
    line = "C2 ha giudizio di applicabilità «no»: può essere al più «subordinata»; scegli un'altra «linea»"
    assert seen[1][0][1].content == seen[0][0][1].content + "\n\n" + line
    assert res["line_step"]["retry_note"] == line == L.config()["labels"]["retry_fit_no_unverified"].format(id="C2")


def test_an_unverified_no_may_be_subordinata(events):
    call, seen = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "La pretesa è fondata."},
                                          {"id": "C2", "ruolo": "subordinata", "perché": "In subordine."}]))
    res = L.analyse(_inp(), call=call)
    assert len(seen) == 1 and res["status"] == "ok"
    assert res["analysis"]["linea_principale"]["articolo"] == "902 c.c."
    assert res["analysis"]["linea_subordinata"]["articolo"] == "903 c.c."
    assert [d["outcome"] for e, d in events if e == "line_over_fit_no"] == ["subordinata"]


def test_a_verified_no_keeps_its_own_note_and_log():
    over = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "x"}, {"id": "C3", "ruolo": "linea", "perché": "y"}])
    inp = _inp("verified")
    inp["norms"][1]["fit_no_verified"] = True
    call, seen = T36._replies(over, over)
    res = L.analyse(inp, call=call)
    assert "giudizio «no» verificato" in res["calls"][0]["error"]
    assert res["line_step"]["retry_note"].startswith("C2 ha giudizio «no» verificato")
    assert all("verified" not in d for d in res["line_step"]["over_fit_no"])


def test_the_r_list_leaves_out_an_unverified_no(events):
    norms = [T36._norm(f"{n} c.c.") for n in range(901, 910)]
    norms[7]["fit_check"] = {"fit": "no", "state": "unverified", "perche": REASON}          # 908 c.c.
    norms[8]["fit_check"] = {"fit": "si", "state": "unverified", "perche": ""}              # 909 c.c.: listed as before
    inp = T36._inp(frame=CIVIL, norms=norms, graded=[{"article": n["article"], "grade": 2} for n in norms],
                   places={}, settled_charge="", institution_claim={"articles": [f"{n} c.c." for n in range(901, 907)]},
                   contract_type={}, sentences=SENTENCES, charge="")
    cands, others = L.line_candidates(inp)
    assert len(cands) == 6 and "908 c.c." not in [c["article"] for c in cands]
    listed = [o["article"] for o in others]
    assert "908 c.c." not in listed and "909 c.c." in listed and "907 c.c." in listed
    assert [d for e, d in events if e == "line_others_fit_no"] == [{"left_out": ["908 c.c."]}]


def test_check_roles_refuses_a_linea_on_an_r_id_whose_fit_is_no(events):
    cands = [{"id": "C1", "article": "902 c.c.", "fit_no": False}]
    others = [{"id": "R1", "article": "908 c.c.", "fit_said_no": True, "fit_reason": REASON}]
    items = [{"id": "R1", "ruolo": "linea", "perche": "x"}, {"id": "C1", "ruolo": "linea", "perche": "y"}]
    with pytest.raises(L.FitNoLine):
        L.check_roles(items, cands, others)
    got = L.check_roles(items, cands, others, refuse_fit_no=False)                  # the retry: the R id is no item
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea")] and got["ignored"] == ["R1"]
    assert [d["outcome"] for d in got["over_fit_no"]] == ["refused", "esclusa"][1:]


def test_another_candidate_the_fit_said_no_to_is_not_forced_and_the_fallback_takes_it_last():
    cand = {"id": "C1", "article": "646 c.p.", "road": "grado 3", "fit_no": False, "fit_said_no": True}
    other = {"id": "C2", "article": "624 c.p.", "road": "grado 3", "fit_no": False, "fit_said_no": False}
    with pytest.raises(ValueError):             # no «linea» said: it is not made one over the fit's «no»
        L.check_roles([{"id": "C2", "ruolo": "subordinata", "perche": "x"}], [cand, other], [], charge_id="C1")
    assert L.fallback_candidate({"charge": "646 c.p."}, [cand, other])["id"] == "C2"
    assert L.fallback_candidate({"charge": "646 c.p."}, [cand])["id"] == "C1"         # the only one left: it


# --- 79.19.40.1: the fixed charge and a user-named article are as on 79.19.38 -------------------------------------------------

PENAL = {"rito": {"valore": "penale"}}


def _penal(state="unverified", **over):
    norms = [T36._norm("646 c.p."), T36._norm("624 c.p.")]
    norms[0]["fit_check"] = {"fit": "no", "state": state, "cita_fatti": [], "perche": REASON + "."}
    inp = T36._inp(frame=PENAL, norms=norms, graded=[{"article": n["article"], "grade": 3} for n in norms], places={},
                   settled_charge="646 c.p.", institution_claim={}, contract_type={}, sentences=SENTENCES,
                   charge="646 c.p.", side="difesa", claimant=False)
    inp.update(over)
    return inp


def test_the_fixed_charge_leads_over_an_unverified_no(events):
    inp = _penal()
    cands, _ = L.line_candidates(inp)
    charge = cands[0]
    assert (charge["article"], charge["fit_no"], charge["fit_said_no"]) == ("646 c.p.", False, False)
    assert charge["fit_reason"] == REASON + "."                             # its reason still shown
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "646 c.p.", "fixed": True, "why": ""}
    call, seen = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "È l'addebito."}]))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "646 c.p."
    assert not [d for e, d in events if e == "line_over_fit_no"]


def test_the_fixed_charge_is_still_refused_on_a_verified_no():
    inp = _penal("verified")
    inp["norms"][0]["fit_no_verified"] = True
    cands, _ = L.line_candidates(inp)
    assert cands[0]["fit_no"] and L.fixed_charge(inp, cands)["why"] == "fit_no"


def test_a_user_named_article_leads_and_is_listed_over_an_unverified_no(events):
    inp = _inp(user_named=["art. 903 c.c."])
    cands, _ = L.line_candidates(inp)
    no = next(c for c in cands if c["article"] == "903 c.c.")
    assert (no["fit_no"], no["fit_said_no"]) == (False, False)
    call, seen = T36._replies(json.dumps([{"id": no["id"], "ruolo": "linea", "perché": "L'utente lo indica."}]))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and res["analysis"]["linea_principale"]["articolo"] == "903 c.c."
    # (b): listed among the R records as on 79.19.38; another unverified «no» is still left out
    norms = [T36._norm(f"{n} c.c.") for n in range(901, 910)]
    for i in (7, 8):
        norms[i]["fit_check"] = {"fit": "no", "state": "unverified", "perche": REASON}
    inp = T36._inp(frame=CIVIL, norms=norms, graded=[{"article": n["article"], "grade": 2} for n in norms],
                   places={}, settled_charge="", institution_claim={"articles": [f"{n} c.c." for n in range(901, 907)]},
                   contract_type={}, sentences=SENTENCES, charge="", user_named=["908 c.c."])
    _, others = L.line_candidates(inp)
    listed = [o["article"] for o in others]
    assert "908 c.c." in listed and "909 c.c." not in listed
    assert [d for e, d in events if e == "line_others_fit_no"] == [{"left_out": ["909 c.c."]}]
    named_no = T36._inp(frame=CIVIL, norms=[T36._norm("902 c.c."), T36._norm("903 c.c.", fit_no=True)],
                        graded=[{"article": "902 c.c.", "grade": 3}, {"article": "903 c.c.", "grade": 3}], places={},
                        settled_charge="", institution_claim={"articles": ["902 c.c."]}, contract_type={},
                        sentences=SENTENCES, charge="", user_named=["903 c.c."])
    assert next(c for c in L.line_candidates(named_no)[0] if c["article"] == "903 c.c.")["fit_no"]     # verified: held
