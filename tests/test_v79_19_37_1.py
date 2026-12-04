"""79.19.37.1 (Flav, 4 Dec; rows 172-173 of strategy_review_v791937_4dec.md):

  172  on a penal view the «addebito definito» candidate is the «linea» unless the fit verifiably said «no» to it, for
       every client; the reply assigns the subordinates and the «linea difensiva» only (its «linea» on another
       candidate read as «subordinata»); logged «charge_fixed». The fit runs on every charged record
       (interactive_flow.fit_charged_topup).
  173  the «difesa» candidates only from data/defence_articles.json; analysis_step.in_defence_set unchanged.

Synthetic fixtures only (invented parties and facts); no model, no graph.
"""

import json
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

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import applicability  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402
import test_v79_19_36_1 as T361  # noqa: E402


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


FACTS = [{"id": "S1", "text": "Marta Neri ha prestato la sua bicicletta a un collega per una settimana."},
         {"id": "S2", "text": "Il collega non l'ha restituita e l'ha venduta a un negozio dell'usato."},
         {"id": "S3", "text": "Marta Neri ha sporto querela."}]


def _victim_inp(fit_no=False):
    """The offended party on a penal view: the settled charge 646 c.p. (C1), 624 c.p. (C2), 625 c.p. listed."""
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "persona offesa"}, "cliente": {"nome": "Marta Neri"}}
    arts = ("646 c.p.", "624 c.p.", "625 c.p.")
    norms = [{"article": a, "rubrica": r, "text": f"Testo dell'art. {a}."}
             for a, r in zip(arts, ("Appropriazione indebita", "Furto", "Circostanze aggravanti"))]
    if fit_no:
        norms[0].update(fit_no_verified=True, fit_check={"fit": "no", "state": "verified", "cita_fatti": ["S1"],
                                                         "perche": "La bicicletta era stata prestata."})
    inp = A.make_input(frame, norms, FACTS, ["Che reato ha commesso il collega?"], "Marta Neri")
    inp.update(graded=[{"article": "646 c.p.", "grade": 3}, {"article": "624 c.p.", "grade": 3},
                       {"article": "625 c.p.", "grade": 2}],
               places={"624 c.p.": {"rerank": 1}, "646 c.p.": {"rerank": 2}}, settled_charge="646 c.p.", aliases={},
               contract_type={}, frame_matters=[{"matter": "penale", "charge": "646 c.p."}])
    return inp


# --- 172. the charge is the «linea» on a penal view -------------------------------------------------------------------

def test_a_penal_view_fixes_the_charge_and_the_message_says_so():
    inp = _victim_inp()
    cands, others = L.line_candidates(inp)
    assert [(c["id"], c["article"], c["road"]) for c in cands][:2] == [("C1", "646 c.p.", "addebito definito"),
                                                                     ("C2", "624 c.p.", "grado 3")]
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "646 c.p.", "fixed": True, "why": ""}
    human = L.human_text(inp, cands, others)
    note = L.config()["labels"]["charge_fixed"].format(id="C1", article="646 c.p.")
    assert human.endswith("\n\n" + note) and "«subordinata» o «esclusa»" in note
    assert L.config()["labels"]["charge_fixed_defence"] not in human        # no D candidate: no defence sentence
    # an accused with D candidates: the defence sentence after it
    acc = T361._accused_inp()
    c2, o2 = L.line_candidates(acc)
    human = L.human_text(acc, c2, o2, L.defence_candidates(acc, c2))
    assert human.endswith(L.config()["labels"]["charge_fixed"].format(id="C1", article="582 c.p.") + " "
                          + L.config()["labels"]["charge_fixed_defence"])
    # a civil view: no «addebito definito» slot, nothing fixed, no line
    civil = T36._inp()
    c3, o3 = L.line_candidates(civil)
    assert L.fixed_charge(civil, c3) == {} and "addebito definito, già fissato" not in L.human_text(civil, c3, o3)


def test_the_reply_s_linea_on_another_candidate_is_a_subordinate_and_the_charge_leads(events):
    reply = [{"id": "C1", "ruolo": "esclusa", "perché": "Non c'è appropriazione ma sottrazione."},
             {"id": "C2", "ruolo": "linea", "perché": "Il collega ha sottratto la bicicletta."}]
    call, seen = T36._replies(json.dumps(reply))
    res = L.analyse(_victim_inp(), call=call)
    assert len(seen) == 1 and res["status"] == "ok" and not res["line_step"]["fallback"]
    a = res["analysis"]
    assert a["linea_principale"]["articolo"] == "646 c.p." and a["linea_principale"]["stato"] == A.VERIFIED
    assert a["linea_principale"]["tesi"] == A.FALLBACK_TESI["penale"].format(rubrica="Appropriazione indebita")
    assert [x["articolo"] for x in a[A.SUBORDINATES]] == ["624 c.p."]
    assert a[A.SUBORDINATES][0]["tesi"] == "Il collega ha sottratto la bicicletta."
    fixed = [d for e, d in events if e == "charge_fixed"]
    assert fixed == [{"id": "C1", "article": "646 c.p.", "fixed": True, "why": "", "said": "esclusa",
                      "said_perche": "Non c'è appropriazione ma sottrazione.",
                      "demoted": [{"id": "C2", "article": "624 c.p.", "perche": "Il collega ha sottratto la bicicletta."}],
                      "forced": True, "status": "ok", "lead": "646 c.p."}]
    assert res["line_step"]["charge_fixed"] == fixed[0] and res["line_step"]["charge_forced"] == "C1"
    assert res["counters"]["line_step_charge_fixed"] == 1 and res["counters"]["line_step_demoted"] == 1
    assert [d["charge_fixed"] for e, d in events if e == "line_step"] == fixed


def test_a_reply_naming_the_charge_linea_keeps_its_sentence_and_a_listed_linea_is_a_subordinate(events):
    reply = [{"id": "C1", "ruolo": "linea", "perché": "Il collega aveva la bicicletta e l'ha venduta."},
             {"id": "R1", "ruolo": "linea", "perché": "Aggravante da valutare."}]
    call, _ = T36._replies(json.dumps(reply))
    res = L.analyse(_victim_inp(), call=call)
    a = res["analysis"]
    assert a["linea_principale"]["articolo"] == "646 c.p."
    assert a["linea_principale"]["tesi"] == "Il collega aveva la bicicletta e l'ha venduta."
    assert [x["articolo"] for x in a[A.SUBORDINATES]] == ["625 c.p."]
    fixed = next(d for e, d in events if e == "charge_fixed")
    assert fixed["said"] == "linea" and not fixed["forced"] and [x["id"] for x in fixed["demoted"]] == ["R1"]
    assert res["line_step"]["charge_forced"] == ""


def test_a_reply_that_names_no_linea_at_all_is_not_retried():
    call, seen = T36._replies(json.dumps([{"id": "C2", "ruolo": "subordinata", "perché": "Il furto resta possibile."}]))
    res = L.analyse(_victim_inp(), call=call)
    assert len(seen) == 1 and res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "646 c.p."
    assert res["line_step"]["charge_fixed"]["said"] == "" and res["line_step"]["charge_fixed"]["forced"]


def test_a_verified_no_on_the_charge_leaves_the_choice_to_the_step(events):
    inp = _victim_inp(fit_no=True)
    cands, others = L.line_candidates(inp)
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "646 c.p.", "fixed": False, "why": "fit_no"}
    assert "già fissato" not in L.human_text(inp, cands, others)
    call, _ = T36._replies(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il collega ha sottratto la bici."},
                                       {"id": "C1", "ruolo": "subordinata", "perché": "Il prestito resta."}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"]["linea_principale"]["articolo"] == "624 c.p."         # row 125: never the charge's line
    fixed = [d for e, d in events if e == "charge_fixed"]
    assert len(fixed) == 1 and fixed[0]["fixed"] is False and fixed[0]["why"] == "fit_no" and fixed[0]["demoted"] == []
    assert res["counters"]["line_step_charge_fixed"] == 0


def test_the_failed_step_still_leads_with_the_charge(events):
    call, seen = T36._replies("nessun JSON", "ancora nessun JSON")
    res = L.analyse(_victim_inp(), call=call)
    assert len(seen) == 2 and res["line_step"]["fallback"]
    assert res["analysis"]["linea_principale"]["articolo"] == "646 c.p."
    fixed = next(d for e, d in events if e == "charge_fixed")
    assert fixed["fixed"] and fixed["status"] != "ok" and fixed["lead"] == "646 c.p."


# --- 172. the fit on every charged record -----------------------------------------------------------------------------

def _fit_state():
    records = {"646 c.p.": {"article": "646 c.p.", "charged": 1, "grade": 3},
               "624 c.p.": {"article": "624 c.p.", "charged": 2, "grade": 3},
               "625 c.p.": {"article": "625 c.p.", "grade": 2},
               "640 c.p.": {"article": "640 c.p.", "charged": 3, "dropped": "gate"},
               "333 c.p.p.": {"article": "333 c.p.p.", "charged": 4}}
    return {"records": records, "charge": {"article": "646 c.p.", "rule": "read_hypothesis"},
            "sentences": FACTS,
            "applicability": {"judgments": [{"article": "624 c.p.", "fit": "si", "state": "verified"}],
                              "verdicts": {"624 c.p.": {"fit": "si", "state": "verified"}},
                              "not_judged": ["333 c.p.p."]}}


def test_a_charged_record_with_no_judgment_is_judged_and_its_verdict_reaches_the_step(monkeypatch, events):
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    monkeypatch.setattr(flow, "_log", lambda event, data: events.append((event, data)))
    asked = []

    def judge(norms, facts, role, **kw):
        asked.append([n["article"] for n in norms])
        return {"judgments": [{"article": n["article"], "fit": "no", "verified": True, "state": "verified",
                               "failing": "", "why": "cita_fatti: S1", "perche": "La bicicletta era stata prestata.",
                               "reason": ""} for n in norms]}
    state = _fit_state()
    got = flow.fit_charged_topup(state, {"role": "persona offesa"}, [], judge=judge)
    # the dropped record (640), the one already judged (624), the procedure left out (333 c.p.p.): never asked
    assert got == ["646 c.p."] and asked == [["646 c.p."]]
    fit = state["applicability"]
    assert [j["article"] for j in fit["judgments"]] == ["624 c.p.", "646 c.p."]
    assert fit["verdicts"]["646 c.p."]["fit"] == "no" and state["block_counters"]["fit_charged_topup"] == 1
    assert [d for e, d in events if e == "fit_charged_topup"] == [{"articles": ["646 c.p."],
                                                                   "fit": {"646 c.p.": ["no", "verified"]}}]
    assert A.fit_checks(state)[flow._key(flow._parse_label("646 c.p."))]["fit"] == "no"
    assert flow._key(flow._parse_label("646 c.p.")) in A.fit_no_verified(state)
    # judged once: a second pass asks nothing
    assert flow.fit_charged_topup(state, {}, [], judge=judge) == [] and len(asked) == 1


def test_no_topup_with_the_fit_off_or_never_run(monkeypatch):
    state = _fit_state()
    monkeypatch.setattr(applicability, "enabled", lambda: False)
    assert flow.fit_charged_topup(state, {}, [], judge=lambda *a, **k: pytest.fail("judged")) == []
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    state.pop("applicability")
    assert flow.fit_charged_topup(state, {}, [], judge=lambda *a, **k: pytest.fail("judged")) == []


# --- 173. the defence candidates only from the list --------------------------------------------------------------------

def test_the_defence_list_is_read_by_article():
    for label in ("52 c.p.", "62-bis c.p.", "62bis cp", "A62biscp", "131-bis c.p.", "41 c.p."):
        assert L.defence_listed(label), label
    for label in ("61 c.p.", "99 c.p.", "110 c.p.", "124 c.p.", "133 c.p.", "52 c.c.", "582 c.p."):
        assert not L.defence_listed(label), label
    assert A.in_defence_set("61 c.p.") and A.in_defence_set("133 c.p.")        # the grading's set unchanged


def test_an_unlisted_general_part_record_is_no_defence_candidate(events):
    base = T361._accused_inp()
    arts = [n["article"] for n in base["norms"]] + ["61 c.p.", "133 c.p.", "110 c.p."]
    norms = [{"article": a, "rubrica": f"Rubrica {a}", "text": f"Testo dell'art. {a}."} for a in arts]
    norms[2]["fit_check"] = {"fit": "si", "state": "verified", "cita_fatti": ["S1", "S2"]}
    norms[6]["fit_no_verified"] = True
    inp = A.make_input(base["frame"], norms, T361.FACTS, ["Come posso difendermi?"], "Luca Ferri")
    inp.update({k: base[k] for k in ("places", "settled_charge", "aliases", "contract_type")},
               graded=base["graded"] + [{"article": a, "grade": 3} for a in arts[-3:]])
    cands, _ = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["582 c.p.", "612 c.p."]       # general-part records: never a C
    out = []
    defences = L.defence_candidates(inp, cands, out)
    assert [d["article"] for d in defences] == ["52 c.p.", "55 c.p.", "62-bis c.p."]
    assert out == ["61 c.p.", "133 c.p.", "110 c.p."]
    assert [d for e, d in events if e == "line_defence_unlisted"] == [{"left_out": ["61 c.p.", "133 c.p.", "110 c.p."]}]
    call, _ = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert res["counters"]["line_step_defence_unlisted"] == 3 and res["line_step"]["defence_unlisted"] == out


def _expand(a):
    m = re.fullmatch(r"(\d+)-(\d+)", a)
    return [str(n) for n in range(int(m.group(1)), int(m.group(2)) + 1)] if m else [a]


def test_the_list_holds_the_difese_and_none_of_the_excluded_kinds_and_covers_libro_i_once():
    data = L.defence_list()
    listed = [a["article"] for a in data["articles"]]
    assert set(A.general_part_cfg().get("difese") or []) <= set(listed)       # 41, 52, 55, 56, 62, 62-bis
    assert all(int(re.match(r"\d+", a).group(0)) < 241 for a in listed)        # c.p. Libro I only
    assert all(a.get("rubrica") and a.get("perche") for a in data["articles"])
    excluded = [x for g in data["excluded"] for a in g["articles"] for x in _expand(a)]
    assert not set(listed) & set(excluded) and len(excluded) == len(set(excluded))
    for kind in ("61", "61-bis", "99", "110", "112", "120", "124", "131", "133", "152"):
        assert kind in excluded and kind not in listed
    covered = {int(re.match(r"\d+", x).group(0)) for x in listed + excluded}
    assert covered >= set(range(1, 241))


def test_the_lawyer_s_document_lists_every_article_in_plain_words():
    doc = (ROOT / "docs" / "defence_articles_lawyer.md").read_text(encoding="utf-8")
    for a in L.defence_list()["articles"]:
        assert f"| art. {a['article']} c.p. | {a['rubrica']} |" in doc
    assert "bozza — da verificare dall'avvocato" in doc
    assert not re.search(r"\b(?:C\d|D\d|R\d|line_step|json|_)\b", doc)
