"""79.19.36, the review of 3 Dec (rows 156-160 of strategy_review_v791936_3dec.md): five fixes on commit 84517ee.

  156  under the line step an accused's charge is the accusation's thesis: analysis_step.defence_relabel applies to a
       line the line step built (no element in play), the writer's status is ACCUSA_STATUS; when another offence leads,
       the settled charge's line among the subordinates has that status too;
  157  a record of another typed contract than the case's is no candidate and no «altro» (line_step.other_contract);
  158  at most max_subordinates subordinates, at most max_other_subordinates of them a listed record
       (data/line_step.json; 0 / null: no bound, 79.19.36 as released);
  159  the addebito floor raises only a row within the reranker's first ADDEBITO_FLOOR_TOP (interactive_flow);
  160  a charge is named by a row's first-read institution only when the first read found the row by rubrica
       (posture.charged_by_name).

Synthetic fixtures only (invented parties and facts); no model, no graph.
"""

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

from src.rag import analysis_step as A  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
from src.rag import posture  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402


# --- 156: an accused's charge under the line step ----------------------------------------------------------------------

def _step_line(article, cid="C1", road="addebito definito"):
    return L._line({"id": cid, "article": article, "road": road}, {"norms": []}, "la tesi del modello", A.VERIFIED)


def _view(lead, subs=(), side=None, charge="", penal=True):
    subs = list(subs)
    v = {"analysis": {"side": A.SIDE_DEFENCE if side is None else side, "linea_principale": lead,
                      "linea_subordinata": subs[0] if subs else None, A.SUBORDINATES: subs},
         "penal": penal, "charge": charge, "aliases": {}}
    v["relabel"] = A.defence_relabel(v)
    return v


def _status(v, label):
    lines = [x["articolo"] for x in [v["analysis"]["linea_principale"]] + list(v["analysis"][A.SUBORDINATES])]
    return OW.status_line(label, {"lines": lines}, v, {})


def test_the_line_step_s_charge_line_is_the_accusation_s_for_an_accused():
    v = _view(_step_line("572 c.p."), charge="572 c.p.")
    r = v["relabel"]
    assert r["applied"] and r["accusa"]["articolo"] == "572 c.p." and r["difesa"] is None and r["nessun_elemento"]
    assert OW.defence_lines(v) == ("572 c.p.", "")
    assert _status(v, "572 c.p.") == OW.ACCUSA_STATUS


def test_a_subordinate_of_the_accused_keeps_its_own_status():
    v = _view(_step_line("572 c.p."), [_step_line("612-bis c.p.", "C3", "grado 3")], charge="572 c.p.")
    assert _status(v, "572 c.p.") == OW.ACCUSA_STATUS
    assert _status(v, "612-bis c.p.").startswith("linea verificata")


def test_another_offence_leading_and_the_charge_among_the_subordinates_are_both_the_accusation_s():
    v = _view(_step_line("640 c.p.", "C4", "grado 3"), [_step_line("646 c.p.")], charge="646 c.p.")
    assert v["relabel"]["applied"] and v["relabel"]["accuse"] == ["640 c.p.", "646 c.p."]
    assert _status(v, "640 c.p.") == OW.ACCUSA_STATUS and _status(v, "646 c.p.") == OW.ACCUSA_STATUS


def test_no_relabel_for_a_claimant_a_civil_frame_or_a_civil_article_leading():
    assert not _view(_step_line("572 c.p."), charge="572 c.p.", side="attore")["relabel"]["applied"]
    assert not _view(_step_line("572 c.p."), charge="572 c.p.", penal=False)["relabel"]["applied"]
    v = _view(_step_line("948 c.c.", "C3", "grado 3"), charge="646 c.p.")       # an accused, a civil article leading
    assert not v["relabel"]["applied"] and _status(v, "948 c.c.").startswith("linea verificata")


def test_the_old_step_s_line_is_relabelled_as_before():
    old = {"articolo": "572 c.p.", "stato": A.VERIFIED, "esito_in_gioco": None}           # no «candidato»: not the line step's
    assert not _view(old, charge="572 c.p.")["relabel"]["applied"]
    proven = {**old, "esito_in_gioco": A.PROVATO, "elemento_in_gioco": "e", "tesi_fatti": "S1"}
    assert _view(proven, charge="572 c.p.")["relabel"]["applied"]


# --- 157: a record of another typed contract ----------------------------------------------------------------------------

def test_other_contract_reads_the_typed_contracts_and_the_contratto_d_opera():
    appalto = {"article": "1655 c.c.", "name": "appalto"}
    assert L.other_contract("2224 c.c.", appalto) and L.other_contract("1813 c.c.", appalto)
    assert not L.other_contract("1668 c.c.", appalto)           # the case's own contract
    assert not L.other_contract("1218 c.c.", appalto)           # no typed contract's article
    assert not L.other_contract("640 c.p.", appalto) and not L.other_contract("2224 c.c.", {})
    assert L.other_contract("1668 c.c.", {"article": "2222 c.c.", "name": "opera"})


def test_a_record_of_another_typed_contract_is_no_candidate_and_no_altro():
    base = T36._inp()
    extra = [T36._norm("2224 c.c."), T36._norm("1668 c.c."), T36._norm("1813 c.c.")]
    graded = base["graded"] + [{"article": n["article"], "grade": 3} for n in extra]
    inp = T36._inp(norms=base["norms"] + extra, graded=graded)
    cands, others = L.line_candidates(inp)
    named = [c["article"] for c in cands] + [o["article"] for o in others]
    assert "2224 c.c." not in named and "1813 c.c." not in named and "1668 c.c." in named
    cands, others = L.line_candidates(dict(inp, contract_type={}))          # no contract type settled: as released
    named = [c["article"] for c in cands] + [o["article"] for o in others]
    assert "2224 c.c." in named and "1813 c.c." in named


# --- 158: the subordinates ----------------------------------------------------------------------------------------------

def _roles(*pairs):
    return {"roles": [{"id": i, "article": a, "ruolo": r, "perche": "p", "altro": i.startswith("R")} for i, a, r in pairs],
            "bad_ids": [], "altro": [], "read_ids": {}, "ignored": []}


def _entries(roles):
    cands = [{"id": r["id"], "article": r["article"], "road": "grado 3", "grade": 3} for r in roles["roles"]
             if not r["altro"]]
    others = [{"id": r["id"], "article": r["article"], "rubrica": "", "grade": 2} for r in roles["roles"] if r["altro"]]
    return cands, others


def test_two_subordinates_at_most_and_one_listed_record_among_them():
    got = _roles(("C1", "901 c.c.", "linea"), ("C4", "906 c.c.", "subordinata"), ("R2", "902 c.c.", "subordinata"),
                 ("R5", "903 c.c.", "subordinata"), ("R8", "905 c.c.", "subordinata"), ("R7", "907 c.c.", "subordinata"))
    cands, others = _entries(got)
    analysis = L.analysis_from_roles({"norms": []}, got, cands, others)
    assert [x["articolo"] for x in analysis[A.SUBORDINATES]] == ["906 c.c.", "902 c.c."]
    assert analysis["linea_subordinata"]["articolo"] == "906 c.c." and got["subs_dropped"] == ["R5", "R8", "R7"]


def test_a_second_listed_record_is_left_out_even_as_the_second_subordinate():
    got = _roles(("C1", "901 c.c.", "linea"), ("R1", "902 c.c.", "subordinata"), ("R2", "903 c.c.", "subordinata"),
                 ("C3", "905 c.c.", "subordinata"))
    cands, others = _entries(got)
    analysis = L.analysis_from_roles({"norms": []}, got, cands, others)
    assert [x["articolo"] for x in analysis[A.SUBORDINATES]] == ["902 c.c.", "905 c.c."] and got["subs_dropped"] == ["R2"]


def test_no_bound_set_keeps_every_subordinate_as_released(monkeypatch):
    cfg = dict(L.config(), max_subordinates=0, max_other_subordinates=None)
    monkeypatch.setattr(L, "config", lambda: cfg)
    got = _roles(("C1", "901 c.c.", "linea"), ("C2", "902 c.c.", "subordinata"), ("R1", "903 c.c.", "subordinata"),
                 ("R2", "905 c.c.", "subordinata"))
    cands, others = _entries(got)
    analysis = L.analysis_from_roles({"norms": []}, got, cands, others)
    assert len(analysis[A.SUBORDINATES]) == 3 and got["subs_dropped"] == []


# --- 159: the addebito floor ---------------------------------------------------------------------------------------------

def _row(number, grade, rerank=None):
    row = {"_frame_addebito": True, "_article": (number, "c.p."), "_grade": grade}
    if rerank is not None:
        row["_rerank"] = rerank
    return row


def test_the_floor_raises_a_row_within_the_reranker_s_first_places_only():
    rows = [_row("624-bis", 1, 5), _row("126", 1, 33), _row("640", 2, 40)]
    log = flow.addebito_floor(rows)
    assert [r["article"] for r in log["raised"]] == ["624-bis c.p."] and log["held"] == ["640 c.p."]
    assert log["passed"] == [{"article": "126 c.p.", "rerank": 33}]
    assert [r["_grade"] for r in rows] == [2, 1, 2] and rows[0]["_grade_grader"] == 1 and "_grade_grader" not in rows[1]


def test_with_no_reranker_place_on_any_row_the_floor_is_as_released():
    rows = [_row("624-bis", 1), _row("126", 1)]
    log = flow.addebito_floor(rows)
    assert [r["article"] for r in log["raised"]] == ["624-bis c.p.", "126 c.p."] and not log.get("passed")


# --- 160: the charge named by the first read's institution ---------------------------------------------------------------

CASE = "A carico dell'indagato viene avviato un procedimento penale per il delitto di maltrattamenti in famiglia."
RECORDS = {"572 c.p.": {"rubrica": "Maltrattamenti contro familiari e conviventi"},
           "577 c.p.": {"rubrica": "Altre circostanze aggravanti. Ergastolo"}}


def test_a_row_the_first_read_found_by_its_text_names_no_charge():
    rows = [{"_article": ("577", "c.p."), "_first_read": "Maltrattamenti in famiglia", "_first_read_channel": "testo"}]
    assert posture.charged_by_name(CASE, RECORDS, rows) == ["572 c.p."]         # the stem match on the rubrica, as 79.19.5


def test_a_row_the_first_read_found_by_rubrica_names_the_charge_as_before():
    rows = [{"_article": ("577", "c.p."), "_first_read": "Maltrattamenti in famiglia", "_first_read_channel": "rubrica"}]
    assert posture.charged_by_name(CASE, RECORDS, rows) == ["577 c.p."]
    rows = [{"_article": ("577", "c.p."), "_first_read": "Maltrattamenti in famiglia"}]      # no channel: rubrica
    assert posture.charged_by_name(CASE, RECORDS, rows) == ["577 c.p."]
