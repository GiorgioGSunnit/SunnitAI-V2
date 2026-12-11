"""v79.19.36, the three holes (Flav, 3 Dec, after merging 79.19.35.2 into the .36 branch):

  1  «altro» by the id of any record graded 2 or more the fit did not refuse (line_step.line_candidates' others: grade 3
     first, no bound) -- never a remedy / general-part one, as the candidates;
  2  an appalto whose frame verifies the istituto and a risoluzione among its fields claims 1453 / 1454 c.c.
     (data/institution_claims.json «appalto: risoluzione dopo la diffida»); the diffida's colloquial form («una diffida
     scritta con quindici giorni per rimediare») joins «diffida ad adempiere»;
  3  a first-read institution that is a bare article («art. 73») resolves only to a law of the case's matter
     (interactive_flow.bare_article_keep), else to nothing;

and 79.19.35.2's row 152 in the new step: an id written as an article read as its candidate's, a failed step's lead the
charge's candidate. Then LINE_STEP read at run time (off: 79.19.35.1's step) through the real entry. Synthetic fixtures
only (invented articles, parties and facts); no model, no graph.
"""

import json
import os
import sys
import types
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
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")



# --- hole 1: «altro» among every record graded 2 or more ----------------------------------------------------------------

def test_every_record_graded_2_or_3_the_fit_did_not_refuse_is_listed_grade_3_first():
    inp = T36._inp()
    inp["norms"] += [T36._norm("908 c.c."), T36._norm("909 c.c."), T36._norm("910 c.c.", fit_no=True),
                     T36._norm("911 c.c.", remedy=True), T36._norm("912 c.c.")]
    inp["graded"] += [{"article": "908 c.c.", "grade": 2}, {"article": "909 c.c.", "grade": 2},
                      {"article": "910 c.c.", "grade": 2}, {"article": "911 c.c.", "grade": 2},
                      {"article": "912 c.c.", "grade": 1}]
    inp["places"].update({"908 c.c.": {"rerank": 30}, "909 c.c.": {"rerank": 4}})
    cands, others = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["901 c.c.", "902 c.c.", "1455 c.c.", "1655 c.c.", "906 c.c.", "903 c.c."]
    assert [(o["id"], o["article"], o["grade"]) for o in others] == [
        ("R1", "905 c.c.", 3), ("R2", "907 c.c.", 3), ("R3", "909 c.c.", 2), ("R4", "908 c.c.", 2)]
    # the fit's «no» (910), a remedy (911), a grade 1 (912) never; v79.19.36.1: at most 8, by the reranker's place
    # (tests/test_v79_19_36_1.py)
    assert L.config()["max_others"] == 8
    text = L.human_text(inp, cands, others)
    assert "ALTRI ARTICOLI DI GRADO 2 O 3 (solo per id)" in text and "[R3] art. 909 c.c. — Rubrica 909 c.c. (grado 2)" in text
    assert "«Altri articoli di grado 2 o 3»" in L.prompt_system()


def test_a_grade_2_record_named_as_altro_leads():
    inp = T36._inp()
    inp["norms"].append(T36._norm("909 c.c."))
    inp["graded"].append({"article": "909 c.c.", "grade": 2})
    call, _ = T36._replies(json.dumps([{"id": "R3", "ruolo": "linea", "perché": "Il fatto è questo."},
                                       {"id": "C1", "ruolo": "subordinata", "perché": "L'addebito resta."}]))
    res = L.analyse(inp, call=call)
    lead = res["analysis"]["linea_principale"]
    assert lead["articolo"] == "909 c.c." and lead["stato"] == A.VERIFIED and lead["strada"] == "altro, grado 2"
    assert res["counters"]["line_step_altro"] == 1


def test_a_cap_still_bounds_the_others_when_set(monkeypatch):
    monkeypatch.setitem(L.config(), "max_others", 1)
    assert [o["article"] for o in L.line_candidates(T36._inp())[1]] == ["905 c.c."]


# --- hole 2: the appalto's risoluzione after a diffida --------------------------------------------------------------------

def _appalto_frame(quesiti, istituto="contratto di appalto"):
    return {"rito": {"valore": "civile"}, "istituto": {"testo": istituto, "frase": f"«{istituto}»"},
            "addebito_o_domanda": None, "quesiti": quesiti}


def test_an_appalto_whose_frame_asks_for_the_risoluzione_claims_1453_and_1454():
    frame = _appalto_frame(["Posso chiedere la risoluzione del contratto con l'impresa?", "Chi paga il nuovo idraulico?"])
    got = A.claim_of(frame, "", "Ho affidato in appalto il rifacimento del tetto.")
    assert got["key"] == "istituto" and got["entry"]["name"] == "appalto: risoluzione dopo la diffida"
    assert got["entry"]["articles"] == ["1453 c.c.", "1454 c.c."]
    diffida = _appalto_frame(["Che cosa posso fare dopo la diffida mandata al costruttore?"])
    assert A.claim_of(diffida, "", "")["entry"]["articles"] == ["1453 c.c.", "1454 c.c."]
    # no risoluzione, no diffida in the frame: no claim by this entry
    assert A.claim_of(_appalto_frame(["Quanto costano le piastrelle?"]), "", "") == {}
    # a public procurement is none
    assert A.claim_of(_appalto_frame(["Posso chiedere la risoluzione?"], "appalto pubblico di servizi"), "", "") == {}


@pytest.mark.parametrize("words", ["ho mandato una diffida scritta con dieci giorni per rimediare",
                                   "la diffida a completare le opere entro un mese"])
def test_the_colloquial_diffida_is_the_diffida_ad_adempiere_and_the_risoluzione(words):
    data = json.loads((ROOT / "data" / "institution_claims.json").read_text(encoding="utf-8"))
    inst = next(e for e in data["institutions"] if e["name"] == "diffida ad adempiere")
    ris = next(e for e in data["pretese"] if e["name"] == "risoluzione")
    import re
    assert any(re.search(p, words, re.I) for p in inst["patterns"])
    assert any(re.search(p, words, re.I) for p in ris["patterns"])
    assert not any(re.search(p, "una diffida dal parlarne", re.I) for p in ris["patterns"])


# --- hole 3: a bare article resolves only to a law of the case's matter ------------------------------------------------------

@pytest.mark.parametrize("name, bare", [("art. 73", True), ("Art. 73", True), ("articolo 73, comma 5", True),
                                        ("art. 612-bis", True), ("73", True), ("art. 73 d.P.R. 309/1990", False),
                                        ("art. 73 del testo unico sugli stupefacenti", False),
                                        ("fatto di lieve entità", False)])
def test_a_bare_article_is_a_number_and_nothing_else(name, bare):
    assert flow.bare_article({"name": name, "rubricated": ""}) is bare
    assert flow.bare_article({"name": name, "rubricated": "Produzione e traffico illecito"}) is False


CASELLARIO, DRUGS = "Testo unico sul casellario giudiziale 2024", "Testo Unico sugli Stupefacenti 2026"
DRUG_TEXT = "Il cliente è stato fermato con dieci dosi di cocaina in tasca; è indagato per spaccio."


def _search(institutions, text, code_rows=(), law_rows=()):
    laws = [{"id": "d1", "name": CASELLARIO}, {"id": "d2", "name": DRUGS}]
    return flow.first_read_search(
        None, "db", [{"id": "cp", "name": "Codice Penale"}], institutions, ["c.p."], session=object(),
        resolve=lambda own, documents, istituto: [], user_text=text,
        text_search=lambda own, documents, query, code, nouns: ([{"_article": (n, "c.p."), "d": {"id": "cp"},
                                                                    "s": {}} for n in code_rows], {}),
        index_search=lambda *a: ([], {}), laws=laws,
        text_many=lambda own, docs, query, nouns: ([{"_article": (n, doc), "d": {"id": doc}, "s": {}}
                                                    for n, doc in law_rows], {}))


def test_a_bare_article_resolves_to_the_law_of_the_case_s_matter_only():
    rows, log = _search(["art. 73"], DRUG_TEXT, code_rows=["73"], law_rows=[("73", CASELLARIO), ("73", DRUGS)])
    assert [r["_article"] for r in rows] == [("73", DRUGS)]
    assert log["bare_article"]["art. 73"] == {"kept": [f"73 {DRUGS}"], "dropped": ["73 c.p.", f"73 {CASELLARIO}"]}
    assert log["hits"]["art. 73"] == [f"73 {DRUGS}"]


def test_no_law_of_the_case_s_matter_the_case_s_codes_else_nothing():
    other = "Il cliente ha colpito il vicino durante una lite condominiale."
    rows, log = _search(["art. 73"], other, code_rows=["73"], law_rows=[("73", CASELLARIO), ("73", DRUGS)])
    assert [r["_article"] for r in rows] == [("73", "c.p.")]
    rows, log = _search(["art. 73"], other, law_rows=[("73", CASELLARIO)])
    assert rows == [] and log["bare_article"]["art. 73"] == {"kept": [], "dropped": [f"73 {CASELLARIO}"]}


def test_a_named_institution_keeps_every_law_s_hit():
    rows, log = _search(["detenzione di stupefacenti"], DRUG_TEXT, law_rows=[("73", CASELLARIO), ("73", DRUGS)])
    assert {r["_article"] for r in rows} == {("73", CASELLARIO), ("73", DRUGS)} and "bare_article" not in log


# --- row 152 in the new step ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("written", ["902 c.c.", "902cc", "A902cc", "A902cc:E4", "art. 902 c.c."])
def test_an_id_written_as_an_article_is_read_as_its_candidate_s(written):
    cands, others = L.line_candidates(T36._inp())
    got = L.check_roles(L.parse_roles(json.dumps([{"id": written, "ruolo": "linea", "perché": "x"},
                                                   {"id": "907 c.c.", "ruolo": "subordinata", "perché": "y"}])),
                        cands, others)
    assert [(r["id"], r["article"], r["ruolo"]) for r in got["roles"]] == [("C2", "902 c.c.", "linea"),
                                                                           ("R2", "907 c.c.", "subordinata")]
    assert got["read_ids"] == {written: "C2", "907 c.c.": "R2"} and got["bad_ids"] == []


def test_a_failed_step_leads_with_the_charge_s_candidate():
    call, _ = T36._replies("nessun JSON", "ancora nessun JSON")
    inp = T36._inp(settled_charge="", charge="903 c.c.")          # the text's article, a grade-3 candidate (C5)
    res = L.analyse(inp, call=call)
    lead = res["analysis"]["linea_principale"]
    assert lead["articolo"] == "903 c.c." and lead["stato"] == L.FALLBACK_STATO and res["line_step"]["fallback"]
    cands, _ = L.line_candidates(inp)
    assert cands[0]["article"] != "903 c.c."                     # not candidate 1
    settled = L.line_candidates(T36._inp())[0]
    assert L.fallback_candidate(T36._inp(), settled)["article"] == "901 c.c."      # the settled charge's road
    assert L.fallback_candidate(T36._inp(settled_charge="", charge=""), cands) is cands[0]


def test_a_penal_frame_s_contract_type_is_no_road_of_the_penal_line():
    penal = T36._inp(frame={"rito": {"valore": "penale"}}, settled_charge="646 c.p.")
    penal["norms"].append(T36._norm("646 c.p."))
    penal["graded"].append({"article": "646 c.p.", "grade": 3})
    roads = [c["road"] for c in L.line_candidates(penal)[0]]
    assert not any(r.startswith("tipo di contratto") for r in roads)
    assert any(r.startswith("tipo di contratto") for r in (c["road"] for c in L.line_candidates(T36._inp())[0]))


# --- LINE_STEP read at run time, through the real entry -------------------------------------------------------------------

def test_line_step_false_restores_the_old_step_at_run_time(monkeypatch, tmp_path):
    import _fixture_79_15_0 as H
    import test_v79_15_1_fixtures as X

    def with_env(value):
        d = {k: getattr(X.APPALTO, k) for k in dir(X.APPALTO) if not k.startswith("__")}
        d["ENV"] = {**(d.get("ENV") or {}), "LINE_STEP": value}
        return types.SimpleNamespace(**d)
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    old = H.run(monkeypatch, tmp_path / "old", with_env("false"))
    new = H.run(monkeypatch, tmp_path / "new", with_env("true"))
    step_old, step_new = old["state"]["analysis_step"], new["state"]["analysis_step"]
    assert "line_step" not in step_old and step_old["prompt_hash"] == A.prompt_hash()
    assert step_new["line_step"]["candidates"] and step_new["prompt_hash"] == L.prompt_hash()
    assert "line_candidates" not in old["by"] and new["by"]["line_candidates"]


# --- the reply (the replay of 3 Dec: lav_giusta_causa listed its 16 «altro» records and was cut at max_tokens) ---------------

def test_the_prompt_asks_roles_for_the_c_candidates_only_and_an_r_id_only_as_a_line():
    system = L.prompt_system()
    assert "Un oggetto per ogni candidato C;" in system
    assert ("Gli «Altri articoli di grado 2 o 3» (R) non si elencano: un id R compare solo per indicarne uno come "
            "«linea» o «subordinata».") in system
    assert L.request_kwargs()["max_tokens"] == 450


CUT = ('[{"id": "C1", "ruolo": "linea", "perché": "Il recesso è senza preavviso."}, '
       '{"id": "C2", "ruolo": "esclusa", "perché": "Non riguarda il caso."}, {"id": "R2", "ruolo":')


def test_a_cut_off_reply_is_read_up_to_its_last_complete_item():
    items, cut = L.parse_reply(CUT)
    assert cut is True and [(x["id"], x["ruolo"]) for x in items] == [("C1", "linea"), ("C2", "esclusa")]
    assert L.parse_reply("```json\n" + CUT)[1] is True                      # an opening fence never closed
    whole = CUT.rsplit(", {", 1)[0] + "]"
    assert L.parse_reply(whole) == (items, False)
    for bad in ('[{"id": "C1", "ruolo":', '[{"id": "C1", "ruolo": "linea", "perché": "x"}, {"id": "C2"]',
                'Ecco: ' + CUT, '[{"id": "C1", "ruolo": "principale", "perché": "x"}, {"id": "C2", "ruolo":'):
        with pytest.raises(ValueError):                 # nothing whole; closed but not JSON; text before; a bad item
            L.parse_reply(bad)


def test_a_cut_off_reply_still_needs_exactly_one_linea():
    cands, others = L.line_candidates(T36._inp())
    got = L.check_roles(L.parse_reply(CUT)[0], cands, others)
    assert [r["article"] for r in got["roles"] if r["ruolo"] == "linea"] == ["901 c.c."]
    none = '[{"id": "C2", "ruolo": "esclusa", "perché": "x"}, {"id": "C1", "ruolo":'
    with pytest.raises(ValueError):
        L.check_roles(L.parse_reply(none)[0], cands, others)


def test_the_step_takes_a_cut_off_reply_in_one_call():
    call, seen = T36._replies(CUT)
    res = L.analyse(T36._inp(), call=call)
    assert res["status"] == "ok" and len(seen) == 1 and res["analysis"]["linea_principale"]["articolo"] == "901 c.c."
    assert res["counters"]["line_step_truncated"] == 1 and res["line_step"]["truncated"] is True


def test_two_lineas_are_refused_retried_once_then_the_fallback():
    two = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "x"}, {"id": "C3", "ruolo": "linea", "perché": "y"}])
    call, seen = T36._replies(two, two)
    res = L.analyse(T36._inp(), call=call)
    assert len(seen) == 2 and res["status"] == "malformed" and res["line_step"]["fallback"]
    assert res["analysis"]["linea_principale"]["articolo"] == "901 c.c."           # the charge's candidate
    call, seen = T36._replies(two, json.dumps([{"id": "C3", "ruolo": "linea", "perché": "y"}]))
    assert L.analyse(T36._inp(), call=call)["analysis"]["linea_principale"]["articolo"] == "1455 c.c."


def test_an_r_id_names_a_line_only_its_esclusa_is_ignored():
    cands, others = L.line_candidates(T36._inp())
    got = L.check_roles(L.parse_roles(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"},
                                                  {"id": "R1", "ruolo": "esclusa", "perché": "y"},
                                                  {"id": "R2", "ruolo": "subordinata", "perché": "z"}])), cands, others)
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea"), ("R2", "subordinata")]
    assert got["ignored"] == ["R1"] and got["altro"] == ["R2"] and got["bad_ids"] == []


def test_every_subordinata_is_kept_in_the_reply_s_order_down_to_the_writer(monkeypatch):
    # 3 Dec review (row 158): with no bound set (data/line_step.json max_subordinates 0) -- the release's rule; the
    # bounds themselves: tests/test_v79_19_36_review.py
    cfg = dict(L.config(), max_subordinates=0, max_other_subordinates=None)
    monkeypatch.setattr(L, "config", lambda: cfg)
    reply = json.dumps([{"id": "C5", "ruolo": "subordinata", "perché": "a"}, {"id": "C1", "ruolo": "linea", "perché": "b"},
                        {"id": "C2", "ruolo": "subordinata", "perché": "c"}, {"id": "C5", "ruolo": "subordinata",
                                                                             "perché": "again"},
                        {"id": "R2", "ruolo": "subordinata", "perché": "d"}])
    call, _ = T36._replies(reply)
    inp = T36._inp()
    res = L.analyse(inp, call=call)
    a = res["analysis"]
    assert [x["articolo"] for x in a[A.SUBORDINATES]] == ["906 c.c.", "902 c.c.", "907 c.c."]
    assert a["linea_subordinata"]["articolo"] == "906 c.c." and res["line_step"]["subordinates"] == [
        "906 c.c.", "902 c.c.", "907 c.c."]
    assert [k for k, _ in A.line_entries(a)] == ["linea_principale"] + ["linea_subordinata"] * 3
    assert not [r for r in res["rejected"] if r.get("articolo") in ("902 c.c.", "907 c.c.")]     # lines, no record
    from src.rag import opinion_writer as O
    verified = A.view(res, inp)
    assert O.line_labels(verified) == ["901 c.c.", "906 c.c.", "902 c.c.", "907 c.c."]
    state = {"records": {x: {"grade": 3} for x in ("901 c.c.", "906 c.c.", "902 c.c.", "907 c.c.")}}
    m = O.material(state, verified)
    assert m["lines"] == ["901 c.c.", "906 c.c.", "902 c.c.", "907 c.c."]
    assert O.status_line("907 c.c.", m, verified, state) == "linea verificata (subordinata)"
