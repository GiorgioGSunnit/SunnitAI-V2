"""79.19.40.21: (1) the fused ranking's top GRADE_TOP_RANK_N graded whatever the reserved slots hold; (2) the line step's
list (LINE_LIST_ORDER): the C candidates by grade, fit and reranker place, a «no» only with fewer than three others, the
rito's procedure articles out, an R record never the lead, the challenged act the removing one and its substantive
rules only; (3) CAPO_GATE_STRONG_PASS on by default. Synthetic fixtures only (invented facts); no model, no graph."""

import inspect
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
from src.rag import article_trace as T  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import intake  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402

from test_v60o import grader  # noqa: E402,F401  (the fixture: the graded check stubbed)


def _row(n, rank=None, demoted=None, code="c.c."):
    row = {"_article": (str(n), code), "s": {"plain_text": f"testo {n}", "titolo_articolo": f"r{n}"}}
    if rank is not None:
        row["_fused_rank"] = rank
    if demoted:
        row["_demoted"] = list(demoted)
    return row


def _labels(rows):
    return [f"{r['_article'][0]} {r['_article'][1]}" for r in rows if r.get("_article")]


# --- 1. the top of the ranking is always graded ------------------------------------------------------------------------

def test_the_setting_defaults_to_15_and_0_switches_it_off(monkeypatch):
    assert flow.grade_top_rank_n() == 15
    for raw, n in (("0", 0), ("-3", 0), ("4", 4), ("quindici", 15), ("", 15)):
        monkeypatch.setenv("GRADE_TOP_RANK_N", raw)
        assert flow.grade_top_rank_n() == n


def test_reserved_slots_filling_the_cap_no_longer_leave_out_the_rank_1_article():
    rows = [_row(1, rank=1), _row(2, rank=2), _row(3, rank=3), _row(80), _row(81)]
    capped, log = flow.grade_cap(rows, ["80 c.c.", "81 c.c."], cap=2)
    assert set(_labels(capped)) == {"80 c.c.", "81 c.c."} and log["last_in"] is None
    extra, added = flow.top_rank_rows(rows, capped, 2)
    assert added == ["1 c.c.", "2 c.c."] and _labels(extra) == ["1 c.c.", "2 c.c."]
    assert flow.top_rank_rows(rows, capped, 0) == ([], [])


def test_the_top_counts_only_what_passed_the_gates_and_skips_what_the_cap_has():
    rows = [_row(5, rank=1, demoted=["capo_gate"]), _row(6, rank=2), _row(7, rank=3), _row(8, rank=4), _row(9)]
    extra, added = flow.top_rank_rows(rows, [_row(6, rank=2)], 3)
    assert added == ["7 c.c.", "8 c.c."]                        # 5 demoted, 6 already in, 9 ranked by no search
    assert flow.top_rank_rows([_row(30, rank=2), _row(4, rank=2)], [], 1)[1] == ["4 c.c."]     # a tie: the id


def test_round_one_grades_them_past_the_prefilter_and_takes_them_off_the_cut():
    src = inspect.getsource(flow._retrieve)
    at = src.index("top_rows, top_added = top_rank_rows(article_rows, capped_rows, top_n)")
    assert at < src.index('article_rows = demote_instead("grade_funnel", article_rows, capped_rows, out)')
    assert 'cap_log["dropped"] = [x for x in cap_log["dropped"] if x not in gone]' in src
    assert '_log("grade_top_rank", {"n": top_n, "added": top_added})' in src
    assert '"top_rank_n": top_n, "top_rank_added": top_added' in src
    assert src.index('limits["prefilter_keep"] = list(dict.fromkeys(list(limits["prefilter_keep"]) + [') < \
        src.index("dg._filter_applicable_articles(")


def test_a_top_rank_article_outside_the_cap_s_set_is_graded(grader):
    calls, _, _ = grader
    limits = {"graded": True, "grade_kept": True, "grade_all": True, "rounds": flow.ROUND1_GRADE_ROUNDS,
              "prefilter": 80, "prefilter_keep": ["9 c.p.", "1 c.p."], "cap_labels": ["9 c.p."]}
    with dg.grading_limits(limits):
        dg._filter_applicable_articles("Il caso.", "", [_row(k, code="c.p.") for k in range(1, 10)], {})
    assert {lb for c in calls for lb in c} == {"9 c.p.", "1 c.p."}


def test_the_trace_marks_an_article_graded_by_its_rank():
    state = {"grade_funnel": {"capped": ["2 c.c."], "top_rank_n": 15, "top_rank_added": ["1 c.c."], "cut": {},
                              "last_in": None, "by_rank": True}}
    fate = T.fate_of("1 c.c.", state, None, {}, {})
    assert fate == [{"stage": "graded_by_rank", "what": "top rank",
                     "why": "tra i primi 15 del rango fuso: graduato oltre il tetto"}]
    assert "esito: graded_by_rank -- top rank" in "\n".join(T.article_lines({"article": "1 c.c.", "fate": fate}))


# --- 2. the line step's list -------------------------------------------------------------------------------------------

def _norm(article, fit="", fit_no=False, said_no=False, **more):
    n = {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
         "periods": [], "fit": fit, "remedy": False, **({"fit_no_verified": True} if fit_no else {}), **more}
    if said_no:
        n["fit_check"] = {"fit": "no", "state": "unverified", "perche": "manca un presupposto", "cita_fatti": []}
    return n


def _inp(norms, grades, places=None, **over):
    inp = {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
           "places": places or {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
           "sentences": [{"id": "S1", "text": "Alfa ha consegnato a Beta un bene, Beta non lo ha restituito."}],
           "questions": [], "side": "attore", "claimant": True, "charge": ""}
    inp.update(over)
    return inp


def _ordered_case():
    norms = [_norm("901 c.c.", fit="si"), _norm("902 c.c."), _norm("903 c.c.", fit="si"), _norm("905 c.c.", fit="dipende"),
             _norm("906 c.c.", said_no=True)]
    grades = {"901 c.c.": 2, "902 c.c.": 3, "903 c.c.": 3, "905 c.c.": 3, "906 c.c.": 3}
    places = {"902 c.c.": {"rerank": 1}, "903 c.c.": {"rerank": 5}, "905 c.c.": {"rerank": 2}, "906 c.c.": {"rerank": 0}}
    # the claim's road brings 906 (a «no») and 901 first, as the matter map's did on the run
    return _inp(norms, grades, places, institution_claim={"articles": ["906 c.c.", "901 c.c."]})


def test_the_switch_is_on_by_default():
    assert L.list_order() is True


def test_the_c_candidates_go_by_grade_then_fit_then_place_and_a_no_waits():
    cands, _ = L.line_candidates(_ordered_case())
    # grade 3 first -- sì (903), dipende (905), not verified (902) --, then the grade-2 sì; 906 «no»: three others exist
    assert [c["article"] for c in cands] == ["903 c.c.", "905 c.c.", "902 c.c.", "901 c.c."]
    assert [c["id"] for c in cands] == ["C1", "C2", "C3", "C4"]
    assert cands[3]["road"] == "pretesa o istituto del caso"     # the road kept, the place by the list's order


def test_a_no_is_listed_last_when_fewer_than_three_others_exist():
    inp = _inp([_norm("901 c.c.", fit="si"), _norm("902 c.c."), _norm("906 c.c.", said_no=True)],
               {"901 c.c.": 3, "902 c.c.": 3, "906 c.c.": 3}, institution_claim={"articles": ["906 c.c."]})
    cands, _ = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["901 c.c.", "902 c.c.", "906 c.c."]


def test_with_the_switch_off_the_list_is_the_roads_order(monkeypatch):
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    cands, _ = L.line_candidates(_ordered_case())
    assert [c["article"] for c in cands][:2] == ["906 c.c.", "901 c.c."]


def test_the_rito_s_procedure_articles_are_never_a_candidate_nor_a_listed_record(monkeypatch):
    norms = [_norm("901 c.c.", fit="si"), _norm("414 c.p.c.", rito_procedure=True), _norm("416 c.p.c."),
             _norm("902 c.c."), _norm("903 c.c.")]
    grades = {"901 c.c.": 3, "414 c.p.c.": 3, "416 c.p.c.": 3, "902 c.c.": 2, "903 c.c.": 2}
    inp = _inp(norms, grades, rito_procedure=["416 c.p.c."])
    cands, others = L.line_candidates(inp)
    every = [c["article"] for c in cands] + [o["article"] for o in others]
    assert "414 c.p.c." not in every and "416 c.p.c." not in every and "901 c.c." in every
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    cands, others = L.line_candidates(inp)
    assert {"414 c.p.c.", "416 c.p.c."} <= {c["article"] for c in cands} | {o["article"] for o in others}


def test_the_input_marks_a_record_the_rito_s_road_brought():
    n = A.make_input({}, [{"article": "414 c.p.c.", "text": "t", "rito_procedure": True}], [])["norms"][0]
    assert n.get("rito_procedure") is True
    src = inspect.getsource(A.inputs)
    assert 'startswith("procedura del rito")' in src and 'out["rito_procedure"]' in src


def _act_case():
    norms = [_norm("120 c.p.a."), _norm("17 d.lgs. 36/2023"), _norm("901 c.c.")]
    grades = {"120 c.p.a.": 3, "17 d.lgs. 36/2023": 2, "901 c.c.": 3}
    act = {"kind": "aggiudicazione", "articles": ["17 d.lgs. 36/2023", "120 c.p.a."]}
    return _inp(norms, grades, challenged_act=act)


def test_the_act_s_road_gives_its_substantive_rules_only(monkeypatch):
    inp = _act_case()
    inp["challenged_act"]["articles"] = ["120 c.p.a.", "17 d.lgs. 36/2023"]
    cands, _ = L.line_candidates(inp)
    road = {c["article"]: c["road"] for c in cands}
    assert road["17 d.lgs. 36/2023"].startswith("atto impugnato")
    assert not road.get("120 c.p.a.", "").startswith("atto impugnato")
    assert L.fixed_act(inp, cands)["article"] == "17 d.lgs. 36/2023"
    assert L.act_articles(inp["challenged_act"]) == ["17 d.lgs. 36/2023"]
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    cands, _ = L.line_candidates(inp)
    assert L.fixed_act(inp, cands)["article"] == "120 c.p.a."      # .20: the act's first graded rule, procedural too


REPLY_R = '[{"id": "C1", "ruolo": "subordinata", "perché": "x"}, {"id": "R1", "ruolo": "linea", "perché": "y"}]'
REPLY_C = '[{"id": "C2", "ruolo": "linea", "perché": "x"}, {"id": "R1", "ruolo": "subordinata", "perché": "y"}]'


def _r_case():
    norms = [_norm(f"{n} c.c.", fit="si") for n in range(901, 908)] + [_norm("950 c.c.")]
    grades = {f"{n} c.c.": 3 for n in range(901, 908)}
    grades["950 c.c."] = 2
    return _inp(norms, grades, places={f"{n} c.c.": {"rerank": n} for n in range(901, 908)})


def test_an_r_record_named_the_linea_is_refused_retried_then_the_first_c_leads():
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return REPLY_R
    result = L.analyse(_r_case(), call=call)
    trace = result["line_step"]
    assert len(seen) == 2 and "è elencato senza testo" in seen[1] and "è elencato senza testo" not in seen[0]
    assert trace["fallback"] is True and trace["lead"] == trace["candidates"][0]["article"]
    assert [r["id"] for r in trace["record_lead_refused"]] == ["R1", "R1"]
    assert result["counters"]["line_step_record_lead"] == 1


def test_a_retry_that_names_a_c_candidate_leads_with_it_and_an_r_record_may_be_a_subordinate():
    replies = iter([REPLY_R, REPLY_C])
    result = L.analyse(_r_case(), call=lambda m, k: next(replies))
    trace = result["line_step"]
    assert trace["fallback"] is False and trace["lead"] == trace["candidates"][1]["article"]
    assert trace["subordinates"] == [trace["others"][0]["article"]]


def test_with_the_switch_off_an_r_record_may_lead(monkeypatch):
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    result = L.analyse(_r_case(), call=lambda m, k: REPLY_R)
    assert result["line_step"]["lead"] == result["line_step"]["others"][0]["article"]


def test_the_prompt_says_an_r_id_is_never_the_linea(monkeypatch):
    assert "mai come «linea»" in L.prompt_system() and "come «linea» o «subordinata»" not in L.prompt_system()
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    assert "come «linea» o «subordinata»" in L.prompt_system()


TEXT = ("Il cliente aveva vinto la gara per la mensa scolastica. L'aggiudicazione al cliente è stata annullata dal "
        "Comune il 3 marzo. Il cliente chiede che cosa può fare.")


def _reading(kind, sentence, words):
    return {"asked": True, "kind": kind, "sentence": sentence, "words": words}


def test_the_act_that_removes_another_is_the_one_recorded():
    act, why = intake.read_act(_reading("aggiudicazione", "L'aggiudicazione al cliente è stata annullata dal Comune "
                                        "il 3 marzo.", "aggiudicazione"), TEXT)
    assert why == "" and act["kind"] == "annullamento d'ufficio" and act["object"] == "aggiudicazione"
    assert act["articles"] == ["21-octies l. 241/1990", "21-nonies l. 241/1990"] and "annullata" in act["words"]  # .26


def test_a_permit_revoked_records_the_revoca():
    text = "Al cliente era stato rilasciato un permesso di costruire. Il permesso è stato poi revocato dal Comune."
    act, _ = intake.read_act(_reading("diniego", "Il permesso è stato poi revocato dal Comune.", "permesso"), text)
    assert act["kind"] == "revoca" and act["object"] == "diniego"


def test_no_removing_words_or_a_removal_only_asked_for_keep_the_act():
    text = "Il Comune ha aggiudicato la gara a un concorrente il 3 marzo; il cliente chiede la revoca."
    act, _ = intake.read_act(_reading("aggiudicazione", text, "aggiudicato"), text)
    assert act["kind"] == "aggiudicazione" and "object" not in act


def test_with_the_switch_off_the_named_act_is_kept(monkeypatch):
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    act, _ = intake.read_act(_reading("aggiudicazione", "L'aggiudicazione al cliente è stata annullata dal Comune "
                                      "il 3 marzo.", "aggiudicazione"), TEXT)
    assert act["kind"] == "aggiudicazione"
    assert intake.ACT_REMOVING_HELP not in intake.act_help()[intake.ACT_FIELD]


def test_the_intake_s_question_says_so():
    assert intake.act_help()[intake.ACT_FIELD].endswith(intake.ACT_REMOVING_HELP)


# --- 3. CAPO_GATE_STRONG_PASS ------------------------------------------------------------------------------------------

def test_capo_gate_strong_pass_is_on_by_default(monkeypatch):
    assert flow.capo_strong_pass() is True
    monkeypatch.setenv("CAPO_GATE_STRONG_PASS", "false")
    assert flow.capo_strong_pass() is False
