"""79.19.40.63: the plan assesses (PLAN_ASSESSED: the line step's article first, every outcome's basis and standing, an
unsupported outcome listed not written, a closing VALUTAZIONE checked by code) and a note's authority follows its facts
(NOTE_AUTHORITY: a draft as an approved; the readers outside the line step take a lead only at fix or bound). Invented
notes and invented cases only: no real note, no case tried before, no graph, no model."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.rag import act_drafting as AD
from src.rag import distinction_notes as DN
from src.rag import must_use as MU
from src.rag import remedy_by_stage as RBS
from src.rag import secondary_argued as SA
from src.rag import verbose_logger
from src.rag import writer_plan as WP
import test_v79_19_40_59 as T59
import test_v79_19_40_62 as T62
from test_v79_19_40_53 import vlogged  # noqa: F401 -- fixture
from test_v79_19_40_62 import cnote, notes62, _fit_escape, OPEN_NOTE, SOFT, LEADS  # noqa: F401 -- fixtures

ROOT = Path(__file__).resolve().parent.parent

C1 = "Gaia ha consegnato a Teo la merce il 3 marzo."                   # invented
C2 = "Teo non ha pagato la fattura scaduta il 30 aprile."               # invented
C3 = "Teo dice che la merce era difettosa."                             # invented
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((C1, C2, C3), 1)]


def _st(**more):
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], **more}


def _view(article="1453 c.c.", stato="verificata", **analysis):
    return {"analysis": {"linea_principale": {"articolo": article, "stato": stato}, **analysis}}


def _fit(*rows):
    """rows: (article, fit, state, cita_fatti[, condizione])."""
    return {"judgments": [{"article": a, "fit": f, "state": s, "cita_fatti": list(c),
                           **({"condizione": r[4]} if len(r) > 4 else {})} for r in rows for a, f, s, c in [r[:4]]],
            "verdicts": {}}


@pytest.fixture
def assessed(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    monkeypatch.delenv("OUTCOMES_NEED_FACT", raising=False)
    monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    monkeypatch.setattr(SA, "applied_notes", lambda state: [])
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: [])


@pytest.fixture
def notes5(assessed, monkeypatch):
    monkeypatch.setattr(SA, "applied_notes", lambda state: [dict(T59.NOTE5)])
    monkeypatch.setattr(DN, "branches_of", lambda note: list(note.get("branches") or []))


def _line(monkeypatch, line):
    monkeypatch.setattr(MU, "client_line", lambda verified, state=None: (line, "test"))


# --- the switch ----------------------------------------------------------------------------------------------------------

def test_the_switch_needs_writer_plan(monkeypatch):
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    monkeypatch.delenv("WRITER_PLAN", raising=False)
    assert not WP.assessed() and WP.build(_st(), _view(), []) is None
    monkeypatch.setenv("WRITER_PLAN", "true")
    assert WP.assessed()
    monkeypatch.delenv("PLAN_ASSESSED")
    assert not WP.assessed()


def test_off_the_plan_is_62_s(notes5, monkeypatch):
    monkeypatch.delenv("PLAN_ASSESSED")
    _line(monkeypatch, "1490 c.c.")
    plan = WP.build(T59._state5(chosen="a"), None, [])
    assert [o["lead"] for o in plan["outcomes"]] == ["640 c.p.", "624 c.p.", "646 c.p."]
    assert not any(k in plan for k in ("first_is_line", "unsupported", "line"))
    assert not any("basis" in o or "standing" in o for o in plan["outcomes"])
    assert WP.ASSESSED_FLAG not in WP.rule(plan) and WP.RULE_ASSESSMENT not in WP.rule(plan)
    assert WP.BLOCK_BASIS.split(":")[0] not in WP.block(plan)


# --- 1a: the line step's article first ---------------------------------------------------------------------------------

def test_why_a_plan_came_out_empty_and_now_exists(assessed, monkeypatch):
    """The cause: must_use.client_line gives "" when the step fell back to its first candidate (also when the lead is
    not exposed, and for an accused with no defence line); with no note outcome and no subordinate the plan was None."""
    st, view = _st(), _view("1385 c.c.", stato="candidato_1")
    assert MU.client_line(view, st) == ("", MU.LINE_NOT_FAILED)
    monkeypatch.delenv("PLAN_ASSESSED")
    assert WP.build(st, view, []) is None                   # .62: no plan
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    plan = WP.build(st, view, [])
    assert [o["lead"] for o in plan["outcomes"]] == ["1385 c.c."] and plan["first_is_line"] is True
    assert plan["line"] == "1385 c.c." and plan["outcomes"][0]["label"] == WP.LINE_LABEL["main"]


def test_the_lead_not_exposed_still_gives_the_step_s_article(assessed):
    st = _st(no_lead_exposure={"why": "x", "lead": "646 c.p."})
    view = _view("646 c.p.", stato="candidato_1")
    assert MU.client_line(view, st)[1] == MU.LINE_NOT_EXPOSED
    assert WP.plan_line(st, view) == ("646 c.p.", "")


def test_the_accused_s_charge_is_first_as_the_accusation_s_thesis(assessed, monkeypatch):
    monkeypatch.setattr(MU, "client_line", lambda v, s=None: ("", MU.LINE_NOT_ACCUSED))
    plan = WP.build(_st(), _view("646 c.p."), [])
    assert plan["outcomes"][0]["lead"] == "646 c.p." and plan["outcomes"][0]["label"] == WP.LINE_LABEL_ACCUSED


def test_no_view_no_line(assessed, monkeypatch):
    assert WP.plan_line(_st(), None) == ("", "")
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: ["1453 c.c."])
    plan = WP.build(_st(), None, [])
    assert plan["first_is_line"] == WP.FIRST_NO_LINE and [o["lead"] for o in plan["outcomes"]] == ["1453 c.c."]


def test_a_line_outside_the_notes_branches_is_added_and_first(notes5, monkeypatch, vlogged):  # noqa: F811
    _line(monkeypatch, "1490 c.c.")
    plan = WP.build(T59._state5(chosen="a"), {"analysis": {}}, [])
    assert [o["lead"] for o in plan["outcomes"]][:1] == ["1490 c.c."] and plan["first_is_line"] == WP.FIRST_ADDED
    assert plan["order_by"][0] == WP.BY_STEP_LINE
    st = {}
    WP.log(st, plan, {"sections_found": [1]}, [])
    assert st[WP.KEY]["first_is_line"] == WP.FIRST_ADDED


def test_a_line_among_the_branches_is_pinned_first_over_the_chosen_one(notes5, monkeypatch):
    _line(monkeypatch, "646 c.p.")
    plan = WP.build(T59._state5(chosen="a"), {"analysis": {}}, [])
    assert plan["outcomes"][0]["lead"] == "646 c.p." and plan["first_is_line"] is True
    assert plan["order_by"][0] == WP.BY_STEP_LINE
    # the rest keep .62's order (by facts: 624 every fact met, then 640)
    assert [o["lead"] for o in plan["outcomes"][1:]] == ["624 c.p.", "640 c.p."]


# --- 1b: basis and standing ---------------------------------------------------------------------------------------------

def test_a_line_s_basis_is_the_fit_s_cited_sentences(assessed, monkeypatch):
    _line(monkeypatch, "1453 c.c.")
    st = _st(applicability=_fit(("1453 c.c.", "si", "verified", ["S2", "S1"])))
    plan = WP.build(st, _view(), [])
    o = plan["outcomes"][0]
    assert o["basis"] == [{"fact": C2, "sentence": "S2"}, {"fact": C1, "sentence": "S1"}]
    assert o["standing"] == {"state": WP.STANDING_MET, "depends_on": [], "contradicted": []}


def test_a_line_on_a_dipende_is_conditional_on_its_condition(assessed, monkeypatch):
    _line(monkeypatch, "1453 c.c.")
    st = _st(applicability=_fit(("1453 c.c.", "dipende", "verified", ["S2"], "che l'inadempimento sia grave")))
    o = WP.build(st, _view(), [])["outcomes"][0]
    assert o["basis"] == [{"fact": C2, "sentence": "S2"}]
    assert o["standing"]["state"] == WP.STANDING_COND and o["standing"]["depends_on"] == ["che l'inadempimento sia grave"]


def test_a_weak_si_is_not_established(assessed, monkeypatch):
    _line(monkeypatch, "1453 c.c.")
    st = _st(applicability=_fit(("1453 c.c.", "si", "verified_weak", ["S2"])))
    assert WP.build(st, _view(), [])["outcomes"][0]["standing"]["state"] == WP.STANDING_COND


def test_a_no_gives_no_basis(assessed, monkeypatch):
    _line(monkeypatch, "1453 c.c.")
    st = _st(applicability=_fit(("1453 c.c.", "no", "verified", ["S2"])))
    assert WP.build(st, _view(), [])["outcomes"][0]["basis"] == []


def test_an_unsupported_outcome_is_listed_not_written_and_the_first_never_is(notes5, monkeypatch):
    _line(monkeypatch, "999 c.p.")          # a line with no fit at all: no basis, first
    met = {"a": {"W1": "S1", "W2": "S2"}, "b": {"W1": "no"}, "c": {"W1": "S1", "W2": "no"}}
    st = T59._state5(chosen="a", met=met)
    st["sentences"] = [dict(s) for s in SENTS]
    plan = WP.build(st, {"analysis": {}}, [])
    by = {o["lead"]: o for o in plan["outcomes"]}
    assert list(by) == ["999 c.p.", "640 c.p.", "624 c.p."]
    assert by["999 c.p."]["standing"] == {"state": WP.STANDING_COND, "contradicted": [],
                                          "depends_on": [WP.NEED_ANY_FACT.format(lead="999 c.p.")]}
    assert by["640 c.p."]["standing"]["state"] == WP.STANDING_MET
    assert by["624 c.p."]["standing"] == {"state": WP.STANDING_COND, "depends_on": ["Fatto C2."], "contradicted": []}
    assert plan["unsupported"] == [{"lead": "646 c.p.", "label": "Appropriazione", "need": ["Fatto B1."]}]
    text = WP.block(plan)
    assert "ESITO" in text and "646 c.p." not in text.split("ALTERNATIVE")[0]
    assert text.rstrip().endswith("ALTERNATIVE NON SOSTENUTE DAI FATTI ENUNCIATI: art. 646 c.p. (manca: Fatto B1)")
    assert WP.missing("## ESITO 1\nart. 999 c.p.\n## ESITO 2\nart. 640 c.p.\n## ESITO 3\nart. 624 c.p.", plan) == []


def test_the_block_prints_the_basis_after_the_facts_then_the_standing(notes5, monkeypatch):
    _line(monkeypatch, "640 c.p.")
    met = {"a": {"W1": "S1", "W2": "S2"}, "b": {"W1": "S3"}, "c": {"W1": "S1", "W2": "no"}}
    plan = WP.build(T59._state5(chosen="a", met=met), {"analysis": {}}, [])
    lines = WP.block(plan).split("\n\n")[1].split("\n")
    assert lines[0] == "ESITO 1 — Truffa — art. 640 c.p."
    assert lines[1].startswith("- fatti: ")
    assert lines[2] == WP.BLOCK_BASIS.format(facts="Fatto A1 (S1); Fatto A2 (S2)")
    assert lines[3] == WP.BLOCK_STANDING_MET
    first_no_basis = dict(plan, outcomes=[dict(plan["outcomes"][0], basis=[])])
    assert WP.BLOCK_BASIS_NONE in WP.block(first_no_basis)


def test_a_note_s_supported_facts_join_its_branches_basis(notes62, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    state, _ = notes62([cnote(met=(0,), status="approved")], states=True)
    plan = WP.build(state, None, [])
    by = {o["lead"]: o for o in plan["outcomes"]}
    # the note's F1 (supported, S1) is basis for every branch: none is unsupported
    assert all(any(b["sentence"] == "S1" and b["fact"].startswith("Alfa si è fatto male") for b in o["basis"])
               for o in by.values())
    assert by["930 c.c."]["standing"]["state"] == WP.STANDING_MET and plan["unsupported"] == []
    assert by["931 c.c."]["standing"]["state"] == WP.STANDING_COND


def test_with_outcomes_need_fact_on_its_filter_is_replaced_and_said(notes5, monkeypatch):
    monkeypatch.setenv("OUTCOMES_NEED_FACT", "true")
    _line(monkeypatch, "640 c.p.")
    met = {"a": {"W1": "S1", "W2": "S2"}, "b": {"W1": "no"}, "c": {"W1": "S1", "W2": "no"}}
    plan = WP.build(T59._state5(chosen="a", met=met), {"analysis": {}}, [])
    assert plan["need_fact_replaced"] is True and "dropped_outcomes" not in plan
    assert [u["lead"] for u in plan["unsupported"]] == ["646 c.p."]
    st = {}
    WP.log(st, plan, {}, [])
    assert st[WP.KEY]["need_fact_replaced"] is True and st[WP.KEY]["unsupported"][0]["lead"] == "646 c.p."
    assert WP.RULE_HEADINGS in WP.rule(plan)                # the headings stay (only the filter is replaced)


def test_outcomes_need_fact_alone_stays_as_it_is(notes5, monkeypatch):
    monkeypatch.delenv("PLAN_ASSESSED")
    monkeypatch.setenv("OUTCOMES_NEED_FACT", "true")
    met = {"a": {"W1": "S1", "W2": "S2"}, "b": {"W1": "no"}, "c": {"W1": "S1", "W2": "no"}}
    plan = WP.build(T59._state5(chosen="a", met=met), None, [])
    assert plan["dropped_outcomes"] == [{"lead": "646 c.p.", "why": WP.DROP_NO_FACT}]
    assert "need_fact_replaced" not in plan and "unsupported" not in plan


# --- 1c: the closing assessment ---------------------------------------------------------------------------------------

def _plan2(monkeypatch):
    _line(monkeypatch, "640 c.p.")
    met = {"a": {"W1": "S1", "W2": "S2"}, "b": {"W1": "S3"}, "c": {"W1": "S1", "W2": "no"}}
    return WP.build(T59._state5(chosen="a", met=met), {"analysis": {}}, [])


BODY = ("## ESITO 1 — Truffa — art. 640 c.p.\n\nL'art. 640 c.p. regge.\n\n## ESITO 2 — Furto — art. 624 c.p.\n\n"
        "L'art. 624 c.p. dipende.\n\n## ESITO 3 — Appropriazione — art. 646 c.p.\n\nL'art. 646 c.p. no.")


def test_the_rule_adds_the_assessment_paragraph_only_with_the_switch(notes5, monkeypatch):
    plan = _plan2(monkeypatch)
    assert WP.rule(plan).endswith(WP.RULE_ASSESSMENT) and WP.RULE_ASSESSMENT.startswith("\n\nChiudi con una sezione")
    monkeypatch.delenv("PLAN_ASSESSED")
    assert WP.RULE_ASSESSMENT not in WP.rule(plan)


def test_the_check_passes_when_valutazione_cites_the_first_outcome(notes5, monkeypatch):
    plan = _plan2(monkeypatch)
    text = BODY + "\n\n## VALUTAZIONE\n\nOggi regge l'art. 640 c.p.; l'art. 624 c.p. prevarrebbe se…"
    got = WP.run_check(plan, text, [HumanMessage(content="h")], 100, lambda m, t: pytest.fail("no re-ask"))
    assert not got["reasked"] and got["assessment_found"] and got["assessment_found_first"]


def test_the_reask_fires_once_when_valutazione_is_missing(notes5, monkeypatch):
    plan = _plan2(monkeypatch)
    asked = []

    def call(m, t):
        asked.append(m)
        return BODY + "\n\n**VALUTAZIONE**\n\nÈ più solido l'art. 640 c.p."
    got = WP.run_check(plan, BODY, [SystemMessage(content="s"), HumanMessage(content="h")], 100, call)
    assert got["reasked"] and len(asked) == 1
    assert asked[0][-1].content.endswith(WP.REASK_ASSESSMENT.format(lead="640 c.p."))
    assert got["assessment_found"] is True and got["assessment_found_first"] is False
    st = {}
    WP.log(st, plan, got, [])
    assert (st[WP.KEY]["assessment_found"], st[WP.KEY]["assessment_found_first"]) == (True, False)


def test_a_valutazione_not_citing_the_first_is_missing_and_still_one_reask(notes5, monkeypatch):
    plan = _plan2(monkeypatch)
    asked = []
    text = BODY + "\n\n## VALUTAZIONE\n\nRegge l'art. 624 c.p."

    def call(m, t):
        asked.append(m)
        return text                     # still wrong: goes out as written
    got = WP.run_check(plan, text, [HumanMessage(content="h")], 100, call)
    assert len(asked) == 1 and got["assessment_found"] is False and got["raw"] == text


def test_a_missing_section_and_valutazione_share_the_one_reask(notes5, monkeypatch):
    plan = _plan2(monkeypatch)
    asked = []
    partial = BODY.split("\n\n## ESITO 3")[0]
    got = WP.run_check(plan, partial, [HumanMessage(content="h")], 100,
                       lambda m, t: asked.append(m) or partial)
    content = asked[0][-1].content
    assert [o["lead"] for o in plan["outcomes"]] == ["640 c.p.", "646 c.p.", "624 c.p."]    # 646: every fact met
    assert len(asked) == 1 and "ESITO 2 — Appropriazione (art. 646 c.p.)" in content
    assert content.endswith(WP.REASK_ASSESSMENT_ALSO.format(lead="640 c.p."))
    assert got["missing_after"] == [2]


def test_valutazione_heading_forms():
    assert WP.assessment_section("x\n\n## 4. Valutazione\n\ny\n\n## Altro\nz").strip().endswith("y")
    assert WP.assessment_section("x\n\nVALUTAZIONE\n\ny") is not None
    assert WP.assessment_section("x\n\nValutazione del giudice: alta.\n\ny") is None   # a sentence, no heading
    assert WP.assessment_section("niente") is None


def test_off_no_assessment_key_and_no_reask_for_it(notes5, monkeypatch):
    monkeypatch.delenv("PLAN_ASSESSED")
    plan = WP.build(T59._state5(chosen="a"), None, [])
    body = "\n\n".join(f"## {o['label']}\n\nart. {o['lead']}" for o in plan["outcomes"])
    got = WP.run_check(plan, body, [HumanMessage(content="h")], 100, lambda m, t: pytest.fail("no re-ask"))
    assert "assessment_found" not in got


# --- part 2: the table, a draft as an approved --------------------------------------------------------------------------

ROWS = [  # (state, met branches, soft, escape, branches?) -> level
    (DN.FULL, ("r0",), False, None, True, DN.FIX),
    (DN.FULL, ("r0",), True, None, True, DN.BOUND),
    (DN.FULL, (), False, None, True, DN.BOUND),
    (DN.FULL, ("r0", "r1"), False, None, True, DN.BOUND),
    (DN.FULL, (), False, {"article": "905 c.c.", "sentence": "S2"}, True, DN.RECOMMEND),
    (DN.FULL, ("r0", "r1"), False, {"article": "905 c.c.", "sentence": "S2"}, True, DN.RECOMMEND),
    (DN.FULL, (), False, None, False, DN.FIX),
    (DN.FULL, (), True, None, False, DN.RECOMMEND),
    (DN.FULL, (), False, {"article": "905 c.c.", "sentence": "S2"}, False, DN.RECOMMEND),
    (DN.OPEN, ("r0",), False, None, True, DN.GUIDE),
    (DN.OPEN, (), False, None, False, DN.GUIDE),
    (DN.OUT, ("r0",), False, None, True, DN.REJECT),
]


@pytest.mark.parametrize("st,met,soft,escape,has_branches,level", ROWS)
def test_every_row_gives_the_same_level_for_a_draft_and_an_approved_note(monkeypatch, st, met, soft, escape,
                                                                         has_branches, level):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    entry = {"state": st, "applies": st != DN.OUT,
             "contradicted_soft": [{"key": "N1", "fact": "f", "sentence": "S3"}] if soft else []}
    choice = {"branches": {b: {"met": b in met} for b in ("r0", "r1", "r2")}}
    got = []
    for status in ("draft", "approved"):
        note = cnote(status=status, **({} if has_branches else {"branches": None, "lead": ["931 c.c."]}))
        got.append((DN.authority(note, entry, choice, escape),
                    DN.authority_why(note, entry, choice, escape, DN.authority(note, entry, choice, escape))))
    assert got[0] == got[1] and got[0][0] == level
    assert "approvata" not in got[0][1] and "bozza" not in got[0][1]


def test_a_draft_note_settles_the_line_as_an_approved_one_and_keeps_its_status(notes62):  # noqa: F811
    for status in ("draft", "approved"):
        state, inp = notes62([cnote(met=(0,), status=status)], authority=True)
        rec = state["distinction_notes"]["authority"]["rami"]
        assert (rec["level"], rec["status"]) == (DN.FIX, status)
        assert inp["distinction"]["lead"] == ["930 c.c."]


def test_the_replay_calls_the_production_table():
    src = (ROOT / "scripts" / "notes_replay.py").read_text(encoding="utf-8")
    assert "DN.authority(note, entry, choice, escape)" in src
    assert "APPROVED" not in src and "draft" not in src.lower().replace("«bozza»", "")


# --- part 2: the readers outside the line step --------------------------------------------------------------------------

def _texts(*labels):
    return [{"label": x, "text": f"Testo inventato dell'art. {x}."} for x in labels]


def _readers(state):
    return (RBS.note_leads(state), [e["article"] for e in SA.required(state, None, _texts(*LEADS, "905 c.c."))
                                    ["note_articles"]], AD.notes_for_act(state).get("lead") or [])


def test_the_readers_skip_a_recommend_note_s_lead(notes62, monkeypatch):  # noqa: F811
    note = cnote(status="approved", branches=None, lead=["931 c.c."], fetch=["932 c.c."])
    state, _ = notes62([note], authority=True, fit=_fit_escape())
    assert state["distinction_notes"]["authority"]["rami"]["level"] == DN.RECOMMEND
    leads, argued, act = _readers(state)
    assert "931 c.c." not in leads and argued == [] and act == []
    monkeypatch.delenv("NOTE_AUTHORITY")            # off: .62's (every applied note read)
    assert "931 c.c." in RBS.note_leads(state) and _readers(state)[1] == ["932 c.c."]


def test_the_readers_skip_a_guide_note_s_lead(notes62):  # noqa: F811
    note = cnote(status="approved", branches=None, lead=["931 c.c."], fetch=["932 c.c."], **OPEN_NOTE)
    state, _ = notes62([note], states=True, authority=True)
    assert state["distinction_notes"]["authority"]["rami"]["level"] == DN.GUIDE
    leads, argued, act = _readers(state)
    assert "931 c.c." not in leads and argued == [] and act == []


def test_the_readers_take_a_fix_note_s_lead(notes62):  # noqa: F811
    note = cnote(status="draft", branches=None, lead=["931 c.c."], fetch=["932 c.c."])
    state, _ = notes62([note], authority=True)
    assert state["distinction_notes"]["authority"]["rami"]["level"] == DN.FIX
    leads, argued, act = _readers(state)
    assert "931 c.c." in leads and argued == ["932 c.c."] and act == ["931 c.c."]


def test_the_readers_take_a_bound_note_s_leads(notes62):  # noqa: F811
    state, _ = notes62([cnote(met=(), status="approved")], authority=True)
    assert state["distinction_notes"]["authority"]["rami"]["level"] == DN.BOUND
    assert DN.leading_notes(state, SA.applied_notes(state)) == SA.applied_notes(state)
    assert set(_readers(state)[1]) == set(LEADS)            # every «fetch» argued, the fit not read (as .62)


def test_leading_notes_with_the_switch_off_is_every_note(monkeypatch):
    monkeypatch.delenv("NOTE_AUTHORITY", raising=False)
    notes_ = [{"id": "a"}, {"id": "b"}]
    assert DN.leading_notes({}, notes_) == notes_


# --- both switches together ----------------------------------------------------------------------------------------------

def test_both_switches_a_draft_fix_note_leads_the_assessed_plan(notes62, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    monkeypatch.setattr(MU, "client_line", lambda v, s=None: ("930 c.c.", "test"))
    state, _ = notes62([cnote(met=(0,), status="draft")], authority=True)
    plan = WP.build(state, {"analysis": {}}, [])
    assert plan["outcomes"][0]["lead"] == "930 c.c." and plan["first_is_line"] is True
    assert plan["outcomes"][0]["standing"]["state"] == WP.STANDING_MET
    assert [u["lead"] for u in plan["unsupported"]] == ["931 c.c.", "932 c.c."]     # no basis (states off)


def test_both_off_nothing_of_either(notes62, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.delenv("PLAN_ASSESSED", raising=False)
    state, _ = notes62([cnote(met=(0,), status="draft")])
    assert "authority" not in state["distinction_notes"]
    plan = WP.build(state, None, [])
    assert "unsupported" not in plan and not any("basis" in o for o in plan["outcomes"])


# --- docs and copy -------------------------------------------------------------------------------------------------------

def test_the_flags_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `PLAN_ASSESSED` | false |" in flags
    assert "79.19.40.63" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for s in (WP.LINE_LABEL_ACCUSED, WP.BLOCK_BASIS_NONE, WP.NEED_ANY_FACT, WP.REASK_ASSESSMENT,
              WP.REASK_ASSESSMENT_ALSO.strip(), WP.RULE_ASSESSMENT.strip()[:60], DN.AUTH_WHY["one"]):
        assert s in copy, s
