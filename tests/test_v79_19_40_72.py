"""79.19.40.72: six defects from the third run -- every chosen article its outcome (LINE_CHOICE), every request question a
section (PLAN_QUESTIONS), the chosen line with full support (CHOSEN_SUPPORT), procedure from tables out of the body
(PROCEDURAL_NOTE), a civil line not hidden by a penal frame (LINE_RANKED), the chosen line's layout and valuation
checked (LINE_CHOICE). Invented articles (9100-9106 c.c., 9200-9205 c.p., 9300-9301 c.p.c., 9400 c.p.p.), invented
names, dates and facts only: no real article text, no case tried before, no graph, no model (every call a stub)."""
import copy
import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import case_frame  # noqa: E402
from src.rag import chosen_support as CS  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_step as LS  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import plan_questions as PQ  # noqa: E402
from src.rag import procedure_out as PO  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402
from src.rag import writer_shelves as WS  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_71 as T71  # noqa: E402


@pytest.fixture(autouse=True)
def frame_on(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


@pytest.fixture
def chosen_on(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("WRITER_PLAN", "true")


def _chosen(st, arts, not_chosen=()):
    st[LC.KEY] = {"status": LC.STATUS_CHOSEN, "choice": {"how": "typed", "line": "", "articles": list(arts),
                                                         "words": "", "conclusion": ""},
                  "applied": {"articles": list(arts), "not_chosen": list(not_chosen)}}
    return st


def _verified(lead="9100 c.c.", subs=("9101 c.c.", "9102 c.c.")):
    return {"status": "ok", "analysis": {
        "linea_principale": {"articolo": lead}, "linee_subordinate": [{"articolo": x} for x in subs],
        "elementi": {lead: [{"elemento": "il depositario custodisce la cosa", "esito": "provato", "cita_fatti": ["S1"]}]}}}


# --- 1. LINE_CHOICE: every chosen article its outcome -----------------------------------------------------------------

def test_each_chosen_article_an_outcome_in_the_order_written(chosen_on, monkeypatch):
    monkeypatch.setattr(WP, "note_outcomes", lambda st: [{"lead": "9205 c.p.", "label": "Nota", "facts": []}])
    st = _chosen(T69._state(), ["9102 c.c.", "9100 c.c.", "9101 c.c."], not_chosen=["9103 c.c."])
    plan = WP.build(st, _verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9102 c.c.", "9100 c.c.", "9101 c.c."]
    assert [o["label"] for o in plan["outcomes"]] == [WP.LINE_LABEL["main"], WP.LINE_LABEL["sub"], WP.LINE_LABEL["sub"]]
    assert plan["order_by"] == [WP.BY_CHOSEN_LINE] and plan["chosen"] == ["9102 c.c.", "9100 c.c.", "9101 c.c."]
    assert plan["shelved"] == ["9103 c.c.", "9205 c.p."]          # the old line and the note's lead: the shelf
    assert not any(o["lead"] in ("9103 c.c.", "9205 c.p.") for o in plan["outcomes"])


def test_no_choice_or_switch_off_the_plan_as_before(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    st = _chosen(T69._state(), ["9102 c.c."])
    assert WP.chosen_list(st) == []                                 # LINE_CHOICE off
    plan = WP.build(st, _verified(), [])
    assert plan is None or "chosen" not in plan


def test_outcomes_max_caps_the_chosen(chosen_on, monkeypatch):
    monkeypatch.setenv("OUTCOMES_MAX", "2")
    st = _chosen(T69._state(), ["9100 c.c.", "9101 c.c.", "9102 c.c."])
    plan = WP.build(st, _verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9100 c.c.", "9101 c.c."] and plan["over_max"] == ["9102 c.c."]


def test_a_chosen_article_is_never_unsupported(chosen_on, monkeypatch):
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    st = _chosen(T69._state(), ["9100 c.c.", "9104 c.c."])
    plan = WP.build(st, _verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9100 c.c.", "9104 c.c."]
    assert all(o["standing"]["state"] != WP.STANDING_NONE for o in plan["outcomes"]) and plan["unsupported"] == []


def test_the_step_lines_the_choice_leaves_out():
    step = {"analysis": {"linea_principale": {"articolo": "9200 c.p."},
                         "linee_subordinate": [{"articolo": "9201 c.p."}, {"articolo": "9202 c.p."}],
                         "linea_difensiva": {"articolo": "9203 c.p."}}}
    assert LC.not_chosen(step, ["9202 c.p."]) == ["9200 c.p.", "9201 c.p.", "9203 c.p."]
    assert LC.not_chosen({"analysis": {"linea_principale": {"articolo": "da determinare"}}}, ["9200 c.p."]) == []


def test_apply_keeps_what_the_choice_left_out(T69_opinion_path, logs):
    st = T69._state()
    ctx = T69._ctx()
    LC.apply(st, ctx, {"how": "typed", "articles": ["9101 c.c."], "words": "", "conclusion": ""})
    assert st[LC.KEY]["applied"]["not_chosen"] == ["9100 c.c."]
    assert next(d for e, d in logs if e == LC.EVENT and d.get("step") == "applied")["not_chosen"] == ["9100 c.c."]


@pytest.fixture
def T69_opinion_path(monkeypatch):
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])


def test_left_out_needs_a_choice(monkeypatch):
    st = _chosen({}, ["9101 c.c."], not_chosen=["9100 c.c."])
    assert LC.left_out(st) == []
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert LC.left_out(st) == ["9100 c.c."]


def test_the_shelved_go_to_the_consultation_shelf():
    given = {"lines": ["9100 c.c."], "grade3": ["9103 c.c."]}
    got = WP.shelf_material(given, {"shelved": ["9103 c.c.", "9205 c.p."]}, ("lines", "grade3"))
    assert got["not_chosen"] == ["9205 c.p."]                     # 9103 stays where it is
    assert O.status_line("9205 c.p.", got, None, {}) == WP.SHELVED_STATUS
    assert O.tier_of("9205 c.p.", got) == O.TIER_POSSIBLE
    assert WP.shelf_material(given, {"shelved": []}, ("lines",)) is given


# --- 2. PLAN_QUESTIONS: every request question a section --------------------------------------------------------------

Q2 = "Il collega valuti la correttezza della qualificazione dei fatti e dell'esercizio dell'azione esecutiva del creditore."


def test_a_question_with_two_objects_splits_in_two():
    assert PQ.split_parts(Q2) == ["Il collega valuti la correttezza della qualificazione dei fatti",
                                  "dell'esercizio dell'azione esecutiva del creditore"]


@pytest.mark.parametrize("q", ["Il collega valuti la qualificazione dei fatti del caso.",
                               "Quale termine vale per la consegna e per il ritiro?",
                               "Il collega valuti la qualificazione dei fatti e del resto."])
def test_a_question_stays_whole_when_no_part_stands_alone(q):
    assert len(PQ.split_parts(q)) == 1


def test_a_question_that_asks_twice_splits_at_the_asking_word():
    got = PQ.split_parts("Il deposito è valido e quale termine vale per la restituzione della cosa?")
    assert got == ["Il deposito è valido", "quale termine vale per la restituzione della cosa"]


def _qstate():
    st = T69._state()
    st["intake"] = {"questions": [Q2]}
    st["sentences"].append({"id": "S5", "text": Q2})
    st["records"].update({
        "9300 c.p.c.": {"grade": 2, "issue": "Esercizio dell'azione esecutiva da parte del creditore"},
        "9301 c.p.c.": {"grade": 2, "issue": "Azione esecutiva: esercizio e titolo"},
        "9105 c.c.": {"grade": 2, "issue": "Esercizio dell'azione esecutiva", "dropped": True},
        "9106 c.c.": {"grade": 1, "issue": "Esercizio dell'azione esecutiva"},
        "9104 c.c.": {"grade": 3, "issue": "Custodia della cosa"}})
    st["retrieved"] = ["9301 c.p.c.", "9300 c.p.c.", "9100 c.c."]
    return st


def test_ties_by_the_grading_issue_live_graded_and_by_rank():
    st = _qstate()
    got = PQ.ties(st, "dell'esercizio dell'azione esecutiva del creditore", [], False)
    assert [x["article"] for x in got] == ["9301 c.p.c.", "9300 c.p.c."]
    assert all(x["how"] == PQ.HOW_ISSUE for x in got)


def test_ties_by_the_fit_citing_the_question_sentence_only_for_a_one_part_question():
    st = _qstate()
    st["applicability"]["judgments"].append({"article": "9104 c.c.", "fit": "si", "state": "verified",
                                             "cita_fatti": ["S5"]})
    one = PQ.ties(st, "come si restituisce il bene custodito", ["S5"], True)
    assert [x["article"] for x in one] == ["9104 c.c."] and one[0]["how"] == PQ.HOW_FIT
    assert PQ.ties(st, "come si restituisce il bene custodito", ["S5"], False) == []


def test_attach_the_qualification_to_the_outcomes_the_rest_an_entry(monkeypatch, logs):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_QUESTIONS", "true")
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, _qstate())
    assert PQ.entries(plan) == [{"n": 2, "question": "dell'esercizio dell'azione esecutiva del creditore",
                                 "articles": ["9301 c.p.c.", "9300 c.p.c."],
                                 "issues": {"9301 c.p.c.": "Azione esecutiva: esercizio e titolo",
                                            "9300 c.p.c.": "Esercizio dell'azione esecutiva da parte del creditore"}}]
    got = next(d for e, d in logs if e == PQ.EVENT)["questions"]
    assert got[0] == {"n": 1, "question": "Il collega valuti la correttezza della qualificazione dei fatti",
                      "answered_by": PQ.ANSWERED_OUTCOMES}


def test_a_part_tied_to_an_outcome_lead_needs_no_entry(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_QUESTIONS", "true")
    plan = {"outcomes": [{"lead": "9300 c.p.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, _qstate())
    assert PQ.entries(plan) == []


def test_nothing_tied_the_entry_points_to_the_consultation_shelf(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_QUESTIONS", "true")
    st = _qstate()
    st["intake"] = {"questions": ["Entro quale termine il depositante chiede la restituzione della cosa?"]}
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, st)
    assert PQ.entries(plan)[0]["articles"] == []
    block = "\n\n".join(PQ.block_parts(plan))
    assert block.startswith(PQ.BLOCK_HEAD) and PQ.BLOCK_SHELF in block


def test_off_no_entry_no_rule_no_block(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, _qstate())
    assert "questions" not in plan and PQ.rule(plan) == "" and PQ.block_parts(plan) == []
    assert WP.rule(plan) == WP.RULE


def _qplan():
    return {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}],
            "questions": [{"n": 2, "question": "dell'esercizio dell'azione esecutiva del creditore",
                           "articles": ["9300 c.p.c."], "issues": {"9300 c.p.c.": "Esercizio dell'azione esecutiva"}}]}


def test_the_plan_block_and_rule_carry_the_entries():
    plan = _qplan()
    block = WP.block(plan)
    assert "DOMANDA 2 — dell'esercizio dell'azione esecutiva del creditore" in block
    assert "- articoli del materiale: art. 9300 c.p.c. (Esercizio dell'azione esecutiva)" in block
    assert PQ.RULE in WP.rule(plan)
    assert WS.apply_labels(plan) == ["9100 c.c.", "9300 c.p.c."]


OUT1 = "## ESITO 1 — linea principale — art. 9100 c.c.\n\nIl depositario risponde (art. 9100 c.c.)."


def test_an_entry_is_answered_only_by_a_section_taking_it_up_and_citing_its_article():
    plan = _qplan()
    weak = OUT1 + "\n\n## DOMANDA 2\n\nL'esercizio dell'azione esecutiva del creditore è corretto."
    good = OUT1 + ("\n\n## DOMANDA 2\n\nL'esercizio dell'azione esecutiva del creditore è corretto (art. 9300 "
                   "c.p.c.).")
    assert [e["n"] for e in PQ.unanswered(weak, plan)] == [2] and PQ.unanswered(good, plan) == []


def test_the_reask_names_the_question_and_the_second_draft_goes_out(monkeypatch):
    plan = _qplan()
    asked = []
    good = OUT1 + "\n\n## DOMANDA 2\n\nL'esercizio dell'azione esecutiva del creditore è corretto (art. 9300 c.p.c.)."

    def call(m, t):
        asked.append(m[-1].content)
        return good
    got = WP.run_check(plan, OUT1, [SystemMessage(content="s"), HumanMessage(content="h")], 100, call)
    assert got["reasked"] and len(asked) == 1 and got["raw"] == good
    assert PQ.REASK.format(items="DOMANDA 2 — dell'esercizio dell'azione esecutiva del creditore") in asked[0]
    assert got["questions_unanswered"] == [] and got["questions_unanswered_first"] == [2]


def test_question_articles_reach_the_writer_and_are_never_cut():
    given = {"lines": ["9100 c.c."], "grade2": []}
    got = PQ.into_material(given, _qplan(), ("lines", "grade2"))
    assert got["question"] == ["9300 c.p.c."] and O.status_line("9300 c.p.c.", got, None, {}) == \
        PQ.QUESTION_STATUS.format(n=2)
    assert O.tier_of("9300 c.p.c.", got) == O.TIER_CONFIRMED
    assert PQ.into_material(given, {"outcomes": []}, ("lines",)) is given


# --- 3. CHOSEN_SUPPORT: the chosen line with full support -------------------------------------------------------------

TWO_COMMI = ("1. Chi riceve una cosa altrui senza titolo la restituisce al proprietario. 2. Se la cosa è perita, chi l'ha "
             "ricevuta ne paga il valore al tempo della domanda.")                                     # invented
ROW_2 = {"_article": ("9105", "c.c."), "s": {"plain_text": TWO_COMMI, "titolo_articolo": "Restituzione"}}


@pytest.fixture
def support_on(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CHOSEN_SUPPORT", "true")


def test_off_by_default_and_needs_line_choice(monkeypatch):
    assert CS.enabled() is False
    monkeypatch.setenv("CHOSEN_SUPPORT", "true")
    assert CS.enabled() is False
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert CS.enabled() is True


def test_the_whole_text_every_comma():
    got = CS.whole_requisites("9105 c.c.", ROW_2, {})
    assert {str(r["comma"]) for r in got} >= {"1", "2"}
    joined = " ".join(r["text"] for r in got)
    assert "restituisce" in joined and "la cosa è perita" in joined      # comma 2: its condition, not its effect


def test_an_offence_keeps_its_own_decomposition(monkeypatch):
    from src.rag import issue_records, rule_quote
    monkeypatch.setattr(rule_quote, "offence", lambda ref: True)
    monkeypatch.setattr(issue_records, "_requisites", lambda row, analysis: [{"text": "offence element"}])
    assert CS.whole_requisites("9105 c.c.", ROW_2, {}) == [{"text": "offence element"}]


def _link(calls):
    def link(records, topics, refs, sents, seconds=0):
        calls.append(topics[0]["title"])
        for label in refs[0]:
            for q in records[label]["requisites"]:
                q["link"] = {"supporting": ["S1"], "contradicting": []}
        return {"topics": [{"topic": topics[0]["title"]}]}
    return link


def test_rebuild_links_once_and_numbers_after_the_records():
    st = T69._state()
    st["records"] = {"9105 c.c.": {"grade": 3, "requisites": [{"id": "R1", "text": "la sola restituzione"}]},
                     "9100 c.c.": {"grade": 3, "requisites": [{"id": "R7", "text": "x"}]}}
    calls = []
    entry = CS.rebuild(st, "9105 c.c.", ROW_2, _link(calls))
    assert entry["how"] == CS.HOW_REBUILT and entry["calls"] == 1 and entry["before"] == 1 and entry["after"] >= 2
    assert calls == [CS.TOPIC.format(label="9105 c.c.")]
    reqs = st["records"]["9105 c.c."]["requisites"]
    assert [q["id"] for q in reqs][0] == "R8" and all(q["supporting"] == ["S1"] for q in reqs)
    assert CS.KEPT in st["records"]["9105 c.c."]["kept"]


def test_rebuild_with_the_same_requirements_costs_no_call():
    st = T69._state()
    reqs = CS.whole_requisites("9105 c.c.", ROW_2, {})
    st["records"] = {"9105 c.c.": {"grade": 3, "requisites": copy.deepcopy(reqs)}}
    calls = []
    assert CS.rebuild(st, "9105 c.c.", ROW_2, _link(calls))["how"] == CS.HOW_UNCHANGED and calls == []
    assert CS.rebuild(st, "9105 c.c.", None, _link(calls))["how"] == CS.HOW_NO_ROW and calls == []


def test_a_failed_link_leaves_the_record_as_it_was():
    st = T69._state()
    st["records"] = {"9105 c.c.": {"grade": 3, "requisites": [{"id": "R1", "text": "la sola restituzione"}]}}

    def boom(*a, **k):
        raise RuntimeError("down")
    entry = CS.rebuild(st, "9105 c.c.", ROW_2, boom)
    assert entry["how"] == CS.HOW_LINK_FAILED and st["records"]["9105 c.c."]["requisites"] == [
        {"id": "R1", "text": "la sola restituzione"}]


def test_apply_rebuilds_each_chosen_article_when_on(T69_opinion_path, support_on, monkeypatch):
    seen = []
    monkeypatch.setattr(CS, "rebuild_all", lambda st, ctx, arts, rows, fetch, link: seen.append(list(arts)) or [
        {"article": a, "how": CS.HOW_UNCHANGED, "calls": 0} for a in arts])
    st = T69._state()
    LC.apply(st, T69._ctx(), {"how": "typed", "articles": ["9101 c.c.", "9100 c.c."], "words": "", "conclusion": ""})
    assert seen == [["9101 c.c.", "9100 c.c."]] and len(st[LC.KEY]["applied"]["support"]) == 2


def test_apply_off_never_rebuilds(T69_opinion_path, monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setattr(CS, "rebuild_all", lambda *a, **k: pytest.fail("no rebuild with CHOSEN_SUPPORT off"))
    st = T69._state()
    LC.apply(st, T69._ctx(), {"how": "typed", "articles": ["9101 c.c."], "words": "", "conclusion": ""})
    assert "support" not in st[LC.KEY]["applied"]


def test_the_plan_facts_from_the_rebuilt_record(support_on):
    st = {"records": {"9105 c.c.": {"requisites": [
        {"text": "riceve una cosa altrui", "status": "provato", "supporting": ["S2"]},
        {"text": "la cosa è perita", "status": "da_provare", "supporting": []}]}}}
    assert CS.plan_facts(st, "9105 c.c.") == [
        {"fact": "riceve una cosa altrui", "state": WP.MET, "sentence": "S2"},
        {"fact": "la cosa è perita", "state": WP.NOT_STATED, "sentence": ""}]
    assert CS.plan_facts(st, "9100 c.c.") is None


def _anchored():
    st = _chosen(T69._state(), ["9100 c.c."])
    st["co_cited_lines"] = [{"lead": "9100 c.c.", "anchors": [["9300 c.p.c.", 90], ["9400 c.p.p.", 70],
                                                               ["9103 c.c.", 54], ["9100 c.c.", 40],
                                                               ["9104 c.c.", 30], ["9106 c.c.", 20],
                                                               ["9102 c.c.", 10]]}]
    return st


def test_anchors_first_three_skipping_procedure_codes_and_the_chosen():
    got = CS.anchors(_anchored(), ["9100 c.c."])
    assert [x["article"] for x in got] == ["9103 c.c.", "9104 c.c.", "9106 c.c."]
    assert got[0] == {"article": "9103 c.c.", "lead": "9100 c.c.", "rulings": 54}


def test_anchors_reach_the_writer_marked_whatever_their_grade(support_on, logs):
    st = _anchored()
    given = {"lines": ["9100 c.c."], "grade2": ["9104 c.c."]}
    got = CS.into_material(given, st, ("lines", "grade2"))
    assert got["depends_on"] == ["9103 c.c.", "9106 c.c."]          # 9104 already handed over: marked only
    assert O.status_line("9104 c.c.", got, None, {}) == "disposizione da cui dipende l'art. 9100 c.c. (citata con " \
                                                         "esso in 30 sentenze)"
    assert O.tier_of("9103 c.c.", got) == O.TIER_POSSIBLE
    assert any(e == CS.EVENT and d["step"] == "anchors" for e, d in logs)


def test_anchors_off_or_no_choice_nothing(monkeypatch):
    given = {"lines": ["9100 c.c."]}
    assert CS.into_material(given, _anchored(), ("lines",)) is given
    monkeypatch.setenv("CHOSEN_SUPPORT", "true")
    monkeypatch.setenv("LINE_CHOICE", "true")
    st = _anchored()
    st.pop(LC.KEY)
    assert CS.into_material(given, st, ("lines",)) is given and CS.rule(st) == ""


def test_the_requirements_rule_only_on_the_chosen_path(support_on):
    assert CS.rule(_anchored()) == CS.RULE and "citandolo tra virgolette" in CS.RULE


# --- 4. PROCEDURAL_NOTE: procedure from tables out of the body ---------------------------------------------------------

BLOCK = ("**Mediazione**\n\nMediazione obbligatoria (art. 9301 c.p.c.): la materia è la custodia, il suo esperimento è "
         "condizione di procedibilità della domanda.\n\n**Termini**\n\n- restituzione: termine di 10 anni dal fatto "
         "(art. 9104 c.c.).\n\n**Procedibilità e competenza**\n\n- Furto di custodia (art. 9200 c.p.): procedibile a "
         "querela della persona offesa (testo); querela entro tre mesi (art. 9201 c.p.); competenza: giudice di pace "
         "(art. 9300 c.p.c.); pena: reclusione fino a un anno (co. 1); prescrizione: 6 anni dal fatto (art. 9202 c.p.).\n"
         "- Danneggiamento di custodia (art. 9203 c.p.): procedibile a querela della persona offesa (testo).")


def test_the_writer_keeps_only_the_items_quoted_from_a_given_article():
    shown, log = PO.for_writer(BLOCK, ["9200 c.p.", "9100 c.c."])
    assert shown == ("**Procedibilità e competenza**\n- Furto di custodia (art. 9200 c.p.): procedibile a querela della "
                     "persona offesa (testo); pena: reclusione fino a un anno (co. 1).")
    assert log["dropped"] == 3 and len(log["kept"]) == 1
    assert PO.for_writer(BLOCK, ["9100 c.c."])[0] == ""
    assert PO.rule(shown) == PO.RULE and PO.rule("") == ""


def test_write_hands_the_filtered_block_only_with_the_switch(monkeypatch):
    st = T69._state()

    def run():
        seen = []
        O.write(copy.deepcopy(st), {"analysis": {"linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"}}},
                T69.ROWS[:2], T69.CASE, BLOCK, call=lambda m, t: seen.append(m) or "Il depositario risponde (art. "
                "9100 c.c.).")
        return seen[0][0].content, seen[0][-1].content
    sys_off, hum_off = run()
    assert "Mediazione obbligatoria" in hum_off and PO.RULE not in sys_off
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    sys_on, hum_on = run()
    assert "Mediazione obbligatoria" not in hum_on and "giudice di pace" not in hum_on
    assert O.PROCEDURAL_RULE not in sys_on       # nothing kept (9200 not among the texts): no block, no rule
    assert PO.RULE not in sys_on


@pytest.mark.parametrize("sentence, what", [
    ("Prima della causa occorre esperire la mediazione.", PO.WHAT_MEDIATION),
    ("È competente il giudice di pace del luogo.", PO.WHAT_COURT),
    ("- **Tribunale ordinario** per l'azione separata.", PO.WHAT_COURT),
    ("Il giudice di pace decide (art. 9301 c.p.c.).", PO.WHAT_COURT),
    ("Conviene chiedere il rito abbreviato.", PO.WHAT_RITE),
    ("I genitori possono costituirsi parte civile.", PO.WHAT_RITE),
    ("La condanna penale porta con sé la liquidazione del danno.", PO.WHAT_CIVIL),
])
def test_a_procedural_statement_no_article_gives_is_marked(sentence, what):
    text = f"## ESITO 1 — linea — art. 9100 c.c.\n\nIl depositario risponde (art. 9100 c.c.). {sentence}"
    out, marked = PO.mark(text, [{"label": "9100 c.c.", "text": T69.TEXT_A}], T69.CASE)
    assert out.endswith(f"{sentence} {O.VERIFY_MARK}") and [m["what"] for m in marked] == [what]
    assert out.startswith("## ESITO 1 — linea — art. 9100 c.c.\n\nIl depositario risponde (art. 9100 c.c.). ")


@pytest.mark.parametrize("sentence", [
    "La mediazione è un'occasione di dialogo tra le parti.",              # no duty
    "Il tribunale ha già sentito le parti in udienza.",                    # a court, no forum stated
    "È competente il giudice di pace (art. 9300 c.p.c.).",                 # the cited given text names it
    "Il depositante chiede la restituzione.",                              # nothing procedural
    "Conviene chiedere il rito abbreviato. [da verificare]",               # already marked
])
def test_left_alone(sentence):
    texts = [{"label": "9300 c.p.c.", "text": "1. Il giudice di pace decide le cause di custodia."}]
    out, marked = PO.mark(f"Testo. {sentence}", texts, T69.CASE)
    assert out == f"Testo. {sentence}" and marked == []


def test_a_rite_the_case_states_is_not_marked():
    case = T69.CASE + " Il creditore ha ottenuto un decreto ingiuntivo."
    out, marked = PO.mark("Il decreto ingiuntivo è stato notificato.", [], case)
    assert marked == [] and out == "Il decreto ingiuntivo è stato notificato."


def test_a_heading_line_is_never_marked():
    out, marked = PO.mark("**Giudice di pace competente**\n\nTesto.", [], T69.CASE)
    assert marked == [] and out.startswith("**Giudice di pace competente**")


# --- 5. LINE_RANKED: a wrong penal frame hides no civil line -----------------------------------------------------------

def _penal(monkeypatch):
    monkeypatch.setattr(case_frame, "PENAL_RITI", ("penale",))
    monkeypatch.setattr(LS, "offence", lambda label: str(label).endswith("c.p."))
    st = T71._ranked_state(frame={"frame": {"rito": {"valore": "penale", "intake": "penale"}}, case_frame.SETTLED: True})
    st["records"] = {"9200 c.p.": {"grade": 3}, "9101 c.c.": {"grade": 3}, "9300 c.p.c.": {"grade": 3}}
    st["retrieved"] = ["9101 c.c.", "9200 c.p.", "9300 c.p.c."]
    return st, {"analysis": {"linea_principale": {"articolo": "9200 c.p."}, "linee_subordinate": []}}


def test_the_injured_party_is_offered_the_civil_code(monkeypatch):
    st, verified = _penal(monkeypatch)
    skipped = []
    got = LC.ranked_lines(st, verified, skipped, {"role": "persona_offesa"})
    assert [x["articles"] for x in got] == [["9200 c.p."], ["9101 c.c."]]
    assert [x["articolo"] for x in skipped] == ["9300 c.p.c."]          # other non-offences still out


def test_the_accused_or_no_posture_as_before(monkeypatch):
    st, verified = _penal(monkeypatch)
    for posture in (None, {"role": "imputato"}):
        skipped = []
        got = LC.ranked_lines(st, verified, skipped, posture)
        assert [x["articles"] for x in got] == [["9200 c.p."]]
        assert {x["articolo"] for x in skipped} == {"9101 c.c.", "9300 c.p.c."}


def test_offered_lines_passes_the_posture(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("LINE_RANKED", "true")
    st, verified = _penal(monkeypatch)
    lines, source, meta = LC.offered_lines(st, {"verified": verified, "posture": {"role": "parte_civile"},
                                                "all_rows": []})
    assert source == LC.SOURCE_RANKED and ["9101 c.c."] in [x["articles"] for x in lines]


@pytest.mark.parametrize("label, civil", [("9101 c.c.", True), ("9101 c.p.c.", False), ("9101 c.p.", False),
                                          ("9101 Legge Speciale 2026", False)])
def test_civil_code(label, civil):
    assert LC.civil_code(label) is civil


# --- 6. LINE_CHOICE: the chosen line's layout and valuation -----------------------------------------------------------

PLAN6 = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []},
                      {"lead": "9101 c.c.", "label": "linea subordinata", "facts": []}], "chosen": ["9100 c.c."]}
GOOD = ("## Istituti in gioco\n\nTesto.\n\n### ESITO 1 — linea principale — art. 9100 c.c.\n\nRegge (art. 9100 c.c.).\n\n"
        "### ESITO 2 — linea subordinata — art. 9101 c.c.\n\nRegge meno (art. 9101 c.c.).\n\n### VALUTAZIONE\n\n"
        "L'art. 9100 c.c. è la linea più solida; l'art. 9101 c.c. la sostiene.")


def test_the_layout_held_on_the_plan_form():
    assert WP.layout_held(GOOD, PLAN6) and WP.valuation_first(GOOD, PLAN6)


@pytest.mark.parametrize("body", [
    ("### 1. Qualificazione dei fatti\n\nTesto.\n\n### 2. Linea principale e argomentazione\n\n#### ESITO 1 — art. "
     "9100 c.c.\n\nRegge.\n\n#### ESITO 2 — art. 9101 c.c.\n\nMeno."),                     # nested in the four parts
    ("### 2. Linea principale\n\n**Esito 1: Art. 9100 c.c.**\n\nRegge.\n\n**Esito 2: Art. 9101 c.c.**\n\nMeno."),
    "**PARERE LEGALE**\n\n### 1. Linea principale\n\nL'art. 9100 c.c. regge.\n\n### 2. Rischi\n\nNessuno.",
    "## ESITO 1 — linea principale — art. 9101 c.c.\n\nTesto.\n\n## ESITO 2 — art. 9100 c.c.\n\nTesto.",  # wrong leads
])
def test_the_layout_left(body):
    assert not WP.layout_held(body, PLAN6)


def test_the_valuation_must_put_the_chosen_line_first():
    bad = GOOD.replace("L'art. 9100 c.c. è la linea più solida; l'art. 9101 c.c. la sostiene.",
                       "Il fondamento principale è l'art. 9200 c.p.; l'art. 9100 c.c. è condizionato.")
    assert not WP.valuation_first(bad, PLAN6)
    risks = GOOD.replace("L'art. 9100 c.c. è la linea più solida; l'art. 9101 c.c. la sostiene.",
                         "**Esito più solido:** la linea scelta, art. 9100 c.c., con il rischio della prova.")
    assert WP.valuation_first(risks, PLAN6)
    assert WP.valuation_first("Nessuna valutazione.", PLAN6)


def test_the_rule_asks_the_layout_and_the_chosen_valuation(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    got = WP.rule(PLAN6)
    assert WP.RULE_HEADINGS in got and WP.RULE_LAYOUT_CHOSEN in got
    assert WP.RULE_ASSESSMENT_CHOSEN.format(lead="9100 c.c.") in got and WP.RULE_ASSESSMENT not in got
    plain = {k: v for k, v in PLAN6.items() if k != "chosen"}
    assert WP.RULE_LAYOUT_CHOSEN not in WP.rule(plain) and WP.RULE_ASSESSMENT in WP.rule(plain)


def test_the_reask_fires_on_the_layout_and_the_valuation(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    bad = ("### 2. Linea principale\n\n#### ESITO 1 — art. 9100 c.c.\n\nRegge (art. 9100 c.c.).\n\n#### ESITO 2 — art. "
           "9101 c.c.\n\nMeno (art. 9101 c.c.).\n\n### VALUTAZIONE\n\nL'art. 9101 c.c. è il più solido; poi l'art. 9100 "
           "c.c.")
    asked = []

    def call(m, t):
        asked.append(m[-1].content)
        return GOOD
    got = WP.run_check(PLAN6, bad, [SystemMessage(content="s"), HumanMessage(content="h")], 100, call)
    assert got["reasked"] and len(asked) == 1 and got["raw"] == GOOD
    assert WP.REASK_LAYOUT_CHOSEN in asked[0] and WP.REASK_ASSESSMENT_FIRST_ALSO.format(lead="9100 c.c.") in asked[0]
    assert got["layout_held"] and got["layout_held_first"] is False
    assert got["valuation_first"] and got["valuation_first_first"] is False


def test_a_good_draft_costs_no_reask(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    got = WP.run_check(PLAN6, GOOD, [HumanMessage(content="h")], 100, lambda m, t: pytest.fail("no re-ask"))
    assert not got["reasked"] and got["layout_held"] and got["valuation_first"]


def test_a_plan_not_chosen_is_checked_as_before():
    plain = {k: v for k, v in PLAN6.items() if k != "chosen"}
    nested = ("### 2. Linea principale\n\n#### ESITO 1 — art. 9100 c.c.\n\nRegge (art. 9100 c.c.).\n\n#### ESITO 2 — "
              "art. 9101 c.c.\n\nMeno (art. 9101 c.c.).")
    got = WP.run_check(plain, nested, [HumanMessage(content="h")], 100, lambda m, t: pytest.fail("no re-ask"))
    assert not got["reasked"] and "layout_held" not in got


# --- copy ---------------------------------------------------------------------------------------------------------------

def test_copy_rows_for_the_new_strings():
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("RULE_LAYOUT_CHOSEN", "REASK_LAYOUT_CHOSEN", "RULE_ASSESSMENT_CHOSEN", "REASK_ASSESSMENT_FIRST",
                 "SHELVED_STATUS", "BLOCK_HEAD", "BLOCK_SHELF", "QUESTION_STATUS", "DEPENDS_STATUS", "KEPT",
                 "WHAT_CIVIL", "NOT_OFFERED_NON_OFFENCE"):
        assert name in copy_doc
    from scripts import copy_export
    rows = {(r[0], r[1]) for r in copy_export.EXTRA}
    for module, name in (("writer_plan", "RULE_LAYOUT_CHOSEN"), ("plan_questions", "RULE"), ("chosen_support", "RULE"),
                         ("procedure_out", "RULE"), ("procedure_out", "WHAT_CIVIL")):
        assert (module, name) in rows
