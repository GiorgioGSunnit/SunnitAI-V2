"""79.19.40.46 -- one rule for every kind of case. Part 1 (STATED_ONLY): nothing is built on a guess. Part 2
(REMEDY_BY_FUNCTION): an article is classed by what it does. Part 3 (LINE_BY_ELEMENTS): the main line comes from what
was established. Part 4: smoke_corpus.py line prints them. With the three switches off, the line step's candidates are
79.19.40.44's (tests/fixtures/line_candidates_44.json). Synthetic fixtures only: invented names (Alfa, Beta, Gamma
S.r.l.), invented facts, no real matter, no model, no graph."""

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

import conftest  # noqa: E402
import line45_inputs as I  # noqa: E402
from src.rag import analysis_step as A  # noqa: E402
from src.rag import established as E  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

GOLDEN = json.loads((HERE / "fixtures" / "line_candidates_44.json").read_text(encoding="utf-8"))
NEW = ("STATED_ONLY", "REMEDY_BY_FUNCTION", "LINE_BY_ELEMENTS")
SENTS = [{"id": "S1", "text": "Gamma S.r.l. ha presentato un'istanza al Comune.", "certainty": "accertato",
          "source": "caso"},
         {"id": "S2", "text": "Il Comune non ha risposto entro il termine.", "certainty": "accertato", "source": "caso"}]


@pytest.fixture
def logs(monkeypatch):
    seen = []
    monkeypatch.setattr(L, "_log", lambda event, data: seen.append((event, data)))
    monkeypatch.setattr(A, "_log", lambda event, data: seen.append((event, data)))
    return seen


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def off(monkeypatch):
    for s in NEW + ("LINE_FROM_APPROVED", "CHARGE_GUESS_OPEN", "LINE_FALLBACK_APPROVED"):
        monkeypatch.setenv(s, "false")


def _arts(entries):
    return [e["article"] for e in entries]


def _json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def _row(label):
    num, code = label.split(" ", 1)
    return {"_article": (num, code), "s": {"titolo_articolo": f"Rubrica {label}", "testo": f"Testo dell'art. {label}."},
            "d": {"name": "Codice sintetico", "id": "doc-x"}}


# --- the switches -----------------------------------------------------------------------------------------------------------

def test_three_switches_default_off_one_value_known_to_the_suite():
    assert set(NEW) <= conftest.FLAGS
    assert not (E.stated_only() or E.remedy_by_function() or E.line_by_elements())
    assert E.elements_test_max() == 8


def test_all_off_the_candidates_are_44s(off, logs):
    for name, build in I.GOLDEN.items():
        assert _json(I.snapshot(L, build(), logs)) == GOLDEN[name], name


# --- Part 1: nothing is built on a guess --------------------------------------------------------------------------------------

def _defence(monkeypatch, stated=()):
    monkeypatch.setattr(RB, "settled_role", lambda st: {"side": RB.SIDE_DEFENCE, "family": "penale",
                                                        "role": "imputato"})
    pena = {"640 c.p.": 3.0, "629 c.p.": 10.0, "646 c.p.": 3.0}
    monkeypatch.setattr(P, "max_pena", lambda label, rows: pena.get(label))
    monkeypatch.setattr(flow, "frame_charged", lambda st, read_only=False: list(stated))
    return {"charge": {"article": "640 c.p.", "rule": "read_hypothesis"}}


def test_1_a_guess_removes_nothing_skipped_logged(monkeypatch, vlogged):
    monkeypatch.setenv("STATED_ONLY", "true")
    state = _defence(monkeypatch)
    assert RB.heavier_than_charge(state, ["629 c.p.", "646 c.p."]) == []
    line = next(d for e, d in vlogged if e == "heavier_than_charge")
    assert line == {"skipped": "ipotesi", "charge": "640 c.p.", "would_remove": ["629 c.p."]}


def test_1_a_stated_charge_removes_as_on_44(monkeypatch, vlogged):
    monkeypatch.setenv("STATED_ONLY", "true")
    state = _defence(monkeypatch, stated=["640 c.p."])
    assert RB.heavier_than_charge(state, ["629 c.p.", "646 c.p."]) == ["629 c.p."]
    assert next(d for e, d in vlogged if e == "heavier_than_charge")["removed"] == ["629 c.p."]


def test_1_switch_off_the_guess_removes_as_on_44(monkeypatch, vlogged, off):
    state = _defence(monkeypatch)
    assert RB.heavier_than_charge(state, ["629 c.p.", "646 c.p."]) == ["629 c.p."]


def test_1_a_guess_is_a_candidate_by_its_road_never_fixed(monkeypatch, logs):
    monkeypatch.setenv("STATED_ONLY", "true")
    inp = I.penal_guess()
    inp["settled_charge_rule"] = "rubrica_match"        # fixed on .44: not a hypothesis rule
    cands, others = L.line_candidates(inp)
    assert {"640 c.p.", "483 c.p."} <= set(_arts(cands))
    assert next(c for c in cands if c["article"] == "640 c.p.")["road"] == "ipotesi della prima lettura"
    fixed = L.fixed_charge(inp, cands)
    assert fixed["fixed"] is False and fixed["why"] == "guess"
    text = L.human_text(inp, cands, others)
    assert "addebito definito" not in text and L.NO_CHARGE_NOTE not in text


def test_1_off_the_same_guess_is_fixed_as_on_44(logs, off):
    inp = I.penal_guess()
    inp["settled_charge_rule"] = "rubrica_match"
    cands, _ = L.line_candidates(inp)
    assert L.fixed_charge(inp, cands)["fixed"] is True


def test_1_a_stated_charge_as_on_44(monkeypatch, logs):
    monkeypatch.setenv("STATED_ONLY", "true")
    assert _json(I.snapshot(L, I.penal_stated(), logs)) == GOLDEN["penal_stated"]


def test_1_a_guess_never_leads_a_failed_step_nor_is_the_accusation(monkeypatch, logs):
    monkeypatch.setenv("STATED_ONLY", "true")
    inp = I.penal_guess()
    assert A.settled_line(inp) is None
    assert next(d for e, d in logs if e == "settled_line_skipped")["skipped"] == "ipotesi"
    monkeypatch.setenv("STATED_ONLY", "false")
    assert A.settled_line(inp)["articolo"] == "640 c.p."


def test_1_charged_labels_only_the_stated_charge(monkeypatch):
    monkeypatch.setenv("STATED_ONLY", "true")
    monkeypatch.setattr(flow, "frame_charged", lambda st, read_only=False: [])
    from src.rag import case_frame, lawyer_method
    monkeypatch.setattr(lawyer_method, "_family_key", lambda p: "penale")
    monkeypatch.setattr(case_frame, "charges", lambda st: ["640 c.p."])
    assert OW.charged_labels({"posture": {}, "records": {}}) == []
    monkeypatch.setenv("STATED_ONLY", "false")
    assert OW.charged_labels({"posture": {}, "records": {}}) == ["640 c.p."]


# --- Part 2: an article classed by what it does -------------------------------------------------------------------------------

def _silence(monkeypatch):
    """An administrative case, no act adopted: one c.p.a. record graded 3 (31 c.p.a.), two notes' articles with no
    record (117 and 34 c.p.a.)."""
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "true")
    inp = I.administrative()
    frame = inp["frame"]
    inp["norms"] = [n for n in inp["norms"] if n["article"] != "29 c.p.a."] + \
        A.make_input(frame, [I.norm("31 c.p.a.")], [])["norms"]
    inp["graded"] = [g for g in inp["graded"] if g["article"] != "29 c.p.a."] + [{"article": "31 c.p.a.", "grade": 3}]
    inp.update(rito_procedure=[], challenged_act={}, challenged_act_why="none_adopted",
               distinction={"block": "", "articles": [], "ids": ["n1"]}, sentences=SENTS)
    state = {"posture": {"family": "amministrativo"}, "sentences": SENTS,
             "records": {"31 c.p.a.": {"article": "31 c.p.a.", "grade": 3, "kept": ["grado 3"], "requisites": []}},
             "distinction_notes": {"candidates": [], "not_candidates": {
                 "117 c.p.a.": "non è un record", "34 c.p.a.": "non è un record"}},
             "applicability": {"judge": "writer", "verdicts": {}, "judgments": [], "not_judged": ["31 c.p.a."]}}
    rows = [_row(x) for x in ("31 c.p.a.", "117 c.p.a.", "34 c.p.a.")]
    return state, inp, rows


AMBITO = {"31 c.p.a.": ("si", "rimedio"), "117 c.p.a.": ("si", "rimedio"), "34 c.p.a.": ("si", "procedura")}


def _judge(asked):
    def judge(st, posture, labels, have):
        asked.append(list(labels))
        st["fit_judgments_last"] = [{"article": x, "fit": AMBITO[x][0], "ambito": AMBITO[x][1]} for x in labels]
        return {x: {"fit": AMBITO[x][0], "state": "verified", "why": "cita_fatti: S1, S2"} for x in labels}
    return judge


def _build(state, label, row, seconds):
    rec = {"article": label, "grade": None, "kept": ["nota"], "requisites": [
        {"id": "R9", "kind": "requisito", "comma": 1, "text": "inerzia dell'amministrazione", "status": "provato",
         "supporting": ["S2"]}]}
    state.setdefault("records", {})[label] = rec
    return rec, ""


def test_2_silence_three_judged_two_remedies_one_procedura(monkeypatch, vlogged):
    state, inp, rows = _silence(monkeypatch)
    asked = []
    got = E.by_function(state, inp, rows=rows, judge=_judge(asked), build=_build,
                        call=lambda m: '{"condotta": "silenzio", "frasi": ["S2"]}')
    assert asked == [["31 c.p.a.", "117 c.p.a.", "34 c.p.a."]]
    assert [j["article"] for j in got["judged"]] == ["31 c.p.a.", "117 c.p.a.", "34 c.p.a."]
    assert got["remedies"] == ["31 c.p.a.", "117 c.p.a."] and got["procedura"] == ["34 c.p.a."]
    assert got["condotta"] == {"kind": "silenzio", "ids": ["S2"]}
    # the remedies: no longer «procedura», in the fit's verdicts, norms of the input; the «procedura» one as today
    for x in ("31 c.p.a.", "117 c.p.a."):
        assert state["records"][x]["by_function"] == "rimedio"
        assert OW.procedure_article(x, state["records"][x]) is False
        assert x in state["applicability"]["verdicts"]
    assert "34 c.p.a." not in state["applicability"]["verdicts"] and "34 c.p.a." not in state["records"]
    assert "31 c.p.a." not in state["applicability"]["not_judged"]
    assert "117 c.p.a." in inp["distinction"]["articles"]
    line = next(d for e, d in vlogged if e == "remedy_by_function")
    assert set(line) >= {"judged", "remedies", "procedura", "condotta"}
    # candidates, and one of them may lead
    cands, others = L.line_candidates(inp)
    assert {"31 c.p.a.", "117 c.p.a."} <= set(_arts(cands)) and "34 c.p.a." not in _arts(cands) + _arts(others)
    lead = next(c for c in cands if c["article"] == "117 c.p.a.")
    call, _ = _replies(json.dumps([{"id": lead["id"], "ruolo": "linea", "perché": "L'inerzia è accertata."}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"]["linea_principale"]["articolo"] == "117 c.p.a."
    assert E.CONDOTTA_STEP_LINE.format(kind="silenzio", ids="S2") in L.human_text(inp, cands, others)


def test_2_the_conduct_is_given_to_the_fit_in_one_line(monkeypatch):
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "true")
    state = {"condotta": {"kind": "silenzio", "ids": ["S2"]}}
    assert E.with_condotta(state, "CONTESTO") == "CONTESTO\nCondotta dell'amministrazione (verificata sulle frasi S2): " \
                                                "silenzio."
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "false")
    assert E.with_condotta(state, "CONTESTO") == "CONTESTO"


def test_2_the_conduct_verified_by_the_case_s_sentences():
    state = {"sentences": SENTS}
    assert E.condotta(state, lambda m: '{"condotta": "diniego", "frasi": [2, "S9"]}') == {"kind": "diniego",
                                                                                          "ids": ["S2"]}
    assert E.condotta(state, lambda m: '{"condotta": "diniego", "frasi": ["S9"]}')["kind"] == ""
    assert E.condotta(state, lambda m: '{"condotta": "revoca", "frasi": ["S1"]}')["why"].startswith("condotta fuori")
    msgs = E.condotta_messages(SENTS)
    assert "S1. Gamma" in msgs[1].content and "«silenzio»" in msgs[0].content


def test_2_a_rito_road_procedure_article_is_not_sent(monkeypatch):
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "true")
    rito = OW.GRADE2_ROADS["rito"] + ": esempio"
    state = {"records": {"380 c.p.p.": {"grade": 3, "kept": [rito]}, "405 c.p.p.": {"grade": 2, "kept": ["grado 2"]},
                         "640 c.p.": {"grade": 3, "kept": ["grado 3"]}}}
    assert E.procedure_sources(state, {"rito_procedure": []}) == [("405 c.p.p.", "grado_2")]
    assert E.procedure_sources(state, {"rito_procedure": ["405 c.p.p."]}) == []


def test_2_switch_off_nothing_judged_nothing_classed(monkeypatch, off):
    state, inp, rows = _silence(monkeypatch)
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "false")
    got = E.by_function(state, inp, rows=rows, judge=lambda *a: pytest.fail("not judged"),
                        call=lambda m: pytest.fail("no call"))
    assert got["judged"] == [] and "condotta" not in state
    assert OW.procedure_article("31 c.p.a.", {"by_function": "rimedio"}) is True


# --- Part 3: the main line from what was established ---------------------------------------------------------------------------

def _three_offences():
    """A penal case, no stated charge (the first reading's 640 c.p.), three offence candidates."""
    inp = I.penal_guess()
    inp["norms"] += A.make_input(inp["frame"], [I.norm("629 c.p.")], [])["norms"]
    inp["graded"].append({"article": "629 c.p.", "grade": 3})
    inp["places"]["629 c.p."] = {"rerank": 3}
    return inp


TESTS = {"640 c.p.": {"article": "640 c.p.", "class": "accertato", "max_pena": 3.0, "requisites": []},
         "629 c.p.": {"article": "629 c.p.", "class": "accertato", "max_pena": 10.0, "requisites": []},
         "483 c.p.": {"article": "483 c.p.", "class": "escluso", "reason": "requisito «falso» non risulta",
                      "max_pena": 2.0, "requisites": []}}


def test_3_penal_two_accertato_the_higher_maximum_fixed_the_escluso_no_role(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = _three_offences()
    inp["elements_test"] = TESTS
    reply = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "a"}, {"id": "C2", "ruolo": "subordinata",
                                                                       "perché": "b"}])
    call, seen = _replies(reply)
    res = L.analyse(inp, call=call)
    plan = res["line_step"]["elements_plan"]
    assert res["analysis"]["linea_principale"]["articolo"] == "629 c.p."
    assert plan["lead_article"] == "629 c.p." and plan["excluded"][0]["article"] == "483 c.p."
    assert "483 c.p." not in _arts(res["line_step"]["candidates"]) + _arts(res["line_step"]["roles"])
    fixed = next(d for e, d in logs if e == "lead_fixed")
    assert fixed["by"] == "elementi" and fixed["article"] == "629 c.p."
    assert "è la «linea»: i suoi elementi risultano accertati sui fatti" in seen[0][-1].content
    assert res["analysis"]["qualification"] == {"status": "accertata", "article": "629 c.p."}


def test_3_civil_two_accertato_the_claim_leads(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = I.civil()
    inp["elements_test"] = {"1490 c.c.": {"class": "accertato"}, "1492 c.c.": {"class": "accertato"}}
    cands, _ = L.line_candidates(inp)
    assert cands.index(next(c for c in cands if c["article"] == "1490 c.c.")) < \
        cands.index(next(c for c in cands if c["article"] == "1492 c.c."))      # the claim is not first in the list
    call, _ = _replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"]["linea_principale"]["articolo"] == "1492 c.c."
    assert next(d for e, d in logs if e == "lead_fixed")["by"] == "elementi"


def test_3_no_accertato_the_qualification_open_and_printed(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = _three_offences()
    inp["elements_test"] = {
        "640 c.p.": {"class": "da provare", "requisites": [{"id": "R1", "text": "artifici o raggiri",
                                                            "missing": True, "question": "Che cosa disse Alfa?"}]},
        "629 c.p.": {"class": "da provare", "requisites": [{"id": "R4", "text": "violenza o minaccia",
                                                            "missing": True, "question": ""}]},
        "483 c.p.": {"class": "non provato"}}
    call, seen = _replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    q = res["line_step"]["elements_plan"]["qualification"]
    assert q["status"] == "aperta" and [c["article"] for c in q["candidates"]] == ["629 c.p.", "640 c.p."] or \
        [c["article"] for c in q["candidates"]] == ["640 c.p.", "629 c.p."]
    assert sorted(_arts(res["line_step"]["candidates"])) == ["629 c.p.", "640 c.p."]     # restricted to «da provare»
    assert E.OPEN_NOTE in seen[0][-1].content
    title, body = E.qualification_block({"qualification": q})
    assert title == "Qualificazione da chiarire"
    assert "«artifici o raggiri» non risulta ancora dai fatti; lo chiarirebbe sapere: Che cosa disse Alfa?" in body
    assert "«violenza o minaccia» non risulta ancora dai fatti." in body
    assert "Qualificazione da chiarire" in RC.render({"qualification": q})


def test_3_none_da_provare_the_no_line_path(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = _three_offences()
    inp["elements_test"] = {x: {"class": "escluso", "reason": "r"} for x in ("640 c.p.", "629 c.p.", "483 c.p.")}
    res = L.analyse(inp, call=lambda m, k: pytest.fail("no call"))
    assert res["calls"] == [] and res["analysis"] is None and res["status"] == A.NO_INPUT


def test_3_established_printed_one_line():
    title, body = E.qualification_block({"qualification": {"status": "accertata", "article": "629 c.p."}})
    assert body == "Qualificazione: art. 629 c.p. — elementi accertati sui fatti."


def test_3_a_stated_charge_da_provare_leads_as_on_44(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = I.penal_stated()
    inp["elements_test"] = {"640 c.p.": {"class": "da provare"}, "483 c.p.": {"class": "accertato"}}
    call, seen = _replies(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"]["linea_principale"]["articolo"] == "640 c.p."
    fixed = next(d for e, d in logs if e == "lead_fixed")
    assert fixed == {"by": "addebito", "article": "640 c.p.", "class": "da provare", "changed": False}
    assert "è l'addebito definito, già fissato" in seen[0][-1].content


def test_3_switch_off_as_on_44(logs, off):
    inp = _three_offences()
    inp["elements_test"] = TESTS
    call, _ = _replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "a"}]))
    res = L.analyse(inp, call=call)
    assert "elements_plan" not in res["line_step"] and "qualification" not in (res["analysis"] or {})
    assert RC.render({"qualification": {"status": "accertata", "article": "629 c.p."}}) == ""


def test_3a_the_element_test_links_the_untested_at_once(monkeypatch, vlogged):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    monkeypatch.setattr(P, "max_pena", lambda label, rows: {"640 c.p.": 3.0, "483 c.p.": 2.0}.get(label))
    inp = I.penal_guess()
    req = lambda i, s, sup: {"id": f"R{i}", "kind": "requisito", "comma": 1, "text": f"elemento {i}",  # noqa: E731
                             "status": s, "supporting": sup, "contradicting": []}
    state = {"sentences": I.FACTS, "rows": [],
             "records": {"640 c.p.": {"grade": 3, "linked": "fp", "requisites": [req(1, "provato", ["S1"])]}},
             "applicability": {"verdicts": {"640 c.p.": {"fit": "si", "state": "verified"}}}}    # .46.1: both agree
    built = []

    def build(st, label, row, kept=""):
        built.append(label)
        rec = {"grade": 3, "requisites": [req(2, "da provare", [])]}
        st["records"][label] = rec
        return rec, ""
    monkeypatch.setattr(flow, "build_line_record", build)
    monkeypatch.setattr(flow, "_restored_rows", lambda rows: [_row("483 c.p."), _row("640 c.p.")])
    links = []

    def link(records, topics, groups, sents, seconds=0):
        links.append(list(records))
        for rec in records.values():
            rec["linked"] = "fp"
        return {"topics": [{"topic": t["title"]} for t in topics]}
    tests = E.elements_test(state, [inp], link=link)
    assert built == ["483 c.p."] and links == [["483 c.p."]]
    assert tests["640 c.p."]["class"] == "accertato" and tests["483 c.p."]["class"] == "da provare"
    assert tests["483 c.p."]["requisites"][0]["missing"] is True
    assert inp["elements_test"] is tests
    line = next(d for e, d in vlogged if e == "elements_test")
    assert line["links"] == 1 and line["tested"] == 2
    assert {"article", "class", "verdict", "requisites"} <= set(line["candidates"][0])


def test_3a_the_bound_leaves_the_rest_non_provato(monkeypatch, vlogged):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    monkeypatch.setenv("ELEMENTS_TEST_MAX", "1")
    monkeypatch.setattr(P, "max_pena", lambda label, rows: None)
    inp = I.penal_guess()
    state = {"sentences": I.FACTS, "rows": [], "records": {
        "483 c.p.": {"grade": 3, "linked": "fp", "requisites": [{"id": "R1", "kind": "requisito", "comma": 1,
                                                                  "text": "x", "status": "provato",
                                                                  "supporting": ["S1"]}]}}}
    tests = E.elements_test(state, [inp], link=lambda *a, **k: pytest.fail("no link"))
    assert tests["640 c.p."]["class"] == "non provato" and "ELEMENTS_TEST_MAX" in tests["640 c.p."]["reason"]


# --- the build ---------------------------------------------------------------------------------------------------------------

def test_the_new_lines_are_bozza_and_documented():
    text = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for line in (E.CONDOTTA_SYSTEM, E.ELEMENTS_FIXED_NOTE, E.OPEN_NOTE, E.QUALIFICATION_OPEN_TITLE):
        assert line.split("{")[0][:40] in text
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert all(f"`{x}`" in flags for x in NEW + ("ELEMENTS_TEST_MAX",))


# --- Part 4: smoke_corpus.py line prints them --------------------------------------------------------------------------------

def test_4_smoke_line_prints_the_three_and_the_lead_off(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Gamma S.r.l. ha presentato un'istanza al Comune, che non ha risposto.", encoding="utf-8")
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "true")
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    assert {"STATED_ONLY": False, "REMEDY_BY_FUNCTION": True, "LINE_BY_ELEMENTS": True}.items() <= \
        SC.switches().items()

    def fake_step(state):
        on = E.line_by_elements()
        if on:
            verbose_logger.vlog("remedy_by_function", {"judged": [], "remedies": ["117 c.p.a."], "procedura": [],
                                                       "condotta": {"kind": "silenzio", "ids": ["S2"]}})
            verbose_logger.vlog("elements_test", {"tested": 1, "candidates": [{"article": "117 c.p.a.",
                                                                               "class": "accertato"}]})
            verbose_logger.vlog("lead_fixed", {"by": "elementi", "article": "117 c.p.a."})
        plan = {"qualification": {"status": "accertata", "article": "117 c.p.a."}} if on else {}
        state["analysis_step"] = {"status": "ok", "line_step": {"roles": [], "elements_plan": plan}}
        return {"analysis": {"linea_principale": {"articolo": "117 c.p.a." if on else "31 c.p.a."}}}

    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        flow.analysis_step_run({"posture": {"rito": "amministrativo"}, "records": {}})

    args = SC.argparse.Namespace(case=str(case), compare=True)
    assert SC.cmd_line(args, run_flow=fake_flow) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    keys = [next(iter(x)) for x in lines]
    assert "remedy_by_function" in keys and "elements_test" in keys and "lead_fixed" in keys
    fixed = next(x for x in lines if "lead_fixed" in x)
    assert fixed["lead_fixed"]["by"] == "elementi" and fixed["qualification"]["status"] == "accertata"
    assert lines[-1]["lead"] == "117 c.p.a." and lines[-1]["lead_all_off"] == "31 c.p.a."
    assert E.line_by_elements()                     # the switches restored after the comparison
