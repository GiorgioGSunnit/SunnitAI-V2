"""79.19.40.45 -- the line from what the fit approved. Part 1 (LINE_FROM_APPROVED): the fit fed before the line step,
every approved article a candidate, one sorted pool of eight, a record built for a lead with none; part 2
(CHARGE_GUESS_OPEN): a guessed charge never fixed, its unit's alternatives beside it; part 3 (LINE_FALLBACK_APPROVED):
the re-ask lists the allowed ids, the fallback leads with a «sì»; part 4: the uncut lines and rulings_filters; part 5:
scripts/smoke_corpus.py line. With the three switches off, line_candidates is 79.19.40.44's (the golden fixture
tests/fixtures/line_candidates_44.json, written from that build's line_step.py). Synthetic fixtures only: invented
names (Alfa, Beta, Gamma S.r.l.), invented facts, no real matter, no model, no graph."""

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
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
from src.rag import rulings as R  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

GOLDEN = json.loads((HERE / "fixtures" / "line_candidates_44.json").read_text(encoding="utf-8"))


@pytest.fixture
def logs(monkeypatch):
    seen = []
    monkeypatch.setattr(A, "_log", lambda event, data: seen.append((event, data)))
    return seen


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _arts(entries):
    return [e["article"] for e in entries]


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def _json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


# --- the switches ---------------------------------------------------------------------------------------------------------

def test_three_switches_default_off_and_known_to_the_suite():
    assert {"LINE_FROM_APPROVED", "CHARGE_GUESS_OPEN", "LINE_FALLBACK_APPROVED"} <= conftest.FLAGS
    assert not (FF.line_from_approved() or FF.charge_guess_open() or L.fallback_approved() or FF.before_line_on())
    assert FF.charge_guess_k() == 3 and L.APPROVED_SLOTS == 8


# --- the golden: switches off, line_candidates is .44's --------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(I.GOLDEN))
def test_golden_switches_off_line_candidates_is_44s(name, logs):
    assert _json(I.snapshot(L, I.GOLDEN[name](), logs)) == GOLDEN[name]


def test_golden_shows_the_fault_the_build_repairs():
    # .44: the penal case's grade-2 «sì» articles (646, 479 c.p.) and the civil case's (2043 c.c.) no candidates; the
    # administrative case's only grade-3 record a rito procedure article -- no candidate at all
    assert _arts(GOLDEN["penal_stated"]["cands"]) == ["640 c.p.", "483 c.p."]
    assert "2043 c.c." not in _arts(GOLDEN["civil"]["cands"])
    assert GOLDEN["administrative"]["cands"] == []


# --- Part 1b / 1c: the pool ----------------------------------------------------------------------------------------------

def test_1b_two_name_step_si_are_candidates_the_procedure_article_is_not(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.administrative(fed=(("24 cost.", "si"), ("113 cost.", "si")))
    cands, others = L.line_candidates(inp)
    assert _arts(cands) == ["24 cost.", "113 cost."]
    assert all(c["no_record"] and c["fed_source"] == "nome_per_significato" and c["verdict"] == "si" for c in cands)
    assert "29 c.p.a." not in _arts(cands) + _arts(others)
    call, _ = _replies(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "La tutela è giurisdizionale."},
                                   {"id": "C1", "ruolo": "subordinata", "perché": "Il diritto di agire."}]))
    res = L.analyse(inp, call=call)
    assert res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "113 cost."
    assert res["analysis"]["linea_subordinata"]["articolo"] == "24 cost."
    assert res["analysis"]["linea_principale"]["fit"] == "si"


def test_1b_a_name_step_no_is_never_a_candidate(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.administrative(fed=(("24 cost.", "si"), ("113 cost.", "no")))
    cands, _ = L.line_candidates(inp)
    assert _arts(cands) == ["24 cost."]
    pool = next(d for e, d in logs if e == "line_pool")["pool"]
    assert "113 cost." not in _arts(pool)


def test_1b_on_the_penal_case_the_approved_grade_2_offences_join(monkeypatch, logs):
    # 79.19.40.45.1 (part 1): with a stated charge they do not (test_v79_19_40_45_1) -- a penal case with no charge
    # stated, the client accused: the approved grade-2 offences join
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.penal_stated()
    inp.update(frame_charged=[], frame_charge=[])
    cands, _ = L.line_candidates(inp)
    # no charge to put first: «sì» (grade 2: 646, 479 c.p. by place), then «dipende» (483 c.p.), then the settled
    # charge not judged (640 c.p.); never the rito's 380 c.p.p.; 62-bis c.p. not judged: no offence on a penal view
    assert _arts(cands) == ["646 c.p.", "479 c.p.", "483 c.p.", "640 c.p."]


def test_1c_a_pool_of_twelve_takes_eight_slots_the_cut_logged(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.civil()
    extra = [f"{n} c.c." for n in range(1501, 1511)]
    shaped = A.make_input(inp["frame"], [I.norm(a, check="si") for a in extra], [])["norms"]
    inp["norms"] += shaped
    inp["graded"] += [{"article": a, "grade": 2} for a in extra]
    cands, _ = L.line_candidates(inp)
    assert len(cands) == 8
    line = next(d for e, d in logs if e == "line_pool")
    assert line["slots"] == 8 and len(line["pool"]) >= 12
    assert sum(1 for m in line["pool"] if m["slot"]) == 8
    cut = [m for m in line["pool"] if not m["slot"]]
    assert cut and all({"article", "source", "grade", "verdict", "slot"} <= set(m) for m in line["pool"])
    # the order: «sì» before «dipende» before not judged; inside a verdict grade 3 first
    verdicts = [m["verdict"] for m in line["pool"] if m["verdict"] != "no"]
    assert verdicts == sorted(verdicts, key=lambda v: L.VERDICT_ORDER.get(v, 2))
    si = [m for m in line["pool"] if m["verdict"] == "si"]
    assert si[0]["article"] == "1490 c.c." and si[0]["grade"] == 3


def test_1c_the_pool_key_places_a_charge_first_and_no_place_after_a_place():
    places, order = {"1 c.c.": {"rerank": 5}}, {"1 c.c.": 0}
    charged = {"article": "9 c.p.", "charged": True, "charged_at": 0, "verdict": "", "grade": None}
    placed = {"article": "1 c.c.", "verdict": "si", "grade": 2}
    fed_a = {"article": "2 c.c.", "verdict": "si", "grade": 2}
    fed_b = {"article": "3 c.c.", "verdict": "si", "grade": 2}
    fed = {"3 c.c.": 0, "2 c.c.": 1}
    got = sorted([fed_a, placed, fed_b, charged], key=lambda c: L.pool_key(c, places, order, fed))
    assert _arts(got) == ["9 c.p.", "1 c.c.", "3 c.c.", "2 c.c."]


def test_1e_the_others_minus_what_became_a_candidate(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    cands, others = L.line_candidates(I.civil())
    assert not set(_arts(cands)) & set(_arts(others))
    assert "2043 c.c." in _arts(cands)


# --- Part 1a: the fit before the line step ---------------------------------------------------------------------------------

def _row(label, text="Testo sintetico dell'articolo."):
    num, code = flow._parse_label(label)
    return {"_article": (num, code), "s": {"name": num, "plain_text": text, "titolo_articolo": f"Rubrica {num}"},
            "d": {"name": "Codice civile", "id": "doc-cc"}}


SENTS = [{"id": "S1", "text": "Alfa vende a Beta un'auto difettosa.", "certainty": "accertato", "source": "caso"}]


def _feed_state():
    return {"records": {"3001 c.c.": {"grade": 3}, "2001 c.c.": {"grade": 2}}, "sentences": SENTS,
            "general_part_open": [], "rows": [],
            "first_read_search": {"hits": {"vizio": []}, "claims": {"vizio": "auto difettosa"}, "codes": ["c.c."],
                                  "laws": []},
            "applicability": {"judge": "writer", "verdicts": {}, "judgments": []}}


def test_1a_before_line_judges_once_in_order_and_after_line_only_the_same_unit(monkeypatch, vlogged):
    for k in ("LINE_FROM_APPROVED", "FIT_GRADE2", "NAME_STEP_BY_MEANING", "FIT_SAME_UNIT"):
        monkeypatch.setenv(k, "true")
    state = _feed_state()
    rows = [_row(x) for x in ("3001 c.c.", "2001 c.c.", "4001 c.c.", "5001 c.c.")]
    seen = []

    def judge(st, posture, labels, have):
        seen.append(list(labels))
        return {x: {"fit": "si", "state": "verified", "why": "cita_fatti: S1"} for x in labels}

    added = FF.before_line(state, {}, rows, set(), judge=judge,
                           nearest=lambda q, codes, names, n: [("4001", "c.c.")])
    assert seen == [["3001 c.c.", "2001 c.c.", "4001 c.c."]] and added == []
    assert state["fit_feed_before"]["sources"] == {"3001 c.c.": FF.SRC_GRADE3, "2001 c.c.": FF.SRC_GRADE2,
                                                   "4001 c.c.": FF.SRC_NAME}
    verified = {"analysis": {"linea_principale": {"articolo": "4001 c.c."}}}
    monkeypatch.setattr(FF, "same_unit", lambda st, lead, have, *a: ["5001 c.c."])
    FF.after_line(state, verified, {}, rows, set(), judge=judge)
    assert seen[1] == ["5001 c.c."]                    # nothing judged twice, the name step not asked again
    feeds = [d for e, d in vlogged if e == "fit_feed"]
    budgets = [d for e, d in vlogged if e == "fit_budget"]
    assert [d["phase"] for d in feeds] == ["before_line", "after_line"]
    assert [d["phase"] for d in budgets] == ["before_line", "after_line"]
    assert [e for e, _ in vlogged].count("name_step") == 1


def test_1a_the_line_step_reads_the_before_line_verdicts(monkeypatch):
    for k in ("LINE_FROM_APPROVED", "NAME_STEP_BY_MEANING"):
        monkeypatch.setenv(k, "true")
    state = _feed_state()
    rows = [_row("4001 c.c.")]
    FF.before_line(state, {}, rows, set(), judge=lambda st, p, labels, have: {
        x: {"fit": "si", "state": "verified", "why": "cita_fatti: S1"} for x in labels},
        nearest=lambda q, codes, names, n: [("4001", "c.c.")])
    out = {"frame": {}, "norms": [], "frame_charged": []}
    A.fed_input(state, out, flow._restored_rows(state["rows"]) + rows,
                {flow._key(r["_article"]): r for r in rows}, set())
    fed = out["fed"]
    assert _arts(fed) == ["4001 c.c."] and fed[0]["no_record"] and fed[0]["fed_source"] == FF.SRC_NAME
    assert fed[0]["fit_check"] == {"fit": "si", "state": "verified", "cita_fatti": ["S1"], "perche": ""}
    assert L.verdict_of(fed[0]) == "si"


def test_1a_off_after_line_as_before(monkeypatch, vlogged):
    monkeypatch.setenv("FIT_GRADE2", "true")
    state = _feed_state()
    FF.after_line(state, None, {}, [_row("3001 c.c."), _row("2001 c.c.")], set(),
                  judge=lambda st, p, labels, have: {x: {"fit": "si", "state": "verified"} for x in labels})
    feed = next(d for e, d in vlogged if e == "fit_feed")
    assert "phase" not in feed and "phase" not in next(d for e, d in vlogged if e == "fit_budget")


# --- Part 1d: a record for a lead with none --------------------------------------------------------------------------------

def _lead_result(inp, lead="24 cost."):
    cands, _ = L.line_candidates(inp)
    c = next(x for x in cands if x["article"] == lead)
    return {"analysis": L.build_analysis(inp, L._line(c, inp, "perché", A.VERIFIED), None),
            "line_step": {"candidates": cands}}


def test_1d_a_lead_with_no_record_gets_one(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.administrative(fed=(("24 cost.", "si"),))
    result = _lead_result(inp)
    row = {"_article": ("24", "cost."), "s": {"name": "24", "titolo_articolo": "Tutela",
                                              "plain_text": "1. Tutti possono agire in giudizio per la tutela dei "
                                                            "propri diritti. 2. La difesa è diritto inviolabile."},
           "d": {"name": "Costituzione", "id": "doc-cost"}}
    state = {"analysis": {}, "questions": [], "sentences": SENTS, "rows": [flow._compact_row(row)],
             "records": {"29 c.p.a.": {"requisites": [{"id": "R1"}], "procedibilita": []}}}
    linked = []

    def link(records, topics, labels, sents, seconds=30):
        linked.append(labels)
        return {"topics": [{"topic": "t", "requisites": 2, "linked": 2}], "total_ms": 1}

    monkeypatch.setattr("src.rag.issue_records.link", link)
    got = flow.line_records(state, inp, result, started=__import__("time").time())
    assert got and got[0]["built"] and got[0]["read"] and got[0]["role"] == "linea_principale"
    assert linked == [[["24 cost."]]]
    rec = state["records"]["24 cost."]
    assert [q["id"] for q in rec["requisites"]][:1] == ["R2"]        # numbered after the records'
    els = result["analysis"]["elementi"]["24 cost."]
    assert els and all(e["origine"] == L.RECORD_ORIGIN for e in els)
    assert "elementi_non_letti" not in result["analysis"]
    assert any(n["article"] == "24 cost." for n in inp["norms"])
    # the writer's material now holds the line (opinion_writer.material reads the lines that have a record)
    assert "24 cost." in [x for x in OW.line_labels({"analysis": result["analysis"]}) if x in state["records"]]


def test_1d_a_failed_build_keeps_the_role_and_says_the_elements_are_unread(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.administrative(fed=(("24 cost.", "si"),))
    result = _lead_result(inp)
    state = {"rows": [], "records": {}}
    got = flow.line_records(state, inp, result, started=0.0,
                            build=lambda st, label, row, left: (None, "costruzione fallita: Boom"))
    assert got[0]["built"] is False and got[0]["why"] == "costruzione fallita: Boom"
    assert result["analysis"]["linea_principale"]["articolo"] == "24 cost."
    assert result["analysis"]["elementi_non_letti"] == ["24 cost."]
    assert OW.element_lines({"analysis": result["analysis"]}, "24 cost.") == [OW.ELEMENTS_UNREAD_LINE]


def test_1d_off_nothing_built():
    assert flow.line_records({}, {"fed": []}, {"analysis": {}}, 0.0) == []


# --- Part 2: a guessed charge -----------------------------------------------------------------------------------------------

def _guess_inp():
    inp = I.penal_guess()
    alts = A.make_input(inp["frame"], [I.norm("641 c.p.", check="si"), I.norm("643 c.p.", check="si")], [])["norms"]
    for n in alts:
        n.update(no_record=True, fed_source=FF.SRC_CHARGE_ALT)
    inp.update(fed=alts, charge_alternatives=["641 c.p.", "643 c.p."])
    return inp


def test_2a_2b_the_hypothesis_is_a_candidate_not_fixed_its_alternatives_beside_it(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    inp = _guess_inp()
    cands, others = L.line_candidates(inp)
    road = {c["article"]: c["road"] for c in cands}
    assert road["640 c.p."] == L.GUESS_ROAD
    assert road["641 c.p."].startswith("alternativa all'ipotesi") and road["643 c.p."].startswith("alternativa")
    assert "addebito definito" not in road.values()
    fixed = L.fixed_charge(inp, cands)
    assert fixed["article"] == "640 c.p." and fixed["fixed"] is False and fixed["why"] == "guess"
    text = L.human_text(inp, cands, others)
    assert L.NO_CHARGE_NOTE in text and "già fissato" not in text and "Rito penale: la «linea»" not in text


def test_2a_on_a_civil_frame_only_the_road_applies(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    inp = I.civil()
    inp.update(settled_charge="1490 c.c.", settled_charge_rule="read_hypothesis")
    cands, others = L.line_candidates(inp)
    assert next(c for c in cands if c["article"] == "1490 c.c.")["road"] == L.GUESS_ROAD
    assert L.NO_CHARGE_NOTE not in L.human_text(inp, cands, others)


def test_2_with_a_stated_charge_nothing_moves(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    assert _json(I.snapshot(L, I.penal_stated(), logs)) == GOLDEN["penal_stated"]


def test_2b_before_line_reads_the_guess_s_unit_and_judges_its_alternatives(monkeypatch, vlogged):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    state = {"records": {"640 c.p.": {"grade": 3}}, "sentences": SENTS, "rows": [],
             "charge": {"article": "640 c.p.", "rule": "read_hypothesis", "readings": ["640 c.p."]},
             "applicability": {"judge": "writer", "verdicts": {}, "judgments": []}}
    monkeypatch.setattr(FF, "stated_charge", lambda st: [])
    monkeypatch.setattr(A, "penal_frame", lambda frame, label="": True)
    unit = [{"unit": "u1", "level": "CAPO", "unit_name": "Capo II", "name": n, "heading": f"Rubrica {n}"}
            for n in ("640", "641", "643", "646")]
    rows = [_row(x) for x in ("640 c.p.", "641 c.p.", "643 c.p.")]
    for r in rows:
        r["d"] = {"name": "Codice penale", "id": "doc-cp"}
    asked = []

    def call(messages):
        asked.append(messages[0].content)
        return '{"scelte": ["R1", "R2"]}'

    judged = []

    def judge(st, posture, labels, have):
        judged.append(list(labels))
        return {x: {"fit": "si", "state": "verified", "why": ""} for x in labels}

    FF.before_line(state, {}, rows, set(), judge=judge, query=lambda doc, num: unit, call=call)
    assert asked and asked[0].startswith("Sei un avvocato penalista") and "qualificazione" in asked[0]
    assert judged == [["641 c.p.", "643 c.p."]]
    log = next(d for e, d in vlogged if e == "charge_alternatives")
    assert log["guess"] == "640 c.p." and log["chosen"] == ["641 c.p.", "643 c.p."] and log["headings"] == 3
    assert log["verdicts"] == {"641 c.p.": "si", "643 c.p.": "si"} and "seconds" in log
    assert state["fit_feed_before"]["alternatives"] == ["641 c.p.", "643 c.p."]


def test_2b_no_unit_nothing_asked(monkeypatch, vlogged):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    labels, log = FF.charge_alternatives({"sentences": SENTS}, "640 c.p.", {flow._key(("640", "c.p.")): _row(
        "640 c.p.")}, query=lambda doc, num: [], call=lambda m: pytest.fail("no call"))
    assert labels == [] and log["why"] == "nessuna partizione per l'articolo"


def test_2_off_the_guess_takes_the_settled_road_as_on_44(logs):
    inp = I.penal_guess()
    cands, _ = L.line_candidates(inp)
    assert next(c for c in cands if c["article"] == "640 c.p.")["road"] == "addebito definito"
    assert L.fixed_charge(inp, cands)["why"] == "hypothesis"


# --- Part 3: the fallback ---------------------------------------------------------------------------------------------------

def _three(monkeypatch):
    """Two grade-3 records (1490 not judged, 1492 «dipende») before a grade-2 «sì» the claim brings (1494 c.c.)."""
    inp = I.civil()
    for n in inp["norms"]:
        n.pop("fit_check", None)
        n["fit"] = ""
    inp["norms"] += A.make_input(inp["frame"], [I.norm("1494 c.c.")], [])["norms"]
    inp["graded"].append({"article": "1494 c.c.", "grade": 2})
    inp["institution_claim"] = {"articles": ["1492 c.c.", "1494 c.c."]}
    by = {n["article"]: n for n in inp["norms"]}
    by["1492 c.c."]["fit_check"] = {"fit": "dipende", "state": "verified", "cita_fatti": [], "perche": ""}
    by["1494 c.c."]["fit_check"] = {"fit": "si", "state": "verified", "cita_fatti": [], "perche": ""}
    return inp


def test_3_two_invalid_replies_a_si_in_third_place_leads(monkeypatch, logs):
    monkeypatch.setenv("LINE_FALLBACK_APPROVED", "true")
    inp = _three(monkeypatch)
    cands, _ = L.line_candidates(inp)
    si = [c for c in cands if c["fit"] == "si"]
    assert si and cands.index(si[0]) >= 2
    bad = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}, {"id": "C2", "ruolo": "linea", "perché": "y"}])
    call, seen = _replies(bad, bad)
    res = L.analyse(inp, call=call)
    assert len(seen) == 2 and res["line_step"]["fallback"]
    assert res["analysis"]["linea_principale"]["articolo"] == si[0]["article"]
    assert res["line_step"]["fallback_by"] == "si"
    assert next(d for e, d in logs if e == "line_step")["fallback_by"] == "si"
    retry = seen[1][-1].content
    assert "Possono essere la «linea»:" in retry and "C1 (art." in retry


def test_3_the_refused_one_is_named_and_left_out_of_the_allowed(monkeypatch):
    allowed = L.allowed_lead([{"id": "C1", "article": "1 c.c."}, {"id": "C2", "article": "2 c.c.", "fit_no": True},
                              {"id": "C3", "article": "3 c.c."}], False, refused=["C1"])
    assert _arts(allowed) == ["3 c.c."]
    note = L.allowed_note(allowed, "C1")
    assert note == "Possono essere la «linea»: C3 (art. 3 c.c.). C1 può essere solo «subordinata» o «esclusa»."
    assert L.approved_fallback([{"id": "C1", "fit": ""}, {"id": "C2", "fit": "dipende"}])[1] == "dipende"
    assert L.approved_fallback([{"id": "C1", "fit": ""}])[1] == "candidato_1"


def test_3_off_the_fallback_as_on_44(monkeypatch, logs):
    inp = _three(monkeypatch)
    bad = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}, {"id": "C2", "ruolo": "linea", "perché": "y"}])
    call, seen = _replies(bad, bad)
    res = L.analyse(inp, call=call)
    assert "fallback_by" not in res["line_step"] and "Possono essere" not in seen[1][-1].content
    assert res["analysis"]["linea_principale"]["articolo"] == L.line_candidates(inp)[0][0]["article"]


# --- Part 4: diagnostics -----------------------------------------------------------------------------------------------------

def test_4a_the_listed_lines_are_written_uncut_the_rest_cut(capsys):
    long = ["x" * 60, "y" * 60]
    verbose_logger._emit("line_pool", {"pool": long})
    verbose_logger._emit("line_step", {"roles": long, "calls": long})
    verbose_logger._emit("fit_feed", {"verdicts": {"a" * 70: "si", "b" * 70: "no"}, "judged": long})
    verbose_logger._emit("line_candidates", {"candidates": long})
    verbose_logger._emit("same_unit", {"chosen": long})
    out = capsys.readouterr().out.splitlines()
    assert "y" * 60 in out[0]
    assert "y" * 60 in out[1].split("calls=")[0] and len(out[1].split("calls=")[1]) <= 100
    assert "b" * 70 in out[2] and len(out[2].split("judged=")[1]) <= 100
    assert "y" * 60 in out[3]
    assert len(out[4].split("chosen=")[1]) <= 100


def test_4b_rulings_filters_sums_every_filter():
    log = {"articles": {"1490 c.c.": {"filters": {**{f: 0 for f in R.FILTERS}, "no_principle": 2, "off_element": 1},
                                      "with_sentences": 3},
                        "1492 c.c.": {"filters": {**{f: 0 for f in R.FILTERS}, "no_principle": 1, "rubrica": 4},
                                      "with_sentences": 1}}}
    got = R.filter_sums(log, [{"candidates": ["a"]}, {"candidates": []}, {}])
    assert set(R.FILTERS) <= set(got)
    assert (got["no_principle"], got["off_element"], got["rubrica"], got["with_sentences"]) == (3, 1, 4, 4)
    assert (got["shortlisted"], got["shortlisted_no_sentence"], got["articles"]) == (3, 2, 2)


# --- Part 5: smoke_corpus.py line ----------------------------------------------------------------------------------------

def test_5_line_stops_at_the_line_step_and_prints_the_pool(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Alfa ha venduto a Beta un'auto difettosa.", encoding="utf-8")
    after = []

    def fake_step(state):
        verbose_logger.vlog("fit_feed", {"phase": "before_line", "judged": ["1490 c.c."], "by_source": {"grado_3": 1},
                                         "seconds": 0.1, "verdicts": {"1490 c.c.": "si"}})
        verbose_logger.vlog("line_pool", {"slots": 8, "pool": [{"article": "1490 c.c.", "slot": True}]})
        state["analysis_step"] = {"line_step": {"roles": [{"id": "C1", "article": "1490 c.c.", "ruolo": "linea",
                                                           "perche": "x"}], "fallback": False}}
        return {"analysis": {"linea_principale": {"articolo": "1490 c.c."}}}

    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        state = {"posture": {"rito": "civile"}, "records": {}}
        flow.analysis_step_run(state)
        after.append("writer ran")              # never reached

    args = SC.argparse.Namespace(case=str(case), compare=False)
    assert SC.cmd_line(args, run_flow=fake_flow) == 0
    assert after == []
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["frame"]["rito"] == "civile"
    assert lines[1]["before_line"]["judged"] == 1
    assert lines[2]["line_pool"] == [{"article": "1490 c.c.", "slot": True}]
    assert lines[3]["roles"][0]["ruolo"] == "linea"
    assert lines[4] == {"lead": "1490 c.c.", "reached": True}
    assert flow.analysis_step_run is fake_step          # restored after the run


def test_5_line_not_reached_said_exit_0(tmp_path, capsys):
    # 79.19.40.45.1 (part 2): non-zero only on an exception -- a run that ends before the step says so
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Una domanda generica.", encoding="utf-8")
    args = SC.argparse.Namespace(case=str(case), compare=False)
    assert SC.cmd_line(args, run_flow=lambda text: None) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"lead": "", "reached": False,
                                                                    "why": "passo della linea non raggiunto"}


def test_5_the_store_is_read_never_written_in_a_line_run(monkeypatch):
    from src.rag import reading_store as RS
    entry = type("E", (), {"key": "k1"})()
    seen = []
    monkeypatch.setattr(RS, "active", lambda: entry)
    monkeypatch.setattr(RS, "_bind", lambda e: None)
    monkeypatch.setattr(RS, "_log", lambda event, data: seen.append(data))
    with RS.no_write():
        assert RS.finish() is None
    assert seen == [{"result": "not_saved", "key": "k1", "why": "read-only run"}]
    assert RS._NO_WRITE.get() is False


def test_5_compare_reads_the_switches_off_in_process_only(monkeypatch):
    import smoke_corpus as SC
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    monkeypatch.setenv("LINE_FALLBACK_APPROVED", "true")
    seen = []

    def step(state):
        seen.append((FF.line_from_approved(), FF.charge_guess_open(), L.fallback_approved(), FF.before_line_on()))
        return {"analysis": {"linea_principale": {"articolo": "1490 c.c."}}}

    monkeypatch.setattr(flow, "analysis_step_run", step)
    assert SC.lead_all_off({"records": {}}) == "1490 c.c."
    assert seen == [(False, False, False, False)]
    # 79.19.40.46 (part 4): the script reads 79.19.40.46's three switches too
    assert {"LINE_FROM_APPROVED": True, "CHARGE_GUESS_OPEN": False, "LINE_FALLBACK_APPROVED": True}.items() <= \
        SC.switches().items()
    assert os.environ["LINE_FROM_APPROVED"] == "true"


# --- Part 1, through the flow: analysis_step_run -----------------------------------------------------------------------

def test_1_through_the_flow_a_fed_si_leads_gets_its_record_and_reaches_the_writer(monkeypatch):
    from src.rag import issue_records
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")

    def row(label, text):
        num, code = flow._parse_label(label)
        return flow._compact_row({"_article": (num, code), "s": {"name": num, "plain_text": text,
                                                                 "titolo_articolo": f"Rubrica {num}"},
                                  "d": {"name": "Testo sintetico", "id": "doc-x"}})

    sents = [{"id": "S1", "text": "Gamma S.r.l. ha ricevuto un diniego.", "certainty": "accertato", "source": "caso"}]
    state = {"analysis": {}, "questions": [], "text": sents[0]["text"], "sentences": sents,
             "records": {"29 c.p.a.": {"article": "29 c.p.a.", "grade": 3, "rubrica": "Azione di annullamento",
                                       "kept": ["procedura del rito: amministrativo"], "requisites": [],
                                       "dropped": None}},
             "rows": [row("29 c.p.a.", "1. L'azione di annullamento si propone nel termine."),
                      row("24 cost.", "1. Tutti possono agire in giudizio per la tutela dei propri diritti.")],
             "applicability": {"judge": "writer", "judgments": [],
                               "verdicts": {"24 cost.": {"fit": "si", "state": "verified", "why": "cita_fatti: S1"}}},
             "fit_feed_before": {"sources": {"24 cost.": FF.SRC_NAME}, "judged": ["24 cost."], "alternatives": []},
             "posture": {"family": "amministrativo"}}
    asked = []

    def call(messages, kwargs):
        asked.append(messages[-1].content)
        return json.dumps([{"id": "C1", "ruolo": "linea", "perché": "La tutela del diritto di agire."}])

    monkeypatch.setattr(A, "_default_call", call)
    monkeypatch.setattr(issue_records, "link", lambda records, topics, labels, sents, seconds=30: {
        "topics": [{"topic": "t", "requisites": 1, "linked": 1}], "total_ms": 1})
    v = flow.analysis_step_run(state)
    assert "29 c.p.a." not in asked[0] and "[C1] art. 24 cost." in asked[0]
    assert v["analysis"]["linea_principale"]["articolo"] == "24 cost."
    assert state["records"]["24 cost."]["requisites"] and v["analysis"]["elementi"]["24 cost."]
    assert OW.material(state, v)["lines"] == ["24 cost."]
