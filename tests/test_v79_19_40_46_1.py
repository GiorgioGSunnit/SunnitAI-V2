"""79.19.40.46.1 -- three repairs to 79.19.40.46 and the line step's reserve (question 1). Part 1: the ambito a
by-numbers fit never carries, asked in a call of REMEDY_BY_FUNCTION's own. Part 2: «accertato» needs the elements and
the fit's verified «sì» to agree. Part 3: one «da provare» candidate left is the qualification. Question 1: the passes
of .46 no longer eat the line step's reserve. Synthetic fixtures only: invented names (Alfa, Beta, Gamma S.r.l.),
invented facts, no real matter, no model, no graph."""

import functools
import json
import os
import sys
import time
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

import line45_inputs as I  # noqa: E402
import test_v79_19_40_46 as T46  # noqa: E402
from src.rag import analysis_step as A  # noqa: E402
from src.rag import applicability as AP  # noqa: E402
from src.rag import established as E  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

SILENCE = ("Decorsi i termini per la conclusione del procedimento amministrativo, chi vi ha interesse può chiedere "
           "l'accertamento dell'obbligo dell'amministrazione di provvedere.")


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


def _arts(entries):
    return [e["article"] for e in entries]


# --- Part 1: the ambito -------------------------------------------------------------------------------------------------------

def _judge_with(ambiti):
    """The fit's judge as before_line keeps it: a verified «sì» on each label, the judgment's ambito as given."""
    def judge(st, posture, labels, have):
        st["fit_judgments_last"] = [{"article": x, "fit": "si", "ambito": ambiti.get(x)} for x in labels]
        return {x: {"fit": "si", "state": "verified", "why": "cita_fatti: S2"} for x in labels}
    return judge


def _one_record(monkeypatch):
    state, inp, rows = T46._silence(monkeypatch)
    state["distinction_notes"] = {"candidates": [], "not_candidates": {}}
    inp["distinction"] = {"block": "", "articles": [], "ids": []}
    return state, inp, rows


def test_1_the_fit_s_ambito_makes_a_remedy_no_call(monkeypatch, vlogged):
    state, inp, rows = _one_record(monkeypatch)
    got = E.by_function(state, inp, rows=rows, judge=_judge_with({"31 c.p.a.": "rimedio"}),
                        call=lambda m: '{"condotta": "silenzio", "frasi": ["S2"]}',
                        ambito_ask=lambda m: pytest.fail("the fit gave the ambito: no call"))
    assert got["remedies"] == ["31 c.p.a."] and got["no_ambito"] == []
    assert got["judged"][0]["ambito"] == "rimedio" and got["judged"][0]["ambito_from"] == "giudizio"
    assert "ambito_call" not in got


def test_1_the_ambito_missing_asked_in_a_call_of_its_own(monkeypatch, vlogged):
    state, inp, rows = _one_record(monkeypatch)
    asked = []

    def ask(messages):
        asked.append(messages)
        return json.dumps({"ambiti": [{"articolo": "31 c.p.a.", "ambito": "rimedio"}]})
    got = E.by_function(state, inp, rows=rows, judge=_judge_with({}), call=lambda m: '{"condotta": "altro"}',
                        ambito_ask=ask)
    assert len(asked) == 1 and asked[0][0].content == E.AMBITO_SYSTEM and "art. 31 c.p.a." in asked[0][1].content
    assert got["remedies"] == ["31 c.p.a."]
    assert got["judged"][0]["ambito"] == "rimedio" and got["judged"][0]["ambito_from"] == "chiamata"
    assert got["ambito_call"]["asked"] == ["31 c.p.a."] and got["no_ambito"] == []


def test_1_the_ambito_still_missing_no_ambito_not_a_remedy(monkeypatch, vlogged):
    state, inp, rows = _one_record(monkeypatch)
    for reply in ('{"ambiti": [{"articolo": "31 c.p.a.", "ambito": "azione"}]}', "non è JSON",
                  '{"ambiti": [{"articolo": "99 c.p.a.", "ambito": "rimedio"}]}'):
        st, inp_, _ = _one_record(monkeypatch)
        got = E.by_function(st, inp_, rows=rows, judge=_judge_with({}), call=lambda m: '{"condotta": "altro"}',
                            ambito_ask=lambda m, r=reply: r)
        assert got["no_ambito"] == ["31 c.p.a."] and got["remedies"] == [] and got["procedura"] == ["31 c.p.a."]
        assert st["records"]["31 c.p.a."].get("by_function") is None
    line = next(d for e, d in vlogged if e == "remedy_by_function")
    assert "no_ambito" in line and "ambito_call" in line


def test_1_the_by_numbers_fit_carries_no_ambito_its_format_unchanged(monkeypatch, vlogged):
    """The cause: FIT_BY_NUMBERS's reply has no ambito (BY_NUMBERS_SYSTEM does not ask, numbers_item does not read it)
    -- the real judge on a by-numbers reply that even writes one: verified «sì», ambito None; the pass asks it."""
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    state, inp, rows = _one_record(monkeypatch)
    row = {"_article": ("31", "c.p.a."), "s": {"titolo_articolo": "Azione avverso il silenzio", "plain_text": SILENCE},
           "d": {"name": "Codice sintetico"}}
    pid = AP.article_ids("31 c.p.a.", SILENCE)[0]["id"]
    seen = []

    def fit_call(messages, kwargs):
        seen.append(messages)
        return json.dumps({"giudizi": [{"articolo": "31 c.p.a.", "giudizio": "si", "frasi": ["S2"], "periodi": [pid],
                                        "domanda": "", "motivo": "Il Comune tace.", "ambito": "rimedio"}]})
    monkeypatch.setattr(AP, "judge", functools.partial(AP.judge, call=fit_call))
    got = E.by_function(state, inp, rows=[row], call=lambda m: '{"condotta": "silenzio", "frasi": ["S2"]}',
                        ambito_ask=lambda m: json.dumps({"ambiti": [{"articolo": "31 c.p.a.", "ambito": "rimedio"}]}))
    assert seen[0][0].content.startswith(AP.BY_NUMBERS_SYSTEM[:60]) and "ambito" not in AP.BY_NUMBERS_SYSTEM
    assert got["judged"][0]["state"] == "verified" and got["judged"][0]["ambito_from"] == "chiamata"
    assert got["remedies"] == ["31 c.p.a."]


def test_1_switch_off_no_ambito_call(monkeypatch, vlogged):
    state, inp, rows = _one_record(monkeypatch)
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "false")
    got = E.by_function(state, inp, rows=rows, judge=lambda *a: pytest.fail("not judged"),
                        ambito_ask=lambda m: pytest.fail("no call"))
    assert got["judged"] == [] and got["remedies"] == []


# --- Part 2: the elements and the fit agree -----------------------------------------------------------------------------------

def _proven(*ids):
    return {"grade": 3, "linked": "fp", "verdict": "applicabile", "requisites": [
        {"id": i, "kind": "requisito", "comma": 1, "text": f"elemento {i}", "status": "provato", "supporting": ["S1"],
         "contradicting": []} for i in ids]}


@pytest.mark.parametrize("verdict, cls, by", [
    ({"fit": "no", "state": "verified", "why": "il fatto non rientra"}, "escluso", "giudizio no"),
    ({"fit": "si", "state": "verified"}, "accertato", "elementi e giudizio"),
    ({"fit": "si", "state": "verified_weak"}, "accertato", "elementi e giudizio"),
    ({}, "da provare", "elementi"),
    ({"fit": "dipende", "state": "verified"}, "da provare", "elementi"),
    ({"fit": "si", "state": "unverified"}, "da provare", "elementi"),
    ({"fit": "no", "state": "verified_weak"}, "da provare", "elementi")])
def test_2_all_proven_the_class_by_the_fit(verdict, cls, by):
    got = E.element_class(_proven("R1", "R2"), {"S1"}, verdict)
    assert (got["class"], got["class_by"]) == (cls, by)
    assert got["fit"] == verdict.get("fit", "") and got["fit_state"] == verdict.get("state", "")
    if cls == "escluso":
        assert got["reason"] == "il fatto non rientra"


def test_2_a_verified_no_never_the_linea(monkeypatch, logs, vlogged):
    """Two requisites proven on one sentence and the fit's verified «no»: «escluso», out of the step; the article
    with the fit's «sì» leads."""
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    monkeypatch.setattr(flow, "_restored_rows", lambda rows: [])
    inp = I.penal_guess()
    state = {"sentences": I.FACTS, "rows": [], "records": {"640 c.p.": _proven("R1", "R2"), "483 c.p.": _proven("R3")},
             "applicability": {"verdicts": {"640 c.p.": {"fit": "no", "state": "verified", "why": "nessun inganno"},
                                            "483 c.p.": {"fit": "si", "state": "verified"}}}}
    tests = E.elements_test(state, [inp], link=lambda *a, **k: pytest.fail("all linked"))
    assert tests["640 c.p."]["class"] == "escluso" and tests["640 c.p."]["class_by"] == "giudizio no"
    assert tests["483 c.p."]["class"] == "accertato"
    line = next(d for e, d in vlogged if e == "elements_test")
    assert {"fit", "fit_state", "class_by"} <= set(line["candidates"][0])
    call, _ = T46._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"]["linea_principale"]["articolo"] == "483 c.p."
    assert "640 c.p." not in _arts(res["line_step"]["candidates"]) + _arts(res["line_step"]["roles"])


# --- Part 3: when the qualification is open --------------------------------------------------------------------------------------

def _pending(article, text, question=""):
    return {"class": "da provare", "requisites": [{"id": "R1", "text": text, "missing": True, "question": question}]}


def test_3_one_da_provare_is_the_qualification_one_line(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = T46._three_offences()
    inp["elements_test"] = {"640 c.p.": _pending("640 c.p.", "artifici o raggiri", "Che cosa disse Alfa?"),
                            "629 c.p.": {"class": "escluso", "reason": "r"}, "483 c.p.": {"class": "escluso"}}
    call, seen = T46._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1                                            # the step called as built
    q = res["analysis"]["qualification"]
    assert q == {"status": "da provare", "article": "640 c.p.", "element": {"id": "R1", "text": "artifici o raggiri"},
                 "question": "Che cosa disse Alfa?"}
    out = RC.render({"qualification": q})
    assert out.strip() == "Qualificazione: art. 640 c.p. — da provare: artifici o raggiri." or \
        "Qualificazione: art. 640 c.p. — da provare: artifici o raggiri." in out
    assert "Qualificazione da chiarire" not in out and "**" not in out.split("Qualificazione: art.")[0][-4:]


def test_3_two_da_provare_the_block(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = T46._three_offences()
    inp["elements_test"] = {"640 c.p.": _pending("640 c.p.", "artifici o raggiri"),
                            "629 c.p.": _pending("629 c.p.", "violenza o minaccia"), "483 c.p.": {"class": "escluso"}}
    call, seen = T46._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    q = res["analysis"]["qualification"]
    assert q["status"] == "aperta" and len(q["candidates"]) == 2 and len(seen) == 1
    assert "**Qualificazione da chiarire**" in RC.render({"qualification": q})


def test_3_none_left_neither_line_nor_block(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    inp = T46._three_offences()
    inp["elements_test"] = {"640 c.p.": {"class": "non provato"}, "629 c.p.": {"class": "escluso"},
                            "483 c.p.": {"class": "escluso"}}
    res = L.analyse(inp, call=lambda m, k: pytest.fail("no candidate: no call"))
    assert res["status"] == A.NO_INPUT and "qualification" not in res["line_step"]["elements_plan"]
    assert E.qualification_block({"qualification": {}}) is None and RC.render({}) == ""


def test_3_established_one_line_no_title():
    title, body = E.qualification_block({"qualification": {"status": "accertata", "article": "629 c.p."}})
    assert title == "" and body == "Qualificazione: art. 629 c.p. — elementi accertati sui fatti."


# --- question 1: a fixed lead keeps the other roles ------------------------------------------------------------------------------

def _two_charged():
    inp = I.penal_stated()
    inp["frame_charged"] = inp["frame_charge"] = ["640 c.p.", "483 c.p."]
    return inp


def test_q1_a_stated_charge_of_two_the_second_subordinata(monkeypatch, logs):
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    monkeypatch.setenv("STATED_ONLY", "true")
    inp = _two_charged()
    inp["elements_test"] = {"640 c.p.": {"class": "da provare"}, "483 c.p.": {"class": "accertato"}}
    call, _ = T46._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "a"},
                                       {"id": "C2", "ruolo": "subordinata", "perché": "b"}]))
    res = L.analyse(inp, call=call)
    roles = [(r["article"], r["ruolo"]) for r in res["line_step"]["roles"]]
    assert roles == [("640 c.p.", "linea"), ("483 c.p.", "subordinata")] and not res["line_step"].get("fallback")


def test_q1_the_passes_before_the_step_no_longer_eat_its_reserve(monkeypatch, logs):
    """The cause of the empty roles: the line step's reserve counted from analysis_step_run's start -- .46's passes
    (the conduct, the remedies' judging, the element links) spent it and the step's call had no time (status
    «timeout», no retry, the fallback with no roles). Now the step's clock starts after them."""
    monkeypatch.setenv("LINE_BY_ELEMENTS", "true")
    monkeypatch.setenv("REMEDY_BY_FUNCTION", "true")
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    monkeypatch.setattr(L, "reserve_s", lambda: 0.3)
    inp = _two_charged()
    monkeypatch.setattr(A, "inputs", lambda st: inp)
    monkeypatch.setattr(A, "civil_input", lambda i, m: None)
    from src.rag import distinction_notes
    monkeypatch.setattr(distinction_notes, "apply", lambda st, i: None)
    monkeypatch.setattr(E, "by_function", lambda st, i, started=None: time.sleep(0.2))

    def slow_test(st, inps, started=None):
        time.sleep(0.2)
        inp["elements_test"] = {"640 c.p.": {"class": "accertato"}, "483 c.p.": {"class": "da provare"}}
    monkeypatch.setattr(E, "elements_test", slow_test)
    reply = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "a"}, {"id": "C2", "ruolo": "subordinata",
                                                                       "perché": "b"}])
    monkeypatch.setattr(A, "run", lambda st, inp=None, started=None: L.analyse(inp, call=lambda m, k: reply,
                                                                               started=started))
    restored = []
    monkeypatch.setattr(flow, "_log", lambda event, data, *a: restored.append(data) if event ==
                        "line_step_reserve_restored" else None)
    state = {"posture": {}, "records": {}}
    flow.analysis_step_run(state)
    trace = state["analysis_step"]["line_step"]
    assert restored and restored[0]["seconds"] >= 0.4
    assert not trace.get("fallback") and state["analysis_step"]["status"] == "ok"
    assert [(r["article"], r["ruolo"]) for r in trace["roles"]] == [("640 c.p.", "linea"), ("483 c.p.", "subordinata")]


# --- Part 4: the ruling's passage chosen by sentence number ---------------------------------------------------------------------

import passage46_inputs as PI  # noqa: E402
from src.rag import rulings  # noqa: E402

GOLDEN_RULINGS = json.loads((HERE / "fixtures" / "rulings_build_46.json").read_text(encoding="utf-8"))


@pytest.fixture
def rlog(monkeypatch):
    seen = []
    monkeypatch.setattr(rulings, "_log", lambda event, data, ms=None: seen.append((event, data)))
    return seen


def _by_numbers(reply_of):
    """A passage call: reply_of(numbered sentences of D1..Dn, messages) -> the reply dict; every call kept."""
    seen = []

    def call(messages, max_tokens):
        seen.append(messages)
        return reply_of(messages)
    return call, seen


def _p_of(sentence, text=PI.TEXT):
    numbered = rulings.numbered_sentences(text, "640 c.p.")
    return f"P{numbered.index(sentence) + 1}"


def test_4_the_principle_rule_verb_drops_is_numbered_picked_and_quoted_word_for_word(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    pid = _p_of(PI.PRINCIPLE)
    call, seen = _by_numbers(lambda m: {"D1": {"frase": pid, "elemento": "R1", "perche": "La Corte lo afferma."}})
    record = rulings.build(PI.ctx(), PI.ROWS, PI.one_ruling(), call=call)
    assert len(seen) == 1 and seen[0][0].content == rulings.PASSAGE_SYSTEM
    human = seen[0][1].content
    assert f"[{pid}] {PI.PRINCIPLE}" in human and "art. 640 c.p. — Truffa" in human and "[R1] artifici o raggiri" in human
    assert "Alfa risponde di truffa?" in human and "S2 (allegato) Alfa non ha detto" in human
    assert record["kept"][0]["passage"] == PI.PRINCIPLE and record["kept"][0]["element_id"] == "R1"
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert {k: numbers[k] for k in ("articles", "rulings", "picked", "null", "bad_id", "calls", "split_calls")} == \
        {"articles": 1, "rulings": 1, "picked": 1, "null": 0, "bad_id": 0, "calls": 1, "split_calls": 0}
    assert numbers["sentences_shown"] == len(rulings.numbered_sentences(PI.TEXT, "640 c.p."))
    filters = next(d for e, d in rlog if e == "rulings_filters")
    assert filters["rule_verb"] == 0 and filters["procedural"] == 0 and filters["no_principle"] == 0
    assert filters["off_element"] == 0 and filters["damaged"] == 1 and filters["shortlisted_no_sentence"] == 0
    # the same input on .46: the principle never reached the model
    assert GOLDEN_RULINGS["one_ruling"]["rulings_filters"]["rule_verb"] >= 1
    assert GOLDEN_RULINGS["one_ruling"]["record"]["kept"][0]["passage"] == ""


def test_4_an_unknown_id_no_passage_bad_id(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    for frase in ("P99", "D1.P2", "il silenzio del venditore"):
        rlog.clear()
        call, _ = _by_numbers(lambda m, f=frase: {"D1": {"frase": f, "elemento": "R1", "perche": "x"}})
        record = rulings.build(PI.ctx(), PI.ROWS, PI.one_ruling(), call=call)
        assert record["kept"][0]["passage"] == ""
        numbers = next(d for e, d in rlog if e == "passage_by_numbers")
        assert numbers["bad_id"] == 1 and numbers["picked"] == 0


def test_4_frase_null_no_passage_null(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    call, _ = _by_numbers(lambda m: {"D1": {"frase": None, "elemento": None, "perche": "Nessun principio."}})
    record = rulings.build(PI.ctx(), PI.ROWS, PI.one_ruling(), call=call)
    assert record["kept"][0]["passage"] == ""
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert numbers["null"] == 1 and numbers["bad_id"] == 0


def test_4_a_damaged_sentence_is_not_numbered():
    numbered = rulings.numbered_sentences(PI.TEXT, "640 c.p.")
    assert PI.DAMAGED not in numbered and PI.PRINCIPLE in numbered
    assert any("Con il primo motivo" in s for s in numbered)        # a party's ground is numbered: the model decides


def test_4_the_window_around_the_sentence_naming_the_article(monkeypatch):
    monkeypatch.setenv("PASSAGE_SENTENCES_MAX", "3")
    text = PI.LONG + " Ai sensi dell'art. 640 c.p. il raggiro può consistere anche nel silenzio serbato. " + PI.LONG
    numbered = rulings.numbered_sentences(text, "640 c.p.")
    assert len(numbered) == 3 and any("art. 640 c.p." in s for s in numbered)


def test_4_six_rulings_too_long_for_one_call_two_calls_no_sentence_cut(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    one = rulings.numbered_sentences(PI.TEXT + " " + PI.LONG, "640 c.p.")
    per_ruling = rulings._tokens(len(rulings.passage_ruling_part(1, {"numbered": one, "estremi": "x" * 40}))) + \
        rulings.PASSAGE_REPLY_TOKENS
    fixed = rulings._tokens(len(rulings.PASSAGE_SYSTEM) + 1200)
    monkeypatch.setattr(rulings, "passage_budget_tokens", lambda: fixed + 4 * per_ruling)
    call, seen = _by_numbers(lambda m: {f"D{k}": {"frase": "P1", "elemento": "R1", "perche": "x"} for k in range(1, 7)})
    record = rulings.build(PI.ctx(), PI.ROWS, PI.six_long(), call=call)
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert numbers["rulings"] == 6 and numbers["calls"] == 2 and numbers["split_calls"] == 1 and len(seen) == 2
    shown = "\n".join(m[1].content for m in seen)
    assert shown.count("PRONUNCIA [D") == 6
    for s in one:
        assert shown.count(f"] {s}") >= 6          # every sentence whole, in every ruling
    assert all(len(m[1].content) // rulings.PASSAGE_CHARS_PER_TOKEN <= fixed + 4 * per_ruling for m in seen)
    assert record["kept"]


def test_4_switch_off_the_golden_of_46(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "false")
    for name, sess in (("one_ruling", PI.one_ruling), ("six_long", PI.six_long)):
        rlog.clear()
        record = rulings.build(PI.ctx(), PI.ROWS, sess(), call=PI.golden_link)
        record["log"]["link_call"].pop("seconds", None)
        got = json.loads(json.dumps({"record": record, "rulings_filters": next(d for e, d in rlog
                                                                             if e == "rulings_filters")},
                                    ensure_ascii=False, default=str, sort_keys=True))
        assert got == GOLDEN_RULINGS[name], name
        assert not any(e == "passage_by_numbers" for e, _ in rlog)


def test_4_the_switch_s_ctx_only_with_it_on(monkeypatch):
    state = {"sentences": [{"id": "S1", "text": "Alfa ha venduto.", "certainty": "accertato", "source": "caso"},
                           {"id": "S9", "text": "Assunto.", "certainty": "assunto", "source": "sistema"}],
             "intake": {"questions": ["Alfa risponde?"]}}
    ctx = {}
    flow.passage_ctx(ctx, state)
    assert ctx == {}
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    flow.passage_ctx(ctx, state)
    assert [s["id"] for s in ctx["sentences"]] == ["S1"] and ctx["asked"] == ["Alfa risponde?"]
