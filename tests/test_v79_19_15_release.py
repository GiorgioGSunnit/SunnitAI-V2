"""v79.19.15 (release), on d091ce4: the fit leaves the procedure out on the writer's path (the guards themselves are in
tests/test_v79_19_15_ab.py), the case frame's one retry and its field-by-field fallback, the fit's material bounded per
call, the writer's actual size and call time, the recall's new fields. Synthetic fixtures only (invented names and
facts, archive names); no model, no database.
"""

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

from src.rag import (applicability as AP, case_frame as cf, interactive_flow as flow, intake,  # noqa: E402
                     opinion_writer as O)
import test_v79_19_15_ab as AB  # noqa: E402


# --- the fit guards: the procedure not judged on the writer's path ------------------------------------------------------

ART_464 = ("L'imputato può chiedere la sospensione del procedimento con messa alla prova nei reati puniti con la sola "
           "pena edittale pecuniaria o con la pena edittale detentiva non superiore nel massimo a quattro anni.")


def _fit(monkeypatch, writer):
    if writer:
        monkeypatch.setenv("OPINION_WRITER", "true")
    else:
        monkeypatch.delenv("OPINION_WRITER", raising=False)
    seen = []
    reply = {"giudizi": [AB._item(cita_fatti=["S2"])]}
    real = AP.judge

    def judge(norms, facts, role="", **k):
        seen.append([n["article"] for n in norms])
        return real(norms, facts, role, call=lambda messages, kwargs: json.dumps(reply),
                    frame_context=k.get("frame_context", ""), case_text=k.get("case_text", ""))
    monkeypatch.setattr(AP, "judge", judge)
    monkeypatch.setattr(flow, "case_sentences", lambda state: AB.FACTS)
    state = {"records": {"640 c.p.": AB._rec(2), "464-bis c.p.p.": AB._rec(2)},
             "topics": [{"title": "Truffa", "articles": ["640 c.p.", "464-bis c.p.p."]}]}
    rows = [{"_article": ("640", "c.p."), "s": {"plain_text": AB.ART_640, "titolo_articolo": "Truffa"}},
            {"_article": ("464-bis", "c.p.p."), "s": {"plain_text": ART_464, "titolo_articolo": "Messa alla prova"}}]
    flow.applicability_fit(state, {"role": "imputato"}, rows, set())
    return state, seen


def test_with_the_writer_on_the_fit_never_judges_a_procedure_article(monkeypatch):
    state, seen = _fit(monkeypatch, writer=True)
    assert seen == [["640 c.p."]]
    assert state["applicability"]["not_judged"] == ["464-bis c.p.p."]
    assert state["block_counters"]["fit_procedure_not_judged"] == 1
    assert "464-bis c.p.p." not in state["applicability"]["verdicts"]


def test_the_page_path_judges_as_before(monkeypatch):
    state, seen = _fit(monkeypatch, writer=False)
    assert seen == [["640 c.p.", "464-bis c.p.p."]]


# --- the case frame: one retry, 30 s in all, the fallback field by field -------------------------------------------------

CONDO = ("Assisto Carla Neri, condomina di un edificio di via dei Mille a Pavia. L'assemblea del 3 marzo ha approvato "
         "lavori straordinari al tetto per 120.000 euro con il voto di un terzo dei millesimi. Carla Neri ha votato contro. "
         "Posso impugnare la delibera, entro quale termine e davanti a chi?")


def _reply():
    return {"parti": [{"nome": "Carla Neri", "ruolo_nel_fatto": "condomina", "lato": "cliente"}],
            "quesiti": ["Posso impugnare la delibera, entro quale termine e davanti a chi?"]}


def test_a_late_first_call_is_asked_once_more_and_the_first_back_is_read(monkeypatch):
    monkeypatch.setitem(cf.config(), "deadline_s", 0.2)
    monkeypatch.setitem(cf.config(), "deadline_total_s", 2.0)
    calls = []

    def slow_then_fast(messages, kwargs):
        calls.append(time.time())
        if len(calls) == 1:
            time.sleep(1.5)
        return json.dumps(_reply())
    t0 = time.time()
    res = cf.read(CONDO, call=slow_then_fast)
    # 79.19.40.18 (part 1): a fixed rule, not arrival -- the first call's reply, back (1.5 s) within the 2 s in all
    assert 1.4 < time.time() - t0 < 1.9
    assert res["status"] == cf.OK and res["attempts"] == 2 and res["counters"]["frame_retried"] == 1
    assert res["counters"]["frame_timeout"] == 0 and res["frame"]["quesiti"] == _reply()["quesiti"]


def test_none_back_in_time_frame_timeout_and_the_quesiti_from_the_rules(monkeypatch):
    monkeypatch.setitem(cf.config(), "deadline_s", 0.1)
    monkeypatch.setitem(cf.config(), "deadline_total_s", 0.3)
    logged = []
    monkeypatch.setattr(cf, "_log", lambda event, data: logged.append((event, data)))

    def stuck(messages, kwargs):
        time.sleep(1.0)
        return json.dumps(_reply())
    rules = {"quesiti": intake.questions(CONDO)}
    t0 = time.time()
    res = cf.read(CONDO, call=stuck, fallback=rules)
    assert time.time() - t0 < 0.9
    assert res["status"] == cf.TIMEOUT and res["attempts"] == 2
    assert res["counters"]["frame_timeout"] == 1 and res["counters"]["frame_failed"] == 1
    assert res["frame"]["quesiti"] == ["Posso impugnare la delibera, entro quale termine e davanti a chi?"]
    assert res["from_rules"] == ["quesiti"] and "quesiti" in res["verified"]
    assert "quesiti" not in res["fallback"] and "cliente" in res["fallback"] and res["frame"]["cliente"] is None
    assert [e for e, _ in logged][:1] == ["frame_timeout"]
    assert flow.frame_queries(res) == [("quesito 1", "Posso impugnare la delibera, entro quale termine e davanti a chi?")]


def test_a_rule_question_not_in_the_text_is_not_kept_and_a_failed_call_takes_no_rule(monkeypatch):
    monkeypatch.setitem(cf.config(), "deadline_s", 0.1)
    monkeypatch.setitem(cf.config(), "deadline_total_s", 0.2)
    res = cf.read(CONDO, call=lambda m, k: time.sleep(1.0), fallback={"quesiti": ["Chi paga le spese del giudizio?"]})
    assert res["status"] == cf.TIMEOUT and res["frame"]["quesiti"] == [] and res["from_rules"] == []

    def boom(messages, kwargs):
        raise RuntimeError("connection refused")
    res = cf.read(CONDO, call=boom, fallback={"quesiti": intake.questions(CONDO)})
    assert res["status"] == cf.FAILED and res["from_rules"] == [] and res["fallback"] == list(cf.FIELDS)
    # 79.19.40.18 (part 1b): a failed call is asked once more too
    assert res["attempts"] == 2 and res["counters"]["frame_retried"] == 1


def test_intake_hands_its_questions_to_the_frame_read(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    got = {}

    def read(text, call=None, rito_hint="", fallback=None):
        got.update(text=text, fallback=fallback)
        return None
    monkeypatch.setattr(cf, "read", read)
    intake.read_frame(CONDO)
    assert got["fallback"] == {"quesiti": intake.questions(CONDO)} and got["fallback"]["quesiti"]


# --- the fit: the material per call bounded, the deadline per call logged ----------------------------------------------

def _norm(article, n_periods):
    text = " ".join(f"Il periodo numero {i} della disposizione stabilisce un obbligo del contribuente." for i in
                    range(n_periods))
    return {"article": article, "text": text, "rubrica": "Disposizione"}


def test_call_caps_cut_the_longest_blocks_first_to_an_even_share(monkeypatch):
    monkeypatch.setitem(AP.config(), "max_article_chars", 6000)
    monkeypatch.setitem(AP.config(), "max_call_chars", 8000)
    norms = [_norm("6-bis Statuto dei Diritti del Contribuente 2025", 200), _norm("7 Statuto", 150),
             _norm("109 Testo unico delle imposte sui redditi 2026", 8)]
    sizes = [min(6000, len(AP._norm_text(n))) for n in norms]
    caps = AP.call_caps(norms)
    assert sizes[2] < 1500 and caps[2] == 6000                          # the short one whole
    assert caps[0] == caps[1] < 6000 and sum(min(s, c) for s, c in zip(sizes, caps)) <= 8000
    monkeypatch.setitem(AP.config(), "max_call_chars", 0)              # no bound: as before
    assert AP.call_caps(norms) == [6000] * 3
    monkeypatch.setitem(AP.config(), "max_call_chars", 1000)           # never below the floor
    assert min(AP.call_caps(norms)) >= AP.CALL_FLOOR_CHARS


def test_judge_sends_the_bounded_material_and_logs_each_calls_deadline_and_cut(monkeypatch):
    monkeypatch.setitem(AP.config(), "max_call_chars", 8000)
    sent = []

    def call(messages, kwargs):
        sent.append(messages[1].content)
        return json.dumps({"giudizi": []})
    norms = [_norm("6-bis Statuto dei Diritti del Contribuente 2025", 200), _norm("7 Statuto", 150),
             _norm("109 Testo unico delle imposte sui redditi 2026", 8)]
    res = AP.judge(norms, AB.FACTS, "contribuente", call=call)
    [c] = res["timing"]["calls"]
    assert c["status"] == "ok" and 0 < c["deadline_s"] <= 20 and c["chars"] > 0
    assert c["norms_cut"] == ["6-bis Statuto dei Diritti del Contribuente 2025", "7 Statuto"] and c["chars_cut"] > 0
    cap = res["timing"]["call_cap"]
    assert cap["calls_capped"] == 1 and cap["chars_cut"] == c["chars_cut"] and cap["max_call_chars"] == 8000
    assert len(sent) == 1 and "[A109" in sent[0]                       # not skipped: every norm sent
    assert res["counters"]["fit_judged"] == 3


# --- the writer: its actual size and call time ---------------------------------------------------------------------------

def test_the_writer_logs_its_material_size_and_call_time_and_holds_the_total(monkeypatch):
    monkeypatch.setattr(O, "reserve_rows", lambda state: [])
    long = "Parola " * 1400                                             # 9,800 characters: cut at 9,000
    records = {f"{n} c.c.": {"grade": 3, "kept": ["grado 3"]} for n in range(1100, 1106)}
    rows = [{"_article": (str(n), "c.c."), "s": {"plain_text": long, "titolo_articolo": f"Art. {n}"}}
            for n in range(1100, 1106)]
    out = O.write({"records": records}, None, rows, "Il caso.", "", call=lambda messages, max_tokens: "Il parere.",
                  fetch=lambda keys: [])
    assert out["material_chars"] == O.TOTAL_CHARS == 45000             # five at 9,000; the sixth left out
    assert out["omitted"] == ["1105 c.c."] and len(out["articles"]) == 5
    assert out["call_s"] >= 0 and out["prompt_chars"] > out["material_chars"]
    assert set(flow.WRITER_SIZE_KEYS) <= set(out)


# --- the recall: the writer's message, the phase's timings, the fit's calls ---------------------------------------------

def test_the_recalls_writer_view_keeps_the_message_size_and_the_timings():
    import retrieval_recall as R
    held = {"state": {"records": {}, "timings": {"answer_s": 3.2, "answer_stages": {"write_s": 1.0}, "on": True,
                                                 "none": None}},
            "verified": None, "human": "CASO:\nabc", "t_round1": time.time()}
    view = R.writer_view(held, True, O)
    assert view["human_chars"] == len("CASO:\nabc")
    assert view["timings"] == {"answer_s": 3.2, "answer_stages": {"write_s": 1.0}}
    stored = R.at_writer(view, {})                    # what the recall's json keeps: the two fields reach it
    assert stored["human_chars"] == view["human_chars"] and stored["timings"] == view["timings"]
    fit = R.fit_view([{"result": {"judgments": [], "counters": {}, "timing": {
        "total_s": 1.0, "calls": [{"batch": 0, "deadline_s": 19.5, "chars": 900}], "call_cap": {"calls_capped": 0}}}}],
        {"applicability": {"not_judged": ["414 c.p.c."]}})
    assert fit["calls"][0]["deadline_s"] == 19.5 and fit["call_cap"] == {"calls_capped": 0}
    assert fit["not_judged"] == ["414 c.p.c."]
