"""79.19.40.68: the fit check stops vetoing (FIT_NOT_VETO), a reply rejected on form is «dipende» (FIT_FORM_DEPENDS), no
deletion for a retrieved article (KEEP_RETRIEVED_CITATIONS), the fit with reasoning (FIT_REASONING), two shelves for
the writer (WRITER_SHELVES), a record-only legal check (LEGAL_CHECK). Invented articles («9xxx»), invented facts and
names (Alfa, Beta) only; no real article text, no case tried before, no model (every call a stub)."""
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import line45_inputs as I  # noqa: E402
import test_v79_19_40_66 as T66  # noqa: E402
from src.rag import answer_messages as AM  # noqa: E402
from src.rag import applicability as ap  # noqa: E402
from src.rag import article_trace as AT  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import fit_not_veto as F  # noqa: E402
from src.rag import judging_fixed as JF  # noqa: E402
from src.rag import legal_check as LC  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import run_record as RR  # noqa: E402
from src.rag import writer_shelves as W  # noqa: E402

NEW_FLAGS = ("FIT_NOT_VETO", "FIT_FORM_DEPENDS", "KEEP_RETRIEVED_CITATIONS", "FIT_REASONING", "WRITER_SHELVES",
             "LEGAL_CHECK")


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in NEW_FLAGS + ("FIT_NOT_VETO_GRADE2_TOP_N", "FIT_REASONING_TOKENS", "FIT_REASONING_DEADLINE_S",
                             "WRITER_REFERENCE_CHARS", "LEGAL_CHECK_TOKENS", "LEGAL_CHECK_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (("LLM_API_KEY", "k"), ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"),
                        ("EMBEDDING_API_KEY", "k"), ("NEO4J_URI", "bolt://localhost:7687")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ARTICLE_SCHEMAS_FILE", str(tmp_path / "schemas.jsonl"))
    monkeypatch.setenv("ARTICLE_SCHEMAS_REVIEWED_FILE", str(tmp_path / "reviewed.jsonl"))
    ap.runs_reset()
    yield
    ap.runs_reset()


def _v(fit, state="verified"):
    return {"fit": fit, "state": state, "failing": "", "why": "x", "contradicts": False}


# === A: FIT_NOT_VETO ======================================================================================================

def _ranked_state():
    """A grade-3 line in c.c., four grade-2 records in c.p. (no road), two of them judged «no»: 9102 at rank 4, 9105 at
    rank 35 (past the default 30)."""
    recs = {"9100 c.c.": {"grade": 3}, "9102 c.p.": {"grade": 2, "rerank": 5}, "9103 c.p.": {"grade": 2, "rerank": 1},
            "9104 c.p.": {"grade": 2, "rerank": 2}, "9105 c.p.": {"grade": 2, "rerank": 9}}
    retrieved = [{"article": a} for a in ("9103 c.p.", "9104 c.p.", "9100 c.c.", "9102 c.p.")] + \
        [{"article": f"92{i:02d} c.c."} for i in range(30)] + [{"article": "9105 c.p."}]
    return {"records": recs, "retrieved": retrieved,
            "applicability": {"verdicts": {"9102 c.p.": _v("no"), "9105 c.p.": _v("no", "verified_weak")},
                              "judgments": []}}


VIEW = {"analysis": {"linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"}}}


def test_a_admission_rule(monkeypatch):
    assert F.admitted(_ranked_state()) == {}                    # off: nothing
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    got = F.admitted(_ranked_state())
    assert got["9100 c.c."] == {"grade": 3, "rank": 3, "why": "grado 3"}
    assert got["9102 c.p."] == {"grade": 2, "rank": 4, "why": "grado 2, rango 4"}
    assert "9105 c.p." not in got                               # rank 35 > 30
    monkeypatch.setenv("FIT_NOT_VETO_GRADE2_TOP_N", "35")
    assert "9105 c.p." in F.admitted(_ranked_state())
    monkeypatch.setenv("FIT_NOT_VETO_GRADE2_TOP_N", "0")        # 0: grade 3 only
    assert set(F.admitted(_ranked_state())) == {"9100 c.c."}


def test_a_dropped_and_grade1_never_admitted(monkeypatch):
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    state = _ranked_state()
    state["records"]["9103 c.p."]["dropped"] = "grado 1"
    state["records"]["9104 c.p."]["grade"] = 1
    assert not {"9103 c.p.", "9104 c.p."} & set(F.admitted(state))


def test_a_writer_material_admitted_no_handed_over(monkeypatch):
    off = O.material(_ranked_state(), VIEW)
    assert {"9102 c.p.", "9105 c.p."} <= set(off["grade2_withheld"])
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    state = _ranked_state()
    on = O.material(state, VIEW)
    assert "9102 c.p." in on["grade2"] and "9102 c.p." not in on["grade2_withheld"]
    assert on["fit_not_veto_given"] == ["9102 c.p."]
    assert "9105 c.p." in on["grade2_withheld"]                 # not admitted: as today
    assert state[F.KEY]["admitted"]["9102 c.p."]["why"] == "grado 2, rango 4"
    for key in ("lines", "grade3", "general_part"):
        assert on[key] == off[key]


def test_a_writer_material_withhold_on_admitted_not_withheld(monkeypatch):
    monkeypatch.setenv("FIT_WITHHOLD", "true")

    def state():
        st = _ranked_state()
        st["applicability"]["verdicts"]["9105 c.p."] = _v("no")
        return st
    off = O.material(state(), VIEW)
    assert "9102 c.p." in off["fit_rejected"] and "9102 c.p." not in off["grade2"] + off["grade2_withheld"]
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    on = O.material(state(), VIEW)
    assert "9102 c.p." not in on.get("fit_rejected", []) and "9102 c.p." in on["grade2"]
    assert "9105 c.p." in on["fit_rejected"]                    # not admitted: withheld as today


def test_a_trace_fate(monkeypatch):
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    state = _ranked_state()
    O.material(state, VIEW)
    fates = AT.fate_of("9102 c.p.", state, None, {}, {})
    assert {"stage": "admitted", "what": "fit_not_veto", "why": "grado 2, rango 4"} in fates
    assert not [f for f in AT.fate_of("9105 c.p.", state, None, {}, {}) if f["stage"] == "admitted"]


def test_a_trace_fate_off_none():
    state = _ranked_state()
    O.material(state, VIEW)
    assert not [f for f in AT.fate_of("9102 c.p.", state, None, {}, {}) if f["stage"] == "admitted"]


@pytest.mark.parametrize("verdict,word", [(_v("si"), "sì"), (_v("no"), "no"), (_v("dipende"), "dipende"),
                                          (_v("no", "verified_weak"), "no (non verificato)"),
                                          (_v("dipende", "unverified"), "dipende (non verificato)"),
                                          (None, "non giudicato")])
def test_a_verdict_word(verdict, word):
    state = {"applicability": {"verdicts": {"9102 c.p.": verdict} if verdict else {}}}
    assert F.verdict_word(state, "9102 c.p.") == word
    assert F.status_suffix(state, "9102 c.p.", "grado 2") == f"grado 2; giudizio di applicabilità: {word}"
    assert F.status_suffix(state, "9102 c.p.", "") == f"giudizio di applicabilità: {word}"


def _civil(no_article="1495 c.c.", verified=True):
    inp = I.civil()
    for n in inp["norms"]:
        if n["article"] == no_article:
            n["fit_check"] = {"fit": "no", "state": "verified" if verified else "verified_weak",
                              "cita_fatti": ["S1"], "perche": "Il fatto non è previsto."}
            n["fit"] = "no"
            n["fit_no_verified"] = verified
    return inp


def _lead_call(article_wanted):
    """The line step's stub: the candidate holding article_wanted the «linea» when listed, else C1."""
    def call(messages, kwargs):
        text = messages[-1].content
        ids = [ln.split("]")[0].lstrip("[") for ln in text.splitlines() if ln.startswith("[C")]
        lead = next((i for i in ids if f"[{i}] art. {article_wanted}" in text or
                     any(ln.startswith(f"[{i}]") and article_wanted in ln for ln in text.splitlines())), "C1")
        other = next(i for i in ids if i != lead)
        return json.dumps([{"id": lead, "ruolo": "linea", "perché": "Regge sui fatti."},
                           {"id": other, "ruolo": "subordinata", "perché": "In subordine."}])
    return call


ADMIT_1495 = {"1495 c.c.": {"grade": 2, "rank": 4, "why": "grado 2, rango 4"}}


@pytest.mark.parametrize("verified", [True, False])
def test_a_line_admitted_no_is_a_candidate_and_may_lead(verified):
    off = L.analyse(_civil(verified=verified), call=_lead_call("1495 c.c."))
    assert off["line_step"]["left_out"]["1495 c.c."].startswith("giudizio «no»")
    assert off["analysis"]["linea_principale"]["articolo"] != "1495 c.c."
    inp = _civil(verified=verified)
    inp["fit_not_veto"] = dict(ADMIT_1495)
    on = L.analyse(inp, call=_lead_call("1495 c.c."))
    assert on["status"] == "ok"
    assert on["analysis"]["linea_principale"]["articolo"] == "1495 c.c."
    assert on["analysis"]["linea_principale"]["stato"] == "verificata"
    assert "1495 c.c." not in on["line_step"]["left_out"]
    assert on["line_step"]["fit_not_veto"]["added"] == ["1495 c.c."]


def test_a_line_admitted_keeps_order_comes_after_and_shows_verdict():
    cands, others = L.line_candidates(_civil())
    inp = _civil()
    inp["fit_not_veto"] = dict(ADMIT_1495)
    c2, o2, trace = F.admit_line(inp, *L.line_candidates(inp))
    assert [c["article"] for c in c2[:len(cands)]] == [c["article"] for c in cands]     # today's order
    assert c2[-1]["article"] == "1495 c.c." and c2[-1]["road"] == F.ROAD
    assert c2[-1]["fit_note"].startswith("Giudizio di applicabilità: no")              # the verdict stays visible
    assert trace["cap"] == 6 and trace["beyond"] == []


def test_a_line_shared_norms_not_changed():
    inp = _civil()
    norms = inp["norms"]
    inp["fit_not_veto"] = dict(ADMIT_1495)
    F.admit_line(inp, *L.line_candidates(inp))
    n = next(x for x in norms if x["article"] == "1495 c.c.")
    assert n["fit_no_verified"] is True and "fit_not_veto" not in n


def test_a_line_cap_respected_and_logged(monkeypatch):
    cfg = dict(L.config())
    cands, _ = L.line_candidates(_civil())
    cfg["max_candidates"] = len(cands)
    monkeypatch.setattr(L, "config", lambda: cfg)
    inp = _civil()
    inp["fit_not_veto"] = dict(ADMIT_1495)
    res = L.analyse(inp, call=_lead_call("1495 c.c."))
    assert "1495 c.c." not in [c["article"] for c in res["line_step"]["candidates"]]
    assert res["line_step"]["left_out"]["1495 c.c."] == F.BEYOND_WHY
    assert res["line_step"]["fit_not_veto"]["beyond"] == ["1495 c.c."]


def test_a_line_not_admitted_as_today():
    off = L.analyse(_civil(), call=_lead_call("1495 c.c."))
    inp = _civil()
    inp["fit_not_veto"] = {"1490 c.c.": {"grade": 3, "rank": 1, "why": "grado 3"}}
    on = L.analyse(inp, call=_lead_call("1495 c.c."))
    assert on["line_step"]["left_out"]["1495 c.c."] == off["line_step"]["left_out"]["1495 c.c."]
    assert on["analysis"]["linea_principale"]["articolo"] == off["analysis"]["linea_principale"]["articolo"]


def test_a_analysis_inputs_carry_admitted_only_with_the_switch(monkeypatch):
    state = _ranked_state()
    assert F.line_input(state) == {}
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    assert set(F.line_input(state)) == {"9100 c.c.", "9102 c.p.", "9103 c.p.", "9104 c.p."}


def test_a_status_line_in_the_writer_message(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": ["9101 c.c."], "grade2_why": {},
                                                      "grade2_withheld": []})
    state = T66._state(verdicts={"9100 c.c.": _v("si"), "9101 c.c.": _v("no", "verified_weak")})
    state["records"]["9101 c.c."]["grade"] = 2
    state["retrieved"] = [{"article": "9100 c.c."}, {"article": "9101 c.c."}]
    _, off = T66._write(copy.deepcopy(state))
    assert "giudizio di applicabilità" not in off[0]["human"]
    monkeypatch.setenv("FIT_NOT_VETO", "true")
    _, on = T66._write(state)
    assert "giudizio di applicabilità: no (non verificato)" in on[0]["human"]


# === B: FIT_FORM_DEPENDS ==================================================================================================

ART_9300 = ("1. Chi consegna una merce difettosa risponde del danno. 2. La responsabilità è esclusa se il difetto era "
            "noto al compratore.")                                                             # invented
NORM_9300 = {"article": "9300 c.c.", "rubrica": "Merce difettosa", "text": ART_9300}
FACTS = [{"id": "S1", "text": "Alfa ha consegnato a Beta una partita di sedie rotte.", "certainty": "accertato"},
         {"id": "S2", "text": "Beta sapeva del difetto prima della consegna.", "certainty": "allegato"}]


def _item(fit, perche, cf=None, cn=None, condizione=""):
    out = {"articolo": "9300 c.c.", "fit": fit, "perche": perche, "condizione": condizione, "ambito": "fattispecie"}
    if cf is not None:
        out["cita_fatti"] = cf
    if cn is not None:
        out["cita_norma"] = cn
    return out


def _judge(*replies):
    seen = []
    it = iter(replies)

    def call(messages, kwargs):
        seen.append({"messages": messages, "kwargs": kwargs})
        try:
            return next(it)
        except StopIteration:
            return replies[-1]
    res = ap.judge([NORM_9300], FACTS, "attore", call=call)
    return res, res["judgments"][0], seen


def _reply(item):
    return json.dumps({"giudizi": [item]}, ensure_ascii=False)


NO_NO_FACT = _item("no", "Le sedie non sono merce difettosa.", cf=[])       # «cita_fatti mancante»


def test_b_cita_fatti_mancante_is_dipende(monkeypatch):
    _, off, _ = _judge(_reply(NO_NO_FACT))
    assert off["reason"] == "cita_fatti mancante" and ap._canon_fit(off["fit"]) == "no"
    monkeypatch.setenv("FIT_FORM_DEPENDS", "true")
    res, on, _ = _judge(_reply(NO_NO_FACT))
    assert on["fit"] == "dipende" and on["state"] == ap.STATE_FORM_REJECTED and on["verified"] is False
    assert on["fit_was"] == "no" and on["state_was"] == off["state"]
    assert res["form_depends"][0]["article"] == "9300 c.c."
    assert res["counters"]["fit_form_rejected"] == 1


def test_b_forma_after_the_reask_is_dipende(monkeypatch):
    monkeypatch.setenv("FIT_FORM_REASK", "true")
    _, off, seen = _judge(_reply(NO_NO_FACT), _reply(NO_NO_FACT))
    assert off["failing"] == "forma" and len(seen) == 2
    monkeypatch.setenv("FIT_FORM_DEPENDS", "true")
    _, on, _ = _judge(_reply(NO_NO_FACT), _reply(NO_NO_FACT))
    assert on["fit"] == "dipende" and on["state"] == ap.STATE_FORM_REJECTED and on["failing"] == "forma"


@pytest.mark.parametrize("raw", ["non è JSON", json.dumps({"giudizi": []}), json.dumps({"altro": 1})])
def test_b_unreadable_reply_unchanged(monkeypatch, raw):
    _, off, _ = _judge(raw)
    monkeypatch.setenv("FIT_FORM_DEPENDS", "true")
    _, on, _ = _judge(raw)
    assert on == off and on.get("state") != ap.STATE_FORM_REJECTED


@pytest.mark.parametrize("item", [
    _item("no", "Beta sapeva del difetto prima della consegna (S2).", cf=["S2"]),
    _item("no", "Beta sapeva del difetto (S2): «noto al compratore».", cf=["S2"]),      # verify's wording reason,
    _item("si", "Alfa ha consegnato sedie rotte (S1): «risponde del danno».", cn=["A9300cc.1"]),   # the state verified
])                                                              # a weak «sì»: no «no», a route -- unchanged
def test_b_verdicts_with_a_verified_state_unchanged(monkeypatch, item):
    _, off, _ = _judge(_reply(item))
    assert off["state"] in ("verified", "verified_weak")
    monkeypatch.setenv("FIT_FORM_DEPENDS", "true")
    _, on, _ = _judge(_reply(item))
    assert on == off


def test_b_second_judge_reads_dipende(monkeypatch):
    monkeypatch.setenv("FIT_FORM_DEPENDS", "true")
    _, rec, _ = _judge(_reply(NO_NO_FACT))
    assert not ap.form_rejected(rec)                            # applied once: a turned record is not turned again
    assert ap._canon_fit(rec["fit"]) == "dipende"


# === C: KEEP_RETRIEVED_CITATIONS ===========================================================================================

def _c_state():
    state = T66._state()
    state["records"].update({"9400 c.c.": {"grade": 2}, "9401 c.c.": {"grade": 1}})
    return state


PROSE_C = ("Il venditore doveva consegnare (art. 9100 c.c.). Il danno si risarcisce per intero (art. 9400 c.c.). "
           "La mora decorre dalla richiesta (art. 9401 c.c.). Il termine è perentorio (art. 9402 c.c.).")


def _material(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [],
                                                      "grade3": ["9101 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})


def test_c_retrieved_grade2_kept_others_removed(monkeypatch):
    _material(monkeypatch)
    off, _ = T66._write(_c_state(), PROSE_C)
    removed = [e["articles"] for e in off["checks"]["articles_removed"]]
    assert ["9400 c.c."] in removed and ["9401 c.c."] in removed and ["9402 c.c."] in removed
    monkeypatch.setenv("KEEP_RETRIEVED_CITATIONS", "true")
    on, _ = T66._write(_c_state(), PROSE_C)
    removed = [e["articles"] for e in on["checks"]["articles_removed"]]
    assert ["9400 c.c."] not in removed and "(art. 9400 c.c.)" in on["text"]
    assert ["9401 c.c."] in removed and ["9402 c.c."] in removed         # graded 1, never retrieved: as today
    kept = on["checks"]["citations_kept"]
    assert kept == [{"articles": ["9400 c.c."], "grades": [2], "sentence": kept[0]["sentence"]}]
    assert "9400 c.c." in kept[0]["sentence"]


def test_c_off_no_key():
    assert O.kept_citations(_c_state()) is None


# === D: FIT_REASONING ======================================================================================================

def _base_kwargs_ok():
    return ap.base_kwargs()


def test_d_request_body_and_budget(monkeypatch):
    off = ap.request_kwargs()
    assert off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    monkeypatch.setenv("FIT_REASONING", "true")
    for thinking in ("off", "on", "per_call", ""):
        monkeypatch.setenv("LLM_THINKING", thinking)
        on = ap.request_kwargs()
        from src.rag.ai_chat import thinking_body
        assert on["extra_body"] == thinking_body()
        assert on["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
        assert on["max_tokens"] == off["max_tokens"] + 2000
        assert {k: v for k, v in on.items() if k not in ("extra_body", "max_tokens")} == \
            {k: v for k, v in off.items() if k not in ("extra_body", "max_tokens")}
    monkeypatch.setenv("FIT_REASONING_TOKENS", "500")
    assert ap.request_kwargs()["max_tokens"] == off["max_tokens"] + 500
    assert ap.base_kwargs() == _base_kwargs_ok()                 # the borrowed body unchanged


def test_d_base_kwargs_unchanged_with_the_switch(monkeypatch):
    off = ap.base_kwargs()
    monkeypatch.setenv("FIT_REASONING", "true")
    assert ap.base_kwargs() == off


def _norms(n):
    return [dict(NORM_9300, article=f"93{i:02d} c.c.") for i in range(n)]


def test_d_prompt_and_batches_identical(monkeypatch):
    def run():
        seen = []

        def call(messages, kwargs):
            seen.append(([m.content for m in messages], kwargs))
            return json.dumps({"giudizi": []})
        ap.judge(_norms(10), FACTS, "attore", call=call)
        return seen
    off = run()
    monkeypatch.setenv("FIT_REASONING", "true")
    on = run()
    assert len(off) == len(on) == 2                             # 10 norms: two batches (5 + 5)
    assert sorted(m for m, _ in off) == sorted(m for m, _ in on)
    for (_, k_off), (_, k_on) in zip(off, on):
        assert k_on["temperature"] == k_off["temperature"] and k_on.get("seed") == k_off.get("seed")
        assert k_on["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_d_deadline_setting_used(monkeypatch):
    got = []
    real = ap.calls_each_timed

    def spy(jobs, workers, deadline):
        got.append(deadline)
        return real(jobs, workers, deadline)
    monkeypatch.setattr(ap, "calls_each_timed", spy)
    call = (lambda m, k: json.dumps({"giudizi": []}))
    ap.judge(_norms(1), FACTS, "attore", call=call)
    assert got[0] == ap.config().get("deadline_s")
    monkeypatch.setenv("FIT_REASONING", "true")
    got.clear()
    ap.judge(_norms(1), FACTS, "attore", call=call)
    assert got[0] == 90.0
    monkeypatch.setenv("FIT_REASONING_DEADLINE_S", "12.5")
    got.clear()
    ap.judge(_norms(1), FACTS, "attore", call=call)
    assert got[0] == 12.5


def test_d_judging_fixed_shows_thinking_true(monkeypatch):
    monkeypatch.setenv("JUDGING_FIXED", "true")
    monkeypatch.setenv("FIT_REASONING", "true")
    JF.begin()
    JF.observe(JF.fixed_kwargs(ap.request_kwargs(), kind="fit"), kind="fit")
    assert JF._current()["calls"]["fit"]["thinking"] is True


def test_d_run_summary_recorded(monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    RR.begin()
    call = (lambda m, k: json.dumps({"giudizi": []}))
    ap.judge(_norms(1), FACTS, "attore", call=call)
    runs = ap.runs()
    assert len(runs) == 1 and runs[0]["reasoning"] is False and runs[0]["calls"] >= 1
    assert set(runs[0]) >= {"calls", "seconds", "late", "failed", "late_or_failed", "deadline_s"}
    monkeypatch.setenv("FIT_REASONING", "true")
    RR.begin()
    assert ap.runs() == []
    ap.judge(_norms(1), FACTS, "attore", call=call)
    assert ap.runs()[0]["reasoning"] is True and ap.runs()[0]["deadline_s"] == 90.0


def test_d_late_batch_counted(monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    monkeypatch.setenv("FIT_REASONING", "true")
    monkeypatch.setenv("FIT_REASONING_DEADLINE_S", "0.2")
    RR.begin()
    done = threading.Event()

    def slow(m, k):
        done.wait(2)
        return json.dumps({"giudizi": []})
    ap.judge(_norms(1), FACTS, "attore", call=slow)
    done.set()
    assert ap.runs()[0]["late"] >= 1 and ap.runs()[0]["late_or_failed"][0]["status"] == "timeout"


def test_d_nothing_recorded_without_run_record():
    ap.judge(_norms(1), FACTS, "attore", call=lambda m, k: json.dumps({"giudizi": []}))
    assert ap.runs() == []


# === E: WRITER_SHELVES =====================================================================================================

@pytest.fixture
def plan_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    _material(monkeypatch)


def _shelved(monkeypatch, chars=None, passage=None, state=None):
    monkeypatch.setenv("WRITER_SHELVES", "true")
    if chars is not None:
        monkeypatch.setenv("WRITER_REFERENCE_CHARS", str(chars))
    if passage:
        monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
        monkeypatch.setenv("WRITER_FIT_PASSAGE_SCOPE", passage)
    st = state if state is not None else T66._plan_state()
    out, seen = T66._write(st)
    return st, out, seen


def test_e_off_three_tiers_identical(plan_on):
    st1, st2 = T66._plan_state(), T66._plan_state()
    out1, seen1 = T66._write(st1)
    os.environ["WRITER_REFERENCE_CHARS"] = "10"                 # the setting alone does nothing
    try:
        out2, seen2 = T66._write(st2)
    finally:
        del os.environ["WRITER_REFERENCE_CHARS"]
    assert seen1 == seen2 and W.KEY not in st1 and W.KEY not in st2
    assert "LINEE:" in seen1[0]["human"] and "DA APPLICARE" not in seen1[0]["human"]
    assert O.TIERS_RULE in seen1[0]["system"]


def test_e_apply_is_exactly_the_plan_leads(plan_on, monkeypatch):
    st, out, seen = _shelved(monkeypatch)
    plan = st["writer_plan"]
    leads = [o["lead"] for o in plan["outcomes"] if o.get("lead")]
    assert [t["label"] for t in out["texts"] if t.get("tier") == W.SHELF_APPLY] == leads == ["9100 c.c."]
    human = seen[0]["human"]
    assert human.index("DA APPLICARE:") < human.index("ARTICOLO: 9100 c.c.") < human.index("DI CONSULTAZIONE:") \
        < human.index("ARTICOLO: 9101 c.c.")
    assert "LINEE:" not in human and "CONFERMATI:" not in human and "POSSIBILI:" not in human
    assert "giudizio di applicabilità: sì" in human and "giudizio di applicabilità: dipende" in human
    system = seen[0]["system"]
    assert W.APPLY_RULE + "\n\n" + W.REFERENCE_RULE in system and O.TIERS_RULE not in system
    assert st[W.KEY]["shelves"]["Applicare"]["articles"] == ["9100 c.c."]
    assert st[W.KEY]["shelves"]["Consultazione"]["articles"] == ["9101 c.c."]


def test_e_rules_verbatim():
    assert W.APPLY_RULE.startswith("DA APPLICARE. Questi sono gli articoli scelti dal piano. Trattali tutti")
    assert W.APPLY_RULE.endswith("dillo e spiega quale condizione manca.")
    assert W.REFERENCE_RULE.startswith("DI CONSULTAZIONE. Questi articoli sono a disposizione, non sono da trattare.")
    assert W.REFERENCE_RULE.endswith("un articolo con giudizio «no» può comunque essere quello giusto.")


def test_e_without_plan_the_tiers(monkeypatch):
    _material(monkeypatch)
    _, off = T66._write(T66._state())
    monkeypatch.setenv("WRITER_SHELVES", "true")
    st = T66._state()
    _, on = T66._write(st)
    assert on == off and st[W.KEY] == {"applied": False, "why": W.WHY_NO_PLAN, "leads": []}


def test_e_cap_cuts_reference_only_at_a_boundary_keeps_passage(plan_on, monkeypatch):
    st, out, seen = _shelved(monkeypatch, chars=60)
    human = seen[0]["human"]
    assert T66.TEXT_A in human                                  # Apply: never cut
    want = "1. Il compratore può recedere dal contratto." + W.REDUCED
    assert want in human and T66.TEXT_B not in human
    passage = W.REF_PASSAGE.format(passage="Il compratore può recedere dal contratto.")
    assert human.index(passage) < human.index(want)
    t = next(t for t in out["texts"] if t["label"] == "9101 c.c.")
    assert t["cut"] is True and t["shelf_cut"] is True and t["chars"] == len(want)
    assert st[W.KEY]["shelves"]["Consultazione"]["cut"] == ["9101 c.c."]
    assert st[W.KEY]["shelves"]["Applicare"]["cut"] == []


def test_e_cap_larger_than_text_nothing_cut(plan_on, monkeypatch):
    _, _, seen = _shelved(monkeypatch, chars=5000)
    assert T66.TEXT_B in seen[0]["human"] and W.REDUCED not in seen[0]["human"]


@pytest.mark.parametrize("n,want", [(40, "1. Il compratore può recedere dal" + W.REDUCED),
                                    (50, "1. Il compratore può recedere dal contratto." + W.REDUCED),
                                    (95, "1. Il compratore può recedere dal contratto. 2. Il recesso si esercita per "
                                         "iscritto," + W.REDUCED)])
def test_e_cut_text(n, want):
    text = "1. Il compratore può recedere dal contratto. 2. Il recesso si esercita per iscritto, entro dieci giorni."
    assert W.cut_text(text, n) == want


def test_e_passage_with_scope_plan_in_the_plan(plan_on, monkeypatch):
    st, out, seen = _shelved(monkeypatch, passage="plan")
    human = seen[0]["human"]
    assert "passaggio dell'articolo indicato per il caso (frasi del caso: S1)" in human
    assert "Passaggio indicato per il caso" not in human        # no article block passage under scope plan


def test_e_passage_off_none_shown(plan_on, monkeypatch):
    _, _, seen = _shelved(monkeypatch)
    assert "passaggio dell'articolo indicato" not in seen[0]["human"]


def test_e_must_address_apply_only_and_no_repair_for_reference(plan_on, monkeypatch):
    monkeypatch.setattr(FF, "must_address", lambda st, gm, form=False: ["9100 c.c.", "9101 c.c."])
    repaired = []
    monkeypatch.setattr(FF, "repair", lambda text, asked, texts, case, call: repaired.append(list(asked)) or ("", ""))
    off, off_seen = T66._write(T66._plan_state(), "Nulla.")
    assert FF.must_block(["9100 c.c.", "9101 c.c."]) in off_seen[0]["human"]
    assert off["coverage"]["ignored"] == ["9100 c.c.", "9101 c.c."]
    assert repaired == [["9101 c.c."]]                          # the repair never asks for a line (repair_list)
    repaired.clear()
    monkeypatch.setenv("WRITER_SHELVES", "true")
    on, seen = T66._write(T66._plan_state(), "Nulla.")
    assert FF.must_block(["9100 c.c."]) in seen[0]["human"]
    assert FF.must_block(["9100 c.c.", "9101 c.c."]) not in seen[0]["human"]
    assert on["coverage"]["ignored"] == ["9100 c.c."] and repaired == []       # never the reference one


def test_e_trace_given_what_and_cut(plan_on, monkeypatch):
    st, out, _ = _shelved(monkeypatch, chars=60)
    texts = {t["label"]: t for t in out["texts"]}
    st["opinion_writer"] = out
    given = [f for f in AT.fate_of("9101 c.c.", st, None, {}, texts) if f["stage"] == "given"]
    assert given and given[0]["what"] == "Consultazione" and given[0]["cut"] is True
    assert given[0]["chars"] == texts["9101 c.c."]["chars"]
    apply_ = [f for f in AT.fate_of("9100 c.c.", st, None, {}, texts) if f["stage"] == "given"]
    assert apply_[0]["what"] == "Applicare" and "cut" not in apply_[0]


# === F: LEGAL_CHECK ========================================================================================================

PROSE_F = ("Il venditore doveva consegnare entro sei mesi (art. 9100 c.c.). Il compratore può recedere (art. 9101 c.c.).")


def _f_state(monkeypatch, chars=None):
    """A writer run with the check on: its kept material, the prose as the writer's stage left it."""
    _material(monkeypatch)
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    if chars:
        monkeypatch.setenv("WRITER_SHELVES", "true")
        monkeypatch.setenv("WRITER_REFERENCE_CHARS", str(chars))
    monkeypatch.setenv("LEGAL_CHECK", "true")
    st = T66._plan_state()
    out, seen = T66._write(st, PROSE_F)
    st["opinion_writer"] = out
    return st, seen


def _ok_reply(*props):
    return json.dumps({"proposizioni": list(props)}, ensure_ascii=False)


SUPP = {"frase": "Il venditore doveva consegnare entro sei mesi (art. 9100 c.c.).", "classe": "SUPPORTED",
        "articolo": "art. 9100 c.c.", "citazione": "comunque non superiore a sei mesi", "perche": "Il testo lo dice."}


def test_f_context_holds_only_prose_and_full_texts(monkeypatch):
    st, writer_seen = _f_state(monkeypatch, chars=30)
    seen = []
    rec = LC.run(st, call=lambda m, n: seen.append(m) or _ok_reply(SUPP))
    system, human = seen[0][0].content, seen[0][1].content
    assert system == LC.SYSTEM and len(seen[0]) == 2
    assert human.startswith("PARERE:\n" + st["opinion_writer"]["text"].strip() + "\n\nARTICOLI:\n\n")
    assert T66.TEXT_A in human and T66.TEXT_B in human           # full texts, E's cap on
    assert W.REDUCED not in human
    for absent in ("PIANO DEL PARERE", "STATO:", "giudizio di applicabilità", "passaggio", "DA APPLICARE",
                   writer_seen[0]["system"][:80], "CASO:"):
        assert absent not in human and absent not in system.replace("DA APPLICARE", "")
    assert rec["material"] == ["9100 c.c.", "9101 c.c."] and rec["apply"] == ["9100 c.c."]
    assert rec["counts"] == {"SUPPORTED": 1, "NOT_IN_MATERIAL": 0, "CONTRADICTED": 0, "invalid": 0}
    p = rec["propositions"][0]
    assert p["sentence_verified"] is True and p["quote_verified"] is True
    import hashlib
    assert rec["checked_sha256"] == hashlib.sha256(st["opinion_writer"]["text"].encode()).hexdigest()
    assert (rec["temperature"], rec["reasoning"], rec["tokens"]) == (0, True, 4000)


def test_f_system_verbatim():
    assert LC.SYSTEM.startswith("Sei un revisore giuridico indipendente. Ricevi un parere e il testo originale")
    assert LC.SYSTEM.endswith('"citazione": "...", "perche": "..."}]}')
    assert "NOT_IN_MATERIAL non significa che l'affermazione sia sbagliata;" in LC.SYSTEM


def test_f_default_call_temperature_seed_reasoning(monkeypatch):
    from src.rag import ai_chat, deterministic_calls
    got = {}
    monkeypatch.setattr(ai_chat, "_call_chat", lambda messages, **kw: got.update(kw) or "{}")
    LC._default_call([], 4000)
    assert got == {"max_tokens": 4000, "temperature": 0, "seed": deterministic_calls.SEED, "reasoning": True}


def test_f_marks(monkeypatch):
    given = {"9100 c.c.": {"rubrica": "", "text": T66.TEXT_A}}
    m = LC.mark({"frase": "Non nel testo.", "classe": "CONTRADICTED", "articolo": "9100 c.c.",
                 "citazione": "parole inventate", "perche": ""}, PROSE_F, given, ["9100 c.c."])
    assert m["sentence_verified"] is False and m["quote_verified"] is False and m["invalid"] is False
    assert LC.mark({**SUPP, "classe": "FORSE"}, PROSE_F, given, ["9100 c.c."])["invalid"] is True
    assert LC.mark("testo", PROSE_F, given, ["9100 c.c."])["invalid"] is True
    assert LC.mark({**SUPP, "frase": ""}, PROSE_F, given, ["9100 c.c."])["invalid"] is True


def test_f_split_and_merge(monkeypatch):
    st, _ = _f_state(monkeypatch)
    material = st[LC.MATERIAL_KEY]
    one = LC.groups(st["opinion_writer"]["text"], ["9100 c.c.", "9101 c.c."], material["given"])
    assert one == [["9100 c.c.", "9101 c.c."]]
    from src.rag import writer_context
    size1 = writer_context.measure_messages(LC.messages_for(st["opinion_writer"]["text"], ["9100 c.c."],
                                                            material["given"]))
    monkeypatch.setattr(LC, "budget", lambda: size1 + 1)
    seen = []

    def call(m, n):
        human = m[1].content
        seen.append(human)
        if "9101 c.c." in human.split("ARTICOLI:")[1]:
            return _ok_reply({**SUPP, "classe": "CONTRADICTED", "articolo": "9101 c.c."},
                             {"frase": "Il compratore può recedere (art. 9101 c.c.).", "classe": "SUPPORTED",
                              "articolo": "9101 c.c.", "citazione": "può recedere", "perche": ""})
        return _ok_reply(SUPP, {"frase": "Il compratore può recedere (art. 9101 c.c.).", "classe": "NOT_IN_MATERIAL",
                                "articolo": "", "citazione": "", "perche": ""})
    rec = LC.run(st, call=call)
    assert rec["groups"] == [["9100 c.c."], ["9101 c.c."]] and rec["calls"] == 2 and len(seen) == 2
    assert all(st["opinion_writer"]["text"].strip() in h for h in seen)          # the whole opinion in each
    by = {p["frase"]: p["classe"] for p in rec["propositions"]}
    assert by[SUPP["frase"]] == "CONTRADICTED"                                    # any call says so
    assert by["Il compratore può recedere (art. 9101 c.c.)."] == "SUPPORTED"     # else SUPPORTED
    assert len(rec["per_call"]) == 2 and all(c["status"] == "ok" for c in rec["per_call"])


def test_f_merge_not_in_material_when_none_says_more():
    calls = [{"propositions": [{"frase": "A b.", "classe": "NOT_IN_MATERIAL"}]},
             {"propositions": [{"frase": "A  b.", "classe": "NOT_IN_MATERIAL"}]}]
    assert [p["classe"] for p in LC.merge(calls)] == ["NOT_IN_MATERIAL"]


@pytest.mark.parametrize("kind", ["fail", "late", "nonsense", "list_of_strings"])
def test_f_failures_recorded(monkeypatch, kind):
    st, _ = _f_state(monkeypatch)
    text_before = st["opinion_writer"]["text"]
    monkeypatch.setenv("LEGAL_CHECK_TIMEOUT_S", "0.2")
    release = threading.Event()

    def call(m, n):
        if kind == "fail":
            raise RuntimeError("modello non raggiungibile")
        if kind == "late":
            release.wait(2)
            return _ok_reply(SUPP)
        if kind == "nonsense":
            return "<<<>>>"
        return json.dumps({"proposizioni": ["una", 3]})
    rec = LC.run(st, call=call)
    release.set()
    assert st["opinion_writer"]["text"] == text_before
    if kind == "list_of_strings":
        assert rec["counts"]["invalid"] == 2 and rec["failed"] == []
    else:
        status = {"fail": "failed", "late": "timeout", "nonsense": "malformed"}[kind]
        assert rec["failed"][0]["status"] == status and rec["propositions"] == []


def test_f_off_nothing(monkeypatch):
    _material(monkeypatch)
    st = T66._plan_state()
    out, _ = T66._write(st, PROSE_F)
    st["opinion_writer"] = out
    assert LC.MATERIAL_KEY not in st and LC.run(st, call=lambda m, n: 1 / 0) is None and LC.KEY not in st


class _Session:
    def __init__(self):
        self.messages = []
        self.session_language, self.title, self._dirty, self.anchors = "it", "t", False, {}

    def add_message(self, role, content, metadata=None):
        from types import SimpleNamespace
        self.messages.append(SimpleNamespace(role=role, content=content, metadata=metadata))

    def _summarize_if_needed(self):
        return None


@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    return api


def _reply_of(api, monkeypatch, on, behaviour):
    if on:
        monkeypatch.setenv("LEGAL_CHECK", "true")
    else:
        monkeypatch.delenv("LEGAL_CHECK", raising=False)
    monkeypatch.setenv("LEGAL_CHECK_TIMEOUT_S", "0.2")

    def call(m, n):
        if behaviour == "fail":
            raise RuntimeError("x")
        if behaviour == "late":
            time.sleep(0.5)
        return "nonsense" if behaviour == "nonsense" else _ok_reply(SUPP)
    monkeypatch.setattr(LC, "_default_call", call)
    state = {"opinion_writer": {"text": PROSE_F},
             LC.MATERIAL_KEY: {"apply": ["9100 c.c."], "given": {"9100 c.c.": {"rubrica": "", "text": T66.TEXT_A}}}}
    session = _Session()
    result = {"answer": "Parere.\n\n" + PROSE_F + "\n\nFonti: art. 9100 c.c.", "kind": "answer", "state": state}
    got = api._interactive_reply(session, "sid", "caso", result, "single_shot")
    return got, session, state


@pytest.mark.parametrize("behaviour", ["ok", "fail", "late", "nonsense"])
def test_f_answer_byte_for_byte(api, monkeypatch, behaviour):
    off, s_off, st_off = _reply_of(api, monkeypatch, False, behaviour)
    on, s_on, st_on = _reply_of(api, monkeypatch, True, behaviour)
    assert on.answer == off.answer
    assert {k: v for k, v in on.model_dump().items() if k != "answer_id"} == \
        {k: v for k, v in off.model_dump().items() if k != "answer_id"}           # answer_id: a fresh uuid each
    assert [(m.role, m.content) for m in s_on.messages] == [(m.role, m.content) for m in s_off.messages]
    assert LC.KEY in st_on and LC.KEY not in st_off


# === logging, the record, repeat_run ======================================================================================

def test_record_lists_switches_and_settings(monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    got = RR.settings()
    for name in ("FIT_NOT_VETO_GRADE2_TOP_N", "FIT_REASONING_TOKENS", "FIT_REASONING_DEADLINE_S",
                 "WRITER_REFERENCE_CHARS", "LEGAL_CHECK_TOKENS", "LEGAL_CHECK_TIMEOUT_S"):
        assert name in got
    assert (got["FIT_NOT_VETO_GRADE2_TOP_N"], got["FIT_REASONING_TOKENS"], got["LEGAL_CHECK_TOKENS"]) == (30, 2000,
                                                                                                       4000)


def test_messages_saved_and_parts(monkeypatch, tmp_path):
    from src import state_paths
    monkeypatch.setattr(state_paths, "logs_dir", lambda: str(tmp_path))
    monkeypatch.setenv("RUN_RECORD", "true")
    RR.begin()
    st, _ = _f_state(monkeypatch)
    st["session_id"] = "s68"
    LC.run(st, call=lambda m, n: _ok_reply(SUPP))
    summary = AM.summary(st)
    assert [w["call"] for w in summary["writer"]][:1] == ["main"] and summary["legal_check"][0]["call"] == "group 1"
    sid = AT.session_id(st)
    parts = AM.parts(sid)
    w = parts["writer"]["calls"][0]
    assert w["sha256"] == summary["writer"][0]["sha256"] and w["messages"][0]["role"] == "system"
    assert parts["legal_check"]["calls"][0]["messages"][0]["content"] == LC.SYSTEM
    assert AM.FILE_NAMES == {"writer": "writer_prompt", "legal_check": "legal_check"}
    rec = RR.build(st, "x")
    assert rec["messages"] == summary and rec["legal_check"]["counts"]["SUPPORTED"] == 1


def test_messages_not_saved_without_run_record(monkeypatch, tmp_path):
    from src import state_paths
    monkeypatch.setattr(state_paths, "logs_dir", lambda: str(tmp_path))
    _material(monkeypatch)
    st = T66._state()
    T66._write(st)
    assert AM.KEY not in st and not list(tmp_path.iterdir())


def test_record_68_fields(monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    for name in NEW_FLAGS:
        monkeypatch.setenv(name, "true")
    RR.begin()
    state = _ranked_state()
    O.material(state, VIEW)
    rec = RR.build(state, "x")
    adm = {a["label"]: a for a in rec["fit_not_veto"]["admitted"]}
    assert adm["9102 c.p."] == {"label": "9102 c.p.", "grade": 2, "rank": 4, "fit": "no", "candidate": False,
                                "role": "", "shelf": ""}
    assert rec["fit_form_depends"] == {"turned": [], "verdicts": []}
    assert rec["citations_kept"] == [] and "writer_shelves" in rec and "legal_check" in rec
    assert rec["fit_calls"] == []


def test_record_off_no_68_keys(monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    RR.begin()
    rec = RR.build(_ranked_state(), "x")
    for key in ("fit_not_veto", "fit_form_depends", "citations_kept", "writer_shelves", "legal_check", "messages"):
        assert key not in rec


# === each switch alone: only its component ===============================================================================

def test_each_switch_alone_writer_prompt(plan_on, monkeypatch):
    """The writer's messages with each switch alone: FIT_NOT_VETO adds the verdict to an admitted article's status
    line, WRITER_SHELVES gives the shelves; the others leave the writer's prompt as it is."""
    def run():
        st = _c_state()
        st["applicability"]["judgments"][0]["cita_fatti"] = ["S1"]
        st["retrieved"] = [{"article": "9100 c.c."}, {"article": "9101 c.c."}]
        out, seen = T66._write(st, "Il venditore doveva consegnare (art. 9100 c.c.).")
        return seen
    base = run()
    for name in NEW_FLAGS:
        monkeypatch.setenv(name, "true")
        got = run()
        monkeypatch.delenv(name)
        if name in ("FIT_NOT_VETO", "WRITER_SHELVES"):
            assert got != base, name
        else:
            assert got == base, name
