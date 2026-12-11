"""79.19.40.20: (1) the grade cap keeps the top of the fused ranking (GRADE_CAP_BY_RANK, default true) -- the free slots
by fused rank, ties by the article id, the reserved slots unchanged, the grader grading the cap's set only, the trace
giving each cut article its rank and the last one in; (2) the line step's given list and raw reply in the article trace
(scripts/article_trace.py SID --line). Synthetic fixtures only; no model, no graph."""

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

from src.rag import article_trace as T  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402

import article_trace as script  # noqa: E402
from test_v60o import grader  # noqa: E402,F401  (the fixture: the graded check stubbed)
from test_v79_19_36 import _inp  # noqa: E402


def _row(n, rank=None, tier=None, demoted=None, code="c.c."):
    row = {"_article": (str(n), code), "s": {"plain_text": f"testo {n}", "titolo_articolo": f"r{n}"}}
    if rank is not None:
        row["_fused_rank"] = rank
    if tier:
        row["_tier"] = tier
    if demoted:
        row["_demoted"] = list(demoted)
    return row


def _labels(rows):
    return [f"{r['_article'][0]} {r['_article'][1]}" for r in rows if r.get("_article")]


# --- 1b. the cap by fused rank ----------------------------------------------------------------------------------------

def _pool():
    """Ten T2 rows ranked 20-29, one T3 row ranked 13 that the reranker puts last, a demoted row ranked 2, one row no
    search ranked, and a reserved T3 row ranked 90."""
    rows = [_row(2000 + i, rank=20 + i, tier=2) for i in range(10)]
    rows += [_row(1300, rank=13, tier=3), _row(1200, rank=2, tier=3, demoted=["capo_gate"]), _row(5000),
             _row(9000, rank=90, tier=3)]
    rerank = {flow._key(r["_article"]): i for i, r in enumerate(rows)}
    rerank[("1300", "c.c.")] = 99
    return rows, rerank


def test_the_switch_is_on_by_default(monkeypatch):
    assert flow.grade_cap_by_rank() is True
    monkeypatch.setenv("GRADE_CAP_BY_RANK", "false")
    assert flow.grade_cap_by_rank() is False


def test_by_rank_the_free_slots_go_down_the_fused_ranking_whatever_the_tier_the_reranker_or_a_demotion():
    rows, rerank = _pool()
    out, log = flow.grade_cap(rows, ["9000 c.c."], cap=5, reranked=rerank)
    # reserved 9000 first; then rank 2 (demoted: competes by its rank), 13 (T3, the reranker's last), 20, 21
    assert set(_labels(out)) == {"9000 c.c.", "1200 c.c.", "1300 c.c.", "2000 c.c.", "2001 c.c."}
    assert log["by_rank"] is True and log["reserved"] == 1 and log["kept"] == 5
    assert log["last_in"] == {"article": "2001 c.c.", "rank": 21}
    assert log["cut"]["2002 c.c."]["rank"] == 22 and log["cut"]["2002 c.c."]["tier"] == 2
    assert log["cut"]["5000 c.c."]["rank"] is None          # no search ranked it: after every ranked row


def test_off_the_order_of_79_19_40_19_cuts_the_rank_13_article(monkeypatch):
    monkeypatch.setenv("GRADE_CAP_BY_RANK", "false")
    rows, rerank = _pool()
    out, log = flow.grade_cap(rows, ["9000 c.c."], cap=5, reranked=rerank)
    assert "1300 c.c." not in _labels(out)                   # T2 rows ranked 20+ first, the T3 rank 13 cut
    assert log["by_rank"] is False
    assert log["cut"]["1300 c.c."] == {"rank": 13, "tier": 3, "demoted": [], "rerank": 99}
    assert log["last_in"]["rank"] == 23                     # the last of the free slots: a T2 row


def test_a_tie_on_the_fused_rank_goes_by_the_article_id():
    rows = [_row(30, rank=5), _row(4, rank=5), _row(17, rank=5)]
    out, log = flow.grade_cap(rows, [], cap=2)
    assert set(_labels(out)) == {"4 c.c.", "17 c.c."} and log["last_in"] == {"article": "17 c.c.", "rank": 5}
    # the rows' order does not matter
    assert set(_labels(flow.grade_cap(list(reversed(rows)), [], cap=2)[0])) == {"4 c.c.", "17 c.c."}


def test_the_reserved_slots_stay_reserved_and_may_fill_the_cap():
    rows = [_row(1, rank=1), _row(2, rank=2), _row(80, rank=80), _row(81, rank=81)]
    out, log = flow.grade_cap(rows, ["80 c.c."], cap=2, anchors=["81 c.c."])
    assert set(_labels(out)) == {"80 c.c.", "81 c.c."}
    assert log["last_in"] is None and log["reserved"] == 2
    assert {k: v["rank"] for k, v in log["cut"].items()} == {"1 c.c.": 1, "2 c.c.": 2}


def test_the_reranker_no_longer_moves_the_cap_by_rank():
    rows = [_row(i, rank=i) for i in range(1, 7)]
    flipped = {flow._key(r["_article"]): 6 - i for i, r in enumerate(rows)}
    by_rank = flow.grade_cap(rows, [], cap=3, reranked=flipped)[0]
    assert _labels(by_rank) == ["1 c.c.", "2 c.c.", "3 c.c."]
    legacy = flow.grade_cap(rows, [], cap=3, reranked=flipped, by_rank=False)[0]
    assert set(_labels(legacy)) == {"4 c.c.", "5 c.c.", "6 c.c."}


# --- 1b. the grader grades the cap's set ------------------------------------------------------------------------------

def _limits(**more):
    return {"graded": True, "grade_kept": True, "grade_all": True, "rounds": flow.ROUND1_GRADE_ROUNDS,
            "prefilter": 80, "prefilter_keep": ["9 c.p."], **more}


def _grading_rows():
    return [_row(k, code="c.p.") for k in range(1, 10)]


def test_with_cap_labels_only_the_cap_s_set_and_the_keep_list_are_graded(grader):
    calls, _, _ = grader
    with dg.grading_limits(_limits(cap_labels=["1 c.p.", "2 c.p.", "9 c.p."])) as limits:
        rows = dg._filter_applicable_articles("Il caso.", "", _grading_rows(), {})
    graded = {lb for c in calls for lb in c}
    assert graded == {"1 c.p.", "2 c.p.", "9 c.p."}
    assert limits["cap_ungraded"] == [f"{k} c.p." for k in range(3, 9)]
    assert limits["prefilter_dropped"] == []                    # the embedding prefilter cut nothing
    assert len(rows) == 9                                       # past the cap: kept, ungraded
    assert {(_labels([r])[0]) for r in rows if isinstance(r.get("_grade"), int)} == graded
    assert limits["invariant"]["ok"] is True


def test_without_cap_labels_the_grading_is_as_before(grader):
    calls, _, _ = grader
    with dg.grading_limits(_limits()) as limits:
        dg._filter_applicable_articles("Il caso.", "", _grading_rows(), {})
    assert {lb for c in calls for lb in c} == {f"{k} c.p." for k in range(1, 10)}
    assert "cap_ungraded" not in limits


# --- 1c. the trace ----------------------------------------------------------------------------------------------------

def _state_with_cut(by_rank=True):
    return {"retrieved": ["2000 c.c.", "1300 c.c."],
            "grade_funnel": {"capped": ["1300 c.c."], "by_rank": by_rank, "reserved": 1,
                             "cut": {"1300 c.c.": {"rank": 13, "tier": 3, "demoted": ["capo_gate"], "rerank": 99}},
                             "last_in": {"article": "2001 c.c.", "rank": 21}}}


def test_the_trace_gives_a_cut_article_its_rank_and_the_last_one_in():
    state = _state_with_cut(by_rank=False)
    step = next(s for s in T.fate_of("1300 c.c.", state, None, {}, {}) if s["what"] == "grade cap")
    assert step["rank"] == 13 and step["last_in"] == {"article": "2001 c.c.", "rank": 21}
    assert step["tier"] == 3 and step["demoted"] == ["capo_gate"] and step["rerank"] == 99 and step["by_rank"] is False
    text = "\n".join(T.article_lines({"article": "1300 c.c.", "fate": [step]}))
    assert "rango fuso: 13; ultimo ammesso: art. 2001 c.c. (rango 21)" in text
    assert "fascia T3" in text and "retrocesso da capo_gate" in text and "posto del reranker 99" in text


def test_the_trace_says_when_the_reserved_filled_the_cap():
    state = _state_with_cut()
    state["grade_funnel"]["last_in"] = None
    step = next(s for s in T.fate_of("1300 c.c.", state, None, {}, {}) if s["what"] == "grade cap")
    assert "ultimo ammesso: nessuno" in "\n".join(T.article_lines({"article": "1300 c.c.", "fate": [step]}))


def test_an_older_trace_without_the_cut_reads_as_before():
    state = {"grade_funnel": {"capped": ["1300 c.c."]}}
    step = next(s for s in T.fate_of("1300 c.c.", state, None, {}, {}) if s["what"] == "grade cap")
    assert step == {"stage": "cut", "what": "grade cap", "why": "oltre il tetto degli articoli da graduare"}


# --- 2b. the line step's given list and raw reply ---------------------------------------------------------------------

REPLY = '[{"id": "C2", "ruolo": "linea", "perché": "i fatti la provano"}, ' \
        '{"id": "C1", "ruolo": "subordinata", "perché": "in subordine"}]'


def _run(monkeypatch, trace_on=True, reply=REPLY):
    if trace_on:
        monkeypatch.setenv("ARTICLE_TRACE", "true")
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return reply
    return L.analyse(_inp(), call=call), seen


def test_the_given_list_is_the_message_s_order_with_what_each_entry_showed(monkeypatch):
    result, seen = _run(monkeypatch)
    given = result["line_step"]["given"]
    cands = result["line_step"]["candidates"]
    assert [g["id"] for g in given] == [c["id"] for c in cands] + [o["id"] for o in result["line_step"]["others"]]
    assert [g["kind"] for g in given] == ["C"] * len(cands) + ["R"] * len(result["line_step"]["others"])
    message = seen[0]
    at = [message.index(f"[{g['id']}] art. {g['article']}") for g in given]
    assert at == sorted(at)                                     # the list's order is the message's
    c1 = given[0]
    assert c1["text"] and c1["text"] in message and c1["fit_note"] in message
    assert c1["grade_shown"] == f"grado {c1['grade']}" and c1["road"] == cands[0]["road"] and "place" in c1
    r = given[-1]
    assert r["kind"] == "R" and r["text"] == "" and "road" not in r and "fit_note" not in r


def test_the_raw_reply_is_kept_whole_and_the_lines_made_of_it(monkeypatch):
    result, _ = _run(monkeypatch)
    assert result["line_step"]["replies"] == [{"attempt": 1, "status": "ok", "reply": REPLY}]
    state = {"analysis_step": {"line_step": result["line_step"]}}
    steps = T.line_steps(state)
    assert len(steps) == 1 and steps[0]["part"] == "principale"
    assert steps[0]["lead"] == result["line_step"]["lead"] == result["line_step"]["candidates"][1]["article"]
    assert steps[0]["subordinates"] == [result["line_step"]["candidates"][0]["article"]]
    assert T.record(state)["line_step"] == steps


def test_a_malformed_first_reply_and_its_retry_are_both_kept(monkeypatch):
    replies = iter(["non è JSON", REPLY])
    monkeypatch.setenv("ARTICLE_TRACE", "true")
    result = L.analyse(_inp(), call=lambda m, k: next(replies))
    got = result["line_step"]["replies"]
    assert [(x["attempt"], x["status"], x["reply"]) for x in got] == [(1, "malformed", "non è JSON"), (2, "ok", REPLY)]
    assert got[0]["error"]


def test_with_the_trace_off_nothing_is_kept(monkeypatch):
    result, _ = _run(monkeypatch, trace_on=False)
    assert "given" not in result["line_step"] and "replies" not in result["line_step"]
    assert T.line_steps({"analysis_step": {"line_step": result["line_step"]}}) == []


def test_the_civil_part_s_step_is_its_own_entry(monkeypatch):
    result, _ = _run(monkeypatch)
    state = {"analysis_step": {"line_step": result["line_step"], "civil": {"line_step": result["line_step"]}}}
    assert [s["part"] for s in T.line_steps(state)] == ["principale", "civile"]


def test_the_script_prints_the_list_and_the_reply(monkeypatch, tmp_path, capsys):
    result, _ = _run(monkeypatch)
    answer = {"at": "2026-12-11T10:00:00", "articles": [],
              "line_step": T.line_steps({"analysis_step": {"line_step": result["line_step"]}})}
    path = tmp_path / "s1.json"
    path.write_text(json.dumps({"sid": "s1", "answers": [answer, {"at": "x", "articles": []}]}), encoding="utf-8")
    assert script.main([str(path), "--line"]) == 0
    out = capsys.readouterr().out
    c1 = result["line_step"]["candidates"][0]
    assert f"[C1] art. {c1['article']}" in out and "strada: pretesa o istituto del caso" in out
    assert "testo: non dato (solo id, rubrica e grado)" in out          # an R record
    assert "risposta grezza, tentativo 1 (ok):" in out and '"ruolo": "linea"' in out
    assert f"linea: {result['line_step']['lead']}" in out
    assert "passo delle linee: non registrato" in out                    # the second answer had none
    assert out.index("[C1]") < out.index("[C2]") < out.index("[R1]")


def test_round_one_hands_the_cap_s_set_to_the_grader_and_logs_the_cut():
    import inspect
    src = inspect.getsource(flow._retrieve)
    assert 'if cap_log.get("by_rank") else None' in src and 'limits["cap_labels"] = cap_labels' in src
    assert '**{k: cap_log[k] for k in ("by_rank", "reserved", "cut", "last_in")}' in src
    assert '"cap_ungraded": limits["cap_ungraded"]' in src
    assert src.index('limits["cap_labels"] = cap_labels') < src.index("dg._filter_applicable_articles(")
