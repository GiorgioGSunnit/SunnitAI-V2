"""v79.19.26: the judges one call at a time behind SEQUENTIAL_JUDGES (default false) -- the grader's calls and the
grade-3 re-ask's (dg.graded_workers(): 1 in place of GRADED_WORKERS' 6) and the fit's (1 in place of «concurrency», 4);
off, the pools of 79.19.25. Either way each fit call has deadline_s of its own, from its own start
(applicability.calls_each_timed). Synthetic fixtures only; every call stubbed, no model.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import applicability as ap  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import deterministic_calls  # noqa: E402
import test_v79_13_applicability as A13  # noqa: E402

FLAG = deterministic_calls.SEQUENTIAL_FLAG


class InFlight:
    """The stubbed calls: how many, and the most in flight at once."""

    def __init__(self, seconds):
        self.lock, self.now, self.most, self.calls, self.seconds = threading.Lock(), 0, 0, 0, seconds

    def hold(self):
        with self.lock:
            self.now += 1
            self.calls += 1
            self.most = max(self.most, self.now)
        time.sleep(self.seconds)
        with self.lock:
            self.now -= 1


@pytest.fixture
def judges(monkeypatch):
    """The flag and the pools as their defaults give them (the all-flags run sets GRADER_VOTE, here off)."""
    for name in (FLAG, dg.GRADED_WORKERS_ENV, dg.GRADER_VOTE_FLAG):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(dg.GRADED_BATCH_ENV, "12")           # v79.19.29 (B1): the batches of 79.19.28
    return monkeypatch


def test_off_by_default_the_pools_as_before_and_on_one_call_at_a_time(judges):
    assert not deterministic_calls.sequential() and deterministic_calls.workers(4) == 4 and dg.graded_workers() == 6
    judges.setenv(dg.GRADED_WORKERS_ENV, "4")
    assert dg.graded_workers() == 4
    judges.setenv(FLAG, "true")
    assert dg.graded_workers() == 1 and deterministic_calls.workers(4) == 1   # the flag decides, GRADED_WORKERS beneath


@pytest.mark.parametrize("setting,most", [("true", 1), (None, 6)])
def test_the_grader_s_calls(judges, setting, most):
    if setting:
        judges.setenv(FLAG, setting)
    seen = InFlight(0.03)

    def batch(case, texts, retry=False, *a, **k):
        seen.hold()
        return {label: {"grade": "2"} for label in texts}, ""
    judges.setattr(dg, "_graded_batch", batch)
    texts = {f"{1000 + i} c.c.": "Testo inventato." for i in range(dg._APPLICABILITY_BATCH * 8)}
    got, ungraded = dg._graded_verdicts("Un caso inventato.", texts)
    assert ungraded == [] and len(got) == len(texts) and seen.calls == 8 and seen.most == most


@pytest.mark.parametrize("setting,most", [("true", 1), (None, 2)])
def test_the_grade3_re_ask_s_calls(judges, setting, most):
    if setting:
        judges.setenv(FLAG, setting)
    seen = InFlight(0.05)

    def chat(messages, max_tokens=None, **kwargs):
        seen.hold()
        return json.dumps([{"a": f"A{i}", "frase": "S1", "questione": "la vendita"} for i in range(1, 13)])
    judges.setattr(dg, "_chat", chat)
    labels = [f"art. {1400 + i} c.c." for i in range(dg._APPLICABILITY_BATCH * 2)]
    verdicts = {f"k{i}": {"article": label, "grade": 3} for i, label in enumerate(labels)}
    log = dg._cited_threes("Mario Rossi ha venduto un'auto usata. Il motore era guasto.", "", verdicts,
                           {label: "Testo inventato." for label in labels})
    assert log["calls"] == 2 and sorted(log["kept"]) == sorted(labels) and seen.most == most


def _fit(judges, deadline, seconds, norms):
    cfg = dict(ap.config(), deadline_s=deadline)
    judges.setattr(ap, "config", lambda: cfg)
    seen = InFlight(seconds)

    def reply_for(labels):
        seen.hold()
        return A13._reply(*[A13._item(label, "si", "Tizio e Caio (S1): «Chiunque partecipa a una rissa».",
                                      cn=[f"A{ap.article_token(label)}.1"]) for label in labels])
    norms = [dict(A13.RISSA, article=f"{100 + i} c.p.", elements=[]) for i in range(norms)]
    return ap.judge(norms, A13.FACTS_RISSA, "imputato", call=A13._fake(reply_for)), seen


def test_the_fit_s_calls_each_with_the_deadline_of_its_own(judges):
    """24 norms, 3 calls of 0.2 s against a 0.3 s deadline: one at a time (on), 0.6 s for the three and none cut -- the
    deadline is each call's, not the step's; off, the three at once as before."""
    judges.setenv(FLAG, "true")
    res, seen = _fit(judges, 0.3, 0.2, 24)
    assert seen.calls == 3 and seen.most == 1
    assert res["counters"]["fit_timeouts"] == 0 and res["counters"]["fit_si"] == 24
    assert res["timing"]["total_s"] >= 0.6
    judges.delenv(FLAG)
    res, seen = _fit(judges, 0.3, 0.2, 24)
    assert seen.most == 3 and res["counters"]["fit_timeouts"] == 0 and res["timing"]["total_s"] < 0.4


@pytest.mark.parametrize("setting", ["true", None])
def test_a_late_fit_call_is_cut_at_its_own_deadline_and_the_next_still_goes(judges, setting):
    """One at a time: 2 calls of 1 s against 0.2 s each -- the first cut at 0.2 s, the second sent then and cut at
    0.4 s. At once: both sent at 0, both cut at 0.2 s. Never a call held past its own deadline. v79.19.34: each then
    retried once with half its material (two calls of 4 norms each, cut at 0.2 s too): one at a time 4 more x 0.2 s,
    at once 2 x 0.2 s."""
    if setting:
        judges.setenv(FLAG, setting)
    t0 = time.time()
    res, seen = _fit(judges, 0.2, 1.0, 16)
    took = time.time() - t0
    assert res["counters"]["fit_timeouts"] == 2 and seen.calls == 6 and res["counters"]["fit_retried_calls"] == 4
    assert all(c["status"] == "timeout" and 0.2 <= c["seconds"] < 0.35 for c in res["timing"]["calls"])
    assert (1.2 <= took < 1.6) if setting else (0.6 <= took < 0.9)


def test_calls_each_timed_keeps_the_jobs_order_and_never_waits_for_an_abandoned_call():
    def job(seconds, n):
        return lambda: (time.sleep(seconds), {"status": "ok", "seconds": seconds, "items": {}, "error": "", "n": n})[1]
    t0 = time.time()
    got = ap.calls_each_timed([job(0.05, 0), job(2.0, 1), job(0.05, 2), job(0.05, 3)], workers=1, deadline=0.3)
    assert [g["status"] for g in got] == ["ok", "timeout", "ok", "ok"] and [got[i]["n"] for i in (0, 2, 3)] == [0, 2, 3]
    assert time.time() - t0 < 0.7                                    # the 2 s call abandoned at 0.35 s, its place given
