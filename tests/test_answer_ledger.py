"""scripts/answer_ledger.py -- one row per answer from a saved run's logs. Invented records only (articles 901-905
c.c., 9901 c.p.; invented rubriche); no model, no graph."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "answer_ledger.py"
spec = importlib.util.spec_from_file_location("answer_ledger_script", SCRIPT)
L = importlib.util.module_from_spec(spec)
sys.modules["answer_ledger_script"] = L
spec.loader.exec_module(L)

CASE_SENTENCE = "La Tessitura Blu ha ordinato cinque telai"


def _state(**over):
    """A 79.19.40 state after an opinion: the line step's trace, the fit, the writer."""
    state = {
        "schema": 1,
        "charge": {"article": "9901 c.p.", "rule": "user_article"},
        "block_counters": {"fit_timeouts": 1},
        "case_frame": {"status": "ok", "attempts": 2, "fallback": ["stadio"], "counters": {"frame_retried": 1}},
        "applicability": {"timing": {"calls": [{"status": "timeout", "error": "oltre 20.0 s"},
                                               {"status": "ok", "retry": True}, {"status": "malformed"}],
                                     "call_cap": {"calls_capped": 1}},
                          "verdicts": {"902 c.c.": {"fit": "no", "why": "giudizio mancante nella risposta"}}},
        "analysis_step": {
            "status": "ok",
            "calls": [{"attempt": 1, "status": "malformed", "error": f"nessun array JSON: {CASE_SENTENCE}",
                       "finish_reason": "length", "max_tokens": 450, "reply": CASE_SENTENCE},
                      {"attempt": 2, "status": "ok"}],
            "line_step": {
                "candidates": [{"id": "C1", "article": "9901 c.p.", "rubrica": "Sottrazione di telai",
                                "road": "addebito definito", "grade": 3},
                               {"id": "C2", "article": "902 c.c.", "rubrica": "Modifiche all'articolo 901",
                                "road": "grado 3", "grade": 3}],
                "lead": "9901 c.p.", "fallback": False, "truncated": True, "retry_note": "…",
                "over_fit_no": [{"id": "C2", "outcome": "refused"}, {"id": "C2", "outcome": "esclusa"}],
                "charge_fixed": {"id": "C1", "article": "9901 c.p.", "fixed": True, "why": ""}},
            "analysis": {"linea_principale": {"articolo": "9901 c.p.", "strada": "addebito definito",
                                              "stato": "verificata", "tesi": CASE_SENTENCE}}},
        "opinion_writer": {
            "text": "Parere.", "articles": ["9901 c.p.", "902 c.c.", "903 c.c."], "lines": ["9901 c.p.", "902 c.c."],
            "omitted": ["905 c.c."],
            "texts": [{"label": "9901 c.p.", "rubrica": "Sottrazione di telai", "status": "linea verificata"},
                      {"label": "902 c.c.", "rubrica": "Modifiche all'articolo 901", "status": "grado 3"},
                      {"label": "903 c.c.", "rubrica": "Scioglimento", "cut": True},
                      {"label": "905 c.c.", "rubrica": "", "omitted": "total"}],
            "writer_cited_tiers": {"9901 c.p.": "Linee", "903 c.c.": "Confermati", "2946 c.c.": "nessun gruppo"},
            "checks": {"articles_removed": [{"sentence": CASE_SENTENCE}, {"sentence": "x"}], "rulings_stripped": [],
                       "terms_flagged": [{"term": "x"}], "rulings_cited": ["Cass. 1/2020"]}},
    }
    state.update(over)
    return state


def _row(answer):
    return L.row_of(answer)


def test_a_state_gives_every_degraded_path_by_step_and_kind():
    a = L.Answer("s.json", "s", state=_state())
    got = {(s, k): n for s, k, n in L.degraded(a)}
    assert got == {("frame", "retry"): 1, ("frame", "fallback"): 1,
                   ("fit", "timeout"): 1, ("fit", "retry"): 1, ("fit", "malformed"): 2, ("fit", "prompt_cut"): 1,
                   ("line_step", "malformed"): 2, ("line_step", "retry"): 1, ("line_step", "cut"): 2,
                   ("writer", "prompt_cut"): 2}
    row = _row(a)
    assert row["degraded"].startswith("frame:fallback; frame:retry; fit:timeout; fit:retry; fit:malformed×2")
    assert (row["n_timeout"], row["n_retry"], row["n_malformed"], row["n_cut"], row["n_prompt_cut"]) == (1, 3, 4, 2, 3)
    assert row["seen"] == "state+step"


def test_the_lead_how_it_was_settled_and_the_charge():
    row = _row(L.Answer("s.json", "s", state=_state()))
    assert (row["lead_step"], row["lead_road"], row["lead_settled"], row["charge_rule"]) == (
        "9901 c.p.", "addebito definito", "user article", "user_article")
    assert (row["charge_fixed"], row["charge_fixed_why"]) == ("yes", "")
    assert row["candidates"] == "C1 9901 c.p.; C2 902 c.c."
    # a build with no elements reading: empty, not «all candidates»
    assert (row["candidates_no_elements"], row["lead_elements"], row["lead_differs"]) == ("", "", "")

    def settled(rule, lead="9901 c.p.", road="addebito definito", **charge):
        st = _state(charge={"article": "9901 c.p.", "rule": rule, **charge})
        st["analysis_step"]["analysis"]["linea_principale"].update(articolo=lead, strada=road)
        st["analysis_step"]["line_step"]["lead"] = lead
        return _row(L.Answer("s", "s", state=st))["lead_settled"]
    assert settled("read_hypothesis") == "first read" and settled("rubrica_match") == "rubrica match"
    assert settled("user_article", "902 c.c.", "grado 3") == "grade 3"
    assert settled("none", "902 c.c.", "ipotesi di una lettura del caso") == "first read"
    assert settled("user_article", "903 c.c.", "pretesa o istituto del caso") == ""     # none of the five: empty
    none = _state()
    none["analysis_step"]["analysis"]["linea_principale"] = {"articolo": "", "stato": "da_determinare"}
    none["analysis_step"]["line_step"]["lead"] = ""
    none["opinion_writer"]["lines"] = []
    assert _row(L.Answer("s", "s", state=none))["lead_settled"] == "none"
    named = L.Answer("s", "s", state=_state(), events=[("interactive_charge_rule", {
        "article": "9901 c.p.", "rule": "user_article", "by_name": ["9901 c.p."], "user": []})])
    assert _row(named)["lead_settled"] == "rubrica match"                 # named by its rubrica in the user's words
    unfixed = _state()
    unfixed["analysis_step"]["line_step"]["charge_fixed"] = {"fixed": False, "why": "hypothesis"}
    assert _row(L.Answer("s", "s", state=unfixed))["charge_fixed"] == "no"
    altro = _state()
    altro["analysis_step"]["analysis"]["linea_principale"]["strada"] = "altro, grado 2"
    assert _row(L.Answer("s", "s", state=altro))["lead_road"] == "altro"   # never a grade


def test_the_elements_table_s_lead_and_the_candidates_with_no_reading():
    st = _state()
    trace = st["analysis_step"]["line_step"]
    trace["candidates"].append({"id": "C3", "article": "903 c.c.", "rubrica": "Scioglimento", "road": "grado 3"})
    trace["elements"] = {"status": "ok", "missing": ["903 c.c."], "candidates": {
        "9901 c.p.": [{"id": "E1", "stato": "provato"}, {"id": "E2", "stato": "manca"}],
        "902 c.c.": [{"id": "E1", "stato": "provato"}, {"id": "E2", "stato": "provato"}]},
        "calls": [{"id": "C3", "attempt": 1, "status": "timeout"}, {"id": "C3", "attempt": 2, "status": "malformed",
                                                                    "cut": True}]}
    row = _row(L.Answer("s", "s", state=st))
    assert row["candidates_no_elements"] == "903 c.c."
    assert (row["lead_step"], row["lead_elements"], row["lead_differs"]) == ("9901 c.p.", "902 c.c.", "yes")
    got = {(s, k): n for s, k, n in L.degraded(L.Answer("s", "s", state=st))}
    assert got[("line_elements", "timeout")] == 1 and got[("line_elements", "malformed")] == 1
    assert got[("line_elements", "retry")] == 1 and got[("line_elements", "cut")] == 1
    assert got[("line_elements", "fallback")] == 1                         # the candidate not read
    # a tie, or the step's own among the all-«provato»: the step's
    trace["elements"]["candidates"]["9901 c.p."][1]["stato"] = "provato"
    row = _row(L.Answer("s", "s", state=st))
    assert (row["lead_elements"], row["lead_differs"]) == ("9901 c.p.", "no")
    trace["elements"]["candidates"] = {"9901 c.p.": [{"stato": "manca"}], "902 c.c.": [{"stato": "contestato"}]}
    assert _row(L.Answer("s", "s", state=st))["lead_elements"] == "9901 c.p."      # none all «provato»: the step's


def test_amendment_rubriche_and_the_writer_s_texts_and_checks():
    row = _row(L.Answer("s", "s", state=_state()))
    assert row["amendment_candidates"] == "902 c.c." and row["amendment_lines"] == "902 c.c."
    assert L.amendment("Modifica dell'articolo 5") and L.amendment("(Modificazioni al codice)")
    assert not L.amendment("Scioglimento") and not L.amendment("Effetti della modifica")
    assert (row["texts_given"], row["n_texts_given"]) == ("9901 c.p.; 902 c.c.; 903 c.c.", 3)
    assert (row["texts_cited"], row["n_texts_cited"], row["texts_omitted"]) == ("9901 c.p.; 903 c.c.", 2, "905 c.c.")
    assert (row["check_articles_removed"], row["check_rulings_stripped"], row["check_terms_flagged"]) == (2, 0, 1)
    assert row["check_date_removed"] == "" and "check_rulings_cited" not in row    # not logged: empty, not 0
    bare = _state()
    del bare["opinion_writer"]["writer_cited_tiers"]
    row = _row(L.Answer("s", "s", state=bare))
    assert (row["texts_cited"], row["n_texts_cited"]) == ("", "")                 # not logged by the build: empty


def test_no_grade_and_no_case_text_reach_the_output(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps(_state()), encoding="utf-8")
    out, md = tmp_path / "l.csv", tmp_path / "l.md"
    assert L.main([str(path), "--out", str(out), "--summary", str(md)]) == 0
    text = out.read_text(encoding="utf-8") + md.read_text(encoding="utf-8")
    assert CASE_SENTENCE not in text and "Tessitura" not in text and "nessun array JSON" not in text
    assert "grado" not in text.replace("grade 3", "") and "linea verificata" not in text
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["answer"] == "state" and rows[0]["lead_step"] == "9901 c.p."
    summary = md.read_text(encoding="utf-8")
    assert "| line_step | malformed | 2 | 1 |" in summary and "| articles_removed | 2 | 1 |" in summary
    assert "How the lead was settled: user article 1." in summary


def test_a_case_record_without_the_step_s_trace_leaves_its_columns_empty(tmp_path):
    """A diagnose_long case record: «interactive_…» events and the state's saved keys -- no analysis_step."""
    record = {"id": "c_telai", "kind": "interactive", "version": "79.19.38+92d9ee8",
              "charge": {"article": "9901 c.p.", "rule": "read_hypothesis"},
              "block_counters": {"line_step_fallback": 1, "line_step_retried": 1, "analysis_timeouts": 1},
              "opinion_writer": {"text": "", "error": "TimeoutError: x", "articles": [], "lines": ["9901 c.p."]},
              "events": [["intake", {"error": "boom"}, None],
                         ["interactive_hypotheses", {"n": 0, "timed_out": True}, 12.0],
                         ["interactive_step_failed", {"step": "co_cited_query", "error": "x", "traceback": "…"}, None],
                         ["interactive_records_link", {"topics": [{"topic": "t", "error": "timeout 20s"},
                                                                  {"topic": "u", "error": "ValueError: x"}]}, 5.0],
                         ["interactive_rulings_check", {"error": "", "dropped": [{"why": "non risposto"},
                                                                                {"why": "estraneo al caso"}]}, None],
                         ["interactive_grading_invariant", {"ok": False, "why": "missing"}, None],
                         ["interactive_rerank_candidates.fallback", {"error": "TimeoutError: reranker: 5 s"}, None]]}
    cases = tmp_path / "run" / "cases"
    cases.mkdir(parents=True)
    (cases / "c_telai.json").write_text(json.dumps(record), encoding="utf-8")
    answers = L.read_path(str(tmp_path / "run"))
    assert [(a.name, a.version) for a in answers] == [("c_telai", "79.19.38+92d9ee8")]
    got = {(s, k): n for s, k, n in L.degraded(answers[0])}
    assert got == {("intake", "fallback"): 1, ("first_read", "timeout"): 1, ("reranker", "timeout"): 1,
                   ("grading", "fallback"): 1, ("records_link", "timeout"): 1, ("records_link", "fallback"): 1,
                   ("rulings_check", "malformed"): 1, ("co_cited", "fallback"): 1,
                   ("line_step", "fallback"): 1, ("line_step", "retry"): 1, ("line_step", "timeout"): 1,
                   ("writer", "fallback"): 1}
    row = _row(answers[0])
    assert row["seen"] == "state+events" and row["candidates"] == "" and row["charge_fixed"] == ""
    assert (row["lead_step"], row["lead_settled"], row["lead_road"]) == ("9901 c.p.", "first read", "")
    assert row["check_articles_removed"] == ""                           # the failed writer logged no checks


def test_events_of_the_unprefixed_modules_are_read_when_a_run_keeps_them():
    events = [("line_candidates", {"candidates": [{"id": "C1", "article": "901 c.c.", "rubrica": "Modifica del 901",
                                                   "road": "grado 3", "grade": 3}], "others": []}),
              ("line_step", {"status": "failed", "fallback": True, "lead": "901 c.c.", "truncated": False,
                             "calls": [{"attempt": 1, "status": "timeout"}, {"attempt": 2, "status": "timeout"}],
                             "charge_fixed": {}}),
              ("charge_fixed", {"id": "C1", "fixed": False, "why": "fit_no"}),
              ("applicability_fit", {"calls": [{"status": "failed"}], "call_cap": {}}),
              ("llm_call", {"call": "_default_call", "finish_reason": "length", "max_tokens": 5000}),
              ("llm_call", {"call": "_default_call", "finish_reason": "stop", "max_tokens": 450}),
              ("llm_reply_cut", {"call": "read", "max_tokens": 2200, "salvaged": True}),
              ("followup", {"turn": 2, "kept": 2, "expanded": False, "added": 0, "cited_outside_subset": 0,
                            "how": "fallback", "writer_error": "TimeoutError: x", "set_size": 9}),
              ("interactive_opinion_writer", {"opinion_text": "Parere.", "articles": ["901 c.c."], "lines": ["901 c.c."],
                                              "texts": [{"label": "901 c.c.", "rubrica": "Modifica del 901"}],
                                              "opinion_checks": {"rito_removed": [{"x": 1}]},
                                              "opinion_scope": {"scope": "limited", "reasons": [{"code": "step_cut"}]}})]
    a = L.Answer("e.json", "e", events=events)
    got = {(s, k): n for s, k, n in L.degraded(a)}
    assert got == {("first_read", "cut"): 1, ("fit", "fallback"): 1, ("line_step", "timeout"): 2,
                   ("line_step", "retry"): 1, ("line_step", "fallback"): 1, ("writer", "cut"): 1,
                   ("opinion_scope", "fallback"): 1, ("followup_select", "fallback"): 1,
                   ("followup_writer", "fallback"): 1}
    row = _row(a)
    assert (row["charge_fixed"], row["charge_fixed_why"], row["amendment_candidates"], row["amendment_lines"]) == (
        "no", "fit_no", "901 c.c.", "901 c.c.")
    assert row["check_rito_removed"] == 1 and row["seen"] == "events+step"
    assert row["followup"] == "turn=2; kept=2; expanded=False; added=0; cited_outside_subset=0"


def test_a_journal_is_read_by_session_and_a_cut_value_is_left_empty(tmp_path):
    long_list = "[" + ", ".join("{'attempt': %d, 'status': 'malformed', 'error': 'x'}" % i for i in range(9))
    lines = [
        "Dec 08 10:00:01 host app[1]: [sid=aaa] [VERBOSE:intake] | deliverable='parere'",
        "Dec 08 10:00:02 host app[1]: [sid=aaa] [VERBOSE:interactive_hypotheses] | n=0 | timed_out=True",
        "Dec 08 10:00:03 host app[1]: [sid=bbb] [VERBOSE:intake] | deliverable='parere' | error='boom'",
        f"Dec 08 10:00:04 host app[1]: [sid=aaa] [VERBOSE:line_step] | status='failed' | fallback=True | calls={long_list[:100]}",
        'Dec 08 10:00:05 host app[1]: [sid=aaa] [VERBOSE:interactive_opinion_writer] duration=3.0ms | '
        'opinion_checks={"articles_removed": [{"a": 1}]} | articles=[\'901 c.c.\'] | lines=[\'901 c.c.\']',
        "Dec 08 10:00:06 host app[1]: some other line",
    ]
    path = tmp_path / "journal.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    answers = L.read_path(str(path))
    assert [a.name for a in answers] == ["journal.log:aaa", "journal.log:bbb"]
    got = {(s, k): n for s, k, n in L.degraded(answers[0])}
    assert got == {("first_read", "timeout"): 1, ("line_step", "fallback"): 1}     # the cut «calls»: not read, not guessed
    assert L.degraded(answers[1]) == [("intake", "fallback", 1)]
    row = _row(answers[0])
    assert row["seen"] == "journal+step" and row["check_articles_removed"] == 1 and row["lead_step"] == "901 c.c."
    plain = tmp_path / "plain.log"
    plain.write_text("[VERBOSE:intake] | x=1\n[VERBOSE:interactive_hypotheses] | timed_out=True\n"
                     "[VERBOSE:intake] | x=2\n", encoding="utf-8")
    assert [a.name for a in L.read_path(str(plain))] == ["plain.log:#1", "plain.log:#2"]


def test_sessions_results_and_event_lists_are_read(tmp_path):
    sessions = tmp_path / "sessions.json"
    sessions.write_text(json.dumps({"sessions": [{"session_id": "s1", "anchors": {"interactive": _state()}},
                                                 {"session_id": "s2", "anchors": {}}]}), encoding="utf-8")
    assert [a.name for a in L.read_path(str(sessions))] == ["s1"]
    events = tmp_path / "events.json"
    events.write_text(json.dumps({"events": [{"event": "intake", "data": {"error": "x"}}]}), encoding="utf-8")
    assert L.degraded(L.read_path(str(events))[0]) == [("intake", "fallback", 1)]
    empty = tmp_path / "other.json"
    empty.write_text(json.dumps({"hello": 1}), encoding="utf-8")
    assert L.read_path(str(empty)) == []


def test_the_script_imports_nothing_of_the_answer_path():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "from src" not in source and "import src" not in source and "neo4j" not in source.split('"""', 2)[2]
