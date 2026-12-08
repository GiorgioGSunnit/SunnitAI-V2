#!/usr/bin/env python3
"""answer_ledger: from a saved run's logs, one row per answer -- what the pipeline fell back on, and how the lead came
about. Read only: no model, no graph, no import of the answer path; JSON and log files in, a CSV and a short summary out.

    scripts/answer_ledger.py RUN [RUN ...] --out ledger.csv [--summary ledger.md]

RUN is any of:
  a folder         its cases/*.json, else its *.json, and its *.log / *.txt journal files;
  a case record    scripts/diagnose_long.py's (cases/<id>.json: «events» [[event, data, ms]] plus the state's saved keys);
  a state          an answer's interactive state, a session's anchors, a session (anchors «interactive»);
  an events file   {"events": [...]} or a list -- each event [name, data, ...] or {"event": name, "data": {...}};
  a journal file   the lines «[sid=<session>] [VERBOSE:<event>] key=value | ...» (one answer per session id; without
                   ids, one answer per «intake» event). A journal cuts every value at 100 characters but a few keys:
                   what cannot be read back is left empty.

It reads runs of any 79.19.38 to 79.19.40 build. A field a build does not log, or that the given file does not keep,
is left EMPTY -- never guessed. In particular a diagnose_long case record keeps only the «interactive_…» events and
not state["analysis_step"]: the line step's candidates, calls and elements are then empty and the step's degraded paths
come from block_counters alone (the «seen» column says which sources an answer was read from).

Columns (one row per answer):
  source, answer, version, seen       where it was read from; «seen»: state, events, journal, and step (the line
                                      step's own trace was available)
  degraded                            every fallback, timeout, retry, malformed reply and reply cut at its token limit,
                                      «step:kind×n» in the pipeline's order (kinds below); also per kind: n_fallback,
                                      n_timeout, n_retry, n_malformed, n_cut, n_prompt_cut
  candidates, candidates_no_elements  the line step's candidates (ids and articles); those with no elements reading
                                      (79.19.39 builds: line_elements; empty for a build with no such reading)
  lead_settled, charge_rule           user article | first read | rubrica match | grade 3 | none; the charge's rule
  charge_fixed, charge_fixed_why      whether the line step fixed the charge as the «linea» (yes / no), and why not
  lead_step, lead_road                the lead the step chose; the road of its candidate (no grade in it)
  lead_elements, lead_differs         the lead the elements table would give: the candidate whose elements are all
                                      «provato» over any with a «manca»; a tie, or none such, goes to the step's
  amendment_candidates, amendment_lines   candidates / writer lines whose rubrica is an amendment («Modifica …»,
                                      «Modifiche …», «Modificazioni …»)
  texts_given, n_texts_given, texts_cited, n_texts_cited, texts_omitted
                                      the articles given to the writer, those the opinion cites (the build's own
                                      «writer_cited_tiers»: empty when not logged), those the size limit left out
  check_<name>                        each writer check's removals (the count of its entries)
  followup                            a follow-up turn's log: turn, kept, expanded, added, cited outside

Kinds: fallback (a step gave up and something else answered), timeout, retry (a call asked again), malformed (a reply
that could not be read, or was refused by rule), cut (a reply cut at its token limit, or read up to its last complete
item), prompt_cut (material left out of a prompt by a size limit -- not a reply, kept apart).

Never in the output: a grade, a sentence of the case, a model's reply or reason, an error message's text (only its
kind). Every place of the code that takes a degraded path, with the event and field that shows it: docs/answer_ledger.md.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

KINDS = ("fallback", "timeout", "retry", "malformed", "cut", "prompt_cut")
# the steps in the pipeline's order (the «degraded» column's order); a step not listed sorts after them
STEPS = ("intake", "frame", "facts", "first_read", "retrieval", "reranker", "frame_query", "grading", "grade3_reask",
         "fit", "records_link", "rulings_link", "rulings_check", "co_cited", "analysis_step", "line_step",
         "line_step_civil", "line_elements", "writer", "opinion_scope", "claims", "followup_select", "followup_reread",
         "followup_expand", "followup_procedure", "followup_writer", "followup")
SETTLED = ("user article", "first read", "rubrica match", "grade 3", "none")
AMENDMENT_RE = re.compile(r"^\W*modific(?:a|he|azion[ei])\b", re.IGNORECASE)
JOURNAL_RE = re.compile(r"^(?:.*?\[sid=(?P<sid>[^\]]+)\]\s*)?.*?\[VERBOSE:(?P<event>[\w.]+)\](?P<rest>.*)$")
# verbose_logger.FULL_KEYS: printed whole, as JSON
FULL_KEYS = ("facts", "rules", "issues", "traceback", "prompt", "partial_reply", "late_reply", "opinion_text",
             "opinion_checks")
# ai_chat's llm_call names every call «_default_call»: the step by the reply budget it was sent with
BUDGET_STEPS = {200: "followup_select", 450: "line_step", 600: "line_elements", 1100: "records_link",
                1500: "frame", 1800: "fit", 2000: "rulings_link", 2200: "first_read"}
CALL_STEPS = {"read": "first_read", "_link_call": "records_link", "default_call": "rulings_link",
              "extract_facts": "facts", "_select_call": "followup_select"}
ROAD_SETTLED = (("ipotesi di una lettura del caso", "first read"), ("qualificazione alternativa della lettura",
                                                                    "first read"), ("grado 3", "grade 3"))
RULE_SETTLED = {"user_article": "user article", "read_hypothesis": "first read", "rubrica_match": "rubrica match",
                "readings_disagree": "first read", "none": "none"}
CHECK_KEYS = ("articles_removed", "rulings_stripped", "rulings_ungrounded", "terms_flagged", "terms_unmarked_by_known",
              "facts_contested", "date_removed", "bare_marks", "rito_removed", "pena_flagged", "procedibilita_fixed",
              "procedibilita_removed", "repetition_removed", "references_removed", "terms_unknown", "internal_removed",
              "questions_restated", "article_misstated")


# --- reading --------------------------------------------------------------------------------------------------------

class Answer:
    """One answer: where it was read, its events [(name, data)] with the «interactive_» prefix kept, its state."""

    def __init__(self, source: str, name: str, version: str = "", events: Optional[List[Tuple[str, Any]]] = None,
                 state: Optional[Dict[str, Any]] = None, journal: bool = False):
        self.source, self.name, self.version = source, name, version
        self.events = list(events or [])
        self.state = state if isinstance(state, dict) else {}
        self.journal = journal

    def ev(self, name: str) -> List[Dict[str, Any]]:
        """The data of every event of that name, written with or without the «interactive_» prefix."""
        names = {name, f"interactive_{name}"}
        return [d for e, d in self.events if e in names and isinstance(d, dict)]

    def first(self, name: str) -> Dict[str, Any]:
        got = self.ev(name)
        return got[0] if got else {}

    def last(self, name: str) -> Dict[str, Any]:
        got = self.ev(name)
        return got[-1] if got else {}


def _events(raw: Any) -> List[Tuple[str, Any]]:
    out = []
    for e in raw if isinstance(raw, list) else []:
        if isinstance(e, (list, tuple)) and len(e) >= 2 and isinstance(e[0], str):
            out.append((e[0], e[1]))
        elif isinstance(e, dict) and isinstance(e.get("event"), str):
            out.append((e["event"], e.get("data")))
    return out


def _state_of(data: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("anchors"), dict):
        data = data["anchors"]
    if isinstance(data.get("interactive"), dict):
        return data["interactive"]
    keys = ("schema", "opinion_writer", "analysis_step", "block_counters", "charge", "applicability", "working_set")
    return data if any(k in data for k in keys) else None


def _value(key: str, text: str) -> Any:
    """A journal value read back: JSON for the whole keys, a Python literal when the 100 characters held it all;
    else None (cut: not guessed)."""
    text = text.strip()
    if key in FULL_KEYS:
        try:
            return json.loads(text)
        except ValueError:
            return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def read_journal(path: str) -> List[Answer]:
    """The journal's answers: by session id when the lines carry one, else a new answer at each «intake» event."""
    groups: Dict[str, List[Tuple[str, Any]]] = {}
    order: List[str] = []
    n = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = JOURNAL_RE.match(line.rstrip("\n"))
            if not m:
                continue
            event, sid = m.group("event"), m.group("sid")
            if not sid:
                if event == "intake" or not order:
                    n += 1
                sid = f"#{n}"
            data: Dict[str, Any] = {}
            for part in m.group("rest").split(" | "):
                key, eq, value = part.strip().partition("=")
                if eq and re.fullmatch(r"\w+", key) and key != "duration":
                    got = _value(key, value)
                    if got is not None:
                        data[key] = got
            if sid not in groups:
                groups[sid] = []
                order.append(sid)
            groups[sid].append((event, data))
    base = os.path.basename(path)
    return [Answer(path, f"{base}:{sid}", events=groups[sid], journal=True) for sid in order]


def read_json(path: str) -> List[Answer]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    base = os.path.basename(path)
    stem = base[:-5] if base.endswith(".json") else base
    if isinstance(data, list):
        if data and all(isinstance(x, dict) and ("events" in x or _state_of(x)) for x in data):
            return [a for i, x in enumerate(data) for a in _record(x, path, f"{stem}[{i}]")]
        return [Answer(path, stem, events=_events(data))]
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return [a for i, x in enumerate(data["results"]) if isinstance(x, dict)
                for a in _record(x, path, str(x.get("id") or f"{stem}[{i}]"))]
    if isinstance(data, dict) and isinstance(data.get("sessions"), list):
        return [a for s in data["sessions"] if isinstance(s, dict)
                for a in _record(s, path, str(s.get("session_id") or stem))]
    return _record(data, path, stem) if isinstance(data, dict) else []


def _record(data: Dict[str, Any], path: str, name: str) -> List[Answer]:
    state = _state_of(data)
    events = _events(data.get("events"))
    if state is None and not events:
        return []
    version = str(data.get("version") or (state or {}).get("version_built") or "")
    return [Answer(path, str(data.get("id") or name), version if not version.isdigit() else "", events, state)]


def read_path(path: str) -> List[Answer]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "cases", "*.json"))) or sorted(glob.glob(os.path.join(path, "*.json")))
        files += sorted(glob.glob(os.path.join(path, "*.log"))) + sorted(glob.glob(os.path.join(path, "*.txt")))
        return [a for f in files for a in read_path(f)]
    if path.endswith(".json"):
        try:
            return read_json(path)
        except ValueError:
            return read_journal(path)
    return read_journal(path)


# --- the degraded paths (docs/answer_ledger.md: one rule per row of its table) -----------------------------------------------

def _d(d: Any) -> Dict[str, Any]:
    return d if isinstance(d, dict) else {}


def _l(x: Any) -> List[Any]:
    return list(x) if isinstance(x, (list, tuple)) else []


def _n(x: Any) -> int:
    try:
        return int(x or 0)
    except (TypeError, ValueError):
        return 0


def _call_kinds(calls: Any) -> List[str]:
    """The kinds a step's call list shows: each call's status, a second attempt, a reply cut at its limit."""
    out = []
    for c in _l(calls):
        c = _d(c)
        status = str(c.get("status") or "")
        if status == "timeout":
            out.append("timeout")
        elif status == "malformed":
            out.append("malformed")
        elif status and status != "ok":
            out.append("fallback")
        if _n(c.get("attempt")) >= 2 or c.get("retry") or c.get("retried"):
            out.append("retry")
        if c.get("finish_reason") == "length" or c.get("cut") is True:
            out.append("cut")
    return out


def degraded(a: Answer) -> List[Tuple[str, str, int]]:
    """[(step, kind, n)] -- every degraded path the answer's events and state show, each fact counted once (the
    state's record first, the events for what the state does not keep)."""
    got: Counter = Counter()

    def add(step: str, kind: str, n: int = 1) -> None:
        if n > 0:
            got[(step, kind)] += n
    st = a.state
    counters = _d(st.get("block_counters"))
    # intake
    if "error" in _d(st.get("intake")) or any("error" in d for d in a.ev("intake")):
        add("intake", "fallback")
    # frame
    frame = _d(st.get("case_frame")) or a.last("case_frame_read") or a.last("case_frame_held")
    status = str(frame.get("status") or "")
    if status == "timeout" or a.ev("frame_timeout"):
        add("frame", "timeout")
    elif status == "malformed":
        add("frame", "malformed")
    elif status == "failed":
        add("frame", "fallback")
    if _n(frame.get("attempts")) >= 2 or _n(_d(frame.get("counters")).get("frame_retried")):
        add("frame", "retry")
    if status in ("ok", "") and _l(frame.get("fallback")):
        add("frame", "fallback", len(_l(frame.get("fallback"))))
    # first read
    if any(d.get("timed_out") is True for d in a.ev("hypotheses")):
        add("first_read", "timeout")
    skipped = str(_d(_d(st.get("read")).get("topped_up")).get("skipped") or "") or next(
        (str(_d(d.get("topped_up")).get("skipped")) for d in a.ev("first_read_parties")
         if _d(d.get("topped_up")).get("skipped")), "")
    if skipped:
        add("first_read", "timeout" if skipped == "timeout" else "fallback")
    pair = _d(_d(st.get("read")).get("pair")) or a.last("first_read_pair")
    if pair.get("single") is True and pair.get("missing"):
        add("first_read", "timeout" if pair["missing"] == "timeout" else "fallback")
    # any step that raised
    for d in a.ev("step_failed"):
        step = str(d.get("step") or "step")
        step = {"opinion_writer": "writer", "opinion_only": "writer", "followup_turn": "followup",
                "analysis_step_civil": "line_step_civil"}.get(step, "co_cited" if step.startswith("co_cited") else step)
        add(step, "fallback")
    for d in a.ev("pipeline_exception"):
        stage = str(d.get("stage") or "")
        add("grading" if "_graded_batch" in stage else "facts" if "extract_facts" in stage else (stage or "pipeline"),
            "fallback")
    # reranker, retrieval, frame query
    for d in a.ev("rerank_candidates.fallback"):
        add("reranker", "timeout" if str(d.get("error") or "").startswith("TimeoutError") else "fallback")
    over = _d(_d(st.get("timings")).get("step_reserve")).get("over_budget")
    if over is True or (over is None and any(d.get("over_budget") is True for d in a.ev("retrieval_budget"))):
        add("retrieval", "timeout")
    if _d(_d(st.get("frame_query")).get("errors")) or (not st.get("frame_query") and any(
            _d(d.get("errors")) for d in a.ev("frame_query"))):
        add("frame_query", "fallback")
    # grading
    invariant = _d(_d(st.get("grading")).get("invariant")) or a.last("grading_invariant")
    if invariant.get("ok") is False:
        add("grading", "fallback")
    for d in a.ev("case_analysis_applicability"):
        if "batches" in d:
            add("grading", "fallback", _n(d.get("failed_batches")))
            add("grading", "malformed", _n(d.get("incomplete_batches")))
            add("grading", "cut", _n(d.get("cut_replies")))
            add("grading", "retry", _n(d.get("retry_batches")) or (1 if d.get("retried") else 0))
        elif isinstance(d.get("verdicts"), dict):
            add("grading", "fallback", sum(1 for v in d["verdicts"].values() if v in ("ungraded (kept)", "missing")))
    g3 = _d(st.get("grade3_cited"))
    g3s = [g3] if g3 else (a.ev("grade3_cited_round1") or a.ev("grade3_cited"))
    for d in g3s:
        add("grade3_reask", "fallback", len(_l(d.get("errors"))))
        if not _l(d.get("errors")):
            add("grade3_reask", "cut", 1 if _l(d.get("unanswered")) else 0)
    # fit
    fit_state = _d(st.get("applicability"))
    fit_runs = [_d(fit_state.get("timing"))] if _d(fit_state.get("timing")) else a.ev("applicability_fit")
    seen_calls = False
    for run in fit_runs:
        for kind in _call_kinds(run.get("calls")):
            seen_calls = True
            add("fit", kind)
        add("fit", "prompt_cut", _n(_d(run.get("call_cap")).get("calls_capped")))
    if not seen_calls:
        add("fit", "timeout", _n(counters.get("fit_timeouts")))
        add("fit", "retry", _n(counters.get("fit_retried_calls")))
        add("fit", "fallback", _n(counters.get("fit_failed_calls")))
    verdicts = _d(fit_state.get("verdicts")) or _d(a.last("applicability_second_judge").get("verdicts"))
    add("fit", "malformed", sum(1 for v in verdicts.values() if str(_d(v).get("why") or "").startswith(
        "giudizio mancante") or (not seen_calls and str(_d(v).get("why") or "").startswith("risposta non JSON"))))
    # records link
    for d in a.ev("records_link") + [_d(x.get("link")) for x in a.ev("followup_reread")]:
        for t in _l(d.get("topics")):
            err = str(_d(t).get("error") or "")
            if err:
                add("records_link", "timeout" if err.startswith("timeout") else "fallback")
    for d in a.ev("article_requisites_stale"):
        add("records_link", "fallback")
    # rulings
    rec_log = _d(_d(st.get("rulings_record")).get("log"))
    for d in ([rec_log] if rec_log else a.ev("rulings_for_record")):
        link = _d(d.get("link_call"))
        if link.get("ok") is False:
            add("rulings_link", "fallback")
        second = _d(link.get("second_look"))
        if _n(second.get("asked")):
            add("rulings_link", "retry")
        add("rulings_link", "fallback", sum(1 for v in _d(d.get("articles")).values() if _d(v).get("unread") is True))
    check = _d(st.get("rulings_check"))
    for d in ([check] if check else a.ev("rulings_check")):
        if d.get("error"):
            add("rulings_check", "fallback")
        else:
            add("rulings_check", "malformed", sum(1 for x in _l(d.get("dropped"))
                                                  if _d(x).get("why") in ("non risposto", "frase non valida")))
    # the analysis step and the line step: the state's trace, else the events, else the counters
    step = _d(st.get("analysis_step"))
    for name, part in (("line_step", step), ("line_step_civil", _d(step.get("civil")))):
        trace = _d(part.get("line_step"))
        if not part:
            continue
        if str(part.get("status") or "") == "failed" and str(part.get("error") or "").startswith("input:"):
            add("analysis_step", "fallback")
        for kind in _call_kinds(part.get("calls")):
            add(name, kind)
        if trace.get("fallback") is True:
            add(name, "fallback")
        if trace.get("truncated") is True:
            add(name, "cut")
        if trace.get("charge_forced"):
            add(name, "fallback")
        add(name, "malformed", sum(1 for o in _l(trace.get("over_fit_no")) if _d(o).get("outcome") == "refused"))
        add(name, "malformed", len(_l(trace.get("bad_ids"))))
        elements = _d(trace.get("elements"))
        for kind in _call_kinds(elements.get("calls")):
            add("line_elements", kind)
        if elements and str(elements.get("status") or "ok") != "ok" and not _l(elements.get("calls")):
            add("line_elements", "fallback")
        add("line_elements", "fallback", len(_l(elements.get("missing"))))
    if not step:
        traces = a.ev("line_step")
        for trace in traces:
            for kind in _call_kinds(trace.get("calls")):
                add("line_step", kind)
            if trace.get("fallback") is True:
                add("line_step", "fallback")
            if trace.get("truncated") is True:
                add("line_step", "cut")
            if trace.get("charge_forced"):
                add("line_step", "fallback")
            add("line_step", "malformed", sum(1 for o in _l(trace.get("over_fit_no"))
                                              if _d(o).get("outcome") == "refused"))
            add("line_step", "malformed", len(_l(trace.get("bad_ids"))))
        if not traces:              # a case record: the counters alone
            add("line_step", "fallback", _n(counters.get("line_step_fallback")))
            add("line_step", "retry", _n(counters.get("line_step_retried")))
            add("line_step", "cut", _n(counters.get("line_step_truncated")))
            add("line_step", "timeout", _n(counters.get("analysis_timeouts")))
        for d in a.ev("line_elements"):
            for kind in _call_kinds(d.get("calls")):
                add("line_elements", kind)
            add("line_elements", "fallback", len(_l(d.get("missing"))))
        for d in a.ev("analysis_step"):
            if str(d.get("status") or "") == "failed" and str(d.get("error") or "").startswith("input:"):
                add("analysis_step", "fallback")
        for d in a.ev("analysis_step_civil"):
            if str(d.get("status") or "ok") != "ok":
                add("line_step_civil", "fallback")
    for d in a.ev("analysis_step_fallback"):
        add("analysis_step", "fallback")
    for name, kind in (("analysis_step_malformed", "malformed"), ("analysis_step_timeout", "timeout"),
                       ("analysis_step_retry", "retry")):
        add("analysis_step", kind, len(a.ev(name)))
    # the writer
    op = st.get("opinion_writer")
    writers = [op] if isinstance(op, dict) else a.ev("opinion_writer")
    for w in writers:
        text = w.get("text") if "text" in w else w.get("opinion_text")
        scope = _d(w.get("opinion_scope"))
        if text == "" and not scope:
            add("writer", "fallback")
        if w.get("cut") is True:
            add("writer", "cut")
        pick = _d(w.get("writer_pick"))
        add("writer", "cut", sum(1 for x in _l(pick.get("drafts")) if _d(x).get("cut") is True) if not w.get("cut")
            else 0)
        add("writer", "fallback", sum(1 for x in _l(pick.get("drafts")) if _d(x).get("error")))
        add("writer", "prompt_cut", sum(1 for t in _l(w.get("texts")) if _d(t).get("cut") is True
                                        or _d(t).get("omitted") == "total"))
        if scope.get("scope") in ("limited", "none"):
            add("opinion_scope", "fallback")
        if w.get("claims_fallback"):
            add("claims", "fallback")
        if _d(_d(w.get("claims")).get("loop_guard")):
            add("claims", "retry")
    if not isinstance(op, dict):
        for d in a.ev("writer_pick"):
            add("writer", "cut", sum(1 for x in _l(d.get("drafts")) if _d(x).get("cut") is True))
        add("claims", "fallback", len(a.ev("opinion_claims_fallback")))
        add("claims", "retry", len(a.ev("opinion_loop_guard")))
    for d in a.ev("limiting_added"):
        if d.get("error"):
            add("writer", "fallback")
    # any model call cut at its limit (ai_chat's llm_call; _chat_json's llm_reply_cut)
    for d in a.ev("llm_call"):
        if d.get("finish_reason") == "length":
            budget = _n(d.get("max_tokens"))
            add(CALL_STEPS.get(str(d.get("call"))) or BUDGET_STEPS.get(budget) or ("writer" if budget >= 3000 else
                                                                                  f"call:{d.get('call')}"), "cut")
    for d in a.ev("llm_reply_cut"):
        step_ = CALL_STEPS.get(str(d.get("call"))) or f"call:{d.get('call')}"
        add(step_, "retry" if d.get("retried") else "cut")
    # the follow-up
    for d in a.ev("followup"):
        if d.get("how") == "fallback":
            add("followup_select", "fallback")
        if d.get("writer_error"):
            add("followup_writer", "fallback")
    order = {s: i for i, s in enumerate(STEPS)}
    return [(s, k, n) for (s, k), n in sorted(got.items(), key=lambda x: (order.get(x[0][0], len(order)), x[0][0],
                                                                         KINDS.index(x[0][1])))]


# --- the lead ---------------------------------------------------------------------------------------------------------

def _trace(a: Answer) -> Dict[str, Any]:
    """The line step's trace: the state's, else the «line_step» event's (the penal / only view: the first)."""
    return _d(_d(a.state.get("analysis_step")).get("line_step")) or a.first("line_step")


def candidates(a: Answer) -> List[Dict[str, Any]]:
    """[{id, article, rubrica, road}] of the line step's candidates: the state's trace, else «line_candidates», else
    «line_candidate_order»; [] when the run keeps none of them."""
    raw = _l(_trace(a).get("candidates")) or _l(a.first("line_candidates").get("candidates")) or \
        _l(a.first("line_candidate_order").get("candidates"))
    return [{"id": str(c.get("id") or ""), "article": str(c.get("article") or ""),
             "rubrica": str(c.get("rubrica") or ""), "road": str(c.get("road") or ""),
             "table": c.get("elements_table")} for c in raw if isinstance(c, dict) and c.get("article")]


def elements_reading(a: Answer) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """{article: [{id, stato}]} of the candidates' elements reading (79.19.39: line_elements) -- the state's trace,
    else the event; None when the build made none or the run does not keep it (never an empty table guessed)."""
    elements = _d(_trace(a).get("elements"))
    read = elements.get("candidates") if elements else None
    if not isinstance(read, dict):
        ev = a.first("line_elements")
        read = ev.get("candidates") if ev else None
        if not isinstance(read, dict):
            return {} if (elements or ev) else None         # a reading was made and read no candidate
    return {str(k): [_d(x) for x in _l(v)] for k, v in read.items()}


def lead_of(a: Answer) -> str:
    analysis = _d(_d(a.state.get("analysis_step")).get("analysis"))
    lead = str(_d(analysis.get("linea_principale")).get("articolo") or "") or str(_trace(a).get("lead") or "")
    if not lead:
        op = a.state.get("opinion_writer") if isinstance(a.state.get("opinion_writer"), dict) else a.last("opinion_writer")
        lead = str((_l(_d(op).get("lines")) or [""])[0])
    return lead


def lead_road(a: Answer, lead: str) -> str:
    analysis = _d(_d(a.state.get("analysis_step")).get("analysis"))
    road = str(_d(analysis.get("linea_principale")).get("strada") or "")
    if not road:
        road = next((c["road"] for c in candidates(a) if c["article"] == lead), "")
    return re.sub(r",?\s*grado\s+\d\b", "", road).strip() if road.startswith("altro") else road


def charge_of(a: Answer) -> Dict[str, Any]:
    return _d(a.state.get("charge")) or a.last("charge_rule")


def lead_settled(a: Answer, lead: str, road: str) -> str:
    """user article | first read | rubrica match | grade 3 | none -- "" when the run shows neither a lead nor a rule.
    By the lead's road when it is one the step names so; the charge's own rule when the lead is the charge."""
    charge = charge_of(a)
    rule = str(charge.get("rule") or "")
    article = str(charge.get("article") or "")
    stato = str(_d(_d(_d(a.state.get("analysis_step")).get("analysis")).get("linea_principale")).get("stato") or "")
    if not lead and not rule:
        return ""
    if not lead or stato == "da_determinare":
        return "none"
    for start, word in ROAD_SETTLED:
        if road.startswith(start):
            return word
    if article and lead == article and rule in RULE_SETTLED:
        if rule == "user_article" and _l(a.last("charge_rule").get("by_name")) and not _l(a.last("charge_rule").get("user")):
            return "rubrica match"
        return RULE_SETTLED[rule]
    return ""           # a claim's, a matter map's or a contract type's article: none of the five -- left empty


def lead_by_elements(a: Answer, lead: str) -> str:
    """The lead the elements table would give: the one candidate whose elements are all «provato», over any with a
    «manca»; several such, or none, or the step's own among them: the step's. "" without a reading."""
    table = elements_reading(a)
    if table is None or not lead:
        return ""

    def all_proved(items: Sequence[Dict[str, Any]]) -> bool:
        states = [str(x.get("stato") or x.get("esito") or "") for x in items]
        return bool(states) and all(s == "provato" for s in states)
    proved = [article for article, items in table.items() if all_proved(items)]
    if len(proved) == 1 and lead not in proved:
        return proved[0]
    return lead


def charge_fixed(a: Answer) -> Tuple[str, str]:
    fixed = _d(_trace(a).get("charge_fixed")) or a.last("charge_fixed")
    if "fixed" not in fixed:
        return "", ""
    return ("yes" if fixed.get("fixed") else "no"), str(fixed.get("why") or "")


# --- the writer -------------------------------------------------------------------------------------------------------

def writer_of(a: Answer) -> Dict[str, Any]:
    op = a.state.get("opinion_writer")
    return op if isinstance(op, dict) else a.last("opinion_writer")


def amendment(rubrica: Any) -> bool:
    return bool(AMENDMENT_RE.match(str(rubrica or "").strip(" ()")))


def row_of(a: Answer) -> Dict[str, Any]:
    w = writer_of(a)
    checks = _d(w.get("checks") if "checks" in w else w.get("opinion_checks"))
    paths = degraded(a)
    cands = candidates(a)
    table = elements_reading(a)
    lead = lead_of(a)
    road = lead_road(a, lead)
    by_elements = lead_by_elements(a, lead)
    fixed, why = charge_fixed(a)
    texts = [_d(t) for t in _l(w.get("texts"))]
    lines = [str(x) for x in _l(w.get("lines"))]
    rubriche = {str(t.get("label")): t.get("rubrica") for t in texts}
    given = [str(x) for x in _l(w.get("articles"))]
    tiers = w.get("writer_cited_tiers") if isinstance(w.get("writer_cited_tiers"), dict) else \
        (a.last("writer_cited_tiers") or None)
    cited = [k for k in tiers if k in given] if isinstance(tiers, dict) else None
    fu = a.last("followup")
    seen = [x for x, on in (("state", bool(a.state)), ("events", bool(a.events) and not a.journal),
                            ("journal", a.journal), ("step", bool(_trace(a)))) if on]
    row: Dict[str, Any] = {
        "source": a.source, "answer": a.name, "version": a.version, "seen": "+".join(seen),
        "degraded": "; ".join(f"{s}:{k}" + (f"×{n}" if n > 1 else "") for s, k, n in paths),
        **{f"n_{k}": sum(n for _, kind, n in paths if kind == k) for k in KINDS},
        "candidates": "; ".join(f"{c['id']} {c['article']}".strip() for c in cands),
        "candidates_no_elements": "" if table is None else "; ".join(
            c["article"] for c in cands if not table.get(c["article"])),
        "lead_settled": lead_settled(a, lead, road), "charge_rule": str(charge_of(a).get("rule") or ""),
        "charge_fixed": fixed, "charge_fixed_why": why,
        "lead_step": lead, "lead_road": road, "lead_elements": by_elements,
        "lead_differs": "" if not by_elements else ("yes" if by_elements != lead else "no"),
        "amendment_candidates": "; ".join(c["article"] for c in cands if amendment(c["rubrica"])),
        "amendment_lines": "; ".join(x for x in lines if amendment(rubriche.get(x))),
        "texts_given": "; ".join(given), "n_texts_given": len(given) if w else "",
        "texts_cited": "" if cited is None else "; ".join(cited), "n_texts_cited": "" if cited is None else len(cited),
        "texts_omitted": "; ".join(str(x) for x in _l(w.get("omitted"))),
    }
    for key in CHECK_KEYS + tuple(sorted(k for k in checks if k not in CHECK_KEYS and k != "rulings_cited")):
        value = checks.get(key)
        row[f"check_{key}"] = "" if key not in checks else (len(value) if isinstance(value, (list, dict)) else _n(value))
    row["followup"] = "" if not fu else "; ".join(f"{k}={fu.get(k)}" for k in (
        "turn", "kept", "expanded", "added", "cited_outside_subset") if k in fu)
    return row


# --- output -----------------------------------------------------------------------------------------------------------

def summary(rows: Sequence[Dict[str, Any]], answers: Sequence[Answer]) -> str:
    by: Counter = Counter()
    hit: Counter = Counter()
    for a in answers:
        seen = set()
        for step, kind, n in degraded(a):
            by[(step, kind)] += n
            seen.add((step, kind))
        hit.update(seen)
    order = {s: i for i, s in enumerate(STEPS)}
    lines = ["# Answer ledger", "", f"{len(rows)} answers.", "",
             "Read from: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["seen"] or "nothing" for r in rows).items())) + ".",
             "", "## Degraded paths by step", "", "| step | kind | times | answers |", "|---|---|---|---|"]
    lines += [f"| {s} | {k} | {n} | {hit[(s, k)]} |" for (s, k), n in sorted(
        by.items(), key=lambda x: (order.get(x[0][0], len(order)), x[0][0], KINDS.index(x[0][1])))] or ["| — | — | 0 | 0 |"]
    clean = sum(1 for r in rows if not r["degraded"])
    lines += ["", f"Answers with no degraded path shown: {clean} of {len(rows)}.", "", "## Lead", ""]
    settled = Counter(r["lead_settled"] or "(not shown)" for r in rows)
    lines.append("How the lead was settled: " + ", ".join(f"{k} {v}" for k, v in sorted(settled.items())) + ".")
    fixed = Counter(r["charge_fixed"] or "(not shown)" for r in rows)
    lines.append("Charge fixed: " + ", ".join(f"{k} {v}" for k, v in sorted(fixed.items())) + ".")
    with_table = [r for r in rows if r["lead_elements"]]
    lines.append(f"Elements table read for {len(with_table)} answers; its lead differs from the step's in "
                 f"{sum(1 for r in with_table if r['lead_differs'] == 'yes')}.")
    lines.append(f"Answers with a candidate that has no elements reading: "
                 f"{sum(1 for r in rows if r['candidates_no_elements'])}.")
    lines.append(f"Answers with an amendment rubrica among the candidates: "
                 f"{sum(1 for r in rows if r['amendment_candidates'])}; among the writer's lines: "
                 f"{sum(1 for r in rows if r['amendment_lines'])}.")
    lines += ["", "## Writer", ""]
    wrote = [r for r in rows if r["n_texts_given"] != ""]
    lines.append(f"Answers with a writer record: {len(wrote)}; texts given, total {sum(r['n_texts_given'] for r in wrote)}; "
                 f"texts cited, total {sum(r['n_texts_cited'] for r in wrote if r['n_texts_cited'] != '')} "
                 f"(logged for {sum(1 for r in wrote if r['n_texts_cited'] != '')} answers).")
    checks = sorted({k for r in rows for k in r if k.startswith("check_")})
    totals = [(k[6:], sum(r.get(k) or 0 for r in rows if r.get(k) != ""), sum(1 for r in rows if r.get(k) not in ("", 0, None)))
              for k in checks]
    lines += ["", "| check | removals | answers |", "|---|---|---|"]
    lines += [f"| {k} | {n} | {m} |" for k, n, m in totals if n] or ["| — | 0 | 0 |"]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="saved runs: folders, case records, states, events files, journal files")
    ap.add_argument("--out", required=True, help="the CSV, one row per answer")
    ap.add_argument("--summary", help="the summary (markdown); default: printed")
    args = ap.parse_args(argv)
    answers = [a for path in args.runs for a in read_path(path)]
    rows = [row_of(a) for a in answers]
    fields: List[str] = []
    for r in rows or [{}]:
        fields += [k for k in r if k not in fields]
    for r in rows:              # a check one answer's build has and another's has not: empty, not 0
        for k in fields:
            r.setdefault(k, "")
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    text = summary(rows, answers)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)
    print(f"{len(rows)} answers; {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
