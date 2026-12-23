"""79.19.40.60 (part 2, JUDGING_FIXED, default off): a judging call answers the same way every time.

Found before this part (the report's): under DETERMINISTIC_CALLS (default true) every call already goes at temperature 0
with the seed (ai_chat._call_chat for a call leaving its sampling to the model; case_frame, request_blueprint,
applicability, analysis_step and line_step bind their own kwargs from deterministic_calls.sampling); none sends top_p;
two calls sample above 0 with no seed -- the thesis call (lawyer_method.sampling, 0.7, through call_chat_n) and
protected_sources' paraphrase (0.3). vLLM decodes at temperature 0 greedily and reads the seed only when it samples. The
other sources of difference: the grader's batches merged as they arrive (defensive_generation._graded_verdicts,
FIRST_COMPLETED: the merged grades' order and the logged first problem by arrival), the rulings' fetch ordered with no
unique key before its LIMIT (rulings.FETCH_QUERY / FETCH_BY_NAME_QUERY: same-date rulings cross the cap in any order),
timeouts that drop a batch (the fit's, retried once in halves; NOTE_FACTS_EACH's, where one late batch means no note
applies for the answer), READING_STORE (a hit repeats the first run's readings), the transport's own retries.

With the switch on:
  - every judging call -- every call but the writer's and its re-asks (WRITER_CALLS: opinion_writer._default_call and
    the calls through it (writer_length passes it its tokens), protected_sources' paraphrase) -- at temperature 0 with SEED,
    whatever DETERMINISTIC_CALLS says and whatever temperature it asks (the thesis call included: lawyer_method.sampling);
  - observed: each call's type (CALL_TYPES, by the asking module), the temperature, seed and thinking it went with;
  - parallel results merged in a stable order (the grader's by its labels' order, never by arrival);
  - ranking ties broken by a stable key (the rulings' fetch: the ruling's id, then the section's);
  - a judging batch that times out (or fails) retried once with the remaining time budget (at least RETRY_MIN_S) --
    NOTE_FACTS_EACH's batches (the fit retries its own already, in halves); still failing, the articles or notes left
    unjudged logged in a line of their own («judging_unjudged»).
The writer's sampling is not changed. Logged «judging_fixed» once per answer {calls {type: {temperature, seed,
thinking}}, timeouts [{step, items, retried, recovered}], unstable_left [...]}.
"""
from __future__ import annotations

import contextvars
import logging
import sys
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FLAG = "JUDGING_FIXED"
EVENT = "judging_fixed"
UNJUDGED_EVENT = "judging_unjudged"
STATE_KEY = "_judging_fixed"
RETRY_MIN_S = 10.0
# the asking module (its last dotted part) -> the call type of the report
CALL_TYPES = {
    "intake": "intake", "case_frame": "frame", "case_read": "first_read", "fact_signals": "first_read",
    "fact_issues": "first_read", "request_blueprint": "request_blueprint", "client_position": "client_position",
    "defensive_generation": "grading", "applicability": "fit", "fit_feed": "fit", "role_fit": "fit",
    "analysis_step": "analysis_step", "line_step": "line_step", "established": "line_step",
    "distinction_notes": "note_facts", "rulings": "rulings_check", "card_checks": "card_checks",
    "read_procedural": "procedural", "claims_first": "claims", "lawyer_method": "thesis",
    "protected_sources": "writer", "must_use": "writer", "secondary_argued": "writer", "writer_length": "writer",
    "writer_plan": "writer", "client_position_reading": "client_position",
}
# functions whose calls are the writer's (the module opinion_writer holds both the writer and its checks)
WRITER_FUNCTIONS = {"_default_call", "write", "rematch_line", "other_side_section", "unthinking",
                    "run_check", "_rewrite"}
UNSTABLE_LEFT = [
    "server batching at temperature 0 (vLLM: the seed is read only when sampling)",
    "READING_STORE: a hit repeats the first run's readings, a miss calls again",
    "deadlines that fall back without a retry: the case frame (30 s, rules), the first read (30/60 s), the line step's "
    "reserve (25 s, shortened by the note calls before it), read_procedural (60 s), card checks (20 s)",
    "the transport's silent retries (ChatOpenAI max_retries)",
    "the grader's batch composition (the labels' order upstream)",
]

_RUN: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar("judging_fixed", default=None)
_LAST: List[Optional[Dict[str, Any]]] = [None]
_LOCK = threading.Lock()
HINT: "contextvars.ContextVar[str]" = contextvars.ContextVar("judging_fixed_hint", default="")    # a call's type, set


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _fresh() -> Dict[str, Any]:
    return {"calls": {}, "timeouts": []}


def begin() -> Dict[str, Any]:
    """A run's collector (the answer's): calls made on worker threads with no context of their own record on the run
    last begun (exact for one answer at a time, as stage_meter)."""
    run = _fresh()
    _RUN.set(run)
    _LAST[0] = run
    return run


def _current() -> Optional[Dict[str, Any]]:
    """The run: the context's, else the one last begun -- begun now when there is none (the intake's calls come
    before the answer's flow)."""
    got = _RUN.get() or _LAST[0]
    if got is None:
        with _LOCK:
            if _LAST[0] is None:
                _LAST[0] = _fresh()
            got = _LAST[0]
    return got


def call_type(frame=None) -> str:
    """The call type of the call being made: the first frame outside the plumbing (ai_chat, defensive_generation's
    _chat helpers, channel_guard, reading_store, this module), by its module (CALL_TYPES) -- opinion_writer's by the
    function (WRITER_FUNCTIONS: the writer, else the post-writer checks)."""
    if HINT.get():
        return HINT.get()
    from .ai_chat import _PLUMBING
    f = frame or sys._getframe(1)
    skip_mods = {"ai_chat", "judging_fixed", "channel_guard", "reading_store", "deterministic_calls"}
    while f is not None:
        mod = str(f.f_globals.get("__name__") or "").rsplit(".", 1)[-1]
        name = f.f_code.co_name
        if mod in skip_mods or name in _PLUMBING or (mod == "defensive_generation" and name in ("_chat", "_chat_json",
                                                                                                 "_cut_json",
                                                                                                 "_reading_call")):
            f = f.f_back
            continue
        if mod == "opinion_writer":
            return "writer" if name in WRITER_FUNCTIONS else "post_writer_checks"
        if mod == "defensive_generation" and "cited" in name:
            return "grading"
        return CALL_TYPES.get(mod, mod or "?")
    return "?"


def is_writer(kind: str) -> bool:
    return kind == "writer"


def fixed_kwargs(kwargs: Dict[str, Any], kind: Optional[str] = None) -> Dict[str, Any]:
    """The bind kwargs of a judging call (switch on): temperature 0 and SEED; the writer's as they are."""
    if not enabled():
        return kwargs
    kind = kind or call_type(sys._getframe(1))
    if is_writer(kind):
        return kwargs
    from .deterministic_calls import SEED
    return {**kwargs, "temperature": 0, "seed": SEED}


def observe(kwargs: Dict[str, Any], kind: Optional[str] = None) -> None:
    """The call as it goes (switch on): its type, temperature, seed and thinking, kept on the run (the first of each
    type; a later one that differs too, under «also»)."""
    if not enabled():
        return
    try:
        kind = kind or call_type(sys._getframe(1))
        body = (kwargs or {}).get("extra_body") or {}
        tk = (body.get("chat_template_kwargs") or {}).get("enable_thinking") if isinstance(body, dict) else None
        if tk is None:
            from .ai_chat import _thinking_kwargs
            import os
            glob = ((_thinking_kwargs(os.getenv("LLM_THINKING")).get("extra_body") or {})
                    .get("chat_template_kwargs") or {}).get("enable_thinking")
            tk = glob if glob is not None else "model_default"
        seen = {"temperature": (kwargs or {}).get("temperature"), "seed": (kwargs or {}).get("seed"), "thinking": tk}
        run = _current()
        if run is None:
            return
        with _LOCK:
            have = run["calls"].get(kind)
            if have is None:
                run["calls"][kind] = seen
            elif {k: have.get(k) for k in seen} != seen:
                also = have.setdefault("also", [])
                if seen not in also:
                    also.append(seen)
    except Exception:           # noqa: BLE001 -- observing never fails a call
        logger.debug("judging_fixed: a call not observed", exc_info=True)


def timeout(step: str, items: List[str], retried: bool, recovered: bool, unjudged: Optional[List[str]] = None
            ) -> None:
    """A judging batch that timed out (or failed): kept on the run; still unjudged after the retry, logged in a line of
    its own."""
    if not enabled():
        return
    entry = {"step": step, "items": list(items), "retried": bool(retried), "recovered": bool(recovered)}
    run = _current()
    if run is not None:
        with _LOCK:
            run["timeouts"].append(entry)
    left = list(unjudged if unjudged is not None else ([] if recovered else items))
    if left:
        _vlog(UNJUDGED_EVENT, {"step": step, "unjudged": left, "retried": bool(retried)})


def keep(state: Dict[str, Any]) -> None:
    """The run's observations into the state (round 1 and the answer may be two requests): merged, the run reset."""
    if not enabled() or not isinstance(state, dict):
        return
    run = _current()
    if run is None:
        return
    with _LOCK:
        got = state.setdefault(STATE_KEY, _fresh())
        for k, v in run["calls"].items():
            got["calls"].setdefault(k, v)
        got["timeouts"] += [t for t in run["timeouts"] if t not in got["timeouts"]]
        run["calls"], run["timeouts"] = {}, []


def log_once(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """«judging_fixed» (switch on), once per answer: what the state and the run hold."""
    if not enabled() or not isinstance(state, dict):
        return None
    keep(state)
    got = state.get(STATE_KEY) or _fresh()
    rec = {"calls": dict(sorted(got["calls"].items())), "timeouts": list(got["timeouts"]),
           "unstable_left": list(UNSTABLE_LEFT)}
    _vlog(EVENT, rec)
    state.pop(STATE_KEY, None)
    return rec


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001
        logger.debug("judging_fixed: %s not logged", event, exc_info=True)


def retry_budget(left: float) -> float:
    """What a retry may wait: the step's time left, at least RETRY_MIN_S."""
    return max(RETRY_MIN_S, float(left or 0.0))
