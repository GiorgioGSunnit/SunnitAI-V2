"""v79.19.18: one answer's log -- its session on every line, and one summary line at its end.

  [sid=<session>]   the prefix of every pipeline log line of an answer: the chat handler binds the session (bind),
                    verbose_logger's lines carry it (prefix), and so does every logging record made while it is
                    bound (install: the record factory). A thread-pool task carries the session of the code that
                    submitted it (install: ThreadPoolExecutor.submit) -- the session only, no other context
                    variable, so nothing else a worker reads changes.
  the summary       one human-readable line at the end of every answer (log_summary), prefixed the same:
                    Query: <first 100 chars> | retrieved: N | graded 2+: N | at the writer: art. …, art. … (grade/road
                    each) | withheld: art. … (reason each) | writer checks: removed N, flagged N | seconds: round1 N,
                    writer N.
                    A case-first answer's from its state (note_state: the flow's state as the reply was stored); an
                    answer of the other paths has no state -- its fields «-».

Logging only: no answer, ranking, gate or prompt reads anything here.
"""

import contextvars
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SID: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("answer_sid", default=None)
_STATE: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar("answer_state", default=None)
QUERY_CHARS = 100
_SID_RE = re.compile(r"[^A-Za-z0-9_.:-]")
_installed: List[bool] = []

ROADS = (("lines", "line"), ("contract_type", "contract type"), ("general_part", "general part"), ("grade3", "grade 3"),
         ("grade2", "grade 2"))         # v79.19.28: the contract type's defining article
WITHHELD = (("fit_rejected", "fit no"), ("grade2_withheld", "grade 2, no road"),
            ("general_part_withheld", "general part, grade 2"))


def clean_sid(session_id: Any) -> str:
    """A session id as the prefix prints it: letters, digits, «_ . : -» only, at most 64 characters."""
    return _SID_RE.sub("", str(session_id or ""))[:64]


def bind(session_id: Any) -> None:
    """The session of the answer being made, for every log line after this in the same request (and its workers)."""
    SID.set(clean_sid(session_id) or None)
    _STATE.set(None)


def prefix(session_id: Any = None) -> str:
    """«[sid=<session>] » -- the given session, else the bound one; "" when none."""
    sid = clean_sid(session_id) if session_id else SID.get()
    return f"[sid={sid}] " if sid else ""


def note_state(state: Optional[Dict[str, Any]]) -> None:
    """The flow's state of the answer just made (the case-first path), for its summary line."""
    _STATE.set(state if isinstance(state, dict) else None)


def noted_state() -> Optional[Dict[str, Any]]:
    return _STATE.get()


# --- the prefix on every line ----------------------------------------------------------------------------------------

def install() -> None:
    """Once per process: the logging record factory that prefixes a record made while a session is bound, and the
    thread pools' submit that hands the submitter's session to the task."""
    if _installed:
        return
    _installed.append(True)
    base = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = base(*args, **kwargs)
        sid = SID.get()
        if sid and isinstance(record.msg, str) and not record.msg.startswith("[sid="):
            record.msg = f"[sid={sid}] " + record.msg
        return record
    logging.setLogRecordFactory(factory)

    from concurrent.futures import ThreadPoolExecutor
    submit = ThreadPoolExecutor.submit

    def submit_with_sid(self, fn, /, *args, **kwargs):
        sid = SID.get()
        if not sid:
            return submit(self, fn, *args, **kwargs)

        def run(*a, **k):
            token = SID.set(sid)
            try:
                return fn(*a, **k)
            finally:
                SID.reset(token)
        return submit(self, run, *args, **kwargs)
    submit_with_sid.__doc__ = submit.__doc__
    ThreadPoolExecutor.submit = submit_with_sid


# --- the summary line ------------------------------------------------------------------------------------------------

def _law_of_name(name: str) -> str:
    try:
        from . import corpus_laws
        return corpus_laws.law_of_name(name) or ""
    except Exception:           # noqa: BLE001 -- a label as it is
        return ""


def art(label: Any) -> str:
    """«art. 1490 c.c.»; a special law's archive name by its citation («art. 21 d.lgs. 81/2015»)."""
    number, _, name = " ".join(str(label or "").split()).partition(" ")
    law = _law_of_name(name) if name else ""
    return f"art. {number} {law or name}".strip()


def _int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _labels(items: Any) -> List[str]:
    return [" ".join(str(x).split()) for x in items or [] if str(x or "").strip()]


def query_text(message: Any) -> str:
    return " ".join(str(message or "").split())[:QUERY_CHARS]


def graded_2plus(state: Dict[str, Any]) -> Optional[int]:
    """Round 1's articles graded 2 or 3 (its grading, 79.19.16; else the topics' grades)."""
    grades = dict(state.get("round1_graded") or {})
    for t in list(state.get("topics") or []) + list(state.get("others") or []):
        for label, g in ((t or {}).get("grades") or {}).items():
            grades.setdefault(label, g)
    if not grades:
        return None
    return sum(1 for g in grades.values() if (_int(g) or 0) >= 2)


def _grade(state: Dict[str, Any], label: str) -> str:
    rec = (state.get("records") or {}).get(label)
    g = _int((rec or {}).get("grade")) if isinstance(rec, dict) else None
    if g is None:
        g = _int((state.get("round1_graded") or {}).get(label))
    return "-" if g is None else str(g)


def at_writer(state: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(the articles the writer was handed, «art. … (grade/road)»; those it was not, «art. … (reason)»). With the
    opinion writer: its message's articles (the material's roads, in the message's order) and the material's withheld
    -- a «no» of the fit, a grade-2 record no road hands over, the general part at grade 2, an article the message's
    size limit left out. Without it (the page writes the answer): the live records and the dropped ones, by reason."""
    op = state.get("opinion_writer") or {}
    records = {k: v for k, v in (state.get("records") or {}).items() if isinstance(v, dict)}
    if op.get("material"):
        m = op["material"] or {}
        why = m.get("grade2_why") or {}
        road: Dict[str, str] = {}
        for key, name in ROADS:
            for label in _labels(m.get(key)):
                road.setdefault(label, (why.get(label) or name) if key == "grade2" else name)
        given = _labels(op.get("articles")) or list(road)
        # 79.19.40.16 (item 1): an article the fit said «no» to and the writer was given (FIT_WITHHOLD off) says so
        no = set(_labels(m.get("fit_no_given")))
        handed = [f"{art(x)} ({_grade(state, x)}/{road.get(x, 'given')}{', fit no' if x in no else ''})"
                  for x in given]
        held: List[str] = []
        for key, reason in WITHHELD:
            held += [f"{art(x)} ({reason})" for x in _labels(m.get(key))]
        left = [x for x in road if x not in set(given)]
        held += [f"{art(x)} (size limit)" for x in _labels(op.get("omitted")) or left]
        return handed, list(dict.fromkeys(held))
    handed = [f"{art(k)} ({_grade(state, k)}/record)" for k, v in records.items() if not v.get("dropped")]
    held = [f"{art(k)} ({' '.join(str(v['dropped']).split())[:60]})" for k, v in records.items() if v.get("dropped")]
    return handed, held


def writer_checks(state: Dict[str, Any]) -> str:
    op = state.get("opinion_writer") or {}
    if not op or not isinstance(op.get("checks"), dict):
        return "-"
    checks = op["checks"]
    # v79.19.37 (A): a precluded rito removed counts as removed, a pena / prescription flagged as flagged
    removed = len(checks.get("articles_removed") or []) + len(checks.get("rito_removed") or [])
    flagged = len(checks.get("terms_flagged") or []) + len(checks.get("pena_flagged") or [])
    return f"removed {removed}, flagged {flagged}"


def seconds(state: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """(round 1's seconds: the single shot's round1_s, else the interactive round's, else analysis + retrieval; the
    writer's: the opinion writer's call and checks, else the page writer's)."""
    shot = state.get("single_shot_timings") or {}
    timings = state.get("timings") or {}
    r1 = shot.get("round1_s", timings.get("round1_s"))
    if r1 is None and timings.get("analysis_s") is not None and timings.get("retrieval_s") is not None:
        r1 = round(float(timings["analysis_s"]) + float(timings["retrieval_s"]), 1)
    op = state.get("opinion_writer") or {}
    writer = op.get("seconds") if op.get("seconds") is not None else timings.get("writer_s")
    return r1, writer


def _n(v: Any) -> str:
    return "-" if v is None else str(v)


def summary_line(message: Any, state: Optional[Dict[str, Any]]) -> str:
    """The answer's summary, without its prefix (module docstring); every field «-» the answer does not have."""
    state = state if isinstance(state, dict) else {}
    handed, held = at_writer(state) if state else ([], [])
    r1, writer = seconds(state) if state else (None, None)
    retrieved = len(state["retrieved"]) if isinstance(state.get("retrieved"), list) else None
    claims = ((state.get("opinion_writer") or {}).get("claims") or {}) if state else {}
    said = (f" | claims: kept {claims.get('kept')} of {claims.get('total')}, struck {len(claims.get('struck') or [])}, "
            f"unmatched {len(claims.get('unmatched') or [])}") if claims else ""      # v79.19.30 (CLAIMS_FIRST)
    return (f"Query: {query_text(message)} | retrieved: {_n(retrieved)} | graded 2+: {_n(graded_2plus(state))} | "
            f"at the writer: {', '.join(handed) or '-'} | withheld: {', '.join(held) or '-'} | "
            f"writer checks: {writer_checks(state) if state else '-'}{said} | "
            f"fit timeouts: {fit_timeouts(state) if state else '-'} | "
            f"seconds: round1 {_n(r1)}, writer {_n(writer)}.")


def fit_timeouts(state: Dict[str, Any]) -> str:
    """v79.19.34: the fit's timed-out calls this answer, «T (retried R, recovered V, still out U)» -- the calls that
    timed out, the half-material calls their retry made, the verdicts those brought back, the halves out again; «-»
    when the fit did not run."""
    c = state.get("block_counters") or {}
    if "fit_calls" not in c:
        return "-"
    t = int(c.get("fit_timeouts") or 0)
    if not t:
        return "0"
    return (f"{t} (retried {int(c.get('fit_retried_calls') or 0)}, recovered {int(c.get('fit_retry_recovered') or 0)}, "
            f"still out {int(c.get('fit_retry_timeouts') or 0)})")


def log_summary(session_id: Any, message: Any, state: Optional[Dict[str, Any]] = None) -> str:
    """The summary line, prefixed [sid=…], printed (journalctl, as verbose_logger's lines) and logged at INFO.
    Returns it."""
    line = prefix(session_id) + summary_line(message, state if state is not None else noted_state())
    print(line, flush=True)
    logger.info(line)
    return line
