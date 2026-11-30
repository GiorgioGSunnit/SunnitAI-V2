"""v79.19.22: the answer's progress -- one event at each stage boundary, kept in memory per session for the answer's
lifetime (never in Postgres), read by GET /api/chat/progress/{session_id} (src/chatbot/api.py, as server-sent events).
Logging and display only: nothing in the pipeline reads it.

  start(session_id, user_id)   a new answer in the session (its events emptied; the owner kept for the endpoint)
  emit(stage, detail)          one event -- {"type": "progress", "stage", "label_it", "detail", "seq"} -- for the answer
                               bound to this request (answer_log.SID, carried into the flow's workers); a stage earlier
                               than the current one, or the same stage with the same detail, is ignored (the stages only
                               move forward); never raises
  finish(session_id)           the «done» event; the answer's events stay readable KEEP_S seconds
  snapshot(session_id)         {user, answer, events, done} or None

The stages and their labels (STAGES): frame «Leggo il caso» (intake.request_intake, the case frame's read; round 1's
first read), search «Cerco gli articoli» («N trovati»), grading «Valuto quali si applicano» («N valutati»), analysis
«Costruisco la linea», rulings «Verifico le pronunce», writing «Scrivo il parere», done. The boundaries are the stage
meter's own marks (MARKS: stage_meter.add_listener) and the two counts round 1 already computes.
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional

from . import answer_log, stage_meter

logger = logging.getLogger(__name__)

STAGES = (("frame", "Leggo il caso"), ("search", "Cerco gli articoli"), ("grading", "Valuto quali si applicano"),
          ("analysis", "Costruisco la linea"), ("rulings", "Verifico le pronunce"), ("writing", "Scrivo il parere"),
          ("done", "Completato"))
LABELS = dict(STAGES)
ORDER = {stage: n for n, (stage, _) in enumerate(STAGES)}
# the stage meter's marks that open a stage: round 1's first read and selection, its grading; the answer stage's first
# mark; the rulings check (the opinion writer's path) or the method's inputs, which read the rulings (the method's
# path); the writer
MARKS = {"analysis": "frame", "select": "search", "grading": "grading", "grade_chosen": "analysis",
         "rulings_check": "rulings", "method": "rulings", "opinion_writer": "writing", "jobs": "writing",
         "write": "writing"}
KEEP_S = 600                # a finished answer's events, readable this long
STALE_S = 3 * 3600          # an answer never finished (a crashed worker): dropped after this

_LOCK = threading.Lock()
_ANSWERS: Dict[str, Dict[str, Any]] = {}


def _key(session_id: Any) -> str:
    return answer_log.clean_sid(session_id)


def _purge(now: float) -> None:
    for sid in [s for s, a in _ANSWERS.items()
                if (a["done"] and now - (a["finished"] or now) > KEEP_S) or now - a["started"] > STALE_S]:
        _ANSWERS.pop(sid, None)


def start(session_id: Any, user_id: Any) -> None:
    """A new answer in the session: its events emptied, its owner kept (the endpoint reads only the owner's)."""
    sid = _key(session_id)
    if not sid:
        return
    now = time.time()
    with _LOCK:
        _purge(now)
        before = _ANSWERS.get(sid)
        _ANSWERS[sid] = {"user": str(user_id or ""), "answer": (before["answer"] + 1) if before else 1,
                         "events": [], "done": False, "started": now, "finished": None}


def emit(stage: str, detail: Any = "", session_id: Any = None) -> bool:
    """One event for the answer of this request (or of session_id); False when ignored. Never raises."""
    try:
        sid = _key(session_id) if session_id else answer_log.SID.get()
        if not sid or stage not in ORDER:
            return False
        detail = " ".join(str(detail or "").split())[:120]
        with _LOCK:
            answer = _ANSWERS.get(sid)
            if answer is None or answer["done"]:
                return False
            events: List[Dict[str, Any]] = answer["events"]
            last = events[-1] if events else None
            if last and (ORDER[stage] < ORDER[last["stage"]] or (stage == last["stage"] and detail == last["detail"])):
                return False
            event = {"type": "progress", "stage": stage, "label_it": LABELS[stage], "detail": detail,
                     "seq": len(events) + 1}
            events.append(event)
        logger.info("progress: %s%s", stage, f" ({detail})" if detail else "")
        return True
    except Exception:           # noqa: BLE001 -- the progress never fails an answer
        logger.debug("progress: event not kept", exc_info=True)
        return False


def finish(session_id: Any) -> None:
    """The «done» event; the answer's events stay readable KEEP_S seconds. Never raises."""
    try:
        sid = _key(session_id)
        if not sid:
            return
        emit("done", session_id=sid)
        with _LOCK:
            answer = _ANSWERS.get(sid)
            if answer is not None and not answer["done"]:
                answer["done"], answer["finished"] = True, time.time()
    except Exception:           # noqa: BLE001
        logger.debug("progress: answer not closed", exc_info=True)


def snapshot(session_id: Any) -> Optional[Dict[str, Any]]:
    """{user, answer, events (a copy), done} of the session's latest answer, None when none is kept."""
    with _LOCK:
        answer = _ANSWERS.get(_key(session_id))
        if answer is None:
            return None
        return {"user": answer["user"], "answer": answer["answer"], "events": list(answer["events"]),
                "done": answer["done"]}


def on_mark(name: str) -> None:
    """The stage meter's listener: a mark that opens a stage emits it."""
    stage = MARKS.get(name)
    if stage:
        emit(stage)


def reset() -> None:
    """Tests: every answer dropped."""
    with _LOCK:
        _ANSWERS.clear()


stage_meter.add_listener(on_mark)
