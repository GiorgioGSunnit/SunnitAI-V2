"""79.19.40.18 (part 1): every step that feeds retrieval is waited for, retried once, and never dropped silently.

Measured with repeat_check on .17: one run of a case had 49 articles from the case_analysis and chapter channels, the
next run of the same case 0 -- the analysis call had failed and the step had gone on with an empty analysis, with
nothing but a warning to say so. Here:

  retried(step, call, ok)   a call made in the caller's thread (the analysis, the frame, the fact signals, the fact
                            issues, the distill bullets, the intake): an exception or a reply ok() refuses is asked once
                            more; the second failure writes one channel_missing line {step, reason} and raises Missing
                            (an Exception: every caller's fail-open handler takes it, as before)
  waited(step, start, ...)  a call with its own deadline on another thread (the case frame, the first read): the first
                            attempt waited for up to «deadline»; not back or failed, a second attempt is started and
                            the reply is chosen by a fixed rule, never by arrival -- the first attempt's when it is back
                            by «total», else the second's when that one is back by then; neither: channel_missing and
                            Missing (timeout says whether the deadline was the cause). The first preferred: a server
                            merely slow adds no wait (its reply read when it lands, as before)
  missing(step, reason)     the line itself, also kept for the session's article trace (taken())

No model call of its own; the step's own fallback is unchanged."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, wait
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

EVENT = "channel_missing"
RETRIED = "channel_retried"
_LOCK = threading.Lock()
_SEEN: Dict[str, List[Dict[str, Any]]] = {}        # session id -> the steps missing in its current answer


class Missing(Exception):
    """A step that failed twice: step, reason, timeout (the deadline was the cause), error (the last exception)."""

    def __init__(self, step: str, reason: str, timeout: bool = False, error: Optional[BaseException] = None):
        super().__init__(f"{step}: {reason}")
        self.step, self.reason, self.timeout, self.error = step, reason, timeout, error


def _sid() -> str:
    from . import answer_log
    return answer_log.SID.get() or ""


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the step
        pass


def why(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def missing(step: str, reason: str) -> Dict[str, Any]:
    """The one channel_missing line for a step that failed twice; kept for the session's trace."""
    entry = {"step": str(step), "reason": str(reason)[:300]}
    logger.warning("channel_missing: %s -- %s", entry["step"], entry["reason"])
    _log(EVENT, entry)
    with _LOCK:
        _SEEN.setdefault(_sid(), []).append(entry)
    return entry


def taken(sid: Optional[str] = None) -> List[Dict[str, Any]]:
    """The steps missing in the session's answer so far, cleared (the article trace reads them once per answer)."""
    with _LOCK:
        return _SEEN.pop(_sid() if sid is None else sid, [])


def seen(sid: Optional[str] = None) -> List[Dict[str, Any]]:
    """The steps missing so far in the session's answer, left in place."""
    with _LOCK:
        return list(_SEEN.get(_sid() if sid is None else sid, []))


def retried(step: str, call: Callable[[], Any], ok: Optional[Callable[[Any], bool]] = None) -> Any:
    """call() once more after an exception or a reply ok() refuses; the second failure: channel_missing, Missing."""
    reason = ""
    for attempt in (1, 2):
        try:
            out = call()
        except Exception as exc:        # noqa: BLE001 -- asked once more, then reported
            reason = why(exc)
            last: Optional[BaseException] = exc
        else:
            if ok is None or ok(out):
                if attempt == 2:
                    _log(RETRIED, {"step": step, "first": reason})
                return out
            reason, last = "risposta non valida", None
        if attempt == 1:
            logger.info("%s: %s -- asked once more", step, reason)
    missing(step, reason)
    raise Missing(step, reason, timeout="Timeout" in reason or "timed out" in reason.lower(), error=last)


def _good(fut: Future) -> bool:
    return fut.done() and not fut.cancelled() and fut.exception() is None


def waited(step: str, start: Callable[[], Future], deadline: float, total: Optional[float] = None,
           on_retry: Optional[Callable[[str], None]] = None) -> tuple:
    """(reply, attempts): start() begins one attempt on another thread. The first waited for up to deadline; not back or
    failed: on_retry(why), a second attempt, and the first's reply when it is back by total (from the start), else the
    second's when that one is back by then. Neither: channel_missing and Missing."""
    t0 = time.time()
    total = max(float(deadline), float(total if total is not None else 2 * deadline))
    first = start()
    wait([first], timeout=max(0.0, float(deadline)))
    if _good(first):
        return first.result(), 1
    first_why = "timeout" if not first.done() else why(first.exception())
    if on_retry is not None:
        on_retry(first_why)
    second = start()
    if not first.done():                            # the first still running: it, until the end
        wait([first], timeout=max(0.0, total - (time.time() - t0)))
    if _good(first):
        return first.result(), 2
    wait([second], timeout=max(0.0, total - (time.time() - t0)))
    if _good(second):
        return second.result(), 2
    timed_out = not second.done() or not first.done()
    errors = [f.exception() for f in (second, first) if f.done() and not f.cancelled() and f.exception() is not None]
    reason = f"oltre {total:g} s (2 chiamate)" if timed_out else why(errors[0])
    missing(step, reason)
    raise Missing(step, reason, timeout=timed_out, error=errors[0] if errors else None)
