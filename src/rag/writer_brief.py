"""79.19.40.82 (5, WRITER_BRIEF, default off): a colleague's brief of the case before the writer's main call.

Only when WRITER_PROMPT_SHORT is in effect for the answer (opinion_writer.write: short81 set). One call before the
writer's main call, on the model and endpoint that call will use (writer_model.usable_now: the second model through
writer_model.call_once; else the default model): system text the file data/writer_brief.txt read now, whole; user text
the writer's user message as it is; temperature 0, thinking off, max_tokens MAX_TOKENS, timeout TIMEOUT_S, no retry.

A reply not empty and not cut (finish_reason «length»): the writer's user message gets, after everything else, LEAD
and the reply (extend) -- the main call, its retry for length and the plan's re-ask (which reuses the messages). The
call failed, timed out, came back empty or cut, or the file missing or empty: the writer writes without it, the reason
logged. The brief is never in the opinion and never shown: its text is kept with the answer's saved messages
(answer_messages, call «brief», RUN_RECORD on) and its record, without the text, in the writer's result
(«writer_brief»). Logged writer_brief {seconds, chars, sha256 (of the file), used, why}.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "WRITER_BRIEF"
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                    "writer_brief.txt")
EVENT = "writer_brief"
STATE_KEY = "writer_brief"
MAX_TOKENS = 900
TIMEOUT_S = 60.0
CUT_FINISH = "length"
LEAD = ("SCHEDA DEL CASO (preparata da un collega in un controllo preliminare; sono indicazioni da verificare sul "  # «bozza»
        "testo degli articoli). Tratta nel parere tutti i punti della scheda: le norme a favore nella linea, quelle "
        "contrarie tra i rischi o come ulteriore profilo, il punto processuale nella risposta alla domanda sui "
        "rimedi. Rispondi alle DOMANDE VERE, non ai motivi della controparte. Non citare la scheda.")
# why the writer wrote without it (logged)
WHY_FILE = "file della scheda mancante o vuoto"
WHY_FAILED = "chiamata fallita: {error}"
WHY_EMPTY = "risposta vuota"
WHY_CUT = "risposta tagliata al limite di token"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _vlog(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001
        logger.debug("writer_brief: not logged", exc_info=True)


def load(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """{text, sha256} -- the file read now; None when missing or empty."""
    try:
        with open(path or PATH, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    text = data.decode("utf-8", errors="replace").strip()
    return {"text": text, "sha256": hashlib.sha256(data).hexdigest()} if text else None


def _default_call(messages: Sequence[Any]) -> Tuple[str, Optional[str], str]:
    """(text, finish_reason, model): the second model when the writer's main call goes there, else the default model
    -- one request, no retry, thinking off (the no-reasoning body when LLM_THINKING is set at all; unset: nothing, as
    ai_chat sends)."""
    from . import writer_model
    if writer_model.usable_now():
        text, finish = writer_model.call_once(messages, MAX_TOKENS, TIMEOUT_S)
        return text, finish, writer_model.status()["model"]
    from langchain_openai import ChatOpenAI
    from . import ai_chat, deterministic_calls
    kwargs = {**ai_chat._chat_kwargs, "temperature": 0, "max_tokens": MAX_TOKENS, "request_timeout": TIMEOUT_S,
              "max_retries": 0}
    if (os.getenv("LLM_THINKING") or "").strip():
        kwargs["extra_body"] = ai_chat._NO_THINKING
    seed = deterministic_calls.sampling().get("seed")
    if seed is not None:
        kwargs["seed"] = seed
    ai_chat._stage_count()
    started = time.time()
    response = ChatOpenAI(**kwargs).invoke(list(messages))
    ai_chat._stage_call("writer_brief", started, response)
    text = ai_chat._reply_text(response, MAX_TOKENS)
    return text, getattr(ai_chat.last_reply, "finish_reason", None), str(kwargs.get("model") or "")


def run(state: Dict[str, Any], human: str, short: Optional[Dict[str, Any]],
        call: Optional[Callable[[Sequence[Any]], Tuple[str, Optional[str], str]]] = None,
        path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The brief for this answer: {used, seconds, chars, sha256, why, model, text}; None with the switch off or the short
    instruction not in effect (short None). Never raises."""
    if not enabled() or short is None:
        return None
    rec: Dict[str, Any] = {"used": False, "seconds": 0.0, "chars": 0, "sha256": "", "why": ""}
    loaded = load(path)
    text = ""
    if loaded is None:
        rec["why"] = WHY_FILE
    else:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        rec["sha256"] = loaded["sha256"]
        messages = [SystemMessage(content=loaded["text"]), HumanMessage(content=human)]
        started, finish, model = time.time(), None, ""
        try:
            text, finish, model = (call or _default_call)(messages)
            text = str(text or "").strip()
        except Exception as exc:        # noqa: BLE001 -- the writer writes without it
            rec["why"] = WHY_FAILED.format(error=f"{type(exc).__name__}: {exc}"[:200])
            text = ""
        rec["seconds"] = round(time.time() - started, 1)
        rec["chars"] = len(text)
        if model:
            rec["model"] = model
        if not rec["why"]:
            rec["why"] = WHY_CUT if finish == CUT_FINISH else WHY_EMPTY if not text else ""
        rec["used"] = not rec["why"]
        try:
            from . import answer_messages   # the brief kept with the answer's saved messages, never in the opinion
            answer_messages.add(state, "writer", messages + [AIMessage(content=text)], "brief",
                                **({"model": model} if model else {}))
        except Exception:               # noqa: BLE001
            logger.debug("writer_brief: not saved", exc_info=True)
    _vlog(EVENT, {k: rec[k] for k in ("seconds", "chars", "sha256", "used", "why")})
    if rec["why"]:
        logger.warning("writer_brief: the writer writes without the brief (%s)", rec["why"])
    if isinstance(state, dict):
        state[STATE_KEY] = dict(rec)
    return {**rec, "text": text if rec["used"] else ""}


def extend(human: str, brief: Optional[Dict[str, Any]]) -> str:
    """The writer's user message with the brief after everything else; as it is with none used."""
    if not brief or not brief.get("used") or not str(brief.get("text") or "").strip():
        return human
    return f"{human}\n\n{LEAD}\n{brief['text']}"


def saved(state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    got = (state or {}).get(STATE_KEY)
    return dict(got) if isinstance(got, dict) else None


