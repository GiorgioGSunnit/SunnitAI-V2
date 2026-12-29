"""79.19.40.79 (WRITER_MODEL_SEPARATE, default off): the opinion writer's main call and its re-ask on a second model.

On, with WRITER_LLM_BASE_URL, WRITER_LLM_MODEL and WRITER_LLM_API_KEY all set and the endpoint's host allowed: the
writer's own calls -- opinion_writer._default_call while write() routes it: the main call (and its retry for length),
the plan's single re-ask (writer_plan.run_check) and the line-match re-ask (rematch_line) -- go to that endpoint as an
OpenAI-compatible chat completion. Every other call (frame, fit, line step, rulings, legal check, wording, act writer,
follow-ups, the other side's section, the claims path) stays on LLM_BASE_URL / LLM_MODEL as before.

The body: model, messages, temperature 0, max_tokens -- nothing else (no chat_template_kwargs, no seed) unless
WRITER_LLM_EXTRA_BODY (a JSON object) adds it. max_tokens: WRITER_MAX_TOKENS; WRITER_LLM_THINKING on adds the writer's
thinking budget (writer_length.thinking_budget) on top. The reply's text is the message's «content» (a «reasoning» or
«reasoning_content» field is never read) with any <think> block taken out by ai_chat._reply_text, which also records
the finish and the tokens where the writer reads them (reply_seen).

Guard: WRITER_LLM_ALLOWED_HOSTS (comma-separated host names; default the host of LLM_BASE_URL only). An endpoint whose
host is not in it: the switch does nothing, «writer endpoint not allowed» said once at start-up and in each answer's
record. A missing value: the switch does nothing, said once.

Failure: a timeout, a connection error, an HTTP error or a reply that is not a chat completion -- one retry, then the
default model for the rest of that answer (event writer_fallback with the reason). The answer is never lost.

Logged per call: event writer_model {model, host, call «main» / «re-ask», step, seconds, tokens_in, tokens_out,
finish_reason, fallback, attempts}. Never the key, never the Authorization header.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

FLAG = "WRITER_MODEL_SEPARATE"
BASE_URL = "WRITER_LLM_BASE_URL"
MODEL = "WRITER_LLM_MODEL"
API_KEY = "WRITER_LLM_API_KEY"
EXTRA_BODY = "WRITER_LLM_EXTRA_BODY"
THINKING = "WRITER_LLM_THINKING"
ALLOWED_HOSTS = "WRITER_LLM_ALLOWED_HOSTS"
TIMEOUT = "WRITER_LLM_TIMEOUT_S"
TIMEOUT_S = 240.0                   # as ai_chat's request_timeout
STATE_KEY = "writer_model"
EVENT = "writer_model"
FALLBACK_EVENT = "writer_fallback"
MAIN, REASK = "main", "re-ask"
ATTEMPTS = 2                        # the call and one retry

# bozza: the log's reasons (printed in the server log and the answer's record)
WHY_MISSING = "writer endpoint incomplete: {names} not set -- the writer stays on the default model"
WHY_NOT_ALLOWED = "writer endpoint not allowed: host {host} is not in WRITER_LLM_ALLOWED_HOSTS -- the writer stays on the default model"
WHY_EXTRA_BODY = "WRITER_LLM_EXTRA_BODY is not a JSON object: ignored"
WHY_FALLBACK = "writer endpoint failed twice ({reason}): the default model writes the rest of this answer"

_ROUTE: contextvars.ContextVar = contextvars.ContextVar("writer_model_route", default=None)
_RECORD: contextvars.ContextVar = contextvars.ContextVar("writer_model_record", default=None)
# 79.19.40.82 (6): the messages the main call's fallback sends instead of its own (None: its own)
_FALLBACK_MESSAGES: contextvars.ContextVar = contextvars.ContextVar("writer_model_fallback_messages", default=None)
_SAID: set = set()


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _env(name: str) -> str:
    return str(os.getenv(name) or "").strip()


def host_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def allowed_hosts() -> List[str]:
    """WRITER_LLM_ALLOWED_HOSTS, lower case; unset or empty: the host of LLM_BASE_URL only ([] when that is unset)."""
    raw = _env(ALLOWED_HOSTS)
    if raw:
        return [h.strip().lower() for h in raw.split(",") if h.strip()]
    own = host_of(_env("LLM_BASE_URL"))
    return [own] if own else []


def thinking() -> bool:
    return _env(THINKING).lower() in ("1", "true", "yes", "on")


def timeout_s() -> float:
    try:
        n = float(_env(TIMEOUT))
    except ValueError:
        return TIMEOUT_S
    return n if n > 0 else TIMEOUT_S


def extra_body() -> Dict[str, Any]:
    raw = _env(EXTRA_BODY)
    if not raw:
        return {}
    try:
        got = json.loads(raw)
    except ValueError:
        got = None
    if not isinstance(got, dict):
        _say_once(WHY_EXTRA_BODY)
        return {}
    return got


def status() -> Dict[str, Any]:
    """{usable, why, model, host}: why "" when usable. Off: {usable False, why ""}."""
    if not enabled():
        return {"usable": False, "why": "", "model": "", "host": ""}
    missing = [n for n in (BASE_URL, MODEL, API_KEY) if not _env(n)]
    host = host_of(_env(BASE_URL))
    if missing:
        return {"usable": False, "why": WHY_MISSING.format(names=", ".join(missing)), "model": _env(MODEL),
                "host": host}
    if not host or host not in allowed_hosts():
        return {"usable": False, "why": WHY_NOT_ALLOWED.format(host=host or "?"), "model": _env(MODEL), "host": host}
    return {"usable": True, "why": "", "model": _env(MODEL), "host": host}


def _say_once(why: str) -> None:
    if why and why not in _SAID:
        _SAID.add(why)
        logger.warning("writer_model: %s", why)
        print(f"writer_model: {why}", flush=True)       # uvicorn leaves the root logger unconfigured (as ai_chat's)


def announce() -> Optional[str]:
    """Start-up: an endpoint that cannot be used said once (nothing with the switch off or the endpoint usable)."""
    try:
        st = status()
    except Exception:           # noqa: BLE001 -- start-up never fails for this
        return None
    if st["why"]:
        _say_once(st["why"])
    return st["why"] or None


def default_model() -> str:
    try:
        from .ai_chat import _chat_kwargs
        return str(_chat_kwargs.get("model") or "")
    except Exception:           # noqa: BLE001
        return _env("LLM_MODEL")


# --- the answer ------------------------------------------------------------------------------------------------------------

def begin(state: Any) -> Optional[Dict[str, Any]]:
    """The writer's answer starts: no route, and with the switch on a record in the state (its calls, or why unused).
    Off: nothing (None)."""
    _ROUTE.set(None)
    _RECORD.set(None)
    _FALLBACK_MESSAGES.set(None)        # 79.19.40.82 (6)
    if not enabled():
        return None
    st = status()
    rec: Dict[str, Any] = {"used": st["usable"], "model": st["model"], "host": st["host"], "calls": [],
                           "fell_back": False}
    if st["why"]:
        rec["why"] = st["why"]
        _say_once(st["why"])
        if st["why"].startswith("writer endpoint not allowed"):
            from .verbose_logger import vlog
            vlog(EVENT, {"used": False, "why": st["why"], "host": st["host"]})
    if isinstance(state, dict):
        state[STATE_KEY] = rec
    _RECORD.set(rec)
    return rec


def route(call: str, step: str = "") -> Any:
    """The writer's next calls through _default_call go to the second model as «call» (main / re-ask); a token for
    unroute. Off, or the endpoint unusable, or fallen back this answer: nothing routed (None)."""
    rec = _RECORD.get()
    if not isinstance(rec, dict) or not rec.get("used") or rec.get("fell_back"):
        return None
    return _ROUTE.set({"call": call, "step": step or call})


def unroute(token: Any = None) -> None:
    _ROUTE.set(None)


def routed() -> bool:
    rec = _RECORD.get()
    return _ROUTE.get() is not None and isinstance(rec, dict) and bool(rec.get("used")) and not rec.get("fell_back")


def usable_now() -> bool:
    """79.19.40.82 (5): the writer's main call would go to the second model now (the answer's record used, not fallen
    back)."""
    rec = _RECORD.get()
    return isinstance(rec, dict) and bool(rec.get("used")) and not rec.get("fell_back")


def fell_back() -> bool:
    """79.19.40.82 (6): this answer's writer fell back to the default model (writer_fallback)."""
    rec = _RECORD.get()
    return isinstance(rec, dict) and bool(rec.get("fell_back"))


def on_fallback(build: Optional[Callable[[], List[Any]]]) -> None:
    """79.19.40.82 (6): the main call's fallback (the default model) sends build()'s messages instead of its own --
    WRITER_PROMPT_SHORT's answer written as if it were off. None: its own. Reset by begin()."""
    _FALLBACK_MESSAGES.set(build)


def prompt_model() -> Dict[str, str]:
    """For the saved writer prompt (answer_messages): {"model": the model the writer's call goes to}; {} off."""
    rec = _RECORD.get()
    if not isinstance(rec, dict):
        return {}
    return {"model": rec["model"] if rec.get("used") and not rec.get("fell_back") else default_model()}


# --- the call --------------------------------------------------------------------------------------------------------------

def sent_tokens(asked: int) -> int:
    """max_tokens sent: WRITER_MAX_TOKENS (never above what the writer asked); WRITER_LLM_THINKING on: that plus the
    writer's thinking budget (never below what it asked)."""
    from .opinion_writer import max_tokens
    cap = max_tokens()
    if not thinking():
        return min(int(asked or cap), cap)
    from .writer_length import thinking_budget
    return max(int(asked or cap), cap + thinking_budget())


def body(messages: Sequence[Any], max_tokens: int) -> Dict[str, Any]:
    from .answer_messages import as_json
    out = {"model": _env(MODEL), "messages": as_json(messages), "temperature": 0, "max_tokens": int(max_tokens)}
    extra = extra_body()
    return {**out, **{k: v for k, v in extra.items() if k not in ("model", "messages")}} if extra else out


def endpoint() -> str:
    return _env(BASE_URL).rstrip("/") + "/chat/completions"


class EndpointError(Exception):
    """A timeout, a connection error, an HTTP error or a reply that is not a chat completion."""


def post(url: str, payload: Dict[str, Any], key: str, timeout: float) -> Dict[str, Any]:
    """The request; its JSON. Any failure an EndpointError whose text never holds the key or the header."""
    import httpx
    try:
        r = httpx.post(url, json=payload, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise EndpointError(f"timeout after {timeout:g}s ({type(exc).__name__})") from None
    except httpx.HTTPError as exc:
        raise EndpointError(f"connection error ({type(exc).__name__})") from None
    if r.status_code >= 400:
        raise EndpointError(f"HTTP {r.status_code}: {_clean(r.text, key)[:200]}")
    try:
        data = r.json()
        msg = data["choices"][0]["message"]
        if not isinstance(msg, dict):
            raise TypeError
    except (ValueError, KeyError, IndexError, TypeError):
        raise EndpointError("reply is not a chat completion") from None
    return data


def _clean(text: str, key: str) -> str:
    return str(text or "").replace(key, "***") if key else str(text or "")


def _response(data: Dict[str, Any]) -> Any:
    """The chat completion as the AIMessage ai_chat._reply_text reads (content, finish_reason, token usage)."""
    from langchain_core.messages import AIMessage
    choice = data["choices"][0]
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return AIMessage(content=str(choice["message"].get("content") or ""),
                     response_metadata={"finish_reason": choice.get("finish_reason"),
                                        "token_usage": {"prompt_tokens": usage.get("prompt_tokens"),
                                                        "completion_tokens": usage.get("completion_tokens")}})


def _event(rec: Optional[Dict[str, Any]], entry: Dict[str, Any]) -> None:
    from .verbose_logger import vlog
    if isinstance(rec, dict):
        rec.setdefault("calls", []).append(entry)
    vlog(EVENT, entry)


def call(messages: Sequence[Any], max_tokens: int, fallback: Callable[[List[Any], int], str],
         poster: Optional[Callable[..., Dict[str, Any]]] = None) -> str:
    """The routed call on the second model: the call and one retry; both failed -- fallback (the default model) for
    this call and the rest of the answer, logged writer_fallback."""
    from . import ai_chat
    rec, where = _RECORD.get(), _ROUTE.get() or {}
    sent = sent_tokens(max_tokens)
    payload, key, host = body(messages, sent), _env(API_KEY), host_of(_env(BASE_URL))
    poster = poster or post
    ai_chat._stage_count()
    started, reason, attempts = time.time(), "", 0
    for attempts in range(1, ATTEMPTS + 1):
        try:
            data = poster(endpoint(), payload, key, timeout_s())
        except Exception as exc:        # noqa: BLE001 -- once more, then the default model
            reason = _clean(str(exc), key)[:300] if isinstance(exc, EndpointError) \
                else f"{type(exc).__name__}: {_clean(str(exc), key)[:200]}"
            logger.warning("writer_model: %s call %d of %d failed: %s", where.get("call"), attempts, ATTEMPTS, reason)
            continue
        response = _response(data)
        text = ai_chat._reply_text(response, sent)
        ai_chat._stage_call("writer_model", started, response)
        seen = ai_chat.last_reply
        _event(rec, {"model": payload["model"], "host": host, "call": where.get("call"), "step": where.get("step"),
                     "seconds": round(time.time() - started, 1), "tokens_in": getattr(seen, "tokens_in", None),
                     "tokens_out": getattr(seen, "tokens_out", None),
                     "finish_reason": getattr(seen, "finish_reason", None), "max_tokens": sent, "fallback": False,
                     "attempts": attempts})
        return text
    from .verbose_logger import vlog
    if isinstance(rec, dict):
        rec["fell_back"], rec["fallback_reason"] = True, reason
    vlog(FALLBACK_EVENT, {"reason": reason, "model": payload["model"], "host": host, "call": where.get("call"),
                          "step": where.get("step"), "attempts": attempts})
    logger.warning("writer_model: %s", WHY_FALLBACK.format(reason=reason))
    _ROUTE.set(None)
    sent_messages = list(messages)
    build = _FALLBACK_MESSAGES.get() if where.get("call") == MAIN else None
    if build is not None:               # 79.19.40.82 (6): the old instruction and message, not the short ones
        try:
            sent_messages = list(build())
        except Exception as exc:        # noqa: BLE001 -- its own messages, then
            logger.warning("writer_model: the fallback's messages were not built: %s", exc)
    t1 = time.time()
    text = fallback(sent_messages, max_tokens)
    seen = ai_chat.last_reply
    _event(rec, {"model": default_model(), "host": host_of(_env("LLM_BASE_URL")), "call": where.get("call"),
                 "step": where.get("step"), "seconds": round(time.time() - t1, 1),
                 "tokens_in": getattr(seen, "tokens_in", None), "tokens_out": getattr(seen, "tokens_out", None),
                 "finish_reason": getattr(seen, "finish_reason", None), "max_tokens": max_tokens, "fallback": True,
                 "attempts": attempts, "reason": reason})
    return text


def call_once(messages: Sequence[Any], max_tokens: int, timeout: float, call: str = "brief",
              poster: Optional[Callable[..., Dict[str, Any]]] = None) -> Tuple[str, Optional[str]]:
    """79.19.40.82 (5, WRITER_BRIEF): one call on the second model -- no retry, no fallback, no thinking budget; a
    chat_template_kwargs of WRITER_LLM_EXTRA_BODY gets enable_thinking false. (the reply's text, its finish_reason);
    an EndpointError raised as post's. Logged writer_model with call «brief»."""
    from . import ai_chat
    rec = _RECORD.get()
    payload, key, host = body(messages, int(max_tokens)), _env(API_KEY), host_of(_env(BASE_URL))
    if isinstance(payload.get("chat_template_kwargs"), dict):
        payload["chat_template_kwargs"] = {**payload["chat_template_kwargs"], "enable_thinking": False}
    ai_chat._stage_count()
    started = time.time()
    data = (poster or post)(endpoint(), payload, key, timeout)
    response = _response(data)
    text = ai_chat._reply_text(response, int(max_tokens))
    ai_chat._stage_call("writer_model", started, response)
    seen = ai_chat.last_reply
    finish = getattr(seen, "finish_reason", None)
    _event(rec, {"model": payload["model"], "host": host, "call": call, "step": call,
                 "seconds": round(time.time() - started, 1), "tokens_in": getattr(seen, "tokens_in", None),
                 "tokens_out": getattr(seen, "tokens_out", None), "finish_reason": finish,
                 "max_tokens": int(max_tokens), "fallback": False, "attempts": 1})
    return text, finish


announce()
