"""79.19.40.60 (part 7, WRITER_LENGTH, default off): the writer's length, seen and given room.

What limits the body (found before this part): the system text's «Massimo N parole.» (WRITER_MAX_WORDS, set into the
text by opinion_writer.with_words: it reaches the prompt) is a ceiling, never a target -- nothing in the prompt, the
plan's rule or a section's instruction asks for length; the reply's cap is WRITER_MAX_TOKENS (3000), and under
LLM_THINKING=per_call the writer's call asks thinking with THINKING_EXTRA_TOKENS (2000) more max_tokens -- the reasoning
and the reply share the 5000, so reasoning past 2000 tokens takes the reply's room (a reply cut there closes at its last
sentence: cut_closed, logged writer_cut).

With the switch on:
  - the writer's call logged «writer_call» (one JSON object, uncut): the words limit as the system text sends it, the
    setting, finish_reason, tokens in and out, max_tokens as sent, the reply's cap, thinking asked, its budget, the
    reasoning's tokens (tokens out less the reply's estimate), the reply's own, the body's words, a retry;
  - thinking budgeted apart: WRITER_THINKING_TOKENS (default THINKING_EXTRA_TOKENS) is the reasoning's budget, sent on
    top of WRITER_MAX_TOKENS (the default call: max_tokens = the cap + the budget, sent_tokens); a reply cut at the cap
    (finish_reason «length») whose own tokens are under WRITER_MAX_TOKENS -- the reasoning took past its budget -- is
    asked once more with max_tokens = the cap + the reasoning it took (REASONING_MARGIN more), so the reply has the whole
    cap to itself (at temperature 0 the reasoning repeats); writer_context's budget counts the cap and the budget both
    (opinion_writer.fixed_budget);
  - WRITER_OUTCOME_MIN_WORDS (default 0 = no floor): above 0, the plan's rule asks each outcome section for at least that
    many words, from the facts for and against and the companions (writer_plan.rule); no check enforces it.
The writer's sampling is not changed.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLAG = "WRITER_LENGTH"
EVENT = "writer_call"
THINKING_SETTING = "WRITER_THINKING_TOKENS"
REASONING_MARGIN = 1.1
_LIMIT_RE = re.compile(r"Massimo\s+([\d.]+)\s+parole")


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def thinking_budget() -> int:
    """WRITER_THINKING_TOKENS, else ai_chat.THINKING_EXTRA_TOKENS (not a number or below 0: that default)."""
    try:
        from .ai_chat import THINKING_EXTRA_TOKENS as default
    except Exception:           # noqa: BLE001
        default = 2000
    raw = os.getenv(THINKING_SETTING)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        n = int(str(raw).strip())
    except ValueError:
        return int(default)
    return n if n >= 0 else int(default)


def thinking_asked() -> bool:
    """The writer's call asks thinking (LLM_THINKING=per_call and WRITER_THINKING)."""
    try:
        from .lawyer_method import thinking_supported
        from .opinion_writer import writer_thinking
        return bool(thinking_supported() and writer_thinking())
    except Exception:           # noqa: BLE001
        return False


def sent_tokens(limit: int) -> int:
    """What the default writer call is passed so that the request's max_tokens is the reply's cap + the reasoning's
    budget (ai_chat.thinking_bind adds THINKING_EXTRA_TOKENS when thinking is asked: offset by it); limit unchanged
    with no thinking."""
    if not thinking_asked():
        return int(limit)
    from .ai_chat import THINKING_EXTRA_TOKENS
    return max(1, int(limit) + thinking_budget() - int(THINKING_EXTRA_TOKENS))


def words_sent(system: str) -> Optional[int]:
    """The words limit as the system text sends it («Massimo 2.000 parole.» -> 2000), None when it holds none."""
    m = _LIMIT_RE.search(system or "")
    if not m:
        return None
    try:
        return int(m.group(1).replace(".", ""))
    except ValueError:
        return None


def _tokens(text: str) -> int:
    from .opinion_writer import estimate_tokens
    return int(estimate_tokens(text or ""))


def call(fn: Callable[[List[Any], int], str], messages: List[Any], limit: int, default: bool
         ) -> Tuple[str, Dict[str, Any]]:
    """(the reply, {thinking, thinking_budget, retried, reasoning_tokens_first}) -- the call (default: fn, the writer's
    _default_call, passed sent_tokens); a reply cut at the cap under its own cap, the reasoning past its budget: once more with the cap + the
    reasoning taken."""
    from .opinion_writer import reply_seen
    think = thinking_asked()

    def use(msgs: List[Any], cap: int) -> str:     # the default call: the reasoning's budget on top of the cap
        return fn(msgs, sent_tokens(cap) if default else cap)
    info: Dict[str, Any] = {"thinking": think, "thinking_budget": thinking_budget() if think else 0, "retried": False}
    raw = str(use(messages, limit) or "")
    seen = reply_seen()
    if not think or seen.get("finish_reason") != "length":
        return raw, info
    reply_t = _tokens(raw)
    out_t = seen.get("tokens_out")
    if not isinstance(out_t, int) or reply_t >= limit:
        return raw, info
    reasoning = max(0, out_t - reply_t)
    info["reasoning_tokens_first"] = reasoning
    raised = limit + int(reasoning * REASONING_MARGIN) - info["thinking_budget"]
    if raised <= limit:
        return raw, info
    try:
        again = str(use(messages, raised) or "")
    except Exception as exc:    # noqa: BLE001 -- the first reply goes on
        logger.warning("writer_length: the retry with room for the reasoning failed: %s", exc)
        info["retry_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return raw, info
    if again.strip():
        info["retried"] = True
        info["retry_max_tokens"] = raised
        return again, info
    return raw, info


def log(state: Dict[str, Any], system: str, seen: Dict[str, Any], raw: str, info: Optional[Dict[str, Any]],
        path: str = "single") -> Dict[str, Any]:
    """«writer_call» (switch on): the limit sent, the reply's finish and tokens, the reasoning's share."""
    from .opinion_writer import max_tokens, max_words
    info = info or {}
    reply_t = _tokens(raw)
    out_t = seen.get("tokens_out")
    rec = {"path": path, "words_limit_sent": words_sent(system), "words_setting": max_words(),
           "finish_reason": seen.get("finish_reason"), "tokens_in": seen.get("tokens_in"), "tokens_out": out_t,
           "max_tokens_sent": seen.get("max_tokens"), "reply_cap": max_tokens(),
           "thinking": bool(info.get("thinking")), "thinking_budget": info.get("thinking_budget", 0),
           "reply_tokens_est": reply_t,
           "reasoning_tokens_est": (max(0, out_t - reply_t) if isinstance(out_t, int) and info.get("thinking")
                                    else None),
           "body_words": len((raw or "").split()), "retried": bool(info.get("retried"))}
    for k in ("reasoning_tokens_first", "retry_max_tokens", "retry_error"):
        if k in info:
            rec[k] = info[k]
    if isinstance(state, dict):
        state[EVENT] = rec
    try:
        from .verbose_logger import vlog
        vlog(EVENT, rec)
    except Exception:           # noqa: BLE001
        logger.debug("writer_length: not logged", exc_info=True)
    return rec
