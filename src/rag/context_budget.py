"""v79.19.24: the model's context as one setting -- CONTEXT_BUDGET (tokens; default 32768, the served window). The budgets
sized for the 20,000-token serving context of October 2026 (WINDOW_20K) grow with it, HEADROOM_TOKENS (2,000) kept free:
budget() is the window less the headroom -- 30,768 at 32,768, 18,000 at 20,000. scaled(value, fixed) gives such a budget
its share of the room beyond the fixed tokens beside it (a reply's max_tokens, a prompt part that does not grow):
value x (budget() - fixed) / (18,000 - fixed). CONTEXT_BUDGET=20000 gives every one of them back exactly as it was.

The budgets it sizes (read at import, as the module constants they are; the two with an env setting of their own keep it,
and it wins):
  defensive_generation._DRAFT_INPUT_BUDGET   13,000 -> 25,768 estimated tokens (fixed: _PARERE_TOKENS, 5,000); the
                                             draft's retry at 7/10 of it, the plan prompt (ptw._plan_human) with it
  defensive_generation._FACTS_CHARS          12,000 -> 20,512 chars of the case (dg._case_text); its twins
                                             fact_signals._CASE_CHARS and plan_then_write._review_call's cut with it
  defensive_generation._APPLICABILITY_MAX_CHECKED   36 -> 71 (the articles the draft's budget holds at full text)
  plan_then_write.SECTION_TEXT_CHARS         the article texts of §2, §3, §4: 8,000 / 15,000 / 9,000 -> 13,674 /
                                             25,640 / 15,384 chars (section_fit still fits each call to its window)
  chatbot.session.HISTORY_CHAR_BUDGET        24,000 -> 53,184 chars of history (fixed: 7,500 -- the answering step's
                                             system prompt, its data, a level-4 answer); HISTORY_CHAR_BUDGET wins
  utils.document.document_char_limit         40,000 -> 72,949 chars of an uploaded document (fixed: the 2,500-token
                                             answer); DOCUMENT_TEXT_CHARS wins
Not here: section_fit's own window (MODEL_CONTEXT_TOKENS, already 32,768), and the caps sized for a reply's length, a
call's latency or a batch's quality rather than the window (the grading batch, the fit's call cap, the writer's material).

  window()                  CONTEXT_BUDGET, else DEFAULT_WINDOW
  budget()                  window() - HEADROOM_TOKENS
  scaled(value, fixed=0)    a 20k-sized budget at this window (never under a quarter of its 20k value)
"""

import logging
import os

logger = logging.getLogger(__name__)

CONTEXT_ENV = "CONTEXT_BUDGET"
DEFAULT_WINDOW = 32768
HEADROOM_TOKENS = 2000
WINDOW_20K = 20000                  # the serving context the scaled budgets were sized for


def window() -> int:
    raw = (os.getenv(CONTEXT_ENV) or "").strip()
    if not raw:
        return DEFAULT_WINDOW
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= HEADROOM_TOKENS:
        logger.warning("%s=%r is not a context size in tokens: using %d", CONTEXT_ENV, raw, DEFAULT_WINDOW)
        return DEFAULT_WINDOW
    return value


def budget() -> int:
    return window() - HEADROOM_TOKENS


def scaled(value: int, fixed: int = 0) -> int:
    """A budget sized for the 20k window, at this one: its share of the room beyond `fixed` tokens grown with budget();
    at CONTEXT_BUDGET=20000 exactly `value`; never under a quarter of it."""
    room_20k = WINDOW_20K - HEADROOM_TOKENS - fixed
    return max(value // 4, int(value * (budget() - fixed) / room_20k))
