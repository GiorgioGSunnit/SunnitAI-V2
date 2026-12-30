import json
import os
import time
import logging
import traceback
from typing import Any, Optional

VERBOSE = os.getenv("VERBOSE_LOGGING", "false").lower() == "true"
logger = logging.getLogger("sunnitai.verbose")
# Printed whole, as JSON, instead of cut to 100 characters: the typed facts of a case (fact_signals), which a
# dry run cannot be read without (27 Oct).
FULL_KEYS = {"facts", "rules", "issues", "traceback", "prompt", "partial_reply", "late_reply",   # v79.19.1 (item 2)
             "opinion_text", "opinion_checks"}                                                   # v79.19.9 (Part 2)
# 79.19.40.45 (part 4a): printed whole for these events only -- None: every field; a set: those fields. The 100-character
# cut (_emit) stays for every other event and field.
FULL_EVENT_KEYS = {"line_pool": None, "line_candidates": None, "line_candidate_order": None, "line_step": {"roles"},
                   "writer_coverage": None, "fit_feed": {"verdicts"}, "rulings_filters": None, "passage_by_numbers": None,
                   "article_pairs": None, "article_pairs_load": None,    # 79.19.40.48: uncut
                   "card_rescue": None, "card_at_fit": None, "writer_must_use": None,     # 79.19.40.50: uncut
                   "distinction_notes": None, "distinction_notes_facts": None,           # 79.19.40.51: uncut
                   "notes_loaded": None, "notes_to_act": None,
                   # 79.19.40.52: uncut -- act_choice's own fields only (today's line, with the switches off, as before)
                   "act_choice": {"named_act", "candidates", "picked", "why", "asked"},
                   "act_by_stage": None, "request_parts": None,
                   "note_branches": None, "line_note_branch_sub": None,       # 79.19.40.53: uncut
                   "writer_line_holds": None,                                  # 79.19.40.54: uncut
                   "notes_by_meaning": None, "note_branch_bound": None,        # 79.19.40.55: uncut
                   "line_fallback_note": None, "line_note_bound": None,
                   # 79.19.40.48.1 (part 1): the timings' five fields whole, and the calls per stage
                   "interactive_single_shot_timings": {"round1", "round1_stages", "answer", "answer_stages", "counters"},
                   "stage_calls": None, "given_by_frame": None,
                   "remedy_by_function": None, "elements_test": None, "lead_fixed": None}      # 79.19.40.46
# 79.19.40.60 (repair, no switch): these events are printed as one JSON object per line, never cut -- «[VERBOSE:event]
# {…}», every field whole (the duration, when given, as «duration_ms»). Before, a field of an event in neither list was
# cut by _emit to its first 100 characters of repr (79.19.40.59's five lines unreadable in the server log).
JSON_EVENTS = {"client_position", "client_position_opponent_action", "articles_in_groups", "writer_plan",
               "found_listed", "facts_established",                                     # 79.19.40.59's lines
               "sentences", "judging_fixed", "judging_unjudged", "writer_call",         # 79.19.40.60's own
               "run_record",                                                            # 79.19.40.62 (RUN_RECORD)
               # 79.19.40.70: the line-choice slice's events whole (the k1 run's plans were cut at 100 characters)
               "line_wide", "line_choice", "client_line", "client_line_log_only", "intervals", "line_hint_departure",
               "writer_model", "writer_fallback",                                       # 79.19.40.79
               "writer_letter_stripped", "lists_same_code", "note_reask",               # 79.19.40.80
               "writer_prompt_short", "writer_prompt_short_missing", "writer_short_step_skipped",   # 79.19.40.81
               "writer_short_fallback", "writer_brief", "line_typed_special",           # 79.19.40.82
               "repeal_read", "repeal_to_writer", "citations_from_body"}           # 79.19.40.83
# 79.19.40.77 (part 4): with RULINGS_LOG_WHOLE on, the rulings' events printed as JSON_EVENTS are, whole -- per article
# one reads found, shortlisted, with a sentence, after pertinence, after each filter, after the check, to the writer, and
# by which channel. Off: printed as before.
RULINGS_EVENTS = {"rulings_for_record", "rulings_filters", "rulings_check", "passage_by_numbers", "rulings_funnel",
                  "rulings_rescued", "rulings_by_issue", "rulings_by_article", "rulings_all_outcomes",
                  "rulings_issue_unused",                                                    # 79.19.40.78 (part 4)
                  "rulings_issue_query"}                                                     # 79.19.40.80 (7)


def _rulings_whole(event: str) -> bool:
    if event not in RULINGS_EVENTS:
        return False
    try:
        from . import feature_flags
        return feature_flags.enabled("RULINGS_LOG_WHOLE")
    except Exception:       # noqa: BLE001 -- printed as before
        return False


# Printed whatever VERBOSE_LOGGING says: an exception the pipeline caught, with its traceback (v45d: a run failed with
# only "'bool' object is not iterable" to go on).
ALWAYS_EVENTS = {"pipeline_exception", "intake",     # v61: the request's intake, whatever VERBOSE_LOGGING says
                 "run_record"}                       # 79.19.40.62: logged only with RUN_RECORD on -- then always


# What traces a run: scripts/diagnose_long.py's case logs carry these whatever VERBOSE_LOGGING says.
TRACE_EVENTS = {"fact_rules", "case_analysis_plan_final", "case_analysis_plan_call", "case_analysis_plan_remake",
                "llm_reply_cut", "plan_then_write_fallback", "pipeline_exception", "citation_removed",
                "grounded_exclusion_accepted", "case_analysis_section_fit", "case_analysis_norme_split",
                "case_analysis_role_fit", "passage_capped", "case_analysis_norme_scope",       # v51
                "case_analysis_repetition_guard", "case_analysis_usucapione_conditional"}


def trace(event: str, data: dict = None, duration_ms: float = None):
    """For a path that captures vlog in place of printing it: the event printed all the same, if verbose or a trace."""
    if VERBOSE or event in TRACE_EVENTS:
        _emit(event, data, duration_ms)


def vlog(event: str, data: dict = None, duration_ms: float = None):
    """Log verbose event if VERBOSE_LOGGING=true (an ALWAYS_EVENTS one in any case)."""
    if VERBOSE or event in ALWAYS_EVENTS:
        _emit(event, data, duration_ms)


def exception_data(stage: str, exc: BaseException, **detail: Any) -> dict:
    """The pipeline_exception event's data for an exception being handled: where, what, and the full traceback."""
    return {"stage": stage, "error": f"{type(exc).__name__}: {exc}"[:500], "traceback": traceback.format_exc(), **detail}


def _emit(event: str, data: dict = None, duration_ms: float = None):
    from .answer_log import prefix                  # v79.19.18: the answer's [sid=<session>], when one is bound
    parts = [f"{prefix()}[VERBOSE:{event}]"]
    if event in JSON_EVENTS or _rulings_whole(event):       # 79.19.40.60: one JSON object, uncut (.77: part 4)
        body = dict(data or {}) if isinstance(data, dict) else {"data": data}
        if duration_ms is not None:
            body["duration_ms"] = round(duration_ms, 1)
        msg = f"{parts[0]} {json.dumps(body, ensure_ascii=False, default=str)}"
        logger.info(msg)
        print(msg, flush=True)
        return
    if duration_ms is not None:
        parts.append(f"duration={duration_ms:.1f}ms")
    if data:
        whole = FULL_EVENT_KEYS.get(event, ()) if event in FULL_EVENT_KEYS else ()
        for k, v in data.items():
            if k in FULL_KEYS or whole is None or k in whole:
                parts.append(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}")
            else:
                parts.append(f"{k}={repr(v)[:100]}")
    msg = " | ".join(parts)
    logger.info(msg)
    print(msg, flush=True)  # ensure visibility in journalctl


class Timer:
    """Context manager for timing code blocks."""
    def __init__(self, event: str, data: dict = None):
        self.event = event
        self.data = data or {}
        self.start = None

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        duration_ms = (time.time() - self.start) * 1000
        vlog(self.event, self.data, duration_ms)
