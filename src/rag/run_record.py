"""79.19.40.62 (part 3, RUN_RECORD, default false): what ran, and each stage's output -- one record an answer.

Changes no answer. On: feature_flags.enabled keeps every switch it reads and the value it returned (process-wide,
cleared at each request's start: begin); at the end of an answer (emit) one record is built from the answer's state
and logged as one whole JSON line «run_record» (verbose_logger.JSON_EVENTS; printed whatever VERBOSE_LOGGING says, as
the record is asked for); scripts/repeat_run.py copies that line beside the answer as stages.json.

The record: version, switches {name: value} (every one read through feature_flags.enabled, and DISTINCTION_NOTES'
mode), settings {name: value} (read through the readers SETTING_READERS names, at the record's time), model;
sentences [{id, text}]; retrieved [{label, grade, dropped}] (the records); fit {verdicts, judgments}; notes {applied,
judged, beyond_cap, per_note (the raw fact replies, state, fact_states; 79.19.40.65: «confirm» per key), authority,
branches (the branch record), handed {key: labels} (what the line step was handed under each key); 79.19.40.65, with
NOTE_FACTS_CONFIRM on: confirm_calls, confirm_refused, confirm_failed, confirm_seconds}; line_step {status, candidates [with their
marks], roles, line, subordinate, fallback} (and the civil part's when it ran); writer_plan; writer_call; final_text.
Off: nothing kept, nothing logged.
"""
from __future__ import annotations

import importlib
import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

FLAG = "RUN_RECORD"
EVENT = "run_record"
HANDED_KEY = "distinction_handed"
HANDED_KEYS = ("articles", "lead", "branch_lead", "subordinate", "bound", "recommended")
# (setting, module, reader): the settings recorded, each through the reader the code itself calls
SETTING_READERS = (
    ("NOTES_JUDGE_MAX", "distinction_notes", "judge_max"),
    ("NOTES_PER_CALL", "distinction_notes", "each_batch"),          # 79.19.40.64 (part 3)
    ("NOTE_FACTS_TIMEOUT_S", "distinction_notes", "each_timeout_s"),
    ("NOTE_CONFIRM_TIMEOUT_S", "distinction_notes", "confirm_timeout_s"),   # 79.19.40.65
    ("NOTES_MAX", "distinction_notes", "notes_max"),
    ("NOTES_MEANING_TOP", "distinction_notes", "meaning_top_n"),
    ("NOTES_MEANING_MIN", "distinction_notes", "meaning_min"),
    ("NOTES_MEANING_TIMEOUT_S", "distinction_notes", "meaning_timeout_s"),
    ("line_step reserve_s (config file)", "line_step", "reserve_s"),
    ("OUTCOMES_MAX", "writer_plan", "outcomes_max"),
    ("WRITER_OUTCOME_MIN_WORDS", "writer_plan", "outcome_min_words"),
    ("WRITER_MAX_WORDS", "opinion_writer", "max_words"),
    ("WRITER_MAX_TOKENS", "opinion_writer", "max_tokens"),
    ("WRITER_THINKING_TOKENS", "writer_length", "thinking_budget"),
    ("WRITER_FIT_PASSAGE_SCOPE", "fit_passage", "recorded_scope"),  # 79.19.40.67: None with WRITER_FIT_PASSAGE off
    ("FIT_NOT_VETO_GRADE2_TOP_N", "fit_not_veto", "top_n"),         # 79.19.40.68 (A)
    ("FIT_REASONING_TOKENS", "applicability", "reasoning_tokens"),  # 79.19.40.68 (D)
    ("FIT_REASONING_DEADLINE_S", "applicability", "reasoning_deadline_s"),
    ("WRITER_REFERENCE_CHARS", "writer_shelves", "reference_chars"),    # 79.19.40.68 (E)
    ("LEGAL_CHECK_TOKENS", "legal_check", "tokens"),                # 79.19.40.68 (F)
    ("LEGAL_CHECK_TIMEOUT_S", "legal_check", "timeout_s"),
)
CANDIDATE_KEYS = ("id", "article", "road", "grade", "verdict", "fit", "fit_no", "fit_said_no", "charged", "note_lead",
                  "note_branch_lead", "note_bound", "note_sub", "note_recommended", "no_record", "fed_source")


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.recording()


def begin() -> None:
    """A request's start: the switches read so far forgotten."""
    from . import applicability, feature_flags
    feature_flags.reset_read()
    applicability.runs_reset()          # 79.19.40.68: the fit's calls, from here on


def settings() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, mod, fn in SETTING_READERS:
        try:
            out[name] = getattr(importlib.import_module(f"{__package__}.{mod}"), fn)()
        except Exception as exc:        # noqa: BLE001 -- a reader that fails is said, never the answer
            out[name] = f"non letto: {type(exc).__name__}"
    return out


def model() -> str:
    try:
        from .ai_chat import _chat_kwargs
        return str(_chat_kwargs.get("model") or "")
    except Exception:           # noqa: BLE001
        return ""


def _line_step(part: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(part, dict):
        return {}
    trace = part.get("line_step") if isinstance(part.get("line_step"), dict) else {}
    return {"status": part.get("status"), "error": part.get("error") or "",
            "candidates": [{k: c[k] for k in CANDIDATE_KEYS if k in c} for c in trace.get("candidates") or []
                           if isinstance(c, dict)],
            "roles": list(trace.get("roles") or []), "line": trace.get("lead") or "",
            "subordinate": trace.get("subordinate") or "", "subordinates": list(trace.get("subordinates") or []),
            "fallback": bool(trace.get("fallback"))}


def build(state: Optional[Dict[str, Any]], answer: str) -> Dict[str, Any]:
    from . import distinction_notes as dn, feature_flags, fit_passage
    from .. import version
    state = state if isinstance(state, dict) else {}
    switches = feature_flags.read_flags()
    switches[dn.NOTES_FLAG] = dn.mode()
    switches[FLAG] = True
    try:
        sentences = [{"id": sid, "text": text} for sid, text in dn._case_sentences(state)]
    except Exception:           # noqa: BLE001
        sentences = []
    records = state.get("records") if isinstance(state.get("records"), dict) else {}
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    notes_rec = state.get("distinction_notes") if isinstance(state.get("distinction_notes"), dict) else {}
    each = dn.each_line(state)
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    rec = {"version": version.current(), "switches": dict(sorted(switches.items())), "settings": settings(),
           "model": model(), "sentences": sentences,
           "retrieved": [{"label": str(k), "grade": v.get("grade"), "dropped": bool(v.get("dropped"))}
                         for k, v in records.items() if isinstance(v, dict)],
           "fit": {"verdicts": dict(fit.get("verdicts") or {}), "judgments": list(fit.get("judgments") or [])},
           "notes": {"applied": list(notes_rec.get("applied") or []), "judged": each["judged"],
                     "beyond_cap": each["beyond_cap"], "per_note": each["per_note"],
                     "authority": notes_rec.get("authority") or {}, "guide": list(notes_rec.get("guide") or []),
                     "branches": dn.branches_line(state) if dn.branches_on() else {},
                     "handed": dict(state.get(HANDED_KEY) or {}),
                     **(dn.confirm_line(state) if dn.confirm_on() else {})},       # 79.19.40.65
           "line_step": _line_step(step),
           **({"line_step_civil": _line_step(step.get("civil"))} if isinstance(step.get("civil"), dict) else {}),
           "writer_plan": state.get("writer_plan"), "writer_call": state.get("writer_call"),
           **({"fit_passage": fit_passage.diagnostic(state, answer)} if fit_passage.enabled() else {}),   # .66
           **build_68(state),                                                  # 79.19.40.68
           **({"writer_model": state.get("writer_model")} if "writer_model" in state else {}),     # 79.19.40.79
           "final_text": str(answer or "")}
    return json.loads(json.dumps(rec, ensure_ascii=False, default=str))


def _roles(step: Dict[str, Any]) -> Dict[str, str]:
    trace = step.get("line_step") if isinstance(step.get("line_step"), dict) else {}
    return {str(r.get("article")): str(r.get("ruolo") or "") for r in trace.get("roles") or [] if isinstance(r, dict)}


def build_68(state: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.68: per answer -- A's admitted articles {label, grade, rank, fit, candidate, role, shelf} (FIT_NOT_VETO);
    B's judgments turned «dipende» (FIT_FORM_DEPENDS); C's kept sentences (KEEP_RETRIEVED_CITATIONS); the fit's calls
    and seconds, each judge run (D's switch said in each); E's shelves (WRITER_SHELVES); F's check (LEGAL_CHECK); the
    messages saved, their sha256 and sizes (answer_messages)."""
    from . import applicability, answer_messages, feature_flags, fit_not_veto, legal_check, writer_shelves
    out: Dict[str, Any] = {"fit_calls": applicability.runs()}
    op = state.get("opinion_writer") if isinstance(state.get("opinion_writer"), dict) else {}
    tiers = {str(t.get("label")): str(t.get("tier") or "") for t in (op or {}).get("texts") or []
             if isinstance(t, dict) and t.get("label")}
    if fit_not_veto.enabled():
        got = (state.get(fit_not_veto.KEY) or {}).get("admitted") if isinstance(state.get(fit_not_veto.KEY), dict) \
            else None
        if got is None:
            got = fit_not_veto.admitted(state)
        step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
        trace = step.get("line_step") if isinstance(step.get("line_step"), dict) else {}
        cands = {str(c.get("article")) for c in trace.get("candidates") or [] if isinstance(c, dict)}
        roles = _roles(step)
        line = trace.get("fit_not_veto") if isinstance(trace.get("fit_not_veto"), dict) else {}
        out["fit_not_veto"] = {
            "admitted": [{"label": label, "grade": v.get("grade"), "rank": v.get("rank"),
                          "fit": fit_not_veto.verdict_word(state, label), "candidate": label in cands,
                          "role": roles.get(label, ""), "shelf": tiers.get(label, "")} for label, v in got.items()],
            "line": {k: line.get(k) for k in ("lifted", "added", "beyond", "kept_out", "cap") if k in line}}
    if applicability.form_depends_on():
        fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
        out["fit_form_depends"] = {
            "turned": list(fit.get("form_depends") or []),
            "verdicts": sorted(str(k) for k, v in (fit.get("verdicts") or {}).items()
                               if isinstance(v, dict) and v.get("state") == applicability.STATE_FORM_REJECTED)}
    if feature_flags.enabled("KEEP_RETRIEVED_CITATIONS", False):
        out["citations_kept"] = list(((op or {}).get("checks") or {}).get("citations_kept") or [])
    if writer_shelves.enabled():
        out["writer_shelves"] = state.get(writer_shelves.KEY) or {}
    if legal_check.enabled():
        out["legal_check"] = state.get(legal_check.KEY) or {}
    got = answer_messages.summary(state)
    if got:
        out["messages"] = got
    return out


def emit(state: Optional[Dict[str, Any]], answer: str) -> Optional[Dict[str, Any]]:
    """The answer's record, logged as one whole JSON line -- None with the switch off; never fails the answer."""
    if not enabled():
        return None
    try:
        rec = build(state, answer)
    except Exception as exc:    # noqa: BLE001
        logger.warning("run_record: not built: %s", exc)
        return None
    try:
        from .verbose_logger import vlog
        vlog(EVENT, rec)
    except Exception:           # noqa: BLE001
        logger.debug("run_record: not logged", exc_info=True)
    return rec


def from_log(path: str, sid: str) -> Optional[Dict[str, Any]]:
    """The last «run_record» line of the answer «sid» in a server log, read back -- None with none."""
    mark = f"[sid={sid}] [VERBOSE:{EVENT}] "
    found: Optional[str] = None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                at = line.find(mark)
                if at >= 0:
                    found = line[at + len(mark):].rstrip("\n")
    except OSError:
        return None
    if found is None:
        return None
    try:
        got = json.loads(found)
    except ValueError:
        return None
    return got if isinstance(got, dict) else None


def header_switches(env: Dict[str, str]) -> Dict[str, str]:
    """scripts/repeat_run.py's run_header: the env file's switches -- the entries whose value is a switch word
    (true/false/on/off/yes/no/1/0) and DISTINCTION_NOTES; never a name that reads as a secret (KEY, TOKEN, SECRET,
    PASSWORD)."""
    words = {"1", "0", "true", "false", "yes", "no", "on", "off"}
    out: Dict[str, str] = {}
    for k, v in env.items():
        if any(x in k.upper() for x in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            continue
        if str(v).strip().lower() in words or k == "DISTINCTION_NOTES":
            out[k] = str(v).strip()
    return dict(sorted(out.items()))
