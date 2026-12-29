"""79.19.40.81 (1, 2; WRITER_PROMPT_SHORT, default off): the writer's short instruction and what depends on the old titles.

1) The writer's system text (the main call, its retry for length, every re-ask that reuses its messages) is the text
   of data/writer_prompt_short.txt, read when the answer's prompt is built, whole: nothing of the current system text
   is added to it. Missing or empty: logged writer_prompt_short_missing, the current instruction (the switch as off
   for that answer). The user message as today, with two edits: the heading of «PUNTI DA CHIARIRE CON IL CLIENTE»
   becomes POINTS_LEAD (human), and the «Articoli da trattare uno per uno» list is not given (opinion_writer.write
   gives no must list: no block, no rule, no duty check after the writer). Logged writer_prompt_short {call, sha256,
   chars} per call.
   Not applied (logged writer_short_step_skipped): the institutes form (its own instruction and sections) and the
   claims path (CLAIMS_FIRST: its own calls).
2) After the writer, the steps that read the old titles («ESITO n — … — art. …», «DOMANDA n», «Linea principale»):
   - the plan check (run_check here, in place of writer_plan.run_check): an outcome treated when its lead is cited
     anywhere in the body; the request's questions answered when a section follows the last section citing an
     outcome (not «VALUTAZIONE», not «Ulteriore profilo da considerare») -- since 79.19.40.82 (1) recorded only, never
     a re-ask (reask_reason: untreated, passage, note or none); a passage «sulla questione» and a note's
     article as before, the re-ask words without «ESITO»; the closing assessment and the chosen line first in it
     recorded only; the «ESITO» layout checks not run. One re-ask at most, on the same messages (the short text as
     system), the lines REASK_* naming what is missing;
   - the line-match re-ask, the required-articles / line-holds rewrite and the secondary paragraphs: skipped, logged.
   No step adds an «ESITO» title or moves a section.
"""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "WRITER_PROMPT_SHORT"
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                    "writer_prompt_short.txt")
EVENT = "writer_prompt_short"
MISSING_EVENT = "writer_prompt_short_missing"
SKIP_EVENT = "writer_short_step_skipped"
FALLBACK_EVENT = "writer_short_fallback"
WHY_FALLBACK = "scrittore separato non raggiunto: istruzione e controlli di prima per questa risposta"
POINTS_LEAD = ("PUNTI DA CHIARIRE CON IL CLIENTE (non elencarli nel parere: servono solo per i fatti mancanti "  # «bozza»
               "della valutazione)")
FURTHER_TITLE = "Ulteriore profilo da considerare"
# the plan check's re-ask, without the old titles
REASK_UNTREATED = ("Nella stesura precedente non sono trattati questi articoli del piano: {articles}. Scrivi di nuovo "  # «bozza»
                   "il parere intero, con le stesse sezioni, applicandoli ai fatti.")
REASK_UNTREATED_ALSO = " Tratta inoltre, applicandoli ai fatti, questi articoli del piano: {articles}."      # «bozza»
REASK_QUESTIONS = ("Nella stesura precedente manca la risposta alle domande della richiesta: {items}. Scrivi di nuovo "  # «bozza»
                   "il parere intero, con le stesse sezioni, rispondendo a ciascuna dopo la linea principale.")
REASK_QUESTIONS_ALSO = " Rispondi inoltre, dopo la linea principale, alle domande della richiesta: {items}."  # «bozza»
REASK_ISSUE = ("Nella stesura precedente non è usata la pronuncia sulla questione che ti è stata data: {items}. Scrivi "  # «bozza»
               "di nuovo il parere intero, con le stesse sezioni, usando ciascuna di queste pronunce dove decide la "
               "questione, con i suoi estremi.")
REASK_ISSUE_ALSO = (" Usa inoltre, dove decide la questione e con i suoi estremi, la pronuncia sulla questione che ti "  # «bozza»
                    "è stata data: {items}.")
REASK_ISSUE_ITEM = "per l'art. {lead}, {estremi}: «{passage}»"                                        # «bozza»
# the steps skipped, and why (logged)
WHY_FORM = "modulo degli istituti: ha la sua istruzione e le sue sezioni"
WHY_CLAIMS = "percorso CLAIMS_FIRST: ha le sue chiamate"
WHY_LINE_MATCH = "cerca la sezione «Linea principale» per titolo"
WHY_MUST_USE = "riscrive la sezione «Linea principale» trovata per titolo"
WHY_SECONDARY = "colloca i paragrafi dopo le sezioni della linea trovate per titolo"
WHY_LAYOUT = "controlla i titoli «ESITO n»"
WHY_ASSESSMENT = "la sua richiesta nomina gli esiti del piano: solo registrato"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _vlog(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001
        logger.debug("writer_short: not logged", exc_info=True)


def load(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """{text, sha256, chars} -- the file read now; None with the switch off, or the file missing or empty (logged)."""
    if not enabled():
        return None
    where = path or PATH
    try:
        with open(where, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        _vlog(MISSING_EVENT, {"path": where, "why": f"{type(exc).__name__}"})
        return None
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        _vlog(MISSING_EVENT, {"path": where, "why": "vuoto"})
        return None
    return {"text": text, "sha256": hashlib.sha256(data).hexdigest(), "chars": len(text)}


def log_call(short: Optional[Dict[str, Any]], call: str) -> None:
    if short is not None:
        _vlog(EVENT, {"call": call, "sha256": short["sha256"], "chars": short["chars"]})


def fell_back() -> None:
    """79.19.40.82 (6): the separate writer fell back to the default model -- the answer written as if this switch and
    WRITER_BRIEF were off (opinion_writer.write); logged."""
    _vlog(FALLBACK_EVENT, {"why": WHY_FALLBACK})


def skipped(step: str, why: str) -> None:
    _vlog(SKIP_EVENT, {"step": step, "why": why})


def human(text: str) -> str:
    """(1a): the points' heading as POINTS_LEAD -- the list under it unchanged."""
    from .opinion_writer import OPEN_POINTS_LEAD
    return (text or "").replace(f"{OPEN_POINTS_LEAD}:\n", f"{POINTS_LEAD}:\n", 1)


# --- the plan check (2) ----------------------------------------------------------------------------------------------

def _top_sections(text: str) -> List[Dict[str, Any]]:
    """The body's top-level sections that open with a heading: [{title, body}] (a text before the first: none)."""
    from .opinion_writer import LEAD_RANK, draft_headings
    lines = (text or "").split("\n")
    heads = [h for h in draft_headings(lines) if h["rank"] < LEAD_RANK]
    if not heads:
        return []
    top = min(h["rank"] for h in heads)
    tops = [h for h in heads if h["rank"] == top]
    ends = [h["at"] for h in tops[1:]] + [len(lines)]
    return [{"title": str(h.get("title") or ""), "body": "\n".join(lines[h["at"]:end])} for h, end in zip(tops, ends)]


def _closing(title: str) -> bool:
    from .writer_plan import _assess_title
    plain = " ".join((title or "").split()).strip(" :")
    return _assess_title(plain) or plain.lower().startswith(FURTHER_TITLE.lower())


def untreated(text: str, plan: Optional[Dict[str, Any]]) -> List[int]:
    """The outcomes (1-based) whose lead the body never cites."""
    from . import must_use
    return [n for n, o in enumerate((plan or {}).get("outcomes") or [], 1) if not must_use.present(text, o["lead"])]


def questions_answered(text: str, plan: Optional[Dict[str, Any]]) -> bool:
    """A section after the last section citing an outcome's lead (none citing one: any section) that is neither the
    assessment nor the further profile."""
    from . import must_use
    secs = _top_sections(text)
    leads = [o["lead"] for o in (plan or {}).get("outcomes") or []]
    last = max((i for i, s in enumerate(secs) if any(must_use.present(s["body"], x) for x in leads)), default=-1)
    return any(not _closing(s["title"]) for s in secs[last + 1:])


def _issue_reask(unused: Sequence[Dict[str, Any]], alone: bool) -> str:
    from . import writer_plan
    from .corpus_laws import cited_label
    items = "; ".join(REASK_ISSUE_ITEM.format(lead=cited_label(u["lead"]), estremi=u["estremi"],
                                              passage=" ".join(str(u["text"]).split())[:writer_plan.REASK_ISSUE_CHARS])
                      for u in unused)
    return REASK_ISSUE.format(items=items) if alone else REASK_ISSUE_ALSO.format(items=items)


def _ask(plan: Dict[str, Any], gaps: Sequence[int], qgaps: Sequence[Dict[str, Any]],
         unused: Sequence[Dict[str, Any]], note_missing: Sequence[str]) -> str:
    from . import note_reask
    from .corpus_laws import cited_label
    ask = ""
    if gaps:
        ask = REASK_UNTREATED.format(articles=", ".join(f"art. {cited_label(plan['outcomes'][n - 1]['lead'])}"
                                                        for n in gaps))
    if qgaps:
        items = "; ".join(str(q.get("question") or "") for q in qgaps)
        ask += REASK_QUESTIONS_ALSO.format(items=items) if ask else REASK_QUESTIONS.format(items=items)
    if unused:
        ask += _issue_reask(unused, alone=not ask)
    if note_missing:
        ask += note_reask.reask(note_missing, alone=not ask)
    return ask


def reask_reason(gaps: Sequence[int], unused: Sequence[Dict[str, Any]], note_missing: Sequence[str]) -> str:
    """79.19.40.82 (1): why the plan's re-ask runs -- «untreated» (a lead never cited), «passage» (a passage «sulla
    questione» unused), «note» (a note's article, NOTE_REASK), joined by «+» when more than one; «none»: no re-ask."""
    why = [w for w, hit in (("untreated", gaps), ("passage", unused), ("note", note_missing)) if hit]
    return "+".join(why) or "none"


def run_check(plan: Optional[Dict[str, Any]], raw: str, messages: List[Any], limit: int,
              call: Callable[[List[Any], int], str], short: Optional[Dict[str, Any]] = None,
              issue: Optional[Dict[str, List[Dict[str, Any]]]] = None, note: Optional[str] = None) -> Dict[str, Any]:
    """writer_plan.run_check's record ({raw, sections_found, reasked, …}) by the short form's rules (the module's
    docstring, 2)."""
    from . import note_reask, plan_questions, writer_plan
    if not plan or not raw.strip():
        return {"raw": raw, "sections_found": [], "reasked": False}
    n = len(plan["outcomes"])
    chosen_plan = bool(plan.get("chosen"))
    if writer_plan.need_fact() and n >= 2:
        skipped("plan_layout", WHY_LAYOUT)
    if chosen_plan:
        skipped("plan_layout_held", WHY_LAYOUT)
    judged = writer_plan.assessed() and n > 0
    if judged:
        skipped("plan_assessment", WHY_ASSESSMENT)
    gaps = untreated(raw, plan)
    entries = plan_questions.entries(plan)
    qgaps = [] if not entries or questions_answered(raw, plan) else list(entries)
    unused = writer_plan.issue_unused(raw, plan, issue)
    note_missing = note_reask.missing(raw, note) if note else []
    extra: Dict[str, Any] = {"short": True}
    # 79.19.40.82 (1): the questions recorded only, never a re-ask -- the answer's section cites the outcomes' articles,
    # so no section «after the last one citing an outcome» was found in n8 and n9 (15 re-asks in 16 answers, the same
    # questions unanswered after them)
    extra["reask_reason"] = reask_reason(gaps, unused, note_missing)

    def recorded(text: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if judged:
            out["assessment_found"] = writer_plan.assessment_found(text, plan)
            if chosen_plan:
                out["valuation_first"] = writer_plan.valuation_first(text, plan)
        return out
    extra.update(recorded(raw))
    if entries:
        extra["questions_unanswered"] = [q["n"] for q in qgaps]
    if issue:
        extra["issue_unused"] = [u["estremi"] for u in unused]
    if note:
        extra["note_missing"] = note_missing
    if not gaps and not unused and not note_missing:
        return {"raw": raw, "sections_found": list(range(1, n + 1)), "reasked": False, **extra}
    from langchain_core.messages import HumanMessage
    ask = _ask(plan, gaps, [], unused, note_missing)
    again = list(messages[:-1]) + [HumanMessage(content=f"{messages[-1].content}\n\n{ask}")]
    log_call(short, "plan_reask")
    try:
        second = str(call(again, limit) or "")
    except Exception as exc:    # noqa: BLE001 -- the first draft goes out
        logger.warning("writer_short: the re-ask failed: %s", exc)
        second = ""
    out = second if second.strip() else raw
    gaps2 = untreated(out, plan)
    extra.update({f"{k}_first": v for k, v in recorded(raw).items()})
    extra.update(recorded(out))
    if entries:
        qgaps2 = [] if questions_answered(out, plan) else list(entries)
        extra.update({"questions_unanswered": [q["n"] for q in qgaps2],
                      "questions_unanswered_first": [q["n"] for q in qgaps]})
    if issue:
        extra.update({"issue_unused": [u["estremi"] for u in writer_plan.issue_unused(out, plan, issue)],
                      "issue_unused_first": [u["estremi"] for u in unused]})
    if note:
        still = note_reask.missing(out, note) if note_missing else []
        extra.update({"note_missing": still, "note_missing_first": note_missing})
        if note_missing:
            note_reask.log(note_missing, True, still)
    return {"raw": out, "sections_found": [k for k in range(1, n + 1) if k not in gaps2], "reasked": True,
            "missing_first": gaps, **({"missing_after": gaps2} if gaps2 else {}), **extra}

