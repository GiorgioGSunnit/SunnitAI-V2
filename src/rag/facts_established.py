"""79.19.40.59 (part 3, FACTS_ESTABLISHED, default off): what the case states and what code computed are established.

Found before the build (the report's «find and report»): «[da verificare]» is added after the writer by
opinion_writer.checks -- terms_flagged (a term or a date, _TERM_RE, whose words are not in the rendered block and that
the case or a given article does not state word for word: _term_present / known_norm) and pena_flagged (a pena or a
prescription its offence's text does not give: figure_issues); the claims path (CLAIMS_FIRST) marks the claims no
source holds. The writer is given the rendered block («Profili processuali (calcolati)», PROCEDURE_HEADING) in its
message before writing, and opinion_writer.final_text appends it again after the body.

With the switch on (opinion_writer.write):
  - the case's numbered sentences that state a date, a sum or a duration (facts) reach the writer as «fatti accertati»,
    each with its id; the rendered block's lines holding a figure or a date (opinion_writer.block_figures) reach it as
    established results, each with its source (the articles the line names, else the block) -- FACTS_HEAD,
    COMPUTED_HEAD; the system gets RULE: «da verificare» only for a fact the case does not state, saying what to ask;
  - the checks (opinion_writer.checks «established»): a term, a date or a pena whose every figure and date appears in
    the case, in the rendered block or in a given article's text (figure_known) is never marked.
Logged «facts_established» {facts, computed_given, tags_before, tags_after} once per answer. Every printed line a draft
(«bozza», docs/copy_review.md).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "FACTS_ESTABLISHED"
EVENT = "facts_established"
FACTS_HEAD = "FATTI ACCERTATI (dichiarati nel caso):"                                               # «bozza»
COMPUTED_HEAD = "RISULTATI ACCERTATI (calcolati dal codice prima della stesura):"                   # «bozza»
COMPUTED_ITEM = "- {result} (fonte: {source})"                                                      # «bozza»
SOURCE_BLOCK = "Profili processuali e termini, calcolo del codice"                                  # «bozza»
RULE = ("\n\nI fatti accertati e i risultati accertati sono stabiliti: non scriverli come da verificare. Scrivi «da "
        "verificare» solo per un fatto che il caso non indica, e in quel caso di' che cosa chiedere all'assistito.")  # «bozza»
_SUM_RE = re.compile(r"(?:€\s*\d|\d[\d.,]*\s*(?:euro|€)|\beuro\b)", re.IGNORECASE)


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("facts_established: %s not logged", event, exc_info=True)


def case_sentences(state: Dict[str, Any], case: str) -> List[Dict[str, str]]:
    """The case's numbered sentences (state «sentences», the system's assumptions out); none kept: the case split."""
    got = [{"id": str(x["id"]), "text": " ".join(str(x.get("text") or "").split())}
           for x in (state or {}).get("sentences") or [] if isinstance(x, dict) and x.get("id")
           and x.get("source") != "sistema" and str(x.get("text") or "").strip()]
    if got:
        return got
    from . import issue_records         # 79.19.40.60 (part 1, SENTENCES_WHOLE): the pieces, numbered as the flow does
    if issue_records.whole_on():
        return [{"id": f"S{i}", "text": t} for i, t in enumerate(issue_records._split(case or ""), 1)]
    parts = [" ".join(x.split()) for x in re.split(r"(?<=[.;!?])\s+|\n+", case or "") if x.strip()]
    return [{"id": f"S{i}", "text": t} for i, t in enumerate(parts, 1)]


def has_figure(text: str) -> bool:
    from .opinion_writer import _dates, figures_of
    return bool(figures_of(text) or _dates(text) or _SUM_RE.search(text or ""))


def facts(state: Dict[str, Any], case: str) -> List[Dict[str, str]]:
    """The case's sentences that state a date, a sum or a duration."""
    return [s for s in case_sentences(state, case) if has_figure(s["text"])]


def computed(rendered: str) -> List[Dict[str, str]]:
    """The rendered block's lines holding a figure or a date, each with its source: the articles it names, else the
    block."""
    from . import citations
    from .opinion_writer import block_figures
    out = []
    for line in block_figures(rendered):
        named = list(dict.fromkeys(citations.label(r) for r in citations.article_refs(line)))
        out.append({"result": line, "source": ", ".join(f"art. {x}" for x in named) if named else SOURCE_BLOCK})
    return out


def block(found: Sequence[Dict[str, str]], results: Sequence[Dict[str, str]]) -> str:
    parts = []
    if found:
        parts.append(FACTS_HEAD + "\n" + "\n".join(f"- {s['id']}: {s['text']}" for s in found))
    if results:
        parts.append(COMPUTED_HEAD + "\n" + "\n".join(COMPUTED_ITEM.format(**r) for r in results))
    return "\n\n".join(parts)


def known(texts: Sequence[str], articles: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """{fig: every figure value, dates: every (day, month, year)} the texts hold; 79.19.40.60 (repair): «article_days»
    {label: every duration the handed article's own text gives, in days} (article_days)."""
    from .opinion_writer import _dates, _fig_values
    joined = "\n".join(t for t in texts if t)
    return {"fig": _fig_values(joined), "dates": {(d, m, y) for d, m, y, _ in _dates(joined)},
            "article_days": {k: article_days([v]) for k, v in (articles or {}).items() if v}}


def article_days(texts: Sequence[str]) -> set:
    """79.19.40.60 (repair, no switch): the durations the articles' texts give, in days -- every figure the text states
    (lawyer_method.figures_in) and each sentence's pena bounds (pena_of: «da uno a cinque anni»)."""
    import re
    from . import lawyer_method as LM
    out: set = set()
    for t in texts or []:
        if not t:
            continue
        try:
            out |= set(LM.figures_in(t))
            for s in re.split(r"(?<=[.;])\s+", t):
                p = LM.pena_of(s)
                for k in ("low", "high"):
                    if p.get("known") and p.get(k) is not None:
                        out.add(LM.figure_days(p[k]))
        except Exception:       # noqa: BLE001 -- an unreadable text gives nothing
            continue
    return out


def issue_given(issue: Dict[str, Any], have: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.60 (repair): a pena or prescription issue whose every figure the handed articles' texts give, by value
    (days; a prescription's years as 360 days each) -- not tagged."""
    from . import lawyer_method as LM
    from .secondary_argued import _same
    per = (have or {}).get("article_days") or {}
    days = set().union(*[v for k, v in per.items() if any(_same(k, a) for a in issue.get("articles") or [])]) \
        if per else set()
    said = issue.get("said") or []
    if not days or not said:
        return False
    try:
        vals = [LM.figure_days(x) for x in said] if issue.get("kind") == "pena" else [round(float(y) * 360)
                                                                                    for y in said]
    except Exception:           # noqa: BLE001
        return False
    return all(v in days for v in vals)


def figure_known(text: str, have: Optional[Dict[str, Any]]) -> bool:
    """Every figure and every date of text is among have's (a date's year may be missing on either side); a text with
    none: False."""
    from .opinion_writer import _dates, _fig_values
    if not have:
        return False
    figs = _fig_values(text)
    dates = [(d, m, y) for d, m, y, _ in _dates(text)]
    if not figs and not dates:
        return False
    if not figs <= have["fig"]:
        return False
    return all(any(d == d2 and m == m2 and (y is None or y2 is None or y == y2) for d2, m2, y2 in have["dates"])
               for d, m, y in dates)


def record(found: Sequence[Dict[str, str]], results: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    return {"facts": [s["id"] for s in found], "computed_given": [r["result"] for r in results],
            "tags_before": 0, "tags_after": 0}


def log(rec: Dict[str, Any], checks_log: Optional[Dict[str, Any]]) -> None:
    tags = (checks_log or {}).get("established_tags") or {}
    _vlog(EVENT, {**rec, "tags_before": int(tags.get("before") or 0), "tags_after": int(tags.get("after") or 0)})
