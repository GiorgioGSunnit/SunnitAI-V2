"""79.19.40.66 (WRITER_FIT_PASSAGE, default off): the fit check's passage reaches the writer.

The fit check (applicability) keeps, for each article it judged «sì» with verified ids, the article's periods it cited
(«passage») and the case sentences («cita_fatti»): state["applicability"]["judgments"]. Off, neither reaches the
writer: it gets the whole article and has to find the sentence again.

On:
  A. opinion_writer.annotate gives each article of the writer's message with such a passage a «fit_passage»;
     article_block prints it under the status line, before the text (BLOCK_LEAD and the passage). The text itself is
     unchanged: same cuts, nothing removed or moved.
  B. writer_plan._build_assessed (PLAN_ASSESSED) gives an outcome whose lead has one its passage; writer_plan.block
     prints PLAN_LINE after «base di fatto».
  C. RULE joins the writer's rules when the prompt holds at least one passage (A or B).
  D. after the answer (diagnostic, emit): for each passage given, its figures (opinion_writer.figures_of, the reader
     the figure checks use), those the final text holds, whether the article is cited -- the run record's «fit_passage»
     and one log line «fit_passage» with the counts. Nothing else reads it: no re-ask, no text changed.
  E. the articles the fit judges late (fit_feed.after_line, interactive_flow.line_anchors: their verdicts only were
     kept) have their judgment's passage and cita_fatti kept apart, in state["applicability"][LATE_KEY] -- read only
     here, so no verdict, no judgment list and no other reader of the fit changes.

The passage is a case-relevant indication, not the whole rule: the article stays whole in the prompt and RULE says so.
Off: nothing read, nothing printed, nothing kept.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "WRITER_FIT_PASSAGE"
EVENT = "fit_passage"
KEY = "fit_passage"                 # state: the passages the writer's prompt held (given)
LATE_KEY = "late_passages"          # state["applicability"]: the late judgments' passages (E)
SI_WORDS = ("si", "sì")
LATE_FIELDS = ("article", "fit", "state", "passage", "cita_fatti")

BLOCK_LEAD = "Passaggio indicato per il caso (art. {label}{sentences}):"                             # «bozza»
BLOCK_SENTENCES = "; frasi del caso: {items}"                                                       # «bozza»
BLOCK_SENTENCE = "{sid} «{text}»"                                                                   # «bozza»
BLOCK_PASSAGE = "«{passage}»"                                                                       # «bozza»
PLAN_LINE = "- passaggio dell'articolo indicato per il caso: «{passage}»"                           # «bozza»
RULE = ("\n\nSotto alcuni articoli trovi un «passaggio indicato per il caso»: è la parte del testo che un controllo "  # «bozza»
        "precedente ha collegato ai fatti, con le frasi del caso su cui poggia. Usalo come indicazione, non come "
        "l'intera regola né come l'unica applicabile. Leggi l'articolo intero, con le sue condizioni, i suoi limiti e "
        "le sue eccezioni. Quando applichi il passaggio ai fatti, riporta la regola nei suoi termini (numeri, termini, "
        "condizioni), non in una forma più generica. Se un altro comma o un'altra norma lo limita, lo contraddice o si "
        "aggiunge, dillo. Se il passaggio non riguarda davvero i fatti, dillo e non applicarlo.")


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _key(label: Any):
    from .opinion_writer import _key as key_
    return key_(str(label or ""))


def _is_si(value: Any) -> bool:
    return str(value or "").strip().lower() in SI_WORDS


def _fold(text: Any) -> str:
    return " ".join(str(text or "").split())


def passages(state: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
    """{article key: {label, passage, sids [[sid, text]]}} -- of the fit's judgments (and the late ones, E) each «sì»
    with a non-empty passage; an article whose verdict is not «sì» none; of several, the first verified, else the
    first. The sentences: the judgment's cita_fatti that name a case sentence (opinion_writer.sentence_texts)."""
    from .opinion_writer import sentence_texts
    fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
    if not fit:
        return {}
    verdicts: Dict[Any, Dict[str, Any]] = {}
    for k, v in (fit.get("verdicts") or {}).items():
        if isinstance(v, dict):
            try:
                verdicts.setdefault(_key(k), v)
            except Exception:       # noqa: BLE001 -- an unparseable label: no verdict read
                continue
    chosen: Dict[Any, Dict[str, Any]] = {}
    for j in list(fit.get("judgments") or []) + list(fit.get(LATE_KEY) or []):
        if not isinstance(j, dict) or not _is_si(j.get("fit")) or not _fold(j.get("passage")) or not j.get("article"):
            continue
        try:
            k = _key(j["article"])
        except Exception:           # noqa: BLE001
            continue
        v = verdicts.get(k)
        if v is not None and not _is_si(v.get("fit")):
            continue
        if k not in chosen or (chosen[k].get("state") != "verified" and j.get("state") == "verified"):
            chosen[k] = j
    if not chosen:
        return {}
    said = sentence_texts(state)
    out: Dict[Any, Dict[str, Any]] = {}
    for k, j in chosen.items():
        sids = [str(x).strip() for x in j.get("cita_fatti") or []]
        out[k] = {"label": str(j["article"]), "passage": str(j["passage"]).strip(),
                  "sids": [[s, said[s]] for s in dict.fromkeys(sids) if s in said]}
    return out


def block_text(label: str, entry: Dict[str, Any]) -> str:
    """The article block's two lines (A)."""
    from . import corpus_laws
    sents = BLOCK_SENTENCES.format(items=", ".join(BLOCK_SENTENCE.format(sid=s, text=t) for s, t in entry["sids"])) \
        if entry.get("sids") else ""
    return BLOCK_LEAD.format(label=corpus_laws.cited_label(label), sentences=sents) + "\n" + \
        BLOCK_PASSAGE.format(passage=entry["passage"])


def plan_line(passage: str) -> str:
    return PLAN_LINE.format(passage=passage)


def on_plan(plan: Optional[Dict[str, Any]], state: Dict[str, Any]) -> None:
    """B: each outcome whose lead has a passage gets it («fit_passage»), in place."""
    if not plan or not plan.get("outcomes"):
        return
    got = passages(state)
    for o in plan["outcomes"]:
        try:
            e = got.get(_key(o.get("lead")))
        except Exception:           # noqa: BLE001
            e = None
        if e:
            o["fit_passage"] = e["passage"]


def in_prompt(texts: Sequence[Dict[str, Any]], plan: Optional[Dict[str, Any]]) -> bool:
    return any(t.get("text") and t.get("fit_passage") for t in texts or []) or \
        any(o.get("fit_passage") for o in (plan or {}).get("outcomes") or [])


def rule(texts: Sequence[Dict[str, Any]], plan: Optional[Dict[str, Any]]) -> str:
    """C: RULE when the prompt holds a passage, else ""."""
    return RULE if in_prompt(texts, plan) else ""


def given(state: Dict[str, Any], texts: Sequence[Dict[str, Any]], plan: Optional[Dict[str, Any]]) -> None:
    """What the writer's prompt held, for D: state[KEY] {articles {label: {passage, sids, in_block, in_plan}}}."""
    arts: Dict[str, Dict[str, Any]] = {}
    for t in texts or []:
        e = t.get("fit_passage")
        if t.get("text") and e:
            arts[str(t["label"])] = {"passage": e["passage"], "sids": [s for s, _ in e.get("sids") or []],
                                     "in_block": True, "in_plan": False}
    got = passages(state) if any(o.get("fit_passage") for o in (plan or {}).get("outcomes") or []) else {}
    for o in (plan or {}).get("outcomes") or []:
        if not o.get("fit_passage"):
            continue
        same = next((k for k in arts if _key(k) == _key(o["lead"])), None)
        if same is not None:
            arts[same]["in_plan"] = True
            continue
        e = got.get(_key(o["lead"])) or {}
        arts[str(o["lead"])] = {"passage": o["fit_passage"], "sids": [s for s, _ in e.get("sids") or []],
                                "in_block": False, "in_plan": True}
    state[KEY] = {"articles": arts}


def diagnostic(state: Dict[str, Any], answer: str) -> Dict[str, Any]:
    """D: {articles {label: {passage, sids, in_block, in_plan, figures, figures_in_opinion, figures_missing,
    label_cited}}, passages_given, with_figures, figures_missing_count} on the final text; {} when no prompt was
    composed with the switch on."""
    from .opinion_writer import _fig_values, coverage, figures_of
    rec = (state or {}).get(KEY) if isinstance((state or {}).get(KEY), dict) else None
    if rec is None:
        return {}
    have = _fig_values(answer or "")
    out: Dict[str, Dict[str, Any]] = {}
    for label, a in (rec.get("articles") or {}).items():
        figs: Dict[str, Any] = {}
        for raw, value in figures_of(a.get("passage") or ""):
            figs.setdefault(_fold(raw), value)
        found = [raw for raw, v in figs.items() if _values(v) <= have]
        out[label] = {**a, "figures": list(figs), "figures_in_opinion": found,
                      "figures_missing": [raw for raw in figs if raw not in found],
                      "label_cited": bool(coverage(answer or "", [label])["cited"])}
    return {"articles": out, "passages_given": len(out), "with_figures": sum(1 for a in out.values() if a["figures"]),
            "figures_missing_count": sum(len(a["figures_missing"]) for a in out.values())}


def _values(value: Any) -> set:
    """A figure's values as _fig_values reads them."""
    if value and value[0] == "f":
        return {("f", round(value[1] / value[2], 4))}
    return {("d", x) for x in value}


def emit(state: Dict[str, Any], answer: str) -> Optional[Dict[str, Any]]:
    """D: the log line «fit_passage» with the answer's counts -- the switch on and a prompt composed; never fails."""
    if not enabled() or not isinstance(state, dict) or not isinstance(state.get(KEY), dict):
        return None
    try:
        d = diagnostic(state, answer)
        line = {k: d[k] for k in ("passages_given", "with_figures", "figures_missing_count")}
        from .verbose_logger import vlog
        vlog(EVENT, line)
        return line
    except Exception:           # noqa: BLE001
        logger.debug("fit_passage: not logged", exc_info=True)
        return None


def keep_late(state: Dict[str, Any], judged: Any) -> None:
    """E: the late judgments' passage and cita_fatti (a «sì» with a passage) kept in state["applicability"][LATE_KEY];
    no verdict and no judgment list touched."""
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else None
    if fit is None:
        return
    new = [{k: j.get(k) for k in LATE_FIELDS} for j in judged or []
           if isinstance(j, dict) and _is_si(j.get("fit")) and _fold(j.get("passage"))]
    if new:
        fit[LATE_KEY] = list(fit.get(LATE_KEY) or []) + new

