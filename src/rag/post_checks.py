"""79.19.40.73 (C, POST_CHECKS_RECORD, default off): the post-writer checks, as table E of 27 Dec proposed them.

  claim_removed (CLAIM_CHECK's «no»)            record-only: the sentence stays, the verdict recorded
  articles_removed                              removed only when an article it cites outside the material was never
                                                retrieved and is no record (not in the corpus, or never found);
                                                record-only when every such article is graded (a record, any grade),
                                                retrieved or chosen -- a sentence mixing them included
  rulings_stripped (the citation)               kept: an invented ruling is still taken out
  ruling_clause_removed, ruling_sentence_removed,
  unbounded_removed, caselaw_removed            marked «[da verificare]»: the sentence stays (the citation out)
  date_removed, figure_removed                  the material's article texts and the computed intervals count as known;
                                                what is still unknown marked, never cut
  terms_removed, rito_removed                   marked
  letter_body_removed, istituti_items_removed   record-only
  points_answers_removed                        never when the section cites a chosen article (the lawyer's, else the
                                                line step's lead and subordinates)
  other side's articles_removed                 the main material counts as given
  step-aside rules check                        the articles handed to the writer count as the case's own
  an empty heading any check left               removed with its label (act_drafting.heading_tidy), after the
                                                step-aside check too
Each kept or marked sentence is listed in the checks' log «post_checks» [{check, action: recorded | marked, sentence,
…}], one «post_checks» event per answer. The removal lists (articles_removed, …) hold only what was removed. Off: the
checks as before.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "POST_CHECKS_RECORD"
EVENT = "post_checks"
LOG_KEY = "post_checks"
RECORDED, MARKED = "recorded", "marked"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _vlog(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("post_checks: not logged", exc_info=True)


def cited_ok(state: Optional[Dict[str, Any]], extra: Sequence[str] = ()) -> set:
    """The keys of the articles a sentence may cite outside the material and stay (recorded): the answer's records
    (graded, any grade), the retrieved, the chosen; extra (the line's articles)."""
    from . import line_choice
    from .opinion_writer import _key
    st = state or {}
    labels: List[str] = [str(x) for x in (st.get("records") or {})]
    labels += [str(x) for x in st.get("retrieved") or [] if isinstance(x, str)]
    labels += [str(x) for x in line_choice.chosen(st).get("articles") or []] if line_choice.enabled() else []
    labels += [str(x) for x in extra or ()]
    out = set()
    for label in labels:
        try:
            out.add(_key(label))
        except Exception:       # noqa: BLE001 -- an unparseable label: not kept
            continue
    return out


def context(state: Optional[Dict[str, Any]], extra: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """The checks' record context ({"cited": keys}), None with the switch off."""
    if not enabled():
        return None
    return {"cited": cited_ok(state, extra)}


def note(log: Dict[str, Any], check: str, action: str, sentence: str, **extra: Any) -> None:
    log.setdefault(LOG_KEY, []).append({"check": check, "action": action, "sentence": str(sentence or "")[:200],
                                        **extra})


def emit(log: Dict[str, Any], where: str) -> None:
    got = log.get(LOG_KEY) or []
    if got:
        _vlog({"where": where, "entries": got})


def material_labels(given: Optional[Dict[str, Any]]) -> List[str]:
    """The main material's articles (the writer's material dict: every list of labels but the other side's own)."""
    out: List[str] = []
    for k, v in (given or {}).items():
        if k == "other_side" or k.endswith(("_of", "_why")) or not isinstance(v, (list, tuple)):
            continue
        out += [str(x) for x in v if isinstance(x, str) and str(x).strip() and str(x) not in out]
    return out


def protected(state: Optional[Dict[str, Any]], verified: Optional[Dict[str, Any]]) -> set:
    """The chosen articles' keys for points_answers_out: the lawyer's (line_choice), else the line step's lines."""
    from . import line_choice
    from .opinion_writer import _key, line_labels
    got = line_choice.protected(state or {}) if line_choice.enabled() else None
    if got:
        return set(got)
    out = set()
    for label in line_labels(verified) or []:
        try:
            out.add(_key(label))
        except Exception:       # noqa: BLE001
            continue
    return out
