"""79.19.40.80 (6, LISTS_SAME_CODE, default off): an article enters «Istituti in gioco» and «È possibile chiedere di
approfondire» only if that exact article of that exact code is cited in the opinion's body or was in the plan.

The key is (number with its suffix, code) as citations.article_refs reads it: «art. 572 c.p.» is never «art. 572
c.p.p.»; a bare «art. 572» counts for no code. The plan: the writer plan's outcomes (leads and companions), kept on the
state by opinion_writer.write while the switch is on (PLAN_KEY). The body: for «Istituti in gioco», the opinion without
that section; for the closing line, the opinion as the writer left it. Each article left out logged (event
lists_same_code {where, removed}).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

FLAG = "LISTS_SAME_CODE"
EVENT = "lists_same_code"
PLAN_KEY = "lists_same_code_plan"
NONE_GIVEN = ("0 c.c.",)            # «Istituti in gioco» with no article left: nothing passes


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _key(label: str) -> Optional[Tuple[str, str]]:
    try:
        from .interactive_flow import _key as key_, _parse_label
        return key_(_parse_label(str(label)))
    except Exception:           # noqa: BLE001 -- a label that does not parse: no key
        return None


def body_keys(text: str) -> set:
    from . import citations
    return {_key(citations.label(r)) for r in citations.article_refs(text or "")} - {None}


def plan_labels(plan: Optional[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for o in (plan or {}).get("outcomes") or []:
        for x in [o.get("lead")] + list(o.get("companions") or []):
            label = x.get("label") if isinstance(x, dict) else x
            if label and str(label) not in out:
                out.append(str(label))
    return out


def keep_plan(state: Dict[str, Any], plan: Optional[Dict[str, Any]]) -> None:
    """The plan's articles kept for the closing line (switch on only)."""
    if enabled() and isinstance(state, dict):
        state[PLAN_KEY] = plan_labels(plan)


def allowed(labels: Iterable[str], body: str, plan: Sequence[str], where: str) -> List[str]:
    """The labels cited in the body or in the plan, exactly; the rest logged as left out."""
    labels = list(labels)
    keys = body_keys(body) | {k for k in (_key(p) for p in plan or ()) if k}
    kept = [x for x in labels if _key(x) in keys]
    gone = [x for x in labels if x not in kept]
    if gone:
        from .verbose_logger import vlog
        vlog(EVENT, {"where": where, "removed": gone})
    return kept


def for_opening(text: str, given: Sequence[str], plan: Sequence[str]) -> List[str]:
    """«Istituti in gioco»: the given articles the opinion's body (the text without that section) or the plan cites."""
    from .opinion_writer import OPENING_TITLE, _section_spans
    body = text or ""
    for _, hs, _, end in reversed(_section_spans(body, (OPENING_TITLE,))):
        body = body[:hs] + body[end:]
    # none left: a label no text cites (istituti_items and opening_by_code read an empty list as «any article»)
    return allowed(given, body, plan, "istituti_in_gioco") or list(NONE_GIVEN)


def for_closing(lines: Sequence[Tuple[str, str]], articles: Sequence[str], text: str, state: Dict[str, Any]
                ) -> Tuple[List[Tuple[str, str]], List[str]]:
    """«È possibile chiedere di approfondire»: the lines and the articles the body or the plan cites."""
    plan = list((state or {}).get(PLAN_KEY) or [])
    keep_lines = allowed([a for _, a in lines], text, plan, "approfondire_linee")
    return [(k, a) for k, a in lines if a in keep_lines], allowed(articles, text, plan, "approfondire_articoli")
