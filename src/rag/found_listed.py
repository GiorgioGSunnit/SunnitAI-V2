"""79.19.40.59 (part 6, FOUND_LISTED, default off): what was found, listed by code after the body.

Two blocks, after the body and before the sources block (interactive_flow.opinion_answer):
  - «Norme esaminate» (NORMS_HEAD): every article handed to the writer, grouped by outcome (the writer plan's, part 5;
    else each main article with its companions, part 4; else one group), each with its heading and whether the body
    argued it (ARGUED / NOT_ARGUED: the body cites it, opinion_writer._cites);
  - «Pronunce del corpus sulle norme applicate» (RULINGS_HEAD), after a fixed opening line (OPENING: these rulings
    concern the rule and were not checked against the facts): for each main article and companion, the rulings past
    the filters of rulings_for record (rulings.build, «after_filters»: AFTER_FILTERS, in its rank order), at most
    RULINGS_LISTED_PER_ARTICLE each -- court, section, number (the estremi as rendered, render_estremi; the date only
    with rulings.PRINT_DATES: row 141 holds every ruling's date back until their source is traced), then the stored
    passage verbatim; never the document's name. A ruling the existing rulings block printed (its estremi in the
    text, rulings.estremi_printed) is not listed again, nor one listed already under another article.
The main articles and companions that are records and not among the writer's rulings labels get their own build
(interactive_flow.writer_rulings: extra_labels; only «after_filters» kept, the writer's record unchanged).

Logged «found_listed» {articles, rulings_listed, per_article, with_passage, without_passage}. Every printed line a
draft («bozza», docs/copy_review.md).

79.19.40.60 (part 6, FOUND_LISTED_NARROW, default off; needs FOUND_LISTED): «Norme esaminate» lists the outcomes' leads
and their companions only (no plan: the main articles and their companions) -- «Altre norme consegnate» is not printed;
«Pronunce del corpus sulle norme applicate», per article, the rulings with a stored passage first (at most
RULINGS_LISTED_PER_ARTICLE), then at most RULINGS_BARE_PER_ARTICLE (default 3) without one; an article with no ruling
gets no heading. Logged in «found_listed»: «narrow» true.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "FOUND_LISTED"
EVENT = "found_listed"
AFTER_FILTERS = "after_filters"
WORK = "_found_listed"
PER_ARTICLE_SETTING = "RULINGS_LISTED_PER_ARTICLE"
PER_ARTICLE_DEFAULT = 5
NARROW_FLAG = "FOUND_LISTED_NARROW"         # 79.19.40.60 (part 6)
BARE_SETTING = "RULINGS_BARE_PER_ARTICLE"
BARE_DEFAULT = 3
NORMS_HEAD = "## Norme esaminate"                                                                   # «bozza»
GROUP_HEAD = "**{title}**"                                                                          # «bozza»
GROUP_OTHER = "Altre norme consegnate"                                                              # «bozza»
GROUP_ALL = "Norme consegnate"                                                                      # «bozza»
NORM_ITEM = "- art. {article}{rubrica} — {argued}"                                                  # «bozza»
ARGUED = "argomentato nel parere"                                                                   # «bozza»
NOT_ARGUED = "non argomentato nel parere"                                                           # «bozza»
RULINGS_HEAD = "## Pronunce del corpus sulle norme applicate"                                       # «bozza»
OPENING = ("Le pronunce che seguono riguardano la norma in sé e non sono state verificate rispetto ai fatti del "
           "caso.")                                                                                  # «bozza»
ARTICLE_HEAD = "**art. {article}**"                                                                 # «bozza»
RULING_ITEM = "- {estremi}: «{passage}»"                                                            # «bozza»
RULING_ITEM_BARE = "- {estremi}"                                                                    # «bozza»


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def per_article() -> int:
    """env RULINGS_LISTED_PER_ARTICLE (0: none), else PER_ARTICLE_DEFAULT."""
    try:
        return max(0, int(os.getenv(PER_ARTICLE_SETTING, str(PER_ARTICLE_DEFAULT))))
    except ValueError:
        return PER_ARTICLE_DEFAULT


def narrow() -> bool:
    """79.19.40.60 (part 6): FOUND_LISTED_NARROW, with FOUND_LISTED on."""
    from .feature_flags import enabled as _enabled
    return enabled() and _enabled(NARROW_FLAG, False)


def bare_per_article() -> int:
    """79.19.40.60 (part 6): env RULINGS_BARE_PER_ARTICLE (0: none), else BARE_DEFAULT."""
    try:
        return max(0, int(os.getenv(BARE_SETTING, str(BARE_DEFAULT))))
    except ValueError:
        return BARE_DEFAULT


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("found_listed: %s not logged", event, exc_info=True)


def _same(a: Any, b: Any) -> bool:
    from .secondary_argued import _same as same
    return same(a, b)


# --- before the writer: what is listed --------------------------------------------------------------------------------

def work_of(state: Dict[str, Any], verified: Optional[Dict[str, Any]], plan: Optional[Dict[str, Any]],
            got: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """{mains, companions {main: [labels]}, outcomes [{title, lead}]} from the plan (part 5) and the groups (part 4);
    the main articles alone without them."""
    from . import article_groups
    mains = list((got or {}).get("mains") or article_groups.mains(state, verified, plan))
    comp: Dict[str, List[str]] = {m: [] for m in mains}
    for e in (got or {}).get("companions") or []:
        comp.setdefault(e["main"], []).append(e["article"])
    outcomes = [{"title": o["label"], "lead": o["lead"]} for o in (plan or {}).get("outcomes") or []]
    return {"mains": mains, "companions": comp, "outcomes": outcomes}


def wanted(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]] = ()
           ) -> Dict[str, Any]:
    """work_of as the writer will have it (parts 4 and 5 when on), read before the writer."""
    from . import article_groups, writer_plan
    plan = writer_plan.build(state, verified, rows)
    return work_of(state, verified, plan, article_groups.groups(state, verified, plan))


def extra_labels(state: Dict[str, Any], verified: Optional[Dict[str, Any]], labels: Sequence[str],
                 rows: Sequence[Dict[str, Any]] = ()) -> List[str]:
    """The main articles and companions that are records and not among labels (switch on; [] otherwise)."""
    if not enabled() or not isinstance(state, dict):
        return []
    from . import distinction_notes as dn
    w = wanted(state, verified, rows)
    records = state.get("records") or {}
    by_id = {dn.identity(k): k for k in records if isinstance(records.get(k), dict)}
    have = {dn.identity(x) for x in labels}
    out: List[str] = []
    for x in list(w["mains"]) + [c for v in w["companions"].values() for c in v]:
        k = by_id.get(dn.identity(x))
        if k and dn.identity(k) not in have and k not in out:
            out.append(k)
    return out


def store(state: Dict[str, Any], verified: Optional[Dict[str, Any]], plan: Optional[Dict[str, Any]] = None,
          got: Optional[Dict[str, Any]] = None) -> None:
    """opinion_writer.write (switch on): what to list, kept for opinion_answer (state WORK)."""
    if enabled() and isinstance(state, dict):
        state[WORK] = work_of(state, verified, plan, got)


# --- after the writer: the blocks -------------------------------------------------------------------------------------

def _rubrica(label: str, texts: Sequence[Dict[str, Any]], records: Dict[str, Any]) -> str:
    from . import rule_quote
    t = next((t for t in texts or [] if _same(t.get("label"), label)), None)
    r = rule_quote.clean_rubrica((t or {}).get("rubrica") or (records.get(label) or {}).get("rubrica") or "")
    return f" ({r})" if r else ""


def norms_block(body: str, handed: Sequence[str], work: Dict[str, Any], texts: Sequence[Dict[str, Any]],
                records: Dict[str, Any]) -> Dict[str, Any]:
    """{text, articles [{article, group, argued}]}."""
    from . import corpus_laws
    from .opinion_writer import _cites
    if not handed:
        return {"text": "", "articles": []}
    comp = work.get("companions") or {}
    groups: List[Dict[str, Any]] = []
    if work.get("outcomes"):
        for o in work["outcomes"]:
            groups.append({"title": f"{o['title']} — art. {corpus_laws.cited_label(o['lead'])}",
                           "members": [o["lead"]] + list(next((v for k, v in comp.items() if _same(k, o["lead"])),
                                                              []))})
    elif any(comp.values()) or narrow():        # 79.19.40.60 (part 6): narrow -- the main articles, each a group
        for m in work.get("mains") or []:
            groups.append({"title": f"art. {corpus_laws.cited_label(m)}", "members": [m] + list(comp.get(m) or [])})
    placed: List[str] = []
    out_groups: List[Dict[str, Any]] = []
    for g in groups:
        got = [x for x in handed if any(_same(x, y) for y in g["members"]) and x not in placed]
        placed += got
        if got:
            out_groups.append({"title": g["title"], "articles": got})
    rest = [x for x in handed if x not in placed] if not narrow() else []      # .60 (part 6): no «Altre norme»
    if rest:
        out_groups.append({"title": GROUP_OTHER if out_groups else GROUP_ALL, "articles": rest})
    lines = [NORMS_HEAD]
    listed: List[Dict[str, Any]] = []
    for g in out_groups:
        lines.append("")
        lines.append(GROUP_HEAD.format(title=g["title"]))
        for x in g["articles"]:
            argued = _cites(body or "", x)
            listed.append({"article": x, "group": g["title"], "argued": argued})
            lines.append(NORM_ITEM.format(article=corpus_laws.cited_label(x), rubrica=_rubrica(x, texts, records),
                                          argued=ARGUED if argued else NOT_ARGUED))
    return {"text": "\n".join(lines), "articles": listed}


def _norm_estremi(e: str) -> str:
    from .rulings import _PRINTED_DATE_RE
    return " ".join(_PRINTED_DATE_RE.sub("", str(e or "")).split()).lower()


def rulings_block(after: Dict[str, List[Dict[str, Any]]], work: Dict[str, Any], printed: Sequence[str]
                  ) -> Dict[str, Any]:
    """{text, per_article {article: n}, listed, with_passage, without_passage}."""
    from . import corpus_laws
    from .rulings import undated
    cap = per_article()
    seen = {_norm_estremi(x) for x in printed}
    targets: List[str] = []
    for m in work.get("mains") or []:
        for x in [m] + list((work.get("companions") or {}).get(m) or []):
            if not any(_same(x, y) for y in targets):
                targets.append(x)
    lines: List[str] = []
    per: Dict[str, int] = {}
    with_p = without_p = 0
    tight = narrow()                # 79.19.40.60 (part 6): passages first, then the bare ones capped apart
    bare_cap = bare_per_article()
    for x in targets:
        got = next((v for k, v in (after or {}).items() if _same(k, x)), None) or []
        if tight:
            got = [r for r in got if " ".join(str(r.get("passage") or "").split())] + \
                [r for r in got if not " ".join(str(r.get("passage") or "").split())]
        items: List[str] = []
        n_with = n_bare = 0
        for r in got:
            if not tight and len(items) >= cap:
                break
            passage = " ".join(str(r.get("passage") or "").split())
            if tight and (n_with >= cap if passage else n_bare >= bare_cap):
                continue
            est = undated(str(r.get("estremi") or "")).strip()      # row 141: dates only with PRINT_DATES
            if not est or _norm_estremi(est) in seen:
                continue
            seen.add(_norm_estremi(est))
            if passage:
                with_p += 1
                n_with += 1
                items.append(RULING_ITEM.format(estremi=est, passage=passage))
            else:
                without_p += 1
                n_bare += 1
                items.append(RULING_ITEM_BARE.format(estremi=est))
        per[x] = len(items)
        if items:
            lines += ["", ARTICLE_HEAD.format(article=corpus_laws.cited_label(x))] + items
    if not lines:
        return {"text": "", "per_article": per, "listed": 0, "with_passage": 0, "without_passage": 0}
    return {"text": "\n".join([RULINGS_HEAD, "", OPENING] + lines), "per_article": per,
            "listed": with_p + without_p, "with_passage": with_p, "without_passage": without_p}


def apply(state: Dict[str, Any], text: str, after: Optional[Dict[str, List[Dict[str, Any]]]]) -> str:
    """opinion_answer (switch on): the text with the two blocks after it; logged. The text unchanged with the switch off
    or no writer's article."""
    if not enabled() or not isinstance(state, dict) or not (text or "").strip():
        return text
    from .rulings import estremi_printed
    op = state.get("opinion_writer") or {}
    handed = [str(x) for x in op.get("articles") or []]
    work = state.get(WORK) if isinstance(state.get(WORK), dict) else {"mains": list(op.get("lines") or [])}
    body = str(op.get("text") or "")
    norms = norms_block(body, handed, work, op.get("texts") or [], state.get("records") or {})
    found = rulings_block(after or {}, work, estremi_printed(text))
    _vlog(EVENT, {"articles": norms["articles"], "rulings_listed": found["listed"], "per_article": found["per_article"],
                  "with_passage": found["with_passage"], "without_passage": found["without_passage"],
                  **({"narrow": True} if narrow() else {})})
    return "\n\n".join(x for x in (text.rstrip(), norms["text"], found["text"]) if x)

