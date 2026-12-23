"""79.19.40.60 (part 4, COMPANION_BY_LIFT, default off; needs ARTICLES_IN_GROUPS): a co-cited article is a companion only
when it is cited with the main article far more than it is cited at all.

A co-cited candidate (co_cited.anchors: the articles the rulings citing the main article cite beside it, counted once
per ruling) is kept only if both hold: its share among the rulings citing the main article (n / m) is at least
COMPANION_MIN_SHARE (0.15), and that share is at least COMPANION_MIN_LIFT (default 3.0) times its base share -- the
share of the area's rulings that cite it (base_share = the area's rulings citing it / the rulings citing any article of
the main article's area: AREAS, the penal codes together, the civil codes together, c.p.a., any other code alone). A
companion from an applied note's «fetch» or another branch's lead is always kept (article_groups.note_companions).

The base share (found before this part): one count per article over the area's rulings (COUNT_QUERY, the CITES edges of the
interpretation Documents: the same edges co_cited.QUERY walks) and one count per area (AREA_QUERY), each cached for the
process (_COUNTS, _TOTALS: computed on first use, never again -- they change only with an ingest); at most TOP (8)
anchors per lead, so a few counts per answer, most of them hits after the first answers. Both can be computed once at
start in one scan per area (TABLE_QUERY: every article's count among the area's rulings): warm() does it, nothing calls
it by itself. A count that fails: no base share, the candidate not kept (logged «base_share» null).

The co-cited candidates are gathered for every outcome lead (the plan's, else the line and the subordinates), not only
the verified line (state «co_cited_lines»): a lead with no co_cited_lines log gets its anchors read now (prepare, before
the writer: state OUTCOMES_KEY), their seconds logged. Logged in «articles_in_groups», per main article «candidates»
[{article, share, base_share, lift, kept}], and «lift_seconds».
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "COMPANION_BY_LIFT"
MIN_LIFT_SETTING = "COMPANION_MIN_LIFT"
MIN_LIFT_DEFAULT = 3.0
OUTCOMES_KEY = "co_cited_outcomes"          # the anchors read for the outcome leads with no co_cited_lines log
BASE_KEY = "companion_base"                 # {label: {n, total, area, base_share}} for the answer's candidates
AREAS = {"c.p.": "penale", "c.p.p.": "penale", "c.c.": "civile", "c.p.c.": "civile", "c.p.a.": "amministrativo"}
AREA_CODES = {"penale": ("c.p.", "c.p.p."), "civile": ("c.c.", "c.p.c."), "amministrativo": ("c.p.a.",)}

COUNT_QUERY = (
    "MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.document_type = 'interpretation' "
    "AND c.code = $code AND c.article = $article WITH DISTINCT d "
    "MATCH (d)-[:CONTAINS]->(:Section)-[a:CITES]->() WHERE a.code IN $codes RETURN count(DISTINCT d) AS n")
AREA_QUERY = (
    "MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.document_type = 'interpretation' "
    "AND c.code IN $codes RETURN count(DISTINCT d) AS n")
TABLE_QUERY = (
    "MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.document_type = 'interpretation' "
    "AND c.code IN $codes WITH DISTINCT d MATCH (d)-[:CONTAINS]->(:Section)-[o:CITES]->() "
    "WHERE o.code IS NOT NULL AND o.article IS NOT NULL "
    "RETURN o.code AS code, o.article AS article, count(DISTINCT d) AS k")

_COUNTS: Dict[Tuple[str, str, str], int] = {}       # (article, code, area) -> the area's rulings citing it
_TOTALS: Dict[str, int] = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    from . import article_groups
    from .feature_flags import enabled as _enabled
    return article_groups.enabled() and _enabled(FLAG, False)


def min_lift() -> float:
    try:
        return float(os.getenv(MIN_LIFT_SETTING, str(MIN_LIFT_DEFAULT)))
    except ValueError:
        return MIN_LIFT_DEFAULT


def area_of(label: str) -> Tuple[str, Tuple[str, ...]]:
    """(the area's name, its codes) of an article's code; any other code alone."""
    from . import co_cited
    ref = co_cited.lead_ref(label)
    code = ref[1] if ref else ""
    area = AREAS.get(code, code)
    return area, AREA_CODES.get(area, (code,) if code else ())


def _session_run(query: str, **params) -> List[Dict[str, Any]]:
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(query, **params).data()


def count(label: str, area: str = "", codes: Sequence[str] = (),
          run: Optional[Callable[..., List[Dict[str, Any]]]] = None) -> Optional[int]:
    """The area's rulings (those citing any of its codes) that cite the article (cached for the process); None when
    unreadable or the read fails."""
    from . import co_cited
    ref = co_cited.lead_ref(label)
    if not ref or not codes:
        return None
    key = (ref[0], ref[1], area)
    with _LOCK:
        if key in _COUNTS:
            return _COUNTS[key]
    try:
        rows = (run or _session_run)(COUNT_QUERY, code=ref[1], article=ref[0], codes=list(codes))
        n = int((rows[0] if rows else {}).get("n") or 0)
    except Exception:           # noqa: BLE001 -- no count: no base share
        logger.debug("companion_lift: count of %s failed", label, exc_info=True)
        return None
    with _LOCK:
        _COUNTS[key] = n
    return n


def total(area: str, codes: Sequence[str], run: Optional[Callable[..., List[Dict[str, Any]]]] = None
          ) -> Optional[int]:
    """The rulings citing any article of the area (cached for the process); None when the read fails."""
    if not codes:
        return None
    with _LOCK:
        if area in _TOTALS:
            return _TOTALS[area]
    try:
        rows = (run or _session_run)(AREA_QUERY, codes=list(codes))
        n = int((rows[0] if rows else {}).get("n") or 0)
    except Exception:           # noqa: BLE001
        logger.debug("companion_lift: total of %s failed", area, exc_info=True)
        return None
    with _LOCK:
        _TOTALS[area] = n
    return n


def warm(run: Optional[Callable[..., List[Dict[str, Any]]]] = None) -> Dict[str, float]:
    """Every area's table in one scan each (TABLE_QUERY) and its total, into the caches; {area: seconds}. Not called by
    the flow (a deploy may call it at start)."""
    out: Dict[str, float] = {}
    for area, codes in AREA_CODES.items():
        t0 = time.time()
        try:
            rows = (run or _session_run)(TABLE_QUERY, codes=list(codes))
        except Exception:       # noqa: BLE001
            logger.warning("companion_lift: the %s table not read", area, exc_info=True)
            continue
        with _LOCK:
            for r in rows:
                key = (str(r.get("article") or ""), str(r.get("code") or ""), area)
                if key[0] and key[1] and key not in _COUNTS:
                    _COUNTS[key] = int(r.get("k") or 0)
        total(area, codes, run)
        out[area] = round(time.time() - t0, 2)
    return out


def base_share(label: str, main: str, run: Optional[Callable[..., List[Dict[str, Any]]]] = None
               ) -> Dict[str, Any]:
    """{n, total, area, base_share}: base_share None when either count is missing or the area holds no ruling."""
    area, codes = area_of(main)
    n, t = count(label, area, codes, run), total(area, codes, run)
    share = round(n / t, 4) if n is not None and t else None
    return {"n": n, "total": t, "area": area, "base_share": share}


def judge(share: float, base: Optional[float]) -> Tuple[Optional[float], bool]:
    """(the lift, kept): kept when the share is at least COMPANION_MIN_SHARE and at least COMPANION_MIN_LIFT times the
    base share; no base share: (None, False)."""
    from .article_groups import min_share
    if base is None:
        return None, False
    lift = round(share / base, 2) if base > 0 else float("inf")
    return lift, share >= min_share() and lift >= min_lift()


def outcome_leads(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]]
                  ) -> List[str]:
    """The leads the companions hang on: the plan's outcomes (WRITER_PLAN), else the line and the subordinates."""
    from . import article_groups, writer_plan
    plan = writer_plan.build(state, verified, rows) if writer_plan.enabled() else None
    return article_groups.mains(state, verified, plan)


def prepare(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
            query: Optional[Callable[[str], Dict[str, Any]]] = None,
            run: Optional[Callable[..., List[Dict[str, Any]]]] = None) -> Optional[Dict[str, Any]]:
    """Before the writer (switch on): the anchors of every outcome lead with no co_cited_lines log (state
    OUTCOMES_KEY), then each candidate's base share (state BASE_KEY); {seconds, leads_read, counts}."""
    if not enabled() or not isinstance(state, dict):
        return None
    t0 = time.time()
    state.pop(OUTCOMES_KEY, None)
    state.pop(BASE_KEY, None)
    leads = outcome_leads(state, verified, rows)
    have = [str(x.get("lead") or "") for x in state.get("co_cited_lines") or [] if isinstance(x, dict)]
    from .secondary_argued import _same
    todo = [x for x in leads if not any(_same(x, y) for y in have)]
    logs: List[Dict[str, Any]] = []
    for lead in todo:
        try:
            got = (query or _anchors)(lead)
        except Exception:       # noqa: BLE001 -- no anchors for this lead
            logger.debug("companion_lift: anchors of %s not read", lead, exc_info=True)
            got = None
        if isinstance(got, dict):
            logs.append({**got, "stage": "outcome"})
    if logs:
        state[OUTCOMES_KEY] = logs
    t1 = time.time()
    base: Dict[str, Dict[str, Any]] = {}
    for log in list(state.get("co_cited_lines") or []) + logs:
        if not isinstance(log, dict):
            continue
        main = str(log.get("lead") or "")
        for item in log.get("anchors") or []:
            if isinstance(item, (list, tuple)) and item and f"{item[0]}|{main}" not in base:
                base[f"{item[0]}|{main}"] = base_share(str(item[0]), main, run)
    state[BASE_KEY] = base
    out = {"leads_read": [x.get("lead") for x in logs], "anchors_s": round(t1 - t0, 2),
           "base_s": round(time.time() - t1, 2), "counts": len(base)}
    state["companion_lift_seconds"] = out
    return out


def _anchors(lead: str) -> Dict[str, Any]:
    from .interactive_flow import _co_cited_query
    return _co_cited_query(lead)


def logs(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The co-cited logs the companions are read from: the verified lines' and, switch on, the outcome leads'."""
    got = [x for x in (state or {}).get("co_cited_lines") or [] if isinstance(x, dict)]
    if enabled():
        got += [x for x in (state or {}).get(OUTCOMES_KEY) or [] if isinstance(x, dict)]
    return got


def base_of(state: Dict[str, Any], label: str, main: str) -> Optional[float]:
    got = ((state or {}).get(BASE_KEY) or {}).get(f"{label}|{main}") or {}
    return got.get("base_share")
