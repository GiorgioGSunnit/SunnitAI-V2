"""v79.19.36 (E, Flav, 3 Dec): the boot's warm-up -- Leonardo's query, the first after a restart, paid the vote pool's
IDF count (case_pool_vote_idf, 56 s: every CITES edge of the graph counted once per process) inside its round 1, and
193.5 s in the rule_anchors window. On boot (the API's lifespan, in an executor: the app answers meanwhile), once:

  1. the IDF count (vote_pool.warm: the file's table, else the count run now);
  2. the rule-anchor window's graph queries: topic_step.GraphLinks' rubrica scans (the rubrica count, «toLower(...)
     STARTS WITH», and the rubrica match, «CONTAINS», each over every Section) and one anchor read the way
     interactive_flow.rule_anchor_rows reads one (defensive_generation._fetch_any, article_text.fill_texts).

Logged «warm_up» {done, seconds, idf_ready, idf_s, anchors_s, error} and «warm-up done in N s» on the app's logger.
Never raises: a step that fails is logged and the next one runs.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

logger = logging.getLogger(__name__)

WARM_RUBRICA = "Risarcimento per fatto illecito"     # its first word «risarcimento» for the count's scan
WARM_WORD = "contratto"                              # the rubrica match's word
WARM_ANCHOR = ("2043", "c.c.")                       # one article read as a rule anchor is


def _anchors(driver, database: str) -> None:
    import neo4j
    from . import article_text, defensive_generation as dg, topic_step
    from .doc_lookup import _fetch_doc_names
    documents = _fetch_doc_names(driver, database)
    with driver.session(database=database, default_access_mode=neo4j.READ_ACCESS) as session:
        links = topic_step.GraphLinks(session, documents)
        links.rubrica_count(WARM_RUBRICA)
        links.rubrica_matches(f"responsabilità da {WARM_WORD}", None)
        store = article_text.ArticleStore()
        rows = dg._fetch_any(session, documents, [WARM_ANCHOR], store) or []
        if rows:
            article_text.fill_texts(session, rows[:1], store)


def run() -> Dict[str, Any]:
    """The warm-up, once; its log entry."""
    t0 = time.time()
    out: Dict[str, Any] = {"done": False, "error": ""}
    try:
        from .main import NEO4J_DATABASE, driver
    except Exception as exc:        # noqa: BLE001 -- no graph: nothing to warm
        out.update(error=f"driver: {type(exc).__name__}: {exc}"[:300], seconds=round(time.time() - t0, 1))
        _log(out)
        return out
    from . import vote_pool
    t = time.time()
    try:
        out["idf_ready"] = bool(vote_pool.warm(driver, NEO4J_DATABASE))
    except Exception as exc:        # noqa: BLE001
        out["error"] = f"idf: {type(exc).__name__}: {exc}"[:300]
    out["idf_s"] = round(time.time() - t, 1)
    t = time.time()
    try:
        _anchors(driver, NEO4J_DATABASE)
    except Exception as exc:        # noqa: BLE001
        out["error"] = (out["error"] + "; " if out["error"] else "") + f"anchors: {type(exc).__name__}: {exc}"[:300]
    out["anchors_s"] = round(time.time() - t, 1)
    out.update(done=True, seconds=round(time.time() - t0, 1))
    _log(out)
    return out


def _log(out: Dict[str, Any]) -> None:
    logger.info("warm-up done in %.1f s (IDF %s s, rule anchors %s s)%s", out.get("seconds") or 0.0,
                out.get("idf_s"), out.get("anchors_s"), f": {out['error']}" if out.get("error") else "")
    try:
        from .verbose_logger import vlog
        vlog("warm_up", out)
    except Exception:       # noqa: BLE001
        pass
