"""v79.19.20 (item 4): the co-cited anchors -- the «essentials» set of a lead article.

A lead is the case frame's settled charge / claim article (round 1: interactive_flow._retrieve) or a verified line of the
analysis step (the answer: interactive_flow.line_anchors). Its anchors are the articles the rulings that cite it cite
most often beside it: the interpretation Documents whose Sections CITE the lead ((:Section)-[:CITES {code, article}]->()),
every other article their Sections CITE counted once per ruling (co-citation), the TOP most counted with MIN_RULINGS
rulings or more, the Cassation's own boilerplate left out (vote_pool.BOILERPLATE: the ricorso's articles, 2697 and 2909
c.c., 111 Cost.). The CITES edges know the six codes, the Constitution and the c.d.s. (CITES_CODES): a lead of any other
law -- a special law's article -- has no edge, so no ruling and no anchor (rulings 0, «cites» false: said in the log and in
scripts/retrieval_recall.py).

Those articles are always candidates: the scope gates (area, Capo, code scope) and the matter gate never drop them, they
are graded first and inside the grade cap (grading_keep), and a topic keeps their rows past its TOPIC_ARTICLES (the
writer reads their text); the grader and the fit still judge them, and they reach the writer by the material's own
roads. On with OPINION_WRITER (the 79.19.20 brief), case-first only. Logged co_cited_anchors.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

TOP = 8                 # anchors per lead, at most
MIN_RULINGS = 3         # rulings citing both the lead and the anchor, at least
CITES_CODES = ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "Cost.", "c.d.s.", "c.p.a.")      # the codes the CITES edges carry
FETCH_MARGIN = 4        # rows read past TOP and the boilerplate, for the ties

QUERY = (
    "MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.document_type = 'interpretation' "
    "AND c.code = $code AND c.article = $article "
    "WITH collect(DISTINCT d) AS ds "
    "UNWIND ds AS d MATCH (d)-[:CONTAINS]->(:Section)-[o:CITES]->() "
    "WHERE o.code IS NOT NULL AND o.article IS NOT NULL AND NOT (o.code = $code AND o.article = $article) "
    "WITH size(ds) AS n, o.code AS code, o.article AS article, count(DISTINCT d) AS k "
    "RETURN n, code, article, k ORDER BY k DESC, code, article LIMIT $limit")
COUNT_QUERY = (
    "MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.document_type = 'interpretation' "
    "AND c.code = $code AND c.article = $article RETURN count(DISTINCT d) AS n")


def enabled() -> bool:
    """OPINION_WRITER (the 79.19.20 brief: behind it), with the case-first flow."""
    from . import interactive_flow, opinion_writer
    return opinion_writer.enabled() and interactive_flow.case_first_enabled()


def lead_ref(label: str) -> Optional[Tuple[str, str]]:
    """(article, code) of a label («640 c.p.», «640-bis c.p.», «2043 c.c.»), None when unreadable."""
    from .interactive_flow import _key, _parse_label
    try:
        num, code = _key(_parse_label(str(label or "")))
    except Exception:           # noqa: BLE001 -- a label the parser cannot read is no lead
        return None
    return (str(num), str(code)) if num and code else None


def _boilerplate() -> set:
    from .vote_pool import BOILERPLATE
    return BOILERPLATE


def pick(rows: Sequence[Dict[str, Any]], top: int = TOP, min_rulings: int = MIN_RULINGS) -> List[List[Any]]:
    """[[label, rulings]] from the query's rows (best first): the boilerplate out, MIN_RULINGS or more, TOP at most."""
    from .interactive_flow import _key, _label
    out: List[List[Any]] = []
    seen = set()
    skip = _boilerplate()
    for r in rows or []:
        article, code, k = str(r.get("article") or ""), str(r.get("code") or ""), int(r.get("k") or 0)
        if not article or not code or (article, code) in skip or k < min_rulings:
            continue
        label = _label(_key((article, code)))
        if label in seen:
            continue
        seen.add(label)
        out.append([label, k])
        if len(out) >= top:
            break
    return out


def anchors(session, lead: str, top: int = TOP, min_rulings: int = MIN_RULINGS) -> Dict[str, Any]:
    """{lead, rulings: the rulings citing it, anchors: [[label, rulings]], cites: whether its code has CITES edges,
    s}. A lead of a code with no edge, or unreadable: no query, rulings 0."""
    t0 = time.time()
    ref = lead_ref(lead)
    out: Dict[str, Any] = {"lead": str(lead or ""), "rulings": 0, "anchors": [],
                           "cites": bool(ref and ref[1] in CITES_CODES)}
    if not out["cites"]:
        out["s"] = 0.0
        return out
    rows = session.run(QUERY, code=ref[1], article=ref[0],
                       limit=top + len(_boilerplate()) + FETCH_MARGIN).data()
    if rows:
        out["rulings"] = int(rows[0].get("n") or 0)
    else:               # no co-cited article: the lead's own count still said
        one = session.run(COUNT_QUERY, code=ref[1], article=ref[0]).single()
        out["rulings"] = int((one or {}).get("n") or 0) if one is not None else 0
    out["anchors"] = pick(rows, top, min_rulings)
    out["s"] = round(time.time() - t0, 2)
    return out


def anchor_labels(*logs: Optional[Dict[str, Any]]) -> List[str]:
    """The anchors' labels of one or more co_cited_anchors logs (a round's, a line's), each once."""
    out: List[str] = []
    for log in logs:
        for item in (log or {}).get("anchors") or []:
            label = item[0] if isinstance(item, (list, tuple)) else item
            if label and label not in out:
                out.append(str(label))
    return out
