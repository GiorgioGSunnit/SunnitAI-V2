"""79.19.40.10: the matters outside the corpus (data/out_of_corpus_matters.json), and one of them lifted for a process.

Item 1: the list (intake rito -> the matter's name in interaction_copy.OUT_OF_CORPUS_MATTER) moved from intake.py and
interaction_copy.py to the data file, contents unchanged (tributario, fallimentare). The process setting
OUT_OF_CORPUS_LIFT (the environment, read on every call: a change needs no restart of a script, a restart of the
server) names one matter of the list: for that process the matter is treated as any other rito -- intake.route_of no
longer sends a parere on it to the out-of-scope copy, so it reaches the case-first route -- and can be tried on the test
copy alone. Unset or empty: nothing lifted. A name the list does not hold lifts nothing (logged once per value).

  matters()        {rito: the matter's name}, every matter of the list (lifted or not)
  lifted()         the matter lifted for this process ("" none)
  excluded()       the matters still out of the corpus (the list minus the lifted one) -- intake.route_of's
  case_matter(st)  the lifted matter the case is on ("" none): the intake's rito, else a matter of the frame

Item 3: the opinion of a case on the lifted matter carries one line printed by code (statutes_only, data «statutes_only»,
a draft for the lawyer) when the matter has no row in the matter map for the case -- no matter of data «map_matters»
for it that the pipeline's map (data/matter_floor.json, matter_floor.matters_of) finds in the case's words -- or no
ruling linked to the articles of its lines (the opinion's lines, opinion_note.state_lines: no ruling Document stamped by
the linker whose sections CITES one of them; the linker links the codes only, never a special law). Logged
«statutes_only» {matter, map_rows, lines, rulings, why, status}. Not lifted, or a case on another matter: nothing.
"""
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "out_of_corpus_matters.json")
LIFT_SETTING = "OUT_OF_CORPUS_LIFT"
_DATA: Optional[Dict[str, Any]] = None
_WARNED: set = set()


def data() -> Dict[str, Any]:
    global _DATA
    if _DATA is None:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _DATA = json.load(fh)
    return _DATA


def matters() -> Dict[str, str]:
    return {str(k): str(v) for k, v in (data().get("matters") or {}).items()}


def lifted() -> str:
    """The matter OUT_OF_CORPUS_LIFT names, when the list holds it ("" otherwise)."""
    value = (os.getenv(str(data().get("lift_setting") or LIFT_SETTING)) or "").strip().lower()
    if not value:
        return ""
    if value in matters():
        return value
    if value not in _WARNED:
        _WARNED.add(value)
        logger.warning("%s=%r is not a matter of %s (%s): nothing lifted", LIFT_SETTING, value,
                       os.path.basename(DATA_FILE), ", ".join(matters()))
    return ""


def excluded() -> Tuple[str, ...]:
    up = lifted()
    return tuple(m for m in matters() if m != up)


def case_matter(state: Dict[str, Any]) -> str:
    """The lifted matter the case is on: the intake's rito (state["intake"]), else one of the frame's matters
    (state["frame_matters"]); "" when nothing is lifted or the case is on another matter."""
    up = lifted()
    if not up:
        return ""
    state = state or {}
    rito = str((state.get("intake") or {}).get("rito") or "")
    frame = [str(m.get("matter") or "") for m in state.get("frame_matters") or [] if isinstance(m, dict)]
    return up if up == rito or up in frame else ""


# --- item 3: the statutes-only line -------------------------------------------------------------------------------------

# the rulings the linker stamped (cites_linked_at) whose sections CITES the article's Section -- rulings.FETCH_QUERY's
# match, counted per article
LINKED_QUERY = (
    "UNWIND $units AS u MATCH (law:Document {id: u.doc})-[:CONTAINS]->(t:Section) "
    "WHERE t.name = u.num OR t.name = u.num + '.0.0' OR t.name STARTS WITH u.num + '.' "
    "OPTIONAL MATCH (rs:Section)-[:CITES]->(t) OPTIONAL MATCH (d:Document)-[:CONTAINS]->(rs) "
    "WHERE d.document_type = 'interpretation' AND d.cites_linked_at IS NOT NULL "
    "RETURN u.label AS label, count(DISTINCT d) AS rulings")


def map_rows(matter: str, case: str) -> List[str]:
    """The matter's rows of the map (data «map_matters») the pipeline's map finds in the case's words."""
    from . import matter_floor
    own = set((data().get("map_matters") or {}).get(matter) or [])
    rows = matter_floor.data().get("matters") or {}
    return [mid for mid in matter_floor.matters_of(case or "") if mid in own and (rows.get(mid) or {}).get("articles")]


def line_units(state: Dict[str, Any], rows: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, str]]:
    """[{label, doc, num}] of the opinion's lines (opinion_note.state_lines), each read from the answer's rows (else the
    session's); a line with no row is left out (nothing to count on)."""
    from . import interactive_flow as flow, opinion_note
    from .topic_groups import unit_key
    rows = {flow._key(r["_article"]): r for r in list(rows or []) + list(state.get("rows") or []) if r.get("_article")}
    out = []
    for _, label in opinion_note.state_lines(state):
        try:
            row = rows.get(flow._key(flow._parse_label(label)))
        except Exception:           # noqa: BLE001 -- a label the parser cannot read: no row
            row = None
        doc, num = unit_key(row) if row else ("", "")
        if doc and num:
            out.append({"label": label, "doc": doc, "num": num})
    return out


def linked_rulings(units: Sequence[Dict[str, str]]) -> Dict[str, int]:
    """{label: rulings linked to it} on the graph, one read-only query."""
    if not units:
        return {}
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return {str(r["label"]): int(r["rulings"] or 0) for r in session.run(LINKED_QUERY, units=list(units)).data()}


def statutes_only(state: Dict[str, Any], case: str, log: Optional[Dict[str, Any]] = None,
                  count: Optional[Callable[[Sequence[Dict[str, str]]], Dict[str, int]]] = None,
                  answer_rows: Sequence[Dict[str, Any]] = ()) -> str:
    """The line ("" none): the case on the lifted matter, and no map row for it or no ruling linked to its lines (no
    line read counts as none linked). count: linked_rulings (a test's stand-in); answer_rows: the answer's rows."""
    matter = case_matter(state)
    if not matter:
        return ""
    rows = map_rows(matter, case)
    units = line_units(state, answer_rows)
    got = (count or linked_rulings)(units) if units else {}
    rulings = sum(got.values())
    why = "both" if not rows and not rulings else "no_map_row" if not rows else "no_ruling" if not rulings else ""
    d = data()
    if log is not None:
        log.update({"matter": matter, "map_rows": rows, "lines": [u["label"] for u in units], "rulings": got,
                    "why": why, "status": str(d.get("statutes_only_status") or "")})
    if not why:
        return ""
    reason = str((d.get("statutes_only_why") or {}).get(why) or "")
    return str(d.get("statutes_only") or "").format(materia=matters().get(matter, matter), why=reason).strip()
