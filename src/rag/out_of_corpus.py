"""79.19.40.11 (item 1, as corrected 10 Dec): a matter is refused only when no primary law loaded in the graph belongs to
it -- or when data/out_of_corpus_matters.json forces it («force_refused», empty by default). With the laws now loaded,
tributario and fallimentare are answered. (79.19.40.10's fixed list and its OUT_OF_CORPUS_LIFT setting are gone.)

  matters()          {rito: the matter's name in interaction_copy.OUT_OF_CORPUS_MATTER} -- the matters the intake checks
  laws_of(matter)    the loaded primary documents of the matter (corpus_laws.names: the graph's, cached; a document
                     belongs when its data/special_laws.json entry's family is one of the matter's rito families,
                     special_laws.rito_families) and it is a statute (law_currency.statute_kind: no circular, form
                     or template); None when the names are not known
  refused()          the matters refused now: forced, or with no law loaded (names not known: only the forced ones --
                     a graph not read never refuses a matter)
  case_matter(st)    the listed matter the case is on ("" none): the intake's rito, else a matter of the frame

The readiness record (data «readiness», per matter; scripts/corpus_health.py --readiness fills and prints it): the primary
laws loaded, their completeness result, the sides the frame has of the matter's own, the rite and time-limit tables, the
map rows the pipeline uses, the rulings linked to its statutes. A matter is ready when none is empty. It never refuses: it
feeds the health check and the limits block.

The limits block (limits): one paragraph printed by code under the opinion of a case on a listed matter -- the record's
empty fields, and for this case: no map row its words name (data «map_matters» found by matter_floor.matters_of), no
ruling linked to the articles of its lines (one read-only count, LINKED_QUERY). Texts: data «limits», drafts for the
lawyer. Logged «matter_limits».
"""
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "out_of_corpus_matters.json")
READINESS_FIELDS = ("laws", "completeness", "sides", "rite", "time_limits", "map_rows", "rulings")
_DATA: Optional[Dict[str, Any]] = None


def data() -> Dict[str, Any]:
    global _DATA
    if _DATA is None:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _DATA = json.load(fh)
    return _DATA


def matters() -> Dict[str, str]:
    return {str(k): str(v) for k, v in (data().get("matters") or {}).items()}


def forced() -> List[str]:
    return [str(x) for x in data().get("force_refused") or [] if str(x)]


def laws_of(matter: str, names: Optional[Sequence[str]] = None) -> Optional[List[str]]:
    """The loaded primary documents of the matter (names: corpus_laws.names() when not given); None when unknown."""
    from . import corpus_laws, law_currency, special_laws
    if names is None:
        names = corpus_laws.names()
    if names is None:
        return None
    families = set(special_laws.rito_families(matter))
    out = []
    for name in names:
        if law_currency.statute_kind(name):     # a circular, a form, a contract template: no law of the matter
            continue
        law = special_laws.law_of(name, name_only=True)
        if law and str(law.get("family") or "") in families:
            out.append(name)
    return out


def refused(names: Optional[Sequence[str]] = None) -> List[str]:
    """The matters refused now: the forced ones, and the listed matters with no loaded law (when the names are known)."""
    out = list(forced())
    for matter in matters():
        if matter in out:
            continue
        got = laws_of(matter, names)
        if got is not None and not got:
            out.append(matter)
    return out


def case_matter(state: Dict[str, Any]) -> str:
    """The listed matter the case is on: the intake's rito (state["intake"]), else one of the frame's matters."""
    state = state or {}
    listed = matters()
    rito = str((state.get("intake") or {}).get("rito") or "")
    if rito in listed:
        return rito
    frame = [str(m.get("matter") or "") for m in state.get("frame_matters") or [] if isinstance(m, dict)]
    return next((m for m in frame if m in listed), "")


# --- the readiness record (scripts/corpus_health.py fills it) ---------------------------------------------------------

def own_sides(matter: str) -> List[str]:
    """The frame's sides of the matter's own view (followup.SIDE_VIEW): none for a matter the frame reads on another
    view (fallimentare: the civil view's attore / convenuto; 79.19.40.12: tributario its ricorrente / resistente)."""
    from . import followup
    return [role for role in followup.SIDE_VIEW if matter in followup.views_of(role)]    # 79.19.40.12 (E): the tax
#                                                                                         view's ricorrente / resistente


def rite_articles(matter: str) -> List[str]:
    from . import rito_procedure
    return [str(a) for a in ((rito_procedure.table().get("riti") or {}).get(matter) or {}).get("articles") or []]


def time_limit_blocks(matter: str) -> int:
    """The stage list's blocks (data/stage_procedure.json) of the matter's family, every stage; 0 for none."""
    from . import render_computed
    family = render_computed._stage_family({"rito": matter})
    cells = render_computed.stage_list().get(family) or {} if family else {}
    return sum(len(v or []) for v in cells.values() if isinstance(v, list))


def map_rows_used(matter: str) -> List[str]:
    """The matter's rows (data «map_matters») the pipeline's map holds with articles (data/matter_floor.json)."""
    from . import matter_floor
    rows = matter_floor.data().get("matters") or {}
    return [mid for mid in (data().get("map_matters") or {}).get(matter) or [] if (rows.get(mid) or {}).get("articles")]


def readiness(matter: str, laws: Sequence[str], completeness: Dict[str, Optional[int]], rulings: Optional[int],
              date: str = "") -> Dict[str, Any]:
    """The record: each field, and «missing» the empty ones (completeness: no law with a result; rulings: 0 or not
    counted)."""
    rec = {"laws": list(laws), "completeness": {k: v for k, v in completeness.items() if k in laws},
           "sides": own_sides(matter), "rite": rite_articles(matter), "time_limits": time_limit_blocks(matter),
           "map_rows": map_rows_used(matter), "rulings": rulings if rulings is not None else None, "date": date}
    empty = {"laws": not rec["laws"], "completeness": not any(v is not None for v in rec["completeness"].values()),
             "sides": not rec["sides"], "rite": not rec["rite"], "time_limits": not rec["time_limits"],
             "map_rows": not rec["map_rows"], "rulings": not rec["rulings"]}
    rec["missing"] = [f for f in READINESS_FIELDS if empty[f]]
    rec["ready"] = not rec["missing"]
    return rec


# --- the limits block --------------------------------------------------------------------------------------------------

# the rulings the linker stamped (cites_linked_at) whose sections CITES the article's Section -- rulings.FETCH_QUERY's
# match, counted per article
LINKED_QUERY = (
    "UNWIND $units AS u MATCH (law:Document {id: u.doc})-[:CONTAINS]->(t:Section) "
    "WHERE t.name = u.num OR t.name = u.num + '.0.0' OR t.name STARTS WITH u.num + '.' "
    "OPTIONAL MATCH (rs:Section)-[:CITES]->(t) OPTIONAL MATCH (d:Document)-[:CONTAINS]->(rs) "
    "WHERE d.document_type = 'interpretation' AND d.cites_linked_at IS NOT NULL "
    "RETURN u.label AS label, count(DISTINCT d) AS rulings")


def case_map_rows(matter: str, case: str) -> List[str]:
    """The matter's map rows the pipeline's map finds in the case's words."""
    from . import matter_floor
    own = set(map_rows_used(matter))
    return [mid for mid in matter_floor.matters_of(case or "") if mid in own]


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


def limits(state: Dict[str, Any], case: str, log: Optional[Dict[str, Any]] = None,
           count: Optional[Callable[[Sequence[Dict[str, str]]], Dict[str, int]]] = None,
           answer_rows: Sequence[Dict[str, Any]] = ()) -> str:
    """The limits block ("" none): the case on a listed matter; the matter's record's empty fields (data «readiness»;
    completeness: the laws with articles missing too), this case's map rows and its lines' linked rulings (no line read
    counts as none linked). count: linked_rulings (a test's stand-in)."""
    matter = case_matter(state)
    if not matter:
        return ""
    d = data()
    rec = (d.get("readiness") or {}).get(matter) or {}
    texts = d.get("limits") or {}
    items: List[str] = []
    why: List[str] = []
    missing = set(rec.get("missing") or [])
    incomplete = [f"{law} ({n})" for law, n in (rec.get("completeness") or {}).items() if isinstance(n, int) and n > 0]
    if "completeness" in missing:
        why.append("completeness_unknown")
    elif incomplete:
        why.append("completeness")
    for f in ("sides", "rite", "time_limits"):
        if f in missing:
            why.append(f)
    rows = case_map_rows(matter, case)
    if not rows:
        why.append("map_rows")
    units = line_units(state, answer_rows)
    got = (count or linked_rulings)(units) if units else {}
    if not sum(got.values()):
        why.append("rulings")
    for w in why:
        text = str((texts.get("items") or {}).get(w) or "")
        if text:
            items.append(text.format(items=", ".join(incomplete)))
    if log is not None:
        log.update({"matter": matter, "why": why, "map_rows": rows, "lines": [u["label"] for u in units],
                    "rulings": got, "record_missing": sorted(missing), "status": str(texts.get("status") or "")})
    if not items:
        return ""
    return str(texts.get("block") or "").format(materia=matters().get(matter, matter), items="; ".join(items)).strip()
