"""v79.19.32: the matter map's grade floor -- an approved entry article of the map with min_rulings (3) or more co-citing
rulings for a matter the case's words name is graded 2 at least, whatever the grader returned; the grader's grade is kept
beside it (row «_grade_grader») and logged («map_floor» {matters, raised [{article, grader_grade}]}).

The floor makes a record, never a road: a grade-2 record reaches the writer only through the roads it already had (a
line, the fit's «sì», the rito, the general part -- opinion_writer.material, grade2_road), never by the floor alone.

Data: data/matter_floor.json (scripts/matter_floor.py, from the reviewed map and the taxonomy; the rework / hold rows
left out). Only the codes' articles can carry rulings: the CITES edges link the codes, no special law.

  matters_of(text)          the matter ids whose terms the text holds
  floor_for(text)           {key: {"label", "rulings", "matter"}} for those matters
  apply(rows, text)         the rows graded below 2 that the floor holds raised to 2: their log entries
  in_frame(mid, matters)    v79.19.36.1: the matter is of one of the frame's matters (its family; none known: True)
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Sequence, Tuple

FLOOR_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                          "matter_floor.json")
FLOOR_GRADE = 2
_DATA: Dict[str, Any] = {}


def data() -> Dict[str, Any]:
    """data/matter_floor.json, read once ({"matters": {}} when missing)."""
    if not _DATA:
        try:
            with open(FLOOR_FILE, encoding="utf-8") as fh:
                _DATA.update(json.load(fh))
        except (OSError, ValueError):
            _DATA.update({"matters": {}})
        for m in (_DATA.get("matters") or {}).values():
            m["_res"] = [re.compile(t, re.IGNORECASE) for t in m.get("terms") or []]
    return _DATA


def matters_of(text: str) -> List[str]:
    return [mid for mid, m in (data().get("matters") or {}).items() if any(rx.search(text or "") for rx in m["_res"])]


# v79.19.36.1 (row 166): a matter of the map counts for a case only when it is of one of the frame's matters
# (analysis_step.frame_matters) -- its «family» (penale / amministrativo / civile, as fact_signals.family reads an
# area), written by scripts/matter_floor.py from the matter's area (an institution's: its matter's). One unseen run: a
# fired rule's articles of a matter the case is not about reached the writer as «regola del caso», two more were line
# candidates by the map


def matter_family(mid: Any) -> str:
    """The family of a matter of the map; "" for one the data does not hold (a civil claim's entry)."""
    return str(((data().get("matters") or {}).get(str(mid or "")) or {}).get("family") or "")


def frame_families(frame_matters: Any) -> set:
    """The families of the frame's matters ({"matter": «penale» | «civile» | the rito}); empty with none known."""
    from .fact_signals import family
    return {family(m.get("matter")) for m in frame_matters or [] if isinstance(m, dict)} - {""}


def in_frame(mid: Any, frame_matters: Any) -> bool:
    """The matter is of one of the frame's matters -- True with no frame matter known (as released) and for a matter
    of no known family."""
    families, own = frame_families(frame_matters), matter_family(mid)
    return not families or not own or own in families


def floor_for(text: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """{key: {"label", "rulings", "matter" (the one with the most rulings), "matters" (v79.19.36.1: every matter of the
    case's that names it)}} -- apply's «named_by»."""
    from .interactive_flow import _key, _parse_label
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for mid in matters_of(text):
        for label, n in (data()["matters"][mid].get("articles") or {}).items():
            try:
                key = _key(_parse_label(label))
            except Exception:           # noqa: BLE001 -- a label the parser cannot read floors nothing
                continue
            named = (out.get(key) or {}).get("matters") or []
            if key not in out or n > out[key]["rulings"]:
                out[key] = {"label": label, "rulings": n, "matter": mid}
            out[key]["matters"] = named + [mid]
    return out


def apply(rows: Sequence[Dict[str, Any]], text: str, claims: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """Each graded row (an int «_grade») below FLOOR_GRADE whose article the case's matters floor: «_grade» FLOOR_GRADE,
    the grader's in «_grade_grader». {"matters", "raised" [{article, grader_grade, rulings, matter}], "held" [labels
    the floor names that were graded 2 or more already]}. Run after the distinctive-link demotion
    (issue_records.demote_contradicted): a row it demoted is raised too, its grader's grade the one before the demotion
    («_grade_before») and the demotion beside it in the entry («demoted»: the row's «_grade_issue»). v79.19.34:
    claims -- the civil matter's claim articles [(article, its entry)] (interactive_flow.matters_areas) floored too,
    «matter» the entry, «rulings» 0. v79.19.36.1 (row 166): «named_by» {label: every matter of the case's naming a
    raised or held label}."""
    from .interactive_flow import _key, _label, _parse_label
    floor = floor_for(text)
    for label, entry in claims or ():
        try:
            floor.setdefault(_key(_parse_label(label)), {"label": label, "rulings": 0, "matter": entry})
        except Exception:           # noqa: BLE001 -- a label the parser cannot read floors nothing
            continue
    log: Dict[str, Any] = {"matters": matters_of(text), "raised": [], "held": []}
    if not floor:
        return log
    for r in rows or []:
        if not r.get("_article") or not isinstance(r.get("_grade"), int):
            continue
        hit = floor.get(_key(r["_article"]))
        if not hit:
            continue
        if r["_grade"] < FLOOR_GRADE:
            demoted = r.get("_demoted") is True and isinstance(r.get("_grade_before"), int)
            grader = r["_grade_before"] if demoted else r["_grade"]
            entry = {"article": _label(_key(r["_article"])), "grader_grade": grader, "rulings": hit["rulings"],
                     "matter": hit["matter"]}
            if demoted:
                entry["demoted"] = str(r.get("_grade_issue") or "")
            log["raised"].append(entry)
            r["_grade_grader"] = grader
            r["_grade"] = FLOOR_GRADE
        else:
            log["held"].append(_label(_key(r["_article"])))
        # v79.19.36.1 (row 166): every matter of the case's naming a raised or held label (opinion_writer.case_rule_keys)
        log.setdefault("named_by", {})[_label(_key(r["_article"]))] = list(hit.get("matters") or [hit["matter"]])
    return log
