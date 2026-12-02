"""The matter map's synthetic recall cases (1 Dec 2026): one case per matter Flav's review approved, its expected
articles the drafted candidates (tests/data/matter_cases_draft.json: synthetic facts, each with the articles they
raise) that the approved table lists -- an approved entry article, or a rite article (expected as procedure) -- never
an article the graph shows abrogated; a candidate the approved table does not list is kept apart («not_in_table») and
never counted. A matter in rework or on hold, or none of whose candidates the table lists, has no case.

  python scripts/matter_cases.py [--draft tests/data/matter_cases_draft.json] [--map data/matter_map.json]
                                 [--out tests/data/matter_cases.json] [--report report.md]
Then: run.sh scripts/retrieval_recall.py --case-file tests/data/matter_cases.json --writer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DRAFT = os.path.join(ROOT, "tests", "data", "matter_cases_draft.json")
MAP = os.path.join(ROOT, "data", "matter_map.json")
OUT = os.path.join(ROOT, "tests", "data", "matter_cases.json")
AREA = {"civ_obbligazioni": "civile", "civ_reali": "civile", "famiglia": "civile", "successioni": "civile",
        "commerciale": "civile", "procedura_civile": "civile", "lavoro": "lavoro", "pen_speciale": "penale",
        "pen_generale": "penale", "amministrativo": "amministrativo", "tributario": "tributario"}


def table_of(matter: Dict[str, Any]) -> Dict[Tuple[str, str], Tuple[str, str, bool]]:
    """{key: (label, how, a rite article)} of an approved matter's table; {} for any other."""
    import retrieval_recall as R
    approved = matter.get("approved") if matter.get("review") == "approved" else None
    if not approved:
        return {}
    out: Dict[Tuple[str, str], Tuple[str, str, bool]] = {}
    for x in approved.get("entry_articles") or []:
        if not x.get("abrogated"):
            out.setdefault(R.key(x["label"]), (x["label"], "approved entry article", False))
    rite = approved.get("rite") or {}
    for x in rite.get("articles") or []:
        if not x.get("abrogated"):
            out.setdefault(R.key(x["label"]), (x["label"], f"approved rite ({rite.get('rito')})", True))
    return out


def build(draft: Dict[str, Any], data: Dict[str, Any]) -> Tuple[list, list]:
    """(the cases, a row per drafted matter)."""
    import retrieval_recall as R
    by_id = {m["id"]: m for m in data["matters"]}
    cases, rows = [], []
    for d in draft["cases"]:
        m = by_id[d["matter"]]
        table = table_of(m)
        expected, prov, missing = {}, {}, []
        for c in d["candidates"]:
            hit = table.get(R.key(c))
            if hit:
                expected[c] = [R.PROCEDURE] if hit[2] else []
                prov[c] = hit[1]
            else:
                missing.append(c)
        case = {"id": f"mm_{d['matter']}", "area": AREA[m["area"]], "set": "matters", "matter": d["matter"],
                "matter_area": m["area"], "review": m.get("review"), "text": d["text"], "expected": expected,
                "from_table": prov, "not_in_table": missing}
        rows.append(case)
        if expected:
            cases.append(case)
    return cases, rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draft", default=DRAFT)
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    with open(args.draft, encoding="utf-8") as f:
        draft = json.load(f)
    with open(args.map, encoding="utf-8") as f:
        data = json.load(f)
    cases, rows = build(draft, data)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "_about": ("1 Dec 2026: one synthetic recall case per matter of data/matter_taxonomy.json Flav's review "
                       "approved (data/matter_review.json), written by scripts/matter_cases.py from the approved table "
                       "(data/matter_map.json «approved»): each case's expected articles are drafted candidates the "
                       "approved table lists (entry articles; rite articles expected as procedure); «from_table» says "
                       "which; a candidate it does not list is in «not_in_table» and never counted. Synthetic facts "
                       "only. Run: scripts/retrieval_recall.py --case-file tests/data/matter_cases.json --writer."),
            "cases": cases}, ensure_ascii=False, indent=1) + "\n")
    if args.report:
        lines = ["| case | review | expected (from the approved table) | candidates not in the table |", "|---|---|---|---|"]
        lines += [f"| {c['id']} | {c['review']} | {', '.join(c['expected']) or '— (no case)'} | "
                  f"{', '.join(c['not_in_table']) or '-'} |" for c in rows]
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{len(cases)} cases of {len(rows)} drafted matters, {sum(len(c['expected']) for c in cases)} expected "
          f"articles, {sum(len(c['not_in_table']) for c in rows)} candidates not in the table")
    return 0


if __name__ == "__main__":
    sys.exit(main())
