#!/usr/bin/env python3
"""79.19.40.35 (part 6): for each row of data/article_succession.json, how many rulings the graph links to the old
article and to the new one -- READ-ONLY (a READ session, MATCH / RETURN only), no write to the graph or to data/.

The connection settings are read the way the other scripts read them (--env: an env file loaded first; the variables
already exported win; src.rag.main's driver and database); no credential is printed.

Usage, from the test copy:
    venv/bin/python scripts/succession_report.py --env .env.v45
    venv/bin/python scripts/succession_report.py --env .env.v45 --json /root/succession_report.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COUNT_QUERY = (
    "MATCH (law:Document) WHERE law.name = $law OR law.name STARTS WITH $law + ' ' "
    "MATCH (law)-[:CONTAINS]->(t:Section) "
    "WHERE t.name = $num OR t.name = $num + '.0.0' OR t.name STARTS WITH $num + '.' "
    "MATCH (rs:Section)-[:CITES]->(t) MATCH (d:Document)-[:CONTAINS]->(rs) WHERE d.document_type = 'interpretation' "
    "RETURN count(DISTINCT d) AS rulings, count(DISTINCT CASE WHEN d.cites_linked_at IS NOT NULL THEN d END) AS linked")


def report(session, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """[{old, new, status, old_document, new_document, old_rulings, old_linked, new_rulings, new_linked}] -- one count
    query per side."""
    from src.rag import rulings
    out = []
    for row in rows:
        item: Dict[str, Any] = {"old": rulings.side_label(row["old"]), "new": rulings.side_label(row["new"]),
                                "status": str(row.get("status") or "draft")}
        for side in ("old", "new"):
            doc = rulings.law_document(row[side])
            got = session.run(COUNT_QUERY, law=doc, num=str(row[side]["article"])).data()
            first = got[0] if got else {}
            item[f"{side}_document"] = doc
            item[f"{side}_rulings"] = int(first.get("rulings") or 0)
            item[f"{side}_linked"] = int(first.get("linked") or 0)
        out.append(item)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The succession rows' rulings, read-only.")
    ap.add_argument("--env", help="an env file loaded first (dotenv; variables already exported win)")
    ap.add_argument("--json", help="the report as JSON too")
    args = ap.parse_args(argv)
    from src.rag import rulings
    rows = rulings.successions()
    if not rows:
        print("data/article_succession.json: no rows")
        return 0
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver
    try:
        with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
            items = report(session, rows)
    except Exception as exc:        # noqa: BLE001 -- the graph could not be read
        print(f"the graph could not be read: {type(exc).__name__}")
        return 2
    print(f"{'old':40} {'rulings':>8} {'linked':>7}   {'new':40} {'rulings':>8} {'linked':>7}  status")
    for x in items:
        print(f"{x['old'][:40]:40} {x['old_rulings']:>8} {x['old_linked']:>7}   {x['new'][:40]:40} "
              f"{x['new_rulings']:>8} {x['new_linked']:>7}  {x['status']}")
    if args.json:
        Path(args.json).write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
