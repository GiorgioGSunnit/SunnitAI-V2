#!/usr/bin/env python3
"""79.19.40.9: put the label PrimarySection on every Section of a primary law that lacks it.

The primary index (primary_section_embeddings_v2, on PrimarySection.embedding_v2; its older twin
primary_section_embeddings) holds only the nodes labelled PrimarySection. Nothing in the ingest sets that label: it was
put on by hand before 79.19.14 (29 Nov 2026, 89,734 sections), so every law loaded since has it on no section, and the
searches that ask the primary index (the fusion's article searches first, the frame's and the follow-up's queries
alone) never see that law. Neo4j indexes a node as soon as it gets the label: nothing else to run.

Which sections: (d)-[:CONTAINS]->(s:Section) with d a Document or LEGAL_DOC, document_type 'primary'. A
DOCUMENT_SECTION never relabelled Section is left alone (it has no embedding: corpus_health.py reports it).

Dry run by default: per law, its Sections and how many lack the label; nothing written.

    venv/bin/python scripts/label_primary_sections.py --env .env                       # dry run, every primary law
    venv/bin/python scripts/label_primary_sections.py --env .env --law "L. 47/1948 - Disposizioni sulla stampa"
    venv/bin/python scripts/label_primary_sections.py --env .env --write --undo-file /root/primary_label_undo.jsonl
    venv/bin/python scripts/label_primary_sections.py --env .env --undo /root/primary_label_undo.jsonl          # dry run
    venv/bin/python scripts/label_primary_sections.py --env .env --undo /root/primary_label_undo.jsonl --write

--write needs --undo-file: a new file, written whole (one JSON line per section: its elementId, id, law) and read back
before the first label is set. --undo removes the label from exactly the sections such a file lists that still carry
it. Idempotent: a second --write finds nothing left to label.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LABEL = "PrimarySection"
BATCH = 2000

LAWS_QUERY = ("MATCH (d) WHERE (d:Document OR d:LEGAL_DOC) AND d.document_type = 'primary' "
              "AND ($law IS NULL OR d.name = $law) "
              "OPTIONAL MATCH (d)-[:CONTAINS]->(s:Section) "
              "RETURN d.name AS name, count(s) AS sections, "
              "sum(CASE WHEN s IS NOT NULL AND NOT s:PrimarySection THEN 1 ELSE 0 END) AS missing ORDER BY name")
TARGETS_QUERY = ("MATCH (d) WHERE (d:Document OR d:LEGAL_DOC) AND d.document_type = 'primary' "
                 "AND ($law IS NULL OR d.name = $law) "
                 "MATCH (d)-[:CONTAINS]->(s:Section) WHERE NOT s:PrimarySection "
                 "RETURN DISTINCT elementId(s) AS eid, s.id AS id, d.name AS law")
LABEL_QUERY = ("UNWIND $eids AS eid MATCH (s:Section) WHERE elementId(s) = eid AND NOT s:PrimarySection "
               "SET s:PrimarySection RETURN count(s) AS n")
UNDO_COUNT_QUERY = ("UNWIND $eids AS eid MATCH (s:PrimarySection) WHERE elementId(s) = eid RETURN count(s) AS n")
UNDO_QUERY = ("UNWIND $eids AS eid MATCH (s:PrimarySection) WHERE elementId(s) = eid "
              "REMOVE s:PrimarySection RETURN count(s) AS n")


def batches(items: Sequence[Any], size: int = BATCH) -> Iterable[List[Any]]:
    for i in range(0, len(items), size):
        yield list(items[i:i + size])


def report(laws: Sequence[Dict[str, Any]], show_all: bool = False) -> str:
    """The per-law table: sections, without the label; the laws with none labelled counted apart."""
    rows = [x for x in laws if show_all or x["missing"]]
    none = [x for x in laws if x["sections"] and x["missing"] == x["sections"]]
    lines = [f"Primary laws: {len(laws)}; with sections lacking {LABEL}: {sum(1 for x in laws if x['missing'])} "
             f"({len(none)} with it on no section); sections to label: {sum(x['missing'] for x in laws)}.", "",
             f"| law | sections | without {LABEL} |", "|---|---|---|"]
    lines += [f"| {x['name']} | {x['sections']} | {x['missing']} |" for x in rows]
    return "\n".join(lines)


def write_undo_file(path: Path, targets: Sequence[Dict[str, Any]]) -> None:
    """The undo file, written whole and read back before any write; refuses an existing file."""
    if path.exists():
        raise SystemExit(f"--undo-file {path} exists: give a new file")
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets), encoding="utf-8")
    back = read_undo_file(path)
    if [t["eid"] for t in back] != [t["eid"] for t in targets]:
        raise SystemExit(f"--undo-file {path} did not read back whole: nothing written")


def read_undo_file(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label(session, targets: Sequence[Dict[str, Any]], size: int = BATCH) -> int:
    done = 0
    for chunk in batches([t["eid"] for t in targets], size):
        done += session.execute_write(lambda tx: tx.run(LABEL_QUERY, eids=chunk).single()["n"])
    return done


def undo(session, entries: Sequence[Dict[str, Any]], write: bool, size: int = BATCH) -> int:
    query = UNDO_QUERY if write else UNDO_COUNT_QUERY
    n = 0
    for chunk in batches([e["eid"] for e in entries], size):
        if write:
            n += session.execute_write(lambda tx: tx.run(query, eids=chunk).single()["n"])
        else:
            n += session.run(query, eids=chunk).single()["n"]
    return n


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=f"Label {LABEL} on the primary laws' Sections (dry run by default).")
    ap.add_argument("--env", help="an env file loaded first (dotenv; variables already exported win)")
    ap.add_argument("--law", help="one primary law, by its exact Document name")
    ap.add_argument("--write", action="store_true", help="set the label (needs --undo-file), or apply --undo")
    ap.add_argument("--undo-file", help="with --write: a new file listing every section labelled")
    ap.add_argument("--undo", help="an undo file: remove the label from the sections it lists")
    ap.add_argument("--all", action="store_true", help="the table lists every law, not only those to label")
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args(argv)
    if args.write and not args.undo and not args.undo_file:
        ap.error("--write needs --undo-file (a new file): the labels set are listed there first")
    if args.undo and args.undo_file:
        ap.error("--undo takes no --undo-file")
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver
    t0 = time.time()
    mode = neo4j.WRITE_ACCESS if args.write else neo4j.READ_ACCESS
    with driver.session(database=NEO4J_DATABASE, default_access_mode=mode) as session:
        if args.undo:
            entries = read_undo_file(Path(args.undo))
            n = undo(session, entries, args.write, args.batch)
            verb = "removed from" if args.write else "would be removed from (dry run)"
            print(f"{LABEL} {verb} {n} of the {len(entries)} sections in {args.undo}.")
            return 0
        laws = session.run(LAWS_QUERY, law=args.law).data()
        if args.law and not laws:
            print(f"No primary law named {args.law!r}.", file=sys.stderr)
            return 2
        print(report(laws, args.all))
        if not args.write:
            print("\nDry run: nothing written (--write --undo-file PATH sets the label).")
            return 0
        targets = session.run(TARGETS_QUERY, law=args.law).data()
        write_undo_file(Path(args.undo_file), targets)
        n = label(session, targets, args.batch)
        left = sum(x["missing"] for x in session.run(LAWS_QUERY, law=args.law).data())
        print(f"\n{LABEL} set on {n} sections ({len(targets)} listed in {args.undo_file}); still without it: {left}. "
              f"({time.time() - t0:.0f} s)")
        return 0 if left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
