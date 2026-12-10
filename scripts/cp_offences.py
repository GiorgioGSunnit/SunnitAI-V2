#!/usr/bin/env python3
"""79.19.40.12 (items A, C): the codice penale's offences, by article number -- data/cp_offences.json, read by
src/rag/cp_offences.py (a bare number stated as the charge, intake; the charge's slot, posture.choose_charge).

An article is an offence when the procedural store gives it a pena (its Section's proc_facts «pena», written by
scripts/fill_procedural_store.py), or when one of its own commi punishes («è punito», «si applica la pena …»:
rule_quote.penal_provision, procedural_facts.pena) -- the store alone misses the penalties stated by reference or in
forms its pattern does not read (609-octies, 615-quater …) and holds no contravvenzione (650 onwards); a penalty set by
reference («soggiace alle pene stabilite nell'articolo 476») counts too. Libro I (before OFFENCE_BOOK's first article) is
never an offence: its rules on attempt or concurrence (56, 81) punish by reference to an offence. Listed apart:
the stored articles with no pena whose text punishes nothing either («no_penalty»: rules on competence, procedure,
circumstances, amendments, repealed articles).

READ-ONLY (a READ session, MATCH / RETURN only). Run on the test copy through /root/r791910/run.sh, then copy the output
into data/:

    cp_offences.py --out /root/r791910/out/cp_offences.json [--env FILE]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DOC_NAME = "Codice Penale 2026"
# a penalty set by reference to another article's («soggiace alle pene stabilite nell'articolo 476», «è punito con le pene
# stabilite …», «si applicano le pene …») -- 320, 322, 479 … carry no pena of their own
BY_REFERENCE = re.compile(r"\bsoggiac\w*[^.;]{0,160}?\b(?:alla|alle)\s+pen|\bpunit[oaie]\s+con\s+(?:la\s+pena|le\s+pene)\s+"
                          r"(?:stabilit|previst|indicat|comminat)|\bsi\s+applica(?:no)?\s+(?:\w+\s+)?(?:la\s+pena|le\s+pene)\s+"
                          r"(?:stabilit|previst|indicat)", re.IGNORECASE)
SECS_QUERY = ("MATCH (d:Document {document_type: 'primary'})-[:CONTAINS]->(s:Section) WHERE d.name = $name "
              "RETURN s.name AS name, coalesce(s.plain_text, '') AS text, s.proc_facts AS proc")


def _key(number: str) -> tuple:
    m = re.match(r"(\d+)(.*)", number)
    return (int(m.group(1)), m.group(2)) if m else (0, number)


def classify(sections: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """{number: {"store": the store's pena or "", "text": the first punishing comma's pena or "punisce", }} grouped by
    article (article_text.article_number); then the offences and the no-penalty articles."""
    from src.rag import article_text, procedural_facts, rule_quote
    by: Dict[str, Dict[str, str]] = {}
    for s in sections:
        number = article_text.article_number(str(s.get("name") or ""))
        if not number:
            continue
        got = by.setdefault(number, {"store": "", "text": "", "stored": ""})
        proc = s.get("proc")
        if proc:
            got["stored"] = "1"
            try:
                facts = json.loads(proc) if isinstance(proc, str) else dict(proc)
            except (TypeError, ValueError):
                facts = {}
            got["store"] = got["store"] or str(facts.get("pena") or "")
        text = rule_quote.clean_text(s.get("text") or "")
        if not got["text"] and text and (rule_quote.penal_provision(text) or BY_REFERENCE.search(text)):
            got["text"] = procedural_facts.pena(text)[0] or "punisce"
    first = rule_quote.OFFENCE_BOOK[1]      # Libro II onwards: Libro I's rules (56, 81 …) punish by reference, never offences
    by = {n: g for n, g in by.items() if _key(n)[0] >= first}
    offences = sorted((n for n, g in by.items() if g["store"] or g["text"]), key=_key)
    none = sorted((n for n, g in by.items() if g["stored"] and not g["store"] and not g["text"]), key=_key)
    return {"offences": offences, "no_penalty": none,
            "by": {n: ("store" if by[n]["store"] else "text") for n in offences}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The c.p.'s offences by article number, read-only.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--env")
    ap.add_argument("--name", default=DOC_NAME)
    args = ap.parse_args(argv)
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        sections = session.run(SECS_QUERY, name=args.name).data()
    got = classify(sections)
    from_store = sum(1 for v in got["by"].values() if v == "store")
    out = {"_doc": "79.19.40.12 (items A, C; scripts/cp_offences.py, src/rag/cp_offences.py): the codice penale's "
                   "offences by article number -- a pena in the procedural store, or a comma of its own text that "
                   "punishes; «no_penalty»: the stored articles with neither. Built read-only from the graph; rebuild "
                   "after the c.p. is loaded again or the store is refreshed.",
           "document": args.name, "date": time.strftime("%Y-%m-%d"),
           "counts": {"sections": len(sections), "offences": len(got["offences"]), "from_store": from_store,
                      "from_text": len(got["offences"]) - from_store, "no_penalty": len(got["no_penalty"])},
           "offences": got["offences"], "from_text": [n for n, v in got["by"].items() if v == "text"],
           "no_penalty": got["no_penalty"]}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["counts"]), args.out)
    return 0 if got["offences"] else 1


if __name__ == "__main__":
    sys.exit(main())
