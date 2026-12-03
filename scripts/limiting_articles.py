#!/usr/bin/env python3
"""v79.19.37 (B, lever 1a, count first): per primary document, the articles whose text limits another -- the brief's
patterns: «non si applica», «non si applicano», «salvo quanto disposto», «salvo il disposto» («le disposizioni … non
si applicano» is the first) -- of all its articles, and how many sit in a Capo / Sezione (a Unit of the graph: the
adjacency the wiring would use). Read-only on the graph. The brief: if any code exceeds 5% of its articles, say so
before wiring «exceptions travel with their rule».

    run.sh scripts/limiting_articles.py OUT.json
"""
import json
import re
import sys
from collections import defaultdict

LIMIT_RE = re.compile(r"\bnon\s+si\s+applica(?:no)?\b|\bsalvo\s+quanto\s+disposto\b|\bsalvo\s+il\s+disposto\b",
                      re.IGNORECASE)
NAMES_RE = re.compile(r"\bart(?:icol[oi]|t?\.)\s*\d+|\barticol[oi]\s+precedent[ei]\b|\bpresente\s+(?:capo|sezione)\b",
                      re.IGNORECASE)
NUM_RE = re.compile(r"^(\d+(?:-[a-z]+)?)(?:\.|$)", re.IGNORECASE)
THRESHOLD = 0.05
DOCS = ("MATCH (d:Document) WHERE d.document_type = 'primary' AND coalesce(d.visibility, 'public') = 'public' "
        "RETURN d.id AS id, d.name AS name")
SECTIONS = ("MATCH (d:Document {id: $id})-[:CONTAINS]->(s:Section) "
            "OPTIONAL MATCH (u:Unit)-[:HAS_ARTICLE]->(s) WHERE u.level IN ['SEZIONE', 'CAPO'] "
            "RETURN s.name AS name, s.plain_text AS text, collect(DISTINCT u.level) AS levels")


def limiting(text):
    """The text limits another rule (LIMIT_RE)."""
    return bool(LIMIT_RE.search(text or ""))


def count(sections):
    """{articles, in_unit, limiting, limiting_in_unit, naming_an_article, share, examples} of one document's sections
    [{name, text, levels}] -- an article's sections («640», «640.0.0», «640.1.0» …) read as one text."""
    texts, in_unit = defaultdict(list), defaultdict(bool)
    for r in sections or []:
        m = NUM_RE.match(str(r.get("name") or ""))
        if not m:
            continue
        n = m.group(1).lower()
        texts[n].append(str(r.get("text") or ""))
        in_unit[n] = in_unit[n] or bool(r.get("levels"))
    hits = {n: " ".join(t) for n, t in texts.items() if limiting(" ".join(t))}
    return {"articles": len(texts), "in_unit": sum(1 for n in texts if in_unit[n]), "limiting": len(hits),
            "limiting_in_unit": sum(1 for n in hits if in_unit[n]),
            "naming_an_article": sum(1 for t in hits.values() if NAMES_RE.search(t)),
            "share": round(len(hits) / len(texts), 4) if texts else 0.0,
            "examples": sorted(hits, key=lambda x: (len(x), x))[:12]}


def main(argv=None):
    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver
    out_path = (argv or sys.argv[1:])[0]
    out = {}
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        for doc in session.run(DOCS).data():
            got = count(session.run(SECTIONS, id=doc["id"]).data())
            if got["articles"]:
                out[doc["name"]] = got
    over = {n: v["share"] for n, v in out.items() if v["share"] > THRESHOLD}
    json.dump({"documents": out, "over_threshold": over}, open(out_path, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print(f"{len(out)} documents, {len(over)} over {THRESHOLD:.0%}")
    return out


if __name__ == "__main__":
    main()
