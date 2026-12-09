#!/usr/bin/env python3
"""v60 (C): fill the procedural facts store -- each c.p. offence's procedibilità (v60h: with the conditions that make a
querela offence d'ufficio, procedural_facts.VERSION 2), querela term, remissione, competenza and pena, each c.p.p. / c.p.a. / c.p.c. article's stated term, computed from the article's own text
(src/rag/procedural_facts.extract) and stored on its Section node (proc_facts as JSON, proc_version). v60s: every string
cleaned of the corpus' markers («(abrogato)», footnotes) before it is written (procedural_facts.clean_facts).

Dry run by default: computes and prints the coverage, writes nothing. --write stores them.

  python scripts/fill_procedural_store.py                       # coverage only
  python scripts/fill_procedural_store.py --write               # store
  python scripts/fill_procedural_store.py --codes c.p. --write  # one code
  python scripts/fill_procedural_store.py --show 582,575,640    # the facts of some c.p. articles, nothing written
  python scripts/fill_procedural_store.py --codes c.p.c.,c.p.p. --show "641 c.p.c.,325 c.p.c.,585 c.p.p."
                                                                # v65: any code; each term's comma, subject, number
  python scripts/fill_procedural_store.py --codes c.p.c. --show "325 c.p.c." --text
                                                                # v67: each comma's text as the store reads it

v65 (procedural_facts.VERSION 3): a c.p.p. / c.p.a. / c.p.c. article's terms are extracted per comma, each with its
subject (the procedural noun of its clause: opposizione, appello, denuncia …), never the first number alone
(procedural_facts.termini); --show prints them one per line, «art. N code | co. K | subject | number unit», so they can
be checked. A v2 entry already stored is read as before, its terms computed from the text at read time.

v72: --notes FILE imports the lawyer's «note di inquadramento» (docs/lawyer/note_inquadramento.md: «## art. N codice»,
or «## art. N n. M codice» for one numero, the note under it) onto each article's Section node (src/rag/article_notes:
PROPERTY, JSON {"nota", "numeri"}); dry run by default, --write stores; an article the graph does not hold is listed.

  python scripts/fill_procedural_store.py --notes docs/lawyer/note_inquadramento.md --write

v78: --pronunce FILE imports the lawyer's «pronunce di riferimento» (docs/lawyer/pronunce_di_riferimento.md: «## art. N
codice», under it «- estremi — principio») onto each article's Section node (src/rag/landmark_rulings: PROPERTY, JSON
[{"estremi", "principio"}]), the same way: dry run by default, --write stores, an article the graph lacks is listed.

  python scripts/fill_procedural_store.py --pronunce docs/lawyer/pronunce_di_riferimento.md --write

v67 (procedural_facts.VERSION 4): each term's subject is the act that owns its number (procedural_facts.owner), a
«1-bis.» comma is its own; a v3 entry is read with its terms computed from the text again. --text (with --show)
prints each comma's text as the store reads it, and how the text was split.

79.19.39.3 addendum (Flav, 8 Dec, row 198 of the 8 Dec review): the store's entries were written with older code (fix A,
the «… ad …» pena, reaches an article only where no entry is stored), so a refresh is a graph write live reads too.
Two modes before any --write, both read only (the graph never written; refused beside --write):
  --export FILE  the current entries of --codes, per Section node: {doc, name, number, id, element_id, proc_version,
                 proc_facts as stored} -- the undo of a --write (each Section's old proc_facts / proc_version);
  --diff FILE    the dry run against such an export: every entry recomputed as --write would store it, compared field by
                 field with the export's -- per code the entries compared, those that change, per field how many and a
                 few examples (--examples, 3), proc_version among the fields; the computed entries with nothing stored
                 («new») and the stored ones nothing was computed for (a --write leaves them: «not_recomputed»).
                 --report FILE writes the whole comparison as JSON: every changed entry with the old and the new
                 value of every changed field («changes», whole), and «summary» -- the changes grouped by field and
                 by (old -> new), each group listing its articles once (the «N» and «N.0.0» nodes of one article
                 together); a court («competenza») group says in one line which rule produced the new value.

  python scripts/fill_procedural_store.py --codes c.p. --export store_cp.json
  python scripts/fill_procedural_store.py --codes c.p. --diff store_cp.json --report store_cp_diff.json

79.19.39.3 addendum (Flav, 8 Dec): --restore FILE puts an --export back -- per code of the file (and of --codes), each
Section node the file lists gets its proc_facts / proc_version as the file holds them, matched by its document and name
(the file's «doc», «name»), where the graph holds another entry or none; a node of those documents holding an entry the
file does not list (written after the export) has it removed. Dry run by default: what would change, per code (to
restore, to remove, unchanged; a few examples); --write applies it, then reads the graph again and prints what is left
to restore (0 and 0 when the graph is the file again).

  python scripts/fill_procedural_store.py --codes c.p. --restore store_cp.json            # what would change
  python scripts/fill_procedural_store.py --codes c.p. --restore store_cp.json --write    # put it back
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARTICLES_QUERY = ("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $docs AND s.titolo_articolo IS NOT NULL "
                  "RETURN DISTINCT d.id AS doc, s.name AS name")
WRITE_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) "
               "WHERE s.name = it.num OR s.name = it.num + '.0.0' "
               "SET s.proc_facts = it.facts, s.proc_version = it.version RETURN count(s) AS n")
BATCH = 200
# 79.19.39.3 addendum (row 198): every stored entry of the codes' documents, per Section node -- read only
EXPORT_QUERY = ("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $docs AND s.proc_facts IS NOT NULL "
                "RETURN d.id AS doc, s.name AS name, s.id AS id, elementId(s) AS element_id, s.proc_facts AS facts, "
                "s.proc_version AS version ORDER BY doc, name")
# 79.19.39.3 addendum: --restore --write -- the export's entries back on their nodes (document and name), and the
# entries written after it removed
RESTORE_SET_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section {name: it.name}) "
                     "SET s.proc_facts = it.facts, s.proc_version = it.version RETURN count(s) AS n")
RESTORE_REMOVE_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section {name: it.name}) "
                        "REMOVE s.proc_facts, s.proc_version RETURN count(s) AS n")


def main(argv=None) -> None:
    from src.rag import procedural_facts

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--codes", default=",".join(procedural_facts.CODES))
    parser.add_argument("--write", action="store_true", help="store the facts (default: coverage only)")
    parser.add_argument("--show", help="articles to print, comma separated: «582» (every code in --codes) or «641 c.p.c.» "
                                       "(nothing written)")
    parser.add_argument("--text", action="store_true", help="with --show: each comma's text as the store reads it (v67)")
    parser.add_argument("--notes", help="v72: import the lawyer's notes from this file (article -> note)")
    parser.add_argument("--pronunce", help="v78: import the lawyer's pronunce di riferimento from this file")
    parser.add_argument("--export", help="79.19.39.3 addendum: the current entries to this file (the undo); read only")
    parser.add_argument("--diff", help="79.19.39.3 addendum: the dry run compared with this --export file; read only")
    parser.add_argument("--report", help="with --diff: the whole comparison to this JSON file")
    parser.add_argument("--examples", type=int, default=3, help="with --diff: examples per field (default 3)")
    parser.add_argument("--restore", help="79.19.39.3 addendum: put this --export file back (dry run; --write applies)")
    args = parser.parse_args(argv)
    if (args.export or args.diff) and args.write:
        parser.error("--export / --diff read only: never with --write")
    if args.restore and (args.export or args.diff):
        parser.error("--restore goes alone (with --codes, --write)")
    import neo4j
    from src.rag import article_text, defensive_generation as dg
    from src.rag.main import NEO4J_DATABASE, driver
    if args.notes:
        import_notes(args.notes, args.write)
        return
    if args.pronunce:
        import_notes(args.pronunce, args.write, kind="pronunce")
        return
    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    mode = neo4j.WRITE_ACCESS if args.write else neo4j.READ_ACCESS
    coverage = {}
    computed = {}                   # 79.19.39.3 addendum: {code: the items a --write would store} for --diff
    with driver.session(database=NEO4J_DATABASE, default_access_mode=mode) as session:
        store = article_text.ArticleStore()
        if args.restore:
            saved = json.loads(Path(args.restore).read_text(encoding="utf-8"))
            report = restore(session, saved, codes, store, args.write)
            for line in restore_lines(report, args.write):
                print(line)
            return
        if args.export:
            data = export(session, codes, store)
            Path(args.export).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            print(json.dumps({code: len(rows) for code, rows in data["entries"].items()}, ensure_ascii=False))
            return
        for code in codes:
            prefix = dg._CODE_PREFIXES.get(code)
            if not prefix:
                print(f"{code}: no document prefix, skipped", file=sys.stderr)
                continue
            docs = store.prefix_docs(session, [prefix])[prefix]
            numbers = sorted({(r["doc"], article_text.article_number(r["name"])) for r in
                              session.run(ARTICLES_QUERY, docs=docs).data() if article_text.article_number(r["name"])})
            if args.show:                   # v65: «N» for every code, «N code» for one
                wanted = shown(args.show, code)
                numbers = [(d, n) for d, n in numbers if n in wanted]
            counts = Counter(articles=len(numbers))
            items = []
            for i in range(0, len(numbers), BATCH):
                found = article_text.fetch_many(session, numbers[i:i + BATCH], store)
                for (doc, number), rows in found.items():
                    if not rows:
                        continue
                    row = {**rows[0], "_article": (number, code)}
                    if args.show and args.text:     # v67: the graph's wording, comma by comma, before any form reads it
                        for line in text_lines(row, f"art. {number} {code}"):
                            print(line)
                    facts = procedural_facts.clean_facts(procedural_facts.from_row(row))   # v60s (6): no «(abrogato)»
                    if not facts:
                        continue
                    counts["with_facts"] += 1
                    counts["querela"] += bool(facts.get("querela"))
                    counts["ufficio_condizioni"] += bool(facts.get("ufficio_condizioni"))     # v60h (1)
                    counts["competenza"] += bool(facts.get("competenza"))
                    counts["pena"] += bool(facts.get("pena"))
                    counts["termine"] += bool(facts.get("termine"))
                    counts["termini"] += len(facts.get("termini") or [])                       # v65
                    counts["termini_soggetto"] += sum(1 for t in facts.get("termini") or [] if t.get("subject"))
                    counts["termini_ambigui"] += sum(1 for t in facts.get("termini") or [] if t.get("ambiguous"))
                    items.append({"doc": doc, "num": number, "facts": json.dumps(facts, ensure_ascii=False),
                                  "version": procedural_facts.VERSION})
                    if args.show:
                        print(f"art. {number} {code}: {json.dumps(facts, ensure_ascii=False)}")
                        for t in facts.get("termini") or []:        # v65: one line per term, to check by eye
                            print(f"  art. {number} {code} | {t.get('comma')}"
                                  + (f", lett. {t['letter']})" if t.get("letter") else "")
                                  + f" | {t.get('subject') or '—'} | {t.get('qty')} {t.get('unit')}"
                                  + (f" {t['since']}" if t.get("since") else "")
                                  + (f" | quando: {t['when']}" if t.get("when") else "")
                                  + (" | AMBIGUO: «" + t.get("sentence", "")[:160] + "»" if t.get("ambiguous") else ""))
                        for d in facts.get("decorrenze") or []:     # v66: where they run from
                            print(f"  art. {number} {code} | {d.get('comma')}"
                                  + (f", lett. {d['letter']})" if d.get("letter") else "") + f" | decorrenza | {d['text'][:160]}")
            computed[code] = items
            if args.write and not args.show:
                written = 0
                for i in range(0, len(items), BATCH):
                    written += session.run(WRITE_QUERY, items=items[i:i + BATCH]).single()["n"]
                counts["sections_written"] = written
            coverage[code] = dict(counts)
    print("| code | articles | with facts | a querela | d'ufficio conditions | competenza | pena | termine | termini "
          "| with a subject | ambiguous | sections written |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for code, c in coverage.items():
        print(f"| {code} | {c.get('articles', 0)} | {c.get('with_facts', 0)} | {c.get('querela', 0)} | "
              f"{c.get('ufficio_condizioni', 0)} | "
              f"{c.get('competenza', 0)} | {c.get('pena', 0)} | {c.get('termine', 0)} | {c.get('termini', 0)} | "
              f"{c.get('termini_soggetto', 0)} | {c.get('termini_ambigui', 0)} | "
              f"{c.get('sections_written', '—' if not args.write else 0)} |")
    from src.rag.verbose_logger import vlog
    vlog("procedural_store_coverage", {code: c for code, c in coverage.items()})
    if args.diff:
        report = diff(json.loads(Path(args.diff).read_text(encoding="utf-8")), computed, args.examples)
        print()
        for line in diff_lines(report):
            print(line)
        if args.report:
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def export(session, codes, store) -> dict:
    """79.19.39.3 addendum (row 198): {"codes", "version_now", "entries": {code: [{doc, name, number, id, element_id,
    proc_version, proc_facts (the stored JSON text, as stored)}]}} -- each Section node of the code's documents holding
    an entry; read only."""
    from src.rag import article_text, defensive_generation as dg, procedural_facts
    out = {"_about": "fill_procedural_store.py --export: each Section's proc_facts / proc_version as stored (the undo "
                     "of a --write)", "codes": list(codes), "version_now": procedural_facts.VERSION, "entries": {}}
    for code in codes:
        prefix = dg._CODE_PREFIXES.get(code)
        if not prefix:
            print(f"{code}: no document prefix, skipped", file=sys.stderr)
            continue
        docs = store.prefix_docs(session, [prefix])[prefix]
        out["entries"][code] = [{"doc": r["doc"], "name": r["name"], "number": article_text.article_number(r["name"]),
                                 "id": r.get("id"), "element_id": r.get("element_id"), "proc_version": r.get("version"),
                                 "proc_facts": r.get("facts")}
                                for r in session.run(EXPORT_QUERY, docs=docs).data()]
    return out


def restore_plan(saved: dict, now: dict) -> dict:
    """79.19.39.3 addendum: {code: {"set": [the file's entries whose node holds another entry now, or none], "remove":
    [the entries the graph holds now that the file does not list], "unchanged": n}} -- per code of the file that
    «now» (an export of the graph as it is) holds too; nodes by (document, name)."""
    out = {}
    for code, rows in (saved.get("entries") or {}).items():
        if code not in (now.get("entries") or {}):
            continue
        current = {(e.get("doc"), e.get("name")): e for e in now["entries"][code]}
        mine = {(e.get("doc"), e.get("name")): e for e in rows}
        to_set = [e for k, e in mine.items() if k not in current
                  or (current[k].get("proc_facts"), current[k].get("proc_version"))
                  != (e.get("proc_facts"), e.get("proc_version"))]
        out[code] = {"set": to_set, "remove": [e for k, e in current.items() if k not in mine],
                     "unchanged": len(mine) - len(to_set), "now": current}
    return out


def restore(session, saved: dict, codes, store, write: bool) -> dict:
    """79.19.39.3 addendum: the --restore run -- the plan (restore_plan, the graph read now: export) for the file's
    codes among codes; with write the plan applied (RESTORE_SET_QUERY, RESTORE_REMOVE_QUERY, in batches) and the graph read
    again: {code: {"set", "remove", "unchanged", "written", "removed", "left_set", "left_remove"}}."""
    mine = [c for c in (saved.get("entries") or {}) if c in codes]
    plan = restore_plan(saved, export(session, mine, store))
    report = {code: {**p, "written": 0, "removed": 0} for code, p in plan.items()}
    for code in [c for c in mine if c not in plan]:
        report[code] = {"set": [], "remove": [], "unchanged": 0, "now": {}, "written": 0, "removed": 0,
                        "no_document": True}
    if not write:
        return report
    for code, p in plan.items():
        items = [{"doc": e["doc"], "name": e["name"], "facts": e.get("proc_facts"), "version": e.get("proc_version")}
                 for e in p["set"]]
        for i in range(0, len(items), BATCH):
            report[code]["written"] += session.run(RESTORE_SET_QUERY, items=items[i:i + BATCH]).single()["n"]
        gone = [{"doc": e["doc"], "name": e["name"]} for e in p["remove"]]
        for i in range(0, len(gone), BATCH):
            report[code]["removed"] += session.run(RESTORE_REMOVE_QUERY, items=gone[i:i + BATCH]).single()["n"]
    after = restore_plan(saved, export(session, list(plan), store))
    for code, p in after.items():
        report[code]["left_set"], report[code]["left_remove"] = len(p["set"]), len(p["remove"])
    return report


def restore_lines(report: dict, write: bool, examples: int = 5) -> list:
    """The --restore report: per code what is (or was) put back, removed, unchanged; a few examples (the pena now and
    in the file); with --write the counts written and what is left."""
    out = []
    for code, r in report.items():
        if r.get("no_document"):
            out.append(f"## {code}: no document of the code in the graph -- nothing to restore")
            continue
        head = "restored" if write else "to restore"
        out.append(f"## {code}: {len(r['set'])} entries {head}, {len(r['remove'])} "
                   f"{'removed' if write else 'to remove'} (written after the export), {r['unchanged']} unchanged")
        for e in r["set"][:examples]:
            now = (r.get("now") or {}).get((e.get("doc"), e.get("name"))) or {}
            out.append(f"- art. {e.get('number')} {code} ({e.get('name')}): pena now "
                       f"{_cut(_pena(now.get('proc_facts')), 120)} -> {_cut(_pena(e.get('proc_facts')), 120)}")
        for e in r["remove"][:examples]:
            out.append(f"- art. {e.get('number')} {code} ({e.get('name')}): entry removed")
        if write:
            out.append(f"written {r['written']}, removed {r['removed']}; left after: {r.get('left_set')} to restore, "
                       f"{r.get('left_remove')} to remove")
        out.append("")
    return out


def _pena(facts_text):
    try:
        return (json.loads(facts_text or "{}") or {}).get("pena")
    except (TypeError, ValueError):
        return None


def _field(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _cut(value, n: int = 240) -> str:
    text = _field(value)
    return text if len(text) <= n else text[:n] + "…"


COURT_FIELD = "competenza"


def court_rule(number: str, facts: dict) -> str:
    """79.19.40 (the --report): in one line, the rule of procedural_facts.competenza that gives the article's court
    from the facts a --write would store -- read again from their pena, in the function's own order (art. 5 c.p.p.,
    the giudice di pace's list, the pena's maximum). Read only: nothing computed here is stored."""
    from src.rag import procedural_facts as P
    number = str(number or "")
    _, max_years, ergastolo = P.pena(str((facts or {}).get("pena") or ""))
    norm = " ".join(number.lower().split()).replace(" ", "-")
    base = (re.match(r"\d+", norm) or [""])[0] if norm else ""
    top = "ergastolo" if ergastolo else ("nessuna pena detentiva letta" if max_years is None else
                                         f"massimo {max_years:g} anni")
    if P.assise(number, max_years, ergastolo):
        if base in P.ASSISE_ARTICLES and norm == base:
            return "art. 5 c.p.p.: articolo elencato (579, 580, 584, 600, 601, 602), qualunque pena"
        if ergastolo or (max_years is not None and max_years >= 24):
            return f"art. 5 c.p.p., lett. a): ergastolo o massimo di 24 anni o più ({top})"
        return f"art. 5 c.p.p., lett. d): delitto contro la personalità dello Stato (artt. 241-313) con {top} (10 o più)"
    if norm in P.PEACE_JUDGE:
        return "giudice di pace: l'articolo è nell'elenco dell'art. 4 d.lgs. 274/2000"
    if max_years is None:
        return f"nessuna competenza: {top}"
    if max_years > 10:
        return f"art. 33-bis c.p.p.: {top}, oltre 10 anni -> collegiale"
    return f"art. 33-ter c.p.p.: {top}, non oltre 10 anni -> monocratico"


def summarise(entries: list) -> dict:
    """79.19.40 (the --report): {field: [{old, new, articles, nodes, rules?}]} -- the changed entries grouped by field
    and by (old -> new), each group listing its articles once (the «N» and «N.0.0» nodes of one article are one
    article; «nodes» counts them), the groups with most articles first; a court group with the rule that produced the
    new value («rules»: more than one when the same pair comes by different rules, each with its articles)."""
    groups = {}
    for e in entries:
        for f, change in (e.get("changes") or {}).items():
            g = groups.setdefault(f, {}).setdefault((change["old"], change["new"]),
                                                    {"old": change["old"], "new": change["new"], "articles": [],
                                                     "nodes": 0, "rules": {}})
            g["nodes"] += 1
            if e["article"] not in g["articles"]:
                g["articles"].append(e["article"])
                if e.get("court_rule") and f == COURT_FIELD:
                    g["rules"].setdefault(e["court_rule"], []).append(e["article"])
    out = {}
    for f, by_pair in groups.items():
        rows = sorted(by_pair.values(), key=lambda g: (-len(g["articles"]), g["old"], g["new"]))
        for g in rows:
            if not g["rules"]:
                g.pop("rules")
        out[f] = rows
    return dict(sorted(out.items(), key=lambda kv: (-sum(len(g["articles"]) for g in kv[1]), kv[0])))


def diff(exported: dict, computed: dict, examples: int = 3) -> dict:
    """79.19.39.3 addendum (row 198): the export's entries against the items a --write would store ({code: [{doc, num,
    facts (JSON text), version}]}), matched by (document, article number) as WRITE_QUERY matches them -- {code:
    {"compared", "changed", "unchanged", "new" (computed, nothing stored), "not_recomputed" (stored, nothing computed: a
    --write leaves them), "fields": {field: {"count", "examples": [{article, doc, old, new}]}}, "entries": [{article,
    doc, name, fields}]}}; proc_version is a field (the stored version against the one a --write stores). An export
    entry whose proc_facts is no JSON counts every computed field as changed. 79.19.40: every changed entry carries
    «changes» {field: {old, new}} whole (never cut, every entry -- not the examples only) and, when its court changes,
    «court_rule» (court_rule); «summary» (summarise) groups them by field and by (old -> new)."""
    out = {}
    for code, items in computed.items():
        stored = {}
        for e in (exported.get("entries") or {}).get(code) or []:
            stored.setdefault((e.get("doc"), str(e.get("number") or "")), []).append(e)
        rep = {"compared": 0, "changed": 0, "unchanged": 0, "new": 0, "not_recomputed": 0, "fields": {}, "entries": []}
        if code not in (exported.get("entries") or {}):
            rep["not_in_export"] = True
        seen = set()
        for it in items:
            key = (it["doc"], str(it["num"]))
            seen.add(key)
            if key not in stored:
                rep["new"] += 1
                continue
            new = json.loads(it["facts"])
            for e in stored[key]:
                rep["compared"] += 1
                try:
                    old = json.loads(e.get("proc_facts") or "{}")
                except (TypeError, ValueError):
                    old = {}
                old = old if isinstance(old, dict) else {}
                fields = [f for f in sorted(set(old) | set(new)) if _field(old.get(f)) != _field(new.get(f))]
                if e.get("proc_version") != it.get("version"):
                    fields.append("proc_version")
                if not fields:
                    rep["unchanged"] += 1
                    continue
                rep["changed"] += 1
                article = f"{it['num']} {code}"
                changes = {f: {"old": _field(e.get("proc_version") if f == "proc_version" else old.get(f)),
                               "new": _field(it.get("version") if f == "proc_version" else new.get(f))} for f in fields}
                entry = {"article": article, "doc": it["doc"], "name": e.get("name"), "fields": fields,
                         "changes": changes}
                if COURT_FIELD in fields:
                    try:
                        entry["court_rule"] = court_rule(str(it["num"]), new)
                    except Exception as exc:        # noqa: BLE001 -- the report without the rule's line
                        entry["court_rule"] = f"(regola non letta: {type(exc).__name__})"
                rep["entries"].append(entry)
                for f in fields:
                    slot = rep["fields"].setdefault(f, {"count": 0, "examples": []})
                    slot["count"] += 1
                    if len(slot["examples"]) < examples:
                        was, now = (e.get("proc_version"), it.get("version")) if f == "proc_version" else \
                            (old.get(f), new.get(f))
                        slot["examples"].append({"article": article, "doc": it["doc"], "old": _cut(was),
                                                 "new": _cut(now)})
        rep["not_recomputed"] = sum(len(v) for k, v in stored.items() if k not in seen)
        rep["fields"] = dict(sorted(rep["fields"].items(), key=lambda kv: (-kv[1]["count"], kv[0])))
        rep["summary"] = summarise(rep["entries"])
        out[code] = rep
    return out


def _short(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[:n] + "…"


def diff_lines(report: dict) -> list:
    """The --diff report as Markdown: per code the counts, then per field how many entries change and the examples."""
    out = []
    for code, rep in report.items():
        out.append(f"## {code}: {rep['compared']} entries compared, {rep['changed']} change, {rep['unchanged']} "
                   f"unchanged; {rep['new']} computed with nothing stored, {rep['not_recomputed']} stored and not "
                   f"recomputed"
                   + (" (the code is not in the export)" if rep.get("not_in_export") else ""))
        if rep["fields"]:
            out += ["", "| field | entries changed |", "|---|---|"]
            out += [f"| {f} | {v['count']} |" for f, v in rep["fields"].items()]
            for f, v in rep["fields"].items():
                out += ["", f"### {f}"]
                out += [f"- art. {x['article']} ({x['doc']}): {x['old']} → {x['new']}" for x in v["examples"]]
        if rep.get("summary"):      # 79.19.40: every change, grouped by field and by (old -> new)
            out += ["", "### Every change, by field and by old → new"]
            for f, groups in rep["summary"].items():
                out += ["", f"#### {f}: {sum(len(g['articles']) for g in groups)} articles in {len(groups)} groups"]
                for g in groups:
                    out.append(f"- {_short(g['old'])} → {_short(g['new'])}: {len(g['articles'])} articles "
                               f"({g['nodes']} nodes): {', '.join(g['articles'])}")
                    for rule, arts in (g.get("rules") or {}).items():
                        out.append(f"  - regola: {rule}" + ("" if len(g["rules"]) == 1 else f" ({', '.join(arts)})"))
        out.append("")
    return out


def import_notes(path: str, write: bool, kind: str = "notes") -> dict:
    """v72: the file's notes onto their Section nodes (article_notes.WRITE_QUERY); the counts, each article not found.
    v78: kind «pronunce» -- the lawyer's pronunce di riferimento (landmark_rulings), the same way."""
    import neo4j
    from src.rag import article_notes, article_text, defensive_generation as dg, landmark_rulings
    from src.rag.main import NEO4J_DATABASE, driver
    module = landmark_rulings if kind == "pronunce" else article_notes
    notes = module.parse(Path(path).read_text(encoding="utf-8"))
    report = {"notes": len(notes), "written": 0, "missing": [], "codes": {}}
    mode = neo4j.WRITE_ACCESS if write else neo4j.READ_ACCESS
    with driver.session(database=NEO4J_DATABASE, default_access_mode=mode) as session:
        store = article_text.ArticleStore()
        for code, items in module.store_items(notes).items():
            prefix = dg._CODE_PREFIXES.get(code)
            if not prefix:
                report["missing"] += [f"{n} {code} (no document prefix)" for n, _ in items]
                continue
            docs = store.prefix_docs(session, [prefix])[prefix]
            have = {(r["doc"], article_text.article_number(r["name"])) for r in session.run(ARTICLES_QUERY, docs=docs).data()}
            rows = []
            for number, note in items:
                found = [d for d, n in have if n == number]
                if not found:
                    report["missing"].append(f"{number} {code}")
                    continue
                rows += [{"doc": d, "num": number, "note": note} for d in found]
                print(f"art. {number} {code}: {note[:160]}")
            report["codes"][code] = len(rows)
            if write and rows:
                report["written"] += session.run(module.WRITE_QUERY, items=rows).single()["n"]
    print(json.dumps(report, ensure_ascii=False))
    return report


def text_lines(row: dict, where: str) -> list:
    """v67: --text -- how the article's text was split (comma_material: «lines», «numbered», «sentences») and each comma
    as procedural_facts reads it (rule_quote.row_commi, a «1-bis» comma its own), whole, so a form that reads nothing
    can be seen against the graph's own wording."""
    from src.rag import comma_material, procedural_facts, rule_quote
    s = row.get("s") or {}
    how = row.get(comma_material.FROM_KEY) or comma_material.article_parts(
        rule_quote.clean_text(s.get("plain_text") or s.get("abstract") or ""))[1]
    commi = rule_quote.row_commi(row, suffixed=True)
    out = [f"  {where} | testo: {len(commi)} commi ({how})"]
    out += [f"  {where} | {procedural_facts._label(k)} | «{text}»" for k, text in commi]
    return out


def shown(spec: str, code: str) -> set:
    """v65: the article numbers --show asks for in code: a bare «N» in every code, «N code» in its own."""
    from src.rag.plan_then_write import _code_key
    out = set()
    for item in (x.strip() for x in (spec or "").split(",") if x.strip()):
        number, _, own = item.partition(" ")
        if not own or _code_key(own.strip()) == _code_key(code):
            out.add(number.strip())
    return out


if __name__ == "__main__":
    main()
