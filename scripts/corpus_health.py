#!/usr/bin/env python3
"""79.19.40.7 (item 5): the corpus' health -- READ-ONLY (a READ session, MATCH / RETURN only), one command, one report.

  1. per primary law (Document or LEGAL_DOC, document_type 'primary'): its sections (CONTAINS, and the never-relabelled
     DOCUMENT_SECTION nodes of its hash no CONTAINS reaches), how many are labelled Section, how many carry the
     embedding (embedding_config.VECTOR_PROPERTY), how many are labelled PrimarySection (79.19.40.9: the label of the
     primary index, primary_section_embeddings_v2, that the fusion's article searches ask first and the frame's and
     the follow-up's queries ask alone -- a section without it is invisible to that index); and the two primary
     vector indexes (PRIMARY_INDEXES): present, ONLINE, on which label and property;
  2. per primary law, from its section names (article_stats): the articles under a plain number («97»), the fragment
     sections («97_3», «114_9»), the article numbers with no plain section (only «N.0.0», «N.k.0» or «N_k»);
  3. the rulings (document_type 'interpretation'): with no CITES to any article, and linked before the linker fix
     (Document.cites_linked_at earlier than --fixed-at: default 06d5050's time, the «cod pen» list fix) or never;
  4. the articles data/matter_map.json (entry_articles, approved entry_articles, the rite's articles) and
     data/matter_floor.json (each matter's articles) name that the article lookup (article_text.article_rows, with
     79.19.40.7's fallback: «N.0.0», then the «N_k» pieces joined) cannot find.

  5. (79.19.40.11, item 4) the laws data/corpus_expected.json «currency» leaves with an empty text_as_of or status
     (scripts/law_currency.py derives them; a loading day alone is listed too); the primary documents that are no
     statute, by name (law_currency.statute_kind); each matter data/out_of_corpus_matters.json lists, with its primary
     laws loaded, and the matters that would be refused now (out_of_corpus.refused: forced, or no law loaded); with
     --readiness, each matter's readiness record (out_of_corpus.readiness: laws, completeness, sides, rite, time
     limits, map rows, rulings linked to its statutes) -- printed, and written to --readiness-out for --apply-readiness.

Exit code: 1 when a law has an unlabelled, an unembedded or a non-PrimarySection section, else 0 (2: the graph could
not be read). scripts/label_primary_sections.py puts the label on (dry run by default).

Usage, from /root/v38 (the test copy; its .env.v45 read in this process only, never printed):
    venv/bin/python scripts/corpus_health.py --env .env.v45
    venv/bin/python scripts/corpus_health.py --env .env.v45 --json /root/corpus_health.json --laws all

  --env FILE        an env file loaded first (dotenv; variables already exported win)
  --json PATH       the whole report as JSON too
  --laws issues|all the per-law table: the laws with something to report (default), or every law
  --fixed-at ISO    the linker fix's time (default FIXED_AT)
  --readiness       the matters' readiness records too (one more read-only count per matter)
  --completeness F  the BE completeness check's results (SunnitAI-BE scripts/check_article_completeness.py --json: a
                    list of {pdf, name, headings, sections, missing}), matched to a document by its file name
  --readiness-out F the records as JSON (no write to the graph, none to data/)
  --apply-readiness F  (no graph read) the records of F into data/out_of_corpus_matters.json «readiness»
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXED_AT = "2026-12-09T21:03:00+01:00"      # 06d5050 (79.19.40.6): «cod pen» without a full stop closes a list
ARTICLE = r"(?:[a-z]+\d*-)?\d+(?:-[a-z]+)?"    # «97», «2-bis», a second numbering's «prel-8», «all1-112»
_PLAIN_RE = re.compile(rf"^{ARTICLE}$", re.IGNORECASE)
_FRAGMENT_RE = re.compile(rf"^({ARTICLE})(?:_\d+)+$", re.IGNORECASE)
_ANY_RE = re.compile(rf"^({ARTICLE})(?:[._].*)?$", re.IGNORECASE)
MATTER_MAP = ROOT / "data" / "matter_map.json"
MATTER_FLOOR = ROOT / "data" / "matter_floor.json"
SHOW = 8                                       # names shown per list in the report


def article_stats(names: Iterable[str]) -> Dict[str, Any]:
    """From one law's section names: {"plain": the article numbers with a section of that exact name, "fragments":
    the «N_k» sections, "numbers": every article number a name carries, "no_plain": those with no plain section
    (sorted)}; counts, and the first no_plain / fragment names."""
    names = [str(n or "") for n in names]
    plain = {n for n in names if _PLAIN_RE.match(n)}
    fragments = [n for n in names if _FRAGMENT_RE.match(n)]
    numbers = {m.group(1) for n in names for m in [_ANY_RE.match(n)] if m}
    no_plain = sorted(numbers - plain, key=_number_key)
    return {"plain": len(plain), "fragments": len(fragments), "numbers": len(numbers), "no_plain": len(no_plain),
            "no_plain_first": no_plain[:SHOW], "fragments_first": sorted(fragments, key=_number_key)[:SHOW]}


def _number_key(name: str) -> list:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[._-]", name)]


def law_row(doc: Dict[str, Any], sections: Sequence[Dict[str, Any]], orphans: int = 0) -> Dict[str, Any]:
    """One law's row: its sections (CONTAINS, plus `orphans` never-relabelled DOCUMENT_SECTION nodes of its hash,
    neither labelled nor embedded), labelled, embedded, unlabelled, unembedded, primary (labelled PrimarySection) and
    not_primary, and article_stats."""
    total = len(sections) + orphans
    labelled = sum(1 for s in sections if s.get("labelled"))
    embedded = sum(1 for s in sections if s.get("embedded"))
    primary = sum(1 for s in sections if s.get("primary"))
    return {"name": doc.get("name") or doc.get("id"), "id": doc.get("id"), "label": doc.get("label") or "Document",
            "sections": total, "labelled": labelled, "embedded": embedded, "unlabelled": total - labelled,
            "unembedded": total - embedded, "primary": primary, "not_primary": total - primary, "orphans": orphans,
            **article_stats(s.get("name") for s in sections)}


def faulty(x: Dict[str, Any]) -> bool:
    """A law the exit code counts: an unlabelled, an unembedded or a non-PrimarySection section."""
    return bool(x["unlabelled"] or x["unembedded"] or x.get("not_primary"))


def matter_labels(matter_map: Dict[str, Any], matter_floor: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every article the two files name, once per label: {"label", "number", "code", "document", "from"}
    -- the document's name where the file gives one (matter_map's approved entries), else read from the label."""
    out: List[Dict[str, str]] = []
    seen: Dict[str, Dict[str, str]] = {}

    def add(label: str, source: str, document: str = "", number: str = ""):
        label = " ".join(str(label or "").split())
        num, _, code = label.partition(" ")
        number = str(number or num)
        if not number or not (code or document):
            return
        if label in seen:       # once per label; the document's name kept when any entry gives it
            if document and not seen[label]["document"]:
                seen[label]["document"] = document
            return
        seen[label] = {"label": label, "number": number, "code": code, "document": document, "from": source}
        out.append(seen[label])
    for m in (matter_map or {}).get("matters") or []:
        for e in m.get("entry_articles") or []:
            add(e.get("label"), f"matter_map {m.get('id')}")
        for e in ((m.get("approved") or {}).get("entry_articles") or []):
            add(e.get("label"), f"matter_map {m.get('id')} (approved)", e.get("document") or "", e.get("number") or "")
        for a in ((m.get("rite") or {}).get("articles") or []):
            add(a if isinstance(a, str) else (a or {}).get("label"), f"matter_map {m.get('id')} (rite)")
    matters = (matter_floor or {}).get("matters") or {}
    for key, m in (matters.items() if isinstance(matters, dict) else enumerate(matters)):
        for label in (m.get("articles") or {}):
            add(label, f"matter_floor {key}")
    return out


def report_text(laws: Sequence[Dict[str, Any]], rulings: Dict[str, Any], missing: Sequence[Dict[str, str]],
                checked: int, show: str = "issues", indexes: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    lines = [f"# Corpus health — {time.strftime('%Y-%m-%d %H:%M')}", ""]
    bad = [x for x in laws if faulty(x)]
    none_primary = [x for x in laws if x["sections"] and not x.get("primary")]
    lines.append(f"Primary laws: {len(laws)}; with unlabelled, unembedded or non-PrimarySection sections: {len(bad)}; "
                 f"with PrimarySection on no section: {len(none_primary)}.")
    for ix in indexes or ():
        lines.append(f"Index {ix['name']}: " + (f"{ix['state']}, label {ix['labels']}, property {ix['properties']}"
                                                if ix.get("present") else "NOT PRESENT"))
    lines += ["", "| law | sections | labelled | embedded | PrimarySection | plain articles | fragments (N_k) | numbers "
                  "with no plain section | first with no plain |", "|---|---|---|---|---|---|---|---|---|"]
    shown = laws if show == "all" else [x for x in laws if faulty(x) or x["fragments"] or x["no_plain"]]
    for x in sorted(shown, key=lambda r: (-(r["unlabelled"] + r["unembedded"] + r.get("not_primary", 0)),
                                          -r["no_plain"], str(r["name"]))):
        lines.append(f"| {x['name']} | {x['sections']} | {x['labelled']} | {x['embedded']} | {x.get('primary', 0)} | "
                     f"{x['plain']} | {x['fragments']} | {x['no_plain']} | {', '.join(x['no_plain_first'])} |")
    lines += ["", f"Rulings: {rulings.get('total', 0)}; with no link to any article: {rulings.get('no_link', 0)}; "
                  f"links last written before the linker fix ({rulings.get('fixed_at')}): "
                  f"{rulings.get('before_fix', 0)}; never linked (no cites_linked_at): {rulings.get('never', 0)}.", ""]
    lines.append(f"Articles named in matter_map.json / matter_floor.json: {checked}; not found by the lookup: "
                 f"{len(missing)}.")
    for m in missing:
        why = "no document by that name" if m.get("why") == "code" else "no article"
        lines.append(f"- {m['label']}" + (f" ({m['document']})" if m.get("document") else "") + f" — {why}; {m['from']}")
    return "\n".join(lines)


def currency_gaps(names: Sequence[str], currency: Dict[str, Any]) -> Dict[str, List[str]]:
    """79.19.40.11 (item 4): the statutes (law_currency.statute_kind empty) whose «currency» record has no text_as_of
    (with a loading day or not) or no status; the documents that are no statute {name: kind}."""
    from src.rag import law_currency as L
    statutes = [n for n in names if not L.statute_kind(n)]
    rec = {n: currency.get(" ".join(str(n).split())) or {} for n in statutes}
    return {"no_record": [n for n in statutes if not rec[n]],
            "no_text_as_of": [n for n in statutes if rec[n] and not rec[n].get("text_as_of") and not rec[n].get("loaded_on")],
            "loaded_on_only": [n for n in statutes if not rec[n].get("text_as_of") and rec[n].get("loaded_on")],
            "no_status": [n for n in statutes if rec[n] and not rec[n].get("status")],
            "not_vigente": [n for n in statutes if str(rec[n].get("status") or "vigente") != "vigente"],
            "not_statutes": {n: L.statute_kind(n) for n in names if L.statute_kind(n)}}


def matters_report(names: Sequence[str]) -> Dict[str, Any]:
    """Each listed matter's primary laws loaded, and the matters refused now (out_of_corpus.refused)."""
    from src.rag import out_of_corpus
    return {"laws": {m: out_of_corpus.laws_of(m, names) for m in out_of_corpus.matters()},
            "forced": out_of_corpus.forced(), "refused": out_of_corpus.refused(names)}


def _norm_pdf(name: Any) -> str:
    base = re.sub(r"(?:[\s._-]*pdf)+$", "", os.path.basename(str(name or "")), flags=re.I)   # «…-DEF pdf.pdf»
    return re.sub(r"[^0-9a-z]", "", base.lower())


def completeness_of(results: Sequence[Dict[str, Any]], files: Dict[str, str]) -> Dict[str, Optional[int]]:
    """{document name: the articles the BE check found with no section} for the documents whose file name one result
    is of; a document with none: None (not checked)."""
    by_pdf = {_norm_pdf(r.get("pdf")): r for r in results or [] if isinstance(r, dict)}
    out: Dict[str, Optional[int]] = {}
    for name, file_name in files.items():
        r = by_pdf.get(_norm_pdf(file_name))
        miss = (r or {}).get("missing")
        out[name] = None if r is None else (len(miss) if isinstance(miss, list) else int(miss or 0))
    return out


def readiness_records(names: Sequence[str], completeness: Dict[str, Optional[int]],
                      rulings: Dict[str, Optional[int]], date: str) -> Dict[str, Any]:
    from src.rag import out_of_corpus
    out = {}
    for m in out_of_corpus.matters():
        laws = out_of_corpus.laws_of(m, names) or []
        out[m] = out_of_corpus.readiness(m, laws, {n: completeness.get(n) for n in laws}, rulings.get(m), date)
    return out


def matters_text(gaps: Dict[str, Any], matters: Dict[str, Any], records: Optional[Dict[str, Any]] = None) -> str:
    lines = ["", f"Currency (data/corpus_expected.json «currency»): statutes with no record {len(gaps['no_record'])}, "
                 f"with no text_as_of nor loading day {len(gaps['no_text_as_of'])}, with the loading day only "
                 f"{len(gaps['loaded_on_only'])}, with no status {len(gaps['no_status'])}, not «vigente» "
                 f"{len(gaps['not_vigente'])}."]
    for key, title in (("no_record", "no record"), ("no_text_as_of", "no text_as_of"), ("no_status", "no status"),
                       ("not_vigente", "not «vigente»")):
        if gaps[key]:
            lines.append(f"- {title}: " + "; ".join(gaps[key]))
    lines += ["", f"Primary documents that are no statute: {len(gaps['not_statutes'])}."]
    lines += [f"- {n} ({k})" for n, k in sorted(gaps["not_statutes"].items())]
    lines += ["", "Matters (data/out_of_corpus_matters.json): forced refused: "
                  f"{', '.join(matters['forced']) or 'none'}; refused now: {', '.join(matters['refused']) or 'none'}."]
    for m, laws in matters["laws"].items():
        lines.append(f"- {m}: " + ("names not read" if laws is None else f"{len(laws)} primary laws loaded"
                                    + (": " + "; ".join(laws) if laws else " -- refused")))
    for m, rec in (records or {}).items():
        lines.append(f"  readiness {m}: {'READY' if rec['ready'] else 'missing ' + ', '.join(rec['missing'])}; "
                     f"completeness {rec['completeness']}; sides {rec['sides']}; rite {len(rec['rite'])} articles; "
                     f"time limits {rec['time_limits']} blocks; map rows {rec['map_rows']}; rulings {rec['rulings']}")
    return "\n".join(lines)


def apply_readiness(path: str, target: Optional[Path] = None) -> int:
    """The records of `path` (--readiness-out's file) into data/out_of_corpus_matters.json «readiness»."""
    from src.rag import out_of_corpus
    target = target or Path(out_of_corpus.DATA_FILE)
    got = json.loads(Path(path).read_text(encoding="utf-8"))
    data = json.loads(target.read_text(encoding="utf-8"))
    data["readiness"] = got.get("readiness") or got
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"readiness of {', '.join(data['readiness'])} -> {target}")
    return 0


def exit_code(laws: Sequence[Dict[str, Any]]) -> int:
    return 1 if any(faulty(x) for x in laws) else 0


# --- the reads ---------------------------------------------------------------------------------------------------------

LAWS_QUERY = ("MATCH (d) WHERE (d:Document OR d:LEGAL_DOC) AND d.document_type = 'primary' "
              "RETURN elementId(d) AS eid, d.id AS id, d.name AS name, d.hash AS hash, "
              "CASE WHEN d:Document THEN 'Document' ELSE 'LEGAL_DOC' END AS label ORDER BY name")
SECTIONS_QUERY = ("MATCH (d) WHERE elementId(d) = $eid MATCH (d)-[:CONTAINS]->(s) "
                  "RETURN s.name AS name, 'Section' IN labels(s) AS labelled, s[$prop] IS NOT NULL AS embedded, "
                  "'PrimarySection' IN labels(s) AS primary")
# 79.19.40.9: the primary Sections' vector indexes (defensive_generation._CASE_POOL_PRIMARY_INDEX is the first)
PRIMARY_INDEXES = ("primary_section_embeddings_v2", "primary_section_embeddings")
INDEXES_QUERY = ("SHOW INDEXES YIELD name, type, state, labelsOrTypes, properties WHERE name IN $names "
                 "RETURN name, type, state, labelsOrTypes, properties")
ORPHANS_QUERY = ("MATCH (x:DOCUMENT_SECTION) WHERE x.id STARTS WITH $prefix AND NOT x:Section "
                 "AND NOT ()-[:CONTAINS]->(x) RETURN count(x) AS n")
RULINGS_QUERY = ("MATCH (d:Document {document_type: 'interpretation'}) "
                 "RETURN count(d) AS total, "
                 "sum(CASE WHEN d.cites_linked_at IS NULL THEN 1 ELSE 0 END) AS never, "
                 "sum(CASE WHEN d.cites_linked_at < datetime($fixed) THEN 1 ELSE 0 END) AS before_fix")
NO_LINK_QUERY = ("MATCH (d:Document {document_type: 'interpretation'}) "
                 "WHERE NOT EXISTS { MATCH (d)-[:CONTAINS]->(:Section)-[:CITES]->() } RETURN count(d) AS n")


FILES_QUERY = ("MATCH (d:Document) WHERE d.document_type = 'primary' RETURN d.name AS name, d.file_name AS file_name")
# the rulings the linker stamped whose sections CITES an article of these laws (out_of_corpus.LINKED_QUERY's match)
MATTER_RULINGS_QUERY = (
    "MATCH (law:Document)-[:CONTAINS]->(t:Section) WHERE law.name IN $names "
    "MATCH (rs:Section)-[:CITES]->(t) MATCH (d:Document)-[:CONTAINS]->(rs) "
    "WHERE d.document_type = 'interpretation' AND d.cites_linked_at IS NOT NULL RETURN count(DISTINCT d) AS n")


def read_laws(session, prop: str) -> List[Dict[str, Any]]:
    out = []
    for doc in session.run(LAWS_QUERY).data():
        sections = session.run(SECTIONS_QUERY, eid=doc["eid"], prop=prop).data()
        orphans = session.run(ORPHANS_QUERY, prefix=f"DOCUMENT_SECTION::{doc['hash']}::").single()["n"] \
            if doc.get("hash") else 0
        out.append(law_row(doc, sections, orphans))
    return out


def read_indexes(session, names: Sequence[str] = PRIMARY_INDEXES) -> List[Dict[str, Any]]:
    """Each of `names`: {"name", "present", "state", "labels", "properties"} (SHOW INDEXES, read-only)."""
    found = {r["name"]: r for r in session.run(INDEXES_QUERY, names=list(names)).data()}
    return [{"name": n, "present": n in found, "state": (found.get(n) or {}).get("state"),
             "labels": (found.get(n) or {}).get("labelsOrTypes"), "properties": (found.get(n) or {}).get("properties")}
            for n in names]


def read_rulings(session, fixed_at: str) -> Dict[str, Any]:
    row = session.run(RULINGS_QUERY, fixed=fixed_at).single()
    return {"total": row["total"], "never": row["never"], "before_fix": row["before_fix"], "fixed_at": fixed_at,
            "no_link": session.run(NO_LINK_QUERY).single()["n"]}


DOCUMENTS_QUERY = ("MATCH (d:Document)-[:CONTAINS]->(:Section) WHERE d.document_type IN ['primary', 'special', 'ccnl'] "
                   "AND coalesce(d.visibility, 'public') = 'public' "
                   "RETURN DISTINCT d.id AS id, d.name AS name, coalesce(d.aliases, []) AS aliases")


def missing_labels(labels: Sequence[Dict[str, str]], found: Iterable[Tuple[str, str]], resolve) -> List[Dict[str, str]]:
    """The labels with no row: `found` the (number, document) pairs the lookup returned -- a document as
    defensive_generation._fetch_any marks it (the sigla «c.c.» for the six codes, else the resolved document's name);
    `resolve(label)` that document for a label, None when its code names no document (then missing, why «code»)."""
    found = set(found)
    out = []
    for x in labels:
        doc = resolve(x)
        if doc is None:
            out.append({**x, "why": "code"})
        elif (x["number"], doc) not in found:
            out.append({**x, "why": "article"})
    return out


def find_missing(session, labels: Sequence[Dict[str, str]], documents: Sequence[Dict[str, Any]]
                 ) -> List[Dict[str, str]]:
    """The labels the article lookup finds nothing for, read as the strategy reads a ref
    (defensive_generation._fetch_any: the six codes by sigla, any other law by issue_spotting.resolve_code over the
    public documents' names and aliases; article_text.article_rows with item 1's fallback); a label whose file gives
    the document's exact name, by that document."""
    from src.rag import article_text, defensive_generation as dg
    from src.rag.issue_spotting import resolve_code
    by_name = {d["name"]: d for d in documents}

    def resolve(x):
        if x.get("document") in by_name:
            return by_name[x["document"]]["name"]
        if x["code"] in dg._CODE_PREFIXES:
            return x["code"]
        doc = resolve_code(x["code"], list(documents)) if x["code"] else None
        return doc["name"] if doc else None

    def ref(x):
        return (x["number"], x["document"] if x.get("document") in by_name else x["code"])
    store = article_text.ArticleStore()
    rows = dg._fetch_any(session, list(documents), list(dict.fromkeys(ref(x) for x in labels)), store)
    return missing_labels(labels, (tuple(map(str, r["_article"])) for r in rows if r.get("_article")), resolve)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The corpus' health, read-only.")
    ap.add_argument("--env", help="an env file loaded first (dotenv; variables already exported win)")
    ap.add_argument("--json", help="the report as JSON too")
    ap.add_argument("--laws", choices=("issues", "all"), default="issues")
    ap.add_argument("--fixed-at", default=FIXED_AT)
    ap.add_argument("--readiness", action="store_true")
    ap.add_argument("--completeness")
    ap.add_argument("--readiness-out")
    ap.add_argument("--apply-readiness")
    args = ap.parse_args(argv)
    if args.apply_readiness:
        return apply_readiness(args.apply_readiness)
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    import neo4j
    from src.rag import embedding_config
    from src.rag.main import NEO4J_DATABASE, driver
    t0 = time.time()
    try:
        with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
            laws = read_laws(session, embedding_config.VECTOR_PROPERTY)
            indexes = read_indexes(session)
            rulings = read_rulings(session, args.fixed_at)
            documents = session.run(DOCUMENTS_QUERY).data()
            labels = matter_labels(json.loads(MATTER_MAP.read_text(encoding="utf-8")),
                                   json.loads(MATTER_FLOOR.read_text(encoding="utf-8")))
            missing = find_missing(session, labels, documents)
            files = {r["name"]: r["file_name"] for r in session.run(FILES_QUERY).data()}
            names = sorted(files)
            gaps = currency_gaps(names, (json.loads((ROOT / "data" / "corpus_expected.json").read_text(
                encoding="utf-8")).get("currency") or {}))
            matters = matters_report(names)
            records = None
            if args.readiness:
                results = json.loads(Path(args.completeness).read_text(encoding="utf-8")) if args.completeness else []
                completeness = completeness_of(results, files)
                rulings = {m: session.run(MATTER_RULINGS_QUERY, names=laws).single()["n"] if laws else 0
                           for m, laws in matters["laws"].items() if laws is not None}
                records = readiness_records(names, completeness, rulings, time.strftime("%Y-%m-%d"))
    except Exception as exc:        # noqa: BLE001 -- the report could not be read
        print(f"corpus_health: the graph could not be read: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(report_text(laws, rulings, missing, len(labels), args.laws, indexes))
    print(matters_text(gaps, matters, records))
    if records is not None and args.readiness_out:
        Path(args.readiness_out).write_text(json.dumps({"readiness": records}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(f"\n({time.time() - t0:.0f} s; embedding property {embedding_config.VECTOR_PROPERTY})")
    if args.json:
        Path(args.json).write_text(json.dumps({"laws": laws, "indexes": indexes, "rulings": rulings,
                                               "matter_articles": len(labels),
                                               "missing": missing, "currency": gaps, "matters": matters,
                                               "readiness": records}, ensure_ascii=False, indent=1), encoding="utf-8")
    return exit_code(laws)


if __name__ == "__main__":
    sys.exit(main())
