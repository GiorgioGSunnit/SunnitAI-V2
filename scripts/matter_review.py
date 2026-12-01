"""Flav's review of the matter map applied (1 Dec 2026): data/matter_review.json (the global rules G1-G6 and per matter
its decision and edits) into data/matter_map.json -- per matter «review» (approved | rework | hold), «review_note», and
for an approved one «approved»: its entry articles, rite (rito + articles), family and statutes, each article checked on
the graph (G3). Nothing reaches the pipeline here: scripts/matter_register.py --apply writes the approved matters'
register and rito_procedure.json entries.

An approved matter's entry articles: the review's «set» exactly; else the mined ones after G1 (no Cost. article but the
ones «keep_cost» names) and G2 (no document of «G2_documents» outside the matters it lists), «only_docs» kept,
«drop_docs» and «drop» out, «add» in. Its rite: the review's «rite» exactly (its «rito», else the one most of them
belong to, else the area's); else the mined articles less «rite_drop», of the review's «rito» when it names one, of
the area's when the mined rite was flagged ⚠ (G5), else as mined. A procedure law's article (c.p.c., c.p.p., c.p.a., the
riti semplificati, the giudice di pace penale) listed among the entry articles goes to the rite.

G3: --articles writes every approved (document, number); scripts/matter_review.py --check (on the server, read-only)
reads them on the graph -- the article's Sections (N, N.0.0, N.k…), whether one has text, its titolo_articolo, its
generated title, the text's first line; --checked applies it: an article with no Section or no text is left out and
listed («missing»), the heading is the rubrica, else the text's first line where it reads as one, else the generated
title marked †.

  python scripts/matter_review.py --articles out.json                        (no graph)
  run.sh scripts/matter_review.py --check in.json --out checked.json         (graph, read-only)
  python scripts/matter_review.py --checked checked.json [--md docs/matter_map_approved.md]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matter_map as MM  # noqa: E402

REVIEW = os.path.join(ROOT, "data", "matter_review.json")
MAP = os.path.join(ROOT, "data", "matter_map.json")
TAXONOMY = os.path.join(ROOT, "data", "matter_taxonomy.json")
COST = "Cost."
FIRST_LINE_WORDS = 14       # a text's first line reads as its rubrica: this many words at most, no comma number, no stop


# --- the article lists ----------------------------------------------------------------------------------------------

def _suffix_range(base: str, first: str, last: str) -> List[str]:
    from src.rag.article_suffix import _ORDER, canonical_suffix
    a, b = _ORDER.index(canonical_suffix(first)), _ORDER.index(canonical_suffix(last))
    return [f"{base}-{s}" for s in _ORDER[a:b + 1]]


def numbers(token: str) -> List[str]:
    """«1453» -> [1453]; «1-8» -> 1..8; «464-bis..novies» -> 464-bis, -ter … -novies; «648-ter.1» as written."""
    from src.rag.article_suffix import normalize_number
    m = re.fullmatch(r"(\d+)-(\d+)", token)
    if m:
        return [str(n) for n in range(int(m.group(1)), int(m.group(2)) + 1)]
    m = re.fullmatch(r"(\d+)-([a-z]+)\.\.([a-z]+)", token)
    if m:
        return _suffix_range(m.group(1), m.group(2), m.group(3))
    if "." in token:
        return [token]
    return [normalize_number(token)]


def parse(groups: Iterable[str], docs: Dict[str, str]) -> List[Tuple[str, str]]:
    """[(document name, number)] of «ALIAS n n-m n-bis..novies» groups, in order, each once."""
    out: List[Tuple[str, str]] = []
    for group in groups or []:
        alias, *tokens = group.split()
        if alias not in docs:
            raise ValueError(f"unknown document alias «{alias}» in «{group}»")
        for token in tokens:
            out += [(docs[alias], n) for n in numbers(token)]
    return list(dict.fromkeys(out))


def label_of(doc: str, number: str, docs: Dict[str, str]) -> str:
    return f"{number} {COST}" if doc == docs.get(COST) else MM.label(number, doc)


def _procedure_doc(doc: str) -> bool:
    law = MM.law_of(doc)
    return MM.is_procedure(law["law"]) or MM.is_procedure(law["law_id"])


# --- one matter -----------------------------------------------------------------------------------------------------

def _mined_entries(matter: Dict[str, Any], docs: Dict[str, str]) -> List[Tuple[str, str]]:
    """The map's entry articles as (document name, number): a rulings entry by its code's document."""
    by_code = {MM.sigla(name): name for name in docs.values()}
    by_code[COST] = docs.get(COST, COST)
    out = []
    for e in matter.get("entry_articles") or []:
        number, _, code = e["label"].partition(" ")
        out.append((e.get("document") or by_code.get(code, code), number))
    return out


def approve(matter: Dict[str, Any], rev: Dict[str, Any], glob: Dict[str, Any], docs: Dict[str, str],
            area: Dict[str, Any]) -> Dict[str, Any]:
    """The approved line of one matter (see the module's doc): {entry_articles, rite, family, statutes, notes}, each
    article {label, document, number}."""
    alias_of = {v: k for k, v in docs.items()}
    if "set" in rev:
        entries = parse(rev["set"], docs)
    else:
        entries = _mined_entries(matter, docs)
        keep_cost = set((glob.get("keep_cost") or {}).get(matter["id"]) or [])
        entries = [(d, n) for d, n in entries if d != docs.get(COST) or n in keep_cost]                         # G1
        g2 = glob.get("G2_documents") or {}
        entries = [(d, n) for d, n in entries if d not in g2 or matter["id"] in g2[d]]                          # G2
        if "only_docs" in rev:
            entries = [(d, n) for d, n in entries if alias_of.get(d) in set(rev["only_docs"])]
        entries = [(d, n) for d, n in entries if alias_of.get(d) not in set(rev.get("drop_docs") or [])]
        dropped = set(parse(rev.get("drop") or [], docs))
        entries = [x for x in entries if x not in dropped] + [x for x in parse(rev.get("add") or [], docs) if x not in entries]
    rite_in = [x for x in entries if _procedure_doc(x[0])]                 # a procedure article listed: the rite's
    entries = [x for x in entries if x not in rite_in]

    mined = matter.get("rite") or {}
    area_rito = area.get("rito") or ""
    if "rite" in rev:
        rite = parse(rev["rite"], docs) + [x for x in rite_in if x not in parse(rev["rite"], docs)]
        ritos = Counter(MM.rito_of(n, MM.sigla(d), MM.law_of(d)["law_id"]) for d, n in rite)
        rito = rev.get("rito") or (ritos.most_common(1)[0][0] if ritos else "") or area_rito
    else:
        rito = rev.get("rito") or (area_rito if mined.get("area_rito") else mined.get("rito") or area_rito)
        forced = bool(rev.get("rito")) or bool(mined.get("area_rito"))
        by_code = {MM.sigla(name): name for name in docs.values()}
        rite = []
        for a in mined.get("articles") or []:
            number, _, code = a["label"].partition(" ")
            if forced and a.get("rito") and a["rito"] != rito:
                continue
            rite.append((by_code.get(code) or a.get("document") or code, number))
        rite += [x for x in rite_in if x not in rite]
        out_rite = set(parse(rev.get("rite_drop") or [], docs))
        rite = [x for x in rite if x not in out_rite]

    family = rev.get("family") or ""
    how = "the review"
    if not family:
        mined_family = (matter.get("family") or {}).get("value") or ""
        fams = Counter()
        for d, _ in entries:
            law = MM.law_of(d)
            fams[area.get("family") if law["family"] in ("codice", "modulo", "") else law["family"]] += 1
        family, how = mined_family, "the map"
        if mined_family not in fams and fams:
            family, how = fams.most_common(1)[0][0], "the approved articles' documents"
    statutes = []
    for d in dict.fromkeys(d for d, _ in entries + rite):
        statutes.append({"document": d, **MM.law_of(d), "articles": sum(1 for x, _ in entries + rite if x == d)})
    art = lambda d, n: {"label": label_of(d, n, docs), "document": d, "number": n}        # noqa: E731
    return {"entry_articles": [art(d, n) for d, n in entries],
            "rite": {"rito": rito, "articles": [{**art(d, n), "rito": MM.rito_of(n, MM.sigla(d), MM.law_of(d)["law_id"])}
                                                for d, n in rite]},
            "family": {"value": family, "from": how}, "statutes": statutes,
            "notes": [rev["note"]] if rev.get("note") else []}


def apply_review(data: Dict[str, Any], review: Dict[str, Any], taxonomy: Dict[str, Any]) -> Dict[str, Any]:
    """In place: every matter's «review» and «review_note»; «approved» for the approved ones, «target» (parsed, not
    applied) for a rework one. Returns {decision: count}."""
    docs, glob, areas = review["docs"], review.get("global") or {}, taxonomy["areas"]
    counts: Counter = Counter()
    for m in data["matters"]:
        rev = review["matters"][m["id"]]
        m["review"] = rev["decision"]
        m["review_note"] = rev.get("note") or ""
        m.pop("approved", None)
        m.pop("target", None)
        if rev["decision"] == "approved":
            m["approved"] = approve(m, rev, glob, docs, areas[m["area"]])
        elif rev.get("target"):
            m["target"] = [label_of(d, n, docs) for d, n in parse([g for g in rev["target"] if g.split()[0] in docs], docs)]
            m["target_unparsed"] = [g for g in rev["target"] if g.split()[0] not in docs]
        counts[rev["decision"]] += 1
    data["reviewed"] = {"date": review.get("reviewed"), "rules": {k: v for k, v in glob.items() if k.startswith("G")
                                                                  and isinstance(v, str)},
                        "retire": glob.get("retire") or {}}
    return dict(counts)


# --- G3: the articles on the graph ----------------------------------------------------------------------------------

def approved_articles(data: Dict[str, Any]) -> List[Tuple[str, str]]:
    out = []
    for m in data["matters"]:
        a = m.get("approved") or {}
        out += [(x["document"], x["number"]) for x in (a.get("entry_articles") or []) + ((a.get("rite") or {}).get("articles") or [])]
    return sorted(set(out))


CHECK_QUERY = ("UNWIND $items AS it MATCH (d:Document {name: it.doc})-[:CONTAINS]->(s:Section) "
               "WHERE s.name = it.num OR s.name STARTS WITH it.num + '.' OR s.name STARTS WITH it.num + '_' "
               "RETURN it.doc AS doc, it.num AS num, s.name AS name, s.titolo_articolo AS rubrica, s.title AS title, "
               "s.plain_text AS text")


def check(session, items: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
    """{"doc\\tnumber": {sections, text (the article's chosen text, cut), rubrica, title, first_line}} on the graph."""
    from src.rag import article_text
    rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for i in range(0, len(items), 500):
        chunk = [{"doc": d, "num": n} for d, n in items[i:i + 500]]
        for r in session.run(CHECK_QUERY, items=chunk).data():
            rows[(r["doc"], r["num"])].append(r)
    out = {}
    for d, n in items:
        secs = rows.get((d, n)) or []
        texts = {r["name"]: r.get("text") or "" for r in secs}
        canon = next((r for r in secs if r["name"] in (f"{n}.0.0", n)), secs[0] if secs else {})
        chosen = article_text.choose_text(n, texts, {k: "" for k in texts}, {}, canon.get("rubrica") or "") if secs else ""
        first = ((canon.get("text") or "").strip().splitlines() or [""])[0].strip()
        out[f"{d}\t{n}"] = {"sections": len(secs), "text": chosen[:300], "rubrica": canon.get("rubrica") or "",
                            "title": canon.get("title") or "", "first_line": first[:200],
                            "abrogated": article_text.is_abrogated(chosen) if chosen else False}
    return out


def _first_line_rubrica(line: str) -> str:
    words = line.split()
    if not words or len(words) > FIRST_LINE_WORDS or re.match(r"^\(?\d+[.)]", line) or line.rstrip().endswith((".", ";", ":", ",")):
        return ""
    return line.strip()


def apply_checked(data: Dict[str, Any], checked: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """In place: each approved article gets its heading (rubrica | first_line | title †) and «abrogated»; one with no
    Section or no text goes to the matter's approved «missing». Returns {"missing": n, "abrogated": n, "headings": {}}."""
    stats = {"missing": 0, "abrogated": 0, "headings": Counter()}
    for m in data["matters"]:
        a = m.get("approved")
        if not a:
            continue
        a["missing"] = []
        for field in ("entry_articles", "rite"):
            arts = a[field] if field == "entry_articles" else a["rite"]["articles"]
            kept = []
            for x in arts:
                c = checked.get(f"{x['document']}\t{x['number']}")
                if c is None or not c["sections"] or not c["text"].strip():
                    a["missing"].append(x["label"])
                    stats["missing"] += 1
                    continue
                if c["rubrica"]:
                    x["rubrica"], x["heading"] = c["rubrica"], "rubrica"
                elif _first_line_rubrica(c["first_line"]):
                    x["rubrica"], x["heading"] = _first_line_rubrica(c["first_line"]), "first_line"
                else:
                    x["rubrica"], x["heading"] = c["title"], "title"
                stats["headings"][x["heading"]] += 1
                if c["abrogated"]:
                    x["abrogated"] = True
                    stats["abrogated"] += 1
                kept.append(x)
            if field == "entry_articles":
                a["entry_articles"] = kept
            else:
                a["rite"]["articles"] = kept
    stats["headings"] = dict(stats["headings"])
    return stats


# --- the approved table ---------------------------------------------------------------------------------------------

def approved_table(data: Dict[str, Any]) -> str:
    def cell(x):
        return " ".join(str(x or "").split()).replace("|", "\\|")

    def art(x):
        h = x.get("rubrica") or ""
        mark = "†" if x.get("heading") == "title" else ""
        return f"{x['label']}" + (f" «{h}»{mark}" if h else "") + (" (abrogato)" if x.get("abrogated") else "")
    rv = data.get("reviewed") or {}
    lines = [f"# Matter map — approved ({sum(1 for m in data['matters'] if m.get('review') == 'approved')} of "
             f"{len(data['matters'])} matters)", "",
             f"Flav's review of {rv.get('date', '')} applied by `scripts/matter_review.py` from `data/matter_review.json`; "
             "every article checked on the graph (G3). † a heading the ingest generated; «missing»: listed in the review "
             "but no Section with text on the graph. Documents to retire (G6, flagged, not deleted): "
             + "; ".join(f"{k} → {v}" for k, v in (rv.get("retire") or {}).items()) + ".", "",
             "| # | matter | review | family | entry articles | rite | missing | note |", "|---|---|---|---|---|---|---|---|"]
    for i, m in enumerate(data["matters"], 1):
        a = m.get("approved") or {}
        rite = a.get("rite") or {}
        lines.append(f"| {i} | {cell(m['matter'])} | {m.get('review', '')} | {cell((a.get('family') or {}).get('value', ''))} | "
                     f"{cell('; '.join(art(x) for x in a.get('entry_articles') or []) or ('target: ' + ', '.join(m.get('target') or []) if m.get('target') else '—'))} | "
                     f"{cell((rite.get('rito') or '') + (': ' + '; '.join(art(x) for x in rite.get('articles') or []) if rite.get('articles') else ''))} | "
                     f"{cell(', '.join(a.get('missing') or []) or '—')} | {cell(m.get('review_note'))} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--review", default=REVIEW)
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--taxonomy", default=TAXONOMY)
    ap.add_argument("--articles", help="write the approved (document, number) list (json) for --check")
    ap.add_argument("--check", help="(graph) read the articles of this list on the graph")
    ap.add_argument("--out", help="with --check: the result (json)")
    ap.add_argument("--checked", help="apply a --check result to the map")
    ap.add_argument("--md", help="the approved table (markdown)")
    args = ap.parse_args(argv)
    if args.check:
        import neo4j
        from src.rag.main import NEO4J_DATABASE, driver
        with open(args.check, encoding="utf-8") as f:
            items = [tuple(x) for x in json.load(f)]
        with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
            result = check(session, items)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print(f"{len(items)} articles read, {sum(1 for v in result.values() if not v['sections'])} without a Section")
        return 0
    with open(args.review, encoding="utf-8") as f:
        review = json.load(f)
    with open(args.map, encoding="utf-8") as f:
        data = json.load(f)
    with open(args.taxonomy, encoding="utf-8") as f:
        taxonomy = json.load(f)
    counts = apply_review(data, review, taxonomy)
    print(f"review: {counts}")
    if args.articles:
        with open(args.articles, "w", encoding="utf-8") as f:
            json.dump(approved_articles(data), f, ensure_ascii=False)
        print(f"{len(approved_articles(data))} approved articles -> {args.articles}")
    if args.checked:
        with open(args.checked, encoding="utf-8") as f:
            stats = apply_checked(data, json.load(f))
        print(f"checked: {stats}")
        with open(args.map, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
            f.write("\n")
        if args.md:
            with open(args.md, "w", encoding="utf-8") as f:
                f.write(approved_table(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
