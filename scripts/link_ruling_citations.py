"""Link each ruling Section to the code articles it cites: (Section)-[:CITES]->(Section).

Step 2 of the ruling-cards plan. exp_ruling_links.py showed that nothing links a ruling
to the articles it applies. Section.references holds only the page ("Pg. 3", flatten.py),
so the citations come from each ruling Section's plain_text, read by
exp_ruling_links.cited_articles(): the app's citation patterns ("art. 56 c.p.",
"artt. 110 e 117 cod. pen.", "art. 41, secondo comma, c.p.", "art. 593 c.p.p."),
numbers normalised by article_suffix ("609 bis" -> "609-bis"). A number with no code
after it (often a special law's) is counted, not linked.

Each "N code" is resolved the way the app reads articles (_fetch_articles): a primary
Document whose name starts with the code's prefix ("Codice Penale"), and in it, for
each spelling of N (number_variants), the Section "N.0.0", else "N", else the first
"N.x". The link goes to the article, not to the comma a ruling names. Every code's
Section names are read once at the start, so resolving costs no query.

Dry run by default: how many rulings and citations resolve, the unresolved ones by
reason. --write MERGEs the edges (idempotent), --tx-edges per transaction, --pause
seconds between batches of --batch rulings. The edges carry created_by, so --undo
deletes exactly them. Since 29 Oct the code may also follow a list, an ordinal or a page
footer ("art. 606, comma 1, lett. b) ed e), cod. proc. pen."); the edges only that rule
finds carry rule "past_lists": the summary counts them, --undo --only-past-lists --write
deletes just them.

Incremental nights (6 Nov 2026, for the 35k batches): with --write every ruling read gets
Document.cites_linked_at = the pass's time, and --new-only reads only the rulings without
that stamp, so a night costs the new rulings, not the whole graph (45k = 17 min; 400k would
be 3 h). The first --write pass after this change stamps everything; --undo also clears the
stamps, so the next full pass re-links all. Rulings whose sections are not there yet are
not stamped and are read again the next night.

Run on be2 from the app folder, with exp_ruling_links.py next to this file:
    cd /opt/chatbot && venv/bin/python /tmp/link_ruling_citations.py            # dry run
    ... --write
    ... --write --new-only                                                   # the nightly line
    ... --undo --write
Only counts are printed, never ruling text. --out gets one JSON line per unresolved
citation (ruling id, section id, citation, reason).

9 Dec 2026, two read-only modes (nothing is written; --write is refused with them):
    ... --rulings "Cass. pen., Sez. 2, n. 1234/2025;snpen@s20@a2025@n01234@tS"   # or --rulings-file PATH
        for each ruling named (Document.name or file_name; ";" or one a line), the CITES edges a pass would add
        and the linker's edges it would remove (no longer read in the text): «+ section -> 646 c.p.» / «- ...»;
        edges another writer made are listed apart, never as removals.
    ... --count-lists
        over every ruling: how many hold a list of cited articles under one code («artt. 646 e 61, n. 11, cod
        pen.») with fewer CITES edges from that section than articles in the list, and of those how many a pass
        would now link (the article resolves in its code).

79.19.40.8 (B2, 9 Dec 2026), two more read-only counts (counts and citations only, never text):
    ... --count-sibling /tmp/ruling_citations_unresolved.jsonl
        of the unresolved citations of a pass's --out file: how many resolve in the sibling code (c.p. <-> c.p.p.,
        c.c. <-> c.p.c.), and how many of them the extractor no longer gives (it now reads the section's text again).
    ... --count-wrong-code --sample 200
        on every 200th ruling (by id, so the same sample every run): the linker's CITES edges whose (article, code)
        the extractor no longer gives while it gives the same number in the sibling code -- a link to the same
        number in the wrong code -- and the edges it no longer gives at all.
A full re-link is a --write pass without --new-only (every ruling read again; MERGE adds the edges the
extractor now finds and stamps all; nothing is removed). To also drop edges the extractor no longer finds:
--undo --write, then --write (the rulings have no edge in between).
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp_ruling_links import _PQM_RE, cited_articles, code_of_run, plural_run  # noqa: E402  (sets up sys.path and .env)

from src.rag.article_suffix import number_variants  # noqa: E402
from src.rag.defensive_generation import _ARTICLE_RUN_RE, _CODE_PREFIXES, _RUN_NUMBER_RE, _article_num  # noqa: E402

CREATED_BY = "link_ruling_citations"
# Edges only the 29 Oct rule finds (the code past a list, an ordinal or a page footer: exp_ruling_links.code_of_run)
# carry rule: PAST_LISTS, so the dry run counts them and --undo --only-past-lists removes just them.
PAST_LISTS = "past_lists"
STAMP = "cites_linked_at"   # Document property set by --write: this ruling's sections were read for citations


def ruling_query(new_only: bool, limit: int = 0) -> str:
    """The rulings a pass reads: every interpretation Document, or with new_only only those not yet stamped."""
    return ("MATCH (d:Document {document_type: 'interpretation'})"
            + (f" WHERE d.{STAMP} IS NULL" if new_only else "")
            + " RETURN d.id AS id ORDER BY id" + (" LIMIT $n" if limit else ""))
CODE_PREFIXES = {**_CODE_PREFIXES, "Cost.": "Costituzione"}


def section_edges(text: str, codes) -> list:
    """The edges a pass makes from one section's text: [(citation, target section id or None, how or the reason,
    past_lists)] -- past_lists True when only the 29 Oct rule finds the citation. No query (codes holds the names)."""
    before_lists = set(cited_articles(text, past_lists=False))
    out = []
    for citation in cited_articles(text):
        number, code = citation.split(" ", 1)
        target, how = codes.resolve(number, code)
        out.append((citation, target, how, citation not in before_lists))
    return out


def ruling_diff(sections: list, existing: list, codes) -> dict:
    """9 Dec 2026 (dry run for named rulings): sections [{"id", "name", "text"}] of one ruling; existing [{"section",
    "target", "article", "code", "created_by"}] its sections' CITES edges now. {"add": [(section name, citation,
    how)], "remove": [(section name, article code)] -- the linker's edges the text no longer gives, "other": the
    edges another writer made (never removed), "unresolved": [(section name, citation, reason)], "keep": n}."""
    names = {x["id"]: x.get("name") or x["id"] for x in sections}
    wanted = {}
    unresolved = []
    for x in sections:
        for citation, target, how, _ in section_edges(x.get("text") or "", codes):
            if target is None:
                unresolved.append((names[x["id"]], citation, how))
            else:
                wanted[(x["id"], target)] = (citation, how)
    have = {(e["section"], e["target"]): e for e in existing}
    out = {"add": [], "remove": [], "other": [], "unresolved": unresolved, "keep": 0}
    for key, (citation, how) in wanted.items():
        if key in have:
            out["keep"] += 1
        else:
            out["add"].append((names.get(key[0], key[0]), citation, how))
    for key, e in have.items():
        if key in wanted:
            continue
        item = (names.get(key[0], key[0]), f"{e.get('article')} {e.get('code')}")
        out["remove" if e.get("created_by") == CREATED_BY else "other"].append(item)
    return out


def list_runs(text: str) -> list:
    """9 Dec 2026: the lists of cited articles under one code in the text -- [(code, [numbers])] for each «artt.» run of
    two or more numbers the extractor gives a code (code_of_run, the 29 Oct rule included)."""
    text = _PQM_RE.sub(" ; ", text or "")
    out = []
    for m in _ARTICLE_RUN_RE.finditer(text):
        numbers = _RUN_NUMBER_RE.findall(m.group(1))
        if len(numbers) < 2:
            continue
        numbers, code = code_of_run(numbers, text[m.end():m.end() + 120], plural_run(m.group(0)))
        if code and len(numbers) >= 2:
            out.append((code, list(dict.fromkeys(_article_num(n) for n in numbers))))
    return out


def short_lists(text: str, links: list, codes=None) -> list:
    """9 Dec 2026: the lists of one section that have fewer CITES edges than articles -- [(code, numbers, missing,
    linkable)]: links [(article, code)] the section's edges now; missing the list's numbers with no edge; linkable
    those of them that resolve in their code (a pass would link them; codes None: not checked, [])."""
    have = {(str(a), str(c)) for a, c in links or [] if a and c}
    out = []
    for code, numbers in list_runs(text):
        missing = [n for n in numbers if (n, code) not in have]
        if missing:
            linkable = [n for n in missing if codes is not None and codes.resolve(n, code)[0] is not None]
            out.append((code, numbers, missing, linkable))
    return out


def bare_numbers(text: str) -> int:
    """How many article numbers the text cites with no code after them."""
    text = _PQM_RE.sub(" ; ", text or "")
    return sum(len(_RUN_NUMBER_RE.findall(m.group(1))) for m in _ARTICLE_RUN_RE.finditer(text)
               if not code_of_run([], text[m.end():m.end() + 120])[1])


class Codes:
    """Every code's Documents on be2 and their Section names, read once."""

    def __init__(self, session):
        self.docs = {}       # code -> [(doc id, doc name, {section name: section id})], most sections first
        for code, prefix in CODE_PREFIXES.items():
            found = []
            for r in session.run("MATCH (d:Document) WHERE d.document_type = 'primary' AND d.name STARTS WITH $p "
                                 "RETURN d.id AS id, d.name AS name", p=prefix):
                names = {}
                # Of two Sections with one name, the longer text: the app's tie-break
                # (_dedupe_sections) prefers the fuller one too.
                for s in session.run("MATCH (d:Document {id: $id})-[:CONTAINS]->(s:Section) "
                                     "RETURN s.id AS id, s.name AS name, size(coalesce(s.plain_text, '')) AS len "
                                     "ORDER BY len", id=r["id"]):
                    if s["name"]:
                        names[s["name"]] = s["id"]
                found.append((r["id"], r["name"], names))
            self.docs[code] = sorted(found, key=lambda d: -len(d[2]))

    def resolve(self, number: str, code: str):
        """(section id, how) or (None, reason)."""
        docs = self.docs.get(code)
        if not docs:
            return None, "code_not_on_be2"
        for _doc_id, _name, names in docs:
            for spelling in number_variants(number):
                if f"{spelling}.0.0" in names:
                    return names[f"{spelling}.0.0"], "article"
                if spelling in names:
                    return names[spelling], "article"
                parts = sorted(n for n in names if n.startswith(spelling + "."))
                if parts:
                    return names[parts[0]], "first_fragment"
        return None, "article_not_in_code"


# 79.19.40.8 (B2): the code a citation is filed under when the other code of the same pair was the one meant
SIBLING = {"c.p.": "c.p.p.", "c.p.p.": "c.p.", "c.c.": "c.p.c.", "c.p.c.": "c.c."}


def sibling_counts(rows: list, codes, texts=None) -> dict:
    """79.19.40.8 (B2): rows the --out file's lines ({"citation": "131-bis c.p.p.", "reason", "section"}); texts
    {section id: plain_text} or None. {"unresolved", "in_sibling", "pairs": Counter("c.p.p.->c.p."), "top": Counter of
    the citations that resolve in the sibling, "no_longer_given": of those the extractor no longer gives from the
    section's text (texts given), "now_sibling": of those it now gives under the sibling}."""
    out = {"unresolved": 0, "in_sibling": 0, "pairs": Counter(), "top": Counter(), "no_longer_given": 0,
           "now_sibling": 0}
    for row in rows:
        number, _, code = str(row.get("citation") or "").partition(" ")
        if not number or not code:
            continue
        out["unresolved"] += 1
        other = SIBLING.get(code)
        if not other or codes.resolve(number, other)[0] is None:
            continue
        out["in_sibling"] += 1
        out["pairs"][f"{code}->{other}"] += 1
        out["top"][row["citation"]] += 1
        if texts is not None and row.get("section") in texts:
            given = set(cited_articles(texts[row["section"]] or ""))
            if row["citation"] not in given:
                out["no_longer_given"] += 1
                if f"{number} {other}" in given:
                    out["now_sibling"] += 1
    return out


def wrong_code_edges(text: str, links: list) -> dict:
    """79.19.40.8 (B2): links [(article, code)] the linker's edges from one section now. {"wrong_code": [(article,
    code, sibling)] -- the extractor no longer gives (article, code) and gives (article, sibling); "gone": [(article,
    code)] -- it gives neither}."""
    given = {tuple(c.split(" ", 1)) for c in cited_articles(text or "")}
    out = {"wrong_code": [], "gone": []}
    for article, code in dict.fromkeys((str(a), str(c)) for a, c in links or [] if a and c):
        if (article, code) in given:
            continue
        other = SIBLING.get(code)
        if other and (article, other) in given:
            out["wrong_code"].append((article, code, other))
        else:
            out["gone"].append((article, code))
    return out


def sample_ids(ids: list, every: int) -> list:
    """Every `every`-th id of the sorted ids, from the first: the same sample on every run."""
    return sorted(ids)[::max(1, int(every))]


def count_sibling(session, path: str, batch: int = 200) -> None:
    """79.19.40.8 (B2): sibling_counts over a pass's --out file, printed (counts and citations only)."""
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    codes = Codes(session)
    candidates = [r for r in rows if SIBLING.get(str(r.get("citation") or "").partition(" ")[2])]
    sections = sorted({r["section"] for r in candidates if r.get("section")})
    texts = {}
    for start in range(0, len(sections), batch):
        for r in session.run("MATCH (s:Section) WHERE s.id IN $ids RETURN s.id AS id, s.plain_text AS text",
                             ids=sections[start:start + batch]):
            texts[r["id"]] = r["text"] or ""
    got = sibling_counts(rows, codes, texts)
    print("\n== Unresolved citations that resolve in the sibling code (read-only, nothing written) ==")
    print(f"Unresolved citations in {path}: {got['unresolved']:,}; resolve in the sibling code: {got['in_sibling']:,}"
          + "".join(f", {k} {v:,}" for k, v in got["pairs"].most_common()))
    print(f"Of those, the extractor now no longer gives {got['no_longer_given']:,} "
          f"(and gives the same number under the sibling code for {got['now_sibling']:,})")
    for citation, n in got["top"].most_common(25):
        print(f"  {n:6,}  {citation}")


def count_wrong_code(session, every: int = 200, batch: int = 50) -> None:
    """79.19.40.8 (B2): wrong_code_edges over a fixed sample of rulings (every `every`-th by id), printed."""
    ids = sample_ids([r["id"] for r in session.run(ruling_query(False))], every)
    edges = sections = 0
    wrong, gone, rulings_wrong = Counter(), Counter(), set()
    for start in range(0, len(ids), batch):
        rows = session.run("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $ids "
                           "OPTIONAL MATCH (s)-[c:CITES {created_by: $by}]->() "
                           "RETURN d.id AS doc, s.plain_text AS text, collect([c.article, c.code]) AS links",
                           ids=ids[start:start + batch], by=CREATED_BY).data()
        for row in rows:
            links = [tuple(x) for x in row["links"] or [] if x and x[0] and x[1]]
            if not links:
                continue
            sections += 1
            edges += len(set(links))
            got = wrong_code_edges(row["text"] or "", links)
            for article, code, other in got["wrong_code"]:
                wrong[f"{article} {code} (meant {other})"] += 1
                rulings_wrong.add(row["doc"])
            for article, code in got["gone"]:
                gone[code] += 1
    print("\n== Links to the same number in the wrong code (read-only, sample) ==")
    print(f"Sample: every {every}th ruling by id, {len(ids):,} rulings; {sections:,} sections with linker edges, "
          f"{edges:,} edges")
    print(f"Edges to the same number in the wrong code: {sum(wrong.values()):,} in {len(rulings_wrong):,} rulings")
    print(f"Edges the extractor no longer gives at all: {sum(gone.values()):,}"
          + "".join(f", {c} {n:,}" for c, n in gone.most_common()))
    for label, n in wrong.most_common(25):
        print(f"  {n:6,}  {label}")


def diff_rulings(session, names: list) -> None:
    """9 Dec 2026: the dry run for named rulings (ruling_diff), printed -- citations and section names only."""
    codes = Codes(session)
    found = session.run("MATCH (d:Document {document_type: 'interpretation'}) "
                        "WHERE d.name IN $names OR d.file_name IN $names "
                        "RETURN d.id AS id, d.name AS name, d.file_name AS file_name", names=names).data()
    seen = {x for r in found for x in (r["name"], r["file_name"]) if x}
    for name in names:
        if name not in seen:
            print(f"NOT FOUND: {name}")
    totals = Counter()
    for r in found:
        sections = session.run("MATCH (d:Document {id: $id})-[:CONTAINS]->(s:Section) "
                               "RETURN s.id AS id, s.name AS name, s.plain_text AS text ORDER BY s.name",
                               id=r["id"]).data()
        existing = session.run("MATCH (d:Document {id: $id})-[:CONTAINS]->(s:Section)-[c:CITES]->(t:Section) "
                               "RETURN s.id AS section, t.id AS target, c.article AS article, c.code AS code, "
                               "c.created_by AS created_by", id=r["id"]).data()
        got = ruling_diff(sections, existing, codes)
        print(f"\n== {r['name']} ({r['file_name']}) [{r['id']}]: {len(got['add'])} to add, {len(got['remove'])} to "
              f"remove, {got['keep']} kept, {len(got['other'])} by another writer, {len(got['unresolved'])} unresolved")
        for sec, citation, how in got["add"]:
            print(f"  + {sec} -> {citation} ({how})")
        for sec, label in got["remove"]:
            print(f"  - {sec} -> {label}")
        for sec, label in got["other"]:
            print(f"  = {sec} -> {label} (not {CREATED_BY}'s: left alone)")
        for sec, citation, reason in got["unresolved"]:
            print(f"  ? {sec} -> {citation} ({reason})")
        totals.update(add=len(got["add"]), remove=len(got["remove"]), keep=got["keep"])
    print(f"\nDry run, nothing written: {len(found)} rulings; {totals['add']} edges to add, {totals['remove']} to "
          f"remove, {totals['keep']} kept.")


def count_lists(session, batch: int = 50, limit: int = 0) -> None:
    """9 Dec 2026: read-only count over the rulings (short_lists) -- citations and counts only, never text."""
    codes = Codes(session)
    ids = [r["id"] for r in session.run(ruling_query(False, limit), n=limit)]
    rulings_with_list = rulings_short = rulings_linkable = lists = short = missing = linkable = 0
    by_code = Counter()
    t0 = time.time()
    for start in range(0, len(ids), batch):
        rows = session.run("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $ids "
                           "OPTIONAL MATCH (s)-[c:CITES]->() "
                           "RETURN d.id AS doc, s.plain_text AS text, collect([c.article, c.code]) AS links",
                           ids=ids[start:start + batch]).data()
        per_doc = {}
        for row in rows:
            text = row["text"] or ""
            runs = list_runs(text)
            if not runs:
                continue
            got = short_lists(text, [tuple(x) for x in row["links"] or []], codes)
            state = per_doc.setdefault(row["doc"], [0, 0, 0])
            state[0] += 1
            lists += len(runs)
            for code, _numbers, miss, link in got:
                short += 1
                missing += len(miss)
                linkable += len(link)
                by_code[code] += len(link)
                state[1] += 1
                state[2] += len(link)
        rulings_with_list += len(per_doc)
        rulings_short += sum(1 for v in per_doc.values() if v[1])
        rulings_linkable += sum(1 for v in per_doc.values() if v[2])
        print(f"  {min(start + batch, len(ids)):,}/{len(ids):,} rulings, {time.time() - t0:.0f}s", file=sys.stderr)
    print("\n== Lists of cited articles (read-only, nothing written) ==")
    print(f"Rulings {len(ids):,}; with a list under one code: {rulings_with_list:,} ({lists:,} lists)")
    print(f"Rulings with a list that has fewer links than articles: {rulings_short:,} ({short:,} lists, "
          f"{missing:,} articles with no link)")
    print(f"Of those, rulings a pass would now link at least one more article in: {rulings_linkable:,} "
          f"({linkable:,} articles" + "".join(f", {c} {n:,}" for c, n in by_code.most_common()) + ")")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true", help="create the edges (default: dry run)")
    p.add_argument("--undo", action="store_true", help=f"delete the CITES edges created_by '{CREATED_BY}' (with --write)")
    p.add_argument("--new-only", action="store_true",
                   help=f"read only the rulings without Document.{STAMP} (set by every --write pass)")
    p.add_argument("--only-past-lists", action="store_true",
                   help=f"with --undo: only the edges with rule '{PAST_LISTS}' (the 29 Oct rule's)")
    p.add_argument("--batch", type=int, default=50, help="rulings per read")
    p.add_argument("--tx-edges", type=int, default=500)
    p.add_argument("--pause", type=float, default=1.0, help="seconds between batches")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--out", default="/tmp/ruling_citations_unresolved.jsonl")
    p.add_argument("--rulings", default="", help="dry run: the edges a pass would add and remove for these rulings "
                                                 "(Document.name or file_name, separated by ';')")
    p.add_argument("--rulings-file", default="", help="as --rulings, one name a line")
    p.add_argument("--count-lists", action="store_true",
                   help="read-only: rulings with a list of cited articles that has fewer links than articles")
    p.add_argument("--count-sibling", default="", metavar="UNRESOLVED_JSONL",
                   help="read-only: of a pass's unresolved citations (its --out file), those that resolve in the "
                        "sibling code")
    p.add_argument("--count-wrong-code", action="store_true",
                   help="read-only: on a sample of rulings, the linker's edges to the same number in the wrong code")
    p.add_argument("--sample", type=int, default=200, help="with --count-wrong-code: every Nth ruling by id")
    args = p.parse_args(argv)

    names = [x.strip() for x in args.rulings.split(";") if x.strip()]
    if args.rulings_file:
        with open(args.rulings_file, encoding="utf-8") as fh:
            names += [x.strip() for x in fh if x.strip()]
    read_only = names or args.count_lists or args.rulings or args.rulings_file or args.count_sibling or \
        args.count_wrong_code
    if read_only and (args.write or args.undo):
        sys.exit("--rulings, --rulings-file, --count-lists, --count-sibling and --count-wrong-code are read-only: "
                 "no --write, no --undo")

    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver

    if read_only:
        with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
            if names:
                diff_rulings(session, names)
            elif args.count_sibling:
                count_sibling(session, args.count_sibling)
            elif args.count_wrong_code:
                count_wrong_code(session, args.sample, args.batch)
            else:
                count_lists(session, args.batch, args.limit)
        return

    mode = neo4j.WRITE_ACCESS if args.write else neo4j.READ_ACCESS
    with driver.session(database=NEO4J_DATABASE, default_access_mode=mode) as session:
        before = session.run("MATCH ()-[r:CITES]->() RETURN r.created_by AS by, count(*) AS c").data()
        print("CITES edges now: " + (", ".join(f"{r['by'] or '(no created_by)'} {r['c']:,}" for r in before) or "none"))

        if args.undo:
            if not args.write:
                sys.exit("--undo deletes edges: add --write")
            total = 0
            match = ("MATCH ()-[r:CITES {created_by: $by, rule: $rule}]->()" if args.only_past_lists
                     else "MATCH ()-[r:CITES {created_by: $by}]->()")
            while True:
                n = session.run(match + " WITH r LIMIT $n DELETE r RETURN count(*) AS c",
                                by=CREATED_BY, rule=PAST_LISTS, n=args.tx_edges).single()["c"]
                total += n
                if not n:
                    break
                time.sleep(0.2)
            print(f"Deleted {total:,} CITES edges created by {CREATED_BY}"
                  + (f" with rule {PAST_LISTS}." if args.only_past_lists else "."))
            if not args.only_past_lists:
                cleared = 0
                while True:
                    n = session.run(f"MATCH (d:Document) WHERE d.{STAMP} IS NOT NULL WITH d LIMIT $n "
                                    f"REMOVE d.{STAMP} RETURN count(*) AS c", n=args.tx_edges).single()["c"]
                    cleared += n
                    if not n:
                        break
                    time.sleep(0.2)
                print(f"Cleared {STAMP} on {cleared:,} rulings: the next --write pass reads them all again.")
            return

        codes = Codes(session)
        print("Code documents on be2 (primary, name starts with the prefix):")
        for code, docs in codes.docs.items():
            listing = "; ".join(f"{name} [{doc_id}] {len(names):,} sections" for doc_id, name, names in docs)
            print(f"  {code:7} {listing or 'NONE'}")

        ids = [r["id"] for r in session.run(ruling_query(args.new_only, args.limit), n=args.limit)]
        print(f"\nReading {len(ids):,} rulings" + (f" without {STAMP}" if args.new_only else "")
              + f", {args.batch} per query" + ("" if args.write else " (dry run: nothing is written)"),
              file=sys.stderr)

        sections = no_text = bare = written = stamped = 0
        rulings_citing, rulings_linked = set(), set()
        how, reasons, per_code, per_code_ok = Counter(), Counter(), Counter(), Counter()
        top_ok, top_missing, past_lists = Counter(), Counter(), Counter()
        t0 = time.time()
        with open(args.out, "w", encoding="utf-8") as out:
            for start in range(0, len(ids), args.batch):
                if start:
                    time.sleep(args.pause)
                rows = session.run("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $ids "
                                   "RETURN d.id AS doc, s.id AS id, s.plain_text AS text",
                                   ids=ids[start:start + args.batch]).data()
                edges = []
                for row in rows:
                    sections += 1
                    text = row["text"] or ""
                    if not text.strip():
                        no_text += 1
                        continue
                    bare += bare_numbers(text)
                    before_lists = set(cited_articles(text, past_lists=False))
                    for citation in cited_articles(text):
                        number, code = citation.split(" ", 1)
                        rulings_citing.add(row["doc"])
                        per_code[code] += 1
                        target, result = codes.resolve(number, code)
                        if target is None:
                            reasons[result] += 1
                            top_missing[f"{citation}  ({result})"] += 1
                            out.write(json.dumps({"ruling": row["doc"], "section": row["id"], "citation": citation,
                                                  "reason": result}, ensure_ascii=False) + "\n")
                            continue
                        how[result] += 1
                        per_code_ok[code] += 1
                        top_ok[citation] += 1
                        rulings_linked.add(row["doc"])
                        # rule None removes the property (SET r += ...): an edge the earlier rule also finds is untagged
                        props = {"article": number, "code": code, "how": result, "created_by": CREATED_BY, "rule": None}
                        if citation not in before_lists:
                            props["rule"] = PAST_LISTS
                            past_lists[code] += 1
                        edges.append({"a": row["id"], "b": target, "props": props})
                if args.write:
                    for i in range(0, len(edges), args.tx_edges):
                        written += (getattr(session, "execute_write", None) or session.write_transaction)(lambda tx, part: tx.run(
                            "UNWIND $rows AS row MATCH (a:Section {id: row.a}) MATCH (b:Section {id: row.b}) "
                            "MERGE (a)-[r:CITES]->(b) SET r += row.props RETURN count(r) AS c",
                            rows=part).single()["c"], edges[i:i + args.tx_edges])
                    # stamp the rulings whose sections were read (a ruling still being written has none yet)
                    read_docs = sorted({row["doc"] for row in rows})
                    if read_docs:
                        stamped += (getattr(session, "execute_write", None) or session.write_transaction)(lambda tx, docs: tx.run(
                            f"MATCH (d:Document) WHERE d.id IN $ids SET d.{STAMP} = datetime() RETURN count(d) AS c",
                            ids=docs).single()["c"], read_docs)
                done = min(start + args.batch, len(ids))
                print(f"  {done:,}/{len(ids):,} rulings, {time.time() - t0:.0f}s", file=sys.stderr)

    cited, resolved = sum(per_code.values()), sum(how.values())
    pct = lambda n, d: f"{100 * n / d:.0f}%" if d else "-"  # noqa: E731
    print(f"\n== Summary ==" + ("" if args.write else " (dry run: nothing written)"))
    print(f"Rulings {len(ids):,}; sections {sections:,} ({no_text:,} without plain_text)")
    print(f"Rulings citing a code article: {len(rulings_citing):,} ({pct(len(rulings_citing), len(ids))}); "
          f"with at least one resolved: {len(rulings_linked):,} ({pct(len(rulings_linked), len(ids))})")
    print(f"Citations (section, article): {cited:,}; resolved {resolved:,} ({pct(resolved, cited)})"
          + "".join(f", {k} {v:,}" for k, v in how.most_common()))
    print(f"Of the resolved, found only past a list, an ordinal or a page footer (rule {PAST_LISTS}, 29 Oct): "
          f"{sum(past_lists.values()):,}" + "".join(f", {c} {n:,}" for c, n in past_lists.most_common()))
    print("Unresolved by reason: " + (", ".join(f"{k} {v:,}" for k, v in reasons.most_common()) or "none"))
    print(f"Article numbers with no code after them (special laws, or the code named earlier): {bare:,} -- not linked")
    print("By code: " + ", ".join(f"{c} {per_code_ok[c]:,}/{n:,}" for c, n in per_code.most_common()))
    print(f"Most cited, resolved (top {args.top}): " + ", ".join(f"{c} {n:,}" for c, n in top_ok.most_common(args.top)))
    print(f"Most cited, unresolved (top {args.top}):")
    for c, n in top_missing.most_common(args.top):
        print(f"  {n:>7,}  {c}")
    if args.write:
        print(f"CITES edges written (MERGE): {written:,}; rulings stamped {STAMP}: {stamped:,}")
    print(f"Each unresolved citation: {args.out}")


if __name__ == "__main__":
    main()
