"""1 Dec 2026 (Antonelo's ingest reply, point D): every special law the app knows -- the citation label it prints for it
and the archive documents the register maps that label to. Read only: the registers, no graph.

Sources, in order, for the label: data/corpus_expected.json «laws» (the label corpus_laws.cite_titles prints for an
archive name), data/special_laws.json «expected», scripts/matter_register.CITATIONS, else the citation that opens the
law's name in special_laws («D.lgs. 231/2001 (…)»). For the documents: corpus_laws.archive_names(label), special_laws
«archive_names», else the documents data/matter_map.json's statutes give for the law id. Each row says which.

Usage: python scripts/special_law_citations.py [--md docs/special_law_citations_point_d.md] [--json OUT]"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# the laws of Antonelo's size list for point D (mentions in a sample of 6,000 rulings), by law id
SIZES = {"testo_unico_stupefacenti": 2369, "legge_fallimentare": 1366, "depenalizzazione_689_1981": 398,
         "codice_crisi_impresa": 330, "testo_unico_bancario": 164, "giudice_pace_penale_274_2000": 56,
         "statuto_lavoratori": 43, "locazioni_urbane_392_1978": 34, "legge_604_1966": 26,
         "locazioni_abitative_431_1998": 10, "tutele_crescenti": 4}
_NAME_CITATION_RE = re.compile(r"^(?:(D\.?\s*lgs\.?|D\.?\s*l\.?|D\.?\s*P\.?\s*R\.?|R\.?\s*D\.?|L\.|Reg\.\s*\(UE\)|Direttiva)\s*"
                               r"(\d+(?:/\d+)?(?:/[A-Z]{2,3}\b)?))", re.IGNORECASE)


def _canon(prefix: str) -> str:
    p = re.sub(r"\s+", "", prefix).lower()
    return {"d.lgs.": "d.lgs.", "dlgs": "d.lgs.", "d.lgs": "d.lgs.", "d.l.": "d.l.", "dl": "d.l.", "d.p.r.": "d.P.R.",
            "dpr": "d.P.R.", "r.d.": "R.D.", "rd": "R.D.", "l.": "L.", "reg.(ue)": "Reg. (UE)",
            "direttiva": "Direttiva"}.get(p, prefix)


def rows():
    from scripts.matter_register import CITATIONS
    from src.rag import corpus_laws
    exp = corpus_laws.expected().get("laws") or {}
    laws = json.load(open(os.path.join(ROOT, "data", "special_laws.json"), encoding="utf-8"))["laws"]
    mm = json.load(open(os.path.join(ROOT, "data", "matter_map.json"), encoding="utf-8"))["matters"]
    by_id_docs = {}
    for m in mm:
        for st in (m.get("approved") or {}).get("statutes") or m.get("statutes") or []:
            if st.get("law_id"):
                by_id_docs.setdefault(st["law_id"], set()).add(st["document"])
    by_number = {(str(v.get("number")), str(v.get("year"))): k for k, v in exp.items()}
    out, used = [], set()
    for law in laws:
        lid, num, year = law["id"], str(law.get("number") or ""), str(law.get("year") or "")
        label, how = by_number.get((num, year)), "corpus_expected"
        if not label and law.get("expected"):
            label, how = law["expected"], "special_laws.expected"
        if not label and CITATIONS.get(lid):
            label, how = CITATIONS[lid], "matter_register.CITATIONS"
        if not label:
            m = _NAME_CITATION_RE.match(law.get("name") or "")
            label, how = (f"{_canon(m.group(1))} {m.group(2)}", "the law's name") if m else ("", "none")
        docs, where = [], ""
        if label in exp:
            docs, where = list(corpus_laws.archive_names(label)), "corpus_expected"
            used.add(label)
        if not docs and law.get("archive_names"):
            docs, where = list(law["archive_names"]), "special_laws.archive_names"
        if not docs and by_id_docs.get(lid):
            docs, where = sorted(by_id_docs[lid]), "matter_map statutes"
        aliases = list(dict.fromkeys(list((exp.get(label) or {}).get("aliases") or []) + list(law.get("aliases") or [])))
        out.append({"id": lid, "label": label, "label_from": how, "documents": docs, "documents_from": where,
                    "name": law.get("name") or "", "aliases": aliases, "size_6000": SIZES.get(lid)})
    for label, v in exp.items():           # a corpus_expected law special_laws does not list
        if label not in used:
            out.append({"id": "", "label": label, "label_from": "corpus_expected",
                        "documents": list(corpus_laws.archive_names(label)), "documents_from": "corpus_expected",
                        "name": "", "aliases": list(v.get("aliases") or []), "size_6000": None})
    return out


def markdown(items) -> str:
    have = [x for x in items if x["documents"]]
    lines = ["# Special-law citations and their archive documents (point D)", "",
             f"{len(items)} special laws in the app's registers: {len(have)} have an archive document there, "
             f"{len(items) - len(have)} none (the register maps no document to them; some may still be on the graph). "
             "Rebuilt by `scripts/special_law_citations.py` (registers only, no graph).", "",
             "**The citation.** For the laws whose citation comes from `corpus_expected`, it is what the app prints "
             "in place of the archive title (`corpus_laws.cite_titles`). For the others it is the register's citation "
             "for the law, and the app prints the archive title. «label from» says which.", "",
             "**What the app looks up today.** A special-law article is labelled «<number> <archive document name>» "
             "(«34 Locazioni di Immobili Urbani 2026»), so `co_cited.lead_ref` reads it as (article, the archive "
             "document's exact name). Today it asks CITES only for the seven codes (`co_cited.CITES_CODES`: c.c., c.p., "
             "c.p.c., c.p.p., Cost., c.d.s., c.p.a.). The value that matches with no mapping is that exact name; "
             "`CITES_CODES` then needs widening on our side.", "",
             "| law (register id) | citation | archive document(s) | label from | documents from | "
             "rulings (6,000 sample) |", "|---|---|---|---|---|---|"]
    for x in sorted(items, key=lambda x: (not x["documents"], -(x["size_6000"] or 0), x["label"] or x["id"])):
        lines.append(f"| {x['id'] or '—'} | {x['label'] or '—'} | {'; '.join(x['documents']) or '**none**'} | "
                     f"{x['label_from']} | {x['documents_from'] or '—'} | {x['size_6000'] or ''} |")
    multi = [x for x in items if len(x["documents"]) > 1]
    if multi:
        lines += ["", "**Two editions in the archive** (each its own document; the register maps the label to both):", ""]
        lines += [f"- {x['label']}: {'; '.join(x['documents'])}" for x in multi]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=os.path.join(ROOT, "docs", "special_law_citations_point_d.md"))
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    items = rows()
    open(args.md, "w", encoding="utf-8").write(markdown(items))
    if args.json:
        json.dump(items, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(items)} laws, {sum(1 for x in items if x['documents'])} with a document -> {args.md}")


if __name__ == "__main__":
    main()
