#!/usr/bin/env python3
"""79.19.40.13 (item 3): the EU treaties' consolidated print (EUR-Lex CELEX 02016ME, «CELEX_02016ME_TXT-…_IT_TXT.pdf»)
split into the documents the corpus loads, one per act, and the dry run of replacing the combined Document with them.

The print holds, in this order: its contents; the Treaty on European Union; the Treaty on the Functioning of the EU;
the protocols, the TFEU's annexes, the declarations and the tables of equivalences; the Charter of Fundamental Rights.
Each act is cut at its own first page, found by code on the page's text (pdftotext; no model):

  TUE    the page whose text opens the treaty: «TRATTATO SULL'UNIONE EUROPEA (VERSIONE CONSOLIDATA) PREAMBOLO» and
         the High Contracting Parties («SUA MAESTÀ …») -- the contents list names the treaty too, without them
  TFUE   the same for «TRATTATO SUL FUNZIONAMENTO DELL'UNIONE EUROPEA (VERSIONE CONSOLIDATA)»
  apart  the first page after the TFUE that opens with «PROTOCOLLI»: protocols, annexes, declarations, tables -- kept
         apart, with the contents pages, in a file of their own that is not loaded
  Carta  the page that opens «CARTA DEI DIRITTI FONDAMENTALI DELL'UNIONE EUROPEA (2016/C 202/02)»

Each cut is checked: every part holds one «Articolo N» heading per number from 1 to its last, in order (TUE 55, TFUE
358, Carta 54); a page boundary not found, or a part whose sequence breaks, stops the script (exit 1) and writes
nothing.

    venv/bin/python scripts/eu_treaties_split.py PDF                         # dry run: the cuts and the replacement
    venv/bin/python scripts/eu_treaties_split.py PDF --write --out DIR       # the four PDFs and the three .name files

The three documents are named exactly as data/corpus_expected.json «codes» lists them (archive_names); the .name
sidecar carries the name to the BE ingest. Nothing here reads or writes the graph: the replacement's commands are
printed for Flav, who runs them on be2 and on the chatbot server.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
COMBINED = "UNIONE EUROPEA TRATTATI CARTA DEI DIRITTI FONDAMENTALI"
NAMES = {"TUE": "Trattato sull'Unione europea (TUE)",
         "TFUE": "Trattato sul funzionamento dell'Unione europea (TFUE)",
         "CDFUE": "Carta dei diritti fondamentali dell'Unione europea"}
FILES = {"TUE": "TUE.pdf", "TFUE": "TFUE.pdf", "CDFUE": "Carta_diritti_fondamentali_UE.pdf",
         "apart": "Protocolli_allegati_dichiarazioni_tavole.pdf"}
LAST = {"TUE": 55, "TFUE": 358, "CDFUE": 54}
# a part's first page: the words that open it, in any order (pdftotext's reading order scrambles a title set across
# columns: «TRATTATO SULL'UNIONE EUROPEA CONSOLIDATA) (VERSIONE PREAMBOLO»), all within the page's first OPENING words
OPENING = 16
STARTS = {
    "TUE": ({"TRATTATO", "SULL'UNIONE", "EUROPEA", "VERSIONE", "CONSOLIDATA", "PREAMBOLO", "MAESTÀ"}, {"FUNZIONAMENTO"}),
    "TFUE": ({"TRATTATO", "SUL", "FUNZIONAMENTO", "DELL'UNIONE", "EUROPEA", "VERSIONE", "CONSOLIDATA", "PREAMBOLO",
              "MAESTÀ"}, set()),
    "CDFUE": ({"CARTA", "DEI", "DIRITTI", "FONDAMENTALI", "DELL'UNIONE", "EUROPEA", "2016/C", "202/02"}, set()),
    "apart": ({"PROTOCOLLI"}, set()),
}
_HEADER = re.compile(r"^\s*\d{5}ME/TXT\s*—\s*IT\s*—[^\n]*\n|^\s*▼[A-Z0-9]+\s*$", re.MULTILINE)
_ARTICLE = re.compile(r"^\s*Articolo\s+(\d+)\s*$", re.MULTILINE)


def flat(text: str) -> str:
    """A page's text as the cuts read it: no running header nor amendment markers, soft hyphens joined, quotes plain,
    whitespace collapsed."""
    t = _HEADER.sub(" ", text or "")
    t = t.replace("’", "'").replace("­ ", "").replace("­", "").replace("­", "")
    return " ".join(t.split())


def pages_of(pdf: str) -> List[str]:
    out = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True, check=True).stdout
    pages = out.split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def opens(text: str, key: str) -> bool:
    """The page opens the part: its first OPENING words hold every word the part's title has, and none it must not."""
    words = {w.strip("().,;:") for w in text.split()[:OPENING]}
    need, never = STARTS[key]
    return need <= words and not (never & words)


def cuts(pages: Sequence[str]) -> Dict[str, Any]:
    """{"TUE": first page, "TFUE": …, "apart": …, "CDFUE": …} (1-based), each found by code, in the print's order;
    a part not found: None. «apart» must open with the word «PROTOCOLLI» itself."""
    flats = [flat(p) for p in pages]
    got: Dict[str, Optional[int]] = {"TUE": None, "TFUE": None, "apart": None, "CDFUE": None}
    for i, text in enumerate(flats, start=1):
        if got["TUE"] is None and opens(text, "TUE"):
            got["TUE"] = i
        elif got["TUE"] and got["TFUE"] is None and opens(text, "TFUE"):
            got["TFUE"] = i
        elif got["TFUE"] and got["apart"] is None and text.split()[:1] == ["PROTOCOLLI"]:
            got["apart"] = i
        elif got["apart"] and got["CDFUE"] is None and opens(text, "CDFUE"):
            got["CDFUE"] = i
    return got


def ranges(at: Dict[str, Optional[int]], total: int) -> Dict[str, List[Tuple[int, int]]]:
    """The page ranges (first, last) of each output: the three acts, and «apart» -- the contents pages before the TUE
    with the protocols, annexes, declarations and tables."""
    return {"TUE": [(at["TUE"], at["TFUE"] - 1)], "TFUE": [(at["TFUE"], at["apart"] - 1)],
            "CDFUE": [(at["CDFUE"], total)],
            "apart": [r for r in ((1, at["TUE"] - 1), (at["apart"], at["CDFUE"] - 1)) if r[0] <= r[1]]}


def sequence(pages: Sequence[str], spans: Sequence[Tuple[int, int]], last: int) -> Dict[str, Any]:
    """The «Articolo N» headings of the spans, in order: {"found", "missing", "out_of_order", "beyond"}."""
    nums = [int(m.group(1)) for a, b in spans for p in pages[a - 1:b] for m in _ARTICLE.finditer(p)]
    seen, out_of_order, prev = set(), [], 0
    for n in nums:
        if n <= prev or n in seen:
            out_of_order.append(n)
        seen.add(n)
        prev = max(prev, n)
    return {"found": len(seen), "missing": [n for n in range(1, last + 1) if n not in seen],
            "out_of_order": out_of_order, "beyond": sorted(n for n in seen if n > last)}


def check(pages: Sequence[str]) -> Dict[str, Any]:
    at = cuts(pages)
    report: Dict[str, Any] = {"pages": len(pages), "cuts": at, "errors": []}
    if any(v is None for v in at.values()):
        report["errors"].append("a part's first page not found: " + ", ".join(k for k, v in at.items() if v is None))
        return report
    report["ranges"] = ranges(at, len(pages))
    report["articles"] = {k: sequence(pages, report["ranges"][k], LAST[k]) for k in LAST}
    for k, s in report["articles"].items():
        if s["missing"] or s["out_of_order"] or s["beyond"]:
            report["errors"].append(f"{k}: missing {s['missing'][:10]}, out of order {s['out_of_order'][:10]}, "
                                    f"beyond {s['beyond'][:10]}")
    return report


def _pages_out(pdf: str, spans: Sequence[Tuple[int, int]], target: Path, tmp: str) -> None:
    """The spans' pages into target: PyMuPDF when installed (the fonts shared, the file the size of its pages; the BE
    venv has it), else poppler's pdfseparate + pdfunite (every page carries its own fonts: much larger)."""
    try:
        import fitz     # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        src, dst = fitz.open(pdf), fitz.open()
        for a, b in spans:
            dst.insert_pdf(src, from_page=a - 1, to_page=b - 1)
        dst.save(str(target), garbage=4, deflate=True)
        return
    if not list(Path(tmp).glob("p-*.pdf")):
        subprocess.run(["pdfseparate", pdf, str(Path(tmp) / "p-%d.pdf")], check=True)
    parts = [str(Path(tmp) / f"p-{i}.pdf") for a, b in spans for i in range(a, b + 1)]
    subprocess.run(["pdfunite", *parts, str(target)], check=True)


def write(pdf: str, report: Dict[str, Any], out: Path) -> List[Path]:
    """The four PDFs and the three .name sidecars, into out."""
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        for key, spans in report["ranges"].items():
            target = out / FILES[key]
            _pages_out(pdf, spans, target, tmp)
            written.append(target)
            if key in NAMES:
                side = target.with_suffix(".name")
                side.write_text(NAMES[key], encoding="utf-8")
                written.append(side)
    return written


def data_references(name: str = COMBINED) -> Dict[str, Any]:
    """Where V2's data names the combined Document: the special-law entry, the currency record, the matter map's
    references (its article labels with the act each number can be: above 55 only the TFUE)."""
    sl = json.loads((ROOT / "data" / "special_laws.json").read_text(encoding="utf-8"))
    ce = json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))
    mm = (ROOT / "data" / "matter_map.json").read_text(encoding="utf-8")
    labels = sorted(set(re.findall(r'"label":\s*"(\d+[a-z-]*) ' + re.escape(name) + '"', mm)), key=lambda x: int(
        re.match(r"\d+", x).group(0)))

    def acts(label: str) -> List[str]:
        n = int(re.match(r"\d+", label).group(0))
        return [k for k in ("TUE", "TFUE", "CDFUE") if n <= LAST[k]]
    return {"special_laws": [e["id"] for e in sl["laws"] if name in (e.get("archive_names") or [])],
            "currency": name in (ce.get("currency") or {}),
            "codes": [k for k, v in (ce.get("codes") or {}).items() if name in (v.get("archive_names") or [])],
            "matter_map_documents": len(re.findall(r'"document":\s*"' + re.escape(name) + '"', mm)),
            "matter_map_labels": {label: acts(label) for label in labels}}


PLAN = """
Replacement of «{combined}» (dry run: nothing is written to the graph or to data/)

V2 data, this release: the three names are mapped (data/corpus_expected.json «codes» TUE, TFUE, CDFUE; the special-law
entry «trattati_ue» lists them beside the combined name, which stays mapped until its Document is gone).
Today V2's data names the combined Document in: special laws {special_laws}; currency record: {currency}; matter map:
{mm_docs} document references, article labels {mm_labels}.

Flav, on be2 (SunnitAI-BE docs/loading_a_law.md, steps 2 and 3), with the three PDFs and their .name files in ~/eu/:
  1. venv/bin/python scripts/check_article_completeness.py ~/eu/        # each: every heading has its section
  2. venv/bin/python scripts/inspect_document.py --doc "{combined}" --export ~/eu/combined_before.jsonl
  3. printf '%s\\n' "{combined}" > ~/eu/combined.txt
     venv/bin/python scripts/delete_old_editions.py --names ~/eu/combined.txt          # DRY RUN: read it
     venv/bin/python scripts/delete_old_editions.py --names ~/eu/combined.txt --write  # --all-editions if refused
  4. venv/bin/python scripts/delete_old_editions.py ~/eu/                # dry run: nothing must match the three names
  5. load the three PDFs with their .name sidecars (step 2 of loading_a_law.md), one at a time
Then on the chatbot server, SunnitAI-V2 docs/after_loading_a_law.md steps 1 to 4: the names map (step 1a), the
PrimarySection label, the full linker pass (the rulings' «art. 267 TFUE» find the TFUE's sections again: the delete
in step 3 drops every CITES edge into the combined Document), corpus health. Then scripts/law_currency.py for the three
(currency), and the matter map mined again: its labels above name the combined Document.
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pdf")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    if args.write and not args.out:
        ap.error("--write needs --out")
    pages = pages_of(args.pdf)
    report = check(pages)
    for key in ("TUE", "TFUE", "apart", "CDFUE"):
        spans = (report.get("ranges") or {}).get(key) or []
        arts = (report.get("articles") or {}).get(key) or {}
        print(f"{key:6} first page {report['cuts'][key]}; pages {spans}"
              + (f"; articles 1-{LAST[key]}: {arts.get('found')} found, missing {arts.get('missing')}" if arts else ""))
    refs = data_references()
    report["data_references"] = refs
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["errors"]:
        print("NOT SPLIT: " + "; ".join(report["errors"]))
        return 1
    if args.write:
        for p in write(args.pdf, report, Path(args.out).expanduser()):
            print(f"written {p}")
    print(PLAN.format(combined=COMBINED, special_laws=refs["special_laws"], currency=refs["currency"],
                      mm_docs=refs["matter_map_documents"],
                      mm_labels=", ".join(f"{k} (can be {'/'.join(v)})" for k, v in refs["matter_map_labels"].items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
