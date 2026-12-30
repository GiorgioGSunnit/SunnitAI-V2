"""79.19.40.83 (1, REPEAL_READ): which articles of the four codes read as repealed with the switch off and on, from an
export of the corpus -- no graph, nothing written.

  python scripts/repeal_read_check.py EXPORT.ndjson [--list abrogati.json] [--out report.json]

EXPORT: one Document per line, {"doc_props": {"name"}, "sections": [{"props": {name, type, plain_text, ...}}]} (the
primary export's shape). The four codes are found by name (CODE_NAMES). --list: Antonelo's list of the repealed articles
read as live ({code: [{"article": "323 c.p.", ...}]}). The report: per code the articles repealed off and on, the ones
that flip, the listed ones still read as live, the flips not in the list, and the articles whose Sections carry a note
repealing only a part (a comma, a letter, words) -- with the switch on, none of them flips on that note alone.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CODE_NAMES = (("c.p.p.", r"codice di procedura penale"), ("c.p.c.", r"codice di procedura civile"),
              ("c.p.", r"^codice penale\b"), ("c.c.", r"^codice civile\b"))
PART_NOTE_RE = re.compile(r"\b(?:Comma|Commi|Lettera|Lettere|Numero|Numeri|Periodo)\s+(?:\w+\s+){0,3}?(?:abrogat|soppress)"
                          r"|\bparol[ae]\b[^.]{0,200}?(?:abrogat|soppress)", re.IGNORECASE)
_GROUP_RE = re.compile(r"^(\d+(?:-[a-z]+)?)(?:[._]|$)", re.IGNORECASE)


def code_of(name: str) -> str:
    low = (name or "").strip().lower()
    for code, pattern in CODE_NAMES:
        if re.search(pattern, low) and "[special]" not in low and "commentat" not in low:
            return code
    return ""


def articles(sections):
    """{number: [{"d", "s"}...]}: the rows the graph's article query returns for each number (N, N.*, N_*)."""
    out = defaultdict(list)
    for s in sections:
        m = _GROUP_RE.match((s.get("name") or "").strip())
        if m:
            out[m.group(1)].append({"d": {}, "s": dict(s, titolo_articolo=s.get("titolo_articolo") or s.get("title")),
                                    "next": None})
    return out


def read_all(path):
    from src.rag import article_text as AT
    found = {}
    with open(path) as f:
        for line in f:
            if '"sections"' not in line[:200] and '"doc_props"' not in line[:200]:
                continue
            d = json.loads(line)
            code = code_of((d.get("doc_props") or {}).get("name") or "")
            if not code or code in found:
                continue
            found[code] = articles([s.get("props") or {} for s in d.get("sections") or []])
    result = {}
    for flag in ("false", "true"):
        os.environ[AT.REPEAL_FLAG] = flag
        for code, arts in found.items():
            for number, rows in arts.items():
                got = AT.article_rows(number, rows)
                row = got[0] if got else None
                key = f"{number} {code}"
                rec = result.setdefault(key, {"part_note": any(PART_NOTE_RE.search((r["s"].get("plain_text") or ""))
                                                               for r in rows)})
                rec[flag] = bool(row and AT.row_abrogated(row))
                if flag == "true" and row is not None:
                    rec["note"] = (row["s"].get(AT.REPEAL_STORED_KEY) or "")[:300]
                    rec["act"] = AT.row_repeal_note(row)[:300]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--list", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    os.environ.setdefault("VERBOSE_LOG", "false")
    result = read_all(a.export)
    listed = {}
    if a.list:
        data = json.load(open(a.list))
        listed = {r["article"]: r for k, v in data.items() if isinstance(v, list) for r in v}
    flips = sorted(k for k, r in result.items() if r["true"] and not r["false"])
    report = {
        "articles": len(result), "repealed_off": sum(r["false"] for r in result.values()),
        "repealed_on": sum(r["true"] for r in result.values()), "flips": len(flips),
        "unflipped": sorted(k for k, r in result.items() if r["false"] and not r["true"]),
        "listed_in_export": sum(1 for k in listed if k in result),
        "listed_still_live": sorted(k for k in listed if k in result and not result[k]["true"]),
        "listed_not_in_export": sorted(k for k in listed if k not in result),
        "flips_not_listed": [{"article": k, "note": result[k].get("note") or result[k].get("act")}
                             for k in flips if listed and k not in listed],
        "part_note_articles": sum(1 for r in result.values() if r["part_note"]),
        "part_note_live_on": sum(1 for r in result.values() if r["part_note"] and not r["true"]),
    }
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
