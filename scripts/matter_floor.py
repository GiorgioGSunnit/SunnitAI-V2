"""v79.19.32: the matter map's grade floor, as data -- data/matter_floor.json from the reviewed map (data/matter_map.json)
and the taxonomy (data/matter_taxonomy.json). Read only: no graph.

For each approved matter (the review's rework / hold rows left out) -- and, 2 Dec, each institution of the taxonomy
(«institutions»: its own terms and articles, by its approved parent matter's rulings; «institution_of») --: its terms (the taxonomy's, the case's words that
name the matter) and the approved entry articles whose co-citing rulings for the matter, as mined, are FLOOR_RULINGS or
more -- each by the label a record carries («1453 c.c.»; a special law's «<number> <archive document>»), with its
rulings. src/rag/matter_floor.py reads it at run time.

Usage: python scripts/matter_floor.py [--out data/matter_floor.json]"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODES = ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "c.p.a.", "Cost.", "c.d.s.")
FLOOR_RULINGS = 3
PENAL_ADMIN = ("penale", "amministrativo")      # v79.19.36.1: a family of its own (fact_signals.family); else «civile»


def family(rito):
    """v79.19.36.1 (row 166): a rito's family as fact_signals.family reads an area -- penale, amministrativo, civile."""
    rito = str(rito or "").strip().lower()
    return "" if not rito or rito == "altro" else rito if rito in PENAL_ADMIN else "civile"


def record_label(entry):
    """The label a record carries: a code's as written, a special law's «<number> <archive document>»."""
    label = str(entry.get("label") or "")
    if any(label.endswith(" " + c) for c in CODES) or not entry.get("document"):
        return label
    return f"{entry['number']} {entry['document']}"


def build(map_path=None, taxonomy_path=None):
    mm = json.load(open(map_path or os.path.join(ROOT, "data", "matter_map.json"), encoding="utf-8"))
    tax = json.load(open(taxonomy_path or os.path.join(ROOT, "data", "matter_taxonomy.json"), encoding="utf-8"))
    terms = {m["id"]: m.get("terms") or [] for m in tax["matters"]}
    # v79.19.36.1 (row 166): each matter's family, from its area's rito -- the run reads it to keep a matter of the map
    # to the frame's matters (src/rag/matter_floor.in_frame)
    ritos = {k: (a or {}).get("rito") for k, a in (tax.get("areas") or {}).items()}
    families = {m["id"]: family(ritos.get(m.get("area"))) for m in tax["matters"]}
    out = {}
    for m in mm["matters"]:
        approved = m.get("approved") or {}
        if m.get("review") != "approved" or not approved:
            continue
        mined = {e["label"]: int(e.get("rulings") or 0) for e in m.get("entry_articles") or []}
        articles = {}
        for e in approved.get("entry_articles") or []:
            n = mined.get(e.get("label"), 0)
            if n >= FLOOR_RULINGS and not e.get("abrogated"):
                articles[record_label(e)] = n
        if articles and terms.get(m["id"]):
            out[m["id"]] = {"name": m.get("matter") or m["id"], "terms": terms[m["id"]], "articles": articles,
                            "family": families.get(m["id"], "")}
    # 2 Dec: an institution of the taxonomy (its own terms and articles) floored as a matter of its own, by its approved
    # parent matter's co-citing rulings (FLOOR_RULINGS or more)
    rows = {m["id"]: m for m in mm["matters"]}
    for inst in tax.get("institutions") or []:
        parent = rows.get(inst.get("matter"))
        if not parent or parent.get("review") != "approved" or not inst.get("terms"):
            continue
        mined = {e["label"]: int(e.get("rulings") or 0) for e in parent.get("entry_articles") or []}
        articles = {a: mined[a] for a in inst.get("articles") or [] if mined.get(a, 0) >= FLOOR_RULINGS}
        if articles:
            out[inst["id"]] = {"name": inst.get("name") or inst["id"], "terms": list(inst["terms"]),
                               "articles": articles, "institution_of": parent["id"],
                               "family": families.get(parent["id"], "")}
    return {"_about": "v79.19.32: the matter map's grade floor (scripts/matter_floor.py; data/matter_map.json approved "
                      "rows, data/matter_taxonomy.json terms). An approved entry article with min_rulings or more "
                      "co-citing rulings for a matter the case's words name is graded 2 at least; the grader's grade "
                      "is logged beside it. Never a road to the writer of its own.",
            "min_rulings": FLOOR_RULINGS, "matters": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "matter_floor.json"))
    args = ap.parse_args(argv)
    data = build()
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    n = sum(len(m["articles"]) for m in data["matters"].values())
    print(f"{len(data['matters'])} matters, {n} floor articles -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
