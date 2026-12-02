"""The register and rito_procedure.json entries generated from the matter map (data/matter_map.json, made by
scripts/matter_map.py) -- proposed for every matter, applied only for the matters Flav's review approves.

  institution_laws   per matter, one data/institution_laws.json entry for each statute that is a registered special law
                     (a register table id; a code is always admitted, so never one) with its name matched or
                     MIN_RUBRICHE rubriche matched: {"name": the matter, "law": the law as the register cites it,
                     "patterns": the matter's terms}; «already» when an entry maps the same law with one of the terms
  rito_procedure     per matter with a rite: one «procedimenti» entry {"id", "nome", "riti": [the rito], "words": the
                     terms, "articles": the rite's articles} unless rito_procedure.json already lists them all
                     («already»: the entries that do)
Every proposal carries «_matter» and «_provenance» (what the map found it by). A matter Flav's review approved
(scripts/matter_review.py: the map's «approved») proposes from its approved line instead: one institution entry per
registered special law holding an approved article, and its approved rite with every approved article.

  python scripts/matter_register.py [--map data/matter_map.json] [--out data/matter_register_proposed.json]
  python scripts/matter_register.py --apply      (writes the approved matters' entries into the two data files)

The proposals file is read by nothing in src/: until --apply, the pipeline is as before.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MAP = os.path.join(ROOT, "data", "matter_map.json")
PROPOSED = os.path.join(ROOT, "data", "matter_register_proposed.json")
INSTITUTION_LAWS = os.path.join(ROOT, "data", "institution_laws.json")
RITO_PROCEDURE = os.path.join(ROOT, "data", "rito_procedure.json")
TAXONOMY = os.path.join(ROOT, "data", "matter_taxonomy.json")
MIN_RUBRICHE = 2
RITE_ARTICLES = 4


def dump(obj: Any, indent: int = 2, level: int = 0) -> str:
    """JSON as the two data files lay it out: objects one key a line, a list of plain values on one line."""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        return "{\n" + ",\n".join(f"{inner}{json.dumps(k, ensure_ascii=False)}: {dump(v, indent, level + 1)}"
                                   for k, v in obj.items()) + f"\n{pad}}}"
    if isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            return "[" + ", ".join(json.dumps(x, ensure_ascii=False) for x in obj) + "]"
        return "[\n" + ",\n".join(f"{inner}{dump(x, indent, level + 1)}" for x in obj) + f"\n{pad}]"
    return json.dumps(obj, ensure_ascii=False)


def append_procedimenti(text: str, entries: Sequence[Dict[str, Any]]) -> str:
    """data/rito_procedure.json's text with the entries added at the end of «procedimenti» (its last key), every line
    already there untouched (its lists are wrapped by hand)."""
    if not entries:
        return text
    end = "\n  ]\n}\n"
    assert text.endswith(end) and list(json.loads(text))[-1] == "procedimenti", "procedimenti is not the file's last list"
    out = text[:-len(end)] + "".join(",\n    " + dump(e, 2, 2) for e in entries) + end
    assert json.loads(out)["procedimenti"] == json.loads(text)["procedimenti"] + list(entries)
    return out


def rite_label(article: Dict[str, Any]) -> str:
    """A rite article as data/rito_procedure.json writes it: a code's by its sigla («414 c.p.c.»), any other law's by
    the archive's exact name («4 Competenza Penale del Giudice di Pace 2026»)."""
    from matter_map import sigla
    doc = " ".join(str(article.get("document") or "").split())
    code = sigla(doc) if doc else ""
    if not doc or code != doc:
        return article["label"]
    return f"{article['number']} {doc}"


def _load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# The citation the register writes for a table law the map knows only by its archive name (data/institution_laws.json
# cites laws, «d.lgs. 385/1993»); each reads back to the same table id (family_gate.classify), checked in law_citation
CITATIONS = {"accertamento_imposte_redditi_600_1973": "d.P.R. 600/1973", "appalti_pubblici": "d.lgs. 36/2023",
             "codice_privacy": "d.lgs. 196/2003", "codice_assicurazioni": "d.lgs. 209/2005", "reati_tributari": "d.lgs. 74/2000",
             "diritto_internazionale_privato": "L. 218/1995", "dlgs_231_2001": "d.lgs. 231/2001",
             "statuto_contribuente": "L. 212/2000", "testo_unico_bancario": "d.lgs. 385/1993",
             "testo_unico_iva": "d.P.R. 633/1972", "previdenza_complementare": "d.lgs. 252/2005",
             "testo_unico_sicurezza_lavoro": "d.lgs. 81/2008", "testo_unico_imposte_redditi": "d.P.R. 917/1986",
             "testo_unico_maternita": "d.lgs. 151/2001"}


def law_citation(statute: Dict[str, Any]) -> str:
    """The law as data/institution_laws.json cites it: its CITATIONS entry, else the map's «law», else the
    special_laws.json entry's «expected» -- the first the register reads back to the same table id
    (family_gate.classify); "" none (unresolved: for the reviewer)."""
    from src.rag import family_gate, special_laws
    law_id = statute.get("law_id") or ""
    for candidate in (CITATIONS.get(law_id, ""), statute.get("law") or "",
                      next((str(x.get("expected") or "") for x in special_laws.laws() if x.get("id") == law_id), "")):
        if candidate and family_gate.classify(candidate, "")[1] == law_id:
            return candidate
    return ""


def institution_proposals(matter: Dict[str, Any], existing: Sequence[Dict[str, Any]],
                          terms: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out = []
    terms = list(terms if terms is not None else matter.get("terms") or [])
    approved = matter.get("approved") if matter.get("review") == "approved" else None
    for s in (approved or {}).get("statutes") or matter.get("statutes") or []:
        if approved is None and not (s.get("title_match") or int(s.get("rubriche_matched") or 0) >= MIN_RUBRICHE):
            continue
        if not s.get("law_id"):
            continue
        law = law_citation(s)
        same = [e["name"] for e in existing if e.get("law") == law and set(e.get("patterns") or []) & set(terms)]
        why = (f"{s['document']}: {s.get('articles', 0)} approved articles (review {matter.get('reviewed', '1 Dec 2026')})"
               if approved is not None else f"{s['document']}: {s.get('rubriche_matched', 0)} rubriche matched"
                                            f"{', name matched' if s.get('title_match') else ''}")
        out.append({"name": matter["matter"], "law": law, "patterns": terms, "_matter": matter["id"],
                    "_provenance": why,
                    **({"_already": same} if same else {}), **({} if law else {"_unresolved": s.get("law_id")})})
    return out


def rito_proposal(matter: Dict[str, Any], known: Dict[str, Any],
                  terms: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
    approved = matter.get("approved") if matter.get("review") == "approved" else None
    rite = (approved or {}).get("rite") or matter.get("rite") or {}
    arts = ([rite_label(a) for a in rite.get("articles") or []] if approved is not None else
            [a["label"] for a in rite.get("articles") or [] if a.get("rito") == rite.get("rito")][:RITE_ARTICLES])
    if not rite.get("rito") or not arts:
        return None
    listed = set((known.get("riti") or {}).get(rite["rito"], {}).get("articles") or [])
    for p in known.get("procedimenti") or []:
        listed |= set(p.get("articles") or [])
    words = list(terms if terms is not None else matter.get("terms") or [])
    # the exceptions of the entries already listing one of these articles hold for them here too (the opposition to an
    # ordinanza-ingiunzione is never art. 6 d.lgs. 150/2011 for a building abuse: the TAR's, art. 133 c.p.a.)
    unless = list(dict.fromkeys(str(p["unless"]) for sec in ("procedimenti", "riti_da_procedimento")
                                for p in known.get(sec) or [] if p.get("unless") and set(p.get("articles") or []) & set(arts)))
    entry = {"id": matter["id"], "nome": matter["matter"], "riti": [rite["rito"]],
             "words": "|".join(words), **({"unless": "|".join(unless)} if unless else {}), "articles": arts,
             "_matter": matter["id"],
             "_provenance": ("approved in Flav's review (1 Dec 2026)" if approved is not None else
                             "; ".join(f"{a['label']}: {a['via']}" + (f", {a['rulings']} rulings" if a.get("rulings") else "")
                                       + (f", «{a['rubrica']}»" if "rubrica" in a.get("via", "") else "")
                                       for a in rite.get("articles") or [] if a["label"] in arts))}
    if set(arts) <= listed:
        entry["_already"] = rite.get("known") or []
    return entry


def proposals(data: Dict[str, Any], institutions: Dict[str, Any], known: Dict[str, Any],
              taxonomy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Every matter's proposals; the patterns are the taxonomy's terms as they stand (G4's whole-word fixes), else the
    map's."""
    existing = institutions.get("institutions") or []
    terms = {m["id"]: m.get("terms") for m in (taxonomy or {}).get("matters") or []}
    out: Dict[str, Any] = {
        "_about": ("Proposed from data/matter_map.json by scripts/matter_register.py; read by nothing in src/. "
                   "scripts/matter_register.py --apply writes into data/institution_laws.json and "
                   "data/rito_procedure.json the entries of the matters whose «review» in the map is «approved», "
                   "skipping those marked «_already» or «_unresolved»."),
        "institution_laws": [], "rito_procedure": []}
    for m in data.get("matters") or []:
        out["institution_laws"] += institution_proposals(m, existing, terms.get(m["id"]))
        r = rito_proposal(m, known, terms.get(m["id"]))
        if r:
            out["rito_procedure"].append(r)
    return out


def apply(data: Dict[str, Any], proposed: Dict[str, Any], institutions: Dict[str, Any],
          known: Dict[str, Any]) -> Dict[str, int]:
    """The approved matters' proposals into the two files' dicts (in place): {"institution_laws": n, "rito_procedure":
    n} written. A proposal «_already» or «_unresolved» is never written; the «_» keys are dropped."""
    approved = {m["id"] for m in data.get("matters") or [] if m.get("review") == "approved"}
    n = {"institution_laws": 0, "rito_procedure": 0}
    for e in proposed.get("institution_laws") or []:
        if e["_matter"] in approved and not e.get("_already") and not e.get("_unresolved"):
            institutions.setdefault("institutions", []).append({k: v for k, v in e.items() if not k.startswith("_")})
            n["institution_laws"] += 1
    ids = {p.get("id") for p in known.get("procedimenti") or []}
    for e in proposed.get("rito_procedure") or []:
        if e["_matter"] in approved and not e.get("_already") and e["id"] not in ids:
            known.setdefault("procedimenti", []).append({k: v for k, v in e.items() if not k.startswith("_")})
            n["rito_procedure"] += 1
    return n


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--out", default=PROPOSED)
    ap.add_argument("--apply", action="store_true", help="write the approved matters' entries into the data files")
    args = ap.parse_args(argv)
    data, institutions, known = _load(args.map), _load(INSTITUTION_LAWS), _load(RITO_PROCEDURE)
    proposed = proposals(data, institutions, known, _load(TAXONOMY))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(proposed, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"proposed: {len(proposed['institution_laws'])} institution_laws, {len(proposed['rito_procedure'])} "
          f"rito_procedure entries -> {args.out}")
    if args.apply:
        n = apply(data, proposed, institutions, known)
        with open(INSTITUTION_LAWS, "w", encoding="utf-8") as f:
            json.dump(institutions, f, ensure_ascii=False, indent=2)
            f.write("\n")
        with open(RITO_PROCEDURE, encoding="utf-8") as f:
            before = f.read()
        added = known["procedimenti"][len(json.loads(before).get("procedimenti") or []):]
        with open(RITO_PROCEDURE, "w", encoding="utf-8") as f:
            f.write(append_procedimenti(before, added))
        print(f"applied (approved matters only): {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
