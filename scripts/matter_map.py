"""The matter map (1 Dec 2026): for each matter of Flav's list (data/matter_taxonomy.json) what the graph says governs it
-- read-only, every line with its provenance -- and the review table for Flav. Nothing here enters the pipeline: the
register and rito_procedure.json entries are proposed from the map by scripts/matter_register.py, and applied only for
the matters the review approves.

Per matter, from the graph (the documents, their rubriche, the rulings' CITES edges):
  statutes        the primary documents (no manual, commentary, CCNL, contract template, form's instructions or
                  report: NOT_STATUTES) whose name or article rubriche carry the matter's terms (taxonomy «terms»,
                  regular expressions; the area's and the matter's «exclude_laws», register table ids, never read): «title_match», «rubriche_matched»
                  and the first rubriche, the register's law and family (family_gate.classify); a document with its
                  name matched or MIN_RUBRICHE rubriche matched, best weight first (weight_of), STATUTES_TOP at most;
                  the area's «exclude_codes» never read
  entry articles  (a) the articles most co-cited by the rulings on the matter -- the interpretation documents the
                  taxonomy's «rulings» query finds on section_fulltext (RULINGS_MAX at most), every article their
                  Sections CITE counted once per ruling, MIN_RULINGS rulings or more, the Cassation's boilerplate out
                  (vote_pool.BOILERPLATE) and the generic ones out: the matter's rulings cite it MIN_RATIO times as
                  often as the average matter's do at least (the matters that may cite its code: not the area's
                  «exclude_codes»; ratio_of) -- 3 Cost., 1362 c.c., 2729 c.c. are cited everywhere; ranked by rulings x
                  ln(ratio), ENTRY_TOP at most: «via» rulings, «rulings» the count, «ratio»; (b) the statutes'
                  articles whose rubrica carries a term (the special laws have no CITES edge), the most cited first,
                  then by the first term they carry (the taxonomy lists a matter's terms most specific first), then in
                  article order: «via» rubrica, the rubrica and the term it matched; procedure articles go to the rite
  rite            the procedure codes' articles (c.p.c., c.p.p., c.p.a., the processo tributario, the riti civili
                  semplificati, the giudice di pace penale) that the matter's rubriche or its rulings' CITES name (the
                  rulings alone: RITE_RULINGS rulings and RITE_RATIO, never the general procedure: RULING_PROCEDURE), each with
                  how; the rito (data/rito_procedure.json's ids) the most of them belong to (rito_of) -- none: the
                  area's («from») --, the area's rito when it differs («area_rito»), and the
                  rito_procedure.json entries that already list one of them («known»)
  headings        an article's rubrica is its titolo_articolo; without one, the Section's title -- a heading the ingest
                  generated (56 of the 100 statutes have only those, and some are wrong: 141 c.d.s. «Rilascio della
                  patente di servizio»): every item says which («heading»: rubrica | title), the table marks a title
                  †, and a garbled one (_GARBLED) is never read
  family          the family of the statutes, each weighted by weight_of (a code, or a law the register holds by a
                  module, votes for the area's family), else the area's: «from» says which

  run.sh scripts/matter_map.py --out data/matter_map.json --md docs/matter_map_review.md [--raw raw.json] [--matters id,id]
  python scripts/matter_map.py --from-raw raw.json --out ... --md ...       (the graph's reads saved by --raw: no graph)
  run.sh scripts/matter_map.py --from-json data/matter_map.json --md docs/matter_map_review.md      (table only)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TAXONOMY = os.path.join(ROOT, "data", "matter_taxonomy.json")
MIN_RULINGS = 3             # a co-cited entry article: cited by this many of the matter's rulings at least
MIN_RUBRICHE = 2            # a statute without its name matched: this many rubriche matched at least
STATUTES_TOP = 6
ENTRY_TOP = 8               # entry articles by the rulings
RUBRICA_TOP = 8             # entry articles by a rubrica (all statutes), RUBRICA_PER_STATUTE each at most
RUBRICA_PER_STATUTE = 4
RITE_TOP = 6
RULINGS_MAX = 300           # the rulings read per matter (best score first)
HITS_MAX = 3000             # the full-text hits read to find them
SHOWN_RUBRICHE = 6          # the rubriche a statute shows in the map
MIN_RATIO = 3.0             # an article by the rulings alone: the matter's rulings cite it this many times as often as the
                            # average matter's at least -- less is a generic one (3 Cost., 1362 c.c., 2729 c.c., 183 c.p.c.)
MIN_MATTERS = 10            # fewer matters with rulings (a taxonomy of a few): no ratio, the rulings count alone
RITE_RULINGS = 5            # a rite article by the rulings alone: this many rulings and RITE_RATIO at least (a few
RITE_RATIO = 5.0            # rulings on an execution or a jurisdiction point never make a matter's rite)
NAME_WEIGHT = 5             # a statute's name carrying a term counts as this many rubriche
# Documents typed primary that are no statute: contract templates and a form's instructions (by the register's table id),
# a manual, a report, a list of indicators (by the name); every «special» document (commentaries, manuals, CCNL) is out
NOT_STATUTES = ("contratti_tipo_locazione", "ade_modello_rli")
NOT_STATUTE_NAME = re.compile(r"^(?:MANUALE|RELAZIONE|ISTRUZIONI|Indicatori)\b", re.IGNORECASE)

PROCEDURE_CODES = ("c.p.c.", "c.p.p.", "c.p.a.")
# A ruling's own procedure -- costs, the judge's powers and the evidence, the judgment, the appeals and the Cassation --
# and the general procedure every rite shares (the c.p.c. before the lavoro's 409 but the rito semplificato's 281-decies
# and following; the c.p.p. before the misure cautelari's 272) are cited by rulings of every matter: never a rite by the
# rulings alone (a rubrica that carries a term still is)
RULING_PROCEDURE = {"c.p.c.": ((1, 408),),
                    "c.p.p.": ((1, 271), (521, 546), (568, 647)),
                    "c.p.a.": ((88, 88), (91, 112))}
SEMPLIFICATO = re.compile(r"^281-(?:decies|undecies|duodecies|terdecies)$")
PROCEDURE_LAWS = ("processo_tributario", "riti_semplificati_150_2011", "giudice_pace_penale_274_2000")
REVIEW_STATES = ("pending", "approved", "rejected")
# A heading that is no Italian text: the ingest's generated title gone wrong (42 Sections of the CCII, the legge
# fallimentare, the TUB ... hold a model's Chinese chatter, 1 Dec 2026) -- never read
_GARBLED = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]")

DOCS_QUERY = ("MATCH (d:Document) WHERE d.document_type = 'primary' "
              "AND coalesce(d.visibility, 'public') = 'public' "
              "RETURN d.id AS id, d.name AS name, d.document_type AS type")
RUBRICHE_QUERY = ("MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.id IN $ids "
                  "RETURN d.id AS doc, s.name AS name, s.titolo_articolo AS rubrica, s.title AS title")
RULING_IDS_QUERY = ("CALL db.index.fulltext.queryNodes('section_fulltext', $q) YIELD node, score "
                    "WITH node, score LIMIT $hits "
                    "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'interpretation' "
                    "WITH d, max(score) AS score RETURN d.id AS id ORDER BY score DESC LIMIT $rulings")
CITES_QUERY = ("MATCH (d:Document)-[:CONTAINS]->(:Section)-[c:CITES]->() WHERE d.id IN $ids "
               "AND c.code IS NOT NULL AND c.article IS NOT NULL "
               "RETURN c.code AS code, c.article AS article, count(DISTINCT d) AS k ORDER BY k DESC, code, article")


# --- labels and laws ----------------------------------------------------------------------------------------------------

def article_number(section_name: Any) -> str:
    """A Section's article number as the pipeline writes it («1453», «21-bis»; «59.3» -> «59»), "" for a section that
    is no article."""
    from src.rag import defensive_generation as dg
    m = dg._ARTICLE_SECTION_RE.match(str(section_name or "").strip())
    return dg._article_num(m.group(1) + (m.group(2) or "")) if m else ""


def sigla(doc_name: str) -> str:
    """The code a document's articles are labelled with («c.c.» for the Codice Civile), else the document's name."""
    from src.rag.plan_then_write import _code_key
    return _code_key(" ".join(str(doc_name or "").split()))


def label(number: str, doc_name: str) -> str:
    """The article's label as the grader writes it -- «1453 c.c.», «73 d.P.R. 309/1990» (the citation of an archive
    name corpus_expected maps), else «10 Codice degli Appalti 2026»."""
    from src.rag import corpus_laws
    code = sigla(doc_name)
    if code != " ".join(str(doc_name or "").split()):
        return f"{number} {code}"
    return f"{number} {corpus_laws.citation_of(doc_name) or code}"


def law_of(doc_name: str) -> Dict[str, str]:
    """{law (the citation, the code's sigla, else the name), law_id (the register's table id, "" for a code or an
    unregistered law), family (the register's, "codice" for a code, "" unregistered)}."""
    from src.rag import corpus_laws, family_gate
    fam, law_id = family_gate.classify(doc_name, doc_name)
    code = sigla(doc_name)
    is_code = code != " ".join(str(doc_name or "").split())
    return {"law": code if is_code else (corpus_laws.citation_of(doc_name) or doc_name),
            "law_id": "" if is_code else str(law_id or ""),
            "family": "codice" if is_code else (str(fam) if law_id else "")}


def is_procedure(code_or_law_id: str) -> bool:
    return code_or_law_id in PROCEDURE_CODES or code_or_law_id in PROCEDURE_LAWS


def _lead(number: str) -> int:
    m = re.match(r"(\d+)", str(number or ""))
    return int(m.group(1)) if m else -1


def ruling_procedure(number: str, code: str) -> bool:
    """The article is a ruling's own procedure or the general one (RULING_PROCEDURE)."""
    if code == "c.p.c." and SEMPLIFICATO.match(str(number or "")):
        return False
    n = _lead(number)
    return any(lo <= n <= hi for lo, hi in RULING_PROCEDURE.get(code, ()))


def rito_of(number: str, code: str, law_id: str = "") -> str:
    """The rito of data/rito_procedure.json a procedure article belongs to: c.p.p. penale, the d.lgs. 274/2000
    penale_gdp, c.p.a. amministrativo, the processo tributario tributario, the c.p.c. 409-447 lavoro (447-bis, the
    locazioni's, civile), 473-bis and 706-711 (the separazione's before the d.lgs. 149/2022) famiglia, 474-632 esecuzione, the rest of the c.p.c. and the riti semplificati
    civile; "" for no procedure article."""
    n = _lead(number)
    if code == "c.p.p.":
        return "penale"
    if law_id == "giudice_pace_penale_274_2000":
        return "penale_gdp"
    if code == "c.p.a.":
        return "amministrativo"
    if law_id == "processo_tributario":
        return "tributario"
    if law_id == "riti_semplificati_150_2011":
        return "civile"
    if code == "c.p.c.":
        if 409 <= n <= 447 and not str(number).startswith("447-bis"):
            return "lavoro"
        if str(number).startswith("473-bis") or 706 <= n <= 711:
            return "famiglia"
        if 474 <= n <= 632:
            return "esecuzione"
        return "civile"
    return ""


# --- the graph (read-only) ----------------------------------------------------------------------------------------------

def is_statute(doc_name: str) -> bool:
    """Not a contract template, a form's instructions, a manual, a report or a list of indicators (NOT_STATUTES)."""
    return not NOT_STATUTE_NAME.match(doc_name or "") and law_of(doc_name)["law_id"] not in NOT_STATUTES


def read_documents(session) -> List[Dict[str, Any]]:
    docs = [{"id": r["id"], "name": " ".join(str(r["name"] or "").split()), "type": r.get("type")}
            for r in session.run(DOCS_QUERY).data() if r.get("id") and r.get("name")]
    return [d for d in docs if is_statute(d["name"])]


def read_rubriche(session, doc_ids: Sequence[str]) -> Dict[str, List[Tuple[str, str, str]]]:
    """{doc id: [(number, rubrica, «rubrica» | «title»)]} in article order, each number once (its first section): the
    rubrica titolo_articolo, else the section's title."""
    out: Dict[str, Dict[str, Tuple[str, str, str]]] = defaultdict(dict)
    for r in session.run(RUBRICHE_QUERY, ids=list(doc_ids)).data():
        number = article_number(r.get("name"))
        text = " ".join(str(r.get("rubrica") or "").split())
        how = "rubrica"
        if not text:
            text, how = " ".join(str(r.get("title") or "").split()), "title"
        if number and text and number not in out[r["doc"]]:
            out[r["doc"]][number] = (number, text, how)
    return {d: sorted(rows.values(), key=lambda x: (_lead(x[0]), x[0])) for d, rows in out.items()}


def read_rulings(session, query: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """(the ruling ids the query finds, best first; their CITES rows {code, article, k})."""
    ids = [r["id"] for r in session.run(RULING_IDS_QUERY, q=query, hits=HITS_MAX, rulings=RULINGS_MAX).data()
           if r.get("id")]
    rows = session.run(CITES_QUERY, ids=ids).data() if ids else []
    return ids, rows


# --- one matter ---------------------------------------------------------------------------------------------------------

def compiled(terms: Sequence[str]) -> List[Tuple[str, "re.Pattern"]]:
    return [(t, re.compile(t, re.IGNORECASE)) for t in terms or []]


def term_of(text: str, rx: Sequence[Tuple[str, "re.Pattern"]]) -> str:
    """The first term the text carries, "" none."""
    return next((t for t, r in rx if r.search(text or "")), "")


def excluded(doc_name: str, exclude: Sequence[str]) -> bool:
    """The document's code sigla or register table id is in the exclusions (the area's codes, the matter's laws)."""
    ex = set(exclude or ())
    return sigla(doc_name) in ex or bool(ex & {law_of(doc_name)["law_id"]} - {""})


def weight_of(statute: Dict[str, Any]) -> float:
    """How much a statute speaks of the matter: (rubriche matched + NAME_WEIGHT for its name) / sqrt(its articles)
    -- a code's 20 rubriche among 8000 articles weigh less than a special law's 5 among 270."""
    hits = statute["rubriche_matched"] + (NAME_WEIGHT if statute["title_match"] else 0)
    return round(hits / max(1, statute.get("articles") or 1) ** 0.5, 3)


def find_statutes(rx, docs: Sequence[Dict[str, Any]], rubriche: Dict[str, List[Tuple[str, str, str]]],
                  exclude: Sequence[str]) -> List[Dict[str, Any]]:
    """Every document (but the excluded codes and laws) whose name or rubriche carry a term: {document, doc_id, law,
    law_id, family, title_match (the term), rubriche_matched, articles, weight, rubriche [[number, heading, term,
    rubrica | title]] (all)}; the heaviest first (weight_of)."""
    out = []
    for d in docs:
        if excluded(d["name"], exclude):
            continue
        title = term_of(d["name"], rx)
        hits = [[n, text, term_of(text, rx), how] for n, text, how in rubriche.get(d["id"]) or []
                if not _GARBLED.search(text) and term_of(text, rx)]
        if not title and not hits:
            continue
        s = {"document": d["name"], "doc_id": d["id"], **law_of(d["name"]), "title_match": title,
             "rubriche_matched": len(hits), "articles": len(rubriche.get(d["id"]) or []), "rubriche": hits}
        s["weight"] = weight_of(s)
        out.append(s)
    out.sort(key=lambda s: (-s["weight"], s["document"]))
    return out


def kept_statutes(found: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    strong = [s for s in found if s["title_match"] or s["rubriche_matched"] >= MIN_RUBRICHE]
    return (strong or list(found))[:STATUTES_TOP]


def cited_label(code: str, article: str) -> str:
    from src.rag.article_suffix import normalize_number
    return f"{normalize_number(str(article).strip().lower())} {str(code).strip()}"


def _cited(rows: Sequence[Dict[str, Any]]) -> Iterable[Tuple[str, str, str, int]]:
    """(label, code, number, rulings) of the CITES rows cited by MIN_RULINGS rulings or more, each label once."""
    from src.rag.article_suffix import normalize_number
    seen = set()
    for r in rows or []:
        code, number = str(r.get("code") or "").strip(), normalize_number(str(r.get("article") or "").strip().lower())
        k = int(r.get("k") or 0)
        lab = f"{number} {code}"
        if code and number and k >= MIN_RULINGS and lab not in seen:
            seen.add(lab)
            yield lab, code, number, k


def cited_counts(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """{label: the rulings that cite it} -- every CITES row, no threshold."""
    from src.rag.article_suffix import normalize_number
    out: Dict[str, int] = {}
    for r in rows or []:
        code, number = str(r.get("code") or "").strip(), normalize_number(str(r.get("article") or "").strip().lower())
        if code and number:
            out.setdefault(f"{number} {code}", int(r.get("k") or 0))
    return out


def base_rates(per_matter: Dict[str, Dict[str, Any]], taxonomy: Dict[str, Any]) -> Dict[str, float]:
    """{label: the average share of a matter's rulings that cite it} over the matters that may cite its code (their
    area does not exclude it) and have rulings -- the yardstick of ratio_of."""
    areas = taxonomy["areas"]
    total: Dict[str, float] = defaultdict(float)
    code_of: Dict[str, str] = {}
    for m in taxonomy["matters"]:
        r = per_matter.get(m["id"]) or {}
        n = len(r.get("ids") or [])
        if not n:
            continue
        for lab, k in cited_counts(r.get("cites") or []).items():
            total[lab] += k / n
            code_of[lab] = lab.split(" ", 1)[1]
    eligible: Dict[str, int] = defaultdict(int)
    for m in taxonomy["matters"]:
        if (per_matter.get(m["id"]) or {}).get("ids"):
            ex = set(areas[m["area"]].get("exclude_codes") or ())
            for code in set(code_of.values()) - ex:
                eligible[code] += 1
    return {lab: total[lab] / max(1, eligible[code_of[lab]]) for lab in total}


def ratio_of(k: int, n_rulings: int, base: float) -> float:
    """How many times as often the matter's rulings cite the article as the average matter's (base_rates)."""
    return round((k / n_rulings) / base, 1) if n_rulings and base else 0.0


def co_cited(rows: Sequence[Dict[str, Any]], exclude: Sequence[str], base: Optional[Dict[str, float]] = None,
             n_rulings: int = 0) -> List[Dict[str, Any]]:
    """The CITES rows as [{label, code, number, rulings, ratio, score}] -- the boilerplate and the excluded codes out,
    MIN_RULINGS or more, MIN_RATIO or more (ratio_of over base_rates) -- the most specific first: rulings x ln(ratio).
    Without base rates (a matter mined alone) no ratio: by the rulings."""
    from math import log
    from src.rag.vote_pool import BOILERPLATE
    out = []
    for lab, code, number, k in _cited(rows):
        if (number, code) in BOILERPLATE or code in set(exclude or ()):
            continue
        ratio = ratio_of(k, n_rulings, (base or {}).get(lab, 0.0)) if base else 0.0
        if base and ratio < MIN_RATIO:
            continue
        out.append({"label": lab, "code": code, "number": number, "rulings": k, "ratio": ratio,
                    "score": round(k * log(ratio), 1) if ratio > 1 else 0.0})
    out.sort(key=lambda c: (-c["score"], -c["rulings"], c["label"]))
    return out


def rubrica_of(lab_number: str, code: str, docs: Sequence[Dict[str, Any]],
               rubriche: Dict[str, List[Tuple[str, str, str]]]) -> Tuple[str, str]:
    """(the article's heading, rubrica | title) in its code's documents; ("", "") none or garbled."""
    for d in docs:
        if sigla(d["name"]) == code:
            hit = next(((t, how) for n, t, how in rubriche.get(d["id"]) or [] if n == lab_number), None)
            if hit and not _GARBLED.search(hit[0]):
                return hit
    return "", ""


def build(matter: Dict[str, Any], area: Dict[str, Any], docs: Sequence[Dict[str, Any]],
          rubriche: Dict[str, List[Tuple[str, str, str]]], ruling_ids: Sequence[str],
          cites: Sequence[Dict[str, Any]], known: Optional[Dict[str, Any]] = None,
          base: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """One matter's line of the map (module docstring), its provenance on every item; «base» from base_rates over the
    whole taxonomy."""
    rx = compiled(matter.get("terms") or [])
    exclude = list(area.get("exclude_codes") or [])
    found = find_statutes(rx, docs, rubriche, exclude + list(area.get("exclude_laws") or [])
                          + list(matter.get("exclude_laws") or []))
    statutes = kept_statutes(found)
    co = co_cited(cites, exclude, base, len(ruling_ids))
    by_rulings = cited_counts(cites)        # every article the rulings cite: the rubrica entries' order and counts

    def ratio(lab: str) -> float:
        return ratio_of(by_rulings.get(lab, 0), len(ruling_ids), (base or {}).get(lab, 0.0)) if base else 0.0
    order = {t: i for i, t in enumerate(matter.get("terms") or [])}

    entry: List[Dict[str, Any]] = []
    for c in co:
        if is_procedure(c["code"]) or len([e for e in entry if e["via"] == "rulings"]) >= ENTRY_TOP:
            continue
        rub, how = rubrica_of(c["number"], c["code"], docs, rubriche)
        entry.append({"label": c["label"], "via": "rulings", "rulings": c["rulings"], "ratio": c["ratio"],
                      "rubrica": rub, "heading": how, "term": term_of(rub, rx)})
    taken = {e["label"] for e in entry}
    added = 0
    for s in statutes:
        if is_procedure(s["law"]) or is_procedure(s["law_id"]):
            continue
        hits = sorted(s["rubriche"], key=lambda h: (-by_rulings.get(label(h[0], s["document"]), 0),
                                                     order.get(h[2], len(order))))
        per = 0
        for number, text, term, how in hits:
            lab = label(number, s["document"])
            if lab in taken or per >= RUBRICA_PER_STATUTE or added >= RUBRICA_TOP:
                continue
            entry.append({"label": lab, "via": "rubrica", "rulings": by_rulings.get(lab, 0),
                          "ratio": ratio(lab), "rubrica": text, "heading": how, "term": term,
                          "document": s["document"]})
            taken.add(lab)
            per += 1
            added += 1

    rite_items: Dict[str, Dict[str, Any]] = {}
    for s in found:
        if not (is_procedure(s["law"]) or is_procedure(s["law_id"])):
            continue
        for number, text, term, how in s["rubriche"]:
            lab = label(number, s["document"])
            rite_items.setdefault(lab, {"label": lab, "rubrica": text, "heading": how, "term": term,
                                        "rulings": by_rulings.get(lab, 0),
                                        "ratio": ratio(lab), "via": "rubrica",
                                        "rito": rito_of(number, s["law"], s["law_id"])})
    for c in co:
        if is_procedure(c["code"]) and (c["label"] in rite_items or (
                not ruling_procedure(c["number"], c["code"]) and c["rulings"] >= RITE_RULINGS
                and (not base or c["ratio"] >= RITE_RATIO))):
            rub, how = rubrica_of(c["number"], c["code"], docs, rubriche)
            item = rite_items.setdefault(c["label"], {"label": c["label"], "rubrica": rub, "heading": how,
                                                      "term": "", "rulings": c["rulings"], "via": "rulings",
                "rito": rito_of(c["number"], c["code"]), "ratio": c["ratio"]})
            if item["via"] == "rubrica":
                item["via"], item["rulings"], item["ratio"] = "rubrica + rulings", c["rulings"], c["ratio"]
    rite_list = sorted(rite_items.values(), key=lambda x: (-(x["rulings"] + (5 if "rubrica" in x["via"] else 0)),
                                                            x["label"]))[:RITE_TOP]
    weight: Dict[str, int] = defaultdict(int)
    for x in rite_list:
        if x["rito"]:
            weight[x["rito"]] += x["rulings"] + (5 if "rubrica" in x["via"] else 0)
    rito = max(sorted(weight), key=lambda r: weight[r]) if weight else ""
    rite = {"rito": rito or area.get("rito") or "", "from": "articles" if rito else "the area's (no procedure article of its own)",
            "weights": dict(weight), "articles": rite_list,
            "known": known_entries([x["label"] for x in rite_list], known)}
    if area.get("rito") and rito and rito != area["rito"]:
        rite["area_rito"] = area["rito"]

    area_family = area.get("family") or ""
    fam_weight: Dict[str, float] = defaultdict(float)
    fam_from: Dict[str, str] = {}
    for s in statutes:
        fam = area_family if s["family"] in ("codice", "modulo") else (s["family"] if s["law_id"] else "")
        if not fam:
            continue
        fam_weight[fam] += s["weight"]
        fam_from.setdefault(fam, f"{s['document']} ({'the area family, a code' if s['family'] == 'codice' else 'the area family, a module law' if s['family'] == 'modulo' else 'register family'}"
                                 f"; {s['rubriche_matched']} rubriche{', name matched' if s['title_match'] else ''})")
    best = max(sorted(fam_weight), key=lambda f: fam_weight[f]) if fam_weight else ""
    family = ({"value": best, "from": fam_from[best], "weights": {f: round(w, 3) for f, w in fam_weight.items()}}
              if best else {"value": area_family, "from": "the area's family (no registered statute)"})
    family["area_family"] = area_family

    return {"id": matter["id"], "area": matter["area"], "area_name": area.get("name") or "", "matter": matter["name"],
            "terms": list(matter.get("terms") or []), "rulings_query": matter.get("rulings") or "",
            "family": family,
            "statutes": [{k: v for k, v in s.items() if k != "rubriche"} | {"rubriche": s["rubriche"][:SHOWN_RUBRICHE]}
                         for s in statutes],
            "statutes_also": [{"document": s["document"], "rubriche_matched": s["rubriche_matched"],
                               "title_match": s["title_match"]} for s in found if s not in statutes][:8],
            "entry_articles": entry, "rite": rite,
            "rulings": {"matched": len(ruling_ids), "max": RULINGS_MAX, "co_cited": len(co)},
            "review": "pending"}


def known_entries(labels: Sequence[str], known: Optional[Dict[str, Any]]) -> List[str]:
    """The data/rito_procedure.json entries that already list one of the labels: «riti.<id>» / «procedimenti.<id>»."""
    out: List[str] = []
    k = known or {}
    for rid, r in (k.get("riti") or {}).items():
        if set(labels) & set(r.get("articles") or []):
            out.append(f"riti.{rid}")
    for p in k.get("procedimenti") or []:
        if set(labels) & set(p.get("articles") or []):
            out.append(f"procedimenti.{p.get('id')}")
    return out


# --- the map and the review table ---------------------------------------------------------------------------------------

def read_all(session, taxonomy: Dict[str, Any], log=print) -> Dict[str, Any]:
    """Everything the map reads from the graph: the statutes, their rubriche, and every matter's rulings and their
    CITES rows (all the matters: the base rates need them) -- saved by --raw, rebuilt by --from-raw."""
    t0 = time.time()
    docs = read_documents(session)
    rubriche = read_rubriche(session, [d["id"] for d in docs])
    log(f"{len(docs)} documents, {sum(len(v) for v in rubriche.values())} articles with a rubrica or title "
        f"({round(time.time() - t0, 1)} s)")
    rulings: Dict[str, Dict[str, Any]] = {}
    for m in taxonomy["matters"]:
        t1 = time.time()
        try:
            ids, cites = read_rulings(session, m.get("rulings") or "")
            error = ""
        except Exception as exc:        # noqa: BLE001 -- a query the index refuses: the rubriche alone, said
            ids, cites, error = [], [], f"{type(exc).__name__}: {exc}"[:300]
        rulings[m["id"]] = {"ids": ids, "cites": cites, "error": error}
        log(f"{m['id']}: rulings {len(ids)}, {len(cites)} articles cited ({round(time.time() - t1, 1)} s)"
            f"{' ' + error if error else ''}")
    return {"date": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "docs": docs,
            "rubriche": rubriche, "rulings": rulings}


def mine(session, taxonomy: Dict[str, Any], only: Sequence[str] = (), log=print) -> Dict[str, Any]:
    return build_all(read_all(session, taxonomy, log), taxonomy, only, log)


def build_all(raw: Dict[str, Any], taxonomy: Dict[str, Any], only: Sequence[str] = (), log=print) -> Dict[str, Any]:
    """The map from the graph's reads (read_all)."""
    docs, rubriche = raw["docs"], raw["rubriche"]
    with open(os.path.join(ROOT, "data", "rito_procedure.json"), encoding="utf-8") as f:
        known = json.load(f)
    areas = taxonomy["areas"]
    per = raw["rulings"]
    matters = sum(1 for m in taxonomy["matters"] if (per.get(m["id"]) or {}).get("ids"))
    base = base_rates(per, taxonomy) if matters >= MIN_MATTERS else None
    if base is None:
        log(f"{matters} matters with rulings, fewer than {MIN_MATTERS}: no ratio, the rulings count alone")
    out = []
    for m in taxonomy["matters"]:
        if only and m["id"] not in only:
            continue
        r = per.get(m["id"]) or {"ids": [], "cites": [], "error": "not read"}
        line = build(m, areas[m["area"]], docs, rubriche, r["ids"], r["cites"], known, base)
        if r.get("error"):
            line["rulings"]["error"] = r["error"]
        out.append(line)
        log(f"{m['id']}: {len(line['statutes'])} statutes, {len(line['entry_articles'])} entry articles, rite "
            f"{line['rite']['rito'] or '-'}, rulings {len(r['ids'])}")
    return {"_about": ("The matter map, mined from the graph by scripts/matter_map.py (read-only) from "
                       "data/matter_taxonomy.json: per matter its family, statutes, entry articles and rite, each item "
                       "with its provenance (the rubriche matched and their term, the rulings count). Not read by the "
                       "pipeline: scripts/matter_register.py proposes the register and rito_procedure.json entries from "
                       "it and applies only the matters whose «review» is «approved» (pending, approved, rejected)."),
            "mined": {"date": raw.get("date") or "", "documents": len(docs),
                      "articles": sum(len(v) for v in rubriche.values()), "matters_with_rulings": matters,
                      "settings": {"MIN_RULINGS": MIN_RULINGS, "MIN_RUBRICHE": MIN_RUBRICHE, "RULINGS_MAX": RULINGS_MAX,
                                   "MIN_RATIO": MIN_RATIO, "MIN_MATTERS": MIN_MATTERS, "STATUTES_TOP": STATUTES_TOP, "ENTRY_TOP": ENTRY_TOP,
                                   "RUBRICA_TOP": RUBRICA_TOP,
                                   "RITE_RULINGS": RITE_RULINGS, "RITE_RATIO": RITE_RATIO},
                      "seconds": raw.get("seconds")},
            "matters": out}


def _cell(text: Any) -> str:
    return " ".join(str(text or "").split()).replace("|", "\\|")


def review_table(data: Dict[str, Any]) -> str:
    """The review table: one line per matter, its provenance shown."""
    mined = data.get("mined") or {}
    lines = [f"# Matter map — review ({len(data.get('matters') or [])} matters)", "",
             f"Mined {mined.get('date', '')} from the graph ({mined.get('documents', '?')} documents, "
             f"{mined.get('articles', '?')} articles) by `scripts/matter_map.py`; source `data/matter_map.json`. "
             "Nothing here is in the pipeline: a matter's register and rito_procedure.json entries are applied "
             "(`scripts/matter_register.py --apply`) only once its `review` in the json says `approved`.", "",
             "How to read a cell: **statutes** — document (rubriche matched; *name* = its name carries a term); "
             "**entry articles** — label (R k ×r = cited by k of the matter's rulings, r times as often as by the "
             f"average matter's, over the {mined.get('matters_with_rulings', '?')} matters; «rubrica» = the rubrica "
             "that carries a term); **rite** — rito, then its articles with the same marks (⚠ area: the area's usual "
             "rito, when the mined one differs); **rulings** — the rulings the matter's query found (at most "
             f"{RULINGS_MAX}). An article by the rulings alone needs ×{MIN_RATIO:g} at least: below, it is "
             "generic (3 Cost., 1362 c.c.) and left out. Rubrica entries come most cited first, then by the first term "
             "they carry, in the taxonomy's order. † marks a heading the ingest generated, the article having no "
             "official rubrica in the graph (56 of the 100 statutes have only those; some are wrong: check them).", "",
             "| # | area | matter | family (from) | statutes | entry articles | rite | rulings | review |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, m in enumerate(data.get("matters") or [], 1):
        fam = m.get("family") or {}
        fam_cell = f"**{fam.get('value', '')}** ({fam.get('from', '')})"
        st = "; ".join(f"{s['document']} ({s['rubriche_matched']}{', *name*' if s.get('title_match') else ''})"
                       for s in m.get("statutes") or []) or "—"
        def h(x):           # the heading, † when the ingest generated it (no official rubrica)
            return f"«{x['rubrica']}»" + ("†" if x.get("heading") == "title" else "")

        def r_of(x):
            return f"R {x['rulings']}" + (f" ×{x['ratio']:g}" if x.get("ratio") else "")
        ent = "; ".join(
            f"{e['label']} ({r_of(e)})" if e["via"] == "rulings" and not e.get("term") else
            f"{e['label']} ({r_of(e)}, {h(e)})" if e["via"] == "rulings" else
            f"{e['label']} ({h(e)}{', ' + r_of(e) if e.get('rulings') else ''})"
            for e in m.get("entry_articles") or []) or "—"
        rite = m.get("rite") or {}
        arts = "; ".join(f"{a['label']} ({r_of(a) if a.get('rulings') else ''}"
                         f"{', ' if a.get('rulings') and 'rubrica' in a['via'] else ''}"
                         f"{h(a) if 'rubrica' in a['via'] else ''})"
                         for a in rite.get("articles") or [])
        rite_cell = (f"**{rite.get('rito') or '—'}**{' ⚠ area: ' + rite['area_rito'] if rite.get('area_rito') else ''}"
                     f": {arts}" if arts else f"{rite.get('rito') or '—'} (the area's)") + (
            f" — already in {', '.join(rite['known'])}" if rite.get("known") else "")
        rul = m.get("rulings") or {}
        lines.append(f"| {i} | {_cell(m.get('area_name'))} | {_cell(m.get('matter'))} | {_cell(fam_cell)} | {_cell(st)} | "
                     f"{_cell(ent)} | {_cell(rite_cell)} | {rul.get('matched', 0)}"
                     f"{' (query failed)' if rul.get('error') else ''} | {m.get('review', 'pending')} |")
    lines += ["", "The terms each matter was mined with are in `data/matter_taxonomy.json` (and repeated per matter in "
              "the json, with every rubrica matched and the term that matched it)."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--taxonomy", default=TAXONOMY)
    ap.add_argument("--out", help="the map (json)")
    ap.add_argument("--md", help="the review table (markdown)")
    ap.add_argument("--matters", help="comma-separated matter ids (default: all)")
    ap.add_argument("--from-json", help="the review table of an earlier map (no graph)")
    ap.add_argument("--raw", help="also save the graph's reads (json) for --from-raw")
    ap.add_argument("--from-raw", help="the map from the reads an earlier --raw saved (no graph)")
    args = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)    # noqa: E731
    if args.from_json:
        with open(args.from_json, encoding="utf-8") as f:
            data = json.load(f)
    else:
        with open(args.taxonomy, encoding="utf-8") as f:
            taxonomy = json.load(f)
        only = [x.strip() for x in (args.matters or "").split(",") if x.strip()]
        if args.from_raw:
            with open(args.from_raw, encoding="utf-8") as f:
                raw = json.load(f)
        else:
            import neo4j
            from src.rag.main import NEO4J_DATABASE, driver
            with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
                raw = read_all(session, taxonomy, log)
            if args.raw:
                with open(args.raw, "w", encoding="utf-8") as f:
                    json.dump(raw, f, ensure_ascii=False)
        data = build_all(raw, taxonomy, only, log)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
                f.write("\n")
    table = review_table(data)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(table)
    else:
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
