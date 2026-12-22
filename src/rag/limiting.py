"""79.19.37.1 addendum (Flav, 4 Dec): exceptions travel with their rule -- lever 1a of the 3 Dec note («B»; counted on
79.19.37 by scripts/limiting_articles.py, then on the 48 saved answers).

For each article the writer is handed as a line or a «Confermato» (the rule), the articles of the same Capo or Sezione
(Unit SEZIONE | CAPO -[:HAS_ARTICLE]-> Section) whose text limits another (LIMIT_RE: «non si applica», «non si
applicano», «salvo quanto disposto», «salvo il disposto») and names the rule -- the stricter rule Flav chose on 4 Dec:
  - its text names the rule's number after «art.», «artt.», «articolo», «articoli» (a list too: «articoli 1153, 1154 e
    1155»);
  - or «articoli precedenti» with the rule before it in the unit («tre articoli precedenti»: among the three right
    before it; «articolo precedente»: the rule right before it, or the nearest one with no suffix);
  - or «presente capo» / «presente sezione» with the unit they share a Capo / a Sezione.
The adjacency alone (the brief of 79.19.37) would have added 156 texts to the 36 tiered answers of 2-3 Dec, median 4 an
answer -- 1222 c.c. beside 1218 in 15, 626 and 639-ter c.p. beside theft in 13, the homicide Capo's 578 … 592 c.p. in
9. This rule, on the graph (scratch recount): 18 texts on the 48 answers, at most 2 an answer -- 1156 c.c. with 1153
c.c. in 5 of the 6 lent-car answers, 626 c.p. with 625 (4), 114 with 110, 84 with 83, 590-sexies with 589 / 590,
639-ter with 629 c.p. (2 each), 415 with 413 c.p.c. (1).

opinion_writer.limiting_material hands them over under «Confermati» with the status «limita art. N».
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import suffixes_full as _sx

LIMIT_RE = re.compile(r"\bnon\s+si\s+applica(?:no)?\b|\bsalvo\s+quanto\s+disposto\b|\bsalvo\s+il\s+disposto\b",
                      re.IGNORECASE)
# «articoli precedenti», with its count when it has one («dai tre articoli precedenti»: 58-bis c.p. -- the three before
# it, never 40-43 c.p. of the same Capo)
PRECEDENTI_RE = re.compile(r"\b(?:(due|tre|quattro|cinque|sei|sette|otto|nove|dieci|\d+)\s+)?articoli\s+precedenti\b",
                           re.IGNORECASE)
COUNT_WORDS = {"due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9, "dieci": 10}
PRECEDENTE_RE = re.compile(r"\barticolo\s+precedente\b", re.IGNORECASE)
PRESENTE_RE = {"CAPO": re.compile(r"\bpresente\s+capo\b", re.IGNORECASE),
               "SEZIONE": re.compile(r"\bpresente\s+sezione\b", re.IGNORECASE)}
SUFFIXES = ("bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "novies", "decies", "undecies",
            "duodecies", "terdecies")
_SUFFIX_ALT = "|".join(SUFFIXES)
_NUM_RE = re.compile(rf"^(\d+)(?:\s*-?\s*({_SUFFIX_ALT}))?(?:\.|$)", re.IGNORECASE)
# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the same with the shared full list (suffixes_full.ALT)
_NUM_FULL_RE = re.compile(rf"^(\d+)(?:\s*-?\s*({_sx.ALT}))?(?:\.|$)", re.IGNORECASE)


def _alt() -> str:
    return _sx.ALT if _sx.on() else _SUFFIX_ALT
# each Capo / Sezione holding a rule, once, with the rules it holds and its sections' texts (a unit holding ten of the
# rules is read once, not ten times)
QUERY = ("UNWIND $items AS it "
         "MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) WHERE s.name = it.num OR s.name STARTS WITH it.num + '.' "
         "MATCH (u:Unit)-[:HAS_ARTICLE]->(s) WHERE u.level IN ['SEZIONE', 'CAPO'] "
         "WITH u, collect(DISTINCT it.label) AS rules "
         "MATCH (u)-[:HAS_ARTICLE]->(t:Section) "
         "RETURN elementId(u) AS unit, u.level AS level, rules, t.name AS name, t.plain_text AS text")


def number_of(section_name: Any) -> str:
    """«1156», «1156.1.0», «62 bis» -> «1156», «62-bis»; "" for any other name."""
    full = _sx.on()                 # 79.19.40.55.1 (Repair 3): «novies» read as «nonies»
    m = (_NUM_FULL_RE if full else _NUM_RE).match(str(section_name or "").strip())
    if not m:
        return ""
    suffix = (_sx.canonical(m.group(2)) if full else m.group(2).lower()) if m.group(2) else ""
    return m.group(1) + (f"-{suffix}" if suffix else "")


def order(number: str) -> float:
    """An article number in the code's order: «1156» 1156.0, «62-bis» 62.01."""
    if _sx.on():                    # 79.19.40.55.1 (Repair 3)
        m = re.match(rf"(\d+)(?:-({_sx.ALT}))?$", str(number or ""))
        return int(m.group(1)) + _sx.position(m.group(2)) / 100 if m else float("inf")
    m = re.match(rf"(\d+)(?:-({_SUFFIX_ALT}))?$", str(number or ""))
    if not m:
        return float("inf")
    return int(m.group(1)) + ((SUFFIXES.index(m.group(2)) + 1) / 100 if m.group(2) else 0)


def names_number(text: str, number: str) -> bool:
    """The text names the article «number» after «art.», «artt.», «articolo», «articoli» -- alone or in a list
    («articoli 1153, 1154 e 1155») -- never as the start of a longer number or of a suffixed one («115» in «1153» or
    «115-bis»)."""
    alt = _alt()                    # 79.19.40.55.1 (Repair 3): the shared full list with the switch on
    m = re.match(rf"(\d+)(?:-({alt}))?$", str(number or ""))
    if not m:
        return False
    suffix = m.group(2)
    if suffix and _sx.on() and _sx.canonical(suffix) == "nonies":      # «nonies» and «novies» both
        suffix = "(?:nonies|novies)"
    num = m.group(1) + (rf"\s*-?\s*{suffix}" if suffix else "")
    item = rf"\d+(?:\s*-?\s*(?:{alt}))?"
    tail = r"(?!\d)" + ("" if m.group(2) else rf"(?!\s*-?\s*(?:{alt})\b)")
    return bool(re.search(rf"\bart(?:icol[oi]|t?\.)\s*(?:n\.\s*)?(?:{item}\s*(?:,|\be\b|\bed\b|\bo\b)\s*)*{num}{tail}",
                          text or "", re.IGNORECASE))


def why_names(text: str, rule: str, number: str, level: str, siblings: Sequence[str]) -> str:
    """Why the limiting article's text («number», in a unit of «level» with «siblings») names the rule: «articolo»,
    «articoli precedenti» (the rule before it in the unit; «tre articoli precedenti»: among the three right before it),
    «articolo precedente» (the rule right before it -- or the nearest one with no suffix: 626 c.p.'s «articolo
    precedente» is 625, written before 625-bis was inserted), «presente capo» / «presente sezione»; "" when it does
    not."""
    if names_number(text, rule):
        return "articolo"
    before = sorted((n for n in siblings if order(n) < order(number)), key=order)
    for m in PRECEDENTI_RE.finditer(text or ""):
        word = (m.group(1) or "").lower()
        count = int(word) if word.isdigit() else COUNT_WORDS.get(word, 0)
        if rule in (before[-count:] if count else before):
            return "articoli precedenti"
    plain = [n for n in before if "-" not in n]
    if PRECEDENTE_RE.search(text or "") and rule in before[-1:] + plain[-1:]:
        return "articolo precedente"
    pattern = PRESENTE_RE.get(str(level or "").upper())
    if pattern is not None and pattern.search(text or ""):
        return f"presente {str(level).lower()}"
    return ""


def graph_query(items: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """QUERY on the graph, read-only."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(QUERY, items=items).data()


def find(rules: Sequence[Tuple[str, str, str]], query: Optional[Callable[[List[Dict[str, str]]], List[Dict[str, Any]]]]
         = None) -> List[Dict[str, Any]]:
    """The articles limiting the rules -- rules [(label, doc id, number)] -- in the rules' order, each once:
    [{"number", "rules" [labels], "why" {rule label: why_names}, "level"}]. query: graph_query by default."""
    items = [{"label": label, "doc": doc, "num": num} for label, doc, num in rules if doc and num]
    if not items:
        return []
    texts: Dict[Tuple[str, str], Dict[str, List[str]]] = {}         # (rule, unit) -> {number: [texts]}
    levels: Dict[Tuple[str, str], str] = {}
    for rec in (query or graph_query)(items) or []:
        n = number_of(rec.get("name"))
        if not n:
            continue
        for rule in rec.get("rules") or []:
            unit = (str(rule), str(rec.get("unit") or ""))
            texts.setdefault(unit, {}).setdefault(n, []).append(str(rec.get("text") or ""))
            levels[unit] = str(rec.get("level") or "")
    number_of_rule = {label: num for label, _, num in rules}
    out: Dict[str, Dict[str, Any]] = {}
    for (rule, unit), by_number in texts.items():
        own = number_of(number_of_rule.get(rule) or "")
        for n, parts in sorted(by_number.items(), key=lambda kv: order(kv[0])):
            text = " ".join(parts)
            if n == own or not LIMIT_RE.search(text):
                continue
            why = why_names(text, own, n, levels[(rule, unit)], list(by_number))
            if not why:
                continue
            entry = out.setdefault(n, {"number": n, "rules": [], "why": {}, "level": levels[(rule, unit)]})
            if rule not in entry["rules"]:
                entry["rules"].append(rule)
                entry["why"][rule] = why
    rank = {label: i for i, (label, _, _) in enumerate(rules)}
    return sorted(out.values(), key=lambda e: (min(rank.get(r, 0) for r in e["rules"]), order(e["number"])))
