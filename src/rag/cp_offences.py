"""79.19.40.12 (items A, C): the codice penale's offences by article number, and a charge stated by its bare number.

  is_offence(number)   the number is a c.p. offence (data/cp_offences.json «offences»: a pena in the procedural store,
                       or a comma of its own text that punishes, Libro II onwards -- scripts/cp_offences.py builds it,
                       read-only); a number the list does not hold is none
  known(number)        the list holds the number (an offence, or a stored article with no penalty)
  bare_charges(text)   the charges and convictions a criminal case states by a bare number («condannato al 624»,
                       «imputato per il 624», «contestato il 624», «ex 624»): [{number, start, end, lead}] -- the
                       numbers that are offences, a number followed by a code, a law or a unit never
  with_code(text)      the text with each such number written «art. N c.p.» -- the copy the article readers parse in a
                       criminal case (intake.named_articles, intake.prior_decisions, posture.charge_labels, the frame's
                       charge check), so the bare number is the user naming the article, as «art. 624 c.p.» is;
                       criminal_only (the rite not yet known): only after a conviction's, a charge's, an
                       investigation's or a trial's verb (CRIMINAL_LEAD)
"""
import json
import os
import re
from typing import Any, Dict, List

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "cp_offences.json")
_DATA: Dict[str, Any] = {}

_LATIN = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|nonies|decies|undecies|duodecies|terdecies|" \
         r"quaterdecies|quinquiesdecies|sexiesdecies|septiesdecies|octiesdecies|noviesdecies"
# the verb of a charge or a conviction, then the words that may stand between it and the number
_LEAD = (r"\b(?:condann\w*|imput\w*|contest\w*|accus\w*|indagat\w*|processat\w*|rinviat\w*\s+a\s+giudizio)"
         r"(?:\s+(?:in\s+primo\s+grado|in\s+appello|definitivamente|anche|solo|soltanto))?"
         r"(?:\s+(?:per|del|di|ex|ai\s+sensi\s+del(?:l['’]\s*)?))?"
         r"(?:\s+(?:il|al|l['’]|lo|i|ai|del|dell['’]))?\s*")
_NUMBER = rf"(?P<num>\d{{1,3}}(?:\s*-?\s*(?:{_LATIN})\b)?)"
# not a charge's number: followed by a code, a law, a unit, an amount, a date, another digit
_NOT_AFTER = (r"(?!\s*(?:[,.]\d|\d|/|°|%|€|euro\b|anni\b|anno\b|mesi\b|mese\b|giorni\b|ore\b|c\.\s*\w|cod\w*\b|del\s+cod|"
              r"d\.\s*lgs|d\.\s*p\.\s*r|d\.\s*l\.|l\.\s*\d|legge\b|t\.\s*u\.|r\.\s*d\.|comma\b|co\.))")
_BARE_RE = re.compile(rf"(?P<lead>{_LEAD}|\bex\s+){_NUMBER}{_NOT_AFTER}", re.IGNORECASE)


def data() -> Dict[str, Any]:
    if "data" not in _DATA:
        try:
            with open(DATA_FILE, encoding="utf-8") as fh:
                _DATA["data"] = json.load(fh)
        except (OSError, ValueError):
            _DATA["data"] = {}
        _DATA["offences"] = frozenset(str(x) for x in _DATA["data"].get("offences") or [])
        _DATA["known"] = _DATA["offences"] | frozenset(str(x) for x in _DATA["data"].get("no_penalty") or [])
    return _DATA["data"]


def norm(number: Any) -> str:
    """«624», «624 bis», «624-Bis» -> «624», «624-bis»."""
    m = re.match(rf"\s*(\d+)\s*-?\s*({_LATIN})?\b", str(number or ""), re.IGNORECASE)
    if not m:
        return ""
    return m.group(1) + (f"-{m.group(2).lower()}" if m.group(2) else "")


def is_offence(number: Any) -> bool:
    data()
    return norm(number) in _DATA["offences"]


def known(number: Any) -> bool:
    data()
    return norm(number) in _DATA["known"]


def bare_charges(text: str) -> List[Dict[str, Any]]:
    out = []
    for m in _BARE_RE.finditer(text or ""):
        number = norm(m.group("num"))
        if number and is_offence(number):
            out.append({"number": number, "start": m.start("num"), "end": m.end("num"),
                        "lead": " ".join(m.group("lead").split())})
    return out


# a lead that is a criminal case by itself (a conviction, a charge, an investigation, a trial) -- read with the rite not
# yet known; «contestato» and «ex» say so only in a penal rite
CRIMINAL_LEAD = re.compile(r"^(?:condann|imput|indagat|processat|rinviat)", re.IGNORECASE)


def with_code(text: str, criminal_only: bool = False) -> str:
    """criminal_only: the rite is not known -- only a number after a criminal lead (CRIMINAL_LEAD)."""
    found = [f for f in bare_charges(text) if not criminal_only or CRIMINAL_LEAD.match(f["lead"])]
    if not found:
        return text or ""
    out, at = [], 0
    for f in found:
        out += [text[at:f["start"]], f"art. {f['number']} c.p."]
        at = f["end"]
    return "".join(out + [text[at:]])
