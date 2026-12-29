"""79.19.40.80 (5, HEADER_CLEAN, default off): the header «Il parere è scritto per …» grammatical.

a) Removed in 79.19.40.81 (3): the frame's role added after the name with no verified side was wrong in a test (a
   defendant shown as «attore»). With no verified side the header is «Il parere è scritto per X.», as before.
b) The client's name as the sentence takes it (name): «difensore di Tizia e Caia» -> «Tizia e Caia» (the lawyer's own
   role is not the client), «difensore dei genitori di Caio» -> «i genitori di Caio», «genitori di Caio» -> «i genitori
   di Caio» (a common noun opening the name gets its article). A proper name, or a phrase with its article: as given.
   79.19.40.82 (3): a number opening the name makes it plural -- «tre proprietari di appartamenti» and «il tre
   proprietari …» -> «i tre proprietari …» (the article of the noun after the number, plural: plural_article); and a
   plural client (plural: the name opens with «i», «gli», «le», or the client is joint, CLIENT_JOINT) takes the plural
   verb in client_stance.header («che fanno valere», «che resistono»). Singular unchanged.
"""
from __future__ import annotations

import re

FLAG = "HEADER_CLEAN"

_LAWYER_RE = re.compile(
    r"^\s*(?:(?:il|la|l['’])\s*)?(?:difensor[ea]|avvocat[oa]|legale|procurator[ea])\s+"
    r"(?:(di)\s+|(dello|della|degli|delle|dei|del|dell['’])(?:\s+|(?<=['’])))", re.IGNORECASE)
_CONTRACTED_ARTICLE = {"del": "il ", "dello": "lo ", "della": "la ", "dell'": "l'", "dell’": "l’", "dei": "i ",
                       "degli": "gli ", "delle": "le "}
_ARTICLE_RE = re.compile(r"^(?:il|lo|la|i|gli|le|l['’]|un|uno|una)\b|^l['’]", re.IGNORECASE)
# 79.19.40.82 (3): a number opening the name, with or without a singular article before it
_NUMERALS = r"due|tre|quattro|cinque|sei|sette|otto|nove|dieci|undici|dodici|venti|cento|[2-9]|[1-9]\d+"
_NUMBERED_RE = re.compile(rf"^(?:(?:il|lo|la|l['’])\s*)?(({_NUMERALS})\s+([^\W\d_]+)\b.*)$", re.IGNORECASE | re.DOTALL)
_PLURAL_RE = re.compile(r"^(?:i|gli|le)\s")       # lower case: an article the name was given, not «Le Vele S.r.l.»


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def name(shown: str) -> str:
    """The client as the header names it (b); the name as given with the switch off."""
    text = " ".join(str(shown or "").split())
    if not enabled() or not text:
        return text
    m = _LAWYER_RE.match(text)
    if m and text[m.end():].strip():
        rest = text[m.end():].strip()
        art = _CONTRACTED_ARTICLE.get((m.group(2) or "").lower(), "")
        text = art + rest if art else rest
    numbered = _NUMBERED_RE.match(text)
    if numbered and (numbered.group(1)[:1].islower() or numbered.group(1)[:1].isdigit()):   # 79.19.40.82 (3)
        return plural_article(numbered.group(2), numbered.group(3)) + numbered.group(1)
    first = text.split(" ", 1)[0]
    if first[:1].islower() and not _ARTICLE_RE.match(text):
        from .party_names import _article
        text = _article(text.lower()) + text
    return text


def plural_article(numeral: str, noun: str) -> str:
    """79.19.40.82 (3): the plural definite article before a number -- the noun's gender (a noun in «-e»: feminine,
    «le»), the number's sound (masculine: «gli» before «otto», «undici», 8…, 11…; else «i»): «le due sorelle», «i tre
    proprietari», «gli otto eredi»."""
    if str(noun or "").lower().endswith("e"):
        return "le "
    first = str(numeral or "").lower()
    return "gli " if first[:1] in "aeiou" or first.startswith(("8", "11")) else "i "


def plural(shown: str, joint: bool = False) -> bool:
    """79.19.40.82 (3): the client as the header names it is plural -- joint clients, or a name opening with «i»,
    «gli», «le» (lower case); False with the switch off."""
    if not enabled():
        return False
    return bool(joint) or bool(_PLURAL_RE.match(" ".join(str(shown or "").split())))

