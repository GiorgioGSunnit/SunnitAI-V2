"""79.19.40.80 (5, HEADER_CLEAN, default off): the header «Il parere è scritto per …» grammatical and never a bare name.

a) With no verified side (client_stance.HEADER_NONE, «Il parere è scritto per X.») and a role the frame gives for the
   client (case_frame.bound «ruolo», «sconosciuto» none): «Il parere è scritto per X, <ruolo>.» (HEADER_ROLE). No role:
   the sentence as it is.
b) The client's name as the sentence takes it (name): «difensore di Tizia e Caia» -> «Tizia e Caia» (the lawyer's own
   role is not the client), «difensore dei genitori di Caio» -> «i genitori di Caio», «genitori di Caio» -> «i genitori
   di Caio» (a common noun opening the name gets its article). A proper name, or a phrase with its article: as given.
"""
from __future__ import annotations

import re
from typing import Any, Dict

FLAG = "HEADER_CLEAN"
HEADER_ROLE = "Il parere è scritto per {client}, {ruolo}."                                       # «bozza»

_LAWYER_RE = re.compile(
    r"^\s*(?:(?:il|la|l['’])\s*)?(?:difensor[ea]|avvocat[oa]|legale|procurator[ea])\s+"
    r"(?:(di)\s+|(dello|della|degli|delle|dei|del|dell['’])(?:\s+|(?<=['’])))", re.IGNORECASE)
_CONTRACTED_ARTICLE = {"del": "il ", "dello": "lo ", "della": "la ", "dell'": "l'", "dell’": "l’", "dei": "i ",
                       "degli": "gli ", "delle": "le "}
_ARTICLE_RE = re.compile(r"^(?:il|lo|la|i|gli|le|l['’]|un|uno|una)\b|^l['’]", re.IGNORECASE)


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
    first = text.split(" ", 1)[0]
    if first[:1].islower() and not _ARTICLE_RE.match(text):
        from .party_names import _article
        text = _article(text.lower()) + text
    return text


def role(state: Dict[str, Any]) -> str:
    """The client's role as the frame gives it, in words ("" with none or «sconosciuto»)."""
    try:
        from . import case_frame
        value = case_frame.bound(state, "ruolo")
    except Exception:           # noqa: BLE001
        return ""
    value = " ".join(str(value or "").replace("_", " ").split())
    unknown = "sconosciuto"
    return "" if not value or value.lower() == unknown else value.lower()


def with_role(sentence: str, client: str, state: Dict[str, Any]) -> str:
    """(a): HEADER_ROLE when the frame gives a role and the client's name is not that role already; else sentence."""
    if not enabled():
        return sentence
    r = role(state)
    if not r or r.split(" ")[0][:6] in client.lower():
        return sentence
    return HEADER_ROLE.format(client=client, ruolo=r)
