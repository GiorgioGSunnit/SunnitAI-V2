"""79.19.40.80 (2, 3): the opinion is not a letter, and the note's client questions are not copied.

WRITER_NO_LETTER (default off):
  a) one line in the writer's rules (NO_LETTER_RULE): no greeting, no opening sentence announcing the opinion, no closing
     formula, no signature;
  b) after the writer (strip_letter), removed by code: a first paragraph that is only a salutation line («Caro Collega,»,
     «Gentile Avvocato,»), the paragraph right after it when it opens with «invio» / «trasmetto» / «in riscontro» and
     stands before the first heading, and a last line that is only a closing formula («Cordialmente», «Cordiali
     saluti»). Each removal logged (event writer_letter_stripped).
WRITER_NO_CLIENT_LIST (default off): one line in the writer's rules (NO_CLIENT_LIST_RULE), with a distinction note in
the prompt: the note's points to clarify with the client («Chiedere: …») go only in the missing-facts paragraph, in the
writer's own words, at most three, only if they would change the conclusion. No code strip.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

NO_LETTER_FLAG = "WRITER_NO_LETTER"
NO_CLIENT_LIST_FLAG = "WRITER_NO_CLIENT_LIST"
EVENT = "writer_letter_stripped"

NO_LETTER_RULE = ("\nIl parere non è una lettera: nessun saluto, nessuna frase iniziale che annuncia il parere, "  # «bozza»
                  "nessuna formula di chiusura, nessuna firma.")
NO_CLIENT_LIST_RULE = ("\nI punti da chiarire con l'assistito che la nota di orientamento elenca («Chiedere: …») "  # «bozza»
                       "servono soltanto per il paragrafo sui fatti mancanti: scrivili con parole tue, al massimo "
                       "tre, e soltanto se cambierebbero la conclusione; non copiare l'elenco della nota.")

_SALUTATION_RE = re.compile(
    r"^\s*(?:[*_]{1,2})?(?:(?:car[oaie]|gentil(?:e|issim[oaie])|egregi[oae]|spettabile|illustr(?:e|issim[oaie])|"
    r"chiar\.?\s*mo|ill\.?\s*mo|stimat[oaie])\s+[^\n,;:!.]{1,60}|buongiorno|buonasera|salve)\s*[,!:]?\s*(?:[*_]{1,2})?\s*$",
    re.IGNORECASE)
_OPENING_RE = re.compile(r"^\s*(?:[*_]{1,2})?(?:invio|ti invio|le invio|vi invio|trasmetto|ti trasmetto|le trasmetto|"
                         r"in riscontro)\b", re.IGNORECASE)
_CLOSING_RE = re.compile(
    r"^\s*(?:[*_]{1,2})?(?:cordialmente|cordiali saluti|un cordiale saluto|distinti saluti|saluti(?: cordiali)?|"
    r"con osservanza|con i migliori saluti|i migliori saluti|un caro saluto|resto a disposizione(?: per ogni "
    r"chiarimento)?|rimango a disposizione(?: per ogni chiarimento)?)\s*[.,!]?\s*(?:[*_]{1,2})?\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s|\*\*[^*\n]+\*\*\s*$|[A-ZÀ-Ý][A-ZÀ-Ý '’]{3,}$|\d+[.)]\s+[A-ZÀ-Ý])")


def no_letter() -> bool:
    from . import feature_flags
    return feature_flags.enabled(NO_LETTER_FLAG)


def no_client_list() -> bool:
    from . import feature_flags
    return feature_flags.enabled(NO_CLIENT_LIST_FLAG)


def rules(note: str = "") -> str:
    """The writer's added rules ("" with both switches off; the client-list line only with a note in the prompt)."""
    out = NO_LETTER_RULE if no_letter() else ""
    if no_client_list() and (note or "").strip():
        out += NO_CLIENT_LIST_RULE
    return out


def _paragraphs(text: str) -> List[str]:
    return re.split(r"\n\s*\n", (text or "").strip("\n"))


def strip_letter(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """(the text, the removals [{what: salutation | opening | closing, text}]) -- the text as given when nothing is a
    letter's."""
    paras = _paragraphs(text)
    removed: List[Dict[str, str]] = []
    first = paras[0].strip().split("\n") if paras else []
    if len(first) > 1 and _SALUTATION_RE.match(first[0]) and _OPENING_RE.match(first[1]):
        # the salutation on its own line, the opening on the next with no blank line between: two paragraphs
        paras = [first[0], "\n".join(first[1:])] + paras[1:]
    if paras and _SALUTATION_RE.match(paras[0]) and "\n" not in paras[0].strip():
        removed.append({"what": "salutation", "text": paras[0].strip()})
        paras = paras[1:]
        if paras and _OPENING_RE.match(paras[0]) and not _HEADING_RE.match(paras[0].split("\n")[0]):
            removed.append({"what": "opening", "text": " ".join(paras[0].split())[:300]})
            paras = paras[1:]
    if paras:
        last = paras[-1].rstrip().split("\n")
        if last and _CLOSING_RE.match(last[-1]):
            removed.append({"what": "closing", "text": last[-1].strip()})
            last = last[:-1]
            if any(x.strip() for x in last):
                paras[-1] = "\n".join(last).rstrip()
            else:
                paras = paras[:-1]
    if not removed:
        return text, []
    return "\n\n".join(paras), removed


def apply(text: str) -> str:
    """WRITER_NO_LETTER (b): the letter's parts removed, logged; the text as given with the switch off."""
    if not no_letter() or not (text or "").strip():
        return text
    out, removed = strip_letter(text)
    if removed:
        from .verbose_logger import vlog
        vlog(EVENT, {"removed": removed})
    return out
