"""v79.19.30 (1 Dec 2026): the plain article path's abrogated-article guard. When every article the chat's article router
looked up is a repeal note -- the Section's text a note, «(1) L'articolo che recitava: “…” è stato abrogato dall'art.
10, D.L. n. 99/1974.» (100 c.p.), or the same note in another wording («L'articolo: “…” è stato abrogato …», «Articolo
abrogato dall'art. 44 della L. 16 dicembre 1999, n. 479.», «“Rubrica …” Articolo abrogato …») -- the answer says the
article is abrogated, quotes the note and, when the note names one, what replaced it, and stops: no synthesis from the
other rows (the rulings beside it), no model call, no model knowledge. Before it, the writer filled 100 c.p. from the
rulings («concorso di persone»).

The router keeps the note (repeals: the canonical row's own text, before article_text.fill_from_rows reduces it to
«(abrogato)») in state["abrogated_articles"]; synthesize_answer asks guard() first. An article whose text a note only
mentions (a live article with «comma abrogato» among its notes) is no repeal note: the note must open the text.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from .verbose_logger import vlog

NOTE_CHARS = 1500           # the note quoted at most this long (cut at a clause, «[…]»)
ROUTER_SOURCE = "bm25"      # the article router's own rows (nodes/retrieval.py); the rulings beside them are not looked up

_NOTE_MARK = re.compile(r"^\W*?(?:\(\d+\)\s*)+")
_WHOLE = re.compile(r"^\W*(?:\[\d+\]\s*)*\(?\s*abrogat[oa]\s*\)?\W*$", re.IGNORECASE)
_OPENING = re.compile(r"^(?:L['’]\s*articolo\b|(?:Articolo|Art\.)\s+(?:abrogat|soppress)|[“\"«])", re.IGNORECASE)
_STATEMENT = re.compile(r"\b(?:è\s+stat[oa]\s+(?:abrogat|soppress)|(?:articolo|art\.)\s+(?:abrogat|soppress)|"
                        r"(?:abrogat|soppress)[oa]\s+(?:dal|dalla|dallo|dall['’]|da|con|ad\s+opera|per\s+effetto))",
                        re.IGNORECASE)
# a clause ends at «. » before a note mark or a capitalised word, or at the end -- never after a one-letter abbreviation
# («D.L. n.», «L. 15/1968») nor inside one («D.Lgs.Lgt.»)
_END = r"(?:(?<!\b[A-Za-z])\.(?:\s+(?=\(\d+\)|[A-ZÀ-Ü][a-zà-ü]{2})|\s*$)|;|$)"
_BY = re.compile(r"(?:abrogat|soppress)[oa]\s+((?:dal|dalla|dallo|dall['’]\s*|da|con|ad\s+opera\s+de\w*|per\s+effetto\s+"
                 r"de\w*)\b.*?)" + _END, re.IGNORECASE)
# what replaced the ARTICLE, as the note says it: «… e sostituito dall'art. 5 …», «v. ora l'art. 612-bis», «ora previsto
# dall'art. …», «trasfuso nell'art. …» -- masculine (the article) and pointing at an article; never «la rubrica è stata
# sostituita …», never «ha sostituito la pena di morte …»
_REPLACED = re.compile(r"\b((?:sostituito|v\.\s*ora|vedi\s+ora|si\s+veda\s+ora|ora\s+(?:disciplinato|previsto|contenuto|"
                       r"regolato)|trasfuso|confluito)\s+(?:(?:dal|dall['’]|dalla|nel|nell['’]|nella|all['’])\s*)?(?:l['’]\s*)?"
                       r"(?:nuovo\s+)?art(?:icolo\b|\.).*?)" + _END, re.IGNORECASE)
_QUOTED = re.compile(r"[“«\"][^”»\"]*[”»\"]")


def note_of(text: Any) -> str:
    """The repeal note the text is (its leading «(1)» marks out), "" when it is none: a note opening the text with
    «L'articolo …», «Articolo abrogato …» or a quoted old text, and stating the repeal; or the text «(abrogato)» alone."""
    plain = " ".join(str(text or "").split())
    if _WHOLE.match(plain):
        return plain.strip()
    m = _NOTE_MARK.match(plain)
    if not m:
        return ""
    body = plain[m.end():].strip()
    return body if _OPENING.match(body) and _STATEMENT.search(body) else ""


def _opens_note(text: Any) -> bool:
    """The text opens like a repeal note («(1) L'articolo che recitava: …») whether or not it states the repeal."""
    plain = " ".join(str(text or "").split())
    m = _NOTE_MARK.match(plain)
    return bool(m) and bool(_OPENING.match(plain[m.end():].strip()))


def _clause(rx: "re.Pattern", text: str) -> str:
    m = rx.search(text)
    return " ".join(m.group(1).split()).rstrip(" .;,") if m else ""


def repeal_of(note: str) -> Dict[str, str]:
    """{"by": the act that repealed it, "replaced_by": what replaced it} as the note states them ("" when it does not);
    read outside the quoted old text."""
    outside = _QUOTED.sub(" ", note or "")
    return {"by": _clause(_BY, outside), "replaced_by": _clause(_REPLACED, outside)}


def repeals(article_number: str, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per document, article N's repeal note from the router's rows as read (the canonical Section's own text, N.0.0
    else N; a note it only opens -- c.p.p. 685-688 -- read on the article's Sections joined): [{doc_id, doc_name,
    section, article, note, by, replaced_by}]; a document whose article is live adds nothing."""
    by_doc: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    for row in rows or []:
        d, s = row.get("d") or {}, row.get("s") or {}
        if d.get("id") and s.get("name"):
            by_doc.setdefault(d["id"], {})[s["name"]] = row
    from .article_text import _name_key
    out = []
    for doc_id, named in by_doc.items():
        canonical = named.get(f"{article_number}.0.0") or named.get(article_number)
        if canonical is None:
            continue
        s = canonical.get("s") or {}
        note = note_of(s.get("plain_text") or "")
        if not note and _opens_note(s.get("plain_text") or ""):     # a note cut across the article's Sections
            whole = " ".join(str((named[n].get("s") or {}).get("plain_text") or "")
                             for n in sorted(named, key=lambda n: ("." in n and not n.endswith(".0.0"), _name_key(n)))
                             if n != article_number or f"{article_number}.0.0" not in named)
            note = note_of(whole)
        if note:
            out.append({"doc_id": doc_id, "doc_name": (canonical.get("d") or {}).get("name") or "",
                        "section": s.get("name"), "article": article_number, "note": note, **repeal_of(note)})
    return out


def _label(rep: Dict[str, Any]) -> str:
    from .plan_then_write import _code_key
    name = " ".join(str(rep.get("doc_name") or "").split())
    code = _code_key(name)
    return f"art. {rep['article']} {code}" if code != name else f"art. {rep['article']} del {name}"


def answer_text(reps: Sequence[Dict[str, Any]], lang: str = "it") -> str:
    """The answer: each article abrogated, its note quoted, what replaced it when the note says -- nothing else."""
    from .article_text import clause_cut
    parts = []
    for rep in reps:
        label, note = _label(rep), clause_cut(rep["note"], NOTE_CHARS)
        if lang == "en":
            parts.append(f"{label[0].upper()}{label[1:]} has been repealed.\n\nThe code's note: «{note}»"
                         + (f"\n\nAccording to the note, it was replaced: «{rep['replaced_by']}»." if rep.get("replaced_by")
                            else ""))
        else:
            parts.append(f"L'{label} è abrogato.\n\nLa nota del codice: «{note}»"
                         + (f"\n\nSecondo la nota, la disciplina è stata sostituita: «{rep['replaced_by']}»."
                            if rep.get("replaced_by") else ""))
    return "\n\n".join(parts)


def guard(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The synthesis result when every article the router looked up is a repeal note (state["abrogated_articles"]),
    else None: {"answer", "references": the router's rows, "citations": theirs, "status_messages"}. Logged."""
    if not state.get("article_router_fired"):
        return None
    reps = [r for r in state.get("abrogated_articles") or [] if isinstance(r, dict) and r.get("note")]
    if not reps:
        return None
    from .article_text import article_number
    looked = [r for r in state.get("raw_result") or [] if r.get("_source") == ROUTER_SOURCE]
    repealed = {(r["doc_id"], r["article"]) for r in reps}
    keys = {((r.get("d") or {}).get("id"), article_number((r.get("s") or {}).get("name") or "")) for r in looked}
    if not keys or not keys <= repealed:
        vlog("abrogated_article_guard", {"fired": False, "why": "an article looked up is in force",
                                         "abrogated": sorted(f"{a} {d}" for d, a in repealed)})
        return None
    from .answer_processing import _extract_citations
    shown = [r for r in reps if (r["doc_id"], r["article"]) in keys]
    lang = str(state.get("session_language") or "it")
    vlog("abrogated_article_guard", {"fired": True, "articles": [_label(r) for r in shown],
                                     "by": [r.get("by") for r in shown], "replaced_by": [r.get("replaced_by") for r in shown]})
    return {"answer": answer_text(shown, "en" if lang == "en" else "it"), "references": looked,
            "citations": _extract_citations(looked), "status_messages": state.get("status_messages") or []}
