"""79.19.40.82 (2, LINE_TYPED_SPECIAL, default off): an article of a special law, or of a code other than the c.c., the
c.p., the c.p.c. and the c.p.p., typed as the lawyer's line.

The reply to the line question (line_choice.reply) is read as today (line_choice.read_reply); with the switch on, then:

  read     the «art.» mentions the shared parser (citations.article_cites) does not read, each article of the run after
           the mark with the law after its last number, as the case text's charge is read (case_frame.marked_numbers,
           parse_article, _canon_article: «art. 49 d.lgs. 36/2023», «artt. 19 e 21 l. 241/1990», «art. 49 del d.lgs.
           31 marzo 2023, n. 36») -- kept only when what follows the number is a law (a law's kind and number, a code
           other than the four, a law the tables name); and the articles the parser reads of a code other than the
           four («art. 120 c.p.a.»).
  resolve  each one as the case text's charge is resolved (interactive_flow._charge_fetch: charge_store_label, the
           store's alias, the graph read -- card_checks._row_for's reading, on a state of its own, its log line not
           written). Found: a chosen article as a typed c.c. one, by its row's own label; its row kept in the line
           record (ROWS_KEY), where line_choice._in_corpus finds it. Not found: NOT_FOUND in the same turn, the
           question open.
  A mention neither read here nor by the parser: as today («non riesco a leggere il riferimento»).
Logged line_typed_special {message, found [{written, label, chosen, document, in_corpus, read}], uncovered, how}.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLAG = "LINE_TYPED_SPECIAL"
EVENT = "line_typed_special"
ROWS_KEY = "typed_special_rows"     # line_choice's record: {chosen label: the row, as the state keeps rows}
MAIN_CODES = ("c.c.", "c.p.", "c.p.c.", "c.p.p.")
_MAIN_LEADS = ("cc", "cp", "cpc", "cpp")
NOT_FOUND = "Non trovo nel corpus l'art. {ref}: indica un'altra norma o scegli tra le linee proposte."      # «bozza»
_LEAD_WORDS_RE = re.compile(r"^\s*[,;]?\s*(?:(?:comm[ai]|co\.|lett(?:era|\.)?|n\.|numero)\s*[\w\-]+\)?\s*,?\s*)*"
                            r"(?:(?:del|della|dello|dei|delle|di|ex)\s+)?", re.IGNORECASE)


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _vlog(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("line_typed_special: not logged", exc_info=True)


def main_code(label: str) -> bool:
    from .interactive_flow import _parse_label
    try:
        return _parse_label(label)[1] in MAIN_CODES
    except Exception:           # noqa: BLE001
        return False


def _a_law(rest: str) -> bool:
    """What follows the number names a law: a law's kind and number, a code other than the four, a law the tables
    name (special_laws, corpus_laws)."""
    from . import case_frame, corpus_laws, special_laws
    if not rest:
        return False
    lead = case_frame.lead_code(rest)
    if lead:
        return lead not in _MAIN_LEADS
    if case_frame._LAW_RE.match(rest) or case_frame.canon_law(rest):
        return True
    try:
        return bool(special_laws.law_of(rest)) or bool(corpus_laws.law_for(rest))
    except Exception:           # noqa: BLE001
        return False


def mentions(message: str) -> List[Dict[str, Any]]:
    """The articles of the «art.» runs the shared parser does not read whose law follows them: [{at (the mark's
    position), end (the law's end, for the lawyer's words), written, label («49 d.lgs. 36/2023»)}], in order."""
    from . import case_frame, citations
    msg = str(message or "")
    read_at = {pos for pos, _ in citations.article_cites(msg)}
    runs = case_frame.marked_numbers(msg)
    out: List[Dict[str, Any]] = []
    for start in sorted({s for _, s, _ in runs}):
        if start in read_at:
            continue
        group = [n for n, s, _ in runs if s == start]
        last = max(e for _, s, e in runs if s == start)
        tail = msg[last:last + 80]
        lead = _LEAD_WORDS_RE.match(tail)
        after = tail[lead.end():] if lead else tail
        dated = case_frame._DATED_LAW_RE.match(after)       # «d.lgs. 31 marzo 2023, n. 36» whole
        end = last + (lead.end() if lead else 0) + (dated.end() if dated else len(case_frame.code_or_law(after)))
        for number in group:
            art = case_frame._canon_article(case_frame.parse_article(f"{number} {tail}"), tail)
            if not art.get("number") or not _a_law(str(art.get("rest") or "")):
                continue
            label = f"{art['number']} {art['rest']}"
            if all(x["label"] != label for x in out):
                out.append({"at": start, "end": end, "written": msg[start:end].strip(" ,;."), "label": label})
    return out


def resolve(state: Dict[str, Any], label: str, fetch=None, documents=None) -> Dict[str, Any]:
    """{label, chosen (the row's own label; "" not found), document, in_corpus, read (a row found), row}."""
    from . import interactive_flow as flow
    scratch: Dict[str, Any] = {"rows": list(state.get("rows") or []),
                               "charge_aliases": dict(state.get("charge_aliases") or {})}
    got: Dict[str, Any] = {}
    out: Dict[str, Any] = {"label": label, "chosen": "", "document": "", "in_corpus": None, "read": False, "row": None}
    try:
        res = flow._charge_fetch(scratch, [label], fetch, documents, rows_out=got, quiet=True)
    except Exception as exc:    # noqa: BLE001 -- not read: said not found
        logger.info("line_typed_special: %s not read: %s", label, exc)
        return out
    miss = next((m for m in res.get("missing") or [] if m.get("article") == label), None)
    if miss:
        out.update(document=str(miss.get("document") or ""), in_corpus=miss.get("kind") != "not_in_corpus")
    row = got.get(label)
    if row is not None and row.get("_article"):
        out.update(chosen=flow._label(flow._key(row["_article"])), read=True, row=row, in_corpus=True)
    return out


def take(message: str, read: Dict[str, Any], state: Dict[str, Any], fetch=None, documents=None,
         max_articles: int = 3) -> Tuple[Dict[str, Any], str]:
    """(the reply as read, with the special articles; the article not found -- "" when all were). Nothing typed of a
    special law: the read as it was, nothing logged."""
    from . import citations, interactive_flow as flow, line_choice as lc
    msg = str(message or "")
    found = mentions(msg)
    others = [(pos, citations.label(ref)) for pos, ref in citations.article_cites(msg)
              if len(ref) == 2 and ref[1] not in MAIN_CODES]
    if not found and not others:
        return read, ""
    read_at = {pos for pos, _ in citations.article_cites(msg)}
    found_at = {f["at"] for f in found}
    uncovered = [m.start() for m in lc._ART_MENTION_RE.finditer(msg) if m.start() not in read_at | found_at]
    log: Dict[str, Any] = {"message": msg[:500], "found": [], "uncovered": [msg[i:i + 40] for i in uncovered]}
    if uncovered:               # another reference read by neither: as today
        log["how"] = "as_today"
        _vlog(log)
        return read, ""
    wanted = [(f["at"], f["label"], f["written"]) for f in found] + [(pos, lab, lab) for pos, lab in others]
    chosen: List[Tuple[int, str]] = []
    missing = ""
    rows = lc.record(state).setdefault(ROWS_KEY, {})
    for at, label, written in sorted(wanted, key=lambda x: x[0]):
        r = resolve(state, label, fetch, documents)
        log["found"].append({"written": written, "label": label, "chosen": r["chosen"], "document": r["document"],
                             "in_corpus": r["in_corpus"], "read": r["read"]})
        if not r["read"]:
            missing = missing or label
            continue
        rows[r["chosen"]] = flow._jsonable(r["row"])
        chosen.append((at, r["chosen"]))
    if missing:
        log["how"] = "not_found"
        _vlog(log)
        return read, missing
    main = [(pos, citations.label(ref)) for pos, ref in citations.article_cites(msg)
            if len(ref) == 2 and ref[1] in MAIN_CODES]
    arts = list(dict.fromkeys(a for _, a in sorted(main + chosen, key=lambda x: x[0])))[:max_articles]
    blanked = msg
    for f in found:
        blanked = blanked[:f["at"]] + " " * (f["end"] - f["at"]) + blanked[f["end"]:]
    bare = bool(lc._BARE_RE.match(msg))
    words = "" if bare or lc.refs_only(blanked) else msg
    out = {**read, "how": lc.HOW_TYPED, "articles": arts, "unknown": [], "words": words}
    log.update(how="chosen", chosen=arts)
    _vlog(log)
    return out, ""


def row(state: Optional[Dict[str, Any]], key: Any) -> Optional[Dict[str, Any]]:
    """The row kept for a chosen special article (line_choice._in_corpus); None none."""
    from . import interactive_flow as flow, line_choice as lc
    held = lc.record(state or {}).get(ROWS_KEY) if isinstance(state, dict) else None
    if not isinstance(held, dict) or not held:
        return None
    for r in flow._restored_rows(list(held.values())):
        if r.get("_article") and flow._key(r["_article"]) == key:
            return r
    return None
