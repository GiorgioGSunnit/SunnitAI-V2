"""79.19.40.83 (1d, REPEAL_READ): a repealed article the case names as the charge or the claim, or the lawyer chose as
the line, still reaches the writer -- its block with the status line «STATO: ABROGATO — <the repeal note as stored>»
before its old text. Everything else a repealed article meets stays as it was: never a charge read (charge_fetch's
«abrogated»), a line offered, a candidate, a topic's article or a record; the computed part's CHARGE_ABROGATED_LINE;
the method's «abrogato» mention with the repealing law. Logged repeal_to_writer {articles [{article, why, how}]}.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import article_text

FLAG = article_text.REPEAL_FLAG
EVENT = "repeal_to_writer"
STATUS = "ABROGATO — {note}"        # the writer's status line («STATO: ABROGATO — …»)   # «bozza»
NOTE_NONE = "abrogato"              # no note stored or stated   # «bozza»
WHY_CHARGE = "charge"               # the case's charge or claim (stated_charges, charge_fetch's «abrogated»)
WHY_LINE = "line"                   # the lawyer's chosen line (line_choice.chosen)


def enabled() -> bool:
    return article_text.repeal_read()


def note_of(row: Dict[str, Any]) -> str:
    """The repeal note as stored: the whole-article note article_rows kept, else the one the text states, else the
    text's repeal reference (repeal_note), else NOTE_NONE."""
    s = (row or {}).get("s") or {}
    text = s.get("plain_text") or s.get("abstract") or ""
    return (s.get(article_text.REPEAL_STORED_KEY) or article_text.whole_repeal(text, "", article_text.read_opening(text))
            or article_text.repeal_note(text) or NOTE_NONE)


def wanted(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """[(label, why)]: the charge or claim as the case states it and charge_fetch's repealed ones, then the chosen
    line's articles; each once."""
    from . import interactive_flow as flow, line_choice
    out: List[Tuple[str, str]] = []
    gone = [m.get("article") for m in (state.get("charge_fetch") or {}).get("missing") or []
            if isinstance(m, dict) and m.get("kind") == "abrogated" and m.get("article")]
    try:
        stated = flow.stated_charges(state)
    except Exception:           # noqa: BLE001 -- no frame or intake: the fetch's own list
        stated = []
    for label in list(gone) + list(stated):
        out.append((str(label), WHY_CHARGE))
    for label in (line_choice.chosen(state) or {}).get("articles") or []:
        out.append((str(label), WHY_LINE))
    seen, kept = set(), []
    for label, why in out:
        try:
            key = flow._key(flow._parse_label(label))
        except Exception:       # noqa: BLE001 -- a label not read: not an article
            continue
        if key not in seen:
            seen.add(key)
            kept.append((label, why))
    return kept


def writer_texts(state: Dict[str, Any], texts: List[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                 fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None
                 ) -> List[Dict[str, Any]]:
    """The writer's texts with each wanted repealed article in them, status STATUS: one already there marked (its text
    given back if the total had left it out), one missing appended with its old text (cut at PER_ARTICLE_CHARS). The
    row from `rows`, else the graph (one read for the ones the answer marked repealed and holds no row of). Off: texts
    as given."""
    if not enabled():
        return texts
    from . import interactive_flow as flow, opinion_writer as ow
    from .verbose_logger import vlog
    want = wanted(state)
    if not want:
        return texts
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows or []:
        if isinstance(r, dict) and r.get("_article"):
            by_key.setdefault(flow._key(r["_article"]), r)
    repealed = {flow._key(flow._parse_label(x)) for x in state.get("abrogated") or []}
    missing = [label for label, _ in want if flow._key(flow._parse_label(label)) not in by_key
               and flow._key(flow._parse_label(label)) in repealed]
    for r in (ow.graph_rows(missing, fetch) if missing else []):
        by_key.setdefault(flow._key(r["_article"]), r)
    out = [dict(t) for t in texts]
    done: List[Dict[str, str]] = []
    for label, why in want:
        key = flow._key(flow._parse_label(label))
        row = by_key.get(key)
        if row is None or not article_text.row_abrogated(row):
            continue
        status = STATUS.format(note=note_of(row))
        sec = row.get("s") or {}
        old = " ".join(str(sec.get("plain_text") or "").split())
        entry = next((t for t in out if flow._key(flow._parse_label(t["label"])) == key), None)
        if entry is not None and entry.get("text"):
            entry["status"] = status
            done.append({"article": entry["label"], "why": why, "how": "marked"})
            continue
        full = {"label": entry["label"] if entry else label,
                "rubrica": str(sec.get("titolo_articolo") or "").strip(),
                "text": old[:ow.PER_ARTICLE_CHARS], "chars": len(old[:ow.PER_ARTICLE_CHARS]),
                "cut": len(old) > ow.PER_ARTICLE_CHARS, "status": status, "repealed": True}
        if entry is not None:
            entry.clear()
            entry.update(full)
        else:
            out.append(full)
        done.append({"article": full["label"], "why": why, "how": "given_back" if entry is not None else "added"})
    if done:
        vlog(EVENT, {"articles": done})
    return out
