"""79.19.40.83 (7, CITATIONS_FROM_BODY, default off): the citations returned with an opinion include every article
the opinion's body cites whose text the writer had.

Found (.82): the answer's citations (interactive_flow.opinion_only) are the rows of the draft's cited articles among
`rows + tool_rows` -- the answer's refs (the analysis' articles, a general-part c.p. article the user does not name
taken out by general_part_out) -- not among the writer's material. An article the writer was given and discussed
(art. 61 c.p., general part; or one the writer's own fetch brought: reserve_rows, graph_rows, limiting rows) was
never a candidate, so never returned.

With the switch on: the candidates are those rows, then the rows of every article whose text the writer was given
(write keeps the rows it read beyond the answer's own under ROWS_KEY, popped by opinion_only; the answer's all_rows
for the rest), each article once. The draft's own citation reading (defensive_generation._draft_sources) decides as
today which are cited. Logged «citations_from_body» {given, added}. Off: the candidates as today.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

FLAG = "CITATIONS_FROM_BODY"
EVENT = "citations_from_body"
ROWS_KEY = "_cite_rows"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _key(row: Dict[str, Any]):
    from .interactive_flow import _key as key_
    return key_(row["_article"])


def given_keys(texts: Sequence[Dict[str, Any]]) -> set:
    from .interactive_flow import _key as key_, _parse_label
    out = set()
    for t in texts or []:
        if t.get("text") or t.get("chars"):
            try:
                out.add(key_(_parse_label(str(t.get("label") or ""))))
            except Exception:   # noqa: BLE001 -- a label that does not parse: not a candidate
                continue
    return out


def keep(out: Dict[str, Any], texts: Sequence[Dict[str, Any]], answer_rows: Sequence[Dict[str, Any]],
         material_rows: Sequence[Dict[str, Any]]) -> None:
    """In write: the rows the writer read beyond the answer's own rows, for the articles it was given text of."""
    if not enabled() or not out.get("text"):
        return
    wanted = given_keys(texts)
    have = {_key(r) for r in answer_rows or [] if r.get("_article")}
    out[ROWS_KEY] = [r for r in material_rows or [] if r.get("_article") and _key(r) in wanted - have]


def candidates(state: Dict[str, Any], cited_rows: Sequence[Dict[str, Any]], all_rows: Sequence[Dict[str, Any]]
               ) -> List[Dict[str, Any]]:
    """In opinion_only: cited_rows, then the rows of every article the writer had text of (all_rows, then the
    writer's own), each article's rows added once."""
    writer = state.get("opinion_writer") or {}
    extra = writer.pop(ROWS_KEY, None) or []
    if not enabled():
        return list(cited_rows)
    wanted = given_keys(writer.get("texts") or [])
    have = {_key(r) for r in cited_rows if r.get("_article")}
    added: List[Dict[str, Any]] = []
    for r in list(all_rows or []) + list(extra):
        if r.get("_article") and _key(r) in wanted and _key(r) not in have:
            added.append(r)
    seen = {_key(r) for r in added}
    try:
        from .interactive_flow import _label
        from .verbose_logger import vlog
        vlog(EVENT, {"given": len(wanted), "added": sorted(_label(k) for k in seen)})
    except Exception:           # noqa: BLE001 -- a log never fails the answer
        pass
    return list(cited_rows) + added
