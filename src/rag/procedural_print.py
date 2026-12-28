"""79.19.40.73 (A, PROCEDURAL_TEXT_ONLY, default off): the printed procedural section holds only what an article says.

The tables behind «Profili processuali e termini» (render_computed and the tables it reads: the mediation matters, the
competence rules, the rites, the term tables and their DECORSO / NON DECORSO) have never been reviewed by a lawyer and
were wrong in the runs. With the switch on the printed section (opinion_writer.final_text, called by
interactive_flow.opinion_answer) is the rendered block filtered (printed):

  - the items quoted from the text of an article in the writer's material: a block line headed by an article
    («Lesione personale (art. 582 c.p.): …»), that article among the material's, reduced to the clauses the block
    marks as read from the article's own text («(testo)», «(co. 6)», «(comma 2)») -- the same reading as
    procedure_out.for_writer, printed with the article; what the code computed on the case inside such a clause (the
    «— esito: …» tail, «(co. 6: non risulta)») is cut to the text («(co. 6)»);
  - the computed intervals (INTERVALS_COMPUTED: state["intervals"]["block"]), under their own title;
  - an item whose table entry carries a «reviewed» mark: data/procedural_reviewed.json lists them (its «items»: the
    section title and the item's opening words, with who reviewed it and when) -- none today.

Everything else -- the table-derived mediation, competence, rites, terms and term status, the hypothesis line, the
instruments -- is not printed. Nothing left: the section is omitted, and so is the line saying the procedure is not
available. The table note (PROCEDURAL_NOTE_TEXT) is not printed above it: what remains is not from the tables.
The writer's own copy of the block is not changed here (PROCEDURAL_NOTE, procedure_out.for_writer). Logged
«procedural_print» {kept, dropped, reviewed, intervals, omitted}. Off: the section as before.
"""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "PROCEDURAL_TEXT_ONLY"
EVENT = "procedural_print"
KEY = "procedural_print"            # state: the filter's log
REVIEWED_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                             "procedural_reviewed.json")
INTERVALS_TITLE = "**Intervalli tra le date del caso (calcolati)**"                             # «bozza»


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("procedural_print: not logged", exc_info=True)


@lru_cache(maxsize=1)
def _reviewed_file() -> Tuple[Tuple[str, str], ...]:
    try:
        with open(REVIEWED_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return ()
    out = []
    for item in data.get("items") or []:
        if isinstance(item, dict) and str(item.get("starts") or "").strip():
            out.append((_fold(item.get("title")), _fold(item.get("starts"))))
    return tuple(out)


def reviewed() -> List[Tuple[str, str]]:
    """The reviewed items: (the section title folded, the item's opening words folded)."""
    return list(_reviewed_file())


def _fold(text: Any) -> str:
    return " ".join(str(text or "").replace("*", "").replace("’", "'").lower().split()).strip(" :")


def _is_reviewed(title: str, body: str, marks: Sequence[Tuple[str, str]]) -> bool:
    t, b = _fold(title), _fold(body)
    return any((not mt or mt == t) and b.startswith(ms) for mt, ms in marks)


_VERDICT_TAIL_RE = re.compile(r"\s+—\s+esito:.*$", re.DOTALL)        # «— esito: procedibile a querela (…)»
_MARK_VERDICT_RE = re.compile(r"\(((?:co\.|comma)\s*\d+[^():]*):[^()]*\)")    # «(co. 6: non risulta)» -> «(co. 6)»


def _text_only(clause: str) -> str:
    """A clause without what the code computed on the case: the «— esito: …» tail, the «: non risulta» in its mark."""
    return _MARK_VERDICT_RE.sub(r"(\1)", _VERDICT_TAIL_RE.sub("", clause)).strip()


def _quoted(body: str, given: Sequence[str]) -> str:
    """The line reduced to its clauses read from a given article's text, headed by the article ("" when none)."""
    from . import procedure_out as po
    m = po._HEAD_RE.match(body)
    art = po._head_article(m.group("head")) if m else ""
    if not art or not po._given(art, given):
        return ""
    keep = [_text_only(c) for c in po._clauses(body[m.end():]) if po._TEXT_MARK_RE.search(c)]
    keep = [c for c in keep if c]
    if not keep:
        return ""
    return (f"- {m.group('head')}: " + "; ".join(keep) + ".").replace("..", ".")


def _interval_lines(block: str) -> List[str]:
    from . import intervals
    lines = [x.rstrip() for x in (block or "").split("\n") if x.strip()]
    return [x for x in lines if not x.strip().startswith(intervals.HEAD)]


def printed(rendered: str, given: Sequence[str], intervals_block: str = "") -> Tuple[str, Dict[str, Any]]:
    """(the section's body as printed, its log) -- see the module's doc. "" when nothing remains."""
    from . import procedure_out as po
    marks = reviewed()
    blocks: List[Tuple[str, List[str]]] = []      # [(title, kept items)]
    title = ""
    kept: List[str] = []
    dropped: List[str] = []
    reviewed_kept: List[str] = []
    for line in (rendered or "").split("\n"):
        if not line.strip():
            continue
        if po._TITLE_RE.match(line):
            title = line.strip()
            blocks.append((title, []))
            continue
        body = re.sub(r"^\s*[-*•]\s+", "", line).strip()
        if marks and _is_reviewed(title, body, marks):
            item = line.rstrip()
            reviewed_kept.append(body[:200])
        else:
            item = _quoted(body, given)
        if not item:
            dropped.append(body[:200])
            continue
        if not blocks:
            blocks.append(("", []))
        blocks[-1][1].append(item)
        kept.append(item[:200])
    parts = [(f"{t}\n\n" if t else "") + "\n".join(items) for t, items in blocks if items]
    spans = _interval_lines(intervals_block)
    if spans:
        parts.append(INTERVALS_TITLE + "\n\n" + "\n".join(spans))
    text = "\n\n".join(parts).strip()
    log = {"kept": kept, "dropped": dropped, "reviewed": reviewed_kept, "intervals": len(spans), "omitted": not text}
    return text, log


def apply(state: Dict[str, Any], rendered: str) -> Optional[str]:
    """The section's body for opinion_answer (None with the switch off: as before); state[KEY] and the log."""
    if not enabled():
        return None
    op = (state or {}).get("opinion_writer") or {}
    given = [str(x) for x in op.get("articles") or [] if str(x).strip()]
    block = str(((state or {}).get("intervals") or {}).get("block") or "")
    text, log = printed(rendered, given, block)
    if isinstance(state, dict):
        state[KEY] = log
    _log(log)
    return text
