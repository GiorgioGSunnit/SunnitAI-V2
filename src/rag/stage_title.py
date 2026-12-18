"""79.19.40.35 (part 5, STAGE_FROM_TITLE, default false): the stage of a proceeding is read from the act, not from words
anywhere in it.

On a document issued by an authority the stage rule set «esecuzione» and a prior «condanna» from the document's
standard passages -- the list of the person's rights, conditional clauses about what may happen later -- while the act's
own title names the article that governs it and puts the proceeding at a much earlier stage. On:

  title(text)       the act's title -- a line of the text in capitals (or opening with an act's name, data
                    «title_start»), naming an article of a procedural code after an «art.» mark (read with the number
                    normalisation of the charge check: case_frame.marked_numbers) -- and the stage of that article's
                    unit (data/stage_by_unit.json «codes»: a code's books and titles, rows «bozza»); None when none.
  stated(text)      the text without the sentences that list rights or faculties in general, or are conditional or about
                    the future (data «general_passage»): a stage or a decision word sets nothing there -- intake's
                    stage_rule, prior_decisions and judgment_given read this text.
  ignored(text)     the stage and decision words found only in those sentences (logged).

posture.of: with a title, its stage; the log procedure_stage gains {from: «title» / «sentence» / «frame», title_article,
ignored}. Off: today's reading.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLAG = "STAGE_FROM_TITLE"
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                    "stage_by_unit.json")
TITLE_MAX = 240                 # a title line: at most so many characters
CAPITALS = 0.7                  # a title in capitals: this share of its letters (outside brackets) upper case
CODES = {"cpp": "c.p.p.", "cpc": "c.p.c."}
SUFFIX_ORDER = ("", "bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "novies", "decies")
_DATA: Dict[str, Any] = {}


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def data() -> Dict[str, Any]:
    if "codes" not in _DATA:
        try:
            with open(FILE, encoding="utf-8") as f:
                got = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("stage_title: %s not read: %s", FILE, exc)
            got = {}
        _DATA["codes"] = got.get("codes") or {}
        _DATA["general"] = [re.compile(p, re.IGNORECASE) for p in got.get("general_passage") or []]
        _DATA["title_start"] = re.compile(got.get("title_start") or r"(?!x)x", re.IGNORECASE)
    return _DATA


def _order(number: str) -> Tuple[int, int]:
    m = re.match(r"(\d+)\s*-?\s*([a-z]*)", str(number or "").lower())
    if not m:
        return (-1, 0)
    suffix = m.group(2)
    return int(m.group(1)), SUFFIX_ORDER.index(suffix) if suffix in SUFFIX_ORDER else 0


def unit_of(code: str, number: str) -> Optional[Dict[str, Any]]:
    """The row of data «codes» whose range holds the article; None outside every row."""
    at = _order(number)
    for row in data()["codes"].get(code) or []:
        if _order(row.get("from")) <= at <= _order(row.get("to")):
            return row
    return None


def _capitals(line: str) -> bool:
    letters = [c for c in re.sub(r"\([^)]*\)", " ", line) if c.isalpha()]
    return len(letters) >= 12 and sum(1 for c in letters if c.isupper()) >= CAPITALS * len(letters)


def title(text: str) -> Optional[Dict[str, Any]]:
    """{line, article, code, stage, unit, status} of the first title line naming an article of a procedural code whose
    unit the data maps to a stage; None when none."""
    from . import case_frame
    for raw in (text or "").splitlines():
        line = " ".join(raw.split())
        if not line or len(line) > TITLE_MAX:
            continue
        if not (_capitals(line) or data()["title_start"].search(line)):
            continue
        for number, start, end in case_frame.marked_numbers(line):
            last = max(e for _, s_, e in case_frame.marked_numbers(line) if s_ == start)
            for key, code in CODES.items():
                pattern = case_frame._law_pattern({"code": key, "rest": code})
                if pattern is not None and pattern.search(line[last:last + 40]):
                    row = unit_of(code, number)
                    if row is not None:
                        return {"line": line[:TITLE_MAX], "article": f"{_label(number)} {code}", "code": code,
                                "stage": str(row.get("stage") or ""), "unit": str(row.get("unit") or ""),
                                "status": str(row.get("status") or "")}
    return None


def _label(number: str) -> str:
    m = re.match(r"(\d+)([a-z]*)", number)
    return f"{m.group(1)}-{m.group(2)}" if m and m.group(2) else number


def general(sentence: str) -> bool:
    """A sentence that lists rights or faculties in general, or is conditional or about the future (data
    «general_passage»)."""
    return any(p.search(sentence or "") for p in data()["general"])


def stated(text: str) -> Tuple[str, List[str]]:
    """(the text without its general or conditional sentences, line by line; those sentences)."""
    from . import intake
    kept_lines: List[str] = []
    removed: List[str] = []
    for line in (text or "").split("\n"):
        kept = []
        for s in intake.sentences(line):
            (removed if general(s) else kept).append(s)
        kept_lines.append(" ".join(kept))
    return "\n".join(kept_lines), removed


def ignored(text: str) -> List[str]:
    """The stage and decision words (intake's stage markers and decision outcomes) found only in the general or
    conditional sentences of the text."""
    from . import intake
    kept, removed = stated(text)
    patterns = [p for _, p in intake._STAGE_MARKERS] + [re.compile(rf"\b(?:{p})", re.IGNORECASE)
                                                       for _, p in intake._OUTCOMES]
    out: List[str] = []
    for sentence in removed:
        for p in patterns:
            for m in p.finditer(sentence):
                word = " ".join(m.group(0).split()).lower()
                if word and word not in out and not re.search(re.escape(word), kept, re.IGNORECASE):
                    out.append(word)
    return out[:12]
