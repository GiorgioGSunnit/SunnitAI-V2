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

from . import suffixes_full as _sx

logger = logging.getLogger(__name__)

FLAG = "STAGE_FROM_TITLE"
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                    "stage_by_unit.json")
TITLE_MAX = 240                 # a title line: at most so many characters
TITLE_LINES = 30                # 79.19.40.36 (3b): the title is looked for in the document's first lines only
REF_LINE_MAX = 60               # 79.19.40.36 (3b): a line under the title holding its article («- a1t. 415 bis c.p.p.-»)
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
    if _sx.on():                    # 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the shared list's place
        return int(m.group(1)), _sx.position(suffix)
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


def _reference(line: str) -> Optional[Tuple[str, str]]:
    """(number, code) of the first article of a procedural code a line names after an «art.» mark (scan damage read:
    «a1t.», «ar1.», «art .», a space inside the number, «bis» or «ter» detached -- case_frame.marked_numbers) with the
    code's sigla or name just after it; None when none."""
    from . import case_frame
    marks = case_frame.marked_numbers(line)
    for number, start, _end in marks:
        last = max(e for _, s_, e in marks if s_ == start)
        for key, code in CODES.items():
            pattern = case_frame._law_pattern({"code": key, "rest": code})
            if pattern is not None and pattern.search(line[last:last + 40]):
                return number, code
    return None


def _is_title(line: str) -> bool:
    return bool(line) and len(line) <= TITLE_MAX and (_capitals(line) or bool(data()["title_start"].search(line)))


def titles(text: str) -> List[Dict[str, Any]]:
    """79.19.40.36 (3b): every title of the document's first TITLE_LINES lines that names an article of a procedural
    code -- a line in capitals (or opening with an act's name) naming it, or followed (within two lines: another
    title line, then a short line holding the reference -- «- a1t. 415 bis c.p.p.-») by the line that names it; a
    document may carry several. Each {line, article, code, stage, unit, status} (stage "" for an article no row maps)."""
    lines = [x for x in (" ".join(raw.split()) for raw in (text or "").splitlines()) if x][:TITLE_LINES]
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        if not _is_title(lines[i]):
            i += 1
            continue
        head, j = [lines[i]], i
        ref = _reference(lines[i])
        while ref is None and j + 1 < len(lines) and j - i < 2:
            nxt = lines[j + 1]
            got = _reference(nxt) if len(nxt) <= REF_LINE_MAX else None
            if got is not None:
                ref, j = got, j + 1
                break
            if _is_title(nxt) and not _reference(nxt):
                head.append(nxt)
                j += 1
                continue
            break
        if ref is not None:
            number, code = ref
            row = unit_of(code, number) or {}
            out.append({"line": " ".join(head)[:TITLE_MAX], "article": f"{_label(number)} {code}", "code": code,
                        "stage": str(row.get("stage") or ""), "unit": str(row.get("unit") or ""),
                        "status": str(row.get("status") or "")})
        i = j + 1
    return out


def title(text: str) -> Optional[Dict[str, Any]]:
    """{line, article, code, stage, unit, status} of the first title (titles) whose article's unit the data maps to a
    stage; None when none."""
    return next((t for t in titles(text) if t.get("stage")), None)


def _label(number: str) -> str:
    m = re.match(r"(\d+)([a-z]*)", number)
    return f"{m.group(1)}-{m.group(2)}" if m and m.group(2) else number


def general(sentence: str) -> bool:
    """A sentence that lists rights or faculties in general, or is conditional or about the future (data
    «general_passage»)."""
    return any(p.search(sentence or "") for p in data()["general"])


# 79.19.40.36 (3b): a line that goes on into the next -- the next opening in lower case, or this one ending on a comma or
# on a word that cannot close a sentence
_GOES_ON_RE = re.compile(r"(?:,|\b(?:di|a|da|in|con|su|per|tra|fra|e|o|ed|od|il|lo|la|i|gli|le|un|uno|una|del|dello|"
                         r"della|dei|degli|delle|al|allo|alla|ai|agli|alle|nel|nello|nella|nei|negli|nelle|sul|sulla|"
                         r"che|non|anche|nonché|ovvero|oppure))\s*$", re.IGNORECASE)


def unwrapped(text: str) -> str:
    """79.19.40.36 (3b): the text with a sentence broken over lines (a scan's fixed-width lines) joined -- a line with no
    closing mark («.», «!», «?», «:», «;») joined to the next when the next opens in lower case or this one ends on a
    comma or on a word that cannot close a sentence. The cause of 3b: «stated» read line by line, so the tail of a rights
    sentence on its own line («esecuzione della pena e …») was no general sentence and set the stage."""
    out: List[str] = []
    for line in (text or "").split("\n"):
        prev = out[-1].rstrip() if out else ""
        if prev and line.strip() and not re.search(r"[.!?:;]\W*$", prev) and not _is_title(prev) and \
                (re.match(r"\s*[a-zà-ÿ(«\"]", line) or _GOES_ON_RE.search(prev)):
            out[-1] = prev + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


def stated(text: str) -> Tuple[str, List[str]]:
    """(the text without its general or conditional sentences, line by line once its broken sentences are joined
    (unwrapped, 79.19.40.36); those sentences)."""
    from . import intake
    kept_lines: List[str] = []
    removed: List[str] = []
    for line in unwrapped(text or "").split("\n"):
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
