"""79.19.40.69 (INTERVALS_COMPUTED, default off): the time between the case's dates, computed.

The case's dates (fact_signals' date patterns, each sentence of the case read in full; a bare year later than the
reference date's, or one after «art.» / «n.» or before «/», is no date), in order; the differences between
consecutive dated events and from each event to the reference date -- the writer's (opinion_writer.reference_date:
the case's own present when it is one day, else the day of the request) -- in days, whole months and whole years. A
date known only to the month or the year gives a range («tra … e …»). The block «INTERVALLI (calcolati)» goes to the
writer (block); its figures count as known for the date and figure checks (opinion_writer: date_removed,
figure_removed). With the switch on fact_signals.present() reads the same reference date. Logged «intervals».
Off: nothing read, nothing changed.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLAG = "INTERVALS_COMPUTED"
EVENT = "intervals"
HEAD = "INTERVALLI (calcolati)"                                                                   # «bozza»
LINE = "- dal {a} ({sa}) al {b} ({sb}): {span}"                                                  # «bozza»
LINE_REF = "- dal {a} ({sa}) alla data di riferimento ({b}): {span}"                              # «bozza»
SPAN = "{d} giorni, pari a {m} mesi interi e {y} anni interi"                                    # «bozza»
SPAN_RANGE = ("tra {d0} e {d1} giorni, tra {m0} e {m1} mesi interi, tra {y0} e {y1} anni interi "
              "(data nota solo al mese o all'anno)")                                             # «bozza»
MAX_EVENTS = 12
_BEFORE_NUMBER_RE = re.compile(r"(?:\bart(?:t|icol[oi])?\.?|\bn\.|\bnum(?:ero)?\.?|\bl\.|\blegge|\bd\.lgs\.?|"
                               r"\bd\.p\.r\.?)\s*$", re.IGNORECASE)


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("intervals: not logged", exc_info=True)


def dates_in(text: str, latest_year: int = 9999) -> List[Tuple[int, dt.date, dt.date, str]]:
    """(position, earliest, latest, as written) of every date the text holds, the more precise forms first."""
    from . import fact_signals as fs
    found: List[Tuple[int, dt.date, dt.date, str]] = []
    taken: List[Tuple[int, int]] = []
    for pattern, kind in fs._DATE_PATTERNS:
        for m in pattern.finditer(text or ""):
            a, b = m.span()
            if any(a < e and s < b for s, e in taken):
                continue
            try:
                if kind == "week":
                    lo = dt.date(int(m.group(3)), fs._MONTHS[m.group(2).lower()], int(m.group(1)))
                    hi = dt.date(int(m.group(6)), fs._MONTHS[m.group(5).lower()], int(m.group(4)))
                elif kind == "dmy":
                    lo = hi = dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
                elif kind == "ymd":
                    lo = hi = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                elif kind == "d month y":
                    lo = hi = dt.date(int(m.group(3)), fs._MONTHS[m.group(2).lower()], int(m.group(1)))
                elif kind == "month y":
                    import calendar
                    year, month = int(m.group(2)), fs._MONTHS[m.group(1).lower()]
                    lo, hi = dt.date(year, month, 1), dt.date(year, month, calendar.monthrange(year, month)[1])
                else:
                    year = int(m.group(1))
                    before, after = (text or "")[max(0, a - 12):a], (text or "")[b:b + 1]
                    if year > latest_year or _BEFORE_NUMBER_RE.search(before) or after == "/" or before.endswith("/"):
                        continue
                    lo, hi = dt.date(year, 1, 1), dt.date(year, 12, 31)
            except (ValueError, KeyError):
                continue
            taken.append((a, b))
            found.append((a, lo, hi, m.group(0)))
    return sorted(found)


def reference(state: Dict[str, Any]) -> Tuple[dt.date, str]:
    """(the reference date, as written) -- opinion_writer.reference_date's."""
    from . import fact_signals as fs
    facts: Dict[str, Any] = {}
    try:
        if (state or {}).get("analysis"):
            from .interactive_flow import _facts, _restored_analysis
            facts = _facts(_restored_analysis(state["analysis"])) or {}
    except Exception:           # noqa: BLE001
        facts = {}
    got = fs.parse_date(str(facts.get("present_date") or "")) if facts.get("present_date") else None
    if got and got[0] == got[1]:
        return got[0], fs._written_day(got[0])
    today = fs.reply_today()
    return today, fs._written_day(today)


def _months(a: dt.date, b: dt.date) -> int:
    return max(0, (b.year - a.year) * 12 + (b.month - a.month) - (1 if b.day < a.day else 0))


def span(a: Tuple[dt.date, dt.date], b: Tuple[dt.date, dt.date]) -> str:
    """The time from a to b: exact when both are days, else the range of the earliest and the latest."""
    if a[0] == a[1] and b[0] == b[1]:
        d, m = (b[0] - a[0]).days, _months(a[0], b[0])
        return SPAN.format(d=d, m=m, y=m // 12)
    lo_a, hi_a, lo_b, hi_b = a[0], a[1], b[0], b[1]
    d0, d1 = max(0, (lo_b - hi_a).days), max(0, (hi_b - lo_a).days)
    m0, m1 = _months(hi_a, lo_b) if lo_b >= hi_a else 0, _months(lo_a, hi_b)
    return SPAN_RANGE.format(d0=d0, d1=d1, m0=m0, m1=m1, y0=m0 // 12, y1=m1 // 12)


def computed(state: Dict[str, Any]) -> Dict[str, Any]:
    """{events [{sid, written, earliest, latest}], lines [...], reference} -- the case's sentences (verbatim ones)."""
    from . import interactive_flow as flow
    ref, ref_written = reference(state)
    whole = " ".join(flow.case_text(state).split())
    events = []
    for s in state.get("sentences") or flow.case_sentences(state):
        text = " ".join(str((s or {}).get("text") or "").split()) if isinstance(s, dict) else ""
        if not text or text not in whole:
            continue
        for _, lo, hi, w in dates_in(text, ref.year):
            events.append({"sid": str(s.get("id") or ""), "written": w, "earliest": lo, "latest": hi})
    events.sort(key=lambda e: (e["earliest"], e["latest"]))
    seen, uniq = set(), []
    for e in events:
        k = (e["earliest"], e["latest"])
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    uniq = uniq[:MAX_EVENTS]
    lines = []
    for x, y in zip(uniq, uniq[1:]):
        lines.append(LINE.format(a=x["written"], sa=x["sid"], b=y["written"], sb=y["sid"],
                                 span=span((x["earliest"], x["latest"]), (y["earliest"], y["latest"]))))
    for x in uniq:
        if x["latest"] <= ref:
            lines.append(LINE_REF.format(a=x["written"], sa=x["sid"], b=ref_written,
                                         span=span((x["earliest"], x["latest"]), (ref, ref))))
    return {"events": [{**e, "earliest": e["earliest"].isoformat(), "latest": e["latest"].isoformat()} for e in uniq],
            "lines": lines, "reference": ref.isoformat()}


def block(state: Optional[Dict[str, Any]]) -> str:
    """The writer's block ("" with the switch off or no interval); kept in state["intervals"], logged."""
    if not enabled() or not state:
        return ""
    try:
        got = computed(state)
    except Exception as exc:    # noqa: BLE001 -- no block: the writer as before
        logger.warning("intervals: not computed: %s", exc)
        _log({"error": f"{type(exc).__name__}: {exc}"[:200]})
        return ""
    text = f"{HEAD}:\n" + "\n".join(got["lines"]) if got["lines"] else ""
    state["intervals"] = {**got, "block": text}
    _log({"events": got["events"], "reference": got["reference"], "block": text})
    return text
