"""79.19.40.69 (INTERVALS_COMPUTED, default off): the time between the case's dates, computed.

The case's dates (fact_signals' date patterns, each sentence of the case read in full; a bare year later than the
reference date's, or one after «art.» / «n.» or before «/», is no date), in order; the differences between
consecutive dated events and from each event to the reference date -- the writer's (opinion_writer.reference_date:
the case's own present when it is one day, else the day of the request) -- in days, whole months and whole years. A
date known only to the month or the year gives a range («tra … e …»). The block «INTERVALLI (calcolati)» goes to the
writer (block); its figures count as known for the date and figure checks (opinion_writer: date_removed,
figure_removed). With the switch on fact_signals.present() reads the same reference date. Logged «intervals».
79.19.40.71 (3): each interval in years, months and days, the days in brackets, and a plain comparison («1 anno, 2
mesi e 27 giorni (453 giorni): più di un anno»: span, comparison); the «mesi interi / anni interi» form dropped. After
the writer (opinion_writer.write, the same switch): term_notes -- a paragraph stating one term («entro un anno»), with
two dates both events of the block, saying it respected or lapsed against the computed interval, gets a visible note
(TERM_NOTE), never a deletion; logged «intervals» step «term_note».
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
SPAN = "{ymd} ({d} giorni): {cmp}"     # 79.19.40.71 (3): «1 anno, 2 mesi e 27 giorni (453 giorni): più di un anno»  # «bozza»
SPAN_RANGE = "tra {ymd0} ({d0} giorni) e {ymd1} ({d1} giorni){cmp} (data nota solo al mese o all'anno)"  # «bozza»
SPAN_RANGE_CMP = ": {cmp}"          # a range: the comparison only when both ends give the same one       # «bozza»
UNIT_WORDS = {"y": ("anno", "anni"), "m": ("mese", "mesi"), "d": ("giorno", "giorni")}                  # «bozza»
ONE_WORDS = {"y": "un anno", "m": "un mese", "d": "un giorno"}                                         # «bozza»
CMP_MORE = "più di {n}"                                                                                 # «bozza»
CMP_EXACT = "esattamente {n}"                                                                           # «bozza»
CMP_UNDER_MONTH = "meno di un mese"                                                                     # «bozza»
TERM_NOTE = "[verifica: tra {a} e {b} corrono {d}, {cmp}]"         # 79.19.40.71 (3): after the writer   # «bozza»
TERM_NOTE_DAYS = "{d} giorni"                                                                           # «bozza»
TERM_NOTE_RANGE_DAYS = "tra {d0} e {d1} giorni"                                                         # «bozza»
TERM_MORE = "più di {term}"                                                                             # «bozza»
TERM_NOT_MORE = "non più di {term}"                                                                     # «bozza»
TERM_EVENT = "term_note"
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


def add_months(a: dt.date, n: int) -> dt.date:
    """a plus n calendar months (the day kept, else the month's last)."""
    import calendar
    y, m = divmod(a.month - 1 + n, 12)
    year, month = a.year + y, m + 1
    return dt.date(year, month, min(a.day, calendar.monthrange(year, month)[1]))


def ymd(a: dt.date, b: dt.date) -> Tuple[int, int, int]:
    """79.19.40.71 (3): (years, months, days) from a to b -- whole calendar months, then the days left."""
    if b <= a:
        return 0, 0, 0
    months = _months(a, b)
    return months // 12, months % 12, (b - add_months(a, months)).days


def _unit(n: int, u: str) -> str:
    return f"{n} {UNIT_WORDS[u][0 if n == 1 else 1]}"


def ymd_words(y: int, m: int, d: int) -> str:
    """«1 anno, 2 mesi e 27 giorni»; a zero part left out; all zero «0 giorni»."""
    parts = [_unit(n, u) for n, u in ((y, "y"), (m, "m"), (d, "d")) if n]
    if not parts:
        return _unit(0, "d")
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " e " + parts[-1]


def _amount(n: int, u: str) -> str:
    return ONE_WORDS[u] if n == 1 else _unit(n, u)


def comparison(y: int, m: int, d: int) -> str:
    """79.19.40.71 (3): the plain comparison -- with the whole years (a year or more), else the whole months, else
    «meno di un mese»; «esattamente» when nothing is left over."""
    if y:
        return (CMP_EXACT if not (m or d) else CMP_MORE).format(n=_amount(y, "y"))
    if m:
        return (CMP_EXACT if not d else CMP_MORE).format(n=_amount(m, "m"))
    return CMP_UNDER_MONTH


def span(a: Tuple[dt.date, dt.date], b: Tuple[dt.date, dt.date]) -> str:
    """The time from a to b: exact when both are days, else the range of the earliest and the latest. 79.19.40.71
    (3): years, months and days, the days in brackets, then the plain comparison (comparison); a range its two ends so,
    the comparison only when both ends give the same."""
    if a[0] == a[1] and b[0] == b[1]:
        got = ymd(a[0], b[0])
        return SPAN.format(ymd=ymd_words(*got), d=max(0, (b[0] - a[0]).days), cmp=comparison(*got))
    lo_a, hi_a, lo_b, hi_b = a[0], a[1], b[0], b[1]
    d0, d1 = max(0, (lo_b - hi_a).days), max(0, (hi_b - lo_a).days)
    g0, g1 = ymd(hi_a, lo_b), ymd(lo_a, hi_b)
    c0, c1 = comparison(*g0), comparison(*g1)
    return SPAN_RANGE.format(ymd0=ymd_words(*g0), d0=d0, ymd1=ymd_words(*g1), d1=d1,
                             cmp=SPAN_RANGE_CMP.format(cmp=c0) if c0 == c1 else "")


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


# --- 79.19.40.71 (3): the opinion's terms against the computed intervals ---------------------------------------------

_NUMBER_WORDS = {"un": 1, "uno": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7,
                 "otto": 8, "nove": 9, "dieci": 10, "undici": 11, "dodici": 12, "quindici": 15, "venti": 20,
                 "trenta": 30, "quaranta": 40, "quarantacinque": 45, "sessanta": 60, "novanta": 90,
                 "centoventi": 120, "centottanta": 180, "diciotto": 18, "ventiquattro": 24, "trentasei": 36}
_NUM = r"(\d{1,4}|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")"
TERM_RE = re.compile(r"\b(?:entro|nel\s+termine(?:\s+massimo)?\s+di|termine(?:\s+massimo)?\s+di)\s+"
                     r"(?:il\s+termine\s+(?:massimo\s+)?di\s+|i\s+|gli\s+)?" + _NUM + r"\s+(giorn[oi]|mes[ei]|ann[oi])\b",
                     re.IGNORECASE)
_KEPT_NEG_RE = re.compile(r"\bnon\s+(?:è\s+|e'\s+|sia\s+|era\s+|risulta\s+|appare\s+|è\s+ancora\s+|ancora\s+)?"
                          r"(?:decors|scadut|spirat|maturat|tardiv)\w*", re.IGNORECASE)
_LAPSED_NEG_RE = re.compile(r"\bnon\s+(?:è\s+|e'\s+|sia\s+|era\s+|risulta\s+|appare\s+)?(?:stat[oa]\s+)?"
                            r"(?:rispettat|osservat)\w*", re.IGNORECASE)
_KEPT_RE = re.compile(r"\b(?:rispettat[oaie]|osservat[oaie]|tempestiv\w*)\b", re.IGNORECASE)
_LAPSED_RE = re.compile(r"\b(?:decors[oaie]|scadut[oaie]|spirat[oaie]|tardiv\w*|oltre\s+il\s+termine|fuori\s+termine)\b",
                        re.IGNORECASE)
_ITEM_RE = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")
KEPT, LAPSED = "rispettato", "decorso"


def _paragraphs(text: str) -> List[Tuple[int, int]]:
    """(first line, last line) of each paragraph: lines between blank lines, a list item its own."""
    lines = text.split("\n")
    out: List[Tuple[int, int]] = []
    start = None
    for i, line in enumerate(lines):
        if not line.strip():
            if start is not None:
                out.append((start, i - 1))
            start = None
            continue
        if start is not None and _ITEM_RE.match(line):
            out.append((start, i - 1))
            start = None
        if start is None:
            start = i
    if start is not None:
        out.append((start, len(lines) - 1))
    return out


def claim(paragraph: str) -> str:
    """What the paragraph says of the term: KEPT, LAPSED, or "" (none, or both)."""
    sides = set()
    rest = paragraph
    for rx, side in ((_KEPT_NEG_RE, KEPT), (_LAPSED_NEG_RE, LAPSED)):
        if rx.search(rest):
            sides.add(side)
            rest = rx.sub(" ", rest)
    if _KEPT_RE.search(rest):
        sides.add(KEPT)
    if _LAPSED_RE.search(rest):
        sides.add(LAPSED)
    return next(iter(sides)) if len(sides) == 1 else ""


def _term_end(start: dt.date, n: int, unit: str) -> dt.date:
    u = unit.lower()[:3]
    if u == "gio":
        return start + dt.timedelta(days=n)
    return add_months(start, n * (12 if u == "ann" else 1))


def verdict(a: Tuple[dt.date, dt.date], b: Tuple[dt.date, dt.date], n: int, unit: str) -> str:
    """KEPT when every reading of the two dates falls within the term, LAPSED when every one falls beyond it, else ""
    (a range on both sides)."""
    if b[1] <= _term_end(a[0], n, unit):
        return KEPT
    if b[0] > _term_end(a[1], n, unit):
        return LAPSED
    return ""


def _at(written: str, lo: dt.date, hi: dt.date) -> str:
    return f"il {written}" if lo == hi else written


def term_notes(text: str, state: Optional[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """79.19.40.71 (3, INTERVALS_COMPUTED): a paragraph of the opinion stating one term («entro un anno», «entro tre
    mesi», «nel termine di quindici giorni»), with exactly two dates, both events of the INTERVALLI block, and saying the
    term respected or lapsed (one side only) contrary to the computed interval -- the paragraph kept, a visible note
    appended (TERM_NOTE), logged «term_note». Anything less certain is left alone: no note."""
    iv = (state or {}).get("intervals") if isinstance((state or {}).get("intervals"), dict) else {}
    events = {(str(e.get("earliest")), str(e.get("latest"))) for e in iv.get("events") or [] if isinstance(e, dict)}
    if not enabled() or not text or len(events) < 2:
        return text, []
    try:
        latest_year = dt.date.fromisoformat(str(iv.get("reference"))).year
    except (TypeError, ValueError):
        latest_year = 9999
    lines = text.split("\n")
    notes: List[Dict[str, Any]] = []
    for first, last in _paragraphs(text):
        para = "\n".join(lines[first:last + 1])
        terms = {(m.group(1).lower(), m.group(2).lower()): m.group(0) for m in TERM_RE.finditer(para)}
        if len(terms) != 1:
            continue
        (num, unit), term_written = next(iter(terms.items()))
        n = int(num) if num.isdigit() else _NUMBER_WORDS.get(num, 0)
        if n <= 0:
            continue
        found, seen = [], set()
        for _, lo, hi, w in dates_in(para, latest_year):
            if (lo, hi) not in seen:
                seen.add((lo, hi))
                found.append((lo, hi, w))
        if len(found) != 2 or not all((lo.isoformat(), hi.isoformat()) in events for lo, hi, _ in found):
            continue
        said = claim(para)
        if not said:
            continue
        (lo_a, hi_a, wa), (lo_b, hi_b, wb) = sorted(found, key=lambda x: (x[0], x[1]))
        got = verdict((lo_a, hi_a), (lo_b, hi_b), n, unit)
        if not got or got == said:
            continue
        exact = lo_a == hi_a and lo_b == hi_b
        days = TERM_NOTE_DAYS.format(d=(lo_b - lo_a).days) if exact else TERM_NOTE_RANGE_DAYS.format(
            d0=max(0, (lo_b - hi_a).days), d1=max(0, (hi_b - lo_a).days))
        term = " ".join(term_written.split()[-2:])
        cmp = (TERM_MORE if got == LAPSED else TERM_NOT_MORE).format(term=term)
        note = TERM_NOTE.format(a=_at(wa, lo_a, hi_a), b=_at(wb, lo_b, hi_b), d=days, cmp=cmp)
        lines[last] = lines[last].rstrip() + " " + note
        notes.append({"paragraph": para[:300], "term": term_written, "said": said, "computed": got,
                      "dates": [wa, wb], "note": note})
    if notes:
        _log({"step": TERM_EVENT, "notes": notes})
    return "\n".join(lines), notes
