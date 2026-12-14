"""79.19.40.11 (items 2, 3): how current each loaded law is, read from the corpus itself, and the lines that print it.

Stored per law in data/corpus_expected.json «currency» {document name: record} (scripts/law_currency.py derives it,
offline, once per law and again after any load; --apply merges it):

  text_as_of            the date the loaded text is current to (ISO), from the document itself (a Normattiva print's
                        «Vigente al: dd-mm-yyyy», an edition's own date) or its properties (its file name)
  status                vigente | sostituita | abrogata | non ancora in vigore
  status_from           the date that status takes effect (ISO)
  replaced_by           the law that replaces it, as the passage names it
  replaced_by_document  that law's loaded document, when it is loaded
  loaded_on             the day the document was loaded (the BE ingest log, scripts/ingest_load_days.py) -- printed as
                        such, never as the date the text is current to
  source                {field: {"from": document | properties | notes | later_law | code, "where", "passage"}}
                        («code»: 79.19.40.13, the law's own application clause read by code from its PDF)

Every value comes with the passage it was read from; the code checks the passage is in the loaded text and the value in
the passage (verify_*); a value with no supporting passage stays empty. Nothing comes from the model's own knowledge.
«not_statutes»: the primary documents that are no statute (contract templates, forms, instructions, circulars ...),
by name -- no currency record.

Printing (item 3, flag SOURCES_CURRENCY, default off): sources_block -- one line per law the reply cites, «testo
aggiornato al …» or «testo caricato il …», and when the status is not «vigente» one warning line naming the replacing
law (loaded or not). Texts: data/sources_block.json, drafts for the lawyer.

79.19.40.13 (item 1): a law not yet in force. A law is «non ancora in vigore» when its own record says so (status_from
its date; no date: never usable), or when the record of the law it replaces names it as the replacing law with a date
still to come (replaced_by_document, else the loaded document whose data/corpus_expected.json citation is the number
and year replaced_by cites) -- the gap between a load and the next derivation. usable(name, today, facts): not before
its date; from its date, not for a case whose facts predate it (the law in force at the time of the facts is used).
Such a law's rows are no line and no source (gate_rows: the retrieval, the follow-up's search; the sources block skips
it). The law it replaces: before the date, its warning says it will be replaced and names the new law, loaded but not
yet in force; from the date, the «sostituita» warning as before; for facts before the date, a line saying the law in
force at the time of the facts is applied.
"""
import datetime as dt
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _enabled

FLAG = "SOURCES_CURRENCY"
STATUSES = ("vigente", "sostituita", "abrogata", "non ancora in vigore")
NOT_YET = "non ancora in vigore"             # 79.19.40.13 (item 1)
ENDED = ("sostituita", "abrogata")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPECTED_FILE = os.path.join(ROOT, "data", "corpus_expected.json")
TEXTS_FILE = os.path.join(ROOT, "data", "sources_block.json")
TAX_FILE = os.path.join(ROOT, "data", "tax_time_rules.json")      # 79.19.40.26 (part 4b): the lawyer's section 4
_DATA: Dict[str, Any] = {}

MONTHS = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
          "novembre", "dicembre")
_MONTH_RE = "|".join(MONTHS)
_NUM_DATE = re.compile(r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*((?:18|19|20)\d{2})(?!\d)")
_ISO_DATE = re.compile(r"(?<!\d)((?:18|19|20)\d{2})-(\d{1,2})-(\d{1,2})(?!\d)")
_WORD_DATE = re.compile(rf"(?<!\d)(\d{{1,2}})\s*(?:°|º|o\b)?\s*({_MONTH_RE})\s+((?:18|19|20)\d{{2}})(?!\d)", re.I)
# a file name's date: «7-maggio-2026», «17122025», «30122025», «28052024»
_NAME_WORD_DATE = re.compile(rf"(?<!\d)(\d{{1,2}})[-_ ]({_MONTH_RE})[-_ ]((?:19|20)\d{{2}})(?!\d)", re.I)
_NAME_PACKED_DATE = re.compile(r"(?<!\d)(0[1-9]|[12]\d|3[01])(0[1-9]|1[0-2])((?:19|20)\d{2})(?!\d)")
# a law's citation: «16 marzo 1942, n. 267», «n. 267 del 16 marzo 1942», «267/1942»
_CITE_LONG = re.compile(rf"(\d{{1,2}})\s*(?:°|º)?\s*({_MONTH_RE})\s+((?:18|19|20)\d{{2}})\s*,?\s*n\.?\s*(\d{{1,5}})", re.I)
_CITE_SHORT = re.compile(r"(?<![\d/])(\d{1,5})\s*/\s*((?:18|19|20)\d{2})(?!\d)")
_CITE_FILE = re.compile(r"(?<!\d)(\d{1,5})\s*[_-]\s*((?:18|19|20)\d{2})(?!\d)")
_CITE_N_YEAR = re.compile(r"\bn\.?\s*(\d{1,5})\b[^.;]{0,40}?((?:18|19|20)\d{2})", re.I)


def norm_text(text: Any) -> str:
    """The text as the checks read it: NFKC, typographic quotes and dashes plain, whitespace collapsed, lower case."""
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("«", '"').replace("»", '"')
    t = t.replace("–", "-").replace("—", "-").replace("­", "")
    t = re.sub(r"(?<=[^\W\d_])-\s+(?=[^\W\d_])", "", " ".join(t.split()))     # a word cut at the line's end: «liquida- zione»
    return t.lower()


def dates_in(text: Any) -> List[str]:
    """Every date the text writes, ISO, in order (dd-mm-yyyy, dd/mm/yyyy, d mese yyyy, «1° gennaio 2027», yyyy-mm-dd)."""
    t = str(text or "")
    found: List[Tuple[int, str]] = []

    def add(pos, y, m, d):
        try:
            y, m, d = int(y), int(m), int(d)
            if 1 <= m <= 12 and 1 <= d <= 31:
                found.append((pos, f"{y:04d}-{m:02d}-{d:02d}"))
        except ValueError:
            pass
    for x in _NUM_DATE.finditer(t):
        add(x.start(), x.group(3), x.group(2), x.group(1))
    for x in _ISO_DATE.finditer(t):
        add(x.start(), x.group(1), x.group(2), x.group(3))
    for x in _WORD_DATE.finditer(t):
        add(x.start(), x.group(3), MONTHS.index(x.group(2).lower()) + 1, x.group(1))
    return [d for _, d in sorted(found)]


def name_dates(name: Any) -> List[str]:
    """The dates a file name writes («codice-crisi-impresa-5-febbraio-2026-DEF», «Codice Medicinali - 17122025»)."""
    t = str(name or "")
    out = [f"{int(x.group(3)):04d}-{MONTHS.index(x.group(2).lower()) + 1:02d}-{int(x.group(1)):02d}"
           for x in _NAME_WORD_DATE.finditer(t)]
    out += [f"{x.group(3)}-{x.group(2)}-{x.group(1)}" for x in _NAME_PACKED_DATE.finditer(t)]
    return out + [d for d in dates_in(t) if d not in out]


def citations_in(text: Any) -> List[Tuple[str, str]]:
    """(number, year) of every law the text cites («16 marzo 1942, n. 267», «267/1942», «n. 10 ... 2026»), in order."""
    t = str(text or "")
    found: List[Tuple[int, Tuple[str, str]]] = []
    for x in _CITE_LONG.finditer(t):
        found.append((x.start(), (str(int(x.group(4))), x.group(3))))
    for x in _CITE_SHORT.finditer(t):
        found.append((x.start(), (str(int(x.group(1))), x.group(2))))
    out: List[Tuple[str, str]] = []
    for _, c in sorted(found):
        if c not in out:
            out.append(c)
    return out


def own_citation(props: Dict[str, Any], name: str = "", title: str = "") -> Optional[Tuple[str, str]]:
    """The document's own (number, year): its title / extracted title / document number with its date's year, else its
    file name («602_1973.pdf», «d_P_R_ 600-1973.pdf»); None for a code with none (the c.c.)."""
    for text in (title, props.get("extracted_title"), props.get("document_number"), name):
        got = [c for c in citations_in(text)]
        if got:
            return got[0]
    number = re.sub(r"\D", "", str(props.get("document_number") or "").split("/")[0])
    years = re.findall(r"(?:18|19|20)\d{2}", str(props.get("date_enacted") or ""))
    if number and years:
        return str(int(number)), years[0]
    m = _CITE_FILE.search(str(props.get("file_name") or ""))
    return (str(int(m.group(1))), m.group(2)) if m else None


# --- statutes and the rest --------------------------------------------------------------------------------------------

_NOT_STATUTE = (
    ("contract template", r"^contratto di locazione\b|^locazione abitativa\b|\bfac-?simile\b"),
    ("form instructions", r"\bistruzioni\b|\bmodello\b|\bmanuale\b"),
    ("circular", r"\bcircolare\b"),
    ("supervisory provision", r"\bprovvedimento\b|\bdisposizioni in materia di adeguata verifica\b|"
                              r"\bregolamento generale della banca d'italia\b|\bindicatori di anomalia\b"),
    ("guidelines", r"\brelazione finale\b|\borientamenti\b"),
    ("agency guidance", r"\bregime agevolato\b|\bagenzia delle? entrate\b"),
    ("professional or federation code", r"\bcodice deontologico\b|\bgiustizia sportiva\b"),
)


def statute_kind(name: Any) -> str:
    """"" for a statute (a law, decree, code, testo unico, EU act, constitution, convention, treaty); else what the
    document is (contract template, form instructions, circular ...). Code's draft, the list is data for review."""
    low = norm_text(name)
    for kind, pattern in _NOT_STATUTE:
        if re.search(pattern, low):
            return kind
    return ""


# --- the checks: a value only with its passage ---------------------------------------------------------------------------

def passage_in(passage: str, texts: Sequence[str]) -> bool:
    """The passage is in one of the loaded texts (normalised)."""
    p = norm_text(passage)
    return bool(p) and any(p in norm_text(t) for t in texts)


def quote_in(quote: str, passage: str) -> bool:
    q = norm_text(quote).strip(" .\"'")
    return len(q) >= 8 and q in norm_text(passage)


def verify_date(value: str, quote: str) -> bool:
    """The ISO date is one the quote writes."""
    return bool(value) and value in dates_in(quote)


_CITED_DATE = re.compile(r"(?:\d{1,2}°?\s+[a-zà-ú]+\s+\d{4}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}),?\s*n\.\s*\d+", re.I)


def verify_effective_date(value: str, quote: str) -> bool:
    """The ISO date is one the quote writes outside a law's citation («D.Lgs. 12 gennaio 2019, n. 14» is the law's
    date, not the day a status runs from)."""
    return verify_date(value, _CITED_DATE.sub(" ", str(quote or "")))


def verify_law(replaced_by: str, quote: str) -> bool:
    """The replacing law's citation (number and year) is one the quote cites."""
    got = citations_in(replaced_by)
    return bool(got) and any(c in citations_in(quote) or _number_year_near(c, quote) for c in got)


def _number_year_near(c: Tuple[str, str], quote: str) -> bool:
    return any((str(int(m.group(1))), m.group(2)) == c for m in _CITE_N_YEAR.finditer(quote))


# --- the stored records and the printed lines -----------------------------------------------------------------------------

def expected() -> Dict[str, Any]:
    if "expected" not in _DATA:
        try:
            with open(EXPECTED_FILE, encoding="utf-8") as fh:
                _DATA["expected"] = json.load(fh)
        except (OSError, ValueError):
            _DATA["expected"] = {}
    return _DATA["expected"]


def texts() -> Dict[str, Any]:
    if "texts" not in _DATA:
        with open(TEXTS_FILE, encoding="utf-8") as fh:
            _DATA["texts"] = json.load(fh)
    return _DATA["texts"]


def enabled() -> bool:
    return _enabled(FLAG, False)


def record(name: str) -> Dict[str, Any]:
    return dict((expected().get("currency") or {}).get(" ".join(str(name or "").split())) or {})


def printed_date(iso: str) -> str:
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})$", str(iso or ""))
    return f"{m.group(3)}/{m.group(2)}/{m.group(1)}" if m else str(iso or "")


def _plain(name: str) -> str:
    """The document's name without its loading or edition year (corpus_laws.without_edition), as every answer prints
    it (the follow-up's loading_years_out takes the year off after the block is added)."""
    try:
        from . import corpus_laws
        return corpus_laws.without_edition(name) or name
    except Exception:           # noqa: BLE001
        return name


def _label(name: str) -> str:
    """The law as the reply cites it: its legal citation where data/corpus_expected.json maps the document, with the
    document's name without its loading year («d.P.R. 309/1990 (Testo Unico sugli Stupefacenti)»), else that name."""
    try:
        from . import corpus_laws
        cite = corpus_laws.citation_of(name)
    except Exception:           # noqa: BLE001 -- no mapping read: the name
        cite = ""
    plain = _plain(name)
    return f"{cite} ({plain})" if cite and cite != plain else plain


# --- 79.19.40.13 (item 1): a law not yet in force ------------------------------------------------------------------------

def _iso_day(value: Any) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(str(value or "")[:10])
    except ValueError:
        return None


def today() -> dt.date:
    """The day of the request (fact_signals.reply_today: FACT_SIGNALS_TODAY in tests and simulations)."""
    from . import fact_signals
    return fact_signals.reply_today()


_TAX_YEAR = re.compile(r"\b(?:anno|periodo)\s+d['’]\s*imposta\s+((?:19|20)\d{2})\b", re.I)


def facts_of(case: Any) -> Optional[Tuple[dt.date, str]]:
    """(the earliest date the case states, its words) -- lawyer_method.fact_date, and a tax year («anno d'imposta
    2022»: its first day); None when the case states none."""
    from . import lawyer_method
    found = [x for x in (lawyer_method.fact_date(str(case or "")),) if x]
    found += [(dt.date(int(m.group(1)), 1, 1), m.group(0)) for m in _TAX_YEAR.finditer(str(case or ""))]
    return min(found, key=lambda x: x[0]) if found else None


def _citation_key(name: str) -> Optional[Tuple[str, str]]:
    """The (number, year) data/corpus_expected.json gives the document's law (its archive names hold the name)."""
    try:
        from . import corpus_laws
        spec = corpus_laws._spec(corpus_laws.citation_of(name))
    except Exception:           # noqa: BLE001
        return None
    number, year = str(spec.get("number") or ""), str(spec.get("year") or "")
    return (str(int(number)), year) if number.isdigit() and year else None


def successor(name: str, loaded: Optional[Sequence[str]] = None) -> str:
    """The loaded document that replaces the law: the record's replaced_by_document, else the one loaded document whose
    citation is the number and year the record's replaced_by cites; "" for none."""
    rec = record(name)
    doc = str(rec.get("replaced_by_document") or "")
    if doc:
        return doc
    cites = citations_in(rec.get("replaced_by") or "")
    if not cites or not loaded:
        return ""
    hits = [n for n in loaded if n != name and _citation_key(n) in cites]
    return hits[0] if len(hits) == 1 else ""


def _all_names(loaded: Optional[Sequence[str]]) -> List[str]:
    return list(loaded) if loaded is not None else list((expected().get("currency") or {}).keys())


def replaced_laws(name: str, loaded: Optional[Sequence[str]] = None) -> List[str]:
    """The laws whose record names this document as the one replacing them (successor)."""
    names = list(dict.fromkeys(list((expected().get("currency") or {}).keys()) + list(loaded or [])))
    return [n for n in names if n != name and str(record(n).get("status") or "") in ENDED
            and successor(n, _all_names(loaded)) == name]


def in_force_from(name: str, loaded: Optional[Sequence[str]] = None) -> Tuple[bool, str]:
    """(not yet in force by the records, the date it applies from -- "" when none is known): its own record's «non
    ancora in vigore», else a replaced law's record naming it with a date (the earliest)."""
    rec = record(name)
    if str(rec.get("status") or "") == NOT_YET:
        return True, str(rec.get("status_from") or "")
    dates = sorted(str(record(o).get("status_from") or "") for o in replaced_laws(name, loaded)
                   if record(o).get("status_from"))
    return (True, dates[0]) if dates else (False, "")


def tax_rules() -> Dict[str, Any]:
    """79.19.40.26 (part 4b): data/tax_time_rules.json, read once ({} when missing or unreadable)."""
    if "tax" not in _DATA:
        try:
            with open(TAX_FILE, encoding="utf-8") as f:
                _DATA["tax"] = json.load(f)
        except (OSError, ValueError):
            _DATA["tax"] = {}
    return _DATA["tax"]


def case_rito(case: Any) -> str:
    """The case's rito as its text reads it (rito_procedure.rito_of with no frame), "" for none."""
    if not str(case or "").strip():
        return ""
    try:
        from .rito_procedure import rito_of
        return str(rito_of("", str(case))[0] or "")
    except Exception:           # noqa: BLE001 -- no rito: the rules that need none
        return ""


def tax_rule(name: str, case: Any = "") -> Dict[str, Any]:
    """79.19.40.26 (part 4b): the lawyer's rule on which law applies (data/tax_time_rules.json «regole») for this law in
    this case -- the first whose «laws» hold its archive name and whose «riti» / «riti_not» admit the case's rito
    (case_rito); {} for none."""
    doc = " ".join(str(name or "").split())
    rito = None
    for rule in tax_rules().get("regole") or []:
        if doc not in {" ".join(str(x).split()) for x in rule.get("laws") or []}:
            continue
        if rule.get("riti") or rule.get("riti_not"):
            rito = case_rito(case) if rito is None else rito
            if rule.get("riti") and rito not in rule["riti"]:
                continue
            if rito in (rule.get("riti_not") or []):
                continue
        return rule
    return {}


def usable(name: str, on: Optional[dt.date] = None, facts: Optional[Tuple[dt.date, str]] = None,
           loaded: Optional[Sequence[str]] = None, case: Any = "") -> Tuple[bool, str]:
    """(the law can be a line or a source, why not: «not_yet» before its date, «no_date» when its records give none,
    «facts_before» from its date for a case whose facts predate it). 79.19.40.26 (part 4b): a law the lawyer's tax
    rules read by the procedural act's date («act») or by art. 2 c.p. («art2cp») is never set aside for the facts'
    date (tax_rule: the case's rito decides which of the testo unico's rules)."""
    pending, start = in_force_from(name, loaded)
    if not pending:
        return True, ""
    day = _iso_day(start)
    if day is None:
        return False, "no_date"
    if (on or today()) < day:
        return False, "not_yet"
    if facts and facts[0] < day:
        if str(tax_rule(name, case).get("by") or "") in ("act", "art2cp"):
            return True, ""
        return False, "facts_before"
    return True, ""


def gate_rows(rows: Sequence[Dict[str, Any]], case: Any = "", on: Optional[dt.date] = None,
              loaded: Optional[Sequence[str]] = None, log: Optional[Dict[str, Any]] = None,
              label: Any = None) -> List[Dict[str, Any]]:
    """The rows whose document is usable (usable: the day of the request, the case's facts); a dropped row's label
    (label(row), else «number code») and why in log["dropped"], the documents in log["laws"]. A row with no document
    name is kept."""
    facts = None
    seen: Dict[str, Tuple[bool, str]] = {}
    kept: List[Dict[str, Any]] = []
    for r in rows or []:
        doc = " ".join(str(((r or {}).get("d") or {}).get("name") or "").split())
        if not doc:
            kept.append(r)
            continue
        if doc not in seen:
            pending, _ = in_force_from(doc, loaded)
            if pending and facts is None:
                facts = facts_of(case) or ()
            seen[doc] = usable(doc, on, facts or None, loaded, case) if pending else (True, "")
        ok, why = seen[doc]
        if ok:
            kept.append(r)
        elif log is not None:
            ref = r.get("_article") or ()
            name = (label(r) if label else f"{ref[0]} {ref[1]}") if len(ref) == 2 else doc
            log.setdefault("dropped", []).append({"article": name, "law": doc, "why": why})
            log.setdefault("laws", {})[doc] = why
    return kept


def formula_of(name: str) -> str:
    """79.19.40.26 (part 4a): the lawyer's formula for the law (data/sources_block.json «formulas», keyed by the archive
    name without its edition, case aside); "" for none."""
    from .corpus_laws import without_edition
    key = " ".join(without_edition(str(name or "")).split()).lower()
    return next((str(v) for k, v in (texts().get("formulas") or {}).items()
                 if " ".join(str(k).split()).lower() == key), "")


def law_lines(name: str, loaded: Optional[Sequence[str]] = None, on: Optional[dt.date] = None,
              facts: Optional[Tuple[dt.date, str]] = None) -> List[str]:
    """The lines of one law: its date line («testo aggiornato al …» / «testo caricato il …» / «data del testo non
    indicata»), and when its status is not «vigente» the warning (naming the replacing law; the loaded one can be asked
    about). loaded: the loaded primary documents' names (None: not known -- the record's replaced_by_document taken).
    79.19.40.13 (item 1): a status whose date is still to come -- the warning says the law is in force and will be
    replaced, naming the new law (loaded: not yet in force, not used); the date passed and the case's facts before it --
    the line saying the law in force at the time of the facts is applied."""
    rec = record(name)
    t = texts()
    label = _label(name)
    if rec.get("text_as_of"):
        first = t["as_of"].format(law=label, date=printed_date(rec["text_as_of"]))
    elif rec.get("loaded_on"):
        first = t["loaded_on"].format(law=label, date=printed_date(rec["loaded_on"]))
    else:
        first = t["no_date"].format(law=label)
    out = [first]
    status = str(rec.get("status") or "")
    if status and status != "vigente":
        day = _iso_day(rec.get("status_from"))
        coming = day is not None and (on or today()) < day and status in ENDED
        doc = successor(name, loaded) or str(rec.get("replaced_by_document") or "")
        doc_loaded = bool(doc) and (loaded is None or doc in loaded)
        if coming:
            parts = [t["warning_future"].format(law=label, status=status, date=printed_date(rec["status_from"]))]
            if rec.get("replaced_by"):
                parts.append(t["warning_by"].format(law=rec["replaced_by"]))
            if doc_loaded:
                parts.append(t["warning_not_yet"].format(document=_plain(doc)))
        else:
            parts = [t["warning"].format(law=label, status=status)]
            if rec.get("status_from"):
                parts.append(t["warning_from"].format(date=printed_date(rec["status_from"])))
            if rec.get("replaced_by"):
                parts.append(t["warning_by"].format(law=rec["replaced_by"]))
            if doc_loaded:
                parts.append(t["warning_loaded"].format(document=_plain(doc)))
        formula = formula_of(name)
        if formula and not coming:          # 79.19.40.26 (part 4a): the lawyer's formula, as written, in its place
            out.append(formula)
        else:
            out.append("".join(parts).strip() + str(t.get("end") or ""))
        if not coming and day is not None and facts and facts[0] < day and status in ENDED:
            out.append(t["facts_before"].format(facts=facts[1], date=printed_date(rec["status_from"]), law=label))
    return out


def sources_block(documents: Sequence[str], loaded: Optional[Sequence[str]] = None,
                  log: Optional[Dict[str, Any]] = None, on: Optional[dt.date] = None, case: Any = "") -> str:
    """The sources block: its title, then each cited law's lines in the reply's order ("" with no law). 79.19.40.13
    (item 1): a law not usable on the day for the case's facts (usable) is left out, logged «not_in_force»."""
    seen: List[str] = []
    for d in documents:
        d = " ".join(str(d or "").split())
        if d and d not in seen:
            seen.append(d)
    facts = facts_of(case) if case else None
    gone: Dict[str, str] = {}
    for d in list(seen):
        ok, why = usable(d, on, facts, loaded, case)
        if not ok:
            gone[d] = why
            seen.remove(d)
    if log is not None and gone:
        log["not_in_force"] = gone
    if not seen:
        return ""
    lines = [x for d in seen for x in law_lines(d, loaded, on, facts)]
    # 79.19.40.26 (part 4b): under the laws, the lawyer's line on which law applies, once per rule a cited law is under
    rules = list(dict.fromkeys(str(r.get("text") or "") for r in (tax_rule(d, case) for d in seen) if r.get("text")))
    lines += rules
    if log is not None and rules:
        log["tax_rules"] = [str(r.get("id")) for d in seen for r in [tax_rule(d, case)] if r]
    if log is not None:
        log.update({"laws": seen, "records": {d: bool(record(d)) for d in seen},
                    "warnings": [d for d in seen if str(record(d).get("status") or "vigente") != "vigente"],
                    "status": str(texts().get("status") or "")})
    return "\n".join([texts()["title"]] + [f"- {x}" for x in lines])


def documents_of(labels: Sequence[str], rows: Sequence[Dict[str, Any]] = (),
                 names: Optional[Sequence[str]] = None) -> List[str]:
    """The loaded documents the article labels belong to, in the labels' order, each once: a row of the answer for the
    article (its d.name), else the label's code when it is a document's name, else the one loaded document the code is
    the sigla of («c.c.» -> «Codice Civile 2026»); a label none of these reads is left out (never guessed)."""
    from . import interactive_flow as flow
    from .plan_then_write import _code_key
    by_key: Dict[Tuple[str, str], str] = {}
    for r in rows or []:
        name = str((r.get("d") or {}).get("name") or "")
        if r.get("_article") and name:
            by_key.setdefault(flow._key(r["_article"]), name)
    known = list(names or [])
    norm = {" ".join(n.split()).lower(): n for n in known}
    out: List[str] = []
    for label in labels or []:
        label = " ".join(str(label or "").split())
        if not label:
            continue
        try:
            number, code = flow._parse_label(label)
            doc = by_key.get(flow._key((number, code)), "")
        except Exception:           # noqa: BLE001 -- a label the parser cannot read
            number, code, doc = "", "", ""
        code = re.sub(r"\s+co(?:mma|\.)\s*\d+.*$", "", code, flags=re.I).strip()
        if not doc and code:
            doc = norm.get(code.lower(), "")
        if not doc and code:
            hits = [n for n in known if _code_key(n) == code and n != code]
            doc = hits[0] if len(hits) == 1 else ""
        if doc and doc not in out:
            out.append(doc)
    return out


def block_for(labels: Sequence[str], rows: Sequence[Dict[str, Any]] = (), log: Optional[Dict[str, Any]] = None,
              case: Any = "") -> str:
    """The sources block of a reply citing these article labels ("" with the flag off or no document read): the loaded
    names from corpus_laws.names() (the graph's, cached; None -- not known -- reads the documents from the rows only and
    names the replacing document as the record has it)."""
    if not enabled():
        return ""
    from . import corpus_laws
    loaded = corpus_laws.names()
    docs = documents_of(labels, rows, loaded)
    if log is not None:
        log["labels"] = list(labels or [])
    return sources_block(docs, loaded, log, case=case)          # 79.19.40.13 (item 1): the case's facts
