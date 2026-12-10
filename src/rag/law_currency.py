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
  source                {field: {"from": document | properties | notes | later_law, "where", "passage"}}

Every value comes with the passage it was read from; the code checks the passage is in the loaded text and the value in
the passage (verify_*); a value with no supporting passage stays empty. Nothing comes from the model's own knowledge.
«not_statutes»: the primary documents that are no statute (contract templates, forms, instructions, circulars ...),
by name -- no currency record.

Printing (item 3, flag SOURCES_CURRENCY, default off): sources_block -- one line per law the reply cites, «testo
aggiornato al …» or «testo caricato il …», and when the status is not «vigente» one warning line naming the replacing
law (loaded or not). Texts: data/sources_block.json, drafts for the lawyer.
"""
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _enabled

FLAG = "SOURCES_CURRENCY"
STATUSES = ("vigente", "sostituita", "abrogata", "non ancora in vigore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPECTED_FILE = os.path.join(ROOT, "data", "corpus_expected.json")
TEXTS_FILE = os.path.join(ROOT, "data", "sources_block.json")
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


def law_lines(name: str, loaded: Optional[Sequence[str]] = None) -> List[str]:
    """The lines of one law: its date line («testo aggiornato al …» / «testo caricato il …» / «data del testo non
    indicata»), and when its status is not «vigente» the warning (naming the replacing law; the loaded one can be asked
    about). loaded: the loaded primary documents' names (None: not known -- the record's replaced_by_document taken)."""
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
        parts = [t["warning"].format(law=label, status=status)]
        if rec.get("status_from"):
            parts.append(t["warning_from"].format(date=printed_date(rec["status_from"])))
        if rec.get("replaced_by"):
            parts.append(t["warning_by"].format(law=rec["replaced_by"]))
        doc = str(rec.get("replaced_by_document") or "")
        if doc and (loaded is None or doc in loaded):
            parts.append(t["warning_loaded"].format(document=_plain(doc)))
        out.append("".join(parts).strip() + str(t.get("end") or ""))
    return out


def sources_block(documents: Sequence[str], loaded: Optional[Sequence[str]] = None,
                  log: Optional[Dict[str, Any]] = None) -> str:
    """The sources block: its title, then each cited law's lines in the reply's order ("" with no law)."""
    seen: List[str] = []
    for d in documents:
        d = " ".join(str(d or "").split())
        if d and d not in seen:
            seen.append(d)
    if not seen:
        return ""
    lines = [x for d in seen for x in law_lines(d, loaded)]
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


def block_for(labels: Sequence[str], rows: Sequence[Dict[str, Any]] = (), log: Optional[Dict[str, Any]] = None) -> str:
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
    return sources_block(docs, loaded, log)
