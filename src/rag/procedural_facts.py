"""v60 (C): the procedural facts of an article, read from its own text, never written by the model.

For a c.p. offence (rule_quote.offence): procedibilità (a querela / d'ufficio, with the comma that says so, and the
commi that make it d'ufficio again), the querela's term (the article's own, else art. 124 c.p.), its remissione (the
article's «irrevocabile», else art. 152 c.p.), the competenza (Corte d'assise, giudice di pace, tribunale collegiale or
monocratico, from the pena the first comma states) and the pena range. For a c.p.p., c.p.a. or c.p.c. article: the
term it states («entro … giorni»), with its comma.

The facts are computed once per article and stored on its Section node (PROPERTY, JSON; VERSION) by
scripts/fill_procedural_store.py; at run time attach() reads the store for the topics' rows, and computes from the row's
text what the store does not hold (source "computed"). §4 renders them (render_computed.procedure_lines) and every
writer sentence on these points is checked against them (consistency()).
"""

import json
import logging
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PROPERTY = "proc_facts"
VERSION_PROPERTY = "proc_version"
VERSION = 4                     # v60h (1): the d'ufficio conditions and the querela's comma; v65: termini per comma;
                                # v67: each term's subject the act that owns its number, a «1-bis» comma its own
READ_VERSIONS = (1, 2, 3, VERSION)  # a v1 entry is read, its conditions computed from the row's text (attach); v2 / v3,
                                    # its termini computed from the row's text (by_number)
CODES = ("c.p.", "c.p.p.", "c.p.a.", "c.p.c.")
REPEALED_TEXT = "(abrogato)"        # 79.19.39.3 addendum: the text a repealed article's facts are read from (from_row)
QUERELA_DEFAULT = "tre mesi (art. 124 c.p.)"
REMISSIONE_DEFAULT = "remissibile (art. 152 c.p.)"
UFFICIO_DEFAULT = "d'ufficio (regola generale: l'articolo non prevede la querela)"
# d.lgs. 274/2000, art. 4, co. 1, lett. a: the c.p. delitti of the giudice di pace (within that article's limits) --
# v76: by the exact article (612-bis, 582-bis … are not in it)
PEACE_JUDGE = {"581", "582", "590", "592", "595", "612", "626", "627", "631", "632", "633", "635", "636", "637", "638",
               "639", "647"}

_NUMBERS = {"un": 1, "uno": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7, "otto": 8,
            "nove": 9, "dieci": 10, "undici": 11, "dodici": 12, "tredici": 13, "quattordici": 14, "quindici": 15,
            "sedici": 16, "diciassette": 17, "diciotto": 18, "diciannove": 19, "venti": 20, "ventuno": 21,
            "ventidue": 22, "ventitre": 23, "ventitré": 23, "ventiquattro": 24, "venticinque": 25, "ventisei": 26,
            "trenta": 30, "sessanta": 60, "novanta": 90, "centoventi": 120, "centottanta": 180, "quarantacinque": 45,
            "quindicina": 15, "trentasei": 36,
            # v65: the terms of the procedural codes (641 c.p.c.'s «quaranta giorni»)
            "quaranta": 40, "cinquanta": 50, "settanta": 70, "ottanta": 80, "cento": 100, "centocinquanta": 150}
_QTY = r"(\d+|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
_QUERELA_RE = re.compile(r"\ba querela (?:della persona offesa|di parte)|\bpunibile a querela|\bsi procede a querela",
                         re.IGNORECASE)
_UFFICIO_RE = re.compile(r"\bsi procede,?\s*(?:(?:tuttavia|comunque|però|sempre|altresì|invece)\s*,?\s*)?d['’]ufficio",
                         re.IGNORECASE)          # v60h: «Si procede, tuttavia, d'ufficio» too
# v60h (1): the conditions that make a querela offence d'ufficio -- the clause after «si procede d'ufficio» («se …»,
# «quando …», «nei casi …»), split at «ovvero se»; in the querela's own sentence, its «salvo che / salvo nei casi …»
_OPENER_RE = re.compile(r"^(se|quando|qualora|ove|allorché|nei casi|nel caso|per i fatti|per il fatto)\b\s*", re.IGNORECASE)
_SALVO_RE = re.compile(r"\bsalvo(?:\s+che|\s+(?=nei casi|nel caso|il caso|quando|se\b))\s*(.+)$", re.IGNORECASE)
_OR_IF_RE = re.compile(r",?\s+(?:ovvero|oppure|o)\s+(?=(?:se|quando|qualora)\b)", re.IGNORECASE)
CONDITION_CHARS = 260
_QUERELA_TERM_RE = re.compile(r"termine per (?:la )?(?:proposi|presenta)zione della querela è di " + _QTY + r" (giorni|mesi)"
                              r"|querela (?:è proposta|può essere proposta|si propone) entro (?:il termine di )?" + _QTY
                              + r" (giorni|mesi)", re.IGNORECASE)
_IRREVOCABLE_RE = re.compile(r"querela (?:proposta )?è irrevocabile|remissione (?:della querela )?(?:non è ammessa|è esclusa)"
                             r"|la remissione può essere soltanto processuale", re.IGNORECASE)
# 79.19.39.3 addendum (Flav, 8 Dec, the store's diff): a unit in the singular too -- «reclusione da un anno a sei anni e
# sei mesi» (612-bis c.p.) read no pena, «reclusione fino a un anno o con la multa …» read the multa; a maximum's «e N
# mesi» kept (_PLUS, counted in the maximum: pena)
_QTY_NC = r"(?:\d+|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
_PLUS = r"(?: e " + _QTY_NC + r" mes[ei])?"
_PLUS_RE = re.compile(r" e " + _QTY + r" mes[ei]$", re.IGNORECASE)
_PENA_RE = re.compile(
    r"(ergastolo)"
    # 7 Dec (live patch): «ad» before a vowel too -- «reclusione da sei mesi ad otto anni» was read as a fine only
    r"|reclusione da " + _QTY + r"(?: (mes[ei]|ann[oi]|giorn[oi]))?" + _PLUS + r" ad? " + _QTY + r" (mes[ei]|ann[oi])"
    + _PLUS +
    r"|reclusione fino ad? " + _QTY + r" (mes[ei]|ann[oi])" + _PLUS +
    r"|reclusione non inferiore (?:a " + _QTY + r" (mes[ei]|ann[oi])|ad? (anni|mesi) " + _QTY + r")"
    r"|(arresto) (?:da|fino a) [^,.;]{1,40}"
    r"|(multa|ammenda) (?:da|fino a) (?:euro )?[\d.]+(?: a (?:euro )?[\d.]+)?", re.IGNORECASE)
MAX_RECLUSIONE = 24             # art. 23 c.p.: the reclusione's general maximum
_TERM_RE = re.compile(r"(?:entro|nel termine (?:perentorio )?di|termine (?:perentorio )?di|termine di decadenza di) "
                      r"(?:il termine di )?" + _QTY + r" (giorni|mesi|anni)", re.IGNORECASE)


def _n(word: str) -> Optional[int]:
    word = (word or "").lower()
    return int(word) if word.isdigit() else _NUMBERS.get(word)


def _years(qty: str, unit: str) -> Optional[float]:
    n = _n(qty)
    if n is None:
        return None
    return n if unit.lower().startswith("ann") else n / 12 if unit.lower().startswith("mes") else n / 365


def _code(code: Any) -> str:
    from .plan_then_write import _code_key
    return _code_key(" ".join(str(code or "").split()))


def _label(k: Optional[int]) -> str:
    return f"co. {k}" if k else "testo"


def _plus(whole: str, years: Optional[float]) -> Optional[float]:
    """The maximum with its «e N mesi» (79.19.39.3 addendum: «sei anni e sei mesi» is 6.5)."""
    m = _PLUS_RE.search(whole)
    n = _n(m.group(1)) if m else None
    return years + n / 12 if years is not None and n else years


def pena(text: str) -> Tuple[str, Optional[float], bool]:
    """(the first pena the text states, as written; its maximum in years -- «non inferiore a» has the reclusione's
    general maximum, art. 23 c.p.; ergastolo)."""
    m = _PENA_RE.search(text or "")
    if not m:
        return "", None, False
    whole = " ".join(m.group(0).split())
    if m.group(1):
        return "ergastolo", None, True
    if m.group(2):                  # da X [unit] a Y unit [e Z mesi]
        return whole, _plus(whole, _years(m.group(4), m.group(5))), False
    if m.group(6):                  # fino a X unit [e Z mesi]
        return whole, _plus(whole, _years(m.group(6), m.group(7))), False
    if m.group(8) or m.group(11):   # non inferiore a X unit / ad anni X
        return whole, float(MAX_RECLUSIONE), False
    return whole, None, False


# v62: art. 5 c.p.p. decides first -- the Corte d'assise's offences by article whatever their pena (lett. b: 579, 580,
# 584; lett. d-bis: 600, 601, 602), the delitti contro la personalità dello Stato (Libro II, Titolo I: artt. 241-313)
# punished up to ten years or more (lett. d), and by pena (lett. a: ergastolo or a maximum of 24 years or more, rapina,
# estorsione and the mafia association excepted); then the giudice di pace, then 33-bis / 33-ter
ASSISE = "Corte d'assise (art. 5 c.p.p.)"
ASSISE_ARTICLES = frozenset({"579", "580", "584", "600", "601", "602"})
ASSISE_EXCEPTED = frozenset({"628", "629", "416-bis"})
STATE_OFFENCES = (241, 313)


def assise(number: str, max_years: Optional[float], ergastolo: bool) -> bool:
    """The offence goes to the Corte d'assise under art. 5 c.p.p. (see ASSISE_ARTICLES)."""
    number = str(number or "").strip().lower().replace(" ", "-")
    base = re.match(r"\d+", number)
    if not base:
        return False
    if base.group(0) in ASSISE_ARTICLES and number == base.group(0):
        return True
    if (ergastolo or (max_years is not None and max_years >= 24)) and number not in ASSISE_EXCEPTED \
            and base.group(0) not in ASSISE_EXCEPTED:
        return True
    return STATE_OFFENCES[0] <= int(base.group(0)) <= STATE_OFFENCES[1] and max_years is not None and max_years >= 10


def court(number: str, facts: Dict[str, Any]) -> str:
    """v62: the offence's competenza as read now -- art. 5 c.p.p. first (assise, the stored pena read again), else the
    store's (computed when it was filled)."""
    whole, max_years, ergastolo = pena(str((facts or {}).get("pena") or ""))
    if assise(number, max_years, ergastolo):
        return ASSISE
    return str((facts or {}).get("competenza") or "")


def competenza(number: str, max_years: Optional[float], ergastolo: bool) -> str:
    base = re.match(r"\d+", str(number))
    if assise(str(number), max_years, ergastolo):
        return ASSISE
    if " ".join(str(number or "").lower().split()).replace(" ", "-") in PEACE_JUDGE:      # v76: the article itself --
        return "giudice di pace (art. 4 d.lgs. 274/2000, nei limiti ivi previsti)"           # 612-bis is not 612
    if max_years is None:
        return ""
    if max_years > 10:
        return "tribunale in composizione collegiale (art. 33-bis c.p.p.)"
    return "tribunale in composizione monocratica (art. 33-ter c.p.p.)"


def _clause(text: str) -> Tuple[str, str]:
    """(opener, clause): «se ricorre …» -> («se», «ricorre …»); «nei casi previsti …» -> («», «nei casi previsti …»)."""
    text = " ".join(str(text or "").split()).strip(" ,.;:")
    m = _OPENER_RE.match(text)
    if m and m.group(1).lower() in ("se", "quando", "qualora", "ove", "allorché"):
        opener, text = m.group(1).lower(), text[m.end():]
    else:
        opener = ""
    if len(text) > CONDITION_CHARS:
        text = text[:CONDITION_CHARS].rsplit(" ", 1)[0] + " …"
    return opener, text


def _pieces(clause: str) -> List[str]:
    return [p for p in _OR_IF_RE.split(clause) if p.strip()]


def conditions(commi: Sequence[Tuple[Optional[int], str]]) -> List[Dict[str, str]]:
    """v60h (1): [{"comma", "opener", "text"}] -- each condition under which a querela offence is procedibile d'ufficio,
    as its text states it: the clause of a «si procede d'ufficio» sentence (after it, else before it: «Nei casi previsti
    dal secondo comma si procede d'ufficio»), each «ovvero se» a condition of its own; a «salvo che» of the querela's
    own sentence («punibile a querela della persona offesa, salvo che ricorra …»)."""
    out: List[Dict[str, str]] = []
    for k, text in commi or []:
        for sentence in re.split(r"(?<=[.;])\s+(?=[A-ZÀ-Ü])", " ".join(str(text or "").split())):
            m = _UFFICIO_RE.search(sentence)
            if m:
                after = sentence[m.end():].strip(" ,.;")
                # 79.19.38.2 (row 195): «Si procede tuttavia d'ufficio: 1) se …; 2) se …» -- each item its own condition
                # (before: the list one condition, cut at CONDITION_CHARS); an item in brackets (repealed) none
                listed = [(n, t) for n, t, bracketed in _items(after) if not bracketed and t] \
                    if after.startswith(":") else []
                if listed:
                    for number, item in listed:
                        opener, cond = _clause(item)
                        if cond:        # 79.19.39 (row 195): the item's number kept («co. 4, n. 1» on the line)
                            out.append({"comma": _label(k), "opener": opener, "text": cond, "numero": number})
                    continue
                before = sentence[:m.start()].strip(" ,.;")
                before = re.sub(r"\s*(?:,\s*)?e\s*$", "", before)
                clause = after if after else (before if _OPENER_RE.match(before) else "")
                for piece in _pieces(clause):
                    opener, cond = _clause(piece)
                    if cond:
                        out.append({"comma": _label(k), "opener": opener, "text": cond})
                continue
            if _QUERELA_RE.search(sentence):
                salvo = _SALVO_RE.search(sentence[_QUERELA_RE.search(sentence).end():])
                if salvo:
                    che = bool(re.match(r"salvo\s+che\b", salvo.group(0), re.IGNORECASE))
                    for piece in _pieces(salvo.group(1)):
                        opener, cond = _clause(piece)
                        if cond:
                            out.append({"comma": _label(k), "opener": opener or ("se" if che else ""), "text": cond})
    seen, kept = set(), []
    for c in out:
        key = (c["comma"], c["text"].lower())
        if key not in seen:
            seen.add(key)
            kept.append(c)
    return kept


def extract(number: str, code: str, commi: Sequence[Tuple[Optional[int], str]]) -> Dict[str, Any]:
    """The article's procedural facts from its commi [(k, text)] -- {} when its text states none it should hold."""
    from . import rule_quote
    code = _code(code)
    commi = [(k, " ".join(str(t or "").split())) for k, t in commi or [] if str(t or "").strip()]
    if not commi:
        return {}
    out: Dict[str, Any] = {"version": VERSION}
    if code == "c.p." and rule_quote.offence((str(number), "c.p.")):
        querela = [k for k, t in commi if _QUERELA_RE.search(t)]
        ufficio = [k for k, t in commi if _UFFICIO_RE.search(t)]
        if querela:
            out["procedibilita"] = "a querela della persona offesa (" + _label(querela[0]) + ")" + (
                "; d'ufficio nei casi indicati al " + ", ".join(_label(k) for k in ufficio) if ufficio else "")
            out["querela"] = True
            out["querela_comma"] = _label(querela[0])
            out["ufficio_condizioni"] = conditions(commi)
            term = next((m for _, t in commi for m in [_QUERELA_TERM_RE.search(t)] if m), None)
            if term:
                qty, unit = (term.group(1), term.group(2)) if term.group(1) else (term.group(3), term.group(4))
                k = next(k for k, t in commi if _QUERELA_TERM_RE.search(t))
                out["querela_termine"] = f"{qty} {unit} ({_label(k)})"
            else:
                out["querela_termine"] = QUERELA_DEFAULT
            irrevocable = next((k for k, t in commi if _IRREVOCABLE_RE.search(t)), None)
            out["remissione"] = (f"querela irrevocabile ({_label(irrevocable)})" if irrevocable is not None
                                 else REMISSIONE_DEFAULT)
        else:
            out["procedibilita"] = UFFICIO_DEFAULT
            out["querela"] = False
        stated, max_years, ergastolo = pena(commi[0][1])
        if stated:
            out["pena"] = f"{stated} ({_label(commi[0][0])})"
        court = competenza(str(number), max_years, ergastolo)
        if court:
            out["competenza"] = court
        return out
    if code in ("c.p.p.", "c.p.a.", "c.p.c."):
        found = termini(commi)              # v65: every term, per comma, with its subject -- never the first number alone
        since = decorrenze(commi)           # v66: where they run from, the law's own words
        if found or since:
            out["termini"] = found
            if since:
                out["decorrenze"] = since
            ambiguous = any(t.get("ambiguous") for t in found)
            # as a v2 entry wrote it, for its readers; v66: none when a comma gives one act two numbers
            out["termine"] = None if ambiguous or not found else f"{found[0]['text']} ({found[0]['comma']})"
            if ambiguous:
                out["termine_ambiguo"] = True
            return out
        return {}
    return {}


# v65: the procedural acts a term is the term of -- its subject, the noun nearest its number in its sentence
SUBJECT_NOUNS = ("opposizione", "opposizioni", "appello", "ricorso", "reclamo", "impugnazione", "revocazione",
                 "denuncia", "querela", "remissione", "istanza", "richiesta", "memoria", "memorie", "comparsa",
                 "costituzione", "notificazione", "notifica", "deposito", "citazione", "riassunzione", "dichiarazione",
                 "domanda", "eccezione", "eccezioni", "decreto", "sentenza", "ordinanza", "motivazione", "motivi",
                 "precetto", "pignoramento", "udienza", "comparizione", "convalida", "riesame", "interrogatorio",
                 "indagini", "archiviazione", "nomina", "rinuncia", "integrazione", "chiamata", "intervento",
                 "pagamento", "adempimento", "esecuzione", "proroga", "avviso", "giudizio", "prova", "prove",
                 "consulenza", "perizia", "liquidazione", "trascrizione", "vendita", "assegnazione")
_SUBJECT_RE = re.compile(r"\b(" + "|".join(sorted(SUBJECT_NOUNS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_CLAUSE_STOP_RE = re.compile(r"[;:]|\.\s+(?=[A-ZÀ-Ü])")
# a noun after a preposition is a complement («dalla notificazione», «atto di citazione»), never the term's subject
_PREPOSITION_RE = re.compile(r"(?:\b(?:di|a|da|in|con|su|per|tra|fra|del|dello|della|dei|degli|delle|dell|al|allo|alla|"
                             r"ai|agli|alle|all|dal|dallo|dalla|dai|dagli|dalle|dall|nel|nello|nella|nei|negli|nelle|"
                             r"nell|sul|sullo|sulla|sui|sugli|sulle|sull|o|e|ed|od|oppure|ovvero)['’]?\s*)$",
                             re.IGNORECASE)          # a conjunction: the noun after it shares the complement's place


# v66 (store v3): every form a code states a term in, one finder each, the first one holding a number keeping it
_Q = _QTY[1:-1]                     # the number words' alternation, without its group
# v67: «è» as the corpus writes it too -- «E'» for «È» («E' ammessa la separazione personale dei coniugi», art. 150 c.c.),
# «e'», a curly or grave apostrophe
_IS = r"(?:è|é|e['’`´])"
_ARE = r"(?:" + _IS + r"|sono)"
# v67: an act's words run to its sentence's end, never to an abbreviation's dot («di cui all'art. 404», «nn. 1 e 2»)
_ABBR_DOT = r"(?:(?<=\bart)|(?<=\bartt)|(?<=\bn)|(?<=\bnn)|(?<=\bco)|(?<=\blett)|(?<=\bcpv))\."
_ACT = r"(?:[^.;:]|" + _ABBR_DOT + r")"


def _qu(p: str) -> str:
    """A quantity and its unit, either order («trenta giorni», «giorni sessanta»), as named groups p+q1/u1, p+u2/q2."""
    return (rf"(?:(?P<{p}q1>{_Q})\s+(?P<{p}u1>giorni|mesi|anni)|(?P<{p}u2>giorni|mesi|anni)\s+(?P<{p}q2>{_Q}))")


# «Il termine per proporre l'appello … è di trenta giorni», «… è di giorni sessanta»
_PER_RE = re.compile(r"\b(?:il\s+|i\s+)?termin[ei]\s+per\s+(?P<act>" + _ACT + r"{1,200}?)\s+" + _ARE
                     + r"\s+(?:anche\s+)?(?:di\s+)?" + _qu("a"), re.IGNORECASE)
# «È anche di trenta giorni il termine per proporre la revocazione …»
_INVERTED_RE = re.compile(r"\b" + _ARE + r"\s+(?:anche\s+)?di\s+" + _qu("b") + r"\s+il\s+termine\s+per\s+(?P<act>" + _ACT
                          + r"{1,200})", re.IGNORECASE)
# «Il termine per proporre impugnazione, per ciascuna delle parti, è: a) di quindici giorni, per i provvedimenti …;»
_LIST_HEAD_RE = re.compile(r"\b(?:il\s+|i\s+)?termin[ei]\s+per\s+(?P<act>" + _ACT + r"{1,200}?)\s+" + _ARE + r"\s*:",
                           re.IGNORECASE)
# v67: an item's condition ends with its «;» or its sentence -- never runs into the comma after it
_LIST_ITEM_RE = re.compile(r"(?:^|\s)(?P<letter>[a-z])\)\s*di\s+" + _qu("c") + r"\s*,?\s*(?P<when>(?:[^;.]|" + _ABBR_DOT
                           + r"|\.(?=\S))*)", re.IGNORECASE)
# «Se l'intimato risiede …, il termine è di cinquanta giorni»: a term with no act of its own
_BARE_RE = re.compile(r"\b(?:il\s+)?termine\s+" + _IS + r"\s+(?:di\s+)?" + _qu("d"), re.IGNORECASE)
# «non possono proporsi dopo decorsi sei mesi dalla pubblicazione»
_ELAPSED_RE = re.compile(r"\bdecors[io]\s+" + _qu("e"), re.IGNORECASE)
# v69: a term counted back from an event -- «deve costituirsi … almeno settanta giorni prima dell'udienza» (166 c.p.c.)
_BEFORE_TERM_RE = re.compile(r"\balmeno\s+" + _qu("f") + r"(?=\s+prima\b)", re.IGNORECASE)
# «I termini previsti dal comma 1 decorrono: a) …», «… decorrono dalla notificazione della sentenza …»
_FROM_LIST_RE = re.compile(r"\bdecorr\w*\s*:", re.IGNORECASE)
_FROM_ITEM_RE = re.compile(r"(?:^|\s)([a-z])\)\s*(da\w*[^;]*)", re.IGNORECASE)
_FROM_SENTENCE_RE = re.compile(r"\bdecorr\w*\s+(?:dal|dalla|dallo|dall['’]|dai|dagli|dalle)\b", re.IGNORECASE)
_SENTENCE_STOP_RE = re.compile(r"(?<=[.?!])\s+(?=[A-ZÀ-Ü«])")
_WHEN_RE = re.compile(r"^\s*((?:se|quando|qualora|ove|laddove|nel caso|nei casi)\b[^,]{3,200}),", re.IGNORECASE)
# «dalla notificazione della sentenza», «dalla esecuzione o notificazione del provvedimento»: a noun phrase and its «di …»
# chain, never the clause after it
_W = r"[a-zà-ü][\wà-ü]*"
_SINCE_RE = re.compile(r"\s*,?\s*((?:dal|dalla|dallo|dai|dagli|dalle)\s+" + _W + r"|dall['’]\s*" + _W
                       + r"|prima\s+(?:del|della|dello|dei|degli|delle)\s+" + _W + r"|prima\s+dell['’]\s*" + _W   # v69
                       + r")((?:\s+(?:del|della|"
                       r"dello|dei|degli|delle|di|o|e|od|ed)\s+(?:(?:il|lo|la|i|gli|le|un|una|uno)\s+)?" + _W
                       + r"|\s+(?:dell['’]|d['’])\s*" + _W + r")*)", re.IGNORECASE)
_ACT_CUT_RE = re.compile(r"\b(?:(?:di cui|contro|avverso|sopra|nei confronti|nel caso|per ciascun\w*|che)\b"
                         r"|per\s+(?:il|lo|la|i|gli|le)\b|per\s+l['’])", re.IGNORECASE)    # v67: «per i motivi …»
_COMPLEMENT_RE = re.compile(r"\s+(?:(?:di|del|della|dello|dell['’])\s*(" + "|".join(sorted(SUBJECT_NOUNS + ("terzo",
                            "risposta"), key=len, reverse=True)) + r")\b|per\s+(cassazione)\b)", re.IGNORECASE)


def _quantity(m: "re.Match", p: str) -> Tuple[str, str]:
    q = m.group(f"{p}q1") or m.group(f"{p}q2")
    u = m.group(f"{p}u1") or m.group(f"{p}u2")
    return q, u.lower()


def acts(phrase: str) -> str:
    """v66: the acts a «termine per …» names, in order and joined («l'appello, la revocazione e l'opposizione di terzo
    di cui all'articolo 404» -> «appello, revocazione, opposizione di terzo»): the free nouns of SUBJECT_NOUNS before
    the phrase's first qualifier (_ACT_CUT_RE), each with its «di …» or «per cassazione»."""
    cut = _ACT_CUT_RE.search(phrase or "")
    phrase = (phrase or "")[:cut.start()] if cut else (phrase or "")
    out = []
    free = None                     # v67: a noun after «e / o» shares the place of the noun before it («dalla
    for m in _SUBJECT_RE.finditer(phrase):  # esecuzione o notificazione»: both complements)
        before = phrase[max(0, m.start() - 8):m.start()]
        joined = re.search(r"\b(?:e|o|ed|od)\s+(?:l['’]|il|la|lo|i|gli|le)?\s*$", before)
        free = free if joined and free is not None else (bool(joined) or not _PREPOSITION_RE.search(before))
        if not free:
            continue
        of = _COMPLEMENT_RE.match(phrase, m.end())
        name = (m.group(1) + (f" di {of.group(1)}" if of and of.group(1) else " per cassazione" if of else "")).lower()
        if name not in out:
            out.append(name)
    return ", ".join(out)


# v67: the act a number is the term of -- the noun phrase that owns its «entro», «nel termine di», «decorsi», read from
# the verb that governs it: «decreto … da emettere entro trenta giorni» -> «emissione del decreto», never the
# «opposizione» the sentence names later. A verb's act ("": its object is the act -- «di proporre appello»: appello)
VERB_ACTS = {"emettere": "emissione", "pronunciare": "pronuncia", "depositare": "deposito", "notificare": "notificazione",
             "comunicare": "comunicazione", "pagare": "pagamento", "consegnare": "consegna", "restituire": "restituzione",
             "presentare": "presentazione", "iscrivere": "iscrizione", "trascrivere": "trascrizione",
             "eseguire": "esecuzione", "compiere": "compimento", "riassumere": "riassunzione", "rinnovare": "rinnovazione",
             "integrare": "integrazione", "impugnare": "impugnazione", "convalidare": "convalida",
             "adempiere": "adempimento", "costituire": "costituzione", "comparire": "comparizione",
             "opporre": "opposizione", "proporre": "", "fare": "", "promuovere": "", "esperire": ""}
PARTICIPLE_ACTS = {"emess": "emissione", "pronunciat": "pronuncia", "depositat": "deposito", "notificat": "notificazione",
                   "comunicat": "comunicazione", "pagat": "pagamento", "consegnat": "consegna", "restituit": "restituzione",
                   "presentat": "presentazione", "iscritt": "iscrizione", "trascritt": "trascrizione",
                   "eseguit": "esecuzione", "compiut": "compimento", "riassunt": "riassunzione", "rinnovat": "rinnovazione",
                   "integrat": "integrazione", "impugnat": "impugnazione", "convalidat": "convalida",
                   "propost": "", "fatt": "", "promoss": "", "espletat": "espletamento"}


def _reflexive(verb: str) -> str:
    return verb[:-3] + "rsi" if verb.endswith("rre") else verb[:-2] + "rsi"     # proporre -> proporsi, notificarsi


_VERB_FORMS = {**{v: v for v in VERB_ACTS}, **{_reflexive(v): v for v in VERB_ACTS}}
_VERB_ALT = "|".join(sorted(_VERB_FORMS, key=len, reverse=True))
# «decreto motivato da emettere entro …», «atto di citazione da notificarsi nel termine …»: the verb right before it
_DA_VERB_RE = re.compile(r"\b(?P<noun>[a-zà-ü]{4,})(?:\s+[a-zà-ü]+)?\s+da\s+(?P<verb>" + _VERB_ALT + r")\s*,?\s*$",
                         re.IGNORECASE)
# «il ricorso deve essere depositato … entro», «la richiesta è presentata … entro»
_PASSIVE_RE = re.compile(r"\b(?:essere|è|sono|viene|vengono|va|vanno|stat[oaie])\s+(?P<stem>"
                         + "|".join(sorted(PARTICIPLE_ACTS, key=len, reverse=True)) + r")[oaie]\b", re.IGNORECASE)
# «ingiunge … di pagare la somma o di consegnare la cosa … nel termine di …», «il convenuto deve costituirsi entro …»
_INFINITIVE_RE = re.compile(r"\b(?:di|a|ad|deve|devono|può|possono|dovrà|dovranno)\s+(?P<verb>" + _VERB_ALT + r")\b(?:\s+(?P<obj>(?:il|lo|la|i|gli|le)\s+"
                            + _W + r"|l['’]\s*" + _W + r"|(?:" + "|".join(SUBJECT_NOUNS) + r")\b))?", re.IGNORECASE)
# «… nello stesso termine può essere fatta opposizione»: one more act of the term before it
_SAME_TERM_RE = re.compile(r"\b(?:nello|nel|entro\s+lo|entro\s+il)\s+(?:stesso|medesimo)\s+termine\b", re.IGNORECASE)
_ARTICLES = {"il": "del", "lo": "dello", "la": "della", "i": "dei", "gli": "degli", "le": "delle", "l'": "dell'",
             "l’": "dell'"}
_FEMININE_PLURALS = ("memorie", "prove", "indagini", "comparse", "somme", "cose", "parti", "spese")


def _of(noun: str, article: str = "") -> str:
    """«del decreto», «della somma», «dell'appello», «dei motivi», «delle memorie»: the article the text gives the noun,
    else the one its ending asks for."""
    noun = noun.lower().strip()
    if article:
        prep = _ARTICLES.get(article.lower().strip(), "di")
        return f"{prep}{noun}" if prep.endswith("'") else f"{prep} {noun}"
    head = noun.split()[0] if noun else ""
    vowel = head[:1] in "aeiouàèéìòù"
    if head.endswith("ioni") or head in _FEMININE_PLURALS:
        return f"delle {noun}"
    if head.endswith("i"):
        return f"{'degli' if vowel or re.match(r's[^aeiou]|z|gn|ps', head) else 'dei'} {noun}"
    if vowel:
        return f"dell'{noun}"
    if head.endswith(("a", "ione", "tà")):
        return f"della {noun}"
    return f"{'dello' if re.match(r's[^aeiou]|z|gn|ps', head) else 'del'} {noun}"


def _object(phrase: str) -> Tuple[str, str]:
    """(article, noun) of an infinitive's object («la somma» -> («la», «somma»))."""
    m = re.match(r"\s*(?:(il|lo|la|i|gli|le)\s+|(l['’])\s*)?(" + _W + r")", phrase or "", re.IGNORECASE)
    return ((m.group(1) or m.group(2) or ""), m.group(3)) if m else ("", "")


def owner(t: str, floor: int, at: int, ceiling: int, right: int = -1) -> str:
    """v67: the act the number at t[at] is the term of -- the noun phrase that owns its marker, read leftwards in
    t[floor:at] (floor: its clause's start, or the term before it in the sentence):
      «<noun> [adj] da <verb> entro N»          -> «<the verb's act> del <noun>» (decreto … da emettere: emissione del
                                                   decreto)
      «<act> … essere <participle> … entro N»   -> «<the participle's act> del <act>» (deposito del ricorso); the act itself
                                                   for «proposta / fatta»
      «di <verb> <object> … nel termine di N»   -> «<the verb's act> della <object>», each (pagamento della somma)
      «<acts> … entro / decorsi N»              -> the acts (acts())
    with none on its left, the acts after its own words (right: past its «dal …») up to ceiling (a fronted or set-off
    term: «…, entro trenta giorni dalla ricezione, richiede l'archiviazione»). "" when none."""
    left = t[floor:at]
    m = _DA_VERB_RE.search(left)
    if m:
        act = VERB_ACTS[_VERB_FORMS[m.group("verb").lower()]]
        return f"{act} {_of(m.group('noun'))}" if act else m.group("noun").lower()
    passive = list(_PASSIVE_RE.finditer(left))
    if passive:
        last = passive[-1]
        act, named = PARTICIPLE_ACTS[last.group("stem").lower()], acts(left[:last.start()])
        if named:
            return ", ".join(f"{act} {_of(a)}" for a in named.split(", ")) if act else named
        if act:
            return act
    out = []
    for i in _INFINITIVE_RE.finditer(left):
        act = VERB_ACTS[_VERB_FORMS[i.group("verb").lower()]]
        article, noun = _object(i.group("obj") or "")
        if act:
            name = f"{act} {_of(noun, article)}" if noun else act
        else:
            name = acts(i.group("obj") or "")
        if name and name not in out:
            out.append(name)
    if out:
        return ", ".join(out)
    return acts(left) or acts(t[max(at, right):ceiling])


def _sentence_of(t: str, at: int) -> Tuple[int, int]:
    starts = [m.end() for m in _SENTENCE_STOP_RE.finditer(t, 0, at)]
    after = _SENTENCE_STOP_RE.search(t, at)
    return (starts[-1] if starts else 0), (after.start() if after else len(t))


def termini(commi: Sequence[Tuple[Optional[Any], str]]) -> List[Dict[str, Any]]:
    """v65, v66: every term the article's commi state, each {comma, subject, qty, unit, text, sentence, when, since,
    letter?, ambiguous?}, in each finder's form -- «entro / nel termine di N …» (_TERM_RE), «il termine per <atto> è di
    N …» (subject: the acts, acts()), «è anche di N … il termine per <atto>», a lettered list «è: a) di N …, <when>; b)
    …» (one term per letter, its condition clause its when), «il termine è di N …» (no act), «decorsi N …». v67: a
    subject found by the clause otherwise is the act that owns the number (owner(); «nello stesso termine» adds the act
    it names to the term before it); «when» the condition the term holds under, «since» the «dal …»
    after its number; «sentence» its sentence (a lettered item: the list's head and the item). Two different numbers
    for the same subject in one comma, with no condition telling them apart: each «ambiguous» (marked_ambiguous)."""
    out: List[Dict[str, Any]] = []
    for k, raw in commi or []:
        t = " ".join(unicodedata.normalize("NFC", str(raw or "")).split())
        hits: Dict[int, Dict[str, Any]] = {}
        # v67: where each number's own words end -- the next one's owner is read after them
        finders = (_TERM_RE, _ELAPSED_RE, _BEFORE_TERM_RE, _PER_RE, _INVERTED_RE, _BARE_RE)
        ends = sorted(m.end() for r in finders for m in r.finditer(t))
        starts = sorted(m.start() for r in finders for m in r.finditer(t))

        def floor_of(at: int, clause: int) -> int:
            return max([clause] + [e for e in ends if e <= at])

        def ceiling_of(at: int, clause_end: int) -> int:
            return min([clause_end] + [s for s in starts if s > at])

        def clause_of(at: int) -> Tuple[int, int]:
            stops = [x.end() for x in _CLAUSE_STOP_RE.finditer(t, 0, at)]
            after = _CLAUSE_STOP_RE.search(t, at)
            return (stops[-1] if stops else 0), (after.start() if after else len(t))

        def owned(m: "re.Match") -> str:            # v67: the act that owns the number of a match (owner())
            c0, c1 = clause_of(m.start())
            since = _SINCE_RE.match(t, m.end())
            return owner(t, floor_of(m.start(), c0), m.start(), ceiling_of(m.end(), c1), since.end() if since else m.end())

        def put(at: int, q: str, u: str, subject: str, sentence: str, when: str = "", letter: str = "",
                end: int = -1) -> None:
            if at in hits:
                return
            since = _SINCE_RE.match(t, end) if end >= 0 else None
            qty = _n(q)
            hits[at] = {"comma": _label(k), "subject": subject, "qty": qty if qty is not None else q, "unit": u,
                        "text": f"{q} {u}", "sentence": sentence.strip(), "when": when.strip().rstrip(".;,"),
                        "since": (since.group(1) + since.group(2)).strip() if since else "",
                        **({"letter": letter} if letter else {})}
        for head in _LIST_HEAD_RE.finditer(t):
            s0, _ = _sentence_of(t, head.start())
            nxt = _LIST_HEAD_RE.search(t, head.end())
            body = t[head.end():nxt.start() if nxt else len(t)]
            for item in _LIST_ITEM_RE.finditer(body):
                q, u = _quantity(item, "c")
                at = head.end() + item.start(item.group("cq1") and "cq1" or "cu2")
                put(at, q, u, acts(head.group("act")), f"{t[s0:head.end()]} {item.group(0).strip()}",
                    when=item.group("when"), letter=item.group("letter"))
        for pattern, p, act in ((_PER_RE, "a", True), (_INVERTED_RE, "b", True), (_BARE_RE, "d", False),
                                (_ELAPSED_RE, "e", False), (_BEFORE_TERM_RE, "f", False)):
            for m in pattern.finditer(t):
                q, u = _quantity(m, p)
                at = m.start(f"{p}q1") if m.group(f"{p}q1") else m.start(f"{p}q2")
                s0, s1 = _sentence_of(t, m.start())
                when = _WHEN_RE.match(t[s0:s1])
                if act:
                    subject = acts(m.group("act"))
                elif p in ("e", "f"):                       # v67: «l'appello … non possono proporsi dopo decorsi»;
                    subject = owned(m)                      # v69: «il convenuto deve costituirsi … almeno N … prima»
                else:
                    subject = ""
                put(at, q, u, subject, t[s0:s1], when.group(1) if when else "", end=m.end())
                if p == "f" and not hits[at]["text"].startswith("almeno "):
                    hits[at]["text"] = f"almeno {hits[at]['text']}"      # v69: a minimum, never the date itself
        for m in _TERM_RE.finditer(t):
            s0, s1 = _sentence_of(t, m.start())
            when = _WHEN_RE.match(t[s0:s1])
            put(m.start(1), m.group(1), m.group(2).lower(), owned(m), t[s0:s1], when.group(1) if when else "",
                end=m.end())
        for m in _SAME_TERM_RE.finditer(t):            # v67: «nello stesso termine può essere fatta opposizione»
            s0, _ = _sentence_of(t, m.start())
            before = [at for at in hits if s0 <= at < m.start()]
            named = acts(t[m.end():clause_of(m.end())[1]])
            if before and named:
                term = hits[max(before)]
                extra = [a for a in named.split(", ") if a not in term["subject"].split(", ")]
                term["subject"] = ", ".join(([term["subject"]] if term["subject"] else []) + extra)
        out += [hits[at] for at in sorted(hits)]
    return marked_ambiguous(out)


def marked_ambiguous(terms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v66: two different numbers for the same subject in one comma, no condition (when) telling them apart (641 c.p.c.,
    co. 1: thirty and forty days, one sentence and its one «Se …»): each of them «ambiguous» -- no reader states its
    number, each quotes its sentence."""
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for t in terms:                 # v69: two numbers run from two events («prima dell'udienza …», «dal …») are two terms
        groups.setdefault((t["comma"], t["subject"], t.get("when") or "", t.get("since") or ""), []).append(t)
    for group in groups.values():
        if len({(x["qty"], x["unit"]) for x in group}) > 1:
            for x in group:
                x["ambiguous"] = True
    return terms


def decorrenze(commi: Sequence[Tuple[Optional[Any], str]]) -> List[Dict[str, Any]]:
    """v66: where the article's terms run from -- a lettered list after «decorrono:» (one entry per letter), or a
    sentence «… decorr… dal / dalla …» -- each {comma, letter?, text}, the text the law's own. v67: a sentence once,
    however many «decorr…» it holds (326 c.p.c., co. 1: «decorrono dalla notificazione …», «il termine decorre dal
    giorno …»)."""
    out: List[Dict[str, Any]] = []
    for k, raw in commi or []:
        t = " ".join(unicodedata.normalize("NFC", str(raw or "")).split())
        head = _FROM_LIST_RE.search(t)
        if head:
            s0, _ = _sentence_of(t, head.start())
            out.append({"comma": _label(k), "text": t[s0:head.end()].strip()})
            out += [{"comma": _label(k), "letter": m.group(1), "text": m.group(2).strip().rstrip(".;")}
                    for m in _FROM_ITEM_RE.finditer(t[head.end():])]
            continue
        for m in _FROM_SENTENCE_RE.finditer(t):
            s0, s1 = _sentence_of(t, m.start())
            entry = {"comma": _label(k), "text": t[s0:s1].strip()}
            if entry not in out:
                out.append(entry)
    return out


def term_text(term: Dict[str, Any]) -> str:
    """v65: a term as one line -- «appello: trenta giorni (co. 1)»; v66: its «dal …» and its condition with it."""
    head = f"{term.get('subject')}: " if term.get("subject") else ""
    since = f" {term['since']}" if term.get("since") else ""
    when = f", {term['when'][:1].lower() + term['when'][1:]}" if term.get("when") else ""
    letter = f", lett. {term['letter']})" if term.get("letter") else ")"
    return f"{head}{term.get('text')}{since}{when} ({term.get('comma')}{letter}"


# --- v66: the one accessor every reader of a stored term calls -------------------------------------------------------------

def terms_of(facts: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The facts' terms (store v3); [] for none."""
    return [t for t in (facts or {}).get("termini") or [] if isinstance(t, dict)]


def _words(text: str) -> set:
    return {w[:6] for w in re.findall(r"[a-zà-ü]{4,}", str(text or "").lower())}


def terms_for(facts: Optional[Dict[str, Any]], subject: str = "") -> List[Dict[str, Any]]:
    """The article's terms for a subject: those whose subject holds its first word, its act («opposizione al decreto
    ingiuntivo» -> 641 c.p.c.'s opposizione, never the «emissione del decreto» -- v67), else those sharing any word
    with it («impugnazione della sentenza penale» -> the 585 c.p.p. impugnazione's three); with none such, or no
    subject asked, every term when they all say one number, else []."""
    terms = terms_of(facts)
    words = _words(subject)
    head = next(iter(w[:6] for w in re.findall(r"[a-zà-ü]{4,}", str(subject or "").lower())), "")
    hits = [t for t in terms if head and head in _words(t.get("subject"))] or \
        ([t for t in terms if words & _words(t.get("subject"))] if words else [])
    if hits:
        return hits
    return terms if len({(t["qty"], t["unit"]) for t in terms}) == 1 else []


def term_lines(facts: Optional[Dict[str, Any]], label: str, subject: str = "") -> Tuple[List[str], Dict[str, Any]]:
    """v66: (the lines a reader shows for the article's terms -- for the subject when given --, {"ambiguous", "numbers",
    "terms"}): one line per term, «appello: trenta giorni (art. 325, co. 1, c.p.c.)»; an ambiguous one never states its
    number -- its sentence quoted once, with AMBIGUOUS_TERM. Every reader (the quesito, §4's «Termini», the impugnazione
    closed list) calls this, never the numbers of its own table."""
    from . import interaction_copy as C
    terms = terms_for(facts, subject) if subject else terms_of(facts)
    number, _, code = str(label or "").partition(" ")
    lines, quoted = [], set()
    for t in terms:
        where = f"art. {number}, {t.get('comma')}" + (f", lett. {t['letter']})" if t.get("letter") else "") + f", {code}"
        if t.get("ambiguous"):
            if t.get("sentence") and t["sentence"] not in quoted:
                quoted.add(t["sentence"])
                lines.append(C.fill(C.AMBIGUOUS_TERM, sentence=t["sentence"], where=where) or "")
            continue
        head = f"{t['subject']}: " if t.get("subject") else ""
        since = f" {t['since']}" if t.get("since") else ""
        when = f", {t['when'][:1].lower() + t['when'][1:]}" if t.get("when") else ""
        lines.append(f"{C.capital(head + t['text'])}{since}{when} ({where})")
    numbers = {(t["qty"], t["unit"]) for t in terms if not t.get("ambiguous")}
    return [x for x in lines if x], {"ambiguous": any(t.get("ambiguous") for t in terms), "numbers": numbers,
                                     "terms": terms}


def from_lines(facts: Optional[Dict[str, Any]], label: str) -> List[str]:
    """v66: the article's «decorrenza» lines from the store (decorrenze): a list's head and its letters, or a
    sentence, quoted as the law gives it."""
    from . import interaction_copy as C
    number, _, code = str(label or "").partition(" ")
    out = []
    for d in (facts or {}).get("decorrenze") or []:
        where = f"art. {number}, {d.get('comma')}" + (f", lett. {d['letter']})" if d.get("letter") else "") + f", {code}"
        out.append(C.fill(C.DECORRENZA_LINE, text=d.get("text"), where=where) or "")
    return [x for x in out if x]


def from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """The facts computed from the row's own text (extract) -- what scripts/fill_procedural_store.py writes; never the
    schema's procedibilità block (facts_of adds it at run time). 79.19.38.2 (row 195): with the procedibilità block of
    the article that states it for this one when attach read it (RULES_KEY, with_rule)."""
    from . import article_text, rule_quote
    ref = row.get("_article")
    if not ref or _code(ref[1]) not in CODES:
        return {}
    # 79.19.39.3 addendum (Flav, 8 Dec): a repealed article's facts are an «(abrogato)» text's -- no pena, no
    # competenza -- whatever text the graph still holds (559 c.p., struck down: data/repealed_articles.json)
    commi = [(None, REPEALED_TEXT)] if article_text.row_abrogated(row) else rule_quote.row_commi(row, suffixed=True)
    facts = extract(str(ref[0]), str(ref[1]), commi)   # v67: «1-bis» its own
    return with_rule(facts, row.get(RULES_KEY), str(ref[0]))


# --- 79.19.38.2 (row 195): the procedibilità another article states ---------------------------------------------------
# An offence whose own text says nothing of its procedibilità was read «d'ufficio (regola generale: l'articolo non
# prevede la querela)» -- art. 609-bis c.p. on every saved answer of the case charging it -- while art. 609-septies c.p.
# makes 609-bis and 609-ter punibili a querela, with its own term, an irrevocable querela and its own cases of
# procedibilità d'ufficio. The articles that state the procedibilità of others, and the offences each one covers: the
# ones listed, else the c.p. offences its procedibilità sentence names before its «a querela» / «si procede d'ufficio»
# (named_offences). Each article's block is read from its own text in the graph (attach, one read), never written here.
PROCEDIBILITA_RULES: Dict[str, Tuple[str, ...]] = {
    "609-septies": ("609-bis", "609-ter"),
    "597": (),          # the offences its text names
    "623-ter": (),      # cases of procedibilità d'ufficio for querela offences: the ones its text names
    "649-bis": (),      # likewise
}
RULES_KEY = "_proc_rules"           # on a row (attach): [rule_block] of the articles stating its procedibilità
RULES_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) "
               "WHERE s.name = it.num OR s.name = it.num + '.0.0' "
               "RETURN it.doc AS doc, it.num AS num, s.plain_text AS plain_text, s.abstract AS abstract")
_NAMED_NUMBER_RE = re.compile(r"(?<![\w.\-])(?<!numero )(?<!numeri )(\d{3}(?:-[a-z]+)?)\b", re.IGNORECASE)


def _sentences_of(commi: Sequence[Tuple[Optional[Any], str]]) -> List[str]:
    return [s for _, t in commi or [] for s in re.split(r"(?<=[.;])\s+(?=[A-ZÀ-Ü])", " ".join(str(t or "").split()))]


def named_offences(commi: Sequence[Tuple[Optional[Any], str]]) -> List[str]:
    """The c.p. offences (rule_quote.offence) a rule article's procedibilità sentences name: in each sentence stating «a
    querela della persona offesa» or «si procede d'ufficio», the article numbers between its first «articol…» and that
    words -- «Per i fatti perseguibili a querela preveduti dagli articoli 640, terzo comma, 640-ter, …, si procede
    d'ufficio» -> 640, 640-ter; never a «numero 11», never an article the condition names after them."""
    from . import rule_quote
    out: List[str] = []
    for sentence in _sentences_of(commi):
        hit = _QUERELA_RE.search(sentence) or _UFFICIO_RE.search(sentence)
        start = sentence.lower().find("articol")
        if not hit or start < 0 or start > hit.start():
            continue
        for n in _NAMED_NUMBER_RE.findall(sentence[start:hit.start()]):
            n = n.lower()
            if rule_quote.offence((n, "c.p.")) and n not in out:
                out.append(n)
    return out


def rule_block(number: str, commi: Sequence[Tuple[Optional[Any], str]]) -> Dict[str, Any]:
    """The procedibilità block an article states for others, from its commi as extract reads an offence's -- {"article":
    «art. N c.p.», "querela": it makes them punibili a querela, "ufficio_condizioni": its cases of procedibilità
    d'ufficio, and with a querela: "procedibilita", "querela_comma", "querela_termine", "remissione"}, every comma
    named with its article («art. 609-septies c.p., co. 2»); {} for no text."""
    where = f"art. {number} c.p."
    commi = [(k, " ".join(str(t or "").split())) for k, t in commi or [] if str(t or "").strip()]
    if not commi:
        return {}

    def at(k: Any) -> str:
        return f"{where}, {_label(k)}" if k else where
    conds = [{**c, "comma": where if c["comma"] == _label(None) else f"{where}, {c['comma']}"} for c in conditions(commi)]
    block: Dict[str, Any] = {"article": where, "querela": False, "ufficio_condizioni": conds}
    querela = [k for k, t in commi if _QUERELA_RE.search(t)]
    if not querela:
        return block
    ufficio = [k for k, t in commi if _UFFICIO_RE.search(t)]
    block.update(querela=True, querela_comma=at(querela[0]),
                 procedibilita=f"a querela della persona offesa ({at(querela[0])})"
                 + (f"; d'ufficio nei casi indicati all'{at(ufficio[0])}" if ufficio else ""))
    term = next(((k, m) for k, t in commi for m in [_QUERELA_TERM_RE.search(t)] if m), None)
    if term:
        k, m = term
        qty, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        block["querela_termine"] = f"{qty} {unit} ({at(k)})"
    else:
        block["querela_termine"] = QUERELA_DEFAULT
    irrevocable = next((k for k, t in commi if _IRREVOCABLE_RE.search(t)), "none")
    block["remissione"] = f"querela irrevocabile ({at(irrevocable)})" if irrevocable != "none" else REMISSIONE_DEFAULT
    return block


def with_rule(facts: Dict[str, Any], rules: Optional[Sequence[Dict[str, Any]]], number: str = "") -> Dict[str, Any]:
    """An offence's facts with the block of each article stating its procedibilità (rule_block): a querela the
    offence's text does not state -- read d'ufficio by the general rule -- is the rule's, with its comma, term,
    remissione and cases of procedibilità d'ufficio (609-bis by 609-septies); a querela offence takes the rule's cases
    of procedibilità d'ufficio beside its own, and its term or remissione where its own text states none (640 by
    649-bis); an offence d'ufficio by its text, a rule stating no querela: as it is. "procedibilita_rule" lists the
    articles applied (each once); logged «procedibilita_rule» {article, rule, taken}."""
    if not facts or "procedibilita" not in facts or not rules:
        return facts
    out = dict(facts)
    applied = list(out.get("procedibilita_rule") or [])
    for block in rules:
        where = block.get("article") or ""
        if not where or where in applied:
            continue
        taken: List[str] = []
        if block.get("querela") and not out.get("querela"):
            own = list(out.get("ufficio_condizioni") or [])     # none for an offence read d'ufficio by its text
            for k in ("querela", "procedibilita", "querela_comma", "querela_termine", "remissione"):
                out[k] = block[k]
                taken.append(k)
            out["ufficio_condizioni"] = own + list(block.get("ufficio_condizioni") or [])
            taken.append("ufficio_condizioni")
        elif out.get("querela"):
            seen = {(c.get("comma"), " ".join(str(c.get("text") or "").lower().split()))
                    for c in out.get("ufficio_condizioni") or []}
            added = [c for c in block.get("ufficio_condizioni") or []
                     if (c.get("comma"), " ".join(str(c.get("text") or "").lower().split())) not in seen]
            if added:
                out["ufficio_condizioni"] = list(out.get("ufficio_condizioni") or []) + added
                taken.append("ufficio_condizioni")
            for k, default in (("querela_termine", QUERELA_DEFAULT), ("remissione", REMISSIONE_DEFAULT)):
                if out.get(k) in ("", None, default) and block.get(k) not in ("", None, default):
                    out[k] = block[k]
                    taken.append(k)
        if not taken:
            continue
        applied.append(where)
        try:
            from .verbose_logger import vlog
            vlog("procedibilita_rule", {"article": f"{number} c.p." if number else "", "rule": where, "taken": taken})
        except Exception:               # noqa: BLE001 -- logging never fails the facts
            pass
    if applied:
        out["procedibilita_rule"] = applied
    return out


def rules_of(session, rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """{(doc id, offence number): [rule_block]} -- the PROCEDIBILITA_RULES articles of the documents holding the rows'
    c.p. offences, read in one query, each one's block for the offences it covers."""
    from . import rule_quote
    from .topic_groups import unit_key
    docs = sorted({unit_key(r)[0] for r in rows or [] if r.get("_article") and _code(r["_article"][1]) == "c.p."
                   and rule_quote.offence((str(r["_article"][0]), "c.p.")) and unit_key(r)[0]})
    if not docs:
        return {}
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seen = set()
    items = [{"doc": d, "num": n} for d in docs for n in PROCEDIBILITA_RULES]
    for rec in session.run(RULES_QUERY, items=items).data():
        key = (rec.get("doc"), rec.get("num"))
        if key in seen or rec.get("num") not in PROCEDIBILITA_RULES:
            continue
        seen.add(key)
        commi = rule_quote.row_commi({"s": {"plain_text": rec.get("plain_text"), "abstract": rec.get("abstract")}},
                                     suffixed=True)
        block = clean_facts(rule_block(rec["num"], commi))
        if not block:
            continue
        for n in PROCEDIBILITA_RULES[rec["num"]] or named_offences(commi):
            out.setdefault((rec["doc"], n), []).append(block)
    return out


# --- v79.12.3: the element schema's procedibilità block as a source ------------------------------------------------------

_A_QUERELA_RE = re.compile(r"\ba\s+querela\b|\bquerela\s+(?:della\s+persona\s+offesa|di\s+parte)\b", re.IGNORECASE)
_D_UFFICIO_RE = re.compile(r"\bd['’]\s*ufficio\b", re.IGNORECASE)


def statement(text: Any) -> Dict[str, Any]:
    """v79.12.3: what one passage says of procedibilità (element_schemas.split_procedibilita reads a moved element and
    its comma with it) -- {"querela": it makes the offence punibile / procedibile a querela, "ufficio": it says
    «d'ufficio», "conditions": conditions() of it (comma "testo"), "irrevocabile": the querela irrevocable or the
    remissione excluded, "termine": the querela's own term («sei mesi») or ""}."""
    t = " ".join(str(text or "").split())
    term = _QUERELA_TERM_RE.search(t)
    termine = ""
    if term:
        qty, unit = (term.group(1), term.group(2)) if term.group(1) else (term.group(3), term.group(4))
        termine = f"{qty} {unit}"
    return {"querela": bool(_QUERELA_RE.search(t) or _A_QUERELA_RE.search(t)), "ufficio": bool(_D_UFFICIO_RE.search(t)),
            "conditions": conditions([(None, t)]) if t else [], "irrevocabile": bool(_IRREVOCABLE_RE.search(t)),
            "termine": termine}


# the keys the schema block may fill or contradict, beside the regime («querela» / «procedibilita»)
SCHEMA_KEYS = ("querela_comma", "ufficio_condizioni", "querela_termine", "remissione")
_UNSTATED = ("", None, [], QUERELA_DEFAULT, REMISSIONE_DEFAULT)     # the store's defaults: the text stated none


def _cond_key(conds: Any) -> List[str]:
    return sorted(" ".join(str((c or {}).get("text") or "").lower().split()) for c in conds or []
                  if isinstance(c, dict))


def with_schema(row: Optional[Dict[str, Any]], facts: Dict[str, Any]) -> Dict[str, Any]:
    """v79.12.3 (ELEMENT_SCHEMAS): the offence's facts with the article's element schema's procedibilità block
    (element_schemas.procedibilita_facts) as a source -- only for a c.p. offence the store (or its text) holds facts
    for. The regime (querela / d'ufficio) agreeing, each key the store leaves unstated (none, or its default: art. 124's
    term, art. 152's remissione) is the schema's; a key both state differently is the store's unless the schema is the
    lawyer's (reviewed), whose word wins; a regime the store contradicts keeps the store's facts whole (an unreviewed
    schema), the reviewed schema's replaces them -- v79.12.3 (review): and so does an unreviewed schema's querela read
    in the text's own words (explicit, grounded) when the store's d'ufficio is only the general rule (UFFICIO_DEFAULT:
    its text reading found no querela), art. 124's term and art. 152's remissione then the defaults. "procedibilita_source": "store" | "computed" (nothing taken) |
    "schema" | "reviewed" (a key taken), "procedibilita_from_schema" the keys taken, "procedibilita_conflicts" the keys
    in conflict ({key: {"store", "schema", "kept"}}); logged (procedibilita_source). Flag off, no schema, no block: the
    facts as they are."""
    if not facts or not facts.get("procedibilita") or "procedibilita_source" in facts or not row:
        return facts
    from . import element_schemas
    if not element_schemas.enabled():
        return facts
    ref = row.get("_article")
    if not ref or _code(ref[1]) != "c.p.":
        return facts
    try:
        line, _ = element_schemas.for_row(row)
        block = element_schemas.procedibilita_facts(line) if line else {}
    except Exception as exc:            # noqa: BLE001 -- the store's facts stand
        logger.warning("procedural facts: schema block of %s not read: %s", ref, exc)
        return facts
    if not block:
        return facts
    reviewed = (line or {}).get("source") == "reviewed"
    base = str(facts.get("source") or "computed")      # from_row's facts carry no source: computed now
    out = dict(facts)
    taken: List[str] = []
    conflicts: Dict[str, Dict[str, Any]] = {}
    regime_agrees = "querela" not in block or bool(block["querela"]) == bool(facts.get("querela"))
    if not regime_agrees:
        # v79.12.3 (review): the store's d'ufficio only by the general rule (its text reading found no querela) is
        # unstated: a regime the schema reads in the text's own words (explicit, grounded: repair keeps none other)
        # is the article's
        sb = ((line or {}).get("schema") or {}).get(element_schemas.PROCEDIBILITA) or {}
        stated_by_text = isinstance(sb, dict) and sb.get("grounding") == "explicit" and bool(sb.get("testo"))
        wins = reviewed or (facts.get("procedibilita") == UFFICIO_DEFAULT and not facts.get("querela")
                            and bool(block["querela"]) and stated_by_text)
        conflicts["querela"] = {"store": facts.get("procedibilita"), "schema": block.get("procedibilita"),
                                "kept": "schema" if wins else "store"}
        if wins:
            for k in ("querela", "procedibilita") + SCHEMA_KEYS:
                out.pop(k, None)
            out.update({k: v for k, v in block.items() if k in ("querela", "procedibilita") + SCHEMA_KEYS})
            taken = [k for k in ("querela", "procedibilita") + SCHEMA_KEYS if k in block]
            if not block["querela"]:
                for k in SCHEMA_KEYS:
                    out.pop(k, None)
                taken = [k for k in taken if k not in SCHEMA_KEYS]
            else:                               # a querela offence: art. 124's term, art. 152's remissione unless said
                out.setdefault("ufficio_condizioni", [])
                out.setdefault("querela_termine", QUERELA_DEFAULT)
                out.setdefault("remissione", REMISSIONE_DEFAULT)
    else:
        for k in SCHEMA_KEYS:
            if k not in block or (k != "querela_comma" and not facts.get("querela")):
                continue
            mine, theirs = facts.get(k), block[k]
            if mine in _UNSTATED:
                out[k] = theirs
                taken.append(k)
                continue
            same = _cond_key(mine) == _cond_key(theirs) if k == "ufficio_condizioni" else \
                " ".join(str(mine).lower().split()) == " ".join(str(theirs).lower().split())
            if same:
                continue
            conflicts[k] = {"store": mine, "schema": theirs, "kept": "schema" if reviewed else "store"}
            if reviewed:
                out[k] = theirs
                taken.append(k)
    source = ("reviewed" if reviewed else "schema") if taken else base
    out["procedibilita_source"] = source
    if taken:
        out["procedibilita_from_schema"] = taken
    if conflicts:
        out["procedibilita_conflicts"] = conflicts
    label = f"{ref[0]} c.p."
    logger.info("procedural facts: %s procedibilità from %s%s%s", label, source,
                f" (schema: {', '.join(taken)})" if taken else "",
                f"; in conflict: {', '.join(f'{k} kept {v['kept']}' for k, v in conflicts.items())}" if conflicts else "")
    try:
        from .verbose_logger import vlog
        vlog("procedibilita_source", {"article": label, "source": source, "taken": taken,
                                      "conflicts": {k: v["kept"] for k, v in conflicts.items()}})
    except Exception:                   # noqa: BLE001
        pass
    return out


def facts_of(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.12.3: a row's facts as the pipeline reads them -- its "_proc" (attach: the store's, else computed, with the
    schema's block applied), else computed from its text now with the schema's block (with_schema); {} for none."""
    if not row:
        return {}
    if row.get("_proc"):
        return row["_proc"]
    return with_schema(row, from_row(row))


# v60s (6): the markers the corpus leaves in an article's text -- «(abrogato)», «(soppresso)», footnotes «(3)», «[196]» --
# never reach the store: every string of the facts cleaned (rule_quote.clean_text and these), a list item left empty out
_STORE_MARKER_RE = re.compile(r"\s*[(\[]\s*(?:abrogat[oaie]|soppress[oaie]|omissis|\d{1,4})\s*[)\]]", re.IGNORECASE)


def clean_facts(value: Any) -> Any:
    """The facts with every string free of the corpus' markers (_STORE_MARKER_RE, rule_quote.clean_text); a dict's or a
    list's entry whose text is left empty goes."""
    from . import rule_quote
    if isinstance(value, str):
        return " ".join(rule_quote.clean_text(_STORE_MARKER_RE.sub("", value)).split())
    if isinstance(value, list):
        out = [clean_facts(v) for v in value]
        return [v for v in out if not (v == "" or (isinstance(v, dict) and "text" in v and not v["text"]))]
    if isinstance(value, dict):
        return {k: clean_facts(v) for k, v in value.items()}
    return value


LOOKUP_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) "
                "WHERE s.name = it.num OR s.name = it.num + '.0.0' "
                f"RETURN it.doc AS doc, it.num AS num, s.{PROPERTY} AS facts, s.{VERSION_PROPERTY} AS version")


def lookup(session, rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """{(doc id, number): facts} the store holds at the current VERSION."""
    from .topic_groups import unit_key
    items = sorted({unit_key(r) for r in rows if all(unit_key(r))})
    if not items:
        return {}
    out = {}
    for rec in session.run(LOOKUP_QUERY, items=[{"doc": d, "num": n} for d, n in items]).data():
        if rec.get("facts") and rec.get("version") in READ_VERSIONS:
            try:
                out[(rec["doc"], rec["num"])] = json.loads(rec["facts"])
            except (TypeError, ValueError):
                continue
    return out


def attach(session, rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """In place: each row of CODES its "_proc" -- the store's, else computed from its text. {"store", "computed"}.
    v79.12.3: with ELEMENT_SCHEMAS, the schema's procedibilità block applied (with_schema); "schema" (only when one
    did) counts the rows that took a key from it. 79.19.38.2 (row 195): the block of the article stating an offence's
    procedibilità (PROCEDIBILITA_RULES, rules_of: one read) on the row (RULES_KEY) and in its facts (with_rule), the
    store's and the computed alike; "rule" counts the rows that took one. The read failing: the facts as before."""
    from .topic_groups import unit_key
    mine = [r for r in rows if r.get("_article") and _code(r["_article"][1]) in CODES]
    stored = lookup(session, mine) if session is not None and mine else {}
    try:
        rules = rules_of(session, mine) if session is not None and mine else {}
    except Exception as exc:            # noqa: BLE001 -- the offences' own facts stand
        logger.warning("procedural facts: the procedibilità rule articles not read: %s", exc)
        rules = {}
    counts = {"store": 0, "computed": 0}
    for row in mine:
        if rules.get(unit_key(row)):
            row[RULES_KEY] = rules[unit_key(row)]
        facts = stored.get(unit_key(row))
        if facts:
            if facts.get("querela") and "ufficio_condizioni" not in facts:     # a v1 entry: its conditions from the text
                computed = from_row(row)
                facts = {**facts, "ufficio_condizioni": computed.get("ufficio_condizioni") or [],
                         "querela_comma": computed.get("querela_comma") or ""}
            facts = with_rule({**facts, "source": "store"}, row.get(RULES_KEY), str(row["_article"][0]))   # row 195
            row["_proc"] = with_schema(row, facts)   # v79.12.3: the schema's block a source
            if facts.get("procedibilita_rule"):
                counts["rule"] = counts.get("rule", 0) + 1
            counts["store"] += 1
            if row["_proc"].get("procedibilita_source") in ("schema", "reviewed"):
                counts["schema"] = counts.get("schema", 0) + 1
            continue
        facts = from_row(row)
        if facts:
            row["_proc"] = with_schema(row, {**facts, "source": "computed"})
            counts["computed"] += 1
            if facts.get("procedibilita_rule"):
                counts["rule"] = counts.get("rule", 0) + 1
            if row["_proc"].get("procedibilita_source") in ("schema", "reviewed"):
                counts["schema"] = counts.get("schema", 0) + 1
    from .verbose_logger import vlog
    vlog("procedural_facts", {"rows": len(mine), **counts})
    return counts


def by_number(rows: Iterable[Dict[str, Any]], code: str = "c.p.") -> Dict[str, Dict[str, Any]]:
    """{article number: facts} of the rows of one code ("_proc", else computed now)."""
    out = {}
    for row in rows or []:
        ref = row.get("_article")
        if ref and _code(ref[1]) == code:
            facts = facts_of(row)            # v79.12.3: the schema's procedibilità block too
            if facts and code != "c.p." and facts.get("version") != VERSION:     # v65: an older entry, read now
                from . import rule_quote
                commi = rule_quote.row_commi(row, suffixed=True)
                found, since = termini(commi), decorrenze(commi)
                facts = {**facts, **({"termini": found} if found else {}), **({"decorrenze": since} if since else {})}
            if facts and code == "c.p." and str(ref[0]) not in out:     # v79.19.37 (A): every pena its text states
                facts = {**facts, "pene": penas_of(row)}
            if facts:
                out.setdefault(str(ref[0]), facts)
    return out


def penas_of(row: Dict[str, Any]) -> List[List[float]]:
    """v79.19.37 (A): [[low, high]] in years of every detention range the row's text states (lawyer_method.pena_of on
    each sentence) -- the writer's figure is checked against them all, the aggravated commi's too."""
    from .lawyer_method import pena_of
    s = row.get("s") or {}
    text = " ".join(str(s.get("plain_text") or s.get("abstract") or "").split())
    out: List[List[float]] = []
    for piece in re.split(r"(?<=[.;:])\s+", text):
        p = pena_of(piece)
        pair = [p["low"], p["high"]] if p.get("known") and p.get("low") is not None and p.get("high") is not None \
            else None
        if pair and pair not in out:
            out.append(pair)
    return out


# --- §4 and the writer's sentences --------------------------------------------------------------------------------------

PROVATO, DA_PROVARE, NON_RISULTA = "provato", "da provare", "non risulta"


def ufficio_verdict(statuses: Sequence[str]) -> str:
    """v60h (1): the line's verdict from its conditions' record statuses -- one provato: d'ufficio; every one non
    risulta: a querela; else «da provare» (a querela unless a condition is proved). "" with no status."""
    statuses = [s for s in statuses or [] if s]
    if not statuses:
        return ""
    if PROVATO in statuses:
        return PROVATO
    if all(s == NON_RISULTA for s in statuses):
        return NON_RISULTA
    return DA_PROVARE


def with_statuses(facts: Dict[str, Any], recorded: Sequence[Dict[str, Any]],
                  sentences: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The offence's facts with each d'ufficio condition's record status (the record's "procedibilita" entries, by
    their text; a condition the record does not hold: da provare) and the verdict ("ufficio_esito"). v79.19.37: the
    named circumstance a «provato» rests on («circostanza», named_circumstances / circumstance_match) with it.
    79.19.39 (row 195): each condition's reading of the case's facts («reading», condition_reading) and the case
    sentence it rests on («fatto», quoted on the line; sentences {S-id: text}); the verdict from the readings
    (readings_verdict)."""
    conds = list(facts.get("ufficio_condizioni") or [])
    if not conds:
        return facts
    by_text = {" ".join(str(r.get("text") or "").lower().split()): r for r in recorded or []}
    out = []
    for c in conds:
        r = by_text.get(" ".join(c["text"].lower().split()))
        got = {**c, "status": (r or {}).get("status") or DA_PROVARE, "why": (r or {}).get("why") or "",
               **({"circostanza": dict(r["circostanza"])} if isinstance((r or {}).get("circostanza"), dict) else {})}
        got["reading"] = condition_reading(r) if r is not None else ""
        fact = reading_fact(r or {}, got["reading"], sentences or {})
        if fact:
            got["fatto"] = fact
        out.append(got)
    return {**facts, "ufficio_condizioni": out, "ufficio_esito": readings_verdict(out)}


# --- 79.19.39 (row 195, decided): the d'ufficio conditions read against the case's facts --------------------------------
# A querela offence's cases of procedibilità d'ufficio (its own and the governing article's: 609-septies for 609-bis /
# 609-ter, 649-bis, 623-ter, 597) each read with the verdicts the records already carry -- «provato», «contestato», «non
# ricorre», «da provare»: a record «provato» is provato; «non risulta» (a case sentence says the contrary) does not
# occur; a «da provare» resting only on another party's allegation is contestato; one a case sentence bears on (for or
# against, never enough to decide it) da provare; one no sentence of the case bears on -- 79.19.39 addendum (Flav): not
# «non ricorre» but «non evidenziato» (NOT_SHOWN): it stays on the line, only a condition the record marks «non
# risulta» drops out. The line (procedibilita_text): a condition provato -- «procedibile d'ufficio (<where>:
# <condition>, «<the fact>»)»; every one «non ricorre» -- «procedibile a querela della persona offesa (…; nessuno dei
# casi …)», its term and its remissione after it; one open (da provare, contestato, or no record read) -- the open ones
# first, «procedibilità: d'ufficio se <condition> (<where>) — da verificare sul fatto «<the fact>»; altrimenti a querela
# della persona offesa (…)», those not shown after it («, salvo gli altri casi di procedibilità d'ufficio (…), che i
# fatti esposti non evidenziano»); else (none open, one not shown) -- «procedibile a querela della persona offesa (…);
# salvo i casi di procedibilità d'ufficio (co. N: <conditions, short>), che i fatti esposti non evidenziano». Never the
# bare «d'ufficio solo se …: da verificare» (79.19.37's PROCEDURE_TO_VERIFY, removed).
NON_RICORRE, CONTESTATO_READING, NOT_SHOWN = "non ricorre", "contestato", "non evidenziato"
CLOSED_READINGS = (PROVATO, NON_RICORRE, NOT_SHOWN)     # a condition the line does not leave to verify
CONDITION_SHORT_CHARS = 110
FACT_QUOTE_CHARS = 220


def condition_reading(record: Optional[Dict[str, Any]]) -> str:
    """A record condition's reading of the case's facts (see above); "" for none read."""
    if not isinstance(record, dict):
        return ""
    status = record.get("status") or DA_PROVARE
    if status == PROVATO:
        return PROVATO
    if status == NON_RISULTA:
        return NON_RICORRE
    if record.get("contested_by"):
        return CONTESTATO_READING
    if record.get("supporting") or record.get("contradicting"):
        return DA_PROVARE
    return NOT_SHOWN            # 79.19.39 addendum: no sentence of the case bears on it -- never «non ricorre»


def quote(text: str, cap: int = FACT_QUOTE_CHARS) -> str:
    """A case sentence as the line quotes it -- at most cap characters, cut at a word with «…» after it."""
    t = " ".join(str(text or "").split()).rstrip(" .;")
    if len(t) <= cap:
        return t
    return t[:cap - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"


def reading_fact(record: Dict[str, Any], reading: str, sentences: Dict[str, str]) -> str:
    """The case sentence a condition's reading rests on, quoted ("" for none): a «provato» -- the sentence stating the
    circumstance (its «circostanza»'s «fatto»), else its first support; a «contestato» -- the allegation; a «da provare»
    -- its first support, else its first contradiction. An S-id naming no sentence is skipped."""
    if reading == NON_RICORRE or not reading:
        return ""
    ids: List[str] = []
    if reading == PROVATO and isinstance(record.get("circostanza"), dict):
        ids += [x.strip() for x in str(record["circostanza"].get("fatto") or "").split(",")]
    if reading == CONTESTATO_READING:
        ids += [str(x) for x in record.get("contested_ids") or []]
    ids += [str(x) for x in record.get("supporting") or []] + [str(x) for x in record.get("contradicting") or []]
    return next((quote(sentences[i]) for i in ids if sentences.get(i)), "")


def reading_of(c: Dict[str, Any]) -> str:
    """A condition's reading; one with none, by its status (ufficio_verdict's rule) -- never «non ricorre» unless the
    record says «non risulta»."""
    return c.get("reading") or ({PROVATO: PROVATO, NON_RISULTA: NON_RICORRE}.get(c.get("status") or "") or "")


def readings_verdict(conds: Sequence[Dict[str, Any]]) -> str:
    """The line's verdict from its conditions' readings: one provato -- PROVATO (d'ufficio); every one «non ricorre» --
    NON_RISULTA (a querela); else DA_PROVARE (open, or a querela save the cases the facts do not show: the line's form
    is procedibilita_text's, line_verdict's)."""
    readings = [reading_of(c) for c in conds or []]
    if not readings:
        return ""
    if PROVATO in readings:
        return PROVATO
    if all(r == NON_RICORRE for r in readings):
        return NON_RISULTA
    return DA_PROVARE


def _condition_words(c: Dict[str, Any]) -> str:
    """«se <condition>» (its opener; «nei casi …», «nel caso …», «per i fatti …» as written)."""
    text = " ".join(str(c.get("text") or "").split()).rstrip(" .;")
    opener = str(c.get("opener") or "")
    if opener:
        return f"{opener} {text}"
    return text if re.match(r"(?:nei?|nel|nell['’]|per)\b", text, re.IGNORECASE) else f"se {text}"


def _short(c: Dict[str, Any], cap: int = CONDITION_SHORT_CHARS) -> str:
    """A condition as the «salvo i casi …» clause names it: its number, its text cut at a word («…»)."""
    text = _only_if(c)
    if len(text) > cap:
        text = text[:cap].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"
    return (f"n. {c['numero']}, " if c.get("numero") else "") + text


def unshown_cases(conds: Sequence[Dict[str, Any]]) -> str:
    """79.19.39 addendum: the conditions read NOT_SHOWN, by comma -- «co. 2: n. 2, il fatto …; n. 3, …» ("" for none)."""
    groups: Dict[str, List[str]] = {}
    for c in conds:
        if reading_of(c) == NOT_SHOWN:
            groups.setdefault(str(c.get("comma") or "testo"), []).append(_short(c))
    return "; ".join(f"{where}: {'; '.join(items)}" for where, items in groups.items())


def _where(c: Dict[str, Any]) -> str:
    """The condition's place: its comma, with the item's number («art. 609-septies c.p., co. 4, n. 1»)."""
    where = str(c.get("comma") or "testo")
    return where + (f", n. {c['numero']}" if c.get("numero") else "")


def _fact_words(c: Dict[str, Any]) -> str:
    """The proved condition's ground as the line prints it: the case sentence quoted, else the frame's reason."""
    if c.get("fatto"):
        return f"«{c['fatto']}»"
    return str(c.get("why") or "") if c.get("by") == "frame" else ""


# --- 79.19.39 (row 195): §5's procedibilità against the writer's sentences (opinion_writer.checks) ----------------------
# A writer sentence stating an offence's procedibilità -- «a querela» (procedibile, perseguibile, punibile a querela; è
# necessaria la querela; without the querela it cannot be prosecuted) or «d'ufficio» (procedibile / si procede d'ufficio)
# -- that the offence's §5 line contradicts is removed (logged «procedibilita_removed», as rito_removed does for the
# riti): §5 d'ufficio, a sentence calling it «a querela»; §5 a querela -- 79.19.39 addendum: «salvo i casi … che i fatti
# esposti non evidenziano» too (LINE_QUERELA_SAVE) --, one calling it «d'ufficio»; §5 open (a condition to verify),
# either flat claim. A sentence stating both, the rule with its exception («salvo», «tranne», «a meno che», «nei
# casi»), or «d'ufficio» only on a condition («si procede d'ufficio se …»), contradicts nothing. The offences it names (article or rubrica, _named_at; the article stating its
# procedibilità, 609-septies for 609-bis, names it too); naming none, it is removed only when it contradicts every
# offence §5 lines -- never when it names another offence (names_other_offence: another article, 609-quater's
# «d'ufficio» beside 609-bis's open line; another given article's rubrica, «Resistenza a pubblico ufficiale:
# procedibile d'ufficio»; «il reato di maltrattamenti …»). Read without its markdown («è **d'ufficio**»).
LINE_UFFICIO, LINE_QUERELA, LINE_OPEN = "d'ufficio", "a querela", "aperta"
LINE_QUERELA_SAVE = "a querela, salvo i casi d'ufficio"     # 79.19.39 addendum: read as LINE_QUERELA by the guard
_UFFICIO_CLAIM_RE = re.compile(
    r"\b(?:procedibil\w*|perseguibil\w*)\s+(?:(?:è|e['’]|sono|resta|rimane|risulta)\s+)?(?:(?:anche|sempre|comunque|"
    r"quindi|pertanto|invece)\s+)?d['’]\s*ufficio|\bsi\s+procede\s+(?:(?:anche|sempre|comunque|quindi|invece)\s+)?"
    r"d['’]\s*ufficio", re.IGNORECASE)
_QUERELA_NEEDED_RE = re.compile(
    r"\b(?:senza|in\s+assenza\s+d\w*|in\s+mancanza\s+d\w*)\s+(?:la\s+|una\s+|di\s+)?querela\b[^.;]{0,80}?\bnon\b[^.;]{0,40}?"
    r"\b(?:perseguibil|procedibil|punibil|proceder|si\s+(?:può\s+)?procede)|"
    r"\bse\s+(?:la\s+)?querela\s+non\b[^.;]{0,80}?\bnon\b[^.;]{0,40}?\b(?:perseguibil|procedibil|punibil)|"
    r"\b(?:assenza|mancanza|inesistenza|difetto)\s+(?:della\s+|di\s+)?querela\b[^.;]{0,80}?\b(?:perseguibil|"
    r"procedibil|improcedibil|punibil)|\bimprocedibil\w*\s+per\s+(?:difetto|mancanza|assenza)\s+di\s+querela",
    re.IGNORECASE)
_RULE_EXCEPTION_RE = re.compile(r"\b(?:salvo|tranne|eccett\w*|a\s+meno\s+che|nei\s+casi|aggravant\w*)\b", re.IGNORECASE)


def line_verdict(facts: Optional[Dict[str, Any]]) -> str:
    """What the offence's §5 line says of its procedibilità: LINE_UFFICIO, LINE_QUERELA, LINE_OPEN; "" for none."""
    if not facts or not facts.get("procedibilita"):
        return ""
    if not facts.get("querela"):
        return LINE_UFFICIO
    if not facts.get("ufficio_condizioni"):
        return LINE_QUERELA
    esito = facts.get("ufficio_esito") or DA_PROVARE
    if esito == PROVATO:
        return LINE_UFFICIO
    if esito == NON_RISULTA:
        return LINE_QUERELA
    conds = facts.get("ufficio_condizioni") or []
    return LINE_OPEN if any(reading_of(c) not in CLOSED_READINGS for c in conds) else LINE_QUERELA_SAVE


_MARKUP_RE = re.compile(r"[*_`]+")
_ARTICLE_NUMBER_RE = re.compile(r"\bart(?:icol[oi]|t)?\.?\s*(\d+(?:-[a-z]+)?)\b", re.IGNORECASE)


def _plain(sentence: str) -> str:
    """The sentence without its markdown («la procedibilità è **d'ufficio**»)."""
    return " ".join(_MARKUP_RE.sub("", sentence or "").split())


# 79.19.39 addendum: «si procede d'ufficio se …» states the exception, not that it applies
_UFFICIO_IF_RE = re.compile(r"d['’]\s*ufficio\s*,?\s+(?:solo\s+|soltanto\s+|anche\s+)?(?:se|qualora|quando|ove|laddove|"
                            r"nel\s+caso|nell['’]ipotesi)\b", re.IGNORECASE)


def procedibility_claim(sentence: str) -> str:
    """LINE_QUERELA or LINE_UFFICIO for a sentence flatly stating one; "" for none, both, the rule with its exception,
    or a d'ufficio said only on a condition («d'ufficio se …»)."""
    plain = _plain(sentence)
    q = bool(_QUERELA_SAID_RE.search(plain) or _QUERELA_NEEDED_RE.search(plain))
    u = bool(_UFFICIO_CLAIM_RE.search(plain))
    if q == u or _RULE_EXCEPTION_RE.search(plain) or (u and _UFFICIO_IF_RE.search(plain)):
        return ""
    return LINE_QUERELA if q else LINE_UFFICIO


def _contradicts(claim: str, verdict: str) -> bool:
    """79.19.39 addendum: a querela save the cases the facts do not show (LINE_QUERELA_SAVE) is a querela line -- the
    querela required stands, «d'ufficio» contradicts it."""
    verdict = LINE_QUERELA if verdict == LINE_QUERELA_SAVE else verdict
    return bool(claim and verdict) and (verdict == LINE_OPEN or claim != verdict)


_OFFENCE_NAMED_RE = re.compile(r"\b(?:reat[oi]|delitt[oi]|contravvenzion[ei])\s+(?:di|d['’])\s*\w", re.IGNORECASE)
_GENERIC_RUBRICA = ("querela", "termine", "diritto", "circostanz", "reato", "estensione", "formalit", "elemento",
                    "rapporto")


def _rubrica_words(rubrica: Any) -> str:
    """A rubrica's first two words, lower case, its footnote marks and full stop off ("" for a generic one)."""
    words = re.sub(r"\(\d+\)|[.]", " ", str(rubrica or "")).lower().split()[:2]
    return "" if not words or words[0].startswith(_GENERIC_RUBRICA) else " ".join(words)


def names_other_offence(plain: str, own: Dict[str, set], others: Sequence[str] = ()) -> bool:
    """The sentence names an offence none of §5's lines speaks of: an article number not theirs, another given article's
    rubrica (others: their rubriche; its first two words), or «reato di …» / «delitto di …»."""
    if any(not any(m.group(1) in o for o in own.values()) for m in _ARTICLE_NUMBER_RE.finditer(plain)):
        return True
    low = plain.lower()
    if any(w and w in low for w in (_rubrica_words(r) for r in others)):
        return True
    return bool(_OFFENCE_NAMED_RE.search(plain))


def contradicted(sentence: str, offences: Optional[Dict[str, Dict[str, Any]]],
                 others: Sequence[str] = ()) -> List[Dict[str, str]]:
    """[{article, said, line}] -- the offences whose §5 line the sentence contradicts (see above); offences {number:
    {"rubrica", "facts", "shown": False when §5 prints no procedibilità}}; others -- the rubriche of the other articles
    the writer was given (a sentence naming one of them speaks of that offence)."""
    claim = procedibility_claim(sentence)
    if not claim or not offences:
        return []
    lined = {n: line_verdict(o.get("facts")) for n, o in offences.items() if o.get("shown", True)}
    lined = {n: v for n, v in lined.items() if v}
    if not lined:
        return []
    plain = _plain(sentence)
    own = {n: {n} | {m.group(1) for r in (offences[n].get("facts") or {}).get("procedibilita_rule") or []
                     for m in _ARTICLE_NUMBER_RE.finditer(str(r))} for n in lined}     # its own, its rule article's
    named = [n for n in lined if _named_at(plain, n, offences[n].get("rubrica") or "") >= 0
             or any(m.group(1) in own[n] for m in _ARTICLE_NUMBER_RE.finditer(plain))]
    if named:
        hit = [n for n in named if _contradicts(claim, lined[n])]
    elif names_other_offence(plain, own, [r for r in others if _rubrica_words(r) not in
                                          {_rubrica_words(offences[n].get("rubrica")) for n in lined}]):
        hit = []                # it names another offence only: none of §5's lines speaks of it
    else:
        hit = list(lined) if all(_contradicts(claim, v) for v in lined.values()) else []
    return [{"article": f"{n} c.p.", "said": claim, "line": lined[n]} for n in hit]


# --- v79.19.37 (A, lever 2): a d'ufficio condition is «provato» only on a named circumstance matched to a stated fact ----
# The fraud case's 640 c.p.: «ricorra taluna delle circostanze previste dal secondo comma …» marked «provato» on a
# sentence about the money (the link's «sostiene», a fatto certo), in 3 of 6 runs -- the block then printed «procedibile
# d'ufficio (condizione provata)» and one answer carried the why. A condition that refers to circumstances (a comma, a
# number) names them by the article's own list: the numbered items of the comma it names (the article's numbered items
# when its text holds one comma), less the numbers it excepts and the items in brackets (repealed); a condition naming
# no comma names itself. «Provato» needs one of them sharing two distinctive words (one, for a circumstance of one) with
# a certain supporting sentence (issue_records.settle); else «da provare» (79.19.39: printed with the open conditions
# first, procedibilita_text). The why never reaches the answer: reconcile_prose names the circumstance.

_ORDINALS = {"primo": 1, "secondo": 2, "terzo": 3, "quarto": 4, "quinto": 5, "sesto": 6, "settimo": 7, "ottavo": 8,
             "nono": 9, "decimo": 10}
_COMMA_REF_RE = re.compile(r"\b(?:(" + "|".join(_ORDINALS) + r")\s+comma|comma\s+(\d+))\b", re.IGNORECASE)
_NUMBER_REF_RE = re.compile(r"\bnumer[oi]\s+(\d+(?:-[a-z]+)?)", re.IGNORECASE)
_EXCEPT_RE = re.compile(r"\b(?:a\s+eccezione|eccettuat\w*|esclus\w*|tranne)\b[^;]{0,40}?\bnumer[oi]\s+"
                        r"((?:\d+(?:-[a-z]+)?\)?(?:\s*(?:,|e|ed)\s*)?)+)", re.IGNORECASE)
_ITEM_RE = re.compile(r"(?:^|(?<=[\s:;\]]))(\[)?\s*(\d+(?:-[a-z]+)?)[.)]\s+(?=[a-zà-ü])")
_FOOTNOTE_RE = re.compile(r"\s*\((?:\d{1,3}|[a-z])\)")
_PENA_CLAUSE_RE = re.compile(r",?\s*(?:la\s+pena\s+è|è\s+punit\w*|si\s+applica\s+la\s+pena)\b[^.;:]*", re.IGNORECASE)
# words that name no circumstance of their own (the pena, the procedure, the drafting)
CIRCUMSTANCE_STOP = frozenset({"fatto", "comme", "perso", "offes", "circo", "previ", "comma", "numer", "artic", "delit",
                               "reato", "reclu", "multa", "ammen", "arres", "euro", "danno", "stato", "ricor", "quand",
                               "quere", "proce", "uffic", "punib", "pena", "anni", "mesi", "dell", "nell", "dall",
                               "sull", "dello", "della", "delle", "degli", "nella", "nelle", "dalla", "dalle"})


def _items(text: str) -> List[Tuple[str, str, bool]]:
    """[(number, item text, in brackets)] of a text's numbered list («1. se …; 2. se …», «1) …»)."""
    hits = list(_ITEM_RE.finditer(text or ""))
    out = []
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        body = text[m.end():end]
        bracketed = bool(m.group(1))
        body = re.split(r"(?<=[;.])\s+(?=[A-ZÀ-Ü])", body)[0]           # the item ends with its sentence
        out.append((m.group(2).lower(), " ".join(_FOOTNOTE_RE.sub("", body).split()).strip(" ;.]["), bracketed))
    return out


def named_circumstances(condition: str, commi: Sequence[Tuple[Optional[Any], str]]) -> List[Dict[str, str]]:
    """v79.19.37: [{"label", "text"}] -- the circumstances a d'ufficio condition names (see above); [] for a reference
    the article's text does not resolve (the condition then never «provato» by the facts alone)."""
    cond = " ".join(str(condition or "").split())
    refs = [_ORDINALS[m.group(1).lower()] if m.group(1) else int(m.group(2)) for m in _COMMA_REF_RE.finditer(cond)]
    by_number = [m.group(1).lower() for m in _NUMBER_REF_RE.finditer(cond)]
    if not refs and not by_number:
        return [{"label": "", "text": cond}]
    excepted = {x.lower() for m in _EXCEPT_RE.finditer(cond) for x in re.findall(r"\d+(?:-[a-z]+)?", m.group(1))}
    texts = [(k, " ".join(str(t or "").split())) for k, t in commi or [] if str(t or "").strip()]
    split = len(texts) > 1

    def own(k: Any) -> Optional[str]:
        return next((t for kk, t in texts if str(kk) == str(k)), None)
    sources: List[Tuple[str, str]] = []
    if split and refs:
        sources = [(f"co. {k}", own(k)) for k in dict.fromkeys(refs) if own(k)]
    elif not split and texts and refs:
        sources = [("", texts[0][1])]                       # one comma: the article's numbered items
    out: List[Dict[str, str]] = []
    for where, text in sources:
        hit = _QUERELA_RE.search(text) or _UFFICIO_RE.search(text)
        if hit:                                             # never the condition's own sentence
            text = text[:max(text.rfind(".", 0, hit.start()), text.rfind(";", 0, hit.start())) + 1]
        items = [(n, t) for n, t, bracketed in _items(text) if not bracketed and n not in excepted and t]
        if by_number and not refs:
            items = [(n, t) for n, t in items if n in by_number]
        if items:
            out += [{"label": ", ".join(x for x in (where, f"n. {n}") if x), "text": t} for n, t in items]
        elif split:
            body = _PENA_CLAUSE_RE.sub("", text).strip(" ,;:.")
            if body:
                out.append({"label": where, "text": body})
    return out


def circumstance_stems(text: str) -> set:
    from .issue_records import element_nouns
    return {s for s in element_nouns(text) if s not in CIRCUMSTANCE_STOP}


def circumstance_match(circumstances: Sequence[Dict[str, str]], sentences: Sequence[Dict[str, Any]]
                       ) -> Optional[Dict[str, str]]:
    """v79.19.37: the first named circumstance the sentences state -- {"label", "text", "fatto": the sentences' ids} --
    two distinctive words shared (one, for a circumstance with one): by one sentence for a circumstance of the
    article's list (a label), by the sentences together for the condition itself (no label: its parts may sit in two
    facts, «con armi quando la vittima è invalida»); None."""
    stems = [(str(s.get("id") or ""), circumstance_stems(s.get("text") or "")) for s in sentences or []]
    for c in circumstances or []:
        own = circumstance_stems(c.get("text") or "")
        if not own:
            continue
        need = 2 if len(own) >= 2 else 1
        hit = ""
        if c.get("label"):
            hit = next((sid for sid, st in stems if len(own & st) >= need), "")
        elif len(own & set().union(*[st for _, st in stems])) >= need:
            hit = ", ".join(sid for sid, st in stems if own & st)
        if hit:
            return {"label": str(c.get("label") or ""), "text": str(c.get("text") or ""), "fatto": hit}
    return None


def circumstance_words(circ: Optional[Dict[str, Any]], comma: str = "") -> str:
    """The circumstance as the answer names it: «la circostanza del co. 2, n. 1 («…»)», «la circostanza «…»»; ""."""
    if not isinstance(circ, dict) or not (circ.get("label") or circ.get("text")):
        return ""
    text = " ".join(str(circ.get("text") or "").split()).rstrip(" .;")
    if len(text) > CONDITION_CHARS:
        text = text[:CONDITION_CHARS].rsplit(" ", 1)[0] + " …"
    where = str(circ.get("label") or "")
    return "la circostanza" + (f" del {where}" if where and not where.startswith("art") else
                               f" dell'{where}" if where else "") + (f" («{text}»)" if text else "")


def _querela_comma(facts: Dict[str, Any]) -> str:
    if facts.get("querela_comma"):
        return str(facts["querela_comma"])
    m = re.search(r"\((co\. \d+|testo)\)", str(facts.get("procedibilita") or ""))
    return m.group(1) if m else "testo"


_RICORRE_RE = re.compile(r"^ricorr(a|ano)\b", re.IGNORECASE)
_INDICATIVE = {"a": "e", "ano": "ono"}         # 79.19.39 addendum: «ricorrano circostanze» -> «ricorrono», not «ricorre»


def _only_if(condition: Dict[str, Any]) -> str:
    """v79.19.37: a condition as a statement -- «ricorra taluna …» read «ricorre taluna …», «ricorrano …» «ricorrono …»."""
    text = " ".join(str(condition.get("text") or "").split()).rstrip(" .;")
    return _RICORRE_RE.sub(lambda m: "ricorr" + _INDICATIVE[m.group(1).lower()], text, count=1)


def procedibilita_text(facts: Dict[str, Any]) -> str:
    """The «procedibile …» part: the facts' own text; with d'ufficio conditions, 79.19.39 (row 195, decided) by the
    verdict of their readings -- PROVATO: «procedibile d'ufficio (<where>: <condition>, «<fact>»)» (PROCEDURE_UFFICIO_
    PROVED); NON_RISULTA: «procedibile a querela della persona offesa (<comma>; …)» (PROCEDURE_QUERELA_ONLY); else the
    open conditions first, each with the fact to verify (PROCEDURE_OPEN, PROCEDURE_OPEN_ITEM), «altrimenti a querela
    …», those the facts do not show after it (PROCEDURE_OPEN_SAVE); none open -- «procedibile a querela …; salvo i casi
    di procedibilità d'ufficio (…), che i fatti esposti non evidenziano» (PROCEDURE_QUERELA_SAVE, 79.19.39 addendum).
    Never 79.19.37's «d'ufficio solo se …: da verificare»."""
    from . import interaction_copy as C
    conds = facts.get("ufficio_condizioni") or []
    if not (facts.get("querela") and conds):
        return C.fill(C.PROCEDURE_PROCEDIBILITA, text=facts.get("procedibilita")) or ""
    esito = facts.get("ufficio_esito") or DA_PROVARE
    comma = _querela_comma(facts)
    if esito == PROVATO:
        c = next((c for c in conds if (c.get("reading") or c.get("status")) == PROVATO), conds[0])
        fact = _fact_words(c)           # «format»: a proved condition may have no sentence to quote (fill drops it)
        circ = c.get("circostanza") if c.get("by") != "frame" else None      # the named circumstance it rests on
        circ = circumstance_words(circ) if (circ or {}).get("text") else ""
        return C.PROCEDURE_UFFICIO_PROVED.format(where=_where(c), fact=f", {fact}" if fact else "",
                                                 condition=_only_if(c) + (f", per {circ}" if circ else ""))
    if esito == NON_RISULTA:
        return C.fill(C.PROCEDURE_QUERELA_ONLY, comma=comma) or ""
    items = []
    unshown = unshown_cases(conds)          # 79.19.39 addendum: the cases no fact of the case shows
    for c in conds:
        reading = reading_of(c)
        if reading in CLOSED_READINGS:
            continue
        check = (C.PROCEDURE_CHECK_FACT if c.get("fatto") else C.PROCEDURE_CHECK_FACTS).format(fact=c.get("fatto") or "")
        if reading == CONTESTATO_READING:
            check = f"{C.PROCEDURE_CONTESTED}, {check}"
        items.append(C.fill(C.PROCEDURE_OPEN_ITEM, condition=_condition_words(c), where=_where(c), check=check) or "")
    items = [x for x in items if x]
    if not items:               # none open: a querela, save the cases the facts do not show
        return (C.fill(C.PROCEDURE_QUERELA_SAVE, comma=comma, cases=unshown) if unshown else
                C.fill(C.PROCEDURE_QUERELA_ONLY, comma=comma)) or ""
    out = C.fill(C.PROCEDURE_OPEN, conditions=C.PROCEDURE_OPEN_JOIN.join(items), comma=comma) or ""
    return out + (f", {C.fill(C.PROCEDURE_OPEN_SAVE, cases=unshown)}" if out and unshown else "")


# v79.19.37 (A, lever 2): the prescription, by code from the pena the article states (lawyer_method.pena_of) and art.
# 157 c.p. as the graph holds it: the maximum, never less than six years for a delitto and four for a contravvenzione
# (co. 1; the detention alone, co. 4); doubled for the offences co. 6 names whole -- 572, the delitti of Titolo VI-bis
# (452-bis … 452-terdecies), of Sezione I, Capo III, Titolo XII (600 … 604), 609-bis, -quater, -quinquies, -octies (375
# co. 3, 589 co. 2-3 and the art. 51 co. 3-bis / 3-quater c.p.p. offences are commi or lists the store's co. 1 pena does
# not read); none with the ergastolo (co. 8). The interruption's quarter (art. 161, co. 2) said beside it.
PRESCRIPTION_DOUBLED = frozenset({"572", "609-bis", "609-quater", "609-quinquies", "609-octies"})
_DOUBLED_RANGES = ((452, ("bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "novies", "decies",
                          "undecies", "duodecies", "terdecies")), (600, None), (601, None), (602, None), (603, None),
                   (604, None))


def prescription_doubled(number: str) -> bool:
    n = " ".join(str(number or "").lower().split()).replace(" ", "-")
    if n in PRESCRIPTION_DOUBLED:
        return True
    m = re.match(r"^(\d+)(?:-([a-z]+))?$", n)
    if not m:
        return False
    return any(int(m.group(1)) == base and (suffixes is None or m.group(2) in suffixes) for base, suffixes in
               _DOUBLED_RANGES)


def years_text(years: float) -> str:
    whole = int(years)
    months = int(round((years - whole) * 12))
    if months == 12:
        whole, months = whole + 1, 0
    out = f"{whole} anni" if whole != 1 else "1 anno"
    return out + (f" e {months} mesi" if months > 1 else " e 1 mese" if months == 1 else "")


def prescription_years(number: str, pena_text: Any) -> Optional[float]:
    """v79.19.37: the years art. 157 c.p. gives the pena the text states (None: no pena read; 0.0: the ergastolo, no
    prescription)."""
    from .lawyer_method import pena_of
    p = pena_of(str(pena_text or ""))
    if not p.get("known"):
        return None
    if p.get("ergastolo"):
        return 0.0
    contravvenzione = p.get("contravvenzione") or (p.get("pecuniary") and re.search(r"\bammenda\b", str(pena_text),
                                                                                   re.IGNORECASE))
    years = max(float(p.get("high") or 0.0), 4.0 if contravvenzione else 6.0)
    return years * 2 if prescription_doubled(number) else years


def prescription(number: str, pena_text: Any) -> str:
    """v79.19.37 (A): the prescription line's text -- «6 anni dal fatto (art. 157 c.p.); con l'interruzione non oltre 7
    anni e 6 mesi (art. 161, co. 2, c.p., salvo recidiva)»; "" with no pena read."""
    years = prescription_years(number, pena_text)
    if years is None:
        return ""
    if years == 0.0:
        return "il reato non si prescrive (art. 157, co. 8, c.p.)"
    where = "art. 157, co. 6, c.p.: termini raddoppiati" if prescription_doubled(number) else "art. 157 c.p."
    return (f"{years_text(years)} dal fatto ({where}); con l'interruzione non oltre {years_text(years * 1.25)} "
            f"(art. 161, co. 2, c.p., salvo recidiva)")


def line(number: str, rubrica: str, facts: Dict[str, Any], procedibilita: bool = True) -> str:
    """The «Procedibilità e competenza» line of one offence, from interaction_copy's PROCEDURE_* parts. v60h (1): with
    d'ufficio conditions, each named with its record status and the line's verdict (procedibilita_text). v62: the
    competenza by art. 5 c.p.p. first (court); procedibilita False (a querela the case states, at the trial): no
    procedibilità nor querela term."""
    from . import interaction_copy as C
    name = " ".join(str(rubrica or "").split()).rstrip(" .") or "Reato"
    # 79.19.39 (row 195): a d'ufficio condition proved -- the offence is d'ufficio, no querela term after it
    ufficio = bool(facts.get("ufficio_condizioni")) and facts.get("ufficio_esito") == PROVATO
    parts = [C.fill(C.PROCEDURE_HEAD, name=name[:1].upper() + name[1:], number=number),
             procedibilita_text(facts) if procedibilita else None,
             C.fill(C.PROCEDURE_QUERELA, term=facts.get("querela_termine"), remissione=facts.get("remissione"))
             if facts.get("querela") and procedibilita and not ufficio else None,
             C.fill(C.PROCEDURE_COMPETENZA, text=court(number, facts)),
             C.fill(C.PROCEDURE_PENA, text=facts.get("pena")),
             C.fill(C.PROCEDURE_PRESCRIZIONE, text=prescription(number, facts.get("pena")))]     # v79.19.37 (A)
    head, rest = parts[0], [p for p in parts[1:] if p]
    if not rest:
        rest = [C.PROCEDURE_UNKNOWN]
    return f"- {head}: " + C.PROCEDURE_JOIN.join(rest) + "."


_CLAIM_UFFICIO = re.compile(r"procedibil\w* d['’]ufficio|si procede d['’]ufficio|perseguibil\w* d['’]ufficio", re.IGNORECASE)
_CLAIM_QUERELA = re.compile(r"(?:procedibil|perseguibil|punibil)\w* a querela|si procede a querela", re.IGNORECASE)
_EXCEPTION = re.compile(r"\b(?:aggravant|salvo|tranne|eccett|nei casi)", re.IGNORECASE)
# v79.10.3 (C1, review): a sentence offering the remissione della querela or the 162-ter extinction -- only a querela
# offence's, the store's (lawyer_method.procedibility_out on the method's path); one denying it is left alone
_CLAIM_REMISSION = re.compile(r"\bremission\w*\s+(?:della\s+|di\s+)?querel\w*|\b162-ter\b|\bcondotte\s+riparatorie\b",
                              re.IGNORECASE)
_REMISSION_DENIED = re.compile(r"\bnon\b|\besclus\w*|\bpreclus\w*|\binammissibil\w*|\birrevocabil\w*", re.IGNORECASE)
_COURTS = (("assise", "Corte d'assise"), ("giudice di pace", "giudice di pace"), ("tribunale", "tribunale"))
_TERM_CLAIM = re.compile(r"querela[^.]{0,60}?entro (?:il termine di )?" + _QTY + r" (giorni|mesi)", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")


def _conflict(sentence: str, facts: Dict[str, Any]) -> str:
    """Why the sentence contradicts the facts ("" when it does not)."""
    procedibilita = str(facts.get("procedibilita") or "")
    if procedibilita:
        proved = facts.get("querela") and facts.get("ufficio_esito") == PROVATO     # v60h (1): a condition proved
        if proved and _CLAIM_QUERELA.search(sentence) and not _EXCEPTION.search(sentence):
            return "a querela, il record: d'ufficio (condizione provata)"
        if facts.get("querela") and not proved and _CLAIM_UFFICIO.search(sentence) and not _EXCEPTION.search(sentence):
            return "d'ufficio, il testo: a querela"
        if not facts.get("querela") and _CLAIM_QUERELA.search(sentence):
            return "a querela, il testo: d'ufficio"
        irrevocable = str(facts.get("remissione") or "").startswith("querela irrevocabile")
        if (not facts.get("querela") or proved or irrevocable) and _CLAIM_REMISSION.search(sentence) \
                and not _REMISSION_DENIED.search(sentence):          # v79.10.3 (C1, review): the prose path too
            return "remissione o 162-ter, il testo: " + ("querela irrevocabile" if irrevocable and not proved
                                                         and facts.get("querela") else "d'ufficio")
    court = str(facts.get("competenza") or "").lower()
    if court and re.search(r"competen", sentence, re.IGNORECASE):
        said = next((name for key, name in _COURTS if key in sentence.lower()), "")
        if said and said.lower().split()[-1] not in court:
            return f"competenza {said}, il testo: {facts['competenza']}"
    term = _TERM_CLAIM.search(sentence)
    stated = str(facts.get("querela_termine") or "")
    if term and stated:
        said = f"{term.group(1)} {term.group(2)}".lower()
        if _n(term.group(1)) is not None and not stated.lower().startswith(said) and not re.match(
                rf"{_n(term.group(1))}\b", stated):
            return f"termine di querela {said}, il testo: {stated}"
    return ""


def consistency(sections: List[Tuple[str, str]], facts: Dict[str, Dict[str, Any]], rubriche: Dict[str, str],
                log: List[Dict[str, Any]], skip: Sequence[str] = ()) -> List[Tuple[str, str]]:
    """Each writer sentence on procedibilità, querela, remissione or competenza of an offence the facts hold, checked
    against them: a contradicting one becomes the offence's line in a sentence (PROCEDURE_FIXED, once per section), a
    second one in the same section is dropped. The article is the one the sentence cites, else -- one offence only --
    that one. skip: section titles left alone (§4, rendered from the facts)."""
    from . import interaction_copy as C
    if not facts:
        return sections
    out = []
    for title, text in sections:
        if title in skip or not text:
            out.append((title, text))
            continue
        from .plan_then_write import _sentence_spans
        given: set = set()
        pieces = []
        last = 0
        for start, end in _sentence_spans(text):
            sentence = text[start:end]
            cited = [n for n in re.findall(r"\bart(?:icolo|\.)?\s*(\d+(?:-[a-z]+)?)\s*(?:,\s*co\.\s*\d+,?\s*)?c\.\s*p\.(?!\s*p)",
                                           sentence, re.IGNORECASE) if n in facts]
            number = cited[0] if cited else (next(iter(facts)) if len(facts) == 1 else "")
            why = _conflict(sentence, facts[number]) if number else ""
            if not why:
                continue
            fixed = ""
            if number not in given:
                given.add(number)
                body = line(number, rubriche.get(number, ""), facts[number])[2:].rstrip(".")
                fixed = C.fill(C.PROCEDURE_FIXED, text=body) or ""
            pieces.append((start, end, fixed))
            log.append({"section": title, "article": f"{number} c.p.", "why": why, "sentence": sentence.strip()[:200],
                        "now": fixed[:200]})
        if pieces:
            rebuilt = []
            for s, e, now in pieces:
                rebuilt.append(text[last:s])
                rebuilt.append(now)
                last = e
            rebuilt.append(text[last:])
            text = re.sub(r"[ \t]{2,}", " ", "".join(rebuilt)).replace(" \n", "\n").strip(" ")
        out.append((title, text))
    return out


# --- v79.19.30: a d'ufficio condition the case frame settles; the opinion's procedibilità reconciled with it ------------
#
# A condition's record status comes from the case's sentences (with_statuses); the frame's own facts never reached it:
# «il responsabile del punto vendita, Luca Neri» left art. 646's «circostanze indicate nel n. 11 dell'articolo 61» «da
# provare», and the opinion said «a querela». settled_by_frame marks such a condition «provato» when the frame holds its
# fact: art. 61 n. 11 (abuse of relations of office, of work, of cohabitation, of hospitality) by a party of the
# offender's side in such a relation (FRAME_RELATION_RE on its role in the frame); art. 625 by the frame charging 625
# c.p. -- and, when the condition names its numbers («625, numeri 7 … e 7-bis»), the charge's own words naming one.
# reconcile_prose then rewrites an opinion sentence calling such an offence «a querela».

_COND_61_11_RE = re.compile(r"\b(?:n(?:umero|\.)?\s*11\)?\s+dell['’]\s*articolo\s+61|articolo\s+61\b[^.;]{0,40}?\b"
                            r"(?:n(?:umero|\.)?\s*)?11\b|\b61\s*,?\s*(?:primo\s+comma\s*,?\s*)?n(?:umero|\.)?\s*11\b|"
                            r"abuso\s+di\s+(?:autorit[àa]|relazioni))", re.IGNORECASE)
_COND_625_RE = re.compile(r"\b(?:articolo|art\.)\s*625\b(?!-)", re.IGNORECASE)
FRAME_RELATION_RE = re.compile(
    r"\b(?:dipendent[ei]|lavorator[ei]|impiegat[oaie]|commess[oaie]|cassier[ea]|magazzinier[ea]|addett[oaie]|"
    r"operai[oa]?|collaborator[ei]|collaboratric[ei]|responsabile\s+(?:del|della|dello|dei|delle)\s+\w+|"
    r"direttor[ei]|gestor[ei]|amministrator[ei]|assunt[oa]|apprendist[ae]|prestazione\s+d['’]opera|domestic[oa]|"
    r"colf|badante|portier[ea]|custode|convivent[ei]|coinquilin[oa]|ospite|ospitat[oa])\b", re.IGNORECASE)
_OFFENDED_ROLES = ("persona_offesa", "parte_civile", "querelante", "danneggiato")


def _offender_side(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The frame's parties on the offender's side: the counterparty when the client is the offended party, else the
    client's own side (an accused client)."""
    role = str(((frame or {}).get("ruolo") or {}).get("valore") or "")
    want = "controparte" if role in _OFFENDED_ROLES else "cliente"
    return [p for p in (frame or {}).get("parti") or [] if isinstance(p, dict) and (p.get("lato") or "") == want]


def frame_reason(condition: str, frame: Dict[str, Any], charges: Sequence[str] = (),
                 charge_words: str = "") -> str:
    """Why the frame settles the condition ("" when it does not): art. 61 n. 11 -- an offender-side party whose role
    names a relation of office, work, cohabitation or hospitality; art. 625 -- the frame's charge of 625 c.p. (the
    condition naming numbers: one of them in the charge's words)."""
    if _COND_61_11_RE.search(condition or ""):
        for p in _offender_side(frame):
            role = " ".join(str(p.get("ruolo_nel_fatto") or "").split())
            if FRAME_RELATION_RE.search(role):
                role = re.split(r",|\s+che\s+|\s+e\s+(?=ha\b)", role)[0][:80]
                return (f"il quadro del caso: {p.get('nome') or 'la controparte'}, {role} (relazione d'ufficio o di "
                        f"prestazione d'opera, art. 61 n. 11 c.p.)")
    if _COND_625_RE.search(condition or "") and any(str(c).startswith("625 ") for c in charges or []):
        named = re.findall(r"\b(\d+(?:-bis)?)\b", condition.split("625", 1)[1]) if "625" in condition else []
        if not named:
            return "il quadro del caso: contestata l'aggravante dell'art. 625 c.p."
        said = [n for n in named if re.search(rf"\b625\b[^.;]{{0,30}}\bn(?:umero|\.)?\s*{re.escape(n)}\b",
                                              charge_words or "", re.IGNORECASE)]
        if said:
            return f"il quadro del caso: contestata l'aggravante dell'art. 625 n. {said[0]} c.p."
    return ""


def settled_by_frame(facts: Dict[str, Any], frame: Dict[str, Any], charges: Sequence[str] = (),
                     charge_words: str = "") -> Dict[str, Any]:
    """The offence's facts with each d'ufficio condition the frame settles (frame_reason) «provato» -- its "why" the
    frame's, "by": "frame" -- and the verdict again (ufficio_verdict). Unchanged when none is."""
    conds = list(facts.get("ufficio_condizioni") or [])
    if not conds or not facts.get("querela"):
        return facts
    out, changed = [], False
    for c in conds:
        why = frame_reason(str(c.get("text") or ""), frame, charges, charge_words) if c.get("status") != PROVATO else ""
        if why:                 # v79.19.37 (A): the circumstance the frame settles, named for the answer
            label = "art. 61, n. 11 c.p." if _COND_61_11_RE.search(str(c.get("text") or "")) else "art. 625 c.p."
            out.append({**{k: v for k, v in c.items() if k != "fatto"}, "status": PROVATO, "why": why, "by": "frame",
                        "reading": PROVATO,         # 79.19.39 (row 195): the frame's reason is its ground
                        "circostanza": {"label": label, "text": "", "fatto": "quadro"}})
            changed = True
        else:
            out.append(c)
    if not changed:
        return facts
    return {**facts, "ufficio_condizioni": out, "ufficio_esito": readings_verdict(out)}


_QUERELA_SAID_RE = re.compile(
    r"\b(?:procedibil\w*|perseguibil\w*|punibil\w*|reat[oi])\s+(?:solo\s+|soltanto\s+|unicamente\s+)?(?:a|su)\s+querela|"
    r"\ba\s+querela\s+(?:di\s+parte|della\s+persona\s+offesa)|\bsi\s+procede\s+(?:solo\s+)?a\s+querela|"
    r"\b(?:serve|occorre|è\s+necessaria|e'\s+necessaria|è\s+richiesta|è\s+indispensabile)\s+(?:la\s+)?(?:sua\s+|tua\s+|"
    r"mia\s+|vostra\s+)?querela|\bquerela\s+(?:è|e')\s+(?:necessaria|richiesta|indispensabile)", re.IGNORECASE)
_UFFICIO_SAID_RE = re.compile(r"d['’]\s*ufficio", re.IGNORECASE)


def _named_at(sentence: str, number: str, rubrica: str) -> int:
    """Where the sentence names the offence -- its article, else its rubrica's first two words; -1 when it does not."""
    m = re.search(rf"\bart(?:icolo|t)?\.?\s*{re.escape(number)}\b(?!-)", sentence, re.IGNORECASE)
    if m:
        return m.start()
    head = " ".join(str(rubrica or "").lower().split()[:2]).strip(" .,;")
    return sentence.lower().find(head) if head else -1


def reconcile_prose(text: str, offences: Dict[str, Dict[str, Any]], log: List[Dict[str, Any]]) -> str:
    """v79.19.30: an opinion sentence calling an offence «a querela» (_QUERELA_SAID_RE, no «d'ufficio» in it) when its
    facts' verdict is d'ufficio by a proved condition becomes one sentence on the procedibilità of each offence it names:
    «procedibile d'ufficio (<condition>: <why>)» for that one, «procedibile a querela della persona offesa» for a querela
    offence beside it. offences {number: {"rubrica", "facts"}}; each rewrite logged {article, sentence, now}."""
    proved = {n: o for n, o in (offences or {}).items()
              if (o.get("facts") or {}).get("querela") and (o.get("facts") or {}).get("ufficio_esito") == PROVATO}
    if not proved or not text:
        return text
    from .opinion_writer import _sentences
    out_paragraphs = []
    for paragraph in text.split("\n"):
        pieces = []
        for sentence in _sentences(paragraph) if paragraph.strip() else []:
            at = {n: _named_at(sentence, n, o.get("rubrica") or "") for n, o in offences.items()}
            named = sorted((n for n in at if at[n] >= 0), key=lambda n: at[n])
            hit = [n for n in named if n in proved]
            if not hit or not _QUERELA_SAID_RE.search(sentence) or _UFFICIO_SAID_RE.search(sentence):
                pieces.append(sentence)
                continue
            parts = []
            for n in named:
                o = offences[n]
                name = (" ".join(str(o.get("rubrica") or "").split()) or "il reato").rstrip(" .")
                name = name[:1].lower() + name[1:]
                f = o.get("facts") or {}
                if n in proved:     # v79.19.37 (A): the circumstance it rests on -- never the record's why
                    cond = next((c for c in f.get("ufficio_condizioni") or [] if c.get("status") == PROVATO), {})
                    circ = circumstance_words(cond.get("circostanza"))
                    parts.append(f"{name} (art. {n} c.p.) è procedibile d'ufficio: ricorre la condizione del "
                                 f"{cond.get('comma') or 'testo'} («{str(cond.get('text') or '').rstrip(' .')}»)"
                                 + (f", per {circ}" if circ else ""))
                elif f.get("querela"):
                    parts.append(f"{name} (art. {n} c.p.) è procedibile a querela della persona offesa")
                else:
                    parts.append(f"{name} (art. {n} c.p.) è procedibile d'ufficio")
            now = "Quanto alla procedibilità: " + "; ".join(parts) + "."
            log.append({"articles": [f"{n} c.p." for n in hit], "sentence": sentence.strip()[:200], "now": now[:300]})
            pieces.append(now)
        out_paragraphs.append(" ".join(pieces) if pieces else paragraph)
    return "\n".join(out_paragraphs)
