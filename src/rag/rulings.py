"""v78 (RULINGS_RECORD, default off): the Cassazione rulings into the record. The graph holds the rulings of 2025-2026
(Document.document_type 'interpretation', their sections with plain_text and abstract, (Section)-[:CITES]->(article
Section) written by scripts/link_ruling_citations.py, which stamps Document.cites_linked_at). Per answer:

  1. fetch     for each record article (lawyer_method's records: the charge or claim, the alternatives, the named
               articles, the client's), the interpretation sections that CITES its Section, grouped by ruling Document:
               file_name, document_number, date_enacted, the citing sections' abstract (plain_text read later, for the
               shortlist only). Only a ruling with cites_linked_at is kept (the CITES edges are the linker's: by
               construction); found / linked counted per article.
  2. estremi   from the file name only (parse_estremi): archive, section code, year, number, act; the chamber from
               data/ruling_sections.json (provisional until Antonelo confirms it); date_enacted gives the date when it
               reads as one, else «data n.d.»; document_number never overrides the file name.
  3. rank      the abstract is a tag and a quoted passage: it only ranks -- its noun overlap with the elements in
               dispute shortlists, then the linking call grades each shortlisted ruling (pertinenza 0-2, as the
               applicability grader does an article); the order: Sezioni Unite first, then that score, then the date.
               GRADED_PER_ARTICLE graded per article (pertinenza 0 dropped), of which PER_ARTICLE printed and
               PER_ANSWER per answer (round robin over the articles).
  4. passage   the same call picks, among the citing section's own sentences, the one that states the principle on the
               element (its id; the sentence printed is ours, verbatim); none -> the estremi alone, no quote. The word
               «massima» is never printed.
  5. orientamento  per controverted point (an element a candidate thesis contests): the call's «verso» of each graded
               passage on that element (up to GRADED_PER_ARTICLE, printed or not) -- for or against its integration; MIN_ORIENTATION or more with a majority ->
               «orientamento prevalente» / «minoritario» with the counts, else «orientamento da verificare» with the
               rulings listed.
  6. §5        section_text: the rulings by article, the orientations, the lawyer's pronunce di riferimento
               (landmark_rulings), the corpus line (v79.19.35: corpus_line, from the years of the rulings printed).

The registry (registry_block) is the material of the thesis call, the objections call and the norms writer, whose rule
flips from «Non citare pronunce» to WRITER_RULE; lawyer_method's ruling check drops any ruling not in it (v71).
cap_realism: a prevailing line for the integration of an element lowers every thesis contesting it to «basso».
Logged as rulings_for_record; the record (state["rulings_record"]) goes to the held-out set and the nightly.
"""

import hashlib
import json
import logging
import os
import re
import time
from datetime import date
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import feature_flags

logger = logging.getLogger(__name__)

FLAG = "RULINGS_RECORD"
# v79.19.33: rulings as reasoning -- a kept ruling goes to the writer as a source (its principio, PRINCIPIO_CHARS at
# most, and its estremi, under its article), the analysis step may take its rule as an element, and «Pronunce» prints
# the rulings the prose used (the rest under «Altre pronunce»). Default on; off: 79.19.32 as it was.
REASONING_FLAG = "RULINGS_REASONING"
PRINCIPIO_CHARS = 400
SECTIONS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                             "ruling_sections.json")
# v79.19.35 (Flav, the 79.19.33 review): the corpus line from the rulings the section prints -- each court with the span
# of their numbers' years (n. 1234/2025: 2025; never their dates, untraced: PRINT_DATES), corpus_line; before: the fixed
# «Cassazione 2025–2026», printed under 2024 rulings
CORPUS_LEAD = "Corpus giurisprudenziale disponibile"
CORPUS_NONE = "nessuna pronuncia citata"
CORPUS_COURTS = (("Cass.", "Cassazione"), ("Corte cost.", "Corte costituzionale"), ("Cons. Stato", "Consiglio di Stato"))
PASSAGE_LABEL = "passaggio della motivazione"
REGISTRY_TITLE = "REGISTRO DELLE PRONUNCE"
WRITER_RULE = " Cita solo le pronunce del REGISTRO DELLE PRONUNCE, con gli estremi indicati."
PER_ARTICLE = 3
PER_ANSWER = 8
FETCH_PER_ARTICLE = 1000        # citing sections read per article (metadata and abstract only), the Sezioni Unite
                                # first, then the newest (FETCH_QUERY's order): a cap never drops a Sezioni Unite
GRADED_PER_ARTICLE = 6          # rulings per article graded by the linking call: the orientation counts them all,
                                # the top PER_ARTICLE are printed (with 3 graded, an orientation needed all three)
SHORTLIST_MAX = 18

SENTENCES_PER_RULING = 5        # candidate sentences per ruling in the call (16 x 5 x 500 chars: the call's material)
SENTENCE_CHARS = (40, 500)      # a candidate sentence's length, min and max
MIN_ORIENTATION = 3
LINK_TOKENS = 2000
FOR, AGAINST, NEUTRAL = "a favore", "contro", "neutro"

# v79 (E2): the reader never sees «registro» -- «Pronunce sulle norme applicate»
SECTION_TITLES = {"rulings": "**Pronunce sulle norme applicate**", "orientations": "**Orientamenti sui punti controversi**",
                  "landmarks": "**Pronunce di riferimento indicate dal consulente**",
                  "others": "**Altre pronunce**"}           # v79.19.33: the checked rulings the prose did not use
NO_RULINGS_LINE = "Nessuna pronuncia del corpus cita le norme applicate."
# 79.19.40.30 (part 3b): RULINGS_ON_LINES (default false) -- for the lead and each subordinate article, the first
# RULINGS_PER_LINE (default 3) rulings linked to it that hold a quoted passage (build's «on_rule_pool», in the order the
# kept follow) given to the writer even when the check against the case drops them: «sulla norma» (on_rule), the ones
# the check keeps «sul caso» as before. Part 3c: the closing block prints them under ON_RULE_TITLE (my draft, «bozza» in
# docs/copy_review.md). Off: build, the record and the section as in .29
ON_LINES_FLAG = "RULINGS_ON_LINES"
PER_LINE_SETTING = "RULINGS_PER_LINE"
PER_LINE_DEFAULT = 3
# 79.19.40.33 (part 1): RULINGS_LINE_FIXED (default false) -- for each article holding the role «linea» or «subordinata»
# after the line step, every ruling linked to it that passes the rule filters and has a rule-chosen sentence (build's
# «with_sentences»: the read rulings with candidate sentences, the criminal ones on a civil record not naming its
# institution left out) is handed to the writer, whatever the linking call or the check answered; the passage handed
# is its rule-chosen sentences, the order Sezioni Unite first, then the newest date, then the number; at most
# RULINGS_LINE_MAX (default 12) an article. The check's answer is a label only: kept «sul caso» -> on the case, any
# other answer (or none, or a failed call) -> on the norm. Build keeps them in the record («line_pool», every record
# article: the line is not known yet); the writer chooses the line's after the step (opinion_writer.line_fixed_texts)
LINE_FIXED_FLAG = "RULINGS_LINE_FIXED"
LINE_MAX_SETTING = "RULINGS_LINE_MAX"
LINE_MAX_DEFAULT = 12
# 79.19.40.34 (part 1): with RULINGS_LINE_FIXED, per line article the rulings printed under the answer that the
# opinion does not cite (after those it cites, under «Altre pronunce», in the fixed order) -- RULINGS_LINE_PRINT
LINE_PRINT_SETTING = "RULINGS_LINE_PRINT"
LINE_PRINT_DEFAULT = 3
ON_CASE, ON_NORM = "sul caso", "sulla norma"
ON_RULE_TITLE = "**Pronunce sulla norma (principi non riferiti ai fatti del caso)**"
SECTION_TITLES["on_rule"] = ON_RULE_TITLE
PREVALENT = ("orientamento prevalente: elemento {side} ({n} pronunce su {tot}); orientamento minoritario: elemento "
             "{other} ({m} su {tot})")
UNANIMOUS = "orientamento prevalente: elemento {side} ({n} pronunce su {tot})"
TO_VERIFY = "orientamento da verificare"
SIDES = {FOR: "integrato", AGAINST: "non integrato"}

# v78 (the PO's review): a quotable sentence states a rule -- one of these verbs --, holds the graded element's nouns,
# and holds none of the procedural markers (a motivo, the court below, a party's complaint, a reference's «dep.»/«Rv.»)
_RULE_RE = re.compile(r"\b(?:richied\w*|si\s+configura\w*|configura(?:no)?\b|integra(?:no)?\b|(?:non\s+)?occorr\w*|"
                      r"sussist\w*|(?:è|sia|sono|siano|risulta|risultano)\s+(?:necessari|sufficient|richiest|integrat|"
                      r"costituit|esclus|configurabil)\w*|presuppon\w*|si\s+realizza\w*|deve\s+ritenersi|va\s+ritenut\w*|va\s+esclus\w*|"
                      r"(?:è|resta|rimane)\s+esclus\w*|esclud\w*|rientra(?:no)?\b|costituisc\w*|si\s+intend\w*|"
                      r"consist\w*|ricorr(?:e|ono)\b|configurabil\w*|"
                      # v79.7 (item 4): the forms a massima states its rule with, beyond v78's list -- to be checked
                      # against the corpus with scripts/rulings_filters.py (its «rule verb» column)
                      r"(?:è|sono|risulta|risultano)\s+(?:configurabil|ravvisabil|riconducibil|punibil|sussumibil|"
                      r"qualificabil|ascrivibil|imputabil|irrilevant|rilevant|idone|inidone)\w*|"
                      r"(?:deve|devono|va|vanno|può|possono)\s+(?:essere\s+)?(?:ritenut|considerat|qualificat|ricondott|"
                      r"esclus|riconosciut|ravvisat|intes|affermat|negat)\w*|"
                      r"deve(?:no)?\s+(?:escludersi|ravvisarsi|affermarsi|intendersi|qualificarsi|ricondursi|riconoscersi)|"
                      r"si\s+(?:perfeziona|consuma|verifica|ravvisa|configura|ha\s+quando)\w*|"
                      r"(?:è|sia)\s+sufficiente|(?:non\s+)?basta(?:no)?\b|(?:non\s+)?(?:è|sia)\s+necessari\w*|"
                      r"postula(?:no)?\b|implica(?:no)?\b|comporta(?:no)?\b|integrat\w*\s+(?:il|la|i|le)\s+(?:reato|delitto|fattispecie|"
                      r"condotta|elemento)|assum\w*\s+rilie\w*|ha\s+natura\b|ha\s+(?:ad\s+)?oggetto\b|"
                      r"(?:non\s+)?rileva(?:no)?\b|grava\b|incombe\b|spetta(?:no)?\b|(?:è|sono)\s+tenut\w*|"
                      r"rispond(?:e|ono)\s+(?:del|della|dei|delle|a\s+titolo)\b)", re.IGNORECASE)
_PROCEDURAL_RE = re.compile(r"\bmotiv[oi]\s+di\s+ricorso|\b(?:primo|secondo|terzo|quarto|quinto|sesto|unico)\s+motivo\b|"
                            r"\bcorte\s+territoriale\b|\bcorte\s+d['’]\s?appello\b|\bricorrent[ei]\b|\blament\w*|"
                            r"\bsi\s+duol\w*|\bdeduc[eo]\w*|\bdep\.|\brv\.|\baddebito\s+mosso|\b(?:sentenza|ordinanza)\s+"
                            r"impugnata\b|\bil\s+difensore\b|\bricorso\s+per\s+cassazione\b|\b(?:è|era)\s+stat[oa]\s+"
                            r"condannat\w*|\bimputat[oa]\s+(?:del|di)\s+(?:reato|delitto)", re.IGNORECASE)
DEMOTED_SECTIONS = ("7",)       # Sez. 7 (inammissibilità) -- last, with the ordinanze
DEMOTED_ACTS = ("O", "I")

_ITALGIURE_RE = re.compile(r"(snpen|snciv)[@_ ]s(\w)(\w)[@_ ]a((?:19|20)\d{2})[@_ ]n0*(\d+)[@_ ]t([a-z])", re.I)
_DATE_RES = (re.compile(r"((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})"), re.compile(r"(\d{1,2})[/.-](\d{1,2})[/.-]((?:19|20)\d{2})"))
# v79.12.5 (item 9): the other shapes a date_enacted or a ruling's name holds -- «2025/03/12», «2025.03.12»,
# «20250312», «12 marzo 2025» (with «1°») -- read after the two above, the year window the same
_MONTHS = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
           "novembre", "dicembre")
_DATE_MORE_RES = (re.compile(r"(?<!\d)((?:19|20)\d{2})[/.](\d{1,2})[/.](\d{1,2})(?!\d)"),
                  re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)"))
_DATE_WORDS_RE = re.compile(rf"(?<!\d)(\d{{1,2}})\s*[°º]?\s+({'|'.join(_MONTHS)})\s+((?:19|20)\d{{2}})(?!\d)", re.I)
# v79.12.5 (item 9): the ruling's own date in its text -- «Così deciso in Roma, il 12/03/2025» (anywhere: the closing
# formula is the ruling's own; the last one read), or, at the start of a sentence or line only, «Depositata in
# cancelleria il 3 aprile 2025», «Data di deposito: …», «Udienza pubblica del …» -- never any date the text cites
# (review fix: «con ricorso depositato il …», «la sentenza di appello, depositata il …», «all'udienza del …» are dates
# the ruling cites, mid-sentence, and are not read)
_DATE_ANY = (rf"((?:\d{{1,2}}[/.-]\d{{1,2}}[/.-](?:19|20)\d{{2}})|(?:\d{{1,2}}\s*[°º]?\s+(?:{'|'.join(_MONTHS)})\s+"
             r"(?:19|20)\d{2}))")
_OWN_DECIDED_RE = re.compile(r"\bcos[iì]\s+deciso\b[^;\n]{0,80}?" + _DATE_ANY, re.I)
_OWN_HEAD_RE = re.compile(r"(?:^|(?<=[.;:\n])|(?<=[.;:\n]\s)|(?<=[.;:\n]\s\s))\s*"
                          r"(?:depositat[ao]\s+(?:in\s+cancelleria\s*)?(?:oggi\s+|il\s+|in\s+data\s+|:\s*)?|"
                          r"data\s+(?:di\s+|del(?:la)?\s+|dell'\s*)?(?:deposito|pubblicazione|decisione|udienza)\s*:?\s*|"
                          r"udienza\s+(?:pubblica\s+|camerale\s+)?(?:del\s+|:\s*))" + _DATE_ANY, re.I)
_WORD_RE = re.compile(r"[a-zàèéìòù]{4,}", re.I)
_STOP = set("""
alla alle allo anche ancora avere aveva base caso cioè come con contro cosa così dalla dalle dallo degli della delle
dello dell detto dopo dove essere fatto fatti fine hanno infatti invece loro mentre nella nelle nello nonché oltre
ogni ovvero perché però poiché presente prima quale quali quando quanto quella quelle quello questa queste questo
sensi senza sono stata stato stessa stesso sulla sulle sullo tale tali tutti tutto venga viene sentenza ricorso
ricorrente corte appello cassazione giudice motivo motivi articolo codice comma decisione pronuncia impugnata
""".split())

_LINK_SYSTEM = (    # my draft (v78): the linking call -- one per answer, every shortlisted ruling
    "Sei un avvocato italiano. Per ciascuna PRONUNCIA ricevi la norma che cita, gli ELEMENTI di quella norma in "
    "discussione nel caso (ciascuno con il suo id) e alcune FRASI della motivazione, ciascuna con il suo id "
    "([P1.1], [P1.2]…). Per ogni pronuncia indica:\n"
    "- \"frase\": l'id della sola frase che enuncia il principio di diritto su uno degli ELEMENTI (la regola che la "
    "Corte applica a quell'elemento); vuoto se nessuna lo enuncia: il racconto dei fatti del giudizio, dello "
    "svolgimento del processo o delle tesi delle parti non è un principio;\n"
    "- \"elemento\": l'id dell'elemento su cui è quella frase (vuoto senza frase);\n"
    "- \"pertinenza\": 2 se il principio riguarda l'elemento, 1 se riguarda la norma ma non quell'elemento, 0 se "
    "riguarda altro;\n"
    "- \"verso\": rispetto all'integrazione dell'elemento, \"a favore\" se il principio porta a ritenerlo integrato "
    "(ne allarga i presupposti, respinge la lettura che lo nega), \"contro\" se porta a escluderlo (richiede qualcosa "
    "di più, accoglie la lettura che lo nega), \"neutro\" altrimenti.\n"
    "Non inventare frasi: indica solo id ricevuti. Rispondi SOLO con un JSON: {\"P1\": {\"frase\": \"P1.3\", "
    "\"elemento\": \"R2\", \"pertinenza\": 2, \"verso\": \"a favore\"}, …}")


# 79.19.40.46.1 (part 4, PASSAGE_BY_NUMBERS, default off): the ruling's passage chosen by sentence number -- the
# shortlisted rulings' sentences numbered (only «length» and «damaged» still drop one), one call per article, the
# passage the very sentence the reply's P id names. Off: build exactly as on 79.19.40.46.
PASSAGE_FLAG = "PASSAGE_BY_NUMBERS"
PASSAGE_MAX_SETTING = "PASSAGE_SENTENCES_MAX"
PASSAGE_MAX_DEFAULT = 24
PASSAGE_EVENT = "passage_by_numbers"
PASSAGE_CACHED = ("passage", "element_id", "verso", "pertinenza", "passage_perche")     # 79.19.40.46.2 (part 2)
PASSAGE_CHARS_PER_TOKEN = 3         # a conservative estimate of Italian text (chars per token) to size a call
PASSAGE_REPLY_TOKENS = 140          # per ruling: {frase, elemento, perche, pertinenza, verso}
PASSAGE_NUMBER_FILTERS = ("length", "damaged")      # the only sentence filters that still run
PASSAGE_ARTICLE_TEMPLATE = ("ARTICOLO: art. {label}{rubrica}\n{text}\n\nELEMENTI:\n{elements}\n\nDOMANDE DEL CASO:\n"  # «bozza»
                            "{questions}\n\nFATTI DEL CASO:\n{facts}")
PASSAGE_RULING_TEMPLATE = "PRONUNCIA [D{k}] — {estremi}\n{sentences}"                                  # «bozza»
PASSAGE_NONE = {"elements": "  (nessuno)", "questions": "  (nessuna)", "facts": "  (nessuno)",          # «bozza»
                "sentences": "  (nessuna frase)"}
PASSAGE_SYSTEM = (                                                                                       # «bozza»
    "Sei un avvocato italiano. Ricevi un articolo di legge (con il suo testo e i suoi ELEMENTI, ciascuno con il suo "
    "id), le DOMANDE e i FATTI del caso, e alcune PRONUNCE che citano l'articolo (ciascuna con il suo id, D1, D2, …), "
    "con le frasi della motivazione numerate P1, P2, ….\n"
    "Per ogni pronuncia indica la sola frase in cui la Corte stessa enuncia la regola o il principio su questo "
    "articolo che riguarda le domande del caso. Non è mai il principio: il racconto dei fatti del giudizio di quella "
    "pronuncia, la tesi di una parte o un motivo di ricorso, la sola citazione del testo dell'articolo. Se la "
    "pronuncia non ne contiene nessuna, rispondi null.\n"
    "Per ogni pronuncia rispondi con:\n"
    "- \"frase\": l'id della frase (P1, P2, …) di quella pronuncia, oppure null;\n"
    "- \"elemento\": l'id dell'elemento su cui è il principio, oppure null;\n"
    "- \"perche\": una frase, con parole tue;\n"
    "- \"pertinenza\": 2 se il principio riguarda l'elemento, 1 se riguarda la norma ma non quell'elemento, 0 se "
    "riguarda altro;\n"
    "- \"verso\": rispetto all'integrazione dell'elemento, \"a favore\" se il principio porta a ritenerlo integrato "
    "(ne allarga i presupposti, respinge la lettura che lo nega), \"contro\" se porta a escluderlo (richiede qualcosa "
    "di più, accoglie la lettura che lo nega), \"neutro\" altrimenti.\n"
    "Usa solo gli id che ricevi; non copiare il testo delle frasi. Rispondi solo con un oggetto JSON: "
    "{\"D1\": {\"frase\": \"P3\", \"elemento\": \"R2\", \"perche\": \"…\", \"pertinenza\": 2, "
    "\"verso\": \"a favore\"}, …}")


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


def passage_by_numbers() -> bool:
    """79.19.40.46.1 (part 4): PASSAGE_BY_NUMBERS, default false."""
    return feature_flags.enabled(PASSAGE_FLAG)


def passage_sentences_max() -> int:
    """79.19.40.46.1 (part 4): PASSAGE_SENTENCES_MAX (default 24); not a number, 0 or below: 24."""
    raw = os.getenv(PASSAGE_MAX_SETTING)
    if raw is None or not str(raw).strip():
        return PASSAGE_MAX_DEFAULT
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", PASSAGE_MAX_SETTING, raw, PASSAGE_MAX_DEFAULT)
        return PASSAGE_MAX_DEFAULT
    return n if n > 0 else PASSAGE_MAX_DEFAULT


def passage_budget_tokens() -> int:
    """The context a passage call may fill (context_budget.budget(): the served window less its headroom)."""
    from . import context_budget
    return context_budget.budget()


# 79.19.40.77 (part 2, RULINGS_PASSAGE_BY_MODEL, default off): a shortlisted ruling the sentence filters leave with no
# candidate sentence is not sent bare to the linking call -- its sentences numbered as PASSAGE_BY_NUMBERS numbers them
# (only «length» and «damaged» drop one), at most RULINGS_RESCUE_SENTENCES, go to the call as its candidates, and the
# passage the call picks is not re-filtered by the patterns (quotable); the call's material kept inside the context.
# (part 4, RULINGS_LOG_WHOLE, default off): the rulings' events printed whole, and each article's funnel by channel.
MODEL_FLAG = "RULINGS_PASSAGE_BY_MODEL"
RESCUE_SETTING = "RULINGS_RESCUE_SENTENCES"
RESCUE_DEFAULT = 8
RESCUE_EVENT = "rulings_rescued"
LOG_FLAG = "RULINGS_LOG_WHOLE"
CHANNEL_ARTICLE = "article"         # a ruling found by citing the article (build); rulings_by_issue's «issue»


def passage_by_model() -> bool:
    """79.19.40.77 (part 2): RULINGS_PASSAGE_BY_MODEL, default false."""
    return feature_flags.enabled(MODEL_FLAG)


def log_whole() -> bool:
    """79.19.40.77 (part 4): RULINGS_LOG_WHOLE, default false."""
    return feature_flags.enabled(LOG_FLAG)


def rescue_n() -> int:
    """79.19.40.77 (part 2): RULINGS_RESCUE_SENTENCES (default 8); not a number, 0 or below: 8."""
    raw = os.getenv(RESCUE_SETTING)
    try:
        n = int(str(raw).strip()) if raw is not None and str(raw).strip() else RESCUE_DEFAULT
    except ValueError:
        logger.warning("%s=%r is not a number: %d", RESCUE_SETTING, raw, RESCUE_DEFAULT)
        return RESCUE_DEFAULT
    return n if n > 0 else RESCUE_DEFAULT


def rescue(short: List[Dict[str, Any]], body: Dict[str, str], case: str = "") -> Dict[str, Any]:
    """79.19.40.77 (part 2): each shortlisted ruling with no candidate sentence given its numbered sentences
    (numbered_sentences, at most rescue_n()) as candidates, marked «rescued»; then, while the linking call's material
    (link_material, the system and the reply's tokens with it) passes the context (passage_budget_tokens), the last
    sentence of the rescued ruling holding the most taken off. The log: {rulings, sentences, chars, tokens, trimmed,
    budget, by_article}."""
    out: Dict[str, Any] = {"rulings": 0, "sentences": 0, "chars": 0, "tokens": 0, "trimmed": 0, "by_article": {}}
    saved = [r for r in short if not r.get("candidates")]
    for r in saved:
        got = numbered_sentences(" ".join(body.get(x) or "" for x in r.get("sections") or []), r["article"], None,
                                 rescue_n())
        if got:
            r["candidates"], r["rescued"] = got, True
    rescued = [r for r in saved if r.get("rescued")]
    budget = passage_budget_tokens() - LINK_TOKENS - _tokens(len(_LINK_SYSTEM))
    while rescued and _tokens(len(link_material(short, case))) > budget:
        r = max(rescued, key=lambda x: len(x["candidates"]))
        if not r["candidates"]:
            break
        r["candidates"].pop()
        out["trimmed"] += 1
    for r in rescued:
        if not r["candidates"]:
            r.pop("rescued", None)
    rescued = [r for r in rescued if r.get("rescued")]
    out["rulings"] = len(rescued)
    out["sentences"] = sum(len(r["candidates"]) for r in rescued)
    out["chars"] = sum(len(f"  [P00.0] {x}\n") for r in rescued for x in r["candidates"])
    out["tokens"] = _tokens(out["chars"])
    out["budget"] = budget
    for r in rescued:
        a = out["by_article"].setdefault(r["article"], {"rulings": 0, "sentences": 0})
        a["rulings"] += 1
        a["sentences"] += len(r["candidates"])
    return out


def on_lines() -> bool:
    """79.19.40.30 (part 3b): RULINGS_ON_LINES, default false."""
    return feature_flags.enabled(ON_LINES_FLAG)


def line_fixed() -> bool:
    """79.19.40.33 (part 1): RULINGS_LINE_FIXED, default false."""
    return feature_flags.enabled(LINE_FIXED_FLAG)


def line_max() -> int:
    """79.19.40.33 (part 1): RULINGS_LINE_MAX (default 12); not a number, 0 or below: 12."""
    raw = os.getenv(LINE_MAX_SETTING)
    if raw is None or not str(raw).strip():
        return LINE_MAX_DEFAULT
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", LINE_MAX_SETTING, raw, LINE_MAX_DEFAULT)
        return LINE_MAX_DEFAULT
    return n if n > 0 else LINE_MAX_DEFAULT


def line_print_n() -> int:
    """79.19.40.34 (part 1): RULINGS_LINE_PRINT (default 3); not a number or below 0: 3; 0: none uncited printed."""
    raw = os.getenv(LINE_PRINT_SETTING)
    if raw is None or not str(raw).strip():
        return LINE_PRINT_DEFAULT
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", LINE_PRINT_SETTING, raw, LINE_PRINT_DEFAULT)
        return LINE_PRINT_DEFAULT
    return n if n >= 0 else LINE_PRINT_DEFAULT


def line_passage(e: Dict[str, Any]) -> str:
    """79.19.40.34 (part 1): a fixed ruling's passage as the writer gets it and the answer prints it -- its rule-chosen
    sentence (no stamp, no party's name: printed), at most PRINCIPIO_CHARS (principio). 79.19.40.35 (part 6): a ruling
    given on an article another one replaced opens with SUCCESSION_LINE."""
    text = principio(printed(e.get("sentence") or ""))
    succ = e.get("succession") if isinstance(e.get("succession"), dict) else None
    return f"{SUCCESSION_LINE.format(old=succ['old'], new=succ['new'])} {text}" if succ else text


# --- 79.19.40.35 (part 6, RULINGS_SUCCESSION, default false; with RULINGS_LINE_FIXED) ---------------------------------
# A line article of a recent law had no linked ruling (found 0): the rulings on the same rule cite the article of the
# law it replaced. data/article_succession.json {old: {article, law}, new: {article, law}, status} -- shipped with no
# rows, rows supplied separately, drafts until approved (a draft row is used, logged as such). On: build reads the old
# article's linked rulings (FETCH_BY_NAME_QUERY: its law's Document by name) through the same rule filters and the same
# sentence choice as the article's own, and adds those with a rule-chosen sentence to its «line_pool» after its own
# (line_fixed_set: the article's own in the fixed order, then the old article's in the fixed order); each carries
# «succession» {old, new, status}, and where it is handed to the writer or printed its passage opens with
# SUCCESSION_LINE («bozza»). Logged rulings_succession per article {article, old, own, added, status}.
SUCCESSION_FLAG = "RULINGS_SUCCESSION"
SUCCESSION_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                               "article_succession.json")
SUCCESSION_EVENT = "rulings_succession"
SUCCESSION_LINE = "(Pronuncia resa sull'art. {old}, la cui disciplina è ora nell'art. {new}.)"
FETCH_BY_NAME_QUERY = (
    "MATCH (law:Document) WHERE law.name = $law OR law.name STARTS WITH $law + ' ' "
    "MATCH (law)-[:CONTAINS]->(t:Section) "
    "WHERE t.name = $num OR t.name = $num + '.0.0' OR t.name STARTS WITH $num + '.' "
    "MATCH (rs:Section)-[:CITES]->(t) MATCH (d:Document)-[:CONTAINS]->(rs) WHERE d.document_type = 'interpretation' "
    "RETURN d.id AS ruling, d.file_name AS file_name, d.name AS name, d.document_number AS document_number, "
    "toString(d.date_enacted) AS date_enacted, d.cites_linked_at IS NOT NULL AS linked, rs.id AS section, "
    "rs.abstract AS abstract ORDER BY coalesce(d.file_name, '') =~ $su DESC, coalesce(toString(d.date_enacted), '') DESC "
    "LIMIT $limit")


def succession_on() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(SUCCESSION_FLAG, False)


def successions() -> List[Dict[str, Any]]:
    """The rows of data/article_succession.json ([] when missing or unreadable, logged)."""
    try:
        with open(SUCCESSION_FILE, encoding="utf-8") as f:
            rows = json.load(f).get("rows") or []
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("rulings: %s not read: %s", SUCCESSION_FILE, exc)
        return []
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("old"), dict) and isinstance(r.get("new"), dict)
            and r["old"].get("article") and r["old"].get("law") and r["new"].get("article") and r["new"].get("law")]


def side_label(side: Dict[str, Any]) -> str:
    return f"{side['article']} {side['law']}"


def succession_of(label: str, rows: Optional[Sequence[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """The row whose «new» is the article (compared as the distinction notes compare articles: number and the law's
    identity); None."""
    from .distinction_notes import identity
    want = identity(label)
    return next((r for r in (successions() if rows is None else rows) if identity(side_label(r["new"])) == want), None)


def law_document(side: Dict[str, Any]) -> str:
    """The name of the Document the old article's law is read by: a code's (defensive_generation._CODE_PREFIXES), else
    the law's first archive name (distinction_notes.fetch_form), else the law as written."""
    from .defensive_generation import _CODE_PREFIXES
    law = " ".join(str(side.get("law") or "").split())
    code = next((name for sigla, name in _CODE_PREFIXES.items() if law.lower().replace(" ", "") == sigla), "")
    if code:
        return code
    from .distinction_notes import fetch_form
    got = fetch_form(side_label(side))
    number = str(side.get("article") or "")
    return got[len(number):].strip() if got.startswith(number + " ") else law


def fetch_old(session, side: Dict[str, Any], limit: int = FETCH_PER_ARTICLE) -> Dict[str, Dict[str, Any]]:
    rows = session.run(tied(FETCH_BY_NAME_QUERY), law=law_document(side), num=str(side["article"]), limit=limit,
                       su=su_pattern()).data()
    return group(rows)


def succession_entries(session, label: str, row: Dict[str, Any], rubrica: str, elements: Sequence[Dict[str, Any]],
                       article_text: str, own_ids: Iterable[str], counts: Dict[str, int]) -> List[Dict[str, Any]]:
    """The old article's rulings past the same filters as the article's own (linked, estremi parsed, on the article's
    rubrica, a penal ruling on a civil article only naming its institution) with a rule-chosen sentence, as fixed
    entries marked «succession»; none already the article's own."""
    found = fetch_old(session, row["old"])
    cands = []
    for g in found.values():
        p = parse_estremi(g["file_name"]) if g["linked"] else None
        if p is None or not on_rubrica(g["abstract"], rubrica) or str(g["id"]) in set(own_ids):
            continue
        when = dated(g, p)
        cands.append({"id": g["id"], "article": label, "estremi": render_estremi(p, when), "su": sezioni_unite(p),
                      "date": when, "score": overlap(g["abstract"], elements), "sections": g["sections"],
                      "elements": elements, "parsed": p})
    head = sorted(cands, key=_order_key)[:PRESELECT_PER_ARTICLE]
    body = texts(session, [x for r in head for x in r["sections"]])
    civil = civil_label(label)
    out = []
    mark = {"old": side_label(row["old"]), "new": label, "status": str(row.get("status") or "draft")}
    for r in head:
        if r.get("date") is None:
            when = own_date(" ".join(body.get(x) or "" for x in r["sections"]), r["parsed"]["year"])
            if when:
                r["date"], r["estremi"] = when, render_estremi(r["parsed"], when)
        r["candidates"] = candidate_sentences(" ".join(body.get(x) or "" for x in r["sections"]), elements, label,
                                              counts, article_text)
        if civil and penal_ruling(r):
            r["candidates"] = [x for x in r["candidates"] if names_institution(x, rubrica)]
        if r["candidates"]:
            out.append({**fixed_entry(r), "succession": dict(mark)})
    return out


def line_printed(record: Dict[str, Any], sets: Dict[str, Dict[str, Any]], text: str, used: Sequence[str],
                 same: Callable[[str, str], bool], n: Optional[int] = None
                 ) -> Tuple[Dict[str, Any], List[str], Dict[str, Dict[str, List[Any]]]]:
    """79.19.40.34 (part 1): the rulings section's record with the line's articles' rulings as RULINGS_LINE_FIXED
    prints them -- (the record, used, {article: {printed, not_printed, cited}}). For each line article (sets: the
    writer's «line_fixed», «given» what reached the writer) the rulings the text cites (cites_ruling) first, under the
    first title (their estremi added to used), then at most n (RULINGS_LINE_PRINT) of the others in the fixed order,
    under «Altre pronunce»; the rest not printed. Each with its passage as handed (line_passage), never the model's
    quote. The record's own kept rulings on those articles are not printed (the set holds the rulings the writer had);
    the other articles' as before."""
    n = line_print_n() if n is None else n
    labels = list(sets)
    kept = [r for r in record.get("kept") or [] if not any(same(str(r.get("article") or ""), x) for x in labels)]
    cited_rows: List[Dict[str, Any]] = []
    other_rows: List[Dict[str, Any]] = []
    log: Dict[str, Dict[str, List[Any]]] = {}
    for label, x in sets.items():
        given = x.get("given", x["handed"])
        cited = [e for e in given if text and cites_ruling(text, e["estremi"])]
        rest = [e for e in given if e not in cited]
        row = lambda e: {"id": e["id"], "article": e.get("article") or label, "estremi": e["estremi"],   # noqa: E731
                         "passage": line_passage(e), "line": True}
        cited_rows += [row(e) for e in cited]
        other_rows += [row(e) for e in rest[:n]]
        log[label] = {"cited": [e["id"] for e in cited], "printed": [e["id"] for e in cited + rest[:n]],
                      "not_printed": [e["id"] for e in rest[n:]]}
    used = list(dict.fromkeys(list(used or []) + [r["estremi"] for r in cited_rows]))
    return {**record, "kept": cited_rows + kept + other_rows}, used, log


def fixed_entry(r: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.33 (part 1): a ruling of the fixed set as build reads it before any model call -- its id, article,
    estremi, Sezioni Unite, date (ISO), number, and «sentence»: its rule-chosen sentences (candidate_sentences, in the
    text's order) joined."""
    when = r.get("date")
    return {"id": r.get("id"), "article": r.get("article"), "estremi": r.get("estremi"), "su": bool(r.get("su")),
            "date": when.isoformat() if hasattr(when, "isoformat") else (str(when) if when else None),
            "number": int(((r.get("parsed") or {}).get("number")) or 0),
            "sentence": " ".join(str(x).strip() for x in r.get("candidates") or [] if str(x).strip()),
            "in_map": bool(r.get("in_map"))}


def fixed_order(e: Dict[str, Any]) -> Tuple:
    """79.19.40.33 (part 1): Sezioni Unite first, then the newest date (none last), then the ruling's number, then its
    id -- no model output."""
    try:
        day = date.fromisoformat(str(e.get("date"))[:10]).toordinal() if e.get("date") else 0
    except ValueError:
        day = 0
    return (0 if e.get("su") else 1, 0 if day else 1, -day, int(e.get("number") or 0), str(e.get("id") or ""))


def line_fixed_set(record: Optional[Dict[str, Any]], label: str, same: Callable[[str, str], bool],
                   cap: Optional[int] = None) -> Dict[str, Any]:
    """79.19.40.33 (part 1): one line article's fixed set -- {"handed": [entries in order, each with «heading» (ON_CASE
    when the check kept it «sul caso», with its «frase»; else ON_NORM)], "cut": [ids past the cap], "set_sig": a short
    hash of the ordered list (ids and sentences)}; the record's «line_pool» for the article (matched by same)."""
    pool = next((v for k, v in ((record or {}).get("line_pool") or {}).items() if same(k, label)), [])
    ordered = sorted([dict(e) for e in pool if e.get("sentence")],          # .35 (part 6): the old article's last
                     key=lambda e: (bool(e.get("succession")),) + fixed_order(e))
    n = line_max() if cap is None else cap
    kept = {(r.get("id"), r.get("article")): r for r in (record or {}).get("kept") or []}
    handed = []
    for e in ordered[:n]:
        hit = kept.get((e.get("id"), e.get("article")))
        handed.append({**e, "heading": ON_CASE if hit else ON_NORM, "frase": (hit or {}).get("frase") or ""})
    return {"handed": handed, "cut": [e["id"] for e in ordered[n:]], "set_sig": set_sig(ordered[:n])}


def set_sig(entries: Sequence[Dict[str, Any]]) -> str:
    """79.19.40.33 (part 1): the short hash of an ordered fixed list (ids and sentences)."""
    import hashlib
    return hashlib.sha1("\n".join(f"{e['id']}\t{e['sentence']}" for e in entries).encode("utf-8")).hexdigest()[:12]


def per_line() -> int:
    """79.19.40.30 (part 3b): RULINGS_PER_LINE (default 3); not a number: 3; 0 or less: none."""
    raw = os.getenv(PER_LINE_SETTING)
    if raw is None or not str(raw).strip():
        return PER_LINE_DEFAULT
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        logger.warning("%s=%r is not a number: %d", PER_LINE_SETTING, raw, PER_LINE_DEFAULT)
        return PER_LINE_DEFAULT


def reasoning() -> bool:
    """v79.19.33: RULINGS_REASONING, default true."""
    return feature_flags.enabled(REASONING_FLAG, default=True)


def _log(event: str, data: Any, duration_ms: Optional[float] = None) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data, duration_ms)
    except Exception:           # logging never fails an answer
        logger.debug("rulings: %s not logged", event, exc_info=True)


def _plain(text: Any) -> str:
    return " ".join(str(text or "").split())


# --- 2. the estremi, from the file name ------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def sections_map() -> Dict[str, Any]:
    try:
        with open(SECTIONS_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("rulings: %s unreadable (%s): no chamber in the estremi", SECTIONS_FILE, exc)
        return {"codes": {}, "sezioni_unite": [], "confirmed": False}


def parse_estremi(file_name: str) -> Optional[Dict[str, Any]]:
    """The Italgiure code of a file name -- «snpen@s10@a2025@n00001@tS.clean.pdf», «snciv_sU0_a2026_n12726_tD» -- as
    {archive penale|civile, section «10», year, number (int), act «S»}; None when the name holds none."""
    m = _ITALGIURE_RE.search(str(file_name or ""))
    if not m:
        return None
    archive, sec, sub, year, number, act = m.groups()
    return {"archive": "penale" if archive.lower() == "snpen" else "civile", "section": (sec + sub).upper(),
            "year": year, "number": int(number), "act": act.upper()}


def chamber(p: Dict[str, Any]) -> str:
    """«Sez. Un.», «Sez. 3», «Sez. 6-1»; "" for a code data/ruling_sections.json does not map."""
    code, sub = p["section"][:1], p["section"][1:]
    name = (sections_map().get("codes") or {}).get(code)
    if not name:
        return ""
    return f"{name}-{sub}" if sub and sub != "0" else name


def sezioni_unite(p: Optional[Dict[str, Any]]) -> bool:
    return bool(p) and p["section"][:1] in set(sections_map().get("sezioni_unite") or [])


def ruling_date(value: Any, year: str = "") -> Optional[date]:
    """date_enacted as a date when it reads as one (ISO, or dd/mm/yyyy) within a year of the number's; else None.
    v79.12.5 (item 9): also «2025/03/12», «2025.03.12», «20250312» and «12 marzo 2025»; a value already a date is
    itself."""
    if isinstance(value, date):
        return value if not year or abs(value.year - int(year)) <= 1 else None
    text = str(value or "")
    shapes = [(rx, "ymd" if i == 0 else "dmy") for i, rx in enumerate(_DATE_RES)] + \
        [(rx, "ymd") for rx in _DATE_MORE_RES] + [(_DATE_WORDS_RE, "words")]
    for rx, how in shapes:
        m = rx.search(text)
        if not m:
            continue
        if how == "ymd":
            y, mo, d = m.group(1), m.group(2), m.group(3)
        elif how == "dmy":
            y, mo, d = m.group(3), m.group(2), m.group(1)
        else:
            y, mo, d = m.group(3), str(_MONTHS.index(m.group(2).lower()) + 1), m.group(1)
        try:
            found = date(int(y), int(mo), int(d))
        except ValueError:
            return None
        if year and abs(found.year - int(year)) > 1:
            return None
        return found
    return None


def own_date(text: Any, year: str = "") -> Optional[date]:
    """v79.12.5 (item 9): the ruling's own date in its text («Così deciso … il 12/03/2025», «Depositata in cancelleria
    il 3 aprile 2025», «Data di deposito: …», «Udienza del …»), within a year of its number's (ruling_date); None when
    the text states none -- a date it merely cites is never read. Review fix: «così deciso» first (the last one
    read), then a deposit, decision or hearing date only where it opens a sentence or line."""
    text = str(text or "")
    for rx, order in ((_OWN_DECIDED_RE, -1), (_OWN_HEAD_RE, 1)):
        for m in list(rx.finditer(text))[::order]:
            found = ruling_date(m.group(1), year)
            if found:
                return found
    return None


def dated(g: Dict[str, Any], p: Dict[str, Any], text: str = "") -> Optional[date]:
    """v79.12.5 (item 9): a ruling's date -- its date_enacted (ruling_date), else a date in its document's name, else
    its own date in the text read (own_date); None («data n.d.») when none of them holds one within a year of its
    number's."""
    return ruling_date(g.get("date_enacted"), p["year"]) or ruling_date(g.get("name"), p["year"]) or \
        (own_date(text, p["year"]) if text else None)


def render_estremi(p: Dict[str, Any], date_enacted: Any = None) -> str:
    """«Cass. pen., Sez. Un., n. 12345/2025 (12.03.2025)», «Cass. civ., Sez. 3, n. 678/2026 (data n.d.)». v79.12.5:
    date_enacted may be the date itself (dated)."""
    court = "Cass. pen." if p["archive"] == "penale" else "Cass. civ."
    room = chamber(p)
    when = ruling_date(date_enacted, p["year"])
    return (f"{court}, " + (f"{room}, " if room else "") + f"n. {p['number']}/{p['year']} "
            + (f"({when.day:02d}.{when.month:02d}.{when.year})" if when else "(data n.d.)"))


# v79.12.5 (item 9): a ruling's estremi as printed («Cass. pen., Sez. 2, n. 7/2025 (12.03.2025)», «… (data n.d.)»);
# v79.19.35 (row 141): with no date too («Cass. pen., Sez. 2, n. 7/2025», PRINT_DATES off)
_ESTREMI_RE = re.compile(r"Cass\.\s+(?:pen|civ)\.,\s+(?:[^,\n]{1,20},\s+)?n\.\s+\d+/(?:19|20)\d{2}(?:\s+"
                         r"\((?:\d{2}\.\d{2}\.\d{4}|data n\.d\.)\))?")
# v79.19.35 (row 141, the 79.19.33 review): no ruling's date is printed (the rulings section, the writer's sources, the
# orientations) until the impossible dates' source is traced. The date is the graph's Document.date_enacted
# (FETCH_QUERY; dated: else a date in its name, else its own text), filled at ingest from the metadata call's free
# «issue_date» or a date in the display name; 25 penal rulings in the recall outputs of 2 Dec carry a date after the
# day or a hearing day and month with the number's year, no civil one. The record keeps the date (its «date»).
PRINT_DATES = False
_PRINTED_DATE_RE = re.compile(r"\s*\((?:\d{2}\.\d{2}\.\d{4}|data n\.d\.)\)")


def undated(estremi: str) -> str:
    """v79.19.35 (row 141): the estremi as printed -- without their date («(12.03.2025)», «(data n.d.)») while
    PRINT_DATES is off."""
    return str(estremi or "") if PRINT_DATES else _PRINTED_DATE_RE.sub("", str(estremi or ""))


def estremi_printed(text: str) -> List[str]:
    """v79.12.5 (item 9): every ruling's estremi printed in the text (render_estremi's form), in order."""
    return [m.group(0) for m in _ESTREMI_RE.finditer(text or "")]


# --- 3. ranking ------------------------------------------------------------------------------------------------------------

def stems(text: str) -> set:
    return {w.lower()[:6] for w in _WORD_RE.findall(text or "") if w.lower() not in _STOP}


def overlap(text: str, elements: Sequence[Dict[str, Any]]) -> int:
    return len(stems(text) & set().union(*[stems(e.get("text") or "") for e in elements])) if elements else 0


def demoted(p: Optional[Dict[str, Any]]) -> bool:
    """v78: a Sez. 7 ruling or an ordinanza -- ranked after every other."""
    return bool(p) and (p["section"][:1] in DEMOTED_SECTIONS or p["act"] in DEMOTED_ACTS)


def _order_key(r: Dict[str, Any]) -> Tuple:
    when = r.get("date")
    return (0 if r.get("in_map") else 1,              # 79.19.40.7 (item 3): in the case's similarity map, first
            0 if r.get("su") else 1, 1 if demoted(r.get("parsed")) else 0, -(r.get("score") or 0),
            -(when.toordinal() if when else 0), r["id"])


def rubrica_stems(rubrica: str) -> set:
    return stems(rubrica)


HEAD_STEM_CHARS = 8
_RUBRICA_SKIP = _STOP | {"azione", "azioni",         # v79.8: «Azione di reintegrazione» -> «reintegr-»
                         "altri", "altre", "altro", "casi", "caso", "disposizioni", "disposizione", "norme", "norma",
                         "fatto", "fatti", "delitto", "delitti", "reato", "reati", "particolari", "speciali", "generali"}


def head_stem(rubrica: str) -> str:
    """v79.7 (item 4): the rubrica's head noun as a stem -- its first content word without its inflection (the final
    vowels), at most HEAD_STEM_CHARS letters: «Lesione personale» -> «lesion», «Maltrattamenti contro familiari e
    conviventi» -> «maltratt», «Furto» -> «furt»; "" for a rubrica with none."""
    for w in re.findall(r"[a-zàèéìòù]{4,}", (rubrica or "").lower()):
        if w in _RUBRICA_SKIP:
            continue
        return re.sub(r"[aeiouàèéìòù]+$", "", w)[:HEAD_STEM_CHARS]
    return ""


def on_rubrica(abstract: str, rubrica: str) -> bool:
    """v78: the citing section's abstract is on the article. v79.7 (item 4): one noun by stem -- the rubrica's head
    noun (head_stem: «lesion-», «maltratt-», «furt-») begins a word of the abstract; v78 asked for every rubrica noun
    verbatim («lesione» and «personale»), and «maltrattamenti in famiglia» never matched «familiari». An article with
    no rubrica: True."""
    head = head_stem(rubrica)
    if len(head) < 3:
        return True
    return any(w.startswith(head) for w in re.findall(r"[a-zàèéìòù]{3,}", (abstract or "").lower()))


# v79.7 (item 4): nouns every offence's element may hold -- shared alone, they make no passage the element's («il
# profitto» of 648 c.p. and «i proventi dell'evasione fiscale» share one, and say nothing of each other)
GENERIC_ELEMENT_NOUNS = {"profi", "delit", "reato", "reati", "danno", "danni", "perso", "cosa", "cose", "condo", "sogge",
                         "agent", "autor", "altri", "norma", "legge", "pena", "event", "azion", "omiss", "benef",
                         "vanta", "utili", "denar", "somma", "bene", "beni", "propr", "terzo", "terzi"}


def element_noun_hit(sentence: str, element: Dict[str, Any]) -> bool:
    """v78: the sentence holds the element's nouns (issue_records.element_nouns: one of one or two, two of more).
    v79.7 (item 4): at least one of those it shares is the element's own -- not a noun any offence holds
    (GENERIC_ELEMENT_NOUNS): an element of generic nouns only is graded on no passage."""
    from . import issue_records
    own = issue_records.element_nouns(element.get("text") or "")
    if not own:
        return False
    shared = own & issue_records.element_nouns(sentence)
    return len(shared) >= (1 if len(own) <= 2 else 2) and bool(shared - GENERIC_ELEMENT_NOUNS)


FILTERS = ("rubrica", "rank_demoted", "shortlist_cut", "length", "mid_reference", "rule_verb", "procedural",
           "element_nouns", "penal_on_civil", "no_principle", "off_element", "unrelated",    # v79.7 (item 4); v79.8
           "off_institution",                                                               # v79.14.1 (item 8)
           "party_argument", "conditional", "damaged", "article_sentence", "bracket_cut",    # v79.19.35 (row 139)
           "quotation")                                                                     # v79.19.35.2 (row 151)
PRESELECT_PER_ARTICLE = 30      # v79.8: the rulings per article whose text is read before the shortlist
_INSTITUTION_SKIP = {"azione", "azioni", "diritto", "diritti", "danno", "danni", "responsabilità", "obbligo", "obblighi",
                     "effetti", "contenuto", "nozione", "disposizioni"}


def civil_label(label: str) -> bool:
    return str(label or "").rstrip().endswith(" c.c.")


def penal_ruling(r: Dict[str, Any]) -> bool:
    """A criminal ruling -- its estremi's archive («snpen»), else its rendered estremi («Cass. pen.»)."""
    return (r.get("parsed") or {}).get("archive") == "penale" or str(r.get("estremi") or "").startswith("Cass. pen.")


def names_institution(sentence: str, rubrica: str) -> bool:
    """v79.8: the sentence names the article's institution -- a word beginning with a stem of the rubrica's own nouns
    (its generic ones aside: «Azione di reintegrazione» -> «reintegr-»)."""
    stems_ = {re.sub(r"[aeiouàèéìòù]+$", "", w)[:HEAD_STEM_CHARS] for w in re.findall(r"[a-zàèéìòù]{4,}", (rubrica or "").lower())
              if w not in _RUBRICA_SKIP and w not in _INSTITUTION_SKIP}
    stems_ = {x for x in stems_ if len(x) >= 4}
    words = re.findall(r"[a-zàèéìòù]{4,}", (sentence or "").lower())
    return bool(stems_) and any(w.startswith(x) for x in stems_ for w in words)


# --- v79.14.1 (item 8): §5's relevance -- a quoted passage names the record's institution ----------------------------------
RELEVANCE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                              "ruling_relevance.json")


@lru_cache(maxsize=1)
def relevance_table() -> Dict[str, Any]:
    """data/ruling_relevance.json -- {rubrica_stems_min, generic_stems, aliases: {label: [stem]}}; the defaults when
    unreadable."""
    try:
        with open(RELEVANCE_FILE, encoding="utf-8") as f:
            got = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("rulings: %s unreadable (%s) -- no aliases", RELEVANCE_FILE, exc)
        got = {}
    aliases = {str(k): [str(x).lower() for x in v or []] for k, v in (got.get("aliases") or {}).items()
               if not str(k).startswith("_")}
    return {"rubrica_stems_min": int(got.get("rubrica_stems_min") or 2), "aliases": aliases,
            "generic": [str(x).lower() for x in got.get("generic_stems") or []]}


# an elided article or preposition («dall'incapace», «dell'esercizio») is no content noun
_ELIDED = {"dall", "dell", "nell", "sull", "all", "coll", "quell", "quest", "dalla", "della", "nella", "sulla"}


def relevance_stem(word: str) -> str:
    """v79.14.1 (item 8, review): a word's root for §5's relevance -- without its inflection (the final vowels) and its
    «-zione / -sione / -mento» suffix, at most HEAD_STEM_CHARS letters: «estorsione» -> «estors», «diffamazione» ->
    «diffama», «appropriazione» -> «appropri», «committenti» -> «committe»; a passage's «estorsiva», «diffamatoria»,
    «committente» begin with it."""
    w = re.sub(r"[aeiouàèéìòù]+$", "", (word or "").lower())
    for suffix, keep in (("zion", ""), ("sion", "s"), ("ment", "")):
        if w.endswith(suffix) and len(w) - len(suffix) + len(keep) >= 5:
            w = w[:-len(suffix)] + keep
            break
    return w[:HEAD_STEM_CHARS]


def institution_stems(rubrica: str) -> List[str]:
    """The rubrica's content nouns as roots (relevance_stem), in its order -- its generic words, its elided articles
    and a root inside another aside (four letters at least): the first is the institution's name («Appropriazione
    indebita» -> [«appropri», «indebit»]); data/ruling_relevance.json «generic_stems» are kept out by
    relevance_stems."""
    out: List[str] = []
    for w in re.findall(r"[a-zàèéìòù]{4,}", (rubrica or "").lower()):
        if w in _RUBRICA_SKIP or w in _INSTITUTION_SKIP or w in _ELIDED:
            continue
        stem = relevance_stem(w)
        if len(stem) < 4 or any(stem.startswith(x) or x.startswith(stem) for x in out):
            continue                # «immobili … immobiliari»: one root, never two
        out.append(stem)
    return out


def relevance_stems(rubrica: str) -> List[str]:
    """institution_stems without data/ruling_relevance.json «generic_stems» -- the roots that name the institution
    («Responsabilità per l'esercizio di attività pericolose» -> [«pericolo»]; «Danno cagionato da cosa in custodia»
    -> [«custodi»]; «Usucapione dei beni immobili e dei diritti reali immobiliari» -> [«usucapio»])."""
    generic = relevance_table()["generic"]
    return [x for x in institution_stems(rubrica) if not any(x.startswith(g) or g.startswith(x) for g in generic)]


def _cites_number(passage: str, label: str) -> bool:
    num = str(label or "").strip().split(" ")[0]
    m = re.match(r"^(\d+)(?:-([a-z]+))?$", num)
    if not m:
        return False
    n = re.escape(m.group(1)) + (rf"(?:\s*-\s*|\s+|){re.escape(m.group(2))}" if m.group(2) else "")
    return bool(re.search(rf"\bart(?:icol[oi]|t)?\.?\s*{n}(?![\w-])|(?<![\w/.-]){n}\s*(?:c\.\s?[pc]\.|cod\.|del\s+codice)",
                          passage or "", re.IGNORECASE))


def names_article(passage: str, label: str) -> bool:
    """v79.19.35 (row 140): the passage names the article by its number («art. 646», «646 c.p.»)."""
    return _cites_number(passage, label)


def passage_names_institution(passage: str, label: str, rubrica: str) -> Optional[bool]:
    """v79.14.1 (item 8): the passage's sentence names the record's institution (data/ruling_relevance.json) -- its
    article by number («612-bis», «612 bis»), the rubrica's first non-generic root (relevance_stems: the institution's
    name), rubrica_stems_min of its other non-generic roots each met by a different word, or one of the record's own
    words (aliases: its other names, its defining element's nouns; «a b» needs both); None when there is nothing to
    test it on (no root, no alias)."""
    table = relevance_table()
    aliases = table["aliases"].get(str(label or "").strip()) or []
    stems_ = relevance_stems(rubrica)
    if not stems_ and not aliases:
        return None
    words = re.findall(r"[a-zàèéìòù]{3,}", (passage or "").lower())
    hit = lambda stem: any(w.startswith(stem) for w in words)
    if _cites_number(passage, label) or any(all(hit(x) for x in a.split()) for a in aliases):
        return True
    if stems_ and hit(stems_[0]):
        return True
    met = {next((i for i, w in enumerate(words) if w.startswith(x)), None) for x in stems_}
    met.discard(None)
    return len(stems_) >= table["rubrica_stems_min"] and len(met) >= table["rubrica_stems_min"]


def sentence_filter(sentence: str, elements: Sequence[Dict[str, Any]], article_text: str = "") -> str:
    """v79.7 (item 4): the first filter a citing section's sentence fails ("" when it passes them all) -- its length,
    a start inside a reference, no rule verb, a procedural marker, none of an element's own nouns. v79.19.35 (row
    139): a party's argument or a conditional at its opening, damaged text, the article's own sentence (article_text:
    the article's text, "" unknown). v79.19.35.2 (row 151): a sentence that is one quotation (one_quotation); damaged
    text by damaged()."""
    lo, hi = SENTENCE_CHARS
    if not lo <= len(sentence) <= hi:
        return "length"
    if one_quotation(sentence):
        return "quotation"
    if not starts_clean(sentence):
        return "mid_reference"
    if _PARTY_OPENING_RE.search(sentence):
        return "party_argument"
    if _CONDITIONAL_OPENING_RE.search(sentence):
        return "conditional"
    if damaged(sentence):
        return "damaged"
    if article_text and article_sentence(sentence, article_text):
        return "article_sentence"
    if not _RULE_RE.search(sentence):
        return "rule_verb"
    if _PROCEDURAL_RE.search(sentence):
        return "procedural"
    if not any(element_noun_hit(sentence, e) for e in elements):
        return "element_nouns"
    return ""


def quotable(sentence: str, element: Optional[Dict[str, Any]] = None) -> bool:
    """v78: a sentence that states a rule, names no procedural step, and (with an element) holds its nouns."""
    if not _RULE_RE.search(sentence or "") or _PROCEDURAL_RE.search(sentence or ""):
        return False
    return element is None or element_noun_hit(sentence, element)


def round_robin(by_article: Dict[str, List[Dict[str, Any]]], cap: int) -> List[Dict[str, Any]]:
    """The first of each article, then the second of each…, until cap (the articles in the record's order)."""
    out, depth = [], 0
    while len(out) < cap and any(len(v) > depth for v in by_article.values()):
        for rows in by_article.values():
            if len(rows) > depth and len(out) < cap:
                out.append(rows[depth])
        depth += 1
    return out


# --- 1. the fetch ----------------------------------------------------------------------------------------------------------

FETCH_QUERY = (
    "MATCH (law:Document {id: $doc})-[:CONTAINS]->(t:Section) "
    "WHERE t.name = $num OR t.name = $num + '.0.0' OR t.name STARTS WITH $num + '.' "
    "MATCH (rs:Section)-[:CITES]->(t) MATCH (d:Document)-[:CONTAINS]->(rs) WHERE d.document_type = 'interpretation' "
    "RETURN d.id AS ruling, d.file_name AS file_name, d.name AS name, d.document_number AS document_number, "
    "toString(d.date_enacted) AS date_enacted, d.cites_linked_at IS NOT NULL AS linked, rs.id AS section, "
    "rs.abstract AS abstract ORDER BY coalesce(d.file_name, '') =~ $su DESC, coalesce(toString(d.date_enacted), '') DESC "
    "LIMIT $limit")
TIE_KEY = ", d.id, rs.id "        # 79.19.40.60 (part 2, JUDGING_FIXED): same-date rulings in a fixed order before LIMIT


def tied(query: str) -> str:
    """79.19.40.60 (part 2): the fetch query with the ruling's id, then the section's, as the last ORDER BY keys (switch
    on); unchanged off."""
    from . import judging_fixed
    if not judging_fixed.enabled() or TIE_KEY in query:
        return query
    return query.replace(" DESC LIMIT $limit", f" DESC{TIE_KEY}LIMIT $limit", 1)


TEXT_QUERY = "UNWIND $ids AS id MATCH (s:Section {id: id}) RETURN s.id AS section, s.plain_text AS plain_text"


def group(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The citing sections grouped by ruling Document."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        g = out.setdefault(str(r["ruling"]), {"id": str(r["ruling"]), "file_name": r.get("file_name") or "",
                                              "name": r.get("name") or "", "document_number": r.get("document_number"),
                                              "date_enacted": r.get("date_enacted"), "linked": bool(r.get("linked")),
                                              "sections": [], "abstract": ""})
        if r.get("section") and r["section"] not in g["sections"]:
            g["sections"].append(r["section"])
            g["abstract"] = _plain(f"{g['abstract']} {r.get('abstract') or ''}")
    return out


def su_pattern() -> str:
    """The Cypher regex of a Sezioni Unite file name (data/ruling_sections.json's codes)."""
    codes = "".join(re.escape(c) for c in sections_map().get("sezioni_unite") or []) or "\\x00"
    return f"(?i).*sn(?:pen|civ)[@_ ]s[{codes}].*"


def fetch(session, doc: str, num: str, limit: int = FETCH_PER_ARTICLE) -> Dict[str, Dict[str, Any]]:
    rows = session.run(tied(FETCH_QUERY), doc=doc, num=num, limit=limit, su=su_pattern()).data()
    out = group(rows)
    if len(rows) >= limit:
        _log("rulings_fetch_capped", {"doc": doc, "article": num, "sections": len(rows), "rulings": len(out)})
    return out


def texts(session, section_ids: Sequence[str]) -> Dict[str, str]:
    if not section_ids:
        return {}
    return {r["section"]: r.get("plain_text") or "" for r in session.run(TEXT_QUERY, ids=list(section_ids)).data()}


# --- 4. the passages: candidate sentences, the linking call ------------------------------------------------------------------

_SPLIT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-ZÀÈÉÌÒÙ«\"(])")


# --- v79 (F2): a passage as the reader gets it ------------------------------------------------------------------------------

# the stamp the PDF leaves on every page («Corte di Cassazione - copia non ufficiale», its page count) and page counts
STAMP_RE = re.compile(r"\s*corte\s+di\s+cassazione\s*[-–—]?\s*copia\s+non\s+ufficiale(?:\s*[-–—]?\s*\d{1,4}(?!\s*/))?",
                      re.IGNORECASE)
PAGE_RE = re.compile(r"\s*\b(?:pag(?:ina|\.)?|p\.)\s*\d{1,4}(?:\s*(?:di|/)\s*\d{1,4})?\b", re.IGNORECASE)
# v79.7: the digital signature's block («Firmato Da: ROSSI MARIO Emesso Da: ARUBAPEC S.P.A. NG CA 3 Serial#: 7c5b1a»)
SIGNATURE_RE = re.compile(r"\s*\b(?i:firmat[oa]\s+(?:digitalmente\s+)?da|emess[oa]\s+da)\b\s*:?\s*"
                          r"(?:(?:[A-ZÀ-Ý0-9][A-ZÀ-Ý0-9'’.&-]*(?:\s+|$)){1,10}|[A-ZÀ-Ý][a-zà-ÿ'’]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ'’]+)?)|"
                          r"\s*\b(?i:serial)\s*#?\s*:?\s*[0-9A-Fa-f]{4,}\b")
# a sentence that starts inside a reference («n. 1234/2025, ha affermato …», «Rv. 2811», «, che …») is never quoted
_MID_REFERENCE_RE = re.compile(r"^(?:[a-zà-ù0-9,;:.)\]/-]|(?:n|nn|rv|dep|sez|cit|pag|cfr)\.\s)", re.IGNORECASE)
_UPPER_START_RE = re.compile(r"^[«\"“(]?[A-ZÀÈÉÌÒÙ]")
# v79.19.35 (row 139, the 79.19.33 review): a passage the writer argues from states a rule. Not a party's argument --
# a sentence opening on «sostiene» (in its first five words), on «assume» itself or «assume … che» («assume rilievo»
# is a rule verb, _RULE_RE); «deduce» and «lamenta» drop a sentence anywhere already (_PROCEDURAL_RE); not a
# conditional opening («Non ricorrerebbe il reato…»)
_PARTY_OPENING_RE = re.compile(r"^(?:\W*[\w'’]+\W+){0,4}?sost(?:iene|engono|eneva|enevano)\b|^\W*assum(?:e|ono|eva|evano)\b|"
                               r"^(?:\W*[\w'’]+\W+){0,4}?assum(?:e|ono|eva|evano)\b(?:\W+[\w'’]+){0,2}?\W+che\b",
                               re.IGNORECASE)
_CONDITIONAL_OPENING_RE = re.compile(r"^(?:\W*[\w'’]+\W+){0,3}?[\w'’]{2,}(?:rebbe|rebbero)\b", re.IGNORECASE)
# v79.19.35 (row 139): damaged text -- a word split at a line end («rela- zioni»), words glued across a full stop or
# another mark («reato.Il», «reatoIl»), a fragment restarting in lowercase after a full stop («… del reato. la Corte»;
# an abbreviation's full stop is none: «cit.», «art.», «pen.», …)
_ABBREVIATIONS = ("cit", "ecc", "sig", "art", "artt", "segg", "pag", "cfr", "sez", "lett", "cost", "cod", "civ", "pen",
                  "proc", "reg", "tit", "cap", "par", "vol", "rif", "sent", "ord", "dott", "avv", "prof", "ing", "geom",
                  "rag", "succ", "mod", "nota", "nn")
# v79.19.35.2 (row 151): a hyphen between spaces («a qualsiasi - titolo»); a word with a digit inside («13tto», «pa4gina»;
# a number's Latin adverb is none: «612bis»)
_LATIN_SUFFIX = (r"(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|nonies|decies|undecies|duodecies|terdecies|"
                 r"quaterdecies|quinquiesdecies|sexiesdecies|septiesdecies|octiesdecies|noviesdecies|vicies)")
_DAMAGED_RE = re.compile(r"[a-zà-ÿ]-\s+[a-zà-ÿ]|[a-zà-ÿ]{2}[.;:!?][A-Za-zÀ-ÿ]{2}|[a-zà-ÿ]{3,}[A-ZÀ-Ý][a-zà-ÿ]{2,}|"
                         rf"(?<![\w.'’])(?!(?:{'|'.join(_ABBREVIATIONS)})\.)[a-zà-ÿ]{{3,}}\.\s+[a-zà-ÿ]{{2,}}|"
                         r"[a-zà-ÿ] - [a-zà-ÿ]|"
                         rf"[a-zà-ÿ]\d+[a-zà-ÿ]|(?<![\w.,/-])\d+(?!{_LATIN_SUFFIX}\b)[a-zà-ÿ]{{2,}}")
# v79.19.35.2 (row 151): a bare number inside a sentence -- a page number the PDF left in the text («bene 4
# sottraendolo», «messa in 4 scena», «abuso di autorità 7 in merito», «erano state 2022 in motiv.»). A number between
# two lowercase words is damage unless a word that introduces a number stands before it (NUMBER_LEADS: «art», «comma»,
# «legge», a preposition, a month …) or a word that follows one after it (NUMBER_UNITS: «anni», «euro», «volte» …), or
# it counts the plural after it («ha 3 figli»); after one of NUMBER_PREPOSITIONS, a number of 2 or more followed by a
# singular word in -a / -o («in 4 scena») is damage all the same
_BARE_NUMBER_RE = re.compile(r"(?<![\w'’.])([a-zà-ÿ]+) (\d{1,4}) (?=([a-zà-ÿ]+))")
FUNCTION_WORDS = frozenset("""in a e o ed od di da con su per tra fra il lo la i gli le un uno una che del dello della dei
degli delle al allo alla ai agli alle nel nello nella nei negli nelle sul sullo sulla sui sugli sulle dal dallo dalla dai
dagli dalle non si ne ci come quale questa questo quella quello sua suo ogni""".split())
NUMBER_PREPOSITIONS = frozenset("in a di da con su per tra fra".split())
NUMBER_LEADS = FUNCTION_WORDS | frozenset(f"""art artt articolo articoli comma commi n nn numero numeri legge leggi l lett
lettera lettere sez sezione sezioni cap capo capi par paragrafo pag pagina pagine punto punti motivo motivi anno anni mese
mesi giorno giorni ore età decreto legislativo regolamento direttiva unico dpr dlgs tu reg regio allegato tabella voce cod
codice titolo libro parte rv rg ruolo registro prot protocollo fascicolo euro lire entro oltre circa almeno sino fino pari
ultimi primi complessivi complessive soli sole solo {' '.join(_MONTHS)}""".split())
NUMBER_UNITS = frozenset(f"""anni anno mesi mese giorni giorno ore ora minuti settimane settimana euro lire volte volta
occasioni episodi persone soggetti casi metri chilometri km kg grammi gr litri per percento mila milioni miliardi del dello
della dei degli delle e ed o od comma commi c cp cc cpp cpc l lett n {' '.join(_MONTHS)}""".split())


def damaged(sentence: str) -> bool:
    """v79.19.35 (row 139): damaged text (_DAMAGED_RE); v79.19.35.2 (row 151): a bare number inside the sentence too
    (_BARE_NUMBER_RE, NUMBER_LEADS / NUMBER_UNITS)."""
    s = sentence or ""
    if _DAMAGED_RE.search(s):
        return True
    for m in _BARE_NUMBER_RE.finditer(s):
        before, n, after = m.group(1).lower(), int(m.group(2)), m.group(3).lower()
        if after in NUMBER_UNITS or re.fullmatch(_LATIN_SUFFIX, after):
            continue
        if before in NUMBER_LEADS:
            if before in NUMBER_PREPOSITIONS and 2 <= n < 1000 and after[-1] in "ao" and after not in FUNCTION_WORDS:
                return True
            continue
        if n >= 2 and after[-1] in "ie" and after not in FUNCTION_WORDS:        # a count: «ha 3 figli»
            continue
        return True
    return False


_OPENING_QUOTES = {"«": "»", "“": "”", '"': '"'}


def one_quotation(sentence: str) -> bool:
    """v79.19.35.2 (row 151): the sentence is one quotation -- it opens on a quotation mark whose closing mark is its end
    (only punctuation after it) or never comes: another text quoted inside the ruling («Il delitto è punibile a querela
    della persona offesa.» under 609-septies c.p.: another article's sentence, opening on the ruling's own «)."""
    s = (sentence or "").strip()
    close = _OPENING_QUOTES.get(s[:1])
    if not close:
        return False
    at = s.find(close, 1)
    return at < 0 or not re.search(r"\w", s[at + 1:])
ARTICLE_SENTENCE_CHARS = 40     # v79.19.35 (row 139): a passage this long found whole in the article's text is its own


def strip_stamp(text: str) -> str:
    """v79 (F2): the text without the PDF's stamp and its page counts; v79.7: without the signature block either."""
    return " ".join(PAGE_RE.sub(" ", SIGNATURE_RE.sub(" ", STAMP_RE.sub(" ", text or ""))).split())


def starts_clean(sentence: str) -> bool:
    """v79 (F2): the sentence starts a sentence -- a capital (or an opening quote), never inside a reference."""
    s = (sentence or "").strip()
    return bool(_UPPER_START_RE.match(s)) and not re.match(r"^(?:Sez|Rv|Cfr|Pag|Dep|Nn?)\.\s", s)


def cut_open_bracket(sentence: str) -> str:
    """v79.19.35 (row 139): a sentence with a bracket never closed («… (Cass. Sez. 2, Sentenza n. 20540 del
    29/09/2020;») -- cut at the sentence end before it: the bracket and what follows go, the statement ends on a full
    stop ("" when nothing stands before it); any other sentence as it is."""
    s = sentence or ""
    opened: List[int] = []
    for i, ch in enumerate(s):
        if ch in "([":
            opened.append(i)
        elif ch in ")]" and opened:
            opened.pop()
    if not opened:
        return s
    head = s[:opened[0]].rstrip(" ,;:–—-")
    if head and head[-1] not in ".!?»\"”":
        head += "."
    return head


def _plain_words(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text or "").lower()).split())


def article_sentence(sentence: str, article_text: str) -> bool:
    """v79.19.35 (row 139): the passage is the article's own sentence -- found whole in its text (words only, at least
    ARTICLE_SENTENCE_CHARS characters), or equal to one of its sentences («Il delitto è punibile a querela della persona
    offesa.» under 609-septies c.p.)."""
    s, art = _plain_words(sentence), _plain_words(article_text)
    if not s or not art:
        return False
    return (len(s) >= ARTICLE_SENTENCE_CHARS and s in art) or s in {_plain_words(x) for x in sentences(article_text)}


NAMES_ENV = "RULINGS_PARTY_NAMES"      # v79 (F2): «redact» (default) or «keep» -- the decision is the PO's, pending
REDACTED = "[omissis]"
# v79.10.5 (E2): a capitalised token -- «Rossi», «ROSSI», «D'Amico», «De» (a surname's particle). v79.10.6 (E2): a
# hyphenated surname is one token («Rossi-Bianchi»), and an elided article before a lowercase word is none («L'imputato»,
# «All'udienza»: its apostrophe never reads a lowercase letter after it); «Dell'Orto» is one token, as «D'Amico»)
_CAP_PART = r"(?:[A-ZÀ-Ý][a-zà-ÿ]{0,3}['’][A-ZÀ-Ý][a-zà-ÿ'’]+|[A-ZÀ-Ý](?:[a-zà-ÿ]|['’](?![a-zà-ÿ]))+|[A-ZÀ-Ý]{2,})"
_CAP = rf"(?:{_CAP_PART}(?:-{_CAP_PART})*)"
_CAP_RE = re.compile(_CAP)
# v79.10.5 (E2): a surname's lowercase particle before a capitalised token, after a title («dott. di Pietro», «sig.
# dell'Orto», «avv. Mario de Luca»)
_PARTICLE = r"(?:(?:d[aei]|de[il]|dell[ao]|dall[ao]|degli|lo|la|van|von)\s+|(?:d|dell|dall)['’])"
_NAME_TOKEN = rf"(?:{_PARTICLE})?{_CAP}"
_NAME_TOKEN_RE = re.compile(rf"(?:{_PARTICLE})?({_CAP})")
_NAME_TOKEN_RUN_RE = re.compile(rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*")
# v79.10.6 (E2): a name with a lowercase surname particle and no title («Mario de Luca», «Luca di Pietro», «Anna
# dell'Orto») -- «la»/«lo» left out, an article far more often than a particle
_SURNAME_PARTICLE = r"(?:(?:d[aei]|de[il]|dell[ao]|dall[ao]|degli|van|von)\s+|(?:d|dell|dall)['’])"
_PARTICLE_NAME_RE = re.compile(rf"(?<![\w'’.\[-])({_CAP})\s+({_SURNAME_PARTICLE}+)({_CAP})(?![\w'’])")
# v79.10.5 (E2): a title, any case («sig.», «Sig.ra», «sigg.», «dott.ssa», «avv.to», «avvocato», «ing.», «geom.»,
# «rag.», «prof.»), then the run of capitalised tokens it names -- every one of them, the surname too
_TITLE_NAME_RE = re.compile(r"(?<![\w.])(?P<title>(?i:sig(?:\.(?:ra|na)?|g\.|nor[ei]?\b|nora\b)|dott(?:\.(?:ssa|ri)?|or\b|"
                            r"oressa\b)|dr\.(?:ssa)?|avv(?:\.(?:ti|to)?|ocat[oaie]\b)|ing\.|geom\.|rag\.|prof(?:\.(?:ssa)?)))\s*"
                            rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*)"
                            rf"(?P<more>(?:\s+e\s+{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*)*)")     # v79.10.6: «e de Luca», «dr.»
_PLURAL_TITLE_RE = re.compile(r"(?i)^(?:sigg\.|signori|dott\.ri|avv\.ti|avvocati)$")      # «dei sigg. Rossi e Bianchi»
# v79.10.5 (E2): a run of two or more adjacent capitalised tokens, anywhere in the passage
_NAME_RUN_RE = re.compile(rf"(?<![\w'’.\[])({_CAP}(?:\s+{_CAP})+)(?![\w'’])")
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?\n])[\s«\"“(']*$")
# v79.12.1 (E2): a surname printed alone right before the saving clause on whose title it is («… privata dimora del
# Bianchi, a prescindere dalla titolarità …») -- title case or capitals («di ROSSI»), a capitalised particle part of it
# («Dell'Orto»), a lowercase elided article or preposition before it («dell'Esposito») left out of the span
_LONE = r"(?:[A-ZÀ-Ý][a-zà-ÿ]{0,3}['’])?(?:[A-ZÀ-Ý][a-zà-ÿ]{2,}|[A-ZÀ-Ý]{4,})(?:-(?:[A-ZÀ-Ý][a-zà-ÿ]+|[A-ZÀ-Ý]{2,}))?"
_SAVING_CLAUSE = r"\s*,\s*a\s+prescindere\s+dall[ae]?\s*['’]?\s*titolarit"
_ELIDED_BEFORE = "|".join(rf"(?<=\b{p}['’])" for p in ("d", "l", "all", "dall", "dell", "nell", "sull", "coll"))
_SAVING_SURNAME_RE = re.compile(rf"(?:(?<![\w'’.\[-])|{_ELIDED_BEFORE})({_LONE})(?![\w'’-])(?={_SAVING_CLAUSE})")
# v79.12.5 (79.12.3 item 7): an article or an articled preposition, written out (never elided: «l'Agenzia», «dell'Inps» are an
# office far more often than a surname) -- il, lo, la, i, gli, le; del, al, dal, nel, sul and their forms; col, coi
ARTICLES = frozenset(["il", "lo", "la", "i", "gli", "le", "col", "coi"] +
                     [p + a for p in ("de", "a", "da", "ne", "su") for a in ("l", "llo", "lla", "i", "gli", "lle")])
_ARTICLE = "|".join(sorted(ARTICLES, key=len, reverse=True))
# v79.12.5 (79.12.3 item 7): a surname printed alone after an article («il Rossi», «del Bianchi», «dal Verdi», «la Russo»)
_ARTICLE_SURNAME_RE = re.compile(rf"(?<![\w'’.\[-])(?P<art>(?i:{_ARTICLE}))[ \t]+({_LONE})(?![\w'’-])")
_ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
# v79.12.5 (review of item 7): the word right before a position, on the same line with only blanks between
_PREV_WORD_RE = re.compile(r"([\w'’-]+)[ \t]+$")
REDACTION_STOPLIST_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                       "data", "redaction_stoplist.json")


@lru_cache(maxsize=1)
def _stoplist() -> Dict[str, frozenset]:
    try:
        with open(REDACTION_STOPLIST_FILE, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: frozenset(str(w).capitalize() for w in raw.get(k) or [])
                for k in ("words", "openers", "role_nouns", "office_tails")}
    except (OSError, ValueError) as exc:
        logger.warning("rulings: %s not read: %s", REDACTION_STOPLIST_FILE, exc)
        return {"words": frozenset(), "openers": frozenset(), "role_nouns": frozenset(), "office_tails": frozenset()}


def not_names() -> frozenset:
    """v79.6: the stoplist of redact_names -- the gazetteer -- from data/redaction_stoplist.json (it grows from the
    logged redactions)."""
    return _stoplist()["words"]


def openers() -> frozenset:
    """v79.10.5 (E2): the words that open a sentence capitalised and are never a name («Il», «Nella», «Pertanto»), from
    data/redaction_stoplist.json -- dropped from a run that opens a sentence before it is read as a name."""
    return _stoplist()["openers"]


def role_nouns() -> frozenset:
    """v79.12.1 (E2): the capitalised words before the saving clause that are never a surname -- a party's or an
    office's role, an act, a body, a region (data/redaction_stoplist.json «role_nouns»)."""
    return _stoplist().get("role_nouns") or frozenset()


def not_a_surname(word: str) -> bool:
    """v79.12.5 (79.12.3 item 7): a lone capitalised word that is never read as a surname -- a gazetteer word (an office, a
    court, an act), an opener or a role noun (data/redaction_stoplist.json «words», «openers», «role_nouns»)."""
    return _gazetteer(word) or word.capitalize() in openers() or word.capitalize() in role_nouns()


def article_surname(article: str, word: str) -> bool:
    """v79.12.5 (79.12.3 item 7): the capitalised word after an article is a surname («il Rossi», «del Bianchi», «la Russo»)
    unless it is a gazetteer word, an opener or a role noun («il Tribunale», «la Corte», «il Ricorrente», «del Ctu»);
    never a Roman numeral («del XVIII»), and never in a heading in capitals («DELLA SENTENZA»: the article in capitals
    too, while «del ROSSI» is a surname)."""
    if not_a_surname(word):
        return False
    if word.isupper() and (_ROMAN_RE.match(word) or article.isupper()):
        return False
    return True


def office_tails() -> frozenset:
    """v79.12.5 (review of 79.12.3 item 7): the words that continue an office's name after «del» and its forms
    (data/redaction_stoplist.json «office_tails»: «Conti», «Sviluppo», «Contratti», «Salute» ...)."""
    return _stoplist().get("office_tails") or frozenset()


_TAIL_WORD_RE = re.compile(r"\w+(?:['’]\s*|\s+)([\w'’-]+)")


def _tail_word(text: str, start: int) -> bool:
    """The word after the articled preposition at start continues an office's name: a gazetteer word, a role noun, an
    opener or an office tail («office_tails») -- never another capitalised word (a surname: «la Procura del Rossi»)."""
    m = _TAIL_WORD_RE.match(text, start)
    word = m.group(1) if m else ""
    return bool(word) and (not_a_surname(word) or word.capitalize() in office_tails())


def office_tail(text: str, start: int, depth: int = 0) -> bool:
    """v79.12.5 (review of item 7): the articled preposition at `start` continues the name of an office, a body or an
    act, so the capitalised word after it is part of that name, never a surname («la Corte dei Conti», «il Codice del
    Consumo», «il Consiglio dei Ministri», «lo Statuto del Contribuente»): the word right before it (same line, no
    punctuation between) is a gazetteer word, one of the capitalised words just before a gazetteer word («la Corte
    Europea dei Diritti»), or a word such a preposition took («il Ministero dello Sviluppo»). Only «del» and its forms
    continue a name: never a bare article («la Corte dei Conti e il Conti»), «dal» or «al» («proposta al Tribunale dal
    Rossi»), nor a «del» after «e» («contro il Ministero della Salute e del Bianchi»: a party; an office's second part,
    «e del Mercato», stays by the role list). Read by the redactor (article_surnames) and the nightly's names_left.
    Review fix: the word after the preposition must itself continue such a name (_tail_word: the gazetteer, the role
    nouns, data/redaction_stoplist.json «office_tails»: «Conti», «Sviluppo», «Contratti») -- after an office, any other
    capitalised word is a surname («la Procura del Rossi», «il Governo del Ricci»), redacted and counted: the nightly's
    names_left shares only these closed lists with the redactor, as it shares the gazetteer."""
    art = re.match(r"\w+", text[start:start + 8])
    if depth > 6 or not art or not art.group(0).lower().startswith("de"):   # «… e il Conti», «al Tribunale dal Rossi»
        return False
    if not _tail_word(text, start):
        return False
    m = _PREV_WORD_RE.search(text, 0, start)
    if m and m.group(1).lower() in ("e", "ed"):     # review: «… dell'Economia e delle Finanze» -- a tail word after
        before = _PREV_WORD_RE.search(text, 0, m.start(1))     # «e» continues the name its own tail word began
        prev = re.sub(r"^[^'’]{1,4}['’]", "", before.group(1)) if before else ""
        if prev[:1].isupper() and (not_a_surname(prev) or prev.capitalize() in office_tails()):
            return True
    for _ in range(3):                  # the capitalised words before it, back to the office's head
        if not m:
            return False
        word = m.group(1)
        core = re.sub(r"^[^'’]{1,4}['’]", "", word)
        if not core[:1].isupper():
            return False
        if _gazetteer(word):
            return True
        before = _PREV_WORD_RE.search(text, 0, m.start(1))
        if before and before.group(1).lower() in ARTICLES and office_tail(text, before.start(1), depth + 1):
            return True
        m = before
    return False


def article_surnames(text: str) -> List[Tuple[int, int, str]]:
    """v79.12.5 (79.12.3 item 7): the spans of a surname printed alone after an article or an articled preposition (rule
    «article»: «il Rossi», «del Bianchi», «dal Verdi», «la Russo», «il ROSSI») -- the article left out of the span. A
    wrong one (logged with its rule and word: log_redaction) is fixed by adding its word to «role_nouns»."""
    out = []
    for m in _ARTICLE_SURNAME_RE.finditer(text or ""):
        if article_surname(m.group("art"), m.group(2)) and not office_tail(text, m.start("art")):
            out.append((m.start(2), m.end(2), "article"))
    return out


def lone_surnames(text: str) -> List[Tuple[int, int, str]]:
    """v79.12.1 (E2): the spans of a surname printed alone right before «, a prescindere dalla titolarità» (rule
    «saving»: «del Bianchi», «di ROSSI», «dell'Esposito» -- the elided article left out) -- never a gazetteer word, an
    opener or a role noun (data/redaction_stoplist.json). v79.12.5 (79.12.3 item 7): a surname alone after an article is read by
    article_surnames (rule «article»), the role nouns its lexicon."""
    out = []
    for m in _SAVING_SURNAME_RE.finditer(text or ""):
        w = m.group(1)
        if not_a_surname(w):
            continue
        out.append((m.start(1), m.end(1), "saving"))
    return out


def _gazetteer(word: str) -> bool:
    """A gazetteer word -- also after an elided article or preposition («L'Agenzia», «Dell'Ufficio»)."""
    word = word.strip("'’")
    return word.capitalize() in not_names() or re.sub(r"^[^'’]{1,4}['’]", "", word).capitalize() in not_names()


def name_spans(text: str) -> Tuple[List[Tuple[int, int, str, str]], List[str]]:
    """v79.10.5 (E2): the parties' names in a quoted passage -- ([(start, end, words, rule)], [runs kept]):
    «titled», the capitalised tokens after a title, each up to the first gazetteer word, a surname's lowercase particle
    with them («sig. Mario Rossi», «dott.ssa De Luca», «avv. ROSSI», «dott. di Pietro»); «pair», two or more adjacent
    capitalised tokens none of which is in the gazetteer (data/redaction_stoplist.json «words»: an office, a court, an
    act) -- inside a sentence, after a quote or a parenthesis, and at a sentence's start once a leading opener («Il»,
    «Nella») is set aside. A run holding a gazetteer word is split at it: the office's words stay (the run listed as
    kept), two adjacent tokens outside it are still a name («il Giudice Mario Rossi»)."""
    text = text or ""
    spans: List[Tuple[int, int, str, str]] = []
    kept: List[str] = []
    for m in _TITLE_NAME_RE.finditer(text):
        runs = [(m.start(2), m.end(2))]
        if m.group("more") and _PLURAL_TITLE_RE.match(m.group("title")):
            runs += [(x.start(), x.end()) for x in _NAME_TOKEN_RUN_RE.finditer(text, m.start("more"), m.end("more"))]
        for a, b in runs:
            tokens = list(_NAME_TOKEN_RE.finditer(text, a, b))
            named = []
            for t in tokens:
                if _gazetteer(t.group(1)):
                    break
                named.append(t)
            if named:
                spans.append((named[0].start(), named[-1].end(), text[named[0].start():named[-1].end()], "titled"))
            elif tokens:
                kept.append(text[a:b])
    taken = [(s, e) for s, e, _, _ in spans]
    for m in _NAME_RUN_RE.finditer(text):
        tokens = list(_CAP_RE.finditer(text, m.start(1), m.end(1)))
        if _SENTENCE_START_RE.search(text[:m.start(1)]) and tokens[0].group(0).capitalize() in openers():
            tokens = tokens[1:]
        if len(tokens) < 2:
            continue
        s, e = tokens[0].start(), tokens[-1].end()
        # v79.10.5 (E2): two adjacent capitalised tokens outside the gazetteer are a name wherever they stand -- the
        # run is split at its gazetteer words («Il Giudice Mario Rossi»: «Mario Rossi»), the office's name kept
        groups: List[List["re.Match"]] = [[]]
        for t in tokens:
            if _gazetteer(t.group(0)):
                groups.append([])
            else:
                groups[-1].append(t)
        if len(groups) > 1:
            kept.append(text[s:e])
        for g in groups:
            if len(g) >= 2 and not any(g[0].start() < b and a < g[-1].end() for a, b in taken):
                spans.append((g[0].start(), g[-1].end(), text[g[0].start():g[-1].end()], "pair"))
    # v79.10.6 (E2): a first name and a surname with its lowercase particle, no title («Mario de Luca») -- neither in
    # the gazetteer, the first not a sentence's opener; joined to a pair it continues («Anna Maria de Luca»)
    for m in _PARTICLE_NAME_RE.finditer(text):
        if _gazetteer(m.group(1)) or _gazetteer(m.group(3)):
            continue
        if _SENTENCE_START_RE.search(text[:m.start(1)]) and m.group(1).capitalize() in openers():
            continue
        s, e = m.start(1), m.end(3)
        hit = [i for i, (a, b, _, _) in enumerate(spans) if a < e and s < b]
        if any(spans[i][3] == "titled" for i in hit):
            continue
        if hit:
            s, e = min([s] + [spans[i][0] for i in hit]), max([e] + [spans[i][1] for i in hit])
            spans = [x for i, x in enumerate(spans) if i not in hit]
        spans.append((s, e, text[s:e], "particle"))
    # v79.12.1 (E2): «del Bianchi, a prescindere dalla titolarità»; v79.12.5 (79.12.3 item 7): «il Rossi», «dal Verdi»
    for s, e, rule in lone_surnames(text) + article_surnames(text):
        if not any(a < e and s < b for a, b, _, _ in spans):
            spans.append((s, e, text[s:e], rule))
    return sorted(spans), kept


def log_redaction(replaced: Sequence[str], passage: str, rules: Optional[Sequence[str]] = None,
                  kept: Sequence[str] = ()) -> None:
    """v79.6: every redaction logged -- the verbose log and <state>/logs/redactions.jsonl -- never failing the answer.
    v79.10.5 (E2): each replacement with its rule («titled», «pair»), and the runs a gazetteer word kept (the stoplist
    reviewed both ways)."""
    if not replaced and not kept:
        return
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "replaced": list(replaced), "passage": passage[:300]}
    if rules is not None:
        entry["items"] = [{"words": w, "rule": r} for w, r in zip(replaced, rules)]
        entry["rules"] = {r: list(rules).count(r) for r in dict.fromkeys(rules)}
        entry["kept"] = list(kept)
    _log("redaction", entry)
    try:
        from .. import state_paths
        folder = state_paths.logs_dir()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "redactions.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:          # noqa: BLE001 -- the log never fails the answer
        logger.warning("rulings: redaction not logged: %s", exc)


def redact_names(text: str) -> str:
    """v79 (F2): the parties' names out of a quoted passage -- a name after a title («sig. Rossi»), and a run of two or
    more capitalised words inside a sentence none of which is an office, a court or an act («Mario Rossi»,
    «ROSSI Mario») -- as REDACTED; RULINGS_PARTY_NAMES=keep leaves them. v79.10.5 (E2): the spans are name_spans' --
    the whole run after a title (the surname too: «sig. Mario Rossi»), a run after a quote or at a sentence's start --
    and the log carries each one's rule."""
    if (os.getenv(NAMES_ENV) or "redact").strip().lower() == "keep":
        return text or ""
    text = text or ""
    spans, kept = name_spans(text)
    out = text
    for s, e, _, _ in reversed(spans):
        out = out[:s] + REDACTED + out[e:]
    log_redaction([w for _, _, w, _ in spans], text, [r for _, _, _, r in spans], kept)    # the stoplist grows from data
    return out


_PASSAGE_RE = re.compile(rf"{PASSAGE_LABEL}:?\s*«([^»\n]*)»")


def passages_in(answer: str) -> List[str]:
    """v79.10.5 (E2): the quoted passages an answer prints («passaggio della motivazione: «…»»)."""
    return [m.group(1) for m in _PASSAGE_RE.finditer(answer or "")]


def unredacted_names(answer: str) -> List[str]:
    """v79.10.5 (E2): the names left in the answer's quoted passages (a title's name, a pair outside the gazetteer);
    the nightly's count, the flow's counter. v79.10.6 (E2): read by names_left, independently of the redactor. With
    RULINGS_PARTY_NAMES=keep the names stay by choice: [] then."""
    if (os.getenv(NAMES_ENV) or "redact").strip().lower() == "keep":
        return []
    return [w for p in passages_in(answer) for w in names_left(p)]


# v79.10.6 (E2): the nightly's own reading of a passage -- written apart from name_spans, so a redactor's miss shows up.
# A capitalised word, read literally: an upper-case letter and lower-case ones, or two or more upper-case letters
# («Rossi», «ROSSI»), joined by a hyphen or an apostrophe to more of them («Rossi-Bianchi», «D'Amico», «Dell'Orto»).
# Never one letter («Tabella A», «lettera B», «D Lgs»), an inner capital («UnipolSai»), or an elided article before
# a lower-case word («L'imputato», «All'udienza»).
_LIT_WORD = r"(?:[A-ZÀ-Ý][a-zà-ÿ]+|[A-ZÀ-Ý]{2,})"
_LIT_CAP_RE = re.compile(rf"^(?:[A-ZÀ-Ý][a-zà-ÿ]{{0,3}}['’])?{_LIT_WORD}(?:[-'’]{_LIT_WORD})*['’]?$")
_LIT_OPEN = "«\"“‘("
_LIT_CLOSE = "»\"”’)"
_LIT_PARTICLES = r"(?:(?:d[aei]|de[il]|dell[ao]|dall[ao]|degli|la|lo|van|von)\s+|(?:d|dell|dall)['’])*"
_LIT_TITLE_RE = re.compile(
    r"(?<![\w.])(?P<title>(?i:sig\.ra|sig\.na|sigg\.|sig\.|signor[ae]?|signori|dott\.ssa|dott\.ri|dott\.|"
    r"dottor(?:essa)?|dr\.ssa|dr\.|avv\.ti|avv\.to|avv\.|avvocat[oaie]|prof\.ssa|prof\.|professor(?:e|essa)?|ing\.|"
    r"geom\.|rag\.))"
    rf"\s*({_LIT_PARTICLES})(\[omissis\]|[A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*)")
# after the title's first name: the rest of it -- more names, each with its particles («Mario de Luca»), and for a
# plural title the next one after «e» («sigg. Rossi e Bianchi»)
_LIT_MORE_RE = re.compile(rf"\s+({_LIT_PARTICLES})([A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*)")
_LIT_PLURAL_MORE_RE = re.compile(rf"\s+e\s+({_LIT_PARTICLES})([A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*)")
_LIT_PLURAL_RE = re.compile(r"(?i)^(?:sigg\.|signori|dott\.ri|avv\.ti|avvocati)$")
# a first name and a surname's lowercase particles and surname, no title («Mario de Luca», «Anna dell'Orto»)
_LIT_PARTICLE_NAME_RE = re.compile(r"(?<![\w'’\[\]-])([A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*)\s+((?:(?:d[aei]|de[il]|dell[ao]|dall[ao]|"
                                   r"degli|van|von)\s+|(?:d|dell|dall)['’])+)([A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*)")
# v79.12.1 (E2): a surname alone right before the saving clause on whose title it is
_LIT_SAVING_RE = re.compile(r"\s*,\s*a\s+prescindere\s+dall[ae]?\s*['’]?\s*titolarit")
_LIT_ELIDED_RE = re.compile(r"[a-z]{1,4}['’]")
# what a redaction left of a hyphenated name («[omissis]-Bianchi», «Rossi-[omissis]»)
_LIT_GLUED_RE = re.compile(r"\[omissis\][-'’][A-ZÀ-Ý][\w'’-]*|[A-ZÀ-Ý][\w'’]*-\[omissis\]")


def names_left(passage: str) -> List[str]:
    """v79.10.6 (E2): the names a quoted passage still prints, read literally and independently of name_spans (the
    redactor's reading) -- the nightly's names_redacted and the flow's names_unredacted count these. A name is
      a title («sig.», «sig.ra», «dott.», «dott.ssa», «avv.», «prof.», «ing.» …) and the name after it, its lowercase
      particles with it («dott. di Pietro», «sig. dell'Orto»), unless that word is in the gazetteer;
      two adjacent capitalised words (no punctuation between them) neither of which is in the gazetteer
      (data/redaction_stoplist.json «words»), the first not an opener at a sentence's start («Il», «Nella»);
      v79.10.6: a first name and a surname with its lowercase particle («Mario de Luca»), the same way; what a
      redaction left of a hyphenated name («[omissis]-Bianchi»); «dr.», «dr.ssa» among the titles;
      v79.12.1: a surname alone before «, a prescindere dalla titolarità»; v79.12.5 (79.12.3 item 7): a surname alone after an
      article or an articled preposition («il Rossi», «del Bianchi»), not a gazetteer word, an opener or a role noun.
    Overlapping hits are one name; [omissis] is no name."""
    text = passage or ""
    spans: List[Tuple[int, int]] = []
    for m in _LIT_TITLE_RE.finditer(text):
        word = m.group(3).rstrip("'’-")
        redacted = word == REDACTED         # what follows a redacted name is still read («sigg. [omissis] e de Luca»)
        if not redacted and (not _LIT_CAP_RE.match(word) or _gazetteer(word)):
            continue
        start = None if redacted else (m.start(2) if m.group(2) else m.start(3))
        end = m.start(3) + len(word)
        while True:
            more = _LIT_MORE_RE.match(text, end) or \
                (_LIT_PLURAL_RE.match(m.group("title")) and _LIT_PLURAL_MORE_RE.match(text, end))
            nxt = more.group(2).rstrip("'’-") if more else ""
            if not more or not _LIT_CAP_RE.match(nxt) or _gazetteer(nxt):
                break
            if start is None:
                start = more.start(1) if more.group(1) else more.start(2)
            end = more.start(2) + len(nxt)
        if start is not None:
            spans.append((start, end))
    for m in _LIT_PARTICLE_NAME_RE.finditer(text):
        first, last = m.group(1).rstrip("'’-"), m.group(3).rstrip("'’-.,;:!?»)\"”")
        if not (_LIT_CAP_RE.match(first) and _LIT_CAP_RE.match(last)) or _gazetteer(first) or _gazetteer(last):
            continue
        before = text[:m.start(1)].rstrip().rstrip(_LIT_OPEN).rstrip()
        if (not before or before[-1] in ".!?:") and first.capitalize() in openers():
            continue
        spans.append((m.start(1), m.start(3) + len(last)))
    spans += [(g.start(), g.end()) for g in _LIT_GLUED_RE.finditer(text)]
    tokens = [(t.group(0), t.start(), t.end()) for t in re.finditer(r"\S+", text)]
    # v79.12.1 (E2): a surname alone right before «, a prescindere dalla titolarità» -- in capitals too, after a lowercase
    # elided article or preposition too («dell'Esposito»); not a gazetteer word, an opener or a role noun
    for raw, s0, _ in tokens:
        lead = len(raw) - len(raw.lstrip(_LIT_OPEN))
        elided = _LIT_ELIDED_RE.match(raw, lead)
        lead = elided.end() if elided else lead
        word = raw[lead:].rstrip(_LIT_CLOSE + ".,;:!?")
        if len(word) < 3 or not _LIT_CAP_RE.match(word) or (word.isupper() and len(word) < 4) or _gazetteer(word) \
                or word.capitalize() in openers() or word.capitalize() in role_nouns():
            continue
        if _LIT_SAVING_RE.match(text, s0 + lead + len(word)):
            spans.append((s0 + lead, s0 + lead + len(word)))
    # v79.12.5 (79.12.3 item 7): a surname alone right after an article or an articled preposition written out («il Rossi»,
    # «del Bianchi», «dal Verdi», «la Russo») -- the word whole, no punctuation between them; never a gazetteer word,
    # an opener, a role noun, a Roman numeral, or a word in capitals after an article in capitals (a heading)
    for (prev, _, pe), (raw, s0, _) in zip(tokens, tokens[1:]):
        art = prev.lstrip(_LIT_OPEN)
        if art.lower() not in ARTICLES or text[pe:s0].strip(" \t") or raw[:1] in _LIT_OPEN:
            continue
        word = raw.rstrip(_LIT_CLOSE + ".,;:!?")
        if len(word) < 3 or not _LIT_CAP_RE.match(word) or (word.isupper() and len(word) < 4) \
                or word.endswith(("'", "’")) or not article_surname(art, word) \
                or office_tail(text, pe - len(art)):        # v79.12.5: «la Corte dei Conti», «Codice del Consumo»
            continue
        spans.append((s0, s0 + len(word)))

    def core(raw: str) -> str:
        return raw.lstrip(_LIT_OPEN).rstrip(_LIT_CLOSE + ".,;:!?")

    def cap(raw: str) -> bool:
        c = core(raw)
        return bool(c) and bool(_LIT_CAP_RE.match(c)) and not _gazetteer(c)

    for i in range(len(tokens) - 1):
        (a, sa, ea), (b, sb, eb) = tokens[i], tokens[i + 1]
        if not (cap(a) and cap(b)) or a.rstrip(_LIT_CLOSE) != a.rstrip(_LIT_CLOSE + ".,;:!?") \
                or a[-1:] in _LIT_CLOSE or b[:1] in _LIT_OPEN:
            continue
        start = i == 0 or tokens[i - 1][0].rstrip(_LIT_CLOSE)[-1:] in ".!?:"
        if start and core(a).capitalize() in openers():
            continue
        spans.append((sa + (len(a) - len(a.lstrip(_LIT_OPEN))), sb + len(b.rstrip(_LIT_CLOSE + ".,;:!?"))))
    merged: List[List[int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [text[s:e] for s, e in merged]


def printed(passage: str) -> str:
    """v79 (F2): a kept passage as §5 prints it -- no stamp, no party's name."""
    return redact_names(strip_stamp(passage))


# --- v79 (F1): the registry's labels as the reader gets them --------------------------------------------------------------

_LABEL_RE = re.compile(r"\[(G\d{1,2})\]|\((G\d{1,2})\)|(?<![\w/.-])(G\d{1,2})(?![\w/-])")


def reference(r: Dict[str, Any]) -> str:
    """The ruling's reference for the prose -- «Cass. pen., Sez. 5, n. 1234/2025, 12.03.2025», its date when held.
    v79.19.35 (row 141): no date while PRINT_DATES is off («Cass. pen., Sez. 5, n. 1234/2025»)."""
    e = undated(r.get("estremi"))
    e = re.sub(r"\s*\(data n\.d\.\)$", "", e)
    return re.sub(r"\s*\((\d{2}\.\d{2}\.\d{4})\)$", r", \1", e)


def labels_out(text: str, record: Optional[Dict[str, Any]], log: Optional[List[str]] = None) -> str:
    """v79 (F1): every registry label the writer emits («[G1]», «(G1)», «G1») replaced by its ruling's reference; a
    label no registry ruling holds drops its sentence (logged)."""
    from .lawyer_method import _by_sentence
    if not text or not _LABEL_RE.search(text):
        return text or ""
    kept = (record or {}).get("kept") or []

    def ruling(label: str) -> Optional[Dict[str, Any]]:
        i = int(label[1:])
        return kept[i - 1] if 1 <= i <= len(kept) else None

    def review(sentence: str) -> str:
        found = [next(g for g in m.groups() if g) for m in _LABEL_RE.finditer(sentence)]
        if not found:
            return sentence
        if any(ruling(x) is None for x in found):
            if log is not None:
                log.append(f"{', '.join(found)}: {sentence[:120]}")
            return ""
        return _LABEL_RE.sub(lambda m: f"({reference(ruling(m.group(2)))})" if m.group(2)
                             else reference(ruling(m.group(1) or m.group(3))), sentence)
    return _by_sentence(text, review)


# --- v79 (F3): the nightly's check of the rulings as printed ---------------------------------------------------------------

_HEADLESS_RE = re.compile(r"\bSez\.\s*(?:Un\.|\d{1,2})|\bn\.\s*\d{1,6}\s*/\s*(?:19|20)\d{2}\b")
_ACT_BEFORE_RE = re.compile(r"(?:d\.\s?lgs\.?|d\.\s?p\.\s?r\.|d\.\s?l\.|legge|l\.|decreto|reg\.|regolamento|dpr|"
                            r"direttiva|circolare|delibera|provvedimento|\(ue\)|\(ce\))[^.;]{0,12}$", re.IGNORECASE)


# v79.9 (D4): a court's head before the number -- the Cassazione's, and the other courts' a writer may cite whole
_COURT_HEAD_RE = re.compile(r"Cass\.|Cassazione|Corte\s+cost|C\.\s*cost|Cons\.\s*St|Consiglio\s+di\s+Stato|C\.\s*giust|"
                            r"Corte\s+(?:di\s+giustizia|EDU|europea|d['’]appello|dei\s+conti)|CGUE|T\.?\s?A\.?\s?R\.?\b|"
                            r"Trib\.|Tribunale|App\.\s", re.IGNORECASE)
# the whole headless reference, to remove: «(Sez. 4, n. 29558/2025, Rv. 123-01)», «4, n. 29558/2025», «Sez. 5»;
# v79.12.7 (item 7): its date too («Sez. 4, n. 37437/2025, 11.04.2025)» left «11.04.2025)» behind -- the date forms are
# data/text_hygiene.json «headless_dates»)
@lru_cache(maxsize=1)
def _headless_span_re() -> "re.Pattern":
    from . import text_hygiene
    date = text_hygiene.date_pattern()
    # (review) the tails a reference carries, after a comma or a word: «Rv. 288123 - 01», «dep. 11.04.2025», «del / ud. /
    # udienza / in data / depositata il 11.04.2025», the date alone after a comma; «sent. n.», «ord. n.» before the number
    lead = r"(?i:(?:del|dell['’]|ud\.|udienza(?:\s+del)?|in\s+data|dep\.|depositat\w*(?:\s+(?:il|in\s+data))?)\s*)"
    rv = r"(?i:Rv\.?\s*\d+(?:\s*-\s*\d+)?)"
    tail = (r"(?:\s*,\s*(?:" + rv + r"|(?i:dep\.)\s*[\d./]+|" + lead + r"?" + date + r")|\s+" + lead + date +
            r"|\s+" + rv + r")")
    return re.compile(
        r"\s*[(\[]?\s*(?:(?:Sez\.\s*(?:Un\.|\d{1,2}(?:-\d)?)|\d{1,2}(?:-\d)?)\s*,\s*)?"
        r"(?:(?i:sent(?:enza)?\.?|ord(?:inanza)?\.?)\s*)?n\.\s*\d{1,6}\s*/\s*(?:19|20)\d{2}"
        r"(?:\s*\([^)]{0,24}\))?" + tail + r"*"
        r"\s*[)\]]?(?:\s*,(?=\s))?|"
        r"\s*[(\[]?\s*Sez\.\s*(?:Un\.|\d{1,2}(?:-\d)?)\s*[)\]]?(?=[\s,.;:]|$)")


def headless(text: str) -> List[Tuple[int, int]]:
    """v79.9 (D4): the spans of every ruling reference printed without its head («Sez. 4, n. 29558/2025» with no
    «Cass. pen.» before it; a law's number -- «d.lgs. n. 23/2015» -- is none). v79.12.7 (item 7): with its date."""
    spans = []
    for m in _headless_span_re().finditer(text or ""):
        core = _HEADLESS_RE.search(m.group(0))
        if not core:
            continue
        at = m.start() + core.start()
        before = (text or "")[max(0, at - 45):at]
        if _COURT_HEAD_RE.search(before) or _ACT_BEFORE_RE.search(before):
            continue
        spans.append((m.start(), m.end()))
    return spans


def printed_problems(answer: str) -> List[str]:
    """v79 (F3): what the parere must not show -- a registry label («G1»), the PDF's stamp, a ruling's citation without
    its head («Sez. 5, n. 12/2025» with no «Cass.» before it)."""
    out = [f"etichetta {m.group(0)}" for m in _LABEL_RE.finditer(answer or "")]
    out += ["timbro «copia non ufficiale»" for _ in STAMP_RE.finditer(answer or "")]
    out += [f"timbro della firma «{m.group(0).strip()[:40]}»" for m in SIGNATURE_RE.finditer(answer or "")]
    out += [f"citazione senza la testa: «{(answer or '')[a:b + 10].strip()}»" for a, b in headless(answer or "")]
    from . import text_hygiene              # v79.12.7 (item 7): a date left without its reference («11.04.2025)»)
    out += [f"data senza la pronuncia: «{(answer or '')[a:b].strip()}»" for a, b in text_hygiene.orphan_dates(answer or "")]
    return out


def sentences(text: str) -> List[str]:
    from . import sentence_split
    return [s for s in (_plain(x) for x in sentence_split.split(strip_stamp(text or ""), _SPLIT_RE)) if s]


def candidate_sentences(text: str, elements: Sequence[Dict[str, Any]], article: str,
                        counts: Optional[Dict[str, int]] = None, article_text: str = "") -> List[str]:
    """The SENTENCES_PER_RULING sentences of a citing section nearest to the elements (noun overlap), in their order in
    the text; too short or too long ones never. v79.7 (item 4): naming the article adds nothing -- a sentence is the
    element's by its nouns; counts: per filter, the sentences it dropped (sentence_filter). v79.19.35 (row 139): a
    sentence with a bracket never closed cut at the sentence end before it first (counted «bracket_cut»);
    article_text: the article's own text (sentence_filter)."""
    scored = []
    for i, s in enumerate(sentences(text)):
        cut = cut_open_bracket(s)
        if cut != s and counts is not None:
            counts["bracket_cut"] = counts.get("bracket_cut", 0) + 1
        s = cut
        failed = sentence_filter(s, elements, article_text)
        if failed:
            if counts is not None:
                counts[failed] = counts.get(failed, 0) + 1
            continue
        scored.append((overlap(s, elements), i, s))
    best = sorted(scored, key=lambda x: (-x[0], x[1]))[:SENTENCES_PER_RULING]
    return [s for _, _, s in sorted((x for x in best if x[0] > 0), key=lambda x: x[1])]


def link_material(short: Sequence[Dict[str, Any]], case: str = "") -> str:
    parts = [f"CASO (per orientarti, non per scegliere le frasi):\n{_plain(case)[:1500]}"] if case else []
    for i, r in enumerate(short, 1):
        r["_pid"] = f"P{i}"
        els = "\n".join(f"  [{e['id']}] {_plain(e.get('text'))[:200]}" for e in r["elements"])
        frasi = "\n".join(f"  [P{i}.{k}] {s}" for k, s in enumerate(r["candidates"], 1))
        parts.append(f"PRONUNCIA [P{i}] — art. {r['article']}\nELEMENTI:\n{els or '  (nessuno)'}\nFRASI:\n"
                     f"{frasi or '  (nessuna)'}")
    return "\n\n".join(parts)


def default_call(messages: Sequence[Any], max_tokens: int) -> Any:
    from . import defensive_generation as dg
    return dg._chat_json(list(messages), max_tokens=max_tokens, temperature=0)


def link(short: List[Dict[str, Any]], case: str = "", call: Optional[Callable] = None) -> Dict[str, Any]:
    """The linking call over the shortlist, its answer applied in place: r["passage"] (our sentence, verbatim),
    r["element_id"], r["pertinenza"], r["verso"]. {"ok", "seconds", "error"}."""
    from langchain_core.messages import HumanMessage, SystemMessage
    if not short:
        return {"ok": True, "seconds": 0.0}
    messages = [SystemMessage(content=_LINK_SYSTEM), HumanMessage(content=link_material(short, case))]
    t0 = time.time()
    try:
        raw = (call or default_call)(messages, LINK_TOKENS)
    except Exception as exc:        # noqa: BLE001 -- no call: ranked by overlap, estremi only, every point to verify
        return {"ok": False, "seconds": round(time.time() - t0, 1), "error": f"{type(exc).__name__}: {exc}"[:200]}
    raw = raw if isinstance(raw, dict) else {}
    for r in short:
        got = raw.get(r["_pid"]) if isinstance(raw.get(r["_pid"]), dict) else {}
        sid = str(got.get("frase") or "").strip().strip("[]")
        m = re.fullmatch(rf"{r['_pid']}\.(\d+)", sid)
        k = int(m.group(1)) if m else 0
        r["passage"] = r["candidates"][k - 1] if 1 <= k <= len(r["candidates"]) else ""
        r["_empty"] = "" if r["passage"] else "no_principle"
        ids = {e["id"] for e in r["elements"]}
        el = str(got.get("elemento") or "").strip().strip("[]").upper()
        r["element_id"] = el if el in ids else (r["elements"][0]["id"] if r["passage"] and len(ids) == 1 else "")
        graded_on = next((e for e in r["elements"] if e["id"] == r["element_id"]), None)
        if r["passage"] and not r.get("rescued") and (graded_on is None or not quotable(r["passage"], graded_on)):
            r["passage"], r["element_id"] = "", ""          # v78: no rule on that element -- the estremi alone
            r["_empty"] = "off_element"                      # v79.7: its nouns are not the graded element's
        try:
            r["pertinenza"] = max(0, min(2, int(got.get("pertinenza"))))
        except (TypeError, ValueError):
            r["pertinenza"] = None
        verso = _plain(got.get("verso")).lower()
        r["verso"] = verso if verso in (FOR, AGAINST, NEUTRAL) else NEUTRAL
    return {"ok": bool(raw), "seconds": round(time.time() - t0, 1)}



# --- 4b. the passage chosen by sentence number (79.19.40.46.1, part 4, PASSAGE_BY_NUMBERS) -----------------------------

def numbered_sentences(text: str, label: str, counts: Optional[Dict[str, int]] = None,
                       cap: Optional[int] = None) -> List[str]:
    """The ruling's citing section cleaned as today (stamp, page marks, signature: strip_stamp) and split as today
    (sentences; a bracket never closed cut as candidate_sentences cuts it), each sentence kept unless it fails «length»
    or «damaged» (counted) -- the only two filters left. At most PASSAGE_SENTENCES_MAX: the window around the first
    sentence that names the article (names_article), else the first ones. Index i is P(i+1). 79.19.40.77: cap -- that
    many at most in place of PASSAGE_SENTENCES_MAX (RULINGS_PASSAGE_BY_MODEL, RULINGS_BY_ISSUE)."""
    lo, hi = SENTENCE_CHARS
    kept: List[Tuple[int, str]] = []
    first = None
    for i, s in enumerate(sentences(text)):
        if first is None and names_article(s, label):
            first = i
        cut = cut_open_bracket(s)
        if cut != s and counts is not None:
            counts["bracket_cut"] = counts.get("bracket_cut", 0) + 1
        failed = "length" if not lo <= len(cut) <= hi else "damaged" if damaged(cut) else ""
        if failed:
            if counts is not None:
                counts[failed] = counts.get(failed, 0) + 1
            continue
        kept.append((i, cut))
    n = cap if cap and cap > 0 else passage_sentences_max()
    if len(kept) <= n:
        return [s for _, s in kept]
    if first is None:
        return [s for _, s in kept[:n]]
    at = next((j for j, (i, _) in enumerate(kept) if i >= first), len(kept) - 1)
    start = max(0, min(at - n // 2, len(kept) - n))
    return [s for _, s in kept[start:start + n]]


def _question_text(q: Any) -> str:
    if isinstance(q, dict):
        return _plain(q.get("text") or q.get("domanda") or q.get("question") or "")
    return _plain(q)


def passage_article_part(label: str, rubrica: str, text: str, elements: Sequence[Dict[str, Any]],
                         questions: Sequence[Any], facts: Sequence[Dict[str, Any]], case: str = "") -> str:
    """The call's fixed part: the article (label, rubrica, its text), its elements with their ids, the case's questions
    and its sentences as the fit receives them (applicability.facts_input: id, certainty, text)."""
    els = "\n".join(f"  [{e['id']}] {_plain(e.get('text'))}" for e in elements if e.get("id"))
    asked = "\n".join(f"  - {x}" for x in (_question_text(q) for q in questions or []) if x)
    if facts:
        fatti = "\n".join(f"  {f.get('id')} ({f.get('certainty') or ''}) {_plain(f.get('text'))}" for f in facts)
    else:
        fatti = f"  {_plain(case)}" if case else PASSAGE_NONE["facts"]
    return PASSAGE_ARTICLE_TEMPLATE.format(label=label, rubrica=f" — {rubrica}" if rubrica else "", text=_plain(text),
                                           elements=els or PASSAGE_NONE["elements"],
                                           questions=asked or PASSAGE_NONE["questions"], facts=fatti)


def passage_ruling_part(k: int, r: Dict[str, Any]) -> str:
    frasi = "\n".join(f"  [P{i}] {s}" for i, s in enumerate(r.get("numbered") or [], 1))
    return PASSAGE_RULING_TEMPLATE.format(k=k, estremi=r.get("estremi") or "", sentences=frasi or PASSAGE_NONE["sentences"])


def _tokens(chars: int) -> int:
    return -(-int(chars) // PASSAGE_CHARS_PER_TOKEN)


def passage_batches(fixed: str, rulings_: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """One article's rulings in calls that fit the context budget (passage_budget_tokens): in their order, a call
    closed when the next ruling would not fit (its sentences and its reply's tokens); never a sentence cut. A ruling
    alone over the budget still goes, alone."""
    budget = passage_budget_tokens()
    base = _tokens(len(PASSAGE_SYSTEM) + len(fixed))
    out: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    used = base
    for r in rulings_:
        need = _tokens(len(passage_ruling_part(len(cur) + 1, r)) + 2) + PASSAGE_REPLY_TOKENS
        if cur and used + need > budget:
            out.append(cur)
            cur, used = [], base
        cur.append(r)
        used += need
    if cur:
        out.append(cur)
    return out


def passage_reply(r: Dict[str, Any], got: Any, counts: Dict[str, int]) -> str:
    """The reply for one ruling, checked in code, in place: r["passage"] the numbered sentence the P id names, word for
    word, or "" -- «frase» null: counted null; missing or an id it does not hold: counted bad_id, never repaired from
    the reply's other words. r["element_id"] one of the article's ids, else "" (one element alone: it, with a
    passage). 79.19.40.46.2 (part 1): «pertinenza» and «verso» read exactly as link() reads them (a pertinenza out of
    0..2 clamped, one not a number None; a verso out of the three neutral). The outcome: «picked», «null», «bad_id»."""
    numbered = r.get("numbered") or []
    r.update(passage="", element_id="", pertinenza=None, verso=NEUTRAL, _empty="", passage_perche="")
    if not isinstance(got, dict) or "frase" not in got:
        outcome = "bad_id"
    elif got.get("frase") is None or str(got.get("frase")).strip().lower() in ("", "null", "none"):
        outcome = "null"
    else:
        m = re.fullmatch(r"\[?P(\d+)\]?", str(got.get("frase")).strip(), re.IGNORECASE)
        k = int(m.group(1)) if m else 0
        outcome = "picked" if 1 <= k <= len(numbered) else "bad_id"
        if outcome == "picked":
            r["passage"] = numbered[k - 1]
    counts[outcome] += 1
    if isinstance(got, dict):
        try:
            r["pertinenza"] = max(0, min(2, int(got.get("pertinenza"))))
        except (TypeError, ValueError):
            r["pertinenza"] = None
        verso = _plain(got.get("verso")).lower()
        r["verso"] = verso if verso in (FOR, AGAINST, NEUTRAL) else NEUTRAL
    if isinstance(got, dict):
        r["passage_perche"] = _plain(got.get("perche"))
        ids = [e["id"] for e in r.get("elements") or [] if e.get("id")]
        el = str(got.get("elemento") or "").strip().strip("[]").upper()
        if el and el not in ids:
            counts["bad_element"] += 1
        r["element_id"] = el if el in ids else (ids[0] if r["passage"] and len(ids) == 1 else "")
    return outcome


def passage_fingerprint(ctx: Dict[str, Any]) -> str:
    """79.19.40.46.2 (part 2): the case's sentences and questions the passage call reads, as one fingerprint."""
    material = {"sentences": [[str(f.get("id")), str(f.get("certainty") or ""), _plain(f.get("text"))]
                              for f in ctx.get("sentences") or [] if isinstance(f, dict)],
                "asked": [_question_text(q) for q in ctx.get("asked") or []],
                "case": "" if ctx.get("sentences") else _plain(ctx.get("case"))}
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def passage_key(r: Dict[str, Any], fingerprint: str) -> str:
    """79.19.40.46.2 (part 2): a ruling's chosen passage is the answer's under its section(s), the article and the
    case's fingerprint."""
    return "|".join([str(r.get("article") or ""), "+".join(str(x) for x in r.get("sections") or []), fingerprint])


def pick_by_numbers(short: List[Dict[str, Any]], ctx: Dict[str, Any], records: Dict[str, Any],
                    article_texts: Dict[str, str], call: Optional[Callable] = None) -> Dict[str, Any]:
    """79.19.40.46.1 (part 4): the shortlisted rulings' passages chosen by number -- one call per article (its rulings
    together; split over more calls when they do not fit the context budget), the articles' calls at once (each
    bounded as the linking call is: the client's request timeout -- build has no deadline of its own). In place:
    passage, element_id, passage_perche, pertinenza None, verso neutral. {"ok", "seconds", "log"}: the log
    passage_by_numbers {articles, rulings, sentences_shown, picked, null, bad_id, calls, split_calls, seconds}."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from langchain_core.messages import HumanMessage, SystemMessage
    t0 = time.time()
    counts = {"picked": 0, "null": 0, "bad_id": 0, "bad_element": 0}
    # 79.19.40.46.2 (part 2): a ruling already chosen in this answer (ctx «passage_cache», the answer's) is reused
    cache = ctx.get("passage_cache") if isinstance(ctx.get("passage_cache"), dict) else None
    fingerprint = passage_fingerprint(ctx) if cache is not None else ""
    reused = 0
    by_article: Dict[str, List[Dict[str, Any]]] = {}
    for r in short:
        got = cache.get(passage_key(r, fingerprint)) if cache is not None else None
        if isinstance(got, dict):
            r.update({k: got.get(k) for k in PASSAGE_CACHED}, _empty="")
            reused += 1
            continue
        by_article.setdefault(r["article"], []).append(r)
    jobs: List[Tuple[str, List[Dict[str, Any]], List[Any]]] = []
    split = 0
    for label, rs in by_article.items():
        rec = records.get(label) or {}
        fixed = passage_article_part(label, str(rec.get("rubrica") or ""), article_texts.get(label, ""),
                                     rs[0].get("elements") or [], ctx.get("asked") or [], ctx.get("sentences") or [],
                                     str(ctx.get("case") or ""))
        batches = passage_batches(fixed, rs)
        split += len(batches) - 1
        for b in batches:
            human = fixed + "\n\n" + "\n\n".join(passage_ruling_part(k, r) for k, r in enumerate(b, 1))
            jobs.append((label, b, [SystemMessage(content=PASSAGE_SYSTEM), HumanMessage(content=human)]))
    errors: List[str] = []

    def run(job):
        _, b, messages = job
        return (call or default_call)(messages, PASSAGE_REPLY_TOKENS * len(b) + 100)
    results: List[Any] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="passage_by_numbers") as pool:
            futures = [pool.submit(contextvars.copy_context().run, run, j) for j in jobs]
            for f in futures:
                try:
                    results.append(f.result())
                except Exception as exc:    # noqa: BLE001 -- a call failing: its rulings without a passage
                    results.append(exc)
    ok = False
    for (label, b, _), raw in zip(jobs, results):
        if isinstance(raw, Exception):
            errors.append(f"{label}: {type(raw).__name__}: {raw}"[:200])
            for r in b:
                r.update(passage="", element_id="", pertinenza=None, verso=NEUTRAL, _empty="", passage_perche="")
            continue
        ok = True
        raw = raw if isinstance(raw, dict) else {}
        for k, r in enumerate(b, 1):
            if passage_reply(r, raw.get(f"D{k}"), counts) != "bad_id" and cache is not None:
                cache[passage_key(r, fingerprint)] = {k_: r.get(k_) for k_ in PASSAGE_CACHED}
    log = {"articles": len({r["article"] for r in short}), "rulings": len(short), "reused": reused,
           "sentences_shown": sum(len(r.get("numbered") or []) for r in short),
           "picked": counts["picked"], "null": counts["null"], "bad_id": counts["bad_id"],
           "bad_element": counts["bad_element"], "calls": len(jobs), "split_calls": split,
           "verso": {v: sum(1 for r in short if r.get("verso") == v) for v in (FOR, AGAINST, NEUTRAL)},
           "seconds": round(time.time() - t0, 2), **({"errors": errors} if errors else {})}
    return {"ok": ok or not jobs or bool(reused), "seconds": log["seconds"], "log": log}

# --- 5. the orientations -----------------------------------------------------------------------------------------------------

def orientation(element: Dict[str, Any], kept: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One controverted point: its kept passages on the element, counted for and against its integration."""
    on = [r for r in kept if r.get("element_id") == element["id"] and r.get("passage")]
    n_for = sum(1 for r in on if r.get("verso") == FOR)
    n_against = sum(1 for r in on if r.get("verso") == AGAINST)
    tot = n_for + n_against
    out = {"element_id": element["id"], "article": element["article"], "element": _plain(element.get("text")),
           "for": n_for, "against": n_against, "rulings": [r["estremi"] for r in on]}
    if tot >= MIN_ORIENTATION and n_for != n_against:
        side = FOR if n_for > n_against else AGAINST
        out.update(status="prevalente", side=side)
    else:
        out.update(status="da_verificare")
    return out


def orientation_line(o: Dict[str, Any]) -> str:
    head = f"- «{o['element'][:160]}» (art. {o['article']}): "
    if o["status"] == "prevalente":
        n, m = (o["for"], o["against"]) if o["side"] == FOR else (o["against"], o["for"])
        other = AGAINST if o["side"] == FOR else FOR
        tot = o["for"] + o["against"]
        text = (PREVALENT.format(side=SIDES[o["side"]], n=n, tot=tot, other=SIDES[other], m=m) if m
                else UNANIMOUS.format(side=SIDES[o["side"]], n=n, tot=tot))
        return head + text + "."
    listed = "; ".join(undated(x) for x in o["rulings"])       # v79.19.35 (row 141)
    return head + TO_VERIFY + (f" (pronunce: {listed})" if listed else " (nessuna pronuncia del corpus sul punto)") + "."


# --- the answer's registry -----------------------------------------------------------------------------------------------------

def _live(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import lawyer_method
    return [r for r in lawyer_method._live(rec) if r.get("id")]


def controverted(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The elements a candidate thesis contests, each with its article: [{id, text, article}], in the record's order."""
    from . import lawyer_method
    records = ctx.get("records") or {}
    cands = ctx.get("candidates") or lawyer_method.thesis_candidates(ctx)
    wanted = {i for c in cands for i in c.get("contesta") or []}
    return [{**r, "article": label} for label, rec in records.items() for r in _live(rec) if r["id"] in wanted]


FETCH_WORKERS = 6           # v79.19.29 (C2): the records' rulings fetched at once (prefetch)


def record_units(ctx: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, Tuple[str, str]]]:
    """v79.19.29 (C2): [(label, (doc id, number))] of each record a row holds -- the units build fetches, in its order."""
    from .topic_groups import unit_key
    from .topic_step import _code
    _key = lambda ref: (str(ref[0]), _code(ref[1]))
    by_label_rows = {}
    for row in rows or []:
        if row.get("_article") and all(unit_key(row)):
            by_label_rows.setdefault(_key(row["_article"]), row)
    out = []
    for label in (ctx.get("records") or {}):
        row = by_label_rows.get(_key(tuple(str(label).partition(" ")[::2])))
        if row is not None:
            out.append((label, tuple(unit_key(row))))
    return out


def prefetch(ctx: Dict[str, Any], rows: Sequence[Dict[str, Any]], driver, database: str,
             workers: int = FETCH_WORKERS) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    """v79.19.29 (C2): {(doc id, number): fetch's result} for every record's unit, the fetches `workers` at once
    (defensive_generation.graph_parallel, each on its own read session); a fetch that fails is left out (build fetches
    it itself). Empty with no driver."""
    from . import defensive_generation as dg
    units = list(dict.fromkeys(unit for _, unit in record_units(ctx, rows)))
    got = dg.graph_parallel(driver, database, [lambda own, u=u: fetch(own, *u) for u in units], workers=workers)
    return {u: g for u, g in zip(units, got) if not isinstance(g, Exception)}


def build(ctx: Dict[str, Any], rows: Sequence[Dict[str, Any]], session, call: Optional[Callable] = None,
          landmarks: Optional[Dict[str, List[Dict[str, str]]]] = None,
          prefetched: Optional[Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """The answer's rulings record: {"kept": [...], "orientations": [...], "landmarks": {...}, "log": {...}}, logged as
    rulings_for_record. rows: the answer's article rows (each record's (doc id, number) is read from them). v79.19.29
    (C2): prefetched -- prefetch's results, read in place of each unit's fetch (one it lacks fetched here)."""
    from .topic_groups import unit_key
    from .topic_step import _code
    _key = lambda ref: (str(ref[0]), _code(ref[1]))               # interactive_flow._key, without its imports
    _parse_label = lambda label: tuple(str(label).partition(" ")[::2])
    records = ctx.get("records") or {}
    disputed = controverted(ctx)
    similar = {str(x) for x in ctx.get("similar_rulings") or []}     # 79.19.40.7 (item 3): the case's similarity map
    by_label_rows = {}
    for row in rows or []:
        if row.get("_article") and all(unit_key(row)):
            by_label_rows.setdefault(_key(row["_article"]), row)
    log: Dict[str, Any] = {"articles": {}, "estremi": {"parsed": 0, "unparsed": 0, "section_unmapped": 0},
                           "passages": {"quoted": 0, "none": 0}, "orientation": {"computed": 0, "da_verificare": 0},
                           "sections_confirmed": bool(sections_map().get("confirmed"))}
    t0 = time.time()
    shortlist: Dict[str, List[Dict[str, Any]]] = {}
    preselected: Dict[str, Tuple[List[Dict[str, Any]], str]] = {}
    article_texts: Dict[str, str] = {}          # v79.19.35 (row 139): each record's own text
    elements_of: Dict[str, List[Dict[str, Any]]] = {}
    for label, rec in records.items():
        row = by_label_rows.get(_key(_parse_label(label)))
        art_log = log["articles"].setdefault(label, {"found": 0, "linked": 0, "unparsed": 0, "off_rubrica": 0,
                                                            "in_map": 0, "kept_in_map": 0,
                                                            "graded": 0, "kept": 0, "passages": 0,
                                                            "filters": {f: 0 for f in FILTERS}})
        if row is None:
            art_log["unread"] = True
            continue
        doc, num = unit_key(row)
        found = prefetched[(doc, num)] if (doc, num) in (prefetched or {}) else fetch(session, doc, num)
        art_log["found"] = len(found)
        elements = [{**r, "article": label} for r in _live(rec)]
        mine = [e for e in disputed if e["article"] == label] or elements
        elements_of[label] = mine           # 79.19.40.35 (part 6): the old article's rulings read on the same
        article_texts[label] = str((row.get("s") or {}).get("plain_text") or row.get("_passage") or "")    # row 139
        cands = []
        for g in found.values():
            if not g["linked"]:
                continue
            art_log["linked"] += 1
            p = parse_estremi(g["file_name"])
            if p is None:
                art_log["unparsed"] += 1
                log["estremi"]["unparsed"] += 1
                continue
            log["estremi"]["parsed"] += 1
            if not on_rubrica(g["abstract"], str(rec.get("rubrica") or "")):
                art_log["off_rubrica"] += 1          # v78: its abstract is not on the article: dropped for it
                art_log["filters"]["rubrica"] += 1
                continue
            if not chamber(p):
                log["estremi"]["section_unmapped"] += 1
            when = dated(g, p)              # v79.12.5 (item 9): date_enacted, else the ruling's name
            in_map = g["id"] in similar
            art_log["in_map"] += in_map
            cands.append({"id": g["id"], "article": label, "estremi": render_estremi(p, when), "in_map": in_map,
                          "su": sezioni_unite(p), "date": when,
                          "score": overlap(g["abstract"], mine), "sections": g["sections"], "elements": mine,
                          "parsed": p})
        preselected[label] = (sorted(cands, key=_order_key), str(rec.get("rubrica") or ""))
    # v79.8: the shortlist from the rulings that hold a quotable sentence -- PRESELECT_PER_ARTICLE read, by rank, those
    # with a candidate sentence first (before, the GRADED_PER_ARTICLE best abstracts were read and nothing else: 582's
    # quotable sentences sat in rulings ranked lower, and §5 printed none)
    body = texts(session, [x for ranked, _ in preselected.values() for r in ranked[:PRESELECT_PER_ARTICLE]
                           for x in r["sections"]])
    log["signatures_stripped"] = sum(len(SIGNATURE_RE.findall(t or "")) for t in body.values())     # v79.8
    fixing = line_fixed()                       # 79.19.40.33 (part 1)
    line_pool: Dict[str, List[Dict[str, Any]]] = {}
    for ranked, _ in preselected.values():      # v79.12.5 (item 9): no date yet -- the ruling's own, in its text read
        for r in ranked[:PRESELECT_PER_ARTICLE]:
            if r.get("date") is None:
                when = own_date(" ".join(body.get(x) or "" for x in r["sections"]), r["parsed"]["year"])
                if when:
                    r["date"], r["estremi"] = when, render_estremi(r["parsed"], when)
                    log["dates_from_text"] = log.get("dates_from_text", 0) + 1
    numbers = passage_by_numbers()             # 79.19.40.46.1 (part 4)
    for label, (ranked, rubrica) in preselected.items():
        counts = log["articles"][label]["filters"]
        civil = civil_label(label)
        for r in ranked[:PRESELECT_PER_ARTICLE]:
            if numbers:         # the sentences numbered; the patterns' candidates only for RULINGS_LINE_FIXED's set
                section = " ".join(body.get(x) or "" for x in r["sections"])
                r["numbered"] = numbered_sentences(section, label, counts)
                found = candidate_sentences(section, r["elements"], r["article"], {}, article_texts.get(label, "")) \
                    if fixing else []
                if civil and penal_ruling(r):   # a criminal ruling on a civil record: kept only naming its institution
                    found = [x for x in found if names_institution(x, rubrica)]
                    if not any(names_institution(x, rubrica) for x in r["numbered"]):
                        r["penal_off"] = True
                        counts["penal_on_civil"] += 1
                r["candidates"] = found
                continue
            found = candidate_sentences(" ".join(body.get(x) or "" for x in r["sections"]), r["elements"],
                                        r["article"], counts, article_texts.get(label, ""))
            if civil and penal_ruling(r):         # v79.8: a criminal ruling on a civil record only naming its institution
                named = [x for x in found if names_institution(x, rubrica)]
                counts["penal_on_civil"] += len(found) - len(named)
                found = named
                if not named:           # v79.9 (D4): nor printed with its estremi alone -- the ruling goes, counted
                    r["penal_off"] = True       # too (1458's leak: its sentences were dropped, the ruling stayed
                    counts["penal_on_civil"] += 1       # ranked and was printed bare)
            r["candidates"] = found
        for r in ranked[PRESELECT_PER_ARTICLE:]:        # past the read ones: never read, so never naming it
            if civil and penal_ruling(r):
                r["penal_off"] = True
        # v79.12.1: filtered inside the read set and inside the rest, never re-sliced after filtering -- before, a
        # dropped read ruling let an unread one slide into head without its "candidates" (KeyError; the isolated step
        # lost the whole rulings record)
        head = [r for r in ranked[:PRESELECT_PER_ARTICLE] if not r.get("penal_off")]
        tail = [r for r in ranked[PRESELECT_PER_ARTICLE:] if not r.get("penal_off")]
        ordered = [r for r in head if r["candidates"]] + [r for r in head if not r["candidates"]] + tail
        log["articles"][label]["with_sentences"] = sum(1 for r in head if r["candidates"])
        if numbers:             # 79.19.40.46.1 (part 4): the order key alone -- no sentence-holding ruling first
            ordered = head + tail
            log["articles"][label]["with_sentences"] = sum(1 for r in head if r.get("numbered"))
        if fixing:                  # 79.19.40.33 (part 1): before any model call, the set each line article may get
            line_pool[label] = [fixed_entry(r) for r in head if r["candidates"]]
        shortlist[label] = ordered[:GRADED_PER_ARTICLE]
        counts["rank_demoted"] += sum(1 for r in ordered[GRADED_PER_ARTICLE:] if demoted(r.get("parsed")))
        counts["shortlist_cut"] += sum(1 for r in ordered[GRADED_PER_ARTICLE:] if not demoted(r.get("parsed")))
    if fixing and succession_on():          # 79.19.40.35 (part 6): the replaced article's rulings, after the own
        rows_ = successions()
        for label in list(line_pool):
            row = succession_of(label, rows_)
            if row is None:
                continue
            own = line_pool[label]
            try:
                added = succession_entries(session, label, row, str((records.get(label) or {}).get("rubrica") or ""),
                                           elements_of.get(label) or [], article_texts.get(label, ""),
                                           [str(e.get("id")) for e in own], log["articles"][label]["filters"])
                error = ""
            except Exception as exc:        # noqa: BLE001 -- the old article's rulings never fail the record
                added, error = [], f"{type(exc).__name__}: {exc}"[:200]
            line_pool[label] = own + added
            entry_log = {"article": label, "old": side_label(row["old"]), "own": len(own), "added": len(added),
                         "status": str(row.get("status") or "draft"), **({"error": error} if error else {})}
            log.setdefault("succession", []).append(entry_log)
            _log(SUCCESSION_EVENT, entry_log)
    short = round_robin(shortlist, SHORTLIST_MAX)
    for label, v in shortlist.items():          # v79.7: past the answer's shortlist, by rank or by the cap
        for r in v:
            if r not in short:
                art_log = log["articles"][label]["filters"]
                art_log["rank_demoted" if demoted(r.get("parsed")) else "shortlist_cut"] += 1
    for r in short:
        r.setdefault("candidates", [])
    if not numbers and passage_by_model():      # 79.19.40.77 (part 2): no candidate sentence -- its sentences numbered
        unread = [x for r in short if not r["candidates"] for x in r.get("sections") or [] if x not in body]
        if unread:                              # a ruling past the read ones: its text read now
            body.update(texts(session, unread))
        log[RESCUE_EVENT] = rescue(short, body, ctx.get("case") or "")
        _log(RESCUE_EVENT, log[RESCUE_EVENT])
    if numbers:                 # 79.19.40.46.1 (part 4): one call per article, the passage by its P id
        for r in short:
            r.setdefault("numbered", [])
        call_log = pick_by_numbers(short, ctx, records, article_texts, call)
        log[PASSAGE_EVENT] = call_log.pop("log")
    else:
        call_log = link(short, ctx.get("case") or "", call)
    log["link_call"] = call_log
    by_article: Dict[str, List[Dict[str, Any]]] = {}
    dropped = []
    for r in short:
        if call_log.get("ok") and r.get("pertinenza") == 0:
            dropped.append(r["estremi"])
            log["articles"][r["article"]]["filters"]["unrelated"] += 1
            continue
        if call_log.get("ok") and r.get("_empty"):
            log["articles"][r["article"]]["filters"][r["_empty"]] += 1
        r["score"] = (r.get("score") or 0) + 3 * (r.get("pertinenza") or 0)
        if not call_log.get("ok"):
            r.update(passage="", element_id="", verso=NEUTRAL)
        by_article.setdefault(r["article"], []).append(r)
    if numbers:                 # 79.19.40.46.2 (part 1): the rulings dropped as unrelated, as the linking call drops
        log[PASSAGE_EVENT]["unrelated"] = sum(1 for r in short if call_log.get("ok") and r.get("pertinenza") == 0)
        _log(PASSAGE_EVENT, log[PASSAGE_EVENT])
    graded = {k: sorted(v, key=_order_key) for k, v in by_article.items()}         # the orientation's
    for k, v in graded.items():
        log["articles"][k]["graded"] = len(v)
    stages: Dict[str, Dict[str, int]] = {k: {"after_pertinence": len(v)} for k, v in graded.items()}   # .77 (part 4)
    # the printed: v79.8 -- a ruling with a quoted passage before one with the estremi alone (the order key after)
    for k in list(graded):                      # v79.9 (D4): the printed passage itself names the civil institution
        if civil_label(k):
            rubrica = str((records.get(k) or {}).get("rubrica") or "")
            off = [r for r in graded[k] if penal_ruling(r) and not (r.get("passage") and
                                                                     names_institution(r["passage"], rubrica))]
            log["articles"][k]["filters"]["penal_on_civil"] += len(off)
            graded[k] = [r for r in graded[k] if r not in off]
        stages[k]["after_penal_on_civil"] = len(graded[k])
    # v79.14.1 (item 8): a quoted passage that never names the record's institution (passage_names_institution) is no
    # ruling on the record -- dropped with its ruling, from §5 and from the orientation; counted
    irrelevant: List[Dict[str, str]] = []
    for k in list(graded):
        rubrica = str((records.get(k) or {}).get("rubrica") or "")
        off = [r for r in graded[k] if r.get("passage") and passage_names_institution(r["passage"], k, rubrica) is False]
        if off:
            log["articles"][k]["filters"]["off_institution"] += len(off)
            irrelevant += [{"article": k, "estremi": r.get("estremi") or "", "passage": str(r["passage"])[:160]}
                           for r in off]
            graded[k] = [r for r in graded[k] if r not in off]
        stages[k]["after_off_institution"] = len(graded[k])
    log["passage_irrelevant_dropped"] = irrelevant
    # 79.19.40.7 (item 3): a ruling of the case's similarity map before any other, then a quoted passage first
    kept_order = lambda r: (not r.get("in_map"), not r.get("passage"), _order_key(r))      # noqa: E731
    kept = round_robin({k: sorted(graded[k], key=kept_order)[:PER_ARTICLE]
                        for k in records if k in graded}, PER_ANSWER)
    # 79.19.40.30 (part 3a): the funnel's counts past the per-article ones -- sent to the linking call, left by it, left
    # by the civil and institution filters, of those with a quoted passage
    log["funnel"] = {"shortlisted": len(short), "linked_kept": sum(len(v) for v in by_article.values()),
                     "after_filters": sum(len(v) for v in graded.values()),
                     "with_passage": sum(1 for v in graded.values() for r in v if r.get("passage"))}
    log["similar_rulings"] = len(similar)
    log["date_nd"] = sum(1 for r in kept if r.get("date") is None)     # v79.12.5 (item 9): printed «data n.d.»
    for r in kept:
        log["articles"][r["article"]]["kept"] += 1
        log["articles"][r["article"]]["kept_in_map"] += bool(r.get("in_map"))
        log["articles"][r["article"]]["passages"] += bool(r.get("passage"))
        log["passages"]["quoted" if r.get("passage") else "none"] += 1
    orientations = [orientation(e, [r for v in graded.values() for r in v]) for e in disputed]
    for o in orientations:
        log["orientation"]["computed" if o["status"] == "prevalente" else "da_verificare"] += 1
    log["dropped_unrelated"] = dropped
    if log_whole():             # 79.19.40.77 (part 4): each article's funnel, stage by stage
        log["by_article"] = article_funnel(log, short, stages, kept, records)
    def entry(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: r.get(k) for k in ("id", "article", "estremi", "su", "element_id", "passage", "verso", "pertinenza",
                                      "in_map")} | {"date": r["date"].isoformat() if r.get("date") else None,
                                                    "element": next((_plain(e.get("text")) for e in r["elements"]
                                                                     if e["id"] == r.get("element_id")), "")} | \
            ({"rescued": True} if r.get("rescued") else {})          # 79.19.40.77 (part 2)
    out = {"kept": [entry(r) for r in kept],
           "orientations": orientations, "landmarks": landmarks or {}, "log": log}
    from . import found_listed      # 79.19.40.59 (part 6, FOUND_LISTED): every ruling past the filters, rank order
    if found_listed.enabled():
        out[found_listed.AFTER_FILTERS] = {k: [entry(r) for r in v] for k, v in graded.items()}
    if fixing:              # 79.19.40.33 (part 1): the rule-chosen set, every record article
        out["line_pool"] = line_pool
    if on_lines():          # 79.19.40.30 (part 3b): each article's rulings with a quoted passage, in the kept's order
        out["on_rule_pool"] = {k: [entry(r) for r in sorted(graded[k], key=kept_order) if r.get("passage")]
                               for k in records if k in graded}
    _log("rulings_for_record", log, (time.time() - t0) * 1000)
    _log("rulings_filters", filter_sums(log, short))       # 79.19.40.45 (part 4b): uncut (verbose_logger)
    return out


def article_funnel(log: Dict[str, Any], short: Sequence[Dict[str, Any]], stages: Dict[str, Dict[str, int]],
                   kept: Sequence[Dict[str, Any]], records: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """79.19.40.77 (part 4, RULINGS_LOG_WHOLE): {article: found, linked, off_rubrica, with_sentences (read rulings
    with a candidate sentence), shortlisted, shortlisted_with_sentence, rescued (part 2), after_pertinence (the linking
    call's «0» out), after_penal_on_civil, after_off_institution, kept (build's), kept_with_passage, filters (each
    FILTERS key's count), channel «article»} -- the build's own stages; the check's and the writer's are added later
    (rulings_by_issue.record_funnel, log_funnel)."""
    out: Dict[str, Dict[str, Any]] = {}
    for label in records:
        a = (log.get("articles") or {}).get(label) or {}
        mine = [r for r in short if r.get("article") == label]
        st = stages.get(label) or {}
        out[label] = {"channel": CHANNEL_ARTICLE, "unread": bool(a.get("unread")), "found": a.get("found", 0),
                      "linked": a.get("linked", 0), "off_rubrica": a.get("off_rubrica", 0),
                      "with_sentences": a.get("with_sentences", 0), "shortlisted": len(mine),
                      "shortlisted_with_sentence": sum(1 for r in mine if r.get("candidates") or r.get("numbered")),
                      "rescued": sum(1 for r in mine if r.get("rescued")),
                      "after_pertinence": st.get("after_pertinence", 0),
                      "after_penal_on_civil": st.get("after_penal_on_civil", st.get("after_pertinence", 0)),
                      "after_off_institution": st.get("after_off_institution", 0),
                      "kept": sum(1 for r in kept if r.get("article") == label),
                      "kept_with_passage": sum(1 for r in kept if r.get("article") == label and r.get("passage")),
                      "filters": dict(a.get("filters") or {})}
    return out


def filter_sums(log: Dict[str, Any], short: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """79.19.40.45 (part 4b, a diagnostic): the record's sums over its articles of every FILTERS key (no_principle and
    off_element among them), of «with_sentences», and the shortlisted rulings with no candidate sentence."""
    arts = [a for a in (log.get("articles") or {}).values() if isinstance(a, dict)]
    out: Dict[str, Any] = {f: sum(int((a.get("filters") or {}).get(f) or 0) for a in arts) for f in FILTERS}
    out["with_sentences"] = sum(int(a.get("with_sentences") or 0) for a in arts)
    out["shortlisted"] = len(short or [])
    out["shortlisted_no_sentence"] = sum(1 for r in short or [] if not (r.get("numbered") if "numbered" in r
                                                                         else r.get("candidates")))
    out["articles"] = len(arts)
    return out


# --- 6. what is printed, and what the calls receive ----------------------------------------------------------------------------

PAIR_POINT_LABEL = "criterio sul punto"     # 79.19.40.48 (ARTICLE_PAIRS, part 3): a pair's ruling, no quotation  «bozza»


def ruling_line(r: Dict[str, Any]) -> str:
    if r.get("pair_criterion") and r.get("passage"):        # 79.19.40.48: the card's words, never «passaggio» quoted
        return f"- {undated(r['estremi'])}, {PAIR_POINT_LABEL}: {_plain(r['passage'])}" + \
            ("" if _plain(r["passage"]).endswith((".", "!", "?")) else ".")
    return f"- {undated(r['estremi'])}" + (f", {PASSAGE_LABEL}: «{printed(r['passage'])}»" if r.get("passage") else "") + "."


def landmark_lines(landmarks: Dict[str, List[Dict[str, str]]]) -> List[str]:
    return [f"- art. {label}: {x['estremi']} — {x['principio']}" for label, items in (landmarks or {}).items()
            for x in items]


def _by_article(title: str, kept: Sequence[Dict[str, Any]]) -> str:
    lines = [title]
    for label in dict.fromkeys(r["article"] for r in kept):
        lines.append(f"\nArt. {label}:")
        lines += [ruling_line(r) for r in kept if r["article"] == label]
    return "\n".join(lines)


_YEAR_OF_NUMBER_RE = re.compile(r"\bn\.\s*\d+/((?:19|20)\d{2})\b")


def corpus_line(estremi: Sequence[str]) -> str:
    """v79.19.35: «Corpus giurisprudenziale disponibile: Cassazione 2023–2026.» -- per court (CORPUS_COURTS, in the
    order first printed; another court «altre corti»), the first and last year of the rulings' numbers; none: CORPUS_NONE."""
    years: Dict[str, set] = {}
    for e in estremi or ():
        m = _YEAR_OF_NUMBER_RE.search(str(e or ""))
        if m:
            court = next((name for prefix, name in CORPUS_COURTS if str(e).startswith(prefix)), "altre corti")
            years.setdefault(court, set()).add(int(m.group(1)))
    spans = [f"{court} {min(y)}" + (f"–{max(y)}" if max(y) > min(y) else "") for court, y in years.items()]
    return f"{CORPUS_LEAD}: {', '.join(spans) if spans else CORPUS_NONE}."


def printed_estremi(record: Dict[str, Any]) -> List[str]:
    """v79.19.35: the estremi section_text prints -- the kept rulings, the orientations' listed rulings, the lawyer's."""
    out = [r.get("estremi") or "" for r in record.get("kept") or []]
    out += [r.get("estremi") or "" for r in record.get("on_rule") or []]        # 79.19.40.30 (part 3c)
    out += [x for o in record.get("orientations") or [] if o.get("status") != "prevalente" for x in o.get("rulings") or []]
    out += [x.get("estremi") or "" for items in (record.get("landmarks") or {}).values() for x in items]
    return [x for x in out if x]


# 79.19.40.73 (D, RULINGS_BY_OUTCOME, default off): a passage printed once -- under the first outcome article it is
# attached to (the plan's outcomes in order, else the line step's lines), else where it first stands; «Altre pronunce»
# only the rulings of outcome articles. A passage is the same when its printed text is (folded), whatever the ruling's
# number (twin rulings with one motivazione) or the article it was found under. Logged «rulings_by_outcome».
BY_OUTCOME_FLAG = "RULINGS_BY_OUTCOME"


def by_outcome_on() -> bool:
    return feature_flags.enabled(BY_OUTCOME_FLAG, False)


def _passage_key(r: Dict[str, Any]) -> str:
    text = " ".join(_plain(printed(str(r.get("passage") or ""))).lower().split())
    return text or f"estremi:{r.get('estremi')}"


def once_by_outcome(mine: Sequence[Dict[str, Any]], rest: Sequence[Dict[str, Any]], outcomes: Sequence[str],
                    same: Callable[[str, str], bool]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]],
                                                               Dict[str, Any]]:
    """(the rulings used, the others, the log) -- each passage once, under the first outcome article it is attached to;
    the others only on an outcome article."""
    def rank(label: str) -> int:
        return next((i for i, o in enumerate(outcomes) if same(label, o)), len(outcomes))

    def placed(items: Sequence[Dict[str, Any]], taken: set, only_outcomes: bool) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in items:
            groups.setdefault(_passage_key(r), []).append(r)
        for key, group in groups.items():
            if key in taken:
                log["repeated"].append({"estremi": [r.get("estremi") for r in group], "articles":
                                        [r.get("article") for r in group]})
                continue
            best = min(group, key=lambda r: rank(str(r.get("article") or "")))
            if only_outcomes and rank(str(best.get("article") or "")) >= len(outcomes):
                log["not_outcome"].append({"estremi": best.get("estremi"), "article": best.get("article")})
                continue
            taken.add(key)
            out.append(best)
            if len(group) > 1:
                log["repeated"].append({"estremi": [r.get("estremi") for r in group if r is not best],
                                        "articles": [r.get("article") for r in group if r is not best],
                                        "printed_under": best.get("article")})
        return out

    log: Dict[str, Any] = {"outcomes": list(outcomes), "repeated": [], "not_outcome": []}
    taken: set = set()
    used = placed(mine, taken, False)
    others = placed(rest, taken, True)
    return used, others, log


def section_text(record: Dict[str, Any], points: Optional[List[str]] = None,
                 used: Optional[Sequence[str]] = None, outcomes: Optional[Sequence[str]] = None,
                 same: Optional[Callable[[str, str], bool]] = None) -> str:
    """§5, rendered by the code: the rulings by article, the orientations, the lawyer's pronunce di riferimento, the
    corpus line (v79.19.35: corpus_line, from the years of the rulings it prints). points: «Orientamento sul punto: …» for each point to verify (for §10). v79.19.33: used (the
    estremi of the rulings the prose cites, rulings_used) -- «Pronunce sulle norme applicate» holds those only, the
    other kept rulings under «Altre pronunce»; None: every kept ruling under the first title, as before.
    79.19.40.73 (D): outcomes (RULINGS_BY_OUTCOME on: the outcome articles, in order) -- once_by_outcome."""
    parts = []
    kept = record.get("kept") or []
    if kept and outcomes is not None:
        mine = [r for r in kept if used is None or r.get("estremi") in set(used)]
        rest = [r for r in kept if used is not None and r.get("estremi") not in set(used)]
        mine, rest, once_log = once_by_outcome(mine, rest, outcomes, same or (lambda a, b: a == b))
        _vlog_by_outcome(once_log)
        if mine:
            parts.append(_by_article(SECTION_TITLES["rulings"], mine))
        if rest:
            parts.append(_by_article(SECTION_TITLES["others"], rest))
        if not mine and not rest:
            parts.append(NO_RULINGS_LINE)
    elif kept and used is not None:
        mine = [r for r in kept if r.get("estremi") in set(used)]
        rest = [r for r in kept if r.get("estremi") not in set(used)]
        if mine:
            parts.append(_by_article(SECTION_TITLES["rulings"], mine))
        if rest:
            parts.append(_by_article(SECTION_TITLES["others"], rest))
    elif kept:
        parts.append(_by_article(SECTION_TITLES["rulings"], kept))
    else:       # v79.19.20: a checked record whose every passage the check dropped says so
        parts.append(CHECKED_NONE_LINE if record.get("checked") and record.get("checked_dropped") else NO_RULINGS_LINE)
    if record.get("on_rule"):       # 79.19.40.30 (part 3c): the rulings given on the rule, under their own heading
        parts.append(_by_article(ON_RULE_TITLE, record["on_rule"]))
    orients = record.get("orientations") or []
    if orients:
        parts.append(SECTION_TITLES["orientations"] + "\n\n" + "\n".join(orientation_line(o) for o in orients))
        if points is not None:
            points += [f"Orientamento sul punto: {o['element'][:120]} (art. {o['article']})" for o in orients
                       if o["status"] != "prevalente"]
    marks = landmark_lines(record.get("landmarks") or {})
    if marks:
        parts.append(SECTION_TITLES["landmarks"] + "\n\n" + "\n".join(marks))
    parts.append(corpus_line(printed_estremi(record)))      # v79.19.35
    return "\n\n".join(parts)


def _vlog_by_outcome(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog("rulings_by_outcome", data)
    except Exception:           # noqa: BLE001
        logger.debug("rulings: by_outcome not logged", exc_info=True)


def citable(record: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The rulings the parere may cite: the registry's and the lawyer's -- {id, label, massima} as lawyer_method's ruling
    check reads them."""
    if not record:
        return []
    out = [{"id": r["id"], "label": r["estremi"], "massima": printed(r.get("passage") or ""), "article": r["article"],
            "element": r.get("element") or "" if r.get("passage") else ""} for r in record.get("kept") or []]
    shown = {r["estremi"] for r in record.get("kept") or []}
    listed = {x: o for o in record.get("orientations") or [] for x in o.get("rulings") or [] if x not in shown}
    out += [{"id": f"orientamento:{i}", "label": x, "massima": "", "article": o["article"], "element": o["element"]}
            for i, (x, o) in enumerate(listed.items())]          # graded on the point, listed in §5
    out += [{"id": f"consulente:{label}:{i}", "label": x["estremi"], "massima": x["principio"], "article": label,
             "element": ""}
            for label, items in (record.get("landmarks") or {}).items() for i, x in enumerate(items)]
    return out


def registry_block(record: Optional[Dict[str, Any]]) -> str:
    """The material of the thesis call, the objections call and the norms writer ("" without a record)."""
    if not record:
        return ""
    lines = []
    for i, r in enumerate(record.get("kept") or [], 1):
        on = f", elemento [{r['element_id']}] «{_plain(r.get('element'))[:120]}»" if r.get("element_id") else ""
        quote = f": {PASSAGE_LABEL} «{printed(r['passage'])}» (verso l'integrazione: {r.get('verso')})" if r.get("passage") \
            else ": nessun passaggio sull'elemento (citabile solo con gli estremi)"
        lines.append(f"- [G{i}] {r['estremi']} — art. {r['article']}{on}{quote}")
    orients = [orientation_line(o) for o in record.get("orientations") or []]
    marks = landmark_lines(record.get("landmarks") or {})
    out = [f"{REGISTRY_TITLE} (le sole pronunce citabili, con gli estremi indicati):\n" + ("\n".join(lines) or "(nessuna)")]
    if orients:
        out.append("ORIENTAMENTI CALCOLATI SUI PUNTI CONTROVERSI:\n" + "\n".join(orients))
    if marks:
        out.append("PRONUNCE DI RIFERIMENTO INDICATE DAL CONSULENTE:\n" + "\n".join(marks))
    return "\n\n".join(out)


REALISM_RULE = ("\n\nREGISTRO DELLE PRONUNCE: un passaggio che enuncia un principio sull'elemento contestato può cambiare "
                "il realismo di una tesi: un orientamento prevalente contro la contestazione (l'elemento ritenuto "
                "integrato) porta il realismo della tesi che lo contesta a basso.")


def cap_realism(plan: Dict[str, Any], record: Optional[Dict[str, Any]], log: Optional[List[Dict[str, Any]]] = None
                ) -> Dict[str, Any]:
    """A prevailing line for the integration of an element: every thesis contesting it «basso» (in place, logged)."""
    from . import lawyer_method
    against = {o["element_id"]: o for o in (record or {}).get("orientations") or []
               if o.get("status") == "prevalente" and o.get("side") == FOR}
    for t in plan.get("soluzioni") or []:
        hit = [i for i in t.get("contesta") or [] if i in against]
        if hit and t.get("realismo") != lawyer_method.BASSO:
            if log is not None:
                log.append({"tesi": str(t.get("tesi"))[:120], "was": t.get("realismo"), "elements": hit})
            t["realismo"] = lawyer_method.BASSO
    return plan


# --- the nightly's check, the structure check's reading of §5 --------------------------------------------------------------

def quoted(section: str) -> int:
    """How many rulings §5 prints with a quoted passage."""
    return len(re.findall(rf"^- Cass\. [^\n]*, {PASSAGE_LABEL}: «", section or "", re.M))


def section_lines_ok(section: str) -> List[str]:
    """The §5 lines the code would not print (a written orientation): [] when every line is the code's."""
    bad = []
    for ln in (section or "").split("\n"):
        s = ln.strip()
        if not s or s in SECTION_TITLES.values() or s == NO_RULINGS_LINE or s.startswith(CORPUS_LEAD + ": ") or \
                re.match(r"^Art\. .+:$", s):
            continue
        if re.match(r"^- Cass\. (?:pen|civ)\., ", s) or re.match(r"^- «.+» \(art\. [^)]+\): ", s) or \
                re.match(r"^- art\. [^:]+: .+ — .+", s):
            continue
        bad.append(s[:120])
    return bad


# --- v79.19.20: the rulings checked against the case --------------------------------------------------------------------
# Before the rulings section is printed and before the opinion writer is called (OPINION_WRITER on): one batched call per
# answer -- for each ruling passage under an article (a kept ruling's passage, a pronuncia di riferimento's principio),
# «does this passage bear on the case's facts?», by ruling id, with the S-id of the fact it bears on. Only a passage
# answered «sì» with an S-id the case holds is kept (printed, and handed to the writer under its article); every other
# entry is dropped -- a «no», no or an unknown S-id, no answer, a ruling with no passage to judge, the call failed --,
# and the orientations, which the check does not see, with it. Logged rulings_check {kept, dropped}.
CHECK_SYSTEM = (
    "Ricevi le frasi del caso, numerate S1, S2, …, e alcuni passaggi di sentenze, ciascuno sotto l'articolo a cui si "
    "riferisce e con un identificativo (R1, R2, …). Per ciascun passaggio rispondi se riguarda i fatti del caso: «sì» "
    "solo se il principio che enuncia si applica a una situazione che il caso descrive (indica la frase S del caso a cui "
    "si riferisce), «no» se riguarda una situazione diversa, un altro tema o fatti che il caso non pone. Non inventare "
    "identificativi: usa solo quelli ricevuti. Rispondi SOLO con un JSON: [{\"id\": \"R1\", \"riguarda\": \"sì\", "
    "\"frase\": \"S3\"}, {\"id\": \"R2\", \"riguarda\": \"no\", \"frase\": null}, …], un oggetto per ciascun passaggio.")
CHECK_TOKENS = (120, 45)
# 79.19.40.32 (part 2b): with RULINGS_ON_LINES on, the same call has a third answer -- «sulla norma»: the passage does
# not bear on the case's facts but states a principle on its article's rule in the respect the case raises. Only the
# rulings that get it are given «sulla norma» (on_rule); the call also judges the pool's rulings build did not keep
# (kind «pool»: never printed «sul caso», whatever the answer). No extra call. Off: CHECK_SYSTEM, the record's kept only
ON_RULE_ANSWER = "sulla norma"
CHECK_SYSTEM_ON_RULE = (
    "Ricevi le frasi del caso, numerate S1, S2, …, e alcuni passaggi di sentenze, ciascuno sotto l'articolo a cui si "
    "riferisce e con un identificativo (R1, R2, …). Per ciascun passaggio rispondi con una di tre risposte: «sì» solo "
    "se il principio che enuncia si applica a una situazione che il caso descrive (indica la frase S del caso a cui si "
    "riferisce); «sulla norma» se non riguarda i fatti del caso ma enuncia un principio sulla norma dell'articolo sotto "
    "cui si trova, nell'aspetto che il caso pone (lo stesso istituto, lo stesso requisito in discussione); «no» se "
    "riguarda un altro aspetto della norma, un altro tema o fatti che il caso non pone. Non inventare identificativi: "
    "usa solo quelli ricevuti. Rispondi SOLO con un JSON: [{\"id\": \"R1\", \"riguarda\": \"sì\", \"frase\": "
    "\"S3\"}, {\"id\": \"R2\", \"riguarda\": \"sulla norma\", \"frase\": null}, {\"id\": \"R3\", \"riguarda\": "
    "\"no\", \"frase\": null}, …], un oggetto per ciascun passaggio.")
CHECKED_NONE_LINE = "Nessuna pronuncia del corpus sulle norme applicate riguarda i fatti del caso."
YES = ("sì", "si", "yes", "true")


def check_items(record: Optional[Dict[str, Any]], pool: bool = False
                ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(the passages to judge, each {"id": R<n>, "kind": ruling | landmark, "article", "estremi", "text", "entry"};
    the entries with no passage to judge, dropped as such). 79.19.40.32 (part 2b): pool -- the record's «on_rule_pool»
    rulings build did not keep, after them, kind «pool» (judged for the third answer only)."""
    items: List[Dict[str, Any]] = []
    unjudged: List[Dict[str, Any]] = []
    for r in (record or {}).get("kept") or []:
        text = printed(r.get("passage") or "") if r.get("passage") else ""
        entry = {"kind": "ruling", "article": r.get("article"), "estremi": r.get("estremi"), "entry": r}
        if text.strip():
            items.append({**entry, "id": f"R{len(items) + 1}", "text": text})
        else:
            unjudged.append(entry)
    for label, marks in ((record or {}).get("landmarks") or {}).items():
        for x in marks or []:
            text = _plain(x.get("principio"))
            entry = {"kind": "landmark", "article": label, "estremi": x.get("estremi"), "entry": x}
            if text.strip():
                items.append({**entry, "id": f"R{len(items) + 1}", "text": text})
            else:
                unjudged.append(entry)
    if pool:                    # 79.19.40.32 (part 2b)
        kept = {(r.get("id"), r.get("article")) for r in (record or {}).get("kept") or []}
        for rs in ((record or {}).get("on_rule_pool") or {}).values():
            for r in rs or []:
                text = printed(r.get("passage") or "") if r.get("passage") else ""
                if text.strip() and (r.get("id"), r.get("article")) not in kept:
                    items.append({"kind": "pool", "article": r.get("article"), "estremi": r.get("estremi"),
                                  "entry": r, "id": f"R{len(items) + 1}", "text": text})
    return items, unjudged


def check_message(items: Sequence[Dict[str, Any]], sentences: Sequence[Tuple[str, str]]) -> str:
    by_article: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_article.setdefault(str(it["article"]), []).append(it)
    blocks = [f"Art. {label}:\n" + "\n".join(f"[{it['id']}] «{it['text']}»" for it in mine)
              for label, mine in by_article.items()]
    case = "\n".join(f"{sid} {text}" for sid, text in sentences)
    return (f"Frasi del caso:\n{case}\n\nPassaggi da valutare, {len(items)}: un oggetto per ciascuno degli "
            f"identificativi {', '.join(it['id'] for it in items)}.\n\n" + "\n\n".join(blocks))


def check_reply(raw: str, ids: Sequence[str], known: set) -> Dict[str, Dict[str, Any]]:
    """{R-id: {"yes": bool, "frase": the S-id if the case holds it, else ""}} for each passage the reply answers (its
    first object)."""
    from .defensive_generation import _json_objects
    read: Dict[str, Dict[str, Any]] = {}
    for obj in _json_objects(raw or ""):
        m = re.match(r"\[?\s*(R\d+)\b", str(obj.get("id") or obj.get("r") or ""), re.IGNORECASE)
        rid = m.group(1).upper() if m else ""
        if rid not in ids or rid in read:
            continue
        said = str(obj.get("riguarda") if obj.get("riguarda") is not None else obj.get("risposta") or "")
        frase = re.findall(r"\b[Ss]\d+\b", str(obj.get("frase") or ""))
        sid = frase[0].upper() if frase else ""
        word = " ".join(said.strip().lower().rstrip(".").split())
        read[rid] = {"yes": word in YES, "frase": sid if sid in known else "",
                     "rule": word.startswith(ON_RULE_ANSWER)}         # 79.19.40.32 (part 2b): the third answer
    return read


def _default_check_call(messages: List[Any], max_tokens: int) -> str:
    from .defensive_generation import _chat
    return _chat(messages, max_tokens=max_tokens, temperature=0)


def check_against_case(record: Optional[Dict[str, Any]], sentences: Sequence[Tuple[str, str]],
                       call: Optional[Callable[[List[Any], int], str]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the record as printed and handed to the writer -- «kept» and «landmarks» only the passages answered «sì» with
    a valid S-id, each with its «frase»; no orientations --, the log {"kept": [{id, kind, article, estremi, frase}],
    "dropped": [{id, kind, article, estremi, why}], "orientations_dropped", "calls", "s", "error"}). No passage to
    judge: no call."""
    from langchain_core.messages import HumanMessage, SystemMessage
    t0 = time.time()
    third = on_lines() and "on_rule_pool" in (record or {})        # 79.19.40.32 (part 2b)
    items, unjudged = check_items(record, pool=third)
    known = {sid for sid, _ in sentences}
    log: Dict[str, Any] = {"kept": [], "dropped": [], "calls": 0, "s": 0.0, "error": "",
                           "orientations_dropped": len((record or {}).get("orientations") or [])}
    read: Dict[str, Dict[str, Any]] = {}
    if items:
        log["calls"] = 1
        try:
            raw = (call or _default_check_call)(
                [SystemMessage(content=CHECK_SYSTEM_ON_RULE if third else CHECK_SYSTEM),
                 HumanMessage(content=check_message(items, sentences))],
                CHECK_TOKENS[0] + CHECK_TOKENS[1] * len(items))
            read = check_reply(str(raw or ""), [it["id"] for it in items], known)
        except Exception as exc:        # noqa: BLE001 -- nothing the check has not seen is printed
            log["error"] = f"{type(exc).__name__}: {exc}"[:200]
    kept_rulings: List[Dict[str, Any]] = []
    kept_marks: Dict[str, List[Dict[str, Any]]] = {}
    on_rule_ok: List[List[Any]] = []        # 79.19.40.32 (part 2b): [id, article] of each ruling answered «sulla norma»
    if third:
        log["on_rule_judged"] = []
    for it in items:
        got = read.get(it["id"])
        brief = {"id": it["id"], "kind": it["kind"], "article": it["article"], "estremi": it["estremi"]}
        if third and got is not None and got.get("rule") and it["kind"] != "landmark":
            on_rule_ok.append([it["entry"].get("id"), it["article"]])
        if it["kind"] == "pool":            # 79.19.40.32 (part 2b): judged for «sulla norma» only, never kept here
            log["on_rule_judged"].append({**brief, "answer": "" if got is None else ON_RULE_ANSWER if got.get("rule")
                                          else "sì" if got["yes"] else "no"})
            continue
        why = ("chiamata fallita" if log["error"] else "non risposto") if got is None else \
            ((ON_RULE_ANSWER if third and got.get("rule") else "no") if not got["yes"] else
             ("" if got["frase"] else "frase non valida"))
        if why:
            log["dropped"].append({**brief, "why": why})
            continue
        log["kept"].append({**brief, "frase": got["frase"]})
        if it["kind"] == "ruling":
            kept_rulings.append({**it["entry"], "frase": got["frase"]})
        else:
            kept_marks.setdefault(str(it["article"]), []).append({**it["entry"], "frase": got["frase"]})
    log["dropped"] += [{"id": "", "kind": u["kind"], "article": u["article"], "estremi": u["estremi"],
                        "why": "nessun passaggio"} for u in unjudged]
    log["s"] = round(time.time() - t0, 2)
    out = {**(record or {}), "kept": kept_rulings, "landmarks": kept_marks, "orientations": [], "checked": True,
           "checked_dropped": len(log["dropped"])}
    if third:                           # 79.19.40.32 (part 2b)
        out["on_rule_checked"], out["on_rule_ok"] = True, on_rule_ok
        log["on_rule_ok"] = len(on_rule_ok)
    return out, log


def cited_part(record: Dict[str, Any], cited: Sequence[str]) -> Dict[str, Any]:
    """A checked record restricted to the articles the prose cites (what the rulings section prints)."""
    want = set(cited or [])
    return {**record, "kept": [r for r in record.get("kept") or [] if r.get("article") in want],
            "landmarks": {k: v for k, v in (record.get("landmarks") or {}).items() if k in want}}


def writer_passages(record: Optional[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    """{article: [{"text": the passage, "frase": its S-id, "estremi": v79.19.33, the ruling's reference (reference)}]}
    -- a checked record's passages, for the writer's message under each article ({} for a record the check has not
    seen)."""
    if not record or not record.get("checked"):
        return {}
    out: Dict[str, List[Dict[str, str]]] = {}
    for r in record.get("kept") or []:
        if r.get("passage") and r.get("channel") != ISSUE_CHANNEL:      # 79.19.40.77: «sulla questione» apart
            out.setdefault(str(r["article"]), []).append({"text": printed(r["passage"]), "frase": r.get("frase") or "",
                                                          "estremi": reference(r)})
    for label, marks in (record.get("landmarks") or {}).items():
        for x in marks or []:
            out.setdefault(str(label), []).append({"text": _plain(x.get("principio")), "frase": x.get("frase") or "",
                                                   "estremi": reference(x)})
    return out


ISSUE_CHANNEL = "issue"         # 79.19.40.77 (part 1, RULINGS_BY_ISSUE): rulings_by_issue.CHANNEL


def issue_passages(record: Optional[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """79.19.40.77 (part 1, RULINGS_BY_ISSUE): {article: [{"text", "frase", "estremi", "issue": True, "questione"}]} --
    the checked record's passages found on the issue (channel «issue»), for the writer's «sulla questione» group ({}
    with none)."""
    if not record or not record.get("checked"):
        return {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in record.get("kept") or []:
        if r.get("passage") and r.get("channel") == ISSUE_CHANNEL:
            out.setdefault(str(r["article"]), []).append({"text": printed(r["passage"]), "frase": r.get("frase") or "",
                                                          "estremi": reference(r), "issue": True,
                                                          "questione": _plain(r.get("issue"))})
    return out


def on_rule(record: Optional[Dict[str, Any]], label: str, n: int, same: Callable[[str, str], bool],
            steps: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """79.19.40.30 (part 3b): the rulings given «sulla norma» for one line article, each marked «on_rule». [] for a
    record with no pool. 79.19.40.32 (part 2): its pool (build's «on_rule_pool», the article matched by same) without
    the rulings the check kept «sul caso» (a), then -- the check having asked the third answer («on_rule_checked») --
    only those answered «sulla norma» (b), then the first n; on .30 the first n were taken before the kept were removed.
    steps: each step's count appended {article, pool, after_kept, after_check, given}."""
    pool = next((v for k, v in ((record or {}).get("on_rule_pool") or {}).items() if same(k, label)), [])
    kept = {(r.get("id"), r.get("article")) for r in (record or {}).get("kept") or []}
    rest = [r for r in pool if (r.get("id"), r.get("article")) not in kept]
    if (record or {}).get("on_rule_checked"):
        ok = {(x[0], x[1]) for x in (record or {}).get("on_rule_ok") or [] if isinstance(x, (list, tuple)) and len(x) == 2}
        judged = [r for r in rest if (r.get("id"), r.get("article")) in ok]
    else:
        judged = rest
    given = [{**r, "on_rule": True} for r in judged[:max(0, n)]]
    if steps is not None:
        steps.append({"article": label, "pool": len(pool), "after_kept": len(rest), "after_check": len(judged),
                      "given": len(given)})
    return given


def principio(text: str, cap: int = PRINCIPIO_CHARS) -> str:
    """v79.19.33: a passage as the writer and the analysis step get it -- at most cap characters, cut at a word with
    «…» after it."""
    t = " ".join(str(text or "").split())
    if len(t) <= cap:
        return t
    cut = t[:cap - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{cut}…"


_NUMBER_YEAR_RE = re.compile(r"\bn\.\s*(\d+)\s*/\s*(\d{4})\b")


def number_year(estremi: str) -> Optional[Tuple[str, str]]:
    """v79.19.33: (number, year) of a ruling's estremi («Cass. civ., Sez. II, n. 1001/2025» -> ("1001", "2025"))."""
    m = _NUMBER_YEAR_RE.search(str(estremi or ""))
    return (m.group(1), m.group(2)) if m else None


def cites_ruling(text: str, estremi: str) -> bool:
    """v79.19.33: the text cites this ruling -- its number with its year («1001/2025», «1001/25», «n. 1001 del
    2025»)."""
    ny = number_year(estremi)
    if not ny:
        return False
    n, y = ny
    return bool(re.search(rf"(?<![\d/]){n}\s*(?:/\s*(?:{y}|{y[2:]})(?!\d)|del(?:l'anno)?\s+{y}\b)", text or ""))


# v79.19.35 (row 138, the 79.19.33 review): a sentence citing a given ruling says what that ruling's passage says --
# they share GROUNDED_STEMS content stems at least (italian_stem.stem_word over the words _WORD_RE reads, the stoplist
# and the words any citing sentence has left out: «la giurisprudenza ha chiarito che …» grounds nothing)
GROUNDED_STEMS = 3      # v79.19.35.2 (row 151): 3 (2 grounded a reversed and an added sentence: tizio_stalker)
# v79.19.35.2 (row 151): reporting and generic stems never ground a sentence (content_stems leaves them out) -- the
# brief's six, each by its stem's start so its other inflections go too («ribadisce» ribadisc, «comporta» comport)
GENERIC_STEMS = ("ribad", "chiari", "afferm", "reat", "giurisprudenz", "comport")
_CITING_WORDS = frozenset(("cassazione", "corte", "sentenza", "sentenze", "ordinanza", "giurisprudenza", "pronuncia",
                           "pronunce", "principio", "articolo", "comma", "codice", "civile", "penale", "sezione",
                           "sezioni", "unite", "chiarito", "affermato", "ritenuto", "precisato", "stabilito", "secondo",
                           "orientamento", "legittimità", "afferma", "chiarisce", "precisa", "ricorda", "conferma"))


def content_stems(text: str) -> set:
    """v79.19.35 (row 138): the text's content stems -- italian_stem.stem_word of each word of four letters or more,
    neither in the stoplist nor a citing word. v79.19.35.2 (row 151): never a GENERIC_STEMS one."""
    from .italian_stem import stem_word
    stems = {stem_word(w.lower()) for w in _WORD_RE.findall(text or "")
             if w.lower() not in _STOP and w.lower() not in _CITING_WORDS}
    return {x for x in stems if not x.startswith(GENERIC_STEMS)}


def grounded(sentence: str, passage: str) -> bool:
    """v79.19.35 (row 138): the sentence shares GROUNDED_STEMS content stems with the passage it cites."""
    return len(content_stems(sentence) & content_stems(passage)) >= GROUNDED_STEMS


def rulings_used(record: Optional[Dict[str, Any]], text: str) -> List[str]:
    """v79.19.33: the estremi of the checked record's rulings (kept and landmarks) the text cites, in the record's
    order."""
    out: List[str] = []
    for r in (record or {}).get("kept") or []:
        if r.get("estremi") and cites_ruling(text, r["estremi"]):
            out.append(r["estremi"])
    for marks in ((record or {}).get("landmarks") or {}).values():
        for x in marks or []:
            if x.get("estremi") and cites_ruling(text, x["estremi"]):
                out.append(x["estremi"])
    return list(dict.fromkeys(out))
