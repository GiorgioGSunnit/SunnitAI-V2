"""v79.19.30: claims first -- the opinion writer may state only law it can point to. Behind CLAIMS_FIRST (default off:
opinion_writer.write as before, nothing here called).

Call 1 (claims_messages): the material the writer is given today -- the article texts with their status lines, the
computed procedural block, the checked ruling passages, the case's sentences, the questions -- each source by an id
(sources): A<n> an article, P<n> a line of the procedural block, R<n> a ruling passage, S<n> a sentence of the case
(the state's own S-ids). The reply: JSON only, a list of claims {id, kind, text, source, domanda}; kind
qualificazione / linea / risposta / rischio; source one id (v79.19.30: no quote asked -- the check reads the content).

The check (check -- code, no model; v79.19.30: by content, not by quote): a claim is kept when its source is given,
its content words (content_words: accents folded, stop words and reference words out, each reduced by the Snowball
Italian stemmer -- stem) are found in that source at CONTENT_SHARE (60%) or more, and every number it states (numbers:
days, months, euro, article numbers, commi; number words read as digits) is in that source as written; else struck
with its reason: «no_source» (none named), «source_not_given» (an id the material does not hold), «content_not_found»
(under CONTENT_SHARE), «term_not_found» (a legal term of KEY_TERMS the source does not have), «number_not_found» (a
number the source does not have). A paraphrase passes; a wrong term or a wrong number fails. The words and numbers of
the case's own fact sentences in a claim on an article are the case's, out of the count. An A source is read with its label and rubrica (the article's own number), an R passage with its
article's label. A claim about the facts cites an S-id and is checked against that sentence the same way.

v79.19.30: at most CLAIMS_CAP (30) claims, ordered by kind (KINDS: qualificazione, linea, risposta, rischio) -- asked,
and cut by code (cap) --, call 1's max_tokens sized to them (CLAIMS_TOKENS); each «risposta» names the question it
answers («domanda», its number in the numbered list the call is given: question_list). Call 2 is told which questions
and parts no kept claim covers (uncovered) and writes for each one sentence opening UNSUPPORTED_LEAD («Sulle fonti
disponibili non è possibile affermare …»), counted (unsupported). Both calls carry the case's reference date
(REFERENCE_LEAD) and the rule that only the computed block states deadlines (DATES_RULE). The prose is checked for a
loop (loop: a word 4-gram repeated more than LOOP_REPEATS times, each within LOOP_SPAN words of the previous one, or
more than LOOP_CHARS characters): opinion_writer retries once with thinking off, then falls back to the single call.

Call 2 (prose_messages): the opinion written from the kept claims and the case only -- the system text the writer's four
parts (opinion_writer.SYSTEM_ROW_112) and PROSE_RULE. Then (unmatched) a legal statement of the prose that matches no
kept claim is marked «[da verificare]» and counted; the writer's four checks run after, as the backstop.

  sources(texts, rendered, sentences)         [{id, kind, label, text}] in the message's order
  claims_messages(case, questions, srcs)      call 1's messages
  read_claims(raw)                            the reply's claim objects
  check(claims, srcs)                         {"kept": [...], "struck": [{..., "reason"}], "total"}
  supports(text, source)                      (kept?, reason, {"share", "missing_words", "missing_numbers"})
  cap(claims)                                 the claims in KINDS order, at most CLAIMS_CAP
  uncovered(questions, kept)                  the questions (and parts) no kept claim covers
  prose_messages(case, questions, kept, srcs) call 2's messages
  unmatched(text, kept)                       (the prose with the unmatched legal sentences marked, their list)
  unsupported(text)                           the UNSUPPORTED_LEAD sentences of the prose
  loop(text)                                  why the prose is a loop ("" when it is not)
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import feature_flags
from . import suffixes_full as _sx

FLAG = "CLAIMS_FIRST"
KINDS = ("qualificazione", "linea", "risposta", "rischio")
CLAIMS_CAP = 30                 # v79.19.30: at most 30 claims, in KINDS order (one case of the 1 Dec measure made 42)
# v79.19.30: call 1's max_tokens sized to the cap -- 140 tokens a claim (the 1 Dec replies: 406 characters a claim on
# average, 486 at most, with the quote no longer asked), plus the array's frame
TOKENS_PER_CLAIM = 140
CLAIMS_TOKENS = CLAIMS_CAP * TOKENS_PER_CLAIM + 300
CONTENT_SHARE = 0.6             # v79.19.30: the claim's content words found in its source, at least
# v79.19.31 (two judges): the reasons a claim is struck -- (a) its source: none, not given, the wrong kind for what it
# states; (b) a legal term or a number its source does not have; (c) the judge's «no» (or no verdict for it)
STRUCK_REASONS = ("no_source", "source_not_given", "wrong_source_kind", "term_not_found", "number_not_found",
                  "judge_no", "judge_missing")
LEGAL_SOURCES = ("A", "P", "R")         # a legal statement cites an article, the procedural block, a ruling passage
FACT_SOURCES = ("S",)                   # a factual one, a sentence of the case
JUDGE_TOKENS_PER_CLAIM = 15
JUDGE_SOURCE_CHARS = 6000               # each source as the judge reads it, at most
PROSE_TOKENS = 6000                     # v79.19.31: call 2's max_tokens (3000 left one prose empty on 1 Dec)
JUDGE_SYSTEM = (
    "Sei un giurista che verifica. Per ciascuna affermazione numerata dici se la fonte indicata accanto la sostiene: "
    "«sì» se la fonte dice ciò che l'affermazione dice, anche con altre parole, e l'affermazione non aggiunge nulla "
    "che la fonte non dica; «no» se la fonte non lo dice, lo contraddice, riguarda altro, o se l'affermazione applica "
    "la fonte a una situazione che la fonte non prevede.\n"
    'Rispondi SOLO con un oggetto JSON, una voce per affermazione: {"C1": "sì", "C2": "no"}. Nessun altro testo.')
CLAIMS_SYSTEM = (
    "Sei un avvocato italiano. Prima di scrivere il parere, elenca le affermazioni che intendi fare, ciascuna "
    "ancorata a una fonte del materiale che ricevi. Ogni fonte ha un identificativo tra parentesi quadre: A per il testo "
    "di un articolo, P1 per il blocco processuale calcolato, R per un passo di una sentenza, S per una frase del "
    "caso.\n"
    "Rispondi SOLO con un array JSON, nessun altro testo. Un oggetto per affermazione: "
    '{"id": "C<numero>", "kind": "qualificazione | linea | risposta | rischio", "natura": "diritto | fatto", '
    '"text": "<l\'affermazione, una frase>", "source": "<un solo identificativo, come scritto tra parentesi quadre: '
    'A3, P1, R2, S4>", "domanda": <per una risposta: il numero della domanda a cui risponde, altrimenti null>}.\n'
    f"Al massimo {CLAIMS_CAP} affermazioni, in quest'ordine: qualificazione, linea, risposte (domanda per domanda), "
    "rischi.\n"
    "Regole: un'affermazione di diritto (natura «diritto») cita un articolo, il blocco processuale o un passo di "
    "sentenza, mai una frase del caso; un'affermazione su ciò che è accaduto (natura «fatto») cita la frase del caso; "
    "non ripetere la stessa affermazione; l'affermazione dice ciò che la fonte indicata dice, "
    "con le sue parole o parafrasandola, senza aggiungere contenuti; i numeri (giorni, mesi, anni, importi, articoli, "
    "commi) solo come la fonte li scrive; non calcolare scadenze né date: le dà solo il blocco processuale calcolato; "
    "non fare affermazioni che nessuna fonte del materiale sostiene. Dai almeno un'affermazione per la qualificazione, "
    "la linea, ciascuna domanda posta e i rischi, se il materiale le sostiene.")
# 79.19.40.6 (item 1): the case holds no question (opinion_writer.no_questions) -- call 1 asks no «risposta»
CLAIMS_SYSTEM_NO_QUESTIONS = (CLAIMS_SYSTEM
                              .replace('"kind": "qualificazione | linea | risposta | rischio"',
                                       '"kind": "qualificazione | linea | rischio"', 1)
                              .replace("qualificazione, linea, risposte (domanda per domanda), rischi.",
                                       "qualificazione, linea, rischi. La richiesta non pone domande: nessuna "
                                       "affermazione di tipo risposta.", 1)
                              .replace("la linea, ciascuna domanda posta e i rischi", "la linea e i rischi", 1))
UNSUPPORTED_LEAD = "Sulle fonti disponibili non è possibile affermare"
PROSE_RULE = ("Ogni affermazione di diritto deve corrispondere a una delle affermazioni verificate elencate; non "
              "aggiungerne altre. Per ciascuna domanda o parte elencata sotto «{heading}» scrivi una sola frase che "
              f"comincia con «{UNSUPPORTED_LEAD}» e dice che cosa non è possibile affermare, e nient'altro su quel punto.")
# v79.19.30: the dates -- the case's reference date given; deadlines only from the computed block
REFERENCE_LEAD = "DATA DI RIFERIMENTO"
DATES_RULE = ("Non calcolare scadenze né date: termini e scadenze li indica solo il blocco processuale calcolato; non "
              "scrivere date che non siano nel caso o in quel blocco; per l'anno usa la data di riferimento indicata.")
UNCOVERED_HEADING = "DOMANDE E PARTI SENZA AFFERMAZIONI VERIFICATE"
QUESTIONS_HEADING = "DOMANDE (numerate)"
PART_NAMES = {"qualificazione": "la qualificazione giuridica dei fatti", "linea": "la linea principale",
              "rischio": "i rischi"}
# v79.19.30: the loop guard -- a word 4-gram repeated more than LOOP_REPEATS times, each within LOOP_SPAN words of the
# previous one (on the 1 Dec prose: the loop 2061 times, a normal opinion 2 at most -- read across the whole text, a
# citation or the case's subject reaches 8: «art 19 comma 2»), or more than LOOP_CHARS characters (twice the claims-off
# mean of the 1 Dec measure, 4632)
LOOP_GRAM = 4
LOOP_REPEATS = 5
LOOP_SPAN = 40
LOOP_CHARS = 9264
CLAIMS_HEADING = "AFFERMAZIONI VERIFICATE"
FACTS_HEADING = "FATTI DEL CASO (frasi numerate)"
PROCEDURE_HEADING = "BLOCCO PROCESSUALE CALCOLATO"
PASSAGES_HEADING = "PASSI DI SENTENZE"
VERIFY_MARK = "[da verificare]"
# a sentence of the prose that states law: it cites an article, or says what a rule gives, takes or requires
_LEGAL_RE = re.compile(
    r"\bart(?:icol\w*|t)?\.?\s*\d|\b(?:norma|codice|legge|d\.\s*lgs|decreto|prescri\w*|decad\w*|termin[ei]|"
    r"risarc\w*|risoluzion\w*|risolv\w*|nullit\w*|annullab\w*|responsabil\w*|obblig\w*|dirit\w*|azion[ei]|ricors\w*|"
    r"impugna\w*|querel\w*|reato|reati|pena|pene|sanzion\w*|competen\w*|tribunale|giudice|restituzion\w*|indennit\w*|"
    r"inadempim\w*|recesso|diffida|onere|prova)\b", re.IGNORECASE)
_STOP = {"della", "delle", "dello", "degli", "nella", "nelle", "sulla", "sulle", "dalla", "dalle", "alla", "alle",
         "anche", "come", "quando", "perché", "quindi", "questo", "questa", "quello", "quella", "sono", "essere", "viene",
         "deve", "può", "puo", "possono", "dove", "ogni", "ciascun", "cliente", "assistito", "assistita", "caso", "parte"}


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


def words(text: Any) -> List[str]:
    """The text as the check reads it: accents folded, lower case, words only (apostrophes and punctuation dropped)."""
    flat = unicodedata.normalize("NFKD", str(text or ""))
    flat = "".join(c for c in flat if not unicodedata.combining(c)).lower()
    return re.findall(r"[a-z0-9]+", flat)


# --- the check by content (v79.19.30) ---------------------------------------------------------------------------------

# Italian stop words (articles, prepositions, conjunctions, pronouns, auxiliaries and modals, common adverbs) and the
# reference words a citation carries (its number is checked as a number)
STOP_WORDS = frozenset("""
a ad al allo alla ai agli alle all anche ancora avere aveva avevano avra avranno avrebbe ha hai hanno ho abbia abbiano
c che chi ci cio come con col coi contro cui da dal dallo dalla dai dagli dalle dall de del dello della dei degli delle
dell di dove e ed era erano essa esse essi esso essere fa fino fra gli i il in infatti inoltre invece io l la le lei li
lo loro lui ma me mentre mi mia mie miei mio ne nei negli nel nello nella nelle nell neppure no noi non nostro nostra
o od ogni oppure ovvero per perche piu poi puo possono potra potrebbe potrebbero pure qual quale quali qualsiasi quando
quanto quella quelle quelli quello questa queste questi questo qui se sara saranno sarebbe sarebbero si sia siano
sono stata state stati stato su sua sue sui sul sullo sulla sulle sull suo suoi ta tale tali tanto te ti tra tutta tutte
tutti tutto un una uno va vi voi gia sempre solo soltanto stesso stessa deve devono dovra dovranno dovrebbe viene
vengono venga essendo avendo cosi quindi dunque pertanto tuttavia caso cliente assistito assistita parte entro far fare
incluso inclusa inclusi incluse compreso compresa compresi comprese
art artt articolo articoli comma commi lett lettera numero n sensi legge decreto lgs dpr codice
reato reati fatto fatti atto atti condotta condotte comportamento fattispecie ipotesi rientra rientrano rientrare
integra integrano integrare configura configurano configurare costituisce costituiscono costituire commesso commessa
commessi commette commettere qualifica qualificabile qualificato applica applicano applicabile applicare
""".split())         # v79.19.30: the last three lines -- the words that frame a qualification, never its legal content
_VOWELS = "aeiouy"


def _region(w: str, start: int) -> int:
    """R1 (start 0) or R2 (start R1): the region after the first non-vowel following a vowel at or after start."""
    for i in range(start + 1, len(w)):
        if w[i] not in _VOWELS and w[i - 1] in _VOWELS:
            return i + 1
    return len(w)


def _rv(w: str) -> int:
    if len(w) < 3:
        return len(w)
    if w[1] not in _VOWELS:
        return next((i + 1 for i in range(2, len(w)) if w[i] in _VOWELS), len(w))
    if w[0] in _VOWELS:
        return next((i + 1 for i in range(2, len(w)) if w[i] not in _VOWELS), len(w))
    return 3


_PRONOUNS = sorted("ci gli la le li lo mi ne si ti vi sene gliela gliele glieli glielo gliene mela mele meli melo mene "
                   "tela tele teli telo tene cela cele celi celo cene vela vele veli velo vene".split(), key=len,
                   reverse=True)
_STEP1 = {**{x: "del" for x in "anza anze ico ici ica ice iche ichi ismo ismi abile abili ibile ibili ista iste isti oso "
                                "osi osa ose mente atrice atrici ante anti".split()},
          **{x: "azione" for x in "azione azioni atore atori".split()},
          **{x: "logia" for x in ("logia", "logie")}, **{x: "uzione" for x in "uzione uzioni usione usioni".split()},
          **{x: "enza" for x in ("enza", "enze")}, **{x: "amento" for x in "amento amenti imento imenti".split()},
          "amente": "amente", "ita": "ita", **{x: "ivo" for x in "ivo ivi iva ive".split()}}
_STEP1_KEYS = sorted(_STEP1, key=len, reverse=True)
_STEP2 = sorted(set("ammo ando ano are arono asse assero assi assimo ata ate ati ato ava avamo avano avate avi avo emmo "
                    "enda ende endi endo era erai eranno ere erebbe erebbero erei eremmo eremo ereste eresti erete ero "
                    "erono essero ete eva evamo evano evate evi evo iamo immo ira irai iranno ire irebbe irebbero irei "
                    "iremmo iremo ireste iresti irete iro irono isca iscano isce isci isco iscono issero ita ite iti ito "
                    "iva ivamo ivano ivate ivi ivo ono uta ute uti uto ar ir".split()), key=len, reverse=True)


def stem(word: str) -> str:
    """The Snowball Italian stemmer on a folded word (words(): lower case, no accents): the attached pronoun, the
    standard suffix (else the verb suffix), the final vowel. Both the claim and its source are reduced the same way."""
    w = re.sub(r"(?<=q)u", "U", word)
    w = re.sub(r"(?<=[aeiou])([iu])(?=[aeiou])", lambda m: m.group(1).upper(), w)
    rv, r1 = _rv(w), _region(w, 0)
    r2 = _region(w, r1)
    for p in _PRONOUNS:                                                         # step 0
        if w.endswith(p) and len(w) - len(p) >= rv:
            before = w[:-len(p)]
            if before.endswith(("ando", "endo")):
                w = before
            elif before.endswith(("ar", "er", "ir")):
                w = before + "e"
            break
    changed = False
    suffix = next((x for x in _STEP1_KEYS if w.endswith(x)), "")              # step 1
    if suffix:
        rule, at = _STEP1[suffix], len(w) - len(suffix)
        if rule == "amento" and at >= rv or rule in ("del", "azione", "ita", "ivo") and at >= r2:
            w, changed = w[:at], True
            if rule == "azione" and w.endswith("ic") and len(w) - 2 >= r2:
                w = w[:-2]
            elif rule == "ita":
                for x in ("abil", "ic", "iv"):
                    if w.endswith(x) and len(w) - len(x) >= r2:
                        w = w[:-len(x)]
                        break
            elif rule == "ivo" and w.endswith("at") and len(w) - 2 >= r2:
                w = w[:-2]
                if w.endswith("ic") and len(w) - 2 >= r2:
                    w = w[:-2]
        elif rule == "logia" and at >= r2:
            w, changed = w[:at] + "log", True
        elif rule == "uzione" and at >= r2:
            w, changed = w[:at] + "u", True
        elif rule == "enza" and at >= r2:
            w, changed = w[:at] + "ente", True
        elif rule == "amente" and at >= r1:
            w, changed = w[:at], True
            if w.endswith("iv") and len(w) - 2 >= r2:
                w = w[:-2]
                if w.endswith("at") and len(w) - 2 >= r2:
                    w = w[:-2]
            else:
                for x in ("os", "ic", "abil"):
                    if w.endswith(x) and len(w) - len(x) >= r2:
                        w = w[:-len(x)]
                        break
    if not changed:                                                             # step 2
        verb = next((x for x in _STEP2 if w.endswith(x) and len(w) - len(x) >= rv), "")
        if verb:
            w = w[:-len(verb)]
    if w and w[-1] in "aeio" and len(w) - 1 >= rv:                              # step 3a
        w = w[:-1]
        if w.endswith("i") and len(w) - 1 >= rv:
            w = w[:-1]
    if w.endswith(("ch", "gh")) and len(w) - 2 >= rv:                           # step 3b
        w = w[:-1]
    return w.lower()


def content_words(text: Any) -> List[str]:
    """The text's content words as the check reads them: words() less numbers, stop and reference words and words of
    under three letters, each stemmed (stem), in order and without repeats."""
    return list(dict.fromkeys(stem(w) for w in words(text) if len(w) > 2 and not w.isdigit() and w not in STOP_WORDS
                              and w not in _NUMBER_WORDS))


_NUMBER_WORDS = {"due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9, "dieci": 10,
                 "undici": 11, "dodici": 12, "tredici": 13, "quattordici": 14, "quindici": 15, "sedici": 16,
                 "diciassette": 17, "diciotto": 18, "diciannove": 19, "venti": 20, "ventiquattro": 24, "trenta": 30,
                 "quaranta": 40, "quarantacinque": 45, "cinquanta": 50, "sessanta": 60, "settanta": 70, "ottanta": 80,
                 "novanta": 90, "cento": 100, "centoventi": 120, "centottanta": 180, "duecento": 200, "mille": 1000}
_LATIN = ("bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "novies", "nonies", "decies", "undecies",
          "duodecies", "terdecies")


def numbers(text: Any) -> set:
    """The numbers a text states, as the check compares them: digits (thousands' dots and decimals dropped: «85.000» is
    85000), a number word as its digits («quaranta» 40), an article's latin suffix kept with its number («168-bis»)."""
    flat = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", str(text or ""))
    flat = re.sub(r"(?<=\d),\d+", "", flat)
    toks = words(flat)
    out = set()
    for i, w in enumerate(toks):
        if w.isdigit():
            n = str(int(w))
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if _sx.on():            # 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the shared list, «nonies» read
                out.add(f"{n}-{_sx.canonical(nxt)}" if nxt in _sx.FULL else n)
                continue
            out.add(f"{n}-{nxt}" if nxt in _LATIN else n)
        elif w in _NUMBER_WORDS:
            out.add(str(_NUMBER_WORDS[w]))
    return out


FAMILY_PREFIX = 5      # a stem of at least 5 letters that begins the other: one word family («delib» / «deliber»)
# v79.19.30: «a wrong term fails» -- the legal terms of the five error classes and the procedure (procedibilità,
# prescription and decadence, rite and court, remedies, damages, circumstances, sanctions): one a claim states must be in
# its source, whatever the share (term_not_found); the 1 Dec re-judge: «rito ordinario» passed at 0.62, «si prescrive in
# sei anni» on art. 624 at 0.75
KEY_TERMS = ("querela ufficio prescrizione prescrive prescritto decadenza decade perentorio rito ordinario sommario "
             "semplificato competenza competente tribunale appello cassazione ricorso opposizione impugnazione "
             "impugnabile reclamo risoluzione recesso risarcimento restituzione riduzione nullità nullo annullamento "
             "annullabile rescissione emergente cessante aggravante aggravato attenuante tenuità reclusione arresto "
             "multa ammenda sospensione mensilità reintegrazione indennità mediazione negoziazione ingiunzione sfratto "
             "convalida sequestro pignoramento")


def _in(stem_: str, theirs: set) -> bool:
    """The stem is among the source's -- the same, or (Snowball cutting a family two ways: «delibera» delib,
    «deliberazione» deliber) the shorter of the two, FAMILY_PREFIX letters at least, beginning the other."""
    if stem_ in theirs:
        return True
    return any((len(stem_) >= FAMILY_PREFIX and t.startswith(stem_)) or (len(t) >= FAMILY_PREFIX and stem_.startswith(t))
               for t in theirs)


def supports(text: str, source: str, facts: str = "") -> Tuple[bool, str, Dict[str, Any]]:
    """(kept?, reason, {"share", "missing_words", "missing_numbers", "fact_words"}): the claim's content words found in
    the source at CONTENT_SHARE or more (content_not_found; a word found by its stem's family: _in), each of its numbers
    in the source (number_not_found). v79.19.30: facts -- the case's own fact sentences, when the source is not one: a
    word or a number of the claim the source lacks and the facts hold is the case's, read against the case, out of the
    count (the 1 Dec smoke: «sottrarre merce dal magazzino e rivenderla con un nome falso rientra nel furto, art. 624»
    struck at 0.2 for the facts' words); a claim left with no word of its own is content_not_found."""
    mine, theirs = content_words(text), set(content_words(source))
    found = [w for w in mine if _in(w, theirs)]
    told = set(content_words(facts)) if facts else set()
    fact_words = [w for w in mine if w not in found and w in told]
    mine = [w for w in mine if w not in fact_words]
    share = round(len(found) / len(mine), 2) if mine else 0.0
    missing_numbers = sorted(numbers(text) - numbers(source) - (numbers(facts) if facts else set()))
    missing_terms = [w for w in mine if w not in found and w in _KEY_STEMS]
    detail = {"share": share, "missing_words": [w for w in mine if w not in found], "missing_numbers": missing_numbers,
              "fact_words": fact_words, "missing_terms": missing_terms}
    if missing_terms:                   # a wrong term fails whatever the share
        return False, "term_not_found", detail
    if share < CONTENT_SHARE:
        return False, "content_not_found", detail
    if missing_numbers:
        return False, "number_not_found", detail
    return True, "", detail


_KEY_STEMS = frozenset(stem(w) for w in words(KEY_TERMS))


def source_text(src: Dict[str, str]) -> str:
    """What a claim is checked against: an article with its label and rubrica, a passage with its article's label."""
    if src["kind"] == "A":
        return f"{src['label']} {src.get('rubrica') or ''} {src['text']}"
    if src["kind"] == "R":
        return f"{src['label']} {src['text']}"
    return src["text"]


def sources(texts: Sequence[Dict[str, Any]], rendered: str, sentences: Sequence[Dict[str, Any]]
            ) -> List[Dict[str, str]]:
    """The material's sources by id, in the message's order: A<n> each article given (label, rubrica, status, text),
    R<n> each checked passage under it, P1 the procedural block (v79.19.30: one source -- by its lines the model cited
    their headings, «**Termini**», for what the next line said), the case's sentences by their S-ids."""
    out: List[Dict[str, str]] = []
    passages: List[Tuple[str, Dict[str, Any]]] = []
    for t in texts:
        if not t.get("text"):
            continue
        out.append({"id": f"A{sum(1 for x in out if x['kind'] == 'A') + 1}", "kind": "A", "label": t["label"],
                    "rubrica": str(t.get("rubrica") or ""), "status": str(t.get("status") or ""), "text": t["text"]})
        passages += [(t["label"], p) for p in t.get("passages") or []]
    for n, (label, p) in enumerate(passages, 1):
        out.append({"id": f"R{n}", "kind": "R", "label": label, "text": str(p.get("text") or ""),
                    "frase": str(p.get("frase") or "")})
    block = "\n".join(x.strip() for x in (rendered or "").split("\n") if x.strip())
    if block:
        out.append({"id": "P1", "kind": "P", "label": "blocco processuale", "text": block})
    for s in sentences or []:
        if isinstance(s, dict) and s.get("id") and str(s.get("text") or "").strip():
            out.append({"id": str(s["id"]), "kind": "S", "label": "fatto", "text": str(s["text"])})
    return out


def _block(src: Dict[str, str]) -> str:
    if src["kind"] == "A":
        head = f"[{src['id']}] ARTICOLO: {src['label']}" + (f" — {src['rubrica']}" if src.get("rubrica") else "")
        from .opinion_writer import writer_status       # 79.19.40.35 (part 8a): no grade word
        return head + (f"\nSTATO: {writer_status(src['status'])}" if src.get("status") else "") + f"\n{src['text']}"
    if src["kind"] == "R":
        return f"[{src['id']}] (su {src['label']}) «{src['text']}»" + (f" (riguarda {src['frase']})"
                                                                       if src.get("frase") else "")
    return f"[{src['id']}] {src['text']}"


def numbered(asked: Sequence[str]) -> str:
    """v79.19.30: the questions as call 1 and call 2 read them, «1) … 2) …», one a line."""
    return "\n".join(f"{n}) {q}" for n, q in enumerate(asked, 1))


def _case_head(case: str, questions: str, asked: Sequence[str], reference: str) -> str:
    out = f"CASO:\n{(case or '').strip()}" + (f"\n{questions.strip()}" if (questions or "").strip() else "")
    if reference:
        out += f"\n\n{REFERENCE_LEAD}: {reference}"
    if asked:
        out += f"\n\n{QUESTIONS_HEADING}:\n{numbered(asked)}"
    return out


def claims_messages(case: str, questions: str, srcs: Sequence[Dict[str, str]], asked: Sequence[str] = (),
                    reference: str = "", answers: bool = True, note: str = "") -> List[Any]:
    """Call 1: the system text and the material, each source by its id. v79.19.30: the numbered questions (asked) a
    «risposta» names by number, the case's reference date. 79.19.40.6 (item 1): answers False -- the case holds no
    question: CLAIMS_SYSTEM_NO_QUESTIONS."""
    from langchain_core.messages import HumanMessage, SystemMessage
    by_kind = lambda k: [s for s in srcs if s["kind"] == k]
    parts = [_case_head(case, questions, asked, reference)]
    if by_kind("S"):
        parts.append(f"{FACTS_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("S")))
    if (note or "").strip():        # 79.19.40.23 (DISTINCTION_NOTES): before the material -- no source, no id
        parts.append(note.strip())
    if by_kind("A"):
        parts.append("TESTI DEGLI ARTICOLI:\n\n" + "\n\n".join(_block(s) for s in by_kind("A")))
    if by_kind("R"):
        parts.append(f"{PASSAGES_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("R")))
    if by_kind("P"):
        parts.append(f"{PROCEDURE_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("P")))
    return [SystemMessage(content=CLAIMS_SYSTEM if answers else CLAIMS_SYSTEM_NO_QUESTIONS),
            HumanMessage(content="\n\n".join(parts))]


def read_claims(raw: str) -> List[Dict[str, Any]]:
    """The reply's claim objects (a JSON array, else the objects found in it); [] when none."""
    text = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.MULTILINE).strip()
    try:
        got = json.loads(text)
        if isinstance(got, dict):
            got = got.get("claims") or got.get("affermazioni") or []
        return [x for x in got if isinstance(x, dict)] if isinstance(got, list) else []
    except ValueError:
        out = []
        for m in re.finditer(r"\{[^{}]*\}", text):
            try:
                x = json.loads(m.group(0))
            except ValueError:
                continue
            if isinstance(x, dict):
                out.append(x)
        return out


def _question_number(value: Any) -> Optional[int]:
    m = re.search(r"\d+", str(value if value is not None else ""))
    return int(m.group(0)) if m else None


def cap(claims: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v79.19.30: the claims in KINDS order (a kind not among them last; each kind's own order kept), at most
    CLAIMS_CAP."""
    rank = {k: i for i, k in enumerate(KINDS)}
    ordered = sorted(enumerate(claims), key=lambda x: (rank.get(str(x[1].get("kind") or "").strip().lower(),
                                                                len(KINDS)), x[0]))
    return [c for _, c in ordered][:CLAIMS_CAP]


def _article_number(label: str) -> str:
    return (str(label or "").split() or [""])[0].lower()


def normalise_source(raw: Any, srcs: Sequence[Dict[str, str]]) -> str:
    """v79.19.31: the id a claim names, as the material holds it -- «[A3]» A3; «A1455» (the article's number, not its
    id: 11 claims of the 1 Dec measure) the one given article numbered 1455; any «P<n>» P1 (the block is one source)."""
    sid = re.sub(r"[\s\[\]]", "", str(raw or "")).upper()
    ids = {x["id"].upper() for x in srcs}
    if sid in ids or not sid:
        return sid
    m = re.fullmatch(r"(?:A|ART\.?)(\d+(?:-?[A-Z]+)?)", sid)
    if m:
        number = re.sub(r"(\d)([a-z])", r"\1-\2", m.group(1).lower())
        hits = [x["id"] for x in srcs if x["kind"] == "A" and _article_number(x["label"]) == number]
        if len(hits) == 1:
            return hits[0]
    if re.fullmatch(r"P\d+", sid) and "P1" in ids:
        return "P1"
    return sid


def dedupe(claims: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v79.19.31: each claim once -- the same words (words()) and source a repeat (1 Dec: one case's claims call gave two
    claims ten times each)."""
    seen, out = set(), []
    for c in claims:
        key = (" ".join(words(c.get("text"))), re.sub(r"[\s\[\]]", "", str(c.get("source") or "")).upper())
        if key[0] and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def is_legal(claim: Dict[str, Any]) -> bool:
    """A statement of law, not of fact: it cites an article, or the claims call said «diritto»; with no «natura»
    given, a legal word (_LEGAL_RE, KEY_TERMS) decides."""
    from . import citations
    text = str(claim.get("text") or "")
    if citations.article_refs(text):
        return True
    natura = str(claim.get("natura") or "").strip().lower()
    if natura.startswith("dirit") or natura in ("legale", "norma", "law"):
        return True
    if natura.startswith("fatt") or natura == "fact":
        return False
    return bool(_LEGAL_RE.search(text)) or any(w in _KEY_STEMS for w in content_words(text))


def grounded(text: str, source: str, facts: str = "") -> Dict[str, List[str]]:
    """(b): the legal terms (KEY_TERMS) and the numbers of the text that its source does not have -- {"missing_terms",
    "missing_numbers"}; a number the case's own words hold (facts) is the case's."""
    theirs = set(content_words(source))
    terms = [w for w in content_words(text) if w in _KEY_STEMS and not _in(w, theirs)]
    nums = sorted(numbers(text) - numbers(source) - (numbers(facts) if facts else set()))
    return {"missing_terms": terms, "missing_numbers": nums}


def check(claims: Sequence[Dict[str, Any]], srcs: Sequence[Dict[str, str]], asked: Sequence[str] = ()
          ) -> Dict[str, Any]:
    """v79.19.31 (two judges): (a) and (b) on each claim -- its source (normalise_source) given and of the kind it needs
    (a legal statement: LEGAL_SOURCES; a factual one: FACT_SOURCES), every legal term and number it states in that
    source (grounded). {"total", "kept" (those that pass: the judge -- (c) -- reads them next), "struck" [{..., "reason",
    "verdicts"}]}; each claim's "verdicts" {"a", "b", "c"}. The case's own numbers (its fact sentences, the questions it
    asks) are the case's."""
    by_id = {x["id"].upper(): x for x in srcs}
    facts = "\n".join([x["text"] for x in srcs if x["kind"] == "S"] + [str(q) for q in asked or []])
    kept: List[Dict[str, Any]] = []
    struck: List[Dict[str, Any]] = []
    for n, c in enumerate(claims, 1):
        legal = is_legal(c)
        item = {"id": str(c.get("id") or f"C{n}"), "kind": str(c.get("kind") or "").strip().lower(), "text": " ".join(
            str(c.get("text") or "").split()), "source": normalise_source(c.get("source"), srcs),
                "source_as_written": str(c.get("source") or ""), "domanda": _question_number(c.get("domanda")),
                "natura": "diritto" if legal else "fatto", "verdicts": {"a": None, "b": None, "c": None}}
        if not item["text"]:
            continue
        src = by_id.get(item["source"])
        if src is None:
            item["verdicts"]["a"] = False
            struck.append({**item, "reason": "no_source" if not item["source"] else "source_not_given"})
            continue
        if src["kind"] not in (LEGAL_SOURCES if legal else FACT_SOURCES):
            item["verdicts"]["a"] = False
            struck.append({**item, "reason": "wrong_source_kind"})
            continue
        item["verdicts"]["a"] = True
        miss = grounded(item["text"], source_text(src), facts if src["kind"] != "S" else "")
        item["verdicts"]["b"] = not (miss["missing_terms"] or miss["missing_numbers"])
        if not item["verdicts"]["b"]:
            struck.append({**item, "reason": "term_not_found" if miss["missing_terms"] else "number_not_found", **miss})
            continue
        kept.append({**item, "label": src["label"], "source_kind": src["kind"]})
    return {"total": len(kept) + len(struck), "kept": kept, "struck": struck}


def judge_messages(claims: Sequence[Dict[str, Any]], srcs: Sequence[Dict[str, str]]) -> List[Any]:
    """(c): one batched call -- each source the claims cite once (JUDGE_SOURCE_CHARS at most), then the claims by id
    with their source's id."""
    from langchain_core.messages import HumanMessage, SystemMessage
    by_id = {x["id"].upper(): x for x in srcs}
    cited = list(dict.fromkeys(c["source"] for c in claims))
    blocks = [f"[{sid}] {source_text(by_id[sid])[:JUDGE_SOURCE_CHARS]}" for sid in cited if sid in by_id]
    lines = [f"{c['id']} (fonte {c['source']}): {c['text']}" for c in claims]
    human = "FONTI:\n\n" + "\n\n".join(blocks) + "\n\nAFFERMAZIONI:\n" + "\n".join(lines)
    return [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=human)]


def judge_tokens(n: int) -> int:
    return max(200, n * JUDGE_TOKENS_PER_CLAIM + 100)


def read_judgement(raw: str) -> Dict[str, Optional[bool]]:
    """The judge's verdicts by claim id: True «sì», False «no»; {} when the reply holds none."""
    text = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.MULTILINE).strip()
    got: Dict[str, Any] = {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            got = parsed
        elif isinstance(parsed, list):
            got = {str(x.get("id")): x.get("verdetto") or x.get("verdict") or x.get("risposta")
                   for x in parsed if isinstance(x, dict)}
    except ValueError:
        got = dict(re.findall(r"\"?(C\d+)\"?\s*[:=]\s*\"?(s[iì]|no|yes|true|false)\b", text, re.IGNORECASE))
    out: Dict[str, Optional[bool]] = {}
    for k, v in got.items():
        word = str(v).strip().lower()
        if word in ("sì", "si", "yes", "true", "vero"):
            out[str(k).strip().upper()] = True
        elif word in ("no", "false", "falso"):
            out[str(k).strip().upper()] = False
    return out


def apply_judgement(checked: Dict[str, Any], verdicts: Dict[str, Optional[bool]]) -> Dict[str, Any]:
    """(c) on the claims (a) and (b) kept: «sì» kept, «no» struck (judge_no), no verdict struck (judge_missing)."""
    kept, struck = [], list(checked["struck"])
    for c in checked["kept"]:
        v = verdicts.get(c["id"].upper())
        c = {**c, "verdicts": {**c["verdicts"], "c": {True: "sì", False: "no"}.get(v)}}
        if v is True:
            kept.append(c)
        else:
            struck.append({**c, "reason": "judge_no" if v is False else "judge_missing"})
    return {"total": checked["total"], "kept": kept, "struck": struck}


def uncovered(asked: Sequence[str], kept: Sequence[Dict[str, Any]]) -> List[str]:
    """v79.19.30: what no kept claim covers -- each part (PART_NAMES: qualificazione, linea, rischio) with no kept claim
    of its kind, each question (its number) no kept «risposta» names; as call 2 reads them."""
    kinds = {c.get("kind") for c in kept}
    answered = {c.get("domanda") for c in kept if c.get("kind") == "risposta"}
    out = [name for kind, name in PART_NAMES.items() if kind not in kinds]
    out += [f"domanda {n}) {q}" for n, q in enumerate(asked, 1) if n not in answered]
    return out


def _claim_line(c: Dict[str, Any]) -> str:
    where = {"A": f"art. {c['label']}", "P": "blocco processuale", "R": f"giurisprudenza su art. {c['label']}",
             "S": f"fatto {c['source']}"}.get(c.get("source_kind"), c.get("label") or "")
    kind = c.get("kind") or "-"
    if kind == "risposta" and c.get("domanda"):
        kind = f"risposta alla domanda {c['domanda']}"
    return f"- [{c['id']}] ({kind}; {where}) {c['text']}"


def prose_messages(case: str, questions: str, kept: Sequence[Dict[str, Any]], system_parts: str,
                   asked: Sequence[str] = (), reference: str = "", missing: Sequence[str] = ()) -> List[Any]:
    """Call 2: the writer's four parts, PROSE_RULE and DATES_RULE; the case (with its reference date and the numbered
    questions), the kept claims, and (v79.19.30) what no kept claim covers (uncovered) under UNCOVERED_HEADING."""
    from langchain_core.messages import HumanMessage, SystemMessage
    human = (_case_head(case, questions, asked, reference)
             + f"\n\n{CLAIMS_HEADING}:\n" + ("\n".join(_claim_line(c) for c in kept) or "- (nessuna)"))
    if missing:
        human += f"\n\n{UNCOVERED_HEADING}:\n" + "\n".join(f"- {x}" for x in missing)
    system = system_parts + "\n" + PROSE_RULE.format(heading=UNCOVERED_HEADING) + "\n" + DATES_RULE
    return [SystemMessage(content=system), HumanMessage(content=human)]


def pairs(sentence: str, claim: Dict[str, Any], source: str = "") -> bool:
    """v79.19.31: a prose sentence restates a kept claim by rule (b) -- every legal term and number of the sentence in the
    claim or its source, one of them (or, with none, two content words) in the claim itself."""
    ground = f"{claim.get('text') or ''} {source}"
    miss = grounded(sentence, ground)
    if miss["missing_terms"] or miss["missing_numbers"]:
        return False
    mine = content_words(sentence)
    theirs = set(content_words(claim.get("text") or ""))
    marked = [w for w in mine if w in _KEY_STEMS] + sorted(numbers(sentence))
    if marked:
        return any((_in(w, theirs) if not w[0].isdigit() else w in numbers(claim.get("text") or "")) for w in marked) \
            or sum(1 for w in mine if _in(w, theirs)) >= 2
    return sum(1 for w in mine if _in(w, theirs)) >= 2


def unmatched(text: str, kept: Sequence[Dict[str, Any]], srcs: Sequence[Dict[str, str]] = ()
              ) -> Tuple[str, List[str]]:
    """(the prose with each legal sentence -- _LEGAL_RE -- that no kept claim pairs with (pairs, v79.19.31) marked
    VERIFY_MARK, those sentences). A sentence already marked is left as it is; headings, questions and short lines are
    not statements."""
    from .opinion_writer import _sentences
    by_id = {x["id"].upper(): x for x in srcs or []}
    grounds = [(c, source_text(by_id[c["source"]]) if c.get("source") in by_id else "") for c in kept]
    flagged: List[str] = []
    out: List[str] = []
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip() or paragraph.lstrip().startswith("#") or len(words(paragraph)) < 5 \
                or re.fullmatch(r"\s*\*\*[^*]+\*\*\s*", paragraph):     # v79.19.30: a heading is no statement
            out.append(paragraph)
            continue
        kept_sentences = []
        for sentence in _sentences(paragraph):
            s = sentence.strip()
            if s and _LEGAL_RE.search(s) and not s.endswith(VERIFY_MARK) and not _UNSUPPORTED_RE.search(s) \
                    and not s.rstrip("* ").endswith("?") \
                    and not any(pairs(s, c, src) for c, src in grounds):
                flagged.append(s[:200])
                s = f"{s} {VERIFY_MARK}"
            kept_sentences.append(s)
        out.append(" ".join(kept_sentences))
    return "\n".join(out), flagged


_UNSUPPORTED_RE = re.compile(r"\bsulle\s+fonti\s+disponibili\s+non\s+(?:[èeé]|e')\s+possibile\s+affermare\b",
                             re.IGNORECASE)


def unsupported(text: str) -> List[str]:
    """v79.19.30: the prose's sentences saying a point cannot be stated on the sources (UNSUPPORTED_LEAD)."""
    from .opinion_writer import _sentences
    return [x.strip()[:200] for p in (text or "").split("\n") for x in _sentences(p) if _UNSUPPORTED_RE.search(x)]


def loop(text: str) -> str:
    """v79.19.30: why the prose is a loop -- "" when it is not: more than LOOP_CHARS characters, or a word 4-gram
    repeated more than LOOP_REPEATS times, each repeat within LOOP_SPAN words of the one before (a run); the
    UNSUPPORTED_LEAD the prose is asked to repeat left out (the 1 Dec smoke: «non è possibile affermare» six times)."""
    if not (text or "").strip():
        return "empty"              # v79.19.31: an empty reply (1 Dec: cond_delibera's prose, 74 s, nothing written)
    if len(text or "") > LOOP_CHARS:
        return f"length {len(text)} > {LOOP_CHARS}"
    toks = words(_UNSUPPORTED_RE.sub(" ", text or ""))     # the sentence asked for each point not covered: no loop
    last: Dict[Tuple[str, ...], Tuple[int, int]] = {}
    for i in range(len(toks) - LOOP_GRAM + 1):
        gram = tuple(toks[i:i + LOOP_GRAM])
        at, run = last.get(gram, (-LOOP_SPAN - 1, 0))
        run = run + 1 if i - at <= LOOP_SPAN else 1
        last[gram] = (i, run)
        if run > LOOP_REPEATS:
            return f"«{' '.join(gram)}» repeated {run} times within {LOOP_SPAN} words each"
    return ""
