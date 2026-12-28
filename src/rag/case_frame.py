"""v79.14.0: the case frame -- one model call at the very top of the pipeline, before intake's rules run, reads the case
frame from the request's full text; the code verifies every field against the text and never overrides a verified
frame with a regex. Intake's and posture's rules are the fallback for the fields the model leaves empty or that fail
verification.

Behind CASE_FRAME (default off: nothing here runs, no output changes). The tables, the vocabularies and the prompt are
data/case_frame.json (DATA_FILE); the prompt is hashed (prompt_hash) and the hash logged with every run. (Not the older
CASE_FRAME_ENABLED of defensive_generation._case_frame: another path, another flag.)

The call (read): one call, thinking off (chat_template_kwargs enable_thinking=False, as applicability.request_kwargs),
temperature 0, a JSON reply, the request's full text. The reply:
  parti               [{nome, ruolo_nel_fatto, lato ∈ cliente | controparte | terzo | autorità}]
  cliente             {nome, perche} -- the party the questions are written for, its perché quoting the sentence
  ruolo               {valore ∈ attore | convenuto | imputato/indagato | persona_offesa | ricorrente | resistente |
                       sconosciuto, perche}
  rito                {valore ∈ intake's riti, perche}
  stadio              {valore ∈ pre_filing | indagini | primo_grado | appello | cassazione | esecuzione | sconosciuto,
                       perche}
  addebito_o_domanda  {articolo or null, descrizione, frase}
  istituto            {testo, frase}
  quesiti             [the questions verbatim, in order]
Each value is mapped onto intake's own vocabulary by the data (ruolo «imputato/indagato» -> intake «imputato»,
«ricorrente» -> «attore», «resistente» -> «convenuto»; stadio «appello» / «cassazione» -> «impugnazione»): every
verified value carries both («valore», «intake»). A failed call, a reply that is no JSON object, a call not back by
«deadline_s» (15 s): the whole frame empty, every field to the fallback, logged -- never a crash. v79.19.15
(release): a call not back by «deadline_s» is asked once more («retries», 1), the first still running, within
«deadline_total_s» (30 s) in all -- 79.19.40.18 (part 1): the first call's reply when it is back by then, else the
second's (a fixed rule, never the first to arrive: channel_guard.waited; a failed call is asked once more too) (frame_retried); none in time: frame_timeout,
logged «frame_timeout», and the fallback field by field -- the rules' own values (read's «fallback»: intake's
questions) verified as a reply's are (a whole question of the text), the other fields to intake's and posture's rules
as before; never the whole frame.

The verification (verify -- pure code, no model). Every quote is matched as the 79.13 fit checker matches a passage
(applicability.passage_at: word by word, each content word by its stem, short words, numbers and «non» exactly, never
just after a negation of the text):
  - a perché / frase: its quoted passages («…», “…”, "…") each in the text -- or, with no quote marks, the whole of it;
    v79.19.21 (item 1): a passage shortened with «…» (or «...», «[…]») is found when every part of it is;
  - a name (a party's, the client's): exactly, never by stem (name_found: «Mario Rossi» is not «Maria Rossi»; titles
    aside, the company forms written one way: «Orsa Srl» is «Orsa S.r.l.»);
  - parti: each party's name in the text and its lato in the vocabulary, else the party dropped (an off-schema lato
    saying controparte still bars it as the client); its ruolo_nel_fatto blanked when a content word of it is not in
    the text;
  - cliente: a quote found (no quote: never accepted) that shows it (more than its bare name; a quote naming another
    party and not it: refused), its name in the text, one of the verified parties with lato cliente, never a party
    the reply lists as controparte, never another listed party than the user's «assisto X», never named only «a
    carico di» in its quote unless the text says the lawyer assists or defends it; one client only (a list of more:
    dropped); refused on its sides, it takes the reply's ruolo with it;
  - ruolo / rito / stadio: a value of the vocabulary and its quote found (no quote: never accepted); «sconosciuto» with
    its quote found is a verified value (the honesty line, neither side's wording: role_unknown) -- with no quote, the
    field is empty and falls back;
  - addebito_o_domanda: its frase found; its descrizione blanked when a content word of it is not in the text; in a
    penal rito (the frame's -- «sconosciuto» is none --, else rito_hint, the fallback's) its articolo, if any, a penal
    provision (is_penal: the c.p., the civil code's reati societari, a penal law's penal articles -- data
    «penal_provisions.laws», by range) -- else the article is dropped and counted charge_rito_dropped; a bare number
    takes the code the text cites it with, else the article is dropped (frame_unverified.addebito_o_domanda.articolo);
  - istituto: its frase found and its testo in the lawyer's words (every content word in the text);
  - quesiti: each a whole question of the text (question_units), else dropped; the kept ones in the text's order,
    once each. v79.19.16 (item 1): a quesito that is a piece of one compound question of the text («Entro quale
    termine?» of «Posso impugnare la delibera, entro quale termine e davanti a chi?») is verified as that whole
    question: the text's question kept, the pieces its sub-questions (frame «sottoquesiti» {question: [pieces]}, the
    answers section's; counter frame_quesiti_from_pieces); a piece found in two different questions is dropped as
    before. read: with no model quesito verified, the rules' quesiti (fallback), verified the same way (from_rules,
    frame_quesiti_from_rules) -- never mixed with a verified model quesito.
A field that fails is dropped and logged (log «case_frame_unverified»; counter frame_unverified.<field>).

  read(text, call=None, rito_hint="", fallback=None)
                                        the step: {"frame", "status", "error", "seconds", "prompt_hash", "verified",
                                         "unverified", "empty", "fallback", "counters", "log", "attempts",
                                         "from_rules"}; call(messages, kwargs) -> reply text replaces the model (tests,
                                         the timing script); fallback: the rules' values for a call not back
                                         ({"quesiti": [...]})
  verify(raw, text, rito_hint="")       the reply checked: the same dict without the call's keys
  fallback_fields(result)               the fields the rules fill (empty or unverified; all when the call failed)
  count_fallback(counters, field)       build B: a rule filled the field -- frame_fallback.<field> += 1
  intake_view(result)                   the verified frame in intake's words: {client, role, rito, stage, charge,
                                         institution, questions, sub_questions, role_unknown} (None where the
                                         rules decide)
  role_unknown(result)                  a verified «sconosciuto» role: the honesty line, neither side's wording
  fit_context(result)                   the verified frame as the 79.13 applicability judgment's context ("" none)

Counters: frame_fields_verified (the fields verified non-empty, of the eight), frame_unverified.<field> (a field
dropped by verification; a party or a question dropped counts one each; a part blanked counts as
frame_unverified.<field>.<part>), charge_rito_dropped (a non-penal article as a penal rito's charge, dropped -- the
reply's error, never in the frame), frame_failed (the call failed, its reply was no JSON object, or it ran out of
time), frame_seconds.

The binding (build B). The step runs in intake.request_intake, before intake's rules (once per request: the API, the
case-first flow, the sims all read the intake there; a follow-up reuses the state's frame, a new case reads its own),
the result in the intake («case_frame») and the state (state["case_frame"], interactive_flow.take_intake). The verified
frame is the single source of client, role, rito, stage, charge or claim, institution and questions: intake takes them
first (confidence «frame»: its rules, the model and derive_role only fill what the frame leaves); every later step that
re-derives one defers (defer: a different value is logged frame_conflict with the step's name and loses) --
intake.resolve, posture.of, posture.choose_charge (and the decomposition's charge), interactive_flow.stated's client,
settle_client, client_of, clients_of (the rules' several clients only around the frame's own), the plan's client and
position and the extraction's position (position), the first read's client and institution
(the frame's institution the first one module activation reads: interactive_flow.read_institutions), the method's
«Risposte ai quesiti» (intake's questions). A verified «sconosciuto» role: the honesty line, neither side's wording.
  held(holder) / bound(holder, field) / defer(holder, field, step, proposed) / conflict(...)
  audit(state)       the counters on the delivered answer: frame_fallback.<field> (the rules filled it),
                     frame_conflict (a bound field delivered changed: must be 0), frame_conflict_attempts (the steps
                     that disagreed and lost), role_flip (intake's role not the method's, or the counterparty taken as
                     client: must be 0), charge_rito_mismatch (a penal rito's held charge no penal provision: must be 0)
"""

import contextvars
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _Timeout
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _flag_enabled
from . import suffixes_full as _sx

logger = logging.getLogger(__name__)

FLAG = "CASE_FRAME"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "case_frame.json")
FIELDS = ("parti", "cliente", "ruolo", "rito", "stadio", "addebito_o_domanda", "istituto", "quesiti")
VALUE_FIELDS = {"ruolo": "ruoli", "rito": "riti", "stadio": "stadi"}
PENAL_RITI = ("penale", "penale_gdp")
COUNTERS = ("frame_fields_verified",) + tuple(f"frame_unverified.{f}" for f in FIELDS) + \
    tuple(f"frame_fallback.{f}" for f in FIELDS) + ("charge_rito_dropped", "frame_failed", "frame_seconds") + \
    ("frame_corrections_applied", "frame_pretese_count", "frame_article_disputed", "frame_role_deduced") + \
    ("frame_hypothesis_confirmed", "frame_hypothesis_dropped", "frame_article_uncited") + \
    ("frame_retried", "frame_timeout") + \
    ("frame_quesiti_from_pieces", "frame_quesiti_from_rules") + \
    ("frame_role_from_side",)  # v79.19.0; .1 (1); .2 (2); v79.19.15 (release): the read's one retry; v79.19.16 (item
#   1): a quesito verified as the whole question its pieces are, the rules' quesiti; 79.19.40.12 (D): a role that did
#   not fit the rite, read as the rite's role of its side (fit_role)
OK, FAILED, MALFORMED, TIMEOUT, NO_TEXT = "ok", "failed", "malformed", "timeout", "no_text"
# v79.19.0 (item 3): the frame may read several charges / claims (addebito_o_domanda a list of 1..MAX_PRETESE); the
# first is the charge the principale line is built on (frame «addebito_o_domanda»), every verified one is in frame
# «addebiti» (the others: alternative lines, their own §4 schede). (item 4) a role the text does not state but the
# facts allow to deduce: «fonte»: «dedotto» (frame ruolo «dedotto»: the banner says so). (item 5) the article the facts
# point to when it differs from the one the text names: «articolo_dai_fatti» (frame addebito «articolo_fatti»,
# «disputed»: both go to the fit, the judgment decides -- apply_fit).
MAX_PRETESE = 3
DEDUCED = "dedotto"
SETTLED = "settled"             # state["frame"]: the corrected frame, written once (settle), read by every later step
CORRECTION_EVENT = "frame_correction"


def enabled() -> bool:
    return _flag_enabled(FLAG)


@lru_cache(maxsize=1)
def config() -> Dict[str, Any]:
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def prompt_system() -> str:
    return "\n".join(config()["prompt_system"])


def prompt_hash() -> str:
    from . import client_stance         # 79.19.40.74 (5, CLIENT_STANCE): its instruction hashed with the prompt ("" off)
    extra = client_stance.prompt_addition(numbers_on())
    return hashlib.sha256((prompt_system() + extra).encode("utf-8")).hexdigest()[:12]


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the step
        pass


def _ap():
    from . import applicability
    return applicability


def _es():
    from . import element_schemas
    return element_schemas


def _flat(value: Any) -> str:
    return " ".join(str(value or "").split())


# --- the words --------------------------------------------------------------------------------------------------------

def found_at(text: str, quote: str) -> Optional[int]:
    """Where a quote occurs in the text -- the fit checker's own match (applicability.passage_at: word by word, stem
    tolerant, never just after a negation); None when it does not."""
    return _ap().passage_at(text, _flat(quote).strip(" «»“”\"'.,;:"))


def quote_check(text: str, said: Any) -> Tuple[bool, List[str], str]:
    """(found, the quoted passages, why not) for a perché or a frase: its quoted passages («…», “…”, "…") each in the
    text; with no quote marks, the whole of it. An empty one: not found («senza citazione»)."""
    s = _flat(said)
    if not s:
        return False, [], "senza citazione"
    quoted = _ap().quotes(s) or [s.strip(" «»“”\"'")]
    for q in quoted:
        if found_at(text, q) is None and not _shortened_found(text, q) and not scan_found(text, q):
            return False, quoted, f"citazione non nel testo: «{q[:160]}»"
    return True, quoted, ""


# 79.19.40.39 (part 3a): the quote check's own repair for scanned documents -- after the word match fails, the quote and
# the text compared normalised (case, accents, line-break hyphenation, whitespace, punctuation, the characters a scan
# commonly confuses); the quote passes when a window of the text of its own length matches it at QUOTE_MATCH_MIN or more.
QUOTE_MATCH_SETTING = "QUOTE_MATCH_MIN"
QUOTE_MATCH_DEFAULT = 0.9
QUOTE_MATCH_MIN_CHARS = 20          # a shorter quote (normalised) is never matched by similarity: too little to tell
_SCAN_CHARS = str.maketrans({"0": "o", "1": "l", "|": "l", "!": "l", "i": "l", "5": "s", "€": "e", "$": "s"})
_SCAN_PAIRS = (("rn", "m"), ("vv", "w"), ("cl", "d"))
_HYPHEN_BREAK_RE = re.compile(r"(\w)[-­¬]\s*\n\s*(\w)")


def quote_match_min() -> float:
    """QUOTE_MATCH_MIN (default 0.9); not a number, or outside (0, 1]: the default."""
    raw = os.getenv(QUOTE_MATCH_SETTING)
    if raw is None or not str(raw).strip():
        return QUOTE_MATCH_DEFAULT
    try:
        value = float(str(raw).strip())
    except ValueError:
        return QUOTE_MATCH_DEFAULT
    return value if 0 < value <= 1 else QUOTE_MATCH_DEFAULT


def scan_plain(value: Any) -> str:
    """79.19.40.39.1 (part 3): scan_normal without its two-letter mappings (rn/m, vv/w, cl/d) -- a scan's «dcl» for
    «del» is one look-alike swap here, where scan_normal makes it «dd»."""
    import unicodedata
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", str(value or "").replace("\u00ad", ""))
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.translate(_SCAN_CHARS))


def scan_normal(value: Any) -> str:
    """The text as the similarity reads it: line-break hyphenation joined, accents folded, lower case, the scan's
    confusions mapped on both sides (0/o, 1/l/i/|, 5/s, rn/m, vv/w, cl/d), every character but a-z and 0-9 out
    (spaces too: a scan splits and joins words)."""
    import unicodedata
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", str(value or "").replace("­", ""))
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    s = s.translate(_SCAN_CHARS)
    s = re.sub(r"[^a-z0-9]", "", s)
    for a, b in _SCAN_PAIRS:
        s = s.replace(a, b)
    return s


def scan_score(text: str, quote: str) -> float:
    """The best similarity (difflib's ratio, 0..1) of the normalised quote with a window of the normalised text of the
    same length; 0.0 for a quote shorter than QUOTE_MATCH_MIN_CHARS or an empty text."""
    from difflib import SequenceMatcher
    q, t = scan_normal(quote), scan_normal(text)
    n = len(q)
    if n < QUOTE_MATCH_MIN_CHARS or not t:
        return 0.0
    if len(t) <= n:
        return SequenceMatcher(None, q, t, autojunk=False).ratio()
    sm = SequenceMatcher(None, autojunk=False)
    sm.set_seq2(q)
    floor = quote_match_min() - 0.15         # the coarse pass keeps windows a refinement could lift over the bound
    stride = max(1, n // 8)
    best, at = 0.0, -1
    for i in range(0, len(t) - n + 1, stride):
        sm.set_seq1(t[i:i + n])
        if sm.real_quick_ratio() < floor or sm.quick_ratio() < floor:
            continue
        r = sm.ratio()
        if r > best:
            best, at = r, i
    if at >= 0:
        for i in range(max(0, at - stride), min(len(t) - n, at + stride) + 1):
            sm.set_seq1(t[i:i + n])
            r = sm.ratio()
            best = max(best, r)
    return best


def scan_numbers(value: Any) -> List[str]:
    """The numbers of a text as a scan may write them: a space inside a digit run joined («4 1/2031» -> 41, 2031), an
    O beside a digit read 0, an l or I beside a digit read 1 («64O» -> 640)."""
    s = str(value or "")
    for _ in range(2):
        s = re.sub(r"(?<=\d)[oO]|[oO](?=\d)", "0", s)
        s = re.sub(r"(?<=\d)[lI|]|[lI|](?=\d)", "1", s)
    s = re.sub(r"(?<=\d) (?=\d)", "", s)
    return re.findall(r"\d+", s)


# the words a negation is read from, and the ones that may stand between it and the quote (scan-normalised as the text)
_SCAN_NEGATIONS = ("non", "mai", "nessun", "nessuno", "nessuna", "nemmeno", "neanche", "neppure")
_SCAN_NEG_AUX = ("e", "stato", "stata", "stati", "state", "era", "fu", "sono", "viene", "venne", "ha", "hanno",
                 "aveva", "essere", "piu", "gia", "ancora", "affatto")


def scan_tokens(value: Any, plain: bool = False) -> List[str]:
    """The text's words as the similarity reads them (scan_normal, each word on its own; line-break hyphenation joined
    first); empty ones out. plain (79.19.40.39.1): scan_plain's form of the same words."""
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", str(value or "").replace("\u00ad", ""))
    words = [x for x in re.split(r"[\s/\-–—]+", s) if scan_normal(x)]
    return [scan_plain(x) if plain else scan_normal(x) for x in words]


def _one_edit(a: str, b: str) -> bool:
    """a and b differ by one character at most (replaced, added or left out)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


# 79.19.40.39.1 (part 3): the characters a scan swaps for one another that scan_normal does not map (on its output:
# 0/o, 1/i/l, 5/s, rn/m, vv/w, cl/d already one) -- such a swap costs half an edit; «e»/«o» and «a»/«o» are no
# look-alikes here (a conjunction, a gender: a changed meaning)
_SCAN_LOOKALIKE = {frozenset(x) for x in (("c", "e"), ("c", "o"), ("n", "u"), ("n", "r"), ("h", "b"), ("f", "t"),
                                         ("l", "t"), ("u", "v"), ("g", "q"))}
_SCAN_WORDS_MAX = 3         # a quote word split into at most three of the text's, or at most three joined into one


def _scan_cost(a: str, b: str, swaps_only: bool = False) -> float:
    """The edit cost between two normalised words: a look-alike swap (_SCAN_LOOKALIKE) or a doubled character half an
    edit, a character dropped or added one, any other swap one and a half (a scan swaps look-alikes; «dalla» for
    «della» is a word); a word holding a digit only equal (scan_numbers checks the numbers). swaps_only: words a scan
    split or joined -- look-alike swaps alone (no character added or dropped)."""
    if a == b:
        return 0.0
    if any(c.isdigit() for c in a + b):
        return float("inf")
    inf = float("inf")
    n, m = len(a), len(b)
    prev = [(inf if swaps_only and j else j * 1.0) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [inf if swaps_only else i * 1.0] + [0.0] * m
        for j in range(1, m + 1):
            same = a[i - 1] == b[j - 1]
            look = frozenset((a[i - 1], b[j - 1])) in _SCAN_LOOKALIKE
            sub = 0.0 if same else 0.5 if look else (inf if swaps_only else 1.5)
            dele = inf if swaps_only else 0.5 if i >= 2 and a[i - 1] == a[i - 2] else 1.0   # a doubled character
            ins = inf if swaps_only else 0.5 if j >= 2 and b[j - 1] == b[j - 2] else 1.0
            cur[j] = min(prev[j - 1] + sub, prev[j] + dele, cur[j - 1] + ins)
        prev = cur
    return prev[m]


def _scan_allowance(a: str, b: str) -> float:
    """What a word may differ by: up to four letters one look-alike swap (half an edit); five to seven one edit (a
    character dropped or added, or two look-alikes); eight to eleven one and a half; twelve or more two."""
    n = max(len(a), len(b))
    return 0.5 if n <= 4 else 1.0 if n <= 7 else 1.5 if n <= 11 else 2.0


def _scan_word(q: str, t: str, joined: bool = False) -> bool:
    """One quote word (or quote words joined) against one text word (or text words joined): equal, or within the
    allowance of a scan's differences (_scan_cost, _scan_allowance). 79.19.40.39.1 (part 3): short words too (one
    look-alike swap), and long words more than one; words split or joined (joined) by look-alike swaps only -- «reato
    o» is no «reato» with a doubled «o»."""
    if q == t:
        return True
    return _scan_cost(q, t, swaps_only=joined) <= _scan_allowance(q, t)


def scan_align(q: Sequence[str], t: Sequence[str], k: int, reach: Optional[Dict[str, Any]] = None,
               plain: Optional[Tuple[Sequence[str], Sequence[str]]] = None) -> Optional[Tuple[int, int]]:
    """The quote's words matched one by one from the text's word k, nothing skipped on either side: each word within a
    scan's differences (_scan_word), a quote word split by the scan into two or three of the text's, or two or three
    quote words joined into one of the text's -- every way tried (79.19.40.39.1, part 3: the .39 match took the first
    way that fit and failed where a word joined to the next fitted it alone). (first, end) of the text's words matched;
    None when they do not match. reach: the furthest quote word matched and the words where it stopped (the log).
    plain: the same words in scan_plain's form (scan_tokens plain), tried when scan_normal's do not match."""
    from functools import lru_cache
    nq, nt = len(q), len(t)
    qp, tp = plain if plain and len(plain[0]) == nq and len(plain[1]) == nt else (None, None)

    def fits(j: int, a: int, i: int, b: int) -> bool:
        joined = a > 1 or b > 1
        if _scan_word("".join(q[j:j + a]), "".join(t[i:i + b]), joined):
            return True
        return qp is not None and _scan_word("".join(qp[j:j + a]), "".join(tp[i:i + b]), joined)

    @lru_cache(maxsize=None)
    def go(j: int, i: int) -> Optional[int]:
        if j == nq:
            return i
        if reach is not None and j >= reach.get("at", -1):
            reach.update(at=j, quote_word=q[j], text_word=t[i] if i < nt else "")
        if i >= nt:
            return None
        for a in range(1, _SCAN_WORDS_MAX + 1):
            if j + a > nq:
                break
            for b in range(1, _SCAN_WORDS_MAX + 1):
                if i + b > nt or (a > 1 and b > 1):
                    break
                if fits(j, a, i, b):
                    end = go(j + a, i + b)
                    if end is not None:
                        return end
        return None
    end = go(0, k)
    return (k, end) if end is not None else None


def _scan_negated(t: Sequence[str], first: int, q: Sequence[str]) -> bool:
    """A negation stands just before the matched words (behind at most two of _SCAN_NEG_AUX) and the quote does not
    carry it: the quote says the opposite of the text (the word match's own rule, applicability._negated_before)."""
    neg = {scan_normal(w) for w in _SCAN_NEGATIONS}
    aux = {scan_normal(w) for w in _SCAN_NEG_AUX}
    if q and q[0] in neg:
        return False
    k = first - 1
    for _ in range(3):
        if k < 0:
            return False
        if t[k] in neg:
            return True
        if t[k] not in aux:
            return False
        k -= 1
    return False


def scan_found(text: str, quote: str) -> bool:
    """Part 3a: the quote found on a scanned text -- a window of the text of the quote's length similar at
    QUOTE_MATCH_MIN or more (scan_score), the quote's words lined up one by one in the text with only a scan's
    differences (scan_align: a word split or joined, one character off in a long word -- «o la» for «di una», a word
    changed, a word added: no match), no negation of the text just before it (_scan_negated), and every number it holds
    a number of the text (scan_numbers: a similarity never lets a number through). Logged «frame_quote_match» {score,
    min, aligned, negated, passed, quote, numbers_missing}."""
    score = scan_score(text, quote)
    if score <= 0:
        return False
    bound = quote_match_min()
    have = set(scan_numbers(text))
    missing = [n for n in dict.fromkeys(scan_numbers(quote)) if n not in have]
    q, t = scan_tokens(quote), scan_tokens(text)
    plain = (scan_tokens(quote, plain=True), scan_tokens(text, plain=True))
    reach: Dict[str, Any] = {}
    spans = []
    if score >= bound and q:
        # only the text words where the quote's first word (or a piece of it) can start
        for k in range(len(t)):
            if not (_scan_word(q[0], t[k]) or _scan_word(plain[0][0], plain[1][k]) or q[0].startswith(t[k][:2])
                    or t[k].startswith(q[0][:2])):
                continue
            got = scan_align(q, t, k, reach, plain)
            if got:
                spans.append(got)
    aligned = bool(spans)
    negated = aligned and all(_scan_negated(t, first, q) for first, _ in spans)
    passed = score >= bound and aligned and not negated and not missing
    _log("frame_quote_match", {"score": round(score, 3), "min": bound, "aligned": aligned, "negated": negated,
                               "passed": passed, "quote": _flat(quote)[:160],
                               **({"numbers_missing": missing} if missing else {}),
                               # 79.19.40.39.1 (part 3): where the alignment stopped -- the quote's word and the text's
                               **({"stopped": {"word": reach.get("at"), "quote_word": reach.get("quote_word"),
                                               "text_word": reach.get("text_word")}}
                                  if score >= bound and not aligned and reach else {})})
    return passed


# v79.19.21 (item 1): the marks a quote is shortened with -- «…», «...», «[…]», «(…)»
_ELLIPSIS_RE = re.compile(r"\s*(?:\[\s*(?:…|\.{3})\s*\]|\(\s*(?:…|\.{3})\s*\)|…|\.{3})\s*")


def shortened_parts(quote: str) -> List[str]:
    """v79.19.21 (item 1): the parts of a quote shortened with «…» (its marks out, each part trimmed); [] when it has no
    such mark."""
    if not _ELLIPSIS_RE.search(quote or ""):
        return []
    return [p for p in (x.strip(" «»“”\"'.,;:") for x in _ELLIPSIS_RE.split(quote)) if p]


def _shortened_found(text: str, quote: str) -> bool:
    """v79.19.21 (item 1): a quote shortened with «…» is found when every part of it is (found_at, each on its own)."""
    parts = shortened_parts(quote)
    return bool(parts) and all(found_at(text, p) is not None for p in parts)


def ungrounded(words: Any, text: str) -> List[str]:
    """The content words of words not in the text (element_schemas.missing_words: stem, verb base, polarity)."""
    return _es().missing_words(_flat(words), text) if _flat(words) else []


def _fold(value: Any) -> str:
    return _flat(value).lower()


def canon(value: Any, table: str) -> Optional[str]:
    """A value of the data's table (ruoli, riti, stadi, lati) however spelt: as such, its spaces as underscores or the
    reverse, or by the table's «…_sinonimi»; None outside it."""
    cfg = config()
    values = cfg.get(table) or {}
    keys = list(values) if isinstance(values, dict) else list(values)
    synonyms = cfg.get(f"{table}_sinonimi") or {}
    v = _fold(value).strip(" .;:")
    for cand in (v, v.replace(" ", "_"), v.replace("_", " "), v.replace(" / ", "/")):
        if cand in keys:
            return cand
        if cand in synonyms:
            return synonyms[cand]
    return None


def _name_words(name: Any) -> frozenset:
    es = _es()
    return frozenset(t[1] for t in _ap()._full_tokens(name) if len(t[1]) >= 2 and t[1] not in es.FUNCTION_WORDS
                     and not any(c.isdigit() for c in t[1]))


def name_tokens(value: Any) -> List[str]:
    """A name's (or a passage's) words for the name match: accent-folded, lowercased, the company forms written one way
    (data «company_forms»: «S.r.l.», «Srl», «s.r.l» -> «srl»), every other mark a word boundary."""
    import unicodedata
    s = unicodedata.normalize("NFKD", _flat(value).replace("’", "'").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    for pattern, form in _company_forms():
        s = pattern.sub(f" {form} ", s)
    return re.findall(r"[a-z0-9]+", s)


@lru_cache(maxsize=1)
def _company_forms() -> Tuple[Tuple[Any, str], ...]:
    out = []
    for form, pattern in (config().get("company_forms") or {}).items():
        try:
            out.append((re.compile(pattern), form))
        except re.error as exc:
            logger.warning("case_frame: company form %r skipped: %s", form, exc)
    return tuple(out)


def _bare_name(name: Any) -> List[str]:
    """The name's words without its leading titles and articles (data «name_titles»: «il signor», «la società», «Sig.»,
    «dott.»)."""
    words = name_tokens(name)
    titles = set(config().get("name_titles") or [])
    while words and words[0] in titles:
        words = words[1:]
    return words


def name_found(text: str, name: Any) -> bool:
    """The name occurs in the text as written -- its words (titles aside, company forms normalised) one after the
    other, each exactly: never by stem («Mario Rossi» is not «Maria Rossi»)."""
    words, hay = _bare_name(name), name_tokens(text)
    n = len(words)
    return bool(n) and any(hay[i:i + n] == words for i in range(len(hay) - n + 1))


def _distinctive(name: Any) -> frozenset:
    """The words that tell a party apart in a passage: the name's own (no title, no company form, no function word)."""
    forms = set(config().get("company_forms") or {})
    es = _es()
    return frozenset(w for w in _bare_name(name) if len(w) >= 2 and w not in forms and w not in es.FUNCTION_WORDS
                     and not w.isdigit())


def names_in(passage: Any, name: Any) -> bool:
    """The passage names the party: one of its distinctive words among the passage's («Orsa» names «Orsa S.r.l.»)."""
    own = _distinctive(name)
    return bool(own) and bool(own & set(name_tokens(passage)))


def same_party(a: Any, b: Any) -> bool:
    """Two names of one party: the content words of one all among the other's («Mario Rossi», «Rossi»)."""
    x, y = _name_words(a), _name_words(b)
    return bool(x and y and (x <= y or y <= x))


# --- the charge's article ---------------------------------------------------------------------------------------------

# where an article's code ends: a word that goes on with the sentence, a stop before a capital, a punctuation mark
_CODE_END_RE = re.compile(r"^(.*?)(?=\s+(?:e|ed|o|che|per|nel|nella|nei|in|con|a|ai|al|alla|il|la|lo|le|gli|perché|"
                          r"poiché|quando|se|ma)\s|[,;:()?!«»]|(?<=\.)\s+[A-ZÀ-Ü]|$)", re.DOTALL)


def parse_article(raw: Any) -> Dict[str, str]:
    """{number (normalised: «640-bis»), base (the digits), code (compact: «cp», «cc», «dpr309/1990», "" bare), rest (the
    code as written)} of an «articolo» as a model may write it («art. 640 c.p.», «640-bis c.p.», «73, comma 5, d.P.R.
    309/1990», «2621 c.c.»); number "" when none."""
    from .article_suffix import SUFFIX, normalize_number
    s = _flat(raw)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"^\s*(?:art(?:icolo|t)?\.?)\s*", "", s, flags=re.IGNORECASE)
    m = re.match(rf"^(\d+)(?:\s*-?\s*({SUFFIX})(?![a-z]))?", s, re.IGNORECASE)
    if not m:
        return {"number": "", "base": "", "code": "", "rest": s}
    number = normalize_number(m.group(0).replace(" ", ""))
    rest = s[m.end():]
    rest = re.sub(r"^\s*[,;]?\s*(?:(?:comm[ai]|co\.|lett(?:era|\.)?|n\.|numero)\s*[\w\-]+\)?\s*,?\s*)*", "", rest,
                  flags=re.IGNORECASE)
    rest = re.sub(r"^\s*(?:del|della|dello|dei|delle|di|ex)\s+", "", rest, flags=re.IGNORECASE).strip(" ,;:-")
    # 79.19.40.41 (part 2a): a law written with its date or with «n.» («d.lgs. 12 gennaio 2019, n. 14», «d.lgs. n.
    # 14/2019») is that act (canon_law: «d.lgs. 14/2019») -- the day of the date was read as the act's number; a written
    # form that already gives the same act («legge n. 300 del 1970») is kept as written
    written, law = code_or_law(rest), lead_law(rest)[0]      # v79.19.1 (item 4): the code or the law alone
    rest = written if not law or canon_law(written) == law else law
    return {"number": number, "base": m.group(1), "code": _ap()._code_key(rest) if rest else "", "rest": rest}


# v79.19.1 (item 4): where a law's name ends -- its kind («d.P.R.», «d.lgs.», «l.», «legge», «r.d.», «d.l.», «t.u.»)
# with its number and year («309/1990», «n. 300 del 1970»); the words after it are the charge's description, never the
# law's name
_LAW_RE = re.compile(
    r"^(?:d\.?\s?p\.?\s?r\.?|d\.?\s?lgs?\.?|d\.?\s?l\.?|d\.?\s?m\.?|r\.?\s?d\.?|l\.?|legge|decreto[\s-]legge|"
    r"decreto\s+legislativo|decreto\s+del\s+presidente\s+della\s+repubblica|regio\s+decreto|t\.?\s?u\.?[a-z.]*|"
    r"testo\s+unico(?:\s+[a-zà-ü]+){0,3}?)\s*(?:n\.?\s*)?\d+(?:[/-]\d{2,4}|\s+del\s+\d{4}|\s*\(\d{4}\))?", re.IGNORECASE)


def code_or_law(rest: Any) -> str:
    """v79.19.1 (item 4): an article's code or law alone, the words after it cut -- a code the lead-code table names
    («c.c.», «c.p.p.», «codice civile»: _LEAD_CODE_RE), else a law's kind, number and year (_LAW_RE), else the older
    cut at a sentence word or a punctuation mark (_CODE_END_RE). «c.c. inadempimento del contratto» -> «c.c.»,
    «d.P.R. 309/1990 detenzione» -> «d.P.R. 309/1990», «l. 300/1970 reintegrazione» -> «l. 300/1970»."""
    text = _flat(rest).strip(" ,;:-")
    if not text:
        return ""
    m = _LEAD_CODE_RE.match(text)
    if m:
        return m.group(0).strip(" ,;:-")
    m = _LAW_RE.match(text)
    if m and not re.match(r"[A-Za-zÀ-ü]", text[m.end():m.end() + 1] or ""):
        return m.group(0).strip(" ,;:-")
    return _CODE_END_RE.match(text).group(1).strip(" ,;:-")


# a code written first in the article's code («c.c.», «c.p.p.», «codice civile» ...): that code is the article's, whatever
# follows («1439 c.c. ex d.lgs. 74/2000» is the civil code's)
_LEAD_CODE_RE = re.compile(
    r"^(?:(?P<cpc>c\.\s?p\.\s?c\.?|cpc|codice di procedura civile)"
    r"|(?P<cpp>c\.\s?p\.\s?p\.?|cpp|codice di procedura penale)"
    r"|(?P<cpa>c\.\s?p\.\s?a\.?|cpa|codice del processo amministrativo)"
    r"|(?P<cc>c\.\s?c\.?|cc|codice civile|cod\.\s?civ\.?)"
    r"|(?P<cp>c\.\s?p\.?|cp|codice penale|cod\.\s?pen\.?)"
    r"|(?P<cost>cost\.?|costituzione))(?=\s|$|[,;:])", re.IGNORECASE)


def lead_code(rest: Any) -> str:
    """The code an article's code starts with («cc», «cp», «cpc», «cpp», «cpa», «cost»), "" for none (a law)."""
    m = _LEAD_CODE_RE.match(_flat(rest))
    return next((k for k, v in m.groupdict().items() if v), "") if m else ""


@lru_cache(maxsize=1)
def _penal_laws() -> Tuple[Dict[str, Any], ...]:
    """The penal laws of data «penal_provisions.laws», each with its compiled code expression (its own «expression»,
    else data/special_laws.json's entry «special_law_id») and its penal articles («articles»: ranges of the base
    number; «numbers»: exact numbers; neither: every article)."""
    out = []
    laws_by_id: Dict[str, Any] = {}
    try:
        from . import special_laws
        laws_by_id = {law.get("id"): law for law in special_laws.laws()}
    except Exception as exc:    # noqa: BLE001
        logger.warning("case_frame: special laws not read: %s", exc)
    for entry in (config().get("penal_provisions") or {}).get("laws") or []:
        try:
            if entry.get("expression"):
                rx = re.compile(entry["expression"], re.IGNORECASE)
            elif entry.get("special_law_id") in laws_by_id:
                rx = laws_by_id[entry["special_law_id"]]["_code"]
            else:
                logger.warning("case_frame: penal law %r has no expression", entry.get("name"))
                continue
        except re.error as exc:
            logger.warning("case_frame: penal law %r skipped: %s", entry.get("name"), exc)
            continue
        out.append({**entry, "_rx": rx})
    return tuple(out)


def _in_articles(article: Dict[str, str], entry: Dict[str, Any]) -> bool:
    ranges, numbers = entry.get("articles"), entry.get("numbers")
    if ranges is None and numbers is None:
        return True
    if article.get("number") in (numbers or []):
        return True
    base = int(article["base"]) if str(article.get("base") or "").isdigit() else None
    return base is not None and any(lo <= base <= hi for lo, hi in ranges or [])


def is_penal(article: Dict[str, str]) -> bool:
    """A parsed article is a penal provision: the c.p.'s; a code's penal range (data «code_ranges»: the civil code's
    reati societari, 2621-2642); a penal law's penal articles (data «laws»: d.lgs. 74/2000 artt. 2-11, the legge
    fallimentare's 216-237, d.P.R. 380/2001 art. 44 ...). An article led by another code (c.c., c.p.c., c.p.p.,
    c.p.a., Cost.) is never a penal law's, whatever follows it; a law's article outside its penal ones is not penal
    («117 TUB», «67 l. fall.», «142 codice della strada»)."""
    p = config().get("penal_provisions") or {}
    if not article.get("number"):
        return False
    rest = article.get("rest") or ""
    lead = lead_code(rest) or (article.get("code") if article.get("code") in ("cp", "cc", "cpc", "cpp", "cpa", "cost")
                               else "")
    if lead:
        if lead in (p.get("codes") or []):
            return True
        return any(lo <= int(article["base"]) <= hi for lo, hi in (p.get("code_ranges") or {}).get(lead) or []
                   if str(article.get("base") or "").isdigit())
    return any(_in_articles(article, entry) for entry in _penal_laws() if entry["_rx"].search(rest))


def _cited_code(text: str, number: str) -> Optional[Dict[str, str]]:
    """A bare number's code as the text cites it («art. 640 c.p.» somewhere in the text): the parsed article, or None
    when the text cites it with no code or not at all."""
    base = re.escape(number.split("-")[0])
    for m in re.finditer(rf"\bart(?:icol[oi]|t)?\.?\s*{base}\b[^\n]{{0,60}}", text or "", re.IGNORECASE):
        got = parse_article(m.group(0))
        if got["number"] == number and got["code"]:
            return got
    return None


# --- verification -----------------------------------------------------------------------------------------------------

def empty_counters() -> Dict[str, Any]:
    out: Dict[str, Any] = {k: 0 for k in COUNTERS}
    out["frame_seconds"] = 0.0
    return out


def _empty_frame() -> Dict[str, Any]:
    return {f: ([] if f in ("parti", "quesiti") else None) for f in FIELDS}


def _blank(raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, str):
        return not raw.strip() or raw.strip().lower() in ("null", "none", "nessuno", "nessuna")
    if isinstance(raw, (list, tuple, dict)):
        return not raw or (isinstance(raw, dict) and not any(_flat(v) for v in raw.values()))
    return False


def _get(item: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in item:
            return item[k]
    return None


class _Report:
    def __init__(self, text: str):
        self.text = text
        self.frame = _empty_frame()
        self.unverified: Dict[str, List[str]] = {}
        self.empty: List[str] = []
        self.counters = empty_counters()
        self.log: List[Dict[str, Any]] = []
        self.corrections: List[Dict[str, Any]] = []      # v79.19.0 (item 2): the reading's corrections, old -> new
        self.numbers: Optional[List[Dict[str, Any]]] = None   # 79.19.40.40 (FRAME_BY_NUMBERS): the numbered sentences
        self.id_faults: List[Dict[str, Any]] = []        # 79.19.40.40: the fields whose ids are missing or do not exist

    def cited(self, field: str, said: Any) -> Tuple[bool, List[str], str]:
        """(found, the passages, why not) of a field's grounding: with FRAME_BY_NUMBERS the sentences its ids name
        (Cited: no quote read, none matched -- an id missing or not among the sentences is the one form fault, noted
        in id_faults for the re-ask); else the quote (quote_check)."""
        if self.numbers is None:
            return quote_check(self.text, said)
        if not isinstance(said, Cited) or not said.ids or said.bad:
            ids = list(said.asked) if isinstance(said, Cited) else []
            bad = list(said.bad) if isinstance(said, Cited) else []
            why = f"id di frase inesistenti: {', '.join(bad)}" if bad else "nessun id di frase"
            self.id_faults.append({"field": field, "ids": ids, "why": why})
            return False, [], why
        return True, list(said.texts), ""

    def fail(self, field: str, reason: str, value: Any = None, count: bool = True, **more: Any) -> None:
        """A field (or a part of it, «field.part») dropped: logged, counted frame_unverified.<field>. 79.19.40.35:
        more -- extra keys of the log line (numbers_ok)."""
        key = f"frame_unverified.{field}"
        if count:
            self.counters[key] = int(self.counters.get(key) or 0) + 1
        top = field.split(".")[0]
        self.unverified.setdefault(top, []).append(reason if top == field else f"{field.split('.', 1)[1]}: {reason}")
        entry = {"field": field, "reason": reason, "value": _flat(json.dumps(value, ensure_ascii=False)
                                                                   if not isinstance(value, str) else value)[:300],
                 **more}
        self.log.append(entry)
        logger.info("case_frame: %s unverified: %s", field, reason)
        _log("case_frame_unverified", entry)


def _verify_value(rep: _Report, field: str, raw: Any) -> None:
    """ruolo / rito / stadio: a vocabulary value with its quote found; «sconosciuto» with its quote found is verified,
    with no quote the field is empty."""
    if _blank(raw):
        rep.empty.append(field)
        return
    if isinstance(raw, dict):
        value, why = _get(raw, "valore", "value"), _get(raw, "perche", "perché", "why")
    else:
        value, why = raw, ""
    table = VALUE_FIELDS[field]
    value_c = canon(value, table)
    if value_c is None:
        if _blank(value) and _blank(why):
            rep.empty.append(field)
            return
        rep.fail(field, f"valore fuori schema: {_flat(value)[:60]!r}", raw)
        return
    unknown = config().get("unknown") or "sconosciuto"
    if value_c == unknown and _blank(why):
        rep.empty.append(field)             # no quote: the text's silence is the rules' to read
        return
    ok, quoted, reason = rep.cited(field, why)
    if not ok:
        rep.fail(field, reason, raw)
        return
    rep.frame[field] = {"valore": value_c, "intake": (config().get(table) or {}).get(value_c, value_c),
                        "perche": _flat(why), "citazione": quoted}
    if field == "ruolo" and isinstance(raw, dict) and _deduced(_get(raw, "fonte", "source")) and value_c != unknown:
        rep.frame[field][DEDUCED] = True        # v79.19.0 (item 4): read from the facts, not stated: the banner says so
        rep.counters["frame_role_deduced"] = 1


def _deduced(fonte: Any) -> bool:
    """v79.19.0 (item 4): the reply says the role is deduced from the facts («fonte»: data «deduced_words»)."""
    f = _fold(fonte)
    return bool(f) and any(f == w or f.startswith(w) for w in (config().get("deduced_words") or [DEDUCED]))


def _verify_parti(rep: _Report, raw: Any) -> List[Dict[str, Any]]:
    """The parties kept (name in the text, lato in the vocabulary); every listed one with its lato read (for the
    controparte rule): returned."""
    listed: List[Dict[str, Any]] = []
    if _blank(raw):
        rep.empty.append("parti")
        return listed
    if not isinstance(raw, list):
        rep.fail("parti", "non è una lista", raw)
        return listed
    kept: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            item = {"nome": item}
        if not isinstance(item, dict):
            rep.fail("parti", "parte non è un oggetto", item)
            continue
        name = _flat(_get(item, "nome", "name"))
        lato = canon(_get(item, "lato", "side"), "lati")
        listed.append({"nome": name, "lato": lato or ("controparte" if _says_counterparty(_get(item, "lato", "side"))
                                                      else None)})
        if not name:
            rep.fail("parti", "parte senza nome", item)
            continue
        if lato is None:
            rep.fail("parti", f"lato fuori schema: {_flat(_get(item, 'lato', 'side'))[:40]!r} ({name})", item)
            continue
        if rep.numbers is not None:     # 79.19.40.40 (FRAME_BY_NUMBERS): the party's ids are its evidence
            ok, _, reason = rep.cited("parti", item.get("frasi"))
            if not ok:
                rep.fail("parti", f"{reason} ({name})", item)
                continue
            party = {"nome": name, "ruolo_nel_fatto": _flat(_get(item, "ruolo_nel_fatto", "ruolo")), "lato": lato,
                     "frasi": list(item["frasi"].ids)}
            if not any(p["nome"] == name and p["lato"] == lato for p in kept):
                kept.append(party)
            continue
        if not name_found(rep.text, name):
            rep.fail("parti", f"nome non nel testo: «{name[:80]}»", item)
            continue
        role = _flat(_get(item, "ruolo_nel_fatto", "ruolo"))
        if role and ungrounded(role, rep.text):
            rep.fail("parti.ruolo_nel_fatto", f"parole non nel testo: {', '.join(ungrounded(role, rep.text)[:6])} "
                                              f"({name})", item)
            role = ""
        party = {"nome": name, "ruolo_nel_fatto": role, "lato": lato}
        if not any(p["nome"] == name and p["lato"] == lato for p in kept):
            kept.append(party)
    rep.frame["parti"] = kept
    if not kept and "parti" not in rep.unverified:
        rep.empty.append("parti")
    return listed


def _says_counterparty(lato: Any) -> bool:
    """An off-schema lato that still says controparte («controparte (creditore)», «parte avversaria»): data
    «controparte_words»."""
    low = " ".join(name_tokens(lato))
    return any(w in low for w in config().get("controparte_words") or [])


def _signalled_client(text: str, name: str) -> bool:
    """The text says the lawyer assists or defends the party: a sentence holding one of its distinctive words and a
    client signal (data «client_signals»: «assisto», «che difendo», «difenderlo», «il mio cliente» ...) within
    «client_signal_window» words of it, no counterparty marker between them («assisto Carla contro Dario» signals
    Carla only)."""
    own = _distinctive(name)
    if not own:
        return False
    signals = config().get("client_signals") or []
    window = int(config().get("client_signal_window") or 8)
    markers = [name_tokens(m) for m in config().get("counterparty_markers") or [] if name_tokens(m)]
    for sentence in re.split(r"[.?!;\n]+", text or ""):
        words = name_tokens(sentence)
        at = [i for i, w in enumerate(words) if w in own]
        sig = [i for i, w in enumerate(words) if any(w.startswith(x) for x in signals)]
        for i in at:
            for j in sig:
                if abs(i - j) > window:
                    continue
                between = words[min(i, j) + 1:max(i, j)]
                if not any(between[k:k + len(m)] == m for m in markers for k in range(len(between) - len(m) + 1)):
                    return True
    return False


def _named_as_counterparty(quote: str, name: str) -> bool:
    """The quote names the client only right after one of the data's «counterparty_markers» («quali reati a carico di
    Tizio»; an article or a title between: «contro la società Alfa»): there the name is whom the questions are about,
    never whom they serve. False when the quote does not name it at all (the quote shows the client otherwise:
    «assisto…», the questions' perspective)."""
    tok = lambda x: [t[1] for t in _ap()._full_tokens(x)]
    head = [w for w in tok(name) if w in _name_words(name)][:1]
    words = tok(quote)
    at = [i for i, w in enumerate(words) if head and w == head[0]]
    if not at:
        return False
    markers = [tok(m) for m in config().get("counterparty_markers") or [] if tok(m)]
    titles = set(config().get("name_titles") or [])

    def after_marker(i: int) -> bool:
        k = i
        while k > 0 and words[k - 1] in titles:
            k -= 1
        return any(len(m) <= k and words[k - len(m):k] == m for m in markers)
    return all(after_marker(i) for i in at)


def _stated_client(text: str) -> str:
    """The client the user names in their own words («assisto X», «sono il difensore di X», interactive_flow.stated);
    "" when none."""
    try:
        from .interactive_flow import stated
        return str(stated(text).get("client") or "")
    except Exception:           # noqa: BLE001 -- no stated client: the other checks decide
        return ""


def _verify_cliente(rep: _Report, raw: Any, listed: Sequence[Dict[str, Any]]) -> bool:
    """One client: its quote found and showing it (more than its bare name; naming it, or no other party), its name in
    the text as written and among the verified parties with lato cliente, never a party listed as controparte, never
    named in its quote only as the subject «a carico» of the questions (unless the text says the lawyer assists or
    defends it), never another listed party than the one the user says they assist («assisto X»). True when the
    client was refused on the sides -- the reply's sides contradict the text, so its role (the client's) goes too."""
    if isinstance(raw, list):
        raw = [x for x in raw if not _blank(x)]
        if len(raw) > 1:
            rep.fail("cliente", f"più di un cliente ({len(raw)}): il quadro ne indica uno", raw)
            return False
        raw = raw[0] if raw else None
    if _blank(raw):
        rep.empty.append("cliente")
        return False
    if not isinstance(raw, dict):
        raw = {"nome": raw}
    name, why = _flat(_get(raw, "nome", "name")), _get(raw, "perche", "perché", "why")
    if not name:
        rep.fail("cliente", "cliente senza nome", raw)
        return False
    ok, quoted, reason = rep.cited("cliente", why)
    if not ok:
        rep.fail("cliente", reason, raw)
        return False
    if rep.numbers is None and not name_found(rep.text, name):      # by numbers: the ids are the evidence
        rep.fail("cliente", f"nome non nel testo: «{name[:80]}»", raw)
        return False
    if any(p["lato"] == "controparte" and same_party(p["nome"], name) for p in listed):
        rep.fail("cliente", f"«{name[:80]}» è indicato tra le parti come controparte", raw)
        return True
    said = _stated_client(rep.text)     # the user's «assisto X», X a party the reply lists: the client is X
    if said and not same_party(said, name) and any(same_party(said, p["nome"]) for p in listed if p.get("nome")):
        rep.fail("cliente", f"il testo dice chi assisti: «{said[:80]}», non «{name[:80]}»", raw)
        return True
    if not any(names_in(q, name) for q in quoted):
        others = [p["nome"] for p in listed if p.get("nome") and not same_party(p["nome"], name)
                  and any(names_in(q, p["nome"]) for q in quoted)]
        if others:
            rep.fail("cliente", f"il passo citato mostra «{others[0][:80]}», non «{name[:80]}»", raw)
            return True
    if quoted and all(_named_as_counterparty(q, name) for q in quoted) and not _signalled_client(rep.text, name):
        rep.fail("cliente", f"nel passo citato «{name[:80]}» è il soggetto «a carico» del quale sono le domande, non "
                            f"il cliente", raw)
        return True
    own = _distinctive(name) | set(_bare_name(name))
    es = _es()
    if not any(w not in own and w not in es.FUNCTION_WORDS and len(w) >= 2 for q in quoted for w in name_tokens(q)):
        rep.fail("cliente", f"il passo citato è solo il nome di «{name[:80]}»: non mostra chi è il cliente", raw)
        return False
    if not [p for p in rep.frame["parti"] if same_party(p["nome"], name)]:
        rep.fail("cliente", f"«{name[:80]}» non è tra le parti verificate", raw)
        return False
    parties = [p for p in rep.frame["parti"] if same_party(p["nome"], name) and p["lato"] == "cliente"]
    if not parties:
        rep.fail("cliente", f"«{name[:80]}» non è tra le parti indicate con lato cliente", raw)
        return True
    rep.frame["cliente"] = {"nome": name, "perche": _flat(why), "citazione": quoted, "lato": parties[0]["lato"]}
    return False


def _verify_addebito(rep: _Report, raw: Any, rito: str) -> None:
    """The charge or claim: its frase found; its descrizione in the text's words; in a penal rito its article a penal
    provision. v79.19.0 (item 3): a list of 1..MAX_PRETESE such objects -- each verified on its own; the first verified
    one is «addebito_o_domanda», all of them «addebiti» (frame_pretese_count); more than MAX_PRETESE: the rest dropped
    and logged."""
    if _blank(raw):
        rep.empty.append("addebito_o_domanda")
        return
    items = [x for x in (raw if isinstance(raw, list) else [raw]) if not _blank(x)]
    if not items:
        rep.empty.append("addebito_o_domanda")
        return
    if len(items) > MAX_PRETESE:
        rep.fail("addebito_o_domanda", f"più di {MAX_PRETESE} addebiti ({len(items)}): letti i primi {MAX_PRETESE}",
                 raw, count=False)
        items = items[:MAX_PRETESE]
    kept: List[Dict[str, Any]] = []
    for item in items:
        got = _verify_one_addebito(rep, item, rito)
        for one in (got.pop("_more", None) or [got]) if got is not None else []:     # .35 (part 4): one per article
            if not any(one["frase"] == k["frase"] and one.get("articolo") == k.get("articolo") for k in kept):
                kept.append(one)
    if not kept:
        return
    rep.frame["addebito_o_domanda"] = kept[0]
    rep.frame["addebiti"] = kept
    rep.counters["frame_pretese_count"] = len(kept)


_FRASE_ART_RE = re.compile(r"\bart(?:icol[oi]|t)?\.?\s*(\d+(?:\s*-?\s*(?:bis|ter|quater|quinquies|sexies|septies|"
                           r"octies|novies|decies))?)\b[^\n«»]{0,40}", re.IGNORECASE)


_FRASE_SUF = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
_FRASE_LIST_RE = re.compile(rf"\bart(?:icol[oi]|t)?\.?\s*((?:\d+(?:\s*-?\s*(?:{_FRASE_SUF}))?\s*(?:,|;|\be\b|\bed\b)\s*)+"
                            rf"\d+(?:\s*-?\s*(?:{_FRASE_SUF}))?)\b([^\n«»]{{0,40}})", re.IGNORECASE)
_FRASE_LIST_SEP = re.compile(r"\s*(?:,|;|\be\b|\bed\b)\s*", re.IGNORECASE)
# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the same two with the shared full list (suffixes_full.ALT)
_FRASE_ART_FULL_RE = re.compile(rf"\bart(?:icol[oi]|t)?\.?\s*(\d+(?:\s*-?\s*(?:{_sx.ALT}))?)\b[^\n«»]{{0,40}}",
                                re.IGNORECASE)
_FRASE_LIST_FULL_RE = re.compile(rf"\bart(?:icol[oi]|t)?\.?\s*((?:\d+(?:\s*-?\s*(?:{_sx.ALT}))?\s*(?:,|;|\be\b|\bed\b)\s*)+"
                                 rf"\d+(?:\s*-?\s*(?:{_sx.ALT}))?)\b([^\n«»]{{0,40}})", re.IGNORECASE)
_FRASE_OF_RE = re.compile(r"^\s*(?:del(?:la|lo|l['’])?|dei|degli|delle)\s+", re.IGNORECASE)


def _frase_articles(frase: Any) -> List[Dict[str, str]]:
    """v79.19.0 (item 2): the articles a charge sentence cites with their code («contestato l'art. 584 c.p.»), each
    once, in order -- what the text names, against which the reply's number is checked. 79.19.40.39 (part 3a): a list
    after one mark («artt. 912 e 908 del D.Lgs. 41/2031») is each of its numbers with the law after the last one -- on
    .38 the whole list was read as one article (number 912, code «e908deldlgs41/2031»)."""
    out: List[Dict[str, str]] = []
    flat = _flat(frase)
    full = suffixes_full()          # 79.19.40.55.1 (Repair 3)
    listed = {m.start(): m for m in (_FRASE_LIST_FULL_RE if full else _FRASE_LIST_RE).finditer(flat)}

    def add(got: Dict[str, str]) -> None:
        if got["number"] and got["code"] and not any(x["number"] == got["number"] and x["code"] == got["code"]
                                                     for x in out):
            out.append(got)
    for m in (_FRASE_ART_FULL_RE if full else _FRASE_ART_RE).finditer(flat):
        lm = listed.get(m.start())
        if lm is not None:
            tail = _FRASE_OF_RE.sub("", lm.group(2))
            for number in [x for x in _FRASE_LIST_SEP.split(lm.group(1)) if x.strip()]:
                add(parse_article(f"{number.strip()} {tail}"))
            continue
        add(parse_article(m.group(0)))
    return out


def _parse_charge_article(rep: _Report, article_raw: Any, rito: str, part: str, raw: Any) -> Optional[Dict[str, str]]:
    """One article of the reply (part: «articolo» or «articolo_fatti»): parsed, a bare number taking the code the text
    cites it with, in a penal rito a penal provision (charge_rito_dropped); None when dropped (logged)."""
    art = parse_article(article_raw)
    penal = rito in PENAL_RITI
    if art["number"] and not art["code"]:
        cited = _cited_code(rep.text, art["number"])
        if cited:
            art = cited
        else:
            rep.fail(f"addebito_o_domanda.{part}", f"articolo senza codice: {_flat(article_raw)[:40]!r}", raw)
            return None
    elif not art["number"]:
        rep.fail(f"addebito_o_domanda.{part}", f"articolo illeggibile: {_flat(article_raw)[:40]!r}", raw)
        return None
    if penal and not is_penal(art):
        rep.counters["charge_rito_dropped"] += 1
        rep.fail(f"addebito_o_domanda.{part}", f"in un rito penale «{_flat(article_raw)[:40]}» non è una norma "
                                               f"penale", raw)
        _log("charge_rito_dropped", {"articolo": _flat(article_raw)[:80], "rito": rito})
        return None
    return art


def _article_text(art: Dict[str, str]) -> str:
    return f"{art['number']} {art['rest']}".strip()


def cited_anywhere(text: str, art: Dict[str, str]) -> bool:
    """v79.19.2 (item 2): the case text cites the article somewhere -- «art. N» with the same code, or with no code at
    all (the _cited_code pattern); a citation with another code is not this article."""
    base = re.escape(str(art.get("base") or art.get("number") or "").split("-")[0])
    if not base:
        return False
    for m in re.finditer(rf"\bart(?:icol[oi]|t)?\.?\s*{base}\b[^\n]{{0,60}}", text or "", re.IGNORECASE):
        got = parse_article(m.group(0))
        if got["number"] == art["number"] and (not got["code"] or got["code"] == art["code"]):
            return True
    return False


def _verify_one_addebito(rep: _Report, raw: Any, rito: str) -> Optional[Dict[str, Any]]:
    """One charge / claim object verified (see _verify_addebito). v79.19.0 (item 2): the reply's article number is
    checked against the article the charge sentence itself cites -- the sentence names one article with its code and
    the reply's number differs: the text's article stands (a correction: «corretto_da», frame_corrections_applied,
    logged frame_correction). (item 5) «articolo_dai_fatti»: the article the facts point to when it differs from the
    one the text names -- kept as «articolo_fatti» with «disputed» (frame_article_disputed; both go to the fit); with
    no article named by the text it is the article itself («da_fatti»)."""
    if not isinstance(raw, dict):
        rep.fail("addebito_o_domanda", "non è un oggetto", raw)
        return None
    if rep.numbers is not None:         # 79.19.40.40 (FRAME_BY_NUMBERS): the ids and the article numbers
        return _verify_one_addebito_numbers(rep, raw, rito)
    frase = _get(raw, "frase", "perche", "perché")
    ok, quoted, reason = quote_check(rep.text, frase)
    if not ok:
        if charge_numbers_on():         # 79.19.40.35 (part 4): the numbers and the law, exactly, from the text
            kept = charge_numbers(rep, raw, rito)
            rep.fail("addebito_o_domanda", reason, raw, numbers_ok=bool(kept))
            return kept
        rep.fail("addebito_o_domanda", reason, raw)
        return None
    descr = _flat(_get(raw, "descrizione", "description"))
    if descr and ungrounded(descr, rep.text):
        rep.fail("addebito_o_domanda.descrizione",
                 f"parole non nel testo: {', '.join(ungrounded(descr, rep.text)[:6])}", raw)
        descr = ""
    out: Dict[str, Any] = {"articolo": None, "numero": "", "codice": "", "descrizione": descr, "frase": _flat(frase),
                           "citazione": quoted}
    article_raw = _get(raw, "articolo", "article")
    art = _parse_charge_article(rep, article_raw, rito, "articolo", raw) if not _blank(article_raw) else None
    hypothesis = None           # v79.19.2 (item 2): the reply's article the text never cites -- a hypothesis
    if art:
        # 79.19.40.12 (A): in a criminal case a bare offence number stated as the charge («imputato per il 624») cites
        # the c.p. article -- the copies read with cp_offences.with_code
        said, whole = " ".join(quoted), rep.text
        if rito in PENAL_RITI:
            from . import cp_offences
            said, whole = cp_offences.with_code(said), cp_offences.with_code(whole)
        named = _frase_articles(said)
        if not named and not cited_anywhere(whole, art):
            # the charge sentence cites no article and the case text cites this number nowhere: the model's article is
            # read from memory -- the hypothesis path (a fit candidate, the charge only on a verified «si» / «dipende»)
            hypothesis, art = art, None
            rep.counters["frame_article_uncited"] = int(rep.counters.get("frame_article_uncited") or 0) + 1
            _log("frame_article_uncited", {"articolo": _article_text(hypothesis), "frase": out["frase"][:160]})
    if art:
        if len(named) == 1 and (named[0]["number"] != art["number"] or named[0]["code"] != art["code"]):
            before = _article_text(art)
            art = named[0] if not (rito in PENAL_RITI and not is_penal(named[0])) else art
            if _article_text(art) != before:
                _correct(rep, "addebito_o_domanda.articolo", before, _article_text(art),
                         "il testo cita un altro articolo nella frase dell'addebito", "read")
                out["corretto_da"] = before
        out.update({"articolo": _article_text(art), "numero": art["number"], "codice": art["code"]})
    facts_raw = _get(raw, "articolo_dai_fatti", "articolo_fatti", "article_from_facts")
    facts = _parse_charge_article(rep, facts_raw, rito, "articolo_fatti", raw) if not _blank(facts_raw) else None
    if hypothesis is not None and not facts:
        facts = hypothesis                  # v79.19.2 (item 2): the uncited article goes the facts' way
    if facts is not None:
        if facts and art and facts["number"] == art["number"] and (facts["code"] == art["code"] or not facts["code"]):
            facts = None                    # the same article: nothing disputed
        if facts and not art:
            # v79.19.1 (item 1): an article read from the facts alone is a hypothesis, never the verified charge -- it
            # goes to the fit as a candidate (alternative_charges) and becomes the charge only on a «si» / «dipende»
            # (apply_fit: frame_hypothesis_confirmed, else frame_hypothesis_dropped); «articolo» stays null
            out.update({"ipotesi": _article_text(facts), "da_fatti": True})
            _log("frame_article_hypothesis", {"ipotesi": out["ipotesi"], "frase": out["frase"][:160]})
        elif facts:
            out["articolo_fatti"] = _article_text(facts)
            out["disputed"] = True
            rep.counters["frame_article_disputed"] = int(rep.counters.get("frame_article_disputed") or 0) + 1
            _log("frame_article_disputed", {"articolo": out["articolo"], "articolo_fatti": out["articolo_fatti"],
                                            "frase": out["frase"][:160]})
    return out


# --- 79.19.40.35 (part 4, CHARGE_NUMBERS_CHECK, default false): a charge read from a scanned document ----------------
# A scan's text carries a space inside a number and wrong letters in the words: the charge's sentence is not found and
# the charge was dropped («citazione non nel testo»), one of its articles never reaching any step. On, for the field that
# holds the charge or the claim, when its quote is not found: (1) its articles' numbers and law are verified exactly on
# the text -- only where they follow «art.», «artt.», «articolo» (or a scan-damaged spelling recognised by rule:
# NUMBER_MARK_RE, «a1t.», «arl.», «att.»), the number's digits as written with the spaces inside it removed, and the law
# (a code's sigla or name, a law's number and year) in the same passage (the sentence, PASSAGE_CHARS at most around the
# mark); (2) the wording is verified as before, never loosened; (3) numbers verified, wording not: the charge kept with
# its articles (one entry each), «wording_unverified», no model wording passed on (descrizione kept only when its words
# are the text's), its «frase» the document's own passage. Nothing fuzzy here: no edit distance, no similarity (since
# 79.19.40.39, part 3a, the quote check itself has its own scan-tolerant similarity -- scan_found -- before this). Logged:
# case_frame_unverified gains numbers_ok; charge_numbers_kept {articles, law, wording_unverified}.
CHARGE_NUMBERS_FLAG = "CHARGE_NUMBERS_CHECK"
CHARGE_NUMBERS_EVENT = "charge_numbers_kept"
PASSAGE_CHARS = 220
NUMBER_MARK_RE = re.compile(r"(?<![^\W\d_])(?:articol[oi]|[aA][rRnNlLiI1][tTlLiIfF1]{1,2})\s*[.,:;]?\s*(?=\d)")
_SUFFIXES = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
_NUMBER_RUN_RE = re.compile(rf"\d(?: ?\d)*(?:\s*-?\s*(?:{_SUFFIXES})\b)?", re.IGNORECASE)
_NUMBER_RUN_FULL_RE = re.compile(rf"\d(?: ?\d)*(?:\s*-?\s*(?:{_sx.ALT})\b)?", re.IGNORECASE)    # 79.19.40.55.1
_NUMBER_SEP_RE = re.compile(r"\s*(?:,|;|\be\b|\bed\b)\s*(?=\d)", re.IGNORECASE)
_CODE_LETTERS = {"cp": "cp", "cpp": "cpp", "cc": "cc", "cpc": "cpc", "cpa": "cpa", "cost": "cost"}
_CODE_NAMES = {"cp": r"codice\s+penale", "cpp": r"codice\s+di\s+procedura\s+penale", "cc": r"codice\s+civile",
               "cpc": r"codice\s+di\s+procedura\s+civile", "cpa": r"codice\s+del\s+processo\s+amministrativo",
               "cost": r"costituzione"}


def charge_numbers_on() -> bool:
    from .feature_flags import enabled
    return enabled(CHARGE_NUMBERS_FLAG, False)


def _digits(number: str) -> str:
    """An article number as compared: its digits and suffix, spaces and hyphens out, lower case («6 40-bis» ->
    «640bis»)."""
    if suffixes_full():             # 79.19.40.55.1 (Repair 3): «novies» read as «nonies»
        number = _sx.canonical_text(number)
    return re.sub(r"[\s\-]", "", str(number or "")).lower()


def marked_numbers(text: str) -> List[Tuple[str, int, int]]:
    """[(number compared, start of its mark, end of the run)] -- every number that follows an «art.» mark (one or a run
    joined by «,», «;», «e»)."""
    out: List[Tuple[str, int, int]] = []
    for m in NUMBER_MARK_RE.finditer(text or ""):
        at = m.end()
        while True:
            n = (_NUMBER_RUN_FULL_RE if suffixes_full() else _NUMBER_RUN_RE).match(text, at)     # 79.19.40.55.1
            if not n:
                break
            out.append((_digits(n.group(0)), m.start(), n.end()))
            sep = _NUMBER_SEP_RE.match(text, n.end())
            if not sep:
                break
            at = sep.end()
    return out


def _law_pattern(art: Dict[str, str]) -> Optional["re.Pattern"]:
    """The law of a parsed article as it must stand in the passage: a code by its sigla (letters, dots and spaces
    between them) or its name; a law by its number and year, each digit as written (a space inside allowed)."""
    code = str(art.get("code") or "")
    lead = lead_code(art.get("rest") or "") or (code if code in _CODE_LETTERS else "")
    if lead:
        sig = r"[\s.]{0,2}".join(re.escape(c) for c in _CODE_LETTERS[lead])
        return re.compile(rf"(?<![a-z]){sig}\.?(?![\s.]{{0,2}}[a-z])|{_CODE_NAMES[lead]}", re.IGNORECASE)
    m = re.search(r"(\d+)\s*(?:/|del|,)?\s*(?:\d{1,2}\s+[a-z]+\s+)?(\d{4}|\d{2})\b", str(art.get("rest") or ""),
                  re.IGNORECASE)
    if not m:
        return None
    spaced = lambda d: r" ?".join(re.escape(c) for c in d)
    # 79.19.40.38 (part 3a): the law as numbered («74/2000», «74 del 2000») or as dated («… 2000, n. 74»)
    return re.compile(rf"(?<!\d){spaced(m.group(1))}(?!\d)\D{{0,25}}?(?<!\d){spaced(m.group(2))}(?!\d)"
                      rf"|(?<!\d){spaced(m.group(2))}(?!\d)\s*,?\s*n\.?\s*{spaced(m.group(1))}(?!\d)",
                      re.IGNORECASE)


# 79.19.40.38 (part 3a): a law written with its date -- «d.lgs. 10 marzo 2000, n. 74» -- or with «n.» before its number
# («d.lgs. n. 74/2000», «l. n. 300 del 1970»): its kind, number and year read as «d.lgs. 74/2000». The cause of the
# dropped charge: parse_article reads the day («10») as the law's number, so no article of «artt. N e M del d.lgs. …, n.
# X» was verified, a number with a space inside it or not; the list after «artt.» was read (marked_numbers) as it is.
_LAW_KINDS = ((r"d\.?\s?lgs?\.?|decreto\s+legislativo", "d.lgs."), (r"d\.?\s?p\.?\s?r\.?|decreto\s+del\s+presidente\s+della\s+"
              r"repubblica", "d.P.R."), (r"d\.?\s?l\.?|decreto[\s-]legge", "d.l."), (r"r\.?\s?d\.?|regio\s+decreto", "r.d."),
              (r"l\.|legge", "l."))
_MONTHS = r"(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)"
_SPACED = r"\d(?: ?\d)*"
# 79.19.40.44 (part 2): and the other ways an act's date and number are written -- a date in figures («12/01/2019, n.
# 14», «12.1.2019 n. 14»), the number before the date with or without «n.» («n. 14 del 12 gennaio 2019», «14 del 2019»,
# «14 del 12 gennaio 2019»): the day, the year and the act's number are never an article
_DATE_BEFORE = rf"(?:\d{{1,2}}\s*[°º]?\s+{_MONTHS}\s+|\d{{1,2}}\s*[./-]\s*\d{{1,2}}\s*[./-]\s*)"
_DATED_LAW_RE = re.compile(rf"(?<![a-z])(?P<kind>{'|'.join(k for k, _ in _LAW_KINDS)})\s*(?:{_DATE_BEFORE}"
                           rf"(?P<y1>{_SPACED})\s*,?\s*(?:n\.?|nr\.?|numero)\s*(?P<n1>{_SPACED})(?!\s*/)"
                           rf"|(?:n\.?|nr\.?|numero)\s*(?P<n2>{_SPACED})\s*(?:/|\bdel\s+)\s*{_DATE_BEFORE}?(?P<y2>{_SPACED})"
                           rf"|(?P<n3>\d{{1,4}})\s+del\s+{_DATE_BEFORE}?(?P<y3>\d{{4}})(?!\d))", re.IGNORECASE)


def lead_law(text: Any) -> Tuple[str, int]:
    """79.19.40.41 (part 2a): (the law the text opens with, written with its date or «n.», as canon_law gives it; the
    characters it takes) -- ("", 0) when the text does not open with one."""
    flat = _flat(text)
    m = _DATED_LAW_RE.match(flat)
    if not m:
        return "", 0
    return canon_law(flat[:m.end()]), m.end()


def canon_law(text: Any) -> str:
    """79.19.40.38 (part 3a): «kind number/year» of the first law of the text written with its date or with «n.» --
    «d.lgs. 10 marzo 2000, n. 74» and «d.lgs. n. 74/2000» -> «d.lgs. 74/2000» (spaces inside the digits removed); ""
    when the text writes neither."""
    m = _DATED_LAW_RE.search(_flat(text))
    if not m:
        return ""
    kind = next(name for pattern, name in _LAW_KINDS if re.fullmatch(pattern, m.group("kind"), re.IGNORECASE))
    number = re.sub(r"\s", "", m.group("n1") or m.group("n2") or m.group("n3") or "")
    year = re.sub(r"\s", "", m.group("y1") or m.group("y2") or m.group("y3") or "")
    return f"{kind} {number}/{year}" if number and year else ""


def _canon_article(art: Dict[str, str], written: str) -> Dict[str, str]:
    """The parsed article with its law read by canon_law from the words written after its number (part 3a); as it was
    when they write no such law."""
    law = canon_law(written)
    return parse_article(f"{art['number']} {law}") if law and art.get("number") else art


def _passage(text: str, start: int, end: int) -> Tuple[int, int]:
    """The sentence around a mark, PASSAGE_CHARS at most each side: from the last full stop followed by a capital
    letter (or a new line) before it, to the next one after."""
    lo, hi = max(0, start - PASSAGE_CHARS), min(len(text), end + PASSAGE_CHARS)
    before = [m.end() for m in re.finditer(r"(?:\.\s+(?=[A-ZÀ-Ý])|\n)", text[lo:start])]
    after = re.search(r"\.\s+(?=[A-ZÀ-Ý])|\.$|\n", text[end:hi])
    return (lo + before[-1] if before else lo), (end + after.start() + 1 if after else hi)


def charge_numbers(rep: "_Report", raw: Dict[str, Any], rito: str) -> Optional[Dict[str, Any]]:
    """The charge kept by its numbers (see above), or None when no article of the reply is verified. The articles: the
    reply's «articolo» and the ones its «frase» cites after an «art.» mark, each with its law."""
    wanted: List[Dict[str, str]] = []
    article_raw = _get(raw, "articolo", "article")
    if not _blank(article_raw):
        wanted.append(_canon_article(parse_article(article_raw), _flat(article_raw)))     # 79.19.40.38 (part 3a)
    frase = _flat(_get(raw, "frase", "perche", "perché"))
    runs = marked_numbers(frase)
    for number, start, _ in runs:
        last = max(e for _, s_, e in runs if s_ == start)        # the law follows the run's last number
        law = _canon_article(parse_article(f"{number} {frase[last:last + 60]}"), frase[last:last + 80])
        if law["code"]:
            wanted.append(law)
    text = rep.text
    marks = marked_numbers(text)
    verified: List[Tuple[Dict[str, str], Tuple[int, int]]] = []
    for art in wanted:
        pattern = _law_pattern(art) if art.get("number") and art.get("code") else None
        if pattern is None or any(v[0]["number"] == art["number"] and v[0]["code"] == art["code"] for v in verified):
            continue
        for number, start, end in marks:
            if number != _digits(art["number"]):
                continue
            lo, hi = _passage(text, start, end)
            if pattern.search(text[lo:hi]):
                verified.append((art, (lo, hi)))
                break
    if not verified:
        return None
    entries: List[Dict[str, Any]] = []
    descr = _flat(_get(raw, "descrizione", "description"))
    descr = descr if descr and not ungrounded(descr, text) else ""
    for art, (lo, hi) in verified:
        got = _parse_charge_article(rep, _article_text(art), rito, "articolo", raw)
        if got is None:
            continue
        passage = _flat(text[lo:hi])
        entries.append({"articolo": _article_text(got), "numero": got["number"], "codice": got["code"],
                        "descrizione": descr, "frase": passage, "citazione": [passage], "wording_unverified": True})
    if not entries:
        return None
    _log(CHARGE_NUMBERS_EVENT, {"articles": [e["articolo"] for e in entries],
                                "law": list({a.get("code"): a.get("rest") or "" for a, _ in reversed(verified)}
                                            .values())[::-1],
                                "wording_unverified": True})
    return {**entries[0], "_more": entries}


def _correct(rep: _Report, field: str, old: Any, new: Any, why: str, step: str) -> None:
    """v79.19.0 (item 2): a correction of the frame at reading time, logged with the field and old -> new
    (frame_correction) and counted frame_corrections_applied; kept in the result's «corrections»."""
    entry = {"field": field, "old": _flat(old)[:200], "new": _flat(new)[:200], "why": why, "step": step}
    rep.corrections.append(entry)
    rep.counters["frame_corrections_applied"] = int(rep.counters.get("frame_corrections_applied") or 0) + 1
    logger.info("case_frame: %s corrected %r -> %r (%s)", field, entry["old"], entry["new"], why)
    _log(CORRECTION_EVENT, entry)


ISTITUTO_EVENT = "frame_istituto"           # v79.19.21 (item 1): {istituto, outcome: kept | dropped, reason}


def _verify_istituto(rep: _Report, raw: Any) -> None:
    """The institution the model proposes: kept when its frase's quote is in the text (quote_check). v79.19.21 (item
    1): its name is not read against the text -- the quoted sentence is the grounding, a legal name is not in the facts
    by nature. Logged frame_istituto."""
    if _blank(raw):
        rep.empty.append("istituto")
        return
    if isinstance(raw, str):
        raw = {"testo": raw}

    def dropped(reason: str, value: Any, testo: str = "") -> None:
        rep.fail("istituto", reason, value)
        _log(ISTITUTO_EVENT, {"istituto": testo[:200], "outcome": "dropped", "reason": reason})
    if not isinstance(raw, dict):
        dropped("non è un oggetto", raw)
        return
    testo, frase = _flat(_get(raw, "testo", "text", "nome")), _get(raw, "frase", "perche", "perché")
    if not testo:
        dropped("istituto senza testo", raw)
        return
    ok, quoted, reason = rep.cited("istituto", frase)
    if not ok:
        dropped(reason, raw, testo)
        return
    short = [q for q in quoted if found_at(rep.text, q) is None] if rep.numbers is None else []  # part by part («…»)
    rep.frame["istituto"] = {"testo": testo, "frase": _flat(frase), "citazione": quoted}
    _log(ISTITUTO_EVENT, {"istituto": testo[:200], "outcome": "kept",
                          "reason": "frasi citate per id" if rep.numbers is not None else
                          "citazione abbreviata nel testo" if short else "citazione nel testo"})


def question_units(text: str) -> List[str]:
    """The text's questions as whole units a quesito must be (word for word, stem-tolerant): each «?»-ended clause of a
    sentence (with, and without, the lead-in before a «:»), the questions intake reads (intake.questions: the ones
    phrased as a request or a task too, also as their whole sentence). Never a statement, never a question cut
    short."""
    from . import intake
    try:
        asked = intake.questions(text or "")
    except Exception:           # noqa: BLE001 -- the «?» clauses alone
        asked = []
    out: List[str] = []
    for sentence in intake.sentences(text or ""):
        flat = _flat(sentence)
        for part in flat.split("?")[:-1]:
            part = part.strip()
            if len(part.split()) >= 2:
                out.append(part + "?")
                if ":" in part:
                    out.append(part.split(":")[-1].strip() + "?")
        if "?" not in flat and any(found_at(flat, q) is not None for q in asked):
            out.append(flat)    # a request or a task as the whole sentence («Il candidato illustri …»)
    out += asked
    return list(dict.fromkeys(x for x in out if x.strip()))


# v79.19.16 (item 1): where a compound question parts -- a comma or a semicolon, or «e» / «o» before a part that asks
# (an interrogative within its first three words: «e davanti a chi», «e come si stabilisce»)
_ASKING_WORD = r"(?:chi|che|cosa|quale|quali|quanto|quanti|quanta|quante|come|quando|dove|perch[eé]|se|entro)"
_PART_RE = re.compile(rf"\s*[,;]\s*(?:(?:e|ed|o|oppure)\s+)?|\s+(?:e|ed|o|oppure)\s+(?=(?:\S+\s+){{0,2}}{_ASKING_WORD}\b)",
                      re.IGNORECASE)


def question_parts(unit: str) -> List[str]:
    """v79.19.16 (item 1): a question's parts, each run of consecutive ones too (the text between, as written): «A, B
    e C?» -> A, B, C, «A, B», «B e C», ...; [unit] for a question of one part."""
    body = str(unit or "").strip().rstrip("?").strip()
    cuts = [m for m in _PART_RE.finditer(body) if m.start() > 0 and m.end() < len(body)]
    if not cuts:
        return [body] if body else []
    spans = [(0, cuts[0].start())] + [(a.end(), b.start()) for a, b in zip(cuts, cuts[1:])] + [(cuts[-1].end(),
                                                                                                 len(body))]
    return [body[spans[i][0]:spans[j][1]] for i in range(len(spans)) for j in range(i, len(spans))
            if not (i == 0 and j == len(spans) - 1)]


def compound_of(piece: str, units: Sequence[str]) -> Optional[str]:
    """v79.19.16 (item 1): the one compound question of the text (a unit of question_units) that piece is a part of
    -- word for word one of its parts or a run of them (question_parts), never a question cut short («Quali reati …
    a carico di Rossi» of «… se il pagamento è avvenuto dopo la diffida?»: one part); the shortest such unit, when
    every other unit holding it holds that one too (the same question with, and without, its lead-in); None when no
    unit has it as a part, or two different questions do."""
    def part_of(unit: str) -> bool:
        return any(found_at(part, piece) is not None and found_at(piece, part) is not None
                   for part in question_parts(unit) if part != unit.strip().rstrip("?").strip())
    holders = sorted((u for u in units if found_at(u, piece) is not None and found_at(piece, u) is None
                      and part_of(u)), key=len)
    if not holders:
        return None
    first = holders[0]
    return first if all(found_at(u, first) is not None for u in holders[1:]) else None


def _verify_quesiti(rep: _Report, raw: Any) -> None:
    if _blank(raw):
        rep.empty.append("quesiti")
        return
    if rep.numbers is not None:         # 79.19.40.40 (FRAME_BY_NUMBERS): each question the sentences its ids name
        _verify_quesiti_numbers(rep, raw)
        return
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        rep.fail("quesiti", "non è una lista", raw)
        return
    kept: List[Tuple[int, int, str]] = []
    pieces: Dict[str, List[str]] = {}
    units = question_units(rep.text)
    for n, item in enumerate(raw):
        q = _flat(_get(item, "testo", "quesito", "text") if isinstance(item, dict) else item)
        if not q:
            continue
        at = found_at(rep.text, q)
        if at is None:
            rep.fail("quesiti", f"domanda non nel testo: «{q[:160]}»", item)
            continue
        if not any(found_at(unit, q) is not None and found_at(q, unit) is not None for unit in units):
            whole = compound_of(q, units)       # v79.19.16 (item 1): a piece of one compound question -- that question
            if whole is None:
                rep.fail("quesiti", f"non è una domanda intera del testo: «{q[:160]}»", item)
                continue
            if q not in pieces.setdefault(whole, []):
                pieces[whole].append(q)
            rep.counters["frame_quesiti_from_pieces"] = int(rep.counters.get("frame_quesiti_from_pieces") or 0) + 1
            q, at = whole, found_at(rep.text, whole) if found_at(rep.text, whole) is not None else at
        if not any(q == k[2] for k in kept):
            kept.append((at, n, q))
    rep.frame["quesiti"] = [q for _, _, q in sorted(kept)]
    if pieces:
        rep.frame["sottoquesiti"] = {q: list(pieces[q]) for q in rep.frame["quesiti"] if q in pieces}
    if not kept and "quesiti" not in rep.unverified:
        rep.empty.append("quesiti")


def sub_questions(result: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    """v79.19.16 (item 1): {question: [its pieces]} of the verified frame -- a quesito the model gave in pieces; {}
    otherwise."""
    got = _frame(result).get("sottoquesiti")
    return {str(q): [str(x) for x in v] for q, v in got.items() if v} if isinstance(got, dict) else {}


def rules_quesiti(result: Dict[str, Any], text: str, rules: Any) -> bool:
    """v79.19.16 (item 1): a verified frame with no model quesito verified takes the rules' quesiti (fallback's),
    verified as the model's are -- the frame's quesiti, «quesiti» verified and no longer to the fallback; the model's
    failures stay logged under unverified. False (nothing changed) when a model quesito was verified or none of the
    rules' is."""
    frame = result.get("frame")
    if not isinstance(frame, dict) or frame.get("quesiti") or _blank(rules):
        return False
    rep = _Report(str(text or ""))
    _verify_quesiti(rep, rules)
    if not rep.frame["quesiti"]:
        return False
    frame["quesiti"] = list(rep.frame["quesiti"])
    if rep.frame.get("sottoquesiti"):
        frame["sottoquesiti"] = dict(rep.frame["sottoquesiti"])
    result["verified"] = [f for f in FIELDS if f in result.get("verified", []) or f == "quesiti"]
    result["fallback"] = [f for f in result.get("fallback", []) if f != "quesiti"]
    result["empty"] = [f for f in result.get("empty", []) if f != "quesiti"]
    counters = result.setdefault("counters", {})
    counters["frame_quesiti_from_rules"] = 1
    counters["frame_fields_verified"] = len(result["verified"])
    return True


def verify(raw: Any, text: str, rito_hint: str = "", numbers: Optional[List[Dict[str, Any]]] = None
           ) -> Dict[str, Any]:
    """The reply checked against the text: {"frame", "verified", "unverified": {field: [reasons]}, "empty",
    "fallback", "counters", "log"}. rito_hint: the fallback's rito (intake's), read for the charge rule when the frame
    has none. Never raises on a malformed reply. 79.19.40.40 (FRAME_BY_NUMBERS): numbers -- the numbered sentences
    (numbered_sentences) the reply cites by id (its fields read by by_numbers_reply first): every grounding is the
    sentences its ids name, no quote is matched; «id_faults» in the result."""
    rep = _Report(str(text or ""))
    rep.numbers = numbers
    if not isinstance(raw, dict):
        rep.log.append({"field": "*", "reason": "risposta non è un oggetto JSON", "value": _flat(raw)[:300]})
        return _finish(rep, failed=True)
    get = lambda name: _get(raw, name, name.replace("_o_", "/"))
    _verify_value(rep, "rito", get("rito"))
    _verify_value(rep, "stadio", get("stadio"))
    _verify_value(rep, "ruolo", get("ruolo"))
    listed = _verify_parti(rep, get("parti"))
    if _verify_cliente(rep, get("cliente"), listed) and rep.frame["ruolo"] and not role_unknown(rep.frame):
        rep.frame["ruolo"] = None       # the reply's sides contradict the text: its role is the refused client's
        rep.fail("ruolo", "il ruolo è quello del cliente scartato (le parti della risposta contraddicono il testo)",
                 get("ruolo"))
    unknown = config().get("unknown") or "sconosciuto"
    rito = (rep.frame["rito"] or {}).get("intake") or ""
    rito = rito if rito and rito != unknown else str(rito_hint or "")     # «sconosciuto»: the fallback's rito
    fit_role(rep, rito)
    _verify_addebito(rep, get("addebito_o_domanda") if get("addebito_o_domanda") is not None else
                     _get(raw, "addebito", "domanda"), rito)
    _verify_istituto(rep, get("istituto"))
    _verify_quesiti(rep, get("quesiti"))
    out = _finish(rep)
    if numbers is not None:
        out["id_faults"] = list(rep.id_faults)
    return out


def role_for_rito(value: str, rito: str) -> Tuple[str, str]:
    """79.19.40.12 (D): (the frame role that fits the rite, the side it was read from) -- the value itself when the rite
    admits it (data «ruoli_per_rito» «ammessi») or no table holds the rite; else the rite's role of the value's side
    (data «lato_del_ruolo»: accused | victim), with that side; ("", "") when the side gives none."""
    table = (config().get("ruoli_per_rito") or {}).get(str(rito or ""))
    if not isinstance(table, dict) or not value or value in (table.get("ammessi") or []):
        return value, ""
    side = str((config().get("lato_del_ruolo") or {}).get(value) or "")
    role = str(table.get(side) or "") if side else ""
    return (role, side) if role else ("", "")


def fit_role(rep: _Report, rito: str) -> None:
    """79.19.40.12 (D): a verified role that does not fit the rite («convenuto» in a penal case, «imputato» in a civil
    one) is the rite's role of its side (role_for_rito: kept with «dal_ruolo» / «lato», counted frame_role_from_side,
    logged); one whose side gives none is dropped (frame_unverified.ruolo) and the rules fill it. «sconosciuto» and a
    rite with no table: unchanged."""
    got = rep.frame.get("ruolo")
    unknown = config().get("unknown") or "sconosciuto"
    if not got or not rito or rito == unknown or got.get("valore") == unknown:
        return
    value = str(got.get("valore") or "")
    role, side = role_for_rito(value, rito)
    if role == value:
        return
    if not role:
        rep.frame["ruolo"] = None
        rep.fail("ruolo", f"il ruolo «{value}» non è del rito {rito} e il suo lato non dà un ruolo", value)
        return
    rep.frame["ruolo"] = {**got, "valore": role, "intake": (config().get("ruoli") or {}).get(role, role),
                          "dal_ruolo": value, "lato": side}
    rep.counters["frame_role_from_side"] = 1
    rep.log.append({"field": "ruolo", "reason": f"il ruolo «{value}» non è del rito {rito}: dal lato ({side}) «{role}»",
                    "value": value})
    logger.info("case_frame: role %s does not fit the rite %s: %s from the side %s", value, rito, role, side)


def _finish(rep: _Report, failed: bool = False) -> Dict[str, Any]:
    verified = [f for f in FIELDS if rep.frame[f]]
    rep.counters["frame_fields_verified"] = len(verified)
    rep.counters["frame_failed"] = int(failed)
    empty = list(FIELDS) if failed else [f for f in FIELDS if f in rep.empty and f not in verified]
    return {"frame": rep.frame, "verified": verified, "unverified": rep.unverified, "empty": empty,
            "fallback": [f for f in FIELDS if f not in verified], "counters": rep.counters, "log": rep.log,
            "corrections": rep.corrections}


# --- the call ---------------------------------------------------------------------------------------------------------

def request_kwargs() -> Dict[str, Any]:
    """The call's bind kwargs: temperature 0, the reply's budget, thinking off (applicability.request_kwargs').
    79.19.40.17 (part B2): the graders' sampling (deterministic_calls.sampling: temperature 0 and the fixed seed under
    DETERMINISTIC_CALLS)."""
    from . import client_line, deterministic_calls
    return client_line.frame_kwargs({"temperature": 0, **deterministic_calls.sampling(0),
                                     "max_tokens": int(config().get("max_tokens") or 1500),
                                     "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})  # .69


def _default_call(messages: List[Any], kwargs: Dict[str, Any]) -> str:
    """The repo's chat model (ai_chat.chat_model, the env's LLM_* config) bound to the kwargs; the reply without its
    reasoning, the call on the request's stage meter."""
    from . import ai_chat
    ai_chat._stage_count()
    started = time.time()
    from . import judging_fixed         # 79.19.40.60 (part 2): at 0 and the seed, observed (switch on)
    kwargs = judging_fixed.fixed_kwargs(kwargs)
    judging_fixed.observe(kwargs)
    response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
    ai_chat._stage_call("case_frame", started, response)
    return ai_chat._reply_text(response, kwargs.get("max_tokens"))


def build_messages(text: str) -> List[Any]:
    """[system, human]: the prompt, the request's full text (cut at «max_text_chars», logged)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    body = str(text or "")
    cap = int(config().get("max_text_chars") or 40000)
    if len(body) > cap:
        logger.info("case_frame: the request cut at %d characters in the prompt (%d)", cap, len(body))
        body = body[:cap] + " […]"
    from . import client_stance         # 79.19.40.74 (5, CLIENT_STANCE): one more key ("" off)
    return [SystemMessage(content=prompt_system() + client_stance.prompt_addition(False)),
            HumanMessage(content=f"TESTO DELLA RICHIESTA:\n{body}")]


def parse_reply(raw: Any) -> Dict[str, Any]:
    """The reply's frame object; ValueError when it holds no JSON object."""
    from .llm_reply import parse_json_reply
    data = parse_json_reply(raw if isinstance(raw, str) else str(raw or ""))
    if isinstance(data, dict) and isinstance(data.get("quadro"), dict):
        data = data["quadro"]
    if not isinstance(data, dict):
        raise ValueError("no JSON object in the reply")
    return data


RULE_FIELDS = ("quesiti",)       # v79.19.15 (release): the fields a call not back takes from the rules' own values

# --- 79.19.40.39.1 (part 3): a description where a quote was asked, asked again once by sentence id ----------------------
QUOTE_KEYS = ("frase", "perche", "perché")
QUOTE_FIELDS = ("cliente", "ruolo", "rito", "stadio", "addebito_o_domanda", "istituto")
QUOTE_REASK_EVENT = "frame_quote_reask"
QUOTE_REASK_SYSTEM = (                                                                                     # «bozza»
    "Sei un avvocato italiano. Per ciascun campo elencato è stata scritta una descrizione dove era chiesta una "
    "citazione del testo. Ricevi il testo in frasi numerate (S1, S2, …). Per ciascun campo indica l'id della frase "
    "del testo che dice ciò che il campo afferma. Rispondi solo con un oggetto JSON: {\"1\": \"S…\", \"2\": \"S…\"}; "
    "per un campo che nessuna frase dice: null. Non copiare le frasi.")


def _field_items(raw: Dict[str, Any], field: str) -> List[Dict[str, Any]]:
    """The reply's dicts of a field (the charge may be a list, or under «addebito» / «domanda»)."""
    got = _get(raw, field, field.replace("_o_", "/"))
    if got is None and field == "addebito_o_domanda":
        got = _get(raw, "addebito", "domanda")
    items = got if isinstance(got, list) else [got]
    return [x for x in items if isinstance(x, dict)]


def described_quotes(raw: Any, text: str) -> List[Dict[str, Any]]:
    """The quotes of the reply that are descriptions: a «frase» / «perché» with no quote marks, not in the text
    (quote_check) and scoring below QUOTE_MATCH_MIN on it (scan_score) -- a passage of the text would match. [{field,
    item (the dict), key, said}] in the fields' order."""
    if not isinstance(raw, dict):
        return []
    out = []
    bound = quote_match_min()
    for field in QUOTE_FIELDS:
        for item in _field_items(raw, field):
            key = next((k for k in QUOTE_KEYS if isinstance(item.get(k), str) and item[k].strip()), "")
            if not key:
                continue
            said = item[key]
            if _ap().quotes(said) or quote_check(text, said)[0]:
                continue
            if scan_score(text, said) >= bound:
                continue
            out.append({"field": field, "item": item, "key": key, "said": " ".join(said.split())})
    return out


def reask_by_sentence(raw: Dict[str, Any], text: str, call: Optional[Callable[[List[Any], Dict[str, Any]], str]],
                      deadline: float) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.39.1 (part 3): the descriptions (described_quotes) asked again once by sentence id, as READ_PROCEDURAL
    asks for its events (read_procedural.case_sentences numbers the text) -- one call (the frame's own kwargs, its
    deadline), each field given the sentence its id names (the text's own words, so the quote is the text's). (the
    reply with those sentences in place, or None when nothing was asked or nothing came back; the log)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import read_procedural
    found = described_quotes(raw, text)
    log: Dict[str, Any] = {"fields": [d["field"] for d in found], "said": [d["said"][:160] for d in found], "ids": {},
                           "placed": []}
    if not found:
        return None, log
    sents = read_procedural.case_sentences(text)
    by_id = {s["id"].upper(): s["text"] for s in sents}
    human = ("TESTO (frasi numerate):\n" + "\n".join(f"{s['id']} {' '.join(s['text'].split())}" for s in sents)
             + "\n\nCAMPI:\n" + "\n".join(f"{i}. {d['field']}: {d['said']}" for i, d in enumerate(found, 1)))
    messages = [SystemMessage(content=QUOTE_REASK_SYSTEM), HumanMessage(content=human)]
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="case_frame_reask")
    t0 = time.time()
    try:
        job = pool.submit(contextvars.copy_context().run, call or _default_call, messages, request_kwargs())
        reply = job.result(timeout=deadline)
        from .llm_reply import parse_json_reply
        got = parse_json_reply(reply if isinstance(reply, str) else str(reply or ""))
    except Exception as exc:        # noqa: BLE001 -- not back, not readable: the frame as verified
        log["error"] = f"{type(exc).__name__}: {exc}"[:200]
        got = None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    log["seconds"] = round(time.time() - t0, 3)
    if not isinstance(got, dict):
        return None, log
    out = json.loads(json.dumps(raw, ensure_ascii=False))
    placed = 0
    for i, d in enumerate(found, 1):
        sid = str(got.get(str(i)) or "").strip().upper().replace(" ", "")
        log["ids"][str(i)] = sid or None
        if sid not in by_id:
            continue
        for field_item in _field_items(out, d["field"]):
            if field_item.get(d["key"]) == d["item"].get(d["key"]):
                field_item[d["key"]] = by_id[sid]
                log["placed"].append(d["field"])
                placed += 1
                break
    return (out if placed else None), log


# --- 79.19.40.40 (part 1, FRAME_BY_NUMBERS, default false): the frame cites sentences, not quotes ----------------------
# Four builds lost a scanned document's charge because the model's quote did not match the text. On: the text is given
# as numbered sentences (numbered_sentences: the case's sentences numbered as the fit check numbers them -- the same
# splitter, the same S-ids -- then the request's own sentences the fit leaves out, numbered after them); each field gives
# its value and «frasi», the ids of the sentences that state it; no quote is asked for and none is matched (quote_check,
# scan_found and the «frame_quote_match» log are never reached). A field is verified when its ids exist; an id missing
# or not among the sentences is the one form fault, asked again once (reask_fields). One check of content stays, for the
# charge: every article number of its «articolo» is among the numbers of its cited sentences, digits only (spaces, dots
# and line breaks inside a number ignored, «bis/ter» kept; a list after «artt.» each of its numbers) -- it replaces
# CHARGE_NUMBERS_CHECK's reading of the quote. Logged frame_by_numbers {field, ids, verified, why} per field.
NUMBERS_FLAG = "FRAME_BY_NUMBERS"
NUMBERS_EVENT = "frame_by_numbers"
NUMBERS_REASK_EVENT = "frame_by_numbers_reask"
NUMBERS_MAX = 400               # sentences given (the fit's own 80 first, the same ids)
NUMBERS_CHARS = 1500            # a sentence shown up to this
NUMBERS_REACH = 200             # characters after a sentence (short pieces no sentence holds) read for its numbers
NUMBERS_SYSTEM = (                                                                                         # «bozza»
    # 79.19.40.43 (part 1): the charge first, then the parties, then the rest (a reply cut loses the least); short
    # values and ids only, no field copies the text (part 2: the client's forms said, the role never null)
    "Leggi la richiesta di un avvocato e ricavane il quadro del caso. Non dai pareri, non qualifichi oltre il testo e "
    "non aggiungi nulla che il testo non dica.\n"
    "Ricevi il testo in frasi numerate (S1, S2, …). Non copiare le frasi né parti del testo: ogni campo è un valore "
    "breve con gli id delle frasi che lo mostrano («frasi»).\n"
    "Rispondi solo con un oggetto JSON con queste chiavi, in quest'ordine:\n"
    "{\"addebito_o_domanda\": [{\"articolo\": \"<numero> <codice o legge>\" oppure null, \"articolo_dai_fatti\": "
    "\"<numero> <codice o legge>\" oppure null, \"descrizione\": \"<nome del reato o della domanda>\", \"frasi\": "
    "[\"S…\"]}] oppure null,\n"
    " \"parti\": [{\"nome\": \"...\", \"ruolo_nel_fatto\": \"<al massimo cinque parole>\", \"lato\": \"cliente | "
    "controparte | terzo | autorità\", \"frasi\": [\"S…\"]}],\n"
    " \"cliente\": {\"nome\": \"...\", \"frasi\": [\"S…\"]} oppure null,\n"
    " \"ruolo\": {\"valore\": \"attore | convenuto | imputato/indagato | persona_offesa | ricorrente | resistente | "
    "sconosciuto\", \"fonte\": \"testo | dedotto\", \"frasi\": [\"S…\"]},\n"
    " \"rito\": {\"valore\": \"civile | lavoro | famiglia | esecuzione | penale | penale_gdp | amministrativo | "
    "tributario | fallimentare | sconosciuto\", \"frasi\": [\"S…\"]},\n"
    " \"stadio\": {\"valore\": \"pre_filing | indagini | primo_grado | appello | cassazione | esecuzione | "
    "sconosciuto\", \"frasi\": [\"S…\"]},\n"
    " \"istituto\": {\"testo\": \"<nome dell'istituto>\", \"frasi\": [\"S…\"]} oppure null,\n"
    " \"quesiti\": [{\"frasi\": [\"S…\"]}]}\n"
    "Regole:\n"
    "- «frasi»: solo id tra quelli dati; per ogni campo al massimo tre, quelli che lo mostrano meglio (per ciascun "
    "addebito e per ciascun quesito al massimo sei: una frase spezzata su più righe, tutti i suoi id).\n"
    "- addebito_o_domanda: il reato contestato o la domanda proposta (al massimo tre, il principale per primo), "
    "ciascuno con le sue frasi. articolo: l'articolo, o gli articoli, che quelle frasi indicano, con il codice o la "
    "legge; se non ne indicano alcuno, null. articolo_dai_fatti: l'articolo a cui portano i fatti quando è diverso, "
    "oppure quando il testo non ne indica alcuno ed è certo; altrimenti null. descrizione: il nome del reato o della "
    "domanda, al massimo otto parole, mai una frase del testo. In un rito penale ogni articolo è una norma penale.\n"
    "- parti: al massimo otto, le principali: ogni persona, società o ente che il testo indica come parte del fatto, "
    "con il nome scritto come nel testo; ruolo_nel_fatto: che cosa ha fatto, al massimo cinque parole; lato: cliente "
    "(la parte per cui sono scritte le domande), controparte, terzo, autorità (giudice, pubblico ministero, polizia, "
    "amministrazione che decide).\n"
    "- cliente: la parte per cui sono scritte le domande, cioè chi l'avvocato assiste. Quando il testo dice «assisto "
    "X», «difendo X», «sono il difensore di X», «il mio cliente X», «il mio assistito X» o «per conto di X», X è il "
    "cliente e la frase è quella. Se il testo non lo mostra in nessun modo, cliente è null: non indovinare. Le domande "
    "scritte «a carico di X» o «contro X» fanno di X la controparte. Il cliente è uno solo e non è mai una "
    "controparte.\n"
    "- ruolo: la posizione del cliente nel giudizio (o nel giudizio che si prospetta), mai null. Chi resiste a una "
    "pretesa altrui è convenuto o resistente, mai attore o ricorrente. Chi è sottoposto a indagine o a processo penale "
    "è imputato/indagato. fonte: «testo» quando il testo dice da che parte sta il cliente; «dedotto» quando lo fanno "
    "capire i fatti (le frasi sono quei fatti). Solo se nemmeno i fatti lo lasciano capire: sconosciuto, con le frasi "
    "lette.\n"
    "- rito e stadio: con le frasi che li mostrano; pre_filing quando nessun giudizio e nessun procedimento è ancora "
    "iniziato. Se il testo non li mostra: sconosciuto.\n"
    "- istituto: il nome del rapporto o dell'istituto giuridico, al massimo sei parole, e le frasi su cui si fonda.\n"
    "- quesiti: per ogni domanda del testo, nell'ordine, le frasi che la pongono.\n"
    "Un campo che il testo non mostra è null (o una lista vuota): mai inventato.")
NUMBERS_REASK = (                                                                                          # «bozza»
    # 79.19.40.43 (part 1): the fields asked again by name (an id fault, a cut, an empty field the text holds) -- only
    # those in the reply
    "Nella risposta precedente questi campi mancano o non sono validi: {fields}.\n{lines}\nGli id validi vanno da "
    "{first} a {last}. Rispondi di nuovo solo con un oggetto JSON che contiene soltanto questi campi, nella forma "
    "indicata all'inizio, con id solo tra quelli dati.")
REASK_WHY = {                                                                                              # «bozza»
    "cut": "la risposta si è interrotta prima di questo campo",
    "empty": "il campo è vuoto, ma il testo lo mostra",
}

# --- 79.19.40.43 (part 1, FRAME_BY_NUMBERS): the call's budget grows with the sentences; a cut reply keeps its complete
# fields; one re-ask names the missing, faulty and empty fields ------------------------------------------------------------
# A 204-sentence document: the reply (every party, its ids) ran past the 1500 tokens and was cut, and the reader took
# one complete piece from inside it (a party's object: every field empty; or a list: «no JSON object»). Up to
# NUMBERS_SHORT sentences the call keeps today's deadline and allowance; beyond, NUMBERS_TOKENS_PER_SENTENCE more tokens
# a sentence up to NUMBERS_TOKENS_CEILING, and the deadline the time those tokens take at NUMBERS_TOKENS_PER_S, up to
# NUMBERS_DEADLINE_CEILING_S (the retry's total twice the growth, up to NUMBERS_TOTAL_CEILING_S). «bozza» values.
FRAME_CALL_EVENT = "frame_call"
NUMBERS_SHORT = 80
NUMBERS_TOKENS_PER_SENTENCE = 10
NUMBERS_TOKENS_CEILING = 4000
NUMBERS_TOKENS_PER_S = 50.0
NUMBERS_DEADLINE_CEILING_S = 60.0
NUMBERS_TOTAL_CEILING_S = 120.0
REPLY_ORDER = ("addebito_o_domanda", "parti", "cliente", "ruolo", "rito", "stadio", "istituto", "quesiti")
# an empty field the text plainly holds (a form fault, asked again once): the words that show it -- «bozza» patterns
HELD_CLIENT_RE = re.compile(                                                                               # «bozza»
    r"\b(?:assist(?:o|iamo)|difend(?:o|iamo)|(?:sono|siamo)\s+(?:il|la|i)\s+difensor[ei]\s+di|(?:il|la)\s+(?:mi[oa]|"
    r"nostr[oa])\s+(?:cliente|assistit[oa])|(?:mio|nostro)\s+assistit[oa]|(?:mia|nostra)\s+assistita|per\s+conto\s+"
    r"d)\b", re.IGNORECASE)
HELD_ROLE_RE = re.compile(                                                                                 # «bozza»
    r"\b(?:imputat|indagat|attor[ei]\b|attrice|convenut|ricorrent|resistent|persona\s+offesa|parte\s+civile|"
    r"querelant|denunciat)", re.IGNORECASE)
HELD_STAGE_RE = re.compile(                                                                                # «bozza»
    r"\b(?:udienza|sentenza|appello|cassazione|decreto|avviso|indagini|citazione|rinvio\s+a\s+giudizio|ricorso|"
    r"ingiunzione|precetto|querela|denuncia)", re.IGNORECASE)
HELD_CHARGE_RE = re.compile(                                                                               # «bozza»
    r"\b(?:imputat\w*\s+(?:del|dei|di|per)|accusat\w*\s+di|contestat\w*|capo\s+d.?\s*imputazione|reato\s+di|"
    r"chied\w*\s+(?:la\s+)?condanna|domanda\s+di|art(?:icol[oi]|t)?\.?\s*\d)", re.IGNORECASE)


def numbers_budget(sentences: int) -> Tuple[float, float, int]:
    """79.19.40.43 (part 1): (deadline, total, allowance) of the frame call for so many numbered sentences -- today's
    («deadline_s», «deadline_total_s», «max_tokens») up to NUMBERS_SHORT; beyond, grown (see above), to the ceilings."""
    cfg = config()
    deadline = float(cfg.get("deadline_s") or 15)
    total = max(deadline, float(cfg.get("deadline_total_s") or 2 * deadline))
    tokens = int(cfg.get("max_tokens") or 1500)
    if sentences <= NUMBERS_SHORT:
        return deadline, total, tokens
    allowance = max(tokens, min(NUMBERS_TOKENS_CEILING, tokens + NUMBERS_TOKENS_PER_SENTENCE * (sentences - NUMBERS_SHORT)))
    grown = (allowance - tokens) / NUMBERS_TOKENS_PER_S
    longer = max(deadline, min(NUMBERS_DEADLINE_CEILING_S, deadline + grown))
    return round(longer, 1), round(max(longer, min(NUMBERS_TOTAL_CEILING_S, total + 2 * (longer - deadline))), 1), \
        allowance


def numbers_kwargs(sentences: int) -> Dict[str, Any]:
    """79.19.40.43 (part 1): the frame's own call (request_kwargs: its format unchanged) with the reply's allowance of
    numbers_budget -- request_kwargs itself up to NUMBERS_SHORT sentences."""
    return {**request_kwargs(), "max_tokens": numbers_budget(sentences)[2]}


def _top_fields(text: str, start: int) -> Tuple[Dict[str, Any], bool]:
    """(the outermost object's keys whose values are complete, in order; whether the object closed) -- a reply cut by
    its length keeps every field written before the cut, never a piece from inside one."""
    dec = json.JSONDecoder()
    out: Dict[str, Any] = {}
    i, n = start + 1, len(text)

    def skip(j: int) -> int:
        while j < n and text[j] in " \t\r\n":
            j += 1
        return j
    while True:
        i = skip(i)
        if i >= n:
            return out, False
        if text[i] == "}":
            return out, True
        if text[i] == ",":
            i += 1
            continue
        try:
            key, i = dec.raw_decode(text, i)
        except ValueError:
            return out, False
        i = skip(i)
        if i >= n or text[i] != ":" or not isinstance(key, str):
            return out, False
        try:
            value, i = dec.raw_decode(text, skip(i + 1))
        except ValueError:
            return out, False
        out[key] = value


def numbers_reply_of(reply: Any) -> Tuple[Dict[str, Any], bool]:
    """79.19.40.43 (part 1): (the frame object, cut) of a by-numbers reply -- the whole object; a reply cut by its length
    (the object never closed) the fields it completed ({} when none: every field asked again); never a piece from
    inside the object. ValueError when the reply holds no object at all."""
    from .llm_reply import clean_json_text
    text = clean_json_text(reply if isinstance(reply, str) else str(reply or ""))
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    wrapped = re.match(r"\{\s*\"quadro\"\s*:\s*(?=\{)", text[start:])
    if wrapped:
        start += wrapped.end()
    fields, closed = _top_fields(text, start)
    return fields, not closed


def plainly_held(field: str, text: str, rito_hint: str = "") -> bool:
    """79.19.40.43 (part 1): an empty field the text plainly holds -- a form fault, asked again once: the client (the
    user's «assisto X»: _stated_client, or HELD_CLIENT_RE), the parties and the role with it (or a role word:
    HELD_ROLE_RE), the rito (the rules' hint), the stage (HELD_STAGE_RE), the charge or claim (HELD_CHARGE_RE). Never
    the istituto nor the quesiti (the rules give those)."""
    body = str(text or "")
    if field in ("cliente", "parti"):
        return bool(HELD_CLIENT_RE.search(body)) or bool(_stated_client(body))
    if field == "ruolo":
        return plainly_held("cliente", body) or bool(HELD_ROLE_RE.search(body))
    if field == "rito":
        return bool(rito_hint) and rito_hint != (config().get("unknown") or "sconosciuto")
    if field == "stadio":
        return bool(HELD_STAGE_RE.search(body))
    if field == "addebito_o_domanda":
        return bool(HELD_CHARGE_RE.search(body))
    return False
_ID_RE = re.compile(r"[Ss]?\s*(\d{1,4})")
_NUMBER_IN_TEXT_RE = re.compile(rf"(?<!\d)(\d(?:[ \t\r\n.]{{0,3}}\d)*)(?:\s*[-‐–]?\s*({_SUFFIXES})(?![a-zà-ü]))?",
                                re.IGNORECASE)
_NUMBER_IN_TEXT_FULL_RE = re.compile(rf"(?<!\d)(\d(?:[ \t\r\n.]{{0,3}}\d)*)(?:\s*[-‐–]?\s*({_sx.ALT})(?![a-zà-ü]))?",
                                     re.IGNORECASE)         # 79.19.40.55.1 (Repair 3)


def numbers_on() -> bool:
    return _flag_enabled(NUMBERS_FLAG, False)


def _pieces(text: str) -> List[str]:
    """issue_records._split's pieces, whole (the fit check's splitter, no cut at its 260 characters)."""
    from . import issue_records
    from .sentence_split import split
    out = []
    for line in re.split(r"\n+", text or ""):
        for piece in split(line, issue_records._SENTENCE_RE):
            piece = " ".join(piece.split())
            if len(piece) >= 12 and re.search(r"[a-zà-ü]{3}", piece):
                out.append(piece)
    return out


def numbered_sentences(text: str, case_text: str = "") -> List[Dict[str, Any]]:
    """[{id, text, source, start, reach}]: the case's sentences numbered as the fit check numbers them (issue_records.
    sentences over fact_signals.case_only -- case_text, the case as the fit reads it, else the text; the first 80 the
    fit's own ids), then the text's sentences the fit leaves out (the request: a question, «assisto X», an instruction;
    source «richiesta»), NUMBERS_MAX at most. start: where the sentence stands in the text (-1 when it is not found
    there word for word); reach: where the next sentence starts (NUMBERS_REACH at most after its end) -- the span its
    numbers are read in."""
    from . import issue_records
    from .fact_signals import case_only
    out: List[Dict[str, Any]] = []
    seen = set()

    def add(piece: str, source: str, part: Optional[int] = None) -> None:
        key = piece[:issue_records.SENTENCE_CHARS].lower()
        if key in seen or len(out) >= NUMBERS_MAX:
            return
        seen.add(key)
        out.append({"id": f"S{len(out) + 1}", "text": piece[:NUMBERS_CHARS], "source": source, "full": piece})
        if part is not None:
            out[-1]["part_of"] = part
    if issue_records.whole_on():        # 79.19.40.60 (part 1, SENTENCES_WHOLE): the pieces, numbered as the fit's
        for piece, n, _k in issue_records.split_parts(case_only(case_text or text)):
            add(piece, "caso", n)
        for piece, n, _k in issue_records.split_parts(text):
            add(piece, "richiesta", n)
    else:
        for piece in _pieces(case_only(case_text or text)):
            add(piece, "caso")
        for piece in _pieces(text):
            add(piece, "richiesta")
    body = str(text or "")
    spans = []
    for s in out:
        words = s.pop("full").split()
        m = re.search(r"\s+".join(re.escape(w) for w in words), body) if words else None
        s["start"], s["end"] = (m.start(), m.end()) if m else (-1, -1)
        if m:
            spans.append(m.start())
    spans.sort()
    for s in out:
        if s["start"] < 0:
            s["reach"] = -1
            continue
        after = [x for x in spans if x > s["start"]]
        s["reach"] = min(after[0] if after else len(body), s["end"] + NUMBERS_REACH, len(body))
        s["reach"] = max(s["reach"], s["end"])
        del s["end"]
    return out


def _ids_of(value: Any) -> List[str]:
    """The ids a reply gives («S3», «s 3», 3, «S3, S4»), normalised «S<n>», in order, once each."""
    items = value if isinstance(value, (list, tuple)) else [value] if value not in (None, "") else []
    out: List[str] = []
    for item in items:
        if isinstance(item, bool):
            continue
        for n in _ID_RE.findall(str(item)) if isinstance(item, (str, int)) else []:
            sid = f"S{int(n)}"
            if sid not in out:
                out.append(sid)
    return out


class Cited(str):
    """79.19.40.40: a field's grounding by ids -- the str is the text of the sentences they name; ids (those among the
    sentences, in the text's order), bad (those not among them), asked (as given), texts (each sentence), chunk (the
    span their numbers are read in: each sentence to its reach, adjacent ones joined, others apart)."""
    ids: List[str]
    bad: List[str]
    asked: List[str]
    texts: List[str]
    chunk: str

    def __new__(cls, value: Any, sents: Sequence[Dict[str, Any]], text: str) -> "Cited":
        by_id = {s["id"]: s for s in sents}
        asked = _ids_of(value)
        good = sorted((i for i in asked if i in by_id), key=lambda i: int(i[1:]))
        texts = [by_id[i]["text"] for i in good]
        from . import issue_records     # 79.19.40.60 (part 1, SENTENCES_WHOLE): a cited piece reads its whole sentence
        if issue_records.whole_on() and any(s.get("part_of") is not None for s in sents):
            texts = issue_records.whole_texts(list(sents), good)
        obj = super().__new__(cls, " ".join(texts))
        obj.asked, obj.ids, obj.texts = asked, good, texts
        obj.bad = [i for i in asked if i not in by_id]
        parts, last = [], None
        for s in sorted((by_id[i] for i in good), key=lambda s: (s["start"] < 0, s["start"])):
            piece = text[s["start"]:s["reach"]] if s["start"] >= 0 else s["text"]
            parts.append(("" if last is not None and s["start"] >= 0 and s["start"] == last else " | ") + piece)
            last = s["reach"] if s["start"] >= 0 else None
        obj.chunk = "".join(parts)
        return obj


def chunk_numbers(chunk: str) -> set:
    """The article numbers a passage holds, as compared: digits and suffix («640bis»); a run of digits with spaces,
    dots or line breaks inside read whole («6 40» -> «640») and each of its pieces too («6», «40»)."""
    out = set()
    full = suffixes_full()          # 79.19.40.55.1 (Repair 3)
    for m in (_NUMBER_IN_TEXT_FULL_RE if full else _NUMBER_IN_TEXT_RE).finditer(chunk or ""):
        suffix = _sx.canonical(m.group(2)) if full else (m.group(2) or "").lower()
        out.add(re.sub(r"\D", "", m.group(1)) + suffix)
        pieces = re.findall(r"\d+", m.group(1))
        for i, d in enumerate(pieces):
            out.add(d + (suffix if i == len(pieces) - 1 else ""))
    return out


# 79.19.40.41 (part 2a): where a charge's value names its law -- a code (its sigla or name) or a kind of act; a number
# after «n.», «comma», «lett.» is a part of the article before it, never an article
_VALUE_LAW_RE = re.compile(
    r"(?<![\w.])(?:c\.\s?p\.\s?p\.?|c\.\s?p\.\s?c\.?|c\.\s?p\.\s?a\.?|c\.\s?c\.?|c\.\s?p\.?|cpp|cpc|cpa|cp|cc|"
    r"codice\b|cod\.|cost\.?|costituzione|d\.?\s?lgs\.?|decreto|d\.?\s?p\.?\s?r\.?|d\.?\s?l\.|r\.?\s?d\.|l\.|legge|"
    r"t\.?\s?u\.|testo\s+unico|regio)(?![a-zà-ü])", re.IGNORECASE)
_VALUE_NUMBER_RE = re.compile(rf"(?<![\w.])(\d+(?:\s*-?\s*(?:{_SUFFIXES}))?)(?![\w])", re.IGNORECASE)
# 79.19.40.55 (ARTICLE_SUFFIXES_FULL, default false): the list above stops at «decies» and spells «novies» only --
# «art. 21-nonies l. 241/1990» was read as art. 21, «2-undecies» as art. 2. On: bis to octiesdecies, «nonies» and
# «novies» both (parse_article writes «nonies»), longest first. Off: the list above.
SUFFIXES_FULL_FLAG = "ARTICLE_SUFFIXES_FULL"
_SUFFIXES_FULL = _sx.ALT          # 79.19.40.55.1 (Repair 3): the shared list (suffixes_full)
_VALUE_NUMBER_FULL_RE = re.compile(rf"(?<![\w.])(\d+(?:\s*-?\s*(?:{_SUFFIXES_FULL}))?)(?![\w])", re.IGNORECASE)


def suffixes_full() -> bool:
    return _flag_enabled(SUFFIXES_FULL_FLAG, False)
_VALUE_PART_RE = re.compile(r"(?:\bn\.|\bnn\.|\bnr\.|\bnum\w*|\bcomm[ai]|\bco\.?|\bc\.|\blett\w*\.?|\blettera|"
                            r"\bpar\w*\.?|\bpunt[oi])\s*$", re.IGNORECASE)
# 79.19.40.44 (part 2): a part written as an ordinal («1° comma») is the article's before it; a plural
# marker («commi 1 e 2», «nn. 1, 2», «lettere a e b») makes the numbers joined to it parts too
_VALUE_PART_AFTER_RE = re.compile(r"^\s*[°º]", re.IGNORECASE)
_VALUE_PARTS_RE = re.compile(r"(?:\bcommi|\bnn\.|\bnumeri|\blettere)\s*(?:\d+\s*[°º]?|[a-z]\)|(?!e\b)[a-z]\b)"
                             r"(?:\s*(?:,|e|ed|-)\s*(?:\d+\s*[°º]?|[a-z]\)|(?!e\b)[a-z]\b))*(?:\s*(?:,|e|ed|-))?\s*$",
                             re.IGNORECASE)


def value_articles(value: Any) -> List[Dict[str, str]]:
    """The articles a charge's «articolo» names, each with its law: every number before a law (a list joined by «e»,
    «,», «;») belongs to that law -- «322 e 323 del d.lgs. 12 gennaio 2019, n. 14» is art. 322 and art. 323 of d.lgs.
    14/2019 (lead_law, canon_law), «640 c.p. e 61 n. 5 c.p.» art. 640 and art. 61 (n. 5 a part of art. 61); a number
    with no law after it, bare (79.19.40.41, part 2a)."""
    flat = re.sub(r"^\s*art(?:icol[oi]|t)?\.?\s*", "", _flat(value), flags=re.IGNORECASE)
    out: List[Dict[str, str]] = []
    pending: List[str] = []
    pos = 0
    number_re = _VALUE_NUMBER_FULL_RE if suffixes_full() else _VALUE_NUMBER_RE     # 79.19.40.55
    while pos < len(flat):
        law_m = _VALUE_LAW_RE.search(flat, pos)
        num_m = number_re.search(flat, pos)
        if num_m and (not law_m or num_m.start() < law_m.start()):
            before = flat[max(0, num_m.start() - 40):num_m.start()]
            digits = int(re.match(r"\d+", num_m.group(1)).group(0))
            listed = bool(_VALUE_PARTS_RE.search(before)) and not (       # a list's part: never past the article
                pending and digits > int(re.match(r"\d+", pending[-1]).group(0)))
            if not (_VALUE_PART_RE.search(before[-14:]) or listed
                    or _VALUE_PART_AFTER_RE.match(flat[num_m.end():num_m.end() + 8])):
                pending.append(re.sub(r"\s+", "", num_m.group(1)))
            pos = num_m.end()
            continue
        if not law_m:
            break
        text = flat[law_m.start():]
        law, used = lead_law(text)
        if not law:
            law = code_or_law(text)
            used = (text.find(law) + len(law)) if law and law in text else law_m.end() - law_m.start()
        for n in pending:
            out.append(parse_article(f"{n} {law}"))
        pending = []
        pos = law_m.start() + max(used, 1)
    out += [parse_article(n) for n in pending]
    seen, kept = set(), []
    for a in out:
        if a.get("number") and (a["number"], a["code"]) not in seen:
            seen.add((a["number"], a["code"]))
            kept.append(a)
    return kept or [parse_article(flat)]


def by_numbers_reply(raw: Any, sents: Sequence[Dict[str, Any]], text: str) -> Any:
    """The reply's ids read as each field's grounding (Cited) where the quote stood -- «perche» of cliente / ruolo /
    rito / stadio, «frase» of each charge and of the istituto, «frasi» of each party, each quesito itself -- so verify
    reads ids, never a quote."""
    if not isinstance(raw, dict):
        return raw
    cite = lambda v: Cited(v, sents, text)       # noqa: E731
    out = dict(raw)
    for field in ("cliente", "ruolo", "rito", "stadio"):
        v = _get(raw, field)
        if isinstance(v, dict):
            out[field] = {**{k: x for k, x in v.items() if k not in ("perché", "why")}, "perche": cite(v.get("frasi"))}
        elif field == "cliente" and isinstance(v, str) and not _blank(v):
            out[field] = {"nome": v, "perche": cite(None)}
    parti = _get(raw, "parti")
    if isinstance(parti, list):
        out["parti"] = [{**p, "frasi": cite(p.get("frasi"))} if isinstance(p, dict) else
                        {"nome": p, "frasi": cite(None)} if isinstance(p, str) else p for p in parti]
    for key in ("addebito_o_domanda", "addebito/domanda", "addebito", "domanda"):
        v = raw.get(key)
        if isinstance(v, (list, dict)):
            items = [{**{k: x for k, x in it.items() if k not in ("perche", "perché")}, "frase": cite(it.get("frasi"))}
                     if isinstance(it, dict) else it for it in (v if isinstance(v, list) else [v])]
            out[key] = items if isinstance(v, list) else items[0]
    ist = _get(raw, "istituto")
    if isinstance(ist, dict):
        out["istituto"] = {**{k: x for k, x in ist.items() if k not in ("perche", "perché")}, "frase": cite(ist.get("frasi"))}
    elif isinstance(ist, str) and not _blank(ist):
        out["istituto"] = {"testo": ist, "frase": cite(None)}
    q = _get(raw, "quesiti")
    if isinstance(q, (list, dict, str)) and not _blank(q):
        out["quesiti"] = [cite(x.get("frasi")) if isinstance(x, dict) else cite(x)
                          for x in (q if isinstance(q, list) else [q])]
    return out


def _verify_one_addebito_numbers(rep: "_Report", raw: Dict[str, Any], rito: str) -> Optional[Dict[str, Any]]:
    """79.19.40.40 (FRAME_BY_NUMBERS): one charge / claim by its ids -- verified when they exist; every article number
    of its «articolo» among its sentences' numbers (chunk_numbers), else unverified; one entry per article (a list); a
    bare number takes the code its sentences (else the text) cite it with; in a penal rito a penal provision; its
    descrizione as given (the ids are the evidence); «articolo_dai_fatti» as before (disputed, or the hypothesis)."""
    frase = _get(raw, "frase")
    ok, quoted, reason = rep.cited("addebito_o_domanda", frase)
    if not ok:
        rep.fail("addebito_o_domanda", reason, raw)
        return None
    have = chunk_numbers(frase.chunk)
    base = {"articolo": None, "numero": "", "codice": "", "descrizione": _flat(_get(raw, "descrizione", "description")),
            "frase": _flat(frase), "citazione": quoted, "frasi": list(frase.ids)}
    entries: List[Dict[str, Any]] = []
    article_raw = _get(raw, "articolo", "article")
    if not _blank(article_raw):
        arts = [a for a in value_articles(article_raw) if a.get("number")]
        if not arts:
            rep.fail("addebito_o_domanda.articolo", f"articolo illeggibile: {_flat(article_raw)[:40]!r}", raw)
        missing = [a["number"] for a in arts if _digits(a["number"]) not in have]
        if missing:
            rep.fail("addebito_o_domanda", f"numero non nelle frasi citate ({', '.join(frase.ids)}): "
                                           f"{', '.join(missing)}", raw, numbers_ok=False)
            return None
        for a in arts:
            if not a["code"]:
                a = _cited_code(frase.chunk, a["number"]) or a
            got = _parse_charge_article(rep, _article_text(a), rito, "articolo", raw)
            if got is not None and not any(e["numero"] == got["number"] and e["codice"] == got["code"]
                                           for e in entries):
                entries.append({**base, "articolo": _article_text(got), "numero": got["number"],
                                "codice": got["code"]})
    if not entries:
        entries = [dict(base)]
    first = entries[0]
    facts_raw = _get(raw, "articolo_dai_fatti", "articolo_fatti", "article_from_facts")
    facts = _parse_charge_article(rep, facts_raw, rito, "articolo_fatti", raw) if not _blank(facts_raw) else None
    if facts and first["articolo"] and facts["number"] == first["numero"] and facts["code"] in (first["codice"], ""):
        facts = None
    if facts and not first["articolo"]:
        first.update({"ipotesi": _article_text(facts), "da_fatti": True})
        _log("frame_article_hypothesis", {"ipotesi": first["ipotesi"], "frase": first["frase"][:160]})
    elif facts:
        first.update({"articolo_fatti": _article_text(facts), "disputed": True})
        rep.counters["frame_article_disputed"] = int(rep.counters.get("frame_article_disputed") or 0) + 1
        _log("frame_article_disputed", {"articolo": first["articolo"], "articolo_fatti": first["articolo_fatti"],
                                        "frase": first["frase"][:160]})
    return {**first, "_more": entries} if len(entries) > 1 else first


def _verify_quesiti_numbers(rep: "_Report", raw: Any) -> None:
    """79.19.40.40 (FRAME_BY_NUMBERS): each quesito the text of the sentences its ids name, once, in the text's order."""
    kept: List[Tuple[int, str]] = []
    for item in raw if isinstance(raw, list) else [raw]:
        ok, quoted, reason = rep.cited("quesiti", item)
        if not ok:
            rep.fail("quesiti", reason, item)
            continue
        q = " ".join(quoted)
        if q and not any(q == k[1] for k in kept):
            kept.append((int(item.ids[0][1:]), q))
    rep.frame["quesiti"] = [q for _, q in sorted(kept)]
    if not kept and "quesiti" not in rep.unverified:
        rep.empty.append("quesiti")


def build_numbers_messages(sents: Sequence[Dict[str, Any]]) -> List[Any]:
    """[system, human]: the by-numbers prompt, the text as its numbered sentences."""
    from langchain_core.messages import HumanMessage, SystemMessage
    numbered = "\n".join(f"{s['id']} {s['text']}" for s in sents)
    from . import client_stance         # 79.19.40.74 (5, CLIENT_STANCE): one more key ("" off)
    return [SystemMessage(content=NUMBERS_SYSTEM + client_stance.prompt_addition(True)),
            HumanMessage(content=f"TESTO DELLA RICHIESTA (frasi numerate):\n{numbered}")]


def _field_keys(field: str) -> Tuple[str, ...]:
    return ("addebito_o_domanda", "addebito/domanda", "addebito", "domanda") if field == "addebito_o_domanda" \
        else (field,)


def reask_fields(messages: List[Any], raw: Dict[str, Any], asked: Dict[str, str], sents: Sequence[Dict[str, Any]],
                 call: Optional[Callable[[List[Any], Dict[str, Any]], str]], deadline: float,
                 kwargs: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.40 (FRAME_BY_NUMBERS), 79.19.40.43 (part 1): the fields asked again once, by name, each with why (asked:
    an id missing or not among the sentences, a field a cut reply never gave, an empty field the text plainly holds)
    -- the same call (its messages, the reply, NUMBERS_REASK; the frame's kwargs and deadline); (the first reply with
    those fields taken from the second -- only those --, or None when nothing came back; the log). A second reply cut
    keeps its complete fields too."""
    from langchain_core.messages import AIMessage, HumanMessage
    fields = [f for f in REPLY_ORDER if f in asked] + [f for f in asked if f not in REPLY_ORDER]
    log: Dict[str, Any] = {"fields": fields, "faults": [{"field": f, "why": asked[f]} for f in fields]}
    note = NUMBERS_REASK.format(fields=", ".join(fields), lines="\n".join(f"- {f}: {asked[f]}" for f in fields),
                                first=sents[0]["id"] if sents else "S1", last=sents[-1]["id"] if sents else "S1")
    asked_msgs = list(messages) + [AIMessage(content=json.dumps(raw, ensure_ascii=False)), HumanMessage(content=note)]
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="case_frame_ids")
    t0 = time.time()
    try:
        reply = pool.submit(contextvars.copy_context().run, call or _default_call, asked_msgs,
                            kwargs or request_kwargs()).result(timeout=deadline)
        got, cut = numbers_reply_of(reply)
        if cut:
            log["cut"] = True
    except Exception as exc:        # noqa: BLE001 -- not back, not readable: the first reading
        log["error"] = f"{type(exc).__name__}: {exc}"[:200]
        got = None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    log["seconds"] = round(time.time() - t0, 3)
    if not isinstance(got, dict):
        return None, log
    out = dict(raw)
    for field in fields:
        second = next((got[k] for k in _field_keys(field) if k in got), None)
        if second is None:
            continue
        for key in _field_keys(field):
            out.pop(key, None)
        out[_field_keys(field)[0]] = second
    return out, log


def _numbers_logged(raw_cited: Any, result: Dict[str, Any]) -> None:
    """frame_by_numbers, one line per field: {field, ids (as the reply gave them), verified, why}."""
    def ids_in(v: Any) -> List[str]:
        if isinstance(v, Cited):
            return list(v.asked)
        if isinstance(v, dict):
            return [i for x in v.values() for i in ids_in(x)]
        if isinstance(v, list):
            return [i for x in v for i in ids_in(x)]
        return []
    raw = raw_cited if isinstance(raw_cited, dict) else {}
    for field in FIELDS:
        v = next((raw[k] for k in _field_keys(field) if k in raw), None)
        verified = field in (result.get("verified") or [])
        why = "; ".join(result.get("unverified", {}).get(field) or []) or ("" if verified else "vuoto")
        _log(NUMBERS_EVENT, {"field": field, "ids": list(dict.fromkeys(ids_in(v))), "verified": verified,
                             "why": why[:300]})


def reask_wanted(raw: Dict[str, Any], result: Dict[str, Any], cut: bool, text: str, rito_hint: str = ""
                 ) -> Dict[str, str]:
    """79.19.40.43 (part 1): {field: why} to ask again once, in the reply's order -- an id fault (79.19.40.40), a field
    a cut reply never gave (REASK_WHY «cut»), an empty field the text plainly holds (plainly_held; REASK_WHY «empty»).
    Never a verified field."""
    done = set(result.get("verified") or [])
    out: Dict[str, str] = {}
    for f in result.get("id_faults") or []:
        out.setdefault(f["field"], f["why"])
    for field in REPLY_ORDER:
        if field in done or field in out:
            continue
        if cut and not any(k in raw for k in _field_keys(field)):
            out[field] = REASK_WHY["cut"]
        elif field in (result.get("empty") or []) and plainly_held(field, text, rito_hint):
            out[field] = REASK_WHY["empty"]
    return {f: out[f] for f in [x for x in REPLY_ORDER if x in out] + [x for x in out if x not in REPLY_ORDER]}


def read(text: str, call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
         rito_hint: str = "", fallback: Optional[Dict[str, Any]] = None, case_text: str = "") -> Dict[str, Any]:
    """The step: the call (within «deadline_s»; v79.19.15: one retry, «deadline_total_s» in all), then verify. A failed
    call, a reply that is no JSON object: every field empty and to the fallback (frame_failed), logged; a call not back
    in time: frame_timeout, the fallback field by field (RULE_FIELDS from fallback, verified on the text: from_rules);
    v79.19.16 (item 1): a reply with no quesito verified takes the fallback's (rules_quesiti: from_rules); never
    raises. 79.19.40.40 (FRAME_BY_NUMBERS): the text as numbered sentences (numbered_sentences; case_text: the case
    as the fit reads it, for its ids), the reply's ids its grounding (by_numbers_reply, verify's numbers), an id
    missing or not among them asked again once (reask_fields); logged frame_by_numbers. 79.19.40.43 (part 1): the
    budget by the sentences (numbers_budget), a cut reply's complete fields kept (numbers_reply_of), the missing,
    faulty and plainly held empty fields asked again once by name (reask_wanted); logged frame_call."""
    t0 = time.time()
    status, error, raw, attempts = OK, "", None, 0
    sents: Optional[List[Dict[str, Any]]] = None
    cut = str(text or "")[:int(config().get("max_text_chars") or 40000)]
    counters_extra = {"frame_retried": 0, "frame_timeout": 0}
    reply_cut = False
    cfg = config()
    deadline = float(cfg.get("deadline_s") or 15)
    total = max(deadline, float(cfg.get("deadline_total_s") or 2 * deadline))
    kwargs = request_kwargs()           # the frame's own call format, the switch on or off
    if not str(text or "").strip():
        status = NO_TEXT
    else:
        retries = int(cfg.get("retries", 1) or 0)
        from . import channel_guard, reading_store
        # each reading (READ_MERGE_N) its two calls at once
        pool = ThreadPoolExecutor(max_workers=(2 + 2 * retries) * reading_store.merge_n(), thread_name_prefix="case_frame")
        if numbers_on():
            sents = numbered_sentences(cut, case_text)
            # 79.19.40.43 (part 1): the deadline and the reply's allowance grow with the sentences (numbers_budget)
            deadline, total, _ = numbers_budget(len(sents))
            kwargs = numbers_kwargs(len(sents))
        messages = build_numbers_messages(sents) if sents is not None else build_messages(text)
        tried = {"n": 0}

        def submit() -> Any:
            tried["n"] += 1
            return pool.submit(contextvars.copy_context().run, call or _default_call, messages, kwargs)

        def retried(why: str) -> None:
            logger.info("case_frame: %s after %s s, asked once more (%s s in all)", why, deadline, total)
            counters_extra["frame_retried"] = 1

        def asked() -> Any:
            # 79.19.40.18 (part 1): the first call waited for; not back by «deadline» (or failed), asked once more, and
            # the reply chosen by a fixed rule -- the first call's when it is back by «total», else the second's --
            # never by which comes back first (channel_guard.waited)
            if not retries:                     # «retries» 0: the one call, within «deadline»
                from concurrent.futures import wait
                only = submit()
                wait([only], timeout=deadline)
                if not only.done():
                    raise _Timeout()
                return only.result()
            return channel_guard.waited("case_frame", submit, deadline, total, on_retry=retried)[0]
        try:
            # 79.19.40.18 (part 2): a stored reading of the same case for this build answers without a call
            reply = reading_store.through("case_frame", reading_store.inputs_of(messages), asked,
                                          prompt=reading_store.prompt_of(messages))   # 79.19.40.22: hashed
            attempts = tried["n"]
            if sents is not None:           # 79.19.40.43 (part 1): a cut reply keeps its complete fields
                raw, reply_cut = numbers_reply_of(reply)
            else:
                raw = parse_reply(reply)
        except _Timeout:
            attempts = tried["n"]
            status, error = TIMEOUT, f"oltre {deadline} s (1 chiamata)"
            channel_guard.missing("case_frame", error)
        except channel_guard.Missing as exc:
            attempts = tried["n"]
            if exc.timeout:
                status, error = TIMEOUT, f"oltre {total if attempts > 1 else deadline} s ({attempts} chiamate)"
            else:
                status, error = FAILED, (channel_guard.why(exc.error) if exc.error else exc.reason)[:300]
        except ValueError as exc:
            attempts = tried["n"]
            status, error = MALFORMED, str(exc)[:300]
            channel_guard.missing("case_frame", f"risposta non leggibile: {error}")
        except Exception as exc:    # noqa: BLE001 -- every field falls back
            attempts = tried["n"]
            status, error = FAILED, f"{type(exc).__name__}: {exc}"[:300]
            channel_guard.missing("case_frame", error)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    from_rules: List[str] = []
    reask_log: Optional[Dict[str, Any]] = None
    call_log: Dict[str, Any] = {"kept": [], "reasked": []}
    first_raw = raw                     # 79.19.40.74 (5, CLIENT_STANCE): the first reply holds the stance
    if status == OK and sents is not None:
        cited = by_numbers_reply(raw, sents, cut)
        result = verify(cited, text, rito_hint, numbers=sents)
        # an id missing or not among the sentences, a field a cut reply never gave (79.19.40.43), an empty field the
        # text plainly holds (79.19.40.43): asked again once, by name
        asked = reask_wanted(raw, result, reply_cut, text, rito_hint)
        call_log["kept"] = [f for f in REPLY_ORDER if any(k in raw for k in _field_keys(f))] if reply_cut else []
        call_log["reasked"] = list(asked)
        if asked:
            again, ids_log = reask_fields(messages, raw, asked, sents, call, deadline, kwargs)
            if again is not None:
                cited_again = by_numbers_reply(again, sents, cut)
                second = verify(cited_again, text, rito_hint, numbers=sents)
                ids_log["verified_before"], ids_log["verified_after"] = result["verified"], second["verified"]
                ids_log["kept"] = len(second["verified"]) >= len(result["verified"])
                if ids_log["kept"]:
                    raw, cited, result = again, cited_again, second
            _log(NUMBERS_REASK_EVENT, ids_log)
        _numbers_logged(cited, result)
        if rules_quesiti(result, text, (fallback or {}).get("quesiti")):
            from_rules = ["quesiti"]
    elif status == OK:
        result = verify(raw, text, rito_hint)
        # 79.19.40.39.1 (part 3): a description where a quote was asked -- asked again once by sentence id
        if described_quotes(raw, text):
            again, reask_log = reask_by_sentence(raw, text, call, float(config().get("deadline_s") or 15))
            if again is not None:
                second = verify(again, text, rito_hint)
                reask_log["verified_before"], reask_log["verified_after"] = result["verified"], second["verified"]
                if len(second["verified"]) >= len(result["verified"]):
                    raw, result = again, second
            _log(QUOTE_REASK_EVENT, reask_log)
        if rules_quesiti(result, text, (fallback or {}).get("quesiti")):      # v79.19.16 (item 1): no model quesito
            from_rules = ["quesiti"]                                            # verified -- the rules'
    else:
        rules = {f: (fallback or {}).get(f) for f in RULE_FIELDS if (fallback or {}).get(f)} if status == TIMEOUT \
            else {}
        result = verify(rules if rules else None, text, rito_hint)     # the rules' quesiti: their own check
        from_rules = [f for f in rules if f in result["verified"]]
        result["counters"]["frame_failed"] = int(status != NO_TEXT)
        if status == TIMEOUT:
            counters_extra["frame_timeout"] = 1
            _log("frame_timeout", {"seconds": round(time.time() - t0, 3), "attempts": attempts, "error": error,
                                   "from_rules": from_rules})
        if status != NO_TEXT:
            logger.warning("case_frame: %s: %s (%s)", status, error,
                           f"from the rules: {', '.join(from_rules)}; every other field to the fallback" if from_rules
                           else "every field to the fallback")
    from . import client_stance         # 79.19.40.74 (5, CLIENT_STANCE): the stance, verified on the text
    if status == OK and client_stance.enabled():
        stance_raw = raw if isinstance(raw, dict) and client_stance.FIELD in raw else first_raw
        client_stance.on_read(result, stance_raw, cut if sents is not None else text, sents)
    seconds = round(time.time() - t0, 3)
    if sents is not None:               # 79.19.40.43 (part 1): the call's size, its budget, what a cut kept
        _log(FRAME_CALL_EVENT, {"sentences": len(sents), "deadline": deadline, "total": total,
                                "allowance": kwargs.get("max_tokens"), "seconds": seconds, "status": status,
                                "cut": reply_cut, "kept": call_log["kept"], "reasked": call_log["reasked"]})
    result["counters"].update(counters_extra)
    result["counters"]["frame_seconds"] = seconds
    result.update({"status": status, "error": error, "seconds": seconds, "prompt_hash": prompt_hash(),
                   "attempts": attempts, "from_rules": from_rules})
    _log("case_frame_read", {"prompt_hash": result["prompt_hash"], "status": status, "error": error,
                             "seconds": seconds, "attempts": attempts, "verified": result["verified"],
                             "from_rules": from_rules, "fallback": result["fallback"], "counters": result["counters"]})
    return result


# --- what the pipeline reads (build B) --------------------------------------------------------------------------------

def _frame(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    return result.get("frame") if isinstance(result.get("frame"), dict) else result


def fallback_fields(result: Optional[Dict[str, Any]]) -> List[str]:
    """The fields the rules fill: those the frame leaves empty or that failed verification (every one with no frame)."""
    if not isinstance(result, dict) or not isinstance(result.get("frame"), dict):
        return list(FIELDS)
    frame = result["frame"]
    return [f for f in FIELDS if not frame.get(f)]


def count_fallback(counters: Dict[str, Any], field: str) -> None:
    """A rule filled the field the frame left to it: frame_fallback.<field> += 1 (build B, where the rule runs)."""
    if field in FIELDS:
        key = f"frame_fallback.{field}"
        counters[key] = int(counters.get(key) or 0) + 1


def role_unknown(result: Optional[Dict[str, Any]]) -> bool:
    """The frame's verified role is «sconosciuto»: the honesty line prints and neither side's wording is used."""
    role = _frame(result).get("ruolo") or {}
    return bool(role) and role.get("valore") == (config().get("unknown") or "sconosciuto")


def intake_view(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The verified frame in intake's words -- {client, role, rito, stage, charge: {articolo, numero, codice,
    descrizione, frase}, institution, questions, sub_questions, role_unknown}; None (questions: []) where the rules
    decide. v79.19.16 (item 1): sub_questions {question: [pieces]}."""
    f = _frame(result)
    pick = lambda k: (f.get(k) or {}).get("intake")
    return {"client": (f.get("cliente") or {}).get("nome"), "role": pick("ruolo"), "rito": pick("rito"),
            "stage": pick("stadio"), "charge": dict(f["addebito_o_domanda"]) if f.get("addebito_o_domanda") else None,
            "institution": (f.get("istituto") or {}).get("testo"), "questions": list(f.get("quesiti") or []),
            "sub_questions": sub_questions(result),          # v79.19.16 (item 1): a quesito's pieces
            "role_unknown": role_unknown(result)}


def fit_context(result: Optional[Dict[str, Any]]) -> str:
    """The verified frame as the 79.13 applicability judgment's context (labelled «solo contesto»); "" when there is
    no verified field to give."""
    f = _frame(result)
    labels = config().get("fit_context") or {}
    lines = []
    if f.get("cliente"):
        lines.append(f"{labels.get('cliente', 'Cliente')}: {f['cliente']['nome']}")
    for k in ("ruolo", "rito", "stadio"):
        if f.get(k):
            lines.append(f"{labels.get(k, k)}: {f[k]['valore']}")
    if f.get("addebito_o_domanda"):
        a = f["addebito_o_domanda"]
        what = "; ".join(x for x in (a.get("articolo") or "", a.get("descrizione") or "") if x) or a.get("frase")
        lines.append(f"{labels.get('addebito_o_domanda', 'Addebito o domanda')}: {what}")
    if f.get("istituto"):
        lines.append(f"{labels.get('istituto', 'Istituto')}: {f['istituto']['testo']}")
    if not lines:
        return ""
    return "\n".join([labels.get("title", "QUADRO DEL CASO:")] + lines)


def printable(result: Optional[Dict[str, Any]]) -> List[str]:
    """The frame as the nightly prints it, one line per field (verified value, else «—» with why it fell back)."""
    f = _frame(result)
    unverified = (result or {}).get("unverified") or {}
    out = []
    for k in FIELDS:
        v = f.get(k)
        if k == "parti":
            shown = "; ".join(f"{p['nome']} ({p['lato']}" + (f", {p['ruolo_nel_fatto']}" if p.get("ruolo_nel_fatto")
                                                                  else "") + ")" for p in v or [])
        elif k == "cliente":
            shown = f"{v['nome']} — {v['perche']}" if v else ""
        elif k in VALUE_FIELDS:
            shown = f"{v['valore']} (intake {v['intake']}) — {v['perche']}" if v else ""
        elif k == "addebito_o_domanda":
            shown = (f"{v.get('articolo') or 'articolo —'}; {v.get('descrizione') or '—'} — {v['frase']}") if v else ""
        elif k == "istituto":
            shown = f"{v['testo']} — {v['frase']}" if v else ""
        else:
            shown = " | ".join(v or [])
        why = "; ".join(unverified.get(k) or [])
        out.append(f"{k}: {shown or '—'}" + (f" [scartato: {why}]" if why else ""))
    return out


# --- the binding (build B): the verified frame, the single source of its fields for the whole pipeline -----------------

FRAME_HOW = "frame"             # intake's confidence for a field the frame decided (beside rule | model | default)
NO_CLIENT_HOW = "nessuno (quadro del caso)"     # state["client"]["how"]: the frame leaves no client to assume
BOUND_FIELDS = ("cliente", "ruolo", "rito", "stadio", "addebito_o_domanda", "istituto", "quesiti")
AUDIT_COUNTERS = ("frame_conflict", "frame_conflict_attempts", "role_flip", "charge_rito_mismatch")


def held(holder: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The request's frame the holder carries -- v79.19.0 (item 2): the settled one first (state["frame"]: the read's
    result with the corrections applied, written once by settle -- every later step reads it and nothing else), else
    the read's result (state["case_frame"], else its intake's, or an intake result's «case_frame») -- with CASE_FRAME
    on; None otherwise (the flag off: nothing binds)."""
    if not isinstance(holder, dict) or not enabled():
        return None
    settled = holder.get("frame")
    if isinstance(settled, dict) and settled.get(SETTLED) and isinstance(settled.get("frame"), dict):
        return settled
    for got in (holder.get("case_frame"), (holder.get("intake") or {}).get("case_frame")
                if isinstance(holder.get("intake"), dict) else None):
        if isinstance(got, dict) and isinstance(got.get("frame"), dict):
            return got
    return None


# --- v79.19.0 (item 2): one source of truth -- state["frame"], the corrected frame written once ------------------------
# After the frame's read (verify: its own corrections, «corrections») and the correction passes the pipeline applies
# (the rules' finer role word -- intake._refine_frame_role --, a penal posture refusing a non-penal charge --
# settle_posture --, the applicability judgment settling a disputed article -- apply_fit), the corrected values are in
# state["frame"] (settle: a copy of the read's result, SETTLED); held returns it first, so every consumer (bound,
# charge_label, intake_view, the line choice, the decomposition, the rites, the procedibilità, §8, the writer) reads
# the same values. Each correction: {field, old, new, why, step}, logged frame_correction, counted
# frame_corrections_applied (audit).

def settle(holder: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """state["frame"] from state["case_frame"] (the read's result): a deep copy, SETTLED, its corrections those of the
    reading plus the role refinement intake recorded («refined_from»); each charge / claim gets its records' label
    («label», charge_label). Idempotent: an already settled frame is returned as it is. None with no frame."""
    import copy
    if not isinstance(holder, dict) or not enabled():
        return None
    have = holder.get("frame")
    if isinstance(have, dict) and have.get(SETTLED) and isinstance(have.get("frame"), dict):
        return have
    got = holder.get("case_frame")
    if not isinstance(got, dict) or not isinstance(got.get("frame"), dict):
        return None
    out = copy.deepcopy(got)
    out[SETTLED] = True
    out["corrections"] = list(got.get("corrections") or [])
    f = out["frame"]
    role = f.get("ruolo") or {}
    if role.get("refined_from") and role.get("refined_from") != role.get("intake"):
        _settle_correction(out, "ruolo.intake", role["refined_from"], role["intake"],
                           "la parola più precisa delle regole per lo stesso lato", "intake")
    for a in _addebiti(f):
        a["label"] = charge_label({"frame": {"addebito_o_domanda": a}}) if a.get("articolo") else ""
        if a.get("articolo_fatti"):
            got_f = _ap_label(a["articolo_fatti"])
            a["label_fatti"] = got_f
        if a.get("ipotesi"):            # v79.19.1 (item 1): the facts' hypothesis, a fit candidate
            a["label_ipotesi"] = _ap_label(a["ipotesi"])
    holder["frame"] = out
    _log("frame_settled", {"corrections": out["corrections"], "addebiti": [a.get("label") for a in _addebiti(f)],
                           "disputed": [a.get("label_fatti") for a in _addebiti(f) if a.get("disputed")]})
    return out


def _ap_label(articolo: Any) -> str:
    from . import posture
    got = posture.sentence_articles(f"art. {_flat(articolo)}")
    return got[0] if got else ""


def _addebiti(f: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The frame's charges / claims in order (v79.19.0 item 3: «addebiti», else the one «addebito_o_domanda»)."""
    many = f.get("addebiti")
    if isinstance(many, list) and many:
        return [a for a in many if isinstance(a, dict)]
    one = f.get("addebito_o_domanda")
    return [one] if isinstance(one, dict) else []


def _settle_correction(out: Dict[str, Any], field: str, old: Any, new: Any, why: str, step: str) -> Dict[str, Any]:
    entry = {"field": field, "old": _flat(old)[:200], "new": _flat(new)[:200], "why": why, "step": step}
    out.setdefault("corrections", []).append(entry)
    counters = out.setdefault("counters", {})
    counters["frame_corrections_applied"] = int(counters.get("frame_corrections_applied") or 0) + 1
    logger.info("case_frame: %s corrected %r -> %r (%s, %s)", field, entry["old"], entry["new"], why, step)
    _log(CORRECTION_EVENT, entry)
    return entry


def settle_posture(holder: Dict[str, Any], posture: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The posture's correction pass, once: in a penal posture a charge whose article is no penal provision loses its
    article (the frame had no rito to check it against; charge_rito_dropped, holder «frame_charge_refused» for the
    audit) -- a correction old -> "". The corrections made."""
    out = settle(holder)
    if out is None or out.get("posture_checked"):
        return []
    out["posture_checked"] = True
    made = []
    if not _penal_posture(posture if posture is not None else holder.get("posture")):
        return made
    for a in _addebiti(out["frame"]):
        for key, label_key in (("articolo", "label"), ("articolo_fatti", "label_fatti"), ("ipotesi", "label_ipotesi")):
            label = a.get(label_key) or ""
            if label and not is_penal(parse_article(label)):
                made.append(_settle_correction(out, f"addebito_o_domanda.{key}", label, "",
                                               "in una posizione penale non è una norma penale", "posture"))
                a[f"refused_{key}"] = label
                a[key], a[label_key] = None, ""
                if key == "ipotesi":            # v79.19.1 (item 1): a non-penal hypothesis in a penal posture: dropped
                    a["ipotesi_resolved"] = "scartata"
                    counters = out.setdefault("counters", {})
                    counters["frame_hypothesis_dropped"] = int(counters.get("frame_hypothesis_dropped") or 0) + 1
                elif key == "articolo":
                    a["numero"], a["codice"] = "", ""
                    if holder.get("frame_charge_refused") != label:     # the audit counts it charge_rito_dropped
                        holder["frame_charge_refused"] = label
                    _log("charge_rito_dropped", {"articolo": label, "rito": "penale (posture)", "where": "settle"})
                else:
                    a.pop("disputed", None)
    return made


def apply_fit(holder: Dict[str, Any], judgments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v79.19.0 (item 5): the applicability judgment settles a disputed article, once -- the text's article judged «no»
    (verified) and the facts' one «si» or «dipende»: the facts' article is the charge (a correction old -> new, why
    the judgment); the text's article judged «si» / «dipende»: it stands, the facts' one stays an alternative
    (alternative_charges). Neither verified: nothing changes (the text's article stands, logged). v79.19.8 (item 4,
    row 100): a hypothesis (no article in the text) the fit confirms stays a candidate line -- never the charge. The
    corrections made."""
    out = settle(holder)
    if out is None or out.get("fit_checked"):
        return []
    out["fit_checked"] = True
    verdict: Dict[str, str] = {}
    for j in judgments or []:
        if isinstance(j, dict) and j.get("verified") and j.get("article") and j.get("fit"):
            verdict[_norm(j["article"])] = str(j["fit"])
    made = []
    for a in _addebiti(out["frame"]):
        if not a.get("disputed") or not a.get("label_fatti"):
            continue
        text_v, facts_v = verdict.get(_norm(a.get("label") or "")), verdict.get(_norm(a["label_fatti"]))
        if text_v == "no" and facts_v in ("si", "dipende"):
            made.append(_settle_correction(out, "addebito_o_domanda.articolo", a.get("label"), a["label_fatti"],
                                           f"giudizio di applicabilità: l'articolo citato nel testo non governa i "
                                           f"fatti («no»), quello letto dai fatti «{facts_v}»", "fit"))
            a["disputed_resolved"] = "fatti"
            a["articolo_testo"], a["label_testo"] = a.get("articolo"), a.get("label")
            a["articolo"], a["label"] = a["articolo_fatti"], a["label_fatti"]
            parsed = parse_article(a["articolo"])
            a["numero"], a["codice"] = parsed["number"], parsed["code"]
        else:
            a["disputed_resolved"] = "testo"
            _log("frame_article_disputed_kept", {"articolo": a.get("label"), "articolo_fatti": a["label_fatti"],
                                                 "fit_testo": text_v, "fit_fatti": facts_v})
    # v79.19.1 (item 1): a hypothesis (an article read from the facts, none named by the text) is confirmed only on a
    # verified «si» / «dipende»; anything else -- «no», unverified, not judged -- drops it (frame_hypothesis_dropped):
    # never the charge from memory. v79.19.8 (item 4, row 100): a hypothesis the fit alone confirms is a CANDIDATE
    # line, not the settled charge -- «ipotesi_resolved» confermata, «articolo» stays null (no correction, choose_charge
    # reads the other sources), it stays among alternative_charges; logged frame_hypothesis_confirmed {article, as:
    # candidate}. A hypothesis confirmed by the text (user_article / rubrica_match) never passes here: the text's
    # article is the charge already.
    counters = out.setdefault("counters", {})
    for a in _addebiti(out["frame"]):
        if not a.get("ipotesi") or not a.get("label_ipotesi") or a.get("ipotesi_resolved"):
            continue
        hyp_v = verdict.get(_norm(a["label_ipotesi"]))
        if hyp_v in ("si", "dipende"):
            a["ipotesi_resolved"] = "confermata"
            a["ipotesi_fit"] = hyp_v
            counters["frame_hypothesis_confirmed"] = int(counters.get("frame_hypothesis_confirmed") or 0) + 1
            _log("frame_hypothesis_confirmed", {"article": a["label_ipotesi"], "as": "candidate", "fit": hyp_v,
                                                "frase": str(a.get("frase") or "")[:160]})
        else:
            a["ipotesi_resolved"] = "scartata"
            counters["frame_hypothesis_dropped"] = int(counters.get("frame_hypothesis_dropped") or 0) + 1
            _log("frame_hypothesis_dropped", {"ipotesi": a.get("label_ipotesi"), "fit": hyp_v,
                                              "frase": str(a.get("frase") or "")[:160]})
    return made


def _norm(label: Any) -> str:
    try:
        return _es().norm_label(str(label or ""))
    except Exception:           # noqa: BLE001
        return " ".join(str(label or "").lower().split())


def charges(holder: Optional[Dict[str, Any]]) -> List[str]:
    """v79.19.0 (item 3): the frame's charge / claim labels in order (the first the principale line's), "" entries
    out; [] with no frame or no article."""
    got = held(holder)
    if got is None:
        return []
    out = []
    for a in _addebiti(got["frame"]):
        label = a.get("label") if "label" in a else (charge_label({"frame": {"addebito_o_domanda": a}})
                                                    if a.get("articolo") else "")
        if label and label not in out:
            out.append(label)
    return out


def request_texts(holder: Optional[Dict[str, Any]]) -> List[str]:
    """79.19.40.44 (part 5b): the sentences the frame marks as the request -- its quesiti (each the request's own
    sentences, by numbers its cited sentences), each cut into its sentences; [] with no frame."""
    got = held(holder)
    if got is None:
        return []
    out: List[str] = []
    for q in got["frame"].get("quesiti") or []:
        for piece in re.split(r"(?<=[.?!])\s+|\s+\|\s+|\n+", _flat(q)):
            if piece.strip() and piece.strip() not in out:
                out.append(piece.strip())
    return out


def alternative_charges(holder: Optional[Dict[str, Any]]) -> List[str]:
    """v79.19.0 (items 3, 5): the labels that become alternative lines -- the charges after the first, and a disputed
    article not chosen as the charge (the facts' one while the text's stands, the text's once the judgment chose the
    facts')."""
    got = held(holder)
    if got is None:
        return []
    out: List[str] = []
    first = charges(holder)[:1]
    for n, a in enumerate(_addebiti(got["frame"])):
        label = a.get("label") or ""
        if n and label and label not in first and label not in out:
            out.append(label)
        other = a.get("label_testo") if a.get("disputed_resolved") == "fatti" else a.get("label_fatti")
        if a.get("disputed") and other and other not in first and other not in out:
            out.append(other)
        hyp = a.get("label_ipotesi") or ""          # v79.19.1 (item 1): the facts' hypothesis, a fit candidate until
        # the judgment decides; v79.19.8 (item 4): confirmed by the fit, it stays a candidate line (never the charge)
        if hyp and a.get("ipotesi_resolved") in (None, "", "confermata") and hyp not in first and hyp not in out:
            out.append(hyp)
    return out


def drop_hypothesis(holder: Optional[Dict[str, Any]], label: str, reason: str, rule: str = "") -> bool:
    """v79.19.4 (rule 3): a candidate read from the facts (the frame's hypothesis, a first-read hypothesis, the frame's
    own charge) failed the decomposition (reason: unread | undecomposed) -- dropped, never a reason for the method to
    step aside: the frame's matching hypothesis «scartata», the counter frame_hypothesis_dropped, the event
    frame_hypothesis_dropped {ipotesi, reason, rule}. True when the frame held it as a hypothesis."""
    got = held(holder)
    marked = False
    if got is not None:
        for a in _addebiti(got["frame"]):
            if a.get("ipotesi") and _norm(a.get("label_ipotesi")) == _norm(label) and not a.get("ipotesi_resolved"):
                a["ipotesi_resolved"] = "scartata"
                marked = True
        counters = got.setdefault("counters", {})
        counters["frame_hypothesis_dropped"] = int(counters.get("frame_hypothesis_dropped") or 0) + 1
    _log("frame_hypothesis_dropped", {"ipotesi": label, "reason": reason, "rule": rule, "fit": None,
                                      "frame_hypothesis": marked})
    return marked


def hypotheses(holder: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """v79.19.1 (item 1): the frame's articles read from the facts alone -- [{label, stato: aperta | confermata |
    scartata}]; [] with no frame or none."""
    got = held(holder)
    if got is None:
        return []
    return [{"label": a.get("label_ipotesi") or _ap_label(a.get("ipotesi") or a.get("refused_ipotesi")),
             "stato": a.get("ipotesi_resolved") or "aperta"}
            for a in _addebiti(got["frame"]) if a.get("ipotesi") or a.get("refused_ipotesi")]


def disputed(holder: Optional[Dict[str, Any]]) -> bool:
    """v79.19.0 (item 5): the frame's charge carries a disputed article the judgment has not settled yet."""
    got = held(holder)
    if got is None:
        return False
    return any(a.get("disputed") and not a.get("disputed_resolved") for a in _addebiti(got["frame"]))


def role_deduced(holder: Optional[Dict[str, Any]]) -> bool:
    """v79.19.0 (item 4): the held frame's role was deduced from the facts, not stated."""
    got = held(holder)
    return got is not None and bool((got["frame"].get("ruolo") or {}).get(DEDUCED))


def corrections(holder: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    got = held(holder)
    return list((got or {}).get("corrections") or [])


def charge_label(result: Optional[Dict[str, Any]]) -> str:
    """The frame's charge article as the records label it («640 c.p.», «2634 c.c.», «73 d.P.R. 309/1990»); "" without
    one (no charge, or its article dropped)."""
    charge = _frame(result).get("addebito_o_domanda") or {}
    if not charge.get("articolo"):
        return ""
    from . import posture
    got = posture.sentence_articles(f"art. {charge['articolo']}")
    return got[0] if got else ""


def _penal_posture(posture: Optional[Dict[str, Any]]) -> bool:
    p = posture if isinstance(posture, dict) else {}
    return p.get("rito") in PENAL_RITI or p.get("intake_rito") in PENAL_RITI or p.get("family") == "penale"


def bound(holder: Optional[Dict[str, Any]], field: str, posture: Optional[Dict[str, Any]] = None) -> Any:
    """The frame's value of a field in the pipeline's words, None where the rules decide (no frame, the field empty or
    dropped): cliente -> the name; ruolo -> intake's role («sconosciuto» too: the honesty line); rito / stadio ->
    intake's value (a verified «sconosciuto» binds nothing: the text's silence, the rules read it); addebito_o_domanda
    -> the charge's label (None without an article; None too when the posture -- posture, else the holder's -- is
    penal and the article is no penal provision: the frame had no rito to check it against, the posture's decides --
    refused, logged charge_rito_dropped, the rules' charge fills it); istituto -> its words; quesiti -> the list."""
    if field == "ruolo":                # 79.19.40.59 (part 1, CLIENT_POSITION): the record's role, or none
        from . import client_position
        cp = client_position.role_side(holder)
        if cp is not None:
            return cp[0] or None
    got = held(holder)
    if got is None:
        return None
    f = got["frame"]
    view = intake_view(got)
    unknown = config().get("unknown") or "sconosciuto"
    if field == "cliente":
        return view["client"] or None
    if field == "ruolo":
        return view["role"] or None
    if field in ("rito", "stadio"):
        v = view["rito" if field == "rito" else "stage"]
        return v if v and v != unknown else None
    if field == "addebito_o_domanda":
        # v79.19.0 (item 2): the penal posture's refusal is a correction pass (settle_posture), applied once into the
        # settled frame -- the first read with a posture at hand applies it; an unsettled frame's read only refuses
        # (no side effect)
        if got.get(SETTLED) and not got.get("posture_checked") and (posture is not None or holder.get("posture")):
            settle_posture(holder, posture)
            got = held(holder) or got
        label = charge_label(got)
        if label and not got.get(SETTLED) and _penal_posture(posture if posture is not None
                                                             else holder.get("posture")) and \
                not is_penal(parse_article(label)):
            return None
        return label or None
    if field == "istituto":
        return view["institution"] or None
    if field == "quesiti":
        return list(f.get("quesiti") or []) or None
    return None


def same_value(field: str, a: Any, b: Any) -> bool:
    """Two values of a field agree: one party by its name's words (cliente), the same text (case and spaces aside)."""
    if field == "cliente":
        return same_party(a, b) or _fold(a) == _fold(b)
    if field == "quesiti":
        return [_fold(x) for x in a or []] == [_fold(x) for x in b or []]
    return _fold(a) == _fold(b)


def conflict(holder: Dict[str, Any], field: str, step: str, proposed: Any, value: Any) -> None:
    """A later step disagreeing with a frame field: logged (frame_conflict, with the step's name), kept once per field,
    step and value in holder["frame_conflicts"] -- the step loses."""
    entry = {"field": field, "step": step, "proposed": _flat(proposed)[:200], "frame": _flat(value)[:200]}
    seen = holder.setdefault("frame_conflicts", []) if isinstance(holder, dict) else []
    if entry in seen:
        return
    seen.append(entry)
    logger.info("case_frame: %s disagrees on %s (%r, the frame %r): the frame wins", step, field, entry["proposed"],
                entry["frame"])
    _log("frame_conflict", entry)


def defer(holder: Optional[Dict[str, Any]], field: str, step: str, proposed: Any,
          log_to: Optional[Dict[str, Any]] = None) -> Any:
    """A later step's value for a frame field: the frame's whenever it holds one -- a different, non-empty proposal is
    logged frame_conflict (the step's name; into log_to, else the holder) and loses; the step's own otherwise."""
    value = bound(holder, field)
    if value is None:
        return proposed
    if proposed not in (None, "", []) and not same_value(field, proposed, value):
        conflict(log_to if isinstance(log_to, dict) else holder, field, step, proposed, value)
    return value


def why_of(result: Optional[Dict[str, Any]], field: str) -> str:
    """intake's «why» for a field the frame decided: «quadro del caso: «the quote»»."""
    v = _frame(result).get(field) or {}
    quote = (v.get("citazione") or [""])[0] if isinstance(v, dict) else ""
    return f"quadro del caso: «{_flat(quote or (v.get('perche') if isinstance(v, dict) else ''))[:160]}»"


def side_of_role(role: Any) -> str:
    """A role's side in fact_signals.client_side's words (intake.side_of: accused | victim | terzo | "")."""
    from . import intake
    return intake.side_of(str(role or ""))


def position(holder: Optional[Dict[str, Any]], posizione: Any, step: str) -> Optional[str]:
    """The client's «posizione» (the extraction's, the plan's) under the frame: None when the frame binds no role (the
    step's own stands); "" for a verified «sconosciuto» role (neither side's wording); the frame role's label when the
    position reads the other side (logged frame_conflict with the step's name: it loses); the position itself when it
    agrees or reads no side."""
    role = bound(holder, "ruolo")
    if role is None:
        return None
    if role_unknown_held(holder):
        if _flat(posizione):
            conflict(holder, "ruolo", step, posizione, role)
        return ""
    from . import fact_signals, posture
    have = fact_signals.client_side(_flat(posizione)) if _flat(posizione) else ""
    want = side_of_role(role)
    if not have or have == want:
        return _flat(posizione) if _flat(posizione) else posture.role_label(role, bound(holder, "stadio") or "")
    conflict(holder, "ruolo", step, posizione, role)
    return posture.role_label(role, bound(holder, "stadio") or "") or role


def no_client(holder: Optional[Dict[str, Any]]) -> bool:
    """The frame left no client to assume (settle_client's honesty line under the frame: NO_CLIENT_HOW)."""
    return held(holder) is not None and (holder.get("client") or {}).get("how") == NO_CLIENT_HOW


def role_unknown_held(holder: Optional[Dict[str, Any]]) -> bool:
    """The held frame's verified role is «sconosciuto» (role_unknown): the honesty line, neither side's wording."""
    got = held(holder)
    return got is not None and role_unknown(got)


def counterparty_names(result: Optional[Dict[str, Any]]) -> List[str]:
    """The verified parties the frame lists as controparte."""
    return [p["nome"] for p in _frame(result).get("parti") or [] if p.get("lato") == "controparte"]


def _delivered(state: Dict[str, Any]) -> Dict[str, Any]:
    """What the answer carried for each bound field: the settled client, the posture's role, rito and stage, the held
    charge, the first read's frame institution (module activation's first institution), the intake's questions."""
    posture = state.get("posture") or {}
    got = state.get("intake") or {}
    client = (state.get("client") or {}).get("name") or (state.get("answered") or {}).get("parte_assistita") or \
        (got.get("client") or {}).get("name") or ""
    read = state.get("read") if isinstance(state.get("read"), dict) else {}
    institution = ((read or {}).get("frame_institution") or {}).get("testo") or ""
    if not institution and read:
        from .interactive_flow import read_institutions
        first = read_institutions(read)
        institution = first[0]["name"] if first else ""
    return {"cliente": client, "ruolo": posture.get("role") or got.get("role") or "",
            "rito": posture.get("intake_rito") or posture.get("rito") or got.get("rito") or "",
            "stadio": posture.get("stage") or got.get("stage") or "",
            "addebito_o_domanda": (state.get("charge") or {}).get("article") or "",
            "istituto": institution, "quesiti": list(got.get("questions") or []), "parti": _parties(state)}


def _parties(state: Dict[str, Any]) -> List[str]:
    """The parties the analysis extracted (the rules' fallback for «parti»)."""
    try:
        from .interactive_flow import _facts, _restored_analysis
        facts = _facts(_restored_analysis(state["analysis"])) if isinstance(state.get("analysis"), dict) else {}
        return [str(p["name"]) for p in facts.get("parties") or [] if isinstance(p, dict) and p.get("name")]
    except Exception:           # noqa: BLE001 -- a counter never fails the answer
        return []


def audit(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The frame's counters on the delivered answer ({} with no frame held): the read's (frame_fields_verified,
    frame_unverified.*, frame_failed, frame_seconds, charge_rito_dropped), and --
      frame_fallback.<field>   1 where the frame binds nothing for the field (empty, dropped, a charge with its
                               article dropped, a rito or stage «sconosciuto») and the rules filled it;
      frame_conflict           the bound fields the delivered answer carries changed (must be 0);
      frame_conflict_attempts  the later steps that disagreed and lost (logged with their names);
      role_flip                intake's (the frame's) role is not the method's (the posture's), or the client the
                               answer serves is a party the frame lists as controparte (must be 0); v79.14.1: with
                               item 1's reasons (state["role_flip_reasons"]) as one set -- each distinct flip once;
      charge_rito_mismatch     a penal rito whose held charge is no penal provision (must be 0).
    «filled»: each fallback field with the value the rules gave it (the nightly prints it)."""
    got = held(state)
    if got is None:
        return {}
    out: Dict[str, Any] = dict(got.get("counters") or {})
    delivered = _delivered(state)
    changed, filled = [], {}
    for field in BOUND_FIELDS:
        value = bound(state, field)
        have = delivered.get(field)
        if value is not None:
            if field == "addebito_o_domanda" and "charge" not in state:
                continue                # no charge step ran (no records): nothing delivered, nothing changed
            if field == "istituto" and not state.get("read"):
                continue                # no first read: no institution delivered
            if not same_value(field, have, value):
                changed.append({"field": field, "frame": value, "delivered": have})
    left = [f for f in FIELDS if (f in fallback_fields(got) if f == "parti" else bound(state, f) is None)]
    for field in left:                  # the rules decide: empty or dropped, an article dropped, a «sconosciuto»
        have = delivered.get(field)     # rito or stage (binding nothing)
        out[f"frame_fallback.{field}"] = int(bool(have))
        if have:
            filled[field] = have
    conflicts = []
    for c in list(got.get("frame_conflicts") or []) + list(state.get("frame_conflicts") or []) + \
            list((state.get("intake") or {}).get("frame_conflicts") or []):
        if c not in conflicts:
            conflicts.append(c)
    if state.get("frame_charge_refused"):     # the frame's charge refused at binding (a penal posture)
        out["charge_rito_dropped"] = int(out.get("charge_rito_dropped") or 0) + 1
    out["frame_conflict"] = len(changed)
    out["frame_conflict_attempts"] = len({(c.get("field"), c.get("step"), c.get("proposed")) for c in conflicts})
    known = lambda r: r not in ("", None, config().get("unknown") or "sconosciuto")
    first = bound(state, "ruolo") or (state.get("intake") or {}).get("role") or ""
    method = (state.get("posture") or {}).get("role") or ""
    try:                                # what mark_sides and the sentence sides read (client_of)
        from .interactive_flow import client_of
        read_by = client_of(state)
    except Exception:                   # noqa: BLE001 -- a counter never fails the answer
        read_by = ""
    served = [delivered["cliente"], read_by, str(state.get("plan_client") or ""),       # the plan's (frame_plan)
              str((state.get("analysis") or {}).get("parte_assistita") or "")]
    taken_names = [n for n in counterparty_names(got) if any(x and same_party(x, n) for x in served)]
    taken = bool(taken_names)
    # v79.14.1: ONE role_flip -- this audit's reasons and item 1's (interactive_flow.role_flip_reasons, kept in
    # state["role_flip_reasons"]: the method's role not the intake's, a client's in multi-client, the counterparty
    # taken as client) as one set of distinct flips: the same flip read by both definitions counts once
    from .interactive_flow import ROLE_FLIP_COUNTERPARTY, ROLE_FLIP_ROLE
    reasons = list(state.get("role_flip_reasons") or [])

    def of_client(reason: str, kind: str) -> str:      # «ruolo:<client>» / «controparte:<client>» -> the client
        return reason.split(":", 1)[1] if reason.startswith(kind + ":") else ""
    if known(first) and known(method) and first != method:
        # the posture's flip carried to a client of a multi-client answer (its method role the posture's): one flip
        roles = {str(m.get("client")): str(m.get("role")) for m in state.get("method_roles") or []}
        reasons = [r for r in reasons if not (of_client(r, ROLE_FLIP_ROLE) and
                                              roles.get(of_client(r, ROLE_FLIP_ROLE)) == method)]
        reasons.append(ROLE_FLIP_ROLE)
    for name in taken_names:            # a counterparty served: once, item 1's per-client reason when it names it
        if not any(same_party(of_client(r, ROLE_FLIP_COUNTERPARTY), name) for r in reasons
                   if of_client(r, ROLE_FLIP_COUNTERPARTY)):
            reasons.append(ROLE_FLIP_COUNTERPARTY)
    reasons = list(dict.fromkeys(reasons))
    out["role_flip"] = len(reasons)
    posture = state.get("posture") or {}
    rito = bound(state, "rito") or posture.get("intake_rito") or posture.get("rito") or ""
    charge = delivered["addebito_o_domanda"]
    out["charge_rito_mismatch"] = int(bool(charge) and (rito in PENAL_RITI or posture.get("family") == "penale")
                                      and not is_penal(parse_article(charge)))
    # v79.19.0: the corrections applied to the settled frame (item 2), the charges read (item 3), the disputed
    # article (item 5), the deduced role (item 4)
    made = list(got.get("corrections") or [])
    out["frame_corrections_applied"] = len(made)
    out["frame_pretese_count"] = len(_addebiti(got["frame"]))
    out["frame_article_disputed"] = int(any(a.get("disputed") for a in _addebiti(got["frame"])))
    out["frame_role_deduced"] = int(role_deduced(state))
    out["frame_audit"] = {"changed": changed, "filled": filled, "conflicts": conflicts,
                          "role": {"frame_or_intake": first, "method": method, "client_is_counterparty": taken,
                                   "role_flip_reasons": reasons},
                          "corrections": made, "charges": charges(state), "alternative_charges":
                          alternative_charges(state)}
    return out


def printable_delivered(result: Optional[Dict[str, Any]], filled: Optional[Dict[str, Any]] = None) -> List[str]:
    """printable, each field the frame left to the rules with the value they filled it with («fallback: …»)."""
    lines = printable(result)
    filled = filled or {}
    out = []
    for k, line in zip(FIELDS, lines):
        if k in filled:
            v = filled[k]
            shown = " | ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            if line.startswith(f"{k}: —"):
                line = line.replace(f"{k}: —", f"{k}: — (fallback: {shown[:200]})", 1)
            elif k == "addebito_o_domanda" and line.startswith(f"{k}: articolo —"):     # the article alone dropped
                line = line.replace("articolo —", f"articolo — (fallback: {shown[:200]})", 1)
        out.append(line)
    return out
