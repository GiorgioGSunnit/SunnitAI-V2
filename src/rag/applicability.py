"""v79.13.0: the applicability judgment -- between retrieval and decomposition, for every admitted candidate norm the
model judges whether the provision governs the case's facts; the code verifies every word of that judgment against the
article's text and the facts before it has any effect. The model decides fit; it adds nothing.

Behind APPLICABILITY_FIT (default off: nothing here runs, no output changes). The tables, the word lists and the
prompt are data/applicability.json (DATA_FILE); the prompt is hashed (prompt_hash) and the hash logged with every run.

The call (call_batch): the norms in batches of at most «batch_size» (8) per call, the calls run at once up to
«concurrency», thinking off (chat_template_kwargs enable_thinking=False, the body ai_chat sends for LLM_THINKING
false/per_call), temperature 0, a JSON reply. Each norm goes with its full text and rubrica, its commi numbered, and --
with ELEMENT_SCHEMAS on -- its schema's tipo and rapporto labelled as context, never the verdict; once per call the
facts (each with its id, labelled «certo» or «allegazione») and the client's role. The reply, per norm: fit
(si / no / dipende), perche (one sentence quoting the article's passage it rests on and naming the facts by id),
condizione (with dipende only: the question to the user), ambito (fattispecie / scriminante / circostanza / rimedio /
procedura / definizione). A failed call, a reply that is no JSON, a norm the reply leaves out or answers out of the
schema: that norm unjudged (fit_unverified, logged), never a crash. A batch not back by «deadline_s» likewise
(fit_timeouts). v79.19.26: «deadline_s» is each call's own, from its own start (calls_each_timed), no longer a limit the
calls share from the step's start; a late call is abandoned and its place goes to the next. SEQUENTIAL_JUDGES (default
off): the calls one at a time.

The verification (verify -- pure code, no model):
  (a) the perche's quoted passage(s) («…», “…”, "…") occur in the article's text word by word in order (_align: a
      content word by the schema checker's stem grounding -- element_schemas' lexicon: stem, verb base --; a short
      word, a number, a function word, a polarity preposition and «non» exactly; the text's articles and simple
      prepositions may be left out) and never just after a negation of the text (_negated_before) -- else discarded;
  (b) every fact id named exists among the facts given; a perche naming none is discarded;
  (c) the perche's other content words (the quotes, the fact ids and the norm's own «art. N» out; function words and
      the data's connective/judgment words aside) each in the passage, the named facts' text or the norm's reviewed
      note (the lawyer's note, a reviewed schema), by the same stem grounding; a number only as one of theirs -- else
      discarded and counted fit_added_content: the model may not add legal content; (review) a «no» or a «dipende»
      rests on its passage (_rests_on_passage: no count or restriction the passage does not set -- fit_added_content
      --, a requirement beyond the generic words, for a «no» one the facts lack, what the facts are, a negation); the
      perche never contradicts a named fact (contradicted);
  (d) a dipende's condizione is a question (ends with «?») whose content words are in the article's text (any comma),
      the facts or the data's question words, a quantity word only as the quoted passage's -- else the dipende is
      discarded, fit_added_content;
  (e) the elements (the norm's «elements», else its commi) a verified condizione touches, by shared grounding words --
      what the pipeline forces «da provare».
  A judgment that fails any check is no judgment: the norm keeps the current path (fit_unverified), the reason logged
  (log «applicability_fit_discard»).
  v79.14.2 (A): the verification by verdict type. A «si» or a «dipende» as above (its quote of the article, verified on
  the article's text). A «no» quotes the fact sentence(s) it rests on, «nei fatti» (verify_no): every quote an exact
  substring of the case text (fact_quote_at: case_frame.found_at's normalisation -- the quote's marks and edge
  punctuation stripped, then _full_tokens: NFC, lowercased, «’» as «'», accent-folded with its mark kept -- matched as
  a contiguous word sequence with no stem, no omitted word, never just after a negation of the text) or, beside one,
  a passage of the article verified as (a); no article quote required; a quote in neither, or none of the case text:
  unverified (fit_no_unverified_quote). (review) A fact quote holds at least FACT_QUOTE_MIN_WORDS content words and
  never crosses a sentence break of the case text. Its other words as (c), grounded on its quotes, the named and
  quoted facts, the article's rubrica and the reviewed note -- never the article's unquoted text (an invented count,
  rule or claim still discarded, fit_added_content) --, a named fact id existing, one sentence, never contradicting a
  fact. The case text: judge's case_text (the flow's interactive_flow.fact_source: the user's own words, never the
  pipeline's labels), else the facts' text.
  v79.14.3 (item 2): a dedicated fact-quote field. The reply's schema carries «fatto_citato» (FACT_FIELD: the exact
  words of one fact sentence; "" only with «si»). A «no» and a «dipende» are verified on it (verify_no): non-empty and
  found by fact_quote_at (the same normaliser, an exact word run inside one sentence, at least FACT_QUOTE_MIN_WORDS
  content words) -- else unverified, the norm kept (a «no»: fit_no_unverified_quote); the perché is no longer parsed for
  the quote (a quote of the article there, found in its text, is kept as the printed passage and grounds its words;
  _rests_on_passage no longer applies); a «dipende»'s condizione as (d), (e). A «si» as (a)-(c), unchanged.
  v79.15.0 (item 3): the fit verified by ids -- the string matcher of 79.14.2/79.14.3 (fact_quote_at, verify_no,
  «fatto_citato», the article-passage quote of a «si») removed with its prompt text. The article goes to the model as
  its numbered periods (article_ids: «A<token>.<n>», the analysis step's own numbering -- one splitter); a «si» cites
  them (cita_norma: at least one id of this article), a «no» and a «dipende» the facts (cita_fatti: at least one S-id
  given; cita_norma optional). A missing or unknown id: unverified (fit_unverified_ids; a «no»: fit_no_unverified_ids),
  the norm kept. The printed passage is the cited periods' text, the fact quotes the cited facts' text. The perché's
  checks (c) stay on the cited periods, the cited and named facts, the rubrica and the note (an invented count, rule
  or claim: fit_added_content); a «dipende»'s condizione (d), (e). The flow never removes the frame's verified
  addebito/domanda article nor an article the user names (fit_protected; counter fit_protected_kept).

  judge(norms, facts, role, call=None)   the step: {"judgments", "by_article", "counters", "timing", "prompt_hash",
                                          "log"}; call(messages, kwargs) -> reply text replaces the model (tests)
  verify(item, norm, facts)              one reply item checked: the judgment record
  reviewed_note(label)                   the norm's reviewed note text (article_notes + a reviewed schema)
  base_kwargs()                          the shared bind kwargs: temperature 0, max_tokens, thinking off (no format)
  request_kwargs()                       the fit call's: base_kwargs, its json_object under FIT_BY_NUMBERS
  batches(items, size)                   the items in balanced batches of at most size

Counters: fit_judged (norms sent to the model) = fit_si + fit_no + fit_dipende + fit_unverified; fit_added_content
(judgments rejected for content not in the passage, the facts or the note -- none of them ever has an effect);
fit_skipped (norms with no text: not sent); fit_calls, fit_failed_calls, fit_timeouts. v79.14.2 (A): fit_no_verified
(the verified «no», = fit_no); the flow's fit_removed (the norms a verified «no» removed, each logged
«applicability_fit_discard» with the reason REMOVED_REASON). v79.15.0 (item 3): fit_unverified_ids (a judgment whose
cited ids are missing or unknown), fit_no_unverified_ids (the «no» among them -- 79.14.2's fit_no_unverified_quote
removed with the matcher); the flow's fit_protected_kept (a verified «no» on a protected article, kept).
"""

import contextvars
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as _wait
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import deterministic_calls
from .feature_flags import enabled as _flag_enabled

logger = logging.getLogger(__name__)

FLAG = "APPLICABILITY_FIT"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "applicability.json")
COUNTERS = ("fit_judged", "fit_si", "fit_no", "fit_dipende", "fit_unverified", "fit_added_content", "fit_skipped",
            "fit_calls", "fit_failed_calls", "fit_timeouts",
            "fit_no_verified",                                     # v79.14.2 (A)
            "fit_unverified_ids", "fit_no_unverified_ids",         # v79.15.0 (item 3)
            "fit_state_verified", "fit_state_weak", "fit_state_unverified",      # v79.19.15 (Part B)
            "fit_retried_calls", "fit_retry_recovered", "fit_retry_timeouts",    # v79.19.34: a timed-out call retried
            "fit_no_check_failed")                  # v79.19.34: a «no» failing its own check -- unverified
REMOVED_REASON = "removed: fit no (verified)"         # v79.14.2 (A): the removal's «applicability_fit_discard» reason
# 79.19.40.35 (part 7, FIT_FORM_REASK, default false): a fit reply refused for its form (verify's reasons below) is
# asked once more, the reason closing the message (REASK_NOTE, «bozza»); the second reply verified: its verdict; refused
# too (or not back): the record keeps its grade, marked «fit_unverified» (state unverified: no effect, never a removal).
# A well-formed «no» discards as before. Logged: applicability_fit_discard gains «kind» («form» / «verdict»),
# applicability_fit gains {reasked, unverified}. The verdict-kind reasons -- the perché against the fact it names
# (CONTRADICTS), conflicting judgments for one norm -- and a reply missing the norm, a failed call, a timeout are not
# asked again.
FORM_REASK_FLAG = "FIT_FORM_REASK"
FORM_REASONS = ("giudizio non è un oggetto", "fit fuori schema", "ambito fuori schema", "perché mancante",
                "cita_fatti mancante", "cita_fatti: fatto inesistente", "cita_fatti: assunzione del sistema",
                "cita_norma mancante", "cita_norma: periodo non dell'articolo", "perché di più frasi",
                "fatto inesistente", "contenuto non nei periodi citati", "dipende senza condizione",
                "condizione non è una domanda", "condizione con fatto inesistente",
                "condizione con contenuto non nel testo")
REASK_NOTE = ("Le tue risposte per le norme che seguono sono state rifiutate per la loro forma, per il motivo indicato "
              "accanto a ciascuna. Rispondi di nuovo, solo per queste norme, con lo stesso schema JSON, correggendo la "
              "forma: non cambiare il giudizio per il solo fatto che ti viene chiesto di nuovo.")


# 79.19.40.36 (part 1, FIT_BY_NUMBERS, default false): the fit answers with numbers. Every call of the fit form -- the
# calls of judge(): the applicability step (APPLICABILITY_FIT), its retries and re-asks, the co-cited anchors' judge,
# the charged records' top-up; the writer's second judge reads their records (verdict_state, second_judge) -- gives the
# case as its numbered sentences (the note facts check's split and ids: the system's own assumptions left out) and each
# article as its numbered periods (article_ids, «A<token>.<n>», the units of 79.15.0), and the reply, per article, is
# {articolo, giudizio, frasi, periodi, domanda, motivo} (BY_NUMBERS_SYSTEM, «bozza»). What is validated
# (verify_numbers): the verdict in the closed set; every id given; a «si» with at least one sentence and one period; a
# «dipende» with its question (non-empty; a «?» added). The «motivo» is logged, never checked. The record's quoted
# fields are the cited ids' text: «passage» the cited periods, «fact_quotes» the cited sentences, «perche» the cited
# sentences (else the periods) -- the later steps read the same fields. An invalid reply (and, here, a reply leaving
# the norm out or no JSON) is asked once more with the reason whether or not FIT_FORM_REASK is on; still invalid: kept,
# «fit_unverified». A «no» citing no sentence is in form but removes nothing (verdict_state: verified_weak; effects).
# The request asks for a JSON object (response_format json_object, the json_mode the client already uses); the model,
# the server and their settings unchanged. Logged: applicability_fit gains {by_numbers, verdicts, form_refused, reasked,
# unverified}; applicability_fit_discard keeps «kind» and gains «motivo». Off: 79.19.40.35.1.
BY_NUMBERS_FLAG = "FIT_BY_NUMBERS"
BY_NUMBERS_KEY = "_by_numbers"
BY_NUMBERS_FORMAT = {"type": "json_object"}
BY_NUMBERS_REASK_ALSO = ("giudizio mancante nella risposta", "risposta non JSON")
BY_NUMBERS_SYSTEM = (
    "Sei un avvocato italiano. Per ogni norma candidata giudichi se la disposizione governa i fatti del caso: se i fatti "
    "narrati rientrano in ciò che il testo dell'articolo regola. I tre giudizi possibili valgono allo stesso modo: "
    "scegli quello che il testo dell'articolo e i fatti sostengono, senza preferirne uno.\n\n"
    "Ricevi le frasi del caso numerate (S1, S2, …) e, per ogni norma, il suo testo diviso in periodi numerati (nella "
    "forma A<numero><codice>.<n>). Rispondi con i numeri: non copiare il testo delle frasi o dei periodi.\n\n"
    "Per ogni norma rispondi con:\n"
    "- \"articolo\": l'articolo esattamente come ti è dato;\n"
    "- \"giudizio\": \"si\" (la disposizione governa i fatti), \"no\" (non li governa) o \"dipende\" (un solo "
    "fatto, che il caso non dice, decide);\n"
    "- \"frasi\": gli id delle frasi del caso su cui il giudizio si fonda; con \"si\" almeno uno;\n"
    "- \"periodi\": gli id dei periodi di questo articolo su cui il giudizio si fonda; con \"si\" almeno uno;\n"
    "- \"domanda\": solo con \"dipende\": il fatto che manca, come una domanda all'utente; altrimenti \"\";\n"
    "- \"motivo\": una breve spiegazione del giudizio, con parole tue.\n\n"
    "Regole:\n"
    "- Le frasi «certo» sono accertate; le «allegazione» sono solo affermate da una parte.\n"
    "- Il tipo e il rapporto dello schema, quando ci sono, sono solo contesto: non sono il giudizio.\n"
    "- Il ruolo del cliente orienta la lettura, non cambia il testo della norma.\n"
    "- Giudica ogni norma per sé, sul suo testo; usa solo gli id che ricevi.\n\n"
    "Rispondi SOLO con un oggetto JSON, senza testo prima o dopo:\n"
    "{\"giudizi\": [{\"articolo\": \"...\", \"giudizio\": \"si|no|dipende\", \"frasi\": [\"S1\"], "
    "\"periodi\": [\"...\"], \"domanda\": \"\", \"motivo\": \"...\"}]}")


def by_numbers_on() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(BY_NUMBERS_FLAG, False)


def numbers_item(item: Any) -> Any:
    """79.19.40.36 (part 1): a by-numbers reply item in the fit's own keys (giudizio -> fit, frasi -> cita_fatti, periodi
    -> cita_norma, domanda -> condizione), marked BY_NUMBERS_KEY; «motivo» kept apart (never the perché)."""
    if not isinstance(item, dict):
        return item
    pick = lambda *keys: next((item[k] for k in keys if k in item), None)      # noqa: E731
    return {"articolo": pick("articolo", "article"), "fit": pick("giudizio", "fit"),
            "cita_fatti": pick("frasi", "cita_fatti"), "cita_norma": pick("periodi", "cita_norma"),
            "condizione": pick("domanda", "condizione"), "motivo": " ".join(str(pick("motivo") or "").split()),
            BY_NUMBERS_KEY: True}


def discard_kind(reason: Any) -> str:
    """«form» (form_refusal; by numbers, a reply leaving the norm out or no JSON too) or «verdict»."""
    r = str(reason or "")
    if form_refusal(r) or (by_numbers_on() and any(r.startswith(x) for x in BY_NUMBERS_REASK_ALSO)):
        return "form"
    return "verdict"


def form_reask_on() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FORM_REASK_FLAG, False)


def form_refusal(reason: Any) -> bool:
    """79.19.40.35 (part 7): a verify reason that refuses the reply's form (FORM_REASONS), not its verdict."""
    r = str(reason or "")
    return any(r.startswith(x) for x in FORM_REASONS)


# 79.19.40.68 (B, FIT_FORM_DEPENDS, default off): a reply rejected on its form is «dipende». A judgment that holds a
# verdict (sì / no / dipende) and failed on its form -- the trace's failings: the re-ask's «forma», the «no» check's
# «verifica», verdict_state's «cita_fatti» / «cita_fatti+perche»; verify's form reasons (FORM_REASONS) where the state is
# not «verified» -- and that today is a «no» or has no
# route (state unverified) gets fit «dipende», state STATE_FORM_REJECTED, verified false, its first fit and state kept
# («fit_was», «state_was»): every reader of the verdict reads «dipende». Applied once, in judge's last loop, the point
# every judged record passes after any re-ask. A reply with no verdict in it (failing «giudizio», «fit»: no JSON, the
# norm missing, a failed or late call, a fit out of schema) and one naming another article («articolo») unchanged; a
# verdict-kind reason (CONTRADICTS) unchanged. Off: nothing read.
FORM_DEPENDS_FLAG = "FIT_FORM_DEPENDS"
STATE_FORM_REJECTED = "form_rejected"
FORM_FAILINGS = ("forma", "verifica", "cita_fatti", "cita_fatti+perche")
UNREAD_FAILINGS = ("giudizio", "fit", "articolo")


def form_depends_on() -> bool:
    return _flag_enabled(FORM_DEPENDS_FLAG, False)


def form_rejected(rec: Optional[Dict[str, Any]]) -> bool:
    """B: the judgment holds a verdict, failed on its form, and is a «no» or has no route (unverified)."""
    if not isinstance(rec, dict):
        return False
    fit = _canon_fit(rec.get("fit"))
    if fit is None or rec.get("failing") in UNREAD_FAILINGS or rec.get("state") in (STATE_SKIPPED, None):
        return False
    if str(rec.get("reason") or "").startswith(CONTRADICTS):
        return False
    # the trace's form failings; a form reason of verify's counts only where the verdict's state is not «verified»
    # (a «no» verdict_state verified stands, whatever verify said of its wording)
    form = rec.get("failing") in FORM_FAILINGS or (rec.get("state") != STATE_VERIFIED and not rec.get("verified")
                                                   and form_refusal(rec.get("reason")))
    return form and (fit == NO or rec.get("state") == STATE_UNVERIFIED)


def as_depends(rec: Dict[str, Any]) -> Dict[str, Any]:
    """B: the judgment made «dipende» / STATE_FORM_REJECTED in place; its entry for the answer's record."""
    entry = {"article": str(rec.get("article") or ""), "fit_was": _canon_fit(rec.get("fit")),
             "state_was": rec.get("state"), "failing": rec.get("failing") or "", "why": rec.get("why") or "",
             "reason": rec.get("reason") or ""}
    rec.update(fit_was=entry["fit_was"], state_was=entry["state_was"], fit=DIPENDE, state=STATE_FORM_REJECTED,
               verified=False)
    return entry


# 79.19.40.68 (D, FIT_REASONING, default off): the fit call with reasoning on -- its own request kwargs only
# (request_kwargs: the body ai_chat._call_chat(reasoning=True) sends, thinking_body(), whatever LLM_THINKING says; the
# reply budget raised by FIT_REASONING_TOKENS) and its calls' deadline FIT_REASONING_DEADLINE_S in place of
# «deadline_s». The prompt, the batches, the concurrency, the temperature and the seed unchanged; base_kwargs (the line
# step, the analysis step, fit_feed's same-unit call borrow it) unchanged. Off: nothing read.
REASONING_FLAG = "FIT_REASONING"
REASONING_TOKENS_SETTING, REASONING_TOKENS_DEFAULT = "FIT_REASONING_TOKENS", 2000
REASONING_DEADLINE_SETTING, REASONING_DEADLINE_DEFAULT = "FIT_REASONING_DEADLINE_S", 90.0
# 79.19.40.68: each judge run's calls, for the answer's record (RUN_RECORD on): process-wide, cleared at a request's
# start (run_record.begin), as feature_flags' read switches are
_RUNS: List[Dict[str, Any]] = []


def reasoning_on() -> bool:
    return _flag_enabled(REASONING_FLAG, False)


def _positive(name: str, default: float, integer: bool) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = int(str(raw).strip()) if integer else float(str(raw).strip())
    except ValueError:
        logger.warning("applicability: %s=%r is not a number: %s", name, raw, default)
        return default
    return v if v > 0 else default


def reasoning_tokens() -> int:
    """D: FIT_REASONING_TOKENS (default 2000) -- added to the fit call's reply budget with the switch on."""
    return int(_positive(REASONING_TOKENS_SETTING, REASONING_TOKENS_DEFAULT, True))


def reasoning_deadline_s() -> float:
    """D: FIT_REASONING_DEADLINE_S (default 90) -- each fit call's deadline with the switch on."""
    return float(_positive(REASONING_DEADLINE_SETTING, REASONING_DEADLINE_DEFAULT, False))


def runs_reset() -> None:
    del _RUNS[:]


def runs() -> List[Dict[str, Any]]:
    return [dict(r) for r in _RUNS]


def _run_summary(calls: Sequence[Dict[str, Any]], total: float, deadline: Optional[float], norms: int
                 ) -> Dict[str, Any]:
    return {"calls": len(calls), "seconds": round(total, 3), "norms": norms, "deadline_s": deadline,
            "reasoning": reasoning_on(),
            "late": sum(1 for c in calls if c.get("status") == "timeout"),
            "failed": sum(1 for c in calls if c.get("status") in ("failed", "malformed")),
            "late_or_failed": [{k: c.get(k) for k in ("batch", "norms", "status", "error", "seconds")}
                               for c in calls if c.get("status") not in ("ok", None)]}


SI, NO, DIPENDE = "si", "no", "dipende"
ASSUMED = "assunto"     # v79.15.0 (item 3): issue_records.ASSUNTO -- the system's assumption, never a fact cited


def enabled() -> bool:
    return _flag_enabled(FLAG)


@lru_cache(maxsize=1)
def config() -> Dict[str, Any]:
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def prompt_system() -> str:
    if by_numbers_on():         # 79.19.40.36 (part 1)
        return BY_NUMBERS_SYSTEM
    return "\n".join(config()["prompt_system"])


def prompt_hash() -> str:
    return hashlib.sha256(prompt_system().encode("utf-8")).hexdigest()[:12]


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the step
        pass


# --- the words --------------------------------------------------------------------------------------------------------

def _es():
    from . import element_schemas
    return element_schemas


@lru_cache(maxsize=1)
def _connectives():
    es = _es()
    return es.lexicon(" ".join(config().get("connective_words") or []))


@lru_cache(maxsize=1)
def _question_words():
    es = _es()
    return es.lexicon(" ".join((config().get("connective_words") or []) + (config().get("question_words") or [])))


def _numbers(text: Any) -> List[str]:
    return [n.replace(".", "").replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", str(text or ""))]


def quotes(text: Any) -> List[str]:
    """The quoted passages of a perche, in order («…», “…”, "…")."""
    out: List[Tuple[int, str]] = []
    for pattern in config().get("quote_patterns") or []:
        for m in re.finditer(pattern, str(text or "")):
            if m.group(1).strip():
                out.append((m.start(), m.group(1).strip()))
    return [q for _, q in sorted(out)]


def _unquoted(text: Any) -> str:
    s = str(text or "")
    for pattern in config().get("quote_patterns") or []:
        s = re.sub(pattern, " ", s)
    return s


def fact_ids(text: Any, known: Iterable[str] = ()) -> List[str]:
    """The fact ids a text names: the data's id pattern, and any known id standing as a word."""
    s = str(text or "")
    found = [(m.start(), m.group()) for m in re.finditer(config()["fact_id_pattern"], s)]
    for k in known:
        k = str(k)
        if k:
            found += [(m.start(), k) for m in re.finditer(rf"(?<![\w-]){re.escape(k)}(?![\w-])", s)]
    out: List[str] = []
    for _, x in sorted(found):
        if x not in out:
            out.append(x)
    return out


def _strip_ids(text: str, ids: Iterable[str]) -> str:
    for k in sorted(set(ids), key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(k)}(?![\w-])", " ", text)
    return text


def _code_key(code: Any) -> str:
    """A code's spelling compacted («c.p.», «c. p.», «cp» -> «cp»; «codice civile» -> «cc»)."""
    c = re.sub(r"[\s.]", "", str(code or "")).lower()
    return {"codicecivile": "cc", "codicepenale": "cp", "codicediprocedurapenale": "cpp",
            "codicediproceduracivile": "cpc", "codpen": "cp", "codciv": "cc"}.get(c, c)


def _strip_own_reference(text: str, label: str) -> str:
    """The norm's own «art. N codice» out of a perche -- its own code only, or none (another norm's number stays, and
    fails the number check: «art. 646 c.c.» on 646 c.p. is another norm)."""
    m = re.match(r"^\s*(\S+)\s*(.*)$", str(label or ""))
    if not m:
        return text
    number, own = m.group(1).strip(), _code_key(re.sub(r"\s+co\.\s*\S+\s*$", "", m.group(2)))
    pattern = config()["own_reference_pattern"].replace("{number}", re.escape(number))

    def strip(found) -> str:
        code = re.sub(r"^.*?\b" + re.escape(number) + r"\b(?:\s*,?\s*(?:co\.|comma)\s*\d+)?", "", found.group(0),
                      flags=re.IGNORECASE)
        return " " if not code.strip() or _code_key(code) == own else found.group(0)
    return re.sub(pattern, strip, text, flags=re.IGNORECASE)


_WORD_RE = re.compile(r"[^\W_]+")


def _full_tokens(text: Any) -> List[Tuple[str, str, bool]]:
    """(the word lowercased, accent-folded, whether it ends accented) of every word of a text -- the short ones and the
    numbers too («o», «da», «sé», «2», «000»): what a quoted passage is matched on, word by word."""
    es = _es()
    s = unicodedata.normalize("NFC", str(text or "").replace("’", "'").lower())
    out: List[Tuple[str, str, bool]] = []
    for m in _WORD_RE.finditer(s):
        raw = m.group()
        after = s[m.end():m.end() + 2]
        accented = raw[-1] in es._ACCENTED or (after[:1] == "'" and not after[1:2].isalpha())
        out.append((raw, es._fold(raw), accented))
    return out


def _skey(tok: Tuple[str, str, bool]) -> str:
    """A word as matched exactly: folded, its accent kept as a mark («è» and «e'» alike, never «e»; «sé» never «se»)."""
    return tok[1] + ("'" if tok[2] else "")


@lru_cache(maxsize=1)
def _word_sets() -> Dict[str, frozenset]:
    """The data's word lists, as _skey reads them (negations, the words a negation stands behind, the omittable and
    the article words, the quantity words)."""
    cfg = config()

    def keys(name: str) -> frozenset:
        return frozenset(_skey(t) for w in cfg.get(name) or [] for t in _full_tokens(w))
    return {name: keys(name) for name in ("negation_words", "negation_aux", "omittable_words", "article_words",
                                          "quantity_words", "generic_norm_words")}


def _strict(tok: Tuple[str, str, bool]) -> bool:
    """A word matched only as itself: a short one, a number, a function word, a polarity preposition, «non»."""
    es = _es()
    w = tok[1]
    return len(w) < 3 or any(c.isdigit() for c in w) or w in es.FUNCTION_WORDS or \
        w in es.POLARITY_PREPOSITIONS or w == "non"


def _tok_match(p: Tuple[str, str, bool], t: Tuple[str, str, bool]) -> bool:
    if _strict(p) or _strict(t):
        return _skey(p) == _skey(t)
    return _es()._Lexicon([(t[1], t[2])]).has(p[1], p[2])


def _align(ptoks: Sequence[Tuple[str, str, bool]], ttoks: Sequence[Tuple[str, str, bool]], start: int
           ) -> Optional[int]:
    """The passage matched word by word from the text's word `start`: each word as the schema checker grounds it (a
    short word, a number, a function word exactly); the text's articles and simple prepositions may be left out of
    the quote, the quote's own articles may be added -- nothing else («o» for «e», «da» for «a», a number changed,
    a word skipped: no match). The index of the first text word matched, None when it does not match."""
    sets = _word_sets()
    j, k, first = 0, start, None
    while j < len(ptoks):
        if k < len(ttoks) and _tok_match(ptoks[j], ttoks[k]):
            first = k if first is None else first
            j, k = j + 1, k + 1
        elif first is not None and k < len(ttoks) and _skey(ttoks[k]) in sets["omittable_words"]:
            k += 1
        elif _skey(ptoks[j]) in sets["article_words"]:
            j += 1
        else:
            return None
    return first


def _negated_before(ttoks: Sequence[Tuple[str, str, bool]], first: int) -> bool:
    """A negation stands just before the text's word `first` (behind at most two of the data's «negation_aux»: «non è
    punibile»): a quote starting there says the opposite of the text."""
    sets = _word_sets()
    k = first - 1
    for _ in range(3):
        if k < 0:
            return False
        key = _skey(ttoks[k])
        if key in sets["negation_words"]:
            return True
        if key not in sets["negation_aux"]:
            return False
        k -= 1
    return False


def passage_found(text: str, passage: str, lex=None) -> bool:
    """(a) The passage occurs in the article's text: word by word in order (_align: each content word as the schema
    checker grounds it -- element_schemas' stem and verb base --, a short word, a number, a function word, a polarity
    preposition and «non» exactly; the text's articles and simple prepositions may be left out), and no negation of
    the text just before it (_negated_before: «è punibile» out of «non è punibile» is not the text). A passage with
    no content word is never found. lex: unused (kept for the callers)."""
    return passage_at(text, passage) is not None


def passage_at(text: str, passage: str) -> Optional[int]:
    """v79.14.0: passage_found's match, as the index of the text's first word matched (None when not found) -- the
    case frame (src/rag/case_frame.py) orders the questions it verifies by it."""
    es = _es()
    if not str(passage or "").strip() or not str(text or "").strip():
        return None
    if not [w for w, _ in es._tokens(passage) if w not in es.FUNCTION_WORDS]:
        return None
    ptoks, ttoks = _full_tokens(passage), _full_tokens(text)
    if not ptoks:
        return None
    starts_negated = _skey(ptoks[0]) in _word_sets()["negation_words"]
    for i in range(len(ttoks)):
        first = _align(ptoks, ttoks, i)
        if first is not None and (starts_negated or not _negated_before(ttoks, first)):
            return first
    return None


# v79.15.0 (item 3): the article's numbered periods -- what a «si» cites (cita_norma) and what the analysis step
# (src/rag/analysis_step.py) cites, numbered the same way by both (this one splitter). The split: the article's commi
# (element_schemas.commi, in their order; a comma with no text skipped), each comma's text (its spaces collapsed) cut
# into its periods at a full stop followed by a space and a capital letter or an opening mark (« " “ ( ) -- an
# abbreviation never ends one (sentence_split.split: «art.», «Sig.», «c.p.»); every period numbered 1..n across the
# whole article. Its id: «A» + the article's token (its label lowercased, accents folded, every character but a-z and
# 0-9 out: «640 c.p.» -> «640cp», «62-bis c.p.» -> «62biscp», «2043 c.c.» -> «2043cc») + «.» + n: «A640cp.1». The
# code is in the token, so two articles with the same number in two codes never share an id.
_PERIOD_RE = re.compile(r"(?<=\.)\s+(?=[A-ZÀ-Ü«\"“(])")
ARTICLE_ID_RE = re.compile(r"\bA[0-9a-z]+\.\d+\b")


def article_token(label: Any) -> str:
    """v79.15.0: an article label as its ids spell it («640 c.p.» -> «640cp»)."""
    folded = unicodedata.normalize("NFKD", str(label or "").lower())
    return re.sub(r"[^0-9a-z]", "", "".join(c for c in folded if not unicodedata.combining(c)))


def article_ids(label: Any, text: Any) -> List[Dict[str, str]]:
    """v79.15.0 (item 3): the article's text as its numbered periods -- [{"id": «A<token>.<n>», "comma", "text"}] (the
    split above); [] for an article with no text."""
    from .sentence_split import split
    token = article_token(label)
    out: List[Dict[str, str]] = []
    if not token or not str(text or "").strip():
        return out
    for comma, body in _es().commi(text).items():
        body = " ".join(str(body or "").split())
        if not body:
            continue
        for piece in split(body, _PERIOD_RE):
            piece = piece.strip()
            if re.search(r"\w", piece):
                out.append({"id": f"A{token}.{len(out) + 1}", "comma": str(comma), "text": piece})
    return out


def id_list(value: Any) -> List[str]:
    """v79.15.0: a reply's id list (cita_fatti, cita_norma) as strings, each once, in order -- a list of ids, or one
    string of them (commas, semicolons or spaces between); anything else, none."""
    if isinstance(value, str):
        value = re.split(r"[\s,;]+", value)
    if not isinstance(value, (list, tuple)):
        return []
    out: List[str] = []
    for x in value:
        x = str(x or "").strip().strip("[]()«»\"'.")
        if x and x not in out:
            out.append(x)
    return out



def _clauses(text: str) -> List[List[Tuple[str, str, bool]]]:
    """A text's clauses (split at a quote, a punctuation mark or a parenthesis), each as its words."""
    s = str(text or "")
    for pattern in config().get("quote_patterns") or []:
        s = re.sub(pattern, " | ", s)
    return [_full_tokens(part) for part in re.split(r"[|,;:.!?()\[\]\n]", s) if part.strip()]


def _negated_words(text: str) -> List[Tuple[Tuple[str, str, bool], bool]]:
    """Each word of a text with whether a negation of the data («non», «né», «senza», …) stands before it within three
    words of its clause («non ha versato»: versato negated; «non si applica: il prestito»: prestito not)."""
    neg = _word_sets()["negation_words"]
    out = []
    for words in _clauses(text):
        for i, tok in enumerate(words):
            out.append((tok, any(_skey(w) in neg for w in words[max(0, i - 3):i])))
    return out


def contradicted(text: str, facts: Sequence[str]) -> List[str]:
    """The content words of a perché (outside its quotes) that the named facts hold only with the other polarity: the
    perché negates what the fact states («non ha versato» against «ha versato»), or states what the fact negates. A word
    the facts lack, a connective, a function word: not read here."""
    es = _es()
    fact_words = [w for f in facts for w in _negated_words(f)]
    out: List[str] = []
    for tok, negated in _negated_words(text):
        if _strict(tok) or _connectives().has(tok[1], tok[2]) or _skey(tok) in _word_sets()["negation_words"]:
            continue
        seen = [n for (t, n) in fact_words if not _strict(t) and es._Lexicon([(t[1], t[2])]).has(tok[1], tok[2])]
        if seen and negated not in seen and tok[0] not in out:
            out.append(tok[0])
    return out


def _ungrounded(text: str, ground: str, allowed) -> List[str]:
    """The content words of text found neither in ground (missing_words: stem, verb base, polarity) nor among the
    allowed words; and every number not among ground's."""
    es = _es()
    out = []
    for w in es.missing_words(text, ground):
        if not allowed.has(w.split(" ")[-1]):          # a polarity pair «senza X»: X allowed, the pair is too
            out.append(w)
    numbers = set(_numbers(ground))
    out += [n for n in _numbers(text) if n not in numbers]
    return out


def _sentences(text: str) -> int:
    parts = [p for p in re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ü])", " ".join(text.split())) if re.search(r"\w", p)]
    return len(parts)


def touches(condizione: str, norm: Dict[str, Any]) -> Dict[str, List[str]]:
    """(e) The norm's elements (its «elements»: [{id, testo}]) and commi the condizione touches: those sharing the most
    grounding words with it (connective and question words aside); none when it shares none."""
    es = _es()
    words = [w for w in es.grounding_words(condizione) if not _question_words().has(w)]

    def best(items: Sequence[Tuple[str, str]]) -> List[str]:
        scored = []
        for key, body in items:
            lex = es.lexicon(body)
            scored.append((sum(1 for w in set(words) if lex.has(w)), key))
        top = max((s for s, _ in scored), default=0)
        return [k for s, k in scored if top and s == top]
    elements = [(str(e.get("id") or ""), str(e.get("testo") or e.get("text") or ""))
                for e in norm.get("elements") or [] if isinstance(e, dict)]
    return {"elements": best([e for e in elements if e[0]]),
            "commi": best(list(es.commi(norm.get("text") or "").items()))}


# --- the reviewed note ------------------------------------------------------------------------------------------------

def reviewed_note(label: str, rows: Iterable[Dict[str, Any]] = ()) -> str:
    """The norm's reviewed note: the lawyer's note (article_notes.for_label) and, from the lawyer's reviewed schema
    file, its notes and -- when reviewed -- its elements' text. "" when none; never fails."""
    parts: List[str] = []
    try:
        from . import article_notes
        parts.append(article_notes.for_label(label, rows)[0])
    except Exception as exc:    # noqa: BLE001
        logger.info("applicability: note for %s not read: %s", label, exc)
    try:
        es = _es()
        line = es.reviewed().get(es.norm_label(label)) or {}
        for n in line.get("note_di_inquadramento") or []:
            if isinstance(n, dict):
                parts.append(str(n.get("testo") or ""))
        if es._is_reviewed(line):
            for e in (line.get("schema") or {}).get("elementi") or []:
                if isinstance(e, dict):
                    parts.append(str(e.get("testo") or ""))
    except Exception as exc:    # noqa: BLE001
        logger.info("applicability: reviewed schema for %s not read: %s", label, exc)
    return " ".join(p for p in parts if p).strip()


# --- verification -----------------------------------------------------------------------------------------------------

def _record(norm: Dict[str, Any], item: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    item = item or {}
    return {"article": norm.get("article"), "fit": None, "perche": str(item.get("perche") or item.get("perché") or ""),
            "passage": "", "comma": "", "facts": [], "condizione": "", "ambito": None, "verified": False,
            "reason": "", "added_content": False, "touches": {"elements": [], "commi": []},
            "fact_quotes": [], "cita_fatti": [], "cita_norma": [], "ids_failed": False}


def _canon_fit(value: Any) -> Optional[str]:
    v = str(value or "").strip().lower()
    v = (config().get("fit_synonyms") or {}).get(v, v)
    return v if v in config()["fit_values"] else None


def _quantities(text: Any) -> List[str]:
    """The data's quantity words (a count, a threshold, a restriction: «due», «almeno», «solo») a text holds."""
    q = _word_sets()["quantity_words"]
    return list(dict.fromkeys(t[1] for t in _full_tokens(text) if _skey(t) in q))


def verify(item: Any, norm: Dict[str, Any], facts: Sequence[Dict[str, Any]], case_text: str = "") -> Dict[str, Any]:
    """One reply item checked against the norm's numbered periods and the facts: the judgment record, verified or with
    the reason it was discarded. Never raises on a malformed item. v79.15.0 (item 3): verified by ids, no string
    matcher -- a «si» cites the article's periods it rests on (cita_norma: ids of article_ids, of this article only, at
    least one), a «no» and a «dipende» the facts (cita_fatti: S-ids of the facts given, at least one; cita_norma
    optional, verified the same way when given; a system's assumption -- certainty «assunto» -- is no fact to cite);
    a missing or unknown id: unverified (rec["ids_failed"]: fit_unverified_ids;
    a «no»: fit_no_unverified_ids), the norm kept on its current path. Then, as 79.13 (c)-(e): the perché one sentence,
    every fact id it names existing, its content words grounded on the cited periods, the cited and named facts, the
    rubrica and the reviewed note (an invented count, rule or claim: fit_added_content), for a «no» or a «dipende» a
    count or a restriction only as the cited periods' own, never contradicting a cited fact; a «dipende»'s condizione
    a grounded question and the elements it touches. rec["passage"]: the cited periods' text (the article's own words,
    what the contest prints); rec["fact_quotes"]: the cited facts' text; rec["facts"]: the cited, then the named ids.
    case_text: unused (kept for the callers)."""
    if isinstance(item, dict) and item.get(BY_NUMBERS_KEY):        # 79.19.40.36 (part 1)
        return verify_numbers(item, norm, facts)
    rec = _record(norm, item if isinstance(item, dict) else None)
    if not isinstance(item, dict):
        rec["reason"] = "giudizio non è un oggetto"
        return rec
    if item.get(CONFLICT):
        rec["reason"] = f"giudizi contrastanti per la stessa norma: {', '.join(str(f) for f in item.get('fits') or [])}"
        return rec
    fit = _canon_fit(item.get("fit"))
    ambito = str(item.get("ambito") or "").strip().lower()
    rec["fit"], rec["ambito"] = fit or (str(item.get("fit")) if item.get("fit") is not None else None), ambito or None
    if fit is None:
        rec["reason"] = f"fit fuori schema: {item.get('fit')!r}"
        return rec
    if ambito not in config()["ambiti"]:
        rec["reason"] = f"ambito fuori schema: {item.get('ambito')!r}"
        return rec
    perche = rec["perche"].strip()
    if not perche:
        rec["reason"] = "perché mancante"
        return rec
    label = str(norm.get("article") or "")
    text = str(norm.get("text") or "")
    by_id = {str(f.get("id")): f for f in facts if isinstance(f, dict) and f.get("id")}
    periods = {p["id"]: p for p in article_ids(label, text)}
    cited_f, cited_n = id_list(item.get("cita_fatti")), id_list(item.get("cita_norma"))
    rec["cita_fatti"], rec["cita_norma"] = cited_f, cited_n
    bad_f = [i for i in cited_f if i not in by_id]
    bad_n = [i for i in cited_n if i not in periods]
    if bad_f:
        rec["reason"], rec["ids_failed"] = f"cita_fatti: fatto inesistente: {', '.join(bad_f[:6])}", True
        return rec
    assumed = [i for i in cited_f if by_id[i].get("certainty") == ASSUMED]     # the system's assumption: no fact
    if assumed:
        rec["reason"], rec["ids_failed"] = f"cita_fatti: assunzione del sistema, non un fatto: {', '.join(assumed)}", True
        return rec
    if bad_n:
        rec["reason"], rec["ids_failed"] = f"cita_norma: periodo non dell'articolo: {', '.join(bad_n[:6])}", True
        return rec
    if fit == SI and not cited_n:
        rec["reason"], rec["ids_failed"] = "cita_norma mancante", True
        return rec
    if fit in (NO, DIPENDE) and not cited_f:
        rec["reason"], rec["ids_failed"] = "cita_fatti mancante", True
        return rec
    passage = [periods[i]["text"] for i in cited_n]
    rec["passage"] = " … ".join(passage)
    rec["comma"] = periods[cited_n[0]]["comma"] if cited_n else ""
    rec["fact_quotes"] = [str(by_id[i].get("text") or "") for i in cited_f]
    if _sentences(_strip_own_reference(_unquoted(perche), label)) > 1:     # «art. 1819 c.c. Il …»
        rec["reason"] = "perché di più frasi"
        return rec
    named = fact_ids(perche, by_id)
    unknown = [i for i in named if i not in by_id]
    if unknown:
        rec["reason"] = f"fatto inesistente: {', '.join(unknown)}"
        return rec
    rec["facts"] = list(dict.fromkeys(cited_f + named))
    fact_texts = [str(by_id[i].get("text") or "") for i in rec["facts"]]
    from . import issue_records         # 79.19.40.60 (part 1): a cited piece grounds with its whole sentence
    if issue_records.whole_on() and any(f.get("part_of") is not None for f in by_id.values()):
        fact_texts = issue_records.whole_texts(list(by_id.values()), rec["facts"])
    ground = " ".join(passage + fact_texts + [str(norm.get("rubrica") or ""), str(norm.get("note") or "")])
    ids = by_id.keys() | set(named) | set(periods)
    plain = _strip_ids(_strip_own_reference(perche, label), ids)
    for pattern in config().get("quote_patterns") or []:            # a quote's words are words like any other
        plain = re.sub(pattern, lambda m: f" {m.group(1)} ", plain)
    extra = _ungrounded(plain, ground, _connectives())                          # (c)
    if fit in (NO, DIPENDE):        # a count or a restriction only as the cited periods' own
        have = set(_quantities(" ".join(passage)))
        extra += [w for w in _quantities(plain) if w not in have and w not in extra]
    if extra:
        rec["added_content"] = True
        rec["reason"] = f"contenuto non nei periodi citati, nei fatti o nella nota: {', '.join(extra[:6])}"
        return rec
    against = contradicted(plain, fact_texts)                                   # (c) the facts' polarity
    if against:
        rec["reason"] = f"{CONTRADICTS}: {', '.join(against[:6])}"
        return rec
    if fit == DIPENDE:                                                          # (d), as 79.13
        cond = " ".join(str(item.get("condizione") or "").split())
        rec["condizione"] = cond
        if not cond:
            rec["reason"] = "dipende senza condizione"
            return rec
        if not cond.endswith("?"):
            rec["reason"] = "condizione non è una domanda"
            return rec
        cond_ids = fact_ids(cond, by_id)
        if [i for i in cond_ids if i not in by_id]:
            rec["reason"] = f"condizione con fatto inesistente: {', '.join(i for i in cond_ids if i not in by_id)}"
            return rec
        cond_ground = " ".join([text] + [str(f.get("text") or "") for f in by_id.values()])
        cond_words = _strip_ids(_strip_own_reference(cond, label), by_id.keys() | set(periods))
        extra = _ungrounded(cond_words, cond_ground, _question_words())
        extra += [w for w in _quantities(cond_words) if w not in _quantities(" ".join(passage)) and w not in extra]
        if extra:
            rec["added_content"] = True
            rec["reason"] = f"condizione con contenuto non nel testo o nei fatti: {', '.join(extra[:6])}"
            return rec
        rec["touches"] = touches(cond, norm)                                    # (e)
    rec["verified"] = True
    return rec



def verify_numbers(item: Dict[str, Any], norm: Dict[str, Any], facts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """79.19.40.36 (part 1, FIT_BY_NUMBERS): a by-numbers item checked -- the verdict in the set, every id given (the
    case's sentences the call was given, the article's periods), a «si» with at least one of each, a «dipende» with its
    question. No word of the «motivo» or of the question is checked. The quoted fields are the cited ids' text."""
    rec = _record(norm)
    rec.update(by_numbers=True, motivo=str(item.get("motivo") or ""))
    if item.get(CONFLICT):
        rec["reason"] = f"giudizi contrastanti per la stessa norma: {', '.join(str(f) for f in item.get('fits') or [])}"
        return rec
    fit = _canon_fit(item.get("fit"))
    rec["fit"] = fit or (str(item.get("fit")) if item.get("fit") is not None else None)
    if fit is None:
        rec["reason"] = f"fit fuori schema: {item.get('fit')!r}"
        return rec
    label = str(norm.get("article") or "")
    by_id = {str(f.get("id")): f for f in facts if isinstance(f, dict) and f.get("id")
             and f.get("certainty") != ASSUMED}
    periods = {p["id"]: p for p in article_ids(label, str(norm.get("text") or ""))}
    cited_f, cited_n = id_list(item.get("cita_fatti")), id_list(item.get("cita_norma"))
    rec["cita_fatti"], rec["cita_norma"] = cited_f, cited_n
    bad_f = [i for i in cited_f if i not in by_id]
    bad_n = [i for i in cited_n if i not in periods]
    if bad_f:
        rec["reason"], rec["ids_failed"] = f"cita_fatti: fatto inesistente: {', '.join(bad_f[:6])}", True
        return rec
    if bad_n:
        rec["reason"], rec["ids_failed"] = f"cita_norma: periodo non dell'articolo: {', '.join(bad_n[:6])}", True
        return rec
    if fit == SI and not cited_f:
        rec["reason"], rec["ids_failed"] = "cita_fatti mancante", True
        return rec
    if fit == SI and not cited_n:
        rec["reason"], rec["ids_failed"] = "cita_norma mancante", True
        return rec
    passage = [periods[i]["text"] for i in cited_n]
    rec["passage"] = " … ".join(passage)
    rec["comma"] = periods[cited_n[0]]["comma"] if cited_n else ""
    rec["fact_quotes"] = [str(by_id[i].get("text") or "") for i in cited_f]
    rec["facts"] = list(cited_f)
    rec["perche"] = " ".join(" ".join(q.split()) for q in rec["fact_quotes"]) or rec["passage"]
    if fit == DIPENDE:
        cond = " ".join(str(item.get("condizione") or "").split())
        if not cond:
            rec["reason"] = "dipende senza condizione"
            return rec
        rec["condizione"] = cond if cond.endswith("?") else cond.rstrip(".;:, ") + "?"
        rec["touches"] = touches(rec["condizione"], norm)                       # (e): what it marks, not a check
    rec["verified"] = True
    return rec


# --- v79.19.15 (Part B): the verdict's state, by id -------------------------------------------------------------------
# The fit as the writer's second judge (interactive_flow.fit_second_judge, opinion_writer.material). A verdict is
#   verified       its «articolo» is a candidate by id (article_id: the article's token, as its period ids spell it --
#                  «Art. 640 c.p. (Truffa)» -> «640cp» -- or the token of the period ids it cites in cita_norma), and
#                  its cita_fatti names at least one case sentence by S-id (a fact given, never the system's
#                  assumption) or its perché holds QUOTE_MIN_WORDS consecutive words of the article's text or the case's
#                  text (quote_found: accents folded, punctuation out, lowercased);
#   verified_weak  the id, and neither the S-id nor the quote: a «no» counts only on a grade-2 article (a grade-3 one
#                  needs a verified «no» to leave the writer's material);
#   unverified     no id (or no verdict: a fit out of schema, the reply missing it): ignored.
# 79.15.0's string checks (verify: the cited periods' grounding, «perché mancante», «contenuto non nei periodi citati»)
# stay for the page's path and its printed effects; they no longer decide what the writer's judge counts.
STATE_VERIFIED, STATE_WEAK, STATE_UNVERIFIED, STATE_SKIPPED = "verified", "verified_weak", "unverified", "skipped"
# v79.19.34: a «no» whose own check failed on these (verify's reasons) is unverified -- never a removal, whatever its
# ids say (a «no» «verified» by its perché's six words with no fact cited had removed 27 / 28 L. 392/1978). v79.19.35
# (Flav): not «contenuto non nei periodi citati» -- a «no» names what the facts lack, so that check failed on 635 of 708
# «no» on the .34 run of the 76 and the fit stopped removing (53 -> 6); a «no» citing its facts stays verified
CHECK_FAILURES = ("cita_fatti mancante", "perché mancante")
CHECK_FAILED = "verifica"
CONTRADICTS = "contraddice il fatto nominato"           # 79.15.0's reason (verify, (c) the facts' polarity)
QUOTE_MIN_WORDS = 6
_ART_LEAD_RE = re.compile(r"^\s*(?:art(?:icolo|t)?\.?)\s*", re.IGNORECASE)


def article_id(raw: Any) -> str:
    """v79.19.15 (Part B): an echoed «articolo» as its id token (article_token) -- a leading «art.» / «articolo», a
    bracket, a rubrica after a dash or a colon and a trailing comma («co. 2», «comma 2») out: «Art. 640 c.p. (Truffa)»,
    «640 c.p. — Truffa», «640 c.p., co. 2» -> «640cp»."""
    s = " ".join(str(raw or "").split())
    s = re.sub(r"\([^)]*\)", " ", s)
    s = _ART_LEAD_RE.sub("", s)
    s = re.split(r"\s+[—–-]\s+|:\s", s)[0]
    s = re.sub(r",?\s+(?:co\.|comma)\s*\S+\s*$", "", s, flags=re.IGNORECASE)
    return article_token(s)


def cited_tokens(cita_norma: Any) -> List[str]:
    """v79.19.15 (Part B): the article tokens of the period ids a reply cites («A640cp.2» -> «640cp»), each once."""
    out: List[str] = []
    for x in id_list(cita_norma):
        m = re.fullmatch(r"A([0-9a-z]+)\.\d+", x)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def _plain_words(text: Any) -> List[str]:
    folded = unicodedata.normalize("NFKD", str(text or "").lower())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.findall(r"[0-9a-z]+", folded)


def quote_found(perche: Any, texts: Sequence[Any], n: int = QUOTE_MIN_WORDS) -> bool:
    """v79.19.15 (Part B): the perché holds n consecutive words of one of the texts (the article's, the case's) --
    accents folded, punctuation out, lowercased, every word counted."""
    words = _plain_words(perche)
    if len(words) < n:
        return False
    grams = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    for text in texts or []:
        t = _plain_words(text)
        if any(tuple(t[i:i + n]) in grams for i in range(len(t) - n + 1)):
            return True
    return False


def by_id(item: Any, norm: Dict[str, Any]) -> bool:
    """v79.19.15 (Part B): the verdict names this candidate by id -- its «articolo» (article_id) or the period ids it
    cites (cited_tokens) are the norm's token."""
    if not isinstance(item, dict):
        return False
    token = article_token(norm.get("article"))
    return bool(token) and (article_id(item.get("articolo", item.get("article"))) == token
                            or token in cited_tokens(item.get("cita_norma")))


def verdict_state(item: Any, norm: Dict[str, Any], facts: Sequence[Dict[str, Any]], case_text: str = "",
                  missing: str = "") -> Dict[str, Any]:
    """v79.19.15 (Part B): {"state", "failing" (the field that failed: "" verified), "why", "quote" (the perché's
    six words found)} of one verdict -- the rule above. missing: why there is no item (the reply left the norm out,
    the call failed): unverified, failing «giudizio»."""
    if missing or not isinstance(item, dict) or item.get(CONFLICT):
        why = missing or ("giudizi contrastanti" if isinstance(item, dict) else "giudizio non è un oggetto")
        return {"state": STATE_UNVERIFIED, "failing": "giudizio", "why": why, "quote": False}
    if _canon_fit(item.get("fit")) is None:
        return {"state": STATE_UNVERIFIED, "failing": "fit", "why": f"fit fuori schema: {item.get('fit')!r}",
                "quote": False}
    if not by_id(item, norm):
        return {"state": STATE_UNVERIFIED, "failing": "articolo",
                "why": f"articolo non tra i candidati per id: {item.get('articolo', item.get('article'))!r}",
                "quote": False}
    given = {str(f.get("id")): f for f in facts or [] if isinstance(f, dict) and f.get("id")}
    cited = [i for i in id_list(item.get("cita_fatti")) if i in given and given[i].get("certainty") != ASSUMED]
    if cited:
        return {"state": STATE_VERIFIED, "failing": "", "why": f"cita_fatti: {', '.join(cited[:6])}", "quote": False}
    if item.get(BY_NUMBERS_KEY):        # 79.19.40.36 (part 1): by ids alone -- the «motivo» is never read
        unknown = [i for i in id_list(item.get("cita_fatti")) if i not in given]
        why = f"cita_fatti: fatto inesistente: {', '.join(unknown[:6])}" if unknown else "cita_fatti mancante"
        return {"state": STATE_WEAK, "failing": "cita_fatti", "why": why, "quote": False}
    perche = str(item.get("perche") or item.get("perché") or "")
    texts = [norm.get("text") or "", case_text or " ".join(str(f.get("text") or "") for f in facts or []
                                                            if isinstance(f, dict))]
    if quote_found(perche, texts):
        return {"state": STATE_VERIFIED, "failing": "", "why": "perché: sei parole del testo", "quote": True}
    why = "perché mancante" if not perche.strip() else f"perché senza {QUOTE_MIN_WORDS} parole del testo"
    unknown = [i for i in id_list(item.get("cita_fatti")) if i not in given]
    why = (f"cita_fatti: fatto inesistente: {', '.join(unknown[:6])}" if unknown else "cita_fatti mancante") + \
        f"; {why}"
    return {"state": STATE_WEAK, "failing": "cita_fatti+perche", "why": why, "quote": False}


def no_check_failed(rec: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.34: a «no» whose reason (verify) is one of CHECK_FAILURES -- {"state": unverified, "failing": «verifica»,
    "why": the reason}; else {}."""
    reason = str(rec.get("reason") or "")
    if _canon_fit(rec.get("fit")) == NO and any(reason.startswith(x) for x in CHECK_FAILURES):
        return {"state": STATE_UNVERIFIED, "failing": CHECK_FAILED, "why": reason}
    return {}


def half_jobs(group: Sequence[int], caps: Sequence[int]) -> List[Tuple[List[int], List[int]]]:
    """v79.19.34: a timed-out call's retry, with half its material -- its norms in two halves (each its own call, each
    norm's bound as before); one norm: the same norm at half its bound (never below CALL_FLOOR_CHARS). [(the norms'
    indices, their bounds)]."""
    g, c = list(group), list(caps)
    if len(g) > 1:
        k = (len(g) + 1) // 2
        return [(g[:k], c[:k]), (g[k:], c[k:])]
    return [(g, [max(CALL_FLOOR_CHARS, x // 2) for x in c])]


def second_judge(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """v79.19.15 (Part B): {article: {"fit", "state", "failing", "why", "contradicts"}} of every judged norm (a skipped
    one out); «contradicts»: 79.15.0's check found the perché against the very fact it names (CONTRADICTS)."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in result.get("judgments") or []:
        if rec and rec.get("state") and rec["state"] != STATE_SKIPPED:
            out[str(rec.get("article") or "")] = {"fit": _canon_fit(rec.get("fit")), "state": rec["state"],
                                                  "failing": rec.get("failing") or "", "why": rec.get("why") or "",
                                                  "contradicts": str(rec.get("reason") or "").startswith(CONTRADICTS)}
    return out


def counts_for_no(verdict: Optional[Dict[str, Any]], grade: Any, procedure: bool = False) -> bool:
    """v79.19.15 (Part B): a «no» that removes the article from the writer's material. v79.19.15 (release, the fit
    guards): (1) a verified «no» only -- a verified_weak verdict never removes anything, at any grade; (2) never a
    grade-3 record; (3) never a procedure article (procedure: opinion_writer.procedure_article -- the procedural codes,
    d.lgs. 150/2011, d.lgs. 274/2000, a record that entered by the rito's road; on the writer's path the fit does not
    judge them at all). A verified «no» still removes a grade-2 substantive record."""
    if not verdict or verdict.get("fit") != NO or verdict.get("state") != STATE_VERIFIED or procedure:
        return False
    try:
        return int(grade) != 3
    except (TypeError, ValueError):
        return True


# --- the call ---------------------------------------------------------------------------------------------------------

def base_kwargs() -> Dict[str, Any]:
    """The bind kwargs every step that borrows the fit's body shares: temperature 0, the reply's budget, thinking off
    (Qwen3's chat template: enable_thinking=False -- ai_chat's no-reasoning body); v79.19.24: under DETERMINISTIC_CALLS
    the seed too (deterministic_calls.sampling). 79.19.40.38 (part 1): never a reply format -- the line step
    (line_step.request_kwargs) and the analysis step (analysis_step.request_kwargs) start from here, and the fit's
    json_object, inherited through request_kwargs on 79.19.40.36, made the line step's reply an object where it reads an
    array («la risposta non è un array JSON di ruoli», 16 runs of 16)."""
    return {"temperature": 0, "max_tokens": int(config().get("max_tokens") or 1800),
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, **deterministic_calls.sampling(0)}


def request_kwargs() -> Dict[str, Any]:
    """The fit call's own bind kwargs: base_kwargs, and under FIT_BY_NUMBERS its reply format (json_object, 79.19.40.36
    part 1) -- the fit's alone: no other step reads this."""
    out = {**base_kwargs(),
           **({"response_format": dict(BY_NUMBERS_FORMAT)} if by_numbers_on() else {})}      # 79.19.40.36 (part 1)
    if reasoning_on():                  # 79.19.40.68 (D): reasoning on, its budget added -- this call's kwargs only
        from .ai_chat import thinking_body
        out["extra_body"] = thinking_body()
        out["max_tokens"] = int(out["max_tokens"]) + reasoning_tokens()
    return out


def _default_call(messages: List[Any], kwargs: Dict[str, Any]) -> str:
    """The repo's chat model (ai_chat.chat_model, the env's LLM_* config) bound to the kwargs; the reply without its
    reasoning (ai_chat._reply_text), the call on the request's stage meter."""
    from . import ai_chat
    ai_chat._stage_count()
    started = time.time()
    from . import judging_fixed         # 79.19.40.60 (part 2): at 0 and the seed, observed (switch on)
    kwargs = judging_fixed.fixed_kwargs(kwargs)
    judging_fixed.observe(kwargs)
    response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
    ai_chat._stage_call("applicability_fit", started, response)
    return ai_chat._reply_text(response, kwargs.get("max_tokens"))


def batches(items: Sequence[Any], size: int) -> List[List[Any]]:
    """The items in ceil(n / size) batches of near-equal length (30 by 8: 8, 8, 7, 7), order kept."""
    items = list(items)
    if not items:
        return []
    size = max(1, int(size))
    k = -(-len(items) // size)
    base, extra = divmod(len(items), k)
    out, i = [], 0
    for j in range(k):
        n = base + (1 if j < extra else 0)
        out.append(items[i:i + n])
        i += n
    return out


def fact_label(fact: Dict[str, Any]) -> str:
    labels = config().get("fact_labels") or {}
    return labels.get(str(fact.get("certainty") or ""), labels.get("_default", "allegazione"))


def _norm_text(norm: Dict[str, Any]) -> str:
    """The norm's block as the prompt numbers it, uncut: its article, rubrica and numbered periods."""
    lines = [f"ARTICOLO: {norm.get('article')}", f"Rubrica: {norm.get('rubrica') or '(nessuna)'}",
             "Testo (periodi numerati):"]
    for period in article_ids(norm.get("article"), str(norm.get("text") or "")):   # v79.15.0 (item 3): cita_norma's
        lines.append(f"[{period['id']}] {period['text']}")
    return "\n".join(lines)


def call_caps(norms: Sequence[Dict[str, Any]]) -> List[int]:
    """v79.19.15 (release): each norm's bound in one call -- max_article_chars, lowered for the longest blocks first
    (an even share of what the shorter ones leave) so that the call's blocks hold at most max_call_chars in all; never
    below CALL_FLOOR_CHARS. No max_call_chars (0): max_article_chars each, as before."""
    cfg = config()
    per = int(cfg.get("max_article_chars") or 6000)
    total = int(cfg.get("max_call_chars") or 0)
    sizes = [min(per, len(_norm_text(n))) for n in norms]
    caps = [per] * len(sizes)
    if not total or sum(sizes) <= total:
        return caps
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    left = total
    for k, i in enumerate(order):
        share = left // (len(order) - k)
        if sizes[i] > share:
            for j in order[k:]:
                caps[j] = max(CALL_FLOOR_CHARS, share)
            break
        left -= sizes[i]
    return caps


CALL_FLOOR_CHARS = 800


def _norm_block(norm: Dict[str, Any], with_schema: bool, cap: Optional[int] = None) -> str:
    cap = int(cap if cap is not None else config().get("max_article_chars") or 6000)
    block = _norm_text(norm)
    if len(block) > cap:
        logger.info("applicability: %s text cut at %d characters in the prompt", norm.get("article"), cap)
        block = block[:cap] + " […]"
    schema = norm.get("schema") if with_schema else None
    if isinstance(schema, dict) and (schema.get("tipo") or schema.get("rapporto")):
        tipo = schema.get("tipo")
        tipo = ", ".join(str(t) for t in tipo) if isinstance(tipo, (list, tuple)) else str(tipo or "")
        block += (f"\nContesto dello schema (solo contesto, non il giudizio): tipo: {tipo or '-'}; "
                  f"rapporto: {schema.get('rapporto') or '-'}")
    from . import card_checks       # 79.19.40.50 (CARD_AT_FIT): the article's card, when it has one
    card = card_checks.card_block(norm.get("article"))
    if card:
        block += "\n" + card
    return block


def build_messages(norms: Sequence[Dict[str, Any]], facts: Sequence[Dict[str, Any]], role: str,
                   frame_context: str = "", caps: Optional[Sequence[int]] = None) -> List[Any]:
    """[system, human] for one batch: the norms, the facts (id, label, text), the role. v79.14.0: frame_context -- the
    verified case frame as context (case_frame.fit_context, CASE_FRAME on), first in the human message; "" adds
    nothing (the message is 79.13.0's). v79.19.15 (release): caps -- each norm's bound (call_caps); None:
    max_article_chars each."""
    from langchain_core.messages import HumanMessage, SystemMessage
    with_schema = _es().enabled()
    if by_numbers_on():         # 79.19.40.36 (part 1): the note facts check's sentences -- no system assumption
        facts = [f for f in facts if f.get("certainty") != ASSUMED]
    facts_txt = "\n".join(f"{f.get('id')} [{fact_label(f)}] {' '.join(str(f.get('text') or '').split())}"
                          for f in facts)
    human = (f"RUOLO DEL CLIENTE: {role or 'non indicato'}\n\nFATTI:\n{facts_txt}\n\nNORME CANDIDATE:\n\n"
             + "\n\n".join(_norm_block(n, with_schema, caps[i] if caps else None) for i, n in enumerate(norms)))
    from . import card_checks       # 79.19.40.50 (CARD_AT_FIT): one line, only in a batch with a card
    rule = card_checks.fit_rule(norms)
    if rule:
        human += "\n\n" + rule
    if frame_context:
        human = f"{frame_context}\n\n{human}"
    return [SystemMessage(content=prompt_system()), HumanMessage(content=human)]


def parse_reply(raw: Any) -> List[Dict[str, Any]]:
    """The reply's judgment items; ValueError when it holds no JSON or no list of them."""
    from .llm_reply import parse_json_reply
    data = parse_json_reply(raw if isinstance(raw, str) else str(raw or ""))
    if isinstance(data, dict):
        data = data.get("giudizi", data.get("judgments"))
    if not isinstance(data, list):
        raise ValueError("no list of judgments in the reply")
    return data


def article_key(raw: Any) -> Tuple[str, str]:
    """(number, compact code) of an «articolo» as a model may echo it: «Art. 1819 c.c.», «articolo 1819 c.c.»,
    «1819 cc», «1819 c.c. (Restituzione rateale)» -> ("1819", "cc"); a bare «1819» -> ("1819", "")."""
    s = " ".join(str(raw or "").split())
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"^\s*(?:art(?:icolo|t)?\.?)\s*", "", s, flags=re.IGNORECASE).strip(" ,;:-–—")
    m = re.match(r"^(\S+?)[.,]?(?:\s+(.*))?$", s)
    if not m:
        return "", ""
    return m.group(1).lower(), _code_key(re.sub(r"\s+co\.\s*\S+\s*$", "", m.group(2) or ""))


CONFLICT = "_conflict"


def _match(items: List[Any], norms: Sequence[Dict[str, Any]]) -> Dict[int, Any]:
    """{norm index: its item} by the item's «articolo»: the norm's label (as element_schemas.norm_label reads both), or
    its number and code however spelt (article_key: «Art. 1819 c.c.», «1819 cc», a rubrica in brackets), or its number
    alone when one norm of the batch has it. A second item for the same norm with the same fit ignored; with another
    fit, the norm's judgments contradict each other: {CONFLICT: True} (the norm unjudged, logged)."""
    es = _es()
    keys: Dict[Any, int] = {}
    numbers: Dict[str, List[int]] = {}
    for i, n in enumerate(norms):
        keys.setdefault(es.norm_label(n.get("article")), i)
        keys.setdefault(" ".join(str(n.get("article") or "").lower().split()), i)
        num, code = article_key(n.get("article"))
        keys.setdefault((num, code), i)
        numbers.setdefault(num, []).append(i)
    out: Dict[int, Any] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        raw = it.get("articolo", it.get("article"))
        i = keys.get(es.norm_label(raw), keys.get(" ".join(str(raw or "").lower().split())))
        if i is None:
            num, code = article_key(raw)
            i = keys.get((num, code))
            if i is None and len(numbers.get(num) or []) == 1:
                only = numbers[num][0]
                if not code or code == article_key(norms[only].get("article"))[1] or \
                        not article_key(norms[only].get("article"))[1]:
                    i = only
                elif not re.fullmatch(r"c[cp]{1,2}", code):     # a code the batch's norm spells otherwise
                    i = only
        if i is None:               # v79.19.15 (Part B): by the period ids it cites, when they name one candidate
            hit = [j for j, n in enumerate(norms) if article_token(n.get("article")) in cited_tokens(it.get("cita_norma"))]
            i = hit[0] if len(hit) == 1 else None
        if i is None:
            continue
        if i not in out:
            out[i] = it
        elif isinstance(out[i], dict) and not out[i].get(CONFLICT) and \
                _canon_fit(out[i].get("fit")) != _canon_fit(it.get("fit")):
            out[i] = {CONFLICT: True, "articolo": raw, "fits": [out[i].get("fit"), it.get("fit")]}
    return out


def call_batch(norms: Sequence[Dict[str, Any]], facts: Sequence[Dict[str, Any]], role: str,
               call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
               frame_context: str = "", caps: Optional[Sequence[int]] = None,
               refusals: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One call: {"status": ok | failed | malformed, "seconds", "items": {norm index: item}, "error", "chars" (v79.19.15
    release: the prompt's characters)}. caps: each norm's bound (call_caps). 79.19.40.35 (part 7): refusals -- each
    norm's first reply refused for its form, the reason closing the message (REASK_NOTE)."""
    started = time.time()
    messages = build_messages(norms, facts, role, frame_context, caps)
    if refusals:
        from langchain_core.messages import HumanMessage
        messages.append(HumanMessage(content=REASK_NOTE + "\n" + "\n".join(
            f"- art. {n.get('article')}: {why}" for n, why in zip(norms, refusals))))
    chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
    try:
        reply = (call or _default_call)(messages, request_kwargs())
    except Exception as exc:    # noqa: BLE001 -- the batch's norms keep the current path
        return {"status": "failed", "seconds": time.time() - started, "items": {},
                "error": f"{type(exc).__name__}: {exc}"[:300], "chars": chars}
    try:
        items = parse_reply(reply)
    except Exception as exc:    # noqa: BLE001
        return {"status": "malformed", "seconds": time.time() - started, "items": {}, "error": str(exc)[:300],
                "chars": chars}
    if by_numbers_on():         # 79.19.40.36 (part 1): the by-numbers keys read as the fit's own
        items = [numbers_item(x) for x in items]
    return {"status": "ok", "seconds": time.time() - started, "items": _match(items, norms), "error": "",
            "chars": chars}


# --- the step ---------------------------------------------------------------------------------------------------------

def empty_counters() -> Dict[str, int]:
    return {k: 0 for k in COUNTERS}


def calls_each_timed(jobs: Sequence[Callable[[], Dict[str, Any]]], workers: int, deadline: float
                     ) -> List[Dict[str, Any]]:
    """v79.19.26: the fit's calls (each job a call_batch), at most `workers` in flight, each with `deadline` seconds of
    its own from its own start -- no limit the calls share: a call not back by then is abandoned (status «timeout»; a
    late reply is never read) and its place goes to the next job. The results in the jobs' order."""
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    queue = list(range(len(jobs)))
    live: Dict[Any, Tuple[int, float]] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, len(jobs)), thread_name_prefix="applicability")    # an abandoned
    try:                                                                       # call holds its thread, never a place
        while queue or live:
            while queue and len(live) < max(1, workers):
                j = queue.pop(0)
                live[pool.submit(contextvars.copy_context().run, jobs[j])] = (j, time.time())
            soonest = min(t for _, t in live.values()) + deadline
            done, _ = _wait(list(live), timeout=max(0.0, soonest - time.time()), return_when=FIRST_COMPLETED)
            now = time.time()
            for fut, (j, t) in list(live.items()):
                if fut in done:
                    results[j] = fut.result()
                elif now - t >= deadline:
                    results[j] = {"status": "timeout", "seconds": now - t, "items": {}, "error": f"oltre {deadline} s"}
                else:
                    continue
                del live[fut]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return results


def reask_form(norms, facts, role, call, frame_context, records, sendable, cfg, deadline, workers, case_text
               ) -> Dict[str, Any]:
    """79.19.40.35 (part 7): the norms whose reply verify refused for its form asked once more (batches of the config's
    size, each call within the deadline), the reason closing the message; a second reply verified replaces the record
    («reasked»); refused too or not back: the first record kept, marked «fit_unverified», state unverified (no effect).
    records changed in place; {"calls": the calls' log lines, "asked": the norms' indices}."""
    asked = [i for i in sendable if records[i] is not None and not records[i].get("verified")
             and discard_kind(records[i].get("reason")) == "form"]
    groups = batches(asked, cfg.get("batch_size") or 8)
    jobs = [(lambda g=g: call_batch([norms[i] for i in g], facts, role, call, frame_context,
                                    call_caps([norms[i] for i in g]), [records[i]["reason"] for i in g]))
            for g in groups]
    results = calls_each_timed(jobs, workers, deadline) if jobs else []
    calls = []
    for j, (g, res) in enumerate(zip(groups, results)):
        calls.append({"batch": j, "reask": True, "norms": len(g), "seconds": round(res["seconds"], 3),
                      "status": res["status"], "error": res["error"], "deadline_s": deadline, "chars": res.get("chars")})
        for k, i in enumerate(g):
            first = records[i]
            item = res["items"].get(k) if res["status"] == "ok" else None
            second = None
            if item is not None:
                second = verify(item, norms[i], facts, case_text)
                second.update(verdict_state(item, norms[i], facts, case_text))
                failed = no_check_failed(second)
                if failed and second.get("state") != STATE_UNVERIFIED:
                    second.update(failed)
            if second is not None and second.get("verified"):
                records[i] = {**second, "reasked": True, "first_reason": first.get("reason")}
                continue
            why = (second or {}).get("reason") or {"ok": "giudizio mancante nella risposta", "malformed":
                                                   "risposta non JSON", "failed": "chiamata fallita",
                                                   "timeout": "chiamata oltre il tempo"}.get(res["status"], "")
            first.update(reasked=True, fit_unverified=True, second_reason=why, state=STATE_UNVERIFIED,
                         failing="forma", why=f"rifiutato per la forma due volte: {first.get('reason')}; {why}")
    return {"calls": calls, "asked": asked}


def judge(norms: Sequence[Dict[str, Any]], facts: Sequence[Dict[str, Any]], role: str = "",
          call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
          started: Optional[float] = None, frame_context: str = "", case_text: str = "") -> Dict[str, Any]:
    """The step over the admitted candidates. norms: [{article, text, rubrica, note?, elements?, schema?}]; facts:
    [{id, text, certainty}]; role: the client's. Every norm gets a record (judgments, input order; by_article); only a
    verified one may have an effect -- the caller's. No facts: nothing is sent (every record «nessun fatto»).
    started: when the caller's step began (build B: the flow's, its inputs read) -- the step's total_s counts from
    then (v79.19.26: not the deadline -- each call has «deadline_s» of its own, calls_each_timed).
    frame_context: v79.14.0 -- the verified case frame as the calls' context (case_frame.fit_context); "" none.
    case_text: unused since v79.15.0 (item 3: the fit verified by ids; kept for the callers)."""
    t0 = started if started is not None else time.time()
    cfg = config()
    counters = empty_counters()
    log: List[Dict[str, Any]] = []
    records: List[Optional[Dict[str, Any]]] = [None] * len(norms)
    facts = [f for f in facts or [] if isinstance(f, dict) and f.get("id") and str(f.get("text") or "").strip()]
    sendable = []
    for i, n in enumerate(norms):
        if not str(n.get("text") or "").strip() or not facts:
            rec = _record(n)
            rec["reason"] = "testo dell'articolo mancante" if facts else "nessun fatto"
            rec.update(state=STATE_SKIPPED, failing="", why=rec["reason"], quote=False)    # v79.19.15 (Part B)
            records[i] = rec
            counters["fit_skipped"] += 1
        else:
            sendable.append(i)
    calls: List[Dict[str, Any]] = []
    groups = batches(sendable, cfg.get("batch_size") or 8)
    counters["fit_judged"] = len(sendable)
    capped = {"max_call_chars": int(cfg.get("max_call_chars") or 0), "calls_capped": 0, "chars_cut": 0,
              "norms_cut": []}
    if groups:
        deadline = float(cfg.get("deadline_s") or 20)           # v79.19.26: each call's own
        if reasoning_on():                                      # 79.19.40.68 (D): the reasoning call's own deadline
            deadline = reasoning_deadline_s()
        workers = deterministic_calls.workers(max(1, min(int(cfg.get("concurrency") or 4), len(groups))))
        # v79.19.15 (release): each call's material bounded (call_caps) -- the case never skipped; what it cuts logged
        per = int(cfg.get("max_article_chars") or 6000)
        caps_of, cut_of = [], []
        for g in groups:
            caps = call_caps([norms[i] for i in g])
            full = [min(per, len(_norm_text(norms[i]))) for i in g]
            cut = {str(norms[i].get("article")): f - c for i, f, c in zip(g, full, caps) if f > c}
            caps_of.append(caps)
            cut_of.append(cut)
            if cut:
                capped["calls_capped"] += 1
                capped["chars_cut"] += sum(cut.values())
                capped["norms_cut"] += list(cut)
        jobs = [(lambda g=g, j=j: call_batch([norms[i] for i in g], facts, role, call, frame_context, caps_of[j]))
                for j, g in enumerate(groups)]
        first = calls_each_timed(jobs, workers, deadline)
        # v79.19.34: a timed-out call retried once with half its material (half_jobs) before its norms count as
        # unverified -- the halves' items read back into the call's own order; a half not back in time is a timeout
        retry = [(j, part) for j, res in enumerate(first) if res["status"] == "timeout"
                 for part in half_jobs(groups[j], caps_of[j])]
        retried_calls: List[Dict[str, Any]] = []
        for j in {j for j, _ in retry}:
            first[j] = {**first[j], "retried": True}
        if retry:
            again = calls_each_timed([(lambda part=part: call_batch([norms[i] for i in part[0]], facts, role, call,
                                                                   frame_context, part[1])) for _, part in retry],
                                     workers, deadline)
            for (j, (part, _caps)), res in zip(retry, again):
                counters["fit_retried_calls"] += 1
                counters["fit_retry_timeouts"] += int(res["status"] == "timeout")
                retried_calls.append({"batch": j, "retry": True, "norms": len(part),
                                      "seconds": round(res["seconds"], 3), "status": res["status"],
                                      "error": res["error"], "deadline_s": deadline, "chars": res.get("chars")})
                if res["status"] != "ok":
                    continue
                got = first[j]
                if got["status"] == "timeout":
                    got = first[j] = {**got, "status": "ok", "items": {}}
                for k, i in enumerate(part):
                    if res["items"].get(k) is not None:
                        got["items"][groups[j].index(i)] = res["items"][k]
                        counters["fit_retry_recovered"] += 1
        for j, (g, res) in enumerate(zip(groups, first)):
            counters["fit_calls"] += 1
            counters["fit_timeouts"] += int(res["status"] == "timeout" or bool(res.get("retried")))
            if res["status"] in ("failed", "timeout"):
                counters["fit_failed_calls"] += 1
            if res["status"] != "ok":
                logger.warning("applicability: batch %d (%d norms) %s: %s", j, len(g), res["status"], res["error"])
            calls.append({"batch": j, "norms": len(g), "seconds": round(res["seconds"], 3),
                          "status": "timeout" if res.get("retried") else res["status"], "error": res["error"],
                          "deadline_s": deadline, "chars": res.get("chars"), "chars_cut": sum(cut_of[j].values()),
                          "norms_cut": sorted(cut_of[j]), **({"retried": True} if res.get("retried") else {})})
            for k, i in enumerate(g):
                item = res["items"].get(k)
                if item is None:
                    rec = _record(norms[i])
                    rec["reason"] = "chiamata oltre il tempo, anche ripetuta" if res.get("retried") else \
                        {"ok": "giudizio mancante nella risposta", "malformed": "risposta non JSON",
                         "failed": "chiamata fallita", "timeout": "chiamata oltre il tempo"}[res["status"]]
                    rec.update(verdict_state(None, norms[i], facts, case_text, missing=rec["reason"]))
                else:
                    rec = verify(item, norms[i], facts, case_text)
                    rec.update(verdict_state(item, norms[i], facts, case_text))     # v79.19.15 (Part B)
                    failed = no_check_failed(rec)                                   # v79.19.34
                    if failed and rec.get("state") != STATE_UNVERIFIED:
                        counters["fit_no_check_failed"] += 1
                        rec.update(failed)
                records[i] = rec
        from . import judging_fixed     # 79.19.40.60 (part 2, JUDGING_FIXED): a timed-out batch, retried, said
        if judging_fixed.enabled():
            for j, (g, res) in enumerate(zip(groups, first)):
                if res.get("retried"):
                    arts = [str(norms[i].get("article") or "") for i in g]
                    left = [str(norms[i].get("article") or "") for k, i in enumerate(g)
                            if res["items"].get(k) is None]
                    judging_fixed.timeout("fit", arts, True, not left, left)
        calls += retried_calls                     # v79.19.34: the retries after the calls they repeat
        numbers = by_numbers_on()                   # 79.19.40.36 (part 1): the first replies refused for their form
        form_refused = [i for i in sendable if numbers and records[i] is not None and not records[i].get("verified")
                        and discard_kind(records[i].get("reason")) == "form"]
        if form_reask_on() or numbers:              # 79.19.40.35 (part 7): a form refusal asked once more
            reask = reask_form(norms, facts, role, call, frame_context, records, sendable, cfg, deadline, workers,
                               case_text)
            calls += reask["calls"]
    if not groups:
        form_refused = []
    sent = set(sendable)
    states: List[Dict[str, Any]] = []
    by_failing: Dict[str, int] = {}
    depends = form_depends_on()             # 79.19.40.68 (B)
    turned: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        if i not in sent:
            log.append({"article": rec["article"], "reason": rec["reason"]})
            continue
        if rec.get("state") is None:            # a batch never back (the pool shut): no verdict
            rec.update(verdict_state(None, norms[i], facts, case_text, missing=rec.get("reason") or "nessuna risposta"))
        if depends and form_rejected(rec):      # 79.19.40.68 (B): rejected on its form -- «dipende» for every reader
            turned.append(as_depends(rec))
            counters["fit_form_rejected"] = counters.get("fit_form_rejected", 0) + 1
            states.append({"article": rec["article"], "fit": DIPENDE, "state": rec["state"],
                           "failing": rec["failing"], "why": rec.get("why") or "", "fit_was": rec["fit_was"]})
            if rec["failing"]:
                by_failing[rec["failing"]] = by_failing.get(rec["failing"], 0) + 1
            counters["fit_unverified"] += 1
            log.append({"article": rec["article"], "reason": rec["reason"]})
            continue
        short = {STATE_VERIFIED: "verified", STATE_WEAK: "weak", STATE_UNVERIFIED: "unverified"}[rec["state"]]
        counters[f"fit_state_{short}"] += 1                                    # v79.19.15 (Part B)
        if rec["failing"]:
            by_failing[rec["failing"]] = by_failing.get(rec["failing"], 0) + 1
        states.append({"article": rec["article"], "fit": _canon_fit(rec.get("fit")), "state": rec["state"],
                       "failing": rec["failing"], "why": rec.get("why") or ""})
        if rec["verified"]:
            counters[f"fit_{rec['fit']}"] += 1
            counters["fit_no_verified"] += int(rec["fit"] == NO)           # v79.14.2 (A)
        else:
            counters["fit_unverified"] += 1
            if rec["added_content"]:
                counters["fit_added_content"] += 1
            if rec.get("ids_failed"):                                         # v79.15.0 (item 3)
                counters["fit_unverified_ids"] += 1
                counters["fit_no_unverified_ids"] += int(_canon_fit(rec.get("fit")) == NO)
            log.append({"article": rec["article"], "reason": rec["reason"]})
            logger.info("applicability: %s unverified: %s", rec["article"], rec["reason"])
            _log("applicability_fit_discard", {"article": rec["article"], "reason": rec["reason"],
                                               "fit": rec["fit"], "perche": rec["perche"][:300],
                                               **({"kind": discard_kind(rec["reason"])}
                                                  if form_reask_on() or by_numbers_on() else {}),
                                               **({"motivo": str(rec.get("motivo") or "")[:300]}
                                                  if by_numbers_on() else {})})
    total = time.time() - t0
    result = {"prompt_hash": prompt_hash(), "judgments": records,
              "by_article": {str(r["article"]): r for r in records if r is not None},
              "counters": counters, "timing": {"total_s": round(total, 3), "calls": calls, "call_cap": capped},
              "log": log,
              "by_failing": by_failing,
              **({"form_depends": turned} if depends else {})}                    # 79.19.40.68 (B)
    from .feature_flags import recording as _recording
    if _recording():                        # 79.19.40.68: the run's calls, for the answer's record
        _RUNS.append(_run_summary(calls, total, deadline if groups else None, len(sendable)))
    _log("applicability_fit_states", {"states": states, "by_failing": by_failing})      # v79.19.15 (Part B)
    if form_reask_on() or by_numbers_on():         # 79.19.40.35 (part 7); 79.19.40.36 (part 1)
        result["reasked"] = sum(1 for r in records if r is not None and r.get("reasked"))
        result["unverified"] = sum(1 for r in records if r is not None and r.get("fit_unverified"))
    numbers_log: Dict[str, Any] = {}
    if by_numbers_on():         # 79.19.40.36 (part 1): the verdicts in form, by value
        verdicts: Dict[str, int] = {}
        for r in records:
            if r is not None and r.get("verified"):
                verdicts[str(r.get("fit"))] = verdicts.get(str(r.get("fit")), 0) + 1
        numbers_log = {"by_numbers": True, "verdicts": verdicts, "form_refused": len(form_refused)}
        result.update(numbers_log)
    _log("applicability_fit", {"prompt_hash": result["prompt_hash"], "counters": counters,
                               "total_s": result["timing"]["total_s"], "calls": calls, "call_cap": capped,
                               **numbers_log,
                               **({"reasked": result["reasked"], "unverified": result["unverified"]}
                                  if form_reask_on() or by_numbers_on() else {})})
    return result


# --- build B: the step's inputs and effects in the flow ---------------------------------------------------------------
# What a verified judgment does (interactive_flow.applicability_fit runs the step, once per answer, on the admitted
# candidates, after the family gate and the cap and before decomposition):
#   no       the norm out of the records, the topics (hence the candidates, §4, the writer's rows, the anchors), the
#            decomposition's routes (never back: state["fit_removed"], read as dead by every later step and answer) --
#            unless the user names it or the text charges it: then kept, the judgment the defence's contest;
#   si       nothing;
#   dipende  the norm kept, the elements the condizione touches marked «fit_open» (issue_records.settle: «da provare»
#            whatever any later grading says), the condizione printed in §10 as the user's question;
#   an unverified judgment: nothing.

# my drafts (v79.13.0): the reader's wording of the judgment's effects
FIT_CONTEST_TESI = "L'art. {art} non governa i fatti narrati: {perche}"
FIT_CONTEST_ARGUMENT = {
    "pro": "Si fonda sul testo della norma ({passage}) letto sui fatti narrati",
    "contro": "{who} sosterrà che la norma governa i fatti narrati",
    "argomento": "Il giudizio di applicabilità sul testo della norma: {perche}"}
FIT_OBJECTION = ("{who} potrà sostenere che l'art. {art} non governa i fatti narrati: {perche}",
                 "Il punto si decide sul testo della norma ({passage}) e sui fatti che restano da provare")
# v79.14.2 (A), my drafts: a «no» resting on the facts it quotes, with no passage of the article quoted
FIT_CONTEST_PRO_FACTS = "Si fonda sui fatti narrati ({facts}) letti sul testo della norma"
FIT_OBJECTION_ANSWER_FACTS = "Il punto si decide sui fatti narrati ({facts}) e su quelli che restano da provare"
FIT_QUESTION = "Art. {art}: {question}"
FIT_PROSE_TITLE = "Norme di cui si contesta l'applicabilità ai fatti"     # v79.13.0 (review): the prose answer's block
FIT_OPEN_ROW = "dipende dalla risposta a: {question}"
FIT_OPEN_WHY = "resta da provare: dipende dalla risposta a «{question}»"
FIT_REMOVED_TRACE = "giudicato non applicabile ai fatti (giudizio di applicabilità)"   # the nightly's ranked trace
FLOW_COUNTERS = ("fit_judged", "fit_si", "fit_no", "fit_dipende", "fit_unverified", "fit_added_content",
                 "fit_skipped", "fit_calls", "fit_failed_calls", "fit_timeouts", "norms_removed_by_fit",
                 "fit_kept_named", "fit_added_content_in_effects", "fit_seconds",
                 "fit_no_verified", "fit_removed",                                 # v79.14.2 (A)
                 "fit_unverified_ids", "fit_no_unverified_ids", "fit_protected_kept",   # v79.15.0 (item 3)
                 "fit_state_verified", "fit_state_weak", "fit_state_unverified",      # v79.19.15 (Part B)
                 "fit_retried_calls", "fit_retry_recovered", "fit_retry_timeouts", "fit_no_check_failed")  # v79.19.34


def _quoted(parts: Iterable[Any]) -> str:
    return "; ".join(f"«{' '.join(str(x).split())}»" for x in parts or [] if str(x or "").strip())


def contest_pro(item: Dict[str, Any]) -> str:
    """The kept norm's contest, its «pro»: on the article's quoted passage (FIT_CONTEST_ARGUMENT «pro»), else -- v79.14.2
    (A), a «no» quoting only the facts -- on the facts it quotes (FIT_CONTEST_PRO_FACTS)."""
    if item.get("passage") or not item.get("fact_quotes"):
        return FIT_CONTEST_ARGUMENT["pro"].format(passage=f"«{item.get('passage') or ''}»")
    return FIT_CONTEST_PRO_FACTS.format(facts=_quoted(item.get("fact_quotes")))


def objection_answer(item: Dict[str, Any]) -> str:
    """The other side's objection, its answer: on the article's quoted passage (FIT_OBJECTION's), else -- v79.14.2 (A)
    -- on the facts the «no» quotes (FIT_OBJECTION_ANSWER_FACTS)."""
    if item.get("passage") or not item.get("fact_quotes"):
        return FIT_OBJECTION[1].format(passage=f"«{item.get('passage') or ''}»")
    return FIT_OBJECTION_ANSWER_FACTS.format(facts=_quoted(item.get("fact_quotes")))


def printable(text: Any, known: Iterable[str] = ()) -> str:
    """A perché or a condizione as the reader reads it: a parenthesis of fact ids alone dropped («(S1, S3)»), a bare
    id «il fatto narrato», the spaces tidied. The quoted passages are kept as they are."""
    s = " ".join(str(text or "").split())
    ids = r"(?:{p})".format(p=config()["fact_id_pattern"].replace("\\b", ""))
    for k in sorted({str(x) for x in known if x}, key=len, reverse=True):
        ids += rf"|(?:{re.escape(k)})"
    s = re.sub(rf"\s*\(\s*(?:fatt[oi]\s+)?(?:{ids})(?:\s*(?:,|e|ed|;)\s*(?:{ids}))*\s*\)", "", s)
    s = re.sub(rf"(?<![\w«-])(?:fatt[oi]\s+)?(?:{ids})(?![\w»-])", "il fatto narrato", s)
    s = re.sub(r"\s+([.,;:?])", r"\1", s)
    return s.strip()


_LEAD_RE = re.compile(r"^(L['’]|Un['’]|(?:Il|Lo|La|I|Gli|Le|Un|Uno|Una|Non|Nel|Nella|Nei|Negli|Nelle|Per|Poiché|"
                      r"Perché|Secondo|Dal|Dalla|Dai|Del|Della|Dei|Questo|Questa|Qui|Nessun|Nessuna|Mentre|Anche)"
                      r"(?=\W))")


def clause(text: Any) -> str:
    """A printable perché after a colon: its leading article or connective lowercased («Il prestito …» -> «il prestito
    …»), a name or a quote left as it is; the final full stop out."""
    s = str(text or "").strip().rstrip(".")
    return _LEAD_RE.sub(lambda m: m.group(1).lower(), s, count=1)


def norm_input(label: str, row: Optional[Dict[str, Any]], rec: Optional[Dict[str, Any]] = None,
               rows: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """One candidate as the step reads it: {article, text (the row's, footnotes out), rubrica, note (reviewed_note),
    elements (the record's requisites: id, testo), schema (the record's schema summary, else the row's -- ELEMENT_SCHEMAS
    on only: context, never the verdict)}."""
    rec = rec or {}
    sec = (row or {}).get("s") or {}
    text = str(sec.get("plain_text") or "")
    try:
        from . import rule_quote
        text = rule_quote.clean_text(text) if text else text
        rubrica = rule_quote.clean_rubrica(str(sec.get("titolo_articolo") or "")) if sec.get("titolo_articolo") \
            else str(rec.get("rubrica") or "")
    except Exception:           # noqa: BLE001 -- the raw text then
        rubrica = str(sec.get("titolo_articolo") or rec.get("rubrica") or "")
    schema = rec.get("schema") if isinstance(rec.get("schema"), dict) else None
    if schema is None and row is not None and _es().enabled():
        try:
            from . import issue_records
            schema = issue_records.schema_summary(issue_records.schema_line(row)[0])
        except Exception:       # noqa: BLE001
            schema = None
    return {"article": label, "text": text, "rubrica": rubrica, "note": reviewed_note(label, rows),
            "elements": [{"id": r.get("id"), "testo": r.get("text")} for r in rec.get("requisites") or []
                         if isinstance(r, dict) and r.get("id")],
            **({"schema": schema} if schema else {})}


def facts_input(sentences: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The case's sentences as the step's facts: {id, text, certainty}."""
    from . import issue_records         # 79.19.40.60 (part 1, SENTENCES_WHOLE): a piece keeps its sentence («part_of»)
    whole = issue_records.whole_on()
    return [{"id": s.get("id"), "text": s.get("text"), "certainty": s.get("certainty"),
             **({"part_of": s.get("part_of"), "source": s.get("source")} if whole and s.get("part_of") is not None
                else {})}
            for s in sentences or [] if isinstance(s, dict) and s.get("id") and str(s.get("text") or "").strip()]


def effects(result: Dict[str, Any], protected: Iterable[str]) -> Dict[str, List[Dict[str, Any]]]:
    """What the verified judgments do: {"removed": the «no» of a norm no one protects, "kept_named": the «no» of a
    norm the user names or the text charges (kept: the defence's contest), "open": the «dipende»}; each entry {article,
    fit, perche, passage, comma, facts, condizione, ambito, touches}. An unverified judgment is in none."""
    es = _es()
    guard = {es.norm_label(x) for x in protected or []} | {" ".join(str(x).lower().split()) for x in protected or []}
    out: Dict[str, List[Dict[str, Any]]] = {"removed": [], "kept_named": [], "open": []}
    for rec in result.get("judgments") or []:
        if not rec or not rec.get("verified"):
            continue
        if rec.get("by_numbers") and rec.get("fit") == NO and not rec.get("cita_fatti"):
            continue            # 79.19.40.36 (part 1): a «no» citing no sentence of the case has no effect
        entry = {k: rec.get(k) for k in ("article", "fit", "perche", "passage", "comma", "facts", "condizione",
                                         "ambito", "touches", "added_content", "fact_quotes", "cita_fatti",
                                         "cita_norma")}
        label = str(rec.get("article") or "")
        if rec["fit"] == NO:
            named = es.norm_label(label) in guard or " ".join(label.lower().split()) in guard
            out["kept_named" if named else "removed"].append(entry)
        elif rec["fit"] == DIPENDE:
            out["open"].append(entry)
    return out


def facts_signature(facts: Iterable[Dict[str, Any]]) -> str:
    """The facts a judgment was given, as one hash (id, text, certainty): a removal holds while they are the same."""
    rows = sorted((str(f.get("id") or ""), " ".join(str(f.get("text") or "").split()), str(f.get("certainty") or ""))
                  for f in facts or [] if isinstance(f, dict))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


_TOPIC_FIELDS = ("articles", "matched", "offences")


def strip_topics(topics: List[Dict[str, Any]], keys: set, key_of: Callable[[str], Any],
                 drop_empty: bool = False, marks: Optional[Dict[Any, List[Dict[str, Any]]]] = None
                 ) -> List[Dict[str, Any]]:
    """The topics with the removed norms out of their lists (articles, matched, offences, grades), in place; a topic's
    anchor removed -- its next article the anchor. A topic left with no article stays in the list (the topics'
    numbers are the user's choices) unless drop_empty. marks: {key: [{"i", "before", "dropped"}]} -- each touched
    topic as it was (restore_topics puts a readmitted norm back where it stood). The topics."""
    import copy
    out = []
    for i, t in enumerate(topics or []):
        if not isinstance(t, dict):
            out.append(t)
            continue
        gone = lambda x: key_of(str(x)) in keys
        before = copy.deepcopy(t) if marks is not None else None
        for field in _TOPIC_FIELDS:
            if isinstance(t.get(field), list):
                t[field] = [x for x in t[field] if not gone(x)]
        if isinstance(t.get("grades"), dict):
            t["grades"] = {k: v for k, v in t["grades"].items() if not gone(k)}
        if t.get("anchor") and gone(t["anchor"]):
            t["anchor"] = (t.get("articles") or [""])[0]
        if isinstance(t.get("planned"), int):
            t["planned"] = min(t["planned"], len(t.get("articles") or []))
        kept = bool(t.get("articles") or "articles" not in t or not drop_empty)
        if kept:
            out.append(t)
        if before is not None:
            hit = {key_of(str(x)) for f in _TOPIC_FIELDS for x in before.get(f) or [] if gone(x)}
            hit |= {key_of(str(x)) for x in (before.get("grades") or {}) if gone(x)}
            if before.get("anchor") and gone(before["anchor"]):
                hit.add(key_of(str(before["anchor"])))
            for k in hit:
                marks.setdefault(k, []).append({"i": i, "before": before, "dropped": not kept})
    return out


def restore_topics(topics: List[Dict[str, Any]], key: Any, marks: Sequence[Dict[str, Any]],
                   key_of: Callable[[str], Any]) -> List[Dict[str, Any]]:
    """A readmitted norm back in the topics where it stood (strip_topics' marks): in each list at its place, its grade,
    the anchor it was, the planned count; a topic dropped for it back at its place. The topics."""
    import copy
    topics = list(topics or [])
    for m in marks or []:
        before = m.get("before") or {}
        if m.get("dropped"):
            topics.insert(min(int(m.get("i") or 0), len(topics)), copy.deepcopy(before))
            continue
        i = int(m.get("i") or 0)
        if i >= len(topics) or not isinstance(topics[i], dict):
            continue
        t = topics[i]
        for field in _TOPIC_FIELDS:
            if not isinstance(before.get(field), list) or not isinstance(t.get(field), list):
                continue
            for pos, x in enumerate(before[field]):
                if key_of(str(x)) == key and x not in t[field]:
                    t[field].insert(min(pos, len(t[field])), x)
        for x, v in (before.get("grades") or {}).items():
            if key_of(str(x)) == key and isinstance(t.get("grades"), dict):
                t["grades"] = {k: (before["grades"][k] if k in before["grades"] else t["grades"][k])
                               for k in [k for k in before["grades"] if k in t["grades"] or key_of(str(k)) == key]
                               + [k for k in t["grades"] if k not in before["grades"]]}
        if before.get("anchor") and key_of(str(before["anchor"])) == key:
            t["anchor"] = before["anchor"]
        if isinstance(before.get("planned"), int):
            t["planned"] = min(before["planned"], len(t.get("articles") or [])) if "articles" in t else \
                before["planned"]
    return topics


def force_open(records: Dict[str, Dict[str, Any]], opened: Iterable[Dict[str, Any]],
               texts: Optional[Dict[str, str]] = None, known: Iterable[str] = ()) -> Dict[str, List[str]]:
    """The «dipende» judgments on the records, in place: every earlier mark cleared, then the elements each condizione
    touches (touches() against the record's requisites now -- the decomposition may have renumbered them; none touched:
    the requisites of the quoted passage's comma) marked «fit_open» with the question (issue_records.settle keeps them
    «da provare» whatever the link or a later grading says). {article: [the element ids marked]}."""
    for rec in (records or {}).values():
        for r in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
            if isinstance(r, dict):
                r.pop("fit_open", None)
    done: Dict[str, List[str]] = {}
    for entry in opened or []:
        label = str(entry.get("article") or "")
        rec = (records or {}).get(label)
        if not rec:
            continue
        reqs = [r for r in rec.get("requisites") or [] if isinstance(r, dict) and r.get("id")]
        question = printable(entry.get("condizione"), known)
        hit = touches(str(entry.get("condizione") or ""), {
            "elements": [{"id": r["id"], "testo": r.get("text")} for r in reqs],
            "text": (texts or {}).get(label, "")})
        ids = list(hit.get("elements") or [])
        if not ids:
            commi = [str(c) for c in hit.get("commi") or []] or ([str(entry["comma"])] if entry.get("comma") else [])
            ids = [r["id"] for r in reqs if str(r.get("comma") or "") in commi]
        for r in reqs:
            if r["id"] in ids:
                r["fit_open"] = question
        done[label] = ids
    return done


def questions(entries: Iterable[Dict[str, Any]], labels: Iterable[str], known: Iterable[str] = ()) -> List[str]:
    """§10's points: each «dipende» condizione of a norm still in the answer (labels), as the user's question."""
    have = set(labels or [])
    out = []
    for e in entries or []:
        q = printable(e.get("condizione"), known)
        if q and str(e.get("article") or "") in have:
            line = FIT_QUESTION.format(art=e["article"], question=q)
            if line not in out:
                out.append(line)
    return out


def removed_cited(text: str, keys: set, key_of: Callable[[Sequence[str]], Any]) -> List[str]:
    """The removed norms (their keys) the text still cites, each once."""
    from . import citations
    return list(dict.fromkeys(citations.label(r) for r in citations.article_refs(text or "") if key_of(r) in keys))


def removed_out(text: str, keys: set, key_of: Callable[[Sequence[str]], Any], log: Optional[List[str]] = None) -> str:
    """The last pass: every sentence citing a removed norm dropped (logged)."""
    from . import citations, lawyer_method
    if not text or not keys:
        return text or ""

    def review(sentence: str) -> str:
        hit = [citations.label(r) for r in citations.article_refs(sentence) if key_of(r) in keys]
        if hit and log is not None:
            log.append(f"{', '.join(dict.fromkeys(hit))}: {sentence[:120]}")
        return "" if hit else sentence
    return lawyer_method._by_sentence(text, review)
