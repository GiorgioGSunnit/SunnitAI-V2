"""79.19.40.37 (REQUEST_TYPES): the request's blueprint -- every first-turn message read once into four boxes, each
from a closed list, and the recipe that follows from them.

  asked   parere | istituti | atto | quesito | revisione_documento | ricerca_giurisprudenza | calcolo | altro
  given   caso | documento | entrambi | niente
  client  the party the request names as the reader's client; else the party the case shows; else unknown
  stage   from the act's title when there is a document; else from what the case states happened

«asked» is read from the sentences that carry the request (request_sentences: the last sentence, the ones before it
that ask too, within the last three), never from the narrative: a word such as «atto», «ricorso» or «parere» in the
story decides nothing. The rules decide first (data/request_kinds.json, «bozza»: forms of speech, not law); where they do
not settle it, one model call with a closed-set reply in the client's json mode, which must name the id of the sentence
that carries the request (model_read). A request may ask two things: the primary by the file's precedence (atto, then
istituti, then parere, …), the others in «also». When «asked» is atto, the act asked for (act_reading): named (true /
false) and its name as the request words it -- «l'atto ritenuto più opportuno» is no name. A new reading: not the
intake's act_reading (an administrative act inside the story).

«given»: whether there is an upload comes from the system (the API's document text), never from the model; a message
narrating facts (intake.narrates_facts, the narrative rule) is «caso». «client» and «stage»: the existing logic, with
79.19.40.36's repairs (the party the request names -- interactive_flow.stated, reader_lawyer_of; the stage from the act's
title -- stage_title.title).

The recipe (data/request_recipes.json, «bozza»): with the switch on, the intake's deliverable, route and form come from
this table and from nothing else (applied). Logged «request_blueprint» {asked, also, given, act {named, name},
request_sentences, client, stage, by «rule» / «model» / «default»}. Off: nothing read, the intake as 79.19.40.36.
"""
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "REQUEST_TYPES"
_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
KINDS_FILE = os.path.join(_DATA, "request_kinds.json")
RECIPES_FILE = os.path.join(_DATA, "request_recipes.json")
ASKED = ("parere", "istituti", "atto", "quesito", "revisione_documento", "ricerca_giurisprudenza", "calcolo", "altro")
GIVEN = ("caso", "documento", "entrambi", "niente")
EVENT = "request_blueprint"
UNKNOWN = "sconosciuto"
RULE, MODEL, DEFAULT = "rule", "model", "default"
WINDOW = 3                  # the request is looked for in the message's last sentences
MODEL_TOKENS = 120
MODEL_HEAD, MODEL_TAIL = 4, 14      # a long message: its first and last sentences, with their own ids
FORMAT = {"type": "json_object"}    # the client's json mode (as the fit by numbers asks)
ROUTE_ACT = "act_case"              # steps 3 and 4: the act from a narrated case or a document
TODAY = "today"
# the intake's deliverable in the closed list, for a request with nothing given the rules did not sort
INTAKE_MAP = {"parere": "parere", "atto": "atto", "cenni": "quesito", "quesito": "quesito",
              "revisione_documento": "revisione_documento", "calcolo": "calcolo",
              "ricerca_giurisprudenza": "ricerca_giurisprudenza", "altro": "altro"}
MODEL_SYSTEM = (
    "Leggi la richiesta di un utente a un assistente legale e dici che cosa chiede, senza rispondere. La richiesta è "
    "di norma nell'ultima frase o nelle ultime due (un imperativo, una frase «il candidato …», una domanda diretta); "
    "le parole del racconto dei fatti non decidono nulla.\n"
    "Scegli «asked» tra:\n"
    "- parere: un parere o una strategia difensiva su un caso;\n"
    "- istituti: individuare gli istituti giuridici che il caso solleva;\n"
    "- atto: redigere un atto;\n"
    "- quesito: un punto di diritto, senza un caso;\n"
    "- revisione_documento: esaminare un documento caricato;\n"
    "- ricerca_giurisprudenza: trovare sentenze o orientamenti;\n"
    "- calcolo: calcolare un importo o un termine;\n"
    "- altro: nessuna delle precedenti.\n"
    "Se la richiesta chiede due cose, «asked» è la principale e «also» le altre (dalla stessa lista).\n"
    "«frase» è l'id della frase che porta la richiesta (S1, S2, … come numerate).\n"
    "Rispondi SOLO con un oggetto JSON: {\"asked\": \"…\", \"also\": [], \"frase\": \"S…\"}")


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


_CACHE: Dict[str, Any] = {}


def _load(path: str) -> Dict[str, Any]:
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return {}
    got = _CACHE.get(path)
    if got and got[0] == stamp:
        return got[1]
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("request_blueprint: %s unreadable: %s", path, exc)
        data = {}
    _CACHE[path] = (stamp, data)
    return data


def kinds_data() -> Dict[str, Any]:
    return _load(KINDS_FILE)


def recipes_data() -> Dict[str, Any]:
    return _load(RECIPES_FILE)


def _rx(pattern: Any) -> Optional["re.Pattern"]:
    try:
        return re.compile(str(pattern), re.IGNORECASE) if pattern else None
    except re.error as exc:
        logger.warning("request_blueprint: a pattern does not compile (%s): %r", exc, pattern)
        return None


def _all(patterns: Sequence[Any]) -> List["re.Pattern"]:
    return [p for p in (_rx(x) for x in patterns or []) if p is not None]


# --- the sentences ---------------------------------------------------------------------------------------------------

def numbered(text: str) -> List[Dict[str, str]]:
    """The message's sentences numbered S1, S2, … -- the splitter and the ids of the note facts check
    (issue_records._split), over the whole message: the facts' own list leaves the request out by design
    (fact_signals.case_only), and the request is what is read here."""
    from . import issue_records
    return [{"id": f"S{i + 1}", "text": s} for i, s in enumerate(issue_records._split(text or ""))]


def request_sentences(sents: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """The sentences that carry the request: within the last WINDOW, the last one that asks (the file's
    «request_marker»: an imperative or subjunctive request verb, «il candidato», a direct question) and the asking
    sentences right before it; with none asking, the last sentence."""
    if not sents:
        return []
    marker = _rx(kinds_data().get("request_marker")) or re.compile(r"\?")
    window = list(sents)[-WINDOW:]
    asks = [marker.search(s["text"]) is not None for s in window]
    if not any(asks):
        return [window[-1]]
    last = max(i for i, a in enumerate(asks) if a)
    first = last
    while first - 1 >= 0 and asks[first - 1]:
        first -= 1
    return window[first:last + 1]


# --- asked by the rules -----------------------------------------------------------------------------------------------

def rule_kinds(text: str, upload: bool = False) -> List[str]:
    """The kinds the request's sentences name (the file's «kinds»), in the file's precedence; a kind of «upload_only»
    only with an upload."""
    data = kinds_data()
    order = [k for k in data.get("precedence") or ASKED if k in ASKED]
    only = set(data.get("upload_only") or [])
    found = [k for k, pats in (data.get("kinds") or {}).items()
             if k in ASKED and (upload or k not in only) and any(p.search(text or "") for p in _all(pats))]
    return [k for k in order if k in found] + [k for k in found if k not in order]


def act_reading(text: str) -> Dict[str, Any]:
    """{"named", "name"} of the act the request asks to draft: the first act noun after a drafting verb (the «atto»
    kind's own pattern), to the file's «act_stop», at most «act_max_words» words; named False when the phrase is only
    «atto» («act_bare») or leaves the act to the reader («unnamed_act»: «l'atto ritenuto più opportuno»)."""
    data = kinds_data()
    noun = _rx(data.get("act_noun"))
    stop = _rx(data.get("act_stop"))
    bare = _rx(data.get("act_bare"))
    unnamed = _all(data.get("unnamed_act") or [])
    for pat in _all((data.get("kinds") or {}).get("atto") or []):
        for m in pat.finditer(text or ""):
            nouns = list(noun.finditer(m.group(0))) if noun else []
            if not nouns:
                continue
            start = m.start() + nouns[-1].start()
            rest = (text or "")[start:]
            cut = stop.search(rest) if stop else None
            phrase = " ".join(rest[:cut.start() if cut else len(rest)].split())
            words = phrase.split()[:int(data.get("act_max_words") or 8)]
            phrase = " ".join(words).strip(" ,;:.")
            if not phrase:
                continue
            tail = (text or "")[start:start + len(phrase) + 60]
            named = not (bare and bare.match(phrase)) and not any(u.search(phrase) or u.search(tail) for u in unnamed)
            return {"named": bool(named), "name": phrase if named else ""}
    return {"named": False, "name": ""}


# --- asked by the model -----------------------------------------------------------------------------------------------

def _model_view(sents: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    if len(sents) <= MODEL_HEAD + MODEL_TAIL:
        return list(sents)
    return list(sents[:MODEL_HEAD]) + list(sents[-MODEL_TAIL:])


def _default_call(messages: List[Any]) -> str:
    """The repo's chat model in the client's json mode (FORMAT), temperature 0, thinking off; the model, the server and
    their settings unchanged."""
    from . import ai_chat, deterministic_calls
    ai_chat._stage_count()
    kwargs = {"temperature": 0, "max_tokens": MODEL_TOKENS, "response_format": dict(FORMAT),
              "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, **deterministic_calls.sampling(0)}
    response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
    return ai_chat._reply_text(response, MODEL_TOKENS)


def model_read(sents: Sequence[Dict[str, str]], call: Optional[Callable[[List[Any]], str]] = None
               ) -> Dict[str, Any]:
    """One call: {"asked", "also", "sentence"} when the reply is valid (the kind in the closed list, «also» in it, the
    sentence an id it was given), else {"error": why}. Never raises."""
    from langchain_core.messages import HumanMessage, SystemMessage
    shown = _model_view(sents)
    human = "FRASI:\n" + "\n".join(f"{s['id']} {s['text']}" for s in shown)
    try:
        raw = (call or _default_call)([SystemMessage(content=MODEL_SYSTEM), HumanMessage(content=human)])
    except Exception as exc:        # noqa: BLE001 -- no reading: the default
        return {"error": f"chiamata fallita: {type(exc).__name__}"}
    m = re.search(r"\{.*\}", str(raw or ""), re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return {"error": "risposta non JSON"}
    asked = str(data.get("asked") or "").strip().lower()
    also = data.get("also") if isinstance(data.get("also"), list) else []
    sid = str(data.get("frase") or data.get("sentence") or "").strip().upper()
    if asked not in ASKED:
        return {"error": f"asked fuori elenco: {asked!r}"}
    if any(str(x).strip().lower() not in ASKED for x in also):
        return {"error": "also fuori elenco"}
    if sid not in {s["id"] for s in shown}:
        return {"error": f"frase inesistente: {sid!r}"}
    return {"asked": asked, "also": [str(x).strip().lower() for x in also if str(x).strip().lower() != asked],
            "sentence": sid}


# --- the blueprint -------------------------------------------------------------------------------------------------------

def _narrates(message: str) -> bool:
    from . import intake
    try:
        return bool(message and intake.narrates_facts(message))
    except Exception:           # noqa: BLE001
        return False


def given_of(message: str, upload: str) -> str:
    """The upload from the system (upload: the document's text the API read); a narrative of facts in the message."""
    narrative, doc = _narrates(message), bool((upload or "").strip())
    return "entrambi" if narrative and doc else "documento" if doc else "caso" if narrative else "niente"


def client_of(message: str, intake_result: Optional[Dict[str, Any]]) -> str:
    """The party the request names as the reader's client (interactive_flow.stated, 79.19.40.36's reader_lawyer_of
    among its forms); else the party the intake's client rule reads in the case; "" unknown."""
    try:
        from . import interactive_flow
        named = str(interactive_flow.stated(message or "").get("client") or "")
    except Exception:           # noqa: BLE001
        named = ""
    return named or str(((intake_result or {}).get("client") or {}).get("name") or "")


def stage_of(upload: str, intake_result: Optional[Dict[str, Any]]) -> str:
    """From the document's title (stage_title.title) when there is a document; else the intake's stage (what the case
    states happened)."""
    if (upload or "").strip():
        from . import stage_title
        try:
            got = stage_title.title(upload)
        except Exception:       # noqa: BLE001
            got = None
        if got and got.get("stage"):
            return str(got["stage"])
    return str((intake_result or {}).get("stage") or UNKNOWN)


def read(message: str, upload: str = "", intake_result: Optional[Dict[str, Any]] = None,
         call: Optional[Callable[[List[Any]], str]] = None, log: bool = True) -> Dict[str, Any]:
    """The blueprint of one request (see the module's doc)."""
    sents = numbered(message)
    req = request_sentences(sents)
    req_text = " ".join(s["text"] for s in req)
    given = given_of(message, upload)
    has_upload = given in ("documento", "entrambi")
    marker = _rx(kinds_data().get("request_marker"))
    asking = marker is None or any(marker.search(s["text"]) for s in req)
    # no sentence asks: the last one is the story's -- its words decide nothing (the model names the request)
    kinds = rule_kinds(req_text, has_upload) if asking else []
    why = ""
    if kinds:
        asked, also, by = kinds[0], kinds[1:], RULE
    elif given == "niente":
        q = _rx(kinds_data().get("question_no_case"))
        if q is not None and q.search(req_text):
            asked, also, by, why = "quesito", [], RULE, "una domanda, nessun caso"
        else:
            asked = INTAKE_MAP.get(str((intake_result or {}).get("deliverable") or ""), "altro")
            also, by, why = [], RULE, "nessun caso: la lettura dell'intake"
    else:
        got = model_read(sents, call)
        if got.get("asked"):
            asked, also, by = got["asked"], got["also"], MODEL
            if got["sentence"] not in {s["id"] for s in req}:
                req = [s for s in sents if s["id"] == got["sentence"]] or req
        else:
            asked = INTAKE_MAP.get(str((intake_result or {}).get("deliverable") or ""), "altro")
            also, by, why = [], DEFAULT, f"modello: {got.get('error')}"
    order = [k for k in kinds_data().get("precedence") or ASKED]
    also = [k for k in order if k in set(also) and k != asked]
    out = {"asked": asked, "also": also, "given": given,
           "act": act_reading(" ".join(s["text"] for s in req)) if asked == "atto" else {"named": False, "name": ""},
           "request_sentences": [s["id"] for s in req], "client": client_of(message, intake_result) or UNKNOWN,
           "stage": stage_of(upload, intake_result), "by": by}
    if why:
        out["why"] = why
    if log:
        from .verbose_logger import vlog
        vlog(EVENT, out)
    return out


# --- the recipe ------------------------------------------------------------------------------------------------------------

def recipe(blueprint: Dict[str, Any]) -> Dict[str, Any]:
    """The row of data/request_recipes.json for the blueprint's «asked» (and «given», where the row names it); the
    «today» row when none matches."""
    for row in recipes_data().get("rows") or []:
        if row.get("asked") != blueprint.get("asked"):
            continue
        if row.get("given") and blueprint.get("given") not in row["given"]:
            continue
        return dict(row)
    return {"asked": blueprint.get("asked"), "route": TODAY, "form": TODAY, "deliverable": ""}


def applied(result: Dict[str, Any], message: str, upload: str = "", refers_to_upload: bool = False,
            call: Optional[Callable[[List[Any]], str]] = None) -> Dict[str, Any]:
    """The intake's result with its deliverable, route and form derived from the blueprint and its recipe -- the later
    steps receive the fields they receive today. «case_first»: the intake's own route for that deliverable
    (intake.route_of: a matter the corpus refuses keeps the out-of-scope copy, as today); «act_case»: ROUTE_ACT;
    «generation»: intake.GENERATION; «today»: the intake's deliverable and route unchanged. The case is the upload when
    the system gave one and the request is about it or the message narrates nothing (as the intake's own rule)."""
    from . import intake
    bp = read(message, upload, result, call)
    row = recipe(bp)
    out = dict(result)
    out["blueprint"], out["form"], out["recipe"] = bp, row.get("form") or TODAY, {k: row.get(k) for k in
                                                                                  ("asked", "given", "route", "form")}
    if row.get("route") in (None, TODAY):
        out["form"] = TODAY
        return out
    out["deliverable"] = row.get("deliverable") or out.get("deliverable")
    if bp["given"] in ("documento", "entrambi"):
        out["case_in"] = "upload" if refers_to_upload or bp["given"] == "documento" else "message"
    else:
        out["case_in"] = "message"
    if row["route"] == "case_first":
        out["route"] = intake.route_of(out, bool(upload))
    elif row["route"] == ROUTE_ACT:
        out["route"] = ROUTE_ACT
    elif row["route"] == "generation":
        out["route"] = intake.GENERATION
    return out
