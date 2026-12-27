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
import hashlib
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
ROUTE_ASK = "ask_case"              # 79.19.40.39 (part 2c): a parere with nothing given -- the case asked for
ASK_CASE = ("Per un parere mi serve il caso: descrivi i fatti (chi, cosa, quando), la posizione della persona che "
            "assisti e, se ci sono, gli atti o i provvedimenti ricevuti.")          # «bozza»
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


def rule_hits(text: str, upload: bool = False) -> Dict[str, List[int]]:
    """79.19.40.38 (part 4b): {kind: [the index, in the file's «kinds» list, of each pattern that matched]} -- which
    pattern sorted a request (scripts/blueprint_report.py prints it)."""
    data = kinds_data()
    only = set(data.get("upload_only") or [])
    out: Dict[str, List[int]] = {}
    for k, pats in (data.get("kinds") or {}).items():
        if k not in ASKED or (k in only and not upload):
            continue
        hit = [i for i, x in enumerate(pats or []) if (_rx(x) is not None and _rx(x).search(text or ""))]
        if hit:
            out[k] = hit
    return out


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
            phrase = re.sub(r"\s+(?:più|maggiormente)$", "", phrase, flags=re.IGNORECASE)    # «il ricorso più idoneo»
            if not phrase:
                continue
            tail = (text or "")[start:start + len(phrase) + 60]
            # 79.19.40.38 (part 4d): the words after a name the stop cut («il ricorso idoneo a …») leave it named; they
            # make it no name only after a bare «atto» («l'atto, ritenuto più opportuno»)
            is_bare = bool(bare and bare.match(phrase))
            named = not is_bare and not any(u.search(phrase) or (phrase.lower().split()[-1] in ("atto", "atti")
                                                                 and u.search(tail)) for u in unnamed)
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
    from . import judging_fixed         # 79.19.40.60 (part 2): at 0 and the seed, observed (switch on)
    kwargs = judging_fixed.fixed_kwargs(kwargs, "request_blueprint")
    judging_fixed.observe(kwargs, "request_blueprint")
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

CASE_GIVEN = ("caso", "entrambi")         # a narrated case in the message


def case_primary(asked: str, also: Sequence[str]) -> tuple:
    """79.19.40.38 (part 4b): (asked, also, the kind moved or "") on a narrated case -- the file's
    «given_case_never_primary» (quesito, ricerca_giurisprudenza, calcolo) never primary: the next kind read that may
    be, else «parere»; of the kinds so moved only «given_case_kept_in_also» (ricerca_giurisprudenza: the orientamenti
    asked on a case) stays in «also»."""
    data = kinds_data()
    never = set(data.get("given_case_never_primary") or ())
    keep = set(data.get("given_case_kept_in_also") or ())
    if asked not in never:
        return asked, list(also), ""
    rest = [k for k in also if k not in never]
    new = rest[0] if rest else "parere"
    moved = [asked] + [k for k in also if k in never]
    out_also = [k for k in rest if k != new] + [k for k in moved if k in keep]
    return new, out_also, asked


# 79.19.40.38 (part 4e): the forms of a narrated case intake.narrates_facts does not count -- it counts an event by the
# router's past tenses (compound past, remote past, «è/viene + participle»), dates and sequence words, and a party by a
# capitalised name of three letters or more, a role noun with its article or a public body. Missed: a narrative in the
# imperfect («consegnava», «rifiutava», «veniva notificato»), the usual tense of a narrated case; parties written as
# letters («X conclude con Y …») or as initials («il sig. R.»). These are read here, for the blueprint only.
_IMPERFECT_RE = re.compile(r"\b\w{3,}(?:ava|avano|eva|evano|ivano)\b", re.IGNORECASE)
_LETTER_PARTY_RE = re.compile(r"(?<![\w'’.])(?![AEIO]\b)[A-Z](?![\w'’.])")
_INITIAL_PARTY_RE = re.compile(r"\b(?:sig(?:\.ra|\.na|nor[ae]?)?|dott(?:\.ssa)?|avv|ing|geom|rag|prof)\.?\s+[A-Z]\.",
                               re.IGNORECASE)


def narrated(message: str) -> Dict[str, Any]:
    """79.19.40.38 (part 4e): {narrated, events, parties} by the forms narrates_facts misses -- an event in a sentence
    that is no question (the imperfect, or one narrates_facts' own events), two parties (names, role nouns, letters,
    initials)."""
    from . import intake
    story = intake._story(message or "")
    sentences = [x for x in intake.sentences(story) if not x.rstrip().endswith("?")]
    body = " ".join(sentences)
    sig = intake._signals(body)
    events = int(sig.get("events") or 0) + sum(len(_IMPERFECT_RE.findall(x)) for x in sentences)
    # a statement about a party written as a letter or an initial (the router's own rule for a named party)
    events += sum(1 for x in sentences if len(x.split()) >= 4
                  and (_LETTER_PARTY_RE.search(x) or _INITIAL_PARTY_RE.search(x)))
    parties = set(sig.get("parties") or []) | intake._names(body) | intake._role_nouns(body)
    parties |= {f"lettera:{m.group(0)}" for m in _LETTER_PARTY_RE.finditer(body)}
    parties |= {f"iniziale:{' '.join(m.group(0).split()).lower()}" for m in _INITIAL_PARTY_RE.finditer(body)}
    return {"narrated": bool(events) and len(parties) >= 2, "events": events, "parties": sorted(parties)}


def _narrates(message: str) -> bool:
    from . import intake
    try:
        if message and intake.narrates_facts(message):
            return True
        return bool(message and narrated(message)["narrated"])      # 79.19.40.38 (part 4e)
    except Exception:           # noqa: BLE001
        return False


def given_of(message: str, upload: str) -> str:
    """The upload from the system (upload: the document's text the API read); a narrative of facts in the message."""
    narrative, doc = _narrates(message), bool((upload or "").strip())
    return "entrambi" if narrative and doc else "documento" if doc else "caso" if narrative else "niente"


def client_of(message: str, intake_result: Optional[Dict[str, Any]]) -> str:
    """The party the request names as the reader's client (interactive_flow.stated, 79.19.40.36's reader_lawyer_of
    among its forms); else the party the intake's client rule reads in the case; "" unknown."""
    got = client_named(message)                   # 79.19.40.38 (part 4f): the request's own forms first
    named = got["name"]
    if not named:
        try:
            from . import interactive_flow
            named = str(interactive_flow.stated(message or "").get("client") or "")
        except Exception:       # noqa: BLE001
            named = ""
        if named and any(n.lower() in named.lower() or named.lower() in n.lower() for n in got["not_party"]):
            named = ""          # one of these forms named someone who is no party of the case
    return named or str(((intake_result or {}).get("client") or {}).get("name") or "")


def _party_of_case(name: str, story: str) -> bool:
    """X is a party of the case: one of its words (three letters or more, a letter placeholder alone) stands in the
    story outside the phrase that names it."""
    words = [w for w in re.findall(r"[\wÀ-ÿ'’]+", name) if len(w) >= 3 or re.fullmatch(r"[A-Z]", w)]
    return bool(words) and any(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", story) for w in words)


def client_named(message: str) -> Dict[str, str]:
    """79.19.40.38 (part 4f): {"name", "phrase"} of the party the request names as the reader's client -- «nell'interesse
    di X», «in favore di X», «per conto di X», «a tutela di X», «essendo il legale di X» (the file's «client_forms») --
    when X is a party of the case (its name in the story outside that phrase); {"name": ""} otherwise."""
    pattern = _rx(kinds_data().get("client_forms"))
    out = {"name": "", "phrase": "", "not_party": []}
    if pattern is None:
        return out
    text = message or ""
    for m in pattern.finditer(text):
        groups = m.groupdict()
        name = " ".join(str(next((groups[g] for g in ("name", "name2", "name3", "name4") if groups.get(g)), "")
                            ).split()).strip(" ,;:")
        name = re.sub(r"^(?:sig\.(?:ra)?|signor[ae]?|societ[àa]|dott\.(?:ssa)?)\s+", "", name, flags=re.IGNORECASE)
        if not name or (groups.get("name4") and len(name.split()) > 4):    # «Difensore di X.» names, never narrates
            continue
        end = m.end()
        if initials_on():       # 79.19.40.49 (part 4, CLIENT_INITIALS): «M.R.», «T.», «M. Rossi» read whole
            g = next(k for k in ("name", "name2", "name3", "name4") if groups.get(k))
            at = m.start(g) + len(groups[g]) - len(groups[g].lstrip())
            full = whole_name(text, name, at=at) if text[at:at + len(name)] == name else name
            if full != name:
                name, end = full, max(end, at + len(full))
        story = text[:m.start()] + " " + text[end:]
        # 79.19.40.39.1 (part 2): the party the reader assists as its lawyer (name2-name4: «difensore / legale di X»)
        # is the client whether or not the story names it again
        lawyer = any(groups.get(g) for g in ("name2", "name3", "name4"))
        if lawyer or _party_of_case(name, story):
            phrase = " ".join(text[m.start():end].split())
            return {**out, "name": name, "phrase": phrase if end > m.end() else phrase.strip(" .!?"),
                    **({"lawyer": True} if lawyer else {})}
        out["not_party"].append(name)
    return out


STAGE_FROM_TITLE, STAGE_FROM_INTAKE, STAGE_FROM_PROCEDURE = "title", "intake", "procedure_stage"


def stage_reading(upload: str, intake_result: Optional[Dict[str, Any]], message: str = "") -> Dict[str, str]:
    """{stage, from, title_article}: the stage of the act's title (stage_title.title) -- in the uploaded document, else
    in the message (79.19.40.38 part 3c: an act pasted into the message has its title too, which procedure_stage
    read and the blueprint did not); else the intake's stage (what the case states happened)."""
    from . import stage_title
    for text in (upload, message):
        if not (text or "").strip():
            continue
        try:
            got = stage_title.title(text)
        except Exception:       # noqa: BLE001
            got = None
        if got and got.get("stage"):
            return {"stage": str(got["stage"]), "from": STAGE_FROM_TITLE, "title_article": str(got.get("article") or "")}
    return {"stage": str((intake_result or {}).get("stage") or UNKNOWN), "from": STAGE_FROM_INTAKE, "title_article": ""}


def stage_of(upload: str, intake_result: Optional[Dict[str, Any]], message: str = "") -> str:
    """The blueprint's stage (stage_reading)."""
    return stage_reading(upload, intake_result, message)["stage"]


def title_stage(blueprint: Optional[Dict[str, Any]], posture: Optional[Dict[str, Any]]) -> str:
    """79.19.40.38 (part 3c): the stage everything after the blueprint reads (the act table included) -- the title's
    stage when there is one: the posture's when procedure_stage read it from the title (stage_reading «from»
    «title»), else the blueprint's when it did; else the posture's stage, else the blueprint's."""
    p, b = posture or {}, blueprint or {}
    if str((p.get("stage_reading") or {}).get("from") or "") == STAGE_FROM_TITLE and p.get("stage"):
        return str(p["stage"])
    if b.get("stage_from") == STAGE_FROM_TITLE and b.get("stage"):
        return str(b["stage"])
    return str(p.get("stage") or b.get("stage") or "")


def sync_stage(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """79.19.40.38 (part 3c): the blueprint (state["intake"]["blueprint"]) given the title's stage procedure_stage read
    (posture «stage_reading» from «title») when it holds another; the posture given the blueprint's title stage when
    the posture read none from a title. Logged request_blueprint_stage {was, now, from}; None when nothing changed."""
    bp = ((state or {}).get("intake") or {}).get("blueprint")
    posture = (state or {}).get("posture")
    if not isinstance(bp, dict) or not isinstance(posture, dict):
        return None
    now = title_stage(bp, posture)
    changed: Dict[str, Any] = {}
    if now and now != bp.get("stage"):
        changed = {"was": bp.get("stage"), "now": now, "from": STAGE_FROM_PROCEDURE}
        bp["stage"], bp["stage_from"] = now, STAGE_FROM_TITLE
    if now and now != posture.get("stage") and bp.get("stage_from") == STAGE_FROM_TITLE:
        changed = changed or {"was": posture.get("stage"), "now": now, "from": STAGE_FROM_TITLE, "posture": True}
        posture["stage"] = now
    if changed:
        from .verbose_logger import vlog
        vlog("request_blueprint_stage", changed)
    return changed or None


# --- 79.19.40.39 (part 2b / 3b): the blueprint client's role, settled once ----------------------------------------------
ROLE_EVENT = "request_blueprint_role"
FAMILY_ROLES = {"penale": ("imputato", "persona_offesa")}       # (defending, claiming); every other family:
OTHER_ROLES = ("convenuto", "attore")                           # the act table's words (data/act_by_stage.json)
SIDE_DEFENCE, SIDE_CLAIM = "difesa", "attore"                   # analysis_step's side words
DEFENCE_WORDS = ("imputato", "indagato", "condannato", "convenuto", "resistente", "appellato")
CLAIM_WORDS = ("attore", "ricorrente", "persona_offesa", "parte_civile", "appellante")
BY_TEXT, BY_POSTURE, BY_TASK, BY_READING = "testo", "posizione", "richiesta", "lettura"
# 79.19.40.39.1 (part 2): the words that name the reader's client without a name -- read as the client too
CLIENT_WORDS = (r"(?:(?:il|la|lo|l['’]|i|le|gli)\s*)?(?:mio|mia|miei|mie|nostro|nostra|nostri|nostre)\s+"
                r"(?:assistit[oaie]|client[ei]|patrocinat[oaie])|(?:il|la|i|le)\s+client[ei]|"
                r"l['’]\s*assistit[oa]|(?:gli|le)\s+assistit[ie]")
_NAME_SKIP = {"srl", "spa", "sas", "snc", "sapa", "scarl", "società", "societa", "sig", "signor", "signora", "dott",
              "avv", "ing", "della", "dello", "degli", "delle"}


def _name_rx(name: str) -> str:
    """The client's name as a pattern: its full form (any spacing), or one of its words of three letters or more that
    is no company form or title (a single capital letter, a placeholder, kept). 79.19.40.39.1 (part 2): or the words
    that name the reader's client without a name (CLIENT_WORDS); no name: those words alone."""
    name = " ".join(str(name or "").split())
    if not name or name == UNKNOWN:
        return r"(?<![\w])(?:" + CLIENT_WORDS + r")(?![\w])"
    words = [w for w in re.findall(r"[\wÀ-ÿ'’]+", name)
             if (len(w) >= 3 and w.lower().strip(".") not in _NAME_SKIP) or re.fullmatch(r"[A-Z]", w)]
    full = r"\s+".join(re.escape(w) for w in name.split())
    alts = [full] + [re.escape(w) for w in words if w != name] + [CLIENT_WORDS]
    return r"(?<![\w])(?:" + "|".join(dict.fromkeys(alts)) + r")(?![\w])"


def _role_patterns(kind: str, name: str) -> List["re.Pattern"]:
    rx = _name_rx(name)
    out = []
    for p in ((kinds_data().get("role_reading") or {}).get(kind) or []):
        try:
            out.append(re.compile(str(p).replace("{name}", rx), re.IGNORECASE))
        except re.error:
            continue
    return out


def roles_of(family: str) -> tuple:
    """(defending, claiming) role words of a family (FAMILY_ROLES, else OTHER_ROLES)."""
    return FAMILY_ROLES.get(str(family or "").split("_")[0], OTHER_ROLES)


def role_evidence(text: str, name: str) -> Dict[str, List[str]]:
    """{"defence": [...], "claim": [...]}: the phrases of the case (one sentence each) that say what is done to the
    client (sued, summoned, charged, convicted, served with a decision) or by the client (suing, appealing, applying) --
    data/request_kinds.json «role_reading». 79.19.40.39.1 (part 2): the client by its name or by the words that name
    the reader's client (CLIENT_WORDS); no name: those words alone."""
    out: Dict[str, List[str]] = {"defence": [], "claim": []}
    from . import intake
    for sent in intake.sentences(text or ""):
        for kind in ("defence", "claim"):
            for p in _role_patterns(kind, name):
                m = p.search(sent)
                if m:
                    out[kind].append(" ".join(m.group(0).split())[:160])
                    break
    return out


# 79.19.40.39.1 (part 2): a penal word in the defence evidence (the client reported, investigated, charged, sent to
# trial) -- the matter is penal whatever the posture's family, unless civil evidence stands beside it
PENAL_EVIDENCE_RE = re.compile(r"\b(?:indagat|imputat|querelat|denunciat|denunc|querel|accusat|rinvi\w*\s+a\s+giudizio|"
                               r"reat|procura|pubblico\s+ministero|imputazion|decreto\s+penale)\w*", re.IGNORECASE)
CIVIL_EVIDENCE_RE = re.compile(r"\b(?:citat|convenut|ingiunt|ingiunzion|sfrattat|pignorat|risarciment|pagament|"
                               r"restituzion|decreto\s+ingiuntiv|precett)\w*", re.IGNORECASE)
# a request for an appeal (or another challenge) of a decision
APPEAL_RE = re.compile(r"\b(?:appell\w*|impugn\w*|gravame|ricors\w*\s+per\s+cassazione|atto\s+di\s+appello)\b",
                       re.IGNORECASE)
CONVICTION_RE = re.compile(r"\b(?:condann\w*|decreto\s+penale)\b", re.IGNORECASE)
BY_CONVICTION = "condanna"


def conviction_reading(state: Dict[str, Any], text: str, name: str) -> str:
    """79.19.40.39.1 (part 2): why the client is the accused by a conviction -- a «condanna» among the posture's (else
    the intake's, else the text's) prior decisions when the request's own sentences (request_sentences) ask to appeal or
    challenge a decision, or a
    sentence of the case stating a conviction (intake.prior_decisions' reading) that names the client; "" otherwise."""
    from . import intake
    st = state or {}
    prior = list(((st.get("posture") or {}) if isinstance(st.get("posture"), dict) else {}).get("prior_decisions")
                 or ((st.get("intake") or {}).get("prior_decisions") if isinstance(st.get("intake"), dict) else None)
                 or [])
    convicted = [d for d in prior if isinstance(d, dict) and "condanna" in str(d.get("outcome") or "")]
    if not convicted:
        convicted = [d for d in intake.prior_decisions(text or "") if "condanna" in str(d.get("outcome") or "")]
    try:                    # the request's own sentences (the narrative's «Corte d'appello» asks nothing)
        message = str(st.get("request") or st.get("text") or text or "")
        ask = " ".join(x["text"] for x in request_sentences(numbered(message)))
    except Exception:       # noqa: BLE001
        ask = ""
    if convicted and APPEAL_RE.search(ask or ""):
        return f"condanna e impugnazione richiesta: «{' '.join(APPEAL_RE.search(ask).group(0).split())}»"
    who = re.compile(_name_rx(name), re.IGNORECASE)
    for sent in intake.sentences(text or ""):
        if not CONVICTION_RE.search(sent) or not who.search(sent):
            continue
        if intake.prior_decisions(sent) and any("condanna" in str(d.get("outcome") or "")
                                                 for d in intake.prior_decisions(sent)):
            return f"condanna del cliente: «{' '.join(sent.split())[:160]}»"
    return ""


# --- 79.19.40.40 (part 2, ROLE_BY_NUMBERS, default false): the client's role by sentence numbers ----------------------
# Three builds misread the role whenever the wording was not in role_reading's patterns. On, when the blueprint has a
# client (a name, or a description as the request writes it: «la società», «il mio assistito») and the conviction rule
# has not fixed the role: one call (json object) gives the case's sentences numbered as the frame and the fit number
# them (case_frame.numbered_sentences) and the client as written; it returns the ids of the sentences that say what is
# done to or by the client, each with one kind of ROLE_KINDS. The role follows from the kinds, defence first
# (role_from_kinds); role_reading's patterns are not consulted. Logged role_by_numbers {client, ids, kinds, role,
# intake, won}.
ROLE_NUMBERS_FLAG = "ROLE_BY_NUMBERS"
ROLE_NUMBERS_EVENT = "role_by_numbers"
ROLE_KINDS = ("claim_against_client", "charge_against_client", "decision_against_client", "client_claims",
              "client_appeals_or_applies", "none")
ROLE_TOKENS = 400
# 79.19.40.41 (part 2c): on a long document the call ran out of tokens («chiamata fallita: LengthFinishReasonError»)
# listing every sentence about the client, «none» ones included -- now no item for kind «none» (ROLE_SYSTEM), at most
# ROLE_MAX_ITEMS items, and a cut reply keeps its complete items (salvage)
ROLE_MAX_ITEMS = 12
ROLE_NONE = "none"
_ROLE_ITEM_RE = re.compile(r"\{\s*\"id\"\s*:\s*\"([^\"]{1,12})\"\s*,\s*\"tipo\"\s*:\s*\"([a-z_]{1,40})\"\s*\}")
ROLE_DEADLINE_S = 20.0
BY_NUMBERS = "numeri"
ROLE_SYSTEM = (                                                                                            # «bozza»
    # 79.19.40.44 (part 3): each kind defined in one line (an order of the administration was read as a charge, a
    # report against the client as nothing, a denial as a claim)
    "Sei un avvocato italiano. Ricevi le frasi numerate di un caso (S1, S2, …) e il cliente dell'avvocato, scritto "
    "come nella richiesta. Indica le frasi che dicono che cosa viene fatto al cliente o che cosa fa il cliente, e per "
    "ciascuna uno solo di questi tipi:\n"
    "- charge_against_client: un'accusa penale contro il cliente: una denuncia o una querela alla polizia o al "
    "pubblico ministero che nomina il cliente, un'indagine, un'imputazione, un processo penale;\n"
    "- decision_against_client: un atto di un giudice o di un'amministrazione che va contro il cliente: una sentenza, "
    "un'ordinanza, un ordine, una sanzione, un diniego, una revoca;\n"
    "- claim_against_client: un'altra parte chiede a un giudice, o al cliente, qualcosa dal cliente: un pagamento, un "
    "risarcimento, una restituzione, la risoluzione di un contratto;\n"
    "- client_claims: il cliente chiede a un giudice o all'altra parte qualcosa. Un diniego, un'obiezione o una difesa "
    "non sono una domanda;\n"
    "- client_appeals_or_applies: il cliente impugna una decisione o presenta un'istanza o un ricorso a un giudice o a "
    "un'amministrazione.\n"
    "Non elencare le frasi che non dicono nessuna di queste cose. Elenca al massimo {max_items} frasi, le più chiare, "
    "nell'ordine del testo.\n"
    "Rispondi solo con un oggetto JSON: {{\"frasi\": [{{\"id\": \"S…\", \"tipo\": \"…\"}}]}}; nessuna frase: "
    "{{\"frasi\": []}}. Non copiare le frasi.")
# 79.19.40.44 (part 3): an empty reply with a named client is a form fault -- asked once more (bozza)
ROLE_REASK = ("La risposta non indica nessuna frase, ma il cliente {client} è nominato nel testo. Rileggi le frasi e "
              "indica quelle che dicono che cosa viene fatto al cliente o che cosa fa il cliente, ciascuna con il suo "
              "tipo. Se davvero nessuna frase lo dice, rispondi {{\"frasi\": []}}.")


def role_system() -> str:
    """ROLE_SYSTEM with its cap (ROLE_MAX_ITEMS)."""
    return ROLE_SYSTEM.format(max_items=ROLE_MAX_ITEMS)


def cut_content(exc: BaseException) -> str:
    """79.19.40.41 (part 2c): the text a call cut by its length had written («LengthFinishReasonError»: its
    .completion's first choice), "" for any other failure."""
    if "Length" not in type(exc).__name__:
        return ""
    try:
        return str(exc.completion.choices[0].message.content or "")      # type: ignore[attr-defined]
    except Exception:           # noqa: BLE001 -- nothing to keep
        return ""


def role_numbers_on() -> bool:
    from .feature_flags import enabled as flag
    return flag(ROLE_NUMBERS_FLAG, False)


def role_kwargs() -> Dict[str, Any]:
    """ROLE_BY_NUMBERS' own call: json object (FORMAT), temperature 0 and the fixed seed, thinking off."""
    from . import deterministic_calls
    return {"temperature": 0, "max_tokens": ROLE_TOKENS, "response_format": dict(FORMAT),
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, **deterministic_calls.sampling(0)}


def _role_default_call(messages: List[Any]) -> str:
    from . import ai_chat
    ai_chat._stage_count()
    from . import judging_fixed         # 79.19.40.60 (part 2): at 0 and the seed, observed (switch on)
    kwargs = judging_fixed.fixed_kwargs(role_kwargs(), "request_blueprint")
    judging_fixed.observe(kwargs, "request_blueprint")
    response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
    return ai_chat._reply_text(response, ROLE_TOKENS)


def described_client(text: str) -> str:
    """The words that name the reader's client without a name (CLIENT_WORDS), as the text first writes them; ""."""
    m = re.search(r"(?<![\w])(?:" + CLIENT_WORDS + r")(?![\w])", text or "", re.IGNORECASE)
    return " ".join(m.group(0).split()) if m else ""


def role_by_numbers(text: str, client: str, call: Optional[Callable[[List[Any]], str]] = None,
                    named: bool = False) -> Dict[str, Any]:
    """The one call: {"ids": [...], "kinds": {id: kind}, "dropped": [{id, tipo, why}], "error"?}. An id not among the
    sentences, a kind outside ROLE_KINDS: that item dropped. Never raises. 79.19.40.44 (part 3): named -- the client is
    named: a reply that lists no sentence (empty, or no JSON) is a form fault, asked once more (ROLE_REASK, the reply
    kept in the conversation); «reasked» in the result."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from . import case_frame
    sents = case_frame.numbered_sentences(text or "")
    human = f"CLIENTE: {client}\nFRASI:\n" + "\n".join(f"{x['id']} {x['text']}" for x in sents)
    messages = [SystemMessage(content=role_system()), HumanMessage(content=human)]
    out, raw = _role_ask(messages, sents, call)
    if named and not out["ids"] and not str(out.get("error") or "").startswith("chiamata fallita"):
        again, raw2 = _role_ask(messages + [AIMessage(content=str(raw or "")),
                                            HumanMessage(content=ROLE_REASK.format(client=client))], sents, call)
        out = {**again, "reasked": True, **({"first_error": out["error"]} if out.get("error") else {})}
    return out


def _role_ask(messages: List[Any], sents: Sequence[Dict[str, Any]], call: Optional[Callable[[List[Any]], str]]
              ) -> Tuple[Dict[str, Any], str]:
    """One role call and its reading: (the result as role_by_numbers gives it, the raw reply)."""
    from concurrent.futures import ThreadPoolExecutor
    import contextvars
    from . import case_frame
    out: Dict[str, Any] = {"ids": [], "kinds": {}, "dropped": [], "sentences": len(sents)}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="role_by_numbers")
    try:
        raw = pool.submit(contextvars.copy_context().run, call or _role_default_call, messages
                          ).result(timeout=ROLE_DEADLINE_S)
    except Exception as exc:        # noqa: BLE001 -- no reading: the intake's role
        raw = cut_content(exc)      # 79.19.40.41 (part 2c): a reply cut by its length keeps its complete items
        if not raw:
            out["error"] = f"chiamata fallita: {type(exc).__name__}"
            return out, ""
        out["cut"] = type(exc).__name__
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    m = re.search(r"\{.*\}", str(raw or ""), re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else None
    except ValueError:
        data = None
    items = data.get("frasi") if isinstance(data, dict) else None
    if not isinstance(items, list):
        salvaged = [{"id": a, "tipo": b} for a, b in _ROLE_ITEM_RE.findall(str(raw or ""))]
        if not salvaged:
            out["error"] = "risposta non JSON" if not isinstance(data, dict) else "manca «frasi»"
            return out, str(raw or "")
        items = salvaged            # 79.19.40.41 (part 2c): the complete items of a cut reply
        out["salvaged"] = len(salvaged)
    known = {x["id"] for x in sents}
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = case_frame._ids_of(item.get("id"))
        kind = str(item.get("tipo") or item.get("kind") or "").strip().lower()
        if kind == ROLE_NONE:       # 79.19.40.41 (part 2c): a «none» item says nothing of the role
            continue
        if len(out["ids"]) >= ROLE_MAX_ITEMS:
            out.setdefault("capped", 0)
            out["capped"] += 1
            continue
        if not sid or sid[0] not in known:
            out["dropped"].append({"id": str(item.get("id")), "tipo": kind, "why": "id inesistente"})
        elif kind not in ROLE_KINDS:
            out["dropped"].append({"id": sid[0], "tipo": kind, "why": "tipo fuori elenco"})
        elif sid[0] not in out["kinds"]:
            out["ids"].append(sid[0])
            out["kinds"][sid[0]] = kind
    return out, str(raw or "")


def kinds_family(family: str) -> str:
    """79.19.40.44 (part 3): the rule set a family (or a rito) reads the kinds by -- «penale» (penale, penale_gdp),
    «pubblico» (amministrativo, tributario), «civile» (the civil riti, lavoro, famiglia, esecuzione, fallimentare);
    "" unknown."""
    f = str(family or "").lower()
    if f.startswith("penale"):
        return "penale"
    if f in ("amministrativo", "tributario"):
        return "pubblico"
    if f in ("civile", "lavoro", "famiglia", "esecuzione", "fallimentare"):
        return "civile"
    return ""


def role_from_kinds(kinds: Sequence[str], family: str) -> Tuple[str, str]:
    """(side, family) the kinds give; the family is never changed (79.19.40.44, part 3: the family is the frame's
    rito -- a charge no longer moves it). By the family's rule set (kinds_family):
    penale -- a charge or a decision against the client: «difesa» (the accused); none of them: "" (the intake's);
    pubblico -- a decision against the client (a charge read as one) or the client's appeal or application: «attore»
    (the applicant); else "";
    civile -- only a claim against the client: «difesa» (the defendant); only the client's claims, appeals or
    applications: «attore» (the claimant); both: "" («misto», mixed_kinds); else "";
    unknown -- as civile, and a charge: «difesa»."""
    got = {str(k) for k in kinds} - {ROLE_NONE}
    rules = kinds_family(family)
    if rules == "penale":
        return (SIDE_DEFENCE if got & {"charge_against_client", "decision_against_client"} else ""), family
    if rules == "pubblico":
        if "charge_against_client" in got:
            got = (got - {"charge_against_client"}) | {"decision_against_client"}
        return (SIDE_CLAIM if got & {"decision_against_client", "client_appeals_or_applies"} else ""), family
    if not rules and "charge_against_client" in got:
        return SIDE_DEFENCE, family
    defends = "claim_against_client" in got
    claims = bool(got & {"client_claims", "client_appeals_or_applies"})
    if defends and claims:
        return "", family
    return (SIDE_DEFENCE if defends else SIDE_CLAIM if claims else ""), family


def mixed_kinds(kinds: Sequence[str], family: str) -> bool:
    """79.19.40.44 (part 3): a civil (or unknown) family's reading with a claim against the client and a claim of the
    client's own -- «misto»: the intake's role stays."""
    got = set(kinds)
    return kinds_family(family) in ("civile", "") and "claim_against_client" in got and \
        bool(got & {"client_claims", "client_appeals_or_applies"})


def rule_family(state: Dict[str, Any], posture: Dict[str, Any]) -> Tuple[str, str]:
    """79.19.40.44 (part 3): (the family or rito the kinds are read by, where it comes from): the frame's verified rito
    («quadro»), else the posture's rito («posizione»), else its family."""
    from . import case_frame
    try:
        rito = case_frame.bound(state, "rito")
    except Exception:           # noqa: BLE001 -- no frame: the posture's
        rito = None
    if rito:
        return str(rito), "quadro"
    rito = str(posture.get("intake_rito") or posture.get("rito") or "")
    if kinds_family(rito):
        return rito, "posizione"
    return str(posture.get("family") or ""), "posizione"


def settle_role(state: Dict[str, Any], text: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """79.19.40.39 (part 2b, REQUEST_TYPES): the client's role read from what the case says is done to or by the client
    (role_evidence) -- any defence evidence -> the family's defending role (a client against whom a claim, a charge or a
    decision exists is never «attore»); else claim evidence -> the claiming role; else the posture's role when it names
    a side (DEFENCE_WORDS / CLAIM_WORDS); else the request's task (intake.task_side); else the claiming role as a
    reading -- never «neutro». Stored in state["role_settled"] {client, role, side, by, why, evidence, was}; the
    posture's role (and state["posture"]) set to it, so the line step's side, the header and the act table read one
    source (part 3b). Logged ROLE_EVENT. None: the switch off, or no client named and none of the client's words read.
    79.19.40.39.1 (part 2): the reading always runs first and wins over the intake's position when they disagree
    (logged «reading», «intake», «won»); a conviction (conviction_reading: a «condanna» and a request to appeal, or a
    sentence convicting the client) fixes the accused; a client reported, investigated or charged and nothing civil
    against it is in a penal matter whatever the posture's family (logged «family_was»); a second call (the act's
    prepared) never reads the first call's role as the intake's."""
    if not enabled():
        return None
    st = state or {}
    bp = (st.get("intake") or {}).get("blueprint") or {}
    client = str(bp.get("client") or "")
    named = bool(client) and client != UNKNOWN
    posture = st.get("posture") if isinstance(st.get("posture"), dict) else {}
    family = str(posture.get("family") or posture.get("rito") or (st.get("intake") or {}).get("rito") or "")
    if text is None:
        from . import interactive_flow
        try:
            text = interactive_flow.case_text(st)
        except Exception:       # noqa: BLE001
            text = str(st.get("text") or "")
    numbers = role_numbers_on()
    # 79.19.40.40 (part 2, ROLE_BY_NUMBERS): the patterns are not consulted; the client as written, or described
    ev = {"defence": [], "claim": []} if numbers else role_evidence(text or "", client if named else "")
    convicted = conviction_reading(st, text or "", client if named else "")
    described = "" if named or not numbers else described_client(text or "")
    if not named and not (ev["defence"] or ev["claim"] or convicted or described):
        return None
    earlier = st.get("role_settled") if isinstance(st.get("role_settled"), dict) else {}
    # the intake's position: the posture's role as the intake gave it -- never a role this step set before
    now = str(posture.get("role") or "")
    was = str(earlier.get("was") or "") if earlier and earlier.get("role") == now else now
    family_was = family
    nb: Optional[Dict[str, Any]] = None
    nb_side = ""
    mixed = False
    by_family, family_from = family, ""
    if numbers and not convicted:
        who = client if named else described
        key = hashlib.sha1(f"{who}\n{text or ''}".encode("utf-8")).hexdigest()[:16]
        nb = dict(earlier["numbers"]) if isinstance(earlier.get("numbers"), dict) and \
            earlier["numbers"].get("key") == key else {**role_by_numbers(text or "", who, named=named), "key": key,
                                                       "client": who}
        # 79.19.40.44 (part 3): the kinds read by the frame's rito; the family never changed by the role call
        by_family, family_from = rule_family(st, posture)
        kinds = list(nb["kinds"].values())
        nb_side = role_from_kinds(kinds, by_family)[0]
        mixed = mixed_kinds(kinds, by_family)
    penal = (bool(convicted) or any(PENAL_EVIDENCE_RE.search(x) for x in ev["defence"])) and \
        not any(CIVIL_EVIDENCE_RE.search(x) for x in ev["defence"])
    if penal and not family.startswith("penale") and not numbers:      # .44 (part 3): never with ROLE_BY_NUMBERS
        family = "penale"
    defending, claiming = roles_of(family)
    if numbers and nb is not None and not kinds_family(by_family) and "charge_against_client" in nb["kinds"].values():
        defending, claiming = roles_of("penale")        # an unknown family: a charged client is the accused
    if convicted:
        role, by, why = defending, BY_CONVICTION, convicted
    elif nb_side:
        role = defending if nb_side == SIDE_DEFENCE else claiming
        by, why = BY_NUMBERS, ", ".join(f"{i}: {nb['kinds'][i]}" for i in nb["ids"] if nb["kinds"][i] != "none")
    elif ev["defence"]:
        role, by, why = defending, BY_TEXT, ev["defence"][0]
    elif ev["claim"]:
        role, by, why = claiming, BY_TEXT, ev["claim"][0]
    elif was in DEFENCE_WORDS:
        role, by, why = defending, BY_POSTURE, was
    elif was in CLAIM_WORDS:
        role, by, why = claiming, BY_POSTURE, was
    else:
        from . import intake
        task = intake.task_side(text or "")
        if task:
            role, by, why = (defending if task == "defending" else claiming), BY_TASK, task
        else:
            role, by, why = claiming, BY_READING, "nessuna azione contro il cliente risulta dal testo"
            from . import client_line   # 79.19.40.69 (CLIENT_LINE): the reading default logged, not applied
            if client_line.log_only("settle_role", f"{role}: {why}"):
                return None
    side = SIDE_DEFENCE if role == defending else SIDE_CLAIM
    intake_side = SIDE_DEFENCE if was in DEFENCE_WORDS else SIDE_CLAIM if was in CLAIM_WORDS else ""
    read_by = (BY_TEXT, BY_CONVICTION, BY_NUMBERS)
    out = {"client": client if named else described, "role": role, "side": side, "by": by, "why": why,
           "evidence": ev, "was": was, "family": family, "reading": {"role": role if by in read_by else "",
                                                                    "why": why if by in read_by else ""},
           "intake": was, "won": "lettura" if by in read_by else "posizione" if by == BY_POSTURE
           else by, **({"family_was": family_was} if family != family_was else {}),
           **({"mixed": True} if mixed else {}),
           **({"numbers": nb} if nb is not None else {})}
    if nb is not None:
        from .verbose_logger import vlog as _vlog
        _vlog(ROLE_NUMBERS_EVENT, {"client": nb.get("client"), "ids": nb["ids"], "kinds": nb["kinds"], "role": role,
                                   "intake": was, "won": out["won"], "by": by, "family": by_family,
                                   "family_from": family_from, **({"mixed": True} if mixed else {}),
                                   **({"reasked": True} if nb.get("reasked") else {}),
                                   **({"dropped": nb["dropped"]} if nb.get("dropped") else {}),
                                   **({"error": nb["error"]} if nb.get("error") else {})})
    if by in read_by and intake_side and intake_side != side:
        out["overrode"] = was
    st["role_settled"] = out
    if isinstance(st.get("posture"), dict):
        st["posture"]["role"] = role
        st["posture"]["role_why"] = f"{by}: {why}"
        if family != family_was:
            st["posture"]["family"] = family
    from .verbose_logger import vlog
    vlog(ROLE_EVENT, {k: out[k] for k in ("client", "role", "side", "by", "why", "was", "family", "reading", "intake",
                                          "won") + tuple(x for x in ("family_was", "overrode") if x in out)})
    return out


def settled_role(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The role settle_role stored ({} with none or the switch off)."""
    got = (state or {}).get("role_settled")
    from . import client_position       # 79.19.40.59 (part 1, CLIENT_POSITION): the record's, established or not
    if client_position.role_side(state) is not None and isinstance(got, dict) and got.get("by") == client_position.EVENT:
        return dict(got)
    return dict(got) if enabled() and isinstance(got, dict) and got.get("role") else {}


HEAVIER_FLAG = "HEAVIER_ONLY_STATED"


def heavier_only_stated() -> bool:
    """79.19.40.47 (HEAVIER_ONLY_STATED, default off)."""
    from .feature_flags import enabled as _enabled
    return _enabled(HEAVIER_FLAG, False)


GIVEN_FRAME_FLAG = "GIVEN_BY_FRAME"
GIVEN_FRAME_EVENT = "given_by_frame"


def given_by_frame_on() -> bool:
    """79.19.40.48.1 (GIVEN_BY_FRAME, default off)."""
    from .feature_flags import enabled as _enabled
    return _enabled(GIVEN_FRAME_FLAG, False)


def frame_case_ids(frame: Optional[Dict[str, Any]], message: str) -> List[str]:
    """79.19.40.48.1: the message's sentences (numbered: the ids of the blueprint's log) outside the request sentences
    (request_sentences) that name a party the case frame verified -- the frame read «ok» and «parti» among its verified
    fields; a party is in a sentence by the frame's own name match (case_frame.name_found: its words exactly, titles
    aside), or by the sentence ids the frame cited for it (FRAME_BY_NUMBERS: case_frame.numbered_sentences of the
    message, matched to these by text). [] with no frame, another status, «parti» not verified, or every party only in
    the request sentences."""
    if not isinstance(frame, dict) or frame.get("status") != "ok" or "parti" not in (frame.get("verified") or ()):
        return []
    parties = [p for p in ((frame.get("frame") or {}).get("parti") or []) if isinstance(p, dict) and p.get("nome")]
    if not parties:
        return []
    from . import case_frame
    sents = numbered(message)
    asked = {s["id"] for s in request_sentences(sents)}
    story = [s for s in sents if s["id"] not in asked]
    cited: Dict[str, str] = {}
    if any(p.get("frasi") for p in parties):
        try:
            cited = {str(x["id"]): " ".join(str(x.get("full") or x.get("text") or "").split())
                     for x in case_frame.numbered_sentences(message)}
        except Exception:       # noqa: BLE001 -- the names alone
            cited = {}
    out: List[str] = []
    for s in story:
        flat = " ".join(s["text"].split())
        by_name = any(case_frame.name_found(s["text"], p["nome"]) for p in parties)
        by_ids = any(cited.get(str(i)) and (cited[str(i)] in flat or flat in cited[str(i)])
                     for p in parties for i in p.get("frasi") or [])
        if by_name or by_ids:
            out.append(s["id"])
    return out


def given_by_frame(field: str, was: Any, now: Any, frame: Optional[Dict[str, Any]], message: str) -> Any:
    """79.19.40.48.1 (GIVEN_BY_FRAME): «now» in place of «was» -- the intake's facts false, the blueprint's given
    «niente» -- when the switch is on and the case frame verified a party in a sentence outside the request sentences
    (frame_case_ids); logged given_by_frame {field, was, now, ids}. Else «was», nothing logged."""
    if not given_by_frame_on():
        return was
    try:
        ids = frame_case_ids(frame, message)
    except Exception:           # noqa: BLE001 -- nothing read: the rules' value
        logger.warning("given_by_frame: the frame's parties not read", exc_info=True)
        return was
    if not ids:
        return was
    from .verbose_logger import vlog
    vlog(GIVEN_FRAME_EVENT, {"field": field, "was": was, "now": now, "ids": ids})
    return now


def charge_stated(state: Dict[str, Any], charge: str) -> bool:
    """79.19.40.47: the charge is among the stated ones -- interactive_flow.exposure_stated, the list the computed part
    reads (the frame's verified charge, a charge named in the case, the intake's contestazione, the case's charge
    sentences), compared by article and law; nothing read: not stated."""
    from . import interactive_flow as flow
    st = state or {}
    try:
        stated = flow.exposure_stated(st, st.get("posture") or {})
    except Exception:           # noqa: BLE001 -- nothing read: none stated
        return False

    def key(label: str) -> Any:
        try:
            return flow._key(flow._parse_label(str(label)))
        except Exception:       # noqa: BLE001 -- not a label: the text itself
            return str(label)
    return key(charge) in {key(x) for x in stated}


def heavier_than_charge(state: Dict[str, Any], labels: Sequence[str], rows: Sequence[Dict[str, Any]] = (),
                        charge: str = "") -> List[str]:
    """79.19.40.39 (part 2b): for a client settled on the defending side of a penal matter, the labels whose maximum
    pena (posture.max_pena, the procedural store) is above the charge's or the decision's (charge: the frame's
    addebito, else state["charge"]) -- no line and no ground argues them. [] when the role is not the defence, the
    matter is not penal, or the charge's pena is not stated. 79.19.40.47 (HEAVIER_ONLY_STATED): only against a stated
    charge (charge_stated); another -- the first reading's hypothesis, any guess -- removes nothing, logged
    {skipped «ipotesi», charge, would_remove}."""
    got = settled_role(state)
    if not got or got.get("side") != SIDE_DEFENCE or not str(got.get("family") or "").startswith("penale"):
        return []
    if not charge:
        c = (state or {}).get("charge")
        charge = str(c.get("article") or "") if isinstance(c, dict) else str(c or "")
    if not charge:
        return []
    from . import posture as posture_mod
    base = posture_mod.max_pena(charge, rows)
    if base is None:
        return []
    out = []
    for label in labels or []:
        p = posture_mod.max_pena(str(label), rows)
        if p is not None and p > base:
            out.append(str(label))
    from . import established          # 79.19.40.46 (part 1, STATED_ONLY): a guess removes nothing, logged
    if established.guess_skip(state, charge, out):
        return []
    if heavier_only_stated() and not charge_stated(state, charge):     # 79.19.40.47: only against a stated charge
        from .verbose_logger import vlog
        vlog("heavier_than_charge", {"skipped": established.GUESS_SKIPPED, "charge": charge, "would_remove": out})
        return []
    if out:
        from .verbose_logger import vlog
        vlog("heavier_than_charge", {"charge": charge, "charge_max": base, "removed": out})
    return out


def solution_act(text: str) -> bool:
    """79.19.40.39 (part 2f): the request asks for the solution (data «parere_solution»: the solution, an opinion, the
    line, the strategy) and for an act it does not name (act_reading: named False)."""
    data = kinds_data().get("parere_solution") or {}
    sol, act = _rx(data.get("solution")), _rx(data.get("act"))
    if sol is None or act is None or not sol.search(text or "") or not act.search(text or ""):
        return False
    return not act_reading(text or "").get("named")


def read(message: str, upload: str = "", intake_result: Optional[Dict[str, Any]] = None,
         call: Optional[Callable[[List[Any]], str]] = None, log: bool = True,
         settled: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The blueprint of one request (see the module's doc). 79.19.40.49: part 1 (REQUEST_OBJECT_DECIDES) -- a verb of
    writing makes its sentence a request and decides nothing by itself, the thing it governs does (object_reading);
    one that governs nothing nameable leaves «asked» to the model. Part 2 -- settled: the user's reply to the
    confirmation question (confirm_answer), «asked» and the act from it, «by» «user», no rule or model read."""
    sents = numbered(message)
    req = request_sentences(sents)
    req_text = " ".join(s["text"] for s in req)
    given = given_of(message, upload)
    if given == "niente":       # 79.19.40.48.1 (GIVEN_BY_FRAME): a party the frame verified in the story is a case
        given = given_by_frame("given", given, "caso", (intake_result or {}).get("case_frame"), message)
    has_upload = given in ("documento", "entrambi")
    marker = _rx(kinds_data().get("request_marker"))
    asking = marker is None or any(marker.search(s["text"]) for s in req)
    objects = object_reading(req_text) if object_decides_on() and not settled else None    # 79.19.40.49 (part 1)
    writes = bool(objects and objects["verbs"])
    asking = asking or writes                   # part 1: a verb of writing makes its sentence a request
    # no sentence asks: the last one is the story's -- its words decide nothing (the model names the request)
    kinds = rule_kinds(req_text, has_upload) if asking and not settled else []
    if writes and object_kinds(objects):        # part 1: the thing asked for decides, beside what the rules read
        order = [k for k in kinds_data().get("precedence") or ASKED]
        found = set(kinds) | set(object_kinds(objects))
        kinds = [k for k in order if k in found] + [k for k in kinds if k not in order]
    unsettled_verb = writes and not object_kinds(objects)     # part 1: a verb that governs nothing nameable
    if kinds and all_parts_on():        # 79.19.40.52 (part 3): one more part beside a kind the rules read
        more = [k for k in parts_kinds(req_text) if k not in kinds]
        if more:
            order = [k for k in kinds_data().get("precedence") or ASKED]
            found = set(kinds) | set(more)
            kinds = [k for k in order if k in found] + [k for k in found if k not in order]
    why = ""
    case_given = given in CASE_GIVEN
    if settled:                 # 79.19.40.49 (part 2): the user's reply to the confirmation question
        asked, also, by, why = str(settled.get("asked") or "parere"), list(settled.get("also") or []), USER, \
            "precisato dall'utente"
    elif kinds:
        asked, also, by = kinds[0], kinds[1:], RULE
    elif case_given and not asking:     # 79.19.40.38 (part 4e): a narrated case and no request sentence
        asked, also, by, why = "parere", [], RULE, "un caso narrato, nessuna richiesta"
    elif case_given and any(s["text"].rstrip().endswith("?") for s in req):
        asked, also, by, why = "parere", [], RULE, "una domanda su un caso narrato"      # 79.19.40.38 (part 4b)
    elif given == "niente" and not unsettled_verb:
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
            if unsettled_verb:      # part 1: the verb alone never reads «atto» -- a case's default is the opinion
                asked = "parere" if case_given else ("altro" if asked == "atto" else asked)
            also, by, why = [], DEFAULT, f"modello: {got.get('error')}"
    act_object = object_act(objects) if writes else {"named": False, "name": ""}
    if not settled and not act_object["named"] and solution_act(req_text) and \
            (asked in ("atto", "parere", "altro", "quesito") or "atto" in also):
        # 79.19.40.39 (part 2f): «la soluzione e l'atto più adeguato» -- a parere, also [atto] (the act offered)
        also = ["atto"] + [k for k in ([asked] + list(also)) if k not in ("atto", "parere", "altro", "quesito")]
        asked, by, why = "parere", RULE, "la soluzione e un atto non nominato"
    if case_given:              # 79.19.40.38 (part 4b): a question about a narrated case is no quesito
        asked, also, moved = case_primary(asked, also)
        if moved:
            why = why or f"«{moved}» su un caso narrato"
    order = [k for k in kinds_data().get("precedence") or ASKED]
    also = [k for k in order if k in set(also) and k != asked]
    act = act_reading(" ".join(s["text"] for s in req)) if asked == "atto" else {"named": False, "name": ""}
    if asked == "atto" and not act.get("named") and act_object["named"]:     # part 1: the act the verb governs
        act = dict(act_object)
    if settled and asked == "atto":     # part 2: the act the reply names, else the request's own
        got_act = dict(settled.get("act") or {})
        act = got_act if got_act.get("named") else act
    out = {"asked": asked, "also": also, "given": given, "act": act,
           "request_sentences": [s["id"] for s in req], "client": client_of(message, intake_result) or UNKNOWN,
           "by": by}
    if writes:                  # part 1: what was read (scripts/blueprint_report.py, the request_object log)
        out["request_object"] = objects
    named = client_named(message)                                  # 79.19.40.38 (part 4f): the form that named it
    if named["name"] and out["client"] == named["name"]:
        out["client_phrase"] = named["phrase"]
    if kinds:
        out["rule_hits"] = rule_hits(req_text, has_upload)         # 79.19.40.38 (part 4b): the patterns that sorted it
    reading = stage_reading(upload, intake_result, message)       # 79.19.40.38 (part 3c): its source kept
    out["stage"], out["stage_from"] = reading["stage"], reading["from"]
    if reading["title_article"]:
        out["stage_title"] = reading["title_article"]
    if why:
        out["why"] = why
    if all_parts_on() and len([asked] + also) >= 2:     # 79.19.40.52 (part 3): every part, in the order asked
        out["parts"] = parts_order(req_text, [asked] + also, has_upload)
    if log:
        from .verbose_logger import vlog
        vlog(EVENT, out)
    return out


# --- 79.19.40.52 (part 3, REQUEST_ALL_PARTS): every part of a request ---------------------------------------------------
# A request asking more than one thing keeps every part: the file's «all_parts» forms (bozza) name one more part beside a
# kind the rules read («esponga le azioni esperibili» beside «illustri gli istituti»: the opinion part); the parts are
# ordered as the request asks them (the first words naming each) in the blueprint's «parts». What runs is the existing
# composition -- the recipe row for «asked» and «also» (parere with also [istituti]: the opinion with «Istituti in gioco»;
# each part's own recipe unchanged); the institutes section follows the opinion when the request asks the opinion first
# (opinion_writer). An act with another part: the act's path as today -- the institutes in its premise, no opinion
# written (logged, request_parts' «in_answer»). Off: nothing read, nothing logged.
ALL_PARTS_FLAG = "REQUEST_ALL_PARTS"
PARTS_EVENT = "request_parts"
# what serves each part in the answer (log only, «bozza»)
IN_PARERE = "il parere"
IN_ISTITUTI_FIRST = "la sezione «Istituti in gioco», in apertura del parere"
IN_ISTITUTI_AFTER = "la sezione «Istituti in gioco», dopo il parere"
IN_ISTITUTI_FORM = "la forma degli istituti"
IN_ISTITUTI_CLOSING = "la sezione «Iniziative per …» in chiusura, quando la richiesta nomina il cliente"
IN_ATTO = "l'atto"
IN_ATTO_ISTITUTI = "la premessa dell'atto («Istituti in breve»), prima dell'atto, come oggi"
IN_ATTO_NOT = "non scritto: il percorso dell'atto oggi non lo scrive"
IN_TODAY = "come oggi"


def all_parts_on() -> bool:
    return _on(ALL_PARTS_FLAG)


def parts_kinds(text: str) -> List[str]:
    """The kinds the file's «all_parts» forms name in the request's sentences."""
    pats = ((kinds_data().get("all_parts") or {}).get("kinds") or {})
    return [k for k, xs in pats.items() if k in ASKED and any(p.search(text or "") for p in _all(xs))]


def _first_at(text: str, kind: str, upload: bool) -> Optional[int]:
    data = kinds_data()
    if kind in set(data.get("upload_only") or []) and not upload:
        pats = []
    else:
        pats = list((data.get("kinds") or {}).get(kind) or [])
    pats += list(((data.get("all_parts") or {}).get("kinds") or {}).get(kind) or [])
    at = [m.end() for p in _all(pats) for m in [p.search(text or "")] if m]
    return min(at) if at else None


def parts_order(text: str, kinds: Sequence[str], upload: bool = False) -> List[str]:
    """The kinds in the order the request asks them: by where the first form naming each ends in the request's sentences
    (where the thing asked is named: a form may open on a verb that governs both, «esponga i rimedi e illustri gli
    istituti»); a kind no form names (the model's reading) after them, in the file's precedence."""
    order = [k for k in kinds_data().get("precedence") or ASKED]
    rank = {k: i for i, k in enumerate(order)}
    at = {k: _first_at(text, k, upload) for k in kinds}
    return sorted(dict.fromkeys(kinds), key=lambda k: (at[k] is None, at[k] if at[k] is not None else 0,
                                                       rank.get(k, len(order))))


def opinion_first(bp: Optional[Dict[str, Any]]) -> bool:
    """The request asks the opinion before the institutes (blueprint «parts»), with the switch on."""
    parts = list((bp or {}).get("parts") or [])
    return all_parts_on() and "parere" in parts and "istituti" in parts and \
        parts.index("parere") < parts.index("istituti")


def _in_answer(part: str, bp: Dict[str, Any]) -> str:
    asked = bp.get("asked")
    if asked == "parere":
        if part == "parere":
            return IN_PARERE
        if part == "istituti":
            return IN_ISTITUTI_AFTER if opinion_first(bp) else IN_ISTITUTI_FIRST
    if asked == "istituti":
        if part == "istituti":
            return IN_ISTITUTI_FORM
        if part == "parere":
            return IN_ISTITUTI_CLOSING
    if asked == "atto":
        if part == "atto":
            return IN_ATTO
        if part == "istituti":
            return IN_ATTO_ISTITUTI
        if part == "parere":
            return IN_ATTO_NOT
    return IN_TODAY


def parts_line(bp: Dict[str, Any]) -> Dict[str, Any]:
    """The «request_parts» record: the parts in the order asked, and for each its own recipe row (route/form, as it
    would run alone) and what serves it in this answer (the composed recipe)."""
    parts = list(bp.get("parts") or [bp.get("asked")])
    per = []
    for k in parts:
        row = recipe({"asked": k, "given": bp.get("given"), "also": []})
        per.append({"part": k, "recipe": f"{row.get('route')}/{row.get('form')}", "in_answer": _in_answer(k, bp)})
    composed = recipe(bp)
    return {"parts": parts, "recipe_per_part": per,
            "composed": f"{composed.get('route')}/{composed.get('form')}" + (
                "+" + "+".join(composed.get("also") or []) if composed.get("also") else "")}


# --- the recipe ------------------------------------------------------------------------------------------------------------

def recipe(blueprint: Dict[str, Any]) -> Dict[str, Any]:
    """The row of data/request_recipes.json for the blueprint's «asked» (and «given», where the row names it); the
    «today» row when none matches."""
    for row in recipes_data().get("rows") or []:
        if row.get("asked") != blueprint.get("asked"):
            continue
        if row.get("given") and blueprint.get("given") not in row["given"]:
            continue
        if row.get("also") and not set(row["also"]) <= set(blueprint.get("also") or ()):     # 79.19.40.38 (4a)
            continue
        return dict(row)
    return {"asked": blueprint.get("asked"), "route": TODAY, "form": TODAY, "deliverable": ""}


# --- 79.19.40.59 (part 2, CASE_GETS_OPINION, default off): a narrated case gets the opinion ------------------------------
# With «given» «caso» the recipe is the opinion whatever «asked» says: the blueprint's «asked» becomes «parere» (the one
# read kept in «asked_read»); an «asked» «istituti», or «istituti» among the parts or «also», adds «istituti» to «also» --
# the opinion then opens with the short institutes section (opinion_writer.PARERE_ISTITUTI_OPENING, «## Istituti in
# gioco», before the lines). The institutes form stays for a request with no case. Logged «case_gets_opinion» {asked,
# given, recipe_before, recipe_after} for every request with a case. Off: nothing of this runs.
CASE_OPINION_FLAG = "CASE_GETS_OPINION"
CASE_OPINION_EVENT = "case_gets_opinion"


def case_opinion_on() -> bool:
    return _on(CASE_OPINION_FLAG)


def case_opinion(bp: Dict[str, Any], log: bool = True) -> Dict[str, Any]:
    """The blueprint with the opinion's «asked» when it gives a case (part 2); else as it is."""
    if not isinstance(bp, dict) or bp.get("given") != "caso":
        return bp
    asked = bp.get("asked")
    also = [x for x in bp.get("also") or [] if x != "parere"]
    if asked == "istituti" or "istituti" in (bp.get("parts") or []):
        also = list(dict.fromkeys(also + ["istituti"]))
    out = {**bp, "asked": "parere", "also": also}
    if asked != "parere":
        out["asked_read"] = asked
    if log:
        from .verbose_logger import vlog

        def shown(b: Dict[str, Any]) -> str:
            r = recipe(b)
            return f"{r.get('route')}/{r.get('form')}" + ("+" + "+".join(r.get("also")) if r.get("also") else "")
        vlog(CASE_OPINION_EVENT, {"asked": asked, "given": bp.get("given"), "recipe_before": shown(bp),
                                  "recipe_after": shown(out)})
    return out


def applied(result: Dict[str, Any], message: str, upload: str = "", refers_to_upload: bool = False,
            call: Optional[Callable[[List[Any]], str]] = None, settled: Optional[Dict[str, Any]] = None,
            log: bool = True) -> Dict[str, Any]:
    """The intake's result with its deliverable, route and form derived from the blueprint and its recipe -- the later
    steps receive the fields they receive today. «case_first»: the intake's own route for that deliverable
    (intake.route_of: a matter the corpus refuses keeps the out-of-scope copy, as today); «act_case»: ROUTE_ACT;
    «generation»: intake.GENERATION; «today»: the intake's deliverable and route unchanged. The case is the upload when
    the system gave one and the request is about it or the message narrates nothing (as the intake's own rule).
    79.19.40.49: part 1 (REQUEST_OBJECT_DECIDES) -- the intake's deliverable follows «asked» on whether an act is wanted
    (object_aligned), before the recipe; part 2 (REQUEST_CONFIRM) -- a reading not certain (confirm_reasons) routes to
    ROUTE_CONFIRM, the recipe's route kept in «route_unconfirmed», the reasons in «confirm» (read on the intake before
    the recipe: an act with ACT_DRAFTING off is the recipe's opinion, never a disagreement); settled: the user's reply
    (confirm_answer), read in place of the rules and the model. log False: no log line (scripts/blueprint_report.py)."""
    bp = read(message, upload, result, call, log=log, settled=settled)
    if case_opinion_on():               # 79.19.40.59 (part 2, CASE_GETS_OPINION): a case gets the opinion
        bp = case_opinion(bp, log=log)
    if object_decides_on() or settled:
        result = object_aligned(result, bp, upload, log=log)
    out = _recipe_applied(result, bp, upload, refers_to_upload)
    if log and all_parts_on():          # 79.19.40.52 (part 3): the parts and what serves each, once per answer
        from .verbose_logger import vlog
        vlog(PARTS_EVENT, parts_line(bp))
    if confirm_on() and not settled:
        why = confirm_reasons(bp, result, message)
        if why:
            out["confirm"] = {"why": why, "asked": bp.get("asked"), "also": list(bp.get("also") or []),
                              "act": dict(bp.get("act") or {})}
            out["route_unconfirmed"], out["route"] = out.get("route"), ROUTE_CONFIRM
    return out


def _recipe_applied(result: Dict[str, Any], bp: Dict[str, Any], upload: str, refers_to_upload: bool
                    ) -> Dict[str, Any]:
    """applied()'s recipe step (unchanged from 79.19.40.48.1)."""
    from . import intake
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
        from . import act_drafting
        if act_drafting.drafting_on():
            out["route"] = ROUTE_ACT
        else:                   # 79.19.40.41 (part 1, ACT_DRAFTING off): the opinion, closing on the act named
            out["deliverable"], out["form"] = "parere", "parere"
            out["route"] = intake.route_of(out, bool(upload))
            out["act_drafting"] = False
    elif row["route"] == "generation":
        out["route"] = intake.GENERATION
    elif row["route"] == "ask":                 # 79.19.40.39 (part 2c): no case, no opinion
        out["route"] = ROUTE_ASK
    return out


# --- 79.19.40.49: knowing whether an opinion or an act is asked ------------------------------------------------------------

OBJECT_FLAG = "REQUEST_OBJECT_DECIDES"      # part 1
CONFIRM_FLAG = "REQUEST_CONFIRM"            # part 2
STATES_FLAG = "ANSWER_STATES_REQUEST"       # part 3
INITIALS_FLAG = "CLIENT_INITIALS"           # part 4
OBJECT_EVENT = "request_object"
CONFIRM_EVENT = "request_confirm"
CONFIRM_ASKED_EVENT = "request_confirm_asked"
ROUTE_CONFIRM = "confirm_request"           # part 2: the reading not certain -- one question, nothing else runs
USER = "user"                               # «by»: the user's reply to that question settled «asked»
CONFIRM_ID = "request_confirm"
CONFIRM_KIND = "scelta"
CONFIRM_CHOICES = ("Parere", "Atto")        # «bozza»
CONFIRM_QUESTION = ("Prima di procedere devo sapere che cosa ti serve: un parere sul caso, oppure la redazione di un "
                    "atto? Se ti serve un atto, indica quale (per esempio un ricorso, un atto di citazione, una "
                    "comparsa di costituzione). Rispondi «Parere» o «Atto», oppure scrivilo con parole tue.")  # «bozza»
CONFIRM_UNSETTLED = "la risposta non indica né un parere né un atto: parere"     # «bozza» (log only)
# part 3 («bozza»): the computed part's first line, never the model's
STATED_LEAD = "Richiesta letta"
STATED_CONFIRMED = " (come precisato)"
STATED_LINE = "{lead}: {asked}."
STATED_ACT_DRAFTED = "atto — {name}"
STATED_ACT_OFF = "atto ({name})"
STATED_ACT_UNNAMED = "non indicato"
STATED_ACT_NOT_ACTIVE = "La redazione degli atti non è attiva: segue il parere, con l'atto adatto al caso."
STATED_JOIN = " e "
STATED_KINDS = {"parere": "parere", "istituti": "istituti che il caso solleva", "quesito": "quesito",
                "revisione_documento": "revisione del documento", "calcolo": "calcolo",
                "ricerca_giurisprudenza": "ricerca di giurisprudenza", "altro": "altro"}
# the intake's deliverable for a blueprint's «asked» (part 1: the intake follows the blueprint on whether an act is wanted)
DELIVERABLE_OF = {"parere": "parere", "istituti": "parere", "atto": "atto", "quesito": "quesito",
                  "revisione_documento": "revisione_documento", "calcolo": "calcolo",
                  "ricerca_giurisprudenza": "ricerca_giurisprudenza", "altro": "altro"}


def _on(flag: str) -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(flag, False)


def object_decides_on() -> bool:
    """79.19.40.49 (part 1, REQUEST_OBJECT_DECIDES, default off)."""
    return _on(OBJECT_FLAG)


def confirm_on() -> bool:
    """79.19.40.49 (part 2, REQUEST_CONFIRM, default off)."""
    return _on(CONFIRM_FLAG)


def states_request_on() -> bool:
    """79.19.40.49 (part 3, ANSWER_STATES_REQUEST, default off)."""
    return _on(STATES_FLAG)


def initials_on() -> bool:
    """79.19.40.49 (part 4, CLIENT_INITIALS, default off)."""
    return _on(INITIALS_FLAG)


# --- part 1: the thing asked for decides ---------------------------------------------------------------------------------

def _object_data() -> Dict[str, Any]:
    return kinds_data().get("request_object") or {}


def act_table_names() -> List[str]:
    """The acts' names of data/act_by_stage.json (read, never changed), longest first."""
    try:
        from . import act_drafting
        rows = act_drafting.table().get("rows") or []
    except Exception:           # noqa: BLE001 -- no table: the file's words alone
        return []
    names = {" ".join(str(a.get("name") or "").split()) for r in rows for a in r.get("acts") or []
             if isinstance(a, dict)}
    return sorted((n for n in names if n), key=len, reverse=True)


def _object_rx() -> Optional["re.Pattern"]:
    data = _object_data()
    lead, parere, atto = data.get("lead"), data.get("parere"), data.get("atto")
    if not (lead and parere and atto):
        return None
    names = [r"\s+".join(re.escape(w) for w in n.split()) for n in act_table_names()]
    try:
        return re.compile(f"{lead}(?P<noun>(?P<parere>\\b(?:{parere})\\b)|(?P<atto>\\b(?:{'|'.join(names + [atto])})"
                          f"(?![\\w])))", re.IGNORECASE)
    except re.error as exc:
        logger.warning("request_blueprint: the object pattern does not compile (%s)", exc)
        return None


def _clause_end(text: str, pos: int) -> int:
    m = re.compile(r"[.?!;]").search(text, pos)
    return min(m.start() if m else len(text), pos + 160)


def object_phrase(text: str, start: int, kind: str) -> Dict[str, Any]:
    """{"phrase", "named"} of an object at start: an act from its noun to the file's «act_stop», at most «act_max_words»
    words, named unless the phrase is only «atto» («act_bare») or leaves the act to the reader («unnamed_act»); an
    opinion's noun alone, never named."""
    rest = text[start:]
    if kind != "atto":
        word = re.match(r"[\wÀ-ÿ]+", rest)
        return {"phrase": word.group(0) if word else "", "named": False}
    data = kinds_data()
    stop, bare = _rx(data.get("act_stop")), _rx(data.get("act_bare"))
    unnamed = _all(data.get("unnamed_act") or [])
    cut = stop.search(rest) if stop else None
    words = " ".join(rest[:cut.start() if cut else len(rest)].split()).split()[:int(data.get("act_max_words") or 8)]
    phrase = re.sub(r"\s+(?:più|maggiormente)$", "", " ".join(words).strip(" ,;:."), flags=re.IGNORECASE)
    tail = text[start:start + len(phrase) + 60]
    named = bool(phrase) and not (bare and bare.match(phrase)) and not any(
        u.search(phrase) or (phrase.lower().split()[-1] in ("atto", "atti") and u.search(tail)) for u in unnamed)
    return {"phrase": phrase, "named": named}


def object_reading(text: str) -> Dict[str, Any]:
    """79.19.40.49 (part 1): {"verbs", "objects": [{kind, phrase, named}]} in the request's text -- each verb of writing
    or preparing (the file's «write_verbs») and what it governs: the object right after it (past the «lead»: articles,
    «bozza di» …), «parere» or «atto», and the objects joined to it («coordination»: «parere e atto di citazione») in
    the same clause. A verb that governs nothing nameable («scrivimi qualcosa su …») has no object."""
    text = text or ""
    verbs_rx, obj, coord = _rx(_object_data().get("write_verbs")), _object_rx(), _rx(_object_data().get("coordination"))
    out: Dict[str, Any] = {"verbs": [], "objects": []}
    if verbs_rx is None or obj is None:
        return out
    seen = set()
    for vm in verbs_rx.finditer(text):
        out["verbs"].append(" ".join(vm.group(0).split()).lower())
        end = _clause_end(text, vm.end())
        m = obj.match(text, vm.end())
        while m is not None and m.start("noun") < end:
            kind = "parere" if m.group("parere") else "atto"
            got = object_phrase(text, m.start("noun"), kind)
            if (kind, got["phrase"].lower()) not in seen:
                seen.add((kind, got["phrase"].lower()))
                out["objects"].append({"kind": kind, **got})
            nxt = None              # an object joined to it in the clause («parere e atto di citazione»)
            for c in (coord.finditer(text, m.end("noun"), end) if coord is not None else []):
                cand = obj.match(text, c.end())
                if cand is not None and cand.start("noun") < end:
                    nxt = cand
                    break
            m = nxt
    out["verbs"] = list(dict.fromkeys(out["verbs"]))
    return out


def object_kinds(reading: Optional[Dict[str, Any]]) -> List[str]:
    """The kinds the objects name, in the file's precedence."""
    kinds = {o["kind"] for o in (reading or {}).get("objects") or []}
    order = [k for k in kinds_data().get("precedence") or ASKED]
    return [k for k in order if k in kinds]


def object_act(reading: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """{"named", "name"} of the first act object (named first)."""
    acts = [o for o in (reading or {}).get("objects") or [] if o["kind"] == "atto"]
    best = next((o for o in acts if o["named"]), None)
    return {"named": True, "name": best["phrase"]} if best else {"named": False, "name": ""}


def object_aligned(result: Dict[str, Any], bp: Dict[str, Any], upload: str = "", log: bool = True
                   ) -> Dict[str, Any]:
    """79.19.40.49 (part 1): the intake's result with its deliverable following the blueprint's «asked» when the two
    differ on whether an act is wanted (DELIVERABLE_OF; the route the intake gives it, intake.route_of); logged
    request_object {verb, object, asked_before (the intake's reading), asked_after, deliverable_before,
    deliverable_after} when the request has a verb of writing or the deliverable moved."""
    from . import intake
    out = dict(result)
    before = str(out.get("deliverable") or "")
    asked = str(bp.get("asked") or "")
    moved = (before == "atto") != (asked == "atto") and asked in DELIVERABLE_OF
    if moved:
        out["deliverable"] = DELIVERABLE_OF[asked]
        out["route"] = intake.route_of(out, bool((upload or "").strip()))
    reading = bp.get("request_object") or {}
    if log and (moved or reading.get("verbs")):
        from .verbose_logger import vlog
        vlog(OBJECT_EVENT, {"verb": list(reading.get("verbs") or []),
                            "object": [o.get("phrase") for o in reading.get("objects") or []],
                            "asked_before": INTAKE_MAP.get(before, before), "asked_after": asked,
                            "deliverable_before": before, "deliverable_after": out.get("deliverable")})
    return out


# --- part 2: not certain, the user asked once ------------------------------------------------------------------------------

def _act_noun_spans(text: str) -> List[Tuple[int, int]]:
    atto = _object_data().get("atto")
    pattern = _rx(rf"\b(?:{atto})\b") if atto else None
    return [m.span() for m in pattern.finditer(text or "")] if pattern else []


def everyday_only(text: str) -> bool:
    """U4: every act word of the request's text stands in an everyday phrase («prendere atto», «in atto», «dare atto»,
    «fare ricorso a»: the file's «everyday_atto»), and no verb of writing («write_verbs») or of asking («asking_verbs»)
    is there."""
    data = _object_data()
    spans = _act_noun_spans(text)
    if not spans:
        return False
    everyday = [m.span() for p in _all(data.get("everyday_atto") or []) for m in p.finditer(text or "")]
    if not all(any(a <= s and e <= b for a, b in everyday) for s, e in spans):
        return False
    verbs = [_rx(data.get("write_verbs")), _rx(data.get("asking_verbs"))]
    return not any(v is not None and v.search(text or "") for v in verbs)


def stage_read(bp: Dict[str, Any], intake_result: Optional[Dict[str, Any]]) -> bool:
    """A stage read from the case or from a document: the act's title (stage_reading «title»), or the intake's stage
    read by a rule, the model or the frame (its default «pre_filing» is none)."""
    if bp.get("stage_from") == STAGE_FROM_TITLE and bp.get("stage"):
        return True
    res = intake_result or {}
    stage = str(res.get("stage") or bp.get("stage") or "")
    how = str((res.get("confidence") or {}).get("stage") or DEFAULT)
    return stage not in ("", UNKNOWN) and how != DEFAULT


def confirm_reasons(bp: Dict[str, Any], intake_result: Optional[Dict[str, Any]], message: str = "") -> List[str]:
    """79.19.40.49 (part 2): why the reading is not certain -- U1 «by» default (neither the rules nor the model settled
    «asked»); U2 the intake's deliverable and «asked» differ on whether an act is wanted (after part 1); U3 «asked» atto,
    the act not named, no stage read (stage_read: the table cannot choose the act); U4 «atto» read by the rules from
    everyday words only (everyday_only) in the request sentences. [] when certain, or settled by the user's reply."""
    if bp.get("by") == USER:
        return []
    out = []
    if bp.get("by") == DEFAULT:
        out.append("U1")
    if intake_result is not None and (str(intake_result.get("deliverable") or "") == "atto") != (bp.get("asked") == "atto"):
        out.append("U2")
    if bp.get("asked") == "atto" and not (bp.get("act") or {}).get("named") and not stage_read(bp, intake_result):
        out.append("U3")
    if bp.get("asked") == "atto" and bp.get("by") == RULE:
        sents = numbered(message)
        ids = set(bp.get("request_sentences") or [])
        req = " ".join(s["text"] for s in sents if s["id"] in ids)
        if everyday_only(req):
            out.append("U4")
    return out


def confirm_answer(reply: str) -> Dict[str, Any]:
    """79.19.40.49 (part 2): the reply to the question, read as its answer and nothing else -- {"asked", "also", "act":
    {named, name}, "settled"}: an act named (the act objects' words and the act table's names, anywhere in the reply) or
    «atto» is «atto», an opinion's word (or «Parere») is «parere», both: atto first and parere in «also»; nothing: «parere»,
    settled False."""
    text = " ".join(str(reply or "").split())
    data = _object_data()
    names = [r"\s+".join(re.escape(w) for w in n.split()) for n in act_table_names()]
    atto_rx = _rx(rf"\b(?:{'|'.join(names + [data.get('atto') or 'att[oi]'])})(?![\w])")
    parere_rx = _rx(rf"\b(?:{data.get('parere') or 'parere'})\b")
    act_m = atto_rx.search(text) if atto_rx else None
    has_parere = bool(parere_rx and parere_rx.search(text))
    if act_m:
        act = object_phrase(text, act_m.start(), "atto")
        return {"asked": "atto", "also": ["parere"] if has_parere else [],
                "act": {"named": act["named"], "name": act["phrase"] if act["named"] else ""}, "settled": True}
    if has_parere:
        return {"asked": "parere", "also": [], "act": {"named": False, "name": ""}, "settled": True}
    return {"asked": "parere", "also": [], "act": {"named": False, "name": ""}, "settled": False}


def confirm_card(why: Sequence[str]) -> Dict[str, Any]:
    """The question as the interactive flow's card carries its questions (interactive_flow.interaction's «questions»,
    one entry), with its choices and free text."""
    return {"schema": "interactive_case/1", "state": CONFIRM_ID, "round": 0, "topics": [], "other_profiles": [],
            "facts": [], "questions": [{"id": CONFIRM_ID, "n": 1, "text": CONFIRM_QUESTION, "kind": CONFIRM_KIND,
                                        "choices": list(CONFIRM_CHOICES), "free_text": True, "why": list(why)}],
            "chosen": [], "changes": [], "actions": []}


# --- part 3: the answer says what was read --------------------------------------------------------------------------------

def request_line(bp: Optional[Dict[str, Any]], drafted_act: str = "") -> str:
    """79.19.40.49 (part 3, ANSWER_STATES_REQUEST): the computed part's first line -- «Richiesta letta: …» for «asked»
    then each of «also»: an opinion, the institutes, an act (drafted: its name, drafted_act; ACT_DRAFTING off: the name
    or «non indicato», then the line that drafting is not active); «(come precisato)» after the confirmation question.
    "" with the switch off or no blueprint."""
    if not states_request_on() or not isinstance(bp, dict) or not bp.get("asked"):
        return ""
    from . import act_drafting
    name = str(drafted_act or (bp.get("act") or {}).get("name") or "")
    drafting = bool(drafted_act) or act_drafting.drafting_on()
    parts, off = [], False
    kinds = [bp["asked"]] + [k for k in bp.get("also") or [] if k != bp["asked"]]
    if all_parts_on() and set(bp.get("parts") or []) == set(kinds):     # 79.19.40.52 (part 3): in the order asked
        kinds = list(bp["parts"])
    for kind in kinds:
        if kind == "atto":
            if drafting and name:
                parts.append(STATED_ACT_DRAFTED.format(name=name))
            else:
                parts.append(STATED_ACT_OFF.format(name=name or STATED_ACT_UNNAMED))
                off = off or not drafting
        elif kind in STATED_KINDS:
            parts.append(STATED_KINDS[kind])
    if not parts:
        return ""
    lead = STATED_LEAD + (STATED_CONFIRMED if bp.get("by") == USER else "")
    line = STATED_LINE.format(lead=lead, asked=STATED_JOIN.join(parts))
    return f"{line} {STATED_ACT_NOT_ACTIVE}" if off else line


# --- part 4: a client's name written as initials --------------------------------------------------------------------------

_INITIALS_AT = re.compile(r"(?:[A-ZÀ-Ý]\.[ \t]?){1,4}(?:(?<= )(?P<surname>[A-ZÀ-Ý][a-zà-ÿ'’]+))?")


def whole_name(text: str, name: str, at: Optional[int] = None) -> str:
    """79.19.40.49 (part 4, CLIENT_INITIALS): a name the readers cut at an initial's full stop («M» of «M.R.», «M.R»
    of «M.R.», «T» of «T.», «M» of «M. Rossi») read whole where the text writes it: initials («M.R.», «M. R.», «T.»),
    or one or more initials and a surname («M. Rossi»); a sentence's final full stop is never the name's (only an
    initial's stop is). at: where the name starts in the text (else its first occurrence). The name as given otherwise,
    or with the switch off."""
    name = str(name or "")
    if not initials_on() or not name or not text:
        return name
    bare = name.strip().rstrip(".")
    starts = [at] if at is not None else [m.start() for m in re.finditer(r"(?<![\w.])" + re.escape(bare), text)]
    for start in starts:
        m = _INITIALS_AT.match(text, start)
        if m is None:
            continue
        got = m.group(0).rstrip()
        sur = m.group("surname")
        if sur and not _a_surname(text, sur, m.end("surname")):
            got = text[m.start():m.start("surname")].rstrip()
        if len(got) > len(name.strip()) and got.replace(" ", "").startswith(bare.replace(" ", "")):
            return got
    return name


def _a_surname(text: str, word: str, end: int) -> bool:
    """A capitalised word after an initial is its surname, not the next sentence's first word: no usual opener, and
    punctuation or the text's end after it, or the word written elsewhere in the text too."""
    if word in _sentence_openers():
        return False
    after = text[end:end + 1]
    return after in ("", ",", ";", ":", ")", ".", "?", "!") or len(re.findall(rf"(?<![\w]){re.escape(word)}(?![\w])",
                                                                             text)) >= 2


def _sentence_openers() -> set:
    try:
        from . import query_router
        return set(query_router._SENTENCE_OPENERS) | set(query_router._NOT_NAMES)
    except Exception:           # noqa: BLE001
        return set()
