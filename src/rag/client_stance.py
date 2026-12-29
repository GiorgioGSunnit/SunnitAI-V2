"""79.19.40.74 (5, CLIENT_STANCE, default off; read only with CLIENT_LINE on): who invokes the rule, who must prove it.

k4 r0138 (the client the defendant of an enrichment claim): «Secondo deve dimostrare l'esistenza di una giusta causa … la
posizione di Secondo appare fragile»; k4 r0681 (the client the parents of the injured girl): «L'art. 2048 c.c. non si
applica ai genitori di Caia». The writer applied the chosen rule to the wrong side. The role and side tables do not
decide it: on fresh cases (n1 r0778, r0815) the side read «attore» for two clients who resist the claim.

The frame call (case_frame.read; with CLIENT_LINE its reasoning on) is asked one more key (PROMPT_NUMBERS, by numbers;
PROMPT_QUOTE, by quotes): «posizione_cliente» {valore «propone» | «resiste», the case sentences that show it}. Code
checks the grounding (read_reply): by numbers, every id among the case's numbered sentences (case_frame.Cited) and at
least one; by quotes, the quote found in the text (case_frame.quote_check). Any other value, no grounding, an id not
among the sentences, a quote not in the text: no stance. The result kept on the frame's result («stance»: {valore,
verified, quote, ids, why}), logged «client_stance».

verified(state): the frame's stance when verified and the frame's client is the established client (client_lock /
CLIENT_LINE; a client the lawyer named who is not the frame's: no stance). With one:
  - each outcome of the writer's plan (writer_plan.build: every path) carries one line (on_plan, «stance»; printed by
    writer_plan.block after the outcome's heading): ADVANCES_LINE (the counterparty: the frame's «controparte»
    parties, else COUNTERPARTY_DEFAULT) or RESISTS_LINE; none for an outcome that is the client's own defence (DEFENCE:
    an outcome labelled «linea difensiva», or a c.p. general-part article of an accused -- analysis_step.in_defence_set),
    where neither fixed line is right;
  - the header «Il parere è scritto per …» (opinion_note.party) says the client and the stance (HEADER_ADVANCES /
    HEADER_RESISTS).
With none: no stance line, and the header names the client without a side (HEADER_NONE; no client: the note's
«party_unknown»). CHOSEN_SUPPORT's requirement rule gains RULE (with a stance) or RULE_NO_STANCE: a requirement is
checked on the party the rule binds, never on the client by default. Off: nothing asked, nothing read.

79.19.40.75 (1): n2 r2576 -- a ricorrente who lost two grades answered «resiste» on the request sentence alone («valuti le
difese più opportune»). The question is now about the dispute as a whole: who brought the claim, appeal or application;
having lost a grade does not make the client the one who resists. A verified answer that contradicts the frame's verified
role (role_conflict: attore / ricorrente / persona_offesa with «resiste», convenuto / resistente / imputato with
«propone») is no stance: no line, no side in the header, logged «client_stance_conflict».
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "CLIENT_STANCE"
EVENT = "client_stance"
KEY = "stance"                      # the frame's result: the verified answer
PLAN_KEY = "stance"                 # a plan outcome: its stance line
FIELD = "posizione_cliente"
ADVANCES, RESISTS = "propone", "resiste"
_ADVANCES_WORDS = ("propone", "propon", "avanza", "fa valere", "agisce", "accusa", "attore", "ricorrente")
_RESISTS_WORDS = ("resiste", "resist", "si difende", "difende", "contesta", "convenuto", "resistente", "imputato")

PROMPT_NUMBERS = (                                                                                      # «bozza»
    "\nAggiungi all'oggetto JSON, dopo «ruolo», la chiave \"posizione_cliente\": {\"valore\": \"propone | resiste\", "
    "\"frasi\": [\"S…\"]} oppure null. La domanda riguarda la controversia nel suo insieme, dal suo inizio: «propone» "
    "se è il cliente ad avere promosso la causa, il ricorso, la domanda o l'accusa contro un'altra parte; «resiste» se "
    "la causa, il ricorso, la domanda o l'accusa è stata promossa contro il cliente. Chi impugna una decisione conserva "
    "la posizione che aveva quando la controversia è iniziata: avere perso un grado non fa del cliente chi resiste, e "
    "le «difese» chieste all'avvocato non lo dicono. Le frasi sono quelle del caso che mostrano chi ha promosso la "
    "controversia. Se il testo non lo mostra: null.")
PROMPT_QUOTE = (                                                                                        # «bozza»
    "\nAggiungi all'oggetto JSON, dopo «ruolo», la chiave \"posizione_cliente\": {\"valore\": \"propone | resiste\", "
    "\"frase\": \"<la frase del testo che lo mostra, tra virgolette, come il testo la scrive>\"} oppure null. La domanda "
    "riguarda la controversia nel suo insieme, dal suo inizio: «propone» se è il cliente ad avere promosso la causa, il "
    "ricorso, la domanda o l'accusa contro un'altra parte; «resiste» se la causa, il ricorso, la domanda o l'accusa è "
    "stata promossa contro il cliente. Chi impugna una decisione conserva la posizione che aveva quando la controversia "
    "è iniziata: avere perso un grado non fa del cliente chi resiste, e le «difese» chieste all'avvocato non lo dicono. "
    "La frase è quella del caso che mostra chi ha promosso la controversia. Se il testo non lo mostra: null.")
ADVANCES_LINE = ("L'assistito invoca questa norma contro {controparte}: i requisiti vanno verificati sulla controparte "  # «bozza»
                 "e sui fatti; la prova spetta all'assistito, salvo che il testo dell'articolo la ponga a carico "
                 "dell'altra parte.")
RESISTS_LINE = ("Questa norma è invocata contro l'assistito: la prova dei requisiti spetta a chi la invoca; "  # «bozza»
                "l'assistito ne contesta i requisiti e oppone le eccezioni.")
COUNTERPARTY_DEFAULT = "la controparte"                                                              # «bozza»
# 79.19.40.80 (1, PLAN_NOTE_NEUTRAL, default off): an article the lawyer chose on the card (line_choice.chosen) gets,
# in place of RESISTS_LINE, a note that leaves the side to the facts -- the client may rely on the chosen article (the
# company invoking art. 1456 c.c.), where «invocata contro l'assistito» is false. Other articles: unchanged.
NEUTRAL_FLAG = "PLAN_NOTE_NEUTRAL"
NEUTRAL_LINE = ("Norma indicata dal difensore. Stabilisci dai fatti se l'assistito la invoca o la subisce, e scrivi "  # «bozza»
                "di conseguenza: chi la invoca ne prova i requisiti, chi la subisce li contesta e oppone le eccezioni.")
NEUTRAL = "neutra (scelta dal difensore)"   # (log) the outcome's line
PLAN_PREFIX = "- chi invoca la norma: {line}"                                                       # «bozza»
HEADER_ADVANCES = "Il parere è scritto per {client}, che fa valere la pretesa o l'accusa."           # «bozza»
HEADER_RESISTS = "Il parere è scritto per {client}, che resiste alla pretesa o all'accusa."           # «bozza»
HEADER_NONE = "Il parere è scritto per {client}."                                                    # «bozza»
# 79.19.40.82 (3, HEADER_CLEAN): a plural client, the plural verb
HEADER_ADVANCES_PLURAL = "Il parere è scritto per {client}, che fanno valere la pretesa o l'accusa."  # «bozza»
HEADER_RESISTS_PLURAL = "Il parere è scritto per {client}, che resistono alla pretesa o all'accusa."  # «bozza»
RULE = (" Ogni requisito si verifica sulla parte che la norma vincola, come dice per ciascun esito la riga «chi invoca "  # «bozza»
        "la norma»: mai sull'assistito per il solo fatto che è l'assistito.")
RULE_NOTE = (" Ogni requisito si verifica sulla parte che la norma vincola, come dice per ciascun esito la nota su chi "  # «bozza»
             "invoca la norma: mai sull'assistito per il solo fatto che è l'assistito.")       # .75 (3, PLAN_NOTES_HIDDEN)
RULE_NO_STANCE = (" Ogni requisito si verifica sulla parte che la norma vincola: mai sull'assistito per il solo fatto "  # «bozza»
                  "che è l'assistito.")
WHY_VALUE, WHY_NO_GROUND, WHY_BAD_ID, WHY_QUOTE, WHY_NONE = (
    "valore fuori schema", "nessuna frase citata", "id non tra le frasi del caso", "citazione non nel testo",
    "campo assente o null")
WHY_OTHER_CLIENT = "il cliente stabilito non è quello del quadro"
# 79.19.40.75 (1): the verified answer against the frame's verified role -- the role's side (data/case_frame.json
# «lato_del_ruolo»: victim = attore / ricorrente / persona_offesa, accused = convenuto / resistente / imputato) with
# «resiste» / «propone»: no stance, logged
CONFLICT_EVENT = "client_stance_conflict"
CONFLICT_KEY = "conflict"
_CONFLICTING = {"victim": RESISTS, "accused": ADVANCES}
DEFENCE = "difesa propria"          # (log) an outcome with no line


def enabled() -> bool:
    from . import client_line, feature_flags
    return feature_flags.enabled(FLAG, False) and client_line.enabled()


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("client_stance: not logged", exc_info=True)


def prompt_addition(numbers: bool) -> str:
    """The frame prompt's extra instruction ("" off)."""
    if not enabled():
        return ""
    return PROMPT_NUMBERS if numbers else PROMPT_QUOTE


def _value(raw: Any) -> str:
    v = " ".join(str(raw or "").lower().split())
    if not v:
        return ""
    if v in (ADVANCES, RESISTS):
        return v
    adv = any(w in v for w in _ADVANCES_WORDS)
    res = any(w in v for w in _RESISTS_WORDS)
    return ADVANCES if adv and not res else RESISTS if res and not adv else ""


def read_reply(raw: Any, text: str, sents: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """{valore, verified, quote, ids, why} from the frame's reply -- see the module's doc."""
    from . import case_frame
    item = raw.get(FIELD) if isinstance(raw, dict) else None
    if item is None and isinstance(raw, dict):
        item = raw.get("posizione")
    out: Dict[str, Any] = {"valore": "", "verified": False, "quote": "", "ids": [], "why": ""}
    if not isinstance(item, dict):
        out["why"] = WHY_NONE
        return out
    value = _value(item.get("valore") or item.get("value"))
    out["valore"] = value
    if not value:
        out["why"] = WHY_VALUE
        return out
    if sents is not None:
        cited = case_frame.Cited(item.get("frasi") or item.get("frase"), sents, text)
        if cited.bad:
            out.update(ids=list(cited.ids), why=WHY_BAD_ID)
            return out
        if not cited.ids:
            out["why"] = WHY_NO_GROUND
            return out
        out.update(ids=list(cited.ids), quote=" ".join(cited.texts), verified=True)
        return out
    said = item.get("frase") or item.get("perche") or item.get("perché")
    ok, quoted, why = case_frame.quote_check(text, said)
    if not ok:
        out["why"] = WHY_QUOTE if quoted else WHY_NO_GROUND
        return out
    out.update(quote=" ".join(quoted), verified=True)
    return out


def on_read(result: Dict[str, Any], raw: Any, text: str, sents: Optional[Sequence[Dict[str, Any]]] = None) -> None:
    """case_frame.read: the stance on the frame's result (KEY), logged."""
    got = read_reply(raw, text, sents)
    clash = role_conflict((result or {}).get("frame"), got) if got.get("verified") else None
    if clash:                           # 79.19.40.75 (1): the answer contradicts the verified role -- no stance
        got[CONFLICT_KEY] = clash
        _log_conflict({"where": "frame", **clash})
    result[KEY] = got
    _log({"where": "frame", **got})


def _log_conflict(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(CONFLICT_EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("client_stance: conflict not logged", exc_info=True)


def role_conflict(frame: Any, stance: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    """79.19.40.75 (1): {valore, ruolo, lato} when the frame's verified role (its value as the text gave it, «dal_ruolo»,
    else «valore») has the side the stance contradicts; None otherwise (no role, «sconosciuto», a role with no side)."""
    from . import case_frame
    role = (frame or {}).get("ruolo") if isinstance(frame, dict) else None
    if not isinstance(role, dict) or not isinstance(stance, dict):
        return None
    value = str(role.get("dal_ruolo") or role.get("valore") or "")
    side = str((case_frame.config().get("lato_del_ruolo") or {}).get(value) or "")
    if side and _CONFLICTING.get(side) == stance.get("valore"):
        return {"valore": str(stance.get("valore")), "ruolo": value, "lato": side}
    return None


def _client(state: Dict[str, Any]) -> str:
    from . import case_frame, client_lock
    try:
        est = client_lock.established(state)
    except Exception:           # noqa: BLE001
        est = None
    if est and est.get("nome"):
        return str(est["nome"])
    return str(case_frame.bound(state, "cliente") or "")


def verified(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The frame's verified stance for the established client; None otherwise (switch off too)."""
    if not enabled() or not isinstance(state, dict):
        return None
    from . import case_frame, line_options
    picked = line_options.stance_picked(state)      # 79.19.40.76 (LINE_OPTIONS): the lawyer's pick on the card
    if picked:
        return {"valore": picked, "verified": True, "how": "avvocato"}
    held = case_frame.held(state)
    got = (held or {}).get(KEY) if isinstance(held, dict) else None
    if not isinstance(got, dict) or not got.get("verified") or got.get("valore") not in (ADVANCES, RESISTS):
        return None
    if got.get(CONFLICT_KEY) or role_conflict(case_frame._frame(held), got):   # 79.19.40.75 (1): against the role
        return None
    framed = case_frame.bound(state, "cliente")
    client = _client(state)
    if not framed or (client and not case_frame.same_party(client, framed)
                      and " ".join(client.lower().split()) != " ".join(str(framed).lower().split())):
        return None
    return got


def counterparty(state: Dict[str, Any]) -> str:
    from . import case_frame
    names = case_frame.counterparty_names(case_frame.held(state)) if case_frame.held(state) else []
    names = [str(x) for x in dict.fromkeys(names) if str(x or "").strip()]
    if not names:
        return COUNTERPARTY_DEFAULT
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " e " + names[-1]


def own_defence(outcome: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """An outcome that is the client's own defence: labelled «linea difensiva», or an accused's c.p. general part."""
    from . import writer_plan
    if str(outcome.get("label") or "") == writer_plan.LINE_LABEL_DEFENCE:
        return True
    try:
        from . import analysis_step as A
        return bool(writer_plan.accused(state) and A.in_defence_set(str(outcome.get("lead") or "")))
    except Exception:           # noqa: BLE001
        return False


def line_for(stance: Dict[str, Any], state: Dict[str, Any]) -> str:
    if stance.get("valore") == ADVANCES:
        return ADVANCES_LINE.format(controparte=counterparty(state))
    return RESISTS_LINE


def neutral_for(outcome: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """79.19.40.80 (1): PLAN_NOTE_NEUTRAL on and the outcome's article one the lawyer chose on the card (phase B)."""
    from . import feature_flags
    if not feature_flags.enabled(NEUTRAL_FLAG):
        return False
    from . import line_choice
    from .interactive_flow import _key, _parse_label
    chosen = line_choice.chosen(state).get("articles") or []
    lead = str(outcome.get("lead") or "")
    if not lead or not chosen:
        return False
    try:
        return _key(_parse_label(lead)) in {_key(_parse_label(str(a))) for a in chosen}
    except Exception:           # noqa: BLE001 -- a label that does not parse: no match
        return False


def on_plan(plan: Optional[Dict[str, Any]], state: Dict[str, Any]) -> None:
    """Each outcome its stance line (PLAN_KEY); none with no verified stance or for the client's own defence."""
    if not plan or not enabled():
        return
    stance = verified(state)
    lines: List[Dict[str, str]] = []
    for o in plan.get("outcomes") or []:
        if stance is None:
            continue
        if own_defence(o, state):
            lines.append({"lead": str(o.get("lead") or ""), "line": "", "why": DEFENCE})
            continue
        o[PLAN_KEY] = line_for(stance, state)
        if o[PLAN_KEY] == RESISTS_LINE and neutral_for(o, state):      # 79.19.40.80 (1, PLAN_NOTE_NEUTRAL)
            o[PLAN_KEY] = NEUTRAL_LINE
            lines.append({"lead": str(o.get("lead") or ""), "line": NEUTRAL})
            continue
        lines.append({"lead": str(o.get("lead") or ""), "line": stance["valore"]})
    _log({"where": "plan", "stance": (stance or {}).get("valore") or "", "outcomes": lines})


def plan_line(outcome: Dict[str, Any]) -> str:
    """writer_plan.block: the outcome's printed stance line ("" with none)."""
    line = str(outcome.get(PLAN_KEY) or "")
    if not line:
        return ""
    from . import plan_notes            # 79.19.40.75 (3, PLAN_NOTES_HIDDEN): a note to the writer, not a labelled line
    return plan_notes.stance_note(line) if plan_notes.enabled() else PLAN_PREFIX.format(line=line)


def header(state: Dict[str, Any]) -> Optional[str]:
    """opinion_note.party's sentence under the switch: the client and the stance; the client alone with no verified
    stance; None with no client (the caller's «party_unknown»)."""
    if not enabled():
        return None
    client = _client(state)
    if not client:
        return None
    from . import header_clean, party_names
    shown = party_names.label(client, "") or client
    shown = header_clean.name(shown)    # 79.19.40.80 (5b, HEADER_CLEAN): «per i genitori di Caio»; off: as given
    stance = verified(state)
    if stance is None:                  # 79.19.40.81 (3): no role added (79.19.40.80's 5a removed)
        return HEADER_NONE.format(client=shown)
    from . import client_line           # 79.19.40.82 (3, HEADER_CLEAN): a plural client, the plural verb
    joint = len((state.get(client_line.KEY) or {}).get("joint") or []) >= 2 \
        if isinstance(state.get(client_line.KEY), dict) else False
    if header_clean.plural(shown, joint):
        return (HEADER_ADVANCES_PLURAL if stance["valore"] == ADVANCES else HEADER_RESISTS_PLURAL).format(client=shown)
    return (HEADER_ADVANCES if stance["valore"] == ADVANCES else HEADER_RESISTS).format(client=shown)


def requirement_rule(state: Dict[str, Any]) -> str:
    """CHOSEN_SUPPORT's rule's addition ("" off)."""
    if not enabled():
        return ""
    if verified(state) is None:
        return RULE_NO_STANCE
    from . import plan_notes            # 79.19.40.75 (3): the stance is a note, not «la riga»
    return RULE_NOTE if plan_notes.enabled() else RULE
