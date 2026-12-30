"""79.19.40.76 (LINE_OPTIONS, default off, needs LINE_CHOICE): the pause's question as one card of selectable options.

The card (card): interaction.questions, in this order, only the groups that apply --
  client     «parte_assistita» (single choice): the client is not established -- sent alone first (client_line's
             question, before_prepare), because the lines depend on the side; the rest follows the answer. With the client
             established but its stance against its role (client_stance.role_conflict, or the frame's stance marked
             «conflict»): «posizione_cliente» (single choice: propone / resiste), sent with the lines; the pick is the
             stance client_stance.verified returns (stance_picked).
  line       «linea» (several may be chosen): line_choice's offered lines.
  procedural «profili_processuali» (several, none by default): when the material holds procedural articles (the live
             procedural records plan_questions.procedural_articles takes) and no request part is procedural
             (plan_questions.procedural_part): the topics those articles cover (TOPICS: appeal and time limits,
             jurisdiction and competence, interim measures, opposition) -- an article of no topic is not offered.
Every group free_text («Altro»): an article, a line in the lawyer's words, a conclusion.

Wording (word): one model call (thinking off, WORDING_TOKENS) from facts the code supplies -- a line: its article labels,
rubrica, the client and the case sentence line_choice checked; a party: its name and role; the stance: the client, its
role and the counterparty. The call may say what building the opinion on that option means for the client; it may not
rate the options, name another article or state a fact outside the data. Code checks each text (check_option): the
option's article named, no barred word (BARRED_RE), at most MAX_WORDS words, no article but its own, no figure and no
capitalised name outside the data. A text that fails, or a failed call, falls back to the code's text (the label
line_choice builds today; the client question COLLEAGUE_ASK). Kept in line_choice's record (wording), never asked twice
for the same card. Procedural topics are labelled by code (a topic and its articles, no fact to word).

Reply (reply): ChatRequest.choice {question_id: [option ids], other: "text" | {question_id: "text"}}. The client pick
goes through client_line.reply; the lines' articles, in the order chosen (MAX_ARTICLES), with «Altro» read as a typed
reply is today (line_choice.read_reply, a typed article checked in the corpus); the topics kept for
plan_questions (attach_topics: they mark the request part whose entry holds their articles, else a section of their own,
as PLAN_QUESTIONS does for a procedural question). A reply by text is read exactly as today.

Coming back: an open card keeps the conversation's state RETAIN_DAYS days (retain); the card is in the state
(record «card») and returned with the conversation (pending_card: api's GET /api/sessions/{id} «pending_interaction»).
When the state is gone, a reply to the card gets GONE_TEXT and the action «restart_case» with the case's first message
(gone_field). Logged «line_options». Off: nothing read, nothing changed.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "LINE_OPTIONS"
EVENT = "line_options"
CLIENT_ID = "parte_assistita"
STANCE_ID = "posizione_cliente"
PROC_ID = "profili_processuali"
ADVANCES_ID, RESISTS_ID = "propone", "resiste"
RETAIN_DAYS = 30
MAX_WORDS = 35
INTRO_MAX_WORDS = 60
WORDING_TOKENS = 700
CARD_LINES, CARD_CLIENT = "lines", "client"
ACTION_RESTART = "restart_case"
STATE_GONE = "gone"

# the card's code texts («bozza»: copy_export rows)
OTHER_LABEL = "Altro"                                                                               # «bozza»
LINE_GROUP = "Linee su cui impostare il parere (puoi sceglierne più d'una)"                          # «bozza»
PROC_GROUP = "Profili processuali da trattare nel parere (facoltativo)"                              # «bozza»
STANCE_ASK = "Per impostare il parere: {client} fa valere la pretesa o vi resiste?"                  # «bozza»
STANCE_ADVANCES = "{client} fa valere la pretesa o l'accusa"                                         # «bozza»
STANCE_RESISTS = "{client} resiste alla pretesa o all'accusa"                                        # «bozza»
COLLEAGUE_ASK = "Per impostare il parere: assistiamo {names}?"                                       # «bozza»
COLLEAGUE_OR = ", oppure "                                                                           # «bozza»
PARTY_ROLE = "{name}, {role}"                                                                        # «bozza»
TOPIC_LABEL = "{title} ({articles})"                                                                 # «bozza»
CHOSEN_SAID = "Linea scelta: {lines}"                                                                # «bozza»
GONE_TEXT = ("La scelta della linea non è più disponibile: i dati del caso sospeso non sono più conservati. Posso "  # «bozza»
             "ripartire dalla prima descrizione del caso.")
RESTART_LABEL = "Riparti dal primo messaggio"                                                        # «bozza»
TOPICS = (                                                         # «bozza» titles
    ("impugnazioni_termini", "Impugnazioni e termini",
     re.compile(r"impugn|appell|ricors|reclam|gravam|revocaz|cassazion|termin[ei]|decadenz", re.IGNORECASE)),
    ("giurisdizione_competenza", "Giurisdizione e competenza", re.compile(r"giurisdiz|competen", re.IGNORECASE)),
    ("cautelare", "Misure cautelari e sospensione",
     re.compile(r"cautel|sospens|sequestr|urgenz|inibitori", re.IGNORECASE)),
    ("opposizione", "Opposizione", re.compile(r"opposiz|oppors|oppone", re.IGNORECASE)),
)
# 79.19.40.83 (5, CARD_WORDING, default off, needs LINE_OPTIONS): the card's labels, titles and option texts
WORDING_FLAG = "CARD_WORDING"
MAX_WORDS_83 = 30
OPTION_LABEL = "{rubrica} ({article})"                                                             # «bozza»
OPTION_JOIN = "; "                                                                                  # «bozza»
CHARGE_LABEL = "Addebito da contrastare: {label}"                                                  # «bozza»
CLAIM_LABEL = "Pretesa da contrastare: {label}"                                                    # «bozza»
LINE_GROUP_83 = "Linee su cui impostare il parere"                                                 # «bozza»
LINE_GROUP_MANY = " (puoi sceglierne più d'una)"                                                    # «bozza»
LINE_GROUP_ONE = "Linea proposta: conferma, oppure indica un'altra norma in «Altro»"               # «bozza»
DEFENCE_GROUP = "Su che cosa impostare la difesa"                                                  # «bozza»
FALLBACK_LINE = "Il parere esamina l'applicazione {art} ai fatti del caso, con i presupposti da provare."   # «bozza»
FALLBACK_CHARGE = "Il parere esamina gli elementi dell'addebito ({art}) e gli spazi di difesa dell'assistito."  # «bozza»
FALLBACK_CLAIM = "Il parere esamina i presupposti della pretesa ({art}) e le difese dell'assistito."   # «bozza»
FALLBACK_ONE_ART = "dell'art. {label}"                                                             # «bozza»
FALLBACK_MANY_ART = "degli artt. {labels}"                                                         # «bozza»
FACT_AGAINST = "addebito o pretesa contro l'assistito, da contrastare"                              # «bozza»
WHY_SENTENCES = "più di una frase"                                                                  # «bozza»
PROMPT_83 = (                                                                                      # «bozza»
    "Sei un avvocato che scrive a un collega dello studio. Il collega deve scegliere su che cosa impostare un parere: "
    "ti do le opzioni di una scheda, ciascuna con i soli fatti che puoi usare. Per ogni opzione scrivi una sola frase, "
    "al massimo 30 parole, che dica che cosa esaminerà il parere scegliendola, nel registro di un collega, per "
    "esempio: «Il parere esamina gli elementi del reato, le aggravanti contestate e gli spazi di difesa "
    "dell'assistito.» oppure «Il parere imposta la domanda di risoluzione e il risarcimento, con i presupposti da "
    "provare.» Regole: usa soltanto i fatti dati; l'articolo è già nell'etichetta dell'opzione: puoi non nominarlo, e "
    "non nominare altri articoli; non valutare e non confrontare le opzioni (mai parole come «più solida», "
    "«probabile», «debole», «consigliata», «migliore», «preferibile», «forte»); non scrivere «Significa che», «Il "
    "caso si costruirebbe» né «Linea» seguito da un numero; nessun nome, data o cifra che non sia nei dati. Scrivi "
    "anche «intro»: una frase rivolta al collega che introduca la scelta, senza articoli.")
BARRED_83_RE = re.compile(r"\bsignifica\s+che\b|\bil\s+caso\s+si\s+costruirebbe\b|\blinea\s+(?:n\.\s*)?\d+",
                          re.IGNORECASE)
_SECOND_SENTENCE_RE = re.compile(r"[.!?;]\s+[A-ZÀ-Ý«\"]")
RESIST_ROLES_RE = re.compile(r"\b(?:imputat|indagat|convenut|resistent)\w*", re.IGNORECASE)
# 79.19.40.83 (5f): a request asking what the client risks or what can be done to him
RISK_RE = re.compile(                                                                              # «bozza»
    r"\b(?:(?:che\s+)?cosa\s+rischi\w*|rischi[ao]?\s+(?:il\s+carcere|la\s+pena|l['’]arresto|di\s+essere|"
    r"la\s+custodia|una\s+misura)|iniziative\s+(?:\w+\s+){0,4}?(?:pres[ea]|adottat[ea]|intrapres[ea]|assunt[ea])\s+"
    r"(?:\w+\s+){0,2}?(?:nei|contro)\b|(?:cosa|che)\s+(?:gli|le)\s+(?:può|potrebbe)\s+(?:accadere|succedere)|"
    r"arrest\w*|ferm[oa]\s+(?:di\s+indiziato|dell['’]indiziato)|custodi\w*\s+cautelar\w*|"
    r"misur[ae]\s+(?:cautelar|coercitiv|interdittiv|precautelar|di\s+protezione|urgenti)\w*)",
    re.IGNORECASE)
MEASURES_TOPIC = ("misure_persona", "Arresto, fermo e misure cautelari",                           # «bozza» title
                  re.compile(r"arrest|\bferm[oi]\b|custodi|cautel|coercitiv|interdittiv|allontanament|avvicinament|"
                             r"misure\s+urgenti|protezione\s+della\s+persona", re.IGNORECASE))
# the wording call («bozza»)
PROMPT = (                                                                                           # «bozza»
    "Sei un avvocato che scrive a un collega dello studio. Il collega deve scegliere come impostare un parere: ti do "
    "le opzioni di una scheda, ciascuna con i soli fatti che puoi usare. Per ogni opzione scrivi una frase "
    "professionale, al massimo 30 parole, che dica su che cosa si costruirebbe il parere scegliendola e che cosa "
    "significa per l'assistito. Regole: usa soltanto i fatti dati; nomina l'articolo dell'opzione come è scritto nei "
    "dati e nessun altro articolo; non valutare e non confrontare le opzioni (mai parole come «più solida», "
    "«probabile», «debole», «consigliata», «migliore», «preferibile», «forte»); nessun nome, data o cifra che non sia "
    "nei dati. Scrivi anche «intro»: una frase rivolta al collega che introduca la scelta, senza articoli.")
PROMPT_CLIENT = (                                                                                    # «bozza»
    " Se le opzioni sono parti, «intro» è la domanda che un collega farebbe per sapere quale parte assistiamo, con "
    "ogni parte e il suo ruolo, per esempio: «Per impostare il parere: assistiamo il Comune di Alfa, che resiste al "
    "ricorso, oppure Tizio, che lo ha proposto?»; mai «Chi assisti?». Per ogni parte: il suo nome e il suo ruolo, in "
    "poche parole.")
PROMPT_FORMAT = ' Rispondi solo con JSON: {"intro": "...", "options": {"<id>": "..."}}.'            # «bozza»
# why a worded text is not used (log, «bozza»)
WHY_CALL = "chiamata fallita"                                                                        # «bozza»
WHY_PARSE = "risposta non leggibile"                                                                 # «bozza»
WHY_MISSING = "testo mancante"                                                                       # «bozza»
WHY_ARTICLE = "articolo dell'opzione non nominato"                                                   # «bozza»
WHY_OTHER_ARTICLE = "altro articolo nominato"                                                        # «bozza»
WHY_BARRED = "parola di giudizio"                                                                    # «bozza»
WHY_LONG = "troppo lungo"                                                                            # «bozza»
WHY_FIGURE = "cifra fuori dai dati"                                                                  # «bozza»
WHY_NAME = "nome fuori dai dati"                                                                     # «bozza»
WHY_PARTY = "parte non nominata"                                                                     # «bozza»
WHY_NOT_QUESTION = "non è una domanda"                                                               # «bozza»

BARRED_RE = re.compile(
    r"\b(?:più\s+(?:solid|fort|debol|efficac|convincent)\w*|solid[aoei]\b|probabil\w*|improbabil\w*|debol\w*|"
    r"consigliat\w*|consigliabil\w*|raccomand\w*|preferibil\w*|miglior\w*|peggior\w*|fort[ei]\b|vincent\w*|"
    r"perdent\w*|rischios\w*|sicur[oaei]\b|fondat[aoei]\b|infondat\w*|convincent\w*|promettent\w*|azzardat\w*)",
    re.IGNORECASE)
_ART_NUM_RE = re.compile(r"\bart(?:t|icol[oi])?\.?\s*((?:\d+[\w-]*(?:\s*(?:,|e|ed)\s*)?)+)", re.IGNORECASE)
_NUM_RE = re.compile(r"\d+")
_TOKEN_RE = re.compile(r"[^\s]+")
_FOLD = str.maketrans({"’": "'", "‘": "'", "«": '"', "»": '"'})


def enabled() -> bool:
    from . import feature_flags, line_choice
    return line_choice.enabled() and feature_flags.enabled(FLAG, False)


def wording() -> bool:
    """79.19.40.83 (5): CARD_WORDING, under LINE_OPTIONS."""
    from . import feature_flags
    return enabled() and feature_flags.enabled(WORDING_FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001 -- a log never fails the answer
        logger.debug("line_options: not logged", exc_info=True)


def _fold(text: Any) -> str:
    return " ".join(str(text or "").translate(_FOLD).lower().split())


def _words(text: str) -> int:
    return len(str(text or "").split())


def capitalised(text: str) -> List[str]:
    """The capitalised words (three letters or more, folded) not opening a sentence or a quote: the names the text
    states."""
    out: List[str] = []
    prev = ""
    for tok in _TOKEN_RE.findall(str(text or "")):
        word = tok.lstrip("«\"'(“‘[")
        opens = not prev or prev[-1:] in ".!?:" or word != tok
        core = re.match(r"[A-ZÀ-Ý][\wÀ-ÿ'’]{2,}", word)
        if core and not opens:
            out.append(_fold(re.split(r"['’]", core.group(0))[-1] if "'" in core.group(0) or "’" in core.group(0)
                             else core.group(0)))
        prev = tok
    return out


def retain(state: Dict[str, Any]) -> None:
    """The open card's state kept RETAIN_DAYS days (interactive_flow.active reads «expires»)."""
    from . import interactive_flow as flow
    state["expires"] = (flow._now() + timedelta(days=RETAIN_DAYS)).isoformat()


# --- the facts the code supplies ---------------------------------------------------------------------------------

def client_name(state: Dict[str, Any]) -> str:
    from . import client_line, client_stance
    got = str((state.get("answered") or {}).get(CLIENT_ID) or "").strip()
    if got:
        return got
    rec = state.get(client_line.KEY) if isinstance(state.get(client_line.KEY), dict) else {}
    if rec.get("passed") and rec.get("nome"):
        return str(rec["nome"])
    try:
        return str(client_stance._client(state) or "")
    except Exception:           # noqa: BLE001
        return ""


def party_roles(state: Dict[str, Any], names: Sequence[str]) -> Dict[str, str]:
    """{name: role} -- the frame's «ruolo_nel_fatto», else the facts' role (never «cliente»)."""
    from . import case_frame, client_line, interactive_flow as flow
    pairs: List[Tuple[str, str]] = []
    try:
        held = case_frame.held(state)
        frame = case_frame._frame(held) if held else {}
        pairs += [(str(p.get("nome") or ""), str(p.get("ruolo_nel_fatto") or "")) for p in (frame or {}).get("parti")
                  or [] if isinstance(p, dict)]
    except Exception:           # noqa: BLE001 -- no frame: the facts' roles
        pass
    try:
        facts = flow._facts(flow._restored_analysis(state.get("analysis") or {}))
        pairs += [(str(p.get("name") or ""), ", ".join(x for x in str(p.get("role") or "").split(", ")
                                                     if x.strip() and x.strip() != "cliente"))
                  for p in facts.get("parties") or [] if isinstance(p, dict)]
    except Exception:           # noqa: BLE001
        pass
    out: Dict[str, str] = {}
    for n in names:
        role = next((" ".join(r.split()) for p, r in pairs if r.strip() and client_line.same_name(n, p)), "")
        out[str(n)] = role
    return out


def conflict(state: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """{client, valore, ruolo, controparte}: the client established and its stance against its role (client_stance)."""
    from . import case_frame, client_stance
    if not client_stance.enabled():
        return None
    held = case_frame.held(state)
    got = (held or {}).get(client_stance.KEY) if isinstance(held, dict) else None
    if not isinstance(got, dict) or not got.get("verified"):
        return None
    clash = got.get(client_stance.CONFLICT_KEY) or client_stance.role_conflict(case_frame._frame(held), got)
    client = client_name(state)
    if not clash or not client:
        return None
    clash = clash if isinstance(clash, dict) else {}
    return {"client": client, "valore": str(clash.get("valore") or got.get("valore") or ""),
            "ruolo": str(clash.get("ruolo") or ""), "controparte": client_stance.counterparty(state)}


def stance_picked(state: Optional[Dict[str, Any]]) -> str:
    """The stance the lawyer picked on the card (client_stance.ADVANCES / RESISTS), "" with none or the switch off."""
    if not enabled() or not isinstance(state, dict):
        return ""
    from . import client_stance, line_choice
    got = str(line_choice.record(state).get("stance") or "")
    return got if got in (client_stance.ADVANCES, client_stance.RESISTS) else ""


def _request_procedural(state: Dict[str, Any]) -> bool:
    from . import plan_questions
    try:
        return any(plan_questions.procedural_part(p) for q in plan_questions.request_questions(state)
                   for p in q["parts"])
    except Exception:           # noqa: BLE001 -- unreadable: no request part counted procedural
        return False


def procedural_topics(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """[{id, title, articles}] -- the topics the material's procedural articles cover (an article in the first topic its
    issue or rubrica matches); [] when a request part is procedural, or no procedural article is in the material."""
    from . import line_choice, plan_questions
    risk = wording() and asks_risk(state)       # 79.19.40.83 (5f): offered for a request on what the client risks
    if _request_procedural(state) and not risk:
        return []
    arts = [t["article"] for t in plan_questions.procedural_articles(state, [])]
    from . import interactive_flow as flow
    if risk:                    # 79.19.40.83 (5f): the live procedural records on arrest, custody and measures, any grade
        arts += [a for a in measures_articles(state) if a not in arts]
        _log({"step": "procedural", "risk": True, "request_procedural": _request_procedural(state),
              "articles": list(arts)})
    if not arts:
        return []
    rubriche = line_choice.rubriche_of(state, flow._restored_rows(state.get("rows") or []), arts)
    out: Dict[str, Dict[str, Any]] = {}
    topics = ((MEASURES_TOPIC,) + TOPICS) if risk else TOPICS
    for a in arts:
        rec = (state.get("records") or {}).get(a) or {}
        text = f"{rec.get('issue') or ''} {rubriche.get(a) or ''}"
        for tid, title, rx in topics:
            if rx.search(text):
                out.setdefault(tid, {"id": tid, "title": title, "articles": []})["articles"].append(a)
                break
    return [out[t[0]] for t in topics if t[0] in out]


def request_text(state: Dict[str, Any]) -> str:
    from . import plan_questions
    try:
        return " ".join(q["question"] + " " + " ".join(q["parts"]) for q in plan_questions.request_questions(state))
    except Exception:           # noqa: BLE001 -- unreadable: no request
        return ""


def asks_risk(state: Dict[str, Any]) -> bool:
    """79.19.40.83 (5f): the request asks what the client risks or what can be done to him (RISK_RE)."""
    return bool(RISK_RE.search(request_text(state)))


def measures_articles(state: Dict[str, Any]) -> List[str]:
    """79.19.40.83 (5f): the live procedural records (not dropped, graded) whose issue or rubrica is on arrest,
    custody or measures (MEASURES_TOPIC), by label."""
    from . import line_choice, plan_questions
    from . import interactive_flow as flow
    live = [str(k) for k, r in (state.get("records") or {}).items()
            if isinstance(r, dict) and not r.get("dropped") and isinstance(r.get("grade"), int)
            and plan_questions.procedural_article(k)]
    if not live:
        return []
    rubriche = line_choice.rubriche_of(state, flow._restored_rows(state.get("rows") or []), live)
    rx = MEASURES_TOPIC[2]
    return sorted(a for a in live if rx.search(f"{(state['records'][a] or {}).get('issue') or ''} "
                                               f"{rubriche.get(a) or ''}"))


def client_resists(state: Dict[str, Any]) -> bool:
    """79.19.40.83 (5b): the stance «resiste» (the card's pick, the frame's verified stance), or the client's role
    imputato / indagato / convenuto / resistente."""
    from . import client_stance
    try:
        if stance_picked(state) == client_stance.RESISTS:
            return True
        got = client_stance.verified(state)
        if got and got.get("valore") == client_stance.RESISTS:
            return True
        c = client_name(state)
        return bool(c and RESIST_ROLES_RE.search(party_roles(state, [c]).get(c) or ""))
    except Exception:           # noqa: BLE001 -- unreadable: not resisting
        return False


def penal_article(state: Dict[str, Any], label: str) -> bool:
    """79.19.40.83 (5b): a criminal matter -- the article of c.p. / c.p.p., or the settled role's family penal."""
    from . import request_blueprint
    if re.search(r"\bc\.p\.(?:p\.)?\s*$", str(label or "")):
        return True
    try:
        return str((request_blueprint.settled_role(state) or {}).get("family") or "").startswith("penale")
    except Exception:           # noqa: BLE001
        return False


def against_client(state: Dict[str, Any], articles: Sequence[str]) -> bool:
    """79.19.40.83 (5b): the client resists and the line holds the charge or claim the case states against it."""
    from . import analysis_step as A, line_choice
    stated = line_choice.stated_articles(state)
    return bool(stated) and client_resists(state) and any(A.same_article(a, b) for a in articles for b in stated)


def option_label(state: Dict[str, Any], x: Dict[str, Any]) -> str:
    """79.19.40.83 (5a, b): «<Rubrica> (art. N c.x.)» per article, no «Linea N:»; a charge or claim the client resists
    «Addebito da contrastare: …» (criminal) / «Pretesa da contrastare: …»."""
    from . import line_choice, rubrica_clean
    rub = x.get("rubriche") or {}
    parts = []
    for a in x.get("articles") or []:
        art = f"art. {line_choice.article_label(a)}"
        r = rubrica_clean.shown(rub.get(a) or "")
        parts.append(OPTION_LABEL.format(rubrica=r, article=art) if r else art)
    label = OPTION_JOIN.join(parts)
    arts = list(x.get("articles") or [])
    if arts and against_client(state, arts):
        return (CHARGE_LABEL if penal_article(state, arts[0]) else CLAIM_LABEL).format(label=label)
    return label


def fallback_text(state: Dict[str, Any], x: Dict[str, Any]) -> str:
    """79.19.40.83 (5c): the code's option text, one sentence on what the opinion examines."""
    from . import line_choice
    labels = [line_choice.article_label(a) for a in x.get("articles") or []]
    if not labels:
        return ""
    if against_client(state, x.get("articles") or []):
        art = "art. " + labels[0] if len(labels) == 1 else "artt. " + ", ".join(labels[:-1]) + " e " + labels[-1]
        return (FALLBACK_CHARGE if penal_article(state, x["articles"][0]) else FALLBACK_CLAIM).format(art=art)
    art = FALLBACK_ONE_ART.format(label=labels[0]) if len(labels) == 1 else FALLBACK_MANY_ART.format(
        labels=", ".join(labels[:-1]) + " e " + labels[-1])
    return FALLBACK_LINE.format(art=art)


def line_group_title(state: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> str:
    """79.19.40.83 (5b, d, e): one option -- LINE_GROUP_ONE; a charge or claim the client resists among them --
    DEFENCE_GROUP; else LINE_GROUP_83, «(puoi sceglierne più d'una)» with two or more."""
    if len(lines) == 1:
        return LINE_GROUP_ONE
    if any(against_client(state, x.get("articles") or []) for x in lines):
        return DEFENCE_GROUP
    return LINE_GROUP_83 + (LINE_GROUP_MANY if len(lines) >= 2 else "")


# --- the card ----------------------------------------------------------------------------------------------------

def _line_facts(state: Dict[str, Any], x: Dict[str, Any], client: str) -> Dict[str, Any]:
    from . import line_choice
    rub = x.get("rubriche") or {}
    out = {"id": x["id"], "articoli": [f"art. {line_choice.article_label(a)}" for a in x.get("articles") or []],
           "rubriche": [rub[a] for a in x.get("articles") or [] if rub.get(a)], "assistito": client,
           "frase_del_caso": str((x.get("sentence") or {}).get("text") or x.get("fact") or "")}
    if wording():                       # 79.19.40.83 (5b, c): the rubriche as shown; the charge the client resists
        from . import rubrica_clean
        out["rubriche"] = [r for r in (rubrica_clean.shown(v) for v in out["rubriche"]) if r]
        if against_client(state, x.get("articles") or []):
            out["posizione"] = FACT_AGAINST
    return out


def groups(state: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """(the card's kind, its groups with the code's texts) -- the wording not yet applied."""
    from . import line_choice
    rec = line_choice.record(state)
    if rec.get("status") == line_choice.STATUS_CLIENT:
        q = dict(rec.get("client_question") or {})
        names = list(q.get("names") or [c.get("id") for c in q.get("choices") or []])
        roles = party_roles(state, names)
        shown = [PARTY_ROLE.format(name=n, role=roles[n]) if roles.get(n) else n for n in names]
        ask = COLLEAGUE_ASK.format(names=COLLEAGUE_OR.join([", ".join(shown[:-1])] + shown[-1:]) if len(shown) > 1
                                   else (shown[0] if shown else ""))
        return CARD_CLIENT, [{"id": CLIENT_ID, "kind": "party", "text": ask, "multiple": False, "required": True,
                              "free_text": True, "other_label": OTHER_LABEL, "names": names,
                              "choices": [{"id": n, "label": n, "text": s, "role": roles.get(n) or ""}
                                          for n, s in zip(names, shown)]}]
    out: List[Dict[str, Any]] = []
    clash = conflict(state)
    if clash:
        from . import client_stance
        c = clash["client"]
        out.append({"id": STANCE_ID, "kind": "stance", "text": STANCE_ASK.format(client=c), "multiple": False,
                    "required": True, "free_text": True, "other_label": OTHER_LABEL, "conflict": clash,
                    "choices": [{"id": ADVANCES_ID, "label": STANCE_ADVANCES.format(client=c),
                                 "text": STANCE_ADVANCES.format(client=c), "stance": client_stance.ADVANCES},
                                {"id": RESISTS_ID, "label": STANCE_RESISTS.format(client=c),
                                 "text": STANCE_RESISTS.format(client=c), "stance": client_stance.RESISTS}]})
    lines = rec.get("lines") or []
    q = line_choice.question(lines, LINE_GROUP)
    for c in q["choices"]:
        c["text"] = c["label"]
    if wording():                       # 79.19.40.83 (5a-e)
        by_id = {x["id"]: x for x in lines}
        q["text"] = line_group_title(state, lines)
        for c in q["choices"]:
            x = by_id.get(c["id"]) or {"articles": c.get("articles") or []}
            c["label"] = option_label(state, x)
            c["text"] = fallback_text(state, x) or c["label"]
    out.append({**q, "multiple": True, "required": True, "other_label": OTHER_LABEL})
    topics = procedural_topics(state)
    if topics:
        out.append({"id": PROC_ID, "kind": "procedural", "text": PROC_GROUP, "multiple": True, "required": False,
                    "free_text": True, "other_label": OTHER_LABEL, "default": [],
                    "choices": [{"id": t["id"], "label": t["title"], "articles": list(t["articles"]),
                                 "text": TOPIC_LABEL.format(title=t["title"], articles=", ".join(
                                     f"art. {line_choice.article_label(a)}" for a in t["articles"]))}
                                for t in topics]})
    return CARD_LINES, out


def _facts_for(state: Dict[str, Any], kind: str, qs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from . import line_choice
    client = client_name(state)
    rows: List[Dict[str, Any]] = []
    lines = {x["id"]: x for x in line_choice.record(state).get("lines") or []}
    for q in qs:
        for c in q.get("choices") or []:
            if q["id"] == line_choice.QUESTION_ID and c["id"] in lines:
                rows.append(_line_facts(state, lines[c["id"]], client))
            elif q["id"] == CLIENT_ID:
                rows.append({"id": c["id"], "parte": c["id"], "ruolo": c.get("role") or ""})
            elif q["id"] == STANCE_ID:
                k = q.get("conflict") or {}
                rows.append({"id": c["id"], "assistito": k.get("client") or client, "ruolo": k.get("ruolo") or "",
                             "controparte": k.get("controparte") or "", "posizione": c["label"]})
    return rows


def call_model(messages: List[Any], max_tokens: int) -> str:
    """The wording call: thinking off, temperature 0 (deterministic_calls)."""
    from . import defensive_generation as dg, deterministic_calls
    return str(dg._call_chat(messages, max_tokens=max_tokens, thinking=False, **deterministic_calls.sampling(0)) or "")


_default_call = call_model      # the tests' conftest replaces this one, never call_model


def check_option(text: str, facts: Dict[str, Any], labels: Sequence[str] = (), party: str = "",
                 short: bool = False) -> str:
    """"" when the worded option may be shown, else why not: it names its article (labels: the option's article labels,
    «9100 c.c.») and no other, the party (party), no barred word, at most MAX_WORDS words, no figure and no capitalised
    name outside the facts."""
    from . import client_line
    t = " ".join(str(text or "").split())
    if not t:
        return WHY_MISSING
    if _words(t) > MAX_WORDS:
        return WHY_LONG
    if BARRED_RE.search(t):
        return WHY_BARRED
    if short:                   # 79.19.40.83 (5c): one sentence, MAX_WORDS_83 words, BARRED_83_RE; the article optional
        if _words(t) > MAX_WORDS_83:
            return WHY_LONG
        if BARRED_83_RE.search(t):
            return WHY_BARRED
        if _SECOND_SENTENCE_RE.search(t.rstrip(" .!?")):
            return WHY_SENTENCES
    data = _fold(json.dumps(facts, ensure_ascii=False))
    own = {m for lab in labels for m in _NUM_RE.findall(str(lab).split()[0] if str(lab).split() else "")}
    if labels and not short:
        first = str(labels[0]).split()[0] if str(labels[0]).split() else ""
        if not first or not re.search(r"(?<![\w])" + re.escape(first) + r"(?![\w])", t):
            return WHY_ARTICLE
    for m in _ART_NUM_RE.finditer(t):
        if any(n not in own for n in _NUM_RE.findall(m.group(1))):
            return WHY_OTHER_ARTICLE
    if any(n not in own and n not in data for n in _NUM_RE.findall(t)):
        return WHY_FIGURE
    if party and not client_line.same_name(party, t) and _fold(party) not in _fold(t):
        return WHY_PARTY
    if any(w not in data for w in capitalised(t)):
        return WHY_NAME
    return ""


def check_intro(text: str, facts: Sequence[Dict[str, Any]], kind: str, names: Sequence[str] = ()) -> str:
    from . import client_line
    t = " ".join(str(text or "").split())
    if not t:
        return WHY_MISSING
    if _words(t) > INTRO_MAX_WORDS:
        return WHY_LONG
    if BARRED_RE.search(t):
        return WHY_BARRED
    if _ART_NUM_RE.search(t):
        return WHY_OTHER_ARTICLE
    data = _fold(json.dumps(list(facts), ensure_ascii=False))
    if any(n not in data for n in _NUM_RE.findall(t)):
        return WHY_FIGURE
    if kind == CARD_CLIENT:
        if not t.endswith("?") or re.search(r"\bchi\s+assist", t, re.IGNORECASE):
            return WHY_NOT_QUESTION
        if any(not client_line.same_name(n, t) and _fold(n) not in _fold(t) for n in names):
            return WHY_PARTY
    if any(w not in data for w in capitalised(t)):
        return WHY_NAME
    return ""


def word(state: Dict[str, Any], kind: str, qs: List[Dict[str, Any]], call=None) -> Dict[str, Any]:
    """One call: {intro, texts {id: text}, failed {id: why}, seconds, why}; the texts that pass check_option only."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from .llm_reply import parse_json_reply
    from . import line_choice
    facts = _facts_for(state, kind, qs)
    out: Dict[str, Any] = {"intro": "", "texts": {}, "failed": {}, "seconds": 0.0, "why": ""}
    if not facts:
        out["why"] = WHY_MISSING
        return out
    short = wording() and kind == CARD_LINES        # 79.19.40.83 (5c)
    system = (PROMPT_83 if short else PROMPT) + (PROMPT_CLIENT if kind == CARD_CLIENT else "") + PROMPT_FORMAT
    human = "\n".join(json.dumps(f, ensure_ascii=False) for f in facts)
    t = time.time()
    try:
        raw = (call or _default_call)([SystemMessage(content=system), HumanMessage(content=human)], WORDING_TOKENS)
    except Exception as exc:    # noqa: BLE001 -- the code's texts
        out.update(seconds=round(time.time() - t, 2), why=f"{WHY_CALL}: {type(exc).__name__}")
        return out
    out["seconds"] = round(time.time() - t, 2)
    try:
        got = parse_json_reply(raw)
    except Exception:           # noqa: BLE001
        got = None
    if not isinstance(got, dict) or not isinstance(got.get("options"), dict):
        out["why"] = WHY_PARSE
        return out
    by_id = {f["id"]: f for f in facts}
    lines = {x["id"]: x for x in line_choice.record(state).get("lines") or []}
    for q in qs:
        for c in q.get("choices") or []:
            if c["id"] not in by_id:
                continue
            text = " ".join(str(got["options"].get(c["id"]) or "").split())
            labels = [line_choice.article_label(a) for a in (lines.get(c["id"]) or {}).get("articles") or []] \
                if q["id"] == line_choice.QUESTION_ID else []
            party = c["id"] if q["id"] == CLIENT_ID else ((q.get("conflict") or {}).get("client") or "")
            why = check_option(text, by_id[c["id"]], labels, party, **({"short": True} if short else {}))
            if why:
                out["failed"][c["id"]] = why
            else:
                out["texts"][c["id"]] = text
    names = next((list(q.get("names") or []) for q in qs if q["id"] == CLIENT_ID), [])
    intro = " ".join(str(got.get("intro") or "").split())
    why = check_intro(intro, facts, kind, names)
    if why:
        out["failed"]["intro"] = why
    else:
        out["intro"] = intro
    return out


def card(state: Dict[str, Any], call=None) -> Dict[str, Any]:
    """{kind, intro, questions}: the groups, their options worded (once a card: line_choice's record «wording»)."""
    from . import line_choice
    rec = line_choice.record(state)
    kind, qs = groups(state)
    cache = rec.setdefault("wording", {})
    w = cache.get(kind)
    if not isinstance(w, dict):
        w = word(state, kind, qs, call)
        cache[kind] = w
        _log({"step": "worded", "card": kind, "seconds": w["seconds"], "worded": sorted(w["texts"]),
              "failed": w["failed"], "why": w["why"]})
    for q in qs:
        for c in q.get("choices") or []:
            if c["id"] in (w.get("texts") or {}):
                c["text"] = w["texts"][c["id"]]
                c["worded"] = True
    if kind == CARD_CLIENT:
        intro = w.get("intro") or qs[0]["text"]
        qs[0]["text"] = intro
    else:
        intro = w.get("intro") or str(rec.get("text") or line_choice.offer_text(rec.get("lines") or []))
    return {"kind": kind, "intro": intro, "questions": qs}


def offer(state: Dict[str, Any], field: Dict[str, Any], call=None) -> Optional[str]:
    """offer_result's card: field's questions and intro set, the card kept in the record, the state retained; the
    answer's text (None: the card could not be built -- line_choice's own field stays)."""
    from . import line_choice
    try:
        got = card(state, call)
    except Exception:           # noqa: BLE001 -- the question as today
        logger.exception("line_options: card not built")
        return None
    field["questions"] = got["questions"]
    field["intro"] = got["intro"]
    field["card"] = got["kind"]
    rec = line_choice.record(state)
    rec["card"] = {"kind": got["kind"], "intro": got["intro"], "questions": got["questions"]}
    retain(state)
    _log({"step": "offered", "card": got["kind"], "groups": [q["id"] for q in got["questions"]]})
    return got["intro"]


# --- the reply ---------------------------------------------------------------------------------------------------

def _picked(choice: Dict[str, Any], qid: str) -> List[str]:
    got = choice.get(qid)
    if isinstance(got, str):
        got = [got]
    return [str(x) for x in got or [] if str(x or "").strip()] if isinstance(got, list) else []


def _other(choice: Dict[str, Any], qid: str, main: str) -> str:
    got = choice.get("other")
    if isinstance(got, dict):
        return " ".join(str(got.get(qid) or "").split())
    return " ".join(str(got or "").split()) if qid == main else ""


def said(choice: Dict[str, Any], state: Dict[str, Any]) -> str:
    """The readable message of a choice (the frontend's own; for a log and a test)."""
    from . import line_choice
    lines = {x["id"]: x for x in line_choice.record(state).get("lines") or []}
    shown = [line_choice.short_label(lines[i]["articles"], lines[i].get("rubriche") or {})
             for i in _picked(choice, line_choice.QUESTION_ID) if i in lines]
    other = _other(choice, line_choice.QUESTION_ID, line_choice.QUESTION_ID)
    return CHOSEN_SAID.format(lines="; ".join(shown + ([other] if other else [])))


def reply(choice: Dict[str, Any], message: str, state: Dict[str, Any], t0: float, fetch=None
          ) -> Optional[Dict[str, Any]]:
    """The card's reply -- the answer written on the choice, or the card again (a typed article not in the corpus,
    nothing chosen). None when the choice is not one for this card (the text path reads the message)."""
    from . import client_line, client_stance, line_choice
    if not isinstance(choice, dict):
        return None
    rec = line_choice.record(state)
    _log({"step": "reply", "choice": choice, "status": rec.get("status")})
    if rec.get("status") == line_choice.STATUS_CLIENT:
        names = _picked(choice, CLIENT_ID)
        text = names[0] if names else _other(choice, CLIENT_ID, CLIENT_ID)
        return client_line.reply(text or str(message or ""), state, t0)
    stance = _picked(choice, STANCE_ID)
    if stance:
        rec["stance"] = {ADVANCES_ID: client_stance.ADVANCES, RESISTS_ID: client_stance.RESISTS}.get(stance[0], "")
    lines = rec.get("lines") or []
    ids = [i for i in _picked(choice, line_choice.QUESTION_ID) if any(x["id"] == i for x in lines)]
    arts: List[str] = []
    for i in ids:
        x = next(x for x in lines if x["id"] == i)
        arts += [a for a in x["articles"] if a not in arts]
    other = _other(choice, line_choice.QUESTION_ID, line_choice.QUESTION_ID)
    read = line_choice.read_reply(other, lines) if other else {"how": "", "line": "", "articles": [], "words": "",
                                                              "conclusion": "", "unknown": []}
    if read["how"] == line_choice.HOW_TYPED and read["articles"]:
        missing = [a for a in read["articles"] if line_choice._in_corpus(state, {"all_rows": []}, a, fetch) is None]
        if missing:
            read.update(how="unknown_article", unknown=[{"ref": f"l'art. {line_choice.article_label(a)}",
                                                         "why": line_choice.UNKNOWN_WHY_CORPUS} for a in missing])
    if read["how"] == "unknown_article":
        u = read["unknown"][0]
        rec["status"] = line_choice.STATUS_ASKED_AGAIN
        return line_choice.offer_result(state, t0, lead=line_choice.UNKNOWN_ARTICLE.format(ref=u["ref"], why=u["why"]))
    if not ids and read.get("line"):
        ids = [read["line"]]
        x = next(x for x in lines if x["id"] == read["line"])
        arts += [a for a in x["articles"] if a not in arts]
    arts += [a for a in read.get("articles") or [] if a not in arts]
    words = str(read.get("words") or "") if read["how"] == line_choice.HOW_TYPED else ""
    if not arts and not words:
        rec["status"] = line_choice.STATUS_ASKED_AGAIN
        return line_choice.offer_result(state, t0, lead=line_choice.REASK)
    rec["procedural"] = _procedural_picks(choice, state, fetch)
    dropped = arts[line_choice.MAX_ARTICLES:]
    picked = {"how": line_choice.HOW_CLICKED if ids and not other else line_choice.HOW_TYPED,
              "line": ids[0] if ids else "", "articles": arts[:line_choice.MAX_ARTICLES], "words": words,
              "conclusion": str(read.get("conclusion") or ""), "lines": ids}
    _log({"step": "read", "choice": picked, "dropped": dropped, "stance": rec.get("stance") or "",
          "procedural": rec["procedural"]})
    return line_choice.resume(state, picked, t0)


def _procedural_picks(choice: Dict[str, Any], state: Dict[str, Any], fetch=None) -> List[Dict[str, Any]]:
    from . import citations, line_choice
    rec = line_choice.record(state)
    card_ = rec.get("card") or {}
    topics = next((q.get("choices") or [] for q in card_.get("questions") or [] if q.get("id") == PROC_ID), [])
    out = [{"id": t["id"], "title": t["label"], "articles": list(t.get("articles") or [])}
           for t in topics if t["id"] in _picked(choice, PROC_ID)]
    other = _other(choice, PROC_ID, "")
    if other:
        arts = list(dict.fromkeys(citations.label(r) for r in citations.article_refs(other) if len(r) == 2))
        arts = [a for a in arts if line_choice._in_corpus(state, {"all_rows": []}, a, fetch) is not None]
        words = "" if arts and line_choice.refs_only(other) else other
        out.append({"id": "altro", "title": words, "articles": arts, "typed": True})
    return out


def attach_topics(plan: Optional[Dict[str, Any]], state: Dict[str, Any]) -> None:
    """The chosen procedural topics into the plan's question entries (plan_questions): an entry holding one of a
    topic's articles marked procedural, else an entry of its own (a section, as a procedural question's)."""
    if not enabled() or not plan or not isinstance(state, dict):
        return
    from . import line_choice, plan_questions
    from .writer_plan import _same
    picks = line_choice.record(state).get("procedural") or []
    if not picks:
        return
    entries = plan.setdefault(plan_questions.KEY, [])
    nums = [e["n"] for e in entries if isinstance(e.get("n"), int)]
    n = max(nums + [len(plan_questions.request_questions(state) or [])] + [0])
    logged = []
    for p in picks:
        arts = list(p.get("articles") or [])
        home = next((e for e in entries if any(_same(a, b) for a in arts for b in e.get("articles") or [])), None)
        if home is None and p.get("typed") and not p.get("title"):
            home = next((e for e in entries if e.get("procedural")), None)
        if home is not None:
            home["procedural"] = True
            home["articles"] = list(home.get("articles") or []) + [a for a in arts if not any(
                _same(a, b) for b in home.get("articles") or [])]
            logged.append({"topic": p["id"], "marked": home["n"], "articles": arts})
            continue
        n += 1
        entries.append({"n": n, "question": p.get("title") or plan_questions.TYPED_TITLE, "articles": arts,
                        "issues": {}, "procedural": True, "topic": p["id"]})
        logged.append({"topic": p["id"], "added": n, "articles": arts})
    _log({"step": "topics", "topics": logged})


# --- coming back -------------------------------------------------------------------------------------------------

def pending_card(anchors: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The open card of the conversation's live state (its interaction field as offered), else None."""
    if not enabled():
        return None
    from . import interactive_flow as flow, line_choice
    state = flow.active(anchors)
    if not state or state.get("state") != flow.LINE_OFFERED or not line_choice.pending(state):
        return None
    got = line_choice.record(state).get("card")
    if not isinstance(got, dict):
        return None
    return {"schema": flow.SCHEMA, "state": flow.LINE_OFFERED, "version": state.get("version"), "card": got["kind"],
            "intro": got["intro"], "questions": got["questions"], "actions": ["choose_line"], "pending": True}


def gone_field(first_message: str) -> Dict[str, Any]:
    from . import interactive_flow as flow
    return {"schema": flow.SCHEMA, "state": STATE_GONE, "questions": [], "actions": [ACTION_RESTART],
            "restart": {"message": str(first_message or ""), "label": RESTART_LABEL}}


def gone(choice: Any, messages: Sequence[Any], message: str) -> bool:
    """A reply to a card whose state is gone: a choice, or the last assistant message an open card and the reply no new
    case."""
    if not enabled():
        return False
    from . import interactive_flow as flow, line_choice
    if isinstance(choice, dict) and choice:
        return True
    last = next((m for m in reversed(list(messages or [])) if getattr(m, "role", "") == "assistant"), None)
    if last is None or ((getattr(last, "metadata", None) or {}).get("kind") != line_choice.KIND_OFFER):
        return False
    return not flow.is_new_case(message)
