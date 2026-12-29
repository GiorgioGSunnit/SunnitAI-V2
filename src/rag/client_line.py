"""79.19.40.69 (CLIENT_LINE, default off): who the client is -- shown from the case, or asked.

  The frame call reasons (case_frame.request_kwargs: thinking on, THINKING_EXTRA_TOKENS more for the reply). Its
  «cliente» must come with the sentence that shows the client: the verified frame's «citazione» (by numbers: its
  sentence's words), the sentence's id the case sentence holding it.
  The code check (check): the quote is verbatim in the request or the case (spaces and quote marks folded) and the
  client's name is inside the quote. Passed: «ASSISTITO: {nome}, {ruolo} — dal caso: «{frase}»» in the writer's
  message after the case (writer_line). Failed: «ASSISTITO: non accertato»; with LINE_CHOICE on, the lawyer is asked
  who the client is before the lines are offered (before_prepare: interactive_flow.client_question's text, the same
  pause and resume as the lines -- line_choice's state, interactive_flow.LINE_OFFERED); the answer named («indicato
  dall'avvocato») or, after one more question, none (non accertato).
  Under the switch the assumptions about the client are log-only (log_only, «client_line_log_only»):
  interactive_flow.client_on_intake_side's move, _assumed_party and derived_role in settle_client,
  intake.derive_role's reading default, request_blueprint.settle_role's reading default.
Logged «client_line» (the check). Off: nothing read, nothing changed.

79.19.40.75 (2): n2 r1441 -- the frame named the Comune (S5) but its own «parti» put it on the other side, so the client
was refused; client_question offered no one (the facts had tagged the private party «cliente», and a public body is never
offered), nobody was asked and the writer got «non accertato». Now:
  - a request sentence (request_blueprint.request_sentences) asking for the defence, protection or position «di / del /
    della {parte}» (ASK_FOR_RE) shows the client when that party is in the case (the frame's and the facts' parties, by
    name: by_request; one party only) -- rule RULE_REQUEST;
  - the check still failing, the question is put over every party the case names (_all_parties: the frame's and the
    facts', public bodies too, never a court), one option too;
  - writer_line: «non accertato» only after the question was put (HOW_ASKED_UNSET); otherwise no line, logged.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "CLIENT_LINE"
KEY = "client_line"                 # state: the check's record
EVENT = "client_line"
LOG_ONLY_EVENT = "client_line_log_only"
HEAD = "ASSISTITO"                                                                                # «bozza»
SHOWN = "{head}: {nome}{ruolo} — dal caso: «{frase}»"                                           # «bozza»
BY_LAWYER = "{head}: {nome} — indicato dall'avvocato"                                            # «bozza»
UNKNOWN = "{head}: non accertato"                                                                 # «bozza»
REASK = "Non ho capito chi assisti."                                                              # «bozza»
WHY_NO_FRAME = "nessun quadro"
WHY_NO_CLIENT = "il quadro non indica il cliente"
WHY_NO_QUOTE = "nessuna frase citata"
WHY_NOT_VERBATIM = "la frase non è nel testo"
WHY_NAME_OUTSIDE = "il nome non è nella frase"
WHY_NOT_SHOWN = "nessuna frase porta il nome del cliente o un segno di assistenza riferito a lui"     # 79.19.40.70
# 79.19.40.70 (1): the rule that passed the check, logged
RULE_NAME, RULE_SIGNAL = "nome", "segno di assistenza"
# 79.19.40.70 (1): beside data/case_frame.json «client_signals» (word beginnings), these phrases mark the assistance
ASSIST_PHRASES = ("si rivolge", "si rivolgono", "si rivolgeva", "assunte le vesti")
NOT_SET_SAID = ("Non avendo un'indicazione su chi assisti, il parere è scritto senza un assistito accertato: "
                "indicamelo e lo aggiorno.")                                                          # «bozza» (79.19.40.70)
HOW_ASKED_UNSET = "non accertato dopo la domanda"
# 79.19.40.75 (2): the request asks for a party's defence -- that party is the client
RULE_REQUEST = "richiesta della difesa di una parte"
ASK_FOR_RE = re.compile(r"\b(?:linea\s+(?:di\s+)?difens\w*|difes[ae]|tutela|posizion[ei]|interess[ei])\s+"
                        r"(?:(?:della|dello|delle|degli|dei|del|di)\s+|dell['’]\s*)(?=(?P<tail>[^,.;:!?\n]{1,80}))",
                        re.IGNORECASE)                                                              # «bozza»
COURT_RE = re.compile(r"\b(?:tribunale|corte|giudice|t\.?a\.?r\.?|consiglio di stato|cassazione|procura|pubblico "
                      r"ministero|prefett)", re.IGNORECASE)                                         # «bozza»
WHY_LEFT_OUT = "domanda non posta"
_QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"'})
# 79.19.40.81 (4, CLIENT_JOINT, default off): a reply naming two or more of the parties offered, joined by «e» or a
# comma («Tizio e Caio», «Tizio, Caio e Sempronio») -- joint clients, the label the names as written; never asked again
JOINT_FLAG = "CLIENT_JOINT"
_JOINER_RE = re.compile(r"^\s*(?:,\s*(?:(?:e|ed)\s+)?|(?:e|ed)\s+)$", re.IGNORECASE)


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _vlog(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001
        logger.debug("client_line: not logged", exc_info=True)


def log_only(where: str, would: Any) -> bool:
    """True under the switch: the assumption at «where» is logged, not applied."""
    if not enabled():
        return False
    _vlog(LOG_ONLY_EVENT, {"where": where, "would": would if isinstance(would, (str, int, float, bool, type(None)))
                           else repr(would)[:300]})
    return True


def frame_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """The frame call's kwargs with reasoning on (the switch on), else as they are."""
    if not enabled():
        return kwargs
    from . import ai_chat
    out = dict(kwargs)
    out["extra_body"] = ai_chat.thinking_body()
    if out.get("max_tokens"):
        out["max_tokens"] = int(out["max_tokens"]) + int(ai_chat.THINKING_EXTRA_TOKENS)
    return out


def _fold(text: Any) -> str:
    return " ".join(str(text or "").translate(_QUOTES).lower().split())


def _name_in(name: str, quote: str) -> bool:
    n, q = _fold(name), _fold(quote)
    if not n:
        return False
    if n in q:
        return True
    words = [w for w in re.findall(r"\w+", n) if len(w) >= 3]
    return bool(words) and all(re.search(rf"\b{re.escape(w)}\b", q) for w in words)


def _quotes(cli: Dict[str, Any]) -> List[str]:
    """79.19.40.70 (1): the frame's client sentences -- «citazione» a list (the frame's own form) or one string; with
    none, its «perche». Each with its enclosing quote marks and spaces taken off."""
    raw = cli.get("citazione")
    items = raw if isinstance(raw, (list, tuple)) else [raw] if raw else []
    if not [x for x in items if str(x or "").strip()]:
        items = [cli.get("perche")] if cli.get("perche") else []
    out = [" ".join(str(x or "").split()).strip(" «»“”\"'") for x in items]
    return list(dict.fromkeys(x for x in out if x))


def _role_text(raw: Any) -> str:
    """79.19.40.70 (1): the frame's «ruolo» -- its «valore» when a dict (the frame's verified form), else the text."""
    if isinstance(raw, dict):
        raw = raw.get("valore") or raw.get("intake") or ""
    return " ".join(str(raw or "").replace("_", " ").split())


def _signal(quote: str) -> bool:
    """79.19.40.70 (1): the sentence carries an assistance marker -- a word beginning with one of case_frame's
    «client_signals», or one of ASSIST_PHRASES."""
    from . import case_frame
    q = _fold(quote)
    if any(p in q for p in ASSIST_PHRASES):
        return True
    stems = [str(x).lower() for x in case_frame.config().get("client_signals") or [] if str(x).strip()]
    return any(re.search(rf"\b{re.escape(stem)}", q) for stem in stems)


def _proper(name: str) -> bool:
    """79.19.40.71 (2): the party is named by a name -- a word of three letters or more written with a capital
    («Tizio», «Banca Alfa»), not a description («l'istituto di credito», «il candidato»)."""
    return any(w[:1].isupper() for w in re.findall(r"[^\W\d_]{3,}", str(name or "")))


def _refers_to_client(quote: str, name: str, frame: Dict[str, Any], state: Optional[Dict[str, Any]] = None) -> bool:
    """The marked sentence refers to the frame's client: it names no party other than the client by name (the frame's
    parties and the facts' extraction's; a party named only by a description is no name: _proper). 79.19.40.71 (2):
    the frame's own side is not read (.70 asked the client to be the only party on the client's side; k2 r0871 failed on
    the facts' «l'istituto di credito», the client by its description). No party known at all (neither the frame nor
    the facts list one): not shown."""
    from . import interactive_flow as flow
    same = lambda a, b: _name_in(a, b) or _name_in(b, a)       # noqa: E731
    names = [str(p.get("nome") or "") for p in frame.get("parti") or [] if isinstance(p, dict)]
    try:
        facts = flow._facts(flow._restored_analysis((state or {}).get("analysis") or {}))
        names += [str(p.get("name") or "") for p in facts.get("parties") or [] if isinstance(p, dict)]
    except Exception:           # noqa: BLE001 -- no facts: the frame's parties only
        pass
    if not [n for n in names if n.strip()]:
        return False            # no party known: nothing to show that the sentence names no other
    return not any(n.strip() and _proper(n) and not same(n, name) and _name_in(n, quote) for n in names)


def check(state: Dict[str, Any]) -> Dict[str, Any]:
    """{passed, nome, ruolo, frase, sid, why, how, rule, frame_client} -- stored in state[KEY], logged. 79.19.40.70 (1):
    the frame's client sentences (a list) each compared with the request and the case (whitespace, apostrophes, quote
    marks and case folded); one found passes when the client's name is in it (RULE_NAME) or it carries an assistance
    marker and refers to the frame's client (RULE_SIGNAL)."""
    from . import case_frame, interactive_flow as flow
    rec: Dict[str, Any] = {"passed": False, "nome": "", "ruolo": "", "frase": "", "sid": "", "why": "", "how": "",
                           "rule": "", "frame_client": False}
    earlier = state.get(KEY) if isinstance(state.get(KEY), dict) else {}
    if earlier.get("how") in ("avvocato", HOW_ASKED_UNSET):
        return earlier
    held = case_frame.held(state)
    frame = case_frame._frame(held) if held else {}
    cli = frame.get("cliente") if isinstance(frame.get("cliente"), dict) else None
    if not held:
        rec["why"] = WHY_NO_FRAME
    elif not cli or not str(cli.get("nome") or "").strip():
        rec["why"] = WHY_NO_CLIENT
    else:
        rec["nome"] = str(cli["nome"]).strip()
        rec["ruolo"] = _role_text(frame.get("ruolo"))
        rec["frame_client"] = True
        quotes = _quotes(cli)
        texts = [flow.case_text(state), str(state.get("request") or ""), str(state.get("text") or "")]
        whole = " ".join(_fold(t) for t in texts if t)
        found = [q for q in quotes if _fold(q) and _fold(q) in whole]
        by_name = next((q for q in found if _name_in(rec["nome"], q)), None)
        by_signal = None if by_name else next(
            (q for q in found if _signal(q) and _refers_to_client(q, rec["nome"], frame, state)), None)
        quote = by_name or by_signal
        if not quotes:
            rec["why"] = WHY_NO_QUOTE
        elif not found:
            rec["why"] = WHY_NOT_VERBATIM
        elif not quote:
            rec["why"] = WHY_NOT_SHOWN
        else:
            rec.update(passed=True, frase=quote, how="caso", rule=RULE_NAME if by_name else RULE_SIGNAL)
            sents = state.get("sentences") or flow.case_sentences(state)
            s = next((x for x in sents if isinstance(x, dict) and _fold(quote) in _fold(x.get("text"))), None)
            rec["sid"] = str((s or {}).get("id") or "")
        if not rec["passed"]:
            rec["frase"] = " | ".join(quotes)
        rec["quotes"] = quotes
        rec["found"] = found
    if not rec["passed"] and held:       # 79.19.40.75 (2): the request names the defended party
        got = by_request(state, frame)
        if got:
            sents = state.get("sentences") or flow.case_sentences(state)
            s = next((x for x in sents or [] if isinstance(x, dict) and _fold(got["frase"]) in _fold(x.get("text"))), None)
            rec.update(passed=True, nome=got["nome"], frase=got["frase"], sid=str((s or {}).get("id") or ""), how="caso",
                       rule=RULE_REQUEST, why_before=rec.get("why") or "")
            rec["why"] = ""
            if not rec.get("frame_client") or not same_name(rec["nome"], (cli or {}).get("nome")):
                rec["ruolo"] = ""
    state[KEY] = rec
    _vlog(EVENT, rec)
    return rec


def same_name(a: Any, b: Any) -> bool:
    return bool(str(a or "").strip() and str(b or "").strip()) and (_name_in(str(a), str(b)) or _name_in(str(b), str(a)))


def _all_parties(state: Dict[str, Any], frame: Dict[str, Any]) -> List[str]:
    """79.19.40.75 (2): every party the case names by name -- the frame's (not «autorità»), then the facts' -- one entry a
    party, never a court; written as the case writes them."""
    from . import interactive_flow as flow
    names = [str(p.get("nome") or "") for p in (frame or {}).get("parti") or []
             if isinstance(p, dict) and str(p.get("lato") or "") != "autorità"]
    try:
        facts = flow._facts(flow._restored_analysis((state or {}).get("analysis") or {}))
        names += [str(p.get("name") or "") for p in facts.get("parties") or [] if isinstance(p, dict)]
    except Exception:           # noqa: BLE001 -- no facts: the frame's parties only
        pass
    out: List[str] = []
    for n in (" ".join(x.split()) for x in names):
        if n and _proper(n) and not COURT_RE.search(n) and not any(same_name(n, m) for m in out):
            out.append(n)
    return out


def _tail_names(tail: str, names: Sequence[str]) -> List[str]:
    """The parties the words after the preposition name: a party whose whole name opens them, else the party whose name
    begins with their first word («del Comune» -> «Comune di Alfa»)."""
    head = _fold(tail)
    whole = [n for n in names if _fold(n) and re.match(re.escape(_fold(n)) + r"\b", head)]
    if whole:
        return whole
    words = re.findall(r"[^\W\d_]+", tail)
    if not words or not words[0][:1].isupper():
        return []
    first = _fold(words[0])
    return [n for n in names if (re.findall(r"[^\W\d_]+", _fold(n)) or [""])[0] == first]


def by_request(state: Dict[str, Any], frame: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """79.19.40.75 (2): {nome, frase} -- the one party a request sentence asks the defence, protection or position
    of (ASK_FOR_RE), when that party is in the case; None with none or more than one."""
    from . import request_blueprint as RB
    names = _all_parties(state, frame)
    if not names:
        return None
    text = str(state.get("text") or state.get("request") or "")
    hits: List[Dict[str, str]] = []
    for s in RB.request_sentences(RB.numbered(text)):
        for m in ASK_FOR_RE.finditer(s["text"]):
            for n in _tail_names(m.group("tail"), names):
                if not any(same_name(n, h["nome"]) for h in hits):
                    hits.append({"nome": n, "frase": " ".join(s["text"].split())})
    if len(hits) != 1:
        if len(hits) > 1:
            _vlog(EVENT, {"step": "request_rule", "why": "più parti", "names": [h["nome"] for h in hits]})
        return None
    return hits[0]


def writer_line(state: Optional[Dict[str, Any]]) -> str:
    """The client line after the case in the writer's message ("" with the switch off)."""
    if not enabled():
        return ""
    rec = (state or {}).get(KEY) if isinstance((state or {}).get(KEY), dict) else None
    if rec is None:
        try:
            rec = check(state or {})
        except Exception:       # noqa: BLE001 -- unchecked: not established
            rec = {"passed": False}
    if rec.get("how") == "avvocato" and rec.get("nome"):
        return BY_LAWYER.format(head=HEAD, nome=rec["nome"])
    if rec.get("passed"):
        ruolo = f", {rec['ruolo']}" if rec.get("ruolo") else ""
        return SHOWN.format(head=HEAD, nome=rec["nome"], ruolo=ruolo, frase=rec["frase"])
    if rec.get("frame_client") and rec.get("how") != HOW_ASKED_UNSET:
        # 79.19.40.70 (1): the frame has a client, only the quote check failed and nobody was asked -- never «non
        # accertato» to the writer; no line (the frame's client reaches the writer as before the switch)
        _vlog(EVENT, {"step": "writer_line_left_out", "why": "cliente del quadro, domanda non posta",
                      "nome": rec.get("nome")})
        return ""
    if rec.get("how") != HOW_ASKED_UNSET:
        # 79.19.40.75 (2): «non accertato» reaches the writer only after the question was put
        _vlog(EVENT, {"step": "writer_line_left_out", "why": WHY_LEFT_OUT})
        return ""
    return UNKNOWN.format(head=HEAD)


def _question(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from . import interactive_flow as flow
    analysis = flow._restored_analysis(state.get("analysis") or {})
    asked = flow.client_question(flow._facts(analysis), list((state.get("answered") or {}).keys()),
                                 flow.case_text(state))
    q = next((x for x in asked if x.get("id") == "parte_assistita"), None)
    rec = state.get(KEY) if isinstance(state.get(KEY), dict) else {}
    if q is None and rec.get("frame_client") and "parte_assistita" not in (state.get("answered") or {}):
        # 79.19.40.70 (1): the frame has a client the check could not show -- asked over the parties, as client_question
        # asks when no party is tagged the client (its own text)
        facts = flow._facts(analysis)
        parties = [{**p, "role": ", ".join(x for x in str(p.get("role") or "").split(", ") if x != "cliente")}
                   for p in facts.get("parties") or [] if isinstance(p, dict)]
        asked = flow.client_question({**facts, "parties": parties, "client_ambiguous": []}, [], flow.case_text(state))
        q = next((x for x in asked if x.get("id") == "parte_assistita"), None)
    if q is None and not rec.get("passed") and "parte_assistita" not in (state.get("answered") or {}):
        # 79.19.40.75 (2): the check failed -- asked over every party the case names (public bodies too, one too)
        from . import case_frame
        held = case_frame.held(state)
        names = _all_parties(state, case_frame._frame(held) if held else {})
        if names:
            from . import party_names
            C = flow.C
            shown = [party_names.label(n, flow.case_text(state)) for n in names]
            joined = shown[0] if len(shown) == 1 else C.LIST_COMMA.join(shown[:-1]) + C.CLIENT_JOIN + shown[-1]
            text = C.fill(C.QUESTIONS.get("parte_assistita"), names=joined)
            if text:
                q = {"text": text, "names": names}
    if q is None:
        return None
    return {"id": "parte_assistita", "kind": "party", "text": q["text"], "free_text": True,
            "choices": [{"id": n, "label": n} for n in q.get("names") or []], "names": list(q.get("names") or [])}


def before_prepare(state: Dict[str, Any], numbers: Sequence[int]) -> Optional[Tuple[str, list]]:
    """LINE_CHOICE on: the client not shown by the case and not answered -- asked first: ("", []) and the question in
    line_choice's state; None when nothing is asked."""
    from . import line_choice, line_options
    # 79.19.40.76 (LINE_OPTIONS): the card's client group is this question, asked alone first
    if not (enabled() or line_options.enabled()) or state.get("mode") != "single_shot" or state.get("last_answer"):
        return None
    if (state.get("answered") or {}).get("parte_assistita") or line_choice.record(state).get("client_done"):
        return None
    rec = check(state)
    if rec.get("passed"):
        return None
    q = _question(state)
    if q is None:
        _vlog(EVENT, {"step": "not_asked", "why": "nessuna parte da proporre"})
        return None
    state[line_choice.KEY] = {**line_choice.record(state), "status": line_choice.STATUS_CLIENT,
                              "client_question": q, "numbers": list(numbers), "client_asked": 0}
    _vlog(EVENT, {"step": "asked", "names": q["names"], "why": rec.get("why")})
    return "", []


def joint_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(JOINT_FLAG)


def _span(name: str, message: str) -> Optional[Tuple[int, int]]:
    """The name's place in the message, its words in order with spaces between (quotes and case folded)."""
    words = _fold(name).split()
    if not words:
        return None
    m = re.search(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"(?!\w)",
                  str(message or "").translate(_QUOTES).lower())
    return (m.start(), m.end()) if m else None


def joint(message: str, hits: Sequence[str]) -> str:
    """79.19.40.81 (4): the names as the message writes them («Tizio e Caio») when it names two or more of the parties
    offered, each whole, nothing but «e», «ed» or a comma between them; "" otherwise (or with CLIENT_JOINT off)."""
    if not joint_on() or len(hits) < 2:
        return ""
    spans = [_span(n, message) for n in hits]
    if any(x is None for x in spans):
        return ""
    spans = sorted(x for x in spans if x is not None)
    text = str(message or "")
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start < end or not _JOINER_RE.match(text[end:start]):
            return ""
    return " ".join(text[spans[0][0]:spans[-1][1]].split())


def reply(message: str, state: Dict[str, Any], t0: float) -> Dict[str, Any]:
    """The client named (one of the parties offered) -- set as answered; then the answer, with the lines offered
    (line_choice) or written. Not read: asked once more, then the answer with the client not established."""
    from . import interactive_flow as flow, line_choice
    rec = line_choice.record(state)
    q = rec.get("client_question") or {}
    hits = [n for n in q.get("names") or [] if _name_in(n, message)]
    _vlog(EVENT, {"step": "reply", "message": str(message or "")[:300], "hits": hits})
    together = joint(message, hits)     # 79.19.40.81 (4, CLIENT_JOINT): "" off or not joined
    if together:
        _vlog(EVENT, {"step": "joint", "nome": together, "names": hits})
        state.setdefault("answered", {})["parte_assistita"] = together
        state[KEY] = {"passed": True, "nome": together, "ruolo": "", "frase": "", "sid": "", "why": "",
                      "how": "avvocato", "joint": list(hits)}
    elif len(hits) != 1 and not rec.get("client_asked"):
        rec["client_asked"] = 1
        return line_choice.offer_result(state, t0, lead=REASK)
    elif len(hits) == 1:
        state.setdefault("answered", {})["parte_assistita"] = hits[0]
        state[KEY] = {"passed": True, "nome": hits[0], "ruolo": "", "frase": "", "sid": "", "why": "",
                      "how": "avvocato"}
    else:       # 79.19.40.70 (1): asked twice, no party named -- the answer goes on, the client not established, said
        state[KEY] = {**(state.get(KEY) if isinstance(state.get(KEY), dict) else {}), "passed": False,
                      "how": HOW_ASKED_UNSET, "said": False}
        _vlog(EVENT, {"step": "not_established", "message": str(message or "")[:300]})
    numbers = list(rec.get("numbers") or [1])
    state[line_choice.KEY] = {"client_done": True}
    state["state"] = flow.FRAME_CONFIRMED
    t1 = time.time()
    text, citations = flow.write_answer(state, numbers)
    if line_choice.enabled() and line_choice.pending(state):
        return line_choice.offer_result(state, t0)
    return flow.single_shot_done(state, said(state, text), citations, numbers, t0, t1)


def said(state: Dict[str, Any], text: str) -> str:
    """79.19.40.70 (1): the answer with NOT_SET_SAID before it, once, when the client was asked and not named."""
    rec = (state or {}).get(KEY) if isinstance((state or {}).get(KEY), dict) else {}
    if not enabled() or rec.get("how") != HOW_ASKED_UNSET or rec.get("said") or not str(text or "").strip():
        return text
    rec["said"] = True
    return f"{NOT_SET_SAID}\n\n{text}"

