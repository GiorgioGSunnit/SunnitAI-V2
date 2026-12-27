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
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple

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
_QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"'})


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


def check(state: Dict[str, Any]) -> Dict[str, Any]:
    """{passed, nome, ruolo, frase, sid, why, how} -- stored in state[KEY], logged."""
    from . import case_frame, interactive_flow as flow
    rec: Dict[str, Any] = {"passed": False, "nome": "", "ruolo": "", "frase": "", "sid": "", "why": "", "how": ""}
    earlier = state.get(KEY) if isinstance(state.get(KEY), dict) else {}
    if earlier.get("how") == "avvocato":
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
        rec["ruolo"] = str(frame.get("ruolo") or "").strip()
        quote = " ".join(str(cli.get("citazione") or "").split())
        texts = [flow.case_text(state), str(state.get("request") or ""), str(state.get("text") or "")]
        whole = " ".join(_fold(t) for t in texts if t)
        if not quote:
            rec["why"] = WHY_NO_QUOTE
        elif _fold(quote) not in whole:
            rec["why"] = WHY_NOT_VERBATIM
        elif not _name_in(rec["nome"], quote):
            rec["why"] = WHY_NAME_OUTSIDE
        else:
            rec.update(passed=True, frase=quote, how="caso")
            sents = state.get("sentences") or flow.case_sentences(state)
            s = next((x for x in sents if isinstance(x, dict) and _fold(quote) in _fold(x.get("text"))), None)
            rec["sid"] = str((s or {}).get("id") or "")
        if not rec["passed"]:
            rec["frase"] = quote
    state[KEY] = rec
    _vlog(EVENT, rec)
    return rec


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
    return UNKNOWN.format(head=HEAD)


def _question(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from . import interactive_flow as flow
    analysis = flow._restored_analysis(state.get("analysis") or {})
    asked = flow.client_question(flow._facts(analysis), list((state.get("answered") or {}).keys()),
                                 flow.case_text(state))
    q = next((x for x in asked if x.get("id") == "parte_assistita"), None)
    if q is None:
        return None
    return {"id": "parte_assistita", "kind": "party", "text": q["text"], "free_text": True,
            "choices": [{"id": n, "label": n} for n in q.get("names") or []], "names": list(q.get("names") or [])}


def before_prepare(state: Dict[str, Any], numbers: Sequence[int]) -> Optional[Tuple[str, list]]:
    """LINE_CHOICE on: the client not shown by the case and not answered -- asked first: ("", []) and the question in
    line_choice's state; None when nothing is asked."""
    from . import line_choice
    if not enabled() or state.get("mode") != "single_shot" or state.get("last_answer"):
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


def reply(message: str, state: Dict[str, Any], t0: float) -> Dict[str, Any]:
    """The client named (one of the parties offered) -- set as answered; then the answer, with the lines offered
    (line_choice) or written. Not read: asked once more, then the answer with the client not established."""
    from . import interactive_flow as flow, line_choice
    rec = line_choice.record(state)
    q = rec.get("client_question") or {}
    hits = [n for n in q.get("names") or [] if _name_in(n, message)]
    _vlog(EVENT, {"step": "reply", "message": str(message or "")[:300], "hits": hits})
    if len(hits) != 1 and not rec.get("client_asked"):
        rec["client_asked"] = 1
        return line_choice.offer_result(state, t0, lead=REASK)
    if len(hits) == 1:
        state.setdefault("answered", {})["parte_assistita"] = hits[0]
        state[KEY] = {"passed": True, "nome": hits[0], "ruolo": "", "frase": "", "sid": "", "why": "",
                      "how": "avvocato"}
    numbers = list(rec.get("numbers") or [1])
    state[line_choice.KEY] = {"client_done": True}
    state["state"] = flow.FRAME_CONFIRMED
    t1 = time.time()
    text, citations = flow.write_answer(state, numbers)
    if line_choice.enabled() and line_choice.pending(state):
        return line_choice.offer_result(state, t0)
    return flow.single_shot_done(state, text, citations, numbers, t0, t1)

