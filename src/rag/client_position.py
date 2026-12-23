"""79.19.40.59 (part 1, CLIENT_POSITION, default off): who the client is and where they stand, read by narrow questions
and derived by code.

One call (run, at intake: interactive_flow.hold_frame, right after the frame is settled) on the case's numbered
sentences (interactive_flow.case_sentences, the system's out) asks three things, each answer with the id of the
sentence it rests on: (1) the proceedings the case states -- kind (KINDS), who started it, against whom, state
(STATES); (2) the client in each -- CLIENT_ROLES; (3) what the client wants now (WANTS), from the request.

Code checks each proceeding (check): the sentence cited for who started holds that party's name or a frame party's name
that is the same party (case_frame.same_party; plain words, accents folded, lowercase); starter and target differ; the
client is the blueprint's client (request_blueprint «client», else the frame's «cliente») -- a client said to have
started it must be the starter, one it was started against the target. A proceeding failing a check is dropped and
logged; nothing falls back to a default.

The record (state KEY): {client, proceedings [{kind, state, client_is, sentence, by, against}], wants, verified,
primary}. client_is: promotore / resistente (accusato / offeso in a criminal proceeding) / terzo / estraneo. The primary
entry -- the side every consumer reads: the first entry not «estraneo», pending before announced before decided. None
verified: client_is «non accertata», no side (role "", side «neutro»), one line in the answer (NOT_ESTABLISHED).

Every consumer reads this record for the side (role_side): request_blueprint.settle_role / settled_role (the line step's
settled side, the act table, remedy_by_stage, the header through followup_side, heavier_than_charge), the posture's role
(interactive_flow, after posture.of: render_computed, procedure_stage, lawyer_method), case_frame.bound(…, «ruolo»)
(position: the computed block's «who»; client_roles, role_for_client, binding_mode, objection_party), and the frame's
stamp FRAME_STAMP for the readers handed the frame alone (analysis_step.client_side: the line step's side,
graded_for_defence, NOTE_LEAD_AS_DEFENCE, round_defence when it holds the same frame; procedural_facts._offender_side).

Notes (opponent_leads): a note lead that is an article of a code of procedure, when the client is «resistente» or
«terzo» in a pending proceeding of that code's kind, is not the client's line -- taken out of the line step's note
leads (distinction_notes.apply) and handed to the writer as «azione proposta dalla controparte» (OPPONENT_STATUS).

Logged «client_position» once per answer, uncut. Every printed line and instruction a draft («bozza»).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "CLIENT_POSITION"
EVENT = "client_position"
KEY = "client_position"
FRAME_STAMP = "_client_position"            # on the settled frame: the side for readers handed the frame alone
OPPONENT_KEY = "client_position_opponent"   # the note leads that are the other side's action (writer material)
MAX_TOKENS = 900

KINDS = ("causa_civile", "ricorso_amministrativo", "procedimento_penale", "esecuzione", "altro")
STATES = ("pendente", "deciso", "solo_annunciato")
CLIENT_ROLES = ("lo_ha_promosso", "promosso_contro", "intervenuto_o_chiamato", "nominato_non_parte", "non_coinvolto")
WANTS = ("resistere", "nuova_azione", "entrambi", "solo_parere")
NOT_ESTABLISHED_IS = "non accertata"
STATE_ORDER = {"pendente": 0, "solo_annunciato": 1, "deciso": 2}
KIND_CODES = {"causa_civile": ("c.p.c.",), "esecuzione": ("c.p.c.",), "ricorso_amministrativo": ("c.p.a.",),
              "procedimento_penale": ("c.p.p.",)}
# client_is -> (role in the posture's words, side in analysis_step's words), per kind
ROLE_OF = {
    ("promotore", "causa_civile"): ("attore", "attore"),
    ("promotore", "ricorso_amministrativo"): ("ricorrente", "attore"),
    ("promotore", "esecuzione"): ("creditore", "attore"),
    ("promotore", "altro"): ("attore", "attore"),
    ("resistente", "causa_civile"): ("convenuto", "difesa"),
    ("resistente", "ricorso_amministrativo"): ("resistente", "difesa"),
    ("resistente", "esecuzione"): ("debitore", "difesa"),
    ("resistente", "altro"): ("convenuto", "difesa"),
    ("accusato", "procedimento_penale"): ("imputato", "difesa"),
    ("offeso", "procedimento_penale"): ("persona_offesa", "attore"),
}

SYSTEM = ("Leggi il caso, diviso in frasi numerate (S1, S2, …; R1, R2, … sono le frasi della richiesta), e rispondi solo con un oggetto JSON, senza altro testo. "
          "Ogni risposta indica l'id della frase su cui si fonda. Non dedurre nulla che il caso non dica.\n"
          "{\"procedimenti\": [{\"id\": \"P1\", \"tipo\": \"causa_civile | ricorso_amministrativo | "
          "procedimento_penale | esecuzione | altro\", \"promosso_da\": \"nome di chi lo ha iniziato\", \"contro\": "
          "\"nome di chi lo subisce\", \"stato\": \"pendente | deciso | solo_annunciato\", \"frase\": \"S…\"}],\n"
          " \"assistito\": [{\"procedimento\": \"P1\", \"posizione\": \"lo_ha_promosso | promosso_contro | "
          "intervenuto_o_chiamato | nominato_non_parte | non_coinvolto\", \"frase\": \"S…\"}],\n"
          " \"vuole\": {\"cosa\": \"resistere | nuova_azione | entrambi | solo_parere\", \"frase\": \"S…\"}}\n"
          "«procedimenti»: soltanto i procedimenti che il caso dice esistenti, decisi o annunciati (zero o più). "
          "«assistito»: la posizione dell'assistito indicato in ciascuno. «vuole»: che cosa chiede ora l'assistito, "
          "dalle frasi della richiesta.")                                                          # «bozza»
HUMAN = "ASSISTITO: {client}\n\nFRASI DEL CASO:\n{sentences}"                                      # «bozza»
NOT_ESTABLISHED = ("Posizione dell'assistito non accertata: il caso non dice con certezza in quale procedimento e da "
                   "quale parte si trova; il parere non presuppone una parte.")                    # «bozza»
OPPONENT_STATUS = "azione proposta dalla controparte"                                              # «bozza»
# why a proceeding or an answer was dropped («bozza», log)
DROP_KIND = "tipo fuori schema"                                                                    # «bozza» (log)
DROP_STATE = "stato fuori schema"                                                                  # «bozza» (log)
DROP_SENTENCE = "frase inesistente"                                                                # «bozza» (log)
DROP_STARTER = "la frase citata non nomina chi lo ha promosso"                                     # «bozza» (log)
DROP_SAME = "chi promuove e chi subisce sono la stessa parte"                                      # «bozza» (log)
DROP_NO_CLIENT = "nessun assistito nel blueprint né nel quadro"                                    # «bozza» (log)
DROP_CLIENT_STARTER = "l'assistito non è chi lo ha promosso"                                       # «bozza» (log)
DROP_CLIENT_TARGET = "l'assistito non è chi lo subisce"                                            # «bozza» (log)
DROP_ROLE = "posizione fuori schema"                                                               # «bozza» (log)
DROP_UNKNOWN = "procedimento non indicato"                                                         # «bozza» (log)
DROP_WANTS = "richiesta senza frase o fuori schema"                                                # «bozza» (log)
DROP_CALL = "chiamata fallita"                                                                     # «bozza» (log)
DROP_JSON = "risposta non leggibile"                                                               # «bozza» (log)


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("client_position: %s not logged", event, exc_info=True)


def _call(messages: List[Any], max_tokens: int) -> str:
    from .defensive_generation import _chat
    return _chat(messages, max_tokens=max_tokens, temperature=0)


def _words(text: Any) -> set:
    from .applicability import _plain_words
    return set(_plain_words(text))


def _name_words(name: Any) -> set:
    from .case_frame import _name_words as nw
    from .applicability import _plain_words
    return set(_plain_words(" ".join(sorted(nw(name)))))


def _same(a: Any, b: Any) -> bool:
    from .case_frame import same_party
    x, y = _name_words(a), _name_words(b)
    return bool(x and y) and (same_party(a, b) or x <= y or y <= x)


def frame_parties(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import case_frame
    got = case_frame.held(state)
    f = (got or {}).get("frame") if isinstance(got, dict) else None
    return [p for p in (f or {}).get("parti") or [] if isinstance(p, dict) and p.get("nome")]


def client_name(state: Dict[str, Any]) -> str:
    """The blueprint's client, else the frame's «cliente»; "" with neither."""
    from . import case_frame
    bp = ((state or {}).get("intake") or {}).get("blueprint") or {}
    name = str(bp.get("client") or "").strip()
    try:
        from .request_blueprint import UNKNOWN
    except Exception:           # noqa: BLE001
        UNKNOWN = "sconosciuto"
    if name and name != UNKNOWN:
        return name
    return str(case_frame.bound(state, "cliente") or "").strip() if case_frame.held(state) else ""


def request_sentences(state: Dict[str, Any]) -> List[str]:
    """The request's sentences (the case's numbered sentences leave the ask out): the frame's quesiti
    (case_frame.request_texts), else the intake's «quesito» blocks."""
    from . import case_frame
    got = case_frame.request_texts(state)
    if not got:
        got = [str(b.get("subject") or "") for b in ((state or {}).get("intake") or {}).get("requested_blocks") or []
               if isinstance(b, dict) and b.get("kind") == "quesito"]
    out: List[str] = []
    for x in got:
        x = " ".join(str(x or "").split())
        if x and x not in out:
            out.append(x)
    return out


def sentences(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The case's numbered sentences (S…, the system's out), then the request's (R1, R2, …)."""
    from . import interactive_flow as flow
    got = state.get("sentences") or flow.case_sentences(state)
    out = [(str(x["id"]), " ".join(str(x.get("text") or "").split())) for x in got
           if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]
    have = {t for _, t in out}
    out += [(f"R{i}", t) for i, t in enumerate([t for t in request_sentences(state) if t not in have], 1)]
    return out


def messages(client: str, sents: Sequence[Tuple[str, str]]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content=SYSTEM),
            HumanMessage(content=HUMAN.format(client=client or "-", sentences="\n".join(f"{i} {t}" for i, t in sents)))]


def names_party(sentence: str, name: str, parties: Sequence[Dict[str, Any]]) -> bool:
    """The sentence holds the party's name, or the name of a frame party that is the same party (a shared name word)."""
    have = _words(sentence)
    forms = [name] + [str(p["nome"]) for p in parties if _same(p["nome"], name)]
    return any(_name_words(f) & have for f in forms if _name_words(f))


def client_is(position: str, kind: str) -> str:
    if position == "lo_ha_promosso":
        return "offeso" if kind == "procedimento_penale" else "promotore"
    if position == "promosso_contro":
        return "accusato" if kind == "procedimento_penale" else "resistente"
    if position == "intervenuto_o_chiamato":
        return "terzo"
    return "estraneo"


def check(reply: Any, client: str, sents: Sequence[Tuple[str, str]], parties: Sequence[Dict[str, Any]]
          ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, str]]]:
    """(the record, the checks [{what, ok, why}], dropped [{what, why}])."""
    texts = dict(sents)
    checks: List[Dict[str, Any]] = []
    dropped: List[Dict[str, str]] = []
    reply = reply if isinstance(reply, dict) else {}
    procs: Dict[str, Dict[str, Any]] = {}
    for p in reply.get("procedimenti") or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or f"P{len(procs) + 1}")
        kind, st, sid = str(p.get("tipo") or "").strip(), str(p.get("stato") or "").strip(), str(p.get("frase") or "")
        by, against = str(p.get("promosso_da") or "").strip(), str(p.get("contro") or "").strip()
        what = f"{pid} ({kind}: {by} contro {against})"
        why = ""
        if kind not in KINDS:
            why = DROP_KIND
        elif st not in STATES:
            why = DROP_STATE
        elif sid not in texts:
            why = DROP_SENTENCE
        elif not by or not names_party(texts[sid], by, parties):
            why = DROP_STARTER
        elif not against or _same(by, against):
            why = DROP_SAME
        checks.append({"what": what, "ok": not why, "why": why or "ok"})
        if why:
            dropped.append({"what": what, "why": why})
            continue
        procs[pid] = {"kind": kind, "state": st, "sentence": sid, "by": by, "against": against}
    entries: List[Dict[str, Any]] = []
    for a in reply.get("assistito") or []:
        if not isinstance(a, dict):
            continue
        pid, pos, sid = str(a.get("procedimento") or ""), str(a.get("posizione") or ""), str(a.get("frase") or "")
        what = f"assistito in {pid}: {pos}"
        why = ""
        p = procs.get(pid)
        if p is None:
            why = DROP_UNKNOWN
        elif pos not in CLIENT_ROLES:
            why = DROP_ROLE
        elif sid not in texts:
            why = DROP_SENTENCE
        elif pos in ("lo_ha_promosso", "promosso_contro") and not client:
            why = DROP_NO_CLIENT
        elif pos == "lo_ha_promosso" and not _same(client, p["by"]):
            why = DROP_CLIENT_STARTER
        elif pos == "promosso_contro" and not _same(client, p["against"]):
            why = DROP_CLIENT_TARGET
        checks.append({"what": what, "ok": not why, "why": why or "ok"})
        if why:
            dropped.append({"what": what, "why": why})
            continue
        entries.append({"kind": p["kind"], "state": p["state"], "client_is": client_is(pos, p["kind"]),
                        "sentence": sid, "by": p["by"], "against": p["against"], "proceeding": pid})
    wants: List[str] = []
    w = reply.get("vuole") if isinstance(reply.get("vuole"), dict) else {}
    cosa, wsid = str(w.get("cosa") or ""), str(w.get("frase") or "")
    if cosa in WANTS and wsid in texts:
        wants = ["resistere", "nuova_azione"] if cosa == "entrambi" else [cosa]
        checks.append({"what": f"vuole: {cosa}", "ok": True, "why": "ok"})
    elif w:
        checks.append({"what": f"vuole: {cosa}", "ok": False, "why": DROP_WANTS})
        dropped.append({"what": f"vuole: {cosa}", "why": DROP_WANTS})
    verified = any(e["client_is"] != "estraneo" for e in entries)
    rec = {"client": client, "proceedings": entries, "wants": wants, "verified": verified}
    rec["primary"] = primary(rec)
    return rec, checks, dropped


def primary(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The entry the side is read from: not «estraneo», pending first, then announced, then decided (the case's order
    after that)."""
    live = [e for e in rec.get("proceedings") or [] if e.get("client_is") != "estraneo"]
    if not live:
        return None
    return sorted(live, key=lambda e: STATE_ORDER.get(e.get("state"), 3))[0]


def role_side(state: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """(role, side) every consumer reads -- ("", «neutro») when not established; None with the switch off or before
    the record is read."""
    if not enabled() or not isinstance(state, dict) or not isinstance(state.get(KEY), dict):
        return None
    return of_record(state[KEY])


def of_record(rec: Dict[str, Any]) -> Tuple[str, str]:
    p = rec.get("primary") if rec.get("verified") else None
    if not p:
        return "", "neutro"
    if p["client_is"] == "terzo":
        return "terzo", "neutro"
    return ROLE_OF.get((p["client_is"], p["kind"])) or ROLE_OF.get((p["client_is"], "altro")) or ("", "neutro")


def client_is_now(state: Dict[str, Any]) -> str:
    rec = (state or {}).get(KEY) if isinstance(state, dict) else None
    if not isinstance(rec, dict) or not rec.get("verified") or not rec.get("primary"):
        return NOT_ESTABLISHED_IS
    return str(rec["primary"]["client_is"])


def stamp(state: Dict[str, Any]) -> None:
    """The side on the frames the state holds (FRAME_STAMP), for the readers handed the frame alone."""
    rec = state.get(KEY)
    if not isinstance(rec, dict):
        return
    role, side = of_record(rec)
    mark = {"client_is": client_is_now(state), "role": role, "side": side, "verified": bool(rec.get("verified"))}
    for holder in (state.get("frame"), state.get("case_frame")):
        if isinstance(holder, dict) and isinstance(holder.get("frame"), dict):
            holder["frame"][FRAME_STAMP] = dict(mark)


def frame_side(frame: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The stamp on a frame (None: no stamp, or the switch off)."""
    got = (frame or {}).get(FRAME_STAMP) if isinstance(frame, dict) else None
    return dict(got) if enabled() and isinstance(got, dict) else None


def run(state: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None) -> Optional[Dict[str, Any]]:
    """The call, the checks, the record in state KEY, the frames stamped, logged. None with the switch off."""
    if not enabled() or not isinstance(state, dict):
        return None
    t0 = time.time()
    client = client_name(state)
    sents = sentences(state)
    parties = frame_parties(state)
    asked: Dict[str, Any] = {}
    reply: Any = {}
    dropped: List[Dict[str, str]] = []
    raw = None
    try:
        raw = (call or _call)(messages(client, sents), MAX_TOKENS)
    except Exception as exc:    # noqa: BLE001 -- no reading: not established, said so
        dropped.append({"what": "chiamata", "why": f"{DROP_CALL}: {type(exc).__name__}: {exc}"[:200]})
    if raw is not None:
        from .llm_reply import parse_json_reply
        try:
            reply = parse_json_reply(raw)
        except Exception:       # noqa: BLE001 -- an unreadable reply: not established, said so
            reply = None
        if not isinstance(reply, dict):
            dropped.append({"what": "risposta", "why": DROP_JSON})
            reply = {}
    asked = {"procedimenti": reply.get("procedimenti") or [], "assistito": reply.get("assistito") or [],
             "vuole": reply.get("vuole") or {}}
    rec, checks, more = check(reply, client, sents, parties)
    dropped += more
    rec["client_is"] = client_is_now({KEY: rec})
    state[KEY] = rec
    stamp(state)
    role, side = of_record(rec)
    _vlog(EVENT, {"record": rec, "answers": asked, "checks": checks, "dropped": dropped, "role": role, "side": side,
                  "seconds": round(time.time() - t0, 2)})
    return rec


def settle(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """After posture.of (switch on): the posture's role and state «role_settled» from the record -- in place of
    request_blueprint.settle_role's reading. None with the switch off or no record."""
    got = role_side(state)
    if got is None:
        return None
    role, side = got
    out = {"client": str(state[KEY].get("client") or ""), "role": role, "side": side, "by": EVENT,
           "why": client_is_now(state), "client_is": client_is_now(state),
           "verified": bool(state[KEY].get("verified"))}
    state["role_settled"] = out
    if isinstance(state.get("posture"), dict):
        state["posture"]["role"] = role
        state["posture"]["role_why"] = f"{EVENT}: {client_is_now(state)}"
    return out


def not_established_line(state: Dict[str, Any]) -> str:
    """NOT_ESTABLISHED when the switch is on and the record holds no verified entry; "" otherwise."""
    if role_side(state) is None:
        return ""
    return "" if state[KEY].get("verified") else NOT_ESTABLISHED


def kind_of_code(label: Any) -> List[str]:
    """The proceedings' kinds a procedure code's article belongs to ([] for any other article)."""
    from . import distinction_notes as dn
    law = dn.law_key(dn.split_label(label)[1])
    return [k for k, codes in KIND_CODES.items() if law in {dn.law_key(c) for c in codes}]


def opponent_leads(state: Dict[str, Any], leads: Sequence[str]) -> List[str]:
    """The leads that are the other side's action: a procedure code's article, the client «resistente» or «terzo» in a
    pending proceeding of that code's kind."""
    rec = (state or {}).get(KEY) if role_side(state) is not None else None
    if not isinstance(rec, dict):
        return []
    held = {e["kind"] for e in rec.get("proceedings") or []
            if e.get("state") == "pendente" and e.get("client_is") in ("resistente", "terzo")}
    return [x for x in leads if set(kind_of_code(x)) & held]


def take_opponent_leads(state: Dict[str, Any], inp: Dict[str, Any]) -> List[str]:
    """distinction_notes.apply (switch on): the other side's actions out of the line step's note leads, kept for the
    writer (state OPPONENT_KEY), logged."""
    dist = (inp or {}).get("distinction") if isinstance(inp, dict) else None
    if not isinstance(dist, dict) or role_side(state) is None:
        return []
    leads = [str(x) for k in ("lead", "branch_lead", "bound") for x in dist.get(k) or []]
    out = list(dict.fromkeys(opponent_leads(state, leads)))
    if not out:
        return []
    for k in ("lead", "branch_lead", "bound"):
        if dist.get(k):
            dist[k] = [x for x in dist[k] if x not in out]
            if not dist[k]:
                dist.pop(k)
    state[OPPONENT_KEY] = out
    _vlog("client_position_opponent_action", {"leads": out, "client_is": client_is_now(state),
                                              "status": OPPONENT_STATUS})
    return out


def opponent_labels(state: Dict[str, Any]) -> List[str]:
    if role_side(state) is None:
        return []
    return [str(x) for x in (state or {}).get(OPPONENT_KEY) or []]


MATERIAL = "opponent_action"            # the material's key: the other side's actions no other road hands over
MATERIAL_ALL = "opponent_action_all"    # every one, for the status (a label another road hands over keeps its road)


def material(state: Dict[str, Any], given: Dict[str, Any], held_keys: Sequence[str] = ()) -> Dict[str, Any]:
    """opinion_writer.write (switch on): the other side's actions in the writer's material -- MATERIAL_ALL every one
    (their status OPPONENT_STATUS), MATERIAL those no other road hands over (a record's label when one holds it); the
    material unchanged with none or the switch off."""
    wanted = opponent_labels(state)
    if not wanted:
        return given
    from . import distinction_notes as dn
    by_norm = {dn.identity(x): x for x in (state.get("records") or {})}
    held = {dn.identity(x): x for k in held_keys for x in given.get(k) or []}
    every: List[str] = []
    new: List[str] = []
    for x in wanted:
        label = held.get(dn.identity(x)) or by_norm.get(dn.identity(x), x)
        if label in every:
            continue
        every.append(label)
        if dn.identity(label) not in held:
            new.append(label)
    return {**given, MATERIAL_ALL: every, **({MATERIAL: new} if new else {})}
