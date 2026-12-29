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

79.19.40.60 (part 1, SENTENCES_WHOLE): the request's sentences (R…) in pieces too; a check that the cited sentence
names a party reads the whole sentence the piece belongs to (issue_records.whole_text).

79.19.40.60 (part 3, CLIENT_POSITION_ALWAYS, default off; needs CLIENT_POSITION): the side is always picked.
  1. The client's name (client_from): from the request's sentences by code (CLIENT_PATTERNS: «assunte le vesti del
     legale / difensore / avvocato di X», «della difesa di X», «nell'interesse di X», «legale dell'X», «X si rivolge a un
     legale / al proprio avvocato», «parere per X»; a role noun -- «l'appaltatore» -- matched to the frame party named
     with it, in its name or in a case sentence naming that party alone), else the blueprint's and the frame's client as
     in .59, else one model question (NAME_SYSTEM: who the lawyer is asked to assist, with the sentence) accepted only if
     the sentence exists and holds the name; else no client.
  2. Reading A (SYSTEM_A): the .59 call widened -- proceedings only before a court or a prosecutor (an authority's
     procedure is a fact: «procedura_autorita», never a proceeding); a criminal proceeding's starter is the State (only
     its target checked: the sentence names him); claims outside a proceeding (who demands or may demand from whom) and
     conduct the case describes as an offence (whose, who suffered it), each with its sentence, which must name the
     person it is about. Code derives A: accusato, offeso, promotore, resistente, terzo, or nothing.
  3. Reading B (SYSTEM_B): a separate call that does not see A -- one closed question, the five positions, the sentence.
  4. Code decides: A verified and A = B -> A (agree); A empty, B on a sentence naming the client -> B (b_only); A and B
     apart -> Reading C (SYSTEM_C: the two candidates with their sentences, pick one and quote) and the majority of the
     three (majority); all three apart -> B (low_confidence); A alone -> A (a_only); neither -> not established
     (undetermined); no client -> «nessun assistito» (no_client: the opinion sets out each party's position, and says
     so -- NO_CLIENT_RULE to the writer). Exactly one result; double roles as in .59 (the pending proceeding first).
One side line (side_line), built from the result: the old ones (the client lines, the role reading, OPINION_NOTE's «Il
parere è scritto per …», NOT_ESTABLISHED) never printed beside it. Logged «client_position» {client, client_from,
reading_a, reading_b, reading_c | null, checks, decided_by, position, role, side, seconds}.

79.19.40.61 (part A, still CLIENT_POSITION_ALWAYS; off: .60): the side reading repaired.
  A1 every «frase» (A's lists, B, C) and C's «citazione»: the piece id is the leading «S<n>» / «R<n>» token (parse_id),
     the rest a quote; an id that cannot be read is logged «id_unreadable» with the raw value, never a silent «none».
  A2 Reading A's derivation, first that applies wins (reading_a, EVIDENCE_RULES): 1 a criminal proceeding against the
     client -> accusato; 2 a conduct of his -> accusato (mutual conduct: accusato with rule 1 or the request's defence
     wording, DEFENCE_WORDS; else both entries kept and Reading B decides); 3 a conduct he suffered, none of his (or a
     criminal proceeding he started) -> offeso; 4 a civil / labour / administrative proceeding he started or that is
     against him -> promotore / resistente; 5 a claim -> promotore / resistente; 6 an «interessati» entry naming him
     -> terzo. An «assistito» answer contradicting its proceeding is dropped and logged «self_contradiction».
  A3 the positions offered to B and C and those A may derive follow the area (area_of: the frame's rito, the intake's
     as fallback; two areas «misto»; none «sconosciuto»): POSITIONS_BY_AREA; the side line's words likewise
     (POSITION_WORDS_BY_AREA).
  A4 «interessati» in Reading A: a third party with whom his interest lies -> terzo with «stands_with»; of_record, the
     act table (terzo_side) and the plan's order (resists_in_penal) read it as a two-way side; the side line says it.
  A5 the client (pick_client_61): a request pattern first (CLIENT_PATTERNS, CLIENT_PATTERNS_61); «del <ruolo> <Nome>»
     -> the name, the noun kept as «client_role»; a bare role noun -> the frame party described with it, else the noun
     itself (when the case uses it); a blueprint, frame or model name only if the case or the request holds it.
  A6 decide as .60, B's emptiness said («why_empty»). A7 the log: area, positions_offered, client_role, id_parse per
     reading, self_contradiction, interessati, stands_with, evidence_rule.
"""
from __future__ import annotations

import logging
import re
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


ALWAYS_FLAG = "CLIENT_POSITION_ALWAYS"      # 79.19.40.60 (part 3)


def always() -> bool:
    """79.19.40.60 (part 3): CLIENT_POSITION_ALWAYS, with CLIENT_POSITION on."""
    from .feature_flags import enabled as _enabled
    return enabled() and _enabled(ALWAYS_FLAG, False)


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
    return [(d["id"], d["text"]) for d in sentence_dicts(state)]


def sentence_dicts(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """sentences() as {id, text, source, part_of?}: 79.19.40.60 (part 1, SENTENCES_WHOLE) -- the request's sentences
    in pieces too, each piece with its sentence (part_of), so a check reads the whole sentence (whole_of)."""
    from . import interactive_flow as flow, issue_records
    got = state.get("sentences") or flow.case_sentences(state)
    out = [{"id": str(x["id"]), "text": " ".join(str(x.get("text") or "").split()), "source": x.get("source"),
            **({"part_of": x["part_of"]} if x.get("part_of") is not None else {})} for x in got
           if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]
    have = {d["text"] for d in out}
    asked = [t for t in request_sentences(state) if t not in have]
    if issue_records.whole_on():
        n = 0
        for i, t in enumerate(asked, 1):
            for piece in issue_records.pieces_of(t):
                n += 1
                out.append({"id": f"R{n}", "text": piece, "source": "richiesta", "part_of": i})
    else:
        out += [{"id": f"R{i}", "text": t, "source": "richiesta"} for i, t in enumerate(asked, 1)]
    return out


def whole_of(dicts: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """{id: the whole sentence its piece belongs to} (79.19.40.60, part 1); {} when no piece carries a sentence."""
    from . import issue_records
    if not any(d.get("part_of") is not None for d in dicts):
        return {}
    return {d["id"]: issue_records.whole_text(list(dicts), d["id"]) for d in dicts}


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


def check(reply: Any, client: str, sents: Sequence[Tuple[str, str]], parties: Sequence[Dict[str, Any]],
          wholes: Optional[Dict[str, str]] = None
          ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, str]]]:
    """(the record, the checks [{what, ok, why}], dropped [{what, why}]). wholes (79.19.40.60, part 1): a piece's whole
    sentence, read by the name check."""
    texts = {**dict(sents), **{k: v for k, v in (wholes or {}).items() if k in dict(sents)}}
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
    if p["client_is"] == "terzo":         # 79.19.40.61 (A4): a third party's side by «stands_with» (only .61 sets it)
        return "terzo", STANDS_SIDE.get(str(p.get("stands_with") or ""), "neutro")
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
    if always():                        # 79.19.40.60 (part 3, CLIENT_POSITION_ALWAYS): the side always picked
        return run_always(state, call)
    t0 = time.time()
    client = client_name(state)
    dicts = sentence_dicts(state)
    sents = [(d["id"], d["text"]) for d in dicts]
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
    rec, checks, more = check(reply, client, sents, parties, whole_of(dicts))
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
    """NOT_ESTABLISHED when the switch is on and the record holds no verified entry; "" otherwise. 79.19.40.60 (part 3):
    never with CLIENT_POSITION_ALWAYS (side_line is the one line)."""
    if role_side(state) is None or always():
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


# --- 79.19.40.60 (part 3, CLIENT_POSITION_ALWAYS): the side always picked ----------------------------------------------

POSITIONS = ("accusato", "offeso", "promotore", "resistente", "terzo")
NO_CLIENT = "nessun_assistito"
UNDETERMINED = "non_accertata"
MAX_TOKENS_A = 1100
MAX_TOKENS_SMALL = 250
_ART = r"(?:di|del|della|dello|dell['’]\s*|dei|degli|delle|d['’]\s*)"
_X = r"(?P<x>(?:(?:la|il|lo|l['’]|i|gli|le)\s*)?(?:[A-ZÀ-Ü][\w'’.&-]*(?:\s+(?:[A-ZÀ-Ü][\w'’.&-]*|S\.r\.l\.|S\.p\.A\.|s\.r\.l\.|s\.p\.a\.)){0,4}|[a-zà-ü]{4,}(?:\s+[A-ZÀ-Ü][\w'’.&-]*){0,3}))"
CLIENT_PATTERNS = (                                                                                 # «bozza» (patterns)
    ("vesti", rf"(?i:vesti\s+(?:del|di)\s+(?:legale|difensore|avvocato)\s+{_ART})\s*{_X}"),
    ("difesa", rf"(?i:\bdifesa\s+{_ART})\s*{_X}"),
    ("interesse", rf"(?i:\bnell['’]\s*interesse\s+{_ART})\s*{_X}"),
    ("legale", rf"(?i:\b(?:legale|avvocato|difensore)\s+{_ART})\s*{_X}"),
    ("si_rivolge", rf"{_X}\s+(?i:si\s+(?:è\s+)?rivolt[oa]\s+(?:a\s+un|ad\s+un|al|allo|a\s+uno)\s+(?:proprio\s+)?"
                   rf"(?:legale|avvocato|difensore|studio))"),
    ("si_rivolge", rf"{_X}\s+(?i:si\s+rivolge\s+(?:a\s+un|ad\s+un|al|allo|a\s+uno)\s+(?:proprio\s+)?"
                   rf"(?:legale|avvocato|difensore|studio))"),
    ("parere_per", rf"(?i:\bparere\s+(?:legale\s+)?(?:per|a\s+favore\s+{_ART}|nell['’]\s*interesse\s+{_ART}))\s*{_X}"),
)
_STOP_NOUNS = {"caso", "parte", "persona", "cliente", "assistito", "assistita", "seguente", "questo", "questa", "quale",
               "fatti", "vicenda", "situazione", "legale", "avvocato", "propria", "proprio", "sua", "suo", "loro",
               "costui", "costei", "questi", "quest"}
NAME_SYSTEM = ("Leggi le frasi numerate e rispondi solo con un oggetto JSON, senza altro testo: "
               "{\"assistito\": \"nome della persona o dell'ente che l'avvocato è chiamato ad assistere\", "
               "\"frase\": \"S… o R…\"}. Se nessuna frase lo dice, {\"assistito\": \"\", \"frase\": \"\"}.")  # «bozza»
SYSTEM_C = ("Due letture del caso danno all'assistito posizioni diverse. Leggi il caso, diviso in frasi numerate, e "
            "scegli una delle due; rispondi solo con un oggetto JSON, senza altro testo: {\"posizione\": \"una delle "
            "due\", \"frase\": \"S… o R…\", \"citazione\": \"le parole esatte della frase\"}.")         # «bozza»
HUMAN_A = "ASSISTITO: {client}\n\nFRASI DEL CASO:\n{sentences}"                                   # «bozza»
HUMAN_C = ("ASSISTITO: {client}\n\nPOSIZIONI CANDIDATE:\n- {a} (frase {sa}: «{ta}»)\n- {b} (frase {sb}: «{tb}»)\n\n"
           "FRASI DEL CASO:\n{sentences}")                                                         # «bozza»
SIDE_LINE = "Il parere è scritto per {client}, {position}."                                       # «bozza»
SIDE_LINE_UNSURE = "Il parere è scritto per {client}, {position} (posizione letta con incertezza)."  # «bozza»
SIDE_LINE_UNDETERMINED = ("Il parere è scritto per {client}; la sua posizione nel caso non è accertata e il parere non "
                          "la presuppone.")                                                         # «bozza»
SIDE_LINE_NO_CLIENT = ("Il caso non indica la parte assistita: il parere espone la posizione di ciascuna "
                       "parte.")                                                                    # «bozza»
NO_CLIENT_RULE = ("\n\nIl caso non indica quale parte è assistita: esponi la posizione di ciascuna parte e dillo "
                  "all'inizio del parere.")                                                         # «bozza»
DROP_TARGET = "la frase citata non nomina chi subisce il procedimento"                            # «bozza» (log)
DROP_AUTHORITY = "procedura di un'autorità: un fatto, non un procedimento"                       # «bozza» (log)
DROP_ABOUT = "la frase citata non nomina la persona di cui si tratta"                             # «bozza» (log)
DROP_POSITION = "posizione fuori schema o senza frase"                                             # «bozza» (log)
DROP_NOT_CLIENT = "la frase citata non nomina l'assistito"                                         # «bozza» (log)
# position -> (role, side); a proceeding's kind first (ROLE_OF), this when none
POSITION_ROLE = {"accusato": ("imputato", "difesa"), "offeso": ("persona_offesa", "attore"),
                 "promotore": ("attore", "attore"), "resistente": ("convenuto", "difesa"), "terzo": ("terzo", "neutro")}


def _reply(raw: Any) -> Dict[str, Any]:
    from .llm_reply import parse_json_reply
    try:
        got = parse_json_reply(raw) if raw is not None else None
    except Exception:           # noqa: BLE001
        got = None
    return got if isinstance(got, dict) else {}


def _ask(call: Callable[[List[Any], int], str], system: str, human: str, tokens: int) -> Tuple[Dict[str, Any], str]:
    """(the parsed reply, an error or "")."""
    from langchain_core.messages import HumanMessage, SystemMessage
    try:
        raw = call([SystemMessage(content=system), HumanMessage(content=human)], tokens)
    except Exception as exc:    # noqa: BLE001
        return {}, f"{DROP_CALL}: {type(exc).__name__}: {exc}"[:200]
    got = _reply(raw)
    return got, "" if got else DROP_JSON


def _listing(sents: Sequence[Tuple[str, str]]) -> str:
    return "\n".join(f"{i} {t}" for i, t in sents)


def _clean_name(x: str) -> str:
    x = " ".join(str(x or "").split()).strip(" ,;:«»\"'")
    # 79.19.40.61 (A5): an abbreviation keeps its last dot («Ristoro Verde S.r.l.»); any other final dot goes
    x = x if re.search(r"(?:\b[A-Za-z]{1,3}\.){2,}$", x) else x.rstrip(" .,;:")
    x = re.sub(r"^(?:la|il|lo|l['’]|i|gli|le)\s*", "", x, flags=re.IGNORECASE)
    return x.strip()


NOUN_REACH = 40


def nearest(text: str, stem: str, names: Sequence[str]) -> str:
    """The one name whose words stand nearest the noun (within NOUN_REACH characters), "" when none or a tie."""
    low = text.lower()
    at = [m.start() for m in re.finditer(rf"\b{re.escape(stem)}", low)]
    best: List[Tuple[int, str]] = []
    for name in names:
        spots = [m.start() for w in _name_words(name) for m in re.finditer(rf"\b{re.escape(w)}", low)]
        dist = min((abs(a - b) for a in at for b in spots), default=None)
        if dist is not None and dist <= NOUN_REACH:
            best.append((dist, str(name)))
    best.sort()
    if not best or (len(best) > 1 and best[0][0] == best[1][0]):
        return ""
    return best[0][1]


def client_by_code(state: Dict[str, Any], dicts: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """(the client, the pattern) from the request's sentences by code (client_from_request); ("", "") with none."""
    got = client_from_request(state, dicts)
    return (got["client"], got["kind"]) if got else ("", "")


def client_by_model(dicts: Sequence[Dict[str, Any]], call: Callable[[List[Any], int], str]
                    ) -> Tuple[str, Dict[str, Any]]:
    """(the client, the reading) -- one question; accepted only if the sentence exists and holds the name."""
    sents = [(d["id"], d["text"]) for d in dicts]
    wholes = whole_of(dicts)
    got, err = _ask(call, NAME_SYSTEM, _listing(sents), MAX_TOKENS_SMALL)
    name, sid = _clean_name(got.get("assistito") or ""), str(got.get("frase") or "")
    text = wholes.get(sid) or dict(sents).get(sid)
    ok = bool(name and text and names_party(text, name, []))
    return (name if ok else ""), {"answer": got, "ok": ok, **({"error": err} if err else {})}


def decide(a: str, b: str, b_ok: bool, c: Optional[str]) -> Tuple[str, str]:
    """(the position, decided_by) from the three readings (c None: not asked)."""
    if a and b and a == b:
        return a, "agree"
    if not a and b and b_ok:
        return b, "b_only"
    if a and b and a != b:
        votes = [a, b] + ([c] if c else [])
        best = max(set(votes), key=votes.count)
        if votes.count(best) >= 2:
            return best, "majority"
        return b, "low_confidence"
    if a:
        return a, "a_only"
    return "", "undetermined"


# --- 79.19.40.61 (part A, under CLIENT_POSITION_ALWAYS): the side reading repaired ------------------------------------
# A1 a piece id read from the leading token of «frase» / «citazione» (parse_id); A2 Reading A's derivation by an order of
# evidence (EVIDENCE_RULES), an «assistito» that contradicts its proceeding dropped (self_contradiction); A3 the
# positions offered and derived by the case's area (area_of, POSITIONS_BY_AREA); A4 «interessati» -- a third party
# with whom his interest lies (stands_with); A5 the client's name (a role noun and its proper name, client_role; a
# name from the blueprint, the frame or the model only if the case or the request holds it; more request patterns);
# A6 the decision rule completed (decide, why B is empty); A7 the log's new fields.

AREA_PENAL, AREA_CIVIL, AREA_MIXED, AREA_UNKNOWN = "penale", "civile", "misto", "sconosciuto"
POSITIONS_BY_AREA = {
    AREA_PENAL: ("accusato", "offeso", "terzo", NO_CLIENT),
    AREA_CIVIL: ("promotore", "resistente", "terzo", NO_CLIENT),
    AREA_MIXED: ("accusato", "offeso", "promotore", "resistente", "terzo", NO_CLIENT),
    AREA_UNKNOWN: ("accusato", "offeso", "promotore", "resistente", "terzo", NO_CLIENT),
}
STANDS = {"con_chi_agisce": "promotore", "con_chi_resiste": "resistente", "proprio": "proprio"}
STANDS_SIDE = {"resistente": "difesa", "promotore": "attore"}       # a third party's two-way side; «proprio»: none
ID_OK, ID_UNREADABLE = "ok", "id_unreadable"
_ID_RE = re.compile(r"^\s*[«\"'(\[]*\s*([SR])\s*(\d+)(?!\d)(?![A-Za-zÀ-ÿ])\s*[\].,;:)»\"'\-–—]*\s*(.*)$",
                    re.IGNORECASE | re.DOTALL)
DEFENCE_WORDS = (r"\bdifensore\s+d", r"\bdifesa\s+d", r"\bstrategia\s+difensiva")              # «bozza» (patterns)
CLIENT_PATTERNS_61 = (                                                                              # «bozza» (patterns)
    ("assisto", rf"(?i:\bassisto)\s+{_X}"),
    ("mio_assistito", rf"(?i:\b(?:il\s+)?mio\s+(?:assistito|cliente)|\b(?:la\s+)?mia\s+(?:assistita|cliente))\s*,?\s*{_X}"),
    ("difendo", rf"(?i:\bdifendo)\s+{_X}"),
    ("per_conto", rf"(?i:\bper\s+conto\s+{_ART})\s*{_X}"),
)
SYSTEM_A = (                                                                                       # «bozza» (79.19.40.61: «interessati», ids)

    "Leggi il caso, diviso in frasi numerate (S1, S2, …; R1, R2, … sono le frasi della richiesta), e rispondi solo "
    "con un oggetto JSON, senza altro testo. Ogni voce indica l'id della frase su cui si fonda («frase»: soltanto l'id, "
    "per esempio \"S3\"); non dedurre nulla che il caso non dica.\n"
    "{\"procedimenti\": [{\"id\": \"P1\", \"tipo\": \"causa_civile | ricorso_amministrativo | "
    "procedimento_penale | esecuzione | procedura_autorita | altro\", \"promosso_da\": \"nome di chi lo ha "
    "iniziato (per il penale: lo Stato)\", \"contro\": \"nome di chi lo subisce\", \"stato\": \"pendente | "
    "deciso | solo_annunciato\", \"frase\": \"S…\"}],\n"
    " \"assistito\": [{\"procedimento\": \"P1\", \"posizione\": \"lo_ha_promosso | promosso_contro | "
    "intervenuto_o_chiamato | nominato_non_parte | non_coinvolto\", \"frase\": \"S…\"}],\n"
    " \"pretese\": [{\"id\": \"Q1\", \"chi_pretende\": \"nome\", \"verso_chi\": \"nome\", \"frase\": \"S…\"}],\n"
    " \"condotte\": [{\"autore\": \"nome di chi ha tenuto la condotta che il caso descrive come reato\", "
    "\"offeso\": \"nome di chi l'ha subita\", \"frase\": \"S…\"}],\n"
    " \"interessati\": [{\"chi\": \"nome\", \"riguarda\": \"P1 o Q1\", \"con_chi\": \"con_chi_agisce | "
    "con_chi_resiste | proprio\", \"frase\": \"S…\"}],\n"
    " \"vuole\": {\"cosa\": \"resistere | nuova_azione | entrambi | solo_parere\", \"frase\": \"S… o R…\"}}\n"
    "«procedimenti»: soltanto una causa davanti a un giudice o un'indagine del pubblico ministero; la procedura "
    "di un'autorità (espropriazione, gara, sanzione, permesso) è «procedura_autorita», un fatto e non un "
    "procedimento contro l'assistito. «pretese»: chi chiede o potrebbe chiedere qualcosa a chi, fuori da un "
    "procedimento. «condotte»: di chi è la condotta che il caso descrive come reato e chi l'ha subita. "
    "«interessati»: per ciascun procedimento o pretesa, chi altro ne è toccato senza esserne né chi agisce né chi lo "
    "subisce (chi beneficia dell'atto impugnato, il chiamato in causa, il garante, l'assicuratore, il comproprietario), "
    "e con chi sta il suo interesse: con chi agisce, con chi resiste, o un interesse proprio.")    # «bozza»
SYSTEM_B_HEAD = ("Leggi il caso, diviso in frasi numerate, e rispondi solo con un oggetto JSON, senza altro testo: "
                 "{\"posizione\": \"")                                                               # «bozza»
SYSTEM_B_MID = "\", \"frase\": \"S… o R…\"}. "                                                      # «bozza»
SYSTEM_B_TAIL = " «frase»: soltanto l'id della frase su cui la risposta si fonda, per esempio \"S3\"."  # «bozza»
POSITION_DEFS = {                                                                                   # «bozza»
    "accusato": "accusato: un procedimento penale è contro l'assistito, o la condotta che il caso descrive come reato "
                "è sua",
    "offeso": "offeso: l'assistito ha subito la condotta che il caso descrive come reato",
    "promotore": "promotore: ha iniziato, o vuole iniziare, una causa o una pretesa",
    "resistente": "resistente: la causa o la pretesa è contro di lui",
    "terzo": "terzo: è toccato da una lite o da un procedimento tra altri senza esserne parte (chi beneficia dell'atto "
             "impugnato, il chiamato in causa, il garante, l'assicuratore, il responsabile civile)",
    NO_CLIENT: "nessun_assistito: l'assistito non ha parte in alcuna lite, pretesa o procedimento del caso",
}
# the side line's words per area (A3) and a third party's side (A4)
POSITION_WORDS_BY_AREA = {                                                                          # «bozza»
    AREA_PENAL: {"accusato": "a cui si addebita il fatto (la difesa)", "offeso": "persona offesa dal fatto",
                 "terzo": "terzo interessato nel procedimento penale"},
    AREA_CIVIL: {"promotore": "che propone la pretesa", "resistente": "contro cui la pretesa è rivolta",
                 "terzo": "terzo interessato"},
    AREA_MIXED: {"accusato": "a cui si addebita il fatto (la difesa)", "offeso": "persona offesa dal fatto",
                 "promotore": "che propone la pretesa", "resistente": "contro cui la pretesa è rivolta",
                 "terzo": "terzo interessato"},
}
POSITION_WORDS_BY_AREA[AREA_UNKNOWN] = dict(POSITION_WORDS_BY_AREA[AREA_MIXED])
STANDS_WORDS = {                                                                                    # «bozza»
    AREA_PENAL: {"promotore": "dalla parte dell'accusa", "resistente": "dalla parte della difesa",
                 "proprio": "con un interesse proprio"},
    AREA_CIVIL: {"promotore": "dalla parte di chi agisce", "resistente": "dalla parte di chi resiste",
                 "proprio": "con un interesse proprio"},
}
STANDS_WORDS[AREA_MIXED] = dict(STANDS_WORDS[AREA_CIVIL])
STANDS_WORDS[AREA_UNKNOWN] = dict(STANDS_WORDS[AREA_CIVIL])
ROLE_NOUN_SHOWN = "la parte indicata come {noun}"                                                   # «bozza»
DROP_SELF = "posizione dell'assistito contraria al procedimento a cui si riferisce"                # «bozza» (log)
DROP_OUT_OF_AREA = "posizione fuori dall'area del caso ({area})"                                   # «bozza» (log)
DROP_STANDS = "«con_chi» fuori schema"                                                             # «bozza» (log)
DROP_ID = "id della frase illeggibile"                                                             # «bozza» (log)
DROP_ABSENT = "nome assente dal caso e dalla richiesta"                                            # «bozza» (log)
B_EMPTY = {"error": "chiamata fallita o risposta illeggibile", "id": "id della frase illeggibile",   # «bozza» (log)
           "none": "nessuna posizione", "schema": "posizione fuori schema", "area": "posizione fuori dall'area",
           "no_client": "nessun_assistito", "sentence": "frase inesistente"}
# A2: the rules of the derivation, first that applies wins (logged «evidence_rule»)
EVIDENCE_RULES = {"1": "procedimento penale contro l'assistito", "2": "condotta dell'assistito",
                  "2_open": "condotte reciproche senza parola della difesa: decide la lettura B",
                  "3": "condotta subita dall'assistito", "4": "procedimento civile, del lavoro o amministrativo",
                  "5": "pretesa", "6": "terzo interessato"}                                         # «bozza» (log)


def parse_id(value: Any) -> Tuple[str, str, str]:
    """(the piece id, the rest as a quote, ok | id_unreadable | empty): the id is the leading token «S<n>» or «R<n>»
    (any case, a trailing mark allowed); whatever follows is not the id."""
    raw = " ".join(str(value or "").split()) if value is not None else ""
    if not raw:
        return "", "", "empty"
    m = _ID_RE.match(raw)
    if not m:
        return "", "", ID_UNREADABLE
    return f"{m.group(1).upper()}{int(m.group(2))}", m.group(3).strip(), ID_OK


def area_family(rito: Any) -> str:
    r = str(rito or "").strip().lower()
    if not r or r in ("sconosciuto", "unknown", "none"):
        return ""
    return AREA_PENAL if r.startswith("penale") else AREA_CIVIL


def area_of(state: Dict[str, Any]) -> Tuple[str, str]:
    """(the case's area, where it comes from): the frame's verified rito, the intake's rito (the request's reading the
    blueprint is built with) as fallback; the two in different areas: «misto»; neither: «sconosciuto»."""
    from . import case_frame
    frame = ""
    try:
        frame = area_family(case_frame.bound(state, "rito")) if case_frame.held(state) else ""
    except Exception:           # noqa: BLE001 -- no frame: the intake's
        frame = ""
    intake = state.get("intake") if isinstance(state.get("intake"), dict) else {}
    other = area_family(intake.get("rito") or ((state.get("posture") or {}).get("family")
                                               if isinstance(state.get("posture"), dict) else ""))
    if frame and other and frame != other:
        return AREA_MIXED, "quadro+richiesta"
    if frame:
        return frame, "quadro"
    if other:
        return other, "richiesta"
    return AREA_UNKNOWN, ""


def role_stem(noun: Any) -> str:
    """A role noun's stem for singular and plural: the plain word less a final vowel («appaltatore» -> «appaltator»)."""
    from .applicability import _plain_words
    words = _plain_words(noun)
    w = words[-1] if words else ""
    return w[:-1] if len(w) > 4 and w[-1] in "aeiou" else w


def role_in(text: Any, noun: str) -> bool:
    """The text holds the role noun, singular or plural (its stem and at most two letters more)."""
    from .applicability import _plain_words
    stem = role_stem(noun)
    return len(stem) >= 4 and any(w.startswith(stem) and len(w) - len(stem) <= 2 for w in _plain_words(text))


def is_client(x: Any, client: str, role: str = "") -> bool:
    """A name the model wrote is the client: the same party; a client who is a role noun alone (no one named for that
    role), the role noun singular or plural. A client with a proper name is never matched by his role noun (the
    carabiniere Sempronio is not «i carabinieri»)."""
    if not client or not str(x or "").strip():
        return False
    return _same(client, x) or bool(role and _same(client, role) and role_in(x, role))


def names_client(text: str, client: str, role: str, parties: Sequence[Dict[str, Any]] = ()) -> bool:
    """The sentence names the client: his name (or a frame party that is the same party), or his role noun."""
    return bool(client and names_party(text, client, parties)) or bool(role and role_in(text, role))


def occurs(name: str, state: Dict[str, Any], dicts: Sequence[Dict[str, Any]]) -> bool:
    """A content word of the name (three letters or more, plain words) is in the case or the request."""
    from .case_frame import name_tokens
    words = {w for w in name_tokens(name) if len(w) >= 3}
    if not words:
        return False
    pool = " ".join([str(d.get("text") or "") for d in dicts] + [str((state or {}).get(k) or "")
                                                                  for k in ("text", "request")])
    have = set(name_tokens(pool))
    return bool(words & have) or any(role_in(pool, w) for w in words if len(w) >= 5)


def role_noun_party_61(noun: str, state: Dict[str, Any], dicts: Sequence[Dict[str, Any]]) -> str:
    """The frame party described with the role noun (singular or plural, on its stem): its name, another field of it
    (ruolo_nel_fatto), else the one party a case sentence holding the noun names (the nearest within NOUN_REACH); ""
    otherwise."""
    stem = role_stem(noun)
    if len(stem) < 4:
        return ""
    parties = frame_parties(state)
    hit = [p["nome"] for p in parties if role_in(p["nome"], noun)]
    if len(hit) != 1:
        hit = [p["nome"] for p in parties if any(role_in(v, noun) for k, v in p.items()
                                                  if k not in ("nome", "lato") and isinstance(v, str))]
    if len(hit) == 1:
        return str(hit[0])
    found = set()
    for d in dicts:
        if d.get("source") == "richiesta" or not role_in(d["text"], noun):
            continue
        named = [p["nome"] for p in parties if names_party(d["text"], p["nome"], [])]
        if len(named) == 1:
            found.add(str(named[0]))
        elif len(named) > 1:
            near = nearest(d["text"], stem, named)
            if near:
                found.add(near)
    return found.pop() if len(found) == 1 else ""


def _from_match(x: str, state: Dict[str, Any], dicts: Sequence[Dict[str, Any]]) -> Tuple[str, str, bool]:
    """(the client, his role noun, mapped to a frame party) of a pattern's «X» ("" when no client)."""
    words = x.split()
    first = words[0]
    if not first[:1].islower():
        return x, "", False
    if first.lower() in _STOP_NOUNS:
        return "", "", False
    rest = " ".join(words[1:]).strip()
    if rest and rest[:1].isupper():         # «del carabiniere Sempronio»: the proper name, the noun kept
        return rest, first, False
    party = role_noun_party_61(first, state, dicts)
    if party:
        return party, first, True
    case = " ".join(str(d.get("text") or "") for d in dicts if d.get("source") != "richiesta")
    if role_in(case, first):                # no one named for that role: the client is the role noun the case uses
        return first, first, False
    return "", "", False                    # a word the case never uses as a party («legale di fiducia»): none


def client_from_request(state: Dict[str, Any], dicts: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """{client, kind, role}: the request's sentences by CLIENT_PATTERNS and CLIENT_PATTERNS_61 (the R… sentences, the
    user's request and message), then the case's sentences; {} with none."""
    from . import issue_records
    from .fact_signals import case_only
    wholes = whole_of(dicts)
    asked = [wholes.get(d["id"], d["text"]) for d in dicts if d.get("source") == "richiesta"]
    message = str((state or {}).get("text") or "")
    in_case = set(issue_records._whole_sentences(case_only(message)))
    said = issue_records._whole_sentences(str((state or {}).get("request") or "")) + \
        [s for s in issue_records._whole_sentences(message) if s not in in_case]
    request_pool = list(dict.fromkeys(asked + said))
    case_pool = [t for t in dict.fromkeys(wholes.get(d["id"], d["text"]) for d in dicts
                                          if d.get("source") != "richiesta") if t not in request_pool]
    for pool in (request_pool, case_pool):
        for kind, pat in CLIENT_PATTERNS + CLIENT_PATTERNS_61:
            for text in pool:
                for m in re.finditer(pat, text):
                    x = _clean_name(m.group("x"))
                    if not x:
                        continue
                    client, role, mapped = _from_match(x, state, dicts)
                    if client:
                        return {"client": client, "kind": f"{kind}:{role}" if mapped else kind, "role": role}
    return {}


def pick_client_61(state: Dict[str, Any], dicts: Sequence[Dict[str, Any]], call: Callable[[List[Any], int], str]
                   ) -> Dict[str, Any]:
    """{client, from, role, discarded [{from, name, why}], reading?}: a request pattern first; then the blueprint's,
    the frame's, the model's client -- each only if the case or the request holds the name."""
    got = client_from_request(state, dicts)
    if got:
        return {"client": got["client"], "from": f"richiesta:{got['kind']}", "role": got["role"], "discarded": []}
    from . import case_frame
    discarded: List[Dict[str, str]] = []
    bp = str((((state or {}).get("intake") or {}).get("blueprint") or {}).get("client") or "").strip()
    try:
        from .request_blueprint import UNKNOWN
    except Exception:           # noqa: BLE001
        UNKNOWN = "sconosciuto"
    framed = ""
    try:
        framed = str(case_frame.bound(state, "cliente") or "").strip() if case_frame.held(state) else ""
    except Exception:           # noqa: BLE001
        framed = ""
    for source, name in (("blueprint", bp if bp != UNKNOWN else ""), ("quadro", framed)):
        if not name:
            continue
        if occurs(name, state, dicts):
            return {"client": name, "from": source, "role": "", "discarded": discarded}
        discarded.append({"from": source, "name": name, "why": DROP_ABSENT})
    name, reading = client_by_model(dicts, call)
    if name and not occurs(name, state, dicts):
        discarded.append({"from": "modello", "name": name, "why": DROP_ABSENT})
        name = ""
    return {"client": name, "from": "modello" if name else "", "role": "", "discarded": discarded,
            "reading": reading}


def defence_wording(texts: Sequence[str]) -> bool:
    return any(re.search(p, t, re.IGNORECASE) for p in DEFENCE_WORDS for t in texts)


_STATE_ORDER_61 = {"pendente": 0, "solo_annunciato": 1, "deciso": 2, "nessuno": 3}


def reading_a(reply: Dict[str, Any], client: str, sents: Sequence[Tuple[str, str]], wholes: Dict[str, str],
              parties: Sequence[Dict[str, Any]], area: str = AREA_UNKNOWN, role: str = "",
              defence: bool = False) -> Dict[str, Any]:
    """{position, entries, every, checks, dropped, evidence_rule, id_parse, id_raw, self_contradiction, interessati,
    outside_area} -- the reply checked and derived by code (79.19.40.61: A1 ids, A2 the order of evidence, A3 the area's
    positions, A4 «interessati»)."""
    texts = {**dict(sents), **{k: v for k, v in wholes.items() if k in dict(sents)}}
    offered = POSITIONS_BY_AREA.get(area) or POSITIONS_BY_AREA[AREA_UNKNOWN]
    checks: List[Dict[str, Any]] = []
    dropped: List[Dict[str, str]] = []
    unreadable: List[str] = []
    contradictions: List[Dict[str, str]] = []

    def note(what: str, why: str) -> bool:
        checks.append({"what": what, "ok": not why, "why": why or "ok"})
        if why:
            dropped.append({"what": what, "why": why})
        return not why

    def sid_of(raw: Any) -> str:
        sid, _, st = parse_id(raw)
        if st == ID_UNREADABLE:
            unreadable.append(str(raw)[:200])
        return sid

    def mine(x: Any) -> bool:
        return is_client(x, client, role)

    def names(text: str, who: str) -> bool:
        return names_party(text, who, parties) or (mine(who) and names_client(text, client, role, parties))

    def sentence_why(raw: Any, sid: str) -> str:
        if not sid and parse_id(raw)[2] == ID_UNREADABLE:
            return DROP_ID
        return "" if sid in texts else DROP_SENTENCE
    procs: Dict[str, Dict[str, Any]] = {}
    for p in reply.get("procedimenti") or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or f"P{len(procs) + 1}")
        kind, st = str(p.get("tipo") or "").strip(), str(p.get("stato") or "").strip()
        sid = sid_of(p.get("frase"))
        by, against = str(p.get("promosso_da") or "").strip(), str(p.get("contro") or "").strip()
        what = f"{pid} ({kind}: {by or '-'} contro {against or '-'})"
        why = ""
        if kind == "procedura_autorita":
            why = DROP_AUTHORITY
        elif kind not in KINDS:
            why = DROP_KIND
        elif st not in STATES:
            why = DROP_STATE
        else:
            why = sentence_why(p.get("frase"), sid)
        if not why:
            if kind == "procedimento_penale":
                if not against or not names(texts[sid], against):
                    why = DROP_TARGET
            elif not by or not names(texts[sid], by):
                why = DROP_STARTER
            elif not against or _same(by, against):
                why = DROP_SAME
        if note(what, why):
            procs[pid] = {"kind": kind, "state": st, "sentence": sid, "by": by, "against": against}
    called: List[Dict[str, Any]] = []
    for a in reply.get("assistito") or []:
        if not isinstance(a, dict):
            continue
        pid, pos = str(a.get("procedimento") or ""), str(a.get("posizione") or "")
        sid = sid_of(a.get("frase"))
        p = procs.get(pid)
        why = ""
        if p is None:
            why = DROP_UNKNOWN
        elif pos not in CLIENT_ROLES:
            why = DROP_ROLE
        else:
            why = sentence_why(a.get("frase"), sid)
        if not why and pos in ("lo_ha_promosso", "promosso_contro") and not client:
            why = DROP_NO_CLIENT
        if not why and ((pos == "lo_ha_promosso" and not mine(p["by"]))
                        or (pos == "promosso_contro" and not mine(p["against"]))):
            why = DROP_SELF         # A2: it never decides
            contradictions.append({"proceeding": pid, "posizione": pos, "promosso_da": p["by"],
                                   "contro": p["against"]})
        if note(f"assistito in {pid}: {pos}", why) and pos == "intervenuto_o_chiamato":
            called.append({"kind": p["kind"], "state": p["state"], "sentence": sid, "by": p["by"],
                           "against": p["against"], "proceeding": pid})
    claims: List[Dict[str, Any]] = []
    for c in reply.get("pretese") or []:
        if not isinstance(c, dict):
            continue
        by, to = str(c.get("chi_pretende") or "").strip(), str(c.get("verso_chi") or "").strip()
        sid = sid_of(c.get("frase"))
        what = f"pretesa: {by or '-'} verso {to or '-'}"
        why = sentence_why(c.get("frase"), sid)
        about = [x for x in (by, to) if x and mine(x)]
        if not why:
            why = "" if about and names(texts[sid], about[0]) else DROP_ABOUT
        if note(what, why):
            claims.append({"kind": "pretesa", "state": "nessuno", "sentence": sid, "by": by, "against": to,
                           **({"claim": str(c["id"])} if c.get("id") else {})})
    conducts: List[Dict[str, Any]] = []
    for c in reply.get("condotte") or []:
        if not isinstance(c, dict):
            continue
        who, hurt = str(c.get("autore") or "").strip(), str(c.get("offeso") or "").strip()
        sid = sid_of(c.get("frase"))
        what = f"condotta: {who or '-'} verso {hurt or '-'}"
        why = sentence_why(c.get("frase"), sid)
        about = [x for x in (who, hurt) if x and mine(x)]
        if not why:
            why = "" if about and names(texts[sid], about[0]) else DROP_ABOUT
        if note(what, why):
            conducts.append({"kind": "procedimento_penale", "state": "nessuno", "sentence": sid, "by": who,
                             "against": hurt, "conduct": True})
    interested: List[Dict[str, Any]] = []
    for c in reply.get("interessati") or []:
        if not isinstance(c, dict):
            continue
        who, about, with_ = str(c.get("chi") or "").strip(), str(c.get("riguarda") or "").strip(), \
            str(c.get("con_chi") or "").strip()
        sid = sid_of(c.get("frase"))
        what = f"interessato: {who or '-'} ({about or '-'}, {with_ or '-'})"
        why = DROP_STANDS if with_ not in STANDS else sentence_why(c.get("frase"), sid)
        if not why:
            why = "" if who and mine(who) and names(texts[sid], who) else DROP_ABOUT if who and mine(who) else \
                DROP_NOT_CLIENT
        if note(what, why):
            kind = (procs.get(about) or {}).get("kind") or ("pretesa" if about.upper().startswith("Q") else "altro")
            interested.append({"kind": kind, "state": (procs.get(about) or {}).get("state") or "nessuno",
                               "sentence": sid, "by": (procs.get(about) or {}).get("by", ""),
                               "against": (procs.get(about) or {}).get("against", ""), "about": about,
                               "stands_with": STANDS[with_]})

    def first(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(items, key=lambda e: _STATE_ORDER_61.get(e.get("state"), 4))
    penal = [p for p in procs.values() if p["kind"] == "procedimento_penale"]
    civil = [p for p in procs.values() if p["kind"] != "procedimento_penale"]
    authored = [c for c in conducts if mine(c["by"])]
    suffered = [c for c in conducts if mine(c["against"])]
    rules: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("1", [{**p, "client_is": "accusato", "rule": "1"} for p in penal if mine(p["against"])]),
    ]
    open_mutual = bool(authored and suffered and not rules[0][1] and not defence and "accusato" in offered)
    rules.append(("2", [] if open_mutual else [{**c, "client_is": "accusato", "rule": "2"} for c in authored]))
    rules.append(("3", [] if authored else
                  [{**c, "client_is": "offeso", "rule": "3"} for c in suffered]
                  + [{**p, "client_is": "offeso", "rule": "3"} for p in penal
                     if mine(p["by"]) and not mine(p["against"])]))
    rules.append(("4", [{**p, "client_is": "promotore" if mine(p["by"]) else "resistente", "rule": "4"}
                        for p in civil if mine(p["by"]) or mine(p["against"])]))
    rules.append(("5", [{**c, "client_is": "promotore" if mine(c["by"]) else "resistente", "rule": "5"}
                        for c in claims]))
    rules.append(("6", [{**e, "client_is": "terzo", "rule": "6"} for e in interested]
                  + [{**e, "client_is": "terzo", "stands_with": "proprio", "rule": "6"} for e in called
                     if not any(i.get("about") == e["proceeding"] for i in interested)]))
    every = [e for _, items in rules for e in items]
    outside: List[Dict[str, str]] = []
    position, entries, rule_used = "", [], ""
    for rid, items in rules:
        if rid == "2" and open_mutual:
            position, entries, rule_used = "", first([{**c, "client_is": "accusato", "rule": "2_open"}
                                                     for c in authored]
                                                    + [{**c, "client_is": "offeso", "rule": "2_open"}
                                                       for c in suffered]), "2_open"
            break
        if not items:
            continue
        ok = [e for e in items if e["client_is"] in offered]
        for e in items:
            if e["client_is"] not in offered:
                outside.append({"rule": rid, "position": e["client_is"], "sentence": e["sentence"],
                                "why": DROP_OUT_OF_AREA.format(area=area)})
        if ok:
            position, entries, rule_used = first(ok)[0]["client_is"], first(ok), rid
            break
    for e in entries:
        e.setdefault("rule", rule_used)
    return {"position": position, "entries": entries, "every": every, "checks": checks, "dropped": dropped,
            "evidence_rule": rule_used, "id_parse": ID_UNREADABLE if unreadable else ID_OK,
            **({"id_raw": unreadable} if unreadable else {}), "self_contradiction": contradictions,
            "interessati": interested, "outside_area": outside}


def system_b(offered: Sequence[str]) -> str:
    """Reading B's question with the area's positions only (A3)."""
    return (SYSTEM_B_HEAD + " | ".join(offered) + SYSTEM_B_MID + "; ".join(POSITION_DEFS[p] for p in offered) + "."
            + SYSTEM_B_TAIL)


def grounded_61(got: Dict[str, Any], client: str, role: str, texts: Dict[str, str], offered: Sequence[str],
                err: str = "", parties: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """A B or C reply read: {position, sentence, names_client, id_parse, id_raw?, quote?, empty?} -- the id from the
    leading token of «frase» (else of «citazione»); a position outside the area or «nessun_assistito» is no position,
    said why («empty»)."""
    pos = str(got.get("posizione") or "").strip().lower()
    sid, quote, st = parse_id(got.get("frase"))
    if st != ID_OK and got.get("citazione") is not None:
        sid2, quote2, st2 = parse_id(got.get("citazione"))
        if st2 == ID_OK:
            sid, quote, st = sid2, quote2, ID_OK
    out: Dict[str, Any] = {"position": "", "sentence": sid, "names_client": False,
                           "id_parse": ID_UNREADABLE if st == ID_UNREADABLE else ID_OK}
    if st == ID_UNREADABLE:
        out["id_raw"] = str(got.get("frase") or "")[:200]
    if quote:
        out["quote"] = quote[:200]
    if err:
        out["empty"] = B_EMPTY["error"]
    elif not pos:
        out["empty"] = B_EMPTY["none"]
    elif pos == NO_CLIENT:
        out["empty"] = B_EMPTY["no_client"]
    elif pos not in POSITIONS:
        out["empty"] = B_EMPTY["schema"]
    elif pos not in offered:
        out["empty"] = B_EMPTY["area"]
    elif st == ID_UNREADABLE:
        out["empty"] = B_EMPTY["id"]
    elif sid not in texts:
        out["empty"] = B_EMPTY["sentence"]
    else:
        out["position"] = pos
        out["names_client"] = names_client(texts[sid], client, role, parties)
    return out


def run_always(state: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None
               ) -> Optional[Dict[str, Any]]:
    """Part 3 (79.19.40.60), repaired by 79.19.40.61 (part A): the client, the area, readings A, B (and C), the
    decision; the record in state KEY (every consumer unchanged; a third party's «stands_with»), the frames stamped,
    logged."""
    t0 = time.time()
    fn = call or _call
    dicts = sentence_dicts(state)
    sents = [(d["id"], d["text"]) for d in dicts]
    wholes = whole_of(dicts)
    texts = {**dict(sents), **{k: v for k, v in wholes.items() if k in dict(sents)}}
    parties = frame_parties(state)
    area, area_from = area_of(state)
    offered = POSITIONS_BY_AREA[area]
    picked = pick_client_61(state, dicts, fn)
    client, role = picked["client"], picked["role"]
    log: Dict[str, Any] = {"client": client, "client_from": picked["from"], "client_role": role, "area": area,
                           "area_from": area_from, "positions_offered": list(offered)}
    if picked.get("discarded"):
        log["client_discarded"] = picked["discarded"]
    if picked.get("reading") is not None:
        log["client_reading"] = picked["reading"]
    if not client:
        rec = {"client": "", "proceedings": [], "wants": [], "verified": False, "primary": None,
               "client_is": NO_CLIENT, "decided_by": "no_client", "position": NO_CLIENT, "area": area}
        state[KEY] = rec
        stamp(state)
        _vlog(EVENT, {**log, "reading_a": None, "reading_b": None, "reading_c": None, "checks": [],
                      "self_contradiction": [], "interessati": [], "stands_with": None, "evidence_rule": "",
                      "decided_by": "no_client", "position": NO_CLIENT, "role": "", "side": "neutro",
                      "seconds": round(time.time() - t0, 2)})
        return rec
    shown = f"{client} ({role})" if role and not _same(client, role) else client
    asked_texts = [wholes.get(d["id"], d["text"]) for d in dicts if d.get("source") == "richiesta"] + \
        [str(state.get("request") or "")]
    got_a, err_a = _ask(fn, SYSTEM_A, HUMAN_A.format(client=shown, sentences=_listing(sents)), MAX_TOKENS_A)
    a = reading_a(got_a, client, sents, wholes, parties, area, role, defence_wording(asked_texts))
    got_b, err_b = _ask(fn, system_b(offered), HUMAN_A.format(client=shown, sentences=_listing(sents)),
                        MAX_TOKENS_SMALL)
    rb = grounded_61(got_b, client, role, texts, offered, err_b, parties)
    b, sb, b_ok = rb["position"], rb["sentence"], rb["names_client"]
    c_log: Optional[Dict[str, Any]] = None
    c = None
    if a["position"] and b and a["position"] != b:
        sa = a["entries"][0]["sentence"]
        got_c, err_c = _ask(fn, SYSTEM_C, HUMAN_C.format(client=shown, a=a["position"], sa=sa, ta=texts.get(sa, ""),
                                                          b=b, sb=sb, tb=texts.get(sb, ""), sentences=_listing(sents)),
                            MAX_TOKENS_SMALL)
        rc = grounded_61(got_c, client, role, texts, (a["position"], b), err_c, parties)
        c = rc["position"] or None
        c_log = {"answer": got_c, **rc, **({"error": err_c} if err_c else {})}
    position, by = decide(a["position"], b, b_ok, c)
    entries = [e for e in a["entries"] if e["client_is"] == position] if position else []
    if position and not entries:            # from B or C alone: A's entry of that position, else one from B's sentence
        entries = [e for e in a["every"] if e["client_is"] == position][:1]
    if position and not entries:
        kind = "procedimento_penale" if position in ("accusato", "offeso") and area != AREA_CIVIL else "altro"
        entries = [{"kind": kind, "state": "nessuno", "client_is": position,
                    "sentence": sb if position == b else ((c_log or {}).get("sentence") or ""), "by": "", "against": "",
                    **({"stands_with": "proprio"} if position == "terzo" else {})}]
    stands_with = entries[0].get("stands_with") if entries and position == "terzo" else None
    wants: List[str] = []
    w = got_a.get("vuole") if isinstance(got_a.get("vuole"), dict) else {}
    wsid = parse_id(w.get("frase"))[0]
    if str(w.get("cosa") or "") in WANTS and wsid in texts:
        wants = ["resistere", "nuova_azione"] if w["cosa"] == "entrambi" else [str(w["cosa"])]
    rest = [e for e in a["entries"] if e not in entries]
    rec = {"client": client, "proceedings": entries + rest, "wants": wants, "verified": bool(position),
           "primary": entries[0] if entries else None, "decided_by": by, "position": position or UNDETERMINED,
           "area": area, "client_role": role, **({"stands_with": stands_with} if stands_with else {})}
    rec["client_is"] = position or NOT_ESTABLISHED_IS
    state[KEY] = rec
    stamp(state)
    role_, side = of_record(rec)
    b_log = {"answer": got_b, **rb, **({"error": err_b} if err_b else {})}
    if by == "a_only":
        b_log["why_empty"] = rb.get("empty") or (B_EMPTY["none"] if not b else "")
    _vlog(EVENT, {**log, "reading_a": {"answer": got_a, "position": a["position"], "entries": a["entries"],
                                       "id_parse": a["id_parse"], **({"id_raw": a["id_raw"]} if a.get("id_raw") else {}),
                                       "outside_area": a["outside_area"], **({"error": err_a} if err_a else {})},
                  "reading_b": b_log, "reading_c": c_log, "checks": a["checks"], "dropped": a["dropped"],
                  "self_contradiction": a["self_contradiction"], "interessati": a["interessati"],
                  "stands_with": stands_with, "evidence_rule": a["evidence_rule"], "decided_by": by,
                  "position": rec["position"], "role": role_, "side": side, "seconds": round(time.time() - t0, 2)})
    return rec


def side_words(position: str, area: str, stands_with: Optional[str] = None) -> str:
    """The side line's words for a position in an area (A3), a third party's side after them (A4); "" none."""
    words = (POSITION_WORDS_BY_AREA.get(area) or POSITION_WORDS_BY_AREA[AREA_UNKNOWN]).get(position, "")
    if words and position == "terzo" and stands_with:
        more = (STANDS_WORDS.get(area) or STANDS_WORDS[AREA_UNKNOWN]).get(stands_with, "")
        words = f"{words}, {more}" if more else words
    return words


def side_line(state: Dict[str, Any]) -> str:
    """Part 3: the one line about the side, from the result ("" with the switch off or no record)."""
    if not always() or not isinstance((state or {}).get(KEY), dict):
        return ""
    rec = state[KEY]
    if rec.get("decided_by") == "no_client" or not rec.get("client"):
        return SIDE_LINE_NO_CLIENT
    from . import party_names
    client = str(rec["client"])
    role = str(rec.get("client_role") or "")
    if role and _same(client, role):
        shown = ROLE_NOUN_SHOWN.format(noun=client)
    else:
        shown = party_names.label(client, "") if hasattr(party_names, "label") else client
    from . import header_clean          # 79.19.40.80 (5b, HEADER_CLEAN): «per Tizia e Caia»; off: as given
    shown = header_clean.name(shown)
    pos = rec.get("position")
    words = side_words(str(pos or ""), str(rec.get("area") or AREA_UNKNOWN), rec.get("stands_with"))
    if not words:
        return SIDE_LINE_UNDETERMINED.format(client=shown)
    line = SIDE_LINE_UNSURE if rec.get("decided_by") == "low_confidence" else SIDE_LINE
    return line.format(client=shown, position=words)


def terzo_side(state: Optional[Dict[str, Any]]) -> str:
    """A4: a third party's two-way side («difesa» standing with who resists, «attore» with who acts), for the readers
    that need one (act_choice.side_reading); "" otherwise or with the switch off."""
    if not always() or not isinstance((state or {}).get(KEY), dict):
        return ""
    rec = state[KEY]
    if rec.get("position") != "terzo":
        return ""
    return STANDS_SIDE.get(str(rec.get("stands_with") or ""), "")


def resists_in_penal(state: Optional[Dict[str, Any]]) -> bool:
    """A4: a third party standing with the accused in a criminal case (writer_plan's order reads him as the accused's
    side); False otherwise or with the switch off."""
    return terzo_side(state) == "difesa" and (state or {}).get(KEY, {}).get("area") == AREA_PENAL


def writer_rule(state: Dict[str, Any]) -> str:
    """Part 3: NO_CLIENT_RULE for the writer when no client was found; "" otherwise."""
    if not always() or not isinstance((state or {}).get(KEY), dict):
        return ""
    return NO_CLIENT_RULE if state[KEY].get("decided_by") == "no_client" else ""
