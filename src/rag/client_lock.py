"""79.19.40.73 (B, CLIENT_LOCK, default off): one client, one side, from the first reading to the writer.

r0871 (k2): the frame called Banca Alfa the client; a later facts extraction listed it as «controparte» and added
«l'istituto di credito» -- the request's own description of the same bank -- as a separate client party, and the
blueprint's role reading and the conversation's side then named the description as the client.

Established (established): CLIENT_LINE passed (client_line.check: the frame's client shown by the case, «caso», or
named by the lawyer, «avvocato» -- the check run here when not yet run: code only, no call), or the lawyer answered
the client question (state «answered» «parte_assistita»). The lock (state[KEY]): the client's name, how it was
established, and its side -- the frame's verified «ruolo» when the check passed on the case, else the posture's first
settled role after it (never «sconosciuto» / «neutro»); a lawyer's later answer replaces the lock (logged «relocked»).

Enforced (enforce), at each step that reads the client after it is established -- interactive_flow._answer_prepare
before settle_client and after the posture is settled, and _answer_finish before the writer:
  - the facts extraction's parties (analysis «fact_signals» «facts» «parties»): the client's party gets «cliente» and
    loses «controparte»; another party tagged «cliente» is merged into the client when it is a description (no name
    written with a capital: client_line._proper -- «l'istituto di credito»), so it is no party of its own, or loses
    «cliente» when it is a named party; no party for the client and a description tagged «cliente»: the description
    renamed to the client. «client_side» the client with its role;
  - the analysis' «parte_assistita» and state «client»: the client;
  - the blueprint's settled role (state «role_settled»): its «client» the locked name (the description kept as
    «client_described»), its «role» the locked side;
  - the posture's «role» (state «posture»): the locked side.
A disagreeing value is logged and overridden, never applied. Logged «client_lock» {where, nome, ruolo, how,
overrides [{field, was, now}], merged [description]} when something changed or was locked. Off: nothing read.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "CLIENT_LOCK"
KEY = "client_lock"
EVENT = "client_lock"
CLIENT_ROLE = "cliente"
OPPOSING_ROLES = ("controparte",)
NO_SIDE = ("", "sconosciuto", "neutro")
HOW_CASE, HOW_LAWYER = "caso", "avvocato"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("client_lock: not logged", exc_info=True)


def _side(raw: Any) -> str:
    """A role in the posture's words («persona offesa» -> «persona_offesa»); "" for none / unknown."""
    side = "_".join(str(raw or "").strip().lower().split())
    return "" if side in NO_SIDE else side


def _same(a: Any, b: Any) -> bool:
    from . import case_frame
    fa, fb = " ".join(str(a or "").lower().split()), " ".join(str(b or "").lower().split())
    return bool(fa and fb) and (fa == fb or case_frame.same_party(a, b))


def established(state: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """{nome, how, ruolo} of the established client, None when none is."""
    from . import client_line
    if client_line.enabled():
        rec = state.get(client_line.KEY) if isinstance(state.get(client_line.KEY), dict) else None
        if rec is None:
            try:
                rec = client_line.check(state)
            except Exception:       # noqa: BLE001 -- not checked: not established by the case
                rec = {}
        if rec.get("passed") and str(rec.get("nome") or "").strip():
            how = HOW_LAWYER if rec.get("how") == HOW_LAWYER else HOW_CASE
            return {"nome": str(rec["nome"]).strip(), "how": how,
                    "ruolo": "" if how == HOW_LAWYER else _side(rec.get("ruolo"))}
    answered = str((state.get("answered") or {}).get("parte_assistita") or "").strip()
    if answered:
        return {"nome": answered, "how": HOW_LAWYER, "ruolo": ""}
    return None


def lock(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The lock (state[KEY]), made or brought up to date; None with the switch off or no client established."""
    if not enabled() or not isinstance(state, dict):
        return None
    est = established(state)
    if est is None:
        return None
    held = state.get(KEY) if isinstance(state.get(KEY), dict) else None
    if held and _same(held.get("nome"), est["nome"]):
        if not held.get("ruolo") and est.get("ruolo"):
            held["ruolo"] = est["ruolo"]
        return held
    new = {"nome": est["nome"], "how": est["how"], "ruolo": est["ruolo"], "aliases": []}
    if held:
        _log({"step": "relocked", "was": held.get("nome"), "now": new["nome"], "how": new["how"]})
    state[KEY] = new
    return new


def _roles(p: Dict[str, Any]) -> List[str]:
    return [x.strip() for x in str(p.get("role") or "").split(",") if x.strip()]


def _facts_of(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    a = state.get("analysis")
    sig = a.get("fact_signals") if isinstance(a, dict) else None
    facts = sig.get("facts") if isinstance(sig, dict) else None
    return facts if isinstance(facts, dict) else None


def _parties(facts: Dict[str, Any], held: Dict[str, Any], overrides: List[Dict[str, Any]],
             merged: List[str]) -> None:
    from . import client_line
    nome = held["nome"]
    parties = [p for p in facts.get("parties") or [] if isinstance(p, dict)]
    if not parties:
        return
    mine = next((p for p in parties if _same(p.get("name"), nome)), None)
    out: List[Dict[str, Any]] = []
    for p in parties:
        roles = _roles(p)
        name = str(p.get("name") or "")
        if p is mine:
            now = [CLIENT_ROLE] + [r for r in roles if r != CLIENT_ROLE and r not in OPPOSING_ROLES]
            if now != roles:
                overrides.append({"field": "parti", "party": name, "was": ", ".join(roles), "now": ", ".join(now)})
                p = {**p, "role": ", ".join(now)}
            out.append(p)
            continue
        if CLIENT_ROLE not in roles:
            out.append(p)
            continue
        if not client_line._proper(name):           # a description of the client: merged into it
            if mine is None:                        # the client has no party of its own: the description is it
                mine = {**p, "name": nome}
                overrides.append({"field": "parti", "party": name, "was": name, "now": nome})
                out.append(mine)
            merged.append(name)
            if name not in held["aliases"]:
                held["aliases"].append(name)
            continue
        now = [r for r in roles if r != CLIENT_ROLE]
        overrides.append({"field": "parti", "party": name, "was": ", ".join(roles), "now": ", ".join(now)})
        out.append({**p, "role": ", ".join(now)})
    facts["parties"] = out
    role = next((str(p.get("role") or "") for p in out if _same(p.get("name"), nome)), "") or CLIENT_ROLE
    side = f"{nome} ({role})"
    if str(facts.get("client_side") or "") and not _same(str(facts.get("client_side") or "").split(" (")[0], nome):
        overrides.append({"field": "client_side", "was": facts.get("client_side"), "now": side})
        facts["client_side"] = side


def enforce(state: Dict[str, Any], where: str, extra: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
    """The lock applied to every place that holds the client and its side (see the module's doc); the lock, or None.
    extra: the step's own copies of the analysis (interactive_flow._answer_prepare works on a deep copy)."""
    held = lock(state)
    if held is None:
        return None
    nome = held["nome"]
    overrides: List[Dict[str, Any]] = []
    merged: List[str] = []
    seen: List[int] = []
    for a in [state.get("analysis")] + list(extra or ()):
        if not isinstance(a, dict) or id(a) in seen:
            continue
        seen.append(id(a))
        facts = _facts_of({"analysis": a})
        if facts is not None:
            _parties(facts, held, overrides, merged)
        if str(a.get("parte_assistita") or "") and not _same(a.get("parte_assistita"), nome):
            overrides.append({"field": "parte_assistita", "was": a.get("parte_assistita"), "now": nome})
            a["parte_assistita"] = nome
    merged = list(dict.fromkeys(merged))
    cl = state.get("client")
    if isinstance(cl, dict) and str(cl.get("name") or "") and not _same(cl.get("name"), nome):
        overrides.append({"field": "client", "was": cl.get("name"), "now": nome})
        state["client"] = {**cl, "name": nome}
    posture = state.get("posture") if isinstance(state.get("posture"), dict) else None
    if not held.get("ruolo") and posture is not None and _side(posture.get("role")):
        held["ruolo"] = _side(posture.get("role"))
    side = held.get("ruolo") or ""
    rs = state.get("role_settled") if isinstance(state.get("role_settled"), dict) else None
    if rs is not None:
        if str(rs.get("client") or "") and not _same(rs.get("client"), nome):
            overrides.append({"field": "role_settled.client", "was": rs.get("client"), "now": nome})
            rs["client_described"] = rs.get("client")
            rs["client"] = nome
            if rs["client_described"] not in held["aliases"]:
                held["aliases"].append(rs["client_described"])
        if side and str(rs.get("role") or "") and _side(rs.get("role")) != side:
            overrides.append({"field": "role_settled.role", "was": rs.get("role"), "now": side})
            rs["role"] = side
    if side and posture is not None and _side(posture.get("role")) and _side(posture.get("role")) != side:
        overrides.append({"field": "posture.role", "was": posture.get("role"), "now": side})
        posture["role"] = side
    first = not held.get("logged")
    if overrides or merged or first:
        held["logged"] = True
        _log({"where": where, "nome": nome, "ruolo": side, "how": held.get("how"), "overrides": overrides,
              "merged": merged})
    held.setdefault("overridden", []).extend({**o, "where": where} for o in overrides)
    return held


def side(state: Optional[Dict[str, Any]]) -> str:
    """The locked side ("" with none)."""
    held = (state or {}).get(KEY) if enabled() and isinstance((state or {}).get(KEY), dict) else None
    return str((held or {}).get("ruolo") or "")


def client(state: Optional[Dict[str, Any]], proposed: str, where: str) -> str:
    """The client a step settles: the locked one when locked (a different one proposed logged); proposed otherwise."""
    held = lock(state) if isinstance(state, dict) else None
    if held is None:
        return proposed
    if proposed and not _same(proposed, held["nome"]):
        _log({"where": where, "nome": held["nome"], "overrides": [{"field": "client", "was": proposed,
                                                                    "now": held["nome"]}], "merged": []})
        held.setdefault("overridden", []).append({"field": "client", "was": proposed, "now": held["nome"],
                                                  "where": where})
    return held["nome"]
