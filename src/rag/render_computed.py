"""RENDER_COMPUTED (default false; acts with PLAN_THEN_WRITE_ENABLED): "Profili processuali e termini" is rendered from the
computed block by template, never written by the model.

v52: the procedural section was the one where the model kept rewriting what the code had already computed -- a term
DECORSO proposed as an action, the mediation said not mandatory, the parties to sue as «eventuali proprietari», the
trascrizione without its art. 2653 c.c. With the flag:

  1. render(): the section from the computed facts (fact_signals), in this order, each paragraph under its bold title:
     **Mediazione** (only when mandatory: its conclusion line, art. 5 d.lgs. 28/2010) first; **Termini** (each computed
     term with its status and article, its dates as events -- "cancello apposto nel 2016; avvocato contattato nel
     2018"); **Strumenti processuali** (each tool with its articles and "Nel caso: ..."); **Parti da convenire** (the
     PARTIES_ENFORCED line, else the parties to sue with why); **Competenza** ("Cause relative a diritti reali su
     immobili: giudice del luogo in cui si trova l'immobile (<the facts' comune>)", art. 21 c.p.c.); **Trascrizione della
     domanda giudiziale (art. 2653, n. 1, c.c.)** with the action transcribed; then the criminal profile and the heads of
     damage when computed. The parties' names capitalised. No model call; a tool or a term whose article is the other
     side's (the action gate) is not rendered.
  2. The model writes the other five sections; the rendered text reaches sections 1, 4 and 6 as read-only context
     (READ_ONLY_TITLE, READ_ONLY_RULE): not rewritten, not contradicted.
  3. The articles the action gate tags adverse (analysis["action_gate"]) leave the plan's remedies -- each issue's
     norms, the main remedies (rimedi) -- and appear only in the objections block (OBJECTIONS_TITLE, plan
     ["obiezioni_norme"]); after writing, a sentence citing one with no word of an objection or a reply is dropped.
  4. restore(): after the answer's last edits (defensive_generation), the section is the rendered text again.

Logged as case_analysis_render_computed ({blocks, chars, gated, restored}). Off, nothing changes.
"""

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import feature_flags

FLAG = "RENDER_COMPUTED"
SECTION_TITLE = "Profili processuali e termini"
READ_ONLY_TITLE = "PROFILI PROCESSUALI GIÀ REDATTI (SOLA CONSULTAZIONE)"
READ_ONLY_RULE = ("È il testo della sezione «Profili processuali e termini», ricavato dai fatti calcolati: non riscriverlo e "
                  "non contraddirlo (termini, strumenti, parti, mediazione); se serve, rinvia a quella sezione.")
OBJECTIONS_TITLE = "OBIEZIONI DELLA CONTROPARTE"
OBJECTIONS_RULE = ("Queste norme fondano azioni che spettano alla controparte, non a {party}: citale solo come argomento "
                   "della controparte, con la replica di {party}; mai tra i rimedi o le domande di {party}.")
_SEPARATE = {"competenza_territoriale": "Competenza", "trascrizione_domanda": "Trascrizione"}
_LITIS = "litisconsorzio"
RENDERED_KEY = "_rendered_section5"
TRASCRIZIONE_TITLE = "Trascrizione della domanda giudiziale (art. 2653, n. 1, c.c.)"
_COMUNE_RE = re.compile(r"\b(?:in|nel)\s+comune\s+di\s+([A-ZÀ-Ü][\w'’-]+(?:\s+[A-ZÀ-Ü][\w'’-]+)*)|\bcomune\s+di\s+"
                        r"([A-ZÀ-Ü][\w'’-]+(?:\s+[A-ZÀ-Ü][\w'’-]+)*)")


def _comune(analysis: Dict[str, Any]) -> str:
    """The comune the facts place the land in ("terreni in comune di Manciano"): the extracted facts, then the frame's."""
    import json
    signals = _signals(analysis)
    texts = [json.dumps(signals.get("facts") or {}, ensure_ascii=False)]
    texts += [str(f) for f in ((analysis or {}).get("frame") or {}).get("facts") or []]
    for text in texts:
        m = _COMUNE_RE.search(text)
        if m:
            return m.group(1) or m.group(2)
    return ""


def _transcribed_action(tool: Dict[str, Any], gated: set) -> str:
    """The action whose demand is transcribed, from the tool's computed fact; the negatoria left out when the action gate
    gives it to the other side ("azione confessoria/negatoria" -> "azione confessoria")."""
    m = next((re.search(r"\((azione [^)]+)\)", str(x)) for x in tool.get("matched") or [] if "(azione" in str(x)), None)
    action = m.group(1) if m else ""
    if "949 c.c." in gated:
        action = action.replace("confessoria/negatoria", "confessoria")
    return action


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


def _signals(analysis: Dict[str, Any]) -> Dict[str, Any]:
    return (analysis or {}).get("fact_signals") or {}


def _gated(analysis: Dict[str, Any]) -> set:
    return set((analysis or {}).get("action_gate") or {})


def _sentence(text: str) -> str:
    text = " ".join(str(text or "").split()).strip()
    return text if not text or text.endswith((".", "!", "?", "»")) else text + "."


# a dated event of a term, in a few words: "Domitilla appone un cancello chiuso a chiave" -> "cancello apposto"
_EVENT_LABELS = (
    (r"\b(cancell\w*|sbarr\w*|recinzion\w*|lucchett\w*|catena|transenn\w*|muro|paletti)\b.*|"
     r"\b(?:appon|pon|install|colloc|chiud|erig|costru)\w*\b.*?\b(cancell\w*|sbarr\w*|recinzion\w*|lucchett\w*|catena|muro)",
     lambda m: f"{(m.group(1) or m.group(2)).lower()} apposto"),
    (r"\b(?:avvocat\w*|legale)\b", lambda m: "avvocato contattato"),
    (r"\bdiffid\w*", lambda m: "diffida inviata"),
    (r"\b(?:citazion\w*|ricors\w*|domanda giudiziale)\b", lambda m: "domanda proposta"),
    (r"\bvend\w*|\bcompravendit\w*", lambda m: "vendita"),
    (r"\bconsegn\w*", lambda m: "consegna"),
    (r"\bscopr\w*|\bscopert\w*", lambda m: "scoperta"),
    (r"\bultimo uso\b", lambda m: "ultimo uso"),
)


def _event_label(what: str) -> str:
    low = " ".join(str(what or "").lower().split())
    for pattern, label in _EVENT_LABELS:
        m = re.search(pattern, low)
        if m:
            return label(m)
    return " ".join(str(what or "").split())


def _dated(term: Dict[str, Any], text: str) -> str:
    """The term's "(Domitilla appone un cancello chiuso a 2016, Leonardo si rivolge ad un avvocato 2018)" as "(cancello
    apposto nel 2016; avvocato contattato nel 2018)"; a text without both events as they are written, unchanged."""
    text = re.sub(r"\b(dall['’]ultimo uso|dall['’]ultimo esercizio|dalla consegna|dalla scoperta),\s*(\d{4})\b", r"\1 nel \2", text)
    ends = [e for e in (term.get("from"), term.get("to")) if isinstance(e, dict) and e.get("what") and e.get("date")]
    if len(ends) != 2:
        return text
    written = ", ".join(f"{e['what']} {e['date']}" for e in ends)
    return text.replace(f"({written})", "(" + "; ".join(f"{_event_label(e['what'])} nel {e['date']}" for e in ends) + ")")


def _term_line(term: Dict[str, Any]) -> str:
    """A computed term's line -- v65: "" (dropped) for a term with no article number in its reference."""
    from . import answer_invariants
    if not re.search(r"\d", str(term.get("ref") or "")):
        return ""
    text = _dated(term, str(term.get("text") or "").strip())
    if answer_invariants.enabled():
        text = answer_invariants.plain_status(text)
    ref = str(term.get("ref") or "").strip()
    if ref and not ref.lower().startswith("art"):
        ref = f"art. {ref}"
    if not ref or ref in text:
        return "- " + _sentence(text)
    return "- " + _sentence(f"{text}, {ref}" if text.rstrip().endswith(")") else f"{text} ({ref})")


_REF_LABEL_RE = re.compile(r"(\d+(?:-[a-z]+)?)\s*(?:,\s*co\.\s*\S+\s*)?(c\.\s?p\.\s?p\.|c\.\s?p\.\s?c\.|c\.\s?p\.\s?a\.|"
                           r"c\.\s?c\.|c\.\s?p\.)", re.IGNORECASE)
_LENGTH_TOKEN_RE = re.compile(r"\d+|\b(giorn|mes|ann)\w*", re.IGNORECASE)


def ref_label(ref: Any) -> str:
    """v66: «art. 585 c.p.p.» -> «585 c.p.p.» (a computed term's reference as the store keys it); "" for none."""
    from .plan_then_write import _code_key
    m = _REF_LABEL_RE.search(str(ref or ""))
    if not m:
        return ""
    code = _code_key(re.sub(r"\s+", "", m.group(2)).lower())
    return f"{m.group(1)} {code}"


def _numbers(length: str) -> set:
    """«15, 30 o 45 giorni» -> {(15, "giorni"), (30, "giorni"), (45, "giorni")}: each number with the first unit after
    it («1 anno e 6 mesi» -> {(1, "anni"), (6, "mesi")})."""
    units = {"giorn": "giorni", "mes": "mesi", "ann": "anni"}
    out, pending = set(), []
    for m in _LENGTH_TOKEN_RE.finditer(str(length or "")):
        if m.group(0).isdigit():
            pending.append(int(m.group(0)))
        else:
            out |= {(n, units[m.group(1).lower()]) for n in pending}
            pending = []
    return out


def store_term_line(term: Dict[str, Any], store: Optional[Dict[str, Dict[str, Any]]],
                    log: Optional[List[Dict[str, Any]]] = None) -> str:
    """v66: §4's line for a computed term (fact_signals) whose article the store holds terms for -- the store's term
    for its subject (procedural_facts.term_lines), never fact_signals' own number: the same numbers keep the computed
    line ("": the caller's); other numbers, the store's terms with the decorrenza flagged and no computed date; an
    ambiguous term, its sentence quoted, no number, no date. "" when the store has no term for it."""
    from . import interaction_copy as C, procedural_facts
    label = ref_label(term.get("ref"))
    facts = (store or {}).get(label)
    if not label or not facts or not procedural_facts.terms_of(facts):
        return ""
    lines, info = procedural_facts.term_lines(facts, label, str(term.get("label") or term.get("id") or ""))
    entry = {"term": term.get("id"), "article": label}
    if not info["terms"]:
        if log is not None:
            log.append({**entry, "how": "nessun termine dell'archivio per questo atto"})
        return ""
    if not info["ambiguous"] and _numbers(term.get("length")) == info["numbers"]:
        return ""
    name = C.capital(str(term.get("label") or "").strip()) or label
    line = C.fill(C.STORE_TERM_LINE, label=name, terms="; ".join(lines)) or ""
    if log is not None:
        log.append({**entry, "how": "ambiguo: frase citata" if info["ambiguous"] else "numero dell'archivio",
                    "computed": sorted(_numbers(term.get("length"))), "store": sorted(info["numbers"])})
    return f"- {line}" if line else ""


def _store_log(where: str, entries: List[Dict[str, Any]]) -> None:
    try:
        from .verbose_logger import vlog
        vlog("store_terms", {"where": where, "lines": entries})
    except Exception:           # noqa: BLE001 -- logging never fails the render
        pass


_REQUEST_WORD_RE = re.compile(r"[a-zà-ÿ]{4,}", re.IGNORECASE)


def from_request(matched: Any, request: Sequence[str]) -> bool:
    """79.19.40.44 (part 5b): a «Nel caso:» quote that is a sentence of the request (the frame's: case_frame.
    request_texts) -- one holding the other, or most of its words (70%, words of four letters or more) one request
    sentence's."""
    m = " ".join(str(matched or "").lower().split()).strip(" .;:")
    words = set(_REQUEST_WORD_RE.findall(m))
    for r in request or ():
        r_n = " ".join(str(r or "").lower().split()).strip(" .;:")
        if not r_n or not m:
            continue
        if m in r_n or r_n in m:
            return True
        own = set(_REQUEST_WORD_RE.findall(r_n))
        if words and own and len(words & own) >= 0.7 * len(words):
            return True
    return False


def _tool_line(tool: Dict[str, Any], request: Sequence[str] = ()) -> str:
    # a rubrica-based text ("Foro per le cause relative a diritti reali. (art. 21 c.p.c.).") without its inner stop
    text = _sentence(re.sub(r"\.\s+\((artt?\.)", r" (\1", str(tool.get("text") or "")))
    matched = [str(m).strip() for m in tool.get("matched") or [] if str(m).strip()]
    if request:                 # 79.19.40.44 (part 5b): the case's sentences only, never the request's
        kept = [m for m in matched if not from_request(m, request)]
        if len(kept) < len(matched):
            try:
                from .verbose_logger import vlog
                vlog("nel_caso_request_dropped", {"tool": tool.get("id"),
                                                  "dropped": [m for m in matched if m not in kept]})
            except Exception:           # noqa: BLE001 -- logging never fails the render
                pass
        matched = kept
    return text + (f" Nel caso: {'; '.join(matched).rstrip('.')}." if matched else "")


def _term_gated(term: Dict[str, Any], gated: set) -> bool:
    """A term of an action the action gate gives the other side (the negatoria's "non soggetta a prescrizione", 949 c.c.)."""
    ref = str(term.get("ref") or "")
    return any(re.search(rf"\b{re.escape(g.split(' ')[0])}\b", ref) and g.split(" ", 1)[1] in ref for g in gated)


def _tool_gated(tool: Dict[str, Any], gated: set) -> bool:
    return any(f"{r[0]} {r[1]}" in gated for r in tool.get("refs") or [] if len(r) >= 2)


_CIVIL_CODES = frozenset({"c.c.", "c.p.c."})
# v56: the heads of damage only for the injured side -- the danneggiato, the erede, the crime's victim
DAMAGED_RE = r"danneggiat|\bered[ei]\b|persona offesa|parte civile|vittim"


def civil_tools_allowed(analysis: Dict[str, Any]) -> bool:
    """v56 (v55-p1, v55-h10 §4): a tool on c.c. / c.p.c. articles only (696, 700 c.p.c.) is offered only when the case's
    main area (its first: pool_gates.gate_areas) allows the civil codes (pool_gates.AREA_CODES, POOL_GATE_AREA's); no
    known area: offered."""
    from . import pool_gates
    areas = [a for a in pool_gates.gate_areas(analysis) if a not in pool_gates.NO_CODES]
    return not areas or bool(pool_gates.AREA_CODES.get(areas[0], frozenset()) & _CIVIL_CODES)


def _civil_only(tool: Dict[str, Any]) -> bool:
    from .plan_then_write import _code_key
    codes = {_code_key(str(r[1])) for r in tool.get("refs") or [] if len(r) == 2}
    return bool(codes) and codes <= _CIVIL_CODES


def client_damaged(analysis: Dict[str, Any], party: str = "") -> bool:
    """The client is the danneggiato or the erede (DAMAGED_RE): in its name and position, or its role in the facts."""
    facts = _signals(analysis).get("facts") or {}
    roles = " ".join(str(p.get("role") or "") for p in facts.get("parties") or []
                     if isinstance(p, dict) and re.search(r"\bcliente\b", str(p.get("role") or ""), re.IGNORECASE))
    text = f"{party} {(analysis or {}).get('parte_assistita') or ''} {(analysis or {}).get('posizione') or ''} {roles}"
    return bool(re.search(DAMAGED_RE, text.lower()))


PROCEDURE_TITLE = "Procedibilità e competenza"
DEFAULT_PROCEDURE = ("d'ufficio", "tribunale")        # v58: a delitto not in topic_tables.CRIMINAL_PROCEDURE
OFFENCES_MAX = 5


def procedure_lines(found: Sequence[tuple], offences: Sequence[tuple], dated: bool,
                    facts: Optional[Dict[str, Dict[str, Any]]] = None, procedibilita: bool = True,
                    querela_term: bool = True) -> List[str]:
    """The «Procedibilità e competenza» lines: each table offence (topic_tables.CRIMINAL_PROCEDURE) found or among the
    chosen topics' delitti, with its own procedibilità and competenza; the other delitti (offences: [(number, rubrica)]),
    by default procedibili d'ufficio before the tribunale, in one line (v59: v58-h7 had five identical lines); while the
    date of the fact is unknown, what runs from it (v63: the querela's term only where querela_term -- never at the
    trial nor, v64, once a charge is stated; prescrizione always)."""
    from . import topic_tables
    table = topic_tables.CRIMINAL_PROCEDURE
    if facts is not None:
        return _fact_lines(found, offences, dated, facts, procedibilita=procedibilita, querela_term=querela_term)
    shown = list(dict.fromkeys([tuple(r) for r in found] + [(str(n), "c.p.") for n, _ in offences
                                                             if (str(n), "c.p.") in table]))
    lines = []
    for ref in shown:
        name, how, court = table[ref]
        lines.append(f"- {name[:1].upper() + name[1:]} (art. {ref[0]} {ref[1]}): "
                     + "; ".join(x for x in (f"procedibile {how}" if procedibilita else "",
                                             f"competenza: {court}" if court else "") if x) + ".")
    others = []
    for number, rubrica in [tuple(o) for o in offences][:OFFENCES_MAX]:
        if (str(number), "c.p.") in shown:
            continue
        name = " ".join(str(rubrica or "").split()).rstrip(" .") or "Delitto"
        others.append(procedural_facts_head(name[:1].upper() + name[1:], str(number)))    # 79.19.40.42 (3b)
    if others:
        lines.append(f"- {DEFAULT_LIST_JOIN.join(others)}: "
                     + ((DEFAULT_LINE_MANY if len(others) > 1 else DEFAULT_LINE_ONE).format(*DEFAULT_PROCEDURE)
                        if procedibilita else f"competenza: {DEFAULT_PROCEDURE[1]}") + ".")
    if not dated:
        querela = procedibilita and querela_term and any("querela" in table[r][1] for r in shown)
        lines.append("- Data del fatto: non nota. Da essa decorre la prescrizione del reato (art. 157 c.p.)"
                     + ("; per i reati a querela, i tre mesi per proporla (art. 124 c.p.)" if querela else "") + ".")
    return lines


def _deceased(analysis: Optional[Dict[str, Any]]) -> List[str]:
    from . import interactive_flow
    try:
        return interactive_flow.deceased(_signals(analysis).get("facts") or {},
                                         str((analysis or {}).get(interactive_flow.CASE_KEY) or ""))
    except Exception:           # noqa: BLE001 -- no list, no filter
        return []


def store_only(analysis: Optional[Dict[str, Any]]) -> bool:
    """v60d (INTERACTIVE_CASE_FIRST): the procedural section's criminal content only from the procedural store for the
    offences among the topics -- no «Profilo penale» or «Voci di danno» fired by words («morte», «lesioni»), no table
    offence, no default procedibilità."""
    return bool((analysis or {}).get("store_offences_only"))


def _fact_lines(found: Sequence[tuple], offences: Sequence[tuple], dated: bool,
                facts: Dict[str, Dict[str, Any]], table_lines: bool = True, procedibilita: bool = True,
                querela_term: bool = True) -> List[str]:
    """v60 (C): one line per offence from its procedural facts (procedural_facts: the store, else its text); the table's
    offences (CRIMINAL_PROCEDURE) found in the case without a text of their own keep the table's line; the offences with
    neither, one line «da verificare». Then the date of the fact, as before."""
    from . import interaction_copy as C, procedural_facts, topic_tables
    table = topic_tables.CRIMINAL_PROCEDURE
    names = {str(n): r for n, r in [tuple(o) for o in offences]}
    order = list(dict.fromkeys([str(n) for n, _ in [tuple(o) for o in offences]][:OFFENCES_MAX]
                               + [str(r[0]) for r in found if (str(r[0]), "c.p.") in table]))
    lines, unknown = [], []
    for number in order:
        if facts.get(number):
            lines.append(procedural_facts.line(number, names.get(number) or table.get((number, "c.p."), ("",))[0],
                                               facts[number], procedibilita=procedibilita))
        elif table_lines and (number, "c.p.") in table:
            name, how, court = table[(number, "c.p.")]
            court = procedural_facts.ASSISE if procedural_facts.assise(number, None, False) else court
            lines.append(f"- {name[:1].upper() + name[1:]} (art. {number} c.p.): "
                         + "; ".join(x for x in (f"procedibile {how}" if procedibilita else "",
                                                 f"competenza: {court}" if court else "") if x) + ".")
        else:
            name = " ".join(str(names.get(number) or "").split()).rstrip(" .") or "Delitto"
            unknown.append(procedural_facts.offence_head(name[:1].upper() + name[1:], number))  # .42 (3b)
    if unknown:
        lines.append(f"- {DEFAULT_LIST_JOIN.join(unknown)}: {C.PROCEDURE_UNKNOWN}.")
    if not dated:
        querela = procedibilita and querela_term and (any((facts.get(n) or {}).get("querela") for n in order) or
                                                      table_lines and any(
            "querela" in table[(n, "c.p.")][1] for n in order if (n, "c.p.") in table and not facts.get(n)))
        lines.append("- Data del fatto: non nota. Da essa decorre la prescrizione del reato (art. 157 c.p.)"
                     + ("; per i reati a querela, il termine per proporla" if querela else "") + ".")
    return lines


def procedural_facts_head(name: str, number: str) -> str:
    from . import procedural_facts
    return procedural_facts.offence_head(name, number)


DEFAULT_LINE_ONE = "procedibile {0}; competenza: {1}"
DEFAULT_LINE_MANY = "procedibili {0}; competenza: {1}"
DEFAULT_LIST_JOIN = "; "


def criminal_procedure(analysis: Dict[str, Any]) -> str:
    """v57 (J): in a criminal case, each offence the case's tables hold (topic_tables.offences) with its procedibilità
    and competenza; while the date of the fact is unknown, what runs from it -- the prescription (art. 157 c.p.) and,
    for an offence a querela starts, its three months (art. 124 c.p.). "" otherwise. v59 (v58-p2: truffa chosen, no
    §4, the frame's first area not penale): the chosen topics' delitti (analysis["offences"]) make it a criminal answer
    whatever the frame's areas. v60 (v59-n1: usura framed civile, the one topic 43, 45 c.p., no delitto among them): chosen
    topics all in c.p./c.p.p. (analysis["topic_refs"]) make it a criminal answer too."""
    from . import fact_signals, pool_gates, topic_tables
    from .plan_then_write import _code_key
    areas = pool_gates.gate_areas(analysis)
    offences = [tuple(o) for o in (analysis or {}).get("offences") or []]
    posture = (analysis or {}).get("posture") or {}
    if posture.get("stage") in LATE_STAGES:         # v62: after the decision, never procedibilità
        return ""
    procedibilita = not (posture.get("stage") == "primo_grado" and posture.get("querela_stated"))
    # v63: at the trial the querela's term is past; v64: so it is whenever the case states a charge (from the indagini)
    querela_term = posture.get("stage") != "primo_grado" and not (analysis or {}).get("charge_stated")
    if store_only(analysis):        # v60d: only the topics' offences, their lines from the store (no table, no default)
        if not offences:
            return ""
        facts = _signals(analysis).get("facts") or {}
        dated = any(str(e.get("date") or "").strip() and fact_signals.parse_date(str(e.get("date")))
                    and (e.get("date_stated") or re.search(fact_signals._OFFENCE + "|" + fact_signals._DAMAGE
                                                           + r"|spar|ucci|mort|fatto da cui decorr",
                                                           str(e.get("what") or "").lower()))
                    for e in facts.get("events") or [])
        stored = (analysis or {}).get("offence_facts")
        return "\n".join(_fact_lines([], offences, dated, dict(stored) if isinstance(stored, dict) else {},
                                     table_lines=False, procedibilita=procedibilita, querela_term=querela_term))
    refs = [tuple(r) for r in (analysis or {}).get("topic_refs") or [] if len(r) == 2]
    criminal = (bool(areas) and fact_signals.family(areas[0]) == "penale"
                or bool(refs) and all(_code_key(str(c)) in ("c.p.", "c.p.p.") for _, c in refs))
    if not criminal and not offences:
        return ""
    found = topic_tables.offences(analysis, areas) if criminal else []
    focus = [str(n) for n in (analysis or {}).get("procedure_focus") or []]
    if focus:                   # v63: with a charge stated, the table's offences only among the charge's and alternatives
        found = [r for r in found if str(r[0]) in focus]
    facts = _signals(analysis).get("facts") or {}
    dated = any(str(e.get("date") or "").strip() and fact_signals.parse_date(str(e.get("date")))
                and re.search(fact_signals._OFFENCE + "|" + fact_signals._DAMAGE + r"|spar|ucci|mort",
                              str(e.get("what") or "").lower()) for e in facts.get("events") or [])
    facts = (analysis or {}).get("offence_facts")
    return "\n".join(procedure_lines(found, offences, dated, dict(facts) if isinstance(facts, dict) else None,
                                      procedibilita=procedibilita, querela_term=querela_term))


# --- v62: the stage (analysis["posture"]: src/rag/posture.py) ------------------------------------------------------------
# pre_filing / indagini: today's section. primo_grado: today's (no procedibilità when the case states a querela), then
# the stage's closed list (riti alternativi, costituzione di parte civile). impugnazione / esecuzione: the stage's closed
# list alone -- never procedibilità, never «Parti da convenire». «Parti da convenire» only for civile / attore /
# pre_filing (an unknown field: as today).
LATE_STAGES = ("impugnazione", "esecuzione")
PRE_FILING_RITI = ("civile", "famiglia")      # v70 (10): the ordinary civil claim's list -- never the labour rito's
OPEN_STAGES = ("indagini", "primo_grado")     # v65: their closed list after today's blocks (by role: stage_blocks)
STAGE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                          "stage_procedure.json")
_STAGE: Dict[str, Any] = {}


def stage_list() -> Dict[str, Any]:
    """data/stage_procedure.json (read once; {} when missing or unreadable)."""
    if "data" not in _STAGE:
        import json
        try:
            with open(STAGE_FILE, encoding="utf-8") as f:
                _STAGE["data"] = json.load(f)
        except (OSError, ValueError):
            _STAGE["data"] = {}
    return _STAGE["data"]


def _stage_family(posture: Dict[str, Any]) -> str:
    """The closed list's family: «penale» for the ordinary penal rite (the giudice di pace's has its own appeal rules,
    not listed), «civile» for the civil rites."""
    rito = str((posture or {}).get("rito") or "")
    if rito == "penale":
        return "penale"
    return "civile" if rito in ("civile", "lavoro", "famiglia", "esecuzione") else ""


def _flag_on(name: str) -> bool:
    from .feature_flags import enabled
    return enabled(str(name), False)


def _article_key(label: Any) -> str:
    return re.sub(r"[\s.\-]", "", str(label or "")).lower()


def when_met(posture: Dict[str, Any], case: str) -> List[str]:
    """79.19.40.36 (3a): the titles of the stage list's blocks (the posture's family, every stage) with a «when» that
    holds -- the act's title names one of its «title_article» (posture «stage_reading» «titles»), or a sentence the case
    states (stage_title.stated: never a general or conditional one) matches one of its «stated» patterns. A block with
    a «when» is printed only when its title is listed here (stage_blocks)."""
    from . import stage_title
    titles = {_article_key(x) for x in ((posture or {}).get("stage_reading") or {}).get("titles") or []}
    stated_text: Optional[List[str]] = None
    out: List[str] = []
    for blocks in (stage_list().get(_stage_family(posture or {})) or {}).values():
        for block in blocks if isinstance(blocks, list) else []:
            when = block.get("when") if isinstance(block, dict) else None
            if not isinstance(when, dict) or block.get("title") in out:
                continue
            if titles & {_article_key(x) for x in when.get("title_article") or []}:
                out.append(block["title"])
                continue
            if when.get("stated"):
                if stated_text is None:     # sentence by sentence: an abbreviation's dot («sig.») stops no pattern
                    from . import intake
                    stated_text = [s for line in stage_title.unwrapped(stage_title.stated(case or "")[0]).split("\n")
                                   for s in intake.sentences(line)]
                if any(re.search(p, s, re.IGNORECASE) for p in when["stated"] for s in stated_text):
                    out.append(block["title"])
    return out


def stage_blocks(posture: Dict[str, Any], store: Optional[Dict[str, Dict[str, Any]]] = None, rendered: str = "",
                 rites: Optional[Sequence[Dict[str, Any]]] = None, no_lead: bool = False) -> List[Tuple[str, str]]:
    """[(title, body)] of the stage's closed list for the posture's family, stage and role: each block's lines, the
    act ({act}: the posture's entry) and a prior decision's date ({date}) filled; the term's date stated, else flagged
    «da verificare». [] for a cell the list does not hold. v66: a block naming «store» articles takes its terms and their
    decorrenza from the store (procedural_facts.term_lines, from_lines; store: {label: facts}) -- the list carries no
    number of its own; an article not read, STORE_TERM_UNREAD. v70 (10): a block whose «unless» pattern the section
    already shows (rendered: the blocks before it) is left out -- never the same tool twice. v79.10.3 (C1): a «rites»
    block is the charge's riti (rites: lawyer_method.charge_rites) -- each admitted, «da verificare sulla pena edittale»
    or precluded with why; its own lines only when no penal charge was read (rites empty). 79.19.40.28 (part 3): no_lead
    -- the line step ended with no valid lead: no «rites» block at all (render's NO_LEAD_LINE says why)."""
    from . import interaction_copy as C, procedural_facts
    posture = posture or {}
    blocks_ = (stage_list().get(_stage_family(posture)) or {}).get(str(posture.get("stage") or "")) or []
    role = str(posture.get("role") or "sconosciuto")
    act = str((posture.get("entry") or {}).get("act") or "")
    date = next((d.get("date") for d in posture.get("prior_decisions") or [] if d.get("date")
                 and d.get("outcome") != "contestazione"), "")     # v71: a charge is no decision
    out: List[Tuple[str, str]] = []
    for block in blocks_:
        roles = block.get("roles")
        if roles and role not in roles:
            continue
        if block.get("unless") and rendered and re.search(block["unless"], rendered):
            continue
        if no_lead and block.get("rites"):          # 79.19.40.28 (part 3)
            continue
        if block.get("flag") and not _flag_on(block["flag"]):     # 79.19.40.35 (part 5): a row behind its switch
            continue
        if block.get("when") and block.get("title") not in \
                ((posture.get("stage_reading") or {}).get("when_met") or []):     # 79.19.40.36 (3a): its condition
            continue
        lines = []
        store_log: List[Dict[str, Any]] = []
        for label in block.get("store") or []:          # v66: the store's terms and their decorrenza
            facts = (store or {}).get(label)
            found, info = procedural_facts.term_lines(facts, label) if facts else ([], {"ambiguous": False})
            found += procedural_facts.from_lines(facts, label) if facts else []
            lines += found or [C.fill(C.STORE_TERM_UNREAD, article=label) or ""]
            store_log.append({"article": label, "lines": len(found), "read": bool(facts),
                              "ambiguous": bool(info.get("ambiguous"))})
        if store_log:
            _store_log(f"lista chiusa: {block.get('title')}", store_log)
        if block.get("rites") and rites:            # v79.10.3 (C1): never a rito the charge's pena does not admit
            from . import lawyer_method
            lines += lawyer_method.rite_stage_lines(rites)
            _store_log(f"lista chiusa: {block.get('title')}", [{"rito": x.get("id"), "status": x.get("status"),
                                                                "why": x.get("why"), "charge": x.get("charge")}
                                                               for x in rites])
        for line in ([] if block.get("rites") and rites else block.get("lines") or []):
            if "{act}" in line:
                line = C.capital(line.replace("{act}", act) if act else line.replace("{act}: ", "").replace("{act}", ""))
            lines.append(line)
        if date and block.get("date_line"):
            lines.append(block["date_line"].format(date=date))
        elif block.get("date_flag"):
            lines.append(C.capital(block["date_flag"]) + ".")
        if lines:
            out.append((block["title"], "\n".join(f"- {x}" for x in lines) if len(lines) > 1 else lines[0]))
    return out


def store_articles(posture: Optional[Dict[str, Any]]) -> List[str]:
    """v66: the articles the posture's closed list takes its terms from (its blocks' «store», the client's role's)."""
    posture = posture or {}
    blocks_ = (stage_list().get(_stage_family(posture)) or {}).get(str(posture.get("stage") or "")) or []
    role = str(posture.get("role") or "sconosciuto")
    return list(dict.fromkeys(label for b in blocks_ if not b.get("roles") or role in b["roles"]
                              for label in b.get("store") or []))


def parties_allowed(posture: Optional[Dict[str, Any]]) -> bool:
    """«Parti da convenire» only for a civil rite's attore before filing; a field the posture does not know: as today."""
    posture = posture or {}
    if not posture:
        return True
    if posture.get("rito") not in (None, "", "sconosciuto", "civile", "lavoro", "famiglia"):
        return False
    if posture.get("role") not in (None, "", "sconosciuto", "attore"):
        return False
    return posture.get("stage") in (None, "", "sconosciuto", "pre_filing")


# v59 (v55-l4, n9: usucapione chosen, no «Mediazione»): the chosen topics' c.c. articles whose matter needs mediation
# first (art. 5, co. 1, d.lgs. 28/2010) when the facts' own reading (fact_signals.mediation) found none -- by article
MEDIATION_RANGES = (("condominio", 1117, 1139), ("diritti reali", 832, 1172), ("successioni ereditarie", 456, 768),
                    ("patti di famiglia", 768, 769), ("locazione", 1571, 1614), ("comodato", 1803, 1812),
                    ("contratti assicurativi, bancari e finanziari", 1834, 1932),
                    ("somministrazione", 1559, 1570), ("contratto d'opera", 2222, 2238),
                    ("società di persone", 2251, 2324), ("affitto di aziende", 2562, 2562))


# v60h (2): the conditions of procedibilità as closed lists, keyed by matter (data/mediation_matters.json): the
# mediazione's matters (art. 5, co. 1, d.lgs. 28/2010, formerly co. 1-bis) and the negoziazione assistita's own (art. 3
# d.l. 132/2014). With the case-first flow (store_only) the mediazione line appears only when a chosen topic's anchor or
# matched article is of a listed matter; labour disputes (rito del lavoro), torts and crimes are never in the list.
# v60q: the case's own matter instead -- its contract type and area (case_matter), never an article the parere writes.
MATTERS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                            "mediation_matters.json")
_MATTERS: List[Optional[Dict[str, Any]]] = [None]


def matters_list() -> Dict[str, Any]:
    """The data file, read once ({} when missing or unreadable: no mediazione line from it)."""
    if _MATTERS[0] is None:
        import json
        try:
            with open(MATTERS_FILE, encoding="utf-8") as fh:
                _MATTERS[0] = json.load(fh)
        except (OSError, ValueError):
            _MATTERS[0] = {}
    return _MATTERS[0]


def _in_matter(entry: Dict[str, Any], number: str, code: str) -> bool:
    from .plan_then_write import _code_key
    key = _code_key(str(code))
    if str(number) in (entry.get("numbers") or []):
        return True
    m = re.match(r"\d+", str(number))
    if m and any(lo <= int(m.group(0)) <= hi for lo, hi in (entry.get("codes") or {}).get(key) or []):
        return True
    low = " ".join(str(code).lower().split())
    return not re.fullmatch(r"c\.\s?[cp]\.(?:\s?[cpa]\.)?", key) and any(
        re.search(p, low) for p in entry.get("laws") or [])


def matter_of(ref: Sequence[str], which: str = "mediazione") -> Tuple[str, bool]:
    """(the matter of an article in the list, True when it is a "never" matter); ("", False) when in neither."""
    lists = matters_list().get(which) or {}
    number, code = str(ref[0]), str(ref[1])
    for name, entry in (lists.get("never") or {}).items():
        if isinstance(entry, dict) and _in_matter(entry, number, code):
            return name, True
    for name, entry in (lists.get("matters") or {}).items():       # an exact number first (768-bis: patti di famiglia)
        if str(number) in (entry.get("numbers") or []):
            return name, False
    for name, entry in (lists.get("matters") or {}).items():
        if _in_matter(entry, number, code):
            return name, False
    return "", False


def case_matter(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """v60q: the case's own matter in the mediazione's closed list -- from the extraction's contract types (fact_signals
    facts["contracts"]) and the case's areas (the frame's), never from an article the parere writes (the Capo-scope gate
    of topic_groups, on the procedibilità lines): each matter's "case" (data file). {"contracts", "areas", "matter", "by",
    "never"}: the first matter a contract type matches, else the first an area matches (one asking for words of the
    extraction before one that does not); "never" the never matter the areas make (rito del lavoro: the area lavoro;
    reati: every area penale)."""
    from . import fact_signals
    from .interactive_flow import _areas
    lists = matters_list().get("mediazione") or {}
    facts = _signals(analysis).get("facts") or {}
    contracts = [x for x in fact_signals._texts(facts, ("contracts",)).split("\n") if x.strip()] \
        if isinstance(facts, dict) else []
    words = fact_signals._texts(facts, ("contracts", "requests", "events")) if isinstance(facts, dict) else ""
    areas = [str(a) for a in _areas(analysis or {})]
    out = {"contracts": contracts, "areas": areas, "matter": "", "by": "", "never": "", "optional": ""}
    matters = [(name, e.get("case") or {}) for name, e in (lists.get("matters") or {}).items() if isinstance(e, dict)]
    reading = contract_reading(facts)               # v79.12.1: the contract's type decides first
    asked, word = request_matter(facts) if reading["optional"] and not reading["listed"] else ("", "")
    if reading["listed"]:
        out.update(matter=reading["listed"], by=f"contratto «{reading['type'][:80]}»")
    elif asked:                                     # review: an art. 5 matter the client's request names, beside a
        out.update(matter=asked, by=f"domanda «{word[:80]}»")          # named contract outside the list: obbligatoria
    elif reading["optional"]:                       # a named contract outside art. 5, co. 1: facoltativa -- never the
        out.update(optional=reading["optional"], by=f"contratto «{reading['type'][:80]}»")     # area, never a clause
    for name, case in matters if not (reading["listed"] or reading["optional"]) else []:     # (asked: optional too)
        hit = next((c for c in contracts if case.get("contracts") and re.search(case["contracts"], c, re.IGNORECASE)),
                   None)
        if hit:
            out.update(matter=name, by=f"contratto «{hit[:80]}»")
            break
    if not out["matter"] and not out["optional"]:
        for name, case in sorted(matters, key=lambda m: not m[1].get("words")):
            area = next((a for a in areas if a in (case.get("areas") or ())), None)
            if area and (not case.get("words") or re.search(case["words"], words, re.IGNORECASE)):
                out.update(matter=name, by=f"area «{area}»")
                break
    for name, entry in (lists.get("never") or {}).items():
        case = (entry or {}).get("case") or {}
        mine = [a for a in areas if a in (case.get("areas") or ())]
        if mine and (not case.get("all") or len(mine) == len(areas)):
            out["never"] = name
            break
    return out


def request_matter(facts: Any) -> Tuple[str, str]:
    """v79.12.1 (review): (the art. 5, co. 1 matter the client's own request names, the words) -- the first listed
    matter whose «case.request_words» (data/mediation_matters.json: the condominio's delibera, the usucapione, the
    divisione, the lesione della legittima, the errore medico) the extraction's requests hold; never the contract's
    type, parties or clauses. ("", "") when none."""
    from . import fact_signals
    text = fact_signals._texts(facts, ("requests",)) if isinstance(facts, dict) else ""
    if not text:
        return "", ""
    for name, entry in ((matters_list().get("mediazione") or {}).get("matters") or {}).items():
        pattern = ((entry or {}).get("case") or {}).get("request_words") if isinstance(entry, dict) else ""
        m = re.search(pattern, text, re.IGNORECASE) if pattern else None
        if m:
            return name, m.group(0)
    return "", ""


def contract_types_of(facts: Any) -> List[str]:
    """v79.12.1: the extraction's contract types -- each contract's «type» (a contract given as a string, the string);
    never its parties, clauses or object."""
    out = []
    for c in (facts or {}).get("contracts") or [] if isinstance(facts, dict) else []:
        value = c.get("type") if isinstance(c, dict) else c
        if str(value or "").strip():
            out.append(" ".join(str(value).split()))
    return out


def contract_reading(facts: Any) -> Dict[str, str]:
    """v79.12.1: {"listed": the art. 5, co. 1 matter a contract type is (data/mediation_matters.json «matters»: their
    «case.contracts»), "optional": else the named contract outside the list a type is («facoltativa.contracts»: appalto,
    preliminare di vendita, compravendita …), "type": the type read} -- "" each when no type is either (the old reading
    then: every string of the contracts, the areas)."""
    lists = matters_list().get("mediazione") or {}
    types = contract_types_of(facts)
    for name, entry in (lists.get("matters") or {}).items():
        pattern = ((entry or {}).get("case") or {}).get("contracts") if isinstance(entry, dict) else ""
        hit = next((t for t in types if pattern and re.search(pattern, t, re.IGNORECASE)), None)
        if hit:
            return {"listed": name, "optional": "", "type": hit}
    for name, pattern in ((lists.get("facoltativa") or {}).get("contracts") or {}).items():
        hit = next((t for t in types if pattern and re.search(pattern, t, re.IGNORECASE)), None)
        if hit:
            return {"listed": "", "optional": name, "type": hit}
    return {"listed": "", "optional": "", "type": ""}


# v79.12.1: a named contract outside art. 5, co. 1 -- the mediazione facoltativa (my draft, for the PO)
MEDIATION_OPTIONAL = ("Mediazione facoltativa ({ref}): la materia del caso ({matter}) non è tra quelle dell'art. 5, co. "
                      "1, d.lgs. 28/2010, sicché la mediazione non è condizione di procedibilità della domanda; resta una "
                      "via facoltativa per una soluzione concordata.")


def optional_mediation(matter: str, seen: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """v79.12.1: {"required": False, "optional": True, "subject", "text"} for a named contract outside the list."""
    ref = ((matters_list().get("mediazione") or {}).get("facoltativa") or {}).get("ref") or "art. 2 d.lgs. 28/2010"
    out = {"required": False, "optional": True, "subject": matter, "text": MEDIATION_OPTIONAL.format(ref=ref,
                                                                                                    matter=matter)}
    return {**out, "matters": seen} if seen is not None else out


def listed_mediation(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """{"required", "subject", "text", "matters"}: the mediazione of the case's own matter (case_matter: its contract
    type and area, the closed list); "matters" is that reading, for the log. v79.12.1: «obbligatoria» only for a matter
    of art. 5, co. 1 (the list); a named contract outside it (case_matter «optional»: appalto, preliminare di vendita)
    «facoltativa» (optional True)."""
    lists = matters_list().get("mediazione") or {}
    ref_text = lists.get("ref") or "art. 5, co. 1, d.lgs. 28/2010"
    seen = case_matter(analysis)
    if seen.get("optional") and not seen["matter"]:     # review: never beside a «never» matter (reati, rito del lavoro)
        return {"required": False, "subject": "", "text": "", "matters": seen} if seen["never"] else \
            optional_mediation(seen["optional"], seen)
    if not seen["matter"] or (seen["never"] and not seen["by"].startswith("contratto")):
        return {"required": False, "subject": "", "text": "", "matters": seen}
    return {"required": True, "subject": seen["matter"], "matters": seen,
            "text": f"Mediazione obbligatoria ({ref_text}): la materia è {seen['matter']}, il suo esperimento è "
                    "condizione di procedibilità della domanda."}


def mediation_of(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """The mediation the facts require (fact_signals.mediation), else the one the chosen topics' matter requires
    (analysis["topic_refs"]: their anchors and matched articles, interactive_flow): {"required", "subject", "text"}.
    v60h (2): with the case-first flow, only the chosen topics' matter in the closed list (listed_mediation); v60q: the
    case's own matter (case_matter)."""
    from . import fact_signals
    from .plan_then_write import _code_key
    if store_only(analysis):
        return listed_mediation(analysis)
    facts = _signals(analysis).get("facts") or {}
    reading = contract_reading(facts)               # v79.12.1: a named contract outside the list is «facoltativa»,
    if reading["optional"] and not reading["listed"]:          # whatever word or article -- review: unless the
        if case_matter(analysis)["never"]:                     # client's request names a listed matter (the facts'
            return {"required": False, "subject": "", "text": ""}    # reading, fact_signals.mediation); never beside a
        return fact_signals.mediation(facts, []) or optional_mediation(reading["optional"])    # «never» matter
    mediation = _signals(analysis).get("mediation") or {}
    if mediation.get("required"):
        return mediation
    for number, code in [tuple(r) for r in (analysis or {}).get("topic_refs") or [] if len(r) == 2]:
        m = re.match(r"\d+", str(number))
        if not m or _code_key(str(code)) != "c.c.":
            continue
        subject = next((name for name, lo, hi in MEDIATION_RANGES if lo <= int(m.group(0)) <= hi), None)
        if subject:
            return {"required": True, "subject": subject,
                    "text": f"Mediazione obbligatoria ({fact_signals.MEDIATION_REF}): la materia è {subject}, il suo "
                            "esperimento è condizione di procedibilità della domanda."}
    return mediation


# v60i (9): the labour dispute's procedural facts, a closed list (data/labour_procedure.json) for when the labour corpus
# arrives -- the lines appear, with the case-first flow, when a chosen topic's article is of the matter «rito del lavoro»
# (the mediazione list's never matter); a line with its own trigger (the dismissal's impugnazione) only when a sentence
# of the case, never the user's own message, states that fact.
LABOUR_FILE = os.path.join(os.path.dirname(MATTERS_FILE), "labour_procedure.json")
LABOUR_MATTER = "rito del lavoro"
_LABOUR: List[Optional[Dict[str, Any]]] = [None]


def labour_list() -> Dict[str, Any]:
    """The data file, read once ({} when missing or unreadable: no labour line)."""
    if _LABOUR[0] is None:
        try:
            import json
            with open(LABOUR_FILE, encoding="utf-8") as fh:
                _LABOUR[0] = json.load(fh)
        except (OSError, ValueError):
            _LABOUR[0] = {}
    return _LABOUR[0] or {}


LABOUR_FLAG = "LABOUR_BLOCK_BY_FRAME"
LABOUR_AREA = "lavoro"


def labour_by_frame() -> bool:
    """79.19.40.29 (part 1, LABOUR_BLOCK_BY_FRAME, default true)."""
    from . import feature_flags
    return feature_flags.enabled(LABOUR_FLAG, True)


def labour_case(analysis: Dict[str, Any]) -> str:
    """79.19.40.29 (part 1): how the case itself is a labour dispute -- «rito» (the rito intake read is the labour
    rito: posture.intake_family), «frame» (the case frame's areas hold «lavoro»); "" when neither says so; «unread»
    when there is neither a posture nor a frame's area (the sim's old states, the replay: as before, like
    mediation_rito)."""
    from . import posture as posture_mod
    from .interactive_flow import _areas
    posture = (analysis or {}).get("posture") or {}
    areas = [str(a).strip().lower() for a in _areas(analysis or {})]
    if not posture and not areas:
        return "unread"
    if posture_mod.intake_family(posture) == LABOUR_AREA:
        return "rito"
    if LABOUR_AREA in areas:
        return "frame"
    return ""


def labour_of(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """{"matter": a chosen topic's article of the labour matter (or ""), "lines": the closed list's lines that hold,
    "untriggered": the ids whose fact no case sentence states}. 79.19.40.29 (part 1, LABOUR_BLOCK_BY_FRAME): only when
    the case itself is a labour dispute (labour_case: the rito or the frame) -- an article in the labour range is not
    enough: {"matter": "", "lines": [], "untriggered": [], "refused": the article, "why": "case_not_labour"}."""
    from . import fact_signals
    from .interactive_flow import CASE_KEY
    refs = [tuple(r) for r in (analysis or {}).get("topic_refs") or [] if len(r) == 2]
    hit = next((f"{r[0]} {r[1]}" for r in refs if matter_of(r) == (LABOUR_MATTER, True)), "")
    if not hit:
        return {"matter": "", "lines": [], "untriggered": []}
    if labour_by_frame() and not labour_case(analysis):
        return {"matter": "", "lines": [], "untriggered": [], "refused": hit, "why": "case_not_labour"}
    sentences = fact_signals.case_sentences(str((analysis or {}).get(CASE_KEY) or ""))
    lines, untriggered = [], []
    for fact in labour_list().get("facts") or []:
        trigger = fact.get("triggers")
        if trigger and not any(re.search(trigger, x, re.IGNORECASE) for x in sentences):
            untriggered.append(fact.get("id"))
            continue
        text = " ".join(str(fact.get("text") or "").split()).rstrip(".")
        if text:
            lines.append(f"- {text} ({fact['ref']})." if fact.get("ref") else f"- {text}.")
    return {"matter": hit, "lines": lines, "untriggered": untriggered}


# v60e: the negoziazione assistita obbligatoria (art. 3 d.l. 132/2014) where its own facts say so -- a claim for damages
# from the circulation of vehicles or boats; a claim for the payment of a sum up to NEGOTIATION_MAX outside the matters of
# mandatory mediation -- rendered instead of the mediazione (an RC auto claim is no mediation matter, whatever article
# of the insurance contract a topic holds).
NEGOTIATION_REF = "art. 3 d.l. 132/2014"
NEGOTIATION_TITLE = "Negoziazione assistita"
NEGOTIATION_MAX = 50000
_CIRCULATION_RE = (r"sinistro stradale|incidente stradale|circolazion\w*|tamponament\w*|investit\w*|"
                   r"(?:sinistro|incidente|urto|scontro|collisione)[^.\n]{0,60}(?:veicol|auto|moto|natant|ciclomotor)|"
                   r"(?:veicol|auto|moto|natant|ciclomotor)\w*[^.\n]{0,60}(?:sinistro|incidente|urt|scontr|collision|tampon|invest)")
_PAYMENT_RE = r"pagament|somm[ae]|credit|corrispettiv|rimbors|restituzion|fattur|import"
_EURO_RE = re.compile(r"(?:€|euro)\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?|(\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?\s*(?:€|euro)\b",
                      re.IGNORECASE)


def _euros(text: str) -> List[float]:
    return [float((a or b).replace(".", "")) for a, b in _EURO_RE.findall(text or "")]


def _negotiation_excluded(analysis: Dict[str, Any], facts: Dict[str, Any]) -> str:
    """v60h (2): why the negoziazione's own list excludes the case ("" when it does not): a matter its list never takes
    (rito del lavoro; reati) -- v60q: the case's own (case_matter: its area), never a chosen topic's article --, a
    consumer contract (art. 3, co. 1, last period: contracts between professionals and consumers)."""
    from . import fact_signals
    lists = matters_list().get("negoziazione_assistita") or {}
    never = lists.get("never") or {}
    wanted = {e.get("matter") for e in never.values() if isinstance(e, dict) and e.get("matter")}
    mine = case_matter(analysis)["never"]
    if mine and mine in wanted:
        return mine
    if any(e.get("facts") == "consumatore" for e in never.values() if isinstance(e, dict)) \
            and fact_signals._has_role(facts, "consumatore"):
        return "contratto tra professionista e consumatore"
    return ""


def negotiation_of(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """{"required", "why", "text"}: the negoziazione assistita obbligatoria the facts call for (module note above).
    v60h (2): with the case-first flow, never for a case its own list excludes (_negotiation_excluded)."""
    from . import fact_signals
    signals = _signals(analysis)
    facts = signals.get("facts") or {}
    if store_only(analysis):
        excluded = _negotiation_excluded(analysis, facts)
        if excluded:
            return {"required": False, "why": f"esclusa: {excluded}", "text": ""}
    events = fact_signals._texts(facts, ("events", "injuries", "proceedings"))
    damages = bool(facts.get("injuries") or signals.get("damages")) or bool(
        re.search(r"dann|risarc|lesion|ferit", events + "\n" + fact_signals._texts(facts, ("requests",))))
    if re.search(_CIRCULATION_RE, events) and damages:
        return {"required": True, "why": "circolazione",
                "text": f"Negoziazione assistita obbligatoria ({NEGOTIATION_REF}): per la domanda di risarcimento del "
                        "danno da circolazione di veicoli e natanti, l'invito alla controparte a stipulare la convenzione "
                        "di negoziazione assistita è condizione di procedibilità della domanda."}
    requests = fact_signals._texts(facts, ("requests", "contracts", "money"))
    amounts = _euros(requests + "\n" + events)
    if amounts and max(amounts) <= NEGOTIATION_MAX and re.search(_PAYMENT_RE, requests) \
            and not mediation_of(analysis).get("required"):
        return {"required": True, "why": "pagamento",
                "text": f"Negoziazione assistita obbligatoria ({NEGOTIATION_REF}): per la domanda di pagamento, a "
                        "qualsiasi titolo, di somme non eccedenti 50.000 euro, l'invito alla negoziazione assistita è "
                        "condizione di procedibilità della domanda."}
    return {"required": False, "why": "", "text": ""}


# v60e: a strumento only with its triggering fact in the case's own words -- the case sentence that holds the tool's
# matter and its trigger, which is the «Nel caso» it shows; none: not rendered (never another fact as «Nel caso»)
# v60i (5): the trascrizione della domanda (art. 2653 c.c.) needs its own fact -- a domanda the article lists, stated by
# the case over an immovable or a real right on one: to vindicate ownership or another real right of enjoyment, or to
# have such a right declared (the rivendicazione; the accertamento, with the confessoria and the negatoria; an
# usucapione to be declared), or an act interrupting the usucapione of an immovable (my reading of art. 2653, n. 1 and
# the interruption of the usucapione: to be checked against the article's text) -- never the matter (a servitù case).
_IMMOVABLE = (r"fond[oi]\b|terren|immobil|\bcasa\b|appartament|edifici|villa|garage|\bbox\b|cortil|giardin|strad|"
              r"sentier|passagg|servit|particell|\blott[oi]\b|stabile|capannon|magazzin|cantin|soffitt|lastric|muro|confin|"
              r"confessori|negatori")          # the confessoria and the negatoria: real rights over immovables
_DOMANDA_2653 = (r"rivendic\w*|\bconfessori\w*|\bnegatori\w*|"
                 r"\b(?:accert\w*|dichiar\w*|riconosc\w*)[^.;]{0,60}?\b(?:propriet\w*|servit\w*|usufrutt\w*|"
                 r"usucap\w*|diritt\w* (?:reale|reali|di passaggio|di propriet|di servit|di usufrutto|d'uso|di uso|"
                 r"di abitazione|di superficie))|"
                 r"\binterr(?:omp|ott|uzion)\w*[^.;]{0,40}?\busucap\w*")
TOOL_TRIGGERS = {
    "accertamento_preventivo": (r"difett|vizi|dann|guast|crep|infiltraz|lesion|rott|allag|stato dei luoghi|prov[ae]",
                                r"ripar|ripristin|elimin|modific|alter|cambi|deperi|deterior|disperd|perd|sostitu|demol|"
                                r"smalt|rimoss|cancell|urgen|prima che"),
    "provvedimento_urgenza": (r"", r"urgen|imminent|irreparabil|aggrav|peggior|pericol|sicurezz|incolumit|sta per"),
    "trascrizione_domanda": (_IMMOVABLE, _DOMANDA_2653),
}
# the tools whose own block reads their computed «matched» (the action transcribed): the trigger is kept beside it
_KEEP_MATCHED = {"trascrizione_domanda"}


def tool_trigger(tool: Dict[str, Any], case: str) -> Optional[str]:
    """The case sentence triggering the tool (TOOL_TRIGGERS: its matter, when it has one, and its trigger); "" when
    none; None for a tool with no trigger rule. v60i (4): never a sentence of the user's own message
    (fact_signals.case_sentences)."""
    from . import fact_signals
    rule = TOOL_TRIGGERS.get(str(tool.get("id") or ""))
    if rule is None:
        return None
    matter, trigger = rule
    for sentence in fact_signals.case_sentences(case):
        low = sentence.lower()
        if re.search(trigger, low) and (not matter or re.search(matter, low)):
            return " ".join(sentence.split())[:200]
    return ""


# v60p: a term and the trascrizione line also trigger on the parere's own analysis (analysis["own_analysis"], set by the
# answer step: {"lines": the first read's hypothesis lines, "topics": [{title, text, articles}] the covered topics}) --
# a hypothesis line or a covered topic naming the institution (OWN_TERM_TRIGGERS; a term also by its article among the
# topic's) -- rendered «da verificare: il caso non dice …» with the fact that would settle it; a case sentence still
# yields the computed version. Each line's trigger logged (computed_triggers): «frase del caso», «calcolo» (a term with
# no trigger rule), «ipotesi», «argomento». A closed list, the institution's names:
OWN_TERM_TRIGGERS = {
    "possessoria": r"possessori|spogli|reintegra|manutenzione nel possesso",
    "non_uso_servitu": r"non uso|estinzion\w* (?:della |delle |per )?(?:servit|non uso)",
    "usucapione_ordinaria": r"usucap", "usucapione_abbreviata": r"usucap", "usucapione_mobili": r"usucap\w* (?:di|dei) (?:beni )?mobil",
    "prescrizione_circolazione": r"circolazione (?:dei|di) veicoli|sinistr\w* stradal",
    "prescrizione_extracontrattuale": r"fatto illecito|extracontrattual|aquilian",
    "prescrizione_ordinaria": r"inadempiment|responsabilit\w* contrattual",
    "querela": r"querel|procedibilit",
    "ricorso_tar": r"annullament\w* (?:del|dell|di)|ricorso (?:al )?t\.?a\.?r|ricorso giurisdizional",
    "ricorso_tar_appalti": r"appalt\w* pubblic|aggiudicazion",
    "nullita_giudicato": r"elusion\w* del giudicato|nullit\w* (?:per )?violazione del giudicato",
    "ottemperanza": r"ottemperanz",
    "denuncia_vizi_vendita": r"vizi (?:della cosa|del bene)|garanzia per (?:i )?vizi|redibitori|quanti minoris",
    "azione_vizi_vendita": r"vizi (?:della cosa|del bene)|garanzia per (?:i )?vizi|redibitori|quanti minoris",
    "denuncia_conformita_consumo": r"difetto di conformit|garanzia legale", "responsabilita_conformita_consumo":
        r"difetto di conformit|garanzia legale", "azione_conformita_consumo": r"difetto di conformit|garanzia legale",
    "denuncia_difformita_appalto": r"difformit|vizi dell'opera", "azione_garanzia_appalto": r"difformit|vizi dell'opera",
    "manifestazione_gravi_difetti": r"gravi difetti|rovina", "denuncia_gravi_difetti": r"gravi difetti|rovina",
    "impugnazione_penale": r"impugnazion|appello",
    "azione_confessoria": r"confessori|accertament\w* (?:della|di una) servit",
    "azione_negatoria": r"negatori",
    "azione_rivendicazione": r"rivendic",
}
# the domande of art. 2653, n. 1, c.c. as the parere names them
OWN_TRASCRIZIONE_TRIGGER = (r"rivendic|confessori|negatori|accertament\w* (?:della|del|dei|di una|di un) "
                            r"(?:propriet|servit|diritt|usufrutt)|usucap")


def _refs_of(text: str) -> List[str]:
    from . import defensive_generation as dg, topic_step
    text = str(text or "").strip()
    if text and not re.match(r"artt?\.?\s", text, re.IGNORECASE):
        text = f"art. {text}"                                     # «1158 c.c.» as the refs read it
    return [f"{n} {topic_step._code(c)}" for n, c in (dg._refs_in(text) or []) if n and c]


def own_trigger(pattern: str, refs: Sequence[str], own: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """v60p: («ipotesi» | «argomento», what names it) -- the first hypothesis line naming the institution (pattern), else
    the first covered topic naming it or holding one of its articles (refs); None."""
    if not own:
        return None
    rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    for line in own.get("lines") or []:
        if rx and rx.search(str(line or "")):
            return "ipotesi", " ".join(str(line).split())[:160]
    for t in own.get("topics") or []:
        if (rx and rx.search(str(t.get("text") or ""))) or (refs and set(refs) & set(t.get("articles") or [])):
            return "argomento", str(t.get("title") or "")
    return None


def own_term_lines(analysis: Dict[str, Any], computed: Sequence[Dict[str, Any]], log: List[Dict[str, Any]]) -> List[str]:
    """v60p: the «da verificare» lines of the terms no case sentence triggered (signals["terms_untriggered"]) that the
    parere's own analysis names (own_trigger), one per fact and institution; each logged with its trigger."""
    from . import interaction_copy as C
    own = (analysis or {}).get("own_analysis") or {}
    if not own:
        return []
    have = {str(t.get("id")) for t in computed or []}
    out, seen = [], set()
    for d in _signals(analysis).get("terms_untriggered") or []:
        tid = str(d.get("id") or "")
        pattern = OWN_TERM_TRIGGERS.get(tid)
        if not pattern or tid in have or (pattern, d.get("fact")) in seen:
            continue
        hit = own_trigger(pattern, _refs_of(d.get("ref")), own)
        if not hit:
            continue
        seen.add((pattern, d.get("fact")))
        ref = str(d.get("ref") or "").strip()
        ref = ref if not ref or ref.lower().startswith("art") else f"art. {ref}"
        label = str(d.get("label") or tid.replace("_", " ").capitalize())
        point = C.fill(C.OPEN_POINT, fact=d.get("fact"))
        if point:
            out.append(f"- {label}" + (f" ({ref})" if ref else "") + f": {point}.")
            log.append({"line": tid, "trigger": hit[0], "by": hit[1]})
    return out


def _triggered_tools(tools: List[Dict[str, Any]], analysis: Dict[str, Any],
                     dropped_tools: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """store_only: each tool with a trigger rule kept only with its case sentence, which becomes its «Nel caso». v60p:
    the dropped ones into dropped_tools, when given."""
    from .interactive_flow import CASE_KEY
    case = str((analysis or {}).get(CASE_KEY) or "")
    out, dropped = [], []
    for t in tools:
        found = tool_trigger(t, case)
        if found is None:
            out.append(t)
        elif found:
            out.append({**t, "trigger": found} if t.get("id") in _KEEP_MATCHED else {**t, "matched": [found]})
        else:
            dropped.append(t.get("id"))
            if dropped_tools is not None:
                dropped_tools.append(t)
    if dropped:
        try:
            from .verbose_logger import vlog
            vlog("interactive_tools_untriggered", {"dropped": dropped})
        except Exception:           # noqa: BLE001 -- logging never fails the render
            pass
    return out


PENAL_TERMS = ("querela",)


def penal_rito(posture: Dict[str, Any]) -> bool:
    """v75b: «Procedibilità e competenza», «Profilo penale» and the querela's term only for a penal rito intake read
    (posture.intake_family) -- never the frame's area nor a word of the case («phishing»); no posture (the replay, an
    old state), or a posture without the intake's key: as before."""
    if not posture or "intake_rito" not in posture:
        return True
    from . import posture as posture_mod
    return posture_mod.intake_family(posture) == "penale"


def rito_terms(terms: List[Dict[str, Any]], posture: Dict[str, Any]) -> List[Dict[str, Any]]:
    """v75b: the terms of the section without the penal ones (PENAL_TERMS: the querela's) unless intake read a penal
    rito -- a word of a civil case («phishing») never brings them."""
    return list(terms) if penal_rito(posture) else [t for t in terms if str(t.get("id") or "") not in PENAL_TERMS]


_THREE_MONTHS_RE = re.compile(r"^\s*(?:tre|3)\s+mesi\b", re.IGNORECASE)


def three_months(term: Any) -> bool:
    """79.19.38.2 (row 195): a querela's term as the store gives it is art. 124's three months -- or none read."""
    return not str(term or "").strip() or bool(_THREE_MONTHS_RE.match(str(term)))


def querela_terms(terms: List[Dict[str, Any]], analysis: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """5 Dec review (row 194): the terms without the querela's (PENAL_TERMS) when the store holds every offence the
    section shows (analysis["offences"], the first OFFENCES_MAX) as procedibile d'ufficio (analysis["offence_facts"]:
    no «querela») -- «querela: termine di 3 mesi …» stood over offences all printed «procedibile d'ufficio» in 11 of
    the 24 saved answers that print it. With an offence a querela starts, one the store does not hold, or none
    shown: as before. 79.19.38.2 (row 195): the line says three months (art. 124 c.p.) -- a querela offence whose term
    is another (its own, or its rule article's: twelve months for 609-bis by 609-septies, printed on its own line)
    keeps it no more; it stays for a querela offence of three months or of no term read."""
    shown = [str(tuple(o)[0]) for o in (analysis or {}).get("offences") or []][:OFFENCES_MAX]
    facts = (analysis or {}).get("offence_facts")
    if not shown or not isinstance(facts, dict) or any(not facts.get(n) or (facts[n].get("querela") and three_months(
            facts[n].get("querela_termine"))) for n in shown):
        return list(terms)
    kept = [t for t in terms if str(t.get("id") or "") not in PENAL_TERMS]
    if len(kept) < len(terms):
        try:
            from .verbose_logger import vlog
            vlog("interactive_querela_term_out", {"offences": shown, "own_term": sorted(
                n for n in shown if facts[n].get("querela"))})
        except Exception:           # noqa: BLE001 -- logging never fails the render
            pass
    return kept


def mediation_rito(posture: Dict[str, Any]) -> bool:
    """v75: the mediazione and the pre-filing list (ATP, 700) only for the rito intake read (posture.intake_family:
    civile, famiglia), never the frame's area; no posture (the sim's old states, the replay): as before."""
    if not posture:
        return True
    rito = str(posture["intake_rito"] if "intake_rito" in posture else posture.get("rito") or "")
    return rito in PRE_FILING_RITI


def blocks(analysis: Dict[str, Any], party: str = "") -> List[Tuple[str, str]]:
    """[(title, body)] of the section, in the template's order (render's docstring); a block without content is left out.
    v62: by the posture's stage (LATE_STAGES, stage_blocks, parties_allowed)."""
    from . import fact_signals
    posture = (analysis or {}).get("posture") or {}
    if posture.get("stage") in LATE_STAGES:
        late = stage_blocks(posture, (analysis or {}).get("store_terms"), rites=(analysis or {}).get("rites"),
                            no_lead=bool((analysis or {}).get(NO_LEAD_KEY)))
        if late:
            _stage_log(posture, [t for t, _ in late], "closed list")
            return late
    signals = _signals(analysis)
    gated = _gated(analysis)
    out: List[Tuple[str, str]] = []
    mediation = mediation_of(analysis) if mediation_rito(posture) else {}      # v75: the intake rito's only
    negotiation = negotiation_of(analysis) if store_only(analysis) else {}
    if negotiation.get("required"):         # v60e: instead of the mediazione
        out.append((NEGOTIATION_TITLE, _sentence(negotiation["text"])))
    elif mediation.get("required") and mediation.get("text"):
        out.append(("Mediazione", _sentence(mediation["text"])))
    elif mediation.get("optional") and mediation.get("text"):     # v79.12.1: appalto, preliminare: «facoltativa»
        out.append(("Mediazione", _sentence(mediation["text"])))
    labour = labour_of(analysis) if store_only(analysis) else {}
    if labour.get("lines"):                 # v60i (9): the labour dispute's closed list
        out.append((labour_list().get("title") or "Controversia di lavoro", "\n".join(labour["lines"])))
    terms = [t for t in signals.get("terms") or [] if t.get("text") and not _term_gated(t, gated)]
    from . import special_laws           # v65: a special law's term (the consumer code's) only with its domain signal
    terms = [t for t in terms if special_laws.term_allowed(t, (analysis or {}).get("special_signals"))]
    terms = rito_terms(terms, posture)      # v75b: the querela's term only for a penal intake rito
    terms = querela_terms(terms, analysis)  # 5 Dec review (row 194): and only with an offence a querela starts
    listed = (analysis or {}).get("listed_topics")
    if listed:              # v59 (v58-l3 §4: the usucapione with no such topic): the terms the listed topics carry
        from . import topic_step
        terms = [t for t in terms if topic_step.carries_term(t, listed)]
    triggers: List[Dict[str, Any]] = []         # v60p: which trigger produced each line
    triggers += [{"line": str(t.get("id")), "trigger": "frase del caso" if t.get("trigger") else "calcolo",
                  "by": str(t.get("trigger") or "")[:160]} for t in terms]
    store_log: List[Dict[str, Any]] = []         # v66: the store's terms, never fact_signals' own table, where it has them
    lines = [x for x in [store_term_line(t, (analysis or {}).get("store_terms"), store_log) or _term_line(t)
                         for t in terms] + own_term_lines(analysis, terms, triggers) if x]
    if store_log:
        _store_log("termini", store_log)
    if lines:
        out.append(("Termini", "\n".join(lines)))
    tools = [t for t in signals.get("tools") or [] if not _tool_gated(t, gated)]
    if not civil_tools_allowed(analysis):
        tools = [t for t in tools if not _civil_only(t)]
    untriggered_tools: List[Dict[str, Any]] = []
    if store_only(analysis):                # v60e: a strumento only with its triggering fact
        tools = _triggered_tools(tools, analysis, untriggered_tools)
    parties = ""
    try:
        parties = fact_signals.parties_line(signals, analysis)
    except Exception as exc:            # logged by the caller's step; the plain list below stands
        fact_signals._log_exception("render_computed.parties_line", exc)
    general = [t for t in tools if t.get("id") not in _SEPARATE and t.get("id") != fact_signals.CRIMINAL_TOOL
               and not (t.get("id") == _LITIS and parties)]
    if general:
        out.append(("Strumenti processuali", "\n".join(f"- {_tool_line(t, (analysis or {}).get('request_sentences') or ())}"
                                                       for t in general)))
    if not parties_allowed(posture):            # v62: civile / attore / pre_filing only
        parties = ""
    if parties:
        out.append(("Parti da convenire", _sentence(parties)))
    elif signals.get("defendants") and parties_allowed(posture):
        dead = set(_deceased(analysis))         # v60d: the deceased is never a party to sue
        names = "; ".join(f"{d['name']} ({d['why']})" if d.get("why") else str(d["name"])
                          for d in signals["defendants"] if d.get("name") and d["name"] not in dead)
        if names:
            out.append(("Parti da convenire", _sentence(f"Parti da convenire: {names}")))
    competenza = next((t for t in tools if t.get("id") == "competenza_territoriale"), None)
    if competenza:
        place = _comune(analysis)
        out.append(("Competenza", "Cause relative a diritti reali su immobili: giudice del luogo in cui si trova "
                                  "l'immobile" + (f" ({place})" if place else "") + " (art. 21 c.p.c.)."))
    trascrizione = next((t for t in tools if t.get("id") == "trascrizione_domanda"), None)
    if trascrizione:
        action = _transcribed_action(trascrizione, gated)
        out.append((TRASCRIZIONE_TITLE, f"Va trascritta la domanda giudiziale" + (f" ({action})" if action else "") + "."))
        triggers.append({"line": "trascrizione_domanda", "trigger": "frase del caso",
                         "by": str(trascrizione.get("trigger") or "")[:160]})
    else:                                   # v60p: the parere's own analysis naming a domanda of art. 2653
        line = own_trascrizione(analysis, gated, untriggered_tools, triggers)
        if line:
            out.append((TRASCRIZIONE_TITLE, line))
    criminal = next((t for t in tools if t.get("id") == fact_signals.CRIMINAL_TOOL), None)
    if criminal and not store_only(analysis) and penal_rito(posture):          # v75b: the intake rito's only
        out.append(("Profilo penale", _tool_line(criminal, (analysis or {}).get("request_sentences") or ())))
    procedure = criminal_procedure(analysis) if penal_rito(posture) else ""
    if procedure:
        out.append((PROCEDURE_TITLE, procedure))
    damages = fact_signals.damages_block(signals) if signals.get("damages") and not store_only(analysis) else ""
    if damages.strip() and client_damaged(analysis, party):         # the heads of damage are the injured side's: for an accused client, the other side's
        side = signals.get("side") or fact_signals.client_side(party or str((analysis or {}).get("parte_assistita") or ""))
        title = {"accused": "Voci di danno che la controparte può far valere", "victim": "Voci di danno"}.get(
            side, "Voci di danno da considerare")
        out.append((title, damages.strip()))
    if posture.get("stage") == "pre_filing" and mediation_rito(posture):     # v70 (10): v59's mediazione, ATP, 700;
        shown = "\n".join(f"{t}\n{b}" for t, b in out)                                 # ATP and 700, restored
        before = stage_blocks(posture, (analysis or {}).get("store_terms"), rendered=shown,
                              rites=(analysis or {}).get("rites"), no_lead=bool((analysis or {}).get(NO_LEAD_KEY)))
        out += before
        if before:
            _stage_log(posture, [t for t, _ in before], "pre-filing list after today's")
    if posture.get("stage") in OPEN_STAGES:     # v62: the trial's closed list after today's blocks; v65: the indagini's
        trial = stage_blocks(posture, (analysis or {}).get("store_terms"), rites=(analysis or {}).get("rites"),
                             no_lead=bool((analysis or {}).get(NO_LEAD_KEY)))
        out += trial
        _stage_log(posture, [t for t, _ in trial], "after today's")
    accused = accused_rites(posture, (analysis or {}).get("rites"), out)     # v79.19.37 (A): every accused's table
    if accused:
        out.append(accused)
        _stage_log(posture, [accused[0]], "the accused's rite table")
    if triggers:
        try:
            from .verbose_logger import vlog
            vlog("computed_triggers", {"lines": triggers})       # v60p: which trigger produced each line
        except Exception:           # noqa: BLE001 -- logging never fails the render
            pass
    return out


RITES_TITLE = "Riti alternativi"            # as data/stage_procedure.json's penal block
ACCUSED_ROLES = ("imputato", "indagato")
RITES_CLOSED_STAGES = ("impugnazione", "esecuzione")


def accused_rites(posture: Optional[Dict[str, Any]], rites: Optional[Sequence[Dict[str, Any]]],
                  shown: Sequence[Tuple[str, str]] = ()) -> Optional[Tuple[str, str]]:
    """v79.19.37 (A, lever 2): (RITES_TITLE, the rite table's lines) for an accused client -- a penal intake, the role
    imputato or indagato, before the appeal -- at any stage: the charge's riti as lawyer_method.rite_stage_lines gives
    them (admitted, possible, «da verificare sulla pena edittale», precluded with why); None when a block shown already
    holds them (the trial's «Riti alternativi»), for any other client, or with no rito."""
    p = posture or {}
    if not rites or not p or str(p.get("role") or "") not in ACCUSED_ROLES or \
            str(p.get("stage") or "") in RITES_CLOSED_STAGES or not penal_rito(p):
        return None
    from . import lawyer_method
    lines = lawyer_method.rite_stage_lines(rites)
    said = "\n".join(body for _, body in shown or [])
    if not lines or all(x in said for x in lines):
        return None
    return RITES_TITLE, "\n".join(f"- {x}" for x in lines) if len(lines) > 1 else lines[0]


def _stage_log(posture: Dict[str, Any], titles: Sequence[str], how: str) -> None:
    try:
        from .verbose_logger import vlog
        vlog("procedure_stage", {"rito": posture.get("rito"), "role": posture.get("role"),
                                 "stage": posture.get("stage"), "querela_stated": posture.get("querela_stated"),
                                 "blocks": list(titles), "how": how,
                                 **dict(posture.get("stage_reading") or {})})     # 79.19.40.35 (part 5)
    except Exception:           # noqa: BLE001 -- logging never fails the render
        pass


def _named(text: str, analysis: Dict[str, Any]) -> str:
    """The parties' names with their capital where the computed facts wrote them lower case ("fondo di leonardo")."""
    from . import party_names
    parties = (_signals(analysis).get("facts") or {}).get("parties") or []
    names = {str(p.get("name") or "").strip() for p in parties if isinstance(p, dict)}
    from .interactive_flow import CASE_KEY
    case = str((analysis or {}).get(CASE_KEY) or "")
    for name in sorted((n for n in names if n and n[:1].isupper() and not party_names.is_role(n, case)), key=len,
                       reverse=True):
        text = re.sub(rf"\b{re.escape(name.lower())}\b", name, text)
    return party_names.lower_roles(text, party_names.role_names(parties, case))     # v60h (9): roles are not names


def own_trascrizione(analysis: Dict[str, Any], gated: set, untriggered_tools: Sequence[Dict[str, Any]],
                     log: List[Dict[str, Any]]) -> str:
    """v60p: the trascrizione line the regime computed (a real action on an immovable) but no case sentence triggered,
    when a hypothesis line or a covered topic names a domanda of art. 2653, n. 1, c.c. (OWN_TRASCRIZIONE_TRIGGER, or
    art. 2653 among the topic's articles) -- «Da verificare: il caso non dice …» (the copy's TRASCRIZIONE_FACT); never
    a tool not computed, nor the other side's."""
    from . import interaction_copy as C
    own = (analysis or {}).get("own_analysis") or {}
    tool = next((t for t in untriggered_tools or [] if t.get("id") == "trascrizione_domanda"), None)
    if not own or tool is None or _tool_gated(tool, gated):
        return ""
    hit = own_trigger(OWN_TRASCRIZIONE_TRIGGER, ["2653 c.c."], own)
    point = C.fill(C.OPEN_POINT, fact=C.TRASCRIZIONE_FACT) if hit else ""
    if not point:
        return ""
    log.append({"line": "trascrizione_domanda", "trigger": hit[0], "by": hit[1]})
    return C.capital(point) + "."


# 79.19.40.15 (item 1): no charge confirmed, the block computed on the opinion's leading offence -- said as the
# hypothesis it is, never as the charge. 79.19.40.26 (part 2): the lawyer's wording (docs/lawyer/
# risposte_definitive_2026-12-14.docx, section 3), approved (data/copy_approved.json) -- it names no article: the block's
# offences list the lead first
HYPOTHESIS_TITLE = "Ipotesi del parere"
HYPOTHESIS_LINE = ("Nel caso non è indicata un’imputazione: pena, riti alternativi e tenuità sono valutati sull’ipotesi "
                   "di reato indicata come linea principale.")
# 79.19.40.16 (item 3): the line whenever the exposure is not a charge the case states -- by its source
HYPOTHESIS_LINE_USER = ("Il caso non indica un addebito: pena edittale, riti alternativi e particolare tenuità del fatto "
                        "(art. 131-bis c.p.) sono valutati sull'articolo che la richiesta indica, art. {article}{rubrica}, "
                        "non su un addebito contestato.")
HYPOTHESIS_LINE_CONFIRMED = ("Il caso non indica un addebito: pena edittale, riti alternativi e particolare tenuità del "
                             "fatto (art. 131-bis c.p.) sono valutati sull'ipotesi d'accusa che il parere ricostruisce "
                             "dai fatti, art. {article}{rubrica}, non su un addebito contestato.")
HYPOTHESIS_LINES = {"lead": HYPOTHESIS_LINE, "user": HYPOTHESIS_LINE_USER, "hypothesis": HYPOTHESIS_LINE_CONFIRMED}
# 79.19.40.43 (part 1): the act states a charge the frame could not read -- never «non è indicata un'imputazione» (bozza)
CHARGE_UNREAD_LINE = ("L'imputazione non è stata letta dal documento: pena edittale, riti alternativi e particolare "
                      "tenuità del fatto (art. 131-bis c.p.) sono valutati sull'ipotesi indicata come linea principale, "
                      "art. {article}{rubrica}, da verificare sull'imputazione dell'atto.")

# 79.19.40.28 (part 3, NO_LEAD_NO_EXPOSURE): the line step ended with no valid lead (interactive_flow.lead_unsettled) --
# no pena, no riti, no tenuità: one line in their place. My draft, for the lawyer (docs/copy_review.md, «bozza»)
NO_LEAD_KEY = "no_lead_exposure"
NO_LEAD_TITLE = "Pena, riti alternativi e tenuità"
NO_LEAD_LINE = ("Pena edittale, riti alternativi e particolare tenuità del fatto (art. 131-bis c.p.) dipendono dalla "
                "qualificazione giuridica del fatto.")


def no_lead_block(analysis: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """(NO_LEAD_TITLE, NO_LEAD_LINE) when the block was rendered with no valid lead (analysis[NO_LEAD_KEY]) for a penal
    rito before the appeal; else None."""
    posture = (analysis or {}).get("posture") or {}
    if not (analysis or {}).get(NO_LEAD_KEY) or not penal_rito(posture) or posture.get("stage") in LATE_STAGES:
        return None
    return NO_LEAD_TITLE, NO_LEAD_LINE


# 79.19.40.42 (part 1): an article of the verified charge the corpus does not hold -- named in the block (bozza)
CHARGE_MISSING_TITLE = "Addebito"
CHARGE_MISSING_LINE = ("L'addebito comprende {articles}, che il corpus non contiene: su {which} pena, riti alternativi e "
                       "procedibilità non sono calcolati.")


# 79.19.40.44 (part 1): an article of a text the corpus holds that could not be read, and a repealed one -- named so,
# never «che il corpus non contiene» (bozza)
CHARGE_NOT_READ_LINE = ("Non è stato possibile leggere {articles} dell'addebito, benché il corpus ne contenga il testo: "
                        "su {which} pena, riti alternativi e procedibilità non sono calcolati.")
CHARGE_ABROGATED_LINE = ("Nel testo del corpus {articles} dell'addebito {verb} abrogat{ending}: su {which} pena, riti "
                         "alternativi e procedibilità non sono calcolati.")


def charge_missing_block(analysis: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """79.19.40.42 (part 1): (CHARGE_MISSING_TITLE, the lines) for the verified charge's articles charge_fetch could not
    read, each named with its law, else None. 79.19.40.44 (part 1): analysis["charge_missing"] -- the text not in the
    corpus (CHARGE_MISSING_LINE); «charge_not_read» -- the text there, the article not read (CHARGE_NOT_READ_LINE);
    «charge_abrogated» -- repealed (CHARGE_ABROGATED_LINE)."""
    from . import corpus_laws

    def named(key: str) -> List[str]:
        return [f"art. {corpus_laws.cited_label(str(x))}" for x in (analysis or {}).get(key) or [] if x]

    def which(arts: List[str]) -> str:
        return "questo articolo" if len(arts) == 1 else "questi articoli"
    lines = []
    arts = named("charge_missing")
    if arts:
        lines.append(CHARGE_MISSING_LINE.format(articles=", ".join(arts), which=which(arts)))
    arts = named("charge_not_read")
    if arts:
        lines.append(CHARGE_NOT_READ_LINE.format(articles=", ".join(arts), which=which(arts)))
    arts = named("charge_abrogated")
    if arts:
        lines.append(CHARGE_ABROGATED_LINE.format(articles=", ".join(arts), which=which(arts),
                                                  verb="risulta" if len(arts) == 1 else "risultano",
                                                  ending="o" if len(arts) == 1 else "i"))
    if not lines:
        return None
    return CHARGE_MISSING_TITLE, " ".join(lines)


def hypothesis_block(analysis: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """(HYPOTHESIS_TITLE, its line) when the block was computed on an exposure that is no stated charge
    (analysis["hypothesis_lead"] {article, rubrica, source}: the step's lead, the user's article, a confirmed
    hypothesis -- HYPOTHESIS_LINES by source), else None."""
    lead = (analysis or {}).get("hypothesis_lead") or {}
    if not lead.get("article") or (analysis or {}).get("frame_charged"):    # .42 (part 1): a verified charge is stated
        return None
    rubrica = str(lead.get("rubrica") or "").strip().rstrip(".")
    line = HYPOTHESIS_LINES.get(str(lead.get("source") or "lead"), HYPOTHESIS_LINE)
    if (analysis or {}).get("charge_unread"):       # 79.19.40.43 (part 1): the act's charge was not read
        line = CHARGE_UNREAD_LINE
    return HYPOTHESIS_TITLE, line.format(article=lead["article"], rubrica=f" ({rubrica})" if rubrica else "")


def render(analysis: Dict[str, Any], party: str = "") -> str:
    """The section's text, each block a paragraph under its bold title; "" with nothing computed. party: the client's
    name and position (the plan's), for the side of the heads of damage. 79.19.40.15 (item 1): computed on the
    opinion's hypothesis, its line first (hypothesis_block)."""
    found = list(blocks(analysis, party))
    lead = hypothesis_block(analysis)
    if found and lead:
        found = [lead] + found
    unled = no_lead_block(analysis)         # 79.19.40.28 (part 3): no valid lead -- the line in place of the exposure
    if unled and not (analysis or {}).get("frame_charged"):     # 79.19.40.42 (part 1): never with a verified charge
        found = [unled] + found
    missing = charge_missing_block(analysis)        # 79.19.40.42 (part 1): the charge's articles the corpus lacks
    if missing:
        found = [missing] + found
    from . import established                       # 79.19.40.46 (part 3c, LINE_BY_ELEMENTS): the qualification first
    qualified = established.qualification_block(analysis) if established.line_by_elements() else None
    if qualified:
        found = [qualified] + found
    return _named("\n\n".join(f"**{title}**\n\n{body}" if title else body for title, body in found), analysis)


def read_only_block(rendered: str, title: str = "") -> str:
    """title (v60f): the section's name in the answer it goes to, when it is not «Profili processuali e termini»."""
    rule = READ_ONLY_RULE.replace("«Profili processuali e termini»", f"«{title}»") if title else READ_ONLY_RULE
    return f"{READ_ONLY_TITLE}:\n{rendered}\n{rule}" if rendered.strip() else ""


# --- the action gate's articles: out of the remedies, into the objections -------------------------------------------

def move_gated(plan: Dict[str, Any], analysis: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """(plan, moved): each article the action gate tags adverse out of every issue's norms and out of the main remedies,
    listed in plan["obiezioni_norme"] [{article, reason, issue}]; an issue left with no norm keeps its argument."""
    gate = (analysis or {}).get("action_gate") or {}
    if not gate or not plan:
        return plan, []
    moved: List[Dict[str, str]] = []
    issues = []
    for q in plan.get("questioni") or []:
        out = [r for r in q.get("norme") or [] if f"{r[0]} {r[1]}" in gate]
        for r in out:
            moved.append({"article": f"{r[0]} {r[1]}", "reason": gate[f"{r[0]} {r[1]}"], "issue": q.get("titolo") or ""})
        issues.append({**q, "norme": [r for r in q.get("norme") or [] if f"{r[0]} {r[1]}" not in gate]} if out else q)
    plan = {**plan, "questioni": issues}
    remedies = plan.get("rimedi") or {}
    if remedies.get("article"):
        number = re.sub(r"^art\.\s*", "", remedies["article"]).split(" ")[0]
        hit = next((k for k in gate if k.split(" ")[0] == number), None)
        if hit:
            plan = {k: v for k, v in plan.items() if k != "rimedi"}
            if not any(m["article"] == hit for m in moved):
                moved.append({"article": hit, "reason": gate[hit], "issue": "rimedi"})
    if moved:
        objections = list(plan.get("obiezioni_norme") or [])
        have = {o["article"] for o in objections}
        objections += [m for m in moved if m["article"] not in have and not have.add(m["article"])]
        plan = {**plan, "obiezioni_norme": objections,
                "norme_contrarie": list(dict.fromkeys(list(plan.get("norme_contrarie") or [])
                                                      + [o["article"] for o in objections]))}
    return plan, moved


_ROLE_WORDS = {"resists_servitude": "contesta una servitù altrui", "claims_ownership": "rivendica la proprietà",
               "claims_servitude": "vanta una servitù", "possessor": "possiede il bene",
               "landlocked_owner": "è proprietario del fondo intercluso"}


def _italian(reason: str) -> str:
    """The action gate's reason in the writer's words: "spetta a chi resists_servitude o ..." -> "spetta a chi contesta
    una servitù altrui o ..."."""
    return re.sub(r"\b(" + "|".join(_ROLE_WORDS) + r")\b", lambda m: _ROLE_WORDS[m.group(1)], str(reason or ""))


def objections_block(plan: Dict[str, Any]) -> str:
    items = plan.get("obiezioni_norme") or []
    if not items:
        return ""
    from .plan_then_write import _code_key
    party = plan.get("parte_assistita") or "la parte assistita"
    lines = []
    for o in items:
        number, _, code = o["article"].partition(" ")
        lines.append(f"- art. {number} {_code_key(code)}: {_italian(o['reason'])}")
    return f"{OBJECTIONS_TITLE}:\n" + "\n".join(lines) + "\n" + OBJECTIONS_RULE.format(party=party)


_OBJECTION_WORDS_RE = re.compile(r"controparte|obiezion|obiett|eccepi|potrebbe(?:ro)?\s+(?:invocare|sostenere|richiamare|"
                                 r"agire|opporre)|replica|tesi avversaria|contrari", re.IGNORECASE)


def gated_as_support(title: str, text: str, plan: Dict[str, Any],
                     documents: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """(text, log): each sentence citing an objections-block article with no word of an objection or a reply dropped."""
    from .plan_then_write import _citations, _drop_spans, _same_ref, _sentence_spans
    refs = [tuple(o["article"].split(" ", 1)) for o in plan.get("obiezioni_norme") or []]
    if not refs:
        return text, []
    spans, log = [], []
    for s, e in _sentence_spans(text):
        sentence = text[s:e]
        cited = [ref for _, _, rs in _citations(sentence, documents or []) for ref in rs]
        hit = next((f"{r[0]} {r[1]}" for r in refs if any(_same_ref(r, c) for c in cited)), None)
        if hit and not _OBJECTION_WORDS_RE.search(sentence):
            spans.append((s, e))
            log.append({"section": title, "kind": "adverse_article_as_support", "article": hit,
                        "how": "sentence dropped", "sentence": " ".join(sentence.split())[:300]})
    return (_drop_spans(text, spans) or text, log) if spans else (text, [])


# --- the answer: the rendered section back after the last edits ------------------------------------------------------

def _section_bounds(draft: str, title: str = SECTION_TITLE) -> Optional[Tuple[int, int]]:
    """(start of its text, end) of the section titled `title` in a planned answer ("**5. Profili ...**")."""
    # 79.19.40.16 (item 5b): the opinion's section may print with no number (opinion_writer.next_section_number)
    head = re.search(rf"(?m)^\*\*(?:\d+\.\s*)?{re.escape(title)}\*\*[ \t]*\n", draft or "")
    if not head:
        return None
    nxt = re.search(r"(?m)^\*\*\d+\.\s*[^*\n]+\*\*[ \t]*$", draft[head.end():])
    end = head.end() + nxt.start() if nxt else len(draft)
    return head.end(), end


def restore(draft: str, analysis: Dict[str, Any]) -> Tuple[str, bool]:
    """(draft, changed): the section's text the rendered one again, when an edit after writing changed it."""
    rendered = (analysis or {}).get(RENDERED_KEY)
    bounds = _section_bounds(draft) if rendered else None
    if not bounds:
        return draft, False
    s, e = bounds
    if draft[s:e].strip() == rendered.strip():
        return draft, False
    tail = "\n\n" if e < len(draft) else ""
    return draft[:s] + "\n" + rendered.strip() + tail + draft[e:].lstrip("\n"), True
