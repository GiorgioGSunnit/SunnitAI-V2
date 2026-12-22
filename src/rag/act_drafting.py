"""79.19.40.37 (REQUEST_TYPES, step 3): an act from a narrated case or a document.

3.1 The analysis runs first -- case-first, to the line, the notes and the rulings, exactly as for an opinion
    (interactive_flow.single_shot with the «atto» form: _write_answer keeps its material and writes no opinion).
3.2 The brief (brief): built by rule from what the analysis holds -- the parties and their roles, the authority and the
    stage, the facts in order by sentence id, the line and the subordinate lines with their norms, the grounds (each
    with its norm, the facts it rests on and the rulings handed over for it: estremi only, the rulings the check kept),
    the requests, the terms from the computed block. Nothing the analysis did not produce. Logged «act_brief»
    {sections, tokens}.
3.3 Which act (choose): named in the request (the blueprint's act reading), else data/act_by_stage.json (supplied,
    rows «bozza»): a row matches on rito, role and stage and, with «when_any», on one of its expressions in a sentence
    of the case that states a fact (79.19.40.35's general-or-conditional rule: stage_title.stated). Exactly one act:
    that act, and the answer says at its top which and why (the row's why). None or several: no act written; the
    premise, the candidates with their why, and one question. The model never proposes an act. Logged «act_choice»
    {source «named» / «table» / «asked_user», rows_matched, acts}.
3.4 The act as text (write_act): data/act_skeleton.json's sections («bozza»), written from the brief -- one writer
    call for the whole act, or one per section when the whole prompt is above SPLIT_TOKENS or the whole act's reply was
    cut at the writer's cap (finish_reason «length»; never a raised limit: the reply's cap is the writer's own,
    WRITER_MAX_TOKENS; a section's own cut closed at its last complete sentence). The opinion's checks (opinion_writer.checks: the removals, and
    UNSOURCED_CASELAW when on) applied to the act's text as to an opinion.
3.5 The answer (compose): the act chosen and why (from the table) or as named, a premise of a few lines (the line and
    its basis; with also [istituti], the institutes in short), then the act.

Every printed line and instruction below is a draft («bozza», docs/copy_review.md).
"""
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import suffixes_full as _suffixes_full

logger = logging.getLogger(__name__)

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
# 79.19.40.41 (part 1, ACT_DRAFTING, default false): the act drafted from a narrated case, separable from REQUEST_TYPES
# (the blueprint: sorting, client, role, stage, the opinion and institutes forms). Off, with REQUEST_TYPES on: a request
# sorted «atto» with a case is answered with the opinion, closing with a short section naming the act that fits
# (named_section) and one line saying the drafting is not active yet; no template, no variants, no act_pending; an
# opinion with also [atto] names the act the same way and offers no drafting. Logged «act_drafting» {on, asked,
# act_named, table_rows}.
ACT_FLAG = "ACT_DRAFTING"
ACT_EVENT = "act_drafting"
TABLE_FILE = os.path.join(_DATA, "act_by_stage.json")
SKELETON_FILE = os.path.join(_DATA, "act_skeleton.json")
SOURCE_NAMED, SOURCE_TABLE, SOURCE_ASKED = "named", "table", "asked_user"
SOURCE_STAGE = "stage_table"       # 79.19.40.52 (part 2, ACT_CHOOSE_BY_STAGE): data/act_choice.json's row
SPLIT_TOKENS = 6000         # the whole act's prompt above it: one writer call per section
TERM_RE = re.compile(r"\b(?:termin\w*|entro|giorni|decadenz\w*|scadenz\w*|prescrizion\w*)\b", re.IGNORECASE)

# --- printed lines and instructions («bozza») ------------------------------------------------------------------------
PREMISE_HEAD = "Premessa"
PREMISE_LINE = "Linea scelta: {tesi} ({norma})."
PREMISE_LINE_BARE = "Linea scelta: {norma}."
PREMISE_NO_LINE = "L'analisi non ha verificato una linea: l'atto si fonda sulle norme che il caso solleva."
PREMISE_BASIS = "Si fonda sui fatti {fatti} e sulle norme {norme}."
PREMISE_SUBORDINATE = "In via subordinata: {norme}."
PREMISE_ISTITUTI = "Istituti in breve: {istituti}."
ACT_FROM_TABLE = "Atto redatto: {name} ({article}). Perché: {why}"
ACT_FROM_REQUEST = "Atto redatto: {name}, come richiesto."
ASK_SEVERAL = "Dal caso risultano più atti possibili; dimmi quale vuoi che rediga:"
ASK_NONE = ("Dal caso non risulta quale atto redigere: dimmi quale atto vuoi (il suo nome, ad esempio come lo "
            "indicheresti nella richiesta).")
CANDIDATE_LINE = "- {name} ({article}): {why}"
NO_TEMPLATE_LINE = "Atto redatto senza un modello del catalogo."
GROUNDS_HEADING = "Motivi in diritto"
ACT_SYSTEM = (
    "Sei un avvocato italiano. Redigi l'atto «{act}» dalla scheda che ti è data: è l'unica fonte. Scrivi le sezioni "
    "nell'ordine e con questi titoli, ciascuno su una riga propria preceduto da «## »:\n{sections}\n"
    "Regole:\n"
    "- usa solo i fatti della scheda; non aggiungere fatti, date, importi o nomi che la scheda non riporta;\n"
    "- cita solo le norme della scheda e, per ciascun motivo, solo le pronunce che la scheda gli assegna, con i loro "
    "estremi esatti; nessun'altra pronuncia;\n"
    "- un dato che la scheda non dà (il numero del procedimento, il difensore, il luogo, la data) è [DA COMPILARE];\n"
    "- scrivi testo d'atto vero, non uno schema; nessuna nota o spiegazione fuori dall'atto;\n"
    "- i motivi sono prosa: la norma, l'argomento sui fatti, la pronuncia quando c'è; non scrivere le etichette della "
    "scheda («Fatti:», «Pronunce:», «Norma:», «Tesi:») né un campo vuoto o un segnaposto come [NESSUNO].")
SECTION_SYSTEM = (
    "Sei un avvocato italiano. Stai redigendo l'atto «{act}» dalla scheda che ti è data, una sezione alla volta. "
    "Scrivi SOLO la sezione «{title}»: {holds}. Comincia con la riga «## {title}».\n"
    "Regole:\n"
    "- usa solo i fatti della scheda; non aggiungere fatti, date, importi o nomi che la scheda non riporta;\n"
    "- cita solo le norme della scheda e solo le pronunce che la scheda assegna a un motivo, con i loro estremi esatti;\n"
    "- un dato che la scheda non dà è [DA COMPILARE];\n"
    "- nessuna nota o spiegazione fuori dalla sezione;\n"
    "- i motivi sono prosa: la norma, l'argomento sui fatti, la pronuncia quando c'è; non scrivere le etichette della "
    "scheda («Fatti:», «Pronunce:», «Norma:», «Tesi:») né un campo vuoto o un segnaposto come [NESSUNO].")
# 79.19.40.39.1 (part 4c): the re-ask of a draft that argues the prosecution's qualification as its own line («bozza»)
DEFENCE_REASK = ("\n\nAttenzione: l'atto è scritto per la difesa. La linea scelta e ogni motivo sono quelli della difesa; "
                 "la qualificazione dell'accusa ({addebito}) è l'addebito da contrastare, mai la linea dell'atto né un "
                 "motivo da sostenere.")
CHARGE_LINE = "Addebito da contrastare: {norma}"          # 79.19.40.39.1 (part 4c), the brief's line («bozza»)
DELIVERED_LINE = "Altre norme applicabili al caso (giudizio di applicabilità): {norme}"     # part 4a («bozza»)
# 79.19.40.41 (part 1): the act named, not drafted («bozza»)
NAMED_HEAD = "**Atto adatto al caso**"
NAMED_FROM_REQUEST = "{name}, come indicato nella richiesta."
NAMED_FROM_TABLE = "{name} ({article}): {why}"
NAMED_FROM_TABLE_BARE = "{name}: {why}"
NAMED_SEVERAL = "Atti possibili, secondo la fase e la posizione: {names}."
NOT_ACTIVE = "La redazione dell'atto a partire dal caso non è ancora attiva."
# 79.19.40.40 (part 3d): the premise of an act for a client on the defence side («bozza») -- the charge to contest, then
# the defence's first ground; with none, no act
PREMISE_DEFENCE = "Linea della difesa: {tesi} ({norma})."
PREMISE_DEFENCE_BARE = "Linea della difesa: {norma}."
PREMISE_DEFENCE_THESIS = "Linea della difesa: {tesi}."     # 79.19.40.41 (part 2e): the user's line, no article («bozza»)
PREMISE_NO_DEFENCE = ("L'analisi non ha individuato un motivo della difesa: l'atto non viene redatto. Indica la linea "
                      "difensiva che vuoi sostenere e lo redigo su quella.")


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("act_drafting: %s unreadable: %s", path, exc)
        return {}


def table() -> Dict[str, Any]:
    return _load(TABLE_FILE)


def skeleton() -> Dict[str, Any]:
    return _load(SKELETON_FILE)


def drafting_on() -> bool:
    """79.19.40.41 (part 1): ACT_DRAFTING -- the act drafted from a narrated case (with REQUEST_TYPES on)."""
    from .feature_flags import enabled
    return enabled(ACT_FLAG, False)


def _vlog(event: str, data: Dict[str, Any]) -> None:
    from .verbose_logger import vlog
    vlog(event, data)


def _tokens(text: str) -> int:
    from . import opinion_writer
    return opinion_writer.estimate_tokens(text or "")


def _same(a: Any, b: Any) -> bool:
    from . import opinion_writer
    try:
        return opinion_writer._key(str(a)) == opinion_writer._key(str(b))
    except Exception:           # noqa: BLE001
        return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


# --- 3.2 the brief -----------------------------------------------------------------------------------------------------

def _stated_sentences(case: str) -> List[str]:
    """The case's sentences that state a fact: 79.19.40.35's general-or-conditional ones left out (stage_title.stated)."""
    from . import intake, stage_title
    kept, _removed = stage_title.stated(case or "")
    return [s for line in (kept or "").split("\n") for s in intake.sentences(line)]


def _authority(case: str) -> str:
    from . import intake
    for s in _stated_sentences(case):
        m = intake._COURT_RE.search(s)
        if m:
            return " ".join(m.group(0).split())
    return ""


def _parties(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import interactive_flow as flow
    try:
        facts = flow._facts(flow._restored_analysis(state.get("analysis") or {}))
    except Exception:           # noqa: BLE001
        facts = {}
    client = str((state.get("answered") or {}).get("parte_assistita") or
                 (state.get("analysis") or {}).get("parte_assistita") or "")
    out = []
    for p in facts.get("parties") or []:
        name = str(p.get("name") or "").strip()
        if name and all(name != x["nome"] for x in out):
            out.append({"nome": name, "ruolo": str(p.get("role") or ""),
                        "cliente": bool(client) and (client.lower() in name.lower() or name.lower() in client.lower())})
    if client and not any(x["cliente"] for x in out):
        out.insert(0, {"nome": client, "ruolo": "", "cliente": True})
    return out


# 79.19.40.51 (part 3, NOTES_TO_ACT, default false): the applied distinction notes in the act's own writing step. The
# analysis runs to the line on the act path as for an opinion (_write_answer: distinction_notes.prefetch and .apply,
# the line step with the notes' block and their «lead» as candidates); the act's writer read none of it -- the brief had
# no block, its norms no «fetch» article. On: the brief carries the block (NOTE_BRIEF_HEAD, printed with the grounds'
# part) and the applied notes' «fetch» and «lead» articles (NOTE_NORMS_LINE), which the act may cite (_given_norms); the
# act's text (and a template's draft) without a reference to the note (distinction_notes.references_out). The act's
# template and structure unchanged. Logged «notes_to_act» on the act path {on, applied, fetch_given, lead_offered}.
NOTES_TO_ACT_FLAG = "NOTES_TO_ACT"
NOTES_TO_ACT_EVENT = "notes_to_act"
NOTE_NORMS_LINE = "Altre norme da considerare per scegliere la linea: {norme}"                       # «bozza»


def notes_to_act_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(NOTES_TO_ACT_FLAG)


def notes_for_act(state: Dict[str, Any]) -> Dict[str, Any]:
    """{applied [ids], block, fetch [the labels the opinion's writer is handed], lead [the «lead» labels offered to
    the line step]} -- {} with the notes off or none applied."""
    from . import distinction_notes
    got = state.get("distinction_notes") if isinstance(state, dict) else None
    if not distinction_notes.enabled() or not isinstance(got, dict) or not got.get("applied"):
        return {}
    return {"applied": list(got["applied"]), "block": str(got.get("block") or ""),
            "fetch": [str(x) for x in got.get("writer") or []], "lead": [str(x) for x in got.get("lead") or []]}


def notes_log(state: Dict[str, Any], b: Dict[str, Any]) -> None:
    """«notes_to_act» on the act path (the notes on): what the act was given."""
    from . import distinction_notes
    if not distinction_notes.enabled():
        return
    got = notes_for_act(state)
    _vlog(NOTES_TO_ACT_EVENT, {"on": notes_to_act_on(), "applied": got.get("applied") or [],
                               "block_given": bool(b.get("nota")), "fetch_given": list(b.get("nota_norme_fetch") or []),
                               "lead_offered": got.get("lead") or []})


def _note_refs_out(text: str, b: Dict[str, Any], log: Optional[Dict[str, Any]] = None) -> str:
    """The act's text without a reference to the note, when the brief carried one."""
    if not b.get("nota") or not text:
        return text
    from . import distinction_notes
    out, removed = distinction_notes.references_out(text)
    if removed and log is not None:
        log["note_refs_removed"] = removed
    return out


def _lines(verified: Optional[Dict[str, Any]], defence: bool = False) -> List[Tuple[str, Dict[str, Any]]]:
    """The act's lines («principale» / «subordinata», the line). 79.19.40.39.1 (part 4c): defence -- a client charged
    or convicted: the defence's lines only (accusation_articles out), the «Linea difensiva» first as «principale»."""
    from .analysis_step import DEFENCE_LINE, LINE_KINDS, line_entries
    from . import opinion_writer
    out: List[Tuple[str, Dict[str, Any]]] = []
    accusation = accusation_articles(verified) if defence else []
    own = opinion_writer.defence_lines(verified)[1] if defence else ""
    for _, a in opinion_writer._analyses(verified):
        for kind, x in line_entries(a):
            if (kind == DEFENCE_LINE and not defence) or any(_same(x["articolo"], y["articolo"]) for _, y in out):
                continue
            if any(_same(x["articolo"], z) for z in accusation):
                continue
            out.append(("principale" if kind == LINE_KINDS[0] else "subordinata", x))
    if defence and out:
        lead = next((i for i, (_, x) in enumerate(out) if own and _same(x["articolo"], own)), 0)
        out = [("principale", out[lead][1])] + [("subordinata", x) for i, (_, x) in enumerate(out) if i != lead]
    return out


def accusation_articles(verified: Optional[Dict[str, Any]]) -> List[str]:
    """79.19.40.39.1 (part 4c): the articles the defence relabel reads as the prosecution's (the «Tesi dell'accusa»
    and the charge's own lines, opinion_writer.defence_lines and the relabel's «accuse»)."""
    from . import opinion_writer
    accusa = opinion_writer.defence_lines(verified)[0]
    r = verified.get("relabel") if isinstance(verified, dict) else None
    out = [accusa] if accusa else []
    for x in (r or {}).get("accuse") or [] if isinstance(r, dict) else []:
        art = str(x.get("articolo") or "") if isinstance(x, dict) else str(x or "")
        if art:
            out.append(art)
    return list(dict.fromkeys(out))


def defence_side(state: Dict[str, Any]) -> bool:
    """79.19.40.39.1 (part 4c): the client is on the defence side of a penal matter -- the settled role (request
    blueprint), else the posture's role among the defending words."""
    from . import request_blueprint
    got = request_blueprint.settled_role(state)
    posture = state.get("posture") or {}
    family = str(got.get("family") or posture.get("family") or posture.get("rito") or "")
    if not family.startswith("penale"):
        return False
    if got:
        return got.get("side") == request_blueprint.SIDE_DEFENCE
    return str(posture.get("role") or "") in request_blueprint.DEFENCE_WORDS


def delivered(state: Dict[str, Any]) -> List[str]:
    """79.19.40.39.1 (part 4a): the articles delivered to the writer with the fit's «sì» or «dipende» for this case --
    the writer's approved set (writer_approved: lines, sì, dipende, procedural) and every approved verdict
    (fit_feed.approved)."""
    from . import fit_feed
    log = state.get("writer_approved") if isinstance(state.get("writer_approved"), dict) else {}
    out = [str(x) for k in ("si", "dipende", "procedural") for x in (log or {}).get(k) or []]
    for label, v in fit_feed.verdicts(state).items():
        if fit_feed.approved(v):
            out.append(str(label))
    return list(dict.fromkeys(out))


def brief(state: Dict[str, Any], material: Dict[str, Any]) -> Dict[str, Any]:
    """The act's brief, by rule, from the analysis the state holds (see the module's doc)."""
    case = str(material.get("case") or "")
    verified = material.get("verified")
    posture = state.get("posture") or {}
    known = {str(s.get("id")) for s in state.get("sentences") or []}
    facts = [{"id": str(s["id"]), "testo": str(s.get("text") or "")} for s in state.get("sentences") or []
             if s.get("id") and s.get("source", "caso") == "caso"]
    kept = list((state.get("rulings_record") or {}).get("kept") or []) if state.get("rulings_check") is not None \
        else []
    defence = defence_side(state)                         # 79.19.40.39.1 (part 4c): a charged or convicted client
    lines = _lines(verified, defence)
    from . import interactive_flow, request_blueprint     # 79.19.40.39 (part 2b): no ground argues a qualification
    heavier = set(request_blueprint.heavier_than_charge(  # heavier than the charge's or the decision's
        state, [str(x["articolo"]) for _, x in lines], interactive_flow._restored_rows(state.get("rows") or [])))
    lines = [(via, x) for via, x in lines if str(x["articolo"]) not in heavier]
    grounds = []
    from_source = {"kept": 0, "line": 0, "on_rule": 0}
    for via, x in lines:
        own = list(dict.fromkeys(str(r.get("estremi")) for r in kept
                                 if r.get("estremi") and _same(r.get("article"), x["articolo"])))
        from_source["kept"] += len(own)
        # 79.19.40.39 (part 2g): the line's rulings the writer is handed (RULINGS_LINE_FIXED's set, RULINGS_ON_LINES'
        # pool) passed on too -- the check's «kept» alone held only the rulings it kept «sul caso»
        for key, extra in (("line", line_rulings(state, x["articolo"])), ("on_rule", on_rule_rulings(state,
                                                                                                     x["articolo"]))):
            for e in extra:
                if e not in own:
                    own.append(e)
                    from_source[key] += 1
        grounds.append({"via": via, "norma": str(x["articolo"]),
                        "tesi": str(x.get("tesi") or x.get("label") or ""),
                        "fatti": [str(i) for i in x.get("cita_fatti") or [] if str(i) in known],
                        "pronunce": own})
    analysis = ((state.get("analysis_step") or {}).get("analysis") or {}) if isinstance(state.get("analysis_step"),
                                                                                         dict) else {}
    remedies = [str(r) for r in analysis.get("rimedi") or [] if r]
    requests = [{"via": g["via"], "norma": g["norma"], "oggetto": g["tesi"]} for g in grounds] + \
        [{"via": "rimedio", "norma": r, "oggetto": ""} for r in remedies
         if not any(_same(r, g["norma"]) for g in grounds)]
    rendered = str(material.get("rendered") or "")
    terms = [" ".join(x.split()) for x in rendered.split("\n") if x.strip() and TERM_RE.search(x)]
    out = {"atto": "", "rito": str(posture.get("rito") or ""), "famiglia": str(posture.get("family") or ""),
           "ruolo": str(posture.get("role") or ""), "stadio": str(posture.get("stage") or ""),
           "autorita": _authority(case), "parti": _parties(state), "fatti": facts,
           "linea": next(({"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]} for g in grounds
                          if g["via"] == "principale"), None),
           "subordinata": [{"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]} for g in grounds
                           if g["via"] == "subordinata"],
           "motivi": grounds, "richieste": requests, "termini": terms,
           "istituti": [str(k) for k in (state.get("records") or {})]}
    # 79.19.40.39.1 (part 4a): every article delivered with a «sì» or «dipende» for this case, carried by the brief
    out["approvati"] = [x for x in delivered(state) if not any(_same(x, g["norma"]) for g in grounds)]
    if defence:             # 79.19.40.39.1 (part 4c): the prosecution's qualification -- to contest, never a ground
        out["lato"] = request_blueprint.SIDE_DEFENCE
        out["addebito"] = accusation_articles(verified)
        # 79.19.40.40 (part 3d): the defence's own ground (the «Linea difensiva», the relabel's «difesa») -- the premise's
        own = opinion_writer_defence(verified)
        out["difesa"] = next(({"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]} for g in grounds
                              if own and _same(g["norma"], own)), None)
        # 79.19.40.41 (part 2d): a defence ground is any delivered article with a «sì» or «dipende» that is not the
        # charge or one of its aggravating circumstances (a justification, an excuse, a lesser qualification given as
        # subordinate line, a mitigating circumstance) -- the first in delivery order leads when the defence line has
        # none; only with none is the act not drafted. An aggravating circumstance is never a defence ground.
        charge = list(out["addebito"]) + [x for x in _charged_here(state) if not any(_same(x, y) for y in
                                                                                     out["addebito"])]
        grounds = [g for g in grounds if not aggravating(state, g["norma"])]
        if out["difesa"] is None:
            ranked = defence_grounds(state, charge, [g["norma"] for g in grounds])
            if ranked:
                first = ranked[0]
                hit = next((g for g in grounds if _same(g["norma"], first)), None)
                if hit is None:
                    hit = {"via": "principale", "norma": first, "tesi": _rubrica(state, first), "fatti": [],
                           "pronunce": []}
                grounds = [{**hit, "via": "principale"}] + [{**g, "via": "subordinata"} for g in grounds
                                                             if g is not hit]
                out["difesa"] = {"norma": hit["norma"], "tesi": hit["tesi"], "fatti": hit["fatti"]}
                out["linea"] = dict(out["difesa"])
                out["subordinata"] = [{"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]}
                                      for g in grounds[1:]]
                out["approvati"] = [x for x in out["approvati"] if not any(_same(x, g["norma"]) for g in grounds)]
                out["difesa_da"] = "approvati" if first in delivered(state) else "linee"
        out["motivi"] = grounds
        out["richieste"] = [{"via": g["via"], "norma": g["norma"], "oggetto": g["tesi"]} for g in grounds] + \
            [{"via": "rimedio", "norma": r, "oggetto": ""} for r in remedies
             if not any(_same(r, g["norma"]) for g in grounds)]
    if notes_to_act_on():           # 79.19.40.51 (part 3, NOTES_TO_ACT): the applied notes for the act's writer
        got = notes_for_act(state)
        if got.get("block"):
            out["nota"] = got["block"]
            out["nota_norme_fetch"] = list(got["fetch"])
            out["nota_norme"] = list(dict.fromkeys(got["fetch"] + got["lead"]))
    sections = [k for k in ("autorita", "parti", "fatti", "linea", "subordinata", "motivi", "richieste", "termini")
                if out.get(k)]
    _vlog("act_brief", {"sections": sections, "tokens": _tokens(brief_text(out)), "facts": len(facts),
                        "grounds": len(grounds), "rulings": sum(len(g["pronunce"]) for g in grounds),
                        "rulings_from": from_source, "rulings_check": state.get("rulings_check") is not None,
                        "approvati": out["approvati"],                                  # 79.19.40.39.1 (part 4a)
                        **({"lato": out["lato"], "addebito": out["addebito"],
                            "difesa": (out.get("difesa") or {}).get("norma") or None} if defence else {})})
    return out


def _charged_here(state: Dict[str, Any]) -> List[str]:
    """79.19.40.41 (part 2d): the case's charged articles (opinion_writer.charged_labels)."""
    from . import opinion_writer
    try:
        return opinion_writer.charged_labels(state)
    except Exception:           # noqa: BLE001 -- none read: the relabel's alone
        return []


def _rubrica(state: Dict[str, Any], label: str) -> str:
    rec = (state.get("records") or {}).get(label) or {}
    return " ".join(str(rec.get("rubrica") or "").split()).rstrip(".")


_AGGRAVATING_RUBRICA_RE = re.compile(r"\baggravant\w*", re.IGNORECASE)       # «bozza» (79.19.40.41, part 2d)


def aggravating(state: Dict[str, Any], label: str) -> bool:
    """79.19.40.41 (part 2d): the article is an aggravating circumstance -- a c.p. article the method's circumstance
    table holds as «aggravante» (61, 577, 583 …), or one whose rubrica names aggravating circumstances («Circostanze
    aggravanti»). A mitigating circumstance (62, 62-bis) is not."""
    from . import lawyer_method
    from .plan_then_write import _code_key
    number, _, code = str(label or "").strip().partition(" ")
    if not number:
        return False
    if _AGGRAVATING_RUBRICA_RE.search(_rubrica(state, label)):
        return True
    if _code_key(code) != "c.p.":
        return False
    table = {str(c.get("label") or "").split()[0] for c in lawyer_method.data().get("circumstances") or []
             if c.get("kind") == "aggravante" and str(c.get("label") or "").endswith("c.p.")}
    return number in table


def defence_grounds(state: Dict[str, Any], charge: Sequence[str], lines: Sequence[str] = ()) -> List[str]:
    """79.19.40.41 (part 2d): the defence's grounds in delivery order -- every delivered article (delivered) with a
    «sì» or «dipende» for this case (writer_approved «si» / «dipende», or an approved fit verdict), then the defence's
    own lines (a lesser qualification given as subordinate line); never the charge, one of its aggravating
    circumstances (aggravating), or a procedural article with no verdict."""
    from . import fit_feed
    log = state.get("writer_approved") if isinstance(state.get("writer_approved"), dict) else {}
    approved = {str(x) for k in ("si", "dipende") for x in (log or {}).get(k) or []}
    approved |= {str(k) for k, v in fit_feed.verdicts(state).items() if fit_feed.approved(v)}
    out: List[str] = []
    for x in [x for x in delivered(state) if x in approved] + [str(x) for x in lines or []]:
        if any(_same(x, y) for y in charge) or aggravating(state, x) or any(_same(x, y) for y in out):
            continue
        out.append(x)
    return out


def opinion_writer_defence(verified: Optional[Dict[str, Any]]) -> str:
    """79.19.40.40 (part 3d): the defence's own line article (opinion_writer.defence_lines' second), "" for none."""
    from . import opinion_writer
    return opinion_writer.defence_lines(verified)[1]


def line_rulings(state: Dict[str, Any], article: str) -> List[str]:
    """79.19.40.39 (part 2g): the estremi of the rulings the writer is handed for a line article -- the record's
    «line_pool» set (rulings.line_fixed_set: the rule-chosen, in order, at most RULINGS_LINE_MAX), the check run; [] when
    the record holds none."""
    from . import rulings
    record = state.get("rulings_record") or {}
    if state.get("rulings_check") is None or "line_pool" not in record:
        return []
    got = rulings.line_fixed_set(record, str(article), _same)
    return list(dict.fromkeys(str(e["estremi"]) for e in got.get("handed") or [] if e.get("estremi")))


def on_rule_rulings(state: Dict[str, Any], article: str) -> List[str]:
    """79.19.40.39 (part 2g): the estremi of the record's «on_rule_pool» rulings for the article (RULINGS_ON_LINES: each
    with a quoted passage), the check run; [] otherwise."""
    record = state.get("rulings_record") or {}
    if state.get("rulings_check") is None:
        return []
    pool = next((v for k, v in (record.get("on_rule_pool") or {}).items() if _same(k, article)), [])
    return list(dict.fromkeys(str(r.get("estremi")) for r in pool if r.get("estremi")))


def brief_text(b: Dict[str, Any], parts: Optional[Sequence[str]] = None) -> str:
    """The brief as the writer and the generator read it (parts: only those of the brief, a section's «from»)."""
    want = set(parts) if parts else None

    def on(key: str) -> bool:
        return want is None or key in want
    out: List[str] = ["SCHEDA DELL'ATTO"]
    if b.get("atto") and on("atto"):
        out.append(f"Atto: {b['atto']}")
    if on("autorita"):
        out.append(f"Autorità: {b.get('autorita') or '[DA COMPILARE]'}")
    if on("stadio"):
        out.append(f"Rito e fase: {b.get('rito') or '-'}, {b.get('stadio') or '-'}")
    if b.get("parti") and on("parti"):
        out.append("Parti:")
        out += [f"- {p['nome']}{' (' + p['ruolo'] + ')' if p.get('ruolo') else ''}"
                f"{' — parte per cui si redige l’atto' if p.get('cliente') else ''}" for p in b["parti"]]
    if b.get("fatti") and on("fatti"):
        out.append("Fatti (nell'ordine del caso):")
        out += [f"{f['id']} {f['testo']}" for f in b["fatti"]]
    if b.get("addebito") and (on("motivi") or on("linea")):          # 79.19.40.39.1 (part 4c)
        out.append(CHARGE_LINE.format(norma=", ".join(b["addebito"])))
    if b.get("motivi") and (on("motivi") or on("linea") or on("subordinata")):
        out.append("Motivi:")
        for i, g in enumerate(b["motivi"], 1):
            # 79.19.40.39.1 (part 4b): a field with nothing is not printed (the writer copied «pronunce: nessuna»)
            parts = [f"norma: {g['norma']}"] + ([f"tesi: {g['tesi']}"] if g.get("tesi") else []) + \
                ([f"fatti: {', '.join(g['fatti'])}"] if g.get("fatti") else []) + \
                ([f"pronunce: {'; '.join(g['pronunce'])}"] if g.get("pronunce") else [])
            out.append(f"{i}. ({'in via ' + g['via']}) " + "; ".join(parts))
    if b.get("approvati") and (on("motivi") or on("linea")):        # 79.19.40.39.1 (part 4a)
        out.append(DELIVERED_LINE.format(norme=", ".join(b["approvati"])))
    if b.get("nota") and (on("motivi") or on("linea")):             # 79.19.40.51 (part 3, NOTES_TO_ACT)
        if b.get("nota_norme"):
            out.append(NOTE_NORMS_LINE.format(norme=", ".join(b["nota_norme"])))
        out.append(str(b["nota"]))
    if b.get("richieste") and on("richieste"):
        out.append("Richieste:")
        out += [f"- {r['via']}: {r['norma']}{' — ' + r['oggetto'] if r.get('oggetto') else ''}" for r in b["richieste"]]
    if b.get("termini") and on("termini"):
        out.append("Termini (dal blocco calcolato):")
        out += [f"- {t}" for t in b["termini"]]
    return "\n".join(out)


# --- 3.3 which act ---------------------------------------------------------------------------------------------------------

def _stage_ok(row: Dict[str, Any], stage: str) -> bool:
    stages = row.get("stage")
    return stage in (stages if isinstance(stages, list) else [stages])


def choose(blueprint: Dict[str, Any], posture: Dict[str, Any], case: str, state: Optional[Dict[str, Any]] = None,
           act_path: bool = False) -> Dict[str, Any]:
    """{"source", "rows_matched" [row index], "acts" [{name, article, why}], "act" (the one, or None)}.
    79.19.40.52 (part 2, ACT_CHOOSE_BY_STAGE, act_path only -- prepared for an act, never the opinion's offer): an act
    not named is first looked up in data/act_choice.json by area, side and stage (act_choice.by_stage) -- a row: that
    act (source SOURCE_STAGE, its client and stage labels for the answer's line); none: today's choice below. Logged
    «act_by_stage» once. With either of the build's switches on, the act path's «act_choice» line is written later,
    once, in the build's form (act_choice.choice_line): the choice is kept for it, not logged here."""
    from . import act_choice
    act = (blueprint or {}).get("act") or {}
    staged: Optional[Dict[str, Any]] = None
    out: Optional[Dict[str, Any]] = None
    if act_path and act_choice.by_stage_on():
        staged = act_choice.by_stage(state or {}, blueprint or {}, posture or {}, case)
        if act.get("named") and act.get("name"):
            staged = {**staged, "row_id": None, "act": "", "why": act_choice.NAMED}
    if act.get("named") and act.get("name"):
        acts = [{"name": str(act["name"]), "article": "", "why": ""}]
        out = {"source": SOURCE_NAMED, "rows_matched": [], "acts": acts, "act": acts[0]}
    elif staged and staged.get("act"):
        acts = [{"name": staged["act"], "article": "", "why": "", "row_id": staged["row_id"],
                 "client_label": staged.get("client_label") or "", "stage_label": staged.get("stage_label") or ""}]
        out = {"source": SOURCE_STAGE, "rows_matched": [], "acts": acts, "act": acts[0]}
    else:
        family = str((posture or {}).get("family") or (posture or {}).get("rito") or "")
        family = "penale" if family.startswith("penale") else family
        from . import request_blueprint        # 79.19.40.38 (part 3c): the title's stage when there is one
        role, stage = str((posture or {}).get("role") or ""), request_blueprint.title_stage(blueprint, posture)
        stated = [s.lower() for s in _stated_sentences(case)]
        matched: List[int] = []
        acts: List[Dict[str, str]] = []
        for i, row in enumerate(table().get("rows") or []):
            if row.get("rito") != family or row.get("role") != role or not _stage_ok(row, stage):
                continue
            when = [str(x).lower() for x in row.get("when_any") or []]
            if when and not any(w in s for w in when for s in stated):
                continue
            matched.append(i)
            for a in row.get("acts") or []:
                if all(a.get("name") != x["name"] for x in acts):
                    acts.append({"name": str(a.get("name") or ""), "article": str(a.get("article") or ""),
                                 "why": str(a.get("why") or "")})
        one = acts[0] if len(acts) == 1 else None
        out = {"source": SOURCE_TABLE if one else SOURCE_ASKED, "rows_matched": matched, "acts": acts, "act": one}
    if staged is not None:
        act_choice.log_stage(staged, fallback_question=not out.get("act"))
    if not (act_path and act_choice.new_log()):
        _vlog("act_choice", {"source": out["source"], "rows_matched": out["rows_matched"],
                             "acts": [a["name"] for a in out["acts"]]})
    return out


# --- 3.5 the premise and the answer ----------------------------------------------------------------------------------------

def premise(b: Dict[str, Any], blueprint: Optional[Dict[str, Any]] = None) -> str:
    """A few lines, by rule: the line chosen and its basis (its facts and norms); the subordinate lines; with also
    [istituti], the institutes in short (the analysis' records). 79.19.40.40 (part 3d): a brief on the defence side
    («lato» difesa) prints «Addebito da contrastare: …» and the defence's first ground («difesa»), never a «Linea
    scelta»; with no defence ground, PREMISE_NO_DEFENCE (no act is drafted: prepared)."""
    lines = [f"**{PREMISE_HEAD}**"]
    lead = b.get("linea")
    if b.get("lato") == "difesa":       # 79.19.40.40 (part 3d): the charge to contest, then the defence's first ground
        if b.get("addebito"):
            lines.append(CHARGE_LINE.format(norma=", ".join(b["addebito"])) + ".")
        own = b.get("difesa")
        if own:
            lines.append(PREMISE_DEFENCE.format(tesi=own["tesi"], norma=own["norma"]) if own.get("tesi") and
                         own.get("norma") else PREMISE_DEFENCE_BARE.format(norma=own["norma"]) if own.get("norma")
                         else PREMISE_DEFENCE_THESIS.format(tesi=own.get("tesi") or ""))
            if own.get("fatti"):
                lines.append(PREMISE_BASIS.format(fatti=", ".join(own["fatti"]),
                                                  norme=", ".join(g["norma"] for g in b.get("motivi") or [])))
        else:
            lines.append(PREMISE_NO_DEFENCE)
        return "\n".join(lines)
    if lead:
        lines.append(PREMISE_LINE.format(tesi=lead["tesi"], norma=lead["norma"]) if lead.get("tesi")
                     else PREMISE_LINE_BARE.format(norma=lead["norma"]))
        norms = [g["norma"] for g in b.get("motivi") or []]
        if lead.get("fatti"):
            lines.append(PREMISE_BASIS.format(fatti=", ".join(lead["fatti"]), norme=", ".join(norms)))
    else:
        lines.append(PREMISE_NO_LINE)
    if b.get("subordinata"):
        lines.append(PREMISE_SUBORDINATE.format(norme=", ".join(x["norma"] for x in b["subordinata"])))
    if "istituti" in ((blueprint or {}).get("also") or []) and b.get("istituti"):
        lines.append(PREMISE_ISTITUTI.format(istituti=", ".join(b["istituti"][:12])))
    return "\n".join(lines)


def act_line(choice: Dict[str, Any]) -> str:
    """The answer's top line: which act and why (the table's row), or as the request named it."""
    act = choice.get("act") or {}
    if not act:
        return ""
    if choice.get("source") == SOURCE_TABLE:
        return ACT_FROM_TABLE.format(name=act["name"], article=act.get("article") or "-", why=act.get("why") or "")
    if choice.get("source") == SOURCE_STAGE:          # 79.19.40.52 (part 2): «Atto scelto: … Perché: … — ….»
        from . import act_choice
        return act_choice.chosen_line(act)
    return ACT_FROM_REQUEST.format(name=act["name"])


def ask_text(choice: Dict[str, Any]) -> str:
    """No act written: the candidates with their why and one question, or the question alone."""
    acts = choice.get("acts") or []
    if len(acts) >= 2:
        return "\n".join([ASK_SEVERAL] + [CANDIDATE_LINE.format(name=a["name"], article=a.get("article") or "-",
                                                                why=a.get("why") or "") for a in acts])
    return ASK_NONE


def compose(prep: Dict[str, Any], body: str = "", line: str = "", head: str = "") -> str:
    """The answer: the act chosen (and why), the premise, then the act (body) -- or, with no act, the premise and the
    question; line: a closing line (NO_TEMPLATE_LINE). 79.19.40.52 (part 1, ACT_PICK_TEMPLATE): head -- the template
    used and the others (act_choice.pick_line), after the act's line; "" otherwise."""
    choice = prep.get("choice") or {}
    if not choice.get("act"):
        return "\n\n".join(x for x in (prep.get("premise") or "", ask_text(choice)) if x)
    from . import request_blueprint     # 79.19.40.49 (part 3, ANSWER_STATES_REQUEST): the request read, first
    stated = request_blueprint.request_line(prep.get("blueprint") or {"asked": "atto"},
                                            drafted_act=str(choice["act"].get("name") or ""))
    return "\n\n".join(x for x in (stated, act_line(choice), head, prep.get("premise") or "", (body or "").strip(),
                                     line) if x)


def named_section(state: Dict[str, Any], case: str = "") -> str:
    """79.19.40.41 (part 1, ACT_DRAFTING off): the opinion's closing section naming the act that fits -- the act the
    request names, else the table's when exactly one act matches (with its article and the table's reason), else the
    matching acts' names, else none; then NOT_ACTIVE. Logged «act_drafting»."""
    bp = dict((state.get("intake") or {}).get("blueprint") or {})
    choice = choose(bp, state.get("posture") or {}, case)
    acts = [a for a in choice.get("acts") or [] if isinstance(a, dict) and a.get("name")]
    lines: List[str] = []
    if choice.get("source") == SOURCE_NAMED and acts:
        lines.append(NAMED_FROM_REQUEST.format(name=acts[0]["name"]))
    elif len(acts) == 1:
        a = acts[0]
        lines.append(NAMED_FROM_TABLE.format(name=a["name"], article=a["article"], why=a.get("why") or "").rstrip(": ")
                     if a.get("article") else NAMED_FROM_TABLE_BARE.format(name=a["name"], why=a.get("why") or
                                                                           "").rstrip(": "))
    elif acts:
        lines.append(NAMED_SEVERAL.format(names=", ".join(a["name"] for a in acts)))
    _vlog(ACT_EVENT, {"on": False, "asked": bp.get("asked"), "also": list(bp.get("also") or []),
                      "act_named": [a["name"] for a in acts], "table_rows": list(choice.get("rows_matched") or [])})
    return "\n".join(([NAMED_HEAD] + lines if lines else []) + [NOT_ACTIVE])


# --- 3.4 the act as text ----------------------------------------------------------------------------------------------------

def _default_call(messages: List[Any], max_tokens: int) -> str:
    from . import opinion_writer
    return opinion_writer._default_call(messages, max_tokens)


def _given_norms(b: Dict[str, Any], extra: Sequence[str] = ()) -> List[str]:
    """The norms an act may cite: the brief's grounds, requests and institutes, the act's own governing article (the
    table's, 79.19.40.39 part 2d) and extra (the template's own)."""
    own = [str(b["atto_articolo"])] if b.get("atto_articolo") else []
    return list(dict.fromkeys([g["norma"] for g in b.get("motivi") or []] + [r["norma"] for r in b.get("richieste")
                                                                             or []] + list(b.get("istituti") or [])
                              + list(b.get("approvati") or []) + list(b.get("addebito") or [])   # .39.1 (4a, 4c)
                              + list(b.get("nota_norme") or [])                          # 79.19.40.51 (NOTES_TO_ACT)
                              + own + [str(x) for x in extra if x]))


# --- 79.19.40.39 (part 2d): what an act's text may contain ----------------------------------------------------------------
FACTS_FIXED = ("I fatti della scheda sono fissi: non modificarli, non aggiungerne, non contraddirli; cita solo le norme "
               "della scheda.")
# a corpus section id after an article or section mark («art. 112.0.0», «sezione 24.0.0»): the article's own number kept,
# a section's id taken out with its mark
_ART_ID_RE = re.compile(r"\b((?:art(?:icol[oi])?\.?|artt\.)\s*\d+(?:[-\s]?(?:bis|ter|quater|quinquies|sexies|septies|"
                        r"octies|novies|decies))?)\.\d+\.\d+\b", re.IGNORECASE)
# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the same with the shared full list (suffixes_full.ALT)
_ART_ID_FULL_RE = re.compile(r"\b((?:art(?:icol[oi])?\.?|artt\.)\s*\d+(?:[-\s]?(?:" + _suffixes_full.ALT + r"))?)\.\d+\.\d+\b",
                             re.IGNORECASE)
_SECTION_ID_RE = re.compile(r"\s*[(,]?\s*\b(?:sezione|sez\.)\s*\d+\.\d+\.\d+\b\s*\)?", re.IGNORECASE)
# the case's sentence ids («S1», «(S2, S3)», «fatti S4 e S5»)
_SID_GROUP_RE = re.compile(r"\s*\(\s*S\d{1,3}(?:\s*(?:[,;–-]|e)\s*S\d{1,3})*\s*\)")
_SID_RE = re.compile(r"(?:\s*,|\s+e)?\s*(?<![\w/.])S\d{1,3}(?:\s*(?:[,;]|e)\s*S\d{1,3})*(?![\w/])")


def labels_out(text: str, log: Optional[Dict[str, Any]] = None) -> str:
    """Part 2d: no internal label in an act -- a corpus section id after an article mark made the article's number, a
    section id taken out, the case's sentence ids taken out, every corpus document name in its legal citation
    (corpus_laws.cite_titles: «Codice del processo amministrativo 2025» -> «c.p.a.»). log gains «labels_removed» [the
    labels] and «titles_cited» [{title, citation}]."""
    from . import corpus_laws
    found: List[str] = []

    def keep_number(m: "re.Match[str]") -> str:
        found.append(m.group(0))
        return m.group(1)

    def gone(m: "re.Match[str]") -> str:
        found.append(m.group(0).strip(" ,()"))
        return ""
    out = (_ART_ID_FULL_RE if _suffixes_full.on() else _ART_ID_RE).sub(keep_number, text or "")    # 79.19.40.55.1
    out = _SECTION_ID_RE.sub(gone, out)
    out = _SID_GROUP_RE.sub(gone, out)
    out = _SID_RE.sub(gone, out)
    titles: List[Dict[str, str]] = []
    try:
        out = corpus_laws.cite_titles(out, titles)
    except Exception as exc:        # noqa: BLE001 -- the names table unreadable: the text as it is
        logger.warning("act_drafting: cite_titles failed: %s", exc)
    if found or titles:             # the punctuation a removal or a citation left doubled
        out = re.sub(r"[ \t]+([,.;:])", r"\1", out)
        out = re.sub(r"(?<!\.)\.\.(?!\.)", ".", out)
        out = re.sub(r"[ \t]{2,}", " ", out)
    if log is not None:
        log["labels_removed"] = found
        log["titles_cited"] = titles
    return out


def template_articles(entry: Optional[Dict[str, Any]]) -> List[str]:
    """Part 2d: the articles a catalogue template names as its own (an «art. N <code>» in any of its catalogue fields:
    its label, kind, description) -- the act's governing article from the template."""
    from . import citations
    words = " ".join(str(v) for v in (entry or {}).values() if isinstance(v, str))
    return list(dict.fromkeys(citations.label(r) for r in citations.article_refs(words)))


def articles_only(text: str, allowed: Sequence[str]) -> Tuple[str, List[Dict[str, Any]]]:
    """Part 2d: the removal act_text does (opinion_writer.checks' «articles_removed») on a text it did not write -- a
    sentence citing an article outside allowed is dropped; (text, [{articles, sentence}])."""
    from . import citations, opinion_writer
    keys = {opinion_writer._key(x) for x in allowed}
    removed: List[Dict[str, Any]] = []
    out: List[str] = []
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            out.append(paragraph)
            continue
        kept = []
        for sentence in opinion_writer._sentences(paragraph):
            outside = [citations.label(r) for r in citations.article_refs(sentence)
                       if opinion_writer._key(citations.label(r)) not in keys]
            if outside:
                removed.append({"articles": list(dict.fromkeys(outside)), "sentence": sentence[:200]})
                continue
            kept.append(sentence)
        if kept:
            out.append(" ".join(x.strip() for x in kept))
    return "\n".join(out), removed


# --- 79.19.40.39.1 (part 4b): no placeholder printed as text -------------------------------------------------------
_FIELD_WORDS = r"(?:fatti|fatto|pronunce|pronuncia|norma|norme|tesi|giurisprudenza|precedenti|riferimenti)"
_EMPTY_VALUE = r"(?:\[\s*[^\]\n]{0,24}\]|nessun[oa]?|nulla|n\.?\s*d\.?|-+|—|–|non\s+(?:indicat|present|disponibil)\w*)"
_EMPTY_FIELD_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?:\*{1,2}|_)?\s*" + _FIELD_WORDS + r"\s*:?\s*(?:\*{1,2}|_)?\s*:?\s*"
                                  r"(?:\*{1,2}|_)?\s*" + _EMPTY_VALUE + r"\s*(?:\*{1,2}|_)?\s*[.;]?\s*$", re.IGNORECASE)
_EMPTY_FIELD_INLINE_RE = re.compile(r"\s*[;,—–]?\s*(?:\*{1,2}|_)?" + _FIELD_WORDS + r"(?:\*{1,2}|_)?\s*:\s*(?:\*{1,2}|_)?\s*"
                                    + _EMPTY_VALUE + r"(?:\*{1,2}|_)?(?=\s*[.;]?\s*$|\s*;)", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\[\s*(?:NESSUN[OA]?|NULLA|N\.?\s*D\.?)\s*\]", re.IGNORECASE)
_NUMBERED_RE = re.compile(r"^(\s*)(\d+)([.)])(\s+)")
_ALTERNATIVE_RE = re.compile(r"^(\s*(?:\d+[.)]\s+|[-*•]\s+)?)(?:\*{0,2})(?:ovvero|oppure|o\s+in\s+subordine|in\s+alternativa)"
                             r"(?:\*{0,2})\s*,?\s*", re.IGNORECASE)


def _heading_level(line: str) -> int:
    """A heading's level: «#»… 1-6, a bold line alone 7, a field label alone («*Fatti:*») 8; 0 for no heading."""
    x = line.strip()
    m = re.match(r"^(#{1,6})\s+\S", x)
    if m:
        return len(m.group(1))
    if re.fullmatch(r"\*\*[^*\n]+\*\*\s*:?", x) or re.fullmatch(r"__[^_\n]+__\s*:?", x):
        return 7
    if re.fullmatch(r"(?:\*{1,2}|_)?\s*" + _FIELD_WORDS + r"\s*:?\s*(?:\*{1,2}|_)?\s*:?", x, re.IGNORECASE):
        return 8
    return 0


# 79.19.40.40 (part 3a): the act's own head and close are never an «empty heading». On 79.19.40.39.1 a template's header
# -- title, authority, parties, each a bold line alone (level 7) over the next -- was removed line by line (7 and 6
# headings), the act starting in the middle of its header. Kept, whatever follows them: every line before the act's
# first body section (a heading naming the facts, the grounds or the conclusions: _BODY_SECTION_RE; with none, the
# lines before the first line of text), the act's first line, and a line naming an authority, the act, a party or the
# signature (_KEEP_LINE_RE, «bozza»).
_BODY_SECTION_RE = re.compile(r"\bfatt[oi]\b|\bpremess\w*|\bsvolgimento\b|\bnarrativa\b|\besposizione\b|\bmotiv\w*|"
                              r"\bdiritto\b|\bragioni\b|\bdeduzion\w*|\bcensur\w*|\beccezion\w*|\bconclusion\w*|"
                              r"\bp\.?\s*q\.?\s*m\.?(?=\W|$)|\bper\s+questi\s+motivi\b", re.IGNORECASE)
_KEEP_LINE_RE = re.compile(                                                                               # «bozza»
    r"\b(?:tribunal\w*|corte|giudice|procura|consiglio\s+di\s+stato|t\.?\s?a\.?\s?r\.?|commissione|ill\.?\s?m[oa]|"
    r"ecc\.?\s?m[oa]|on\.?\s?le|sezione|ufficio|atto|ricorso|appello|memoria|istanza|opposizione|citazione|comparsa|"
    r"querela|denuncia|reclamo|nell['’]\s*interesse|per\s+conto|contro|nei\s+confronti|ricorrent\w*|resistent\w*|"
    r"appellant\w*|appellat\w*|imputat\w*|indagat\w*|attor\w*|convenut\w*|difes[oa]|rappresentat\w*|"
    r"domiciliat\w*|parte\s+civile|persona\s+offesa|avv\.?|firma\w*|luogo|data|l[iì]|il\s+difensore|"
    r"con\s+osservanza|salvis\s+iuribus|allegat\w*|procura\s+alle\s+liti|notific\w*|relata|r\.?\s?g\.?|proc\.?|"
    r"n\.\s*\d)(?![\w])", re.IGNORECASE)


def _kept_lines(lines: Sequence[str]) -> List[bool]:
    """79.19.40.40 (part 3a): per line, never an empty heading to remove (see _KEEP_LINE_RE)."""
    texts = [i for i, x in enumerate(lines) if x.strip()]
    body = next((i for i in texts if _heading_level(lines[i]) and _BODY_SECTION_RE.search(lines[i])), None)
    if body is None:
        body = next((i for i in texts if not _heading_level(lines[i])), len(lines))
    first = texts[0] if texts else -1
    return [i < body or i == first or bool(_KEEP_LINE_RE.search(x)) for i, x in enumerate(lines)]


def drop_empty_headings(lines: List[str], keep: List[bool], colon: bool = False) -> List[str]:
    """A heading with no text under it (the next line with text a heading of its level or above, or the end) removed
    from lines in place, a kept line (keep) never; the removed headings returned. 79.19.40.42 (part 3c): colon -- a
    short line of its own ending in «:» (at most COLON_HEADING_WORDS words) is a heading too (the opinion's
    «Rischi per la tesi …:» with nothing under it)."""
    def level(x: str) -> int:
        got = _heading_level(x)
        if got or not colon:
            return got
        t = x.strip().strip("*_ ")
        return 9 if t.endswith(":") and 0 < len(t.split()) <= COLON_HEADING_WORDS and not re.match(
            r"^(?:[-*•]|\d+[.)])\s", x.strip()) else 0
    removed: List[str] = []
    changed = True
    while changed:
        changed = False
        for i, line in enumerate(lines):
            own = level(line)
            if not own or keep[i]:
                continue
            nxt = next((x for x in lines[i + 1:] if x.strip()), None)
            if nxt is None or (level(nxt) and level(nxt) <= own):
                removed.append(line.strip()[:120])
                del lines[i]
                del keep[i]
                changed = True
                break
    return removed


COLON_HEADING_WORDS = 12


def heading_tidy(text: str, log: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.42 (part 3c): an opinion's text with no heading left empty -- act_tidy's removal (drop_empty_headings,
    the same protections: _kept_lines), a short «…:» line alone a heading too; log gains «empty_headings_removed»."""
    lines = (text or "").split("\n")
    removed = drop_empty_headings(lines, _kept_lines(lines), colon=True)
    if log is not None:
        log["empty_headings_removed"] = removed
    if removed:
        _vlog("opinion_empty_headings", {"removed": removed})
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) if removed else text


def act_tidy(text: str, log: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.39.1 (part 4b): an act's text with no placeholder printed -- a field with nothing («*Fatti:*
    [NESSUNO]», «**Pronunce:** nessuna», «; pronunce: nessuna») out; a heading with no text under it (the next line with
    text a heading of its level or above, or the end) out; a numbered list that lost its first item renumbered from 1;
    an alternative that lost the one before it («Ovvero, …» first under its heading or lead-in) without its
    connective. log gains «placeholders_removed», «empty_headings_removed», «renumbered», «alternatives_fixed».
    79.19.40.40 (part 3a): the title, the authority, the parties and the signature are never removed (_kept_lines)."""
    removed, headings, renumbered, fixed = [], [], [], []
    lines = []
    for line in (text or "").split("\n"):
        if _EMPTY_FIELD_LINE_RE.match(line):
            removed.append(line.strip()[:120])
            continue
        new = _EMPTY_FIELD_INLINE_RE.sub("", line)
        new = _PLACEHOLDER_RE.sub("", new) if _PLACEHOLDER_RE.search(new) and not new.strip().startswith("#") else new
        if new != line:
            removed.append(line.strip()[:120])
            if not new.strip(" -*•:;,."):
                continue
        lines.append(new.rstrip())
    headings += drop_empty_headings(lines, _kept_lines(lines))
    out: List[str] = []
    expect = None
    prev_text = ""
    for line in lines:
        m = _NUMBERED_RE.match(line)
        if m:
            n = int(m.group(2))
            if expect is None and n != 1 and not re.search(r"^\s*\d+[.)]\s", prev_text):
                expect = 1
            if expect is not None:
                if n != expect:
                    renumbered.append(f"{n}->{expect}")
                    line = f"{m.group(1)}{expect}{m.group(3)}{m.group(4)}" + line[m.end():]
                expect += 1
        elif line.strip():
            expect = None
        first = bool(line.strip()) and (not prev_text.strip() or _heading_level(prev_text) or
                                        prev_text.rstrip().endswith(":"))
        a = _ALTERNATIVE_RE.match(line)
        if a and first and not re.match(r"^\s*\d+[.)]\s", prev_text):
            rest = line[a.end():]
            line = a.group(1) + rest[:1].upper() + rest[1:]
            fixed.append(line.strip()[:120])
        out.append(line)
        if line.strip():
            prev_text = line
    if log is not None:
        for k, v in (("placeholders_removed", removed), ("empty_headings_removed", headings),
                     ("renumbered", renumbered), ("alternatives_fixed", fixed)):
            if v:
                log[k] = list(log.get(k) or []) + v
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# --- 79.19.40.39.1 (part 4c): the grounds follow the client's side ---------------------------------------------------
SIDE_CHECK_EVENT = "act_side_check"
_LINE_CHOSEN_RE = re.compile(r"\blinea\s+(?:scelta|principale|difensiva)\b\s*:?([^\n]*)", re.IGNORECASE)
_AFFIRM_RE = re.compile(r"\b(?:sussist\w*|integr\w*|configur\w*|ricorr\w*|qualificat\w*|qualificabil\w*|"
                        r"responsabil\w*|colpevol\w*|commess\w*)\b", re.IGNORECASE)
_NEGATE_RE = re.compile(r"\b(?:non|né|nessun\w*|esclu\w*|difett\w*|manc\w*|insussist\w*|infondat\w*|contest\w*|"
                        r"assol\w*|derubric\w*|riqualific\w*|anziché|invece)\b", re.IGNORECASE)


def side_defects(b: Dict[str, Any], text: str, premise_text: str = "") -> List[str]:
    """79.19.40.39.1 (part 4c): for a brief on the defence side (b «lato» difesa, «addebito» the prosecution's
    articles), the places that state the prosecution's qualification as the chosen line -- a «Linea scelta /
    principale / difensiva» naming an «addebito» article (in the premise or the act), a sentence of the act citing one
    as met («sussiste», «è integrato», …) with no negation or contest in it. [] otherwise."""
    from . import citations, opinion_writer
    if b.get("lato") != "difesa" or not b.get("addebito"):
        return []
    keys = {opinion_writer._key(str(x)) for x in b["addebito"]}

    def cites(part: str) -> bool:
        return any(opinion_writer._key(citations.label(r)) in keys for r in citations.article_refs(part or ""))
    out: List[str] = []
    for src in (premise_text, text):
        for m in _LINE_CHOSEN_RE.finditer(src or ""):
            if cites(m.group(1)):
                out.append(" ".join(m.group(0).split())[:200])
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip() or _LINE_CHOSEN_RE.search(paragraph):
            continue
        for sentence in opinion_writer._sentences(paragraph):
            if cites(sentence) and _AFFIRM_RE.search(sentence) and not _NEGATE_RE.search(sentence):
                out.append(" ".join(sentence.split())[:200])
    return out


def write_act(b: Dict[str, Any], act: str, call: Optional[Callable[[List[Any], int], str]] = None,
              only: Optional[Sequence[str]] = None, material: Optional[Dict[str, Any]] = None,
              split_tokens: Optional[int] = None, extra: str = "") -> Dict[str, Any]:
    """{"text", "sections" [ids], "calls", "split", "tokens_in", "tokens_out", "checks"}: the act from the brief, on
    data/act_skeleton.json's sections (only: those ids alone -- step 4's grounds), one call for the whole act when its
    prompt is within SPLIT_TOKENS, else one call per section; then the opinion's checks on the text."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import opinion_writer
    sk = skeleton()
    sections = [s for s in sk.get("sections") or [] if not only or s.get("id") in set(only)]
    limit = opinion_writer.max_tokens()
    cap = int(split_tokens if split_tokens is not None else SPLIT_TOKENS)
    human = brief_text(b)
    whole_system = ACT_SYSTEM.format(act=act, sections="\n".join(f"## {s['title']}" for s in sections)) + extra
    section_jobs = [(SECTION_SYSTEM.format(act=act, title=s["title"], holds=s.get("holds") or "") + extra,
                     brief_text(b, list(s.get("from") or []) + ["atto"]) if s.get("from") else brief_text(b, ["atto"]))
                    for s in sections]
    split = _tokens(whole_system) + _tokens(human) > cap and len(sections) > 1
    if only:        # 79.19.40.39 (part 2e): some sections alone (the grounds) -- each on its own section instruction, never
        split = True    # the whole act's (which wrote a second act: title, authority, parties, facts)
    cut = False
    t_in, t_out, calls = 0, 0, 0

    from . import writer_context        # 79.19.40.57 (Repair 1, no switch): each call measured, the note cut first
    ctx = writer_context.new_record(limit)
    ctx["why"] = writer_context.WHY_FITS
    note = str(b.get("nota") or "")

    def fitted(system: str, msg: str, target: int) -> Tuple[str, List[Dict[str, Any]], int]:
        """msg within target: the note down to its first paragraph, then out; (msg, cuts, tokens)."""
        now = writer_context.measure([system, msg])
        if now <= target or not note or note not in msg:
            return msg, [], now
        first = writer_context.first_paragraph(note)
        tries = [(writer_context.CUT_ACT_NOTE, f"{first} {writer_context.REDUCED}")] if first != note.strip() else []
        tries += [(writer_context.CUT_ACT_NOTE_OUT, "")]
        cuts: List[Dict[str, Any]] = []
        out = msg
        for what, repl in tries:
            out = msg.replace(note, repl)
            after = writer_context.measure([system, out])
            cuts = [{"what": what, "article": "", "tokens": writer_context.measure([system, msg]) - after}]
            if after <= target:
                return out, cuts, after
        return out, cuts, writer_context.measure([system, out])

    def run(system: str, msg: str) -> Tuple[str, bool]:
        nonlocal t_in, t_out, calls
        opinion_writer.reply_reset()
        calls += 1
        original = msg
        before = writer_context.measure([system, msg])
        sent, cuts, after = fitted(system, msg, ctx["budget"])
        ctx["measured_before"] = max(ctx["measured_before"], before)
        ctx["measured_after"] = max(ctx["measured_after"], after)
        ctx["cuts"] += cuts
        if cuts and ctx["why"] == writer_context.WHY_FITS:
            ctx["why"] = writer_context.WHY_TRIMMED if after <= ctx["budget"] else writer_context.WHY_STILL_OVER
        msg = sent
        try:
            raw = str((call or _default_call)([SystemMessage(content=system), HumanMessage(content=msg)], limit) or "")
        except Exception as exc:        # noqa: BLE001 -- a section not written stays out (logged)
            raw = ""
            if writer_context.is_length_error(exc):     # once more, a quarter less; then the section stays out
                ctx["retried"] = True
                again, more, _ = fitted(system, original, writer_context.retry_budget(ctx["budget"]))
                if again == msg:
                    ctx.update(fell_back=True, why=writer_context.WHY_NOTHING_MORE)
                    logger.warning("act_drafting: refused for length, nothing left to cut -- the section stays out")
                else:
                    ctx["cuts"] += more
                    try:
                        raw = str((call or _default_call)([SystemMessage(content=system), HumanMessage(content=again)],
                                                          limit) or "")
                        ctx["why"] = writer_context.WHY_RETRIED
                    except Exception as exc2:   # noqa: BLE001
                        ctx.update(fell_back=True, why=writer_context.WHY_FELL_BACK if
                                   writer_context.is_length_error(exc2) else writer_context.WHY_OTHER_ERROR)
                        logger.warning("act_drafting: refused again (%s) -- the section stays out", exc2)
            else:
                logger.warning("act_drafting: a writer call failed: %s", exc)
        seen = opinion_writer.reply_seen()
        t_in += int(seen.get("tokens_in") or 0) or _tokens(system) + _tokens(msg)
        t_out += int(seen.get("tokens_out") or 0) or _tokens(raw)
        return raw, seen.get("finish_reason") == opinion_writer.CUT_FINISH

    texts: List[str] = []
    if not split:
        raw, was_cut = run(whole_system, human)
        if was_cut and len(sections) > 1:
            # the whole act did not fit the writer's reply cap (WRITER_MAX_TOKENS, never raised here): one call per
            # section instead
            cut = split = True
        else:
            texts.append((opinion_writer.cut_closed(raw, opinion_writer.reply_seen())[0] if was_cut else raw).strip())
    if split:
        for system, msg in section_jobs:
            raw, was_cut = run(system, msg)
            if was_cut:
                raw = opinion_writer.close_cut(raw)[0]
            texts.append(raw.strip())
    raw_text = "\n\n".join(t for t in texts if t)
    mat = material or {}
    case = str(mat.get("case") or "")
    estremi = [e for g in b.get("motivi") or [] for e in g.get("pronunce") or []]
    # 79.19.40.51 (NOTES_TO_ACT): the note is no check's source -- its block not part of the known text
    known = case + "\n" + (brief_text({k: v for k, v in b.items() if k != "nota"}) if b.get("nota") else human)
    text, log = (opinion_writer.checks(raw_text, _given_norms(b), "", mat.get("verified"), known=known,
                                       dated=f"{case}\n{mat.get('rendered') or ''}", rulings=estremi,
                                       caselaw=opinion_writer.caselaw_on())
                 if raw_text.strip() else ("", opinion_writer.empty_log()))
    label_log: Dict[str, Any] = {}
    text = labels_out(text, label_log)                  # 79.19.40.39 (part 2d)
    text = act_tidy(text, label_log)                    # 79.19.40.39.1 (part 4b)
    text = _note_refs_out(text, b, label_log)           # 79.19.40.51 (part 3, NOTES_TO_ACT)
    log = {**log, **{k: v for k, v in label_log.items() if v}}
    writer_context._vlog(writer_context.EVENT, {**ctx, "step": "act", "calls": calls})      # 79.19.40.57 (Repair 1)
    out = {"text": text, "sections": [s["id"] for s in sections], "calls": calls, "split": split, "cut": cut,
           "tokens_in": t_in, "tokens_out": t_out,
           "checks": {k: v for k, v in log.items() if v and k in ("articles_removed", "rulings_stripped",
                                                                   "rulings_ungrounded", "caselaw_removed",
                                                                   "unbounded_removed", "date_removed",
                                                                   "labels_removed", "titles_cited",
                                                                   "placeholders_removed", "empty_headings_removed",
                                                                   "renumbered", "alternatives_fixed",
                                                                   "note_refs_removed")}}
    # 79.19.40.39.1 (part 4c): a draft that argues the prosecution's qualification as its line fails, asked once more
    defects = side_defects(b, text) if not extra else []
    if defects:
        again = write_act(b, act, call, only, material, split_tokens,
                          extra=DEFENCE_REASK.format(addebito=", ".join(b.get("addebito") or [])))
        still = side_defects(b, again["text"])
        _vlog(SIDE_CHECK_EVENT, {"where": "act_text", "failed": defects, "reasked": True, "still": still})
        if again["text"].strip() and len(still) < len(defects):
            again["calls"] += calls
            again["side_check"] = {"failed": defects, "reasked": True, "still": still}
            return again
        out["side_check"] = {"failed": defects, "reasked": True, "still": still, "kept": "first"}
    _vlog("act_text", {**{k: out[k] for k in ("sections", "calls", "split", "cut", "tokens_in", "tokens_out")},
                       "chars": len(text), "removed": {k: len(v) for k, v in out["checks"].items()}})
    return out


def grounds_heading_in(sections: Sequence[Dict[str, Any]]) -> bool:
    """Step 4.5: a catalogue template has a place for the grounds -- one of its sections' headings matches the
    skeleton's «grounds_headings»."""
    pats = [re.compile(p, re.IGNORECASE) for p in skeleton().get("grounds_headings") or []]
    return any(p.search(str(s.get("heading") or "")) for s in sections or [] for p in pats)


# --- the analysis' end: what the API needs for steps 3 and 4 ---------------------------------------------------------

def prepared(state: Dict[str, Any], seconds: float = 0.0, act_path: bool = False) -> Dict[str, Any]:
    """single_shot's end for the «atto» form: {"kind": "act", "state", "blueprint", "brief", "choice", "premise",
    "material" (in memory only: never saved), "answer" (the premise and the question when no act is chosen, else "")}.
    79.19.40.52: act_path -- the act asked (single_shot's «atto» form), not the opinion's offer (act_offer): the act by
    stage (ACT_CHOOSE_BY_STAGE) and the build's «act_choice» line here when no act reaches the template step."""
    material = state.pop("act_material", None) or {}
    from . import request_blueprint            # 79.19.40.38 (part 3c): blueprint and posture on the title's stage
    request_blueprint.sync_stage(state)
    request_blueprint.settle_role(state)       # 79.19.40.39 (part 2b): the act table matched on the settled role
    bp = dict((state.get("intake") or {}).get("blueprint") or {})
    b = brief(state, material)
    notes_log(state, b)                        # 79.19.40.51 (part 3): what the act was given of the applied notes
    from . import act_choice                   # 79.19.40.52: the act path's own reading, with this build's switches
    on = act_path and act_choice.new_log()
    choice = choose(bp, state.get("posture") or {}, str(material.get("case") or ""),
                    **({"state": state, "act_path": True} if on else {}))
    if choice.get("act"):
        b["atto"] = choice["act"]["name"]
        if choice["act"].get("article"):        # 79.19.40.39 (part 2d): the act's governing article (the table's)
            b["atto_articolo"] = str(choice["act"]["article"])
    _vlog(ACT_EVENT, {"on": True, "asked": bp.get("asked"), "also": list(bp.get("also") or []),
                      "act_named": [a.get("name") for a in choice.get("acts") or []],
                      "table_rows": list(choice.get("rows_matched") or [])})     # 79.19.40.41 (part 1)
    lead = premise(b, bp)
    wrong = side_defects(b, "", lead)       # 79.19.40.39.1 (part 4c): the premise never states the accusation's line
    if wrong:
        _vlog(SIDE_CHECK_EVENT, {"where": "premise", "failed": wrong, "reasked": False})
        lead = premise({**b, "linea": None, "subordinata": []}, bp)
    prep = {"kind": "act", "state": state, "blueprint": bp, "brief": b, "choice": choice,
            "premise": lead, "material": material, "seconds": round(seconds, 1)}
    prep["answer"] = "" if choice.get("act") else compose(prep)
    if b.get("lato") == "difesa" and not b.get("difesa"):
        # 79.19.40.40 (part 3d): no defence ground -- the premise says so and no act is drafted
        prep["not_drafted"] = True
        prep["answer"] = lead
        # 79.19.40.41 (part 2e): the next message is read as the defence line the user indicates
        prep["pending"] = pending_of(prep, STAGE_DEFENCE)
        _vlog("act_not_drafted", {"why": "nessun motivo della difesa", "addebito": b.get("addebito") or []})
    if on and (prep.get("answer") or prep.get("not_drafted")):
        # 79.19.40.52: no template step follows -- the answer's one «act_choice» line, here
        act_choice.log_choice(act_choice.choice_line(
            prep, [], None, "", why=act_choice.WHY_NOT_DRAFTED if prep.get("not_drafted") else act_choice.WHY_QUESTION,
            asked=True))
    return prep


# --- step 4: the act on a catalogue template ----------------------------------------------------------------------------
# document_generation.py is not reworked: what it is given changes. The selection reads the act's name alone (with the
# rito's word when the name does not carry it), never the narrated message; the generator reads the brief (its facts
# and its grounds) in place of the raw message; the brief is kept with the conversation (the assistant message's
# «act_pending»), so the variants answer generates from it without a second analysis.
VARIANTS_HEAD = "Nel catalogo ci sono più modelli per «{act}»; dimmi quale preferisci (il numero o il nome):"
VARIANT_LINE = "{n}. {label}"
RITO_WORDS = {"penale": "penale", "civile": "civile", "amministrativo": "amministrativo", "lavoro": "lavoro",
              "tributario": "tributario"}
USED_TEMPLATE, USED_SKELETON, USED_VARIANTS = "template", "skeleton", "variants"
GROUNDS_IN, GROUNDS_APPENDED = "in_template", "appended"


def template_query(b: Dict[str, Any]) -> str:
    """4.1: the selection's query -- the act's name only, plus the rito's word when the name does not carry it."""
    name = " ".join(str(b.get("atto") or "").split())
    family = str(b.get("famiglia") or b.get("rito") or "")
    word = next((w for k, w in RITO_WORDS.items() if family.startswith(k)), "")
    return f"{name} {word}" if word and word not in name.lower() else name


def _candidates(result: Any) -> List[Dict[str, Any]]:
    if isinstance(result, str):
        return [] if result in ("", "unknown") else [{"key": result, "label": result, "score": None}]
    return [dict(r) for r in result or [] if isinstance(r, dict) and r.get("key")]


def variants_text(act: str, candidates: Sequence[Dict[str, Any]]) -> str:
    """The variants question with the variants listed (numbered): the list reaches the user in the answer's text
    itself, and so in the history, the logs and any replay -- not only in the response's generation_candidates."""
    return "\n".join([VARIANTS_HEAD.format(act=act)] + [
        VARIANT_LINE.format(n=i, label=(c.get("label") or c["key"]) + (f" — {c['sublabel']}" if c.get("sublabel")
                                                                       else ""))
        for i, c in enumerate(candidates, 1)])


def _sections_of(catalog: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    return list(((catalog or {}).get(key) or {}).get("sections") or [])


def _generated(b: Dict[str, Any], key: str, generate: Callable[[str, str], Dict[str, Any]],
               catalog: Dict[str, Any], grounds_text: str) -> Tuple[Dict[str, Any], str]:
    """The template's document from the brief, the grounds appended under their own heading when the template has
    no place for them (4.5). (gen, grounds) -- grounds GROUNDS_IN / GROUNDS_APPENDED."""
    gen = dict(generate(f"{FACTS_FIXED}\n\n{brief_text(b)}", key) or {})     # 79.19.40.39 (part 2d): facts fixed
    draft, cleaned = template_clean(str(gen.get("draft") or ""), b, (catalog or {}).get(key))
    draft = _note_refs_out(draft, b, cleaned)           # 79.19.40.51 (part 3, NOTES_TO_ACT)
    # 79.19.40.39.1 (part 4c): the template's draft argues the prosecution's qualification -- generated once more
    defects = side_defects(b, draft)
    if defects:
        extra = DEFENCE_REASK.format(addebito=", ".join(b.get("addebito") or [])).strip()
        again = dict(generate(f"{FACTS_FIXED}\n{extra}\n\n{brief_text(b)}", key) or {})
        draft2, cleaned2 = template_clean(str(again.get("draft") or ""), b, (catalog or {}).get(key))
        draft2 = _note_refs_out(draft2, b, cleaned2)    # 79.19.40.51 (part 3, NOTES_TO_ACT)
        still = side_defects(b, draft2)
        _vlog(SIDE_CHECK_EVENT, {"where": "template", "template": key, "failed": defects, "reasked": True,
                                 "still": still})
        if draft2.strip() and len(still) < len(defects):
            gen, draft, cleaned = again, draft2, cleaned2
    _vlog("act_template_checks", {"template": key, **{k: (len(v) if isinstance(v, list) else v)
                                                      for k, v in cleaned.items()}})
    if grounds_heading_in(_sections_of(catalog, key)) or not grounds_text.strip():
        return {**gen, "draft": draft}, GROUNDS_IN
    placed, at = place_grounds(draft, grounds_text, _sections_of(catalog, key))
    _vlog("act_grounds_placed", {"at": at, "template": key})
    return {**gen, "draft": placed}, GROUNDS_APPENDED


def template_clean(draft: str, b: Dict[str, Any], entry: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """Part 2d: the template generator's text checked as the text act is -- labels out (labels_out), then a sentence
    citing an article that is not the brief's, the act's own (the table's) or the template's own dropped
    (articles_only). (text, {labels_removed, titles_cited, articles_removed})."""
    log: Dict[str, Any] = {}
    text = labels_out(draft, log)
    text, removed = articles_only(text, _given_norms(b, template_articles(entry)))
    log["articles_removed"] = removed
    text = act_tidy(text, log)                          # 79.19.40.39.1 (part 4b): no placeholder as text
    return text, log


AT_CONCLUSIONS, AT_SIGNATURE, AT_END = "before_conclusions", "before_signature", "end"


def _patterns(key: str) -> List["re.Pattern[str]"]:
    out = []
    for p in skeleton().get(key) or []:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except re.error as exc:
            logger.warning("act_drafting: a pattern of %s does not compile: %s", key, exc)
    return out


def grounds_only(text: str) -> str:
    """79.19.40.39 (part 2e): the grounds alone -- the reply's first section only (its own «## » heading out, everything
    from a second «## » heading on out: no second title, authority, parties or facts). 79.19.40.39.1 (part 4b): tidied
    (act_tidy: no placeholder, no empty heading)."""
    body = re.sub(r"^\s*##\s*[^\n]*\n", "", text or "", count=1)
    cut = re.search(r"^\s*##\s", body, re.MULTILINE)
    return act_tidy((body[:cut.start()] if cut else body).strip())


def place_grounds(draft: str, grounds: str, sections: Sequence[Dict[str, Any]] = ()) -> Tuple[str, str]:
    """79.19.40.39 (part 2e): the appended grounds placed inside the template's act -- before the conclusions when the
    template has that section (a section heading, or a line of the draft, matching «conclusions_headings»), else as one
    section before the signature and notifications (the first line, in the draft's last half, matching
    «closing_lines»); never after them. (text, where: AT_CONCLUSIONS / AT_SIGNATURE / AT_END -- no such line found)."""
    block = f"## {GROUNDS_HEADING}\n\n{grounds.strip()}"
    lines = (draft or "").rstrip().split("\n")
    concl = _patterns("conclusions_headings")
    closing = _patterns("closing_lines")
    heads = [str(s.get("heading") or "") for s in sections or [] if any(p.search(str(s.get("heading") or ""))
                                                                       for p in concl)]

    def is_heading(line: str) -> bool:
        x = line.strip()
        return bool(x) and (x.startswith("#") or (x.startswith("**") and x.endswith("**")) or
                            (len(x) <= 60 and x.upper() == x and any(c.isalpha() for c in x)))
    start = len(lines) // 3
    at_line = None
    for i in range(start, len(lines)):
        x = lines[i].strip().strip("#*_ ").strip()
        if not x:
            continue
        if any(h and " ".join(h.lower().split()) in x.lower() for h in heads) or \
                (is_heading(lines[i]) and any(p.search(x) for p in concl)) or \
                (len(x) <= 40 and any(p.fullmatch(x.rstrip(" :.")) or p.match(x) and len(x) <= 15 for p in concl)):
            at_line = i
            break
    where = AT_CONCLUSIONS
    if at_line is None:
        where = AT_SIGNATURE
        for i in range(len(lines) // 2, len(lines)):
            if any(p.search(lines[i].strip().strip("*_# ")) for p in closing):
                at_line = i
                break
    if at_line is None:
        return "\n".join(lines + ["", block]), AT_END
    return "\n".join(lines[:at_line] + [block, ""] + lines[at_line:]), where


def _grounds_text(b: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]],
                  material: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    grounds = write_act(b, b.get("atto") or "", call, only=[skeleton().get("grounds") or "diritto"],
                        material=material)
    return grounds_only(grounds["text"] or ""), grounds     # its own heading is ours; the grounds only (part 2e)


def on_template(prep: Dict[str, Any], classify: Callable[[str], Any], generate: Callable[[str, str], Dict[str, Any]],
                catalog: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None,
                floor: Optional[float] = None) -> Dict[str, Any]:
    """Step 4 for an act chosen (prep["choice"]["act"]): {"used", "body", "line", "draft", "doc_type", "case_details",
    "sources", "candidates", "pending" (the variants: what the next turn needs), "tokens" (the text act's, when one was
    written)}. classify(query) -> the catalogue's candidates (document_generation.classify_system_template); generate
    (message, key) -> {"draft", "case_details", "sources", "doc_type"} (the API's _run_generation_sync).
    79.19.40.52 (part 1, ACT_PICK_TEMPLATE): several templates and the best one reaching act_choice.min_score() -- that
    one drafted, "head" the line naming it and the others (compose's head), "kept" the others (STAGE_ALTERNATIVES, kept
    with the answer as «act_pending»), no "pending" and no "candidates"; the variants question otherwise, as today."""
    b = prep["brief"]
    material = prep.get("material") or {}
    query = template_query(b)
    try:
        cands = _candidates(classify(query))
    except Exception as exc:            # noqa: BLE001 -- no catalogue: the act on the skeleton
        logger.warning("act_drafting: the template selection failed: %s", exc)
        cands = []
    if floor is None:
        try:
            from .template_selection import FLOOR as floor
        except Exception:               # noqa: BLE001
            floor = None
    best = cands[0].get("score") if cands else None
    out: Dict[str, Any] = {"used": "", "body": "", "line": "", "draft": "", "doc_type": "", "case_details": {},
                           "sources": [], "candidates": cands if len(cands) >= 2 else [], "pending": None,
                           "tokens": None}
    grounds = ""
    from . import act_choice
    pick = act_choice.picked(cands)         # 79.19.40.52 (part 1, ACT_PICK_TEMPLATE): None with the switch off
    if not cands:                                                       # 4.4 below the floor
        act = write_act(b, b.get("atto") or "", call, material=material)
        out.update(used=USED_SKELETON, body=act["text"], draft=act["text"], line=NO_TEMPLATE_LINE,
                   tokens={k: act[k] for k in ("calls", "split", "tokens_in", "tokens_out")})
        grounds = GROUNDS_IN
    elif len(cands) == 1:                                               # 4.2 above the floor, one template
        key = cands[0]["key"]
        gtext = ""
        if not grounds_heading_in(_sections_of(catalog, key)):
            gtext, g = _grounds_text(b, call, material)
            out["tokens"] = {k: g[k] for k in ("calls", "split", "tokens_in", "tokens_out")}
        gen, grounds = _generated(b, key, generate, catalog, gtext)
        out.update(used=USED_TEMPLATE, body=gen["draft"], draft=gen["draft"], doc_type=key,
                   case_details=gen.get("case_details") or {}, sources=gen.get("sources") or [])
    elif pick is not None:          # 79.19.40.52 (part 1): several templates, the best one reaches the score -- drafted
        gtext = ""
        if any(not grounds_heading_in(_sections_of(catalog, c["key"])) for c in cands):
            gtext, g = _grounds_text(b, call, material)       # the others may be drafted later from the same brief
            out["tokens"] = {k: g[k] for k in ("calls", "split", "tokens_in", "tokens_out")}
        gen, grounds = _generated(b, pick["key"], generate, catalog, gtext)
        others = [c for c in cands if c.get("key") != pick["key"]]
        out.update(used=USED_TEMPLATE, body=gen["draft"], draft=gen["draft"], doc_type=pick["key"],
                   case_details=gen.get("case_details") or {}, sources=gen.get("sources") or [], candidates=[],
                   head=act_choice.pick_line(pick, cands))
        out["kept"] = {"stage": STAGE_ALTERNATIVES, "brief": b, "premise": prep.get("premise") or "",
                       "choice": prep.get("choice") or {}, "used": pick["key"],
                       "candidates": [{k: c.get(k) for k in ("key", "label", "sublabel", "codice", "score")}
                                      for c in others],
                       "grounds_text": gtext, "query": query}
    else:                                                               # the variants question, as today
        gtext = ""
        if any(not grounds_heading_in(_sections_of(catalog, c["key"])) for c in cands):
            gtext, g = _grounds_text(b, call, material)       # written now, while the analysis' material is in memory
            out["tokens"] = {k: g[k] for k in ("calls", "split", "tokens_in", "tokens_out")}
        out.update(used=USED_VARIANTS, body=variants_text(b.get("atto") or "", cands))
        out["pending"] = {"stage": STAGE_VARIANTS, "brief": b, "premise": prep.get("premise") or "",
                          "choice": prep.get("choice") or {},
                          "candidates": [{k: c.get(k) for k in ("key", "label", "sublabel", "codice", "score")}
                                         for c in cands],
                          "grounds_text": gtext, "query": query}
    _vlog("act_template", {"query": query, "best": best, "floor": floor, "used": out["used"],
                           "candidates": [c["key"] for c in cands], "grounds": grounds or None,
                           **({"picked": pick["key"]} if pick is not None else {})})
    if act_choice.new_log():        # 79.19.40.52: the answer's one «act_choice» line
        act_choice.log_choice(act_choice.choice_line(prep, cands, pick, out["used"]))
    return out


def picked(pending: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
    """The variants answer: a candidate picked by its number («2», «il secondo»?) or its label in the message; None
    when the message picks none (another request). 79.19.40.52 (STAGE_ALTERNATIVES: the others after an act drafted on
    the best template): by its label only (the line lists no numbers), by its sublabel too when two share the label."""
    cands = (pending or {}).get("candidates") or []
    low = " ".join((message or "").lower().split())
    if not cands or not low:
        return None
    alternatives = (pending or {}).get("stage") == STAGE_ALTERNATIVES
    m = re.fullmatch(r"\W*(?:il\s+|la\s+|numero\s+|n\.?\s*)?(\d{1,2})\W*", low)
    if m and 1 <= int(m.group(1)) <= len(cands) and not alternatives:
        return cands[int(m.group(1)) - 1]
    hits = [c for c in cands if str(c.get("label") or "").strip() and str(c["label"]).lower() in low]
    if alternatives and len(hits) > 1:      # 79.19.40.52: two others sharing a label -- told apart by the sublabel
        hits = [c for c in hits if str(c.get("sublabel") or "").strip() and str(c["sublabel"]).lower() in low]
    hits = hits or [c for c in cands if str(c.get("key") or "").lower() in low]
    return hits[0] if len(hits) == 1 else None


# --- 79.19.40.39 (part 2c / 2f): the reply to a pending question read first as its answer --------------------------------
STAGE_VARIANTS, STAGE_QUESTION, STAGE_OFFER = "variants", "act_question", "offer"
STAGE_DEFENCE = "defence_line"          # 79.19.40.41 (part 2e): after act_not_drafted, the user's defence line
# 79.19.40.52 (part 1, ACT_PICK_TEMPLATE): an act drafted on the best template, the others kept -- a next message naming
# one of them drafts it from the same brief (as the variants' answer); a message naming none goes on as any message
STAGE_ALTERNATIVES = "alternatives"
REASK_LEAD = "Per redigere l'atto mi serve la tua scelta."                  # «bozza»
REASK_DEFENCE = ("Per redigere l'atto mi serve la linea difensiva da sostenere: indica la norma (ad esempio "
                 "«art. 62 n. 6 c.p.») oppure la tesi in una frase.")                    # «bozza» (79.19.40.41, 2e)
_NO_LINE_RE = re.compile(r"^\W*(?:no|non\s+so|non\s+saprei|boh|nessuna|niente|non\s+lo\s+so|vedi\s+tu|decidi\s+tu|"
                         r"fai\s+tu)\b[\W\w]{0,20}$", re.IGNORECASE)                    # «bozza» (79.19.40.41, 2e)
DEFENCE_MAX_CHARS = 400
OFFER_LINE = "Se vuoi, posso redigere l'atto adatto a questa posizione: rispondi «sì» oppure indicami quale atto."
OFFER_LINE_NAMED = "Se vuoi, posso redigere {name}: rispondi «sì» per procedere oppure indicami un altro atto."
_YES_RE = re.compile(r"^\W*(?:s[iì]|certo|ok(?:ay)?|va\s+bene|procedi|prosegui|redigil[oa]|redigi|fallo|sì\s+grazie|si\s+"
                     r"grazie|d['’]accordo)\b[\W\w]{0,30}$", re.IGNORECASE)
_ORDINALS = {"primo": 1, "prima": 1, "secondo": 2, "seconda": 2, "terzo": 3, "terza": 3, "quarto": 4, "quarta": 4,
             "quinto": 5, "quinta": 5}


def pending_of(prep: Dict[str, Any], stage: str) -> Dict[str, Any]:
    """The pending question kept with the assistant message (never the material: in memory only) -- the brief, the
    premise, the choice and the stage («act_question»: no act chosen; «offer»: an opinion's offer of the act)."""
    return {"stage": stage, "brief": dict(prep.get("brief") or {}), "premise": str(prep.get("premise") or ""),
            "choice": dict(prep.get("choice") or {}), "candidates": []}


def answered(pending: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
    """The act a reply names for a pending question ({name, article, why, by}), None when it names none: a number or
    an ordinal among the choice's acts, one of their names, «sì» when the choice holds exactly one act (the offer), or
    an act's own name (request_blueprint.act_reading on «Si rediga » + the reply). The variants stage: None (picked)."""
    p = pending or {}
    if p.get("stage") not in (STAGE_QUESTION, STAGE_OFFER):
        return None
    acts = [a for a in (p.get("choice") or {}).get("acts") or [] if isinstance(a, dict) and a.get("name")]
    low = " ".join((message or "").lower().split())
    if not low:
        return None
    m = re.fullmatch(r"\W*(?:il\s+|la\s+|l['’]\s*|numero\s+|n\.?\s*)?(\d{1,2}|" + "|".join(_ORDINALS) + r")\W*", low)
    if m and acts:
        n = int(m.group(1)) if m.group(1).isdigit() else _ORDINALS[m.group(1)]
        if 1 <= n <= len(acts):
            return {**acts[n - 1], "by": "numero"}
    hits = [a for a in acts if str(a["name"]).lower() in low]
    if len(hits) == 1:
        return {**hits[0], "by": "nome"}
    if _YES_RE.match(low) and len(acts) == 1:
        return {**acts[0], "by": "sì"}
    from . import request_blueprint
    got = request_blueprint.act_reading(f"Si rediga {message}")
    if got.get("named") and got.get("name") and len(low.split()) <= int(
            request_blueprint.kinds_data().get("act_max_words") or 8) + 3:
        return {"name": got["name"], "article": "", "why": "", "by": "nome dell'atto"}
    return None


def defence_answer(pending: Dict[str, Any], message: str) -> Optional[Dict[str, str]]:
    """79.19.40.41 (part 2e): the defence line a reply to act_not_drafted indicates -- {norma, tesi}: the first article
    it cites (citations.article_refs; the rest of the reply its thesis), else a short reply of its own words (at least
    two words, at most DEFENCE_MAX_CHARS: a longer one is a case of its own) as the thesis; None when it indicates none
    («sì», «no», «non so», an empty reply)."""
    if (pending or {}).get("stage") != STAGE_DEFENCE:
        return None
    text = " ".join((message or "").split())
    if not text or _YES_RE.match(text) or _NO_LINE_RE.match(text):
        return None
    from . import citations
    try:
        refs = citations.article_refs(text)
    except Exception:           # noqa: BLE001 -- no article read
        refs = []
    if refs:
        norma = citations.label(refs[0])
        tesi = re.sub(r"\b(?:art(?:icol[oi])?\.?|artt\.)\s*\d[^,;.]*", "", text, flags=re.IGNORECASE).strip(" ,;.:-")
        return {"norma": norma, "tesi": tesi if len(tesi.split()) >= 3 else ""}
    if len(text.split()) < 2 or len(text) > DEFENCE_MAX_CHARS:
        return None
    return {"norma": "", "tesi": text.rstrip(".")}


def from_defence(pending: Dict[str, Any], line: Dict[str, str]) -> Dict[str, Any]:
    """79.19.40.41 (part 2e): the prep the act is drafted from on the user's defence line -- the kept brief with the line
    as its defence ground (first motivo, the others subordinate), the premise again; the kept choice (its act, or the
    question when it holds none)."""
    b = dict(pending.get("brief") or {})
    norma, tesi = str(line.get("norma") or ""), str(line.get("tesi") or "")
    b["difesa"] = {"norma": norma, "tesi": tesi, "fatti": []}
    b["linea"] = dict(b["difesa"])
    b["difesa_da"] = "utente"
    if norma:
        others = [g for g in b.get("motivi") or [] if not _same(g.get("norma"), norma)]
        b["motivi"] = [{"via": "principale", "norma": norma, "tesi": tesi, "fatti": [], "pronunce": []}] + \
            [{**g, "via": "subordinata"} for g in others]
        b["approvati"] = [x for x in b.get("approvati") or [] if not _same(x, norma)]
    choice = dict(pending.get("choice") or {})
    prep = {"kind": "act", "brief": b, "choice": choice, "premise": premise(b), "material": {}, "answer": ""}
    if not choice.get("act"):
        prep["answer"] = compose(prep)
    _vlog("act_defence_line", {"norma": norma or None, "tesi": tesi[:120], "act": (choice.get("act") or {}).get(
        "name") or None})
    return prep


def reask(pending: Dict[str, Any]) -> str:
    """The pending question again (no answer in the reply, no case of its own): the variants' list, the acts' list or
    the open question, or the offer. 79.19.40.41 (part 2e): the defence line's question (REASK_DEFENCE)."""
    p = pending or {}
    if p.get("stage") == STAGE_DEFENCE:
        return REASK_DEFENCE
    if p.get("stage") == STAGE_VARIANTS:
        b = p.get("brief") or {}
        return "\n\n".join([REASK_LEAD, variants_text(b.get("atto") or "", p.get("candidates") or [])])
    if p.get("stage") == STAGE_OFFER:
        return "\n\n".join([REASK_LEAD, offer_line(p.get("choice") or {})])
    return "\n\n".join([REASK_LEAD, ask_text(p.get("choice") or {})])


def offer_line(choice: Dict[str, Any]) -> str:
    """79.19.40.39 (part 2f): the opinion's closing line offering the act -- naming it when the table gives exactly
    one."""
    acts = [a for a in (choice or {}).get("acts") or [] if isinstance(a, dict) and a.get("name")]
    return OFFER_LINE_NAMED.format(name=acts[0]["name"]) if len(acts) == 1 else OFFER_LINE


def from_answer(pending: Dict[str, Any], act: Dict[str, Any]) -> Dict[str, Any]:
    """The prep on_template drafts from, for the act the reply named: the kept brief with its act (and the table's
    governing article), the choice now holding that act."""
    b = dict(pending.get("brief") or {})
    b["atto"] = str(act["name"])
    if act.get("article"):
        b["atto_articolo"] = str(act["article"])
    else:
        b.pop("atto_articolo", None)
    source = SOURCE_TABLE if act.get("article") and act.get("why") else SOURCE_NAMED
    acts = [{k: act.get(k, "") for k in ("name", "article", "why")}]
    choice = {"source": source, "rows_matched": [], "acts": acts, "act": acts[0]}
    _vlog("act_pending_answered", {"stage": pending.get("stage"), "act": act["name"], "by": act.get("by")})
    return {"kind": "act", "brief": b, "choice": choice, "premise": str(pending.get("premise") or ""),
            "material": {}, "answer": ""}


def from_pending(pending: Dict[str, Any], key: str, generate: Callable[[str, str], Dict[str, Any]],
                 catalog: Dict[str, Any]) -> Dict[str, Any]:
    """4.3: the variants answer -- the template picked, generated from the kept brief; no analysis runs again."""
    b = pending["brief"]
    gen, grounds = _generated(b, key, generate, catalog, str(pending.get("grounds_text") or ""))
    _vlog("act_template", {"query": pending.get("query") or template_query(b), "best": None, "floor": None,
                           "used": USED_TEMPLATE, "candidates": [key], "grounds": grounds, "turn": "variants"})
    return {"used": USED_TEMPLATE, "body": gen["draft"], "line": "", "draft": gen["draft"], "doc_type": key,
            "case_details": gen.get("case_details") or {}, "sources": gen.get("sources") or [], "candidates": [],
            "pending": None, "tokens": None}
