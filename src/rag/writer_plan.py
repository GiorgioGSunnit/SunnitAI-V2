"""79.19.40.59 (part 5, WRITER_PLAN, default off): the writer writes from a plan of outcomes code builds.

The outcomes (plan): the applied notes' branches (distinction_notes.branches_of, the branch record's facts), at most
OUTCOMES_MAX; none, the client's line and the subordinate lines (their elements as the line step read them). Each
outcome: {lead, label, facts [{fact, state «accertato» (with the sentence id) | «non indicato»}], companions (part 4,
when on), risk (where code computes it: the pena of the procedural store, lawyer_method.charge_pena; the
procedibility, state «offence_procedure»)}.

The order (order_by): first the outcome the notes settle -- a chosen branch, or, with NOTE_LEAD_ONLY or
NOTE_BRANCH_BOUND, the line's lead (the branch no longer removes the others: they follow). Then: the client accused
(CLIENT_POSITION «accusato», else the settled side the defence in a penal matter) -- the lighter offence first
(posture.max_pena, the heavier_than_charge comparison; unknown last); otherwise the outcomes with every fact met first,
then by the facts met.

The writer (opinion_writer.write): the plan's block (block) and the rule (RULE) -- one section per outcome (facts for
and against, the rule, what the client argues, what they risk, what follows), the answers to the questions each in a
paragraph of its own, the move from the position. One call. With the plan, WRITER_MUST_USE's, WRITER_LINE_HOLDS's and
REMEDY_BY_STAGE's rewrite and SECONDARY_ARGUED's addendum do not run (rewrites_skipped); the claims, citations and
rulings checks stay. The check (missing): each outcome has a section (must_use.sections) citing its lead; one missing,
the whole call asked once more naming the missing outcomes (REASK); then the answer goes out as written.

Logged «writer_plan» once per answer: {outcomes [{lead, label, facts, companions, risk}], order_by, sections_found,
reasked, rewrites_skipped}. Every printed line and instruction a draft («bozza», docs/copy_review.md).

79.19.40.60 (part 5, OUTCOMES_NEED_FACT, default off; needs WRITER_PLAN): an outcome needs something behind it -- a
note's branch only with at least one of its «when» facts met, a subordinate of the line step only with a fit «si»
citing a sentence id (state «applicability» judgments, cita_fatti); the first outcome (the chosen branch, the line) and
the client's line are exempt. An outcome that fails is not written (logged dropped_outcomes [{lead, why}]); then
OUTCOMES_MAX. The rule asks one section per outcome headed «ESITO n — label — art. …» (RULE_HEADINGS), and the single
re-ask also fires when the body holds no «ESITO» heading though the plan holds two outcomes or more (REASK_LAYOUT);
logged layout_found. 79.19.40.60 (part 7, WRITER_LENGTH): WRITER_OUTCOME_MIN_WORDS above 0 -- each outcome section asked
for at least that many words (RULE_MIN_WORDS), from the facts for and against and the companions; no check enforces it.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "WRITER_PLAN"
EVENT = "writer_plan"
KEY = "writer_plan"
MATERIAL = "outcome"
MAX_SETTING = "OUTCOMES_MAX"
MAX_DEFAULT = 3
MET, NOT_STATED = "accertato", "non indicato"
BY_CHOSEN, BY_LINE = "ramo_scelto", "linea_della_nota"
BY_PENA, BY_FACTS = "pena_minore_prima", "fatti_accertati"
LINE_LABEL = {"main": "linea principale", "sub": "linea subordinata"}                              # «bozza»
OUTCOME_STATUS = "esito del piano: {label}"                                                         # «bozza»
BLOCK_HEAD = "PIANO DEL PARERE (una sezione per ciascun esito, in quest'ordine):"                   # «bozza»
BLOCK_OUTCOME = "ESITO {n} — {label} — art. {lead}"                                                 # «bozza»
BLOCK_FACTS = "- fatti: {facts}"                                                                    # «bozza»
BLOCK_FACT_MET = "{fact}: accertato ({sentence})"                                                   # «bozza»
BLOCK_FACT_NOT = "{fact}: non indicato nel caso"                                                    # «bozza»
BLOCK_COMPANIONS = "- articoli collegati: {articles}"                                               # «bozza»
BLOCK_RISK = "- rischio: {risk}"                                                                    # «bozza»
RISK_PENA = "pena {pena}"                                                                           # «bozza»
RISK_PROC = "procedibilità {proc}"                                                                  # «bozza»
BLOCK_MOVE = "MOSSA DALLA POSIZIONE: {move}"                                                        # «bozza»
MOVE_TEXT = "l'assistito è {client_is} in un {kind} {state}; chiede di {wants}"                     # «bozza»
WANTS_WORDS = {"resistere": "resistere", "nuova_azione": "promuovere una nuova azione",
               "solo_parere": "avere soltanto un parere"}                                           # «bozza»
KIND_WORDS = {"causa_civile": "causa civile", "ricorso_amministrativo": "ricorso amministrativo",
              "procedimento_penale": "procedimento penale", "esecuzione": "procedimento esecutivo",
              "altro": "procedimento", "pretesa": "pretesa fuori da un procedimento"}         # .60: «pretesa»                                                               # «bozza»
STATE_WORDS = {"pendente": "pendente", "deciso": "già deciso", "solo_annunciato": "soltanto annunciato",
               "nessuno": "non ancora avviato"}                                                   # .60: «nessuno»  # «bozza»
RULE = ("\n\nScrivi il parere seguendo il PIANO DEL PARERE: una sezione per ciascun esito, nell'ordine dato, "
        "intitolata con l'esito e il suo articolo; in ciascuna i fatti a favore e contro, la norma, che cosa sostiene "
        "l'assistito, che cosa rischia, che cosa ne segue. Poi rispondi a ciascuna domanda posta in un paragrafo "
        "distinto. Chiudi con la mossa che la posizione dell'assistito consente.")                    # «bozza»
REASK = ("Nella stesura precedente manca la sezione per: {missing}. Scrivi di nuovo il parere intero, con una sezione "
         "per ciascun esito del piano.")                                                             # «bozza»
REASK_ITEM = "ESITO {n} — {label} (art. {lead})"                                                    # «bozza»
NEED_FACT_FLAG = "OUTCOMES_NEED_FACT"         # 79.19.40.60 (part 5)
DROP_NO_FACT = "nessun fatto del ramo accertato"                                                   # «bozza» (log)
DROP_NO_FIT = "linea subordinata senza fit «si» con frase citata"                                  # «bozza» (log)
DROP_OVER_MAX = "oltre OUTCOMES_MAX"                                                                # «bozza» (log)
RULE_HEADINGS = (" Intitola ogni sezione esattamente come nel piano, «ESITO n — esito — art. …», su una riga propria "
                 "preceduta da «## ».")                                                             # «bozza»
REASK_LAYOUT = ("Nella stesura precedente mancano le sezioni del piano. Scrivi di nuovo il parere intero, con una "
                "sezione per ciascun esito, intitolata «ESITO n — esito — art. …» come nel piano.")  # «bozza»
MIN_WORDS_SETTING = "WRITER_OUTCOME_MIN_WORDS"                # 79.19.40.60 (part 7, WRITER_LENGTH)
RULE_MIN_WORDS = (" Ogni sezione di esito ha almeno {n} parole, costruite dai fatti a favore e contro e dagli articoli "
                  "collegati, mai ripetendo.")                                                      # «bozza»
# 79.19.40.62 (part 1, NOTE_FACT_STATES with WRITER_PLAN): each note outcome's standing, printed after its facts line,
# and one sentence after the rule when the plan holds a conditional outcome
STANDING_MET, STANDING_COND, STANDING_CONTRA = "accertato", "condizionato", "contradicted"
BLOCK_STANDING_MET = "- stato: accertato dai fatti del caso"                                        # «bozza»
BLOCK_STANDING_COND = "- stato: condizionato; da accertare: {facts}"                                # «bozza»
BLOCK_STANDING_COND_BARE = "- stato: condizionato"                                                  # «bozza»
BLOCK_CONTRARY = "- fatti contrari enunciati: {facts}"                                              # «bozza»
BLOCK_CONTRARY_ITEM = "{fact} ({sentence})"                                                         # «bozza»
RULE_CONDITIONAL = (" Per ogni esito condizionato indica il fatto da accertare, che cosa segue se è accertato e che "
                    "cosa segue se non lo è. Indica comunque la posizione oggi più solida sui fatti enunciati: è il "
                    "primo esito del piano. Non presentare un esito condizionato come conclusione accertata.")  # «bozza»
SKIPPABLE = (("WRITER_MUST_USE", "must_use", "enabled"), ("WRITER_LINE_HOLDS", "must_use", "line_holds_on"),
             ("REMEDY_BY_STAGE", "remedy_by_stage", "enabled"), ("SECONDARY_ARGUED", "secondary_argued", "enabled"))


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def need_fact() -> bool:
    """79.19.40.60 (part 5): OUTCOMES_NEED_FACT, with WRITER_PLAN on."""
    from .feature_flags import enabled as _enabled
    return enabled() and _enabled(NEED_FACT_FLAG, False)


def outcome_min_words() -> int:
    """79.19.40.60 (part 7): WRITER_OUTCOME_MIN_WORDS with WRITER_LENGTH on (0: no floor); 0 otherwise."""
    from . import writer_length
    if not writer_length.enabled():
        return 0
    try:
        return max(0, int(os.getenv(MIN_WORDS_SETTING, "0") or 0))
    except ValueError:
        return 0


def rule(plan: Optional[Dict[str, Any]]) -> str:
    """The plan's rule: RULE, with OUTCOMES_NEED_FACT the headings asked, with WRITER_OUTCOME_MIN_WORDS the floor; ""
    with no plan."""
    if not plan:
        return ""
    out = RULE
    if need_fact():
        out += RULE_HEADINGS
    n = outcome_min_words()
    if n:
        out += RULE_MIN_WORDS.format(n=n)
    if any((o.get("standing") or {}).get("state") == STANDING_COND for o in plan.get("outcomes") or []):
        out += RULE_CONDITIONAL         # 79.19.40.62 (part 1): only with a conditional outcome
    return out


def outcomes_max() -> int:
    """env OUTCOMES_MAX, else MAX_DEFAULT (at least 1)."""
    try:
        return max(1, int(os.getenv(MAX_SETTING, str(MAX_DEFAULT))))
    except ValueError:
        return MAX_DEFAULT


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("writer_plan: %s not logged", event, exc_info=True)


def _same(a: Any, b: Any) -> bool:
    from .secondary_argued import _same as same
    return same(a, b)


# --- the outcomes -----------------------------------------------------------------------------------------------------



def note_outcomes(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The applied notes' branches as outcomes, each with its facts' state; «chosen» on the chosen one."""
    from . import distinction_notes as dn
    from .secondary_argued import applied_notes
    rec = (state or {}).get(dn.BRANCHES_KEY) if isinstance((state or {}).get(dn.BRANCHES_KEY), dict) else {}
    per = rec.get("per_note") or {}
    out: List[Dict[str, Any]] = []
    for note in applied_notes(state):
        branches = dn.branches_of(note)
        if not branches:
            continue
        nid = str(note.get("id") or "")
        got = per.get(nid) or {}
        for b in branches:
            said = ((got.get("branches") or {}).get(b["id"]) or {}).get("when") or {}
            facts = []
            for j, w in enumerate(b["when"], 1):
                sid = str(said.get(f"W{j}") or dn.NO)
                met = sid != dn.NO
                facts.append({"fact": str(w), "state": MET if met else NOT_STATED, "sentence": sid if met else ""})
            if any(_same(b["lead"], o["lead"]) for o in out):
                continue
            out.append({"lead": str(b["lead"]), "label": str(b["label"]), "facts": facts, "note": nid,
                        "branch": b["id"], "chosen": got.get("chosen") == b["id"]})
            if dn.states_on():          # 79.19.40.62 (part 1): the outcome's standing
                out[-1]["standing"] = standing(note, b, out[-1], state)
    return out


def standing(note: Dict[str, Any], branch: Dict[str, Any], outcome: Dict[str, Any], state: Dict[str, Any]
             ) -> Dict[str, Any]:
    """{state accertato | condizionato, depends_on [the note's unknown core facts, the branch's unknown «when» facts],
    contradicted [{fact, sentence}: the soft contrary facts found]} -- accertato: the chosen branch of a full note."""
    from . import distinction_notes as dn
    run = state.get(dn.EACH_RUN) if isinstance(state.get(dn.EACH_RUN), dict) else {}
    entry = (run.get("per_note") or {}).get(str(note.get("id") or "")) or {}
    contradicted = [{"fact": str(x.get("fact") or ""), "sentence": str(x.get("sentence") or "")}
                    for x in entry.get("contradicted_soft") or []]
    if outcome.get("chosen") and entry.get("state") == dn.FULL:
        return {"state": STANDING_MET, "depends_on": [], "contradicted": contradicted}
    facts, _ = dn.facts_of(note)
    depends = [facts[int(k[1:]) - 1] for k in entry.get("depends_on") or [] if 0 < int(k[1:]) <= len(facts)]
    depends += [f["fact"] for f in outcome.get("facts") or [] if f.get("state") != MET]
    return {"state": STANDING_COND, "depends_on": list(dict.fromkeys(depends)), "contradicted": contradicted}


def line_outcomes(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The client's line and the subordinate lines as outcomes, their elements as facts."""
    from . import must_use, secondary_argued
    from .opinion_writer import _analyses, _key
    main = must_use.client_line(verified, state)[0]
    out: List[Dict[str, Any]] = []
    for label, kind in ([(main, "main")] if main else []) + [(x, "sub") for x in
                                                             secondary_argued.subordinate_labels(state, verified)]:
        if any(_same(label, o["lead"]) for o in out):
            continue
        items = next((v for _, a in _analyses(verified) for k, v in (a.get("elementi") or {}).items()
                      if _key(str(k)) == _key(label)), None) or []
        facts = []
        for e in items:
            if not isinstance(e, dict):
                continue
            esito = str(e.get("esito") or "da_provare")
            ids = [str(x) for x in e.get("cita_fatti") or []]
            met = esito != "da_provare" and bool(ids)
            facts.append({"fact": " ".join(str(e.get("elemento") or e.get("testo") or "").split())[:200],
                          "state": MET if met else NOT_STATED, "sentence": ids[0] if met else ""})
        out.append({"lead": str(label), "label": LINE_LABEL[kind], "facts": facts, "chosen": False})
    return out


def risk(label: str, state: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """{pena, procedibilita} where code computes them ({} none)."""
    from . import lawyer_method
    out: Dict[str, str] = {}
    try:
        pena, _ = lawyer_method.charge_pena(label, rows or [])
    except Exception:           # noqa: BLE001 -- no store: no pena said
        pena = ""
    if pena:
        out["pena"] = " ".join(str(pena).split())
    number, _, code = str(label or "").partition(" ")
    facts = (((state or {}).get("offence_procedure") or {}).get(number) or {}).get("facts") or {} \
        if code.strip() == "c.p." else {}
    proc = facts.get("procedibilita") if isinstance(facts, dict) else None
    if proc:
        out["procedibilita"] = proc if isinstance(proc, str) else str(proc.get("value") or proc.get("valore") or proc) \
            if isinstance(proc, dict) else str(proc)
    return out


def accused(state: Dict[str, Any]) -> bool:
    from . import client_position, request_blueprint
    if client_position.role_side(state) is not None:     # 79.19.40.61 (A4): a third party with the accused too
        return client_position.client_is_now(state) == "accusato" or client_position.resists_in_penal(state)
    got = request_blueprint.settled_role(state) or {}
    from .analysis_step import SIDE_DEFENCE
    return got.get("side") == SIDE_DEFENCE and str(got.get("family") or "").startswith("penale")


def order(outcomes: List[Dict[str, Any]], state: Dict[str, Any], verified: Optional[Dict[str, Any]],
          rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """{outcomes (ordered), order_by [why the first, the rule]}."""
    from . import distinction_notes as dn, line_step, must_use, posture as posture_mod
    from .feature_flags import enabled as flag
    pinned = next((o for o in outcomes if o.get("chosen")), None)
    by: List[str] = []
    if pinned is not None:
        by.append(BY_CHOSEN)
    elif flag(line_step.LEAD_ONLY_FLAG, False) or dn.bound_on():
        line = must_use.client_line(verified, state)[0]
        pinned = next((o for o in outcomes if line and _same(o["lead"], line)), None)
        if pinned is not None:
            by.append(BY_LINE)
    rest = [o for o in outcomes if o is not pinned]
    if accused(state):
        def pena(o: Dict[str, Any]) -> float:
            p = posture_mod.max_pena(o["lead"], rows or [])
            return float("inf") if p is None else p
        known = {id(o): posture_mod.max_pena(o["lead"], rows or []) is not None for o in rest}
        rest = sorted(rest, key=lambda o: (not known[id(o)], pena(o)))
        by.append(BY_PENA)
    else:
        def count(o: Dict[str, Any]) -> int:
            return sum(1 for f in o["facts"] if f["state"] == MET)
        rest = sorted(rest, key=lambda o: (not (o["facts"] and count(o) == len(o["facts"])), -count(o)))
        by.append(BY_FACTS)
    return {"outcomes": ([pinned] if pinned is not None else []) + rest, "order_by": by}


def move(state: Dict[str, Any]) -> str:
    """The move from the client's position (CLIENT_POSITION verified); "" otherwise."""
    from . import client_position
    if client_position.role_side(state) is None:
        return ""
    rec = state.get(client_position.KEY) or {}
    p = rec.get("primary") if rec.get("verified") else None
    if not p:
        return ""
    wants = " e ".join(WANTS_WORDS.get(w, w) for w in rec.get("wants") or []) or WANTS_WORDS["solo_parere"]
    return MOVE_TEXT.format(client_is=p["client_is"], kind=KIND_WORDS.get(p["kind"], p["kind"]),
                            state=STATE_WORDS.get(p["state"], p["state"]), wants=wants)


def fit_grounded(state: Dict[str, Any], label: str) -> bool:
    """79.19.40.60 (part 5): the fit said «si» for the article citing at least one sentence id (its judgments'
    cita_fatti; else a verified verdict whose why cites them)."""
    import re
    fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
    for j in fit.get("judgments") or []:
        if isinstance(j, dict) and _same(j.get("article"), label) and str(j.get("fit") or "").lower() in ("si", "sì") \
                and any(re.fullmatch(r"[SR]\d+", str(x)) for x in j.get("cita_fatti") or []):
            return True
    for k, v in (fit.get("verdicts") or {}).items():
        if isinstance(v, dict) and _same(k, label) and str(v.get("fit") or "").lower() in ("si", "sì") and \
                re.search(r"cita_fatti:\s*[SR]\d+", str(v.get("why") or "")):
            return True
    return False


def need_filter(outcomes: List[Dict[str, Any]], state: Dict[str, Any]) -> Tuple[List[Dict[str, Any]],
                                                                                List[Dict[str, str]]]:
    """79.19.40.60 (part 5): (the outcomes kept, dropped [{lead, why}]) -- the first and the client's line exempt; a
    branch with no «when» fact met out; a subordinate line with no grounded fit «si» out."""
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, str]] = []
    for i, o in enumerate(outcomes):
        why = ""
        if i == 0 or o.get("label") == LINE_LABEL["main"]:
            pass
        elif o.get("branch"):
            if not any(f.get("state") == MET for f in o.get("facts") or []):
                why = DROP_NO_FACT
        elif o.get("label") == LINE_LABEL["sub"] and not fit_grounded(state, o["lead"]):
            why = DROP_NO_FIT
        if why:
            dropped.append({"lead": o["lead"], "why": why})
        else:
            kept.append(o)
    return kept, dropped


def build(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]]
          ) -> Optional[Dict[str, Any]]:
    """The plan {outcomes, order_by, move}; None with the switch off, the institutes form or no outcome."""
    if not enabled() or not isinstance(state, dict):
        return None
    from .opinion_writer import istituti_form
    if istituti_form(state):
        return None
    found = note_outcomes(state) or line_outcomes(state, verified)
    if not found:
        return None
    got = order(found, state, verified, rows)
    ordered, dropped = (need_filter(got["outcomes"], state) if need_fact() else (got["outcomes"], None))
    outs = ordered[:outcomes_max()]
    if dropped is not None:             # 79.19.40.60 (part 5): over the cap, said too
        dropped += [{"lead": o["lead"], "why": DROP_OVER_MAX} for o in ordered[outcomes_max():]]
    for o in outs:
        o["risk"] = risk(o["lead"], state, rows)
        o["companions"] = []
    out = {"outcomes": outs, "order_by": got["order_by"], "move": move(state)}
    if dropped is not None:
        out["dropped_outcomes"] = dropped
    return out


def with_companions(plan: Optional[Dict[str, Any]], groups: Optional[Dict[str, Any]]) -> None:
    """Part 4's companions on each outcome (by its lead)."""
    if not plan or not groups:
        return
    for o in plan["outcomes"]:
        o["companions"] = [e["article"] for e in groups.get("companions") or [] if _same(e["main"], o["lead"])]


def into_material(given: Dict[str, Any], plan: Optional[Dict[str, Any]], held_keys: Sequence[str]) -> Dict[str, Any]:
    """The outcomes' leads no other road hands over, under «outcome» («outcome_label» {label: the outcome's label})."""
    if not plan:
        return given
    from . import distinction_notes as dn
    held = {dn.identity(x) for k in held_keys for x in given.get(k) or []}
    new, labels = [], {}
    for o in plan["outcomes"]:
        if dn.identity(o["lead"]) in held:
            continue
        held.add(dn.identity(o["lead"]))
        new.append(o["lead"])
        labels[o["lead"]] = o["label"]
    return {**given, MATERIAL: new, "outcome_label": labels} if new else given


def status(label: str, given: Dict[str, Any]) -> str:
    return OUTCOME_STATUS.format(label=(given.get("outcome_label") or {}).get(label) or "")


def block(plan: Optional[Dict[str, Any]]) -> str:
    if not plan:
        return ""
    from . import corpus_laws
    parts = [BLOCK_HEAD]
    for n, o in enumerate(plan["outcomes"], 1):
        lines = [BLOCK_OUTCOME.format(n=n, label=o["label"], lead=corpus_laws.cited_label(o["lead"]))]
        if o["facts"]:
            lines.append(BLOCK_FACTS.format(facts="; ".join(
                BLOCK_FACT_MET.format(fact=f["fact"].rstrip(".;: "), sentence=f["sentence"]) if f["state"] == MET
                else BLOCK_FACT_NOT.format(fact=f["fact"].rstrip(".;: ")) for f in o["facts"])))
        st = o.get("standing")
        if st:                          # 79.19.40.62 (part 1): after the facts line
            if st["state"] == STANDING_MET:
                lines.append(BLOCK_STANDING_MET)
            else:
                lines.append(BLOCK_STANDING_COND.format(facts="; ".join(x.rstrip(".;: ") for x in st["depends_on"]))
                             if st["depends_on"] else BLOCK_STANDING_COND_BARE)
            if st.get("contradicted"):
                lines.append(BLOCK_CONTRARY.format(facts="; ".join(BLOCK_CONTRARY_ITEM.format(
                    fact=x["fact"].rstrip(".;: "), sentence=x["sentence"]) for x in st["contradicted"])))
        if o.get("companions"):
            lines.append(BLOCK_COMPANIONS.format(articles=", ".join(
                f"art. {corpus_laws.cited_label(x)}" for x in o["companions"])))
        r = o.get("risk") or {}
        said = [RISK_PENA.format(pena=r["pena"])] if r.get("pena") else []
        said += [RISK_PROC.format(proc=r["procedibilita"])] if r.get("procedibilita") else []
        if said:
            lines.append(BLOCK_RISK.format(risk="; ".join(said)))
        parts.append("\n".join(lines))
    if plan.get("move"):
        parts.append(BLOCK_MOVE.format(move=plan["move"]))
    return "\n\n".join(parts)


def layout_found(text: str) -> bool:
    """79.19.40.60 (part 5): the body holds an «ESITO n» heading (a line of its own, «#», «*» around it allowed)."""
    import re
    return bool(re.search(r"(?im)^[ \t#*_]*ESITO\s+\d+\b", text or ""))


def layout_missing(text: str, plan: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.60 (part 5): the switch on, two outcomes or more, and no «ESITO» heading in the body."""
    return bool(plan) and need_fact() and len(plan["outcomes"]) >= 2 and not layout_found(text)


def missing(text: str, plan: Optional[Dict[str, Any]]) -> List[int]:
    """The outcomes (1-based) no section of the text cites the lead of."""
    from . import must_use
    if not plan:
        return []
    parts = must_use.sections(text)
    return [n for n, o in enumerate(plan["outcomes"], 1) if not any(must_use.present(s, o["lead"]) for s in parts)]


def reask_text(plan: Dict[str, Any], gaps: Sequence[int]) -> str:
    from . import corpus_laws
    items = [REASK_ITEM.format(n=n, label=plan["outcomes"][n - 1]["label"],
                               lead=corpus_laws.cited_label(plan["outcomes"][n - 1]["lead"])) for n in gaps]
    return REASK.format(missing="; ".join(items))


def run_check(plan: Optional[Dict[str, Any]], raw: str, messages: List[Any], limit: int,
              call: Callable[[List[Any], int], str]) -> Dict[str, Any]:
    """{raw, sections_found, reasked}: a section missing -- the whole call once more, naming it; then as written."""
    if not plan or not raw.strip():
        return {"raw": raw, "sections_found": [], "reasked": False}
    gaps = missing(raw, plan)
    n = len(plan["outcomes"])
    layout = layout_missing(raw, plan)          # 79.19.40.60 (part 5): no «ESITO» heading, two outcomes or more
    extra = {"layout_found": layout_found(raw)} if need_fact() else {}
    if not gaps and not layout:
        return {"raw": raw, "sections_found": list(range(1, n + 1)), "reasked": False, **extra}
    from langchain_core.messages import HumanMessage
    ask = reask_text(plan, gaps) if gaps else REASK_LAYOUT
    again = list(messages[:-1]) + [HumanMessage(content=f"{messages[-1].content}\n\n{ask}")]
    try:
        second = str(call(again, limit) or "")
    except Exception as exc:    # noqa: BLE001 -- the first draft goes out
        logger.warning("writer_plan: the re-ask failed: %s", exc)
        second = ""
    out = second if second.strip() else raw
    gaps2 = missing(out, plan)
    if need_fact():
        extra = {"layout_found": layout_found(out), "layout_found_first": layout_found(raw)}
    return {"raw": out, "sections_found": [k for k in range(1, n + 1) if k not in gaps2], "reasked": True,
            "missing_first": gaps, **({"missing_after": gaps2} if gaps2 else {}), **extra}


def skipped() -> List[str]:
    """The rewrites the plan stops (those whose switch is on)."""
    import importlib
    out = []
    for name, mod, fn in SKIPPABLE:
        try:
            if getattr(importlib.import_module(f"{__package__}.{mod}"), fn)():
                out.append(name)
        except Exception:       # noqa: BLE001
            continue
    return out


def log(state: Dict[str, Any], plan: Optional[Dict[str, Any]], checked: Dict[str, Any], rewrites: Sequence[str]
        ) -> None:
    if not plan:
        return
    rec = {"outcomes": [{"lead": o["lead"], "label": o["label"], "facts": o["facts"], "companions": o["companions"],
                         "risk": o.get("risk") or {}, **({"standing": o["standing"]} if "standing" in o else {})}
                        for o in plan["outcomes"]],
           "order_by": plan["order_by"], "sections_found": checked.get("sections_found") or [],
           "reasked": bool(checked.get("reasked")), "rewrites_skipped": list(rewrites)}
    for k in ("missing_first", "missing_after"):
        if checked.get(k):
            rec[k] = checked[k]
    if "dropped_outcomes" in plan:              # 79.19.40.60 (part 5)
        rec["dropped_outcomes"] = plan["dropped_outcomes"]
    for k in ("layout_found", "layout_found_first"):
        if k in checked:
            rec[k] = checked[k]
    state[KEY] = rec
    _vlog(EVENT, rec)
