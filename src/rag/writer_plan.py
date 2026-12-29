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

79.19.40.72 (LINE_CHOICE, a line chosen): one outcome per chosen article, in the lawyer's order, up to OUTCOMES_MAX
(_build_chosen); no other article is an outcome -- the old step's lines not chosen and the applied notes' leads go to
the consultation shelf (shelved, shelf_material); a chosen article is never non_sostenuto. The rule asks the ESITO
headings and that they replace the qualification / line sections (RULE_LAYOUT_CHOSEN) and, with PLAN_ASSESSED, a
VALUTAZIONE ranking the chosen line first (RULE_ASSESSMENT_CHOSEN). The check (run_check): layout_held -- every outcome
an «ESITO n» heading naming its lead, not inside a qualification / line section; valuation_first -- the first article
the VALUTAZIONE cites is the chosen line; either failing joins the single re-ask. With PLAN_QUESTIONS, the request
questions no outcome answers are plan entries (plan_questions).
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
# 79.19.40.78 (part 4, RULINGS_BY_ISSUE): a passage «sulla questione» given for an outcome its section does not cite --
# named in the same single re-ask (drafts, «bozza»)
REASK_ISSUE_ITEM = "per l'ESITO {n} (art. {lead}), {estremi}: «{passage}»"                         # «bozza»
REASK_ISSUE = ("Nella stesura precedente la sezione dell'esito non cita la pronuncia sulla questione che ti è stata "
               "data: {items}. Scrivi di nuovo il parere intero, con le stesse sezioni, usando ciascuna di queste "
               "pronunce nella sezione del suo esito dove decide o qualifica l'esito, con i suoi estremi.")  # «bozza»
REASK_ISSUE_ALSO = (" Usa inoltre, nella sezione del suo esito, dove decide o qualifica l'esito e con i suoi estremi, "
                    "la pronuncia sulla questione che ti è stata data: {items}.")                    # «bozza»
REASK_ISSUE_CHARS = 300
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
# 79.19.40.63 (PLAN_ASSESSED, default off; needs WRITER_PLAN): the line step's article always the first outcome, each
# outcome's factual basis and standing (an unsupported one listed, not a section), a closing assessment checked by code
ASSESSED_FLAG = "PLAN_ASSESSED"
STANDING_NONE = "non_sostenuto"
FIRST_TRUE, FIRST_ADDED, FIRST_NO_LINE = True, "added", "no_line"
BY_STEP_LINE = "linea_del_passo"                                                                    # (log)
LINE_LABEL_ACCUSED = "tesi dell'accusa"                                                             # «bozza»
LINE_LABEL_DEFENCE = "linea difensiva"            # 79.19.40.64 (part 2)                             # «bozza»
BY_ACCUSATION = "tesi_dell_accusa_seconda"        # 79.19.40.64 (part 2)                             # (log)
BLOCK_BASIS = "- base di fatto: {facts}"                                                            # «bozza»
BLOCK_BASIS_ITEM = "{fact} ({sentence})"                                                            # «bozza»
BLOCK_BASIS_NONE = "- base di fatto: nessun fatto enunciato"                                        # «bozza»
BLOCK_UNSUPPORTED = "ALTERNATIVE NON SOSTENUTE DAI FATTI ENUNCIATI: {items}"                        # «bozza»
BLOCK_UNSUPPORTED_ITEM = "art. {lead} (manca: {need})"                                              # «bozza»
NEED_ANY_FACT = "un fatto del caso che fondi l'art. {lead}"                                         # «bozza»
RULE_ASSESSMENT = ("\n\nChiudi con una sezione intitolata VALUTAZIONE. Indica quale esito è oggi il più solido sui "
                   "fatti enunciati (è il primo del piano) e perché; per ciascun altro esito, in una frase, quale fatto "
                   "lo farebbe prevalere; elenca i fatti mancanti o contestati che cambierebbero la conclusione. Non "
                   "presentare come accertato un esito condizionato e non trattare le alternative non sostenute come "
                   "esiti.")                                                                        # «bozza»
REASK_ASSESSMENT = ("Nella stesura precedente manca la sezione VALUTAZIONE che cita l'art. {lead} del primo esito. "
                    "Scrivi di nuovo il parere intero, chiudendo con quella sezione.")              # «bozza»
REASK_ASSESSMENT_ALSO = " Chiudi con la sezione VALUTAZIONE, che cita l'art. {lead} del primo esito."  # «bozza»
SKIPPABLE = (("WRITER_MUST_USE", "must_use", "enabled"), ("WRITER_LINE_HOLDS", "must_use", "line_holds_on"),
             ("REMEDY_BY_STAGE", "remedy_by_stage", "enabled"), ("SECONDARY_ARGUED", "secondary_argued", "enabled"))
# 79.19.40.72 (1, 6; LINE_CHOICE): the chosen line's plan -- each chosen article an outcome, in the lawyer's order; the
# step's lines and the notes' branches the lawyer did not choose on the consultation shelf («shelved»); the ESITO layout
# asked and checked; the valuation ranks the chosen line first
BY_CHOSEN_LINE = "scelta_dell_avvocato"                                                             # (log)
RULE_LAYOUT_CHOSEN = (" Le sezioni ESITO prendono il posto della qualificazione e della linea principale e subordinata "
                      "indicate sopra: non scrivere sezioni intitolate «Qualificazione», «Linea principale» o «Linea "
                      "subordinata» e non mettere una sezione ESITO dentro un'altra sezione.")           # «bozza»
REASK_LAYOUT_CHOSEN = ("Nella stesura precedente le sezioni del piano non sono nella forma chiesta. Scrivi di nuovo il "
                       "parere intero: ogni esito in una sezione propria, intitolata «ESITO n — esito — art. …» come nel "
                       "piano, su una riga preceduta da «## », non dentro un'altra sezione; nessuna sezione intitolata "
                       "«Qualificazione», «Linea principale» o «Linea subordinata».")                  # «bozza»
REASK_LAYOUT_CHOSEN_ALSO = (" Ogni esito in una sezione propria, intitolata «ESITO n — esito — art. …» come nel piano, "
                            "non dentro un'altra sezione.")                                         # «bozza»
RULE_ASSESSMENT_CHOSEN = ("\n\nChiudi con una sezione intitolata VALUTAZIONE. Metti per prima la linea scelta "
                          "dall'avvocato, art. {lead}: è la linea del parere; di' perché regge sui fatti enunciati e "
                          "quali rischi corre. Per ciascun altro esito, in una frase, che cosa aggiunge o toglie alla "
                          "linea scelta. Elenca i fatti mancanti o contestati che cambierebbero la conclusione. Non "
                          "indicare come più solido un esito diverso dalla linea scelta.")              # «bozza»
REASK_ASSESSMENT_FIRST = ("Nella stesura precedente la sezione VALUTAZIONE non mette per prima la linea scelta "
                          "dall'avvocato, art. {lead}. Scrivi di nuovo il parere intero: nella VALUTAZIONE la linea "
                          "scelta viene per prima, con i suoi rischi.")                               # «bozza»
REASK_ASSESSMENT_FIRST_ALSO = (" Nella VALUTAZIONE metti per prima la linea scelta dall'avvocato, art. {lead}, con i "
                               "suoi rischi.")                                                      # «bozza»
_SKELETON_RE = None             # compiled on first use (layout_held)
# 79.19.40.75 (4, 5; LINE_CHOICE): n2 r1633 -- art. 645 c.p.c. typed beside art. 1755 c.c. became «ESITO 2» with nothing
# to argue (with PLAN_QUESTIONS a typed procedural article goes to the procedural question's section instead; every
# typed article procedural: they stay outcomes, there is no line to argue otherwise); n2 r1610 -- artt. 934 and 177 c.c.:
# ESITO 1 the house the husband's, ESITO 2 in the community. The first chosen article is the line, the others its
# subordinates read together with it (RULE_TOGETHER); several offences in a penal case as before (penal_case).
CHOSEN_EVENT = "writer_plan_chosen"
TYPED_ALL_WHY = "ogni articolo scelto è processuale: restano esiti"                                 # «bozza» (log)
RULE_TOGETHER = (" Gli esiti dopo il primo sono subordinati alla linea scelta (art. {lead}) e si leggono insieme a essa: "  # «bozza»
                 "dove un esito subordinato porterebbe a una conclusione incompatibile con quella della linea, dillo, "
                 "di' quale prevale e perché, e non concludere in entrambi i sensi. Le risposte alle domande e la "
                 "VALUTAZIONE seguono la linea.")


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def assessed() -> bool:
    """79.19.40.63 (part 1): PLAN_ASSESSED, with WRITER_PLAN on."""
    from .feature_flags import enabled as _enabled
    return enabled() and _enabled(ASSESSED_FLAG, False)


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
    if plan.get("chosen"):              # 79.19.40.72 (6): the chosen line's layout, whatever OUTCOMES_NEED_FACT
        out += ("" if need_fact() else RULE_HEADINGS) + RULE_LAYOUT_CHOSEN
    if any((o.get("standing") or {}).get("state") == STANDING_COND for o in plan.get("outcomes") or []):
        out += RULE_CONDITIONAL         # 79.19.40.62 (part 1): only with a conditional outcome
    from . import plan_questions        # 79.19.40.72 (2, PLAN_QUESTIONS): "" with no question entry
    out += plan_questions.rule(plan)
    from . import plan_notes            # 79.19.40.75 (3, PLAN_NOTES_HIDDEN): "" off
    out += plan_notes.rule()
    if plan.get("together") and plan.get("outcomes"):  # 79.19.40.75 (5): the chosen articles do not contradict
        from . import corpus_laws
        out += RULE_TOGETHER.format(lead=corpus_laws.cited_label(plan["outcomes"][0]["lead"]))
    if assessed() and plan.get("chosen") and plan.get("outcomes"):     # 79.19.40.72 (6): the chosen line first
        from . import corpus_laws
        out += RULE_ASSESSMENT_CHOSEN.format(lead=corpus_laws.cited_label(plan["outcomes"][0]["lead"]))
    elif assessed():
        out += RULE_ASSESSMENT          # 79.19.40.63 (part 1c): the closing assessment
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


def line_outcomes(state: Dict[str, Any], verified: Optional[Dict[str, Any]], line: Optional[str] = None,
                  label_: Optional[str] = None) -> List[Dict[str, Any]]:
    """The client's line and the subordinate lines as outcomes, their elements as facts. 79.19.40.63 (PLAN_ASSESSED):
    «line» (plan_line), when given, in place of the client's line, labelled «label_» when given."""
    from . import must_use, secondary_argued
    from .opinion_writer import _analyses, _key
    main = must_use.client_line(verified, state)[0] if line is None else line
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
        out.append({"lead": str(label), "label": (label_ if kind == "main" and label_ else LINE_LABEL[kind]),
                    "facts": facts, "chosen": False})
    return out


# --- 79.19.40.63 (part 1, PLAN_ASSESSED): the plan's line, each outcome's basis and standing -------------------------

def plan_line(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """(the line step's article the plan puts first, its label or "" for the usual one): the client's line
    (must_use.client_line); when that gives none because the step fell back to its first candidate, the lead is not
    exposed or the client is accused with no defence line, the step's own «linea_principale» (the label «tesi
    dell'accusa» for the accused); ("", "") with neither."""
    from . import distinction_notes, must_use
    from .analysis_step import SIDE_DEFENCE
    line, why = must_use.client_line(verified, state)
    if line and why == must_use.LINE_HOW_DEFENCE and distinction_notes.defence_general_on() and \
            (accused(state) or ((verified or {}).get("analysis") or {}).get("side") == SIDE_DEFENCE):
        # 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL): an accused's defence line first -- accused as the plan reads it,
        # or as the line step read it (its analysis' side: the step that set the defence line)
        return line, LINE_LABEL_DEFENCE
    if line:
        return line, ""
    if why not in (must_use.LINE_NOT_FAILED, must_use.LINE_NOT_EXPOSED, must_use.LINE_NOT_ACCUSED):
        return "", ""
    lead = ((verified or {}).get("analysis") or {}).get("linea_principale") if isinstance(verified, dict) else None
    if not isinstance(lead, dict) or not lead.get("articolo"):
        return "", ""
    return str(lead["articolo"]), (LINE_LABEL_ACCUSED if why == must_use.LINE_NOT_ACCUSED else "")


def _fit_cites(state: Dict[str, Any], label: str) -> Tuple[List[str], bool, str]:
    """(the sentence ids the fit cites for the article when it said «si» or «dipende» -- its judgments' cita_fatti,
    else a verdict's «cita_fatti: …» --, whether a verified «si» cites one, the judgment's «condizione» on a
    «dipende»)."""
    import re
    fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
    ids: List[str] = []
    verified_si, cond = False, ""
    for j in fit.get("judgments") or []:
        if not isinstance(j, dict) or not _same(j.get("article"), label):
            continue
        said = str(j.get("fit") or "").lower()
        if said not in ("si", "sì", "dipende"):
            continue
        got = [str(x) for x in j.get("cita_fatti") or [] if re.fullmatch(r"[SR]\d+", str(x))]
        ids += [x for x in got if x not in ids]
        if said != "dipende" and got and j.get("state") == "verified":
            verified_si = True
        if said == "dipende" and str(j.get("condizione") or "").strip():
            cond = cond or " ".join(str(j["condizione"]).split())
    for k, v in (fit.get("verdicts") or {}).items():
        if not isinstance(v, dict) or not _same(k, label) or str(v.get("fit") or "").lower() not in ("si", "sì",
                                                                                                    "dipende"):
            continue
        m = re.search(r"cita_fatti:\s*([^|;]*)", str(v.get("why") or ""))
        got = re.findall(r"\b[SR]\d+\b", m.group(1)) if m else []
        ids += [x for x in got if x not in ids]
        if got and str(v.get("fit") or "").lower() != "dipende" and v.get("state") == "verified":
            verified_si = True
    return ids, verified_si, cond


def basis(o: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, str]]:
    """The case's facts behind an outcome [{fact, sentence}]: a note's branch -- its «when» facts met, then the note's
    supported facts (NOTE_FACT_STATES' fact_states); a line -- the sentences the fit cites for its article."""
    from . import distinction_notes as dn
    out: List[Dict[str, str]] = []
    if o.get("branch"):
        out += [{"fact": f["fact"], "sentence": f["sentence"]} for f in o.get("facts") or [] if f.get("state") == MET]
        run = state.get(dn.EACH_RUN) if isinstance(state.get(dn.EACH_RUN), dict) else {}
        entry = (run.get("per_note") or {}).get(str(o.get("note") or "")) or {}
        note = next((n for n in _notes(state) if str(n.get("id") or "") == str(o.get("note") or "")), None)
        facts = dn.facts_of(note)[0] if note else []
        for k, v in (entry.get("fact_states") or {}).items():
            if k.startswith("F") and isinstance(v, dict) and v.get("state") == dn.SUPPORTED and k[1:].isdigit() \
                    and 0 < int(k[1:]) <= len(facts):
                out.append({"fact": str(facts[int(k[1:]) - 1]), "sentence": str(v.get("sentence") or "")})
        return out
    texts = dict(dn._case_sentences(state))
    for sid in _fit_cites(state, o["lead"])[0]:
        out.append({"fact": texts.get(sid) or sid, "sentence": sid})
    return out


def _notes(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    from .secondary_argued import applied_notes
    return applied_notes(state)


def assess(o: Dict[str, Any], state: Dict[str, Any], first: bool) -> Dict[str, Any]:
    """The outcome's standing {state accertato | condizionato | non_sostenuto, depends_on, contradicted}, any outcome:
    accertato -- a note's branch every «when» fact met, the note full; a line, a verified fit «si» citing a sentence;
    condizionato -- some basis, something to establish; non_sostenuto -- no basis (never the first: condizionato, saying
    what is missing)."""
    from . import distinction_notes as dn
    base = o.get("basis") or []
    unmet = [f["fact"] for f in o.get("facts") or [] if f.get("state") != MET]
    contradicted: List[Dict[str, str]] = []
    depends: List[str] = []
    if o.get("branch"):
        run = state.get(dn.EACH_RUN) if isinstance(state.get(dn.EACH_RUN), dict) else {}
        entry = (run.get("per_note") or {}).get(str(o.get("note") or "")) or {}
        contradicted = [{"fact": str(x.get("fact") or ""), "sentence": str(x.get("sentence") or "")}
                        for x in entry.get("contradicted_soft") or []]
        note = next((n for n in _notes(state) if str(n.get("id") or "") == str(o.get("note") or "")), None)
        facts = dn.facts_of(note)[0] if note else []
        depends = [facts[int(k[1:]) - 1] for k in entry.get("depends_on") or []
                   if k[1:].isdigit() and 0 < int(k[1:]) <= len(facts)]
        full = dn._state_of(entry) == dn.FULL if entry else True     # no entry: an applied note as on .61
        met = bool(o.get("facts")) and not unmet
        if full and met:
            return {"state": STANDING_MET, "depends_on": [], "contradicted": contradicted}
    else:
        _, verified_si, cond = _fit_cites(state, o["lead"])
        if verified_si:
            return {"state": STANDING_MET, "depends_on": [], "contradicted": []}
        depends = [cond] if cond else []
    depends = list(dict.fromkeys(depends + unmet))
    if not base and not first:
        return {"state": STANDING_NONE, "depends_on": depends or [NEED_ANY_FACT.format(lead=o["lead"])],
                "contradicted": contradicted}
    if not base and not depends:
        depends = [NEED_ANY_FACT.format(lead=o["lead"])]
    return {"state": STANDING_COND, "depends_on": depends, "contradicted": contradicted}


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
    if assessed():                      # 79.19.40.63 (part 1a): the line step's article first, whatever settles
        step = plan_line(state, verified)[0]
        lined = next((o for o in outcomes if step and _same(o["lead"], step)), None)
        if lined is not None:
            pinned = lined
            by.append(BY_STEP_LINE)
        elif pinned is not None:
            by.append(BY_CHOSEN)
    elif pinned is not None:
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
    arts = chosen_list(state)           # 79.19.40.72 (1, LINE_CHOICE): the lawyer's articles, the only outcomes
    if arts:
        return _stance(_build_chosen(state, verified, rows, arts), state)
    if assessed():
        return _stance(_build_assessed(state, verified, rows), state)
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
    return _stance(out, state)


def _stance(plan: Optional[Dict[str, Any]], state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """79.19.40.74 (5, CLIENT_STANCE): each outcome its stance line (client_stance.on_plan); the plan unchanged off."""
    from . import client_stance
    if plan and client_stance.enabled():
        client_stance.on_plan(plan, state)
    return plan


def accusation(verified: Optional[Dict[str, Any]], line: str) -> str:
    """79.19.40.64 (part 2): the accusation's article beside the defence line -- the relabel's «accusa», else the
    step's «linea_principale» when it is not the defence line; "" with none."""
    from .opinion_writer import defence_lines
    got = defence_lines(verified)[0] if isinstance(verified, dict) else ""
    if not got:
        lead = ((verified or {}).get("analysis") or {}).get("linea_principale") if isinstance(verified, dict) else None
        got = str(lead.get("articolo") or "") if isinstance(lead, dict) else ""
    return "" if not got or _same(got, line) else str(got)


def _build_assessed(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]]
                    ) -> Optional[Dict[str, Any]]:
    """79.19.40.63 (part 1, PLAN_ASSESSED): the plan with the line step's article first (added when no outcome holds
    it; the line and the subordinate lines when no note gives an outcome), every outcome's basis and standing, the
    unsupported ones out of the sections («unsupported»); OUTCOMES_NEED_FACT's filter not run (need_fact_replaced)."""
    line, label = plan_line(state, verified)
    found = note_outcomes(state)
    first_is_line: Any = FIRST_NO_LINE
    if not found:
        found = line_outcomes(state, verified, line, label) if line else line_outcomes(state, verified, "")
        if line:
            first_is_line = FIRST_TRUE
    elif line:
        if any(_same(o["lead"], line) for o in found):
            first_is_line = FIRST_TRUE
        else:
            own = line_outcomes(state, verified, line, label)
            found = ([own[0]] if own else []) + found
            first_is_line = FIRST_ADDED
    # 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL): an accused with a defence line -- the charge follows it, «tesi
    # dell'accusa», never «non sostenuto»
    charge = accusation(verified, line) if label == LINE_LABEL_DEFENCE else ""
    charged = next((o for o in found if charge and _same(o["lead"], charge)), None)
    if charge and charged is None:
        own = line_outcomes(state, verified, charge, LINE_LABEL_ACCUSED)
        charged = own[0] if own else None
        if charged is not None:
            found = found + [charged]
    if not found:
        return None
    got = order(found, state, verified, rows)
    ordered = got["outcomes"]
    if charged is not None and charged in ordered and ordered.index(charged) != 1 and len(ordered) > 1 and \
            ordered[0] is not charged:
        ordered = [ordered[0], charged] + [o for o in ordered[1:] if o is not charged]
        got["order_by"] = list(got["order_by"]) + [BY_ACCUSATION]
    for i, o in enumerate(ordered):
        o["basis"] = basis(o, state)
        o["standing"] = assess(o, state, i == 0 or o is charged)
    kept = [o for o in ordered if o["standing"]["state"] != STANDING_NONE]
    unsupported = [{"lead": o["lead"], "label": o["label"], "need": o["standing"]["depends_on"]}
                   for o in ordered if o["standing"]["state"] == STANDING_NONE]
    outs = kept[:outcomes_max()]
    for o in outs:
        o["risk"] = risk(o["lead"], state, rows)
        o["companions"] = []
    out = {"outcomes": outs, "order_by": got["order_by"], "move": move(state), "first_is_line": first_is_line,
           "unsupported": unsupported, "line": line,
           **({"over_max": [o["lead"] for o in kept[outcomes_max():]]} if kept[outcomes_max():] else {}),
           **({"need_fact_replaced": True} if need_fact() else {})}
    from . import fit_passage           # 79.19.40.66 (WRITER_FIT_PASSAGE): an outcome's lead with the fit's passage
    if fit_passage.enabled():
        fit_passage.on_plan(out, state)
    return out


def chosen_list(state: Dict[str, Any]) -> List[str]:
    """79.19.40.72 (1): the articles the lawyer chose, in the order written ([] with no choice or LINE_CHOICE off)."""
    from . import line_choice
    return [str(x) for x in line_choice.chosen(state).get("articles") or [] if str(x)]


def _build_chosen(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                  arts: Sequence[str]) -> Dict[str, Any]:
    """79.19.40.72 (1): the plan on the lawyer's choice -- each chosen article an outcome in the order written (the
    first «linea principale», the others «linea subordinata»), at most OUTCOMES_MAX («over_max» the rest); no other
    article an outcome: the step's lines the choice leaves out and the applied notes' branch leads are «shelved» (the
    writer's consultation shelf). Each outcome's facts are its line elements (CHOSEN_SUPPORT: its rebuilt record's
    requisites), with PLAN_ASSESSED its basis and standing (never «non sostenuto»: a chosen article is never cut)."""
    from . import chosen_support, line_choice, plan_questions
    typed: List[str] = []
    if plan_questions.enabled():        # 79.19.40.75 (4): a procedural article the lawyer typed is no outcome
        typed = [str(a) for a in arts if plan_questions.procedural_article(a)]
        if typed and len(typed) == len(arts):
            _log_chosen({"typed_procedural": typed, "kept_as_outcomes": True, "why": TYPED_ALL_WHY})
            typed = []
    every = list(arts)
    arts = [a for a in arts if str(a) not in typed]
    outs: List[Dict[str, Any]] = []
    for i, art in enumerate(arts):
        got = line_outcomes(state, verified, art)
        o = dict(got[0]) if got else {"lead": str(art), "facts": [], "chosen": False}
        o["label"] = LINE_LABEL["main"] if i == 0 else LINE_LABEL["sub"]
        facts = chosen_support.plan_facts(state, art)
        if facts is not None:
            o["facts"] = facts
        outs.append(o)
    over = [o["lead"] for o in outs[outcomes_max():]]
    outs = outs[:outcomes_max()]
    for o in outs:
        if assessed():
            o["basis"] = basis(o, state)
            o["standing"] = assess(o, state, True)
        o["risk"] = risk(o["lead"], state, rows)
        o["companions"] = []
    shelved: List[str] = []
    for x in list(line_choice.left_out(state)) + [o["lead"] for o in note_outcomes(state)]:
        if x and not any(_same(x, a) for a in every) and not any(_same(x, y) for y in shelved):
            shelved.append(str(x))
    out: Dict[str, Any] = {"outcomes": outs, "order_by": [BY_CHOSEN_LINE], "move": move(state), "chosen": list(arts),
                           "shelved": shelved, "line": str(arts[0])}
    if assessed():
        out.update(first_is_line=FIRST_TRUE, unsupported=[])
    if over:
        out["over_max"] = over
    if typed:                           # 79.19.40.75 (4): to the procedural question's section (plan_questions.attach)
        out["typed_procedural"] = typed
        _log_chosen({"typed_procedural": typed, "kept_as_outcomes": False})
    if len(outs) >= 2 and not penal_case(state):        # 79.19.40.75 (5): the others read with the line
        out["together"] = True
    from . import fit_passage           # 79.19.40.66 (WRITER_FIT_PASSAGE): as on the plan's other path
    if fit_passage.enabled():
        fit_passage.on_plan(out, state)
    return out


def _log_chosen(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(CHOSEN_EVENT, data)
    except Exception:           # noqa: BLE001
        pass


def penal_case(state: Dict[str, Any]) -> bool:
    """79.19.40.75 (5): the case is penal -- the posture's family or rito, else intake's rito."""
    from .case_frame import PENAL_RITI
    posture = (state or {}).get("posture") if isinstance((state or {}).get("posture"), dict) else {}
    intake = (state or {}).get("intake") if isinstance((state or {}).get("intake"), dict) else {}
    return (str(posture.get("family") or "").startswith("penale") or posture.get("rito") in PENAL_RITI
            or intake.get("rito") in PENAL_RITI)


def _skeleton() -> Any:
    global _SKELETON_RE
    if _SKELETON_RE is None:
        import re
        _SKELETON_RE = re.compile(r"^(?:la\s+)?(?:qualificazione|linea\s+principale|linea\s+subordinata)\b", re.IGNORECASE)
    return _SKELETON_RE


def layout_held(text: str, plan: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.72 (6): the chosen line's layout -- every outcome n has a heading «ESITO n» (as
    opinion_writer.draft_headings reads headings: «#», a bold line, a bold lead) naming its lead, and no such heading
    sits under a heading of the writer's four-part form («Qualificazione …», «Linea principale …», «Linea subordinata
    …»: the nearest heading above it of a higher level)."""
    import re
    from . import must_use
    from .opinion_writer import _TITLE_NUMBER_RE, draft_headings
    if not plan or not plan.get("outcomes"):
        return True
    lines = (text or "").split("\n")
    heads = draft_headings(lines)
    found: Dict[int, Dict[str, Any]] = {}
    for h in heads:
        m = re.match(r"^\s*ESITO\s+(\d+)\b", str(h.get("title") or ""), re.IGNORECASE)
        if m:
            found.setdefault(int(m.group(1)), h)
    for n, o in enumerate(plan["outcomes"], 1):
        h = found.get(n)
        if h is None or not must_use.present(f"{h['title']} {h.get('rest') or ''}", o["lead"]):
            return False
        above = [x for x in heads if x["at"] < h["at"] and x["rank"] < h["rank"]]
        if above and _skeleton().match(_TITLE_NUMBER_RE.sub("", str(above[-1].get("title") or "")).strip()):
            return False
    return True


def valuation_first(text: str, plan: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.72 (6): the «VALUTAZIONE» section's first sentence citing an article cites the chosen line's (the first
    outcome's) -- True with no section or no article cited there (assessment_found answers for those)."""
    import re
    from . import citations, must_use
    if not plan or not plan.get("outcomes"):
        return True
    sec = assessment_section(text)
    if sec is None:
        return True
    leads = [o["lead"] for o in plan["outcomes"]]
    for line in sec.split("\n")[1:]:
        for sentence in re.split(r"(?<=[.;!?])\s+", line):
            if not sentence.strip():
                continue
            if citations.article_refs(sentence) or any(must_use.present(sentence, x) for x in leads):
                return must_use.present(sentence, leads[0])
    return True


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


SHELVED_KEY = "not_chosen"              # 79.19.40.72 (1): the writer's material key
SHELVED_STATUS = "linea non scelta dall'avvocato, di consultazione"                                 # «bozza»


def shelf_material(given: Dict[str, Any], plan: Optional[Dict[str, Any]], held_keys: Sequence[str]) -> Dict[str, Any]:
    """79.19.40.72 (1): the plan's «shelved» articles (the step's lines and the notes' leads the lawyer did not choose)
    no other road hands over, under «not_chosen» -- the consultation shelf; the others stay where they are."""
    shelved = list((plan or {}).get("shelved") or [])
    if not shelved:
        return given
    from . import distinction_notes as dn
    held = {dn.identity(x) for k in held_keys for x in (given.get(k) or []) if isinstance(given.get(k), (list, tuple))}
    new = [x for x in shelved if dn.identity(x) not in held]
    return {**given, SHELVED_KEY: new} if new else given


def block(plan: Optional[Dict[str, Any]]) -> str:
    if not plan:
        return ""
    from . import corpus_laws
    parts = [BLOCK_HEAD]
    for n, o in enumerate(plan["outcomes"], 1):
        lines = [BLOCK_OUTCOME.format(n=n, label=o["label"], lead=corpus_laws.cited_label(o["lead"]))]
        if o.get("stance"):             # 79.19.40.74 (5, CLIENT_STANCE): who invokes the rule, who must prove it
            from . import client_stance
            lines.append(client_stance.plan_line(o))
        from . import plan_notes        # 79.19.40.75 (3, PLAN_NOTES_HIDDEN): the requirement list a note, not a line
        if o["facts"] and plan_notes.enabled():
            lines.append(plan_notes.facts_note(o["facts"], MET))
        elif o["facts"]:
            lines.append(BLOCK_FACTS.format(facts="; ".join(
                BLOCK_FACT_MET.format(fact=f["fact"].rstrip(".;: "), sentence=f["sentence"]) if f["state"] == MET
                else BLOCK_FACT_NOT.format(fact=f["fact"].rstrip(".;: ")) for f in o["facts"])))
        if "basis" in o:                # 79.19.40.63 (part 1b): the factual basis, after the facts line
            lines.append(BLOCK_BASIS.format(facts="; ".join(BLOCK_BASIS_ITEM.format(
                fact=" ".join(str(b["fact"]).split()).rstrip(".;: "), sentence=b["sentence"]) for b in o["basis"]))
                if o["basis"] else BLOCK_BASIS_NONE)
            if o.get("fit_passage"):    # 79.19.40.66 (WRITER_FIT_PASSAGE): after «base di fatto»
                from . import fit_passage
                lines.append(fit_passage.plan_line(o["fit_passage"], o.get(fit_passage.SIDS_KEY)))   # .67: the ids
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
    from . import plan_questions        # 79.19.40.72 (2, PLAN_QUESTIONS): the questions no outcome answers
    parts += plan_questions.block_parts(plan)
    if plan.get("move"):
        parts.append(BLOCK_MOVE.format(move=plan["move"]))
    if plan.get("unsupported"):         # 79.19.40.63 (part 1b): one closing line, no section
        parts.append(BLOCK_UNSUPPORTED.format(items="; ".join(BLOCK_UNSUPPORTED_ITEM.format(
            lead=corpus_laws.cited_label(u["lead"]), need=", ".join(x.rstrip(".;: ") for x in u["need"]))
            for u in plan["unsupported"])))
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


def _assess_title(title: str) -> bool:
    """79.19.40.64 (repair 1): a heading's title (no marks, no number) is the assessment's -- «VALUTAZIONE» /
    «Valutazione» first, at most 60 characters after it, a trailing colon allowed."""
    import re
    m = re.match(r"^(?:VALUTAZIONE|Valutazione)\b(?P<rest>.*)$", (title or "").strip().rstrip(":").strip())
    return bool(m) and len(m.group("rest")) <= 60


def assessment_heads(lines: Sequence[str]) -> List[Dict[str, Any]]:
    """79.19.40.64 (repair 1): the «VALUTAZIONE» headings of the body -- [{at, rank, own (the body's sectioning tells
    it from a bold label: a «#» heading or a numbered one), …}]: a heading opinion_writer.draft_headings reads («#»,
    a bold line, a bold lead whose bold part is the title), or a plain line that is the word itself (a number before
    it, a colon after it, «VALUTAZIONE» with up to 60 characters after it, «Valutazione» with no «.», «;» after it)."""
    import re
    from .opinion_writer import LEAD_RANK, SECTION_RANK, _TITLE_NUMBER_RE, _unbold, draft_headings
    out: List[Dict[str, Any]] = []
    marked = set()
    for h in draft_headings(lines):
        marked.add(h["at"])
        if _assess_title(h["title"]):
            out.append({"at": h["at"], "rank": h["rank"] if h["kind"] != "lead" else LEAD_RANK,
                        "own": h["kind"] == "markdown" or bool(h.get("numbered"))})
    for at, line in enumerate(lines):
        if at in marked or not line.strip():
            continue
        plain = _TITLE_NUMBER_RE.sub("", _unbold(line).strip()).strip()
        if not _assess_title(plain):
            continue
        if plain.startswith("Valutazione") and re.search(r"[.;]", plain):
            continue
        out.append({"at": at, "rank": SECTION_RANK, "own": False})
    return sorted(out, key=lambda h: h["at"])


def _assess_end(lines: Sequence[str], head: Dict[str, Any]) -> int:
    """79.19.40.64 (repair 1): the line past the assessment section. Its heading a «#» or numbered one: the next heading
    of the body's own sectioning at its level or above (opinion_writer.draft_headings, as must_use.sections reads
    them; a bold label inside a «#»-sectioned body is a sub-heading there and stays inside). Else (a bold or plain
    heading the sectioning cannot tell from a bold label): the next «#» heading, «ESITO n», «MOSSA», «Mossa
    consigliata», «Altri articoli considerati» or numbered section heading (a numbered «#» or bold heading, or a plain
    numbered line in capitals); none: the end of the body."""
    import re
    from .opinion_writer import LEAD_RANK, draft_headings
    heads = [h for h in draft_headings(lines) if h["kind"] != "lead" and h["at"] > head["at"]]
    if head["own"]:
        return next((h["at"] for h in heads if h["rank"] < LEAD_RANK and h["rank"] <= head["rank"]), len(lines))
    numbered = {h["at"] for h in heads if h.get("numbered")}
    stop = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+\S|[*_ \t]*(?:ESITO[ \t]+\d+\b|MOSSA\b|Mossa consigliata\b|"
                      r"Altri articoli considerati\b)|(?:\d{1,2}|[IVX]{1,4})[.)][ \t]+[A-ZÀ-Ý][A-ZÀ-Ý \t'’]{2,80}:?"
                      r"[ \t]*$)")
    return next((at for at in range(head["at"] + 1, len(lines)) if at in numbered or stop.match(lines[at])),
                len(lines))


def assessment_section(text: str) -> Optional[str]:
    """79.19.40.63 (part 1c): the «VALUTAZIONE» section, None with none. 79.19.40.64 (repair 1): its heading as
    assessment_heads reads it («#», bold, both, a colon after it; of several, the last at the highest level), to the
    end _assess_end finds -- a bold label inside the section («**Esito più solido:**») no longer ends it."""
    lines = (text or "").split("\n")
    heads = assessment_heads(lines)
    if not heads:
        return None
    top = min(h["rank"] for h in heads)
    head = [h for h in heads if h["rank"] == top][-1]
    return "\n".join(lines[head["at"]:_assess_end(lines, head)])


def assessment_found(text: str, plan: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.63 (part 1c): a «VALUTAZIONE» section citing the first outcome's article."""
    from . import must_use
    if not plan or not plan.get("outcomes"):
        return False
    sec = assessment_section(text)
    return sec is not None and must_use.present(sec, plan["outcomes"][0]["lead"])


def reask_text(plan: Dict[str, Any], gaps: Sequence[int]) -> str:
    from . import corpus_laws
    items = [REASK_ITEM.format(n=n, label=plan["outcomes"][n - 1]["label"],
                               lead=corpus_laws.cited_label(plan["outcomes"][n - 1]["lead"])) for n in gaps]
    return REASK.format(missing="; ".join(items))


def issue_unused(text: str, plan: Optional[Dict[str, Any]], issue: Optional[Dict[str, List[Dict[str, Any]]]]
                 ) -> List[Dict[str, Any]]:
    """79.19.40.78 (part 4): each passage «sulla questione» given for an outcome (issue: {article: [{estremi, text}]})
    that no section citing the outcome's lead cites (rulings.cites_ruling) -- [{n, lead, estremi, text}], in the
    plan's order."""
    from . import must_use, rulings
    from .opinion_writer import _key
    if not plan or not issue:
        return []
    parts = must_use.sections(text)
    out: List[Dict[str, Any]] = []
    for n, o in enumerate(plan["outcomes"], 1):
        mine = [s for s in parts if must_use.present(s, o["lead"])]
        for label, ps in issue.items():
            if _key(label) != _key(o["lead"]):
                continue
            for p in ps:
                if not any(rulings.cites_ruling(sec, p["estremi"]) for sec in mine):
                    out.append({"n": n, "lead": o["lead"], "estremi": p["estremi"], "text": p.get("text") or ""})
    return out


def issue_reask(unused: Sequence[Dict[str, Any]], alone: bool) -> str:
    """79.19.40.78 (part 4): the re-ask's words for the unused passages, each named with its outcome and principle."""
    from . import corpus_laws
    items = "; ".join(REASK_ISSUE_ITEM.format(n=u["n"], lead=corpus_laws.cited_label(u["lead"]), estremi=u["estremi"],
                                              passage=" ".join(str(u["text"]).split())[:REASK_ISSUE_CHARS])
                      for u in unused)
    return REASK_ISSUE.format(items=items) if alone else REASK_ISSUE_ALSO.format(items=items)


def run_check(plan: Optional[Dict[str, Any]], raw: str, messages: List[Any], limit: int,
              call: Callable[[List[Any], int], str],
              issue: Optional[Dict[str, List[Dict[str, Any]]]] = None, note: Optional[str] = None) -> Dict[str, Any]:
    """{raw, sections_found, reasked}: a section missing -- the whole call once more, naming it; then as written.
    79.19.40.80 (9, NOTE_REASK): note -- the distinction note the writer received: an article it names that the draft
    never cites joins the same re-ask (note_reask), or makes it; logged note_reask.
    79.19.40.78 (part 4): issue -- the passages «sulla questione» given, by article: one an outcome's section does not
    cite joins the same re-ask (issue_unused, issue_reask); still unused after it: logged («issue_unused»), the text
    as it is."""
    if not plan or not raw.strip():
        return {"raw": raw, "sections_found": [], "reasked": False}
    gaps = missing(raw, plan)
    n = len(plan["outcomes"])
    layout = layout_missing(raw, plan)          # 79.19.40.60 (part 5): no «ESITO» heading, two outcomes or more
    extra = {"layout_found": layout_found(raw)} if need_fact() else {}
    chosen_plan = bool(plan.get("chosen"))      # 79.19.40.72 (6): the chosen line -- its layout and valuation checked
    held = layout_held(raw, plan) if chosen_plan else True
    if chosen_plan:
        extra["layout_held"] = held
    judged = assessed() and n > 0               # 79.19.40.63 (part 1c): the closing assessment, in the same re-ask
    first_ok = assessment_found(raw, plan) if judged else True
    ranked_ok = valuation_first(raw, plan) if judged and chosen_plan else True
    if judged:
        extra.update({"assessment_found": first_ok, "assessment_found_first": first_ok})
    if judged and chosen_plan:
        extra["valuation_first"] = ranked_ok
    from . import plan_questions                # 79.19.40.72 (2, PLAN_QUESTIONS): every request question answered
    qgaps = plan_questions.unanswered(raw, plan)
    if plan_questions.entries(plan):
        extra["questions_unanswered"] = [q["n"] for q in qgaps]
    unused = issue_unused(raw, plan, issue)     # 79.19.40.78 (part 4): [] with no passage «sulla questione»
    if issue:
        extra["issue_unused"] = [u["estremi"] for u in unused]
    from . import note_reask                    # 79.19.40.80 (9): [] with no note given
    note_missing = note_reask.missing(raw, note) if note else []
    if note:
        extra["note_missing"] = note_missing
    if not gaps and not layout and held and first_ok and ranked_ok and not qgaps and not unused and not note_missing:
        return {"raw": raw, "sections_found": list(range(1, n + 1)), "reasked": False, **extra}
    from langchain_core.messages import HumanMessage
    ask = reask_text(plan, gaps) if gaps else REASK_LAYOUT if layout else REASK_LAYOUT_CHOSEN if not held else ""
    if not held and (gaps or layout):
        ask += REASK_LAYOUT_CHOSEN_ALSO
    if not first_ok or not ranked_ok:
        from . import corpus_laws
        lead = corpus_laws.cited_label(plan["outcomes"][0]["lead"])
        if not first_ok:
            ask = ask + REASK_ASSESSMENT_ALSO.format(lead=lead) if ask else REASK_ASSESSMENT.format(lead=lead)
        else:
            ask = ask + REASK_ASSESSMENT_FIRST_ALSO.format(lead=lead) if ask else \
                REASK_ASSESSMENT_FIRST.format(lead=lead)
    if qgaps:
        ask = ask + plan_questions.reask(qgaps, alone=not ask)
    if unused:                                  # 79.19.40.78 (part 4)
        ask = ask + issue_reask(unused, alone=not ask)
    if note_missing:                            # 79.19.40.80 (9)
        ask = ask + note_reask.reask(note_missing, alone=not ask)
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
    if judged:
        extra.update({"assessment_found": assessment_found(out, plan), "assessment_found_first": first_ok})
    if chosen_plan:                             # 79.19.40.72 (6): after the re-ask, as written
        extra.update({"layout_held": layout_held(out, plan), "layout_held_first": held})
        if judged:
            extra.update({"valuation_first": valuation_first(out, plan), "valuation_first_first": ranked_ok})
    if plan_questions.entries(plan):            # 79.19.40.72 (2)
        extra.update({"questions_unanswered": [q["n"] for q in plan_questions.unanswered(out, plan)],
                      "questions_unanswered_first": [q["n"] for q in qgaps]})
    if issue:                                   # 79.19.40.78 (part 4): after the re-ask, as written
        extra.update({"issue_unused": [u["estremi"] for u in issue_unused(out, plan, issue)],
                      "issue_unused_first": [u["estremi"] for u in unused]})
    if note:                                    # 79.19.40.80 (9): after the re-ask, as written; logged
        still = note_reask.missing(out, note) if note_missing else []
        extra.update({"note_missing": still, "note_missing_first": note_missing})
        if note_missing:
            note_reask.log(note_missing, True, still)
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
                         "risk": o.get("risk") or {}, **({"standing": o["standing"]} if "standing" in o else {}),
                         **({"basis": o["basis"]} if "basis" in o else {})}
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
    for k in ("first_is_line", "unsupported", "over_max", "need_fact_replaced"):    # 79.19.40.63 (PLAN_ASSESSED)
        if k in plan:
            rec[k] = plan[k]
    for k in ("assessment_found", "assessment_found_first"):
        if k in checked:
            rec[k] = checked[k]
    for k in ("chosen", "shelved", "questions", "typed_procedural", "together"):     # .72 (1, 2); .75 (4, 5)
        if k in plan:
            rec[k] = plan[k]
    for k in ("layout_held", "layout_held_first", "valuation_first", "valuation_first_first", "questions_unanswered",
              "questions_unanswered_first", "issue_unused", "issue_unused_first"):     # .72 (2, 6); .78 (4)
        if k in checked:
            rec[k] = checked[k]
    for k in ("short", "reask_reason"):         # 79.19.40.82 (1): only in writer_short.run_check's record
        if k in checked:
            rec[k] = checked[k]
    state[KEY] = rec
    _vlog(EVENT, rec)
