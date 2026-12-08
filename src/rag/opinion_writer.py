"""v79.19.9 (Part 2, rows 112-113 E): the opinion writer, behind OPINION_WRITER (default off: nothing is called, nothing
changes).

After the analysis step and render_computed.render, one chat call (max_tokens 3000; thinking asked, as the objections
ask it -- the LLM_THINKING setting decides) with:
  system: Antonelo's text of row 112 verbatim (SYSTEM_ROW_112), plus three lines (SYSTEM_RAILS): cite only the articles
          whose texts follow; no rulings nor ruling numbers; terms and rites only from the «Profili processuali
          (calcolati)» block;
  human:  the case text; the article texts of the live records graded 2 or 3 (v79.19.12: 3 only; the step's verified
          lines first), each article's whole text from the graph (the answer's rows), at most PER_ARTICLE_CHARS (9,000)
          per article and TOTAL_CHARS (45,000) in all; then the code-rendered procedural section under PROCEDURE_HEADING.
The prose then passes four code checks (checks), each logged under «opinion_writer»:
  articles_removed   a sentence citing an article (citations.article_refs, by key) not among the given texts: removed;
  rulings_stripped   «Cass.» / «sent.» / «ord.» followed by a number: the reference stripped (the rulings section stays
                     the code's);
  terms_flagged      a date or a term («entro N giorni/mesi/anni», «dal <date>», «prescrizione …», «decadenza …») not
                     present in the rendered procedural section: its sentence suffixed «[da verificare]»;
  facts_contested    the step's verified «provato» elements whose cited fact the prose marks as unproven («da provare»,
                     «non risulta», «allegazione»): counted, not edited.
The flow (interactive_flow.opinion_answer) prints the checked prose with the code-rendered procedural section as its
own titled section and, through step_aside_answer, the code-made rulings section; the page is still built and kept
(state «page_text» beside «opinion_text», the session result's «page_text» / «opinion_text», the event
interactive_opinion_writer {text, checks, …}). Retrieval, grading, records, the analysis step, the fit: untouched.

v79.19.10: the 28 Nov review's rows 114-115 patch (the bare «prescrizione» / «decadenza» no term; the rendered section's
articles citable; a term the case or a given article states word for word -- known -- not marked), and
  item 1  terms_unmarked_by_known {terms, sentence}: each term absent from the rendered section that the known text let
          through, logged in the checks;
  item 2  an accused's general-part articles of the page's section (the step's view «general_part», side «difesa»:
          general_part_labels) given after the lines, a dropped record too, their rows read from the reserve or
          general_part_grading's fetch when the answer's rows lack them -- the uncited-article check keeps them;
  item 3  (interactive_flow.opinion_answer) the archive titles in their citations after step_aside_answer;
  item 4  (interactive_flow.opinion_only) an opinion with text is the answer: the page's method and write stages are
          not run, state «page_text» is "" (a failed call, or checks leaving no text: the page as before).

v79.19.12 (item 2): the material is the step's verified lines' records first (whatever their grade), the accused's
general-part articles (79.19.10 item 2, unchanged), then the live records graded 3 only (GRADES): a record graded 2 stays
in the records, the page, the rulings search and the counts and is never handed to the writer -- material() {lines,
general_part, grade3, grade2_withheld}, in the result and the «opinion_writer» event («material»).

v79.19.20: the writer argues verdicts, not candidates -- each article text in the message carries its status line
(annotate, status_line: «linea verificata (principale|subordinata)», the leading line's weak or contested fit after it
-- fit_signal --, «parte generale», «grado 3», «rito», «grado 2, confermato dal giudizio», «grado 2, <road>»), a line its
elements' esiti by S-id (element_lines), and the rulings' passages the check kept under it (rulings.writer_passages of
interactive_flow.writer_rulings' record: the principle and the S-id it bears on, never the estremi); the system text
gains VERDICTS_RULE and QUALIFICATION_RULE. The four checks are unchanged.

v79.19.28: two knowledge rails in the system text (CONTRACT_TYPE_RULE: the contract type named by the article that
defines it, never the remedy's; RESOLUTION_RULE: a partly performed contract's restitution net of what was received,
danno emergente apart from lucro cessante), and the defining article of the contract type the verified frame names
(contract_type: data/contract_types.json, the register's contract-type map; never for a penal frame) handed to the
writer as a record of its own road -- material «contract_type» right after the lines (a line keeps its road), «contract_
type_of» {type, name, article, read, field}; status «tipo contrattuale (<name>): l'articolo che lo definisce»; its text
from the answer's rows, the reserve or the graph; never judged by the fit.

79.19.37.1 (addendum, Flav, 4 Dec: «B», exceptions travel with their rule): the articles of the same Capo / Sezione that
limit a line or a «Confermato» and name it (limiting.find: the article's number, «articoli precedenti», «presente capo
/ sezione») handed over under «Confermati» with the status «limita art. N» (LIMITING_STATUS) -- material «limiting»,
«limiting_of» {label: the rules}; one already a line or a «Confermato» stays as it is, one among the «Possibili» moves
up; never one the fit verifiably said «no» to, nor a repealed one. Logged «limiting_added» (limiting_material).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import claims_first, deterministic_calls, feature_flags

logger = logging.getLogger(__name__)

FLAG = "OPINION_WRITER"
WRITER_THINKING_FLAG = "WRITER_THINKING"     # v79.19.29 (D): default true -- the writer thinks, as before; false: not
MAX_TOKENS = 3000
PER_ARTICLE_CHARS = 9000
TOTAL_CHARS = 45000
GRADES = (3,)            # v79.19.12 (item 2): grade 3 only (79.19.9: 2 or 3)
# v79.19.13: a grade-2 record goes too when it sits by the case's own lines (grade2_road) -- in a special law that holds
# a line, in a code within GRADE2_NEAR articles of a line (an accused's general-part articles count as lines), or the
# identified offence. Replayed on 79.19.12's writer material (12 recall cases): key articles at the writer 23 -> 28
# (every grade 2: 32), noise 26 -> 33 (every grade 2: 102), at most 5 a case.
GRADE2_NEAR = 5
# v79.19.32 (2): «legge di una linea» capped -- per line of a special law, the three highest-graded articles of that
# law (grade 3 first: the law's grade-3 records at the writer fill the line's places before any grade-2 record; among
# grade 2, the nearest to the line by number, then the records' order); the rest by that road withheld (law_road_capped:
# {label: the line}), a «sì» of the fit still hands one over. The .32 measure: contratti_consumatore 26 noise, 18 of
# them of the Codice del consumo by its two lines
LAW_ROAD_CAP = 3
CODES = ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "c.p.a.")      # family_gate._ORDINARY_CODES
# v79.19.35.1 (Flav): the writer's material in three labelled groups (tier_of) -- «Linee» the step's lines, «Confermati»
# grade 3 (the general part's too) and grade 2 by a road (the contract type, the rito, a line's law or neighbourhood, the
# identified offence, a verified «sì» of the fit), «Possibili» grade 2 by no road (the reranker's first NO_ROAD_TOP_N)
# and an accused's general-part articles below grade 3; TIERS_RULE in the system text; writer_cited_tiers logged
TIER_LINES, TIER_CONFIRMED, TIER_POSSIBLE = "Linee", "Confermati", "Possibili"
TIERS = (TIER_LINES, TIER_CONFIRMED, TIER_POSSIBLE)
CONFIRMED_NOT_CITED = "Confermati (confermato dal giudizio), non citato"    # 79.19.38.1: writer_cited_tiers (row 154)
# v79.19.35 (Flav, the no-road rule): a grade-2 record no road hands over goes only among the NO_ROAD_TOP_N first by the
# round-1 reranker's place (the record's "rerank"; else its fused rank, "fused_rank"; else the records' order), the rest
# withheld. The .34 outputs (no reranker score kept: the fused rank instead), 112 case-runs, 23 key / 1182 noise the
# rule withheld: N 2 -> 11 key / 210 noise, 3 -> 14 / 315, 5 -> 17 / 515, 8 -> 20 / 767 (required leads 3, 4, 4, 5 of 6).
# v79.19.35.1: 2 -- the .35 run's no_road_top on the real reranker (the 76: 13 key / 607 noise offered; N 1 -> 5 / 71,
# 2 -> 8 / 140, 3 -> 11 / 201, the 4 leads offered all kept from N 2; the standard 22: 2 / 20, 2 / 41, 2 / 62)
NO_ROAD_TOP_N = 2


def no_road_top_n() -> int:
    """env NO_ROAD_TOP_N (0: none), else NO_ROAD_TOP_N."""
    try:
        return max(0, int(os.getenv("NO_ROAD_TOP_N", str(NO_ROAD_TOP_N))))
    except ValueError:
        return NO_ROAD_TOP_N


def no_road_order(labels: Sequence[str], records: Dict[str, Any]) -> List[str]:
    """The labels by the reranker's place (a record with none after every placed one), then the fused rank, then the
    records' order."""
    place = {label: i for i, label in enumerate(records)}

    def rank(label: str) -> tuple:
        rec = records.get(label) or {}
        rr, fr = rec.get("rerank"), rec.get("fused_rank")
        return (rr if isinstance(rr, (int, float)) else float("inf"),
                fr if isinstance(fr, (int, float)) else float("inf"), place.get(label, len(place)))
    return sorted(labels, key=rank)
GRADE2_ROADS = {"law": "legge di una linea", "near": "vicino a una linea", "offence": "reato identificato",
                "rito": "procedura del rito",          # v79.19.15 (item 2): an article of the case's rito
                "fit": "confermato dal giudizio di applicabilità",     # v79.19.15 (Part B): a verified «sì»
                "rule": "regola del caso"}             # v79.19.35.2 (row 146): case_rule_keys
# v79.19.15 (release, the fit guards): the procedure the fit does not judge -- the procedural codes, the two procedure
# laws (data/special_laws.json ids), and any record that entered by the rito's road (procedure_article)
PROCEDURE_CODES = ("c.p.c.", "c.p.p.", "c.p.a.")
PROCEDURE_LAWS = ("riti_semplificati_150_2011", "giudice_pace_penale_274_2000")
PROCEDURE_HEADING = "Profili processuali (calcolati)"
VERIFY_MARK = "[da verificare]"

# Antonelo's system text (strategy_review_ceiling_28nov.md, row 112, «The opinion writer we used»); 29 Nov review
# (row 120): four parts, the procedural profiles being the code's section 5 (final_text), no longer a fifth of its own
SYSTEM_ROW_112 = (
    "Sei un avvocato italiano con lunga esperienza. Scrivi un parere legale per chi lo chiede nel caso, come lo "
    "consegneresti a un collega: in prosa, senza tabelle e senza elenchi di frammenti di norma.\n"
    "Il parere contiene, in quest'ordine: (1) la qualificazione giuridica dei fatti e la posizione dell'assistito; (2) "
    "la linea principale, argomentata applicando le norme ai fatti del caso, e una linea subordinata se esiste; (3) la "
    "risposta a ciascuna domanda posta nella richiesta (rimedi, contro chi, termini, oneri di prova, che cosa conviene, "
    "che cosa si può ottenere), una per una; (4) i rischi.\n"
    "Regole: sostieni la posizione dell'assistito; non contestare ciò che il caso dà per pacifico; cita solo norme di "
    "cui sei certo; se sotto trovi i testi di alcuni articoli, fonda il parere su quelli che servono, non attribuire "
    "loro contenuti che non hanno e ignora quelli che non c'entrano; non inventare sentenze né numeri di sentenze. "
    "Massimo 1.200 parole.")
# The three lines the brief adds (79.19.9).
SYSTEM_RAILS = (
    "Cita solo gli articoli i cui testi trovi sotto.\n"
    "Non citare sentenze né numeri di sentenze.\n"
    f"Per termini e riti usa esclusivamente il blocco \"{PROCEDURE_HEADING}\" riportato sotto, senza aggiungerne altri.")
# v79.19.20: the writer argues verdicts, not candidates -- two rules; each article's status line in the message
VERDICTS_RULE = ("Argomenta sulle norme segnate come linea o grado 3; presenta quelle di grado 2 come ipotesi possibili, "
                 "mai come applicabili; non dare per accertato un elemento segnato da provare o contestato.")
QUALIFICATION_RULE = ("La qualificazione va esposta come la più probabile sui fatti dati; se il giudizio di applicabilità "
                      "sulla linea principale era debole o contestato, mantieni la linea subordinata come alternativa "
                      "reale, non come ripiego.")
# v79.19.28: two knowledge rails -- the contract type by its defining article; the restitution in a resolution
CONTRACT_TYPE_RULE = ("Indica il tipo contrattuale con l'articolo che lo definisce (es. appalto: 1655 c.c.; vendita: "
                      "1470 c.c.), mai con l'articolo del rimedio")
RESOLUTION_RULE = ("Nella risoluzione di un contratto parzialmente eseguito, la restituzione è al netto del valore delle "
                   "prestazioni ricevute; distingui danno emergente e lucro cessante.")
# v79.19.30: the dates -- deadlines only from the computed block, the year from the reference date given
DATES_RULE = claims_first.DATES_RULE
TIERS_RULE = ("Gli articoli sono in tre gruppi: «Linee», «Confermati», «Possibili». Un articolo dei «Possibili» si cita "
              "solo se il parere lo lega a un fatto indicato nel caso, e mai come linea.")       # v79.19.35.1
SYSTEM = (SYSTEM_ROW_112 + "\n" + SYSTEM_RAILS + "\n" + DATES_RULE + "\n" + VERDICTS_RULE + "\n" + QUALIFICATION_RULE
          + "\n" + CONTRACT_TYPE_RULE + "\n" + RESOLUTION_RULE + "\n" + TIERS_RULE)
# v79.19.28: the register's contract-type map (data); the road's name; the frame's penal riti (no contract type read)
CONTRACT_TYPES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                   "contract_types.json")
CONTRACT_TYPE_STATUS = "tipo contrattuale ({name}): l'articolo che lo definisce"
LIMITING_STATUS = "limita {articles}"       # 79.19.37.1 (addendum): «limita art. 1153 c.c.»
PENAL_RITI = ("penale", "penale_gdp")
_CONTRACT_TYPES: Dict[str, Any] = {}

CASE_HEADING = "CASO"
# v79.19.35 (row 128, the PM's case A): the engine's own questions on the facts the case does not state (state
# «questions», still open) -- built and never shown in one-message mode (OPEN_POINTS_MAX 0); now handed to the writer.
# v79.19.35.2 (row 145): its own name -- as QUESTIONS_LEAD, 79.19.16's «Domande poste» below replaced it at import and
# the engine's questions reached the writer as the request's (§3 answered them, 10 of 12 answers)
# 79.19.38.1 (row 175): the points as statements (as_statement) -- the writer copied «… : puoi precisarlo?» into the
# opinion (20 times in 10 of the 72 saved answers)
OPEN_POINTS_LEAD = ("PUNTI DA CHIARIRE CON IL CLIENTE (fatti che il caso non indica: riportali nel parere come punti da "
                  "verificare, senza presumerne la risposta e senza rivolgere domande)")
QUESTIONS_MAX = 4
ARTICLES_HEADING = "TESTI DEGLI ARTICOLI"
STATUS_LEAD = "STATO"                       # v79.19.20: each article's status line
# v79.19.35.2 (row 153): an accused's lines as the step's defence relabel reads them (analysis_step.defence_relabel) --
# the accusation's line is never «linea verificata (principale)» on the writer's message; the defence's line first
ACCUSA_STATUS = "tesi dell'accusa, da contrastare"
DIFESA_STATUS = "linea difensiva"
ELEMENTS_LEAD = "ELEMENTI"                  # a line's elements, by esito and S-id
ELEMENTS_LINE_LEAD = "ELEMENTI DELLA LINEA"     # 79.19.39 (lever B): the elements call's verdicts (line_elements)
PASSAGES_LEAD = "GIURISPRUDENZA SUI FATTI DEL CASO (principi, senza estremi)"     # the checked rulings' passages
# v79.19.33 (RULINGS_REASONING): the checked rulings as sources -- each with its estremi and its principio (at most
# rulings.PRINCIPIO_CHARS) under the article it supports; the rail on rulings and the rule on arguing from them
SOURCES_LEAD = "PRONUNCE SUI FATTI DEL CASO (principio ed estremi; le sole citabili)"
# 79.19.38 (C1): a ruling's case sentence, quoted in place of its S-id -- the writer's case text is not numbered
RULING_SENTENCE = "riguarda la frase del caso «{sentence}»"
ELEMENT_FACTS = "fatti del caso: {quotes}"      # 79.19.38.1 (C1): an element's cited facts, quoted (element_lines)
NO_RULINGS_RAIL = "Non citare sentenze né numeri di sentenze."
RULINGS_RAIL = ("Cita solo le pronunce riportate sotto gli articoli, con i loro estremi; non citarne altre né altri "
                "numeri di sentenze.")
RULINGS_REASONING_RULE = ("Dove una pronuncia tra le fonti enuncia il principio applicabile, argomenta la linea su quel "
                          "principio, citandola con i suoi estremi.")
# 79.19.39 (lever A, Flav 7 Dec 2026): a line's rulings first, under «Linee» (article_block: LINE_SOURCES_LEAD before the
# elements and the text, each passage quoted whole), and this one line in the system text, with the rulings given
LINE_RULINGS_RULE = ("Quando una linea ha una pronuncia tra le fonti, l'argomentazione della linea la cita e la usa per "
                     "ciò che il passaggio dice.")
LINE_SOURCES_LEAD = "PRONUNCE SULLA LINEA (estremi e passaggio; le sole citabili)"     # my draft
# v79.19.34: a civil matter beside the penal one -- the opinion in two parts, each on its own line
TWO_PARTS_RULE = ("Il caso ha un profilo penale e uno civile: scrivi il parere in due parti, A) il profilo penale, "
                  "argomentato sulla linea segnata come principale, e B) il profilo civile, argomentato sulla linea "
                  "segnata come civile; ciascuna con la sua qualificazione, la sua linea, le risposte che la riguardano "
                  "e i suoi rischi.")
ESITI = {"provato": "provato", "contestato": "contestato", "da_provare": "da provare", "escluso": "escluso",
         "manca": "manca nei fatti (da provare)"}           # 79.19.39 (lever B): the elements call's «manca»
WEAK_FIT_STATES = ("verified_weak", "unverified")       # applicability.STATE_WEAK, STATE_UNVERIFIED
CONTESTED_FITS = ("no", "dipende")                      # applicability.NO, DIPENDE
ELEMENT_CHARS = 160


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


def system_text(rulings_given: bool, two_parts: bool = False) -> str:
    """v79.19.33: the system text -- SYSTEM; with checked rulings given as sources (RULINGS_REASONING), the rail «Non
    citare sentenze …» replaced by RULINGS_RAIL and RULINGS_REASONING_RULE (79.19.39, lever A: and LINE_RULINGS_RULE).
    v79.19.34: two_parts -- a civil matter beside the penal one (civil_parts): TWO_PARTS_RULE after it."""
    out = SYSTEM if not rulings_given else SYSTEM.replace(
        NO_RULINGS_RAIL, f"{RULINGS_RAIL}\n{RULINGS_REASONING_RULE}\n{LINE_RULINGS_RULE}", 1)     # 79.19.39 (lever A)
    return f"{out}\n{TWO_PARTS_RULE}" if two_parts else out


_UNTHINKING = threading.local()          # v79.19.30: the loop guard's retry -- this thread's call without thinking


def writer_thinking() -> bool:
    """v79.19.29 (D): WRITER_THINKING, default true (the writer's call asks for thinking, as before). v79.19.30: false
    inside unthinking() (the loop guard's retry)."""
    if getattr(_UNTHINKING, "on", False):
        return False
    return feature_flags.enabled(WRITER_THINKING_FLAG, default=True)


def unthinking(call: Callable[[List[Any], int], str], messages: List[Any], max_tokens: int) -> str:
    """v79.19.30: the call made with thinking off (writer_thinking false on this thread while it runs)."""
    _UNTHINKING.on = True
    try:
        return call(messages, max_tokens)
    finally:
        _UNTHINKING.on = False


def _default_call(messages: List[Any], max_tokens: int) -> str:
    """The chat call: defensive_generation._call_chat with thinking asked where the installed _call_chat takes it.
    v79.19.24: under DETERMINISTIC_CALLS at temperature 0 and the seed (deterministic_calls.sampling). v79.19.29 (D):
    WRITER_THINKING false -- thinking not asked (LLM_THINKING=per_call's body: off)."""
    from . import defensive_generation as dg
    from .lawyer_method import thinking_supported
    think = thinking_supported() and writer_thinking()
    sampling = deterministic_calls.sampling()
    if draft_temperature() is not None:     # 79.19.39.1 addendum: the second draft's temperature, its seed kept
        sampling["temperature"] = draft_temperature()
    return dg._call_chat(messages, max_tokens=max_tokens, **({"thinking": True} if think else {}), **sampling)


# --- the material -----------------------------------------------------------------------------------------------------------

def _key(label: str) -> Tuple[str, str]:
    from .interactive_flow import _key as key_, _parse_label
    return key_(_parse_label(label))


def _analyses(verified: Optional[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    """v79.19.34: (the part's word, its analysis) -- the step's own ("", the view's «analysis»), then each matter's
    part of its own (its «matter»: «civile»)."""
    if not isinstance(verified, dict):
        return []
    out = [("", verified.get("analysis") or {})]
    out += [(str(p.get("matter") or ""), p.get("analysis") or {}) for p in verified.get("parts") or []
            if isinstance(p, dict) and isinstance(p.get("analysis"), dict)]
    return out


def line_labels(verified: Optional[Dict[str, Any]]) -> List[str]:
    """The step's verified lines' articles, leading first ([] without a verified view). v79.19.34: then each matter
    part's lines (the civil matter beside a penal one), each label once."""
    from .analysis_step import line_entries
    out = []
    for _, a in _analyses(verified):
        for _, x in line_entries(a):            # v79.19.36: the line step's every «subordinata» too
            if str(x["articolo"]) not in out:
                out.append(str(x["articolo"]))
    return out


def defence_lines(verified: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """v79.19.35.2 (row 153): (the article of the line the defence relabel marks as the accusation's, the «Linea
    difensiva»'s or "") -- the view's «relabel» applied (an accused, the charge's line first with its element in play
    proven: analysis_step.defence_relabel); ("", "") otherwise. v79.19.36.1: the line step's «linea difensiva»
    (analysis_step.DEFENCE_LINE) is the defence's, with the relabel or without it."""
    from .analysis_step import DEFENCE_LINE
    r = verified.get("relabel") if isinstance(verified, dict) else None
    if not isinstance(r, dict) or not r.get("applied"):
        # v79.19.36.1: the line step's «linea difensiva» is the defence's whatever the relabel (a civil article leading)
        own = ((verified.get("analysis") or {}).get(DEFENCE_LINE) or {}) if isinstance(verified, dict) else {}
        return "", str(own.get("articolo") or "") if isinstance(own, dict) else ""
    return (str((r.get("accusa") or {}).get("articolo") or ""), str((r.get("difesa") or {}).get("articolo") or ""))


def civil_parts(verified: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v79.19.34: the view's matter parts that hold a line (the civil matter's beside a penal one)."""
    return [p for p in (verified or {}).get("parts") or [] if isinstance(p, dict)
            and ((p.get("analysis") or {}).get("linea_principale") or {}).get("articolo")] \
        if isinstance(verified, dict) else []


def general_part_labels(verified: Optional[Dict[str, Any]]) -> List[str]:
    """v79.19.10 (item 2): an accused's general-part articles the page's section holds (the step's view
    «general_part», side «difesa»: analysis_step.general_part_section -- graded 2 or more, a dropped record too);
    [] for any other side or without a verified view."""
    from .analysis_step import SIDE_DEFENCE
    g = ((verified or {}).get("general_part") or {}) if isinstance(verified, dict) else {}
    if not isinstance(g, dict) or g.get("side") != SIDE_DEFENCE:
        return []
    return [str(r["article"]) for r in g.get("records") or [] if isinstance(r, dict) and r.get("article")]


def case_rule_keys(state: Dict[str, Any]) -> set:
    """v79.19.35.2 (row 146): the keys of the articles the case's own rule names -- the fired rules' required articles
    (interactive_flow.rule_required_labels on state «analysis») and the matter floor's raised and held (state
    «map_floor»: matter_floor.apply's log, the civil claim's articles among them). The PM's case A: 1061, 1062 and 1158
    c.c. required, 1061 raised and 1062 held by the floor, all three withheld by the no-road rule (1158 at the
    reranker's place 79-85). v79.19.36.1 (row 166): only a matter among the frame's (state «frame_matters»,
    matter_floor.in_frame) -- a required article only fired rules of another family require is left out
    (interactive_flow.rule_required_off_frame), a floored one when none of the matters naming it is the frame's; logged
    «case_rule_off_frame». No frame matter known: as released."""
    from . import matter_floor
    from .interactive_flow import rule_required_labels, rule_required_off_frame
    matters = (state or {}).get("frame_matters") or []
    analysis = (state or {}).get("analysis") or {}
    off_rules = rule_required_off_frame(analysis, matters)
    labels = [x for x in rule_required_labels(analysis) if x not in off_rules]
    floor = (state or {}).get("map_floor") if isinstance((state or {}).get("map_floor"), dict) else {}
    named_by = (floor or {}).get("named_by") or {}          # matter_floor.apply: the case's matters naming a label

    def ours(named: Any) -> bool:
        return not named or any(matter_floor.in_frame(m, matters) for m in named)
    floored = [(str(x.get("article") or ""), named_by.get(str(x.get("article") or ""))
                or ([x["matter"]] if x.get("matter") else []))
               for x in (floor or {}).get("raised") or [] if isinstance(x, dict)]
    floored += [(str(x), named_by.get(str(x)) or []) for x in (floor or {}).get("held") or [] if x]
    off_floor = [label for label, named in floored if not ours(named)]
    labels += [label for label, named in floored if ours(named)]
    if off_rules or off_floor:
        from .verbose_logger import vlog
        vlog("case_rule_off_frame", {"families": sorted(matter_floor.frame_families(matters)), "rules": off_rules,
                                     "floor": off_floor})
    out: set = set()
    for label in labels:
        try:
            out.add(_key(label))
        except Exception:           # noqa: BLE001 -- an unreadable label: none
            continue
    return out


def material(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    """v79.19.12 (item 2): what the writer is handed, by its road -- {"lines": the step's verified lines' live records
    (whatever their grade), "general_part": an accused's general-part articles of the page's section (79.19.10 item 2:
    general_part_labels, a dropped record too), "grade3": the other live records graded 3 (GRADES), "grade2":
    v79.19.13, the live records graded 2 by the lines (grade2_road), "grade2_why": {label: the road}, "grade2_withheld":
    the live records graded 2 none of those roads hands over}; each label once, in that order. v79.19.15 (Part A):
    "general_part" graded 3 only, the others "general_part_withheld" (by no road; the key only when it holds one).
    v79.19.15 (Part B): the fit as the second judge (SecondJudge) -- a «no» that counts takes a general-part, grade-3 or
    grade-2 article out (a line never), a verified «sì» hands a grade-2 record over by no other road («confermato dal
    giudizio di applicabilità»); logged "fit_rejected", "fit_confirmed", "fit_protected_kept". v79.19.15 (item 1):
    the guards of applicability.counts_for_no -- grade 3 never out, so the general part neither; a grade-2 record judged
    only when a road would hand it over. v79.19.15 (release): a verified «no» only, never a procedure article
    (procedure_article), which no «sì» hands over either. v79.19.32 (2): «legge di una linea» capped at LAW_ROAD_CAP
    articles of the law per line, grade 3 first (law_road_cap; the rest logged "law_road_capped"). v79.19.35 (gates,
    feature_flags.gates_legacy off): a grade-2 record no road hands over is handed over all the same (the fit judging it,
    the law-road cap still withholding), and the live records graded 1 or ungraded too ("other", after the grade 2) --
    the .34 run: the «no road» rule withheld a required lead in 6 case-runs, the grade-1 / ungraded rule in 1. Flav, 2
    Dec: a grade-2 record with no road only among the first NO_ROAD_TOP_N by the reranker's place (no_road_order; the
    others in grade2_withheld; logged "no_road_top" {n, kept, withheld, by}). v79.19.35.1: the grade-1 / ungraded
    records withheld again, whatever GATES_LEGACY; an accused's general-part article below grade 3 handed over among the
    «Possibili» ("general_part_possible", the fit judging it; "general_part_withheld" logs them as before) -- tier_of.
    v79.19.35.2 (row 146): a grade-2 record no other road hands over whose article the case's rule names (case_rule_keys:
    the fired rules' required articles, the matter floor's raised / held) goes by the road «regola del caso», outside
    the NO_ROAD_TOP_N (after the fit's «sì»; a verified «no» of the fit still takes it out)."""
    legacy = feature_flags.gates_legacy()
    records = state.get("records") or {}
    keys_of = {_key(label): label for label in records}
    out: Dict[str, Any] = {"lines": [], "general_part": [], "grade3": [], "grade2": [], "grade2_why": {},
                           "grade2_withheld": []}
    gp_withheld: List[str] = []
    judge = SecondJudge(state)              # v79.19.15 (Part B): the fit's verdicts, by id
    given: List[str] = []
    for label in line_labels(verified):
        have = keys_of.get(_key(label))
        if have and not (records[have] or {}).get("dropped") and have not in given:
            out["lines"].append(have)
            given.append(have)
    defence = defence_lines(verified)[1]          # v79.19.35.2 (row 153): an accused's «Linea difensiva» first
    first = next((x for x in out["lines"] if defence and _key(x) == _key(defence)), None)
    if first is not None:
        out["lines"] = [first] + [x for x in out["lines"] if x != first]
    ct = contract_type(state)          # v79.19.28: the frame's contract type -- its defining article, after the lines
    if ct:
        have = keys_of.get(_key(ct["article"])) or ct["article"]
        ct["road"] = "lines" if have in given else "contract_type"
        if have not in given:
            out["contract_type"] = [have]
            given.append(have)
        out["contract_type_of"] = ct
    gp_grades = general_part_grades(verified)
    for label in general_part_labels(verified):
        have = keys_of.get(_key(label)) or label
        if have in given:
            continue
        # v79.19.15 (Part A): an accused's general-part article goes at grade 3 only -- by no other road either (its
        # record unchanged); .15's recall: 3 key articles (52, 55, 168-bis c.p.) all graded 3, 6 of 9 noise graded 2
        grade = _grade_of(records.get(have), gp_grades.get(label))
        if grade not in GRADES:
            given.append(have)
            if not judge.rejects(have, grade, rec=records.get(have)):      # v79.19.35.1: a «Possibili» article
                out.setdefault("general_part_possible", []).append(have)
            else:               # 79.19.38.1 (row 154): withheld only what is not handed over among the «Possibili»
                gp_withheld.append(have)
            continue
        given.append(have)
        if not judge.rejects(have, grade, rec=records.get(have)):
            out["general_part"].append(have)
    for label, rec in records.items():
        if not isinstance(rec, dict) or rec.get("dropped") or label in given:
            continue
        if rec.get("grade") in GRADES:
            given.append(label)
            if not judge.rejects(label, rec.get("grade"), rec=rec):
                out["grade3"].append(label)
    anchors = [_key(x) for x in out["lines"] + out["general_part"]]
    charged = charged_keys(state)
    roads: Dict[str, str] = {}
    for label, rec in records.items():
        if not isinstance(rec, dict) or rec.get("dropped") or label in given or rec.get("grade") != 2:
            continue
        # v79.19.15 (item 1): the road first -- the fit judges what would reach the writer (a record no road hands over
        # is withheld by the road rule, never the fit's removal); release: a procedure article never judged
        road = grade2_road(label, rec, anchors, charged)
        if (road or not legacy) and judge.rejects(label, 2, road, rec):
            given.append(label)
            continue
        roads[label] = road
    capped = law_road_cap(roads, records, out["lines"], out["grade3"])      # v79.19.32 (2)
    ruled = case_rule_keys(state) if roads else set()                      # v79.19.35.2 (row 146)
    final: Dict[str, str] = {}
    for label, road in roads.items():
        rec = records[label]
        if label in capped:
            road = ""
        final[label] = road or (GRADE2_ROADS["fit"] if judge.confirms(label, rec) else "") \
            or (GRADE2_ROADS["rule"] if _key(label) in ruled else "")
    # v79.19.35 (gates, Flav): no road -- only the NO_ROAD_TOP_N first by the reranker's place
    no_road = [label for label, road in final.items() if not road and label not in capped]
    top = set(no_road_order(no_road, records)[:no_road_top_n()]) if not legacy else set()
    for label, road in final.items():
        if road or label in top:
            out["grade2"].append(label)
            if road:
                out["grade2_why"][label] = road
            given.append(label)
        else:
            out["grade2_withheld"].append(label)
    if no_road and not legacy:
        ordered = no_road_order(no_road, records)
        out["no_road_top"] = {"n": no_road_top_n(), "kept": [x for x in ordered if x in top],
                              "withheld": [x for x in ordered if x not in top],
                              "by": next((k for k in ("rerank", "fused_rank") if any(
                                  isinstance((records.get(x) or {}).get(k), (int, float)) for x in no_road)), "order")}
    if gp_withheld:                     # v79.19.15 (Part A): present when it holds one
        out["general_part_withheld"] = gp_withheld
    if capped:                          # v79.19.32 (2): present when it holds one
        out["law_road_capped"] = capped
    for label in out["lines"]:          # v79.19.15 (Part B): a line is the step's -- the fit never takes it out
        judge.confirms(label)
    out.update(judge.log())
    return out


class SecondJudge:
    """v79.19.15 (Part B): the fit's verdicts as the writer's second judge (interactive_flow.fit_second_judge,
    state["applicability"]["verdicts"], OPINION_WRITER on): rejects(label, grade, road, rec) -- a «no» that counts
    (applicability.counts_for_no; v79.19.15 release: verified only, never grade 3, never a procedure article --
    procedure_article, or the rito's road), never for a protected article
    (fit_protected: the frame's verified charge, a named article -- kept, logged «fit_protected_kept»); confirms(label,
    rec) -- a verified «sì», never a procedure article. No verdicts (the page's path, the flag off): it rejects and confirms nothing. log(): the
    material's {"fit_rejected", "fit_confirmed", "fit_protected_kept"}, each key only when it holds one."""

    def __init__(self, state: Dict[str, Any]):
        fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
        self.verdicts: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for label, v in ((fit or {}).get("verdicts") or {}).items():
            if isinstance(v, dict):
                self.verdicts.setdefault(_key(label), v)
        self.protected = {_key(x) for x in (fit or {}).get("protected") or [] if x}
        self.rejected: List[str] = []
        self.confirmed: List[str] = []
        self.protected_kept: List[str] = []

    def rejects(self, label: str, grade: Any, road: str = "", rec: Optional[Dict[str, Any]] = None) -> bool:
        from .applicability import counts_for_no
        key = _key(label)
        procedure = road == GRADE2_ROADS["rito"] or procedure_article(label, rec)
        if not counts_for_no(self.verdicts.get(key), grade, procedure):
            self.confirms(label, rec)
            return False
        if key in self.protected:
            if label not in self.protected_kept:
                self.protected_kept.append(label)
            return False
        if label not in self.rejected:
            self.rejected.append(label)
        return True

    def confirms(self, label: str, rec: Optional[Dict[str, Any]] = None) -> bool:
        from .applicability import SI, STATE_VERIFIED
        v = self.verdicts.get(_key(label)) or {}
        ok = v.get("fit") == SI and v.get("state") == STATE_VERIFIED and not procedure_article(label, rec)
        if ok and label not in self.confirmed:
            self.confirmed.append(label)
        return ok

    def log(self) -> Dict[str, List[str]]:
        return {k: list(v) for k, v in (("fit_rejected", self.rejected), ("fit_confirmed", self.confirmed),
                                        ("fit_protected_kept", self.protected_kept)) if v}


def _number(key: Tuple[str, str]) -> Optional[int]:
    m = re.match(r"(\d+)", str(key[0] or ""))
    return int(m.group(1)) if m else None


def _grade_of(rec: Optional[Dict[str, Any]], fallback: Any = None) -> Optional[int]:
    """A record's grade as an int (the view's when the record has none); None when neither holds one."""
    for g in ((rec or {}).get("grade") if isinstance(rec, dict) else None, fallback):
        try:
            if g is not None:
                return int(g)
        except (TypeError, ValueError):
            continue
    return None


def general_part_grades(verified: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.19.15 (Part A): {article: grade} of the general-part section's records (general_part_labels' view)."""
    g = ((verified or {}).get("general_part") or {}) if isinstance(verified, dict) else {}
    return {str(r["article"]): r.get("grade") for r in (g.get("records") or []) if isinstance(r, dict)
            and r.get("article")} if isinstance(g, dict) else {}


def charged_keys(state: Dict[str, Any]) -> set:
    """v79.19.15 (Part A): the keys of the offences the frame charges (case_frame.charges, the held frame's addebiti,
    with the store's aliases: «73 d.P.R. 309/1990» is «73 Testo Unico …»); empty with no frame (CASE_FRAME off)."""
    try:
        from . import case_frame
        from .interactive_flow import _with_aliases
        return {_key(x) for x in _with_aliases(state, case_frame.charges(state))}
    except Exception as exc:    # noqa: BLE001 -- no frame read: no offence charged
        logger.info("opinion_writer: the frame's charges not read: %s", exc)
        return set()


def contract_types() -> List[Dict[str, Any]]:
    """v79.19.28: data/contract_types.json's «types», in order (read once; [] when missing or unreadable, logged)."""
    if "d" not in _CONTRACT_TYPES:
        try:
            with open(CONTRACT_TYPES_FILE, encoding="utf-8") as f:
                _CONTRACT_TYPES["d"] = [t for t in json.load(f).get("types") or [] if isinstance(t, dict)]
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("opinion_writer: %s not read: %s", CONTRACT_TYPES_FILE, exc)
            _CONTRACT_TYPES["d"] = []
    return _CONTRACT_TYPES["d"]


def type_named(words: str) -> Optional[Dict[str, Any]]:
    """v79.19.28: the first contract type (contract_types' order) one of whose «patterns» the words match and none of
    whose «not» patterns does; None."""
    words = " ".join(str(words or "").split())
    for t in contract_types() if words else []:
        if any(re.search(p, words, re.IGNORECASE) for p in t.get("patterns") or []) and \
                not any(re.search(p, words, re.IGNORECASE) for p in t.get("not") or []):
            return t
    return None


def matter_contract(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """v79.19.35.2 (row 148): the contract of the civil matter beside a penal one (state «frame_matters»:
    analysis_step.frame_matters, the civil matter's «contract» -- a contract type's name, by its pretesa's by_contract:
    analysis_step.resolve_pretesa) as contract_type gives one, «field» «frame_matters»; None without one. The PM's case C: {civile, «restituzione»,
    «comodato», 1809 c.c.} and contract_type_of null in 6 of 6 runs."""
    for m in (state or {}).get("frame_matters") or []:
        if not isinstance(m, dict) or m.get("matter") != "civile" or not m.get("contract"):
            continue
        t = next((x for x in contract_types() if str(m["contract"]) in (str(x.get("name") or ""), str(x.get("id") or ""))),
                 None)
        if t and t.get("article"):
            return {"type": t.get("id"), "name": t.get("name"), "article": t["article"],
                    "read": " ".join(str(m.get("pretesa") or "").split())[:200], "field": "frame_matters"}
    return None


def contract_type(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """v79.19.28: the contract type the verified frame names -- {"type", "name", "article" (its defining article),
    "read" (the frame's words), "field"}: its «istituto» testo, else its «addebito_o_domanda» descrizione
    (type_named); None with no frame (CASE_FRAME off), a penal frame (rito PENAL_RITI, or a charge that is a penal
    provision: case_frame.is_penal -- a civil claim, «1453 c.c.», is no offence) or no type named. v79.19.35.2 (row
    148): a penal frame -- the civil matter's contract (matter_contract), when the frame's matters hold one. 79.19.39.2:
    a «penale» matter among the case's matters (state «frame_matters») makes the frame penal here too."""
    from . import case_frame
    held = case_frame.held(state)
    frame = (held or {}).get("frame") if isinstance((held or {}).get("frame"), dict) else {}
    if not frame:
        return None
    rito = frame.get("rito") if isinstance(frame.get("rito"), dict) else {}
    # 79.19.39.2 (Flav, 8 Dec): a penal matter among the case's matters (analysis_step.frame_matters: a rito unverified,
    # «sconosciuto», is penal by the settled charge) is a penal frame too -- the lent car's «prestito di automobile» was
    # read as the frame's own contract (mutuo) and 1809 c.c., the comodato's restitution, left every step as another
    # typed contract's article (line_step.other_contract)
    if str(rito.get("valore") or "") in PENAL_RITI or \
            any(case_frame.is_penal(case_frame.parse_article(x)) for x in case_frame.charges(state)) or \
            any(isinstance(m, dict) and m.get("matter") == "penale" for m in state.get("frame_matters") or []):
        return matter_contract(state)
    for field, part, key in (("istituto", frame.get("istituto"), "testo"),
                             ("addebito_o_domanda", frame.get("addebito_o_domanda"), "descrizione")):
        words = str((part or {}).get(key) or "") if isinstance(part, dict) else ""
        t = type_named(words)
        if t and t.get("article"):
            return {"type": t.get("id"), "name": t.get("name"), "article": t["article"],
                    "read": " ".join(words.split())[:200], "field": field}
    return None


def procedure_article(label: str, rec: Optional[Dict[str, Any]] = None) -> bool:
    """v79.19.15 (release, the fit guards): an article the fit does not judge -- of a procedural code (PROCEDURE_CODES),
    of d.lgs. 150/2011 or d.lgs. 274/2000 (PROCEDURE_LAWS, by special_laws.law_of: the archive name or the sigla), or a
    record that entered by the rito's road (kept «procedura del rito: …»)."""
    if isinstance(rec, dict) and any(str(k).startswith(GRADE2_ROADS["rito"]) for k in rec.get("kept") or []):
        return True
    key = _key(label)
    if key[1] in PROCEDURE_CODES:
        return True
    from . import special_laws
    return (special_laws.law_of(key[1]) or {}).get("id") in PROCEDURE_LAWS


def law_road_cap(roads: Dict[str, str], records: Dict[str, Any], lines: Sequence[str], grade3: Sequence[str],
                 cap: int = LAW_ROAD_CAP) -> Dict[str, str]:
    """v79.19.32 (2): the grade-2 records «legge di una linea» would hand over that the cap leaves out, {label: the
    line of their law} -- line by line (a line of a special law, never a code's), the cap's places go to the law's
    articles by grade, 3 first (its grade-3 records at the writer: grade3, never taken out), then the road's grade-2
    records nearest the line by number, then by the records' order; an article placed by one line is not placed again."""
    law = GRADE2_ROADS["law"]
    road_ = [x for x, r in roads.items() if r == law]
    if not road_:
        return {}
    order = {x: i for i, x in enumerate(records)}
    placed: set = set()
    line_of: Dict[str, str] = {}
    for line in lines:
        lk = _key(line)
        if lk[1] in CODES:
            continue
        m = _number(lk)

        def rank(x: str) -> tuple:
            n = _number(_key(x))
            return (-(_grade_of(records.get(x)) or 0), abs(n - m) if n is not None and m is not None else 10 ** 6,
                    order.get(x, 10 ** 6))
        pool = [x for x in list(grade3) + road_ if _key(x)[1] == lk[1] and x not in placed and _key(x) != lk]
        for x in sorted(dict.fromkeys(pool), key=rank)[:cap]:
            placed.add(x)
        for x in road_:
            if _key(x)[1] == lk[1]:
                line_of.setdefault(x, line)
    return {x: line_of.get(x, "") for x in road_ if x not in placed}


def grade2_road(label: str, rec: Dict[str, Any], anchors: Sequence[Tuple[str, str]],
                charged: Optional[set] = None) -> str:
    """v79.19.13: why a grade-2 record goes to the writer (GRADE2_ROADS), "" when it does not -- its special law holds
    a line («legge di una linea»); in a code, a line is at most GRADE2_NEAR articles away («vicino a una linea»); the
    record is the identified offence (issue_records: kept «reato identificato»). v79.19.15 (item 2): a procedure article
    of the case's rito (issue_records: kept «procedura del rito: …», rito_procedure) -- relevant by its rito.
    v79.19.15 (Part A): «reato identificato» only for an offence the frame charges (charged: charged_keys; None -- a
    caller of 79.19.13 -- every identified offence, as before); .15's recall: 10 noise and no key article by it."""
    if any(str(k).startswith(GRADE2_ROADS["offence"]) for k in rec.get("kept") or []) and \
            (charged is None or _key(label) in charged):
        return GRADE2_ROADS["offence"]
    if any(str(k).startswith(GRADE2_ROADS["rito"]) for k in rec.get("kept") or []):
        return GRADE2_ROADS["rito"]
    key = _key(label)
    if key[1] not in CODES:
        return GRADE2_ROADS["law"] if any(a[1] == key[1] for a in anchors) else ""
    n = _number(key)
    if n is not None and any(a[1] == key[1] and _number(a) is not None and abs(_number(a) - n) <= GRADE2_NEAR
                             for a in anchors):
        return GRADE2_ROADS["near"]
    return ""


def article_labels(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> List[str]:
    """The step's lines first (a line's record whatever its grade), then the live records graded 3 (v79.19.12 item 2;
    79.19.9: 2 or 3), each once. v79.19.10 (item 2): after the lines, an accused's general-part articles of the page's
    section (general_part_labels, a dropped record too), so the uncited-article check keeps a sentence citing one."""
    m = material(state, verified)
    return m["lines"] + m.get("contract_type", []) + m["general_part"] + m["grade3"] + m["grade2"] \
        + m.get("general_part_possible", [])            # v79.19.35.1: the «Possibili»'s general part


def tier_of(label: str, given: Dict[str, Any]) -> str:
    """v79.19.35.1: the group an article of the material is handed over in -- TIER_LINES (a line), TIER_CONFIRMED (the
    contract type, the general part graded 3, grade 3, grade 2 by a road), TIER_POSSIBLE (grade 2 by no road, the general
    part below grade 3); "" for a label not in the material."""
    if label in (given.get("lines") or []):
        return TIER_LINES
    if label in (given.get("contract_type") or []) or label in (given.get("general_part") or []) \
            or label in (given.get("grade3") or []) or label in (given.get("grade2_why") or {}) \
            or label in (given.get("limiting") or []):                      # 79.19.37.1 (addendum)
        return TIER_CONFIRMED
    if label in (given.get("grade2") or []) or label in (given.get("general_part_possible") or []):
        return TIER_POSSIBLE
    return ""


def article_texts(labels: Sequence[str], rows: Sequence[Dict[str, Any]], records: Dict[str, Any]
                  ) -> List[Dict[str, Any]]:
    """[{label, rubrica, text, chars, cut}] for the labels whose row holds a text (the graph's plain_text), each cut
    at PER_ARTICLE_CHARS, the whole at TOTAL_CHARS (an article past the total is left out, listed «omitted»)."""
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows or []:
        if r.get("_article"):
            from .interactive_flow import _key as key_
            by_key.setdefault(key_(r["_article"]), r)
    out: List[Dict[str, Any]] = []
    total = 0
    for label in labels:
        row = by_key.get(_key(label))
        sec = (row or {}).get("s") or {}
        text = " ".join(str(sec.get("plain_text") or "").split())
        if not text:
            out.append({"label": label, "rubrica": "", "text": "", "chars": 0, "cut": False, "omitted": "no_text"})
            continue
        cut = len(text) > PER_ARTICLE_CHARS
        text = text[:PER_ARTICLE_CHARS]
        if total + len(text) > TOTAL_CHARS:
            out.append({"label": label, "rubrica": "", "text": "", "chars": 0, "cut": False, "omitted": "total"})
            continue
        total += len(text)
        rubrica = str(sec.get("titolo_articolo") or (records.get(label) or {}).get("rubrica") or "").strip()
        out.append({"label": label, "rubrica": rubrica, "text": text, "chars": len(text), "cut": cut})
    return out


def _row_key(row: Dict[str, Any]) -> Tuple[str, str]:
    from .interactive_flow import _key as key_
    return key_(tuple(row["_article"]))


def reserve_rows(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The reserve's rows and the general-part rows general_part_grading read from the graph (v79.19.10 item 5)."""
    from .interactive_flow import _restored_rows
    return _restored_rows(list(state.get("reserve") or []) + list(state.get("general_part_rows") or []))


QUESTIONS_LEAD = "Domande poste"       # v79.19.16: the line under the case text when a quesito came in pieces


def engine_questions(state: Dict[str, Any]) -> List[str]:
    """v79.19.35 (row 128): the engine's questions still open (state «questions» not «answered»), each once, at most
    QUESTIONS_MAX, in their order."""
    answered = set((state or {}).get("answered") or {})
    out = [" ".join(str(q.get("text") or "").split()) for q in (state or {}).get("questions") or []
           if isinstance(q, dict) and q.get("id") not in answered]
    return list(dict.fromkeys(x for x in out if x))[:QUESTIONS_MAX]


def questions_line(state: Dict[str, Any]) -> str:
    """v79.19.16 (item 1): «Domande poste: <quesito> (a) <piece> (b) <piece> …» -- the request's questions (intake's,
    the frame's first) each followed by the sub-questions the frame read for it (intake «sub_questions»); "" when no
    quesito came in pieces (the message as 79.19.15's)."""
    got = (state or {}).get("intake") or {}
    subs = {str(q): [str(x) for x in v if str(x).strip()] for q, v in (got.get("sub_questions") or {}).items() if v}
    if not subs:
        return ""
    fold = lambda t: " ".join(str(t or "").split()).lower()         # noqa: E731
    by_fold = {fold(q): v for q, v in subs.items()}
    questions = [str(q) for q in got.get("questions") or [] if str(q).strip()] or list(subs)
    parts = [q + "".join(f" ({chr(ord('a') + i)}) {x}" for i, x in enumerate(by_fold.get(fold(q), [])))
             for q in questions]
    return f"{QUESTIONS_LEAD}: " + " ".join(parts)


def _line_of(verified: Optional[Dict[str, Any]], label: str) -> Tuple[str, Dict[str, Any]]:
    """(«principale» / «subordinata», the line) when label is one of the step's lines, else ("", {}). v79.19.34: a
    matter part's line -- «civile» / «civile, subordinata»."""
    from .analysis_step import DEFENCE_LINE, line_entries
    for part, a in _analyses(verified):
        for kind, x in line_entries(a):         # v79.19.36: the line step's every «subordinata» too
            word = "principale" if kind == "linea_principale" else "difensiva" if kind == DEFENCE_LINE \
                else "subordinata"      # v79.19.36.1
            if _key(str(x["articolo"])) == _key(label):
                return (word if not part else part if word == "principale" else f"{part}, {word}"), x
    return "", {}


def fit_signal(state: Dict[str, Any], label: str) -> str:
    """v79.19.20: the fit's state on an article, as the writer reads it -- «contestato» (a «no» or a «dipende», or a
    perché against the very fact it names), «debole» (verified_weak / unverified), "" otherwise or not judged."""
    v = (((state or {}).get("applicability") or {}).get("verdicts") or {}).get(label)
    if not isinstance(v, dict):
        return ""
    if v.get("fit") in CONTESTED_FITS or v.get("contradicts"):
        return "contestato"
    return "debole" if v.get("state") in WEAK_FIT_STATES else ""


def status_line(label: str, given: Dict[str, Any], verified: Optional[Dict[str, Any]], state: Dict[str, Any]) -> str:
    """v79.19.20: an article's status as the writer's message gives it -- «linea verificata (principale)» (a line the
    step did not verify: «linea (<its stato>)»; the leading line with the fit's weak or contested signal after it),
    «parte generale», «grado 3», «rito» (a grade-2 record of the rito's road), «grado 2, confermato dal giudizio», «grado
    2, <the road>». v79.19.35.2 (row 153): an accused's lines by the defence relabel (defence_lines) -- the «Linea
    difensiva» DIFESA_STATUS, the accusation's line ACCUSA_STATUS, never «linea verificata (principale)»."""
    from .analysis_step import VERIFIED
    if label in (given.get("lines") or []):
        accusa, difesa = defence_lines(verified)
        if difesa and _key(difesa) == _key(label):
            return DIFESA_STATUS
        # 3 Dec review (row 156): under the line step the relabel's «accuse» -- the lead and the charge's own line
        r = verified.get("relabel") if isinstance(verified, dict) else None
        accuse = [accusa] + list((r or {}).get("accuse") or []) if accusa else []
        if any(x and _key(x) == _key(label) for x in accuse):
            return ACCUSA_STATUS
        word, line = _line_of(verified, label)
        stato = str(line.get("stato") or "")
        out = "linea verificata" if stato in ("", VERIFIED) else f"linea ({stato.replace('_', ' ')})"
        out += f" ({word})" if word else ""
        signal = fit_signal(state, label) if word == "principale" else ""
        return out + (f"; giudizio di applicabilità: {signal}" if signal else "")
    if label in (given.get("contract_type") or []):        # v79.19.28
        return CONTRACT_TYPE_STATUS.format(name=(given.get("contract_type_of") or {}).get("name") or "")
    if label in (given.get("limiting") or []):             # 79.19.37.1 (addendum): «limita art. 1153 c.c.»
        return LIMITING_STATUS.format(articles=", ".join(f"art. {r}" for r in (given.get("limiting_of") or {}).get(
            label) or []))
    if label in (given.get("general_part") or []):
        return "parte generale"
    if label in (given.get("grade3") or []):
        return "grado 3"
    if label in (given.get("general_part_possible") or []):        # v79.19.35.1: below grade 3
        grade = ((state or {}).get("records") or {}).get(label, {}).get("grade")
        return f"parte generale, grado {grade}" if isinstance(grade, int) else "parte generale, non graduato"
    why = (given.get("grade2_why") or {}).get(label) or ""
    if why == GRADE2_ROADS["rito"]:
        return "rito"
    if why == GRADE2_ROADS["fit"]:
        return "grado 2, confermato dal giudizio"
    return f"grado 2, {why}" if why else "grado 2"


def called_elements(verified: Optional[Dict[str, Any]], label: str) -> Optional[List[Dict[str, Any]]]:
    """79.19.39 (lever B): the line's elements as the elements call read them (the analysis' «elementi_linea»,
    line_elements; LINE_ELEMENTS on) -- None when the call did not answer for it (the records' verdicts stand)."""
    from . import line_elements
    if not line_elements.enabled():
        return None
    for _, a in _analyses(verified):
        for k, v in (a.get(line_elements.ANALYSIS_KEY) or {}).items():
            if _key(str(k)) == _key(label) and isinstance(v, list):
                return v
    return None


def line_rulings_logged(out: Dict[str, Any], texts: Sequence[Dict[str, Any]], text: str) -> None:
    """79.19.39 (lever A): {line: [estremi]} of the rulings given under each line («line_rulings_given») and of those the
    prose cites («line_rulings_cited»), kept in the result and logged; nothing for lines with none."""
    from .rulings import cites_ruling
    given = {t["label"]: [p["estremi"] for p in t.get("passages") or [] if p.get("estremi")]
             for t in texts if t.get("line_sources") and t.get("text")}
    given = {k: list(dict.fromkeys(v)) for k, v in given.items() if v}
    if not given:
        return
    cited = {k: [e for e in v if cites_ruling(text or "", e)] for k, v in given.items()}
    out["line_rulings_given"], out["line_rulings_cited"] = given, cited
    from .verbose_logger import vlog
    vlog("line_rulings_given", given)
    vlog("line_rulings_cited", cited)


def element_lines(verified: Optional[Dict[str, Any]], label: str, said: Optional[Dict[str, str]] = None) -> List[str]:
    """v79.19.20: a line's elements as the step verified them -- «- <element>: provato (S2, S4)», «… : da provare».
    v79.19.34: a matter part's line its part's. 79.19.38.1 (C1): the cited facts quoted -- «provato (fatti del caso:
    «…»; «…»)», ELEMENT_FACTS, their sentences from said (else the view's «sentences»); an id naming no sentence left
    out: no S-id in the writer's message."""
    called = called_elements(verified, label)          # 79.19.39 (lever B): the elements call's, when it answered
    items = called if called is not None else next((v for _, a in _analyses(verified)
                                                    for k, v in (a.get("elementi") or {}).items()
                                                    if _key(str(k)) == _key(label)), None) or []
    view = (verified or {}).get("sentences") if isinstance(verified, dict) else None
    said = {**({str(k): str(v) for k, v in view.items()} if isinstance(view, dict) else {}), **(said or {})}
    out = []
    for e in items:
        if not isinstance(e, dict):
            continue
        esito = str(e.get("esito") or "da_provare")
        ids = [str(x) for x in e.get("cita_fatti") or []] if esito != "da_provare" else []
        facts = list(dict.fromkeys(" ".join(said[i].split()) for i in ids if said.get(i)))
        text = " ".join(str(e.get("elemento") or e.get("testo") or "").split())
        lead = ""
        if e.get("ruling"):         # v79.19.35 (row 140): a ruling's element -- its estremi outside the cap
            from .analysis_step import RULING_ELEMENT_LEAD
            lead = f"({RULING_ELEMENT_LEAD}: {e['ruling']}) "
            text = text[len(lead):] if text.startswith(lead) else text
        text = lead + text[:ELEMENT_CHARS]
        cited = ELEMENT_FACTS.format(quotes="; ".join(f"«{f}»" for f in facts)) if facts else ""
        out.append(f"- {text}: {ESITI.get(esito, esito.replace('_', ' '))}" + (f" ({cited})" if cited else ""))
    return out


def annotate(texts: Sequence[Dict[str, Any]], given: Dict[str, Any], verified: Optional[Dict[str, Any]],
             state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """v79.19.20: each article text with its «status» (status_line), a line's «elements» (element_lines) and the checked
    rulings' «passages» under it (rulings.writer_passages of the record writer_rulings checked: none unchecked).
    79.19.38 (C1): each passage with the case sentence its S-id names («fatto», sentence_texts) -- the message quotes
    it (ruling_ref): the writer's case text carries no S-ids."""
    from . import rulings
    passages = rulings.writer_passages(state.get("rulings_record")) if state.get("rulings_check") is not None else {}
    by_key = {_key(k): v for k, v in passages.items()}
    said = sentence_texts(state) if by_key else {}
    sources = rulings.reasoning()           # v79.19.33: the passages as sources, with their estremi
    out = []
    for t in texts:
        label = t["label"]
        extra = {"status": status_line(label, given, verified, state), "tier": tier_of(label, given)}
        if label in (given.get("lines") or []):         # 79.19.38.1 (C1): its cited facts quoted
            extra["elements"] = element_lines(verified, label, sentence_texts(state))
            if called_elements(verified, label) is not None:        # 79.19.39 (lever B): the elements call's
                extra["elements_called"] = True
        if by_key.get(_key(label)):         # 79.19.38 (C1): each with its case sentence («fatto»), not its S-id
            extra["passages"] = [{**p, "fatto": said.get(str(p.get("frase") or "").strip("[] "), "")}
                                 for p in by_key[_key(label)]]
            if sources:
                extra["sources"] = True
                if label in (given.get("lines") or []):     # 79.19.39 (lever A): a line's rulings, first
                    extra["line_sources"] = True
        out.append({**t, **extra})
    return out


def sentence_texts(state: Dict[str, Any]) -> Dict[str, str]:
    """79.19.38 (C1): {S-id: the case sentence} -- the state's sentences (interactive_flow.case_sentences when none)."""
    from . import interactive_flow as flow
    try:
        sents = state.get("sentences") or flow.case_sentences(state)
    except Exception:           # noqa: BLE001 -- no sentences read: no ruling carries one
        return {}
    return {str(x.get("id")): " ".join(str(x.get("text") or "").split()) for x in sents or []
            if isinstance(x, dict) and x.get("id") and x.get("text")}


def ruling_ref(p: Dict[str, Any]) -> str:
    """79.19.38 (C1): « (riguarda la frase del caso «…»)» after a passage -- its case sentence (annotate's «fatto»);
    none when the S-id names no sentence; a passage annotate did not see (no «fatto») keeps its S-id as before."""
    if "fatto" in p:
        return f" ({RULING_SENTENCE.format(sentence=p['fatto'])})" if p.get("fatto") else ""
    return f" (riguarda {p['frase']})" if p.get("frase") else ""


def given_rulings(texts: Sequence[Dict[str, Any]]) -> List[str]:
    """v79.19.33: the estremi of the rulings the message gives as sources (annotate's «sources»), in its order."""
    return list(dict.fromkeys(p["estremi"] for t in texts if t.get("sources") and t.get("text")
                              for p in t.get("passages") or [] if p.get("estremi")))


def source_passages(texts: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """v79.19.35 (row 138): {estremi: the passage (or passages, joined) given with it} of the rulings given as
    sources."""
    out: Dict[str, List[str]] = {}
    for t in texts:
        if t.get("sources") and t.get("text"):
            for p in t.get("passages") or []:
                if p.get("estremi") and p.get("text"):
                    out.setdefault(p["estremi"], []).append(str(p["text"]))
    return {k: " ".join(v) for k, v in out.items()}


def writer_cited_tiers(text: str, given: Dict[str, Any]) -> Dict[str, str]:
    """v79.19.35.1: {label: its group (tier_of)} for each article the prose cites (citations.article_refs, by key), in
    the prose's order; one cited from no group (the procedural block's) «nessun gruppo»."""
    from . import citations
    by_key: Dict[Tuple[str, str], str] = {}
    for field in ("lines", "contract_type", "general_part", "grade3", "limiting", "grade2", "general_part_possible"):
        for label in given.get(field) or []:
            by_key.setdefault(_key(label), label)
    out: Dict[str, str] = {}
    for ref in citations.article_refs(text or ""):
        cited = citations.label(ref)
        label = by_key.get(_key(cited))
        out.setdefault(label or cited, tier_of(label, given) if label else "nessun gruppo")
    if (text or "").strip():            # 79.19.38.1 (row 154): the fit-confirmed «Confermati» the prose does not cite
        for label, road in (given.get("grade2_why") or {}).items():
            if road == GRADE2_ROADS["fit"] and label not in out:
                out[label] = CONFIRMED_NOT_CITED
    return out


def article_block(t: Dict[str, Any]) -> str:
    """One article in the writer's message: its heading, its status line (v79.19.20), a line's elements, the text, the
    checked rulings' passages. 79.19.39 (lever A): a line's rulings (annotate's «line_sources») first, after its status
    -- each with its estremi and its passage quoted whole (LINE_SOURCES_LEAD); 79.19.39 (lever B): the elements the
    elements call read under ELEMENTS_LINE_LEAD."""
    out = f"ARTICOLO: {t['label']}" + (f" — {t['rubrica']}" if t.get("rubrica") else "")
    if t.get("status"):
        out += f"\n{STATUS_LEAD}: {t['status']}"
    line_sources = bool(t.get("line_sources") and t.get("passages") and t.get("sources"))
    if line_sources:
        out += f"\n{LINE_SOURCES_LEAD}:\n" + "\n".join(
            f"- {p.get('estremi') or ''}: «{' '.join(str(p['text']).split())}»" + ruling_ref(p) for p in t["passages"])
    if t.get("elements"):
        out += f"\n{ELEMENTS_LINE_LEAD if t.get('elements_called') else ELEMENTS_LEAD}:\n" + "\n".join(t["elements"])
    out += f"\n{t['text']}"
    if t.get("passages") and t.get("sources") and not line_sources:     # v79.19.33: with estremi, principio capped
        from .rulings import principio
        out += f"\n{SOURCES_LEAD}:\n" + "\n".join(
            f"- {p.get('estremi') or ''}: «{principio(p['text'])}»" + ruling_ref(p) for p in t["passages"])
    elif t.get("passages") and not line_sources:
        out += f"\n{PASSAGES_LEAD}:\n" + "\n".join(f"- «{p['text']}»" + ruling_ref(p) for p in t["passages"])
    return out


def human_message(case: str, texts: Sequence[Dict[str, Any]], rendered: str, questions: str = "",
                  reference: str = "", open_questions: Sequence[str] = ()) -> str:
    """The writer's message: the case (v79.19.16: with questions_line's line under it, when given; v79.19.30: the
    case's reference date, REFERENCE_LEAD), the article texts (v79.19.20: each with its status line, a line's elements,
    the checked passages -- article_block), the procedural profiles. v79.19.35 (row 128): open_questions -- the
    engine's questions (engine_questions) under OPEN_POINTS_LEAD (v79.19.35.2, row 145), after the case."""
    parts = [f"{CASE_HEADING}:\n{(case or '').strip()}" + (f"\n{questions.strip()}" if (questions or "").strip() else "")
             + (f"\n\n{REFERENCE_LEAD}: {reference}" if reference else "")]
    if open_questions:                  # 79.19.38.1 (row 175): as statements, never «puoi precisarlo?»
        parts.append(f"{OPEN_POINTS_LEAD}:\n" + "\n".join(f"- {as_statement(q)}" for q in open_questions))
    given = [t for t in texts if t.get("text")]
    if given:
        if any(t.get("tier") for t in given):           # v79.19.35.1: the three labelled groups, in their order
            groups = [(tier, [t for t in given if t.get("tier") == tier]) for tier in TIERS]
            groups.append(("", [t for t in given if t.get("tier") not in TIERS]))
            body = "\n\n".join((f"{tier.upper()}:\n\n" if tier else "") + "\n\n".join(article_block(t) for t in ts)
                                 for tier, ts in groups if ts)
        else:
            body = "\n\n".join(article_block(t) for t in given)
        parts.append(f"{ARTICLES_HEADING}:\n\n" + body)
    if (rendered or "").strip():
        parts.append(f"{PROCEDURE_HEADING}:\n{rendered.strip()}")
    return "\n\n".join(parts)


# --- the four checks --------------------------------------------------------------------------------------------------------

_RULING_RE = re.compile(
    r"\(?\s*(?:Cass(?:azione)?\.?(?:\s*(?:pen|civ)\.?)?(?:\s*,?\s*[Ss]ez\.?\s*[\w.]+)?\s*,?\s*(?:n\.?\s*)?\d+[\w./-]*"
    r"(?:\s*/\s*\d{2,4})?|\b(?:sent|ord)\.\s*(?:n\.?\s*)?\d+[\w./-]*(?:\s*/\s*\d{2,4})?)\s*\)?", re.IGNORECASE)
# 8 Dec (row 199): a citing lead-in left with no object once its ruling reference is taken out («…, come espresso dalla»)
_LEAD_IN_LEFT_RE = re.compile(
    r",?\s*\b(?:così\s+come|come|secondo\s+quanto|secondo|cfr\.?|v\.)\s+(?:[^\W\d_]+\s+){0,3}?"
    r"(?:dalla|dallo|dal|dalle|dai|dagli|della|del|nella|nel|in|da|la|il|lo)(?=\s*(?:[.;:,)]|$))", re.IGNORECASE)
_NUMBER_WORDS = (r"(?:\d+|un[oa]?|due|tre|quattro|cinque|sei|sette|otto|nove|dieci|undici|dodici|quindici|venti|trenta|"
                 r"quaranta|sessanta|novanta|cento|centoventi|centottanta)")
_TERM_RE = re.compile(
    rf"\bentro\s+(?:i\s+|il\s+|le\s+|gli\s+)?{_NUMBER_WORDS}\s+(?:giorni|mesi|anni|giorno|mese|anno)\b|"
    rf"\b{_NUMBER_WORDS}\s+(?:giorni|mesi|anni)\b|"
    r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b|"
    r"\b\d{1,2}\s+(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)"
    r"(?:\s+\d{4})?\b|"
    r"\bdal\s+\d{1,2}(?:[./]\d{1,2}[./]\d{2,4}|\s+(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|"
    r"settembre|ottobre|novembre|dicembre))\b", re.IGNORECASE)     # 28 Nov review (row 115): the bare words are no term
_UNPROVEN_RE = re.compile(r"\bda\s+provare\b|\bnon\s+risulta\b|\ballegazion[ei]\b", re.IGNORECASE)
# v79.19.30: never before a «[da verificare]» -- the mark is its sentence's; split from it, it outlived the sentence a
# check removed (the 1 Dec claims-on prose: bare «[da verificare]» lines, two marks on one sentence)
# v79.19.33: never after «Sez.» either -- «Cass. civ., Sez. II, n. …» was cut in two at «Sez. II», so check 2 never
# saw a ruling cited in full (the corpus's own form) and let it through
_SENT_SPLIT = re.compile(r"(?:(?<!\bn\.)(?<!\bart\.)(?<!\bartt\.)(?<!\bco\.)(?<!\bd\.lgs\.)(?<!\bd\.P\.R\.)(?<!\bd\.l\.)"
                         r"(?<!\bSez\.)(?<!\bsez\.)"
                         r"(?<!\bL\.)(?<!\bCass\.)(?<!\bsent\.)(?<!\bord\.)(?<!\bD\.Lgs\.)(?<!\bD\.lgs\.)(?<!\bD\.L\.)"
                         r"(?<!\bD\.P\.R\.)(?<!\bd\.P\.R\.)(?<!\bD\.M\.)(?<!\bl\.)(?<=[.!?;])\s+(?!\[da verificare\])"
                         r"|(?<=\[da verificare\])\s+)(?=[A-ZÀ-ÖØ-Ý«\"“(\[*\d-])")


def _sentences(paragraph: str) -> List[str]:
    return [x for x in _SENT_SPLIT.split(paragraph) if x.strip()]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


_QUOTED_RE = re.compile(r"[«\"“]([^«»\"“”]+)[»\"”]")
QUOTE_MIN_WORDS = 6             # 79.19.38 (C2): a quotation of a passage -- at least this many of its words


def _words_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def repeated_rulings(text: str, rulings: Sequence[str] = (), passages: Sequence[str] = (),
                     statutes: Sequence[str] = ()) -> Tuple[str, List[str]]:
    """79.19.38 (C2): a ruling sentence or a ruling's passage the prose gives more than once, cut to the first -- (the
    text, the sentences removed). A ruling sentence: one citing a given ruling (rulings: their estremi,
    rulings.cites_ruling) or quoting a given passage (at least QUOTE_MIN_WORDS words of it in «…», words no given
    article text holds -- statutes: the article's own words a passage quotes are the article's, «perdurante e grave
    stato di ansia o di paura» of 612-bis c.p.); a later one with the same words is removed, as is a later sentence
    whose every passage quotation was already given; right after a removed one, a sentence repeating an earlier
    sentence word for word goes too («Questo principio è applicabile al caso, …», repeated with it). Every other
    sentence as written; a paragraph left empty is dropped."""
    from .rulings import cites_ruling
    given = [k for k in (_words_key(p) for p in passages or []) if k]
    laws = [k for k in (_words_key(x) for x in statutes or []) if k]

    def quotes(sentence: str) -> List[str]:
        out = []
        for q in _QUOTED_RE.findall(sentence):
            k = _words_key(q)
            if len(k.split()) >= QUOTE_MIN_WORDS and any(k in p for p in given) and not any(k in x for x in laws):
                out.append(k)
        return out
    seen_rulings: set = set()
    seen_quotes: set = set()
    seen_all: set = set()
    removed: List[str] = []
    out_paragraphs: List[str] = []
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            out_paragraphs.append(paragraph)
            continue
        kept: List[str] = []
        after_removed = False
        for sentence in _sentences(paragraph):
            key = _words_key(sentence)
            quoted = quotes(sentence)
            ruling = bool(quoted) or any(cites_ruling(sentence, e) for e in rulings or [])
            repeat = ruling and (key in seen_rulings or (quoted and all(q in seen_quotes for q in quoted)))
            if repeat or (after_removed and key in seen_all):
                removed.append(sentence.strip()[:200])
                after_removed = True
                continue
            after_removed = False
            if ruling:
                seen_rulings.add(key)
            seen_quotes.update(quoted)
            seen_all.add(key)
            kept.append(sentence.strip())
        if kept:
            out_paragraphs.append(" ".join(kept))
    return ("\n".join(out_paragraphs) if removed else text), removed


# --- 79.19.38.1 (Antonelo's rows 155-185, Flav 4 Dec) ------------------------------------------------------------------------
REPEAT_MIN_CHARS = 20           # row 184: a sentence this long or longer, repeated word for word, is cut to the first
_BOLD_END_RE = re.compile(r"(?<=[.!?]\*\*)\s+(?=\S)")


def repeated_sentences(text: str) -> Tuple[str, List[str]]:
    """Row 184: any sentence of REPEAT_MIN_CHARS characters or more the prose repeats word for word (its words, case,
    punctuation and markdown aside) cut to its first occurrence -- (the text, the sentences removed); a line left empty
    is dropped. The computed section collapses its own (interactive_flow.unknown_once)."""
    seen: set = set()
    removed: List[str] = []
    out: List[str] = []
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            out.append(paragraph)
            continue
        kept: List[str] = []
        # a bold sentence closing before more text on its line («**…reato.** Sì.») is a sentence of its own
        for sentence in (x for s in _sentences(paragraph) for x in _BOLD_END_RE.split(s) if x.strip()):
            key = _words_key(sentence)
            if len(sentence.strip()) >= REPEAT_MIN_CHARS and key in seen:
                removed.append(sentence.strip()[:200])
                continue
            if len(sentence.strip()) >= REPEAT_MIN_CHARS:
                seen.add(key)
            kept.append(sentence.strip())
        if kept:
            lead = paragraph[:len(paragraph) - len(paragraph.lstrip())]
            out.append(lead + " ".join(kept))
    if not removed:
        return text, []
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), removed


# Row 185 (invented law references): a law the prose cites by act and number -- «L. 689/1981», «d.lgs. n. 150 del
# 2011», «D.Lgs. 1 settembre 2011, n. 150» -- must be one the register knows (corpus_laws' corpus_expected laws,
# special_laws' table: number, and year when the citation gives one); a sentence citing one it does not («D.Lgs. 2026»:
# no act numbered 2026) is removed, as an article outside the material is (references_removed)
_MONTHS = r"(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)"
_LAW_REF_RE = re.compile(
    r"(?<![\w.'’])(?:legge|decreto\s+legislativo|decreto[- ]legge|d\.\s?lgs\.?|d\.\s?p\.\s?r\.?|d\.\s?l\.|l\.)\s*"
    rf"(?:\d{{1,2}}°?\s+{_MONTHS}\s+(?P<y1>\d{{4}})\s*,?\s*n\.\s*(?P<n1>\d{{1,5}})"
    rf"|(?:n\.\s*)?(?P<n2>\d{{1,5}})(?:\s*/\s*(?P<y2>\d{{4}}|\d{{2}})(?!\d)|\s+del\s+(?:\d{{1,2}}°?\s+{_MONTHS}\s+)?"
    r"(?P<y3>\d{4}))?)(?![\d/])", re.IGNORECASE)


def register_laws() -> set:
    """{(number, year)} of every law the register knows: data/corpus_expected.json's laws, data/special_laws.json's."""
    from . import corpus_laws, special_laws
    out = {(str(s.get("number") or ""), str(s.get("year") or ""))
           for s in (corpus_laws.expected().get("laws") or {}).values()}
    out |= {(str(x.get("number") or ""), str(x.get("year") or "")) for x in special_laws.laws() if isinstance(x, dict)}
    return {(n, y) for n, y in out if n}


def unregistered_refs(sentence: str, known: Optional[set] = None) -> List[str]:
    """Row 185: the law references of a sentence the register does not know (register_laws), as written."""
    known = register_laws() if known is None else known
    out: List[str] = []
    for m in _LAW_REF_RE.finditer(sentence or ""):
        number = m.group("n1") or m.group("n2") or ""
        year = m.group("y1") or m.group("y2") or m.group("y3") or ""
        if len(year) == 2:
            year = ("19" if int(year) > 30 else "20") + year
        if not any(n == number and (not year or y == year) for n, y in known):
            out.append(" ".join(m.group(0).split()))
    return out


# Row 185 (invented terms): a legal-looking term -- servitù / azione / contratto / reato and the qualifier after it --
# whose qualifier no article text, ruling passage or case sentence given to the writer holds is flagged TERM_MARK at
# its first occurrence; a later one prints the noun alone (the term not repeated): «servitù acquavolta» on a_percorso
TERM_MARK = "[termine non riscontrato]"
# 79.19.38.2 (row 191): logged, not printed, until the flagged terms of a larger set are read -- on the 24 answers of
# 79.19.38.1 its three marks were ordinary phrases («azione principale», «azione collettiva», «reati distinti») and it
# caught none of the two terms the reviewers named; with False the sentence is left as written, «terms_unknown» logged
PRINT_TERM_MARKS = False
_LEGAL_TERM_RE = re.compile(r"\b(?P<noun>servit[uù]|azion[ei]|contratt[oi]|reat[oi])\s+(?P<q>[a-zà-ù]{4,})\b",
                            re.IGNORECASE)
# not a qualifier: function words, and a past participle (the term's state, «contratto stipulato», «reato commesso»)
_TERM_NOT_QUALIFIER = re.compile(
    r"^(?:della|delle|dello|degli|nella|nelle|nello|negli|sulla|sulle|alla|alle|allo|agli|dalla|dalle|dallo|dagli|"
    r"sono|viene|vengono|venga|siano|fosse|sarebbe|sarebbero|può|possa|possono|deve|debba|devono|anche|solo|quindi|"
    r"come|quale|quali|quando|dove|mentre|perché|poiché|contro|verso|senza|dopo|prima|entro|oltre|presso|tramite|"
    r"ovvero|oppure|nonché|ossia|cioè|ancora|sempre|inoltre|tuttavia|questo|questa|quello|quella|stesso|stessa|"
    r"altro|altra|altri|altre|tale|tali|ogni|alcun[oaie]?|nessun[oa]?|proprio|propria|suoi|sue|loro|ha|hanno|"
    r"meno|più|molto|poco|così|qui|ora|già|mai|sia|abbia|abbiano|"
    # a verb after the noun («la servitù potrebbe», «il reato decorre», «l'azione dovrà») -- on the 72: 20 of 47
    r"comporta|dipende|decorre|prevede|consente|richiede|riguarda|resta|rimane|sussiste|integra|configura|"
    r"presuppone|esclude|comprende|deriva|nasce|scatta|decade|matura|spetta|tutela|mira|serve|vale|ricorre|appare|"
    r"sembra|risulta|costituisce|rientra|consiste|produce|determina|implica|obbliga|impone|attribuisce|esiste|"
    r"\w+(?:rebbe|rebbero|ebbe|ebbero|rà|anno|ono)|"
    r"\w+(?:at|it|ut|ess|ost|ert|ers|ott)[oaie])$", re.IGNORECASE)


def _fold(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", (text or "").lower()) if not unicodedata.combining(c))


def _qualifier_stem(word: str) -> str:
    w = _fold(word)
    return w[:max(4, min(6, len(w) - 1))]


def unknown_terms(sentence: str, vocabulary: str) -> List[Tuple[str, str]]:
    """Row 185: [(the term as written, its noun)] of the sentence whose qualifier's stem the vocabulary (the texts
    given to the writer) does not hold."""
    folded = _fold(vocabulary)
    out = []
    for m in _LEGAL_TERM_RE.finditer(sentence or ""):
        q = m.group("q")
        if _TERM_NOT_QUALIFIER.match(q):
            continue
        if not re.search(rf"\b{re.escape(_qualifier_stem(q))}", folded):
            out.append((m.group(0), m.group("noun")))
    return out


# Row 155 (an article misstated): a sentence saying what an article rules («X, disciplinato dall'art. N») where X's
# words do not match the article's rubrica -- none of X's content stems in it, or a stem its rubrica negates
# («Comodato senza determinazione di durata», art. 1810 c.c., for «comodato a tempo determinato») -- is marked
# VERIFY_MARK, as a pena its article does not give (article_misstated)
_STATES_RE = re.compile(
    r"(?P<x>[^.;:()\n«»]{3,160}?)\s*,?\s*(?:che\s+)?(?:è\s+|sono\s+|viene\s+|vengono\s+|risulta\s+)?"
    r"(?:disciplinat|regolat)\w*\s+(?:dall['’]\s*|dagli\s+|nell['’]\s*|negli\s+|ex\s+)?art(?:t|icol[oi])?\.?\s*"
    r"(?P<num>\d+(?:-[a-z]+)?)\s*(?:,?\s*(?:co\.|comma)\s*\d+\s*,?)?\s*"
    r"(?P<code>c\.\s?p\.\s?c\.|c\.\s?p\.\s?p\.|c\.\s?c\.|c\.\s?p\.)", re.IGNORECASE)
_STATES_WORDS = 5               # the words of X read: the last ones before «disciplinato»
_GENERIC_STEMS = {"reato", "delit", "fatti", "fatto", "norma", "disci", "istit", "ipote", "condo", "appli", "ambit",
                  "rient", "fatti", "diritt", "dirit", "fondo", "fonda", "quest", "quell", "prese", "spec", "speci",
                  "regol", "previ", "sensi", "parte", "propr", "relat", "mater", "event", "rifer", "pena", "contr",
                  "azion", "tutel", "esser", "dalla", "della", "nella", "sulla", "anche", "quale", "sono", "viene",
                  "caso", "conce", "figur", "fatti", "ogget"}
_NEGATED_RE = re.compile(r"\b(?:senza|non)\s+(?:la\s+|il\s+|alcuna?\s+)?([a-zà-ü]{4,})", re.IGNORECASE)


def misstated_articles(sentence: str, rubriche: Dict[Tuple[str, str], str]) -> List[Dict[str, str]]:
    """Row 155: [{article, rubrica, said}] the sentence states against its article's rubrica (rubriche: {key: the
    rubrica} of the given texts; an article with none is not read)."""
    out = []
    for m in _STATES_RE.finditer(sentence or ""):
        code = re.sub(r"\s+", "", m.group("code")).lower()
        label = f"{m.group('num')} {code}"
        rubrica = (rubriche or {}).get(_key(label)) or ""
        if not rubrica:
            continue
        said = " ".join(re.findall(r"[\wàèéìòù'’]+", m.group("x"))[-_STATES_WORDS:])
        mine = _stems(said) - _GENERIC_STEMS
        theirs = _stems(rubrica)
        negated = {w[:5] for w in _NEGATED_RE.findall(rubrica.lower())}
        flipped = (mine & negated) and not re.search(r"\b(?:senza|non)\b", said, re.IGNORECASE)
        if mine and (not mine & theirs or flipped):
            out.append({"article": label, "rubrica": rubrica, "said": said})
    return out


# Row 167: the writer's message's own labels never in the prose -- the computed block named as it is printed
# (PRINTED_SECTION), a sentence holding another internal label removed (internal_removed)
PRINTED_SECTION = "sezione 5 («{title}»)"
_BLOCK_REF_RE = re.compile(
    r"\b(?:(?P<prep>nel|del|al|dal|sul|il)\s+)?blocco\s+(?:processuale|calcolato|dei\s+profili\s+processuali|"
    r"[«\"“]?\s*profili\s+processuali(?:\s*\(\s*calcolati(?:\s+dal\s+codice)?\s*\))?\s*[»\"”]?)"
    r"|[«\"“]?\s*\bprofili\s+processuali\s*\(\s*calcolati(?:\s+dal\s+codice)?\s*\)\s*[»\"”]?", re.IGNORECASE)
_PREP_F = {"nel": "nella", "del": "della", "al": "alla", "dal": "dalla", "sul": "sulla", "il": "la"}
_INTERNAL_LABEL_RE = re.compile(
    r"\bTESTI DEGLI ARTICOLI\b|\bPUNTI DA CHIARIRE\b|\bPRONUNCE SUI FATTI\b|\bGIURISPRUDENZA SUI FATTI\b|"
    r"\b(?:STATO|ELEMENTI|LINEE|CONFERMATI|POSSIBILI)\s*:|\bnessun gruppo\b|\bgrado [123]\b|"
    r"\b(?:tra|fra)\s+i\s+(?:Confermati|Possibili)\b|\btesi dell['’]accusa, da contrastare\b")


def printed_labels(sentence: str) -> Tuple[str, List[str]]:
    """Row 167: (the sentence with the computed block named as printed, the internal labels it holds -- the sentence
    goes when any)."""
    from . import plan_then_write as ptw
    title = PRINTED_SECTION.format(title=ptw.SECTION_TITLES[4])

    def named(m: "re.Match[str]") -> str:
        prep = _PREP_F.get((m.group("prep") or "").lower(), "")
        return f"{prep} {title}".strip()
    out = _BLOCK_REF_RE.sub(named, sentence)
    return out, [m.group(0) for m in _INTERNAL_LABEL_RE.finditer(out)]


# Row 175: the open points reach the writer as statements and never print as a question to the user
_ASK_RE = re.compile(r"\s*[:,]?\s*(?:puoi|potresti|può)\s+(?:precisarl|indicarl|chiarirl|confermarl)[oaie]\s*\?",
                     re.IGNORECASE)
OPEN_POINT_STATEMENT = "Da chiarire con il cliente: {point}."


def as_statement(question: str) -> str:
    """Row 175: an open point as a statement -- «Il caso non dice X: puoi precisarlo?» -> «Il caso non dice X.», any
    other question -> OPEN_POINT_STATEMENT."""
    q = " ".join(str(question or "").split())
    q = _ASK_RE.sub(".", q)
    parts = []
    for p in re.split(r"(?<=\?)\s+", q):
        if p.endswith("?"):
            p = p[:-1].strip()
            p = OPEN_POINT_STATEMENT.format(point=p[:1].lower() + p[1:])
        parts.append(p)
    return " ".join(parts)


def _term_present(term: str, rendered_norm: str) -> bool:
    """The term's words (its number and unit, its date, its «prescrizione» / «decadenza») are in the rendered section."""
    t = _norm(term)
    if t in rendered_norm:
        return True
    words = [w for w in re.findall(r"[\wàèéìòù./]+", t) if w not in ("entro", "dal", "i", "il", "le", "gli")]
    return bool(words) and all(w in rendered_norm for w in words)


def _stems(text: str) -> set:
    return {w[:5] for w in re.findall(r"[a-zà-ü]{4,}", (text or "").lower())}


def proven_facts(verified: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The step's verified «provato» elements with their cited facts' texts: [{article, element, fact}]."""
    v = verified if isinstance(verified, dict) else {}
    a = v.get("analysis") or {}
    sents = v.get("sentences") or {}
    out = []
    for article, els in (a.get("elementi") or {}).items():
        for e in els or []:
            if not isinstance(e, dict) or e.get("esito") != "provato":
                continue
            for sid in e.get("cita_fatti") or []:
                fact = str(sents.get(str(sid)) or "")
                if fact:
                    out.append({"article": str(article), "element": str(e.get("elemento") or ""), "fact": fact})
    return out


def writer_rendered(rendered: str, labels: Sequence[str], records: Dict[str, Any]) -> str:
    """29 Nov review (row 119): the procedural section as the writer reads it and its checks cite from -- a line that
    opens on an offence (a c.p. article from 241 on, the code's special part) the grader graded below 2 and the
    writer is not given is left out; every other line as rendered (prescription, complaint, probation, plea, civil
    terms). The printed section 5 (final_text) is unchanged."""
    from . import citations
    keep = {_key(x) for x in labels}
    rejected = {_key(label) for label, rec in (records or {}).items()
                if isinstance(rec, dict) and isinstance(rec.get("grade"), int) and rec["grade"] < 2} - keep
    out: List[str] = []
    for line in (rendered or "").split("\n"):
        refs = citations.article_refs(line)
        first = _key(citations.label(refs[0])) if refs else None
        if first and first in rejected and first[1] == "c.p." and (_number(first) or 0) >= 241:
            continue
        out.append(line)
    return "\n".join(out)


def empty_log() -> Dict[str, Any]:
    return {"articles_removed": [], "rulings_stripped": [], "terms_flagged": [], "terms_unmarked_by_known": [],
            "facts_contested": [], "date_removed": [], "bare_marks": [], "rulings_ungrounded": [],
            "rito_removed": [], "pena_flagged": [],         # v79.19.37 (A, lever 2)
            # 79.19.38.1: rows 185 (references, terms), 167 (internal labels), 175 (questions), 155 (an article misstated)
            "references_removed": [], "terms_unknown": [], "internal_removed": [], "questions_restated": [],
            "article_misstated": [],
            "procedibilita_removed": []}        # 79.19.39 (row 195): a procedibilità §5's line contradicts


# --- v79.19.37 (A, lever 2): the rite table and the pena the code read, against the prose ---------------------------------
# rito_removed {rites, sentence}: a sentence proposing a rito (131-bis, the patteggiamento …) the charge's table marks
# PRECLUDED (lawyer_method.charge_rites: state["rites"]) -- removed, as articles_removed; a sentence saying it is
# precluded, excluded, not admitted stays (lawyer_method._offers). pena_flagged {issues, sentence}: a sentence stating
# a pena range none of its offence's article states (procedural_facts.by_number's «pene»: every range of the text), or a
# prescription in years neither art. 157's for that pena nor with art. 161's quarter (procedural_facts.
# prescription_years) -- marked VERIFY_MARK, as terms_flagged. The offence: the one the sentence names (its article, or
# its rubrica's first word); a sentence naming none is left alone, and so is a rule stated for a class of offences
# («per i reati puniti con la reclusione fino a cinque anni»: a procedural threshold, no offence's pena). On the 48 saved
# answers of 3 Dec the only-offence default flagged four such sentences and the rissa's pena in a 584 answer.
_PRESCRI_RE = re.compile(r"\bprescri\w*", re.IGNORECASE)
_CLASS_RULE_RE = re.compile(r"\b(?:reati|delitti|contravvenzioni)\s+(?:che\s+sono\s+)?punit\w*|\bper\s+i\s+(?:reati|delitti)\b|"
                            r"\bsoglia\b|\blimite\s+(?:di|edittale)\b", re.IGNORECASE)
_BARE_PENA_RE = re.compile(r"\b(?:la\s+)?pena\s+(?:detentiva\s+|edittale\s+)?(?=da\s|fino\s+a\s)", re.IGNORECASE)
_RANGE_RE = re.compile(r"\b(?:reclusione|arresto)\s+(?:da\s+[^,;.]{1,40}?\s+a\s+|fino\s+a\s+|non\s+inferiore\s+a\s+)"
                       r"[^,;.]{1,25}?\b(?:anni|anno|mesi|mese|giorni)\b", re.IGNORECASE)


def precluded_rites(rites: Sequence[Dict[str, Any]]) -> set:
    """The riti (lawyer_method.RITE_NAMES ids) the table marks precluded and no status admits."""
    from . import lawyer_method as LM
    admitted = {x.get("id") for x in rites or [] if x.get("status") in LM.ADMITTED}
    return {x.get("id") for x in rites or [] if x.get("status") == LM.PRECLUDED and x.get("id") in LM.RITE_NAMES} \
        - admitted


# 79.19.38.2 (row 192): a precluded rito's sentence removed where it opened its paragraph left the paragraph on its
# second sentence, right under the heading, written to follow the one removed («Tuttavia, …», «In tal caso …») -- the
# next sentence kept opens the paragraph: one referring back to the removed sentence goes with it (a «rito_removed»
# entry with «follows»), a connective tying it to it is taken off, its first letter upper-case, the removed sentence's
# list marker before it («next_opens» {was, now} on the entry)
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_LEAD_MARKUP_RE = re.compile(r"^[*_«\"“(\s]*")
_OPENING_CONNECTIVE_RE = re.compile(
    r"^(?:tuttavia|inoltre|peraltro|pertanto|quindi|infatti|invece|comunque|dunque|altresì|del\s+resto|"
    r"d['’]altra\s+parte|d['’]altro\s+canto|ciò\s+nonostante|ciononostante|nondimeno|in\s+ogni\s+caso|"
    r"in\s+alternativa|in\s+subordine|di\s+conseguenza|per\s+contro|al\s+contrario|oltre\s+a\s+ciò|"
    r"allo\s+stesso\s+modo|analogamente|parimenti|ma|però|anzi)\b\s*,?\s*", re.IGNORECASE)
_BACK_REFERENCE_RE = re.compile(
    r"^(?:(?:anche\s+)?in\s+(?:tal|tale|questo|quel|simile)\s+(?:caso|ipotesi|evenienza|prospettiva|sede)\b|"
    r"(?:anche\s+)?in\s+(?:questa|tale|quella|simile)\s+(?:ipotesi|evenienza|prospettiva|sede)\b|"
    r"a\s+(?:tal|tale|questo)\s+(?:fine|scopo|riguardo|proposito)\b|per\s+accedervi\b|"
    r"(?:tale|questo|questa|detto|detta|siffatto|siffatta|il\s+medesimo|la\s+medesima|lo\s+stesso|la\s+stessa)\s+"
    r"(?:rito|riti|procedimento|beneficio|istituto|soluzione|strada|opzione|via|percorso|richiesta|definizione|"
    r"accordo)\b|ess[oaie]\b|ciò\b|così\b)", re.IGNORECASE)


def paragraph_opening(sentence: str, marker: str = "") -> str:
    """79.19.38.2 (row 192): the sentence as the opening of its paragraph (see above); "" when it refers back to the
    sentence removed before it."""
    mark = _LIST_MARK_RE.match(sentence)
    lead = mark.group(0) if mark else marker
    body = sentence[mark.end():] if mark else sentence.lstrip()
    pre = _LEAD_MARKUP_RE.match(body).group(0)
    rest = _OPENING_CONNECTIVE_RE.sub("", body[len(pre):], count=1)
    more = _LEAD_MARKUP_RE.match(rest).group(0)          # «Peraltro, **la difesa** …»: the markup after it too
    pre, rest = pre + more, rest[len(more):]
    if not rest.strip() or _BACK_REFERENCE_RE.match(rest):
        return ""
    return lead + pre + rest[:1].upper() + rest[1:]


def offers_precluded(sentence: str, rites: Sequence[Dict[str, Any]]) -> List[str]:
    """The precluded riti a sentence proposes (lawyer_method._offers, per clause); [] for a sentence of the code's own
    rito lines (own_rite_sentence) or one saying they are not available."""
    from . import lawyer_method as LM
    bad = precluded_rites(rites)
    if not bad or not LM._offers(sentence, bad) or LM.own_rite_sentence(sentence, rites):
        return []
    return [k for k in sorted(bad) if LM.RITE_NAMES[k].search(sentence)]


def _offences_named(sentence: str, offences: Dict[str, Dict[str, Any]]) -> List[str]:
    """The offences a sentence names: «art. N», or the first word of its rubrica (its stem: «maltrattament…»)."""
    out = []
    for n, o in (offences or {}).items():
        if re.search(rf"\bart(?:icolo|t)?\.?\s*{re.escape(n)}\b(?!-)", sentence, re.IGNORECASE):
            out.append(n)
            continue
        first = next(iter(re.findall(r"[a-zà-ü]+", str((o or {}).get("rubrica") or "").lower())), "")
        if len(first) >= 5 and re.search(rf"\b{re.escape(first[:max(5, len(first) - 2)])}\w*", sentence, re.IGNORECASE):
            out.append(n)
    return out


def figure_issues(sentence: str, offences: Optional[Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """[{kind «pena» | «prescrizione», articles, said, code}] -- the figures of a sentence its offence's text does not
    give (see above); [] with no offence or no figure."""
    from . import lawyer_method as LM, procedural_facts
    which = _offences_named(sentence, offences or {})
    if not which:
        return []
    out: List[Dict[str, Any]] = []
    plain = sentence if re.search(r"\b(?:reclusione|arresto)\b", sentence, re.IGNORECASE) else \
        _BARE_PENA_RE.sub("reclusione ", sentence)              # «con pena da quattro a nove anni»: a detention
    said = LM.pena_of(plain) if not _CLASS_RULE_RE.search(sentence) else {}
    if said.get("known") and said.get("high") is not None and not said.get("ergastolo") and not said.get("pecuniary"):
        allowed = set()
        for n in which:
            f = (offences[n] or {}).get("facts") or {}
            allowed |= {(LM.figure_days(lo), LM.figure_days(hi)) for lo, hi in f.get("pene") or []
                        if lo is not None and hi is not None}
            p = LM.pena_of(f.get("pena") or "")
            if p.get("high") is not None and p.get("low") is not None:
                allowed.add((LM.figure_days(p["low"]), LM.figure_days(p["high"])))
        if allowed and (LM.figure_days(said["low"]), LM.figure_days(said["high"])) not in allowed:
            out.append({"kind": "pena", "articles": [f"{n} c.p." for n in which],
                        "said": [said["low"], said["high"]], "code": sorted(allowed)})
    m = _PRESCRI_RE.search(sentence)
    if m:
        years = [d for d in LM.figures_in(_RANGE_RE.sub(" ", sentence[m.start():])) if d >= 360]
        allowed_d = set()
        for n in which:
            y = procedural_facts.prescription_years(n, ((offences[n] or {}).get("facts") or {}).get("pena"))
            if y:
                allowed_d |= {LM.figure_days(y), LM.figure_days(y * 1.25)}
        bad = [d for d in years if allowed_d and d not in allowed_d]
        if bad:
            out.append({"kind": "prescrizione", "articles": [f"{n} c.p." for n in which],
                        "said": [round(d / 360, 2) for d in bad], "code": sorted(round(d / 360, 2) for d in allowed_d)})
    return out


# --- v79.19.30: the dates -- the case's reference date given to the writer; a date the prose states that neither the
# case nor the computed block (nor the reference date) has is removed and counted (v79.19.31: date_removed) --------------

MONTHS = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
          "novembre", "dicembre")
_MONTH_RE = "|".join(MONTHS)
_DAY_MONTH_RE = re.compile(rf"\b(\d{{1,2}})(?:°|º)?\s+({_MONTH_RE})(?:\s+(\d{{4}}))?\b|\b(\d{{1,2}})[./](\d{{1,2}})[./](\d{{4}})\b",
                           re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(rf"(?<!\d\s)(?<!\d)\b({_MONTH_RE})\s+(?:del\s+|dell'anno\s+)?(\d{{4}})\b", re.IGNORECASE)
_MONTH_ONLY_RE = re.compile(rf"\b({_MONTH_RE})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<![/\d.-])\b((?:19|20)\d{2})\b(?![/\d])")
REFERENCE_LEAD = claims_first.REFERENCE_LEAD


def _dates(text: str) -> List[Tuple[Optional[int], int, Optional[int], str]]:
    """The dates a text states: (day, month, year or None, as written); a month and year without a day: day None."""
    out: List[Tuple[Optional[int], int, Optional[int], str]] = []
    spans = []
    for m in _DAY_MONTH_RE.finditer(text or ""):
        if m.group(2):
            out.append((int(m.group(1)), MONTHS.index(m.group(2).lower()) + 1,
                        int(m.group(3)) if m.group(3) else None, m.group(0)))
        else:
            if not 1 <= int(m.group(5)) <= 12:
                continue
            out.append((int(m.group(4)), int(m.group(5)), int(m.group(6)), m.group(0)))
        spans.append(m.span())
    for m in _MONTH_YEAR_RE.finditer(text or ""):
        if not any(a <= m.start() < b for a, b in spans):
            out.append((None, MONTHS.index(m.group(1).lower()) + 1, int(m.group(2)), m.group(0)))
    return out


def date_context(text: str, reference: str = "") -> Dict[str, Any]:
    """What a stated date is read against (the case text and the computed block; the reference date's year): its dates,
    the months it names, the years it names."""
    both = f"{text or ''}\n{reference or ''}"
    return {"dates": {(d, m, y) for d, m, y, _ in _dates(both)},
            "months": {MONTHS.index(x.lower()) + 1 for x in _MONTH_ONLY_RE.findall(both)},
            "years": {int(x) for x in _YEAR_RE.findall(both)}}


def date_known(day: Optional[int], month: int, year: Optional[int], ctx: Dict[str, Any]) -> bool:
    """A day and month the context states (its year, if the prose gives one, the context's for that date -- or, the
    context giving none, a year it names); a month and year: a month the context names, a year it names."""
    if day is None:
        return month in ctx["months"] and year in ctx["years"]
    same = [y for d, m, y in ctx["dates"] if d == day and m == month]
    if not same:
        return False
    return year is None or year in same or (None in same and year in ctx["years"])


_ACT_BEFORE_RE = re.compile(r"(?:\bd\.\s*lgs|\bd\.\s*l|\blegge|\bl|\bd\.\s*p\.\s*r|\bdpr|\bdecreto(?:\s+\w+)?|\bd\.\s*m|"
                            r"\bregolamento|\bdirettiva)\.?\s*(?:n\.\s*\d+\s*)?(?:del\s+)?$", re.IGNORECASE)


# v79.19.31: a date the case and the block do not have is taken out of the prose, with the words that lead to it
# («entro il», «quindi entro il», «dal», «scade il» …); what is left must still read as a sentence, else it goes
_DATE_LEAD = (r"(?:\s*,?\s*(?:e\s+)?(?:quindi|cioè|cioe'|ossia|ovvero|vale\s+a\s+dire|pertanto)\s*,?)?"
              r"\s*(?:(?:entro|fino|sino)(?:\s+e\s+non\s+oltre)?\s+(?:al(?:l['’])?|il|l['’])?\s*|"
              r"(?:a\s+partire\s+)?dal(?:l['’])?\s*|(?:che\s+)?scad\w*\s+(?:il\s+|l['’]|in\s+)?|in\s+data\s+|"
              r"alla\s+data\s+del\s+|(?:al|il|l['’]|del|nel|a|ad)\s+)?")
_DANGLING_END_RE = re.compile(r"\b(?:entro|il|lo|la|l['’]|dal|dall['’]|al|all['’]|del|di|da|a|e|che|per|in|con|su|"
                              r"ovvero|quindi|cioè|ossia|ma|o|nel|alla|della|decorre|scade|scadrà|termine)\s*[.;:]?\s*$",
                              re.IGNORECASE)


# 5 Dec review (row 190): the date taken out with the verb of its own clause («… il termine per l'impugnazione scade il
# <data>.» -> «… il termine per l'impugnazione.») leaves a subject with no verb -- the sentence goes; a relative («…,
# che scade il <data>, …») loses its clause only, as before
_DATE_VERB_RE = r"(?<!che\s)\bscad\w*\s+(?:il\s+|l['’]|in\s+)?\*{0,2}\s*"


def without_dates(sentence: str, dates: Sequence[str]) -> str:
    """The sentence with each date (as written) and the words leading to it taken out; "" when what is left is no
    sentence (under four words, or ending on a preposition or an article), or when the date goes with the verb of
    its own clause (_DATE_VERB_RE)."""
    out = sentence
    for d in dates:
        if re.search(_DATE_VERB_RE + re.escape(d), out, re.IGNORECASE):
            return ""
        rx = re.compile(_DATE_LEAD + r"\*{0,2}\s*" + re.escape(d) + r"\*{0,2}(?:\s*\([^)]*\))?", re.IGNORECASE)
        out = rx.sub(" ", out, count=1)
    out = re.sub(r"[,;:]\s*\)", ")", out)          # v79.19.35: «(Cass. …, n. 87/2026, )» -> «(… n. 87/2026)»
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    out = re.sub(r"[,;:]+\s*([.;:]?)$", r"\1", out).strip()
    if out and out[-1] not in ".!?;:":
        out += "."
    body = re.sub(r"\s*\[da verificare\]\s*$", "", out)
    if len(re.findall(r"\w+", body)) < 4 or _DANGLING_END_RE.search(body):
        return ""
    return out


def invented_dates(sentence: str, ctx: Dict[str, Any]) -> List[str]:
    """The dates of the sentence the context does not have (date_known), as written; an act's date in its citation
    («D.Lgs. 15/6/2015, n. 81», «legge 15 luglio 1966, n. 604») is no date of the case."""
    out = []
    for d, m, y, w in _dates(sentence):
        at = sentence.find(w)
        after, before = sentence[at + len(w):at + len(w) + 8], sentence[max(0, at - 30):at]
        if re.match(r"\s*,?\s*n\.\s*\d", after) or _ACT_BEFORE_RE.search(before):
            continue
        if not date_known(d, m, y, ctx):
            out.append(w)
    return out


def reference_date(state: Dict[str, Any]) -> str:
    """v79.19.30: the case's reference date as the writer is given it -- the case's own present (fact_signals.present:
    «oggi», «alla data odierna», the date the case presents as current), else the day of the request (reply_today)."""
    from . import fact_signals as fs
    facts: Dict[str, Any] = {}
    try:
        if (state or {}).get("analysis"):
            from .interactive_flow import _facts, _restored_analysis
            facts = _facts(_restored_analysis(state["analysis"])) or {}
    except Exception:           # noqa: BLE001 -- the request's day then
        facts = {}
    got = fs.present(facts) if facts.get("present_date") else None
    if got and got[1][0] == got[1][1]:
        return f"{fs._written_day(got[1][0])} (la data attuale del caso)"
    return f"{fs._written_day(fs.reply_today())} (la data della richiesta)"


def checks(text: str, given: Sequence[str], rendered: str, verified: Optional[Dict[str, Any]], known: str = "",
           dated: str = "", rulings: Sequence[str] = (), passages: Optional[Dict[str, str]] = None,
           rites: Sequence[Dict[str, Any]] = (), offences: Optional[Dict[str, Dict[str, Any]]] = None,
           vocabulary: str = "", rubriche: Optional[Dict[Tuple[str, str], str]] = None
           ) -> Tuple[str, Dict[str, Any]]:
    """The four code checks on the prose: (the text as printed, {"articles_removed": [...], "rulings_stripped": [...],
    "terms_flagged": [...], "terms_unmarked_by_known": [...], "facts_contested": [...]}). v79.19.10 (item 1):
    terms_unmarked_by_known {terms, sentence} -- the terms absent from the rendered section that the known text (the
    case, the given articles) let through unmarked. v79.19.30: a date is read against dated (the case text, the
    rendered section, the reference date; known and rendered when not given) -- one it does not have flagged and
    counted in "date_removed" {dates, sentence, now} -- v79.19.31: taken out, the sentence rewritten without it or
    dropped (without_dates), a month and year too; repeated marks made one, a mark left alone
    dropped ("bare_marks"). v79.19.33: rulings -- the estremi of the rulings given as sources: a citation of one of
    them stays (rulings.cites_ruling), every other is stripped as before; "rulings_cited" (present when rulings are
    given) the given ones the prose cites. v79.19.35 (row 138): passages -- {estremi: the passage given with it}: a citation of
    a given ruling whose sentence shares no content with its passage (rulings.grounded) is stripped too, logged in
    "rulings_ungrounded" {estremi, sentence}. v79.19.37 (A): rites (the charge's table) -- a sentence proposing a rito it
    marks precluded removed («rito_removed»); offences (state["offence_procedure"]) -- a pena or a prescription its
    offence's text does not give marked («pena_flagged»).
    79.19.38.1 (Antonelo's rows 155-185, Flav 4 Dec): check 1 as before -- the articles of the material and of the
    procedural section as the writer reads it (printed as §5) count as given; a sentence citing a §5 article keeps its
    figures checked (terms_flagged against the section, pena_flagged); a law reference the register does not know removes its sentence («references_removed», row 185); with vocabulary
    (the texts given), a legal term whose qualifier none holds flagged TERM_MARK once, the noun alone after («terms_
    unknown», row 185); with rubriche, a sentence stating an article against its rubrica marked («article_misstated»,
    row 155); the writer's message's own labels («internal_removed», row 167) and a question to the user («questions_
    restated», row 175) never printed. 79.19.39 (row 195): offences -- a sentence stating a procedibilità the offence's
    §5 line contradicts removed («procedibilita_removed», procedural_facts.contradicted), as a precluded rito's."""
    from . import citations, procedural_facts
    from .rulings import cites_ruling, content_stems, grounded
    # 28 Nov review (row 115): the articles the rendered procedural section names are citable too; a term the case
    # text or a given article states word for word (known) is not marked. 79.19.38.1 (Flav, 4 Dec, after row 155):
    # kept -- §5 prints them; their figures are still read against it (terms_flagged, pena_flagged)
    allowed = {_key(x) for x in given} | {_key(citations.label(r)) for r in citations.article_refs(rendered or "")}
    laws_known = register_laws()
    terms_seen: Dict[str, str] = {}             # row 185: a flagged term -> its noun (printed alone after)
    rendered_norm = _norm(rendered)
    known_norm = _norm(known)
    ctx = date_context(dated or f"{known or ''}\n{rendered or ''}")
    log: Dict[str, Any] = empty_log()
    if rulings:
        log["rulings_cited"] = []
    facts = proven_facts(verified)
    out_paragraphs: List[str] = []
    text = re.sub(rf"(?:{re.escape(VERIFY_MARK)}\s*){{2,}}", VERIFY_MARK + " ", text or "")
    previous = ""                   # v79.19.35.1 (row 138): the last sentence with content of its own, any paragraph
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            out_paragraphs.append(paragraph)
            continue
        kept: List[str] = []
        reopen: Optional[str] = None     # row 192: a removed rito sentence opened the paragraph (its list marker)
        reopen_log = "rito_removed"      # 79.19.39: the log of the removal that opened it (or procedibilita_removed)
        for sentence in _sentences(paragraph):
            # v79.19.35.1 (row 138): a citation standing alone on its line («- Cass. …;», «(Cass. …).») belongs to the
            # sentence before it -- grounded on that sentence's content
            alone = not content_stems(_RULING_RE.sub(" ", sentence))
            prior, previous = previous, (previous if alone else sentence)
            if sentence.strip() == VERIFY_MARK:         # v79.19.30: a mark whose sentence is gone
                log["bare_marks"].append(paragraph[:200])
                continue
            refs = citations.article_refs(sentence)
            outside = [citations.label(r) for r in refs if _key(citations.label(r)) not in allowed]
            if outside:
                log["articles_removed"].append({"articles": list(dict.fromkeys(outside)), "sentence": sentence[:200]})
                continue
            unknown_laws = unregistered_refs(sentence, laws_known)
            if unknown_laws:            # row 185: a law the register does not know -- as an article outside the material
                log["references_removed"].append({"references": list(dict.fromkeys(unknown_laws)),
                                                  "sentence": sentence[:200]})
                continue
            sentence, labels = printed_labels(sentence)
            if labels:                  # row 167: the writer's message's own labels
                log["internal_removed"].append({"labels": list(dict.fromkeys(labels)), "sentence": sentence[:200]})
                continue
            if _ASK_RE.search(sentence):            # row 175: never a question to the user in the opinion
                now = _ASK_RE.sub(".", sentence).replace("..", ".")
                log["questions_restated"].append({"sentence": sentence[:200], "now": now[:200]})
                sentence = now
            offered = offers_precluded(sentence, rites) if rites else []
            if offered:                 # v79.19.37 (A): a rito the table precludes is never proposed
                log["rito_removed"].append({"rites": offered, "sentence": sentence[:200]})
                if not kept:            # row 192: it opened its paragraph -- the next sentence kept opens it
                    mark = _LIST_MARK_RE.match(sentence)
                    reopen, reopen_log = reopen or (mark.group(0) if mark else ""), "rito_removed"
                continue
            contra = procedural_facts.contradicted(sentence, offences, list((rubriche or {}).values())) \
                if offences else []
            if contra:                  # 79.19.39 (row 195): a procedibilità §5's line contradicts, as rito_removed
                log["procedibilita_removed"].append({"articles": [x["article"] for x in contra],
                                                     "said": contra[0]["said"],
                                                     "line": {x["article"]: x["line"] for x in contra},
                                                     "sentence": sentence[:200]})
                if not kept:
                    mark = _LIST_MARK_RE.match(sentence)
                    reopen, reopen_log = reopen or (mark.group(0) if mark else ""), "procedibilita_removed"
                continue
            stripped = sentence

            def ruling(m: "re.Match[str]") -> str:
                hit = next((e for e in rulings or () if cites_ruling(m.group(0), e)), "")
                claim = (f"{prior} " if alone else "") + sentence.replace(m.group(0), " ")     # v79.19.35.1
                if hit and (passages or {}).get(hit) and not grounded(claim, passages[hit]):
                    log["rulings_ungrounded"].append({"estremi": hit, "sentence": sentence[:200]})   # row 138
                    return ""
                if hit:                     # v79.19.33: a ruling given as a source stays
                    return m.group(0)
                log["rulings_stripped"].append(m.group(0).strip())
                return ""
            cut = len(log["rulings_ungrounded"]) + len(log["rulings_stripped"])
            stripped = _RULING_RE.sub(ruling, stripped)
            for e in rulings or ():
                if cites_ruling(stripped, e) and e not in log["rulings_cited"]:
                    log["rulings_cited"].append(e)
            stripped = re.sub(r"\(\s*\)", "", stripped)
            stripped = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", stripped)).strip()
            if len(log["rulings_ungrounded"]) + len(log["rulings_stripped"]) > cut:    # 8 Dec (row 199)
                stripped = re.sub(r"^((?:[-*•]|\d+[.)])\s+)?[,;:]\s*", r"\1", _LEAD_IN_LEFT_RE.sub("", stripped).strip())
                stripped = stripped[:1].upper() + stripped[1:]
                if sentence.rstrip().endswith(".") and stripped and not stripped.endswith((".", "!", "?", ":", ";")):
                    stripped += "."     # the reference took the full stop with it ([\w./-]* after its number)
            # v79.19.31: a date neither the case nor the block nor the reference date has is removed -- the sentence
            # rewritten without it, or dropped (without_dates) -- and counted; the writer's instruction stays
            invented = invented_dates(stripped, ctx)
            if invented:
                now = without_dates(stripped, list(dict.fromkeys(invented)))
                log["date_removed"].append({"dates": list(dict.fromkeys(invented)), "sentence": stripped[:200],
                                            "now": now[:200]})
                if not now:
                    continue
                stripped = now
            terms = [m.group(0) for m in _TERM_RE.finditer(stripped)]
            missing = [t for t in terms if not _dates(t) and not _term_present(t, rendered_norm)
                       and _norm(t) not in known_norm]
            # v79.19.10 (item 1): each term absent from the rendered section that the known text let through, logged
            let_through = [t for t in terms if not _term_present(t, rendered_norm) and _norm(t) in known_norm]
            if let_through:
                log["terms_unmarked_by_known"].append({"terms": list(dict.fromkeys(let_through)),
                                                       "sentence": stripped[:200]})
            if missing and not stripped.endswith(VERIFY_MARK):
                log["terms_flagged"].append({"terms": list(dict.fromkeys(missing)), "sentence": stripped[:200]})
                stripped = f"{stripped} {VERIFY_MARK}"
            issues = figure_issues(stripped, offences) if offences else []
            if issues:                  # v79.19.37 (A): a pena or a prescription the article does not give
                log["pena_flagged"].append({"issues": issues, "sentence": stripped[:200]})
                if not stripped.endswith(VERIFY_MARK):
                    stripped = f"{stripped} {VERIFY_MARK}"
            misstated = misstated_articles(stripped, rubriche) if rubriche else []
            if misstated:               # row 155: what the article rules, against its rubrica
                log["article_misstated"].append({"articles": misstated, "sentence": stripped[:200]})
                if not stripped.endswith(VERIFY_MARK):
                    stripped = f"{stripped} {VERIFY_MARK}"
            for term, noun in (unknown_terms(stripped, vocabulary) if vocabulary else []):
                first = _fold(term) not in terms_seen           # row 185: flagged once, the noun alone after
                terms_seen.setdefault(_fold(term), noun)
                if PRINT_TERM_MARKS:            # row 191: off -- logged only, the sentence as written
                    stripped = stripped.replace(term, f"{term} {TERM_MARK}" if first else noun, 1)
                log["terms_unknown"].append({"term": term, "first": first, "printed": PRINT_TERM_MARKS,
                                             "sentence": stripped[:200]})
            if facts and _UNPROVEN_RE.search(stripped):
                mine = _stems(stripped)
                for f in facts:
                    theirs = _stems(f["fact"])
                    if theirs and len(mine & theirs) >= max(2, min(3, len(theirs) // 2)):     # the fact restated
                        log["facts_contested"].append({**f, "sentence": stripped[:200]})
            if reopen is not None:      # row 192: the paragraph's first sentence now
                opened = paragraph_opening(stripped, reopen)
                last = log[reopen_log][-1]          # 79.19.39: the removal that opened it, a rito's or a procedibilità's
                if not opened:
                    log[reopen_log].append({**{k: last[k] for k in ("rites", "articles", "said") if k in last},
                                            "sentence": stripped[:200], "follows": True})
                    continue
                if opened != stripped:
                    last["next_opens"] = {"was": stripped[:200], "now": opened[:200]}
                stripped, reopen = opened, None
            kept.append(stripped)
        if kept:
            out_paragraphs.append(" ".join(kept))
    return "\n".join(out_paragraphs).strip(), log


# --- the call ---------------------------------------------------------------------------------------------------------------

def graph_rows(labels: Sequence[str], fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None
               ) -> List[Dict[str, Any]]:
    """v79.19.13: the rows of labels read from the graph (fetch: cenni.graph_tools' by default); [] when it fails."""
    from .interactive_flow import _documents, _parse_label
    try:
        if fetch is None:
            from . import cenni
            fetch = cenni.graph_tools(_documents)[0]
        return [r for r in fetch([tuple(_parse_label(x)) for x in labels]) or [] if r.get("_article")]
    except Exception as exc:        # noqa: BLE001 -- a row missing is a text missing, as before
        logger.info("opinion writer: the grade-2 rows' fetch failed: %s", exc)
        return []


def limiting_material(state: Dict[str, Any], given: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                      query: Optional[Callable[[List[Dict[str, str]]], List[Dict[str, Any]]]] = None,
                      fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None
                      ) -> List[Dict[str, Any]]:
    """79.19.37.1 (addendum, Flav, 4 Dec: «B»): the articles of the same Capo / Sezione that limit a line or a
    «Confermato» and name it (limiting.find; query: its graph read) into the material -- given «limiting» (their labels,
    in the rules' order) and «limiting_of» {label: the rules}: under «Confermati», status LIMITING_STATUS. One already a
    line or a «Confermato» stays as it is; one among the «Possibili» (grade 2 by no road, the general part below grade
    3) moves up; one the fit removed or verifiably said «no» to, a repealed one, one with no text: left out. The rows of
    the new ones from the given rows, else the graph (fetch, graph_rows). Logged «limiting_added» {added [{article,
    limits, why, from}], skipped [{article, limits, why}]}. Returns the rows of the ones handed over."""
    from . import limiting, topic_groups
    from .applicability import NO, STATE_VERIFIED
    from .article_text import row_abrogated
    from .interactive_flow import _parse_label, fit_removed_keys
    from .verbose_logger import vlog
    road2 = given.get("grade2_why") or {}
    rules = list(dict.fromkeys(given["lines"] + given.get("contract_type", []) + given["general_part"] + given["grade3"]
                               + [x for x in given["grade2"] if x in road2]))
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows or []:
        if r.get("_article"):
            by_key.setdefault(_row_key(r), r)
    refs = []
    for label in rules:
        row = by_key.get(_key(label))
        doc, num = topic_groups.unit_key(row) if row else ("", "")
        if doc and num:
            refs.append((label, doc, num))
    try:
        found = limiting.find(refs, query) if refs else []
    except Exception as exc:        # noqa: BLE001 -- no graph: the material as before
        logger.info("opinion writer: the limiting articles' read failed: %s", exc)
        vlog("limiting_added", {"added": [], "skipped": [], "error": f"{type(exc).__name__}: {exc}"[:200]})
        return []
    if not found:
        return []
    records = state.get("records") or {}
    record_of = {_key(x): x for x in records}
    confirmed = {_key(x) for x in rules}
    removed = fit_removed_keys(state)
    verdicts = SecondJudge(state).verdicts
    possible = [x for x in given["grade2"] if x not in road2] + list(given.get("general_part_possible") or [])
    added: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    chosen: List[Tuple[str, Dict[str, Any], bool]] = []
    for e in found:
        label = f"{e['number']} {_parse_label(e['rules'][0])[1]}"
        k = _key(label)
        label = record_of.get(k, label)
        v = verdicts.get(k) or {}
        why = "già tra le linee o i confermati" if k in confirmed else "rimosso dal giudizio" if k in removed else \
            "giudizio «no» verificato" if v.get("fit") == NO and v.get("state") == STATE_VERIFIED else ""
        if why:
            skipped.append({"article": label, "limits": e["rules"], "why": why})
            continue
        chosen.append((label, e, any(_key(x) == k for x in possible)))
    missing = [label for label, _, _ in chosen if _key(label) not in by_key]
    new_rows = [r for r in graph_rows(missing, fetch) if r.get("_article")] if missing else []
    for r in new_rows:
        by_key.setdefault(_row_key(r), r)
    out_rows: List[Dict[str, Any]] = []
    given["limiting"], given["limiting_of"] = [], {}
    for label, e, moved in chosen:
        row = by_key.get(_key(label))
        if row is None or not str((row.get("s") or {}).get("plain_text") or "").strip() or row_abrogated(row):
            skipped.append({"article": label, "limits": e["rules"], "why": "abrogato" if row is not None
                            and row_abrogated(row) else "testo non trovato"})
            continue
        if moved:
            given["grade2"] = [x for x in given["grade2"] if _key(x) != _key(label)]
            if given.get("general_part_possible"):
                given["general_part_possible"] = [x for x in given["general_part_possible"] if _key(x) != _key(label)]
        out_rows.append(row)
        given["limiting"].append(label)
        given["limiting_of"][label] = list(e["rules"])
        added.append({"article": label, "limits": e["rules"], "why": e["why"], "from": "possibili" if moved
                      else "nuovo"})
    if not given["limiting"]:
        given.pop("limiting")
        given.pop("limiting_of")
    vlog("limiting_added", {"added": added, "skipped": skipped})
    return out_rows


def write(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]], case: str,
          rendered: str, call: Optional[Callable[[List[Any], int], str]] = None,
          fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None,
          limits: Optional[Callable[[List[Dict[str, str]]], List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """The opinion on the answer's material: {"text" (checked), "raw", "articles" [labels given], "texts" [{label,
    chars, cut, omitted?}], "checks", "seconds", "error", "prompt_chars", "material" (v79.19.12: material())}. A
    failed call: text "" and the error (the page is printed as today). v79.19.15 (release): "material_chars" (the
    article texts given, at most TOTAL_CHARS), "omitted" (the labels the total left out), "call_s" (the call alone).
    79.19.37.1 (addendum): limits -- the limiting articles' graph read (limiting_material; limiting.graph_query)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    t0 = time.time()
    records = state.get("records") or {}
    given_material = material(state, verified)          # v79.19.12 (item 2): lines + grade 3, grade 2 withheld
    # 79.19.37.1 (addendum, «B»): the same unit's articles that limit a line or a «Confermato», under «Confermati»
    limiting_rows = limiting_material(state, given_material, list(rows or []) + reserve_rows(state), limits, fetch)
    # v79.19.13: and the grade-2 records a road hands over (article_labels' order)
    labels = (given_material["lines"] + given_material.get("contract_type", []) + given_material["general_part"]
              + given_material["grade3"] + given_material.get("limiting", [])       # 79.19.37.1 (addendum)
              + given_material["grade2"]                                            # v79.19.28: the contract type's
              + given_material.get("general_part_possible", []))            # v79.19.35.1: the «Possibili»'s
    # v79.19.10 (item 2): a general-part article's row may be in the reserve only (general_part_grading reads both);
    # v79.19.13: a grade-2 record's too
    road_rows = given_material["grade2"] + given_material.get("contract_type", [])     # v79.19.28: and the type's
    wanted = {_key(x) for x in general_part_labels(verified)} | {_key(x) for x in road_rows}
    have = {_row_key(r) for r in rows or [] if r.get("_article")}
    extra = [r for r in reserve_rows(state) if r.get("_article") and _row_key(r) in wanted - have]
    # v79.19.13: a grade-2 record with no row in the rows or the reserve (a record the build listed, never saved: 10-bis
    # and 21-octies L. 241/1990 in the confirmation recall) read from the graph, as general_part_grading reads its own
    missing = [x for x in road_rows
               if _key(x) not in have | {_row_key(r) for r in extra if r.get("_article")}]
    if missing:
        extra += graph_rows(missing, fetch)
    extra += limiting_rows
    texts = article_texts(labels, list(rows or []) + extra, records)
    texts = annotate(texts, given_material, verified, state)      # v79.19.20: status, elements, checked passages
    given = [t["label"] for t in texts if t.get("text")]
    rendered = writer_rendered(rendered, labels, records)      # 29 Nov review (row 119)
    reference = reference_date(state)                         # v79.19.30
    asked = engine_questions(state)                       # v79.19.35 (row 128)
    human = human_message(case, texts, rendered, questions_line(state), reference, asked)   # v79.19.16: «Domande poste»
    sources = given_rulings(texts)                 # v79.19.33: the checked rulings given as sources
    parts = civil_parts(verified)                  # v79.19.34: a civil matter beside the penal one
    system = system_text(bool(sources), two_parts=bool(parts))
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    raw, error = "", ""
    material_chars = sum(int(t.get("chars") or 0) for t in texts)
    omitted = [t["label"] for t in texts if t.get("omitted") == "total"]
    logger.info("opinion_writer: %d articles, %d characters of article text (cap %d), %d in the message%s",
                len(given), material_chars, TOTAL_CHARS, len(system) + len(human),
                f"; left out by the total: {', '.join(omitted)}" if omitted else "")
    t_call = time.time()
    fell_back: Dict[str, Any] = {}
    claims = (claims_path(state, case, texts, rendered, call, fell_back=fell_back, reference=reference)  # v79.19.30
              if claims_first.enabled() else None)
    cut = False
    drafts: List[Dict[str, Any]] = []
    if claims is not None:
        raw, error = claims.pop("raw"), claims.pop("error")
    else:
        # 79.19.39.1 (WRITER_BEST_OF_TWO): the call twice at once on the same messages, each draft through the checks
        drafts = writer_drafts(call, messages, 2 if best_of_two() else 1)
    call_s = round(time.time() - t_call, 1)
    flagged: List[str] = []
    srcs_of_claims = claims.pop("_srcs", []) if claims is not None else []
    if claims is not None and raw.strip():      # v79.19.30: a legal statement no kept claim holds, marked
        raw, flagged = claims_first.unmatched(raw, claims["kept_claims"], srcs_of_claims)
    known = case + "\n" + "\n".join(str(t.get("text") or "") for t in texts)
    dated = f"{case}\n{rendered}\n{reference}"           # v79.19.30: a date only from the case, the block, the reference
    if sources:                                         # v79.19.33: and a given ruling's own date and year
        dated += "\n" + "\n".join(sources)
    # 79.19.38.1 (row 185): a legal term's words -- the article texts, the rulings' passages, the case's sentences, and
    # the computed section the writer is given (code-written: «azione civile» there is no term the writer made up)
    vocabulary = "\n".join([known, rendered or ""] + [str(p.get("text") or "") for t in texts
                                                     for p in t.get("passages") or []])
    rubriche = {_key(t["label"]): str(t.get("rubrica") or "") for t in texts if t.get("text") and t.get("rubrica")}
    all_passages = [str(p.get("text") or "") for t in texts for p in t.get("passages") or []]

    def finished(draft: str) -> Tuple[str, Dict[str, Any]]:
        """The draft as printed and its checks' log: the checks, the procedibilità reconciled, the repetitions cut."""
        text_, log_ = checks(draft, given, rendered, verified, known=known, dated=dated, rulings=sources,
                             passages=source_passages(texts), rites=state.get("rites") or (),        # v79.19.37 (A)
                             offences=state.get("offence_procedure"), vocabulary=vocabulary,         # 79.19.38.1
                             rubriche=rubriche) if draft.strip() else ("", empty_log())
        # v79.19.30: an offence the block makes d'ufficio by a proved condition is never «a querela» in the prose
        log_["procedibilita_fixed"] = []
        if text_ and state.get("offence_procedure"):
            from . import procedural_facts
            text_ = procedural_facts.reconcile_prose(text_, state["offence_procedure"], log_["procedibilita_fixed"])
        # 79.19.38 (C2): a ruling sentence or passage the prose repeats, cut to the first (logged repetition_removed)
        log_["repetition_removed"] = []
        if text_:
            text_, log_["repetition_removed"] = repeated_rulings(text_, sources, all_passages,
                                                                 [str(t.get("text") or "") for t in texts])
            text_, again = repeated_sentences(text_)          # 79.19.38.1 (row 184): any sentence, word for word
            log_["repetition_removed"] += again
        return text_, log_

    pick: Dict[str, Any] = {}
    if claims is not None:
        text, log = finished(raw)
    else:
        raw, error, cut, text, log, pick = pick_draft(drafts, finished)
    if log["repetition_removed"]:
        from .verbose_logger import vlog
        vlog("repetition_removed", {"where": "prose", "removed": log["repetition_removed"]})
    cited_tiers = writer_cited_tiers(text, given_material)          # v79.19.35.1: each cited article's group
    if cited_tiers:
        from .verbose_logger import vlog
        vlog("writer_cited_tiers", cited_tiers)
    out = {"text": text, "raw": raw, "articles": given, "lines": line_labels(verified), "material": given_material,
           "writer_cited_tiers": cited_tiers,
           "texts": [{k: v for k, v in t.items() if k not in ("text", "elements", "passages", "sources", "line_sources",
                                                               "elements_called")} for t in texts],
           "checks": log,
           "seconds": round(time.time() - t0, 1), "error": error, "prompt_chars": len(system) + len(human),
           "max_tokens": MAX_TOKENS, "material_chars": material_chars, "omitted": omitted, "call_s": call_s,
           "cut": cut}                  # 79.19.39.1: the kept draft cut at its token limit (finish_reason «length»)
    if pick:                            # 79.19.39.1 (WRITER_BEST_OF_TWO): the two drafts' scores, the one kept
        out["writer_pick"] = pick
    out["reference_date"] = reference
    if asked:                           # v79.19.35 (row 128): the engine's questions the writer was given
        out["questions_given"] = asked
    if parts:                           # v79.19.34: the opinion in two parts, the civil matter's lines
        out["parts"] = [{"matter": p.get("matter"), "pretesa": p.get("pretesa") or "",
                         "lines": line_labels({"analysis": p.get("analysis") or {}})} for p in parts]
    if sources:                         # v79.19.33: the rulings given as sources, and those the prose cites
        out["rulings_given"] = sources
        out["rulings_cited"] = list(log.get("rulings_cited") or [])
        line_rulings_logged(out, texts, text)           # 79.19.39 (lever A): the lines' own, given and cited
        if log.get("rulings_ungrounded"):           # v79.19.35 (row 138)
            from .verbose_logger import vlog
            vlog("rulings_ungrounded", {"rulings": log["rulings_ungrounded"]})
    if claims is not None:              # v79.19.30: the claims, their check, the sentences no kept claim holds
        claims["unmatched"] = flagged
        claims["unsupported"] = claims_first.unsupported(text)     # v79.19.30: the «Sulle fonti disponibili …» sentences
        out["claims"] = claims
        _log_claims(claims)
    elif fell_back:                     # the claims call failed or held no claim: why, and its reply's length
        out["claims_fallback"] = fell_back
    from . import opinion_scope
    if opinion_scope.enabled():         # 79.19.39.1 (OPINION_SCOPE): full / limited / none, after the checks
        opinion_scope.apply(state, verified, out, case)
    return out


# --- 79.19.39.1 (Flav, 7 Dec): best of two ---------------------------------------------------------------------------------
# WRITER_BEST_OF_TWO (default true): the writer's single call (CLAIMS_FIRST off) made twice at once on the same messages;
# each draft through the same code checks (write's «finished»: checks, the procedibilità reconciled, the repetitions
# cut), scored by what they removed or flagged -- SCORE_KEYS, one per entry --, the lower total kept, a tie the first; a
# draft whose call failed or left no text is never kept while the other has one. Logged «writer_pick» {drafts [{score,
# counts, chars, error, cut, call_s}], picked, tie, same (the two replies identical)}. Under DETERMINISTIC_CALLS both
# calls go at temperature 0 with the same seed: the drafts differ only where the server's batching makes them differ
# («same» says when they did not). false: one call, as 79.19.39. Addendum (Flav): the second draft at
# SECOND_DRAFT_TEMPERATURE (0.4) -- its seed kept under DETERMINISTIC_CALLS --, the first as before; each draft's
# temperature logged.
BEST_OF_TWO_FLAG = "WRITER_BEST_OF_TWO"
SCORE_KEYS = ("articles_removed", "rulings_ungrounded", "references_removed", "rito_removed", "procedibilita_removed",
              "repetition_removed", "pena_flagged", "terms_flagged")


SECOND_DRAFT_TEMPERATURE = 0.4
_DRAFT = threading.local()               # the draft's temperature on this thread (writer_draft), read by _default_call


def best_of_two() -> bool:
    return feature_flags.enabled(BEST_OF_TWO_FLAG, default=True)


def draft_temperature() -> Optional[float]:
    """The temperature this thread's writer draft asks (None: the call's own -- deterministic_calls.sampling)."""
    return getattr(_DRAFT, "temperature", None)


def _finish_reason() -> Optional[str]:
    try:
        from . import ai_chat
        return getattr(ai_chat.last_reply, "finish_reason", None)
    except Exception:           # noqa: BLE001
        return None


def _reset_finish_reason() -> None:
    try:
        from . import ai_chat
        ai_chat.last_reply.finish_reason = None
    except Exception:           # noqa: BLE001
        pass


def writer_draft(call: Optional[Callable[[List[Any], int], str]], messages: List[Any],
                 temperature: Optional[float] = None) -> Dict[str, Any]:
    """One writer call: {raw, error, cut (the reply's finish_reason «length», read on this thread), call_s,
    temperature (the one asked; None: the call's own)}. temperature: this thread's draft temperature while it runs."""
    t = time.time()
    _reset_finish_reason()
    _DRAFT.temperature = temperature
    try:
        raw = str((call or _default_call)(messages, MAX_TOKENS) or "")
        return {"raw": raw, "error": "", "cut": _finish_reason() == "length", "call_s": round(time.time() - t, 1),
                "temperature": temperature}
    except Exception as exc:        # noqa: BLE001 -- no draft: the other one, else no opinion (the page stands)
        error = f"{type(exc).__name__}: {exc}"[:300]
        logger.warning("opinion_writer: the call failed: %s", error)
        return {"raw": "", "error": error, "cut": False, "call_s": round(time.time() - t, 1),
                "temperature": temperature}
    finally:
        _DRAFT.temperature = None


def writer_drafts(call: Optional[Callable[[List[Any], int], str]], messages: List[Any], n: int = 2
                  ) -> List[Dict[str, Any]]:
    """n writer calls at once on the same messages (each in its own thread and context copy), in order -- the first
    at the call's own temperature, every other at SECOND_DRAFT_TEMPERATURE."""
    if n <= 1:
        return [writer_draft(call, messages)]
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="writer_draft") as pool:
        futures = [pool.submit(contextvars.copy_context().run, writer_draft, call, messages,
                               None if i == 0 else SECOND_DRAFT_TEMPERATURE) for i in range(n)]
        return [f.result() for f in futures]


def draft_score(log: Dict[str, Any]) -> Tuple[int, Dict[str, int]]:
    """(the total, {key: entries}) of a draft's checks over SCORE_KEYS."""
    counts = {k: len(log.get(k) or []) for k in SCORE_KEYS}
    return sum(counts.values()), counts


def pick_draft(drafts: Sequence[Dict[str, Any]], finished: Callable[[str], Tuple[str, Dict[str, Any]]]
               ) -> Tuple[str, str, bool, str, Dict[str, Any], Dict[str, Any]]:
    """(raw, error, cut, text, checks' log, the pick's log -- {} for a single draft) of the draft kept: the lowest score
    among those with text after the checks, a tie the first; none with text: the first draft's."""
    done = []
    for d in drafts:
        text, log = finished(d["raw"])
        score, counts = draft_score(log)
        done.append({**d, "text": text, "log": log, "score": score, "counts": counts})
    with_text = [i for i, d in enumerate(done) if d["text"].strip()]
    best = min(with_text, key=lambda i: (done[i]["score"], i)) if with_text else 0
    k = done[best]
    pick: Dict[str, Any] = {}
    if len(done) > 1:
        scores = [done[i]["score"] for i in with_text]
        pick = {"drafts": [{"score": d["score"] if d["text"].strip() else None, "counts": d["counts"],
                            "chars": len(d["raw"]), "error": d["error"], "cut": d["cut"], "call_s": d["call_s"],
                            "temperature": d.get("temperature")} for d in done],
                "picked": best, "tie": len(with_text) > 1 and scores.count(min(scores)) > 1,
                "same": len({d["raw"] for d in done}) == 1}
        from .verbose_logger import vlog
        vlog("writer_pick", pick)
    error = k["error"] or ("" if k["raw"].strip() else next((d["error"] for d in done if d["error"]), ""))
    return k["raw"], error, k["cut"], k["text"], k["log"], pick


def _claims_call(messages: List[Any], max_tokens: int) -> str:
    """v79.19.30: call 1 -- thinking not asked (a JSON list of claims), temperature 0 and the seed."""
    from . import defensive_generation as dg
    return dg._call_chat(messages, max_tokens=max_tokens, **deterministic_calls.sampling())


def asked_questions(state: Dict[str, Any]) -> List[str]:
    """v79.19.30: the request's questions as the claims number them -- intake's, else the frame's «quesiti»."""
    got = (state or {}).get("intake") or {}
    asked = [" ".join(str(q).split()) for q in got.get("questions") or [] if str(q).strip()]
    if not asked:
        frame = (state or {}).get("frame") or ((state or {}).get("case_frame") or {}).get("frame") or {}
        asked = [" ".join(str(q).split()) for q in frame.get("quesiti") or [] if str(q).strip()]
    return asked


def claims_path(state: Dict[str, Any], case: str, texts: Sequence[Dict[str, Any]], rendered: str,
                call: Optional[Callable[[List[Any], int], str]] = None,
                fell_back: Optional[Dict[str, Any]] = None, reference: str = "") -> Optional[Dict[str, Any]]:
    """v79.19.30 (CLAIMS_FIRST): call 1 -- the claims on the writer's material, each source by its id
    (claims_first.sources: the article texts, the checked passages, the procedural block's lines, the case's
    sentences) --, the code check, call 2 -- the prose from the kept claims and the case only (the writer's four parts,
    claims_first.PROSE_RULE). {"raw" (call 2's prose), "error", "total", "kept", "struck" [{text, reason, source,
    kind, share, missing_words, missing_numbers}], "kept_claims", "sources" (by kind), "claims_call_s", "prose_call_s",
    "reply_chars" (call 1's reply), "max_tokens" (claims_first.CLAIMS_TOKENS)}; None when call 1 fails or its reply holds
    no claim (the writer's single call then, as before; logged opinion_claims_fallback, and fell_back -- when given --
    updated with the same {"fallback", "reply_chars", "max_tokens"}). call: both calls' stand-in (tests), else
    _claims_call and _default_call.
    v79.19.30: the check by content (claims_first.check); the claims capped and ordered (claims_first.cap: "read" the
    reply's count); the numbered questions (asked_questions) and the reference date to both calls; call 2 told what no
    kept claim covers ("uncovered"); the loop guard -- a looping prose (claims_first.loop) asked again once with thinking
    off (unthinking), a second loop: None, fallback «loop» (the single call writes), logged opinion_loop_guard
    ("loop_guard" {first, retry, outcome}); "sources_cited" {id: text} the sources the claims name."""
    sents = [x for x in state.get("sentences") or [] if isinstance(x, dict) and x.get("source") != "sistema"]
    srcs = claims_first.sources(texts, rendered, sents)
    questions = questions_line(state)
    asked = asked_questions(state)
    t1 = time.time()
    limit = claims_first.CLAIMS_TOKENS
    try:
        raw1 = str((call or _claims_call)(claims_first.claims_messages(case, questions, srcs, asked, reference), limit)
                   or "")
    except Exception as exc:            # noqa: BLE001 -- the writer's single call instead
        logger.warning("opinion_writer: the claims call failed: %s", exc)
        why = {"fallback": f"{type(exc).__name__}: {exc}"[:200], "reply_chars": 0, "max_tokens": limit}
        _log_claims(why)
        if fell_back is not None:
            fell_back.update(why)
        return None
    found = claims_first.read_claims(raw1)
    if not found:
        why = {"fallback": "no claim in the reply", "reply_chars": len(raw1), "max_tokens": limit}
        _log_claims(why)
        if fell_back is not None:
            fell_back.update(why)
        return None
    claims = claims_first.cap(claims_first.dedupe(found))     # v79.19.31: each claim once, then the cap
    checked = claims_first.check(claims, srcs, asked)            # (a) the source and its kind, (b) terms and numbers
    claims_s = round(time.time() - t1, 1)
    # v79.19.31 (c): one batched call -- does the source support the claim? sì / no by id (temperature 0, no thinking)
    tj, judged = time.time(), {}
    if checked["kept"]:
        try:
            judged = claims_first.read_judgement(str((call or _claims_call)(
                claims_first.judge_messages(checked["kept"], srcs), claims_first.judge_tokens(len(checked["kept"])))
                or ""))
        except Exception as exc:        # noqa: BLE001 -- the writer's single call instead
            logger.warning("opinion_writer: the judge call failed: %s", exc)
            judged = {}
        if not judged:
            why = {"fallback": "judge: no verdict", "reply_chars": len(raw1), "max_tokens": limit,
                   "total": checked["total"], "kept_ab": len(checked["kept"])}
            _log_claims(why)
            if fell_back is not None:
                fell_back.update(why)
            return None
        checked = claims_first.apply_judgement(checked, judged)
    judge_s = round(time.time() - tj, 1)
    missing = claims_first.uncovered(asked, checked["kept"])
    messages = claims_first.prose_messages(case, questions, checked["kept"], SYSTEM_ROW_112, asked, reference, missing)
    t2, raw, error = time.time(), "", ""
    guard: Dict[str, Any] = {}
    prose_tokens = claims_first.PROSE_TOKENS
    try:
        raw = str((call or _default_call)(messages, prose_tokens) or "")
        why = claims_first.loop(raw)
        if why:                         # v79.19.30: once more without thinking, then the single call
            guard = {"first": why, "first_chars": len(raw)}
            raw = str(unthinking(call or _default_call, messages, prose_tokens) or "")
            again = claims_first.loop(raw)
            guard.update(retry=again or "no loop", retry_chars=len(raw),
                         outcome="single call" if again else "retry without thinking kept")
            from .verbose_logger import vlog
            vlog("opinion_loop_guard", guard)
    except Exception as exc:            # noqa: BLE001 -- no opinion: the page stands
        error = f"{type(exc).__name__}: {exc}"[:300]
        logger.warning("opinion_writer: the prose call failed: %s", error)
    kinds: Dict[str, int] = {}
    for x in srcs:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    cited = {c.get("source") for c in checked["kept"] + checked["struck"]}
    out = {"raw": raw, "error": error, "total": checked["total"], "kept": len(checked["kept"]), "read": len(found),
           "deduped": len(found) - len(claims_first.dedupe(found)),
           "struck": [{k: x.get(k) for k in ("text", "reason", "source", "source_as_written", "kind", "natura",
                                              "domanda", "missing_terms", "missing_numbers", "verdicts")}
                      for x in checked["struck"]],
           "kept_claims": checked["kept"], "sources": kinds, "claims_call_s": claims_s, "judge_s": judge_s,
           "prose_call_s": round(time.time() - t2, 1), "reply_chars": len(raw1), "max_tokens": limit,
           "prose_tokens": prose_tokens, "uncovered": missing, "loop_guard": guard,
           # v79.19.31: every claim with its three verdicts -- (a) source and kind, (b) terms and numbers, (c) the judge
           "verdicts": [{k: x.get(k) for k in ("id", "text", "source", "natura", "verdicts", "reason")}
                        for x in checked["kept"] + checked["struck"]],
           "sources_cited": {x["id"]: claims_first.source_text(x) for x in srcs if x["id"].upper() in cited},
           "_srcs": srcs}
    if guard.get("outcome") == "single call":
        why = {"fallback": "loop", "loop_guard": guard, "reply_chars": len(raw1), "max_tokens": limit,
               **{k: out[k] for k in ("total", "kept", "struck", "uncovered", "verdicts")}}
        _log_claims(why)
        if fell_back is not None:
            fell_back.update(why)
        return None
    return out


def _log_claims(claims: Dict[str, Any]) -> None:
    """v79.19.30: «opinion_claims» {total, kept, struck [{text, reason}], unmatched} (or the fallback's reason)."""
    from .verbose_logger import vlog
    if "fallback" in claims:
        vlog("opinion_claims_fallback", claims)
        return
    vlog("opinion_claims", {"total": claims.get("total"), "kept": claims.get("kept"),
                            "struck": [{"text": x.get("text"), "reason": x.get("reason")} for x in claims.get("struck") or []],
                            "unmatched": len(claims.get("unmatched") or []), "claims_call_s": claims.get("claims_call_s"),
                            "prose_call_s": claims.get("prose_call_s"), "reply_chars": claims.get("reply_chars"),
                            "max_tokens": claims.get("max_tokens"), "read": claims.get("read"),      # v79.19.30
                            "uncovered": claims.get("uncovered") or [], "unsupported": len(claims.get("unsupported") or []),
                            "loop_guard": claims.get("loop_guard") or {}, "judge_s": claims.get("judge_s"),
                            "verdicts": claims.get("verdicts") or []})       # v79.19.31: each claim's (a), (b), (c)


def final_text(opinion: str, rendered: str) -> str:
    """The opinion as printed: the prose, then the code-rendered procedural section as its own titled section (the
    page's title, plan_then_write.SECTION_TITLES[4], which step_aside_answer leaves unchecked)."""
    from . import plan_then_write as ptw
    out = (opinion or "").strip()
    if (rendered or "").strip():
        out += f"\n\n**5. {ptw.SECTION_TITLES[4]}**\n\n{rendered.strip()}"
    return out
