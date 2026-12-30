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

79.19.40.6: (item 1) a case whose frame read no question («quesiti» left to the fallback: no_questions) -- the writer's
parts without the answers to the questions and the standard list in their parenthesis (NO_QUESTIONS_PARTS,
system_text, writer_parts; the claims call asks no «risposta»); the result's «no_questions». (item 4)
FIT_VETO_HYPOTHESES (default true, today's behaviour; false: an article a first-read hypothesis names is not withheld
on the fit's «no»).

79.19.40.7 (item 4): FIT_VETO_HYPOTHESES false is a section of its own, not a group of the writer's material -- the
writer's input is the veto's (those articles withheld, as with the switch on). material lists them («other_side»,
«other_side_why»; «fit_other_side»); one extra call, beside the writer (other_side_section: the case and those articles'
texts only, the one task of data/other_side.json), its reply checked as the prose is (checks) and printed by code under
its own title after the opinion. Logged other_side_section {articles, seconds, chars, error}.

79.19.40.30: (1) the cap is WRITER_MAX_TOKENS (max_tokens(), default 3000); a reply whose finish_reason is «length»
closed at its last complete sentence before the checks (close_cut, cut_closed; logged writer_cut); the result's
«call_reply» the server's finish, cap and tokens. (2) WRITER_COVER_GIVEN (off): COVER_RULE and the «Linee» and
«Confermati» articles under COVER_LEAD; writer_coverage logged per answer. (3) RULINGS_ON_LINES (off): the line
articles' rulings «sulla norma» (on_rule_passages, RULE_SOURCES_LEAD, RULINGS_ON_RULE_RULE); rulings_funnel logged per
answer (log_answer).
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
from . import suffixes_full as _suffixes_full
from . import post_gentle        # 79.19.40.80 (4, POST_CHECKS_GENTLE)
from . import writer_model      # 79.19.40.79 (WRITER_MODEL_SEPARATE): said once at start-up

logger = logging.getLogger(__name__)

FLAG = "OPINION_WRITER"
WRITER_THINKING_FLAG = "WRITER_THINKING"     # v79.19.29 (D): default true -- the writer thinks, as before; false: not
MAX_TOKENS = 3000
# 79.19.40.30 (part 1a): WRITER_MAX_TOKENS (default MAX_TOKENS, 3000) -- the writer's cap (the single call's
# max_tokens; under LLM_THINKING=per_call ai_chat.thinking_bind adds THINKING_EXTRA_TOKENS, and the reasoning counts
# against the whole). Not a number or below 1: MAX_TOKENS
MAX_TOKENS_SETTING = "WRITER_MAX_TOKENS"
# 79.19.40.30 (part 1b, no switch): a reply cut at its cap (finish_reason «length») closed at its last complete sentence
# (close_cut), logged writer_cut
CUT_FINISH = "length"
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
# 79.19.40.6 (item 4): FIT_VETO_HYPOTHESES (default true, today's behaviour) -- false: an article a first-read hypothesis
# names (posture.named_articles) the fit judged «no» is not silently withheld. 79.19.40.7: it is no group of the writer's
# material (the writer's input is the veto's) but a section of its own (other_side_section), its texts in OTHER_SIDE_FILE
FIT_VETO_FLAG = "FIT_VETO_HYPOTHESES"
OTHER_SIDE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                               "other_side.json")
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
# 79.19.40.83 (4, under WRITER_PROMPT_SHORT): the marker only for an article whose text was not in the material and a
# ruling not in the material; every other check (dates, intervals, figures, terms, pena, rito, procedure) still runs
# and is logged as today, its mark recorded under MARKS_WITHHELD_KEY and nothing added to the text
SHORT_MARKS = frozenset({"articles_removed", "ruling_sentence_removed", "ruling_clause_removed", "unbounded_removed",
                         "caselaw_removed"})
MARKS_WITHHELD_KEY = "marks_withheld"


def withhold(log: Dict[str, Any], check: str, sentence: str) -> None:
    """79.19.40.83 (4): a mark the short instruction keeps out of the text, recorded."""
    log.setdefault(MARKS_WITHHELD_KEY, []).append({"check": check, "sentence": (sentence or "")[:200]})

# Antonelo's system text (strategy_review_ceiling_28nov.md, row 112, «The opinion writer we used»); 29 Nov review
# (row 120): four parts, the procedural profiles being the code's section 5 (final_text), no longer a fifth of its own.
# 79.19.40.14 (item 3): part (3) answers the request's own questions in their order -- the standard list (rimedi, contro
# chi, termini, oneri di prova, che cosa conviene, che cosa si può ottenere) no longer in it
ROW_112_PARTS = (
    "Il parere contiene, in quest'ordine: (1) la qualificazione giuridica dei fatti e la posizione dell'assistito; (2) "
    "la linea principale, argomentata applicando le norme ai fatti del caso, e una linea subordinata se esiste; (3) la "
    "risposta a ciascuna domanda posta nella richiesta, una per una e nell'ordine in cui la richiesta le pone, senza "
    "aggiungere risposte a domande che la richiesta non pone; (4) i rischi.\n"
    # 79.19.40.12 (H): the points to clarify are questions for the client, never answered
    "I punti da chiarire con il cliente non sono domande della richiesta: non rispondere a essi e non scrivere una "
    "sezione di risposte ai punti da verificare.\n")
# 79.19.40.6 (item 1): the frame read no question in the case («quesiti» a fallback) -- three parts, no answers section
# and no standard question list (ROW_112_PARTS' parenthesis is that list)
NO_QUESTIONS_PARTS = (
    "Il parere contiene, in quest'ordine: (1) la qualificazione giuridica dei fatti e la posizione dell'assistito; (2) "
    "la linea principale, argomentata applicando le norme ai fatti del caso, e una linea subordinata se esiste; (3) i "
    "rischi.\n"
    "La richiesta non pone domande: non scrivere una sezione di risposte a domande e non formularne; i punti da "
    "chiarire con il cliente si elencano come domande, senza rispondere.\n")
SYSTEM_ROW_112 = (
    "Sei un avvocato italiano con lunga esperienza. Scrivi un parere legale per chi lo chiede nel caso, come lo "
    "consegneresti a un collega: in prosa, senza tabelle e senza elenchi di frammenti di norma.\n"
    + ROW_112_PARTS +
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
# 79.19.40.35 (part 8a): no grade word in the writer's message -- the statuses as writer_status gives them («bozza»)
VERDICTS_RULE = ("Argomenta sulle norme segnate come linea o «applicabile»; presenta quelle segnate «ipotesi possibile» "
                 "come ipotesi possibili, mai come applicabili; non dare per accertato un elemento segnato da provare o "
                 "contestato.")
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
DISTINCTION_STATUS = "per distinguere gli istituti"      # 79.19.40.23: a distinction note's «fetch» article
TIERS_RULE = ("Gli articoli sono in tre gruppi: «Linee», «Confermati», «Possibili». Un articolo dei «Possibili» si cita "
              "solo se il parere lo lega a un fatto indicato nel caso, e mai come linea.")       # v79.19.35.1
# 79.19.40.30 (part 2): WRITER_COVER_GIVEN (default false) -- the writer told to discuss every article given in the
# groups «Linee» and «Confermati» (COVER_RULE in the system text, the articles listed under COVER_LEAD after the texts);
# the other groups stay as TIERS_RULE has them. Every check as before. Logged per answer, on or off: writer_coverage
# {asked, given, cited, not_cited}. Off: the messages as in .29
COVER_FLAG = "WRITER_COVER_GIVEN"
COVER_RULE = ("Discuti uno per uno tutti gli articoli dei gruppi «Linee» e «Confermati»: per ciascuno spiega come si "
              "applica ai fatti del caso oppure perché non si applica. Per gli altri gruppi valgono le regole già date.")
COVER_LEAD = "ARTICOLI DA DISCUTERE UNO PER UNO (come si applicano ai fatti del caso o perché non si applicano)"
# 79.19.40.31 (part 1): WRITER_SECTIONS (default false) -- the opinion in fixed, titled sections, in this order; the
# answers' section only when the case asks; in «Applicazione delle norme» each article of «Linee» and «Confermati» its
# own short paragraph (what it provides; how it applies to the facts or why not). The titles are my drafts («bozza»
# in docs/copy_review.md). With it on, the «Linee» and «Confermati» articles are listed once under COVER_LEAD and
# COVER_RULE is not sent (the sections' text holds it). Off: .30's parts
SECTIONS_FLAG = "WRITER_SECTIONS"
SECTION_NAMES = ("Qualificazione dei fatti e posizione dell'assistito", "Linea principale", "Linea subordinata",
                 "Applicazione delle norme", "Risposte ai quesiti", "Rischi", "Punti da chiarire con il cliente")
SECTION_WHAT = ("", "argomentata applicando le norme ai fatti del caso",
                "se il caso non ne offre una, dillo in una frase",
                "ogni articolo dei gruppi «Linee» e «Confermati» ha un suo breve paragrafo: che cosa prevede e come si "
                "applica ai fatti del caso, oppure perché non si applica",
                "a ciascuna domanda posta nella richiesta, una per una e nell'ordine in cui la richiesta le pone, senza "
                "aggiungere risposte a domande che la richiesta non pone", "",
                "elencati come domande da verificare, senza rispondere e senza presumerne la risposta")
SECTIONS_TAIL = ("I punti da chiarire con il cliente non sono domande della richiesta: non rispondere a essi e non "
                 "scrivere altre sezioni.\n")
SECTIONS_TWO_PARTS = "In ciascuna delle due parti usa le sezioni indicate, nello stesso ordine."
# 79.19.40.31 (part 4): RULINGS_MUST_CITE (default false) -- with rulings «sul caso» given, the writer told to use them
# where it discusses their article: what the quoted passage holds, and the ruling named. The grounding check stays.
# Logged per answer, on or off: rulings_use {asked, given, cited, not_cited, by_article}
MUST_CITE_FLAG = "RULINGS_MUST_CITE"
MUST_CITE_RULE = ("Dove discuti un articolo sotto il quale è riportata una pronuncia sui fatti del caso, indica che cosa "
                  "afferma il passaggio riportato e cita la pronuncia con i suoi estremi.")
# 79.19.40.31 (part 2): BODY_FIGURES_FROM_BLOCK (default false) -- the procedural block's figures (penalty ranges,
# reductions, time limits, limitation periods) given to the writer as fixed facts under FIGURES_LEAD, FIGURES_RULE in
# the system text; a body sentence stating such a figure the block does not hold loses it, or goes when it cannot stand
# without it (figure_removed). A figure of the case's own text is a fact and stays; a date in a sentence on a time limit
# must be the block's or the case's (the reference date alone is not enough). Off: .30
FIGURES_FLAG = "BODY_FIGURES_FROM_BLOCK"
FIGURES_LEAD = (f"DATI FISSI DEL BLOCCO \"{PROCEDURE_HEADING}\" (pene, riduzioni, termini, prescrizioni: i soli da "
                "indicare)")
FIGURES_RULE = ("Pene, riduzioni, termini e prescrizioni si indicano solo con le cifre dei dati fissi del blocco "
                f"\"{PROCEDURE_HEADING}\": non calcolarne altre, non ricavarle dai testi degli articoli e non far "
                "decorrere un termine dalla data di riferimento.")
# 79.19.40.31 (part 3b): CLAIM_CHECK (default false) -- after the opinion is written, each sentence citing a given
# article judged against that article's text, each sentence stating law with no given source cited against all the
# given texts: «sì» kept, «in parte» kept and logged, «no» removed (claim_removed, through the checks' clean-up), «nessuna
# regola» (the sentence states a fact, a risk or a choice, no rule) kept; no verdict kept. Questions, headings and the
# «points to clarify» section exempt. Batched (CLAIM_BATCH sentences a call, the calls in parallel), temperature 0, no
# thinking. Logged claim_check {calls, s, judged, removed, partial, missing, exempt}. Off: .30
CLAIM_CHECK_FLAG = "CLAIM_CHECK"
CLAIM_BATCH = 12
CLAIM_SOURCE_CHARS = 4000
CLAIM_TOKENS_PER_SENTENCE = 15
CLAIM_JUDGE_TEXT = (
    "Sei un giurista che verifica un parere. Per ciascuna frase numerata dici se i testi di legge indicati la "
    "sostengono: «sì» se i testi dicono ciò che la frase afferma sulla norma, anche con altre parole; «in parte» se ne "
    "sostengono solo una parte; «no» se non lo dicono, lo contraddicono o riguardano altro; «nessuna regola» se la "
    "frase non afferma una regola di diritto (riferisce un fatto, un rischio, una scelta). I fatti del caso a cui la "
    "frase applica la norma non si giudicano: giudica solo ciò che la frase dice della norma.\n"
    'Rispondi SOLO con un oggetto JSON, una voce per frase: {"F1": "sì", "F2": "in parte", "F3": "no", '
    '"F4": "nessuna regola"}. Nessun altro testo.')
_CLARIFY_RE = re.compile(r"\bpunt[oi]\s+(?:ancora\s+)?(?:da|di)\s+(?:chiarire|verificare|approfondire|precisare|accertare)|"
                         r"\bdomande\s+(?:per|al|da\s+porre)|\bchiarimenti\b|\binformazioni\s+da\s+(?:acquisire|chiedere)",
                         re.IGNORECASE)
# 79.19.40.33 (part 2): WRITER_LINE_MATCH (default false) -- after the writer and before the checks, a rule reads the
# opinion's main-line section: it must name the plan's «linea» and present no other article as the line; else the
# writer called once more, the same material and one closing line (data/writer_instructions.json «line_match_retry»,
# a draft); the second draft kept whatever it says. Logged writer_line_match {line, found, outcome, s}. Off: .32
LINE_MATCH_FLAG = "WRITER_LINE_MATCH"
WRITER_DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                "writer_instructions.json")
_MAIN_LINE_RE = re.compile(r"\b(?:linea\s+(?:difensiva\s+)?principale|in\s+via\s+principale|tesi\s+principale|"
                           r"difesa\s+principale)\b", re.IGNORECASE)
# 79.19.40.33 (part 3): UNSOURCED_CASELAW (default false) -- a sentence of the prose reporting what a court or the case
# law says (data/caselaw_markers.json) stays only when it, or a bracketed citation right after its full stop, names a
# ruling handed to the writer; any other removed whole (caselaw_removed). Off: .32
CASELAW_FLAG = "UNSOURCED_CASELAW"
CASELAW_WHY = "nessuna pronuncia data al redattore nominata"
CASELAW_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                            "caselaw_markers.json")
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
OPEN_POINTS_LEAD = ("PUNTI DA CHIARIRE CON IL CLIENTE (domande formulate sui fatti che il caso non indica: elencale nel "
                  "parere come domande da verificare, senza rispondere e senza presumerne la risposta; non scrivere "
                  "una sezione di risposte a questi punti)")      # 79.19.40.12 (H): a question, never an answer
QUESTIONS_MAX = 4
ARTICLES_HEADING = "TESTI DEGLI ARTICOLI"
STATUS_LEAD = "STATO"                       # v79.19.20: each article's status line
# v79.19.35.2 (row 153): an accused's lines as the step's defence relabel reads them (analysis_step.defence_relabel) --
# the accusation's line is never «linea verificata (principale)» on the writer's message; the defence's line first
ACCUSA_STATUS = "tesi dell'accusa, da contrastare"
DIFESA_STATUS = "linea difensiva"
ELEMENTS_LEAD = "ELEMENTI"                  # a line's elements, by esito and S-id
PASSAGES_LEAD = "GIURISPRUDENZA SUI FATTI DEL CASO (principi, senza estremi)"     # the checked rulings' passages
# v79.19.33 (RULINGS_REASONING): the checked rulings as sources -- each with its estremi and its principio (at most
# rulings.PRINCIPIO_CHARS) under the article it supports; the rail on rulings and the rule on arguing from them
SOURCES_LEAD = "PRONUNCE SUI FATTI DEL CASO (principio ed estremi; le sole citabili)"
# 79.19.38 (C1): a ruling's case sentence, quoted in place of its S-id -- the writer's case text is not numbered
RULING_SENTENCE = "riguarda la frase del caso «{sentence}»"
NO_RULINGS_RAIL = "Non citare sentenze né numeri di sentenze."
RULINGS_RAIL = ("Cita solo le pronunce riportate sotto gli articoli, con i loro estremi; non citarne altre né altri "
                "numeri di sentenze.")
RULINGS_REASONING_RULE = ("Dove una pronuncia tra le fonti enuncia il principio applicabile, argomenta la linea su quel "
                          "principio, citandola con i suoi estremi.")
# 79.19.40.30 (part 3b, RULINGS_ON_LINES): the rulings on a line's rule the check against the case did not keep, under
# their own lead, and the rule on using them -- only for what the passage says, named as rulings on the rule
RULE_SOURCES_LEAD = "PRONUNCE SULLA NORMA (principio ed estremi; non riguardano i fatti del caso)"
RULINGS_ON_RULE_RULE = ("Le pronunce elencate come «pronunce sulla norma» enunciano un principio sulla norma, non sui fatti "
                        "del caso: usale solo per ciò che dice il loro passaggio e presentale come giurisprudenza sulla "
                        "norma, mai come precedenti sul caso.")
# 79.19.40.34 (part 1, RULINGS_LINE_FIXED): the line's articles' rulings, one group per article under a heading that
# says only whose rulings they are (no wording that they are not about the case, no model label), and the writer's
# instruction for them -- drafts («bozza» in docs/copy_review.md); no minimum of citations asked
LINE_RULINGS_LEAD = "PRONUNCE DELLA CASSAZIONE SULL'ART. {article} (principio ed estremi)"
# 79.19.40.77 (part 1, RULINGS_BY_ISSUE): the rulings found on the issue an outcome turns on, under their own lead
# («sulla questione»), and the writer's rule on them -- drafts («bozza» in docs/copy_review.md)
ISSUE_LEAD = "PRONUNCE SULLA QUESTIONE «{issue}» (principio ed estremi)"
ISSUE_LEAD_BARE = "PRONUNCE SULLA QUESTIONE (principio ed estremi)"
ISSUE_LEAD_CHARS = 160
ISSUE_RULE = ("Le pronunce elencate «sulla questione» riguardano la questione su cui si decide l'esito dell'articolo "
              "sotto cui sono riportate: usale dove decidono o qualificano quell'esito, citandole con i loro estremi; "
              "non citare pronunce che non ti sono date.")
LINE_RULINGS_RULE = ("Sotto gli articoli della linea sono riportate pronunce della Cassazione su ciascuno di essi: leggi "
                     "ogni passaggio alla luce dei fatti del caso; nella sezione sulla linea principale indica se questa "
                     "giurisprudenza sostiene o contrasta la linea; cita con i suoi estremi ogni pronuncia su cui ti "
                     "fondi; tralascia la pronuncia il cui principio non riguarda i fatti del caso.")
# v79.19.34: a civil matter beside the penal one -- the opinion in two parts, each on its own line
TWO_PARTS_RULE = ("Il caso ha un profilo penale e uno civile: scrivi il parere in due parti, A) il profilo penale, "
                  "argomentato sulla linea segnata come principale, e B) il profilo civile, argomentato sulla linea "
                  "segnata come civile; ciascuna con la sua qualificazione, la sua linea, le risposte che la riguardano "
                  "e i suoi rischi.")
ESITI = {"provato": "provato", "contestato": "contestato", "da_provare": "da provare", "escluso": "escluso"}
WEAK_FIT_STATES = ("verified_weak", "unverified")       # applicability.STATE_WEAK, STATE_UNVERIFIED
CONTESTED_FITS = ("no", "dipende")                      # applicability.NO, DIPENDE
ELEMENT_CHARS = 160


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


# 79.19.40.26 (part 3b; the lawyer, 14 Dec: «Termini e rimedi vanno comunque indicati quando possono pregiudicare il
# cliente»): PREJUDICE_TERMS (default false) -- whatever the request asks, the opinion states the time limits and the
# required steps whose omission can prejudice the client, from the computed procedural block and the given articles
# only. Off: the system text as in .25
PREJUDICE_FLAG = "PREJUDICE_TERMS"
PREJUDICE_RULE = ("Anche se la richiesta non lo chiede, indica i termini e gli adempimenti la cui mancata osservanza può "
                  "pregiudicare l'assistito (decadenze, prescrizioni, termini per impugnare o per proporre querela, "
                  "condizioni di procedibilità, adempimenti da compiere prima di agire): prendili solo dal blocco "
                  f"\"{PROCEDURE_HEADING}\" e dai testi degli articoli riportati sotto.")


def prejudice_terms() -> bool:
    """79.19.40.26 (part 3b): PREJUDICE_TERMS."""
    return feature_flags.enabled(PREJUDICE_FLAG)


def parts_text(questions: bool = True) -> str:
    """The writer's parts (ROW_112_PARTS, NO_QUESTIONS_PARTS without questions) -- 79.19.40.26 (part 3b): with
    PREJUDICE_TERMS, PREJUDICE_RULE after them."""
    parts = (sections_parts(questions) if writer_sections() else          # 79.19.40.31 (part 1)
             ROW_112_PARTS if questions else NO_QUESTIONS_PARTS)
    return parts + PREJUDICE_RULE + "\n" if prejudice_terms() else parts


def writer_sections() -> bool:
    """79.19.40.31 (part 1): WRITER_SECTIONS, default false."""
    return feature_flags.enabled(SECTIONS_FLAG)


def must_cite() -> bool:
    """79.19.40.31 (part 4): RULINGS_MUST_CITE, default false."""
    return feature_flags.enabled(MUST_CITE_FLAG)


def section_names(questions: bool = True) -> List[str]:
    """79.19.40.31 (part 1): the sections' titles in their order -- without «Risposte ai quesiti» when the case asks
    none."""
    return [n for i, n in enumerate(SECTION_NAMES) if questions or i != 4]


def sections_parts(questions: bool = True) -> str:
    """79.19.40.31 (part 1): the parts as fixed sections -- each numbered title, with what it holds."""
    rows = [(n, w) for i, (n, w) in enumerate(zip(SECTION_NAMES, SECTION_WHAT)) if questions or i != 4]
    lines = [f"{k}. {n}" + (f" ({w})" if w else "") for k, (n, w) in enumerate(rows, 1)]
    out = ("Il parere ha queste sezioni, in quest'ordine, ciascuna con il suo titolo numerato come qui:\n"
           + "\n".join(lines) + "\n")
    if not questions:
        out += "La richiesta non pone domande: non formularne e non rispondere a domande.\n"
    return out + SECTIONS_TAIL


def body_figures() -> bool:
    """79.19.40.31 (part 2): BODY_FIGURES_FROM_BLOCK, default false."""
    return feature_flags.enabled(FIGURES_FLAG)


def system_text(rulings_given: bool, two_parts: bool = False, questions: bool = True, cover: bool = False,
                on_rule: bool = False, case_rulings: bool = False, figures: bool = False,
                line_rulings: bool = False, issue_rulings: bool = False) -> str:
    """v79.19.33: the system text -- SYSTEM; with checked rulings given as sources (RULINGS_REASONING), the rail «Non
    citare sentenze …» replaced by RULINGS_RAIL and RULINGS_REASONING_RULE. v79.19.34: two_parts -- a civil matter
    beside the penal one (civil_parts): TWO_PARTS_RULE after it. 79.19.40.6 (item 1): questions False -- the case
    holds no question (no_questions): the parts without the answers (writer_parts). 79.19.40.30: cover (part 2,
    WRITER_COVER_GIVEN) -- COVER_RULE after TIERS_RULE; on_rule (part 3b, RULINGS_ON_LINES: rulings on the rule given)
    -- RULINGS_ON_RULE_RULE after the rulings' rule. 79.19.40.31: with WRITER_SECTIONS (part 1) the parts are the
    sections and COVER_RULE is not sent (the sections hold it), two parts take the sections each; case_rulings (part
    4, RULINGS_MUST_CITE on and rulings «sul caso» given) -- MUST_CITE_RULE after the rulings' rule. 79.19.40.34
    (part 1): line_rulings (RULINGS_LINE_FIXED, a line article's rulings given) -- LINE_RULINGS_RULE after the rulings'
    rule. 79.19.40.77 (part 1): issue_rulings (RULINGS_BY_ISSUE, rulings «sulla questione» given) -- ISSUE_RULE after
    the rulings' rule."""
    sections = writer_sections()
    out = SYSTEM.replace(ROW_112_PARTS, parts_text(questions), 1)          # 79.19.40.26 (3b): the rule with the switch
    out = with_words(out)                       # 79.19.40.32 (part 1): WRITER_MAX_WORDS
    if cover and not sections:
        out = out.replace(TIERS_RULE, f"{TIERS_RULE}\n{COVER_RULE}", 1)
    if figures:                     # 79.19.40.31 (part 2): the block's figures only
        out = out.replace(DATES_RULE, f"{DATES_RULE}\n{FIGURES_RULE}", 1)
    out = out if not rulings_given else out.replace(NO_RULINGS_RAIL, f"{RULINGS_RAIL}\n{RULINGS_REASONING_RULE}"
                                                    + (f"\n{LINE_RULINGS_RULE}" if line_rulings else "")
                                                    + (f"\n{RULINGS_ON_RULE_RULE}" if on_rule else "")
                                                    + (f"\n{MUST_CITE_RULE}" if case_rulings else "")
                                                    + (f"\n{ISSUE_RULE}" if issue_rulings else ""), 1)
    two = TWO_PARTS_RULE if questions else TWO_PARTS_RULE.replace(", le risposte che la riguardano", "", 1)
    two += f" {SECTIONS_TWO_PARTS}" if sections else ""
    return f"{out}\n{two}" if two_parts else out


def cover_given() -> bool:
    """79.19.40.30 (part 2): WRITER_COVER_GIVEN, default false."""
    return feature_flags.enabled(COVER_FLAG)


def cover_labels(texts: Sequence[Dict[str, Any]]) -> List[str]:
    """79.19.40.30 (part 2): the articles given (a text in the message) in the groups «Linee» and «Confermati», in the
    message's order."""
    from .writer_shelves import SHELF_APPLY     # 79.19.40.68 (E, WRITER_SHELVES): the Apply shelf in their place
    return list(dict.fromkeys(t["label"] for t in texts if t.get("text") and t.get("tier") in (TIER_LINES,
                                                                                                TIER_CONFIRMED,
                                                                                                SHELF_APPLY)))


def coverage(text: str, labels: Sequence[str]) -> Dict[str, List[str]]:
    """79.19.40.30 (part 2): {given, cited, not_cited} -- of the labels given, those the text cites
    (citations.article_refs, by key) and those it does not. 79.19.40.31 (part 6a): an article of a special law cited
    by its law's number and year, or by its name (law_cited), counts as cited."""
    from . import citations
    cited = {_key(citations.label(r)) for r in citations.article_refs(text or "")}
    hit = [x for x in labels if _key(x) in cited or law_cited(text, x)]
    return {"given": list(labels), "cited": hit, "not_cited": [x for x in labels if x not in hit]}


def _law_refs(doc: str) -> List[str]:
    """79.19.40.31 (part 6a): the patterns a text cites a loaded law by -- its number and year («241/1990», «n. 241
    del 1990», «7 agosto 1990, n. 241»), its document name without the loading year, its aliases (data/
    corpus_expected.json: citation_of the document); [] for a document no entry maps."""
    from . import corpus_laws
    key = corpus_laws.citation_of(doc)
    spec = corpus_laws._spec(key) if key else {}
    number, year = str(spec.get("number") or ""), str(spec.get("year") or "")
    if not (number and year):
        return []
    out = [rf"(?<![\d/]){number}\s*/\s*(?:{year}|{year[2:]})(?!\d)",
           rf"\bn\.?\s*{number}\b[^.;\n]{{0,15}}?\b{year}\b", rf"\b{year}\b[^.;\n]{{0,8}}?\bn\.?\s*{number}\b"]
    names = [corpus_laws.without_edition(doc) or doc] + [str(a) for a in spec.get("aliases") or []
                                                         if not re.match(r"^[\d/ ]+$", str(a))]
    out += [r"\b" + r"\s+".join(re.escape(w) for w in n.split()) + r"\b" for n in names if len(n.split()) > 1]
    return out


def law_cited(text: str, label: str) -> bool:
    """79.19.40.31 (part 6a): the text cites this article of a special law -- the article's id after an «art.» /
    «artt.» / «articolo» within 120 characters before a reference to its law (_law_refs): «art. 21-nonies l. 241/1990»
    against the label «21-nonies Legge sul Procedimento Amministrativo 2026». False for a code's label (article_refs
    reads those) or a document no entry maps."""
    number, _, doc = str(label or "").partition(" ")
    if not (number and doc and text):
        return False
    pats = _law_refs(doc)
    if not pats:
        return False
    art = r"[-\s]?".join(re.escape(x) for x in re.split(r"[-\s]+", number) if x)
    near = re.compile(rf"\bart(?:t?\.|icol[oi])[^;\n]{{0,80}}?(?<![\w-]){art}(?![\w-])[^;\n]{{0,60}}$", re.I)
    for pat in pats:
        for m in re.finditer(pat, text, re.I):
            if near.search(text[max(0, m.start() - 120):m.start()]):
                return True
    return False


def writer_parts(questions: bool = True) -> str:
    """79.19.40.6 (item 1): the writer's parts as claims_first's call 2 reads them -- SYSTEM_ROW_112, without the
    answers when the case holds no question."""
    return with_words(SYSTEM_ROW_112.replace(ROW_112_PARTS, parts_text(questions), 1))     # .32 (1): the limit


def no_questions(state: Dict[str, Any]) -> bool:
    """79.19.40.6 (item 1): the frame read no question in the case -- its read result (state["case_frame"]) holds
    «quesiti» among the fields left to the fallback, and no question reached the state by another road (intake's, the
    frame's: asked_questions; the pieces' line: questions_line). 79.19.40.12 (H): whatever the frame -- no question
    by any road (intake's, the frame's verified ones, the pieces) is no question; with no frame, intake's questions
    rule decides alone; with neither read (no frame, no intake in the state): False, as before."""
    got = (state or {}).get("case_frame")
    if not isinstance(got, dict) and not isinstance((state or {}).get("intake"), dict):
        return False
    if isinstance(got, dict) and got.get("frame") and "quesiti" not in (got.get("fallback") or []) and \
            [q for q in (got["frame"].get("quesiti") or []) if str(q).strip()]:
        return False
    return not asked_questions(state) and not questions_line(state)


# 79.19.40.12 (H): a section answering the points to verify -- the writer's own heading («Risposte ai punti da
# verificare», «… da chiarire», «… da precisare») with its items (a) b) c) d)) up to the next heading -- removed
# always; one answering the request's questions («Risposte ai quesiti») removed when the case poses none
_HEADING_LINE = re.compile(r"^\s*(?:#{1,6}\s+\S.*|\*\*[^*\n]{2,120}\*\*:?\s*|\d{1,2}[.)]\s+[A-ZÀ-Ý][^.;:\n]{0,80}:?\s*)$")
# (the points to verify by their words only: «Risposte ai punti della richiesta» answers the request's questions -- the
# server run of 10 Dec removed two such sections in cases that pose questions)
_POINTS_ANSWERS = re.compile(r"\brispost[ae]\s+(?:a[il]?|alle|sui|per\s+i)\s+(?:singoli\s+)?punti\s+(?:ancora\s+)?"
                             r"(?:da\s+(?:verificare|chiarire|precisare|approfondire|accertare)|aperti|di\s+verifica|"
                             r"incerti|in\s+sospeso)\b", re.IGNORECASE)
_QUESTIONS_ANSWERS = re.compile(r"\brispost[ae]\s+(?:a[il]?|alle|sui)\s+(?:singol[ie]\s+)?(?:quesiti|domande|punti\s+"
                                r"(?:della|nella|posti\s+nella)\s+richiesta|punti\s+posti|punti\s+sollevati)\b",
                                re.IGNORECASE)


def points_answers_out(text: str, asked: bool = True, keep: Optional[set] = None,
                       kept: Optional[List[str]] = None) -> Tuple[str, List[str]]:
    """79.19.40.12 (H): (the text without a section answering the points to verify -- or the request's questions when
    asked is False --, the headings removed). 79.19.40.73 (C, POST_CHECKS_RECORD): keep -- the chosen articles' keys:
    a section citing one stays (its heading listed in kept)."""
    lines = (text or "").split("\n")
    out: List[str] = []
    removed: List[str] = []
    skipping = False
    for i, line in enumerate(lines):
        heading = bool(_HEADING_LINE.match(line)) or (len(line.strip()) <= 90 and line.strip().endswith(":"))
        hit = heading and (_POINTS_ANSWERS.search(line) or (not asked and _QUESTIONS_ANSWERS.search(line)))
        if hit and keep:
            end = next((j for j in range(i + 1, len(lines)) if _HEADING_LINE.match(lines[j])), len(lines))
            if cites_protected("\n".join(lines[i:end]), keep):
                if kept is not None:
                    kept.append(" ".join(line.split())[:120])
                skipping = False
                out.append(line)
                continue
        if hit:
            skipping = True
            removed.append(" ".join(line.split())[:120])
            continue
        if skipping and heading and _HEADING_LINE.match(line):
            skipping = False
        if not skipping:
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() if removed else (text or ""), removed


# 79.19.40.16 (item 1): FIT_WITHHOLD, default false -- the fit judges, it no longer withholds: an article its «no» would
# have taken out of the writer's material competes for the places by grade and rank, after the «sì» and the unjudged of
# the same grade (material «fit_no_given»); true: .15's behaviour, the «no» withholds
FIT_WITHHOLD_FLAG = "FIT_WITHHOLD"


def fit_withhold() -> bool:
    return feature_flags.enabled(FIT_WITHHOLD_FLAG, False)


# 79.19.40.27 (part 2, NOTE_FETCH_TO_WRITER, default true): every «fetch» article of an applied note the corpus holds is
# among the writer's texts -- whatever a record of it says (a stub the prefilter or «altri profili» left «dropped», a
# general-part article withheld, a «no» of the fit) and past the material's total (article_texts: keep)
NOTE_FETCH_FLAG = "NOTE_FETCH_TO_WRITER"
# the material's lists that hand an article to the writer (a label processed and withheld is in none of them)
HANDED_KEYS = ("lines", "contract_type", "general_part", "general_part_possible", "grade3", "grade2")


def note_fetch_to_writer() -> bool:
    return feature_flags.enabled(NOTE_FETCH_FLAG, True)


def fit_no_last(labels: Sequence[str], no: Sequence[str]) -> List[str]:
    """79.19.40.16 (item 1): the labels in their order, those the fit said «no» to after the others (stable)."""
    gone = set(no)
    return [x for x in labels if x not in gone] + [x for x in labels if x in gone]


def fit_veto() -> bool:
    """79.19.40.6 (item 4): FIT_VETO_HYPOTHESES, default true -- the fit's «no» withholds a first-read hypothesis'
    article as any other's."""
    return feature_flags.enabled(FIT_VETO_FLAG, True)


def hypothesis_articles(state: Dict[str, Any]) -> Dict[str, str]:
    """79.19.40.6 (item 4): {record label: «controparte» | «alternativa»} -- the records the first read names
    (posture.named_articles). 79.19.40.12 (J): only an article the analysis marks -- «controparte»: a hypothesis that is
    the other party's rule (the client's own «controparte» line, or another party's principale / subordinata: the test
    of interactive_flow.counterparty_articles, case_read.same_party); «alternativa»: an alternative qualification of the
    facts (the read's «alternatives», a record marked «alternative»). An article one of the client's own principale /
    subordinata hypotheses names helps the client: never here; an unmarked article: never here."""
    from . import case_read, posture
    state = state or {}
    records = state.get("records") or {}
    read = state.get("read") or {}
    analysis = state.get("analysis") or {}
    client = str((state.get("client") or {}).get("name") or analysis.get("parte_assistita")
                 or (state.get("answered") or {}).get("parte_assistita") or "").strip()
    out: Dict[str, str] = {}
    mine: set = set()
    for h in read.get("hypotheses") or []:
        if not isinstance(h, dict):
            continue
        party, line = str(h.get("party") or ""), str(h.get("line") or "")
        own = case_read.same_party(party, client) if party and client else not party
        labels = posture.named_articles(h, records)
        if (own and line == "controparte") or (not own and line in ("principale", "subordinata")):
            for label in labels:
                out.setdefault(label, "controparte")
        elif own and line in ("principale", "subordinata"):
            mine.update(labels)
    for a in read.get("alternatives") or []:
        if isinstance(a, dict) and a.get("name"):
            named = {"rubricated": [a.get("rubricated") or ""], "institutions": [a["name"]]}
            for label in posture.named_articles(named, records):
                out.setdefault(label, "alternativa")
    for label, rec in records.items():
        if isinstance(rec, dict) and rec.get("alternative"):
            out.setdefault(label, "alternativa")
    return {k: v for k, v in out.items() if k not in mine}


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


def max_tokens() -> int:
    """79.19.40.30 (part 1a): WRITER_MAX_TOKENS (default MAX_TOKENS); not a number or below 1: MAX_TOKENS."""
    raw = os.getenv(MAX_TOKENS_SETTING)
    if raw is None or not str(raw).strip():
        return MAX_TOKENS
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", MAX_TOKENS_SETTING, raw, MAX_TOKENS)
        return MAX_TOKENS
    return n if n > 0 else MAX_TOKENS


# 79.19.40.32 (part 1): WRITER_MAX_WORDS (default 1200) -- the word limit of SYSTEM_ROW_112 («Massimo 1.200 parole.»)
# printed as the number set (Italian thousands dot: 1200 -> «1.200», as the row has it); not a number or below 1: 1200
MAX_WORDS = 1200
MAX_WORDS_SETTING = "WRITER_MAX_WORDS"
WORDS_LIMIT = "Massimo {words} parole."


def max_words() -> int:
    """79.19.40.32 (part 1): WRITER_MAX_WORDS (default MAX_WORDS); not a number or below 1: MAX_WORDS."""
    raw = os.getenv(MAX_WORDS_SETTING)
    if raw is None or not str(raw).strip():
        return MAX_WORDS
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", MAX_WORDS_SETTING, raw, MAX_WORDS)
        return MAX_WORDS
    return n if n > 0 else MAX_WORDS


def words_limit(n: Optional[int] = None) -> str:
    """79.19.40.32 (part 1): the row's limit as printed -- «Massimo 1.200 parole.» at the default."""
    return WORDS_LIMIT.format(words=f"{max_words() if n is None else n:,}".replace(",", "."))


def with_words(text: str) -> str:
    """79.19.40.32 (part 1): the row's «Massimo 1.200 parole.» set to WRITER_MAX_WORDS (once; unchanged at the
    default)."""
    return text.replace(words_limit(MAX_WORDS), words_limit(), 1)


def _last_reply() -> Any:
    """79.19.40.30 (part 1b): ai_chat's record of this thread's last reply (finish_reason, max_tokens, tokens), None
    when it cannot be read."""
    try:
        from .ai_chat import last_reply
        return last_reply
    except Exception:           # noqa: BLE001
        return None


def reply_reset() -> None:
    """79.19.40.30 (part 1b): this thread's last reply forgotten before the writer's call (a stand-in call that sets
    nothing reads as not cut)."""
    rec = _last_reply()
    if rec is not None:
        rec.finish_reason = rec.max_tokens = rec.tokens_in = rec.tokens_out = None


def reply_seen() -> Dict[str, Any]:
    """79.19.40.30 (part 1): {finish_reason, max_tokens (as sent), tokens_in, tokens_out} of this thread's last reply."""
    rec = _last_reply()
    return {k: getattr(rec, k, None) for k in ("finish_reason", "max_tokens", "tokens_in", "tokens_out")}


_END_RE = re.compile(r"[.!?…][»\"”’)\]*_]*$")


def _ends_sentence(text: str) -> bool:
    return bool(_END_RE.search((text or "").rstrip()))


def close_cut(text: str) -> Tuple[str, str]:
    """79.19.40.30 (part 1b): (the reply closed at its last complete sentence, the tail dropped) -- the reply was cut
    at its cap. Its last line kept up to its last sentence ending in «.», «!», «?» or «…» (a «;» is no end); a line
    left with none goes; then, while the text ends with a heading or a lead-in (a line ending with «:») whose body the
    cut took, that line goes; a last line ending with «;» or «,» (a list point) closed with «.»."""
    lines = (text or "").rstrip().split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and not _ends_sentence(lines[-1]):
        sents = _sentences(lines[-1])
        k = max((i + 1 for i, s in enumerate(sents) if _ends_sentence(s)), default=0)
        if k:
            lines[-1] = " ".join(sents[:k])
        else:
            lines.pop()
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
        elif heading_line(last) or last.rstrip("*_ ").endswith(":"):
            lines.pop()
        else:
            break
    if lines and re.search(r"[;,]\s*$", lines[-1]):
        lines[-1] = re.sub(r"[;,]\s*$", ".", lines[-1])
    closed = "\n".join(lines).rstrip()
    original = (text or "").rstrip()
    return closed, original[len(os.path.commonprefix([original, closed])):].strip()


def cut_closed(raw: str, seen: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """79.19.40.30 (part 1b): (the reply, its cut's log or None) -- a reply whose finish_reason is «length» closed
    (close_cut), logged writer_cut {max_tokens, chars, kept_chars, dropped}."""
    if seen.get("finish_reason") != CUT_FINISH or not (raw or "").strip():
        return raw, None
    closed, tail = close_cut(raw)
    cut = {"max_tokens": seen.get("max_tokens"), "tokens_out": seen.get("tokens_out"), "chars": len(raw),
           "kept_chars": len(closed), "dropped": tail[:400]}
    logger.warning("opinion_writer: the reply was cut at its cap (max_tokens %s): closed at its last complete sentence, "
                   "%d of %d characters kept", seen.get("max_tokens"), len(closed), len(raw))
    from .verbose_logger import vlog
    vlog("writer_cut", cut)
    return closed, cut


def _default_call(messages: List[Any], max_tokens: int) -> str:
    """The chat call: defensive_generation._call_chat with thinking asked where the installed _call_chat takes it.
    v79.19.24: under DETERMINISTIC_CALLS at temperature 0 and the seed (deterministic_calls.sampling). v79.19.29 (D):
    WRITER_THINKING false -- thinking not asked (LLM_THINKING=per_call's body: off)."""
    from . import defensive_generation as dg
    from .lawyer_method import thinking_supported
    if writer_model.routed():           # 79.19.40.79 (WRITER_MODEL_SEPARATE): the writer's own calls, the second model
        return writer_model.call(messages, max_tokens, _default_call)
    think = thinking_supported() and writer_thinking()
    return dg._call_chat(messages, max_tokens=max_tokens, **({"thinking": True} if think else {}),
                         **deterministic_calls.sampling())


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
    if judge.admitted:                      # 79.19.40.68 (A, FIT_NOT_VETO): the answer's admitted articles, kept
        from . import fit_not_veto
        fit_not_veto.store(state)
    given: List[str] = []
    # 79.19.40.7 (item 4): FIT_VETO_HYPOTHESES false -- the other side's section's articles, listed at the end
    hyps = {} if fit_veto() else hypothesis_articles(state)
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
            gp_withheld.append(have)
            given.append(have)
            if not judge.rejects(have, grade, rec=records.get(have)):      # v79.19.35.1: a «Possibili» article
                out.setdefault("general_part_possible", []).append(have)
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
    top = set(fit_no_last(no_road_order(no_road, records), judge.no_given)[:no_road_top_n()]) if not legacy else set()
    past_top = [x for x in no_road if x not in top and _key(x) in judge.admitted]     # 79.19.40.68 (A, FIT_NOT_VETO)
    top |= set(past_top)
    for label, road in final.items():
        if road or label in top:
            out["grade2"].append(label)
            if road:
                out["grade2_why"][label] = road
            given.append(label)
        else:
            out["grade2_withheld"].append(label)
    if no_road and not legacy:
        ordered = fit_no_last(no_road_order(no_road, records), judge.no_given)
        out["no_road_top"] = {"n": no_road_top_n(), "kept": [x for x in ordered if x in top],
                              "withheld": [x for x in ordered if x not in top],
                              "by": next((k for k in ("rerank", "fused_rank") if any(
                                  isinstance((records.get(x) or {}).get(k), (int, float)) for x in no_road)), "order")}
    if past_top:                        # 79.19.40.68 (A): handed over past the NO_ROAD_TOP_N cut, admitted
        out["fit_not_veto_given"] = past_top
    if gp_withheld:                     # v79.19.15 (Part A): present when it holds one
        out["general_part_withheld"] = gp_withheld
    if capped:                          # v79.19.32 (2): present when it holds one
        out["law_road_capped"] = capped
    for label in out["lines"]:          # v79.19.15 (Part B): a line is the step's -- the fit never takes it out
        judge.confirms(label)
    if judge.no_given:                  # 79.19.40.16 (item 1): within a group (one grade), the «no» after the others
        for key in ("general_part", "grade3", "grade2", "general_part_possible"):
            if out.get(key):
                out[key] = fit_no_last(out[key], judge.no_given)
    # 79.19.40.23 (DISTINCTION_NOTES): an applied note's «fetch» articles not handed over by another road -- a record's
    # label when one holds it, else the note's (its row read from the graph by write); the fit's second judge as for
    # any other article
    from . import distinction_notes
    by_norm = {distinction_notes.identity(x): x for x in records}         # 79.19.40.25 (part 1b): by identity
    every = note_fetch_to_writer()          # 79.19.40.27 (part 2): what the material hands over, not what it processed
    held = {distinction_notes.identity(x) for k in HANDED_KEYS for x in out.get(k) or []} if every \
        else {distinction_notes.identity(x) for x in given}
    for x in distinction_notes.writer_labels(state):
        label = by_norm.get(distinction_notes.identity(x), x)
        rec = records.get(label) if isinstance(records.get(label), dict) else None
        if distinction_notes.identity(label) in held or ((rec or {}).get("dropped") and not every):
            continue
        held.add(distinction_notes.identity(label))
        if label not in given:
            given.append(label)
        no = judge.rejects(label, (rec or {}).get("grade"), "", rec)
        if not no or every:
            out.setdefault("distinction_note", []).append(label)
            if every and ((rec or {}).get("dropped") or no):      # logged: handed over past a stub or the fit's «no»
                out.setdefault("distinction_note_over", {})[label] = "fit «no»" if no else str(rec["dropped"])
    out.update(judge.log())
    other_side(out, hyps, judge)        # 79.19.40.7 (item 4)
    return out


def other_side(out: Dict[str, Any], hyps: Dict[str, str], judge: "SecondJudge") -> None:
    """79.19.40.7 (item 4, FIT_VETO_HYPOTHESES false): in the material, «other_side» -- every article the first read's
    hypotheses name (hyps: hypothesis_articles) that the fit marked «no» (verified or not), whatever gate kept it from
    the writer (the fit's veto, the grade, no road), and that the writer is not given (a line, a handed-over article
    stays the writer's); «other_side_why» controparte / alternativa; «fit_other_side» the same list, logged."""
    from .applicability import NO
    given = {_key(x) for k in ("lines", "contract_type", "general_part", "general_part_possible", "grade3", "grade2")
             for x in out.get(k) or []}
    for label, why in hyps.items():
        if (judge.verdicts.get(_key(label)) or {}).get("fit") == NO and _key(label) not in given:
            out.setdefault("other_side", []).append(label)
            out.setdefault("other_side_why", {})[label] = why
    if out.get("other_side"):
        out["fit_other_side"] = list(out["other_side"])


class SecondJudge:
    """v79.19.15 (Part B): the fit's verdicts as the writer's second judge (interactive_flow.fit_second_judge,
    state["applicability"]["verdicts"], OPINION_WRITER on): rejects(label, grade, road, rec) -- a «no» that counts
    (applicability.counts_for_no; v79.19.15 release: verified only, never grade 3, never a procedure article --
    procedure_article, or the rito's road), never for a protected article
    (fit_protected: the frame's verified charge, a named article -- kept, logged «fit_protected_kept»); confirms(label,
    rec) -- a verified «sì», never a procedure article. No verdicts (the page's path, the flag off): it rejects and confirms nothing. log(): the
    material's {"fit_rejected", "fit_confirmed", "fit_protected_kept"}, each key only when it holds one. 79.19.40.16
    (item 1): FIT_WITHHOLD off (the default) -- a «no» that counts rejects nothing; the article is noted in «fit_no_given»
    and placed after the «sì» and the unjudged of its group (material)."""

    def __init__(self, state: Dict[str, Any]):
        fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
        self.verdicts: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for label, v in ((fit or {}).get("verdicts") or {}).items():
            if isinstance(v, dict):
                self.verdicts.setdefault(_key(label), v)
        self.protected = {_key(x) for x in (fit or {}).get("protected") or [] if x}
        self.withhold = fit_withhold()          # 79.19.40.16 (item 1): off -- a «no» is noted, never withheld
        from . import fit_not_veto              # 79.19.40.68 (A, FIT_NOT_VETO): an admitted article never withheld
        self.admitted = fit_not_veto.admitted_keys(state) if fit_not_veto.enabled() else set()
        self.no_given: List[str] = []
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
        if not self.withhold or key in self.admitted:       # 79.19.40.16 (item 1): judged «no», handed over all the
            # same, after the others -- 79.19.40.68 (A): an admitted article whatever FIT_WITHHOLD says
            if label not in self.no_given:
                self.no_given.append(label)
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
                                        ("fit_protected_kept", self.protected_kept),
                                        ("fit_no_given", self.no_given)) if v}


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
    148): a penal frame -- the civil matter's contract (matter_contract), when the frame's matters hold one."""
    from . import case_frame
    held = case_frame.held(state)
    frame = (held or {}).get("frame") if isinstance((held or {}).get("frame"), dict) else {}
    if not frame:
        return None
    rito = frame.get("rito") if isinstance(frame.get("rito"), dict) else {}
    if str(rito.get("valore") or "") in PENAL_RITI or \
            any(case_frame.is_penal(case_frame.parse_article(x)) for x in case_frame.charges(state)):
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
    from . import established       # 79.19.40.46 (part 2, REMEDY_BY_FUNCTION): classed a remedy by its function
    if established.is_remedy(rec):
        return False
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
        + m.get("general_part_possible", [])                         # v79.19.35.1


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
    if label in (given.get("grade2") or []) or label in (given.get("general_part_possible") or []) \
            or label in (given.get("distinction_note") or []):              # 79.19.40.23
        return TIER_POSSIBLE
    if label in (given.get("approved") or []):     # 79.19.40.39 (part 1e): the fit's «sì» confirmed, «dipende» possible
        return TIER_POSSIBLE if (given.get("approved_fit") or {}).get(label) == "dipende" else TIER_CONFIRMED
    if label in (given.get("admitted") or []):     # 79.19.40.68 (A, FIT_NOT_VETO): admitted, the fit not approving
        return TIER_POSSIBLE
    if label in (given.get("procedural") or []):   # 79.19.40.39.1 (part 1): as grade 3 / grade 2 handed them before
        return TIER_CONFIRMED if (given.get("procedural_grade") or {}).get(label) == 3 else TIER_POSSIBLE
    if label in (given.get("remedy") or []):       # 79.19.40.56 (REMEDY_BY_STAGE): the stage's remedy, code's choice
        return TIER_CONFIRMED
    if label in (given.get("opponent_action") or []):      # 79.19.40.59 (part 1): the other side's action
        return TIER_CONFIRMED
    if label in (given.get("outcome") or []):              # 79.19.40.59 (part 5): an outcome's lead
        return TIER_POSSIBLE
    if label in (given.get("companion") or []):            # 79.19.40.59 (part 4): its main article's group
        main = (given.get("companion_of") or {}).get(label)
        return (tier_of(main, given) if main and main not in (given.get("companion") or []) else "") or TIER_POSSIBLE
    if label in (given.get("question") or []):             # 79.19.40.72 (2): a request question's article
        return TIER_CONFIRMED
    if label in (given.get("depends_on") or []) or label in (given.get("not_chosen") or []):    # 79.19.40.72 (3, 1)
        return TIER_POSSIBLE
    return ""


def article_texts(labels: Sequence[str], rows: Sequence[Dict[str, Any]], records: Dict[str, Any],
                  keep: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """[{label, rubrica, text, chars, cut}] for the labels whose row holds a text (the graph's plain_text), each cut
    at PER_ARTICLE_CHARS, the whole at TOTAL_CHARS (an article past the total is left out, listed «omitted»).
    79.19.40.27 (part 2): keep -- labels the total never leaves out (an applied note's «fetch»: NOTE_FETCH_TO_WRITER);
    their characters count in the total all the same."""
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
        if total + len(text) > TOTAL_CHARS and label not in keep:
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
    # 79.19.40.39.1 (part 2): the assisted party's question is the header's, never one of the opinion's own points
    out = [" ".join(str(q.get("text") or "").split()) for q in (state or {}).get("questions") or []
           if isinstance(q, dict) and q.get("id") not in answered and ASSISTED_QUESTION_ID not in
           (q.get("id"), q.get("family"))]
    return list(dict.fromkeys(x for x in out if x))[:QUESTIONS_MAX]


ASSISTED_QUESTION_ID = "parte_assistita"
# 79.19.40.39.1 (part 2): the assisted party's question (interaction_copy «parte_assistita»: «Chi assisti …?») in prose
ASSISTED_QUESTION_RE = re.compile(r"[ \t]*(?:[-*•]\s*|\d+[.)]\s*)?\bChi\s+assisti\b[^?\n]*\?[ \t]*", re.IGNORECASE)


def assisted_question_out(text: str) -> Tuple[str, List[str]]:
    """79.19.40.39.1 (part 2): the «Chi assisti …?» question taken out of the opinion's own sections (the header says
    the case does not indicate the assisted party); a line left empty by it goes with it. (text, the questions)."""
    found = [" ".join(m.group(0).split()) for m in ASSISTED_QUESTION_RE.finditer(text or "")]
    if not found:
        return text, []
    out = []
    for line in (text or "").split("\n"):
        if ASSISTED_QUESTION_RE.search(line):
            line = ASSISTED_QUESTION_RE.sub(" ", line).rstrip()
            if not line.strip(" -*•:"):
                continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)), found


def asked_line(state: Dict[str, Any]) -> str:
    """79.19.40.14 (item 3): «Domande poste: 1) <q> 2) <q> …» -- the request's questions (asked_questions) numbered in
    their order, for the writer's single call when no quesito came in pieces; "" with none."""
    asked = asked_questions(state)
    return f"{QUESTIONS_LEAD}: " + " ".join(f"{n}) {q}" for n, q in enumerate(asked, 1)) if asked else ""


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
    if label in (given.get("opponent_action_all") or []):     # 79.19.40.59 (part 1, CLIENT_POSITION): whatever road
        from .client_position import OPPONENT_STATUS
        return OPPONENT_STATUS
    if given.get("depends_on_of") and label not in (given.get("lines") or []):   # 79.19.40.72 (3, CHOSEN_SUPPORT)
        from .chosen_support import mark
        said = mark(label, given)
        if said:
            return said
    if label in (given.get("question") or []):                 # 79.19.40.72 (2, PLAN_QUESTIONS)
        from .plan_questions import status as question_status
        return question_status(label, given)
    if label in (given.get("not_chosen") or []):               # 79.19.40.72 (1, LINE_CHOICE)
        from .writer_plan import SHELVED_STATUS
        return SHELVED_STATUS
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
    if label in (given.get("distinction_note") or []):         # 79.19.40.23 (DISTINCTION_NOTES)
        return DISTINCTION_STATUS
    if label in (given.get("remedy") or []):                   # 79.19.40.56 (REMEDY_BY_STAGE)
        from .remedy_by_stage import REMEDY_STATUS
        return REMEDY_STATUS
    if label in (given.get("outcome") or []):                  # 79.19.40.59 (part 5, WRITER_PLAN)
        from .writer_plan import status as outcome_status
        return outcome_status(label, given)
    if label in (given.get("companion") or []):                # 79.19.40.59 (part 4, ARTICLES_IN_GROUPS)
        from .article_groups import status as companion_status
        return companion_status(label, given)
    if label in (given.get("grade3") or []):
        return "grado 3"
    if label in (given.get("admitted") or []):         # 79.19.40.68 (A, FIT_NOT_VETO): its record's grade
        grade = ((state or {}).get("records") or {}).get(label, {}).get("grade")
        return f"grado {grade}" if isinstance(grade, int) else "non graduato"
    if label in (given.get("procedural") or []):       # 79.19.40.39.1 (part 1): its record's grade, as before
        grade = (given.get("procedural_grade") or {}).get(label)
        return f"grado {grade}" if isinstance(grade, int) else "non graduato"
    if label in (given.get("general_part_possible") or []):        # v79.19.35.1: below grade 3
        grade = ((state or {}).get("records") or {}).get(label, {}).get("grade")
        return f"parte generale, grado {grade}" if isinstance(grade, int) else "parte generale, non graduato"
    why = (given.get("grade2_why") or {}).get(label) or ""
    if why == GRADE2_ROADS["rito"]:
        return "rito"
    if why == GRADE2_ROADS["fit"]:
        return "grado 2, confermato dal giudizio"
    return f"grado 2, {why}" if why else "grado 2"


ELEMENTS_UNREAD_LINE = "- elementi non letti: il testo dell'articolo non è stato scomposto per questo caso"  # «bozza»


def element_lines(verified: Optional[Dict[str, Any]], label: str) -> List[str]:
    """v79.19.20: a line's elements as the step verified them -- «- <element>: provato (S2, S4)», «… : da provare».
    v79.19.34: a matter part's line its part's."""
    items = next((v for _, a in _analyses(verified) for k, v in (a.get("elementi") or {}).items()
                  if _key(str(k)) == _key(label)), None) or []
    if not items and any(_key(str(x)) == _key(label) for _, a in _analyses(verified)
                         for x in a.get("elementi_non_letti") or []):
        return [ELEMENTS_UNREAD_LINE]       # 79.19.40.45 (part 1d): a fed line whose record could not be read
    out = []
    for e in items:
        if not isinstance(e, dict):
            continue
        esito = str(e.get("esito") or "da_provare")
        ids = [str(x) for x in e.get("cita_fatti") or []] if esito != "da_provare" else []
        text = " ".join(str(e.get("elemento") or e.get("testo") or "").split())
        lead = ""
        if e.get("ruling"):         # v79.19.35 (row 140): a ruling's element -- its estremi outside the cap
            from .analysis_step import RULING_ELEMENT_LEAD
            lead = f"({RULING_ELEMENT_LEAD}: {e['ruling']}) "
            text = text[len(lead):] if text.startswith(lead) else text
        text = lead + text[:ELEMENT_CHARS]
        out.append(f"- {text}: {ESITI.get(esito, esito.replace('_', ' '))}" + (f" ({', '.join(ids)})" if ids else ""))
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
    # 79.19.40.77 (part 1, RULINGS_BY_ISSUE): the passages «sulla questione», after every other group ({} off)
    issue = {_key(k): v for k, v in rulings.issue_passages(state.get("rulings_record")).items()} \
        if state.get("rulings_check") is not None else {}
    said = sentence_texts(state) if by_key or issue else {}
    sources = rulings.reasoning()           # v79.19.33: the passages as sources, with their estremi
    fixed = line_fixed_passages(state, verified)        # 79.19.40.33 (part 1): RULINGS_LINE_FIXED, the line's articles
    # 79.19.40.30 (part 3b): RULINGS_ON_LINES -- 79.19.40.33 (part 1): not on the line's articles with the fixed set on
    rule = on_rule_passages(state, verified) if sources and fixed is None else {}
    from . import fit_passage           # 79.19.40.66 (WRITER_FIT_PASSAGE): the fit's passage under the status line
    fit_passages = fit_passage.block_passages(state)    # 79.19.40.67: {} off or with WRITER_FIT_PASSAGE_SCOPE «plan»
    from . import fit_not_veto          # 79.19.40.68 (A, FIT_NOT_VETO): an admitted article's status says the verdict
    admitted68 = fit_not_veto.admitted_keys(state) if fit_not_veto.enabled() else set()
    out = []
    for t in texts:
        label = t["label"]
        extra = {"status": status_line(label, given, verified, state), "tier": tier_of(label, given)}
        if admitted68 and _key(label) in admitted68:
            extra["status"] = fit_not_veto.status_suffix(state, label, extra["status"])
        if fit_passages.get(_key(label)):
            extra["fit_passage"] = fit_passages[_key(label)]
        if label in (given.get("lines") or []):
            extra["elements"] = element_lines(verified, label)
        if fixed and fixed.get(_key(label)) is not None:      # 79.19.40.33 (part 1): the fixed set, whatever was asked
            if fixed[_key(label)]:                            # 79.19.40.34 (part 1): one group, no model label
                extra["passages"] = list(fixed[_key(label)])
                extra["sources"] = True
        elif by_key.get(_key(label)):         # 79.19.38 (C1): each with its case sentence («fatto»), not its S-id
            extra["passages"] = [{**p, "fatto": said.get(str(p.get("frase") or "").strip("[] "), "")}
                                 for p in by_key[_key(label)]]
            if sources:
                extra["sources"] = True
        if rule.get(_key(label)):           # 79.19.40.30 (part 3b): «sulla norma», after the case's own
            extra["passages"] = list(extra.get("passages") or []) + rule[_key(label)]
            extra["sources"] = True
        if issue.get(_key(label)):          # 79.19.40.77 (part 1): «sulla questione», with their case sentence
            extra["passages"] = list(extra.get("passages") or []) + [
                {**p, "fatto": said.get(str(p.get("frase") or "").strip("[] "), "")} for p in issue[_key(label)]]
            extra["sources"] = True
        out.append({**t, **extra})
    return out


def line_roles(verified: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """79.19.40.33 (part 1): (article, «linea» | «subordinata») of the step's view (each matter part's too), the
    «linea difensiva» left out, each article once, the lead first."""
    from .analysis_step import DEFENCE_LINE, LINE_KINDS, line_entries
    out: List[Tuple[str, str]] = []
    for _, a in _analyses(verified):
        for kind, x in line_entries(a):
            if kind != DEFENCE_LINE and str(x["articolo"]) not in [y for y, _ in out]:
                out.append((str(x["articolo"]), "linea" if kind == LINE_KINDS[0] else "subordinata"))
    return out


def line_fixed_passages(state: Dict[str, Any], verified: Optional[Dict[str, Any]]
                        ) -> Optional[Dict[Tuple[str, str], List[Dict[str, Any]]]]:
    """79.19.40.33 (part 1): {article key: its passages} of each line article -- RULINGS_LINE_FIXED on and a record
    built with it (its «line_pool»); None otherwise (the rulings as before). Each passage the ruling's rule-chosen
    sentences, with its estremi, «fixed» its place in the order, «norma» True under the norm heading (any answer but
    kept «sul caso»), else its case sentence («frase»). State «line_fixed» {label: {role, set}} for write (the context
    fit and the log) and «rulings_on_rule» the norm-heading ones (the closing block prints them). 79.19.40.34 (part
    1): each passage {text (rulings.line_passage: the rule-chosen sentence as printed), estremi, fixed, id, line: True}
    -- one group, no case sentence, no heading; «rulings_on_rule» not set (no «sulla norma» block with the switch on);
    RULINGS_REASONING on too (the estremi to cite them by), else None."""
    from . import rulings
    record = state.get("rulings_record") or {}
    if not rulings.line_fixed() or state.get("rulings_check") is None or "line_pool" not in record \
            or not rulings.reasoning():
        return None
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    sets: Dict[str, Dict[str, Any]] = {}
    for label, role in line_roles(verified):
        got = rulings.line_fixed_set(record, label, lambda a, b: _key(a) == _key(b))
        sets[label] = {"role": role, **got}
        out[_key(label)] = [{"text": rulings.line_passage(e), "estremi": rulings.reference(e), "fixed": i,
                             "id": e["id"], "line": True} for i, e in enumerate(got["handed"])]
    state["line_fixed"] = sets
    return out


def fit_line_fixed(texts: List[Dict[str, Any]], sets: Dict[str, Dict[str, Any]], measure: Callable[[List[Dict]], int],
                   budget: int) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Any]]]:
    """79.19.40.33 (part 1): while the writer's message (measure: its tokens) is over budget, the fixed rulings cut
    from the end of the order -- the subordinate articles' (the last subordinate first) before the line's; (the texts,
    [(label, id) cut]). Nothing else is cut here."""
    cut: List[Tuple[str, Any]] = []
    order = [lab for lab, x in reversed(list(sets.items())) if x["role"] == "subordinata"] + \
        [lab for lab, x in sets.items() if x["role"] == "linea"]
    texts = [dict(t) for t in texts]
    for label in order:
        while measure(texts) > budget:
            t = next((t for t in texts if t["label"] == label or _key(t["label"]) == _key(label)), None)
            mine = [p for p in (t or {}).get("passages") or [] if "fixed" in p]
            if not mine:
                break
            last = max(mine, key=lambda p: p["fixed"])
            t["passages"] = [p for p in t["passages"] if p is not last]
            cut.append((label, last["id"]))
        if measure(texts) <= budget:
            break
    return texts, cut


def line_fixed_entries(sets: Dict[str, Dict[str, Any]], gone: Sequence[Tuple[str, Any]], budget: int) -> List[Dict]:
    """79.19.40.33 (part 1): one «rulings_line_fixed» entry per line article -- {article, role, handed [{id, estremi,
    heading}] in order, labels {heading: n}, cut [ids], why_cut {id: «RULINGS_LINE_MAX» | «contesto»}, set_sig}.
    79.19.40.34 (part 1): logged at the print, with {printed, not_printed} (log_line_printed); the labels are the log's
    only -- the writer is not shown them."""
    out = []
    for label, x in sets.items():
        ctx = [i for lab, i in gone if lab == label]
        handed = [e for e in x["handed"] if e["id"] not in ctx]
        why = {**{i: "RULINGS_LINE_MAX" for i in x["cut"]}, **{i: "contesto" for i in ctx}}
        got = {"article": label, "role": x["role"],
               "handed": [{"id": e["id"], "estremi": e["estremi"], "heading": e["heading"]} for e in handed],
               "labels": {h: sum(1 for e in handed if e["heading"] == h) for h in dict.fromkeys(
                   e["heading"] for e in handed)},
               "cut": list(x["cut"]) + ctx, "why_cut": why, "set_sig": x["set_sig"]}
        if ctx:
            got["budget"] = budget
        out.append(got)
    return out


def log_line_printed(state: Dict[str, Any], printed: Dict[str, Dict[str, List[Any]]]) -> List[Dict[str, Any]]:
    """79.19.40.34 (part 1): the «rulings_line_fixed» lines write kept (state «line_fixed_log»), each with {printed,
    not_printed} (the ids the rulings section prints and leaves out, rulings.line_printed; no text printed: none
    printed), logged once."""
    from .verbose_logger import vlog
    out = []
    for entry in state.pop("line_fixed_log", None) or []:
        mine = printed.get(entry["article"]) or {}
        got = {**entry, "printed": list(mine.get("printed") or []),
               "not_printed": list(mine.get("not_printed") if mine else [h["id"] for h in entry["handed"]])}
        vlog("rulings_line_fixed", got)
        out.append(got)
    return out


def log_line_use(sets: Dict[str, Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    """79.19.40.34 (part 1): one «rulings_line_use» line per line article -- {article, handed (the ids that reached
    the writer), cited (those the opinion cites, rulings.cites_ruling)}."""
    from . import rulings
    from .verbose_logger import vlog
    out = []
    for label, x in sets.items():
        given = x.get("given", x["handed"])
        got = {"article": label, "handed": [e["id"] for e in given],
               "cited": [e["id"] for e in given if text and rulings.cites_ruling(text, e["estremi"])]}
        vlog("rulings_line_use", got)
        out.append(got)
    return out


def issue_given(texts: Sequence[Dict[str, Any]]) -> bool:
    """79.19.40.77 (part 1): rulings «sulla questione» (RULINGS_BY_ISSUE) are in the writer's message."""
    return any(p.get("issue") for t in texts if t.get("text") and t.get("sources") for p in t.get("passages") or [])


def line_given(texts: Sequence[Dict[str, Any]]) -> bool:
    """79.19.40.34 (part 1): a line article's rulings (RULINGS_LINE_FIXED) are in the writer's message."""
    return any(p.get("line") for t in texts if t.get("text") and t.get("sources") for p in t.get("passages") or [])


def rule_line_labels(verified: Optional[Dict[str, Any]]) -> List[str]:
    """79.19.40.30 (part 3b): the lead and each subordinate article of the step's view (each matter part's too; the
    «linea difensiva» is neither), each once."""
    from .analysis_step import DEFENCE_LINE, line_entries
    out: List[str] = []
    for _, a in _analyses(verified):
        for kind, x in line_entries(a):
            if kind != DEFENCE_LINE and str(x["articolo"]) not in out:
                out.append(str(x["articolo"]))
    return out


def on_rule_passages(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict]]:
    """79.19.40.30 (part 3b): {article key: its passages «sulla norma»} -- RULINGS_ON_LINES on and the record checked:
    for each line article (rule_line_labels) the first RULINGS_PER_LINE rulings with a quoted passage the check did
    not keep (rulings.on_rule), each as the writer's passage {text, frase "", estremi, norma: True}; state
    «rulings_on_rule» the rulings given (the closing block prints them). Off: {}."""
    from . import rulings
    if not rulings.on_lines() or state.get("rulings_check") is None:
        return {}
    record = state.get("rulings_record") or {}
    n = rulings.per_line()
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    given: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []        # 79.19.40.32 (part 2): what each step left, per line article
    for label in rule_line_labels(verified):
        for r in rulings.on_rule(record, label, n, lambda a, b: _key(a) == _key(b), steps):
            out.setdefault(_key(label), []).append({"text": rulings.printed(r["passage"]), "frase": "",
                                                    "estremi": rulings.reference(r), "norma": True})
            given.append(r)
    state["rulings_on_rule"] = given
    log_on_rule_steps(state, record, n, steps)
    return out


def log_on_rule_steps(state: Dict[str, Any], record: Dict[str, Any], n: int, steps: Sequence[Dict[str, Any]]) -> None:
    """79.19.40.32 (part 2): one «rulings_on_rule_steps» line per answer -- {per_line, third_answer (the check asked
    «sulla norma»), pool, after_kept, after_check, given (summed over the line articles), articles [each article's]};
    state «rulings_on_rule_steps»."""
    from .verbose_logger import vlog
    sums = {k: sum(int(x.get(k) or 0) for x in steps) for k in ("pool", "after_kept", "after_check", "given")}
    got = {"per_line": n, "third_answer": bool((record or {}).get("on_rule_checked")), **sums, "articles": list(steps)}
    state["rulings_on_rule_steps"] = got
    vlog("rulings_on_rule_steps", got)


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


def case_rulings(texts: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    """79.19.40.31 (part 4): {article label: the estremi of its rulings «sul caso» given as sources}, in the message's
    order (the rulings «sulla norma» left out)."""
    out: Dict[str, List[str]] = {}
    for t in texts:
        if t.get("sources") and t.get("text"):
            got = list(dict.fromkeys(p["estremi"] for p in t.get("passages") or []
                                     if p.get("estremi") and not p.get("norma") and not p.get("line")
                                     and not p.get("issue")))
            if got:
                out.setdefault(t["label"], []).extend(e for e in got if e not in out.get(t["label"], []))
    return out


def rulings_use(given: Dict[str, List[str]], cited: Sequence[str], asked: bool = False) -> Dict[str, Any]:
    """79.19.40.31 (part 4): rulings_use -- {asked (RULINGS_MUST_CITE), given, cited, not_cited (counts, each ruling
    once), by_article {label: {given, cited, not_cited}}}; cited is the checks' rulings_cited (the grounded ones)."""
    hit = set(cited or [])
    by = {label: {"given": list(rs), "cited": [r for r in rs if r in hit], "not_cited": [r for r in rs if r not in hit]}
          for label, rs in given.items()}
    every = list(dict.fromkeys(r for rs in given.values() for r in rs))
    return {"asked": bool(asked), "given": len(every), "cited": len([r for r in every if r in hit]),
            "not_cited": len([r for r in every if r not in hit]), "by_article": by}


def log_answer(state: Dict[str, Any], cover: Dict[str, Any], sources: Sequence[str], on_rule: Sequence[str],
               cited: Sequence[str], texts: Sequence[Dict[str, Any]]) -> None:
    """79.19.40.30: one line each per answer -- writer_coverage (part 2: asked, given, cited, not_cited) and, with a
    rulings check run, rulings_funnel (part 3a: state «rulings_funnel», then the rulings given to the writer «sul caso»
    and «sulla norma», and those the prose cites)."""
    from .verbose_logger import vlog
    vlog("writer_coverage", cover)
    if state.get("rulings_check") is None:
        return
    case = [p["estremi"] for t in texts if t.get("text") for p in t.get("passages") or []
            if p.get("estremi") and not p.get("norma") and not p.get("line") and not p.get("issue")]
    line = [p["estremi"] for t in texts if t.get("text") for p in t.get("passages") or [] if p.get("line")]
    funnel = {**(state.get("rulings_funnel") or {}), "given_on_case": len(dict.fromkeys(case)),
              "given_on_rule": len(dict.fromkeys(on_rule)), "given": len(sources), "cited": len(cited)}
    if line:                            # 79.19.40.34 (part 1): RULINGS_LINE_FIXED's group
        funnel["given_on_line"] = len(dict.fromkeys(line))
    on_issue = [p["estremi"] for t in texts if t.get("text") for p in t.get("passages") or []
                if p.get("estremi") and p.get("issue")]
    if on_issue:                        # 79.19.40.77 (part 1): RULINGS_BY_ISSUE's group
        funnel["given_on_issue"] = len(dict.fromkeys(on_issue))
    from . import rulings_by_issue      # 79.19.40.77 (part 4, RULINGS_LOG_WHOLE): each article's funnel, by channel
    rulings_by_issue.log_funnel(state, texts)
    vlog("rulings_funnel", funnel)
    logger.info("rulings funnel: found %s, linked %s, off_rubrica %s, linking call %s, with a passage %s, kept %s, "
                "check kept %s of %s, to the writer %s on the case + %s on the rule, cited %s",
                funnel.get("found"), funnel.get("linked"), funnel.get("off_rubrica"), funnel.get("shortlisted"),
                funnel.get("with_passage"), funnel.get("kept"), funnel.get("check_kept"), funnel.get("check_judged"),
                funnel["given_on_case"], funnel["given_on_rule"], funnel["cited"])


def writer_cited_tiers(text: str, given: Dict[str, Any]) -> Dict[str, str]:
    """v79.19.35.1: {label: its group (tier_of)} for each article the prose cites (citations.article_refs, by key), in
    the prose's order; one cited from no group (the procedural block's) «nessun gruppo»."""
    from . import citations
    by_key: Dict[Tuple[str, str], str] = {}
    for field in ("lines", "contract_type", "general_part", "grade3", "limiting", "grade2", "general_part_possible",
                  "approved", "procedural"):                                # 79.19.40.39 (part 1e), .39.1
        for label in given.get(field) or []:
            by_key.setdefault(_key(label), label)
    out: Dict[str, str] = {}
    for ref in citations.article_refs(text or ""):
        cited = citations.label(ref)
        label = by_key.get(_key(cited))
        out.setdefault(label or cited, tier_of(label, given) if label else "nessun gruppo")
    return out


# 79.19.40.35 (part 8a): the status words the writer's message gives in place of a grade («bozza»)
GRADE_STATUS_WORDS = ((r"\bgrado\s+3\b", "applicabile"), (r"\bgrado\s+[0-2]\b", "ipotesi possibile"),
                      (r"\bnon\s+graduato\b", "non valutato"))


def writer_status(status: Any) -> str:
    """79.19.40.35 (part 8a): an article's status as the writer's message shows it -- status_line's (kept as it is in
    the logs and the trace) with no grade word: «grado 3» -> «applicabile», «grado 2» (or 1, 0) -> «ipotesi
    possibile», «non graduato» -> «non valutato»; the rest unchanged."""
    out = str(status or "")
    for pattern, word in GRADE_STATUS_WORDS:
        out = re.sub(pattern, word, out)
    return out


_ARTICLE_REF = (r"\b(?:artt?\.|articol[oi])\s*\d+(?:[-\s]?(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|"
                r"decies))?(?:\s*,?\s*(?:co\.|comma)\s*\d+)?(?:\s+(?:c\.p\.p\.|c\.p\.c\.|c\.p\.a\.|c\.p\.|c\.c\.|"
                r"cost\.|[A-Za-z][\w.]*\s*(?:n\.\s*)?\d+/\d{4}))?")
GRADE_BRACKET_RE = re.compile(r"[ \t]*\((?:di\s+)?grado\s+\d\b[^()\n]*\)", re.I)
GRADE_AFTER_ARTICLE_RE = re.compile(r"(" + _ARTICLE_REF + r")[ \t]*(?:,|—|–|-)?[ \t]*(?:di\s+)?grado\s+\d\b", re.I)
# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the article's suffix by the shared full list (suffixes_full.ALT)
_ARTICLE_REF_FULL = _ARTICLE_REF.replace(
    "(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)", "(?:" + _suffixes_full.ALT + ")")
GRADE_AFTER_ARTICLE_FULL_RE = re.compile(r"(" + _ARTICLE_REF_FULL + r")[ \t]*(?:,|—|–|-)?[ \t]*(?:di\s+)?grado\s+\d\b",
                                         re.I)


def grade_words_out(text: str) -> Tuple[str, List[str]]:
    """79.19.40.35 (part 8a): after the draft, a grade the prose attaches to an article taken out -- a bracket opening on
    «grado N» («(grado 2)», «(grado 3, …)») anywhere, and «grado N» right after an article reference («art. 640 c.p.
    grado 3», «art. 640 c.p., grado 2»); the touched sentences tidied (tidy_touched). (the text, the removed spans)."""
    removed: List[str] = []

    def bracket(m: "re.Match[str]") -> str:
        removed.append(m.group(0).strip())
        return ""

    def after(m: "re.Match[str]") -> str:
        removed.append(m.group(0)[len(m.group(1)):].strip())
        return m.group(1)

    grade_re = GRADE_AFTER_ARTICLE_FULL_RE if _suffixes_full.on() else GRADE_AFTER_ARTICLE_RE     # 79.19.40.55.1
    out = grade_re.sub(after, GRADE_BRACKET_RE.sub(bracket, text or ""))
    return (tidy_touched(text, out) if removed else text), removed


def article_block(t: Dict[str, Any]) -> str:
    """One article in the writer's message: its heading, its status line (v79.19.20), a line's elements, the text, the
    checked rulings' passages."""
    from . import corpus_laws, rule_quote      # 79.19.40.12 (G): the law by its legal citation, never the document's
    rubrica = rule_quote.clean_rubrica(t.get("rubrica"))      # name and loading year; the rubrica without its markers
    out = f"ARTICOLO: {corpus_laws.cited_label(t['label'])}" + (f" — {rubrica}" if rubrica else "")
    if t.get("status"):
        out += f"\n{STATUS_LEAD}: {writer_status(t['status'])}"
    if t.get("fit_passage"):            # 79.19.40.66 (WRITER_FIT_PASSAGE): after the status line, before the text
        from . import fit_passage
        out += "\n" + fit_passage.block_text(t["label"], t["fit_passage"])
    if t.get("elements"):
        out += f"\n{ELEMENTS_LEAD}:\n" + "\n".join(t["elements"])
    if t.get("ref_passage"):            # 79.19.40.68 (E, WRITER_REFERENCE_CHARS): the fit's passage, before the cut text
        from .writer_shelves import REF_PASSAGE
        out += "\n" + REF_PASSAGE.format(passage=t["ref_passage"])
    out += f"\n{t['text']}"
    if t.get("passages") and t.get("sources"):          # v79.19.33: each with its estremi, the principio capped
        from .rulings import principio
        mine = [p for p in t["passages"] if p.get("line")]           # 79.19.40.34 (part 1): RULINGS_LINE_FIXED
        case = [p for p in t["passages"] if not p.get("norma") and not p.get("line") and not p.get("issue")]
        rule = [p for p in t["passages"] if p.get("norma")]        # 79.19.40.30 (part 3b): under their own lead
        on_issue = [p for p in t["passages"] if p.get("issue")]   # 79.19.40.77 (part 1): «sulla questione»
        if mine:
            out += f"\n{LINE_RULINGS_LEAD.format(article=corpus_laws.cited_label(t['label']))}:\n" + "\n".join(
                f"- {p.get('estremi') or ''}: «{principio(p['text'])}»" for p in mine)
        if case:
            out += f"\n{SOURCES_LEAD}:\n" + "\n".join(
                f"- {p.get('estremi') or ''}: «{principio(p['text'])}»" + ruling_ref(p) for p in case)
        if rule:
            out += f"\n{RULE_SOURCES_LEAD}:\n" + "\n".join(
                f"- {p.get('estremi') or ''}: «{principio(p['text'])}»" for p in rule)
        if on_issue:
            q = next((" ".join(str(p.get("questione") or "").split()) for p in on_issue if p.get("questione")), "")
            lead = ISSUE_LEAD.format(issue=q[:ISSUE_LEAD_CHARS].rstrip(" ;")) if q else ISSUE_LEAD_BARE
            from .rulings_by_issue import passage_text      # 79.19.40.80 (8): RULINGS_PASSAGE_CHARS; unset: principio
            out += f"\n{lead}:\n" + "\n".join(
                f"- {p.get('estremi') or ''}: «{passage_text(p['text'])}»" + ruling_ref(p) for p in on_issue)
    elif t.get("passages"):
        out += f"\n{PASSAGES_LEAD}:\n" + "\n".join(f"- «{p['text']}»" + ruling_ref(p) for p in t["passages"])
    return out


# 79.19.40.41 (part 2b): the charged articles as a fixed block -- only those are charged; any other approved article is
# the defence's or a risk, never part of the charge (bozza)
CHARGED_LEAD = "Articoli contestati (l'imputazione è soltanto questa)"
CHARGED_RULE = ("Sono contestati soltanto gli articoli elencati qui sopra. Ogni altro articolo che ti è dato va presentato "
                "come norma considerata dalla difesa o come rischio da valutare, mai come parte dell'imputazione.")


# 79.19.40.43 (part 1): the act states a charge the frame could not read -- the writer never presents the line as it
CHARGE_UNREAD_WRITER = ("Imputazione: non è stato possibile leggerla dal documento. Non presentare la linea principale "  # «bozza»
                        "né altri articoli come l'imputazione contestata: sono ipotesi ricostruite dai fatti, da "
                        "verificare sull'atto.")


def charged_labels(state: Dict[str, Any]) -> List[str]:
    """79.19.40.41 (part 2b): the articles the case charges, in a penal matter -- the verified frame's charges
    (case_frame.charges) that are penal provisions, the intake's contestazione (posture.intake_charges) and the records
    charged as named in the case or by the frame (posture.NAMED_WHY, FRAME_WHY); [] outside a penal matter."""
    from . import case_frame, lawyer_method, posture as posture_mod
    posture = (state or {}).get("posture") or {}
    if lawyer_method._family_key(posture) != "penale":
        return []
    records = (state or {}).get("records") or {}
    from .interactive_flow import frame_charged      # 79.19.40.42 (part 1): charge_fetch's list first, as the block's
    out: List[str] = list(frame_charged(state or {}))
    from . import established       # 79.19.40.46 (part 1, STATED_ONLY): the stated charge only -- never a guess
    if established.stated_only():
        return out
    for x in case_frame.charges(state) + posture_mod.intake_charges(posture):
        if x and x not in out and case_frame.is_penal(case_frame.parse_article(x)):
            out.append(x)
    for x in lawyer_method._charged(records):
        if (records.get(x) or {}).get("side_why") in (posture_mod.NAMED_WHY, posture_mod.FRAME_WHY) and x not in out:
            out.append(x)
    return out


def charged_block(labels: Sequence[str]) -> str:
    """79.19.40.41 (part 2b): the writer's fixed block of the charged articles, then the rule; "" for none."""
    if not labels:
        return ""
    from . import corpus_laws
    return f"{CHARGED_LEAD}:\n" + "\n".join(f"- art. {corpus_laws.cited_label(x)}" for x in labels) + \
        f"\n{CHARGED_RULE}"


def human_message(case: str, texts: Sequence[Dict[str, Any]], rendered: str, questions: str = "",
                  reference: str = "", open_questions: Sequence[str] = (), note: str = "",
                  cover: Sequence[str] = (), figures: Sequence[str] = (), client_line: str = "") -> str:
    """The writer's message: the case (v79.19.16: with questions_line's line under it, when given; v79.19.30: the
    case's reference date, REFERENCE_LEAD), the article texts (v79.19.20: each with its status line, a line's elements,
    the checked passages -- article_block), the procedural profiles. v79.19.35 (row 128): open_questions -- the
    engine's questions (engine_questions) under OPEN_POINTS_LEAD (v79.19.35.2, row 145), after the case. 79.19.40.30
    (part 2): cover -- the articles to discuss one by one (cover_labels), listed under COVER_LEAD after the texts."""
    parts = [f"{CASE_HEADING}:\n{(case or '').strip()}"
             + (f"\n\n{client_line.strip()}" if (client_line or "").strip() else "")    # 79.19.40.69 (CLIENT_LINE)
             + (f"\n{questions.strip()}" if (questions or "").strip() else "")
             + (f"\n\n{REFERENCE_LEAD}: {reference}" if reference else "")]
    if open_questions:
        parts.append(f"{OPEN_POINTS_LEAD}:\n" + "\n".join(f"- {q}" for q in open_questions))
    if (note or "").strip():        # 79.19.40.23 (DISTINCTION_NOTES): an orientation before the material, no source
        parts.append(note.strip())
    given = [t for t in texts if t.get("text")]
    if given:
        from . import writer_shelves
        if writer_shelves.active(given):                # 79.19.40.68 (E, WRITER_SHELVES): the two shelves, in order
            groups = [(shelf, [t for t in given if t.get("tier") == shelf]) for shelf in writer_shelves.SHELVES]
            groups.append(("", [t for t in given if t.get("tier") not in writer_shelves.SHELVES]))
            body = "\n\n".join((f"{writer_shelves.HEADINGS[shelf]}:\n\n" if shelf else "")
                                 + "\n\n".join(article_block(t) for t in ts) for shelf, ts in groups if ts)
        elif any(t.get("tier") for t in given):         # v79.19.35.1: the three labelled groups, in their order
            groups = [(tier, [t for t in given if t.get("tier") == tier]) for tier in TIERS]
            groups.append(("", [t for t in given if t.get("tier") not in TIERS]))
            body = "\n\n".join((f"{tier.upper()}:\n\n" if tier else "") + "\n\n".join(article_block(t) for t in ts)
                                 for tier, ts in groups if ts)
        else:
            body = "\n\n".join(article_block(t) for t in given)
        parts.append(f"{ARTICLES_HEADING}:\n\n" + body)
    if cover:                       # 79.19.40.30 (part 2)
        from . import corpus_laws
        parts.append(f"{COVER_LEAD}:\n" + "\n".join(f"- {corpus_laws.cited_label(x)}" for x in cover))
    if (rendered or "").strip():
        parts.append(f"{PROCEDURE_HEADING}:\n{rendered.strip()}")
    if figures:                     # 79.19.40.31 (part 2): the block's lines holding a figure, as fixed facts
        parts.append(f"{FIGURES_LEAD}:\n" + "\n".join(f"- {x}" for x in figures))
    return "\n\n".join(parts)


# --- the four checks --------------------------------------------------------------------------------------------------------

# 79.19.40.26 (part 1c): the courts and the qualifiers a note's rulings are written with -- «Cass. SU 6459/2020», «Corte
# cost. 98/2021», «Cons. Stato 8010/2024», «Cons. Stato, Ad. plen. 14/2014», «Cass. SU 34952/2012, Reina» (the name
# before a closing bracket), «n. 98 del 2021» -- beside the forms read before (Cass. [pen./civ.] [Sez. …] n. …, sent./ord.)
_RULING_COURT = (r"(?:Cass(?:azione)?\.?(?:\s*(?:pen|civ)\.?)?|Corte\s+cost(?:ituzionale|\.)?|C\.\s*cost\.|"
                 r"Cons(?:iglio)?\.?\s*(?:di\s+)?St(?:ato)?\.?|Ad(?:unanza)?\.?\s*plen(?:aria)?\.?)")
_RULING_QUALIFIER = (r"(?:\s*,?\s*(?:[Ss]ezioni\s+[Uu]nite|[Ss]ez(?:ione|ioni)?\.?\s*(?:[Uu]nite\b|[Uu]n\.|[\w.]+)|"
                     r"S\.\s?U\.|SU\b|Ad(?:unanza)?\.?\s*plen(?:aria)?\.?|(?:sent(?:enza)?|ord(?:inanza)?)\.?))*")
_RULING_NUMBER = r"\s*,?\s*(?:n\.?\s*)?\d+[\w./-]*(?:\s*/\s*\d{2,4})?(?:\s+del\s+\d{4})?"
# 79.19.40.27 (part 4a): the Sezioni Unite with no court before them («(SU 52117/2014)»), or the court then the section
# in brackets («Cassazione (SU 40354/2013)») -- a number and its year always (never «su 5 anni»), the sigla as written
_SU_BARE = r"(?-i:S\.\s?U\.|SU|Sez\.\s*[Uu]n(?:ite|\.)|Sezioni\s+Unite)"
_SU_NUMBER = r"\s*,?\s*(?:n\.?\s*)?\d+\s*/\s*\d{2,4}(?!\d)"
_RULING_RE = re.compile(
    rf"\(?\s*(?:{_RULING_COURT}\s*\(\s*{_RULING_QUALIFIER}{_RULING_NUMBER}\s*\)"          # 79.19.40.27 (4a)
    rf"|{_RULING_COURT}{_RULING_QUALIFIER}{_RULING_NUMBER}(?:\s*,\s*(?-i:[A-Z][a-zà-ù]{{2,}})(?=\s*\)))?"
    rf"|(?<![\w.]){_SU_BARE}{_SU_NUMBER}(?:\s*,\s*(?-i:[A-Z][a-zà-ù]{{2,}})(?=\s*\)))?"     # 79.19.40.27 (4a)
    r"|\b(?:sent|ord)\.\s*(?:n\.?\s*)?\d+[\w./-]*(?:\s*/\s*\d{2,4})?)\s*\)?", re.IGNORECASE)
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
                         r"(?<!\bcost\.)(?<!\bCons\.)(?<!\bSt\.)(?<!\bplen\.)(?<!\bAd\.)(?<!\bUn\.)(?<!S\.U\.)"  # .26 (1c)
                         r"(?<!\bL\.)(?<!\bCass\.)(?<!\bsent\.)(?<!\bord\.)(?<!\bD\.Lgs\.)(?<!\bD\.lgs\.)(?<!\bD\.L\.)"
                         r"(?<!\bD\.P\.R\.)(?<!\bd\.P\.R\.)(?<!\bD\.M\.)(?<!\bl\.)(?<=[.!?;])\s+(?!\[da verificare\])"
                         r"|(?<=\[da verificare\])\s+)(?=[A-ZÀ-ÖØ-Ý«\"“(\[*\d-])")


_BRACKET_GOES_ON_RE = re.compile(r"^\([^()]*\)\s*[;,:a-zà-ù]")


def _sentences(paragraph: str) -> List[str]:
    """The paragraph's sentences -- 79.19.40.26 (part 1c): never cut inside a bracket («(artt. 56 e 624 c.p.; Cass. SU
    …)» is one sentence: the citation alone after the «;» was removed as a sentence of its own, the bracket left open);
    nor before a bracket the sentence goes on after («… c.p. (Corte cost. …); altro»: _BRACKET_GOES_ON_RE)."""
    out: List[str] = []
    for x in _SENT_SPLIT.split(paragraph):
        if out and (out[-1].count("(") > out[-1].count(")") or _BRACKET_GOES_ON_RE.match(x)):
            out[-1] += " " + x
        else:
            out.append(x)
    return [x for x in out if x.strip()]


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


def _term_present(term: str, rendered_norm: str) -> bool:
    """The term's words (its number and unit, its date, its «prescrizione» / «decadenza») are in the rendered section."""
    t = _norm(term)
    if t in rendered_norm:
        return True
    words = [w for w in re.findall(r"[\wàèéìòù./]+", t) if w not in ("entro", "dal", "i", "il", "le", "gli")]
    return bool(words) and all(w in rendered_norm for w in words)


# 79.19.40.74 (7, under PROCEDURAL_NOTE): a term written in digits and the same term in words are one term -- n1 r2578:
# «entro 60 giorni (art. 29 c.p.a.)» marked although art. 29 c.p.a., in the writer's material, says «nel termine di
# decadenza di sessanta giorni». Both sides read with every number word as its digits (issue_records._number_words: one
# to centonovantanove, the durations' words), and the term's number and unit («60 giorni») looked for, not «entro …».
_TERM_LEAD_RE = re.compile(r"^(?:entro|dal)\s+(?:(?:i|il|le|gli)\s+)?", re.IGNORECASE)


def digits_norm(text: str) -> str:
    """The text normalised (_norm) with each number word as its digits («sessanta giorni» -> «60 giorni»)."""
    from .issue_records import _num_re, _number
    pattern = re.compile(rf"(?<![\w']){_num_re()}(?!\w)", re.IGNORECASE)
    return pattern.sub(lambda m: str(_number(m.group(1)) if _number(m.group(1)) is not None else m.group(1)),
                       _norm(text))


def term_known_as_number(term: str, *texts_norm: str) -> bool:
    """79.19.40.74 (7): the term's number and unit («60 giorni», «dieci anni») in one of the texts (each digits_norm'd)."""
    core = _TERM_LEAD_RE.sub("", digits_norm(term)).strip()
    if not re.search(r"\d", core):
        return False
    return any(re.search(rf"(?<![\w]){re.escape(core)}(?![\w])", t or "") for t in texts_norm)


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
            "rito_removed": [], "pena_flagged": [], "terms_removed": [],    # v79.19.37 (A, lever 2); 79.19.40.12 (F)
            # 79.19.40.14 (item 4): a ruling's clause left dangling by a stripped citation, its sentence when nothing
            # stands without it; a list point emptied by a removal; a list renumbered after one
            "ruling_clause_removed": [], "ruling_sentence_removed": [], "empty_point_removed": [], "renumbered": [],
            # 79.19.40.15 (item 5): a letterhead line the writer added; the section headings renumbered after it
            "letterhead_removed": [], "sections_renumbered": [],
            # 79.19.40.27 (part 4c): a bracket left alone opening a paragraph after a removal; a list's lead-in or
            # heading left with no point
            "orphan_removed": [], "empty_list_removed": [],
            "label_only_removed": [], "letter_body_removed": [], "letters_renumbered": [],      # 79.19.40.31 (6b, 6c)
            "figure_removed": [], "claim_removed": [],                                     # 79.19.40.31 (2, 3b)
            "unbounded_removed": [],                                                       # 79.19.40.35 (part 8b)
            "self_talk_removed": []}                                                       # 79.19.40.44 (part 5a)


# 79.19.40.14 (item 4b, c): a citation stripped from a sentence (rulings_stripped, rulings_ungrounded) takes its clause
# with it -- «, come confermato dalla pronuncia», «secondo la Cassazione,», «(in tal senso)» -- and the whole sentence
# when what is left still leans on the ruling («La Suprema Corte ha affermato che …», «tale pronuncia …») or holds no
# content; never a sentence whose citation stayed
_RULING_WORDS = (r"(?:pronunc\w*|sentenz\w*|giurisprudenz\w*|cassazion\w*|suprema\s+corte|corte\s+di\s+cassazione|"
                 r"corte\s+suprema|ordinanz\w*|massim\w*|precedent\w*|arrest\w*|giudici\s+di\s+legittimità|"
                 r"sezioni\s+unite|s\.?\s?u\.)")
_RULING_CLAUSE_RE = re.compile(
    r"[,;]?\s*\(?\s*(?:come|così\s+come|secondo\s+quanto|per\s+quanto)\s+(?:\w+\s+){0,2}?"
    r"(?:confermat|affermat|chiarit|ribadit|precisat|stabilit|riconosciut|statuit|osservat|evidenziat|sottolineat|"
    r"rilevat|espress|insegnat|indicat|ritenut|sostenut|enunciat)\w*\s+(?:anche\s+)?(?:\w+\s+){0,2}?"
    rf"(?:da|dalla|dalle|dal|dai|dagli|nella|nelle|nel|in)\s+(?:\w+\s+){{0,3}}?{_RULING_WORDS}"
    r"(?:\s+(?:citat|richiamat|menzionat|sopra\s+citat|indicat)\w*)?[^,.;:()]*\)?"
    rf"|^\s*(?:secondo|per|come\s+(?:afferma|chiarisce|insegna|ricorda))\s+(?:\w+\s+){{0,3}}?{_RULING_WORDS}"
    r"(?:\s+(?:citat|richiamat)\w*)?[^,.;:]*,\s*"
    r"|[,;]?\s*\(?\s*(?:in\s+(?:tal|questo|senso\s+conforme)\s+senso|cfr\.?|si\s+veda|v\.)\s*\)?\s*(?=[,.;:]|$)"
    # 79.19.40.35 (part 8b): the clause left with nothing after it once its citation went («…, come affermato da.»)
    r"|[,;]?\s*(?:come|così\s+come)\s+(?:\w+\s+){0,2}?(?:confermat|affermat|chiarit|ribadit|precisat|stabilit|"
    r"riconosciut|statuit|ritenut|sostenut|enunciat)\w*(?:\s+(?:anche\s+)?(?:da|dalla|dalle|dal|dai|dagli|nella|"
    r"nelle|nel|in))?\s*(?=[.;:]?\s*$)",
    re.IGNORECASE)
# one ruling (never «la giurisprudenza», a body of case law: the sentence stands without the estremi, as before)
_ONE_RULING_WORDS = (r"(?:pronunc\w*|sentenz\w*|cassazion\w*|suprema\s+corte|corte\s+di\s+cassazione|corte\s+suprema|"
                     r"ordinanz\w*|massim\w*|precedent\w*|arrest\w*|sezioni\s+unite|s\.?\s?u\.|"
                     r"corte\s+costituzional\w*|consiglio\s+di\s+stato|adunanza\s+plenari\w*)")     # .26 (1c)
_RULING_LEAN_RE = re.compile(
    rf"\b(?:la|le|il|i|lo|gli|una|un|tale|tali|questa|queste|questo|detta|dette|citat\w+|richiamat\w+|medesim\w+|"
    rf"stess\w+)\s+(?:\w+\s+)?{_ONE_RULING_WORDS}|\b(?:la|le)\s+corte\s+(?:ha|hanno)\b|"
    rf"^\s*(?:\w+\s+){{0,2}}?{_ONE_RULING_WORDS}\s+(?:ha|hanno|afferma|affermano|chiarisce|ribadisce|precisa|"
    r"stabilisce|riconosce|ritiene|insegna)\b",
    re.IGNORECASE)


# 79.19.40.15 (item 3): a citation stripped inside a heading or a bracket takes its connective with it -- «(art. 2043
# c.c. e Cass. n. 1/2020)» is «(art. 2043 c.c.)», never «(art. 2043 c.c. e:»; the bracket the citation's match took
# (_RULING_RE reads an opening or a closing one with it) is given back when its other half stays
RULING_GONE = "\x01"
_CONNECTIVE = r"(?:,|;|\be\b|\bed\b|\bnonch[ée]\b|\boppure\b|\bo\b|\bnonch[eé]\s+anche\b)"
_CONNECTIVE_BEFORE_RE = re.compile(rf"(?:\s*{_CONNECTIVE})+\s*$", re.IGNORECASE)      # «, nonché» left by an earlier one
_CONNECTIVE_AFTER_RE = re.compile(rf"^(?:\s*{_CONNECTIVE})+\s*", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s|\*\*|(?:\d{1,2}|[IVX]{1,4})[.)]\s+\*\*)")


def heading_line(paragraph: str) -> bool:
    """The paragraph is a heading: «# …», a bold line, a numbered bold title."""
    return bool(_HEADING_RE.match(paragraph or ""))


# 79.19.40.26 (part 1c): the preposition that introduced a stripped citation goes with it («dichiarato illegittimo da Corte
# cost. 118/2025;» -> «dichiarato illegittimo;»)
_PREPOSITION_GONE_RE = re.compile(r"\b(?:(?:da|dalla|dal|dalle|dai|dagli|in|nella|nel|con|secondo|cfr\.?|v\.)\s*"
                                  r"(?:(?:la|il|lo|le|l['’])\s*)?|(?:la|il|lo|le)\s*|l['’]\s*)(?=\(?"     # .27: «la»
                                  + RULING_GONE + ")", re.IGNORECASE)


def relabel(match: str, estremi: str, log: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.27 (part 4b): a citation of a ruling given as a source (its number and year: rulings.cites_ruling)
    written otherwise -- another section, another court's sigla, a party's name -- rewritten with the source's estremi;
    its brackets kept. Logged «rulings_relabelled» {was, now}. The citation as written when it already is the
    estremi."""
    text = match or ""
    lead = re.match(r"^\s*\(?\s*", text).group(0)
    trail = re.search(r"\s*\)?\s*$", text[len(lead):]).group(0)
    core = text[len(lead):len(text) - len(trail)]
    if core.count("(") > core.count(")"):           # «Cassazione (SU …)»: its own bracket closes in trail
        core, trail = core + ")", trail.replace(")", "", 1)
    if _norm(core) == _norm(estremi):
        return text
    if log is not None:
        log.setdefault("rulings_relabelled", []).append({"was": core.strip(), "now": estremi})
    return f"{lead}{estremi}{trail}"


# 79.19.40.27 (part 4c): a bracket a stripped citation leaves with nothing but words that only introduced it («(prima
# Cass. SU …)» -> «(prima )») goes whole
_FILLER_WORDS = frozenset((
    "prima", "poi", "quindi", "successivamente", "da", "ultimo", "già", "anche", "cfr", "v", "vedi", "conforme",
    "conformi", "conf", "contra", "così", "e", "ed", "nonché", "ma", "più", "di", "recente", "recentemente", "tra",
    "le", "altre", "ex", "multis", "in", "senso", "analogo", "conformemente", "sul", "punto", "sempre", "ancora",
    "inoltre", "per", "la", "il", "lo", "oggi", "ora", "sez", "sezione", "sezioni", "unite", "pen", "civ", "n"))
_GONE_BRACKET_RE = re.compile(r"\s*\(([^()]*" + "\x01" + r"[^()]*)\)")
_FILLER_BEFORE_GONE_RE = re.compile(r"(?<![\w.])(?:(?:" + "|".join(sorted(_FILLER_WORDS, key=len, reverse=True))
                                    + r")\.?\s*)+" + "\x01", re.IGNORECASE)


def filler_brackets_out(text: str) -> str:
    """79.19.40.27 (part 4c): each bracket holding a stripped citation (RULING_GONE) and, besides it, only
    _FILLER_WORDS (or nothing) removed whole -- an article cited in it keeps it."""
    def sub(m: "re.Match[str]") -> str:
        inner = m.group(1).replace(RULING_GONE, " ")
        words = [w.lower() for w in re.findall(r"[^\W\d_]+", inner)]
        if all(w in _FILLER_WORDS for w in words) and not re.search(r"\d", inner):
            return ""
        return _FILLER_BEFORE_GONE_RE.sub(RULING_GONE, m.group(0))     # «; prima <gone>» -> «; <gone>»
    return _GONE_BRACKET_RE.sub(sub, text or "")


# 79.19.40.35 (part 8c): a bracket of citations a strip left in halves («(n. 12345/2025)», «(Sez. V; n. …)»)
_BARE_NUMBER_RE = re.compile(r"^(?:n\.?\s*)?\d+\s*/\s*\d{2,4}$", re.IGNORECASE)
_QUALIFIER_ONLY_RE = re.compile(r"^(?:(?:sez(?:ione|ioni)?\.?|pen\.?|civ\.?|lav\.?|trib\.?|un\.?|unite|sent\.?|"
                                r"ord\.?|[IVX]{1,4}|\d{1,2})[\s,]*)+$", re.IGNORECASE)
_ANY_BRACKET_RE = re.compile(r"\(([^()]*)\)")


def ruling_brackets(text: str, rulings: Sequence[str] = (), log: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.35 (part 8c): each bracket of citations («;»-separated) that holds a stripped one (RULING_GONE), or a
    bare number «n. X/YYYY» beside a full citation, rebuilt -- the stripped ones out, with a section or a filler word left of them; a bare
    number that is a handed ruling's (rulings.cites_ruling) given its full estremi (logged rulings_relabelled); a bare
    number no handed ruling has out (logged rulings_stripped); the items kept joined by «; »; the bracket out when none
    is left. A bracket with neither is untouched."""
    from .rulings import cites_ruling

    def sub(m: "re.Match[str]") -> str:
        items = [x.strip() for x in m.group(1).split(";")]
        if not any(RULING_GONE in x for x in items) and not (
                any(_BARE_NUMBER_RE.match(x) for x in items) and any(_RULING_RE.search(x) for x in items)):
            return m.group(0)       # a bare number alone may be a law's: only beside a citation or a stripped one
        kept: List[str] = []
        for item in items:
            if RULING_GONE in item:
                rest = item.replace(RULING_GONE, " ").strip(" ,")
                if not rest or _QUALIFIER_ONLY_RE.match(rest) or all(
                        w.lower() in _FILLER_WORDS for w in re.findall(r"[^\W\d_]+", rest)):
                    continue
                kept.append(item)       # an article or a word of its own beside it: connective_out reads it
            elif _BARE_NUMBER_RE.match(item):
                hit = next((e for e in rulings or () if cites_ruling(item, e)), "")
                if hit:
                    if log is not None:
                        log.setdefault("rulings_relabelled", []).append({"was": item, "now": hit})
                    kept.append(hit)
                elif log is not None:
                    log["rulings_stripped"].append(item)
            elif not item or _QUALIFIER_ONLY_RE.match(item):
                continue
            else:
                kept.append(item)
        return f"({'; '.join(kept)})" if kept else ""
    return _ANY_BRACKET_RE.sub(sub, text or "")


def gone_ruling(match: str) -> str:
    """What a stripped citation leaves: RULING_GONE, with the bracket it took when it took only one of a pair."""
    text = match or ""
    opened, closed = text.count("("), text.count(")")      # 79.19.40.27: «Cassazione (SU …)» took a pair
    if opened > closed:
        return "(" + RULING_GONE
    if closed > opened:
        return RULING_GONE + ")"
    return RULING_GONE


def connective_out(text: str, heading: bool = False) -> str:
    """Each RULING_GONE out of the text -- in a heading or inside a bracket with the connective that joined it to what
    stays («e», «ed», «nonché», «o», «oppure», a comma, a semicolon): the one before it, else the one after it.
    Elsewhere the mark alone goes (as before)."""
    out = text or ""
    while RULING_GONE in out:
        i = out.index(RULING_GONE)
        before, after = out[:i], out[i + len(RULING_GONE):]
        if heading or before.count("(") > before.count(")") or before.count("[") > before.count("]"):
            m = _CONNECTIVE_BEFORE_RE.search(before)
            if m and m.start() > 0 and not before[:m.start()].rstrip().endswith(("(", "[")):
                before = before[:m.start()]
            else:
                after = _CONNECTIVE_AFTER_RE.sub("", after, count=1)
        join = " " if before and after and not before.endswith((" ", "(", "[")) \
            and not after.startswith((" ", ")", "]", ",", ".", ":", ";")) else ""
        out = before + join + after
    out = re.sub(r"([(\[])\s+", r"\1", out)
    return re.sub(r"\s+([)\]])", r"\1", out)


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
UNBOUNDED_JOINED = "parole unite"
UNBOUNDED_MIDDLE = "rimozione dentro un inciso"


def unbounded(before: str, after: str, rulings: Sequence[str] = ()) -> str:
    """79.19.40.35 (part 8b): why the removal that made after from before is not a whole clause -- "" when it is. A
    word of after that before does not hold (nor a handed ruling's estremi, which a relabel writes) is two words joined
    (UNBOUNDED_JOINED); a run of words taken out with a word of before on both sides, opening and closing on no
    punctuation or bracket, the sentence's edge on neither side (UNBOUNDED_MIDDLE: «La Corte di <citazione> ha confermato» -> «La Corte di ha
    confermato», a sentence with no subject). The caller drops the whole sentence then."""
    was = _TOKEN_RE.findall(before or "")
    now = _TOKEN_RE.findall(after or "")
    known = {w.lower() for w in was} | {w.lower() for e in rulings or () for w in _TOKEN_RE.findall(e)}
    if any(w[0].isalnum() and w.lower() not in known for w in now if w):
        return UNBOUNDED_JOINED
    words = lambda xs: [x.lower() for x in xs]          # noqa: E731
    import difflib
    ops = difflib.SequenceMatcher(None, words(was), words(now), autojunk=False).get_opcodes()
    punct = lambda t: not t[0].isalnum()                 # noqa: E731
    for op, i1, i2, j1, j2 in ops:
        if op not in ("delete", "replace") or i1 == i2:
            continue
        if op == "replace" and any(not punct(t) for t in now[j1:j2]):
            continue                                    # a relabel (the estremi rewritten): no removal
        run = was[i1:i2]
        left = i1 == 0 or punct(was[i1 - 1]) or punct(run[0])
        right = i2 == len(was) or punct(was[i2]) or punct(run[-1])
        if not (left or right):
            return UNBOUNDED_MIDDLE
    return ""


# 79.19.40.36 (3e): a sentence a removal left opening on its verb -- «<Cass. …> ha chiarito che …» -> «Ha chiarito che
# …»: the subject went with the citation. A finite verb opening what is left (an auxiliary and a participle, or a verb
# a court's holding is reported with, third person) where the sentence did not open on it.
_VERB_OPENING_RE = re.compile(
    r"^\W*(?:(?:ha|hanno|aveva|avevano|avrebbe|avrebbero)\s+(?:\w+\s+){0,2}?\w+(?:at|it|ut|ss|st|tt|rt|ns|lt|nt)[oaie]\b"
    r"|(?:afferma|affermano|ritiene|ritengono|precisa|precisano|chiarisce|chiariscono|stabilisce|stabiliscono|"
    r"osserva|osservano|evidenzia|evidenziano|sottolinea|sottolineano|ribadisce|ribadiscono|conferma|confermano|"
    r"statuisce|statuiscono|rileva|rilevano|riconosce|riconoscono|esclude|escludono|sostiene|sostengono|"
    r"richiede|richiedono|ammette|ammettono|nega|negano|specifica|specificano|individua|individuano|qualifica|"
    r"qualificano|considera|considerano|ritenne|affermò|chiarì|stabilì|precisò|escluse|riconobbe)\b)", re.IGNORECASE)
SUBJECT_GONE = "soggetto rimosso"


def subject_gone(before: str, after: str) -> bool:
    """79.19.40.36 (3e): the removal that made after from before took the sentence's opening words and what is left
    opens on a finite verb (_VERB_OPENING_RE) -- the sentence lost its subject; the caller drops it."""
    b = _LIST_MARK_RE.sub("", before or "", count=1).lstrip(" *_")
    a = _LIST_MARK_RE.sub("", after or "", count=1).lstrip(" *_")
    first = lambda t: (re.findall(r"\w+", t) or [""])[0].lower()       # noqa: E731
    return bool(a) and first(a) != first(b) and bool(_VERB_OPENING_RE.match(a)) and not _VERB_OPENING_RE.match(b)


def ruling_clause_out(sentence: str) -> str:
    """79.19.40.14 (item 4b, c): the sentence a stripped citation left, without the clause that pointed to the ruling
    (_RULING_CLAUSE_RE); "" when what is left still leans on a ruling (_RULING_LEAN_RE) or holds no content of its own --
    the whole sentence goes."""
    from .rulings import content_stems
    out = _RULING_CLAUSE_RE.sub("", sentence or "")
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    out = re.sub(r"^[,;:]\s*", "", out)
    if not content_stems(out) or _RULING_LEAN_RE.search(out) or _ONLY_BRACKET_RE.match(out):     # .27 (4c)
        return ""
    if out and out[0].islower() and sentence.lstrip()[:1].isupper():
        out = out[0].upper() + out[1:]
    return out


GONE_POINT = "\x00"            # a numbered point removed whole (checks -> tidy_lists, never printed)
GONE_BULLET = "\x02"           # 79.19.40.27 (part 4c): a bulleted point removed whole (tidy_lists: a list with none left)
# 79.19.40.27 (part 4c): what is left is a bracket alone («(reato tentato).») -- an aside of what was removed
_ONLY_BRACKET_RE = re.compile(r"^\s*(?:[-*•]\s+)?\([^()]*\)\s*[.;:,]?\s*$")
# 79.19.40.16 (item 5c): a point left with only a bracket after its citation went («-(buona fede e correttezza).») is
# as empty -- removed whole
_EMPTY_POINT_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*(?:\*\*[^*\n]{0,120}\*\*|[^.;()\n]{0,80}:)?\s*:?\s*"
                             r"(?:\([^()\n]{0,200}\)\s*[.;,:]?)?\s*$")
_NUMBERED_RE = re.compile(r"^(\s*)(\d{1,2})([.)])(\s+)")
# 79.19.40.36 (3e): a list item with nothing but an article's abbreviations left («- Art.», «- artt. co.», «1. Art.:»)
_HOLLOW_POINT_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*(?:\*\*)?\s*(?:(?:artt?|articol[oi]|co|comma|n|lett|"
                              r"c\.\s?p\.\s?p|c\.\s?p\.\s?c|c\.\s?p|c\.\s?c)\.?[\s,]*)*(?:\*\*)?\s*[.;,:]?\s*$",
                              re.IGNORECASE)


def tidy_lists(paragraphs: Sequence[str], touched: Sequence[bool], log: Dict[str, Any], removed: bool = False
               ) -> List[str]:
    """79.19.40.14 (item 4b): after the removals -- a list point a removal left with no content (its marker, or its
    marker and a heading) dropped (log «empty_point_removed»); then each run of numbered points (the same delimiter,
    only blank lines between) with a gap renumbered from its first number (log «renumbered» {was, now}). touched: the
    paragraphs a removal changed; the writer's own numbering is renumbered only where a point was removed."""
    kept: List[str] = []
    gone = False
    for p, t in zip(paragraphs, touched):
        if p.startswith(GONE_POINT):
            kept.append(p)
            gone = True
            continue
        if p.strip() and ((t and _EMPTY_POINT_RE.match(p)) or _HOLLOW_POINT_RE.match(p)):     # .36 (3e): «- Art.»
            log["empty_point_removed"].append(p.strip()[:200])
            gone = True
            m = _NUMBERED_RE.match(p + " ")
            if m:                       # its place kept for the renumbering
                kept.append(f"{GONE_POINT}{m.group(2)}{m.group(3)} ")
            elif _BULLET_RE.match(p):   # 79.19.40.27 (part 4c)
                kept.append(GONE_BULLET)
            continue
        kept.append(p)
    kept = headless_lists_out(kept, log)            # 79.19.40.27 (part 4c)
    if not gone and not removed and not any(touched):
        return kept
    out = list(kept)
    run: List[int] = []

    def close() -> None:
        real = [i for i in run if not out[i].startswith(GONE_POINT)]
        if not real or len(run) < 2:
            return
        first = int(_NUMBERED_RE.match(out[run[0]].lstrip(GONE_POINT)).group(2))
        nums = [int(_NUMBERED_RE.match(out[i]).group(2)) for i in real]
        want = list(range(first, first + len(real)))
        every = [int(_NUMBERED_RE.match(out[i].lstrip(GONE_POINT)).group(2)) for i in run]
        if nums != want and all(b > a for a, b in zip(every, every[1:])):
            for i, n in zip(real, want):
                m = _NUMBERED_RE.match(out[i])
                out[i] = f"{m.group(1)}{n}{m.group(3)}{m.group(4)}{out[i][m.end():]}"
            log["renumbered"].append({"was": nums, "now": want})
    delim = ""
    for i, p in enumerate(out):
        m = _NUMBERED_RE.match(p.lstrip(GONE_POINT))
        if m and (not run or m.group(3) == delim):
            run.append(i)
            delim = m.group(3)
        elif m:
            close()
            run, delim = [i], m.group(3)
        elif p.strip() and not p.startswith(GONE_BULLET):
            close()
            run, delim = [], ""
    close()
    return [p for p in out if not p.startswith((GONE_POINT, GONE_BULLET))]


def _lead_in(p: str) -> bool:
    """A list's lead-in: a heading line, or a line (no list point) ending with a colon."""
    text = (p or "").strip()
    return bool(text) and not _LIST_MARK_RE.match(text) and (heading_line(text) or text.rstrip("*_ ").endswith(":"))


def headless_lists_out(paragraphs: Sequence[str], log: Dict[str, Any]) -> List[str]:
    """79.19.40.27 (part 4c): a lead-in (_lead_in) every point of whose list a removal took -- the paragraphs after it,
    up to the next lead-in, a section heading or the end, are only removed points (GONE_POINT, GONE_BULLET) and blank
    lines, at least one -- removed with them (log «empty_list_removed»). A lead-in followed by prose stays.
    79.19.40.31 (part 6b): a lead-in that is no heading line («Giurisprudenza:», «Sui danni:») goes too when prose
    follows its removed points -- that prose stands under no colon; a heading line followed by prose stays."""
    out = list(paragraphs)
    for i, p in enumerate(out):
        if not _lead_in(p):
            continue
        gone, j = 0, i + 1
        while j < len(out):
            q = out[j]
            if q.startswith((GONE_POINT, GONE_BULLET)):
                gone += 1
            elif q.strip():
                break
            j += 1
        if gone and (j == len(out) or _lead_in(out[j]) or not heading_line(p)):
            log["empty_list_removed"].append(p.strip()[:200])
            out[i] = GONE_BULLET
    return out


# 79.19.40.14 (item 4a): each removal the writer's checks make, as one log line -- {check, reason, text}
REMOVAL_REASONS = {
    "articles_removed": "articolo non tra i testi dati al redattore: {articles}",
    "rito_removed": "rito che la tabella del capo d'accusa esclude: {rites}",
    "rulings_stripped": "pronuncia non tra quelle date come fonte",
    "rulings_ungrounded": "pronuncia data ({estremi}), ma la frase non ne condivide il passaggio",
    "date_removed": "data che né il caso né il blocco né la data di riferimento contengono: {dates}",
    "terms_removed": "termine senza tabella processuale per la materia: {terms}",
    "bare_marks": "segno «da verificare» rimasto senza frase",
    "ruling_clause_removed": "inciso che rinviava a una pronuncia tolta",
    "ruling_sentence_removed": "frase che si reggeva su una pronuncia tolta",
    "empty_point_removed": "punto d'elenco rimasto vuoto dopo una rimozione",
    "points_answers_removed": "sezione di risposte ai punti da verificare (o a domande non poste)",
    "repetition_removed": "frase di pronuncia ripetuta",
    "letterhead_removed": "riga d'intestazione aggiunta dal redattore (richiedente, data, avvocato)",
    "note_refs_removed": "riferimento alla nota di distinzione ({kind})",          # 79.19.40.24 (item 2)
    "orphan_removed": "frammento rimasto solo dopo una rimozione",                 # 79.19.40.27 (part 4c)
    "empty_list_removed": "titolo di un elenco rimasto senza punti",                # 79.19.40.27 (part 4c)
    "label_only_removed": "punto d'elenco rimasto con la sola etichetta dopo la pronuncia tolta",    # 79.19.40.31 (6b)
    "letter_body_removed": "testo di un punto letterato il cui titolo è stato tolto",              # 79.19.40.31 (6c)
    "claim_removed": "frase che il testo dell'articolo non sostiene (controllo delle affermazioni)",   # .31 (3b)
    "caselaw_removed": "frase sulla giurisprudenza senza una pronuncia data al redattore",           # .33 (part 3)
    "figure_removed": "cifra (pena, riduzione, termine, prescrizione) che il blocco processuale non contiene: {figures}",
    "unbounded_removed": "frase che una rimozione avrebbe lasciato monca ({why})",                  # .35 (part 8b)
    "self_talk_removed": "frase sulle istruzioni del redattore, non sul caso",                      # .44 (part 5a)
}


def removal_entries(log: Dict[str, Any]) -> List[Dict[str, str]]:
    """79.19.40.14 (item 4a): [{check, reason, text}] -- one per removal in the checks' log (REMOVAL_REASONS' keys):
    the text removed (the sentence, the citation, the heading, the date), the check, the reason with its particulars."""
    out: List[Dict[str, str]] = []
    for check, reason in REMOVAL_REASONS.items():
        for e in (log or {}).get(check) or []:
            if isinstance(e, dict):
                fill = {k: ", ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)
                        for k, v in e.items()}
                try:
                    why = reason.format(**fill)
                except (KeyError, IndexError):
                    why = reason.split(":")[0]
                if check in ("date_removed", "figure_removed") and e.get("now"):     # .31 (part 2): the figures only
                    text = ", ".join(str(x) for x in e.get("dates") or e.get("figures") or [])   # the sentence stays
                elif check == "ruling_clause_removed":
                    text = str(e.get("clause") or "")
                else:
                    text = str(e.get("sentence") or e.get("estremi") or e.get("text") or "")
            else:
                why, text = reason.split(":")[0], str(e)
            if e.get("follows") if isinstance(e, dict) else False:
                why = f"{why} (frase che rinviava a quella tolta)"
            out.append({"check": check, "reason": why, "text": text[:300]})
    return out


def log_removals(entries: Sequence[Dict[str, str]], where: str = "writer") -> None:
    """79.19.40.14 (item 4a): one «writer_removal» line per removal (the session's [sid=…] prefix: verbose_logger)."""
    if not entries:
        return
    from .verbose_logger import vlog
    for n, e in enumerate(entries, 1):
        vlog("writer_removal", {"where": where, "n": n, "of": len(entries), **e})


# 79.19.40.12 (J): the marks an article of the other side's section carries (hypothesis_articles); none: not there
OTHER_SIDE_WHYS = ("controparte", "alternativa")


# 79.19.40.12 (F): a matter whose rite and time-limit tables are both empty (out_of_corpus.rite_articles,
# time_limit_blocks) -- the writer is told to state no term and no procedural step (PROCEDURE_NONE_WRITER, under the
# procedural heading in place of the block), the code prints data/opinion_note.json «procedure_unavailable» as the
# procedural section, and the term check removes a sentence that states a term anyway (checks: no_terms, logged
# «terms_removed»; a sentence with no term is left to the instruction)
PROCEDURE_NONE_WRITER = ("Per questa materia il corpus non contiene termini né adempimenti processuali: non indicare "
                         "alcun termine, alcuna scadenza e alcun passo processuale (ricorso, reclamo, appello, istanza, "
                         "opposizione) e non descrivere il rito.")


def procedure_unavailable(state: Optional[Dict[str, Any]]) -> str:
    """79.19.40.12 (F): the case's matter (out_of_corpus.case_matter) when neither its rite table nor its time-limit
    table holds anything; "" otherwise, and with no listed matter."""
    from . import out_of_corpus
    try:
        matter = out_of_corpus.case_matter(state or {})
        if matter and not out_of_corpus.rite_articles(matter) and not out_of_corpus.time_limit_blocks(matter):
            return matter
    except Exception as exc:            # noqa: BLE001 -- no tables read: the procedural block as before
        logger.warning("opinion_writer: the matter's procedural tables could not be read: %s", exc)
    return ""


def procedure_unavailable_line(matter: str) -> str:
    """The line the code prints as the procedural section of such a matter (data «procedure_unavailable»)."""
    if not matter:
        return ""
    from . import opinion_note, out_of_corpus
    name = str((out_of_corpus.data().get("matters") or {}).get(matter) or matter)
    return str(opinion_note.data().get("procedure_unavailable") or "").format(matter=name).strip()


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


# 79.19.40.5 (item 5): row 192 carried from 4747491 (79.19.38.2) as it stands, its rito part
# 79.19.38.2 (row 192): a precluded rito's sentence removed where it opened its paragraph left the paragraph on its
# second sentence, right under the heading, written to follow the one removed («Tuttavia, …», «In tal caso …») -- the
# next sentence kept opens the paragraph: one referring back to the removed sentence goes with it (a «rito_removed»
# entry with «follows»), a connective tying it to it is taken off, its first letter upper-case, the removed sentence's
# list marker before it («next_opens» {was, now} on the entry)
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+")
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


def _unmarked(sentence: str) -> str:
    return sentence.replace(VERIFY_MARK, " ")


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


def without_dates(sentence: str, dates: Sequence[str]) -> str:
    """The sentence with each date (as written) and the words leading to it taken out; "" when what is left is no
    sentence (under four words, or ending on a preposition or an article)."""
    out = sentence
    for d in dates:
        rx = re.compile(_DATE_LEAD + r"\*{0,2}\s*" + re.escape(d) + r"\*{0,2}(?:\s*\([^)]*\))?", re.IGNORECASE)
        out = rx.sub(" ", out, count=1)
    return _rest_of(out)


def _rest_of(out: str) -> str:
    """without_dates' (and 79.19.40.31's without_figures') close: what is left tidied, "" when it is no sentence."""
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


# 79.19.40.31 (part 2): the figures a sentence on penalties, reductions, time limits or limitation periods states --
# durations (a range «da due a sei anni», «tra 3 e 5 anni»; «7 anni e 6 mesi»), fractions («un terzo», «1/3», «metà»)
_FIG_WORDS = {"un": 1, "uno": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7,
              "otto": 8, "nove": 9, "dieci": 10, "undici": 11, "dodici": 12, "tredici": 13, "quattordici": 14,
              "quindici": 15, "sedici": 16, "diciotto": 18, "venti": 20, "ventuno": 21, "ventiquattro": 24,
              "trenta": 30, "quaranta": 40, "quarantacinque": 45, "cinquanta": 50, "sessanta": 60, "settanta": 70,
              "ottanta": 80, "novanta": 90, "cento": 100, "centoventi": 120, "centottanta": 180}
_FIG_Q = r"(\d+|" + "|".join(sorted(_FIG_WORDS, key=len, reverse=True)) + r")"
_FIG_UNIT = r"(ann[oi]|mes[ei]|giorn[oi])"
_FIG_ONE = rf"\b{_FIG_Q}\s+{_FIG_UNIT}\b(?:\s*(?:,|e)\s*{_FIG_Q}\s+{_FIG_UNIT}\b)?(?:\s*(?:,|e)\s*{_FIG_Q}\s+{_FIG_UNIT}\b)?"
_FIG_ONE_RE = re.compile(_FIG_ONE, re.IGNORECASE)
_FIG_RANGE_RE = re.compile(rf"\b(?:da|tra|fra)\s+{_FIG_Q}(?:\s+{_FIG_UNIT})?\s+(?:a|ad|e|fino\s+a)\s+{_FIG_Q}\s+"
                           rf"{_FIG_UNIT}\b", re.IGNORECASE)
_FIG_FRACTIONS = {"metà": (1, 2), "un mezzo": (1, 2), "un terzo": (1, 3), "due terzi": (2, 3), "un quarto": (1, 4),
                  "tre quarti": (3, 4), "un quinto": (1, 5), "un sesto": (1, 6), "un decimo": (1, 10)}
_FIG_FRACTION_RE = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in sorted(_FIG_FRACTIONS, key=len, reverse=True))
                              + r")(?!\w)|(?<![\d/])([1-9])\s*/\s*([2-9]|10)(?![\d/])", re.IGNORECASE)
_FIG_CONTEXT_RE = re.compile(r"\b(?:termin|entro\b|decorr|scad|decaden|prescri|pena\b|pene\b|reclusion|arresto\b|"
                             r"multa|ammenda|riduz|ridott|ridur|diminu|aument|impugn|querela|ricors|opposizion|appell)",
                             re.IGNORECASE)
_TERM_CONTEXT_RE = re.compile(r"\b(?:termin|entro\b|decorr|scad|decaden|prescri)", re.IGNORECASE)
_FIGURE_LEAD = (r"(?:\s*,?\s*\b(?:(?:nel|entro\s+il|il)\s+termine\s+(?:massimo\s+)?di\s+|entro\s+(?:i\s+|il\s+|le\s+|"
                r"gli\s+)?|pari\s+a(?:l(?:la)?)?\s+|fino\s+a(?:l(?:la)?)?\s+|per\s+|(?:de|a)ll[ae]\s+|dell['’]\s*|"
                r"(?:de|a)i\s+|(?:de|a)l\s+|di\s+|in\s+|a\s+))?")
# a time limit's starting point right after the figure («entro N giorni dalla notifica»): the sentence leans on it
_FIGURE_FROM_RE = re.compile(r"\s*(?:dal|dalla|dall['’]|dai|dalle|dagli|a\s+decorrere|decorrent)", re.IGNORECASE)
# a predicate left with no figure after it («La prescrizione è dalla data …», «ammonta a.»): the sentence cannot stand
_FIGURE_GONE_RE = re.compile(r"\b(?:è|sono|sarà|saranno|era|risulta|ammonta|pari)\s*(?:(?:dal|dalla|dall['’]|da|di|del|"
                             r"della|in|a|al|alla)\b|[,.;:]|$)", re.IGNORECASE)
_UNIT_DAYS = {"a": 360, "m": 30, "g": 1}


def _fig_n(q: str) -> int:
    return int(q) if q.isdigit() else _FIG_WORDS.get(q.lower(), 0)


def _fig_days(m: "re.Match[str]", first: int = 1) -> int:
    days = 0
    for i in range(first, first + 6, 2):
        q, unit = m.group(i), m.group(i + 1)
        if q and unit:
            days += _fig_n(q) * _UNIT_DAYS[unit[0].lower()]
    return days


def figures_of(text: str) -> List[Tuple[str, Tuple[Any, ...]]]:
    """79.19.40.31 (part 2): [(the figure as written, its value)] -- a range (days, days), a duration (days,), a
    fraction («f», numerator, denominator); ranges first, a duration inside one not read again."""
    out: List[Tuple[str, Tuple[Any, ...]]] = []
    t = text or ""
    for m in _FIG_RANGE_RE.finditer(t):
        unit = m.group(2) or m.group(4)
        lo = _fig_n(m.group(1)) * _UNIT_DAYS[unit[0].lower()]
        out.append((m.group(0), (lo, _fig_n(m.group(3)) * _UNIT_DAYS[m.group(4)[0].lower()])))
    rest = _FIG_RANGE_RE.sub(lambda m: " " * len(m.group(0)), t)
    out += [(m.group(0), (_fig_days(m),)) for m in _FIG_ONE_RE.finditer(rest)]
    for m in _FIG_FRACTION_RE.finditer(t):
        n, d = (int(m.group(1)), int(m.group(2))) if m.group(1) else _FIG_FRACTIONS[m.group(0).lower()]
        out.append((m.group(0), ("f", n, d)))
    return out


def _fig_values(text: str) -> set:
    """Every value a text's figures hold: a range's two ends, each duration, each fraction (by its ratio)."""
    out: set = set()
    for _, v in figures_of(text):
        if v[0] == "f":
            out.add(("f", round(v[1] / v[2], 4)))
        else:
            out |= {("d", x) for x in v}
    return out


def block_figures(rendered: str) -> List[str]:
    """79.19.40.31 (part 2): the rendered block's lines that hold a figure (figures_of) or a date, in its order."""
    out = []
    for line in (rendered or "").splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if line and (figures_of(line) or _dates(line)):
            out.append(line)
    return list(dict.fromkeys(out))


def figures_context(rendered: str, case: str, dated: str) -> Dict[str, Any]:
    """79.19.40.31 (part 2): what a body figure is read against -- the block's values and the case's (a fact), and the
    dates a sentence on a time limit may hold (the block's, the case's, the given rulings': dated without the
    reference date)."""
    return {"values": _fig_values(rendered) | _fig_values(case), "ctx": date_context(dated)}


def foreign_figures(sentence: str, fig: Dict[str, Any]) -> List[str]:
    """79.19.40.31 (part 2): the figures of a sentence on penalties, reductions, time limits or limitation periods
    (_FIG_CONTEXT_RE) that neither the block nor the case holds, as written; and, in a sentence on a time limit, a date
    neither holds (a time limit dated from the reference date)."""
    plain = sentence.replace(VERIFY_MARK, " ")
    if not _FIG_CONTEXT_RE.search(plain):
        return []
    have = fig.get("values") or set()
    out = []
    for written, v in figures_of(plain):
        vals = {("f", round(v[1] / v[2], 4))} if v[0] == "f" else {("d", x) for x in v}
        if not vals <= have:
            out.append(written)
    if _TERM_CONTEXT_RE.search(plain):
        out += [d for d in invented_dates(plain, fig.get("ctx") or {}) if d not in out]
    return list(dict.fromkeys(out))


def without_figures(sentence: str, figures: Sequence[str]) -> str:
    """79.19.40.31 (part 2): the sentence with each figure (as written) and the words leading to it taken out; ""
    when what is left is no sentence (_rest_of: under four words, or ending on a preposition, an article, «decorre»)."""
    out = sentence
    for f in figures:
        lead = _DATE_LEAD if _dates(f) else _FIGURE_LEAD
        rx = re.compile(lead + r"\*{0,2}\s*" + re.escape(f) + r"\*{0,2}(?:\s*\([^)]*\))?", re.IGNORECASE)
        m = rx.search(out)
        if m and _FIGURE_FROM_RE.match(out[m.end():]):     # «entro N giorni dalla notifica»: the start left, no term
            return ""
        out = rx.sub(" ", out, count=1)
    out = _rest_of(out)
    return "" if out and _FIGURE_GONE_RE.search(re.sub(r"\s+", " ", out)) else out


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


# 79.19.40.31 (part 6b): a list point a stripped ruling left with no content of its own -- «-:», «- * * -: …» (the
# ruling was its label), nothing but marks, or a short label alone («- Sul dolo:»)
_POINT_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])")


def label_left(item: str) -> bool:
    text = (item or "").strip()
    if not _POINT_RE.match(text):
        return False
    plain = re.sub(r"[*_]", "", _POINT_RE.sub("", text, count=1)).strip()
    if not plain.strip(" -:;.,"):
        return True
    if re.match(r"^[-\s]*:", plain):
        return True
    return plain.endswith(":") and len(re.findall(r"\w+", plain)) <= 5


# 79.19.40.31 (part 6c): a lettered point -- «A)» … «H)» opening a paragraph, a heading's marks before it
_LETTER_RE = re.compile(r"^(\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*)([A-H])(\)\s)")
LETTERS = "ABCDEFGH"


def letter_heading(paragraph: str) -> bool:
    """79.19.40.31 (part 6c): a lettered point that is a heading -- a heading line, or a short line (ten words at
    most) not ending as a sentence."""
    text = (paragraph or "").strip()
    return heading_line(text) or (len(re.findall(r"\w+", text)) <= 10 and not text.rstrip(" *_").endswith((".", ";")))


def renumber_letters(paragraphs: Sequence[str], log: Dict[str, Any]) -> List[str]:
    """79.19.40.31 (part 6c): the lettered points left renumbered A), B), … in the text's order; each changed one
    logged «letters_renumbered» {was, now, heading}."""
    out, n = list(paragraphs), 0
    for i, line in enumerate(out):
        m = _LETTER_RE.match(line)
        if not m or n >= len(LETTERS):
            continue
        now = LETTERS[n]
        n += 1
        if now != m.group(2):
            out[i] = f"{m.group(1)}{now}{m.group(3)}{line[m.end():]}"
            log["letters_renumbered"].append({"was": m.group(2), "now": now, "heading": line.strip()[:120]})
    return out


def after_removal(sentence: str) -> str:
    """79.19.40.34 (part 4): the punctuation a removal inside a sentence leaves, on that sentence only -- «;.» and
    «,.» become «.» (after an abbreviation's own full stop, «c.c.,.», the stop it has), a space before a full stop
    goes, a doubled space becomes one (the indentation before the first word kept). Nothing else changes."""
    out = re.sub(r"(?<=\S)[ \t]{2,}", " ", sentence)
    out = re.sub(r"(?<=[^\W\d_]\.)\.(?![.\w])", "", out)       # 79.19.40.35 (part 8a): «c.p..» -> «c.p.»
    out = re.sub(r"(?<=\.)[ \t]*[;,][ \t]*\.(?!\.)", "", out)
    out = re.sub(r"[ \t]*[;,][ \t]*\.(?!\.)", ".", out)
    out = re.sub(r"(?<=\.)[ \t]+\.(?=\s|$|[»\"')\]])", "", out)
    return re.sub(r"(?<=\S)[ \t]+\.(?=\s|$|[»\"')\]])", ".", out)


def tidy_touched(before: str, after: str) -> str:
    """79.19.40.34 (part 4): after a removal outside checks (the distinction note's references), after_removal on each
    sentence of after that before does not hold as it is -- the sentences the removal touched; the rest untouched."""
    if before == after:
        return after
    whole = {x for p in (before or "").split("\n") if p.strip() for x in _sentences(p)}
    lines = []
    for line in (after or "").split("\n"):
        for sentence in (_sentences(line) if line.strip() else []):
            if sentence not in whole:
                tidy = after_removal(sentence)
                if tidy != sentence:
                    line = line.replace(sentence, tidy, 1)
        lines.append(line)
    return "\n".join(lines)


# 79.19.40.44 (part 5a): a sentence about the writer's own instructions -- the sources it was limited to, the norms it
# was told to leave out, the reference date it was given -- never about the case; removed with the other removals
# (an opinion ended with a «Note:» block of them). Each pattern a sentence's own words («bozza»).
SELF_TALK_RE = re.compile(
    r"\b(?:il\s+(?:presente\s+)?parere|la\s+(?:presente\s+)?(?:analisi|risposta))\s+si\s+(?:fonda|basa)\s+"
    r"(?:esclusivamente|unicamente|soltanto|solo)\b"
    r"|\bsono\s+stat[ei]\s+(?:ignorat[ei]|esclus[ei]|tralasciat[ei])\s+(?:le\s+norme|gli\s+articoli|le\s+pronunce)"
    r"|\b(?:norme|articoli|pronunce)\s+(?:segnat[ei]|indicat[ei]|contrassegnat[ei])\s+come\b"
    r"|^(?:[-*•]\s*|\d{1,2}[.)]\s*)?(?:\*\*)?\s*(?:la\s+)?data\s+di\s+riferimento\b"
    r"|\b(?:secondo|come\s+da|in\s+base\s+alle|nel\s+rispetto\s+delle)\s+(?:le\s+)?istruzioni\b"
    r"|\b(?:testi|fonti|norme|pronunce|materiali)\s+(?:fornit[ei]|dat[ei])\s+(?:al\s+redattore|per\s+(?:il|la)\s+"
    r"(?:redazione|stesura))", re.IGNORECASE)


def self_talk(sentence: str) -> bool:
    """79.19.40.44 (part 5a): the sentence speaks of the writer's instructions (SELF_TALK_RE)."""
    return bool(SELF_TALK_RE.search(" ".join(str(sentence or "").split())))


# 79.19.40.68 (C, KEEP_RETRIEVED_CITATIONS, default off): checks' «articles_removed» rule (a sentence citing an article
# outside the writer's material is removed) spares a sentence whose every such article is in this answer's records with
# grade 2 or 3 (state «records», dropped ones too: retrieved and graded); kept, logged «citations_kept» {articles,
# grades, sentence} and the event of the same name. An article never retrieved, or graded below 2, as before. Only the
# opinion's main check (write); the repair's and the other side's checks as before. Off: None, nothing read.
KEEP_CITED_FLAG = "KEEP_RETRIEVED_CITATIONS"


def kept_citations(state: Dict[str, Any]) -> Optional[Dict[Any, Any]]:
    """C: {article key: grade} of the answer's records graded 2 or 3; None with the switch off."""
    if not feature_flags.enabled(KEEP_CITED_FLAG, False):
        return None
    out: Dict[Any, Any] = {}
    for label, rec in ((state or {}).get("records") or {}).items():
        if isinstance(rec, dict) and _grade_of(rec) in (2, 3):
            try:
                out.setdefault(_key(label), _grade_of(rec))
            except Exception:       # noqa: BLE001 -- an unparseable label: not kept
                continue
    return out


def _vlog_kept_citations(kept: Sequence[Dict[str, Any]]) -> None:
    try:
        from .verbose_logger import vlog
        vlog("citations_kept", {"kept": list(kept)})
    except Exception:           # noqa: BLE001
        logger.debug("opinion_writer: citations_kept not logged", exc_info=True)


def cites_protected(text: str, protect: Optional[set]) -> bool:
    """79.19.40.69 (LINE_CHOICE): the text cites one of the lawyer's chosen articles (protect: their keys)."""
    if not protect:
        return False
    from . import citations
    return any(_key(citations.label(r)) in protect for r in citations.article_refs(text or "") if len(r) == 2)


def _last_check(log: Dict[str, Any], sentence: str) -> Dict[str, Any]:
    """79.19.40.69: the removal a check just logged for this sentence, taken back out of its list -- {check, entry}
    (the sentence is kept: the removal is recorded in «chosen_kept» instead)."""
    for key, items in log.items():
        if isinstance(items, list) and items and isinstance(items[-1], dict) and \
                items[-1].get("sentence") in (sentence[:200], sentence.strip()[:200]):
            return {"check": key, "entry": items.pop()}
    return {"check": ""}


def checks(text: str, given: Sequence[str], rendered: str, verified: Optional[Dict[str, Any]], known: str = "",
           dated: str = "", rulings: Sequence[str] = (), passages: Optional[Dict[str, str]] = None,
           rites: Sequence[Dict[str, Any]] = (), offences: Optional[Dict[str, Dict[str, Any]]] = None,
           no_terms: bool = False, figures: Optional[Dict[str, Any]] = None,
           drop: Sequence[str] = (), caselaw: bool = False,
           established: Optional[Dict[str, Any]] = None,
           keep_cited: Optional[Dict[Any, Any]] = None, protect: Optional[set] = None,
           record: Optional[Dict[str, Any]] = None, gentle: bool = False,
           short_marks: bool = False) -> Tuple[str, Dict[str, Any]]:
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
    offence's text does not give marked («pena_flagged»). 79.19.40.12 (F): no_terms -- the matter has no procedural
    table: a sentence stating a term the rendered section does not hold is removed («terms_removed»), not marked.
    79.19.40.73 (C, POST_CHECKS_RECORD): record -- {"cited": the keys an outside citation may have and stay}: the
    decisions of post_checks' table (record-only, mark, remove), each kept or marked sentence in log «post_checks»."""
    from . import citations
    from . import post_checks
    from .rulings import cites_ruling, content_stems, grounded
    # 28 Nov review (row 115): the articles the rendered procedural section names are citable too; a term the case
    # text or a given article states word for word (known) is not marked
    allowed = {_key(x) for x in given} | {_key(citations.label(r)) for r in citations.article_refs(rendered or "")}
    rendered_norm = _norm(rendered)
    known_norm = _norm(known)
    # 79.19.40.74 (7, PROCEDURAL_NOTE): the known texts and the rendered section with number words as digits
    numbers74 = (digits_norm(known), digits_norm(rendered)) if procedural_note() else None
    ctx = date_context(dated or f"{known or ''}\n{rendered or ''}")
    log: Dict[str, Any] = empty_log()
    if record is not None:              # 79.19.40.73 (C, POST_CHECKS_RECORD): what was kept or marked
        log[post_checks.LOG_KEY] = []
    if established is not None:         # 79.19.40.59 (part 3, FACTS_ESTABLISHED): the marks the old test would add
        log["established_tags"] = {"before": 0, "after": 0}
    if rulings:
        log["rulings_cited"] = []
    if caselaw:                         # 79.19.40.33 (part 3): UNSOURCED_CASELAW
        log["caselaw_removed"], log["caselaw_kept"] = [], []
    if short_marks:                     # 79.19.40.83 (4, WRITER_PROMPT_SHORT): the marks the checks would add, kept out
        log[MARKS_WITHHELD_KEY] = []
    facts = proven_facts(verified)
    out_paragraphs: List[str] = []
    touched: List[bool] = []        # 79.19.40.14 (item 4b): the paragraphs a removal changed (tidy_lists)
    removed_any = False
    text = re.sub(rf"(?:{re.escape(VERIFY_MARK)}\s*){{2,}}", VERIFY_MARK + " ", text or "")
    previous = ""                   # v79.19.35.1 (row 138): the last sentence with content of its own, any paragraph
    follows_removal = False         # 79.19.40.27 (part 4c): the paragraph before was removed whole
    after_head = False              # 79.19.40.29 (part 4a): the last line with text was a letterhead line, removed
    letter_cut = letters_gone = False   # 79.19.40.31 (part 6c): a lettered point's heading removed -- its body goes
    judged_no = {_one_line(x) for x in drop or ()}      # 79.19.40.31 (part 3b): CLAIM_CHECK's «no»
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            out_paragraphs.append(paragraph)
            touched.append(False)
            continue
        if letter_cut:                  # 79.19.40.31 (part 6c): up to the next heading or lettered point
            if heading_line(paragraph) or _LETTER_RE.match(paragraph):
                letter_cut = False
            elif protect and cites_protected(paragraph, protect):      # 79.19.40.69 (LINE_CHOICE): kept, recorded
                log.setdefault("chosen_kept", []).append({"sentence": paragraph.strip()[:200],
                                                          "check": "letter_body_removed"})
            elif record is not None:    # 79.19.40.73 (C): record-only
                post_checks.note(log, "letter_body_removed", post_checks.RECORDED, paragraph.strip())
            else:
                log["letter_body_removed"].append({"sentence": paragraph.strip()[:200]})
                removed_any = True
                continue
        if protect and cites_protected(paragraph, protect):   # 79.19.40.69 (LINE_CHOICE): a chosen article's paragraph
            letter_cut = after_head = False                     # is never removed whole -- its sentences checked below
        elif letterhead(paragraph) or (after_head and lone_date(paragraph)):    # 79.19.40.15 (item 5): no letterhead
            log["letterhead_removed"].append({"sentence": paragraph.strip()[:200]})
            removed_any = after_head = True
            continue
        after_head = False
        kept: List[str] = []
        reopen: Optional[str] = None     # row 192: a removed rito sentence opened the paragraph (its list marker)
        reopen_log = "rito_removed"      # the log of the removal that opened it
        carry = ""                  # 79.19.40.14 (item 4b): another removal opened it -- its list marker, carried
        changed = False

        def dropped(sentence: str) -> None:     # the sentence removed: its list marker kept for the next one kept
            nonlocal carry, changed
            if protect and cites_protected(sentence, protect):     # 79.19.40.69 (LINE_CHOICE): kept, recorded
                kept.append(sentence)
                log.setdefault("chosen_kept", []).append({"sentence": sentence[:200],
                                                          **_last_check(log, sentence)})
                return
            changed = True
            mark = _LIST_MARK_RE.match(sentence)
            if not kept and mark and reopen is None and not carry:
                carry = mark.group(0)
        sents = _sentences(paragraph)
        for at, sentence in enumerate(sents):
            mark_it: List[str] = []     # 79.19.40.73 (C, POST_CHECKS_RECORD): the checks that mark this sentence
            # v79.19.35.1 (row 138): a citation standing alone on its line («- Cass. …;», «(Cass. …).») belongs to the
            # sentence before it -- grounded on that sentence's content
            alone = not content_stems(_RULING_RE.sub(" ", sentence))
            prior, previous = previous, (previous if alone else sentence)
            if sentence.strip() == VERIFY_MARK:         # v79.19.30: a mark whose sentence is gone
                log["bare_marks"].append(paragraph[:200])
                changed = True
                continue
            if self_talk(sentence):     # 79.19.40.44 (part 5a): about the writer's instructions, not the case
                log["self_talk_removed"].append({"sentence": sentence[:200]})
                dropped(sentence)
                continue
            if judged_no and _one_line(sentence) in judged_no and record is not None:     # 79.19.40.73 (C): recorded
                post_checks.note(log, "claim_removed", post_checks.RECORDED, sentence)
            elif judged_no and _one_line(sentence) in judged_no:     # 79.19.40.31 (part 3b): its text does not hold it
                log["claim_removed"].append({"sentence": sentence[:200]})
                dropped(sentence)
                continue
            refs = citations.article_refs(sentence)
            outside = [citations.label(r) for r in refs if _key(citations.label(r)) not in allowed]
            if outside and keep_cited and all(_key(x) in keep_cited for x in outside):
                # 79.19.40.68 (C, KEEP_RETRIEVED_CITATIONS): every article outside the material is one this answer
                # retrieved and graded 2 or 3 -- the sentence stays, logged
                log.setdefault("citations_kept", []).append({
                    "articles": list(dict.fromkeys(outside)),
                    "grades": [keep_cited[_key(x)] for x in dict.fromkeys(outside)], "sentence": sentence[:200]})
                outside = []
            if outside and record is not None and all(_key(x) in record["cited"] for x in outside):
                # 79.19.40.73 (C): every article outside the material graded, retrieved or chosen -- recorded
                post_checks.note(log, "articles_removed", post_checks.RECORDED, sentence,
                                 articles=list(dict.fromkeys(outside)))
                outside = []
            if outside and gentle:      # 79.19.40.80 (4b, POST_CHECKS_GENTLE): the sentence kept, «[da verificare]»
                log["articles_removed"].append({"articles": list(dict.fromkeys(outside)), "sentence": sentence[:200],
                                                "gentle": post_gentle.KEPT})
                mark_it.append("articles_removed")
                outside = []
            if outside:
                log["articles_removed"].append({"articles": list(dict.fromkeys(outside)), "sentence": sentence[:200]})
                dropped(sentence)
                continue
            offered = offers_precluded(sentence, rites) if rites else []
            if offered and protect and cites_protected(sentence, protect):     # 79.19.40.69: kept, recorded
                log.setdefault("chosen_kept", []).append({"sentence": sentence[:200], "check": "rito_removed",
                                                          "rites": offered})
                offered = []
            if offered and record is not None:      # 79.19.40.73 (C): marked, not removed
                post_checks.note(log, "rito_removed", post_checks.MARKED, sentence, rites=offered)
                mark_it.append("rito_removed")
                offered = []
            if offered:                 # v79.19.37 (A): a rito the table precludes is never proposed
                changed = True
                log["rito_removed"].append({"rites": offered, "sentence": sentence[:200]})
                if not kept:            # row 192: it opened its paragraph -- the next sentence kept opens it
                    mark = _LIST_MARK_RE.match(sentence)
                    reopen, reopen_log = reopen or (mark.group(0) if mark else ""), "rito_removed"
                continue
            stripped = sentence
            inner = False               # 79.19.40.34 (part 4): a removal inside this sentence (its punctuation tidied)
            n_stripped = len(log["rulings_stripped"]) + len(log["rulings_ungrounded"])

            def ruling(m: "re.Match[str]") -> str:
                hit = next((e for e in rulings or () if cites_ruling(m.group(0), e)), "")
                claim = (f"{prior} " if alone else "") + sentence.replace(m.group(0), " ")     # v79.19.35.1
                if hit and (passages or {}).get(hit) and not grounded(claim, passages[hit]):
                    log["rulings_ungrounded"].append({"estremi": hit, "sentence": sentence[:200]})   # row 138
                    if gentle:                          # 79.19.40.80 (4a): marked, its bracket or sentence after
                        return post_gentle.mark(m.group(0))
                    return gone_ruling(m.group(0))      # 79.19.40.35 (part 8b): "" joined the words around it
                if hit:                     # v79.19.33: a ruling given as a source stays
                    return relabel(m.group(0), hit, log)        # 79.19.40.27 (4b): as the source names it
                log["rulings_stripped"].append(m.group(0).strip())
                if gentle:                              # 79.19.40.80 (4a): marked, its bracket or sentence after
                    return post_gentle.mark(m.group(0))
                # 79.19.40.35 (part 8b): the sentence's own full stop, when the citation's number took it, given back
                # (after a word only: a label's «:» or a bracket's opening is no sentence of its own)
                stop = "." if m.group(0).rstrip().endswith(".") and not sentence[m.end():].strip() and re.search(
                    r"\w$", sentence[:m.start()].rstrip()) else ""
                return gone_ruling(m.group(0)) + stop
            stripped = _RULING_RE.sub(ruling, stripped)
            if gentle and post_gentle.GONE in stripped:     # 79.19.40.80 (4a, POST_CHECKS_GENTLE): no hole left
                soft = post_gentle.gone_out(stripped)
                changed = inner = True
                if soft is None:
                    log["ruling_sentence_removed"].append({"sentence": sentence[:200], "now": "", "gentle": True})
                    dropped(sentence)
                    continue
                stripped = soft
                n_stripped = len(log["rulings_stripped"]) + len(log["rulings_ungrounded"])
            stripped = _PREPOSITION_GONE_RE.sub("", stripped)     # 79.19.40.26 (1c): «da Corte cost. …» -- «da» too
            stripped = filler_brackets_out(stripped)                # 79.19.40.27 (4c): «(prima )» never left
            stripped = ruling_brackets(stripped, rulings, log)      # 79.19.40.35 (8c): no half citation left
            if RULING_GONE in stripped:     # 79.19.40.15 (item 3): in a heading or a bracket, its connective with it
                stripped = connective_out(stripped, heading_line(paragraph))
            for e in rulings or ():
                if cites_ruling(stripped, e) and e not in log["rulings_cited"]:
                    log["rulings_cited"].append(e)
            stripped = re.sub(r"\(\s*\)", "", stripped)
            stripped = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", stripped)).strip()
            if len(log["rulings_stripped"]) + len(log["rulings_ungrounded"]) > n_stripped:
                # 79.19.40.14 (item 4b, c): a citation stripped -- its clause with it, or the sentence leaning on it
                changed = inner = True
                if label_left(stripped):    # 79.19.40.31 (part 6b): «-:», «- * * -: …», «- Sul dolo:» -- the point goes
                    log["label_only_removed"].append({"sentence": sentence[:200], "now": stripped[:200]})
                    dropped(sentence)
                    continue
                mark = _LIST_MARK_RE.match(stripped)
                body = stripped[mark.end():] if mark else stripped
                clean = ruling_clause_out(body)
                if record is not None:  # 79.19.40.73 (C): the clause or sentence leaning on it stays, marked
                    would = "ruling_sentence_removed" if not clean else "ruling_clause_removed" if clean != body else ""
                    if not would and (unbounded(sentence, stripped, rulings) or subject_gone(sentence, stripped)):
                        would = "unbounded_removed"
                    if would:
                        post_checks.note(log, would, post_checks.MARKED, sentence, now=stripped[:200])
                        mark_it.append(would)
                    clean = body
                if not clean:
                    log["ruling_sentence_removed"].append({"sentence": sentence[:200], "now": body[:200]})
                    dropped(sentence)
                    continue
                if clean != body:
                    log["ruling_clause_removed"].append({"clause": _clause_diff(body, clean), "sentence": sentence[:200],
                                                         "now": clean[:200]})
                stripped = (mark.group(0) if mark else "") + clean
                why = "" if record is not None else unbounded(sentence, stripped, rulings) or (
                    SUBJECT_GONE if subject_gone(sentence, stripped) else "")   # 79.19.40.36 (3e): nor one with no subject
                if why:                     # 79.19.40.35 (part 8b): never a half sentence, never words joined
                    log["unbounded_removed"].append({"sentence": sentence[:200], "now": stripped[:200], "why": why})
                    dropped(sentence)
                    continue
                first = (_LIST_MARK_RE.sub("", sentence, count=1).lstrip() or " ")[0]
                if first.isupper() and clean[:1].islower():     # .35 (8b): an opening clause gone, the capital kept
                    stripped = (mark.group(0) if mark else "") + clean[0].upper() + clean[1:]
            if caselaw and reports_caselaw(stripped):     # 79.19.40.33 (part 3): what the courts say, with its source
                after = sents[at + 1] if at + 1 < len(sents) else ""
                named = any(cites_ruling(stripped, e) for e in rulings or ()) or (
                    after.lstrip().startswith("(") and not content_stems(_RULING_RE.sub(" ", after))
                    and any(cites_ruling(after, e) for e in rulings or ()))
                if named:
                    log["caselaw_kept"].append({"sentence": stripped[:200]})
                elif record is not None:    # 79.19.40.73 (C): marked, not removed
                    would = "ruling_sentence_removed" if len(log["rulings_stripped"]) + \
                        len(log["rulings_ungrounded"]) > n_stripped else "caselaw_removed"
                    if would not in mark_it:
                        post_checks.note(log, would, post_checks.MARKED, sentence, caselaw=True)
                        mark_it.append(would)
                elif len(log["rulings_stripped"]) + len(log["rulings_ungrounded"]) > n_stripped:
                    # a ruling not handed over named in it: the existing check's removal, logged once, there
                    log["ruling_sentence_removed"].append({"sentence": sentence[:200], "now": stripped[:200],
                                                           "caselaw": True})
                    dropped(sentence)
                    continue
                else:
                    log["caselaw_removed"].append({"sentence": sentence[:200], "why": CASELAW_WHY})
                    dropped(sentence)
                    continue
            # v79.19.31: a date neither the case nor the block nor the reference date has is removed -- the sentence
            # rewritten without it, or dropped (without_dates) -- and counted; the writer's instruction stays
            invented = invented_dates(stripped, ctx)
            if invented and record is not None:     # 79.19.40.73 (C): what is still unknown marked, never cut
                post_checks.note(log, "date_removed", post_checks.MARKED, stripped, dates=list(dict.fromkeys(invented)))
                mark_it.append("date_removed")
                invented = []
            if invented:
                now = without_dates(stripped, list(dict.fromkeys(invented)))
                log["date_removed"].append({"dates": list(dict.fromkeys(invented)), "sentence": stripped[:200],
                                            "now": now[:200]})
                changed = True
                if not now:
                    dropped(stripped)
                    continue
                stripped, inner = now, True
            gone = foreign_figures(stripped, figures) if figures is not None else []
            if gone and record is not None:         # 79.19.40.73 (C): marked, never cut
                post_checks.note(log, "figure_removed", post_checks.MARKED, stripped, figures=gone)
                mark_it.append("figure_removed")
                gone = []
            if gone:                    # 79.19.40.31 (part 2, BODY_FIGURES_FROM_BLOCK): a figure the block lacks
                now = without_figures(stripped, gone)
                log["figure_removed"].append({"figures": gone, "sentence": stripped[:200], "now": now[:200]})
                changed = True
                if not now:
                    dropped(stripped)
                    continue
                stripped, inner = now, True
            terms = [m.group(0) for m in _TERM_RE.finditer(stripped)]
            missing = [t for t in terms if not _dates(t) and not _term_present(t, rendered_norm)
                       and _norm(t) not in known_norm]
            if missing and numbers74 is not None:       # 79.19.40.74 (7): digits and words are one number
                as_number = [t for t in missing if term_known_as_number(t, *numbers74)]
                if as_number:
                    log.setdefault("terms_known_as_number", []).append({"terms": as_number,
                                                                        "sentence": stripped[:200]})
                missing = [t for t in missing if t not in as_number]
            # v79.19.10 (item 1): each term absent from the rendered section that the known text let through, logged
            let_through = [t for t in terms if not _term_present(t, rendered_norm) and _norm(t) in known_norm]
            if let_through:
                log["terms_unmarked_by_known"].append({"terms": list(dict.fromkeys(let_through)),
                                                       "sentence": stripped[:200]})
            if missing and no_terms and record is not None:     # 79.19.40.73 (C): marked, not removed
                post_checks.note(log, "terms_removed", post_checks.MARKED, stripped,
                                 terms=list(dict.fromkeys(missing)))
                mark_it.append("terms_removed")
                missing = []
            if missing and no_terms:   # 79.19.40.12 (F): no table to take a term from -- the sentence goes
                log["terms_removed"].append({"terms": list(dict.fromkeys(missing)), "sentence": stripped[:200]})
                dropped(stripped)
                continue
            counting = established is not None and not stripped.endswith(VERIFY_MARK)    # 79.19.40.59 (part 3)
            if counting:
                from .facts_established import figure_known
                would = bool(missing) or bool(figure_issues(stripped, offences) if offences else [])
                missing = [t for t in missing if not figure_known(t, established)]
                log["established_tags"]["before"] += int(would)
            if missing and not stripped.endswith(VERIFY_MARK):
                log["terms_flagged"].append({"terms": list(dict.fromkeys(missing)), "sentence": stripped[:200]})
                if short_marks:         # 79.19.40.83 (4): recorded, nothing added to the text
                    withhold(log, "terms_flagged", stripped)
                else:
                    stripped = f"{stripped} {VERIFY_MARK}"
            issues = figure_issues(stripped, offences) if offences else []
            if issues and established is not None:      # 79.19.40.59 (part 3): a pena every figure of which is known
                from .facts_established import figure_known, issue_given
                issues = [] if figure_known(_unmarked(stripped), established) else issues
                # 79.19.40.60 (repair): a figure the handed article's own text gives, by value, is not tagged
                issues = [i for i in issues if not issue_given(i, established)]
            if counting and (missing or issues):
                log["established_tags"]["after"] += 1
            if issues:                  # v79.19.37 (A): a pena or a prescription the article does not give
                log["pena_flagged"].append({"issues": issues, "sentence": stripped[:200]})
                if short_marks and not stripped.endswith(VERIFY_MARK):     # 79.19.40.83 (4): recorded only
                    withhold(log, "pena_flagged", stripped)
                elif not stripped.endswith(VERIFY_MARK):
                    stripped = f"{stripped} {VERIFY_MARK}"
            if facts and _UNPROVEN_RE.search(stripped):
                mine = _stems(stripped)
                for f in facts:
                    theirs = _stems(f["fact"])
                    if theirs and len(mine & theirs) >= max(2, min(3, len(theirs) // 2)):     # the fact restated
                        log["facts_contested"].append({**f, "sentence": stripped[:200]})
            if reopen is not None:      # row 192: the paragraph's first sentence now
                opened = paragraph_opening(stripped, reopen)
                last = log[reopen_log][-1]          # the removal that opened it
                if not opened:
                    log[reopen_log].append({**{k: last[k] for k in ("rites", "articles", "said") if k in last},
                                            "sentence": stripped[:200], "follows": True})
                    continue
                if opened != stripped:
                    last["next_opens"] = {"was": stripped[:200], "now": opened[:200]}
                stripped, reopen = opened, None
            if not kept and (changed or follows_removal) and _ONLY_BRACKET_RE.match(stripped):     # .27 (4c)
                log["orphan_removed"].append({"sentence": stripped[:200]})
                dropped(stripped)
                continue
            if inner:                   # 79.19.40.34 (part 4): the sentence a removal touched, and it only
                stripped = after_removal(stripped)
            if mark_it and short_marks:         # 79.19.40.83 (4): only an article or a ruling outside the material
                for why in [w for w in mark_it if w not in SHORT_MARKS]:
                    withhold(log, why, stripped)
                mark_it = [w for w in mark_it if w in SHORT_MARKS]
            if mark_it and not stripped.endswith(VERIFY_MARK):     # 79.19.40.73 (C): the marked sentence, kept
                stripped = f"{stripped} {VERIFY_MARK}"
            if carry and not kept:      # 79.19.40.14 (item 4b): the point keeps its marker, never a half line
                stripped = carry + (stripped[_LIST_MARK_RE.match(stripped).end():] if _LIST_MARK_RE.match(stripped)
                                    else stripped.lstrip())
                carry = ""
            kept.append(stripped)
        if kept and marks_and_bracket(" ".join(kept)):     # 79.19.40.29 (part 4b): left with marks and a bracket only
            log["bare_marks"].append(" ".join(kept)[:200])
            kept, changed = [], True
        if kept:
            out_paragraphs.append(" ".join(kept))
            touched.append(changed)
        elif changed and _NUMBERED_RE.match(paragraph):     # a numbered point gone whole: its place, for tidy_lists
            m = _NUMBERED_RE.match(paragraph)
            out_paragraphs.append(f"{GONE_POINT}{m.group(2)}{m.group(3)} ")
            touched.append(True)
        elif changed and _BULLET_RE.match(paragraph):       # 79.19.40.27 (part 4c): a bulleted point gone whole
            out_paragraphs.append(GONE_BULLET)
            touched.append(True)
        if not kept and changed and _LETTER_RE.match(paragraph):         # 79.19.40.31 (part 6c)
            letters_gone = True
            letter_cut = letter_heading(paragraph)
        removed_any = removed_any or changed
        follows_removal = changed and not kept
    if letters_gone:                    # 79.19.40.31 (part 6c): the letters left, A) B) … in order
        out_paragraphs = renumber_letters(out_paragraphs, log)
    out_paragraphs = renumber_sections(out_paragraphs, log)       # 79.19.40.15 (item 5): unique, in order
    if not removed_any and not any(p.strip() and _HOLLOW_POINT_RE.match(p) for p in out_paragraphs):
        return "\n".join(out_paragraphs).strip(), log      # 79.19.40.36 (3e): a hollow item («- Art.») goes even so
    out_paragraphs = tidy_lists(out_paragraphs, touched, log, True)       # 79.19.40.14 (item 4b)
    if log["empty_list_removed"]:           # 79.19.40.27 (part 4c): a section heading may have gone with its list
        out_paragraphs = renumber_sections(out_paragraphs, log)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_paragraphs)).strip(), log


# 79.19.40.15 (item 5): the lines of a letterhead the writer adds -- «Richiedente:», «Data di riferimento:», «Avvocato:
# [Nome e Cognome]», «Data:» … -- a label alone on its line with a short value, or a placeholder alone; never printed
_LETTERHEAD_LABELS = (r"richiedente|data(?:\s+di\s+(?:riferimento|redazione|emissione))?|luogo\s+e\s+data|"
                      r"avvocat[oa]|avv\.|legale|difensore|studio(?:\s+legale)?|firma|mittente|destinatari[oa]|"
                      r"redatto\s+da|protocollo|rif\.|riferimento\s+pratica|pratica|cliente\s+richiedente")
_LETTERHEAD_RE = re.compile(
    rf"^\s*(?:[-*•]\s+)?(?:\*\*|__)?\s*(?:{_LETTERHEAD_LABELS})\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?[^\n]{{0,80}}$"
    r"|^\s*(?:\*\*|__)?\s*\[[^\]\n]{1,40}\]\s*(?:\*\*|__)?\s*$"
    # 79.19.40.16 (item 5a): a label then a placeholder, no colon -- «Avvocato [Nome]», «**Data** [gg/mm/aaaa]»
    rf"|^\s*(?:[-*•]\s+)?(?:\*\*|__)?\s*(?:{_LETTERHEAD_LABELS})\s*(?:\*\*|__)?\s*(?:\*\*|__)?"
    r"\[[^\]\n]{1,40}\]\s*(?:\*\*|__)?\s*[.,;]?\s*$", re.IGNORECASE)
_LETTERHEAD_SENTENCE_RE = re.compile(r"[.;]\s+[A-ZÀ-Ü]\w+\s+\w+")      # a value that is prose: never a letterhead
# 79.19.40.29 (part 4a): a lone «Avvocato» line («*Avvocato*», «**Avv.**»), and a lone date line under a letterhead
# line («14 dicembre 2026», «Roma, 14/12/2026», «*[data]*»)
_LONE_TITLE_RE = re.compile(r"^\s*(?:[*_]{1,2})?\s*(?:avvocat[oa]|avv\.)\s*(?:[*_]{1,2})?\s*$", re.IGNORECASE)
_MONTHS = r"gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre"
_LONE_DATE_RE = re.compile(
    rf"^\s*(?:[*_]{{1,2}})?\s*(?:[A-ZÀ-Ü][\wà-ÿ'’ ]{{1,30}},\s*)?(?:(?:lì|li)\s+)?"
    rf"(?:\d{{1,2}}\s+(?:{_MONTHS})\s+\d{{4}}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}|\[[^\]\n]{{1,20}}\])"
    r"\s*(?:[*_]{1,2})?\s*\.?\s*$", re.IGNORECASE)


def lone_date(line: str) -> bool:
    """79.19.40.29 (part 4a): a line holding only a date (a place before it, emphasis, a placeholder) -- removed only
    right under a letterhead line (checks)."""
    text = (line or "").strip()
    return bool(text) and VERIFY_MARK not in text and bool(_LONE_DATE_RE.match(text))


# 79.19.40.29 (part 4b): a line left holding only «[da verificare]» marks and a bracket («[da verificare] (termine di 30
# giorni). [da verificare]») -- removed
def marks_and_bracket(line: str) -> bool:
    text = (line or "")
    if VERIFY_MARK not in text:
        return False
    rest = text.replace(VERIFY_MARK, " ").strip()
    rest = re.sub(r"^(?:[-*•]|\d{1,2}[.)])\s+", "", rest).strip()
    return not rest.strip(" .;:,") or bool(_ONLY_BRACKET_RE.match(rest))


def letterhead(line: str) -> bool:
    """79.19.40.15 (item 5): the line is a letterhead's (_LETTERHEAD_RE) -- a label and a short value, never a
    sentence of the opinion («Data: il caso …» with prose after it is one)."""
    text = (line or "").strip()
    if text and VERIFY_MARK not in text and _LONE_TITLE_RE.match(text):        # 79.19.40.29 (part 4a)
        return True
    if not text or VERIFY_MARK in text or not _LETTERHEAD_RE.match(text):     # a mark alone is the bare-mark check's
        return False
    value = text.split(":", 1)[1] if ":" in text else ""
    return not _LETTERHEAD_SENTENCE_RE.search(value)


_SECTION_RE = re.compile(r"^(\s*(?:(#{1,6})\s*)?(\*\*)?\s*)(\d{1,2})([.)])(\s+)(?=\S)")
_BOLD_TITLE_RE = re.compile(r"^\s*\d{1,2}[.)]\s+\*\*[^*\n]+\*\*\s*:?\s*$")


def _section_level(line: str) -> Optional[int]:
    """A numbered section heading's level -- «## 2. …» its «#»s, «**2. …**» or «2. **…**» (a bold line) 7 -- None
    for any other line (a numbered list point is no heading)."""
    m = _SECTION_RE.match(line or "")
    if not m:
        return None
    if m.group(2):
        return len(m.group(2))
    if m.group(3) or _BOLD_TITLE_RE.match(line):
        return 7
    return None


def renumber_sections(paragraphs: Sequence[str], log: Dict[str, Any]) -> List[str]:
    """79.19.40.15 (item 5): the numbered section headings unique and in order -- per level, from the first one's own
    number, counted again after each heading of a higher level; each changed one logged «sections_renumbered»
    {was, now, heading}."""
    out = list(paragraphs)
    counters: Dict[int, int] = {}
    for i, line in enumerate(out):
        level = _section_level(line)
        if level is None:
            continue
        for k in [k for k in counters if k > level]:
            del counters[k]
        m = _SECTION_RE.match(line)
        was = int(m.group(4))
        now = counters[level] + 1 if level in counters else was
        counters[level] = now
        if now != was:
            out[i] = f"{m.group(1)}{now}{m.group(5)}{m.group(6)}{line[m.end():]}"
            log.setdefault("sections_renumbered", []).append({"was": was, "now": now, "heading": line.strip()[:120]})
    return out


def _clause_diff(before: str, after: str) -> str:
    """79.19.40.14 (item 4a): the words of before that after no longer holds -- the clause removed, for the log."""
    a, b = before.split(), after.split()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return " ".join(a[i:len(a) - j])


# --- the call ---------------------------------------------------------------------------------------------------------------

def distinction_notes_block(state: Dict[str, Any]) -> str:
    """79.19.40.23 (DISTINCTION_NOTES): the applied notes' block (distinction_notes.given_note; "" none or off)."""
    from . import distinction_notes
    return distinction_notes.given_note(state)


REMEDY_HELD_KEYS = ("lines", "contract_type", "general_part", "grade3", "limiting", "grade2", "approved", "procedural",
                    "general_part_possible", "distinction_note")


def remedy_material(state: Dict[str, Any], given: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.56 (REMEDY_BY_STAGE): the remedy's articles (remedy_by_stage.writer_labels) the material does not hand
    over by another road, under «remedy» -- a record's label when one holds it, else the label as a note's «fetch» is
    read (its row read from the graph by write); the material unchanged with none."""
    from . import distinction_notes, remedy_by_stage
    wanted = remedy_by_stage.writer_labels(state)
    if not wanted:
        return given
    by_norm = {distinction_notes.identity(x): x for x in (state.get("records") or {})}
    held = {distinction_notes.identity(x) for k in REMEDY_HELD_KEYS for x in given.get(k) or []}
    out: List[str] = []
    for x in wanted:
        label = by_norm.get(distinction_notes.identity(x), x)
        if distinction_notes.identity(label) in held:
            continue
        held.add(distinction_notes.identity(label))
        out.append(label)
    return {**given, "remedy": out} if out else given


def distinction_material(given: Dict[str, Any], texts: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """79.19.40.23: {"given": the note's articles handed over with their text, "not_loaded": those the graph does not
    hold (skipped)} -- logged distinction_notes_material; None when the material holds none."""
    labels = list(given.get("distinction_note") or [])
    if not labels:
        return None
    have = {t["label"] for t in texts if t.get("text")}
    out = {"given": [x for x in labels if x in have], "not_loaded": [x for x in labels if x not in have]}
    from . import distinction_notes
    distinction_notes._log(distinction_notes.MATERIAL_EVENT, out)
    return out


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
    second = SecondJudge(state)
    verdicts, admitted68 = second.verdicts, second.admitted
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
            "giudizio «no» verificato" if v.get("fit") == NO and v.get("state") == STATE_VERIFIED \
            and k not in admitted68 else ""          # 79.19.40.68 (A, FIT_NOT_VETO): an admitted article's «no» informs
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


def rematch_line(returned: str, raw: str, cut: Any, seen: Dict[str, Any], line: str, labels: Sequence[str],
                 messages: List[Any], limit: int, call: Optional[Callable[[List[Any], int], str]] = None
                 ) -> Tuple[str, Any, Dict, Dict]:
    """79.19.40.33 (part 2): (the draft kept, its cut, its call's reply, the log). The first draft's main-line section
    read (line_match); when it fails, the writer called once more with the same messages and one closing line
    (writer_instructions «line_match_retry»), the second draft kept whatever it says (a failed or empty second call:
    the first). 79.19.40.34 (part 2): each draft read as the writer returned it (returned: the first, before
    cut_closed and every check); a first draft that matches costs no call. Logged writer_line_match {line, found,
    first «ok» / «mismatch», why, section_form (the first draft's), section, outcome «ok» / «rewritten_ok» /
    «rewritten_mismatch», second {ok, why, section_form} when written, s}."""
    from langchain_core.messages import HumanMessage
    from . import corpus_laws
    from .verbose_logger import vlog
    t0 = time.time()
    first = line_match(returned, line, labels)
    got = {"line": line, "found": first["found"], "first": "ok" if first["ok"] else "mismatch", "why": first["why"],
           "section_form": first["section_form"], "section": first["section"], "outcome": "ok"}
    if not first["ok"]:
        closing = writer_data()["line_match_retry"].format(line=corpus_laws.cited_label(line))
        again = ""
        reply_reset()
        try:
            again = str((call or _default_call)(list(messages[:-1]) + [HumanMessage(
                content=f"{messages[-1].content}\n\n{closing}")], limit) or "")
        except Exception as exc:        # noqa: BLE001 -- the first draft stands
            logger.warning("opinion_writer: the line-match call failed: %s", exc)
            got["error"] = f"{type(exc).__name__}: {exc}"[:200]
        if again.strip():
            seen = reply_seen()
            second = line_match(again, line, labels)
            raw, cut = cut_closed(again, seen)
            got.update(found=second["found"], section=second["section"],
                       second={"ok": second["ok"], "why": second["why"], "section_form": second["section_form"]},
                       outcome="rewritten_ok" if second["ok"] else "rewritten_mismatch")
        else:
            got["outcome"] = "rewritten_mismatch"
    got["s"] = round(time.time() - t0, 1)
    vlog("writer_line_match", got)
    return raw, cut, seen, got


def line_match_on() -> bool:
    """79.19.40.33 (part 2): WRITER_LINE_MATCH, default false."""
    return feature_flags.enabled(LINE_MATCH_FLAG)


_WRITER_DATA: Dict[str, Any] = {}


def writer_data() -> Dict[str, Any]:
    """79.19.40.33 (part 2): data/writer_instructions.json, read once."""
    if not _WRITER_DATA:
        with open(WRITER_DATA_FILE, encoding="utf-8") as fh:
            _WRITER_DATA.update(json.load(fh))
    return _WRITER_DATA


def plan_line(verified: Optional[Dict[str, Any]]) -> str:
    """79.19.40.33 (part 2): the plan's «linea» article (line_roles' first «linea»), "" when none."""
    return next((label for label, role in line_roles(verified) if role == "linea"), "")


# 79.19.40.34 (part 2): the draft's headings as the writer writes them -- «### **2. Linea principale …**» (markdown,
# its level the number of «#»), «**2. Linea principale e argomentazione**» (a bold line: numbered, a section; not
# numbered, a section only in a draft with no numbered and no markdown heading, else a sub-heading), «**Linea
# principale:** testo» (a bold lead with text after it: a sub-point)
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
_BOLD_LINE_RE = re.compile(r"^\s*(?:[-*]\s+)?\*\*(?P<t>(?:(?!\*\*).)+)\*\*\s*:?\s*$")
_BOLD_LEAD_RE = re.compile(r"^\s*(?:[-*]\s+)?\*\*(?P<t>(?:(?!\*\*).)+)\*\*\s*:?\s*(?P<rest>\S.*)$")
_TITLE_NUMBER_RE = re.compile(r"^\s*(?:\d{1,2}|[IVX]{1,4}|[A-Z])\s*[.)]\s+")
SECTION_RANK, SUB_RANK, LEAD_RANK = 2, 7, 8


def _unbold(text: str) -> str:
    return re.sub(r"\*\*|__", "", text or "")


def draft_headings(lines: Sequence[str]) -> List[Dict[str, Any]]:
    """79.19.40.34 (part 2): [{at (line index), rank (smaller: higher), kind «markdown» / «bold» / «lead», title (no
    marks, no number), rest (a lead's text after it)}] -- the draft's headings by their form (_MD_HEADING_RE,
    _BOLD_LINE_RE, _BOLD_LEAD_RE)."""
    raw: List[Dict[str, Any]] = []
    for at, line in enumerate(lines):
        m = _MD_HEADING_RE.match(line)
        if m:
            title = _unbold(m.group(2)).strip(" :")
            raw.append({"at": at, "rank": len(m.group(1)), "kind": "markdown", "numbered":
                        bool(_TITLE_NUMBER_RE.match(title)), "title": _TITLE_NUMBER_RE.sub("", title), "rest": ""})
            continue
        m = _BOLD_LINE_RE.match(line)
        if m:
            title = m.group("t").strip(" :")
            raw.append({"at": at, "rank": 0, "kind": "bold", "numbered": bool(_TITLE_NUMBER_RE.match(title)),
                        "title": _TITLE_NUMBER_RE.sub("", title), "rest": ""})
            continue
        m = _BOLD_LEAD_RE.match(line)
        if m:
            raw.append({"at": at, "rank": LEAD_RANK, "kind": "lead", "numbered": False,
                        "title": m.group("t").strip(" :"), "rest": m.group("rest")})
    sections = any(h["kind"] == "markdown" or h["numbered"] for h in raw)
    for h in raw:
        if h["kind"] == "bold":
            h["rank"] = SECTION_RANK if h["numbered"] or not sections else SUB_RANK
    return raw


def main_line_section(text: str) -> Dict[str, Any]:
    """79.19.40.34 (part 2): the draft's main-line section -- {form, text (the section, its heading in it), announce
    [the heading(s) or the sentence announcing the line]}. The heading: of the draft's headings (draft_headings)
    naming the main line (_MAIN_LINE_RE), the highest, the first of those; the section runs from it to the next heading
    of the same or a higher level that does not open on the main line (a «Linea subordinata» or a «Rischi» of that
    level closes it; a sub-heading of a lower level, «Linea subordinata» too, stays inside). form «markdown_heading» /
    «bold_heading» (the draft's highest level), «subheading» (a lower one: a bold line inside numbered sections, a
    bold lead, a deeper «#»). With no such heading, the first sentence naming the main line («La **linea principale**
    del parere si fonda …»): form «sentence», from that sentence to the next heading. None: form «none», text ""."""
    lines = (text or "").split("\n")
    heads = draft_headings(lines)
    main = [h for h in heads if _MAIN_LINE_RE.search(h["title"])]
    if main:
        top = min(h["rank"] for h in main)
        anchor = next(h for h in main if h["rank"] == top)
        end = next((h["at"] for h in heads if h["at"] > anchor["at"] and h["rank"] <= anchor["rank"]
                    and not _MAIN_LINE_RE.match(h["title"])), len(lines))
        inside = [h for h in main if anchor["at"] < h["at"] < end]
        nested = anchor["rank"] > min(h["rank"] for h in heads)
        form = "subheading" if nested or anchor["kind"] == "lead" else \
            ("markdown_heading" if anchor["kind"] == "markdown" else "bold_heading")
        return {"form": form, "text": _unbold("\n".join(lines[anchor["at"]:end])).strip(),
                "announce": [anchor["title"]] + [h["title"] for h in inside]}
    starts = {h["at"] for h in heads if h["kind"] != "lead"}
    for at, line in enumerate(lines):
        if at in starts or not line.strip():
            continue
        plain = _unbold(line)
        said = next((x for x in _sentences(plain) if _MAIN_LINE_RE.search(x)), None)
        if said is None:
            continue
        end = next((x for x in sorted(starts) if x > at), len(lines))
        body = plain[plain.index(said):] + "\n" + _unbold("\n".join(lines[at + 1:end]))
        return {"form": "sentence", "text": body.strip(), "announce": [said]}
    return {"form": "none", "text": "", "announce": []}


def _cites(sentence: str, label: str) -> bool:
    """The sentence cites the article -- a code's by key (citations.article_refs), a special law's by law_cited."""
    from . import citations
    return any(_key(citations.label(r)) == _key(label) for r in citations.article_refs(sentence or "")) or \
        law_cited(sentence, label)


def _named(text: str, labels: Sequence[str]) -> List[str]:
    """The articles the text names, in order -- the codes' (citations.article_refs) and the given special laws'."""
    from . import citations
    out = [citations.label(r) for r in citations.article_refs(text or "")]
    out += [x for x in labels if law_cited(text, x)]
    return list(dict.fromkeys(out))


def line_match(text: str, line: str, labels: Sequence[str]) -> Dict[str, Any]:
    """79.19.40.34 (part 2): {ok, section (found), section_form, found (the articles the section names), why} -- the
    draft's main-line section (main_line_section) must name the plan's «linea» article; other articles named there
    are no mismatch (a case with several charges discusses each). A mismatch: no section (why «no_section»), the line
    absent from it («line_absent»), or a heading or sentence announcing the line naming another article and not the
    line («announced_other»). labels: the given articles (a special law's read by law_cited)."""
    got = main_line_section(text)
    found = _named(got["text"], labels)
    out = {"ok": False, "section": got["form"] != "none", "section_form": got["form"], "found": found, "why": ""}
    if got["form"] == "none":
        out["why"] = "no_section"
    elif not _cites(got["text"], line):
        out["why"] = "line_absent"
    elif any(_named(x, labels) and not _cites(x, line) for x in got["announce"]):
        out["why"] = "announced_other"
    else:
        out["ok"] = True
    return out


def caselaw_on() -> bool:
    """79.19.40.33 (part 3): UNSOURCED_CASELAW, default false."""
    return feature_flags.enabled(CASELAW_FLAG)


_CASELAW: Dict[str, Any] = {}


def caselaw_markers() -> Dict[str, List["re.Pattern[str]"]]:
    """79.19.40.33 (part 3): data/caselaw_markers.json's patterns, compiled once."""
    if not _CASELAW:
        with open(CASELAW_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        _CASELAW.update({k: [re.compile(x, re.IGNORECASE) for x in data.get(k) or []]
                         for k in ("frames", "courts", "reporting")})
    return _CASELAW


def reports_caselaw(sentence: str) -> bool:
    """79.19.40.33 (part 3): the sentence reports what a court or the case law says -- a «frames» pattern, or a «courts»
    and a «reporting» pattern (data/caselaw_markers.json), its ruling citations taken out first."""
    plain = _RULING_RE.sub(" ", sentence or "")
    m = caselaw_markers()
    return any(x.search(plain) for x in m["frames"]) or \
        (any(x.search(plain) for x in m["courts"]) and any(x.search(plain) for x in m["reporting"]))


def rulings_line_fixed_on(state: Dict[str, Any]) -> bool:
    """79.19.40.33 (part 1): the fixed set was built for this answer (annotate: state «line_fixed»)."""
    from . import rulings
    return rulings.line_fixed() and isinstance((state or {}).get("line_fixed"), dict)


def estimate_tokens(text: str) -> int:
    """79.19.40.33 (part 1): a text's tokens as the section fit counts them (section_fit._estimate)."""
    from . import section_fit
    return section_fit._estimate(text or "")


def fixed_budget() -> int:
    """79.19.40.33 (part 1): what the writer's message may take -- the model's context (MODEL_CONTEXT_TOKENS) less the
    reply's cap (WRITER_MAX_TOKENS, and the thinking's extra when the writer's thinking is asked) and the margin."""
    from . import section_fit
    from .lawyer_method import thinking_supported
    extra = 0
    if thinking_supported() and writer_thinking():
        from .ai_chat import THINKING_EXTRA_TOKENS
        extra = THINKING_EXTRA_TOKENS
        from . import writer_length     # 79.19.40.60 (part 7, WRITER_LENGTH): the reasoning's own budget
        if writer_length.enabled():
            extra = writer_length.thinking_budget()
    return section_fit.context_tokens() - max_tokens() - extra - section_fit.MARGIN_TOKENS


# 79.19.40.37 (REQUEST_TYPES, step 2): the institutes form -- its own instruction («bozza»), two sections, no side; a
# closing section for the client when the request also asks for an initiative or a line (blueprint also [parere])
ISTITUTI_FORM = "istituti"
ISTITUTI_SECTIONS = ("Istituti di diritto sostanziale", "Istituti di diritto processuale")
ISTITUTI_NONE = "Il materiale dato non solleva istituti di questo tipo."
ISTITUTI_SYSTEM = (
    "Sei un avvocato italiano. Ti sono dati un caso, il testo delle norme che l'analisi del caso ha trovato e, quando "
    "c'è, la sezione procedurale calcolata. Individua gli istituti giuridici che il caso solleva.\n\n"
    "Non prendi le parti di nessuno: non scrivi un parere né una strategia per una parte e non dici chi ha ragione.\n\n"
    "Scrivi due sezioni, con questi titoli esatti, ciascuno su una riga propria preceduto da «## »:\n"
    "## Istituti di diritto sostanziale\n## Istituti di diritto processuale\n"
    "Per ogni istituto un paragrafo: il nome dell'istituto e la sua norma (l'articolo e la fonte, tra quelli dati); "
    "la frase del caso che lo solleva, tra virgolette; che cosa ne segue nel caso.\n\n"
    "Regole: usa solo le norme date nel materiale; una pronuncia solo se è data, con i suoi estremi esatti; non "
    "aggiungere fatti, date o importi che il caso non riporta; non fare domande all'utente e non chiedere quale parte "
    "assiste.")
ISTITUTI_CLOSING = (
    "\n\nInfine una terza sezione, con il titolo «## Iniziative per {client}»: per {client} soltanto, l'iniziativa o "
    "la linea da seguire, fondata sugli istituti e sulle norme individuati sopra.")


def istituti_form(state: Dict[str, Any]) -> bool:
    return str((state or {}).get("request_form") or "") == ISTITUTI_FORM


def istituti_client(state: Dict[str, Any]) -> str:
    """The client the closing section is for: the request names one and also asks for an initiative or a line
    (blueprint also [parere]); "" otherwise."""
    bp = ((state or {}).get("intake") or {}).get("blueprint") or {}
    if "parere" not in (bp.get("also") or []):
        return ""
    return str(((state or {}).get("answered") or {}).get("parte_assistita") or "")


def istituti_system(client: str = "") -> str:
    return ISTITUTI_SYSTEM + (ISTITUTI_CLOSING.format(client=client) if client else "")


def istituti_sections(text: str) -> str:
    """Both sections in the text: a heading the writer left out added with ISTITUTI_NONE (the substantive one first,
    the procedural one after it)."""
    if not (text or "").strip():
        return text
    out = text
    for i, title in enumerate(ISTITUTI_SECTIONS):
        if re.search(r"^\s*#{1,6}\s*\**\s*" + re.escape(title), out, re.IGNORECASE | re.MULTILINE):
            continue
        block = f"## {title}\n\n{ISTITUTI_NONE}"
        if i == 0:
            out = f"{block}\n\n{out.strip()}"
        else:
            closing = re.search(r"^\s*#{1,6}\s*\**\s*Iniziative per\b", out, re.IGNORECASE | re.MULTILINE)
            out = (f"{out[:closing.start()].rstrip()}\n\n{block}\n\n{out[closing.start():].lstrip()}" if closing
                   else f"{out.strip()}\n\n{block}")
    return out


# 79.19.40.38 (part 6c): in the institutes form every item names its norm -- a paragraph of the two sections that cites
# no norm of the material (a given article) is taken out, logged «istituti_item_removed»; a section left with nothing
# gets ISTITUTI_NONE.
ISTITUTI_ITEM_RULE = (
    "\n\nOgni istituto è un paragrafo che si apre con il nome dell'istituto in grassetto e cita la sua norma (l'articolo "
    "e la fonte) tra quelle date; un istituto per cui il materiale non dà una norma non va scritto.")


def _cites_given(paragraph: str, given: Sequence[str]) -> bool:
    """The paragraph cites an article of the material (given labels; none given: any article)."""
    from . import citations
    from .interactive_flow import _key, _parse_label
    refs = citations.article_refs(paragraph or "")
    if not refs:
        return False
    if not given:
        return True
    keys = {_key(_parse_label(x)) for x in given}
    return any(_key(r) in keys for r in refs)


def _section_spans(text: str, titles: Sequence[str]) -> List[Tuple[str, int, int, int]]:
    """(title, heading start, body start, body end) of each of the titled «#» sections in the text, in order."""
    heads = [(m.start(), m.end()) for m in re.finditer(r"^\s*#{1,6}\s*[^\n]*$", text or "", re.MULTILINE)]
    out = []
    for i, (hs, he) in enumerate(heads):
        line = (text or "")[hs:he]
        title = next((t for t in titles if re.search(re.escape(t), line, re.IGNORECASE)), None)
        if title:
            out.append((title, hs, he, heads[i + 1][0] if i + 1 < len(heads) else len(text or "")))
    return out


def istituti_items(text: str, given: Sequence[str], titles: Sequence[str] = ISTITUTI_SECTIONS
                   ) -> Tuple[str, List[str]]:
    """79.19.40.38 (part 6c): (the text, the removed paragraphs' openings) -- in each titled section a paragraph (a
    block between blank lines; a list's line each) that cites no given norm is taken out; a section left empty gets
    ISTITUTI_NONE."""
    removed: List[str] = []
    out = text or ""
    for title, hs, body_start, body_end in reversed(_section_spans(out, titles)):
        body = out[body_start:body_end]
        blocks = re.split(r"\n\s*\n", body.strip("\n"))
        kept: List[str] = []
        for block in blocks:
            lines = block.split("\n")
            item = [bool(re.match(r"\s*(?:[-*•]|\d+[.)])\s+", x)) for x in lines]
            if any(item):           # a list: each item on its own; a line closing on «:» heads its items
                good = [x for x, is_item in zip(lines, item) if not x.strip() or
                        (_cites_given(x, given) if is_item else x.rstrip().endswith(":"))]
                removed += [" ".join(x.split())[:80] for x in lines if x.strip() and x not in good]
                if any(re.match(r"\s*(?:[-*•]|\d+[.)])\s+", x) for x in good):
                    kept.append("\n".join(good))
                continue
            if block.strip() and not _cites_given(block, given):
                removed.append(" ".join(block.split())[:80])
                continue
            if block.strip():
                kept.append(block)
        new_body = "\n\n".join(kept) if kept else ISTITUTI_NONE
        out = f"{out[:body_start]}\n\n{new_body}\n\n{out[body_end:].lstrip(chr(10))}".rstrip() + \
            ("\n" if out.endswith("\n") else "")
    if removed:
        from .verbose_logger import vlog
        vlog("istituti_item_removed", {"removed": removed})
    return out, removed


# 79.19.40.38 (part 4a, REQUEST_TYPES): a parere that also asks for the institutes (blueprint asked «parere», also
# [istituti]) opens with a short section naming them -- substantive and procedural, each with its norm; the writer is
# told so (PARERE_ISTITUTI_OPENING, «bozza»); a section it leaves out is written by code from the records (each record's
# rubrica and article), split by procedure_article; an item citing no given norm is taken out (istituti_items).
OPENING_TITLE = "Istituti in gioco"
OPENING_SUBSTANTIVE, OPENING_PROCEDURAL = "Diritto sostanziale", "Diritto processuale"
OPENING_ITEM = "- {rubrica} (art. {article})"
OPENING_ITEM_BARE = "- art. {article}"          # 79.19.40.83 (6, RUBRICA_CLEAN): no rubrica left    # «bozza»
PARERE_ISTITUTI_OPENING = (
    "\n\nApri il parere con una sezione breve, con il titolo esatto «## Istituti in gioco», su una riga propria: in "
    "due elenchi puntati, preceduti dalle righe «Diritto sostanziale:» e «Diritto processuale:», gli istituti che il "
    "caso solleva, ciascuno con il suo nome e la sua norma (l'articolo e la fonte) tra quelle date; senza argomentare, "
    "l'argomentazione segue nel parere. Un istituto per cui il materiale non dà una norma non va scritto.")


def parere_istituti(state: Dict[str, Any]) -> bool:
    """REQUEST_TYPES on and the blueprint asks for a parere and also for the institutes."""
    from . import request_blueprint
    if not request_blueprint.enabled():
        return False
    bp = ((state or {}).get("intake") or {}).get("blueprint") or {}
    return bp.get("asked") == "parere" and "istituti" in (bp.get("also") or [])


def opening_by_code(state: Dict[str, Any], given: Sequence[str]) -> str:
    """The opening section from the records: each live record given to the writer, its rubrica and article, under
    «Diritto sostanziale» or «Diritto processuale» (procedure_article); "" with none."""
    records = (state or {}).get("records") or {}
    allowed = set(given or ())
    subst, proc = [], []
    for label, rec in records.items():
        if not isinstance(rec, dict) or rec.get("dropped") or (allowed and label not in allowed):
            continue
        rubrica = " ".join(str(rec.get("rubrica") or "").split()).rstrip(".") or label
        from . import rubrica_clean
        if rubrica_clean.enabled():     # 79.19.40.83 (6, RUBRICA_CLEAN): a rubrica of notes only -- the article alone
            rubrica = rubrica_clean.clean(rec.get("rubrica") or "").rstrip(".")
            if not rubrica:
                (proc if procedure_article(label, rec) else subst).append(OPENING_ITEM_BARE.format(article=label))
                continue
        (proc if procedure_article(label, rec) else subst).append(OPENING_ITEM.format(rubrica=rubrica, article=label))
    if not subst and not proc:
        return ""
    parts = [f"## {OPENING_TITLE}"]
    for head, items in ((OPENING_SUBSTANTIVE, subst), (OPENING_PROCEDURAL, proc)):
        if items:
            parts.append(f"{head}:\n" + "\n".join(items))
    return "\n\n".join(parts)


def istituti_opening(text: str, state: Dict[str, Any], given: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    """(the text, the log {by: writer | code | none, removed}) -- the opening section kept first (the writer's, its items
    citing no given norm taken out), else written by code (opening_by_code)."""
    spans = _section_spans(text or "", (OPENING_TITLE,))
    if spans:
        out, removed = istituti_items(text, given, (OPENING_TITLE,))
        return out, {"by": "writer", "removed": removed}
    block = opening_by_code(state, given)
    if not block:
        return text, {"by": "none", "removed": []}
    return f"{block}\n\n{(text or '').lstrip()}", {"by": "code", "removed": []}


def istituti_after(text: str) -> Tuple[str, bool]:
    """79.19.40.52 (part 3, REQUEST_ALL_PARTS): (the text, moved) -- the «Istituti in gioco» section (its heading to the
    next heading) taken from where it stands and put after the opinion, when the request asks the opinion before the
    institutes; the text as it is when it holds no such section."""
    spans = _section_spans(text or "", (OPENING_TITLE,))
    if not spans:
        return text, False
    _title, hs, _bs, be = spans[0]
    block = text[hs:be].strip("\n")
    rest = (text[:hs].rstrip("\n") + "\n\n" + text[be:].lstrip("\n")).strip("\n")
    return f"{rest}\n\n{block}" + ("\n" if text.endswith("\n") else ""), True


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
    state.pop("rulings_on_rule", None)                  # 79.19.40.30 (part 3b): on_rule_passages sets it, when on
    state.pop("line_fixed", None)                       # 79.19.40.33 (part 1): annotate sets it, when on
    given_material = material(state, verified)          # v79.19.12 (item 2): lines + grade 3, grade 2 withheld
    from . import fit_feed                              # 79.19.40.39 (parts 1b, 1e): what the fit check approved
    given_material = fit_feed.writer_material(state, given_material)
    given_material = remedy_material(state, given_material)        # 79.19.40.56 (REMEDY_BY_STAGE)
    # 79.19.40.59 (parts 1, 4, 5): the other side's actions, the plan's outcome leads, the companions -- every switch
    # off: the material unchanged, no plan, no group
    from . import article_groups, client_position, facts_established, found_listed, writer_plan
    held59 = REMEDY_HELD_KEYS + ("remedy",)
    given_material = client_position.material(state, given_material, held59)
    plan59 = writer_plan.build(state, verified, list(rows or []) + reserve_rows(state)) if writer_plan.enabled() \
        else None
    from . import chosen_support, plan_questions, procedure_out      # 79.19.40.72: each "" / unchanged with its switch off
    plan_questions.attach(plan59, state)        # 79.19.40.72 (2, PLAN_QUESTIONS): the questions no outcome answers
    from . import line_options                  # 79.19.40.76 (LINE_OPTIONS): the procedural topics the lawyer chose
    line_options.attach_topics(plan59, state)
    groups59 = article_groups.groups(state, verified, plan59, case)
    writer_plan.with_companions(plan59, groups59)
    given_material = writer_plan.into_material(given_material, plan59, held59 + ("opponent_action",))
    given_material = article_groups.into_material(given_material, groups59, held59 + ("opponent_action", "outcome"))
    held72 = held59 + ("opponent_action", "outcome", "companion", "admitted", "general_part_withheld")
    given_material = plan_questions.into_material(given_material, plan59, held72)      # 79.19.40.72 (2)
    given_material = chosen_support.into_material(given_material, state, held72 + ("question",))     # (3)
    given_material = writer_plan.shelf_material(given_material, plan59, held72 + ("question", "depends_on"))  # (1)
    found_listed.store(state, verified, plan59, groups59)
    # 79.19.37.1 (addendum, «B»): the same unit's articles that limit a line or a «Confermato», under «Confermati»
    limiting_rows = limiting_material(state, given_material, list(rows or []) + reserve_rows(state), limits, fetch)
    # v79.19.13: and the grade-2 records a road hands over (article_labels' order)
    labels = (given_material["lines"] + given_material.get("contract_type", []) + given_material["general_part"]
              + given_material["grade3"] + given_material.get("limiting", [])       # 79.19.37.1 (addendum)
              + given_material["grade2"]                                            # v79.19.28: the contract type's
              + given_material.get("approved", [])                          # 79.19.40.39 (parts 1a-1e)
              + given_material.get("admitted", [])                          # 79.19.40.68 (A, WRITER_APPROVED on)
              + given_material.get("procedural", [])                        # 79.19.40.39.1 (part 1)
              + given_material.get("general_part_possible", [])             # v79.19.35.1: the «Possibili»'s
              + given_material.get("distinction_note", [])                  # 79.19.40.23
              + given_material.get("remedy", [])                            # 79.19.40.56
              + given_material.get("opponent_action", [])                   # 79.19.40.59 (part 1)
              + given_material.get("outcome", [])                           # 79.19.40.59 (part 5)
              + given_material.get("companion", [])                         # 79.19.40.59 (part 4)
              + given_material.get("question", [])                          # 79.19.40.72 (2)
              + given_material.get("depends_on", [])                        # 79.19.40.72 (3)
              + given_material.get("not_chosen", []))                       # 79.19.40.72 (1)
    # v79.19.10 (item 2): a general-part article's row may be in the reserve only (general_part_grading reads both);
    # v79.19.13: a grade-2 record's too
    road_rows = given_material["grade2"] + given_material.get("contract_type", []) \
        + given_material.get("distinction_note", []) \
        + given_material.get("approved", []) + given_material.get("admitted", []) \
        + given_material.get("procedural", []) \
        + given_material.get("remedy", []) \
        + given_material.get("opponent_action", []) + given_material.get("outcome", []) \
        + given_material.get("companion", []) \
        + given_material.get("question", []) + given_material.get("depends_on", []) \
        + given_material.get("not_chosen", [])  # v79.19.28: the type's; .23: a note's; .39: approved; .56; .59; .72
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
    cut59: Dict[str, str] = {}
    if given_material.get("companion"):     # 79.19.40.59 (part 4): a companion repealed or not in force goes
        cut59 = article_groups.gone(list(rows or []) + extra, given_material["companion"], case)
        if cut59:
            given_material = {**given_material, "companion": [x for x in given_material["companion"]
                                                               if x not in cut59]}
            labels = [x for x in labels if x not in cut59]
    keep = given_material.get("distinction_note", []) if note_fetch_to_writer() else []      # 79.19.40.27 (part 2)
    keep = list(keep) + list(given_material.get("remedy", []))     # 79.19.40.56: the remedy never left out
    keep += list(given_material.get("opponent_action", [])) + list(given_material.get("outcome", [])) \
        + list(given_material.get("companion", []))                 # 79.19.40.59: never left out by the total
    keep += list(given_material.get("question", [])) + list(given_material.get("depends_on", []))    # 79.19.40.72
    texts = article_texts(labels, list(rows or []) + extra, records, keep)
    pairs_block = ""
    from . import article_pairs         # 79.19.40.48 (ARTICLE_PAIRS, part 3): before annotate -- a ruling source the
    if article_pairs.enabled():         # corpus holds joins the rulings record the passages are read from
        pairs_block = article_pairs.for_writer(state, [t["label"] for t in texts if t.get("text")])
    texts = annotate(texts, given_material, verified, state)      # v79.19.20: status, elements, checked passages
    if given_material.get("companion"):         # 79.19.40.59 (part 4): each companion after its main article
        texts = article_groups.order_texts(texts, given_material)
    from . import writer_shelves        # 79.19.40.68 (E, WRITER_SHELVES): two shelves -- off or no plan, the tiers
    texts = writer_shelves.shelve(texts, plan59, state)
    from . import repeal_read           # 79.19.40.83 (1d, REPEAL_READ): a repealed charge, claim or chosen line given
    texts = repeal_read.writer_texts(state, texts, list(rows or []) + extra, fetch)     # with «STATO: ABROGATO — …»
    note_log = distinction_material(given_material, texts)        # 79.19.40.23: a note's article the graph lacks
    note = distinction_notes_block(state)
    from . import remedy_by_stage       # 79.19.40.56 (REMEDY_BY_STAGE): the remedy's block ("" none or off)
    remedy_block = remedy_by_stage.hand(state, texts)
    from . import secondary_argued      # 79.19.40.58 (SECONDARY_ARGUED): the secondary set's block ("" none or off)
    secondary_block = secondary_argued.block(secondary_argued.prepare(state, verified, texts))
    given = [t["label"] for t in texts if t.get("text")]
    to_cover = cover_labels(texts)      # 79.19.40.30 (part 2): «Linee» and «Confermati» given
    cover = to_cover if cover_given() or writer_sections() else []      # 79.19.40.31 (part 1): the sections' list
    rendered = writer_rendered(rendered, labels, records)      # 29 Nov review (row 119)
    reference = reference_date(state)                         # v79.19.30
    # 79.19.40.31 (part 2): with BODY_FIGURES_FROM_BLOCK and a block rendered, its figures given and checked
    fixed = block_figures(rendered) if body_figures() and (rendered or "").strip() else []
    asked = engine_questions(state)                       # v79.19.35 (row 128)
    no_procedure = procedure_unavailable(state) if not (rendered or "").strip() else ""     # 79.19.40.12 (F)
    form = istituti_form(state)         # 79.19.40.37 (REQUEST_TYPES): the institutes form's own instruction
    # 79.19.40.39 (part 1e); 79.19.40.40 (part 3c): the form's own number (WRITER_MUST_ADDRESS_FORM, 0: none)
    must = [x for x in fit_feed.must_address(state, given_material, form=bool(form)) if x in given]
    if writer_shelves.active(texts):    # 79.19.40.68 (E): the duty holds the Apply shelf only
        must = [x for x in must if x in writer_shelves.apply_given(texts)]
    from . import writer_short          # 79.19.40.81 (1, WRITER_PROMPT_SHORT): None off, the form, CLAIMS_FIRST, no file
    short81: Optional[Dict[str, Any]] = None
    if writer_short.enabled():
        if form:
            writer_short.skipped("writer", writer_short.WHY_FORM)
        elif claims_first.enabled():
            writer_short.skipped("writer", writer_short.WHY_CLAIMS)
        else:
            short81 = writer_short.load()
    must_short_off = list(must)         # 79.19.40.82 (6): the list as off, should the short writer fall back
    if short81 is not None:             # 79.19.40.81 (1b): no «Articoli da trattare uno per uno», no duty after
        must = []
    charged = charged_labels(state)     # 79.19.40.41 (part 2b): only these are charged
    est59: Optional[Dict[str, Any]] = None      # 79.19.40.59 (part 3, FACTS_ESTABLISHED): the case's facts, the results
    est_block = ""
    if facts_established.enabled():
        est_found, est_results = facts_established.facts(state, case), facts_established.computed(rendered)
        est_block = facts_established.block(est_found, est_results)
        est59 = facts_established.record(est_found, est_results)
    plan_block = writer_plan.block(plan59)      # 79.19.40.59 (part 5, WRITER_PLAN): "" with no plan
    rules59 = (facts_established.RULE if est59 is not None else "") + writer_plan.rule(plan59) \
        + (article_groups.RULE if given_material.get("companion") else "") \
        + client_position.writer_rule(state)        # 79.19.40.60 (part 3): no client, each party's position
    from . import client_line, intervals, line_choice     # 79.19.40.69: "" each with its switch off
    who_line = client_line.writer_line(state)               # CLIENT_LINE: after the case
    chosen_block = line_choice.writer_block(state)          # LINE_CHOICE: the lawyer's line, binding
    iv_block = intervals.block(state)                       # INTERVALS_COMPUTED
    rules59 += line_choice.writer_rule(state)
    rules59 += chosen_support.rule(state)                   # 79.19.40.72 (3, CHOSEN_SUPPORT): "" off or no choice
    from . import writer_tidy                               # 79.19.40.80 (2a, 3): "" with WRITER_NO_LETTER and
    rules59 += writer_tidy.rules(note)                      # WRITER_NO_CLIENT_LIST off
    proc_shown = procedural_shown(rendered)                 # 79.19.40.70 (4): «da verificare» after each status
    proc72: Optional[Dict[str, Any]] = None                 # 79.19.40.72 (4, PROCEDURAL_NOTE): the table items out
    if procedure_out.enabled() and (rendered or "").strip():
        proc_shown, proc72 = procedure_out.for_writer(rendered, [t["label"] for t in texts if t.get("text")])
        rules59 += procedure_out.rule(proc_shown)
    else:
        rules59 += procedural_rule(rendered)                # 79.19.40.70 (4, PROCEDURAL_NOTE)

    def make_human(ts: Sequence[Dict[str, Any]]) -> str:      # 79.19.40.33 (part 1): rebuilt after a context cut
        out = human_message(case, ts, proc_shown,         # 79.19.40.70 (4): «da verificare»; .72 (4): table items out
                            questions_line(state) or asked_line(state), reference,   # v79.19.16:
                            asked,      # «Domande poste»; 79.19.40.14 (item 3): the questions numbered, in their order
                            note=note,  # 79.19.40.23 (DISTINCTION_NOTES): before the material, never a source
                            cover=cover,    # 79.19.40.30 (part 2, WRITER_COVER_GIVEN)
                            figures=fixed,  # 79.19.40.31 (part 2, BODY_FIGURES_FROM_BLOCK)
                            client_line=who_line)       # 79.19.40.69 (CLIENT_LINE)
        out += f"\n\n{chosen_block}" if chosen_block else ""     # 79.19.40.69 (LINE_CHOICE)
        out += f"\n\n{iv_block}" if iv_block else ""             # 79.19.40.69 (INTERVALS_COMPUTED)
        out += f"\n\n{fit_feed.must_block(must)}" if must else ""       # 79.19.40.39 (part 1e, WRITER_APPROVED)
        out += f"\n\n{pairs_block}" if pairs_block else ""             # 79.19.40.48 (part 3, ARTICLE_PAIRS)
        out += f"\n\n{charged_block(charged)}" if charged else ""       # 79.19.40.41 (part 2b)
        out += f"\n\n{CHARGE_UNREAD_WRITER}" if (state or {}).get("charge_unread") and not charged else ""  # .43 (1)
        out += f"\n\n{remedy_block}" if remedy_block else ""           # 79.19.40.56 (REMEDY_BY_STAGE)
        out += f"\n\n{secondary_block}" if secondary_block else ""     # 79.19.40.58 (SECONDARY_ARGUED)
        out += f"\n\n{est_block}" if est_block else ""               # 79.19.40.59 (part 3, FACTS_ESTABLISHED)
        out += f"\n\n{plan_block}" if plan_block else ""             # 79.19.40.59 (part 5, WRITER_PLAN)
        out += f"\n\n{PROCEDURE_HEADING}:\n{PROCEDURE_NONE_WRITER}" if no_procedure else ""
        return writer_short.human(out) if short81 is not None else out      # 79.19.40.81 (1a)
    human = make_human(texts)
    sources = given_rulings(texts)                 # v79.19.33: the checked rulings given as sources
    on_rule_given = [p["estremi"] for t in texts if t.get("text") for p in t.get("passages") or [] if p.get("norma")]
    parts = civil_parts(verified)                  # v79.19.34: a civil matter beside the penal one
    unasked = no_questions(state)                  # 79.19.40.6 (item 1): no question in the case
    case_given = case_rulings(texts)               # 79.19.40.31 (part 4): the rulings «sul caso» given, by article
    system = system_text(bool(sources), two_parts=bool(parts), questions=not unasked, cover=bool(cover),
                         on_rule=bool(on_rule_given),       # 79.19.40.30 (parts 2 and 3b)
                         case_rulings=must_cite() and bool(case_given),         # 79.19.40.31 (part 4)
                         figures=bool(fixed),                                   # 79.19.40.31 (part 2)
                         line_rulings=line_given(texts),                        # 79.19.40.34 (part 1)
                         issue_rulings=issue_given(texts))                      # 79.19.40.77 (part 1)
    fixed_sets = state.get("line_fixed") if rulings_line_fixed_on(state) else None     # 79.19.40.33 (part 1)
    fixed_log: List[Dict[str, Any]] = []
    if fixed_sets:
        budget = fixed_budget()

        def measure(ts: List[Dict[str, Any]]) -> int:
            return estimate_tokens(system) + estimate_tokens(make_human(ts))
        texts, gone = fit_line_fixed(texts, fixed_sets, measure, budget)
        if gone:                        # the message rebuilt with what is left, and what depends on it
            human = make_human(texts)
            sources = given_rulings(texts)
            on_rule_given = [p["estremi"] for t in texts if t.get("text") for p in t.get("passages") or []
                             if p.get("norma")]
            case_given = case_rulings(texts)
            system = system_text(bool(sources), two_parts=bool(parts), questions=not unasked, cover=bool(cover),
                                 on_rule=bool(on_rule_given), case_rulings=must_cite() and bool(case_given),
                                 figures=bool(fixed), line_rulings=line_given(texts),
                                 issue_rulings=issue_given(texts))
        for label, x in fixed_sets.items():         # 79.19.40.34 (part 1): what reached the writer, for the print
            x["given"] = [e for e in x["handed"] if (label, e["id"]) not in set(gone)]
        fixed_log = line_fixed_entries(fixed_sets, gone, budget)
    opening = not form and parere_istituti(state)       # 79.19.40.38 (part 4a): a parere that names the institutes
    if form:
        system = istituti_system(istituti_client(state)) + ISTITUTI_ITEM_RULE      # 79.19.40.38 (part 6c)
    elif opening:
        system = system + PARERE_ISTITUTI_OPENING
    if must:                                    # 79.19.40.39 (part 1e): each «sì» argued or set aside; .39.1 (part
        system = system + (fit_feed.MUST_ADDRESS_RULE_FORM if form else fit_feed.MUST_ADDRESS_RULE)   # 5a): the form too
    system += rules59                           # 79.19.40.59 (parts 3, 4, 5): "" with the switches off
    system = writer_shelves.system(system, texts)       # 79.19.40.68 (E): the shelves' rules for the tiers'
    from . import fit_passage           # 79.19.40.66 (WRITER_FIT_PASSAGE): its rule, a passage in the prompt
    fp_on = fit_passage.enabled()
    system += fit_passage.rule(texts, plan59) if fp_on else ""
    if short81 is not None:             # 79.19.40.81 (1): the short instruction, whole -- nothing of the above added
        system = short81["text"]
    # 79.19.40.57 (Repair 1, no switch): the whole prompt measured against the window, trimmed by priority when over
    from . import writer_context
    must_all = list(must)
    full = {"texts": texts, "note": note, "pairs": pairs_block}

    def rebuilt(ts: List[Dict[str, Any]], n: str, p: str) -> Dict[str, Any]:
        """The message and what depends on the texts given, as above, from these texts, note and pairs (make_human
        reads them, the cover and the must list here: set to these)."""
        nonlocal note, pairs_block, cover, must
        g = [t["label"] for t in ts if t.get("text")]
        tc = cover_labels(ts)
        cv = tc if cover_given() or writer_sections() else []
        mu = [x for x in must_all if x in g]
        note, pairs_block, cover, must = n, p, cv, mu
        hu = make_human(ts)
        src = given_rulings(ts)
        onr = [q["estremi"] for t in ts if t.get("text") for q in t.get("passages") or [] if q.get("norma")]
        cg = case_rulings(ts)
        sy = system_text(bool(src), two_parts=bool(parts), questions=not unasked, cover=bool(cv), on_rule=bool(onr),
                         case_rulings=must_cite() and bool(cg), figures=bool(fixed), line_rulings=line_given(ts),
                         issue_rulings=issue_given(ts))
        if form:
            sy = istituti_system(istituti_client(state)) + ISTITUTI_ITEM_RULE
        elif opening:
            sy = sy + PARERE_ISTITUTI_OPENING
        if mu:
            sy = sy + (fit_feed.MUST_ADDRESS_RULE_FORM if form else fit_feed.MUST_ADDRESS_RULE)
        sy += rules59                           # 79.19.40.59
        sy = writer_shelves.system(sy, ts)      # 79.19.40.68 (E)
        sy += fit_passage.rule(ts, plan59) if fp_on else ""     # 79.19.40.66
        if short81 is not None:         # 79.19.40.81 (1)
            sy = short81["text"]
        return {"system": sy, "human": hu, "given": g, "to_cover": tc, "cover": cv, "must": mu, "sources": src,
                "on_rule_given": onr, "case_given": cg}

    def composed(ts: List[Dict[str, Any]], n: str, p: str) -> List[str]:
        r = rebuilt(ts, n, p)
        return [r["system"], r["human"]]
    context_groups = {"lines": given_material["lines"], "remedy": given_material.get("remedy", []),
                      "fetch": list(given_material.get("distinction_note", [])),
                      "grade2": list(given_material["grade2"]) + list(given_material.get("general_part_possible", []))
                      + [x for x in given_material.get("procedural", [])
                         if (given_material.get("procedural_grade") or {}).get(x) != 3]}
    if given_material.get("companion"):         # 79.19.40.59 (part 4): cut first, down to the heading and first comma
        context_groups["companion"] = list(given_material["companion"])
    short = ""

    def short_block() -> str:
        nonlocal short
        if not short and note:
            from . import distinction_notes
            short = distinction_notes.short_note(state)
        return short
    ctx = writer_context.new_record(max_tokens())
    ctx["measured_before"] = ctx["measured_after"] = writer_context.measure([system, human])
    ctx["why"] = writer_context.WHY_FITS

    def fit_to(target: int) -> None:
        nonlocal texts, note, pairs_block, system, human, given, to_cover, cover, must, sources, on_rule_given, \
            case_given
        ts, n, p, cuts, after = writer_context.trim(full["texts"], full["note"], full["pairs"], composed, target,
                                                    context_groups, state, case, short_block())
        r = rebuilt(ts, n, p)
        texts, note, pairs_block = ts, n, p
        system, human, given, to_cover, cover, must = r["system"], r["human"], r["given"], r["to_cover"], r["cover"], \
            r["must"]
        sources, on_rule_given, case_given = r["sources"], r["on_rule_given"], r["case_given"]
        ctx["cuts"], ctx["measured_after"] = cuts, after
        if cuts:
            logger.warning("opinion_writer: the prompt (%d tokens by estimate) was over its budget of %d: %d cut(s), "
                           "%d tokens now", ctx["measured_before"], target, len(cuts), after)
    if ctx["measured_before"] > ctx["budget"]:
        fit_to(ctx["budget"])
        ctx["why"] = writer_context.WHY_TRIMMED if ctx["measured_after"] <= ctx["budget"] \
            else writer_context.WHY_STILL_OVER
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    from . import answer_messages, legal_check      # 79.19.40.68: the messages saved (RUN_RECORD); F's material kept
    answer_messages.begin(state)
    writer_model.begin(state)           # 79.19.40.79 (WRITER_MODEL_SEPARATE): the answer's record; off: nothing
    from . import writer_brief          # 79.19.40.82 (5, WRITER_BRIEF): None off or without the short instruction
    brief82 = writer_brief.run(state, human, short81) if short81 is not None else None
    if brief82 is not None and brief82["used"]:
        human = writer_brief.extend(human, brief82)
        messages = [SystemMessage(content=system), HumanMessage(content=human)]

    def short_off82() -> None:
        """79.19.40.82 (6): the separate writer fell back -- the answer as if WRITER_PROMPT_SHORT and WRITER_BRIEF were
        off: the old instruction and message (the duty list given back) and, after the call, the old checks."""
        nonlocal short81, must_all, brief82, system, human, given, to_cover, cover, must, sources, on_rule_given, \
            case_given, messages
        short81, must_all, brief82 = None, list(must_short_off), None
        r = rebuilt(texts, note, pairs_block)
        system, human, given, to_cover, cover, must = r["system"], r["human"], r["given"], r["to_cover"], r["cover"], \
            r["must"]
        sources, on_rule_given, case_given = r["sources"], r["on_rule_given"], r["case_given"]
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        writer_short.fell_back()
        answer_messages.add(state, "writer", messages, "short_fallback", **writer_model.prompt_model())

    def old_messages82() -> List[Any]:
        """79.19.40.82 (6): the messages the main call's fallback sends -- the old instruction and message."""
        short_off82()
        return list(messages)
    if short81 is not None:
        writer_model.on_fallback(old_messages82)
    answer_messages.add(state, "writer", messages, "main", **writer_model.prompt_model())
    legal_check.keep_material(state, given, list(rows or []) + extra, records, plan59)
    raw, error = "", ""
    material_chars = sum(int(t.get("chars") or 0) for t in texts)
    omitted = [t["label"] for t in texts if t.get("omitted") == "total"]
    logger.info("opinion_writer: %d articles, %d characters of article text (cap %d), %d in the message%s",
                len(given), material_chars, TOTAL_CHARS, len(system) + len(human),
                f"; left out by the total: {', '.join(omitted)}" if omitted else "")
    # 79.19.40.7 (item 4): FIT_VETO_HYPOTHESES false -- the other side's section, its own call, beside the writer's
    other_pool = other_job = None
    if given_material.get("other_side"):
        import contextvars
        from concurrent.futures import ThreadPoolExecutor
        other_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="other_side")
        other_job = other_pool.submit(contextvars.copy_context().run, other_side_section, state, verified,
                                      given_material, list(rows or []) + extra, case, rendered, reference, call, fetch)
    t_call = time.time()
    length60: Optional[Dict[str, Any]] = None       # 79.19.40.60 (part 7)
    limit = max_tokens()                # 79.19.40.30 (part 1a): WRITER_MAX_TOKENS
    reply_reset()                       # 79.19.40.30 (part 1b): no earlier call's finish read as the writer's
    fell_back: Dict[str, Any] = {}
    claims = (claims_path(state, case, texts, rendered, call, fell_back=fell_back, reference=reference,  # v79.19.30
                          note=note)
              if claims_first.enabled() and not form else None)
    if claims is not None:
        raw, error = claims.pop("raw"), claims.pop("error")
        ctx["why"] = writer_context.WHY_CLAIMS
    else:
        writer_model.route(writer_model.MAIN)       # 79.19.40.79: the main call (and its retry for length)
        writer_short.log_call(short81, "main")      # 79.19.40.81 (1)
        if fp_on:                       # 79.19.40.66 (WRITER_FIT_PASSAGE): what the prompt holds, for the diagnostic
            fit_passage.given(state, texts, plan59)
        try:
            from . import writer_length     # 79.19.40.60 (part 7, WRITER_LENGTH): the reasoning budgeted apart
            if writer_length.enabled():
                raw, length60 = writer_length.call(call or _default_call, messages, limit, default=call is None)
            else:
                raw = str((call or _default_call)(messages, limit) or "")
        except Exception as exc:        # noqa: BLE001 -- no opinion: the page stands
            error = f"{type(exc).__name__}: {exc}"[:300]
            if writer_context.is_length_error(exc):     # 79.19.40.57 (Repair 1): once more, a quarter less
                before_retry = list(messages)
                if short81 is not None and writer_model.fell_back():    # 79.19.40.82 (6): the old prompt trimmed
                    short_off82()
                fit_to(writer_context.retry_budget(ctx["budget"]))
                ctx["retried"] = True
                ctx["retry_budget"] = writer_context.retry_budget(ctx["budget"])
                human = writer_brief.extend(human, brief82)     # 79.19.40.82 (5): the brief kept ("" none)
                messages = [SystemMessage(content=system), HumanMessage(content=human)]
                answer_messages.add(state, "writer", messages, "length_retry",     # 79.19.40.68
                                    **writer_model.prompt_model())
                if fp_on:               # 79.19.40.66: the retry's prompt
                    fit_passage.given(state, texts, plan59)
                if [m.content for m in messages] == [m.content for m in before_retry]:
                    ctx.update(fell_back=True, why=writer_context.WHY_NOTHING_MORE)
                else:
                    logger.warning("opinion_writer: refused for length (%s); retrying once at %d tokens", error,
                                   ctx["retry_budget"])
                    writer_short.log_call(short81, "length_retry")      # 79.19.40.81 (1)
                    try:
                        raw, error = str((call or _default_call)(messages, limit) or ""), ""
                        ctx["why"] = writer_context.WHY_RETRIED
                    except Exception as exc2:   # noqa: BLE001 -- the legacy page, said so
                        error = f"{type(exc2).__name__}: {exc2}"[:300]
                        ctx.update(fell_back=True, why=writer_context.WHY_FELL_BACK if
                                   writer_context.is_length_error(exc2) else writer_context.WHY_OTHER_ERROR)
                if ctx["fell_back"]:
                    logger.warning("opinion_writer: refused for length twice -- no opinion, the legacy page runs: %s",
                                   error)
            else:
                ctx.update(fell_back=True, why=writer_context.WHY_OTHER_ERROR)
                logger.warning("opinion_writer: the call failed: %s", error)
    writer_model.on_fallback(None)      # 79.19.40.82 (6): the re-asks' fallback sends their own messages
    if short81 is not None and writer_model.fell_back():        # 79.19.40.82 (6): fallen back with no messages built
        short_off82()
    writer_context.store(state, ctx)
    article_groups.log(state, groups59, texts, cut59, ctx.get("cuts") or [])     # 79.19.40.59 (part 4)
    call_s = round(time.time() - t_call, 1)
    seen = reply_seen()                 # 79.19.40.30 (part 1): the last call's finish, cap and tokens (this thread's)
    from . import writer_length         # 79.19.40.60 (part 7, WRITER_LENGTH): the call's limit, finish and tokens
    if writer_length.enabled():
        writer_length.log(state, system, seen, raw, length60, path="claims" if claims is not None else "single")
    returned = raw                      # 79.19.40.34 (part 2): the draft as the writer returned it
    raw, cut = cut_closed(raw, seen)    # 79.19.40.30 (part 1b): a reply cut at its cap closed at its last sentence
    line_check: Optional[Dict[str, Any]] = None     # 79.19.40.33 (part 2): WRITER_LINE_MATCH, the single call's draft
    if line_match_on() and claims is None and raw.strip() and not state.get("no_lead_exposure") and plan_line(verified) \
            and not form and short81 is not None:      # 79.19.40.81 (2): it reads the «Linea principale» title
        writer_short.skipped("line_match", writer_short.WHY_LINE_MATCH)
    elif line_match_on() and claims is None and raw.strip() and not state.get("no_lead_exposure") \
            and plan_line(verified) and not form:
        writer_model.route(writer_model.REASK, "line_match")   # 79.19.40.79: the line-match re-ask
        raw, cut, seen, line_check = rematch_line(returned, raw, cut, seen, plan_line(verified), given, messages,
                                                  limit, call)
    plan_checked: Dict[str, Any] = {}   # 79.19.40.59 (part 5, WRITER_PLAN): a section per outcome, one re-ask
    rewrites59 = writer_plan.skipped() if plan59 else []
    if plan59 and claims is None and raw.strip():
        from . import rulings_by_issue          # 79.19.40.78 (part 4): the passages «sulla questione» given
        supplied = rulings_by_issue.supplied(texts)
        writer_model.route(writer_model.REASK, "plan")         # 79.19.40.79: the plan's single re-ask
        from . import note_reask                # 79.19.40.80 (9, NOTE_REASK): the note given, its articles checked
        if short81 is not None:                 # 79.19.40.81 (2): treated by citation, no title read
            plan_checked = writer_short.run_check(plan59, raw, messages, limit, call or _default_call, short81,
                                                  **({"issue": supplied} if supplied else {}),
                                                  **({"note": note} if note_reask.enabled() and note else {}))
        else:
            plan_checked = writer_plan.run_check(plan59, raw, messages, limit, call or _default_call,
                                                 **({"issue": supplied} if supplied else {}),
                                                 **({"note": note} if note_reask.enabled() and note else {}))
        raw = plan_checked["raw"]
        rulings_by_issue.log_unused(state, plan_checked, supplied)
    writer_model.unroute()              # 79.19.40.79: no later call routed
    from . import must_use              # 79.19.40.50 (WRITER_MUST_USE): the required articles, one rewrite at most
    # 79.19.40.54 (WRITER_LINE_HOLDS): the client's line opens the main-line section -- the same one rewrite
    # 79.19.40.56 (REMEDY_BY_STAGE): and the remedy's section -- the same one rewrite
    if (must_use.enabled() or must_use.line_holds_on() or remedy_by_stage.pending(state) is not None) and raw.strip() \
            and not form and not plan59 and short81 is not None:      # 79.19.40.81 (2): by the old titles
        writer_short.skipped("must_use", writer_short.WHY_MUST_USE)
    elif (must_use.enabled() or must_use.line_holds_on() or remedy_by_stage.pending(state) is not None) \
            and raw.strip() and not form and not plan59:   # 79.19.40.59 (part 5): with the plan, no rewrite
        raw = must_use.apply(state, verified, raw, given, texts, case, call, limit)
    if secondary_argued.enabled() and not plan59 and short81 is not None:     # 79.19.40.81 (2): by the old titles
        writer_short.skipped("secondary_argued", writer_short.WHY_SECONDARY)
        state.pop(secondary_argued.WORK, None)          # its prepared record, never read
    elif secondary_argued.enabled() and not plan59:      # 79.19.40.58 (SECONDARY_ARGUED): the missing secondary
        raw = secondary_argued.apply(state, verified, raw, texts, case, call, limit)    # paragraphs, one call
    writer_plan.log(state, plan59, plan_checked, rewrites59)
    if plan59 and raw.strip():          # 79.19.40.75 (3, PLAN_NOTES_HIDDEN): the plan's notes copied, taken out ("" off)
        from . import plan_notes
        raw, _ = plan_notes.remove(raw)
    raw = writer_tidy.apply(raw)        # 79.19.40.80 (2b, WRITER_NO_LETTER): no salutation, opening or closing formula
    flagged: List[str] = []
    srcs_of_claims = claims.pop("_srcs", []) if claims is not None else []
    if claims is not None and raw.strip():      # v79.19.30: a legal statement no kept claim holds, marked
        raw, flagged = claims_first.unmatched(raw, claims["kept_claims"], srcs_of_claims)
    claimed = run_claim_check(raw, texts, call) if claim_check() and raw.strip() else None   # .31 (part 3b)
    known = case + "\n" + "\n".join(str(t.get("text") or "") for t in texts)
    dated = f"{case}\n{rendered}\n{reference}"           # v79.19.30: a date only from the case, the block, the reference
    if sources:                                         # v79.19.33: and a given ruling's own date and year
        dated += "\n" + "\n".join(sources)
    if iv_block:                                        # 79.19.40.69 (INTERVALS_COMPUTED): its figures are known
        dated += "\n" + iv_block
    protect = line_choice.protected(state)              # 79.19.40.69 (LINE_CHOICE): None with no choice
    from . import post_checks           # 79.19.40.73 (C, POST_CHECKS_RECORD): table E's decisions
    record73 = post_checks.context(state, line_labels(verified))
    texts73 = "\n".join(str(t.get("text") or "") for t in texts) if record73 is not None else ""
    if texts73:                         # the material's article texts count as known for the dates and the figures
        dated += "\n" + texts73
    text, log = checks(raw, given, rendered, verified, known=known, dated=dated, rulings=sources,
                       passages=source_passages(texts), rites=state.get("rites") or (),        # v79.19.37 (A)
                       offences=state.get("offence_procedure"), no_terms=bool(no_procedure),
                       figures=figures_context(rendered, case + (f"\n{iv_block}" if iv_block else "")
                                               + (f"\n{texts73}" if texts73 else ""),
                                               "\n".join([case, rendered] + list(sources) + ([iv_block] if iv_block else [])
                                                         + ([texts73] if texts73 else [])))
                       if fixed else None, drop=(claimed or {}).get("remove") or (),
                       caselaw=caselaw_on(),
                       established=facts_established.known([case, rendered] + [str(t.get("text") or "")
                                                                                for t in texts],
                                                           {str(t.get("label") or ""): str(t.get("text") or "")
                                                            for t in texts})
                       if est59 is not None else None,
                       keep_cited=kept_citations(state),
                       **({"short_marks": True} if short81 is not None else {}),     # 79.19.40.83 (4)
                       **({"protect": protect} if protect else {}),
                       **({"record": record73} if record73 is not None else {}),
                       **({"gentle": True} if post_gentle.applies(state) else {})) \
        if raw.strip() else ("", empty_log())
    if log.get("citations_kept"):       # 79.19.40.68 (C, KEEP_RETRIEVED_CITATIONS): each sentence kept, logged
        _vlog_kept_citations(log["citations_kept"])
    if est59 is not None:               # 79.19.40.59 (part 3): the tags before and after, once
        facts_established.log(est59, log)
    if form and text:                   # 79.19.40.37: both sections of the institutes form
        text = istituti_sections(text)
        if record73 is not None:        # 79.19.40.73 (C): record-only -- what it would remove, logged
            _, would73 = istituti_items(text, given)
            log["istituti_items_removed"] = []
            for x in would73:
                post_checks.note(log, "istituti_items_removed", post_checks.RECORDED, x)
        else:
            text, log["istituti_items_removed"] = istituti_items(text, given)      # 79.19.40.38 (part 6c)
    from . import lists_same_code       # 79.19.40.80 (6, LISTS_SAME_CODE): the plan's articles, for both lists
    lists_same_code.keep_plan(state, plan59)
    if opening and text:                # 79.19.40.38 (part 4a): the opening naming the institutes
        given_op = lists_same_code.for_opening(text, given, lists_same_code.plan_labels(plan59)) \
            if lists_same_code.enabled() else given     # 79.19.40.80 (6): the exact articles the body or plan cites
        text, log["istituti_opening"] = istituti_opening(text, state, given_op)
        from . import rubrica_clean     # 79.19.40.83 (6, RUBRICA_CLEAN): the section's lines without note numbers
        text = rubrica_clean.section_lines(text, OPENING_TITLE)
        from . import request_blueprint     # 79.19.40.52 (part 3, REQUEST_ALL_PARTS): the opinion asked first
        if request_blueprint.opinion_first(((state or {}).get("intake") or {}).get("blueprint")):
            text, moved = istituti_after(text)
            log["istituti_opening"] = {**(log.get("istituti_opening") or {}), "after": moved}
    # 79.19.40.24 (item 2): with a distinction note shown, a phrase pointing at it (an orientation indicated, the
    # guidance given, the note) taken out -- logged note_refs_removed
    log["note_refs_removed"] = []
    if note and text:
        from . import distinction_notes
        before_refs = text
        text, log["note_refs_removed"] = distinction_notes.references_out(text)
        text = tidy_touched(before_refs, text) if log["note_refs_removed"] else text      # 79.19.40.34 (part 4)
        if log["note_refs_removed"]:
            from .verbose_logger import vlog
            vlog("note_refs_removed", {"removed": log["note_refs_removed"]})
    # 79.19.40.35 (part 8a): a grade attached to an article taken out (logged grade_words_removed)
    text, log["grade_words_removed"] = grade_words_out(text)
    if log["grade_words_removed"]:
        from .verbose_logger import vlog
        vlog("grade_words_removed", {"removed": log["grade_words_removed"]})
    # 79.19.40.39.1 (part 2): the assisted party's question never in the opinion's own sections
    text, log["assisted_question_removed"] = assisted_question_out(text)
    if log["assisted_question_removed"]:
        from .verbose_logger import vlog
        vlog("assisted_question_removed", {"removed": log["assisted_question_removed"]})
    # 79.19.40.12 (H): no section answering the points to verify (nor the request's questions when it poses none)
    kept73: List[str] = []              # 79.19.40.73 (C): never a section citing a chosen article
    text, log["points_answers_removed"] = points_answers_out(
        text, asked=not unasked, keep=post_checks.protected(state, verified) if record73 is not None else None,
        kept=kept73)
    for x in kept73:
        post_checks.note(log, "points_answers_removed", post_checks.RECORDED, x)
    if log["points_answers_removed"]:
        from .verbose_logger import vlog
        vlog("points_answers_removed", {"headings": log["points_answers_removed"], "no_questions": unasked})
    # v79.19.30: an offence the block makes d'ufficio by a proved condition is never «a querela» in the prose
    log["procedibilita_fixed"] = []
    if text and state.get("offence_procedure"):
        from . import procedural_facts
        text = procedural_facts.reconcile_prose(text, state["offence_procedure"], log["procedibilita_fixed"])
    # 79.19.38 (C2): a ruling sentence or passage the prose repeats, cut to the first (logged repetition_removed)
    log["repetition_removed"] = []
    if text:
        all_passages = [str(p.get("text") or "") for t in texts for p in t.get("passages") or []]
        text, log["repetition_removed"] = repeated_rulings(text, sources, all_passages,
                                                           [str(t.get("text") or "") for t in texts])
        if log["repetition_removed"]:
            from .verbose_logger import vlog
            vlog("repetition_removed", {"where": "prose", "removed": log["repetition_removed"]})
    duty = None
    if must and text:                   # 79.19.40.39 (part 1e): the duty -- argued, set aside, ignored; one repair
        duty = fit_feed.duty(text, must)        # 79.19.40.39.1 (part 5a): in the institutes form too
        # 79.19.40.39.1 (part 5b): the repair asks for each text once, never a line article
        asked_repair = fit_feed.repair_list(duty["ignored"], given_material.get("lines") or [])
        added, rep_error, rep_dropped = "", "", []
        if asked_repair:
            added, rep_error = fit_feed.repair(text, asked_repair, texts, case, call)
            if added:
                added, rep_log = checks(added, given, rendered, verified, known=known, dated=dated, rulings=sources,
                                        caselaw=caselaw_on(), **({"protect": protect} if protect else {}),
                                        **({"short_marks": True} if short81 is not None else {}),   # .83 (4)
                                        **({"record": record73} if record73 is not None else {}))
                log["repair_articles_removed"] = rep_log.get("articles_removed") or []
                added, rep_dropped = fit_feed.repair_lines(added, asked_repair, given_material.get("lines") or [],
                                                           text)
                if added.strip():
                    text = fit_feed.placed(text, added)
        if duty["ignored"]:
            duty = {**fit_feed.duty(text, must), "repaired": bool(added and added.strip()),
                    **({"repair_asked": asked_repair} if asked_repair != duty["ignored"] else {}),
                    **({"repair_lines_dropped": rep_dropped} if rep_dropped else {}),
                    **({"repair_error": rep_error} if rep_error else {})}
        if form:
            duty["form"] = ISTITUTI_FORM
    if text:                    # 79.19.40.42 (part 3c): a heading left with nothing under it goes, as in the acts
        from . import act_drafting
        text = act_drafting.heading_tidy(text, log)
    if iv_block and text:               # 79.19.40.71 (3, INTERVALS_COMPUTED): a term said against the computed interval
        noted71_before = text           # 79.19.40.83 (4)
        text, notes71 = intervals.term_notes(text, state)          # -- the paragraph kept, a visible note appended
        if notes71 and short81 is not None:     # 79.19.40.83 (4): an interval -- recorded, the text as written
            text = noted71_before
            for n71 in notes71:
                withhold(log, "term_notes", n71.get("paragraph") or "")
        if notes71:
            log["term_notes"] = notes71
    if procedure_out.enabled() and text:        # 79.19.40.72 (4): mediation, court, rite no given article text holds
        unmarked72 = text               # 79.19.40.83 (4): under the short instruction a procedure claim is recorded only
        text, marked72 = procedure_out.mark(text, texts, case)
        if marked72 and short81 is not None:
            text = unmarked72
            for m72 in marked72:
                withhold(log, "procedure_marked", m72.get("sentence") or "")
        log["procedure_marked"] = marked72
        procedure_out._log({**(proc72 or {"kept": [], "dropped": 0}), "marked": marked72})
    log["removals"] = removal_entries(log)         # 79.19.40.14 (item 4a): one line per removal, with the session
    log_removals(log["removals"])
    post_checks.emit(log, "writer")                # 79.19.40.73 (C): what was kept or marked
    out_cover = {**coverage(text, to_cover), "asked": bool(cover)}          # 79.19.40.30 (part 2)
    if duty is not None:                # 79.19.40.39 (part 1e): writer_coverage gains the duty
        out_cover.update({k: v for k, v in duty.items()})
    if writer_sections():               # 79.19.40.31 (part 1): the list asked by the sections
        out_cover["sections"] = True
    log_answer(state, out_cover, sources, on_rule_given, list(log.get("rulings_cited") or []), texts)   # parts 2, 3a
    use = rulings_use(case_given, list(log.get("rulings_cited") or []), must_cite())      # 79.19.40.31 (part 4)
    if case_given:
        from .verbose_logger import vlog
        vlog("rulings_use", use)
    cited_tiers = writer_cited_tiers(text, given_material)          # v79.19.35.1: each cited article's group
    if cited_tiers:
        from .verbose_logger import vlog
        vlog("writer_cited_tiers", cited_tiers)
    out = {"text": text, "raw": raw, "articles": given, "lines": line_labels(verified), "material": given_material,
           "writer_cited_tiers": cited_tiers,
           "texts": [{k: v for k, v in t.items() if k not in ("text", "elements", "passages", "sources")} for t in texts],
           "checks": log,
           "seconds": round(time.time() - t0, 1), "error": error, "prompt_chars": len(system) + len(human),
           "max_tokens": limit, "material_chars": material_chars, "omitted": omitted, "call_s": call_s}
    out["call_reply"] = seen            # 79.19.40.30 (part 1a): finish_reason, max_tokens as sent, tokens in and out
    if isinstance(state.get(writer_model.STATE_KEY), dict):     # 79.19.40.79 (WRITER_MODEL_SEPARATE): its calls
        out["writer_model"] = state[writer_model.STATE_KEY]
    if writer_brief.saved(state) is not None:       # 79.19.40.82 (5, WRITER_BRIEF): its record, never its text
        out["writer_brief"] = writer_brief.saved(state)
    out["coverage"] = out_cover         # 79.19.40.30 (part 2)
    from . import citations_from_body   # 79.19.40.83 (7, CITATIONS_FROM_BODY): the rows read beyond the answer's
    citations_from_body.keep(out, texts, list(rows or []), list(rows or []) + extra)
    if case_given:                      # 79.19.40.31 (part 4)
        out["rulings_use"] = use
    if on_rule_given:                   # 79.19.40.30 (part 3b)
        out["rulings_on_rule"] = on_rule_given
    if fixed:                           # 79.19.40.31 (part 2): the block's figures given
        out["block_figures"] = fixed
    if fixed_log:                       # 79.19.40.33 (part 1): RULINGS_LINE_FIXED, per line article
        out["rulings_line_fixed"] = fixed_log
        out["rulings_line_use"] = log_line_use(fixed_sets, text)            # 79.19.40.34 (part 1)
        state["line_fixed_log"] = fixed_log         # logged at the print (printed, not_printed) -- no text: here
        if not text:
            log_line_printed(state, {})
    if line_check is not None:          # 79.19.40.33 (part 2): WRITER_LINE_MATCH
        out["writer_line_match"] = line_check
        out["line_mismatch"] = line_check["outcome"] != "ok" and line_check["outcome"] != "rewritten_ok"
    if "caselaw_removed" in log:        # 79.19.40.33 (part 3): UNSOURCED_CASELAW
        from .verbose_logger import vlog
        vlog("caselaw_unsourced", {"removed": [x["sentence"] for x in log["caselaw_removed"]],
                                   "kept": [x["sentence"] for x in log["caselaw_kept"]],
                                   "why": [x["why"] for x in log["caselaw_removed"]]})
    if claimed is not None:             # 79.19.40.31 (part 3b): CLAIM_CHECK
        out["claim_check"] = {**{k: v for k, v in claimed.items() if k != "verdicts"},
                              "removed": len(log.get("claim_removed") or [])}
        from .verbose_logger import vlog
        vlog("claim_check", {**out["claim_check"], "remove": claimed["remove"][:20], "partial": claimed["partial"][:20]})
    if cut is not None:                 # 79.19.40.30 (part 1b)
        out["cut"] = cut
    out["reference_date"] = reference
    out["no_questions"] = unasked               # 79.19.40.6 (item 1)
    if note_log is not None:                    # 79.19.40.23 (DISTINCTION_NOTES)
        out["distinction_notes"] = {**note_log, "shown": bool(note)}
    if no_procedure:                            # 79.19.40.12 (F): the matter with no procedural table, its line
        out["procedure_unavailable"] = {"matter": no_procedure, "line": procedure_unavailable_line(no_procedure)}
    other = other_job.result() if other_job is not None else None      # 79.19.40.7 (item 4)
    if other_pool is not None:
        other_pool.shutdown(wait=False)
    if other is not None:
        out["other_side"] = {k: v for k, v in other.items() if k != "section"}
        if text and other.get("section"):
            out["text"] = f"{text.rstrip()}\n\n{other['section']}"
    from . import followup               # 79.19.40 (FOLLOWUP_NARROW): the annotated texts, whole, for the working
    if followup.enabled():              # set -- interactive_flow.opinion_only takes them out of the result
        out["working_texts"] = list(texts)
    if asked:                           # v79.19.35 (row 128): the engine's questions the writer was given
        out["questions_given"] = asked
    if parts:                           # v79.19.34: the opinion in two parts, the civil matter's lines
        out["parts"] = [{"matter": p.get("matter"), "pretesa": p.get("pretesa") or "",
                         "lines": line_labels({"analysis": p.get("analysis") or {}})} for p in parts]
    if sources:                         # v79.19.33: the rulings given as sources, and those the prose cites
        out["rulings_given"] = sources
        out["rulings_cited"] = list(log.get("rulings_cited") or [])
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
    writer_context.log_once(state)      # 79.19.40.57 (Repair 1): once per answer, the rewrite's under «rewrite»
    return out


_OTHER_SIDE: Dict[str, Any] = {}


def other_side_data() -> Dict[str, Any]:
    """79.19.40.7 (item 4): data/other_side.json, read once."""
    if not _OTHER_SIDE:
        with open(OTHER_SIDE_FILE, encoding="utf-8") as fh:
            _OTHER_SIDE.update(json.load(fh))
    return _OTHER_SIDE


def other_side_message(case: str, texts: Sequence[Dict[str, Any]], why: Dict[str, str], reference: str = "") -> str:
    """79.19.40.7 (item 4): the other side's call's message -- the case, each article under its heading (data «item»)
    with its text, then the task. Nothing of the writer's material."""
    d = other_side_data()
    parts = [f"{CASE_HEADING}:\n{(case or '').strip()}" + (f"\n\n{REFERENCE_LEAD}: {reference}" if reference else "")]
    from . import corpus_laws, rule_quote      # 79.19.40.12 (G): the legal citation, the rubrica without markers
    for t in texts:
        if t.get("text") and why.get(t["label"]) in OTHER_SIDE_WHYS:    # 79.19.40.12 (J): only a marked article
            head = d["item"].format(label=corpus_laws.cited_label(t["label"]), why=d.get(f"why_{why[t['label']]}") or "")
            rubrica = rule_quote.clean_rubrica(t.get("rubrica"))
            parts.append(head + (f" ({rubrica})" if rubrica else "") + f"\n{t['text']}")
    parts.append(d["task"])
    return "\n\n".join(parts)


def other_side_section(state: Dict[str, Any], verified: Optional[Dict[str, Any]], given: Dict[str, Any],
                       rows: Sequence[Dict[str, Any]], case: str, rendered: str = "", reference: str = "",
                       call: Optional[Callable[[List[Any], int], str]] = None,
                       fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None
                       ) -> Dict[str, Any]:
    """79.19.40.7 (item 4, FIT_VETO_HYPOTHESES false): the section on the articles the first read's hypotheses named
    and the fit judged «no» (material «other_side») -- one call (data/other_side.json: system, task), the case and
    those articles' texts only; its reply through the prose's checks (checks: an article it was not given removed, a
    ruling stripped, a date the case lacks taken out ...), printed under data «title». {"articles", "section" (title and
    checked text; "" when nothing is left), "raw", "checks", "seconds", "error", "chars"}; logged other_side_section
    {articles, seconds, chars, error}."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from .verbose_logger import vlog
    t0 = time.time()
    d = other_side_data()
    labels = list(given.get("other_side") or [])
    have = {_row_key(r) for r in rows or [] if r.get("_article")}
    rows = list(rows or []) + [r for r in reserve_rows(state) if r.get("_article") and _row_key(r) in
                               {_key(x) for x in labels} - have]
    missing = [x for x in labels if _key(x) not in {_row_key(r) for r in rows if r.get("_article")}]
    if missing:
        rows += graph_rows(missing, fetch)
    texts = article_texts(labels, rows, state.get("records") or {})
    articles = [t["label"] for t in texts if t.get("text")]
    out: Dict[str, Any] = {"articles": articles, "section": "", "raw": "", "checks": {}, "error": "", "chars": 0}
    if articles:
        messages = [SystemMessage(content=d["system"]),
                    HumanMessage(content=other_side_message(case, texts, given.get("other_side_why") or {}, reference))]
        try:
            out["raw"] = str((call or _default_call)(messages, int(d.get("max_tokens") or 1200)) or "")
        except Exception as exc:        # noqa: BLE001 -- no section: the opinion stands
            out["error"] = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("opinion_writer: the other side's call failed: %s", out["error"])
        if out["raw"].strip():
            known = case + "\n" + "\n".join(str(t.get("text") or "") for t in texts)
            from . import post_checks   # 79.19.40.73 (C, POST_CHECKS_RECORD): the main material counts as given
            record73 = post_checks.context(state, line_labels(verified))
            allowed73 = articles + [x for x in post_checks.material_labels(given) if x not in articles] if record73 is not None \
                else articles
            text, out["checks"] = checks(out["raw"], allowed73, rendered, verified, known=known,
                                         dated=f"{case}\n{rendered}\n{reference}", rites=state.get("rites") or (),
                                         offences=state.get("offence_procedure"),
                                         **({"record": record73} if record73 is not None else {}))
            if record73 is not None:
                post_checks.emit(out["checks"], "other_side")
            if text.strip():
                out["section"] = f"**{d['title']}**\n\n{text.strip()}"
                out["chars"] = len(text.strip())
    else:
        out["error"] = "no text for the articles"
    out["seconds"] = round(time.time() - t0, 1)
    vlog("other_side_section", {"articles": labels, "given": articles, "seconds": out["seconds"],
                                "chars": out["chars"], "error": out["error"]})
    return out


def claim_check() -> bool:
    """79.19.40.31 (part 3b): CLAIM_CHECK, default false."""
    return feature_flags.enabled(CLAIM_CHECK_FLAG)


def _one_line(sentence: str) -> str:
    return " ".join(str(sentence or "").split())


def claim_items(text: str, texts: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """79.19.40.31 (part 3b): ([{sentence, labels}], exempt) -- each sentence of the opinion to judge: one citing given
    articles (citations.article_refs by key, law_cited for a special law's) with those labels; one stating law
    (claims_first._LEGAL_RE) citing none with labels [] (all the given texts). Exempt (counted): a question, a heading,
    the sentences under a «points to clarify» heading (_CLARIFY_RE), up to the next heading."""
    from . import citations
    given = [t for t in texts if t.get("text")]
    by_key = {_key(t["label"]): t["label"] for t in given}
    out: List[Dict[str, Any]] = []
    exempt, clarify = 0, False
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            continue
        if heading_line(paragraph):
            clarify = bool(_CLARIFY_RE.search(paragraph))
            exempt += 1
            continue
        for sentence in _sentences(paragraph):
            plain = _one_line(sentence)
            if not plain:
                continue
            if clarify or plain.rstrip("*_ )»\"").endswith("?"):
                exempt += 1
                continue
            refs = citations.article_refs(plain)
            labels = [by_key[k] for k in dict.fromkeys(_key(citations.label(r)) for r in refs) if k in by_key]
            labels += [t["label"] for t in given if t["label"] not in labels and law_cited(plain, t["label"])]
            if labels:
                out.append({"sentence": plain, "labels": labels})
            elif not refs and len(plain.split()) >= 6 and claims_first._LEGAL_RE.search(plain):
                out.append({"sentence": plain, "labels": []})
    return out, exempt


def claim_messages(batch: Sequence[Dict[str, Any]], texts: Sequence[Dict[str, Any]]) -> List[Any]:
    """79.19.40.31 (part 3b): one call -- the texts the batch's sentences cite (all the given ones for a sentence
    citing none), each once and at most CLAIM_SOURCE_CHARS, then the sentences by id with the texts each is read
    against."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import corpus_laws
    given = [t for t in texts if t.get("text")]
    wanted = list(dict.fromkeys(x for item in batch for x in (item["labels"] or [t["label"] for t in given])))
    blocks = [f"[{corpus_laws.cited_label(t['label'])}] {str(t['text'])[:CLAIM_SOURCE_CHARS]}"
              for t in given if t["label"] in wanted]
    lines = [f"F{n} (testi: {', '.join(corpus_laws.cited_label(x) for x in item['labels']) or 'tutti'}): "
             f"{item['sentence']}" for n, item in enumerate(batch, 1)]
    human = "TESTI:\n\n" + "\n\n".join(blocks) + "\n\nFRASI:\n" + "\n".join(lines)
    return [SystemMessage(content=CLAIM_JUDGE_TEXT), HumanMessage(content=human)]


def read_claim_verdicts(raw: str) -> Dict[int, str]:
    """79.19.40.31 (part 3b): {sentence number: «sì» | «in parte» | «no» | «nessuna regola»}; {} when the reply holds
    none."""
    text = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.MULTILINE).strip()
    try:
        got = json.loads(text)
        got = got if isinstance(got, dict) else {}
    except ValueError:
        got = dict(re.findall(r"\"?(F\d+)\"?\s*[:=]\s*\"?(s[iì]|in\s+parte|no|nessuna\s+regola)\b", text, re.IGNORECASE))
    out: Dict[int, str] = {}
    for k, v in got.items():
        m = re.match(r"\s*F?(\d+)\s*$", str(k), re.IGNORECASE)
        word = " ".join(str(v).strip().lower().split())
        word = {"si": "sì", "yes": "sì"}.get(word, word)
        if m and word in ("sì", "in parte", "no", "nessuna regola"):
            out[int(m.group(1))] = word
    return out


def run_claim_check(text: str, texts: Sequence[Dict[str, Any]],
                    call: Optional[Callable[[List[Any], int], str]] = None) -> Dict[str, Any]:
    """79.19.40.31 (part 3b): the judged sentences -- {"remove" [sentences, one line each], "partial" [...], "judged",
    "missing" (no verdict: kept), "exempt", "calls", "s", "verdicts" [{sentence, labels, verdict}]}. The sentences
    citing articles batched apart from those citing none (which read all the texts); the calls in parallel."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    items, exempt = claim_items(text, texts)
    cited = [x for x in items if x["labels"]]
    bare = [x for x in items if not x["labels"]]
    batches = [cited[i:i + CLAIM_BATCH] for i in range(0, len(cited), CLAIM_BATCH)]
    batches += [bare[i:i + CLAIM_BATCH] for i in range(0, len(bare), CLAIM_BATCH)]

    def one(batch: List[Dict[str, Any]]) -> Dict[int, str]:
        try:
            return read_claim_verdicts(str((call or _claims_call)(
                claim_messages(batch, texts), max(200, len(batch) * CLAIM_TOKENS_PER_SENTENCE + 100)) or ""))
        except Exception as exc:        # noqa: BLE001 -- no verdict: the batch's sentences kept
            logger.warning("opinion_writer: a claim check call failed: %s", exc)
            return {}
    results: List[Dict[int, str]] = []
    if batches:
        with ThreadPoolExecutor(max_workers=min(4, len(batches)), thread_name_prefix="claim_check") as pool:
            results = list(pool.map(lambda b: contextvars.copy_context().run(one, b), batches))
    verdicts = [{**item, "verdict": got.get(n)} for batch, got in zip(batches, results)
                for n, item in enumerate(batch, 1)]
    return {"remove": [v["sentence"] for v in verdicts if v["verdict"] == "no"],
            "partial": [v["sentence"] for v in verdicts if v["verdict"] == "in parte"],
            "judged": len(verdicts), "missing": len([v for v in verdicts if v["verdict"] is None]), "exempt": exempt,
            "calls": len(batches), "s": round(time.time() - t0, 1), "verdicts": verdicts}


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
                fell_back: Optional[Dict[str, Any]] = None, reference: str = "", note: str = ""
                ) -> Optional[Dict[str, Any]]:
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
    answers = not no_questions(state)           # 79.19.40.6 (item 1): no question -- no answers asked of either call
    t1 = time.time()
    limit = claims_first.CLAIMS_TOKENS
    try:
        raw1 = str((call or _claims_call)(claims_first.claims_messages(case, questions, srcs, asked, reference,
                                                                       answers=answers, note=note), limit) or "")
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
    messages = claims_first.prose_messages(case, questions, checked["kept"], writer_parts(answers), asked, reference,
                                           missing)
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


def final_text(opinion: str, rendered: str, unavailable: str = "", note: bool = True) -> str:
    """The opinion as printed: the prose, then the code-rendered procedural section as its own titled section (the
    page's title, plan_then_write.SECTION_TITLES[4], which step_aside_answer leaves unchecked). 79.19.40.12 (F): with
    no rendered section, unavailable (procedure_unavailable_line) stands as the section. 79.19.40.73 (A): note False
    -- no PROCEDURAL_NOTE_TEXT (the section printed by procedural_print holds no table item)."""
    from . import plan_then_write as ptw
    out = (opinion or "").strip()
    body = (rendered or "").strip() or (unavailable or "").strip()
    if body:
        number = next_section_number(out)
        title = f"{number}. {ptw.SECTION_TITLES[4]}" if number else ptw.SECTION_TITLES[4]
        if (rendered or "").strip() and procedural_note() and note:     # 79.19.40.69 (PROCEDURAL_NOTE)
            body = f"{PROCEDURAL_NOTE_TEXT}\n\n{body}"
        out += f"\n\n**{title}**\n\n{body}"
    return out


# 79.19.40.69 (PROCEDURAL_NOTE, default off): one sentence at the head of the code-rendered procedural section -- it is
# computed from tables and to be verified. No per-line marks, no table changed.
PROCEDURAL_NOTE_FLAG = "PROCEDURAL_NOTE"
PROCEDURAL_NOTE_TEXT = ("Questa sezione è calcolata automaticamente dalle tabelle del sistema e va verificata "
                        "sul caso concreto.")                                                     # «bozza»


def procedural_note() -> bool:
    return feature_flags.enabled(PROCEDURAL_NOTE_FLAG, False)


# 79.19.40.70 (4, PROCEDURAL_NOTE): what the writer may do with the computed procedural items -- the rule in its system
# message, and in its copy of the block each computed term status marked «da verificare». The printed section unchanged.
PROCEDURAL_RULE = (
    "\nLe voci in «Profili processuali (calcolati)» vengono da tabelle e vanno verificate: non presentarle come "
    "accertate e non fondarvi consigli, né nel corpo del parere né nella mossa raccomandata; puoi elencarle tra i punti "
    "da verificare.")                                                                             # «bozza»
TERM_UNVERIFIED = " (da verificare)"                                                              # «bozza»
_TERM_STATUS_RE = re.compile(r"\b((?:NON )?DECORSO)\b(?! \(da verificare\))")


def procedural_rule(rendered: str) -> str:
    """79.19.40.70 (4): PROCEDURAL_RULE for the writer's system message when the switch is on and a block is given."""
    return PROCEDURAL_RULE if procedural_note() and (rendered or "").strip() else ""


def procedural_shown(rendered: str) -> str:
    """79.19.40.70 (4): the block as the writer's message shows it -- each DECORSO / NON DECORSO followed by «(da
    verificare)» with the switch on; as it is otherwise."""
    if not procedural_note() or not rendered:
        return rendered
    return _TERM_STATUS_RE.sub(lambda m: m.group(1) + TERM_UNVERIFIED, rendered)


def next_section_number(text: str) -> int:
    """79.19.40.16 (item 5b): the number the code-printed procedural section takes -- one past the highest of the
    opinion's top-level numbered headings (the highest level, _section_level, among them); 0 when the opinion numbers
    none (the section then printed with no number)."""
    found = [(level, int(_SECTION_RE.match(line).group(4))) for line in (text or "").splitlines()
             for level in [_section_level(line)] if level is not None]
    if not found:
        return 0
    top = min(level for level, _ in found)
    return max(n for level, n in found if level == top) + 1
