"""v79.19.36 (Flav, 3 Dec): the line decision, rebuilt -- the analysis step as one short call over at most six ordered
candidates (flag LINE_STEP, default on; off: 79.19.35.1's step, analysis_step.analyse). Data: data/line_step.json.

A. Candidates (line_candidates), after the records, ordered, at most «max_candidates» (6): (1) the settled charge
   (posture.choose_charge's, the input's «settled_charge»; the civil part's: its pretesa's claim article); (2) the
   istituto / pretesa claim article (analysis_step.institution_claim: «articles»); (3) the matter map's articles
   (matter_floor: data/matter_floor.json) for the matters the case's words name, each matter's by its rulings, at most
   «max_matter_floor» (2) of them; (4) the
   frame's contract-type article (opinion_writer.contract_type); (5) the grade-3 records by the reranker's place
   (opinion_writer.no_road_order's key: rerank, then the fused rank, then the records' order), to fill. Each a fitted
   norm of the input -- never a remedy / general-part one (analysis_step.never_line), never one the fit verifiably said
   «no» to -- once: {"id" C1.., "article", "rubrica", "text" (the record's, cut at «max_text_chars»), "grade", "road"}.
   The other grade-3 records (at most «max_others») are listed by id (R1..) and rubrica only. Logged «line_candidates».
   v79.19.36 (hole 1, Flav): the others are every record graded 2 or 3 the fit did not refuse (never a remedy /
   general-part one, as the candidates), grade 3 first, each grade by the reranker's place -- the .35 dry run lost three
   grade-2 key leads (2103, 699 c.p., 484) for want of a road.
B. The step (analyse): one call -- the facts (S-ids), the quesiti, the candidates -- answered with a JSON array only,
   [{id, ruolo: linea | subordinata | esclusa, perché}], max_tokens «max_tokens» (450: 79.19.39.3 addendum, row 197 --
   300 was reached in one answer in ten on the 8 Dec review; ~1 s more). parse_roles reads it strictly
   (the whole reply one array, a ```json fence the only wrapping allowed; every item an object with a string id, a
   ruolo of the three and a string perché); checked: an id neither a candidate's nor a listed record's is dropped
   (line_step_bad_id), a listed record is «altro» (line_step_altro), exactly one «linea» must remain -- else the reply
   is malformed. One retry with the same input (the reserve's time left); then candidate 1 leads (stato FALLBACK_STATO,
   «regola» FALLBACK_RULE, tesi analysis_step.FALLBACK_TESI on its rubrica). The prompt's ordering rule: a line founded
   on a right already acquired ranks before one that asks the court to constitute a right.
   v79.19.36 (the replay of 3 Dec): roles for the C candidates only -- an R id only to name one as «linea» or
   «subordinata» (an R «esclusa» ignored, line_step_ignored); a cut-off reply -- its array never closed -- read up to its
   last complete item (parse_reply, line_step_truncated), still exactly one «linea»; every «subordinata» kept in the
   reply's order (the analysis' SUBORDINATES, «linea_subordinata» the first). max_tokens then 300 (450 from 79.19.40).
   v79.19.36 (row 152 in this step): an id written as an article («640 c.p.», «A640cp», an element or period id of it)
   is read as its candidate's or listed record's id (line_step_id_read), never dropped; a failed step's lead is the
   charge's candidate (the settled charge's road, else the article the text names), else candidate 1
   (fallback_candidate) -- as analysis_step.settled_line / charge_form_line.
   Downstream as before: the result has analysis_step.analyse's keys (status, error, analysis, counters, prompt_hash,
   seconds, calls, reasons, rejected) and «line_step» {candidates, others, roles, lead, subordinate, fallback,
   tokens_out}; the analysis has finish's keys -- the lines (stato analysis_step.VERIFIED, tesi the model's perché), the
   remedies, the side -- its «elementi» the lines' elements with the records' own verdicts (record_elements: «provato»,
   «contestato» or «da_provare», origine «record»); the view's general-part section and the rulings check unchanged.
C. Budget: the step's «reserve_s» (25 s) reserved before retrieval runs -- the call and the retry within it, whatever
   round 1 took; the retrieval's budget is «answer_target_s» less it (reserve_log, logged «step_reserve» at round 1's
   start by interactive_flow.analyse_case).
D. v79.19.36.1 (Flav, 3 Dec, after the 79.19.36 review). The input: each candidate's fit verdict -- sì / no / dipende,
   «non verificato» for none verified -- and the S-ids its judgment cited with their sentences (fit_note: at most
   «max_fit_chars», inside the candidate's «max_text_chars»: the record's text gets the rest); the client's side first
   (side_text). The matter map's places only for a matter among the frame's matters (matter_floor.in_frame on
   frame_matters_of). The listed records: the «max_others» (8) best by the reranker's place. For an accused
   (accused: side «difesa», a penal frame) the case's general-part section's fitted articles graded 2+ are «difesa»
   candidates D1.. (defence_candidates, at most «max_defences»); the step may name one «linea difensiva» (DIFENSIVA;
   check_roles) -- the analysis' DEFENCE_LINE, which the relabel makes the «Linea difensiva» and the writer gets first
   with the status «linea difensiva» (opinion_writer.material / status_line, row 153). The institution_claim event
   logged as the old step logs it (claim_log), kept in the analysis; the call streamed with its token counts
   (analysis_step.STREAM_USAGE), so «tokens_out» is the server's.
E. v79.19.36.2 (Flav, 3 Dec). The «addebito definito» slot only on a penal frame (candidate_order): on any other frame
   the settled charge -- the first read's hypothesis -- is no candidate by that road; it enters as any record, by its
   grade and the reranker's place. A civil frame's order: the claim article (the rule fired: «institution_claim»), the
   map's articles (at most 2), the contract-type article, the grade-3 records by the reranker's place; a penal frame's
   as before. Logged «line_candidate_order» {frame, order, settled_charge, settled_as (its C / R id, "" none),
   candidates}; the trace carries «frame» and «order». The system text rewritten to the brief's principles (the
   client's side, what a lawyer would sign, the elements the facts already satisfy, a right held before one to be
   constituted, an accused's defence, the fit's verdict as evidence; no example case), the reply's format unchanged. A
   «no» the fit line shows carries the judgment's one sentence (fit_note, the same room).
   79.19.40 (row 200): (a) check_roles refuses a «linea» on any norm whose fit is «no», verified or not (said_no;
   «fit_said_no»), a C or an R id alike, as for the verified «no»: the retry's note on the first attempt (label
   «retry_fit_no_unverified»), «esclusa» on the retry; the charge so judged is not fixed nor forced (why «fit_no»), the
   failed step's fallback takes it last. (b) The R list leaves out an unverified «no» (logged «line_others_fit_no»).
   79.19.40.1: neither (a) nor (b) applies to the settled charge's candidate or to an article the user names
   (no_rule_exempt; the input's «user_named») -- it leads unless its fit is a verified «no», as on 79.19.38.
   Addendum (Flav, 3 Dec): a «no» not verified reads «no (non verificato); motivo: …». A norm the fit verifiably said
   «no» to is a candidate (C, by its road; never a listed record nor a «difesa» one) with its reason; the step may give
   it «subordinata» only -- a «linea» on it refused and retried once (FitNoLine), the retry's read as «esclusa»; a
   failed step's lead is never one (fallback_candidate); row 125 unchanged. The retry after such a refusal ends its
   message with one line naming the candidate (retry_messages, label «retry_fit_no»; trace «retry_note»). Each such item logged «line_over_fit_no»
   {id, article, ruolo, outcome, fit_reason, perche}, counted line_step_over_fit_no, kept in the trace.
F. 79.19.37.1 (Flav, 4 Dec; rows 172-173 of the 4 Dec review). Row 172: on a penal view the «addebito definito»
   candidate is the «linea» unless the fit verifiably said «no» to it (fixed_charge) -- for every client, not only an
   accused (row 168). The message says so in one line (label «charge_fixed»; an accused's adds the «linea difensiva»);
   the reply assigns the other candidates «subordinata» or «esclusa» and the D candidates the «linea difensiva»: its
   «linea» on another C or R id is read as «subordinata» (check_roles «demoted»), its own role for the charge kept in
   the log only (a role other than «linea»: the charge is the «linea» all the same, «charge_forced», the thesis
   FALLBACK_TESI). Logged «charge_fixed» {id, article, fixed, why, said, said_perche, demoted, forced, status} -- also
   when the charge is not fixed (why «fit_no»); counted line_step_charge_fixed, line_step_demoted. A verified «no» on
   the charge: the step chooses the «linea» as before (row 125). Row 173: the «difesa» candidates only from
   data/defence_articles.json (defence_listed: the c.p. general-part articles that may be a «linea difensiva»; the
   aggravanti, the recidiva, the concorso di persone, the querela and the sentencing rules are not in it) -- a
   general-part record graded 2+ that is not listed is no D candidate (logged «line_defence_unlisted», counted
   line_step_defence_unlisted); analysis_step.in_defence_set (the grading) and the general-part section unchanged.
G. 79.19.40.20 (item 2b, no behaviour change): with ARTICLE_TRACE on, the trace keeps «given» (given_list: the entries
   the message lists, in its order -- C, D, R -- each as shown, with the order's key not sent) and «replies» (every
   attempt's raw reply, its status and error); article_trace.line_steps carries them into the answer's record.
H. 79.19.40.21 (item 2, LINE_LIST_ORDER, default true): the list ordered by grade, fit and reranker place, a «no» only
   with fewer than three others, the rito's procedure articles out, an R record never the «linea» (refused, retried,
   then C1), the act's substantive rules only -- see LIST_FLAG.
I. 79.19.40.22 (LINE_LIST_ORDER): every record graded 3 with the fit's verified «sì» (fit_si) a C candidate whatever
   brought it -- one pool of every road's article and every grade-3 record, the list's order, the first six slots
   (a settled charge or challenged act past them joins); two of one Capo (the input's «capi») one slot, shown together
   (grouped, label «same_capo»); the trace's «left_out» (left_out) the rule that kept each graded record out.
J. 79.19.40.24 (LINE_LIST_ORDER, a penal rito: penal_view): only an offence (offence) a C candidate; a matter map's
   candidate of a Titolo no graded offence is in (titolo_of) out; a «linea» on a non-offence refused (NonOffenceLine),
   retried once (label «retry_non_offence»), then the best-placed offence candidate leads.
K. 79.19.40.28 (NOTE_LEAD, distinction_notes): an applied note's «lead» articles (inp «distinction» «lead») C candidates
   whatever the fit said (road «note_lead», marked «note_lead»; a «no» never held back, never cut from the six; label
   «note_lead_fit» after its judgment); check_roles lets one take the «linea» or «subordinata» over a «no» (logged
   «line_note_lead»). The step chooses. 79.19.40.29 (2a): a remedy-set lead (never_line) offered too.
L. 79.19.40.29 (NOTE_LEAD_ONLY): with a note's lead offered the «linea» is one of them -- another refused once
   (NoteLeadLine, label «retry_note_lead»), then a lead candidate set as the «linea» (the model's «subordinata» lead
   first), the model's «linea» «subordinata»; a failed step leads with the first lead candidate. (ATTEMPT_EXPOSURE)
   a penal view's message asks «tentato» of the «linea» (label «attempt_field»; attempt_asked), kept on the lead.
M. 79.19.40.53 (NOTE_BRANCHES, distinction_notes): the chosen branch's lead is a note lead (K, L; marked
   «note_branch_lead»); the leads of the note's other branches (and a second note's chosen one: inp «distinction»
   «subordinate») C candidates whatever the fit said (road BRANCH_SUB_ROAD, marked «note_sub»), never the «linea» --
   one named so read as «subordinata» (logged «line_note_branch_sub»), the chosen branch's lead set as the «linea» when
   no other remains, and never a failed step's lead. Every earlier rule first (a fixed charge leads).
N. 79.19.40.55 (NOTE_BRANCH_BOUND, distinction_notes): an applied note with branches and none chosen bounds the line --
   its leads (inp «distinction» «bound», by fused rank) C candidates whatever the fit said (marked «note_bound», kept
   in the six, «linea» over a «no» as a lead); check_roles («bound»): the «linea» one of them -- another named so is
   «subordinata» and the first bound lead in the reply's order (none «esclusa»: the first by fused rank) takes its
   place, no retry; every earlier rule first (a fixed charge or act, the charge forced, a penal view's offence).
   LINE_FALLBACK_NOTE (default false): a failed step, or one that gives no lead, with a note applied leads with a
   chosen branch's lead, else a note «lead», else the first bound lead -- never over a fixed charge, act or element
   lead, a penal view's non-offence, a branch not settled; none: as before. Both fill the answer's record
   (distinction_notes: note_branch_bound, line_fallback_note).
O. 79.19.40.55.1 (Repair 1, under NOTE_LEAD / NOTE_BRANCHES / NOTE_BRANCH_BOUND): a note's lead (a chosen branch's, a
   bound one, a note-level one) the corpus holds is a C candidate whatever retrieval returned and whatever the fit said
   -- a record's norm, else a norm with no record from its row (inp «distinction» «lead_norms»: «no_record», «fed_source»
   «nota di distinzione»); only a role rule keeps it from the «linea» (lead_rule: a fixed charge or act, a non-offence
   on a penal view -- an accused's general part, a c.c. article beside a civil view of its own --, heavier than the
   charge). (Repair 2) check_roles reads a branch not settled named «linea» as «subordinata» only when the chosen
   branch's lead is among the candidates; otherwise the model's «linea» stands, logged «line_note_branch_sub» with
   outcome BRANCH_SUB_KEPT.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _flag_enabled

FLAG = "LINE_STEP"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "line_step.json")
LINEA, SUBORDINATA, ESCLUSA = "linea", "subordinata", "esclusa"
DIFENSIVA = "linea difensiva"               # v79.19.36.1: an accused's defence line, a D candidate only
RUOLI = (LINEA, SUBORDINATA, ESCLUSA, DIFENSIVA)
_RUOLO_SPELLINGS = {"linea_difensiva": DIFENSIVA, "difensiva": DIFENSIVA}     # read as DIFENSIVA
FIT_WORDS = ("si", "no", "dipende")         # v79.19.36.1: the fit's verdicts the step is told ("" not verified)
FALLBACK_STATO = "candidato_1"              # the call failed twice: candidate 1 leads
FALLBACK_RULE = "line_step_fallback"
RECORD_ORIGIN = "record"                    # an element's verdict read from its record
COUNTERS = ("line_step_candidates", "line_step_others", "line_step_bad_id", "line_step_altro", "line_step_retried",
            "line_step_fallback", "line_step_tokens_out",
            "line_step_id_read",             # v79.19.36 (row 152): an id written as an article, read as its candidate's
            "line_step_truncated",           # a cut-off reply read up to its last complete item
            "line_step_ignored",             # an R id given «esclusa» (the R ids name a line only)
            "line_step_subs_dropped",        # 3 Dec review (row 158): a «subordinata» beyond the bounds
            "line_step_defences",            # v79.19.36.1: an accused's general-part candidates offered (D ids)
            "line_step_defence",             # one named «linea difensiva»
            "line_step_defence_ignored",     # a D id «esclusa» or a second one; a C / R id given «linea difensiva»
            "line_step_over_fit_no",         # v79.19.36.2: a verified-«no» candidate given «linea» or «subordinata»
            "line_step_charge_fixed",        # 79.19.37.1 (row 172): the «addebito definito» candidate fixed as «linea»
            "line_step_demoted",             # its reply's «linea» on another C / R id, read as «subordinata»
            "line_step_defence_unlisted",    # (row 173): a general-part record graded 2+ not in defence_articles.json
            "line_step_record_lead",         # 79.19.40.21 (item 2c): the retry named an R record the lead: C1 led
            "line_step_non_offence_lead",    # 79.19.40.24 (item 1c): the retry named a non-offence: an offence led
            "line_step_note_lead_only",      # 79.19.40.29 (part 2b): a «linea» off the note's lead, refused or set
            "line_step_note_lead_fallback")  # 79.19.40.29 (part 2b): a failed step led with the note's lead
DEFENCE_FILE = os.path.join(os.path.dirname(DATA_FILE), "defence_articles.json")
# 4 Dec review (row 176): the charge's rules that are a supposition of the first reading or of the frame, not a charge
# someone made (interactive_flow.CHARGE_STOPS_METHOD's other side, 79.19.4 rule 3) -- never fixed as the «linea»
HYPOTHESIS_RULES = ("read_hypothesis", "case_frame")
_CONFIG: Dict[str, Any] = {}
_DEFENCES: Dict[str, Any] = {}
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def enabled() -> bool:
    return _flag_enabled(FLAG, default=True)


# 79.19.40.21 (item 2, LINE_LIST_ORDER, default true): the step's list -- (a) the C candidates ordered by grade, then
# the fit (sì, dipende, not verified, no), then the reranker's place, whatever road brought them; a «no» listed only
# when fewer than three others are; (b) the rito's procedure articles never a candidate nor a listed record; (c) an R
# record (no text shown) never the «linea»: refused, retried once, then the first C candidate leads; (d) the
# challenged act's road gives its substantive rules only (a procedural code's or law's article never), and the intake
# records the removing act when one act removes another (intake.read_act). False: 79.19.40.20's list.
LIST_FLAG = "LINE_LIST_ORDER"
FIT_ORDER = {"si": 0, "dipende": 1, "": 2}          # «no» last (3)
MIN_NOT_NO = 3


def list_order() -> bool:
    return _flag_enabled(LIST_FLAG, default=True)


LEAD_ONLY_FLAG = "NOTE_LEAD_ONLY"
# 79.19.40.53 (NOTE_BRANCHES): the road of a note's branch not settled by the facts -- a subordinate candidate only
BRANCH_SUB_ROAD = "nota di distinzione: ramo non accertato dai fatti, al più «subordinata»"          # «bozza»
# 79.19.40.55 (NOTE_BRANCH_BOUND): the road of a bounding note's lead -- the «linea» is one of them
BOUND_ROAD = "nota di distinzione: la linea è uno dei rami della nota"                               # «bozza»
BOUND_EVENT = "line_note_bound"
RECOMMENDED_ROAD = "nota di distinzione: raccomandata"          # 79.19.40.62 (NOTE_AUTHORITY)  # «bozza»
BRANCH_SUB_EVENT = "line_note_branch_sub"
# 79.19.40.55.1 (Repair 2): a branch not settled named «linea» while the chosen branch's lead is not offered -- kept
BRANCH_SUB_KEPT = "tenuta: ramo scelto non offerto"                                                  # «bozza»
# 79.19.40.55.1 (Repair 1): the role rules that keep a note's lead from the «linea» (logged, distinction_notes
# note_branches «held» «why_not_held»)
LEAD_RULE_HEAVIER = "regola di ruolo: più grave dell'addebito"                                     # «bozza»
LEAD_RULE_NON_OFFENCE = "regola di ruolo: non è un reato (vista penale)"                           # «bozza»
LEAD_RULE_CHARGE = "regola di ruolo: addebito fissato (art. {article})"                            # «bozza»
LEAD_RULE_ACT = "regola di ruolo: atto impugnato fissato (art. {article})"                         # «bozza»
# 79.19.40.55 (LINE_FALLBACK_NOTE, default false): a failed line step, or one with no lead, takes the note's line
FALLBACK_NOTE_FLAG = "LINE_FALLBACK_NOTE"
# 79.19.40.69 (LINE_FIXED_AS_HINT, default off): fixed_charge, fixed_act and analysis_step.frame_charge_line keep their
# line in the message as a hint -- check_roles no longer demotes the model's «linea» nor drops the fixed id's own role,
# view no longer replaces the lead; a lead other than the fixed one logged HINT_EVENT {fixed, lead, where}
HINT_FLAG = "LINE_FIXED_AS_HINT"
HINT_EVENT = "line_hint_departure"


def fixed_as_hint() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(HINT_FLAG, False)


# 79.19.40.74 (4, CHARGE_GUARD, default off): the lead is not fixed on a charge the grader gave 1 or lower with no
# verified fit, nor on one brought against someone other than the client -- the step chooses, the charge is a hint
# (GUARD_HINT in the message; analysis_step.view does not put it back as the lead; row 168's forced charge not applied).
# r2477 (e4): the frame's charge 336 c.p., grade 1, fixed as the lead; 319-ter c.p. marked «esclusa». The charge:
# the verified frame charge's first article (an accused), else the settled charge. «Against someone other than the
# client»: the charge's case sentences name a party of the frame other than the client and do not name the client
# (case_frame.name_found). The input's «charge_guard» {article, why, grade, fit} (guard_input, from
# analysis_step.inputs); logged «charge_guard». Off: nothing read.
GUARD_FLAG = "CHARGE_GUARD"
GUARD_KEY = "charge_guard"
GUARD_GRADE, GUARD_NOT_CLIENT = "grado basso senza giudizio verificato", "addebito rivolto ad altri"     # (log)
GUARD_HINT = ("{id} (art. {article}) è l'addebito indicato nel caso, ma non è fissato come «linea»: tienine conto e "  # «bozza»
              "scegli la «linea» tra i candidati sui fatti.")


def guard_on() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(GUARD_FLAG, False)


def guard_input(state: Dict[str, Any], inp: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.74 (4): the guard on the input's charge ({} when it holds): {article, why, grade, fit, against}."""
    if not guard_on():
        return {}
    A = _A()
    charge = next((str(x) for x in inp.get("frame_charge") or [] if x), "") or str(inp.get("settled_charge") or "")
    if not charge:
        return {}
    records = state.get("records") or {}
    rec = next((r for label, r in records.items() if isinstance(r, dict) and A.same_article(label, charge)), None)
    grade = rec.get("grade") if isinstance(rec, dict) else None
    fit = ""
    try:
        fits = A.fit_verdicts(state)
        from . import interactive_flow as flow
        fit = str(fits.get(flow._key(flow._parse_label(charge))) or "")
    except Exception:           # noqa: BLE001 -- no verdict read: none verified
        fit = ""
    why, against = "", []
    if isinstance(grade, int) and grade <= 1 and not fit:
        why = GUARD_GRADE
    else:
        against = charge_against_others(state)
        if against:
            why = GUARD_NOT_CLIENT
    out = {"article": charge, "why": why, "grade": grade, "fit": fit, **({"against": against} if against else {})}
    _log(GUARD_KEY, out)
    return out if why else {}


NOTE_TEXTS_KEY = "note_texts"           # the input: {article: its text} for the norms that came with none
NOTE_ROAD_PREFIX = "nota di distinzione"   # every note road («nota di distinzione», «…: linea», BOUND_ROAD)


def empty_norm_texts(state: Dict[str, Any], norms: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """79.19.40.74 (4): {article: the text of its rows in the answer} for each input norm with no text -- a candidate a
    note's road brings carries its article text (r2477: 319-ter c.p. reached the step by the note's road with
    «text_chars» 0)."""
    from . import interactive_flow as flow
    empty = [str(n.get("article") or "") for n in norms if isinstance(n, dict) and n.get("article")
             and not str(n.get("text") or "").strip()]
    if not empty:
        return {}
    try:
        rows = flow._restored_rows(state.get("rows") or [])
    except Exception:           # noqa: BLE001 -- no rows read: no text
        return {}
    out: Dict[str, str] = {}
    for label in empty:
        try:
            key = flow._key(flow._parse_label(label))
        except Exception:       # noqa: BLE001
            continue
        text = " ".join(" ".join(str((r.get("s") or {}).get("plain_text") or "").split())
                        for r in rows if r.get("_article") and flow._key(r["_article"]) == key).strip()
        if text:
            out[label] = text
    return out


def charge_against_others(state: Dict[str, Any]) -> List[str]:
    """79.19.40.74 (4): the frame parties (not the client) the charge's case sentences name, when they do not name the
    client; [] otherwise (no frame, no client, no charge sentence, or the client named)."""
    from . import case_frame
    held = case_frame.held(state) if case_frame.enabled() else None
    frame = case_frame._frame(held) if held else {}
    client = case_frame.bound(state, "cliente") if frame else None
    if not frame or not client:
        return []
    charges = frame.get("addebito_o_domanda")
    items = charges if isinstance(charges, list) else [charges]
    said = " ".join(" ".join(str(x) for x in (c.get("citazione") or [])) or str(c.get("frase") or "")
                    for c in items if isinstance(c, dict))
    if not said.strip() or case_frame.name_found(said, client):
        return []
    others = [str(p.get("nome") or "") for p in frame.get("parti") or [] if isinstance(p, dict)
              and p.get("nome") and not case_frame.same_party(p.get("nome"), client)]
    return [x for x in others if case_frame.name_found(said, x)]
FALLBACK_NOTE_BRANCH, FALLBACK_NOTE_LEAD, FALLBACK_NOTE_BOUND = "ramo", "lead", "vincolo"


def fallback_note_on() -> bool:
    return _flag_enabled(FALLBACK_NOTE_FLAG, default=False)


def attempt_asked(inp: Dict[str, Any]) -> bool:
    """79.19.40.29 (part 3a): the step asks whether the lead offence is attempted -- ATTEMPT_EXPOSURE on
    (lawyer_method.attempt_exposure) and a penal view (penal_view); off: the message and the reply as on .28."""
    from . import lawyer_method
    return lawyer_method.attempt_exposure() and penal_view(inp)


def note_lead_only() -> bool:
    """79.19.40.29 (part 2b, NOTE_LEAD_ONLY, default true): with a note's lead offered, the «linea» is one of them."""
    return _flag_enabled(LEAD_ONLY_FLAG, default=True)


def procedural(label: Any) -> bool:
    """(d) an article of a procedural code or procedure law (opinion_writer.procedure_article)."""
    from . import opinion_writer
    try:
        return opinion_writer.procedure_article(str(label or ""))
    except Exception:           # noqa: BLE001 -- unreadable: not procedural
        return False


def act_articles(act: Dict[str, Any], inp: Optional[Dict[str, Any]] = None) -> List[str]:
    """The challenged act's articles the step may take -- with LINE_LIST_ORDER its substantive rules only (d).
    79.19.40.46 (part 2, REMEDY_BY_FUNCTION): a procedure article the fit classed a remedy is taken too."""
    from . import established
    arts = [str(a) for a in (act or {}).get("articles") or []]
    return [a for a in arts if not procedural(a) or established.remedy_norm(inp, a)] if list_order() else arts


def rito_article(n: Optional[Dict[str, Any]], inp: Dict[str, Any]) -> bool:
    """(b) the norm entered by the rito's road (analysis_step.inputs: «rito_procedure») or is one of the rito's
    procedure articles (the input's «rito_procedure»)."""
    if not isinstance(n, dict):
        return False
    return bool(n.get("rito_procedure")) or any(_A().same_article(n.get("article"), x)
                                                for x in inp.get("rito_procedure") or [])


def fit_rank(c: Dict[str, Any]) -> int:
    """(a) sì 0, dipende 1, not verified 2, «no» (verified or not, unless exempt) 3."""
    if c.get("fit_no") or c.get("fit_said_no"):
        return 3
    return FIT_ORDER.get(str(c.get("fit") or ""), 2)


def fit_si(n: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.22 (item 1b): the fit's verified «sì» on the norm -- its «fit_check» verified «si», else its «fit»
    (analysis_step.fit_verdicts: verified judgments only)."""
    if not isinstance(n, dict):
        return False
    check = n.get("fit_check") if isinstance(n.get("fit_check"), dict) else None
    if check is not None:
        return check.get("state") == "verified" and str(check.get("fit") or "") == "si"
    return str(n.get("fit") or "") == "si"


def capo_key(label: str, inp: Dict[str, Any]) -> tuple:
    """79.19.40.22 (item 1c): (code, Capo) of a candidate -- the input's «capi» (state «units»); an article with no
    Capo known is its own group."""
    capo = str((inp.get("capi") or {}).get(label) or "")
    return (_A().art_parts(label)[1], capo) if capo else ("", label)


def grouped(cands: Sequence[Dict[str, Any]], inp: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """79.19.40.22 (item 1c): the candidates in groups of one Capo, each group at its first member's place, its members
    in the given order."""
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for c in cands:
        groups.setdefault(capo_key(c["article"], inp), []).append(c)
    return list(groups.values())


def list_key(c: Dict[str, Any], places: Dict[str, Any], order: Dict[str, int]) -> tuple:
    """(a) grade (higher first, ungraded last), the fit (fit_rank), the reranker's place (_place). 79.19.40.42 (part
    1): a verified charge's articles first, in the charge's order («charged_at»)."""
    g = c.get("grade")
    first = (0, int(c.get("charged_at") or 0)) if c.get("charged") else (1, 0)
    return first + (-g if isinstance(g, int) else 1, fit_rank(c)) + _place(c["article"], places, order)


# 79.19.40.45 (part 1, LINE_FROM_APPROVED: fit_feed.line_from_approved): every article the fit approved before the line
# step is a candidate -- one pool, sorted by pool_key, APPROVED_SLOTS slots; logged «line_pool». Part 2
# (CHARGE_GUESS_OPEN): a guessed charge (no charge verified by the frame) enters by GUESS_ROAD, never fixed. Part 3
# (LINE_FALLBACK_APPROVED): the re-ask lists the candidates still allowed as «linea»; a second invalid reply leads with
# the first verified «sì», else the first «dipende», else candidate 1 (logged «fallback_by»). Lines «bozza».
APPROVED_SLOTS = 8
VERDICT_ORDER = {"si": 0, "dipende": 1}         # then not judged (2)
GUESS_ROAD = "ipotesi della prima lettura"
APPROVED_ROAD = "giudizio di applicabilità «{fit}»"
FED_ROAD = "giudizio di applicabilità «{fit}»: {source}"
ALT_ROAD = "alternativa all'ipotesi: {fit}"
NO_CHARGE_NOTE = ("Nessun addebito è stato formulato: l'ipotesi della prima lettura non è fissata. Scegli come «linea» "
                  "la qualificazione dei fatti che le frasi sostengono, tra i reati candidati C.")
FALLBACK_FLAG = "LINE_FALLBACK_APPROVED"
ALLOWED_NOTE = "Possono essere la «linea»: {ids}."
REFUSED_NOTE = "{id} può essere solo «subordinata» o «esclusa»."
FALLBACK_SI, FALLBACK_DIPENDE, FALLBACK_FIRST = "si", "dipende", "candidato_1"
NOT_CHARGED = "non contestato"              # 79.19.40.45.1 (part 1): line_pool's «why» for an offence the charge lacks
FALLBACK_NONE = "nessuna"                   # 79.19.40.45.1 (part 2): no candidate may be the «linea» -- step not called
POOL_EMPTY_EVENT = "line_pool_empty"
ROLES_MISSING_NOTE = ("Nella risposta precedente la «linea» era {lead} e mancavano il ruolo e il perché di: {ids}. "
                      "Rispondi di nuovo indicando il ruolo e il perché di ogni candidato C, e conferma o cambia la "
                      "«linea» alla luce di questi.")


def from_approved() -> bool:
    from . import fit_feed
    return fit_feed.line_from_approved()


def guess_open() -> bool:
    from . import fit_feed
    return fit_feed.charge_guess_open()


def fallback_approved() -> bool:
    return _flag_enabled(FALLBACK_FLAG, default=False)


def guess_road_on() -> bool:
    """79.19.40.45 (part 2a) CHARGE_GUESS_OPEN, 79.19.40.46 STATED_ONLY (part 1) or LINE_BY_ELEMENTS (part 3b: only
    something stated leads as on .44): a guess takes the road «ipotesi della prima lettura», never fixed."""
    from . import established
    return guess_open() or established.stated_only() or established.line_by_elements()


def stated_gate() -> bool:
    """79.19.40.46 (part 1): STATED_ONLY -- a rule that read a guess as stated applies to a stated charge only."""
    from . import established
    return established.stated_only()


def guessed(inp: Dict[str, Any]) -> bool:
    """Part 2: CHARGE_GUESS_OPEN on (79.19.40.46: or STATED_ONLY, LINE_BY_ELEMENTS -- guess_road_on), no charge
    verified by the frame (the input's «frame_charge»: every article of it, read or not) and a charge read all the same
    (the settled charge, the readings' offences) -- each is a guess."""
    return guess_road_on() and not inp.get("civil_view") and not [x for x in inp.get("frame_charge") or [] if x] and \
        bool(inp.get("settled_charge") or inp.get("read_charges"))


def verdict_of(n: Optional[Dict[str, Any]]) -> str:
    """Part 1b: «si» / «dipende» for a norm the fit approved (its fit_check verified or verified weak: fit_feed.approved),
    "" otherwise (not judged, unverified, «no»)."""
    from . import fit_feed
    if not isinstance(n, dict):
        return ""
    check = n.get("fit_check") if isinstance(n.get("fit_check"), dict) else None
    if check is None:
        return str(n.get("fit") or "") if str(n.get("fit") or "") in fit_feed.APPROVED else ""
    return fit_feed.approved(check)


def pool_key(c: Dict[str, Any], places: Dict[str, Any], order: Dict[str, int], fed: Dict[str, int]) -> tuple:
    """Part 1c: a stated charge first (in the charge's order); then the verdict (sì, dipende, not judged); inside a
    verdict the grade (3, 2, none), then the existing place key (_place); an article with no place after those with
    one, in the feed's order."""
    g = c.get("grade")
    first = (0, int(c.get("charged_at") or 0)) if c.get("charged") else (1, 0)
    grade = {3: 0, 2: 1}.get(g, 2) if isinstance(g, int) else 2
    placed = 0 if c["article"] in places else 1
    return first + (VERDICT_ORDER.get(str(c.get("verdict") or ""), 2), grade, placed) + \
        _place(c["article"], places, order) + (fed.get(c["article"], 0),)


def config() -> Dict[str, Any]:
    if not _CONFIG:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _CONFIG.update(json.load(fh))
    return _CONFIG


def reserve_s() -> float:
    return float(config().get("reserve_s") or 25)


def reserve_log() -> Dict[str, Any]:
    """C: {"reserve_s", "answer_target_s", "retrieval_budget_s"} -- the step's seconds reserved before retrieval runs."""
    target = float(config().get("answer_target_s") or 240)
    return {"reserve_s": reserve_s(), "answer_target_s": target, "retrieval_budget_s": round(target - reserve_s(), 1)}


R_LINE_PREFIX = "- Gli «Altri articoli di grado 2 o 3» (R)"
PAIRS_BLOCK_KEY = "pairs_block"     # 79.19.40.48 (ARTICLE_PAIRS, part 2): the input's block, set by analyse


def prompt_system() -> str:
    """The system prompt; 79.19.40.21 (item 2c, LINE_LIST_ORDER): the R line says an R id is never the «linea»
    («prompt_r_ordered»)."""
    lines = list(config()["prompt_system"])
    if list_order() and config().get("prompt_r_ordered"):
        lines = [str(config()["prompt_r_ordered"]) if str(x).startswith(R_LINE_PREFIX) else x for x in lines]
    return "\n".join(lines)


def prompt_hash() -> str:
    return hashlib.sha256(prompt_system().encode("utf-8")).hexdigest()[:12]


def request_kwargs() -> Dict[str, Any]:
    """The fit's kwargs (temperature 0, thinking off) with this step's reply budget."""
    from . import applicability
    out = dict(applicability.base_kwargs())     # 79.19.40.38 (part 1): never the fit's json_object -- the reply is an array
    out["max_tokens"] = int(config().get("max_tokens") or 450)
    return out


def _A():
    from . import analysis_step
    return analysis_step


_QUIET: "contextvars.ContextVar[bool]" = contextvars.ContextVar("line_step_quiet", default=False)


@contextlib.contextmanager
def quiet():
    """79.19.40.23: line_candidates read without its log lines (distinction_notes.apply reads the candidates once more
    before the step)."""
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


def _log(event: str, data: Dict[str, Any]) -> None:
    if _QUIET.get():
        return
    _A()._log(event, data)


def defence_list() -> Dict[str, Any]:
    """79.19.37.1 (row 173): data/defence_articles.json -- the c.p. general-part articles that may be a «linea
    difensiva» («articles»: [{article, rubrica, gruppo, perche}]) and the groups left out («excluded»)."""
    if not _DEFENCES:
        with open(DEFENCE_FILE, encoding="utf-8") as fh:
            _DEFENCES.update(json.load(fh))
    return _DEFENCES


def defence_listed(label: Any) -> bool:
    """79.19.37.1 (row 173): the label is a c.p. article of defence_list's «articles» (read by analysis_step.art_parts:
    «62-bis c.p.», «62bis cp», «A62biscp»)."""
    A = _A()
    number, code = A.art_parts(label)
    return code == "cp" and number in {A._in_num(a.get("article")) for a in defence_list().get("articles") or []
                                       if isinstance(a, dict)}


# --- A. the candidates ------------------------------------------------------------------------------------------------

def _place(label: str, places: Dict[str, Any], order: Dict[str, int]) -> tuple:
    p = places.get(label) or {}
    rr, fr = p.get("rerank"), p.get("fused_rank")
    return (rr if isinstance(rr, (int, float)) else float("inf"),
            fr if isinstance(fr, (int, float)) else float("inf"), order.get(label, len(order)))


def _matter_articles(text: str, frame_matters: Any = None) -> List[Tuple[str, str]]:
    """(3): [(article, matter name)] -- the matter map's articles for the matters the words name, each by its rulings.
    v79.19.36.1 (row 166): only a matter among the frame's matters (matter_floor.in_frame: its family; no frame matter
    known: every one); the others logged «line_matter_off_frame»."""
    from . import matter_floor
    out: List[Tuple[str, str]] = []
    off: List[str] = []
    for mid in matter_floor.matters_of(text):
        if not matter_floor.in_frame(mid, frame_matters):
            off.append(mid)
            continue
        m = (matter_floor.data().get("matters") or {}).get(mid) or {}
        arts = sorted((m.get("articles") or {}).items(), key=lambda kv: -(kv[1] or 0))
        out += [(label, str(m.get("name") or mid)) for label, _ in arts]
    if off:
        _log("line_matter_off_frame", {"matters": off,
                                       "families": sorted(matter_floor.frame_families(frame_matters))})
    return out


def frame_matters_of(inp: Dict[str, Any], text: str) -> List[Dict[str, Any]]:
    """v79.19.36.1: the input's «frame_matters», else analysis_step.frame_matters on its frame, its sentences and its
    settled charge (as interactive_flow reads them for the step); [] when unreadable."""
    if isinstance(inp.get("frame_matters"), list):
        return inp["frame_matters"]
    try:
        return _A().frame_matters(inp.get("frame"), text, str(inp.get("settled_charge") or inp.get("charge") or ""))
    except Exception:           # noqa: BLE001 -- no frame matter known: the map as released
        return []


def _book(inp: Dict[str, Any]) -> Tuple[List[str], Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Any],
                                        Dict[str, int]]:
    """(the norms' labels, {label: norm}, {label: grade}, the places, {label: input order}) of the input."""
    norms = [n for n in inp.get("norms") or [] if n.get("article")]
    labels = [n["article"] for n in norms]
    grades = {str(g.get("article")): g.get("grade") for g in inp.get("graded") or [] if isinstance(g, dict)}
    places = inp.get("places") or {}
    for label, p in places.items():
        if isinstance(p, dict) and isinstance(p.get("grade"), int):
            grades.setdefault(label, p["grade"])
    return labels, {n["article"]: n for n in norms}, grades, places, {label: i for i, label in enumerate(labels)}


def fit_note(n: Dict[str, Any], inp: Dict[str, Any], room: int) -> Tuple[str, str, List[str]]:
    """v79.19.36.1 (row 161): (the line «Giudizio di applicabilità: <verdict>[; motivo: …][; fatti citati: S3 «…»;
    …]», the verdict -- FIT_WORDS, "" not verified --, the S-ids it gives) of a norm: its «fit_check»
    (analysis_step.fit_checks -- a verified judgment's fit and the S-ids it cited, those among the input's sentences,
    each with its sentence), else its «fit» (a verified judgment's, no S-id); at most room characters -- the sentences
    while they fit, the first that does not cut short with «…» (20 characters of it at least, else left out).
    v79.19.36.2: a «no» shown carries the judgment's one sentence (its «perche», label «fit_reason») right after the
    verdict, before the facts, in the same room -- cut short with «…» when longer (20 characters of it at least, else
    left out). v79.19.36.2 (addendum): a «no» not verified (unverified / weak) reads «no (non verificato)» (label
    «fit_no_unverified») with its reason, no fact; the verdict returned stays ""."""
    labels = config().get("labels") or {}
    check = n.get("fit_check") if isinstance(n.get("fit_check"), dict) else None
    if check is not None:
        verdict = str(check.get("fit") or "") if check.get("state") == "verified" else ""
    else:
        verdict = str(n.get("fit") or "")
    verdict = verdict if verdict in FIT_WORDS else ""
    word = (labels.get("fit_words") or {}).get(verdict) or verdict or "non verificato"
    said_no = verdict == "no" or (check is not None and not verdict and str(check.get("fit") or "") == "no")
    if said_no and verdict != "no":
        word = str(labels.get("fit_no_unverified") or "no (non verificato)")
    head = str(labels.get("fit") or "Giudizio di applicabilità: {verdict}").format(verdict=word)
    reason = " ".join(str((check or {}).get("perche") or "").split()).rstrip(" .") if said_no else ""
    if reason:                          # v79.19.36.2: why the fit said «no», within the same room
        why = str(labels.get("fit_reason") or "; motivo: {reason}")
        spare = room - len(head + why.format(reason=""))
        if len(reason) > spare:
            reason = reason[:spare - 1].rstrip() + "…" if spare >= 20 else ""
        head += why.format(reason=reason) if reason else ""
    facts = str(labels.get("fit_facts") or "; fatti citati: {facts}")
    said = {str(s.get("id")): " ".join(str(s.get("text") or "").split()) for s in inp.get("sentences") or []
            if isinstance(s, dict) and s.get("id")}
    items: List[str] = []
    ids: List[str] = []
    for sid in dict.fromkeys(str(i) for i in ((check or {}).get("cita_fatti") or []) if verdict):
        if sid not in said:
            continue
        item = f"{sid} «{said[sid]}»"
        if len(head + facts.format(facts="; ".join(items + [item]))) > room:
            spare = room - len(head + facts.format(facts="; ".join(items + [f"{sid} «…»"])))
            if spare >= 20:
                items.append(f"{sid} «{said[sid][:spare].rstrip()}…»")
                ids.append(sid)
            break
        items.append(item)
        ids.append(sid)
    return (head + (facts.format(facts="; ".join(items)) if items else ""))[:room], verdict, ids


def said_no(n: Optional[Dict[str, Any]]) -> bool:
    """79.19.40 (row 200): the fit's judgment on the norm is «no», verified or not -- its verified «no»
    («fit_no_verified»), or its «fit_check» (analysis_step.fit_checks: the verdict whatever its state: verified, weak,
    unverified) saying «no»."""
    if not isinstance(n, dict):
        return False
    if n.get("fit_not_veto"):           # 79.19.40.68 (A, FIT_NOT_VETO): an admitted article -- its «no» informs only
        return False
    check = n.get("fit_check") if isinstance(n.get("fit_check"), dict) else {}
    return bool(n.get("fit_no_verified")) or str(check.get("fit") or "") == "no"


def user_named(article: Any, inp: Dict[str, Any]) -> bool:
    """79.19.40.1: the article is one the user names (the input's «user_named»: analysis_step.inputs)."""
    A = _A()
    return any(A.same_article(article, x) for x in inp.get("user_named") or [])


def no_rule_exempt(article: Any, road: str, inp: Dict[str, Any]) -> bool:
    """79.19.40.1 (row 200): the any-«no» rule does not apply to the settled charge's candidate (its road) nor to an
    article the user names -- either leads unless its fit is a verified «no», as on 79.19.38."""
    settled = str((config().get("roads") or {}).get("settled_charge") or "addebito definito")
    return road == settled or user_named(article, inp)


def _candidate(n: Dict[str, Any], cid: str, road: str, grade: Any, inp: Dict[str, Any]) -> Dict[str, Any]:
    """A candidate: {"id", "article", "rubrica", "text", "text_chars" (the record's whole), "grade", "road", "fit",
    "fit_ids", "fit_note", "fit_no", "fit_reason"} -- v79.19.36.1: the fit's note (fit_note, at most max_fit_chars)
    and the record's text within max_text_chars together, the text cut to what the note leaves. v79.19.36.2
    (addendum): «fit_no» the fit's verified «no» (row 125: at most «subordinata», check_roles), «fit_reason» its
    sentence. 79.19.40 (row 200): «fit_said_no» any «no» of the fit, verified or not (said_no) -- never the «linea»
    (check_roles); «fit_reason» its sentence too."""
    cfg = config()
    text_cap = int(cfg.get("max_text_chars") or 1200)
    note, verdict, ids = fit_note(n, inp, min(int(cfg.get("max_fit_chars") or text_cap), text_cap))
    body = " ".join(str(n.get("text") or "").split())
    if not body and str(road or "").startswith(NOTE_ROAD_PREFIX) and inp.get(NOTE_TEXTS_KEY):
        body = " ".join(str((inp.get(NOTE_TEXTS_KEY) or {}).get(n["article"]) or "").split())   # 79.19.40.74 (4)
    no = bool(n.get("fit_no_verified"))
    check = n.get("fit_check") if isinstance(n.get("fit_check"), dict) else {}
    return {"id": cid, "article": n["article"], "rubrica": str(n.get("rubrica") or ""),
            "text": body[:max(0, text_cap - len(note))], "text_chars": len(body), "grade": grade, "road": road,
            "fit": verdict, "fit_ids": ids, "fit_note": note, "fit_no": no,
            "fit_said_no": said_no(n) and not no_rule_exempt(n["article"], road, inp),      # 79.19.40.1
            "fit_reason": " ".join(str(check.get("perche") or "").split()) if no or said_no(n) else ""}


# 3 Dec review (row 157): the typed contract a c.c. article belongs to -- Libro IV, Titolo III by its Capo
# (topic_groups.capo_of) and the contratto d'opera (Libro V, artt. 2222-2238: no Capo of that Titolo). The PM's works
# contract on 79.19.36: the frame read «contratto di appalto» (1655 c.c. a candidate by that road) and the step led with
# 2224 c.c. in 2 runs of 2 -- a grade-3 record of another contract; three reviewers: disqualifying.
OPERA = ("contratto d'opera", 2222, 2238)
_CC_RE = re.compile(r"^\s*(\d+)(?:-[a-z]+)?\s+c\.c\.\s*$")


def contract_unit(label: Any) -> Optional[str]:
    """The typed contract a c.c. article is of; None for any other article."""
    m = _CC_RE.match(str(label or ""))
    if not m:
        return None
    if OPERA[1] <= int(m.group(1)) <= OPERA[2]:
        return OPERA[0]
    from . import topic_groups
    capo = topic_groups.capo_of((m.group(1), "c.c."))
    return capo[1] if capo else None


def other_contract(label: Any, contract_type: Optional[Dict[str, Any]]) -> bool:
    """The article is of a typed contract that is not the case's (contract_type: the input's, its defining «article»);
    False with no contract type settled, and for an article of no typed contract (1218, 1453 c.c., any other code)."""
    own = contract_unit((contract_type or {}).get("article"))
    unit = contract_unit(label)
    return bool(own and unit and unit != own)


PENAL_ORDER = ("settled_charge", "read_charges", "claim", "matter_floor", "grade3")    # 79.19.38 (B): read_charges
CIVIL_ORDER = ("claim", "matter_floor", "contract_type", "grade3")


CIVIL_CODES = ("cc", "cpc")         # 4 Dec review (row 171): the codes the civil step takes beside a penal view


def civil_code(label: Any) -> bool:
    """4 Dec review (row 171): an article of the civil code or of the civil procedure code."""
    return _A().art_parts(label)[1] in CIVIL_CODES


NON_OFFENCE_CODES = ("cpp", "cpc", "cpa", "cost")       # 79.19.40.24 (item 1a): never an offence, whatever follows


def offence(label: Any) -> bool:
    """79.19.40.24 (item 1a): the article is an offence -- a c.p. article cp_offences lists as one (Libro II onwards
    with a penalty: never the general part, a rule on procedibility, competence or a circumstance with no penalty of
    its own; with no list read, rule_quote.offence's Libro II-III), else a penal provision of another code or law
    (analysis_step.penal_article: the c.c.'s reati societari, a penal law's penal articles); the c.p.p., the c.p.c.,
    the c.p.a. and the Constitution never."""
    A = _A()
    number, code = A.art_parts(label)
    if not number:
        return False
    if code == "cp":
        from . import cp_offences
        if cp_offences.data().get("offences"):
            return cp_offences.is_offence(number)
        from . import interactive_flow as flow, rule_quote
        return rule_quote.offence(flow._parse_label(str(label)))
    if code in NON_OFFENCE_CODES:
        return False
    return A.penal_article(label)


def titolo_of(label: Any) -> str:
    """79.19.40.24 (item 1b): the code's Titolo the article is in -- «c.p. Libro II, Titolo XIII» (topic_groups.code_unit,
    its Capo and name left out); another code's or law's article: its code or law as a whole."""
    from . import interactive_flow as flow, topic_groups
    unit = topic_groups.code_unit(flow._parse_label(str(label))) or ""
    m = re.match(r"(.*?Titolo\s+[IVXLC]+(?:-[a-z]+)?)", unit)
    return m.group(1) if m else "code:" + _A().art_parts(label)[1]


def penal_view(inp: Dict[str, Any]) -> bool:
    """79.19.40.24 (item 1): the step reads a penal rito (candidate_order's frame) with LINE_LIST_ORDER on."""
    return list_order() and candidate_order(inp)["frame"] == "penale"


def civil_beside(inp: Dict[str, Any]) -> bool:
    """4 Dec review (row 171): a penal frame with a civil matter beside it -- the civil norms are the civil view's step
    (line_candidates' «beside»)."""
    text = " ".join(str(s.get("text") or "") for s in inp.get("sentences") or [] if isinstance(s, dict))
    return candidate_order(inp)["frame"] == "penale" and {"penale", "civile"} <= {
        m.get("matter") for m in frame_matters_of(inp, text) if isinstance(m, dict)}


def lead_rule(n: Dict[str, Any], inp: Dict[str, Any], heavier: Sequence[str] = (),
              cands: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    """79.19.40.55.1 (Repair 1): the role rule that keeps a note's lead (a norm, with a record or none) from the
    «linea», "" for none -- heavier than the charge (heavier: request_blueprint.heavier_than_charge's), a non-offence on
    a penal view (penal_view; an accused's general part, «difesa_generale»; a c.c. article beside a civil view of its
    own), and with the candidates given a fixed charge or act that is another article (fixed_charge, fixed_act)."""
    A = _A()
    art = str(n.get("article") or "")
    if any(A.same_article(art, x) for x in heavier or []):
        return LEAD_RULE_HEAVIER
    if n.get(A.DEFENCE_GENERAL) or (penal_view(inp) and not offence(art)) or (civil_beside(inp) and civil_code(art)):
        return LEAD_RULE_NON_OFFENCE
    if cands is None:
        return ""
    fixed = fixed_charge(inp, cands)
    if fixed.get("fixed") and not A.same_article(fixed["article"], art):
        return LEAD_RULE_CHARGE.format(article=fixed["article"])
    act = fixed_act(inp, cands) if not fixed.get("fixed") else {}
    if act.get("fixed") and not A.same_article(act["article"], art):
        return LEAD_RULE_ACT.format(article=act["article"])
    return ""


def candidate_order(inp: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.36.2: {"frame": «penale» | «civile» (any frame that is not penal: analysis_step.penal_frame on the frame
    and the settled charge), "order": the roads line_candidates takes, in order} -- PENAL_ORDER (the settled charge
    first; no contract type: a penal frame's is its civil part's) or CIVIL_ORDER (no settled charge: the first read's
    hypothesis is a record like any other, by its grade and the reranker's place). 79.19.38 (B): with no settled charge,
    the first of the readings' offences (read_charges) reads the article."""
    penal = _A().penal_frame(inp.get("frame"), inp.get("settled_charge") or next(iter(inp.get("read_charges") or []),
                                                                                    ""))
    return {"frame": "penale" if penal else "civile", "order": list(PENAL_ORDER if penal else CIVIL_ORDER)}


def line_candidates(inp: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """A: (the candidates, the other records graded 2 or 3 listed by id) -- see the module's docstring. v79.19.36.2:
    the roads in candidate_order's order, logged «line_candidate_order»."""
    A = _A()
    cfg = config()
    roads = cfg.get("roads") or {}
    approved_on = from_approved()           # 79.19.40.45 (part 1)
    cap = APPROVED_SLOTS if approved_on else int(cfg.get("max_candidates") or 6)
    labels, by_label, grades, places, order = _book(inp)
    took = candidate_order(inp)
    ordered = list_order()                  # 79.19.40.21 (item 2)
    guess = guessed(inp)                    # 79.19.40.45 (part 2a)
    guess_road = str(roads.get("guess") or GUESS_ROAD)
    fed_norms = [n for n in inp.get("fed") or [] if isinstance(n, dict) and n.get("article")]
    fed_at = {n["article"]: i for i, n in enumerate(fed_norms)}
    text = " ".join(str(s.get("text") or "") for s in inp.get("sentences") or [] if isinstance(s, dict))
    # 4 Dec review (row 171): a penal frame with a civil matter beside it runs the step twice (analysis_step.civil_input:
    # the civil view takes the civil norms) -- the penal view then takes no c.c. / c.p.c. article: they are the civil
    # step's. On 79.19.37 the PM's lent-car case, run 2: the penal view made 948 c.c. its «linea» (the civil view's too),
    # the hypothesis charge «esclusa», another offence «subordinata» -- the answer's penal part argued that one (2.33
    # against 5.00 for run 1, where each view kept its own). Logged «line_civil_to_its_step».
    beside = took["frame"] == "penale" and {"penale", "civile"} <= {
        m.get("matter") for m in frame_matters_of(inp, text) if isinstance(m, dict)}

    ct_of = inp.get("contract_type") or {}

    def usable(n: Optional[Dict[str, Any]], candidate: bool = False) -> bool:
        # 3 Dec review (row 157): never a record of another typed contract than the case's. v79.19.36.2 (addendum): a
        # verified «no» is a candidate, with its reason (at most «subordinata»: check_roles) -- never a listed record
        # 79.19.40 (row 200 b): nor a «no» not verified (said_no) -- it was listed, and could be named the «linea»
        # 79.19.40.1: an article the user names is listed as on 79.19.38 (out only on a verified «no»)
        # 79.19.40.22 (item 1b): a record graded 3 with the fit's verified «sì» is no other contract's to exclude
        return bool(n) and not A.never_line(n) and (candidate or not (
            n.get("fit_no_verified") or (said_no(n) and not user_named(n.get("article"), inp)))) and \
            (not other_contract(n.get("article"), ct_of) or (ordered and strong(n))) and \
            not (beside and civil_code(n.get("article"))) and \
            not (ordered and rito_article(n, inp))          # 79.19.40.21 (item 2b)

    def strong(n: Optional[Dict[str, Any]]) -> bool:
        return bool(n) and grades.get(n.get("article")) == 3 and fit_si(n)

    def find(raw: Any) -> Optional[Dict[str, Any]]:
        label = A.resolve(raw, labels) if raw else None
        return by_label.get(label) if label else None

    out: List[Dict[str, Any]] = []
    held_no: List[Dict[str, Any]] = []      # 79.19.40.21 (item 2a): a «no», listed only with fewer than 3 others
    seen: set = set()

    def add(n: Optional[Dict[str, Any]], road: str, charged: bool = False) -> None:
        # 79.19.40.22 (item 1b): in the list's order every road adds to the pool; the six are taken after the sort
        if (not ordered and len(out) >= cap and not charged) or not usable(n, candidate=True) or n["article"] in seen:
            return
        seen.add(n["article"])
        c = _candidate(n, f"C{len(out) + 1}", road, grades.get(n["article"]), inp)
        if approved_on or guess:                # 79.19.40.45 (part 1c): the verdict the pool sorts by, the source
            c["verdict"] = verdict_of(n)
            if n.get("no_record"):
                c.update(no_record=True, fed_source=str(n.get("fed_source") or ""))
        if charged:             # 79.19.40.42 (part 1): a verified charge -- charged, never subject to the fit's verdict
            c.update({"charged": True, "fit_no": False, "fit_said_no": False,
                      "charged_at": sum(1 for x in out if x.get("charged"))})
        if ordered and fit_rank(c) == 3 and not charged:
            held_no.append(c)
            return
        out.append(c)
    # v79.19.36.2: the «addebito definito» slot only on a penal frame -- on any other the settled charge (the first
    # read's hypothesis, posture.choose_charge) enters as any record does, by its grade and the reranker's place
    # 79.19.40.14 (item 8): an administrative case's challenged act -- the graded rules that govern it, first
    act = inp.get("challenged_act") or {}
    for art in act_articles(act, inp):      # 79.19.40.21 (item 2d): its substantive rules only
        n = find(art)
        if n is not None and isinstance(grades.get(n["article"]), int) and grades[n["article"]] >= 2:
            add(n, str(roads.get("act") or "atto impugnato: {kind}").format(kind=act.get("kind") or ""))
    if "settled_charge" in took["order"]:
        # 79.19.40.42 (part 1, FRAME_BY_NUMBERS): with the client on the defence side every article of the verified
        # charge (frame_charged), in the charge's order, by the settled charge's road -- the step chooses among
        # defences, not among charges
        for art in frame_charged(inp):
            add(find(art), str(roads.get("settled_charge") or "addebito definito"), charged=True)
        # 79.19.40.45 (part 2a, CHARGE_GUESS_OPEN): a guess never takes the «addebito definito» road, is never fixed
        add(find(inp.get("settled_charge")), guess_road if guess else str(roads.get("settled_charge")
                                                                           or "addebito definito"))
    elif guess:                 # part 2a: on a civil or administrative frame too, by its own road
        add(find(inp.get("settled_charge")), guess_road)
    # 79.19.38 (B, READ_TWICE): the two first readings apart (no settled charge) -- each reading's offence, in the
    # readings' order, with its fit verdict; the step chooses
    if "read_charges" in took["order"] or guess:
        for art in inp.get("read_charges") or []:
            add(find(art), guess_road if guess else str(roads.get("read_charge") or "ipotesi di una lettura del caso"))
    # 79.19.40.45.1 (part 2): with no guess, the alternatives read from a record's offence (fit_feed.charge_anchor) --
    # a penal view with no stated charge, CHARGE_GUESS_OPEN on
    anchored = guess_open() and not guess and not inp.get("civil_view") and \
        not [x for x in inp.get("frame_charge") or [] if x] and bool(inp.get("charge_alternatives"))
    if guess or anchored:       # part 2b: the guess's unit's other offences the fit approved, beside it
        for art in inp.get("charge_alternatives") or []:
            n = find(art) or next((x for x in fed_norms if _A().same_article(x["article"], art)), None)
            if verdict_of(n):
                add(n, str(roads.get("charge_alternative") or ALT_ROAD).format(fit=verdict_of(n)))
    for art in (inp.get("institution_claim") or {}).get("articles") or []:
        add(find(art), str(roads.get("claim") or "pretesa o istituto del caso"))
    room = int(cfg.get("max_matter_floor") or 0)       # the map's articles that may take a place (0: no bound)
    for art, name in _matter_articles(text, frame_matters_of(inp, text)):
        if room and sum(1 for c in out if c["road"].startswith("mappa")) >= room:
            break
        add(find(art), str(roads.get("matter_floor") or "mappa della materia: {name}").format(name=name))
    ct = inp.get("contract_type") or {}
    # v79.19.36: a penal frame's contract type is its civil matter's (79.19.35.2, row 148) -- the civil part's road only
    if ct.get("article") and "contract_type" in took["order"]:
        add(find(ct["article"]), str(roads.get("contract_type") or "tipo di contratto: {name}").format(
            name=ct.get("name") or ""))
    grade3 = sorted((label for label in labels if grades.get(label) == 3), key=lambda x: _place(x, places, order))
    for label in grade3:
        add(by_label[label], str(roads.get("grade3") or "grado 3"))
    # 79.19.40.23 (DISTINCTION_NOTES): an applied note's «fetch» records the fit did not refuse (distinction_notes.apply)
    for art in (inp.get("distinction") or {}).get("articles") or []:
        add(find(art), str(roads.get("distinction") or "nota di distinzione"))
    # 79.19.40.62 (NOTE_AUTHORITY, distinction_notes): a recommend note's leads -- added as the «fetch» ones (the fit's
    # «no» held back as on any candidate), marked «note_recommended», kept in the six (pinned); never forced
    for art in (inp.get("distinction") or {}).get("recommended") or []:
        n = find(art)
        add(n, str(roads.get("note_recommended") or RECOMMENDED_ROAD))
        c = next((x for x in out + held_no if n is not None and x["article"] == n["article"]), None)
        if c is not None:
            c["note_recommended"] = True
    not_charged: List[Dict[str, Any]] = []      # 79.19.40.45.1 (part 1): approved offences a stated charge keeps out
    if approved_on:
        # 79.19.40.45 (part 1b): every article the fit approved -- any source, any grade -- the «sì» first, then the
        # «dipende»; the exclusions as for any road (usable; a penal view's offences only, below); a «no» never
        # 79.19.40.45.1 (part 1): with a stated charge and the client on the defence side (frame_charged) the step
        # chooses among defences, not among charges (79.19.40.42) -- no offence the charge does not hold is added here;
        # it stays where it was on .44 (a listed record at most), in line_pool with «why» «non contestato»
        stated = [a for a in frame_charged(inp) if a]

        def outside_charge(n: Dict[str, Any]) -> bool:
            return bool(stated) and offence(n["article"]) and not any(_A().same_article(n["article"], a)
                                                                      for a in stated)

        def approve(n: Dict[str, Any], road: str) -> None:
            if not outside_charge(n):
                add(n, road)
            elif n["article"] not in seen and all(x["article"] != n["article"] for x in not_charged) and \
                    usable(n, candidate=True):
                not_charged.append({"article": n["article"], "source": str(n.get("fed_source") or road),
                                    "road": road, "grade": grades.get(n["article"]), "verdict": verdict_of(n),
                                    "slot": False, "why": NOT_CHARGED})
        for want in ("si", "dipende"):
            for label in labels:
                if verdict_of(by_label[label]) == want:
                    approve(by_label[label], str(roads.get("approved") or APPROVED_ROAD).format(fit=want))
            for n in fed_norms:
                if verdict_of(n) == want:
                    approve(n, str(roads.get("fed") or FED_ROAD).format(fit=want, source=n.get("fed_source") or ""))
    # 79.19.40.28 (part 2, NOTE_LEAD): an applied note's «lead» articles (distinction_notes.apply: set with the switch
    # on) -- candidates whatever the fit said of them, never held back as a «no» nor cut from the six; check_roles lets
    # them take the «linea». The fit's judgment stays on the candidate, as it is
    # 79.19.40.55.1 (Repair 1): a lead the corpus holds with no record -- its norm from its row (distinction_notes
    # .lead_norm); a lead is offered whatever retrieval and the fit said, kept out by a role rule only (lead_rule: an
    # accused's general part, a c.c. article beside a civil view; a penal view's non-offence goes below, as any)
    lead_norms = [x for x in (inp.get("distinction") or {}).get("lead_norms") or [] if isinstance(x, dict)
                  and x.get("article")]

    def find_lead(art: Any) -> Optional[Dict[str, Any]]:
        n = find(art)
        if n is not None or not lead_norms:
            return n
        return next((x for x in lead_norms if x["article"] == art), None) or \
            next((x for x in lead_norms if A.same_article(x["article"], art)), None)

    def lead_kept_out(n: Optional[Dict[str, Any]]) -> bool:
        # 79.19.40.29 (part 2a): a remedy-set article (A.never_line: 1218 c.c. is one) may still be a note's lead; an
        # accused's general part never. 79.19.40.55.1: the role rules only -- another typed contract's record, a rito
        # procedure article (usable's view rules) no longer keep a lead out
        return n is None or bool(n.get(A.DEFENCE_GENERAL) or (beside and civil_code(n.get("article"))))

    def lead_candidate(n: Dict[str, Any], road: str) -> Dict[str, Any]:
        seen.add(n["article"])
        c = _candidate(n, f"C{len(out) + 1}", road, grades.get(n["article"]), inp)
        if approved_on or guess:                # 79.19.40.45 (part 1c)
            c["verdict"] = verdict_of(n)
        if n.get("no_record"):                  # 79.19.40.55.1: no record -- as a fed article
            c.update(no_record=True, fed_source=str(n.get("fed_source") or ""))
        return c
    for art in (inp.get("distinction") or {}).get("lead") or []:
        n = find_lead(art)
        if lead_kept_out(n):
            continue
        c = next((x for x in out + held_no if x["article"] == n["article"]), None)
        if c is None:
            c = lead_candidate(n, str(roads.get("note_lead") or "nota di distinzione: linea"))
        elif c in held_no:
            held_no.remove(c)
        c["note_lead"] = True
        if art in ((inp.get("distinction") or {}).get("branch_lead") or []):
            c["note_branch_lead"] = True            # 79.19.40.53 (NOTE_BRANCHES): the chosen branch's lead
        if c.get("fit_no") or c.get("fit_said_no"):
            c["fit_note"] = str(c.get("fit_note") or "") + str((cfg.get("labels") or {}).get("note_lead_fit") or "")
        if c not in out:
            out.append(c)
    # 79.19.40.55 (NOTE_BRANCH_BOUND): the bounding note's leads -- candidates whatever the fit said, as a lead is;
    # check_roles takes the «linea» among them
    for art in (inp.get("distinction") or {}).get("bound") or []:
        n = find_lead(art)
        if lead_kept_out(n):
            continue
        c = next((x for x in out + held_no if x["article"] == n["article"]), None)
        if c is not None and c.get("note_lead"):
            continue
        if c is None:
            c = lead_candidate(n, str(roads.get("note_bound") or BOUND_ROAD))
        elif c in held_no:
            held_no.remove(c)
        c["note_bound"] = True
        if c.get("fit_no") or c.get("fit_said_no"):
            c["fit_note"] = str(c.get("fit_note") or "") + str((cfg.get("labels") or {}).get("note_lead_fit") or "")
        if c not in out:
            out.append(c)
    # 79.19.40.53 (NOTE_BRANCHES): the leads of a note's other branches (and of a second note's chosen branch) --
    # candidates whatever the fit said, as a lead; never the «linea» (check_roles: «subordinata»)
    for art in (inp.get("distinction") or {}).get("subordinate") or []:
        n = find(art)
        if n is None or n.get(A.DEFENCE_GENERAL) or not usable({**n, "remedy": False}, candidate=True):
            continue
        c = next((x for x in out + held_no if x["article"] == n["article"]), None)
        if c is not None and (c.get("note_lead") or c.get("note_bound")):
            continue
        if c is None:
            seen.add(n["article"])
            c = _candidate(n, f"C{len(out) + 1}", str(roads.get("note_branch_sub") or BRANCH_SUB_ROAD),
                           grades.get(n["article"]), inp)
            if approved_on or guess:
                c["verdict"] = verdict_of(n)
        elif c in held_no:
            held_no.remove(c)
        c["note_sub"] = True
        if c not in out:
            out.append(c)
    if ordered:
        # 79.19.40.22 (item 1b): every road's candidate and every grade-3 record in one pool, in the list's order
        # (grade, fit, reranker place); the first six slots taken -- (1c) one Capo's articles one slot; a road's
        # article that may be fixed as the «linea» (the settled charge, the challenged act) joins when left out
        settled_road = str(roads.get("settled_charge") or "addebito definito")
        if took["frame"] == "penale":
            # 79.19.40.24 (item 1a, b): a penal rito -- only an offence is a C candidate (a c.p.p., general-part or
            # procedibility article may be a listed record, a «subordinata» at most); a matter map's candidate whose
            # Titolo is no graded offence's goes
            units = {titolo_of(x) for x in labels if grades.get(x) in (2, 3) and offence(x)}
            if inp.get("settled_charge") and offence(inp["settled_charge"]) and not (stated_gate() and guess):
                units.add(titolo_of(inp["settled_charge"]))     # 79.19.40.46 (part 1): never a guess's Titolo
            map_lead = str(roads.get("matter_floor") or "mappa della materia: {name}").split("{")[0]
            other_titolo = [c["article"] for c in out if c["road"].startswith(map_lead) and units
                            and titolo_of(c["article"]) not in units]
            not_offence = [c["article"] for c in out + held_no if not offence(c["article"]) and not c.get("charged")]
            if other_titolo or not_offence:
                _log("line_penal_candidates", {"not_offence": not_offence, "other_titolo": other_titolo,
                                               "titoli": sorted(units)})
            out = [c for c in out if c["article"] not in set(other_titolo) | set(not_offence)]
            held_no = [c for c in held_no if c["article"] not in set(not_offence)]
        def sort_key(c: Dict[str, Any]) -> tuple:       # 79.19.40.45 (part 1c): pool_key with the switch on
            return pool_key(c, places, order, fed_at) if approved_on else list_key(c, places, order)
        pool = sorted(out, key=sort_key)
        chosen: List[List[Dict[str, Any]]] = []
        for g in grouped(pool, inp):
            if len(chosen) < cap:
                chosen.append(g)
            else:
                pinned = [c for c in g if c.get("road") == settled_road or act_road(c) or c.get("note_lead")
                          or c.get("note_bound") or c.get("note_recommended")]
                if pinned:
                    chosen.append(pinned)
        out = [c for g in chosen for c in g]
        cut = [c["article"] for c in pool if c not in out]
        if cut:
            _log("line_candidates_cut", {"slots": cap, "articles": cut})
        # 79.19.40.21 (item 2a): the «no» only with fewer than three others
        if len(out) < MIN_NOT_NO:
            out += held_no[:max(0, cap - len(grouped(out, inp)))]
        elif held_no:
            _log("line_fit_no_unlisted", {"articles": [c["article"] for c in held_no]})
        out = [c for g in grouped(sorted(out, key=sort_key), inp) for c in g]
        if approved_on:         # 79.19.40.45 (part 1c): the pool, uncut -- each member, its source, and its slot
            _log("line_pool", {"slots": cap, "pool": [
                {"article": c["article"], "source": c.get("fed_source") or c.get("road") or "",
                 "road": c.get("road") or "", "grade": c.get("grade"), "verdict": c.get("verdict") or "",
                 "slot": c in out} for c in pool] + [
                {"article": c["article"], "source": c.get("fed_source") or c.get("road") or "",
                 "road": c.get("road") or "", "grade": c.get("grade"), "verdict": "no", "slot": c in out}
                for c in held_no] + [dict(x) for x in not_charged if x["article"] not in seen]})
        for i, c in enumerate(out):
            c["id"] = f"C{i + 1}"
        for g in grouped(out, inp):                         # 79.19.40.22 (item 1c): shown together, one slot
            if len(g) > 1:
                for c in g:
                    c["capo"] = str((inp.get("capi") or {}).get(c["article"]) or "")
                    c["capo_ids"] = [x["id"] for x in g]
        seen.clear()            # the pool's members left out may still be listed records
        seen.update(c["article"] for c in out + held_no)
    rito_out = [label for label in labels if ordered and rito_article(by_label[label], inp)]
    if rito_out:            # 79.19.40.21 (item 2b)
        _log("line_rito_procedure_out", {"articles": rito_out})
    # v79.19.36 (hole 1): the others -- every record graded 2 or 3 the fit did not refuse, grade 3 first
    rest = sorted((label for label in labels if grades.get(label) in (2, 3) and label not in seen
                   and usable(by_label[label])), key=lambda x: (-grades[x],) + _place(x, places, order))
    room_o = int(cfg.get("max_others") or 0)
    if room_o and len(rest) > room_o:   # v79.19.36.1: the room_o best by the reranker's place, listed in rest's order
        best = set(sorted(rest, key=lambda x: _place(x, places, order))[:room_o])
        _log("line_others_capped", {"kept": room_o, "left_out": [x for x in rest if x not in best]})
        rest = [x for x in rest if x in best]
    others = [{"id": f"R{i + 1}", "article": label, "rubrica": str(by_label[label].get("rubrica") or ""),
               "grade": grades[label]} for i, label in enumerate(rest)]
    unverified_no = [label for label in labels if grades.get(label) in (2, 3) and label not in seen
                     and said_no(by_label[label]) and not by_label[label].get("fit_no_verified")
                     and not user_named(label, inp)]
    if unverified_no:       # 79.19.40 (row 200 b)
        _log("line_others_fit_no", {"left_out": unverified_no})
    left = [label for label in labels if grades.get(label) in (2, 3) and other_contract(label, ct_of)]
    if left:                # 3 Dec review (row 157)
        _log("line_other_contract", {"contract": str(ct_of.get("name") or ""), "article": str(ct_of.get("article") or ""),
                                     "left_out": left})
    if beside:              # 4 Dec review (row 171)
        civil = [label for label in labels if grades.get(label) in (2, 3) and civil_code(label)]
        if civil:
            _log("line_civil_to_its_step", {"left_out": civil})
    settled = find(inp.get("settled_charge")) if inp.get("settled_charge") else None
    _log("line_candidate_order", {      # v79.19.36.2: the order used, and where the settled charge went
        **took, "list_order": ordered, "settled_charge": str(inp.get("settled_charge") or ""),
        "settled_as": next((x["id"] for x in out + others if settled and x["article"] == settled["article"]), ""),
        "candidates": [{"id": c["id"], "article": c["article"], "road": c["road"]} for c in out]})
    return out, others


def left_out(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]]
             ) -> Dict[str, str]:
    """79.19.40.22 (item 1a): {article: why} for every record graded 2 or 3 that is neither a C candidate nor a listed
    R record -- the first rule that kept it out: the remedy / general-part set (never a line: data/remedy_articles.json,
    an accused's general part), the fit's «no», another typed contract than the case's, a c.c. / c.p.c. article on a
    penal view with a civil step beside it, the rito's procedure, else the room (the six slots; the listed records'
    «max_others»)."""
    A = _A()
    labels, by_label, grades, _, _ = _book(inp)
    took = candidate_order(inp)
    text = " ".join(str(x.get("text") or "") for x in inp.get("sentences") or [] if isinstance(x, dict))
    beside = took["frame"] == "penale" and {"penale", "civile"} <= {
        m.get("matter") for m in frame_matters_of(inp, text) if isinstance(m, dict)}
    shown = {c["article"] for c in list(cands) + list(others)}
    ordered = list_order()
    out: Dict[str, str] = {}
    for label in labels:
        g = grades.get(label)
        if g not in (2, 3) or label in shown:
            continue
        n = by_label[label]
        if n.get("remedy"):
            why = "insieme dei rimedi (data/remedy_articles.json): mai una linea"
        elif n.get(A.DEFENCE_GENERAL):
            why = "parte generale dell'imputato: mai una linea"
        elif n.get("fit_no_verified"):
            why = "giudizio «no» verificato"
        elif said_no(n) and not user_named(label, inp):
            why = "giudizio «no» non verificato"
        elif other_contract(label, inp.get("contract_type") or {}) and not (ordered and g == 3 and fit_si(n)):
            why = "altro tipo di contratto"
        elif beside and civil_code(label):
            why = "al passo civile (vista penale)"
        elif ordered and rito_article(n, inp):
            why = "procedura del rito"
        elif ordered and took["frame"] == "penale" and not offence(label):        # 79.19.40.24 (item 1a)
            why = "non è un reato: mai la «linea» in un rito penale"
        elif g == 3:
            why = "oltre i posti dei candidati"
        else:
            why = "oltre gli altri elencati (max_others)"
        out[label] = why
    for label, why in (inp.get("_fit_not_veto_left") or {}).items():     # 79.19.40.68 (A): admitted, past the room
        if label in out:
            out[label] = why
    return out


def accused(inp: Dict[str, Any]) -> bool:
    """v79.19.36.1: the client is the accused -- side «difesa» and a penal frame (as analysis_step.make_input reads
    it: the settled charge, else the text's article, else the hypothesis)."""
    A = _A()
    return inp.get("side") == A.SIDE_DEFENCE and A.penal_frame(inp.get("frame"), str(
        inp.get("settled_charge") or inp.get("charge") or inp.get("charge_hypothesis") or ""))


def frame_charged(inp: Dict[str, Any]) -> List[str]:
    """79.19.40.42 (part 1): the verified charge's articles (the input's «frame_charged», in the charge's order) when
    the client is on the defence side (accused); [] otherwise."""
    return [str(x) for x in inp.get("frame_charged") or [] if x] if accused(inp) else []


def charge_candidate(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> str:
    """4 Dec review (row 168): the C id of an accused's settled charge (the «addebito definito» road's candidate); ""
    for any other client or when the charge is no candidate."""
    if not accused(inp):
        return ""
    road = str((config().get("roads") or {}).get("settled_charge") or "addebito definito")
    return next((c["id"] for c in cands if c.get("road") == road), "")


def fixed_charge(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """79.19.37.1 (row 172): {"id", "article", "fixed", "why"} of the «addebito definito» candidate (the settled
    charge's road: a penal view only, candidate_order) -- «fixed» True unless the fit verifiably said «no» to it (why
    «fit_no»: the step chooses the «linea», row 125); {} with no such candidate (a civil view, no settled charge, the
    charge no candidate). 4 Dec review (row 176): nor when the charge is only supposed (the input's
    «settled_charge_rule» among HYPOTHESIS_RULES, why «hypothesis»): on the lent car the charge was theft in 6 of 14
    saved runs (5 of them supposed by the first reading), and fixed it was the «linea» of both 79.19.37.1 answers (1.67
    and 2.00; not fixed: 3.33 to 4.33 on three such runs). The step chooses as on 79.19.37; row 168 still holds for an
    accused."""
    road = str((config().get("roads") or {}).get("settled_charge") or "addebito definito")
    # 79.19.40.42 (part 1): the verified charge's articles -- the first the «linea», all of them fixed, whatever the fit
    ids = [c["id"] for a in frame_charged(inp) for c in cands if c.get("article") == a and c.get("charged")]
    guard = inp.get(GUARD_KEY) or {}
    if guard.get("why"):                # 79.19.40.74 (4, CHARGE_GUARD): not fixed -- the step chooses, the charge a hint
        c = next((c for c in cands if c["id"] in ids), None) or next((c for c in cands if c.get("road") == road), None)
        return {"id": c["id"], "article": c["article"], "fixed": False, "why": "guard", "guard": guard["why"]} \
            if c else {}
    if ids:
        first = next(c for c in cands if c["id"] == ids[0])
        return {"id": ids[0], "article": first["article"], "fixed": True, "why": "", "charged_ids": ids,
                "frame_charged": True}
    if guessed(inp):            # 79.19.40.45 (part 2a): a guess is never fixed -- reported, the step chooses
        g_road = str((config().get("roads") or {}).get("guess") or GUESS_ROAD)
        mine = [c for c in cands if c.get("road") == g_road]
        g = next((c for c in mine if _A().same_article(c["article"], inp.get("settled_charge"))), None) or \
            next(iter(mine), None)
        return {"id": g["id"], "article": g["article"], "fixed": False, "why": "guess"} if g else {}
    c = next((c for c in cands if c.get("road") == road), None)
    if c is None:
        return {}
    why = "fit_no" if c.get("fit_no") or c.get("fit_said_no") else "hypothesis" if str(inp.get("settled_charge_rule") or "") in HYPOTHESIS_RULES \
        else ""
    return {"id": c["id"], "article": c["article"], "fixed": not why, "why": why}


def act_road(c: Dict[str, Any]) -> bool:
    """79.19.40.14 (item 8): the candidate came by the challenged act's road."""
    road = str((config().get("roads") or {}).get("act") or "atto impugnato: {kind}")
    return str(c.get("road") or "").startswith(road.split("{")[0].rstrip(": "))


def fixed_act(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """79.19.40.14 (item 8): {"id", "article", "kind", "words", "fixed", "why"} of an administrative case's challenged
    act (the input's «challenged_act»: intake.challenged_act) -- its first graded rule among the candidates (the road
    «atto impugnato») is the «linea», as the fixed charge is (fixed_charge): «fixed» False with why «fit_no» (the fit
    said «no» to it) or «user_named» (the user names an article among the candidates that is none of the act's: the
    user's wins); why «not_graded» and no id when none of the act's rules is graded; {} with no act."""
    act = inp.get("challenged_act") or {}
    if not act.get("kind"):
        return {}
    base = {"kind": str(act.get("kind") or ""), "words": str(act.get("words") or ""),
            "articles": act_articles(act, inp), **act_match(act)}
    c = next((c for c in cands if act_road(c)), None)
    if c is None:
        return {**base, "id": "", "article": "", "fixed": False, "why": "not_graded"}
    named = [x["article"] for x in cands if not act_road(x) and user_named(x["article"], inp)]
    why = "fit_no" if c.get("fit_no") or c.get("fit_said_no") else "user_named" if named else ""
    return {**base, "id": c["id"], "article": c["article"], "fixed": not why, "why": why,
            **({"user_named": named} if named else {})}


# 79.19.40.42 (part 1): the message's line for a verified charge of several articles («bozza»; label
# «charge_fixed_many» in data/line_step.json)
CHARGE_FIXED_MANY = ("{ids} (artt. {articles}) sono l'addebito definito, già fissato: {id} è la «linea», gli altri "
                     "restano contestati e non vanno esclusi. Agli altri candidati assegna «subordinata» o «esclusa».")
NO_ACT_CHARGE = "charge_fixed"      # 79.19.40.15 (item 2): a fixed charge leads -- the act not read for the lead
NO_ACT = "no_act"                   # no act and no reason given (an input without «challenged_act_why»)


def no_act(inp: Dict[str, Any], fixed: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.15 (item 2): act_fixed's entry when fixed_act gives none -- {"kind" (the act's, when a fixed charge set
    it aside), "fixed": False, "why"}: NO_ACT_CHARGE when the charge was fixed, else the input's «challenged_act_why»
    (intake.ACT_WHY_*, «not_administrative»), else NO_ACT."""
    act = inp.get("challenged_act") or {}
    why = NO_ACT_CHARGE if fixed.get("fixed") else str(inp.get("challenged_act_why") or NO_ACT)
    return {"kind": str(act.get("kind") or ""), "words": str(act.get("words") or ""),
            "articles": list(act.get("articles") or []), "id": "", "article": "", "fixed": False, "why": why,
            **act_match(act)}


def act_match(act: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.16 (item 4): the case sentence the act was matched on, the model's quote and the match's ratio
    (intake.sentence_match), for act_fixed's log; {} for an act without them."""
    if not act.get("sentence"):
        return {}
    return {"sentence": str(act.get("sentence") or ""), "quoted": str(act.get("quoted") or ""),
            "match": act.get("match")}


def defence_candidates(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]] = (),
                       unlisted_out: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """v79.19.36.1 (Flav, after row 156): an accused's «difesa» candidates (D1..) -- the fitted norms of the case's
    general-part section (analysis_step.defence_article: cause di giustificazione, scriminanti, attenuanti …) graded 2
    or more, never one the fit verifiably said «no» to nor a C candidate's article; grade first, then the reranker's
    place; at most «max_defences» (0: none). Each a candidate as the C ones (_candidate), road «defence». [] for any
    other client (accused). 79.19.37.1 (row 173): only an article of data/defence_articles.json (defence_listed) -- a
    general-part record graded 2+ not listed is none, logged «line_defence_unlisted» {left_out} (and added to
    unlisted_out). 4 Dec review (row 177): «max_defences» ships 0 -- a named «linea difensiva» reaches the writer first
    and the page is built on it: on the four accused cases of 3-4 Dec the ten answers with one graded 2.83, the ten
    without 3.59 (the stalker case 3.33 / 2.00 / 1.67 with, 4.44 / 4.50 / 4.50 without). The general-part records
    still reach the writer as «parte generale»."""
    A = _A()
    room = int(config().get("max_defences") or 0)
    if not room or not accused(inp):
        return []
    labels, by_label, grades, places, order = _book(inp)
    taken = {c["article"] for c in cands}
    contractual = bool(inp.get("contractual"))
    fitted = [label for label in labels if label not in taken and isinstance(grades.get(label), int)
              and grades[label] >= 2 and A.defence_article(label, contractual)
              and not by_label[label].get("fit_no_verified")]
    unlisted = [label for label in fitted if not defence_listed(label)]
    if unlisted:            # row 173: 61, 110, 133 c.p. … were offered and named «linea difensiva» on 79.19.37
        _log("line_defence_unlisted", {"left_out": unlisted})
        if unlisted_out is not None:
            unlisted_out.extend(unlisted)
    pool = sorted((label for label in fitted if label not in unlisted),
                  key=lambda x: (-grades[x],) + _place(x, places, order))
    road = str((config().get("roads") or {}).get("defence") or "parte generale, per la difesa")
    return [_candidate(by_label[label], f"D{i + 1}", road, grades[label], inp) for i, label in enumerate(pool[:room])]


# --- B. the call ------------------------------------------------------------------------------------------------------

def _grade_word(grade: Any) -> str:
    labels = config().get("labels") or {}
    return str(labels.get("grade") or "grado {grade}").format(grade=grade) if isinstance(grade, int) \
        else str(labels.get("ungraded") or "non graduato")


def side_text(inp: Dict[str, Any]) -> str:
    """v79.19.36.1: the client's side in one sentence (labels «side»: «difesa_penale» for an accused, else the input's
    side -- attore | difesa | neutro), the client's name in it when the input has one."""
    sides = (config().get("labels") or {}).get("side") or {}
    side = str(inp.get("side") or _A().SIDE_NEUTRAL)
    key = "difesa_penale" if accused(inp) else side
    name = " ".join(str(inp.get("client") or "").split())
    return str(sides.get(key) or sides.get(_A().SIDE_NEUTRAL) or "").format(name=f", {name}," if name else "")


def _block(c: Dict[str, Any], labels: Dict[str, Any]) -> List[str]:
    road = str(labels.get("road") or "strada: {road}").format(road=c["road"])
    head = f"[{c['id']}] art. {c['article']}" + (f" — {c['rubrica']}" if c.get("rubrica") else "")
    out = [f"{head} ({_grade_word(c.get('grade'))}; {road})"]
    if c.get("fit_note"):               # v79.19.36.1 (row 161): the fit's verdict and the facts it cited
        out.append(c["fit_note"])
    if c.get("text"):
        out.append(f"{labels.get('text') or 'Testo'}: {c['text']}")
    return out


def human_text(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]],
               defences: Sequence[Dict[str, Any]] = ()) -> str:
    """The step's message: v79.19.36.1 the client's side first (side_text), the facts, the questions, the candidates
    (each with its fit note), an accused's «difesa» candidates (defences), the listed records."""
    labels = config().get("labels") or {}
    side = side_text(inp)
    parts = [labels.get("client") or "CLIENTE", side, ""] if side else []
    parts += [labels.get("facts") or "FATTI DEL CASO"]
    parts += [f"{s['id']}. {s['text']}" for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
    if inp.get("questions"):
        parts += ["", labels.get("questions") or "DOMANDE"] + [f"- {q}" for q in inp["questions"]]
    from . import established
    if established.remedy_by_function() and (inp.get("condotta") or {}).get("kind"):     # 79.19.40.46 (part 2)
        parts += ["", established.CONDOTTA_STEP_LINE.format(kind=inp["condotta"]["kind"],
                                                           ids=", ".join(inp["condotta"].get("ids") or []))]
    note = str((inp.get("distinction") or {}).get("block") or "")
    if note:                    # 79.19.40.23 (DISTINCTION_NOTES): before the candidates
        parts += ["", note]
    parts += ["", labels.get("candidates") or "ARTICOLI CANDIDATI (in ordine)"]
    for c in cands:
        ids = c.get("capo_ids") or []
        if ids and c.get("id") == ids[0]:       # 79.19.40.22 (item 1c): one Capo's articles together, one slot
            parts.append(str(labels.get("same_capo") or "Stesso istituto ({capo}): {ids}, un solo posto").format(
                capo=c.get("capo") or "", ids=", ".join(ids)))
        parts += _block(c, labels)
    pairs = str(inp.get(PAIRS_BLOCK_KEY) or "")
    if pairs:                   # 79.19.40.48 (ARTICLE_PAIRS, part 2): after the candidates
        parts += ["", pairs]
    if defences:
        parts += ["", labels.get("defences") or "ARTICOLI PER LA DIFESA"]
        for d in defences:
            parts += _block(d, labels)
    if others:
        parts += ["", labels.get("others") or "ALTRI ARTICOLI DI GRADO 2 O 3 (solo per id)"]
        parts += [f"[{o['id']}] art. {o['article']}" + (f" — {o['rubrica']}" if o.get("rubrica") else "")
                  + f" ({_grade_word(o.get('grade'))})" for o in others]
    fixed = fixed_charge(inp, cands)
    many = [c for i in fixed.get("charged_ids") or [] for c in cands if c["id"] == i]
    plan = inp.get("elements_plan") if isinstance(inp.get("elements_plan"), dict) else {}
    if plan.get("lead_id") and not fixed.get("fixed"):      # 79.19.40.46 (part 3b): the lead the elements fixed
        parts += ["", str(labels.get("elements_fixed") or established.ELEMENTS_FIXED_NOTE).format(
            id=plan["lead_id"], article=plan["lead_article"])]
    elif plan.get("open"):                                  # 79.19.40.46 (part 3b): no candidate established
        parts += ["", str(labels.get("elements_open") or established.OPEN_NOTE)]
    elif fixed.get("fixed") and len(many) > 1:  # 79.19.40.42 (part 1): a charge of several articles, all fixed
        note = str(labels.get("charge_fixed_many") or CHARGE_FIXED_MANY).format(
            ids=", ".join(c["id"] for c in many), articles=", ".join(c["article"] for c in many), id=fixed["id"])
        if defences:
            note += " " + str(labels.get("charge_fixed_defence") or
                              "Tra gli articoli D puoi indicare una «linea difensiva».")
        parts += ["", note]
    elif fixed.get("fixed"):        # 79.19.37.1 (row 172): the charge is the «linea»; the reply assigns the rest
        note = str(labels.get("charge_fixed") or
                   "{id} (art. {article}) è la «linea»: è l'addebito definito, già fissato. Agli altri candidati "
                   "assegna «subordinata» o «esclusa».").format(id=fixed["id"], article=fixed["article"])
        if defences:
            note += " " + str(labels.get("charge_fixed_defence") or
                              "Tra gli articoli D puoi indicare una «linea difensiva».")
        parts += ["", note]
    elif fixed.get("guard"):        # 79.19.40.74 (4, CHARGE_GUARD): the charge a hint, the step chooses
        parts += ["", str(labels.get("charge_guard") or GUARD_HINT).format(id=fixed["id"], article=fixed["article"])]
    elif penal_view(inp) and guessed(inp) and guess_open():     # 79.19.40.45 (part 2c): no charge -- the step qualifies
        parts += ["", str(labels.get("no_charge") or NO_CHARGE_NOTE)]
    elif penal_view(inp):           # 79.19.40.24 (item 1a): in a penal rito the «linea» is an offence
        parts += ["", str(labels.get("penal_lead") or
                          "Rito penale: la «linea» è uno dei reati candidati C; un altro articolo può sostenere al più "
                          "una «subordinata».")]
    if attempt_asked(inp):          # 79.19.40.29 (part 3a, ATTEMPT_EXPOSURE): one more field, the «linea»'s only
        parts += ["", str(labels.get("attempt_field") or "Per la sola «linea» aggiungi il campo \"tentato\": true "
                          "se, sui fatti, il reato è soltanto tentato (art. 56 c.p.), false se è consumato.")]
    elif (act := fixed_act(inp, cands)).get("fixed"):     # 79.19.40.14 (item 8): the challenged act's rule leads
        parts += ["", str(labels.get("act_fixed") or
                          "{id} (art. {article}) è la «linea»: disciplina l'atto impugnato ({kind}). Le norme sulla "
                          "materia sottostante sono «subordinata» o «esclusa».").format(
                              id=act["id"], article=act["article"], kind=act["kind"])]
    return "\n".join(parts)


def build_messages(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]],
                   defences: Sequence[Dict[str, Any]] = ()) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content=prompt_system()), HumanMessage(content=human_text(inp, cands, others, defences))]


_LINES_ERROR_RE = re.compile(r"^(\d+) linee valide")


def retry_messages(messages: Sequence[Any], over: Sequence[Dict[str, Any]], error: str = "",
                   record: Optional[Dict[str, Any]] = None,
                   non_offence: Optional[Dict[str, Any]] = None,
                   lead_only: Optional[Dict[str, Any]] = None) -> Tuple[List[Any], str]:
    """v79.19.36.2 (addendum): (the retry's messages, the line added) -- after a «linea» refused on a verified «no»
    (over: the attempts' «line_over_fit_no», its outcome «refused»), the human message ends with one line naming it
    (label «retry_fit_no»). 4 Dec review (row 169): after a reply with no single «linea» (error: check_roles' «N linee
    valide»), one line saying so (label «retry_one_line») -- the same messages at temperature 0 returned the same
    reply in 5 of 5 such retries. The same messages and "" otherwise."""
    labels = config().get("labels") or {}
    refused = next((r for r in reversed(list(over)) if r.get("outcome") == "refused"), None)
    count = _LINES_ERROR_RE.match(str(error or ""))
    if not messages or (refused is None and count is None and not record and not non_offence and not lead_only):
        return list(messages), ""
    from langchain_core.messages import HumanMessage
    if lead_only:                       # 79.19.40.29 (part 2b): another «linea» than the note's lead
        note = str(labels.get("retry_note_lead") or
                   "{id} non è tra gli articoli che la nota di distinzione presenta come linea: la «linea» è uno di "
                   "questi: {leads}; agli altri candidati assegna «subordinata» o «esclusa»").format(
            id=lead_only["id"], leads=", ".join(f"{x['id']} (art. {x['article']})" for x in lead_only["lead"]))
    elif non_offence:                     # 79.19.40.24 (item 1c): a non-offence named the «linea» in a penal rito
        note = str(labels.get("retry_non_offence") or
                   "{id} (art. {article}) non è un reato: può essere al più «subordinata»; scegli la «linea» tra i "
                   "reati candidati C").format(id=non_offence["id"], article=non_offence["article"])
    elif record:                        # 79.19.40.21 (item 2c): an R record named the «linea»
        note = str(labels.get("retry_record_line") or
                   "{id} è elencato senza testo: può essere al più «subordinata»; scegli la «linea» tra i candidati "
                   "C").format(id=record["id"])
    elif refused is not None and refused.get("verified") is False:        # 79.19.40 (row 200): a «no» not verified
        note = str(labels.get("retry_fit_no_unverified") or
                   "{id} ha giudizio di applicabilità «no»: può essere al più «subordinata»; scegli un'altra "
                   "«linea»").format(id=refused["id"])
    elif refused is not None:
        note = str(labels.get("retry_fit_no") or
                   "{id} ha giudizio «no» verificato: può essere al più «subordinata»; scegli un'altra «linea»").format(
            id=refused["id"])
    else:
        note = str(labels.get("retry_one_line") or
                   "La risposta precedente indicava {n} «linea»: serve esattamente una «linea»; le altre linee "
                   "sostenibili sono «subordinata».").format(n=count.group(1))
    return list(messages[:-1]) + [HumanMessage(content=f"{messages[-1].content}\n\n{note}")], note


_OPEN_FENCE_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)


def _complete_items(text: str) -> List[Any]:
    """The complete JSON values of an array never closed («[{…}, {…}, {"id": "R2", "ruolo":»), in order -- [] when
    the text opens no array or holds none whole."""
    dec = json.JSONDecoder()
    if not text.startswith("["):
        return []
    out, at = [], 1
    while True:
        while at < len(text) and text[at] in " \t\r\n,":
            at += 1
        try:
            value, at = dec.raw_decode(text, at)
        except ValueError:
            return out
        out.append(value)


def parse_reply(raw: Any) -> Tuple[List[Dict[str, str]], bool]:
    """B: (the reply read strictly -- [{id, ruolo, perche}], whether it was cut off); ValueError for anything else.
    v79.19.36: a reply whose array never closed (cut at max_tokens; an opening ```json fence never closed either) is
    read up to its last complete item -- at least one; an array closed but not JSON is malformed as before."""
    text = str(raw or "").strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    elif text.startswith("```"):
        text = _OPEN_FENCE_RE.sub("", text, count=1).strip()
    cut = False
    try:
        data = json.loads(text)
    except ValueError as exc:
        data = _complete_items(text) if text.startswith("[") and not text.rstrip().endswith("]") else []
        if not data:
            raise ValueError(f"nessun array JSON: {exc}") from None
        cut = True
    if not isinstance(data, list) or not data:
        raise ValueError("la risposta non è un array JSON di ruoli")
    return _items(data), cut


def parse_roles(raw: Any) -> List[Dict[str, str]]:
    """B: the reply read strictly -- [{id, ruolo, perche}]; ValueError for anything else (parse_reply's items)."""
    return parse_reply(raw)[0]


def _items(data: Sequence[Any]) -> List[Dict[str, str]]:
    out = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("un elemento dell'array non è un oggetto")
        rid, ruolo = item.get("id"), item.get("ruolo")
        ruolo = _RUOLO_SPELLINGS.get(ruolo, ruolo) if isinstance(ruolo, str) else ruolo     # v79.19.36.1
        why = item.get("perché", item.get("perche"))
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("un elemento senza id")
        if ruolo not in RUOLI:
            raise ValueError(f"ruolo non ammesso: {ruolo!r}")
        if not isinstance(why, str):
            raise ValueError("un elemento senza perché")
        got = {"id": rid.strip(), "ruolo": ruolo, "perche": " ".join(why.split())}
        if isinstance(item.get("tentato"), bool):       # 79.19.40.29 (part 3a): the lead offence attempted or not
            got["tentato"] = item["tentato"]
        out.append(got)
    return out


def read_id(raw: str, entries: Sequence[Dict[str, Any]]) -> Optional[str]:
    """v79.19.36 (row 152 in this step): the id of the candidate or listed record an id written as an article names --
    «640 c.p.», «640cp», «A640cp», an element id «A640cp:E4» or a period id «A640cp.1» of it (analysis_step.resolve on
    the entries' articles); None for any other text."""
    A = _A()
    labels = [e["article"] for e in entries]
    text = str(raw or "").strip()
    got = A._eid_split(text)
    label = (A.resolve(got[0], labels) if got and got[0] else None) or A.resolve(text, labels)
    return next((e["id"] for e in entries if label and e["article"] == label), None)


class RecordLine(ValueError):
    """79.19.40.21 (item 2c): a «linea» on an R record (shown without its text) -- refused on both attempts."""


class NonOffenceLine(ValueError):
    """79.19.40.24 (item 1c): a «linea» on an article that is no offence in a penal rito -- refused on both attempts."""


class NoteLeadLine(ValueError):
    """79.19.40.29 (part 2b, NOTE_LEAD_ONLY): a «linea» on another article than an applied note's lead offered --
    refused on the first attempt, its retry naming them."""


class FitNoLine(ValueError):
    """v79.19.36.2 (addendum): a «linea» on a candidate the fit verifiably said «no» to -- refused (the reply is
    malformed, retried once)."""


def check_roles(items: Sequence[Dict[str, str]], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]],
                defences: Sequence[Dict[str, Any]] = (), refuse_fit_no: bool = True,
                over_log: Optional[List[Dict[str, Any]]] = None, charge_id: str = "",
                fixed_id: str = "", refuse_record_line: bool = False,
                record_log: Optional[List[Dict[str, Any]]] = None, refuse_non_offence: bool = False,
                non_offence_log: Optional[List[Dict[str, Any]]] = None, lead_only: Sequence[str] = (),
                refuse_lead_only: bool = False, lead_only_log: Optional[List[Dict[str, Any]]] = None,
                charged_ids: Sequence[str] = (), branch_sub: Sequence[str] = (),
                branch_lead: Sequence[str] = (), bound: Sequence[str] = (), note_defence: bool = False,
                hint: bool = False) -> Dict[str, Any]:
    """B: {"roles" [{id, article, ruolo, perche, altro, difesa}], "bad_ids", "altro", "read_ids", "ignored", "defence",
    "defence_ignored"} -- an id neither a candidate's nor a listed record's dropped (v79.19.36, row 152: unless it is
    written as one of their articles -- read_id, «read_ids» {written: id}), an id once (its first item); a listed
    record given «esclusa» ignored (v79.19.36: an R id names a line only; «ignored»). v79.19.36.1: a D id (defences, an
    accused's general-part candidates) names the «linea difensiva» only -- given «linea» or «subordinata» it is read so;
    «esclusa», or a D after the first, ignored («defence_ignored»), as a C or R id given «linea difensiva»; «defence»
    the D id named. ValueError unless exactly one «linea» remains. v79.19.36.2 (addendum): a C candidate the fit
    verifiably said «no» to («fit_no») may be «subordinata» only -- a «linea» on it refused (FitNoLine, refuse_fit_no:
    the first attempt) or read as «esclusa» (the retry); each such item logged «line_over_fit_no» {id, article, ruolo,
    outcome (subordinata | refused | esclusa), fit_reason, perche} and kept in «over_fit_no» (over_log: the attempts'
    list, shared). 79.19.37.1 (row 172): fixed_id -- the «addebito definito» candidate fixed as the «linea»
    (fixed_charge): the reply's «linea» on another C or R id read as «subordinata» («demoted»), its role for the charge
    kept in «charge_fixed» only («said», «said_perche») -- not «linea»: the charge is the «linea» all the same, as
    row 168 makes it («charge_forced»)."""
    known = {c["id"]: (c, "C") for c in cands}
    known.update({o["id"]: (o, "R") for o in others})
    known.update({d["id"]: (d, "D") for d in defences})
    roles: List[Dict[str, Any]] = []
    bad: List[str] = []
    read: Dict[str, str] = {}
    ignored: List[str] = []
    off: List[str] = []
    over = over_log if over_log is not None else []
    seen: set = set()
    said: Dict[str, str] = {"said": "", "said_perche": ""}      # row 172: the reply's role for the fixed charge
    demoted: List[Dict[str, str]] = []
    sub_demoted: List[str] = []                                 # 79.19.40.53: a branch not settled named «linea»
    # 79.19.40.55.1 (Repair 2): the chosen branch's lead among the candidates -- else a branch not settled stands
    pick = next((x for x in branch_lead if x in known and known[x][1] == "C"), None)
    for it in items:
        rid = it["id"].upper()
        if rid not in known:
            as_id = read_id(it["id"], list(cands) + list(others) + list(defences))
            if as_id is None:
                bad.append(it["id"])
                continue
            read[it["id"]] = rid = as_id
        if rid in seen:
            continue
        seen.add(rid)
        entry, kind = known[rid]
        ruolo = it["ruolo"]
        if fixed_id and rid == fixed_id:            # 79.19.37.1 (row 172): the charge is the «linea» whatever it says
            said = {"said": ruolo, "said_perche": it["perche"]}
            if ruolo != LINEA and not hint:         # 79.19.40.69 (LINE_FIXED_AS_HINT): its own role kept
                continue
        elif rid in charged_ids and not (hint and ruolo == LINEA):      # .69: the model's «linea» kept under the hint
            # 79.19.40.42 (part 1): another article of the verified charge -- contested,
            if ruolo == LINEA:          # never excluded nor the «linea»: kept as «subordinata»
                demoted.append({"id": rid, "article": entry["article"], "perche": it["perche"]})
            roles.append({"id": rid, "article": entry["article"], "ruolo": SUBORDINATA, "perche": it["perche"],
                          "altro": False, "difesa": False, "addebito": True})
            continue
        elif fixed_id and ruolo == LINEA and kind in ("C", "R") and not hint:      # .69: no demotion under the hint
            demoted.append({"id": rid, "article": entry["article"], "perche": it["perche"]})
            ruolo = SUBORDINATA
        if branch_sub and kind == "C" and rid in branch_sub and ruolo == LINEA and rid != fixed_id and pick is None:
            # 79.19.40.55.1 (Repair 2): the chosen branch's lead not offered -- the model's «linea» stands; logged
            _log(BRANCH_SUB_EVENT, {"id": rid, "article": entry["article"], "perche": it["perche"],
                                    "outcome": BRANCH_SUB_KEPT})
        elif branch_sub and kind == "C" and rid in branch_sub and ruolo == LINEA and rid != fixed_id:
            # 79.19.40.53 (NOTE_BRANCHES): a branch the facts did not settle -- «subordinata» at most; logged
            _log(BRANCH_SUB_EVENT, {"id": rid, "article": entry["article"], "perche": it["perche"],
                                    "outcome": SUBORDINATA})
            sub_demoted.append(rid)
            ruolo = SUBORDINATA
        if kind == "R" and ruolo == ESCLUSA:        # v79.19.36: an R id names a line only
            ignored.append(rid)
            continue
        if kind == "D":                             # v79.19.36.1: a D id names the defence line only, once
            if ruolo == ESCLUSA or any(r["ruolo"] == DIFENSIVA for r in roles):
                off.append(rid)
                continue
            ruolo = DIFENSIVA
        elif ruolo == DIFENSIVA:                    # no defence candidate
            off.append(rid)
            continue
        if kind == "C" and (entry.get("note_lead") or entry.get("note_bound")) and \
                (entry.get("fit_no") or entry.get("fit_said_no")) and ruolo in (LINEA, SUBORDINATA):
            # 79.19.40.28 (part 2, NOTE_LEAD): a note's lead article -- the fit's «no» does not refuse it; logged
            _log("line_note_lead", {"id": rid, "article": entry["article"], "ruolo": ruolo,
                                    "fit_no": bool(entry.get("fit_no")), "fit_said_no": bool(entry.get("fit_said_no")),
                                    "fit_reason": str(entry.get("fit_reason") or ""), "perche": it["perche"]})
        elif kind in ("C", "R") and (entry.get("fit_no") or entry.get("fit_said_no")) and ruolo in (LINEA, SUBORDINATA):
            # v79.19.36.2 (addendum): over the fit's verified «no» -- «subordinata» at most (row 125: never the line).
            # 79.19.40 (row 200): any «no» of the fit, verified or not («fit_said_no»), on a C or an R id alike
            verified = bool(entry.get("fit_no"))
            rec = {"id": rid, "article": entry["article"], "ruolo": ruolo,
                   "outcome": SUBORDINATA if ruolo == SUBORDINATA else ("refused" if refuse_fit_no else ESCLUSA),
                   "fit_reason": str(entry.get("fit_reason") or ""), "perche": it["perche"],
                   **({} if verified else {"verified": False})}
            over.append(rec)
            _log("line_over_fit_no", rec)
            if ruolo == LINEA and refuse_fit_no:
                raise FitNoLine(f"{rid} (art. {entry['article']}): giudizio «no»"
                                f"{' verificato' if verified else ''}, al più «subordinata»")
            if ruolo == LINEA and kind == "R":      # an R id names a line only: the retry's «esclusa» is no item
                ignored.append(rid)
                continue
            if ruolo == LINEA:
                ruolo = ESCLUSA
        if refuse_non_offence and kind in ("C", "R") and ruolo == LINEA and not offence(entry["article"]):
            # 79.19.40.24 (item 1c): in a penal rito the «linea» is an offence -- refused, retried once, then the
            # best-placed offence candidate leads
            rec = {"id": rid, "article": entry["article"], "perche": it["perche"]}
            if non_offence_log is not None:
                non_offence_log.append(rec)
            _log("line_non_offence_lead_refused", rec)
            raise NonOffenceLine(f"{rid} (art. {entry['article']}): non è un reato, al più «subordinata»")
        if refuse_record_line and kind == "R" and ruolo == LINEA:
            # 79.19.40.21 (item 2c): an R record was shown without its text -- a subordinate at most, never the lead
            rec = {"id": rid, "article": entry["article"], "perche": it["perche"]}
            if record_log is not None:
                record_log.append(rec)
            _log("line_record_lead_refused", rec)
            raise RecordLine(f"{rid} (art. {entry['article']}): elencato senza testo, al più «subordinata»")
        roles.append({"id": rid, "article": entry["article"], "ruolo": ruolo, "perche": it["perche"],
                      "altro": kind == "R", "difesa": kind == "D",
                      **({"tentato": it["tentato"]} if "tentato" in it else {})})      # 79.19.40.29 (part 3a)
    for cid in charged_ids:             # 79.19.40.42 (part 1): a charged article the reply left out -- kept, contested
        if cid != fixed_id and cid in known and not any(r["id"] == cid for r in roles):
            roles.append({"id": cid, "article": known[cid][0]["article"], "ruolo": SUBORDINATA, "perche": "",
                          "altro": False, "difesa": False, "addebito": True})
    lines = [r for r in roles if r["ruolo"] == LINEA]
    forced = ""
    charge_id = charge_id or fixed_id               # row 172: the fixed charge, as row 168's
    charge = known.get(charge_id)
    if not lines and charge and charge[1] == "C" and not (charge[0].get("fit_no") or charge[0].get("fit_said_no")):
        # 4 Dec review (row 168): for an accused «linea» is the charge by the prompt's own rule («linea» indica
        # l'addebito) -- a reply that names none (the charge «esclusa» or left out, a D id given «linea») keeps its
        # other roles instead of failing the step. 79.19.37: 3 of 8 accused runs failed so, both attempts alike, and
        # fell back to one line (no subordinate, no «linea difensiva»); 79.19.36.1: 1 of 4. Never over the fit's
        # verified «no» (row 125); «charge_forced» the id.
        roles = [{"id": charge_id, "article": charge[0]["article"], "ruolo": LINEA, "perche": "", "altro": False,
                  "difesa": False}] + [r for r in roles if r["id"] != charge_id]
        lines, forced = roles[:1], charge_id
    if not lines and sub_demoted and pick:
        # 79.19.40.53 (NOTE_BRANCHES): the «linea» was a branch the facts did not settle -- the settled branch's lead
        # is the «linea» (its own role, when the reply gave one, made «linea»)
        mine = next((r for r in roles if r["id"] == pick), None)
        if mine is not None:
            mine["ruolo"] = LINEA
            roles = [mine] + [r for r in roles if r is not mine]
        else:
            roles = [{"id": pick, "article": known[pick][0]["article"], "ruolo": LINEA, "perche": "", "altro": False,
                      "difesa": False}] + roles
        lines = [r for r in roles if r["ruolo"] == LINEA]
        _log(BRANCH_SUB_EVENT, {"id": pick, "article": known[pick][0]["article"], "outcome": "lead_set",
                                "demoted": list(sub_demoted)})
    bound_got: Dict[str, Any] = {}
    bound_ids = [x for x in bound if x in known and known[x][1] == "C" and
                 not (refuse_non_offence and not offence(known[x][0]["article"]))]
    if bound_ids and not forced and not fixed_id and len(lines) <= 1:
        # 79.19.40.55 (NOTE_BRANCH_BOUND): the «linea» one of the bounding note's leads -- another named so is
        # «subordinata», the first bound lead in the reply's order (none «esclusa»), else by fused rank, takes its place
        model = lines[0] if lines else None
        bound_got = {"model_line": (model or {}).get("article") or None, "model_id": (model or {}).get("id") or "",
                     "replaced": False}
        if model is None or model["id"] not in bound_ids:
            given = {r["id"]: r for r in roles}
            pick = next((r["id"] for r in roles if r["id"] in bound_ids and r["ruolo"] != ESCLUSA), None) or \
                bound_ids[0]
            if model is not None:
                model["ruolo"] = SUBORDINATA
            mine = given.get(pick)
            if mine is not None:
                mine["ruolo"] = LINEA
                roles = [mine] + [r for r in roles if r is not mine]
            else:
                roles = [{"id": pick, "article": known[pick][0]["article"], "ruolo": LINEA, "perche": "",
                          "altro": False, "difesa": False}] + roles
            lines = [r for r in roles if r["ruolo"] == LINEA]
            bound_got.update(replaced=True, set=pick, line=known[pick][0]["article"])
            _log(BOUND_EVENT, {"id": (model or {}).get("id") or "", "article": bound_got["model_line"] or "",
                               "outcome": "lead_set", "set": pick, "set_article": known[pick][0]["article"],
                               "bound": [known[x][0]["article"] for x in bound_ids]})
    # 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL): no «linea» left and a note's general-part article for the defence --
    # not malformed: «no_line», note_defence sets the lines
    no_line = not lines and note_defence
    if len(lines) != 1 and not no_line:
        said = ", ".join(f"{r['id']}={r['ruolo']}" for r in roles)       # row 169: what the reply did say
        raise ValueError(f"{len(lines)} linee valide (una sola richiesta)" + (f"; id sconosciuti: {bad}" if bad else "")
                         + (f"; ruoli: {said}" if said else ""))
    lead_ids = [x for x in lead_only or [] if x in known and known[x][1] == "C"]
    if lead_ids and lines and lines[0]["id"] not in lead_ids and not (fixed_id and lines[0]["id"] == fixed_id):
        # 79.19.40.29 (part 2b, NOTE_LEAD_ONLY): an applied note's lead articles offered -- the «linea» is one of them:
        # another refused once (NoteLeadLine, the retry's note names them); on the retry the model's «linea» is read
        # as «subordinata» and the lead it ranked (a «subordinata» first, then any not «esclusa», then the list's
        # first) is the «linea»; its other roles kept
        rec = {"id": lines[0]["id"], "article": lines[0]["article"], "perche": lines[0]["perche"],
               "lead": [{"id": x, "article": known[x][0]["article"]} for x in lead_ids]}
        if refuse_lead_only:
            if lead_only_log is not None:
                lead_only_log.append({**rec, "outcome": "refused"})
            _log("line_note_lead_only", {**rec, "outcome": "refused"})
            raise NoteLeadLine(f"{rec['id']} (art. {rec['article']}): la «linea» è uno degli articoli che la nota "
                               f"presenta come linea ({', '.join(x['id'] for x in rec['lead'])})")
        given = {r["id"]: r for r in roles}
        pick = next((x for x in lead_ids if (given.get(x) or {}).get("ruolo") == SUBORDINATA), None) or \
            next((x for x in lead_ids if (given.get(x) or {}).get("ruolo") != ESCLUSA), None) or lead_ids[0]
        lines[0]["ruolo"] = SUBORDINATA
        mine = given.get(pick)
        if mine is not None:
            mine["ruolo"] = LINEA
            roles = [mine] + [r for r in roles if r is not mine]
        else:
            roles = [{"id": pick, "article": known[pick][0]["article"], "ruolo": LINEA, "perche": "", "altro": False,
                      "difesa": False}] + roles
        lines = [r for r in roles if r["ruolo"] == LINEA]
        if lead_only_log is not None:
            lead_only_log.append({**rec, "outcome": "lead_set", "set": pick})
        _log("line_note_lead_only", {**rec, "outcome": "lead_set", "set": pick})
    if hint and lines and (fixed_id or charged_ids) and lines[0]["id"] != fixed_id:     # 79.19.40.69: a departure
        _log(HINT_EVENT, {"fixed": known[fixed_id][0]["article"] if fixed_id in known else "",
                          "charged": [known[x][0]["article"] for x in charged_ids if x in known],
                          "lead": lines[0]["article"], "where": "check_roles"})
    return {"roles": roles, "bad_ids": bad, "altro": [r["id"] for r in roles if r["altro"]], "read_ids": read,
            "ignored": ignored, "defence": next((r["id"] for r in roles if r["difesa"]), ""),
            "defence_ignored": off, "over_fit_no": list(over), "charge_forced": forced,
            "charge_fixed": {**said, "demoted": demoted} if fixed_id else {},
            **({"bound": bound_got} if bound else {}), **({"no_line": True} if no_line else {})}


# --- the analysis -----------------------------------------------------------------------------------------------------

def record_elements(label: str, inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The line article's schema elements (the input's, in order; a ruling's rule left out) with the record's own
    verdict -- «provato», «contestato» (an element its record marks contested), else «da_provare»; an element the record
    reads «non pertinente» (absent from the input's «graded») left out; origine RECORD_ORIGIN."""
    A = _A()
    norm = next((n for n in inp.get("norms") or [] if n.get("article") == label), None) or {}
    graded = next((g for g in inp.get("graded") or [] if isinstance(g, dict) and g.get("article") == label), None)
    status = {str(e.get("id")): e for e in (graded or {}).get("elements") or [] if isinstance(e, dict)}
    out = []
    for e in norm.get("elements") or []:
        if e.get("ruling"):
            continue
        rec = status.get(str(e.get("id")))
        if graded is not None and rec is None:
            continue
        base = A._base_element(e, RECORD_ORIGIN)
        if rec and rec.get("contested"):
            base["esito"] = A.CONTESTATO
        elif rec and str(rec.get("status") or "") == "provato":
            base["esito"] = A.PROVATO
        out.append(base)
    return out


def _line(c: Dict[str, Any], inp: Dict[str, Any], why: str, stato: str) -> Dict[str, Any]:
    n = next((x for x in list(inp.get("norms") or []) + list(inp.get("fed") or [])       # 79.19.40.45: a fed article
              + list((inp.get("distinction") or {}).get("lead_norms") or [])          # 79.19.40.55.1: a note's lead
              if x.get("article") == c["article"]), None) or {}
    return {"articolo": c["article"], "elemento_in_gioco": None, "elemento_id": None, "eid": None, "tesi": why,
            "tesi_modello": why, "cita_fatti": [], "cita_norma": [], "stato": stato, "candidato": c["id"],
            "strada": c.get("road") or (f"altro, {_grade_word(c.get('grade'))}" if str(c["id"]).startswith("R")
                                        else ""),
            "fit": str(n.get("fit") or "")}


def build_analysis(inp: Dict[str, Any], lead: Dict[str, Any], sub: Optional[Dict[str, Any]],
                   fallback: bool = False, subs: Sequence[Dict[str, Any]] = (),
                   defence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The analysis (finish's keys). v79.19.36: subs -- every «subordinata» in the reply's order (SUBORDINATES; sub the
    first). v79.19.36.1: defence -- the «linea difensiva» (analysis_step.DEFENCE_LINE; None: none)."""
    A = _A()
    subs = list(subs) or ([sub] if sub else [])
    lines = [x for x in [lead] + subs + [defence] if x]
    return {"linea_principale": lead, "linea_subordinata": sub, A.SUBORDINATES: subs, A.DEFENCE_LINE: defence,
            "elementi": {x["articolo"]: record_elements(x["articolo"], inp) for x in lines},
            "element_from_ruling": [], "affermazioni_di_diritto": [],
            "rimedi": [n["article"] for n in inp.get("norms") or [] if n.get("remedy")],
            "frame_charge": inp.get("charge") or "", "frame_charge_missing": False,
            "contractual": inp.get("contractual"), "frame_charge_overridden": False,
            "charge_hypothesis": inp.get("charge_hypothesis") or "", "claimant": bool(inp.get("claimant")),
            "side": inp.get("side") or A.SIDE_NEUTRAL, "obiezioni": [], "eccezioni": [], "rejected": [],
            "fallback_skipped_reason": FALLBACK_RULE if fallback else A.SKIP_LINE_VERIFIED}


# 79.19.40.57 (Repair 2, NOTE_LEAD_AS_DEFENCE, default false): an accused with a fixed charge and an applied note whose
# lead (the chosen branch's, a note «lead», else the bound lead the line takes under NOTE_BRANCH_BOUND) is another
# offence, not heavier than the charge -- that article is the «linea difensiva» (a requalification), set by code after
# check_roles; the charge stays the «linea», the accusation's thesis. Before, lead_rule kept it from the «linea» (logged
# «regola di ruolo: addebito fissato» under note_branches «why_not_held») and nothing took it up. The lead taken: the
# chosen branch's first, then a note «lead», then the bound leads in their rank; never the charge or another charged
# article, never a non-offence, never one of heavier_than_charge's (those are never offered: lead_rule). A «linea
# difensiva» the reply gave another id (an accused's general-part D) gives way, named in the log («displaced»). Then
# WRITER_LINE_HOLDS checks the opinion against it (must_use.client_line: the step's «linea difensiva»). Logged
# note_lead_as_defence {charge, article, note, branch, id, was, displaced?}. Off: .56.
LEAD_AS_DEFENCE_EVENT = "note_lead_as_defence"


def lead_as_defence(inp: Dict[str, Any], got: Dict[str, Any], cands: Sequence[Dict[str, Any]],
                    fixed: Dict[str, Any]) -> Dict[str, Any]:
    """The checked reply with the note's lead as the «linea difensiva» (see above); got unchanged when the switch is off
    or the case is not one."""
    from . import distinction_notes
    if not distinction_notes.lead_as_defence_on() or not accused(inp) or not (fixed or {}).get("fixed"):
        return got
    A = _A()
    dist = inp.get("distinction") or {}
    charge = str(fixed["article"])
    charged = set(fixed.get("charged_ids") or []) | {str(fixed.get("id") or "")}
    heavier = [str(x) for x in dist.get("heavier") or []]
    bound_order = [str(x) for x in dist.get("bound") or []]
    order = [c for c in cands if c.get("note_branch_lead")] + \
        [c for c in cands if c.get("note_lead") and not c.get("note_branch_lead")] + \
        sorted((c for c in cands if c.get("note_bound") and not c.get("note_lead")),
               key=lambda c: bound_order.index(c["article"]) if c["article"] in bound_order else len(bound_order))
    pick = next((c for c in order if c["id"] not in charged and not A.same_article(c["article"], charge)
                 and offence(c["article"]) and not any(A.same_article(c["article"], h) for h in heavier)), None)
    if pick is None:
        return got
    roles = list(got.get("roles") or [])
    mine = next((r for r in roles if r["id"] == pick["id"]), None)
    if mine is not None and mine["ruolo"] == LINEA:
        return got                          # the lead is the «linea» (no fixed charge took it): nothing to set
    displaced = [r["id"] for r in roles if r["ruolo"] == DIFENSIVA and r["id"] != pick["id"]]
    roles = [r for r in roles if r["id"] != pick["id"] and r["ruolo"] != DIFENSIVA]
    roles.append({"id": pick["id"], "article": pick["article"], "ruolo": DIFENSIVA,
                  "perche": str((mine or {}).get("perche") or ""), "altro": False, "difesa": True})
    origin = (dist.get("lead_from") or {}).get(pick["article"]) or {}
    rec = {"charge": charge, "article": pick["article"], "note": origin.get("note"), "branch": origin.get("branch"),
           "id": pick["id"], "was": str((mine or {}).get("ruolo") or ""),
           **({"displaced": displaced} if displaced else {})}
    _log(LEAD_AS_DEFENCE_EVENT, rec)
    return {**got, "roles": roles, "defence": pick["id"], "note_lead_as_defence": rec}


# 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL, default false; distinction_notes.apply's «defence_lead»): an accused and an
# applied note settling a listed general-part article -- that article is the step's «linea difensiva», set by code after
# the reply as NOTE_LEAD_AS_DEFENCE sets a requalification, whatever «max_defences» (the model is not asked; never a C
# candidate, never the «linea»). A reply with a valid «linea»: nothing else changes. A reply leaving no valid «linea»
# (check_roles «no_line»): not malformed, no fallback -- status ok, the «linea» the fixed or stated charge's candidate
# when there is one (charge_forced), none otherwise. A failed step (its fallback): the line added to the fallback's
# analysis. A «linea difensiva» the reply or NOTE_LEAD_AS_DEFENCE gave gives way: a D id's dropped, a C id's (a
# requalification) «subordinata» («displaced»). Logged line_note_defence {article, note, branch, charge,
# reply_had_line, displaced?, step?}. Off: .63.
NOTE_DEFENCE_EVENT = "line_note_defence"
NOTE_DEFENCE_ID = "NOTA"
NOTE_DEFENCE_ROAD = "nota di distinzione: linea difensiva"                                          # «bozza» (log)


def note_defence_of(inp: Dict[str, Any]) -> Dict[str, Any]:
    """{article, note, branch} of the note's general-part lead for an accused, {} with the switch off or none."""
    from . import distinction_notes
    if not distinction_notes.defence_general_on() or not accused(inp):
        return {}
    got = (inp.get("distinction") or {}).get("defence_lead")
    return dict(got) if isinstance(got, dict) and got.get("article") else {}


def note_defence_line(inp: Dict[str, Any], d: Dict[str, Any]) -> Dict[str, Any]:
    return _line({"article": str(d["article"]), "id": NOTE_DEFENCE_ID, "road": NOTE_DEFENCE_ROAD}, inp, "",
                 _A().VERIFIED)


def note_defence(inp: Dict[str, Any], got: Dict[str, Any], cands: Sequence[Dict[str, Any]],
                 others: Sequence[Dict[str, Any]], defences: Sequence[Dict[str, Any]], charge_id: str
                 ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """(the analysis of a checked reply with the note's article the «linea difensiva», the log record, the reply's
    roles as the analysis reads them) -- see above; (analysis_from_roles', {}, got) with no such article."""
    A = _A()
    d = note_defence_of(inp)
    if not d:
        return analysis_from_roles(inp, got, cands, others, defences), {}, got
    had = not got.get("no_line")
    roles = list(got.get("roles") or [])
    entries = {c["id"]: c for c in cands}
    charge = ""
    if charge_id in entries:
        charge = str(entries[charge_id]["article"])
    if not had and charge:          # the fixed or stated charge is the «linea» (the accusation's thesis)
        roles = [{"id": charge_id, "article": charge, "ruolo": LINEA, "perche": "", "altro": False,
                  "difesa": False}] + [r for r in roles if r["id"] != charge_id]
        got = {**got, "charge_forced": charge_id}
    displaced = [{"id": r["id"], "article": r["article"]} for r in roles if r["ruolo"] == DIFENSIVA]
    roles = [{**r, "ruolo": SUBORDINATA, "difesa": False} if r["ruolo"] == DIFENSIVA else r for r in roles
             if not (r["ruolo"] == DIFENSIVA and r["id"] not in entries)]
    got = {**got, "roles": roles, "defence": ""}
    analysis = analysis_from_roles(inp, got, cands, others, defences)
    line = note_defence_line(inp, d)
    analysis[A.DEFENCE_LINE] = line
    analysis.setdefault("elementi", {})[line["articolo"]] = record_elements(line["articolo"], inp)
    rec = {"article": line["articolo"], "note": d.get("note"), "branch": d.get("branch"), "charge": charge,
           "reply_had_line": had, **({"displaced": displaced} if displaced else {})}
    _log(NOTE_DEFENCE_EVENT, rec)
    return analysis, rec, got


def analysis_from_roles(inp: Dict[str, Any], got: Dict[str, Any], cands: Sequence[Dict[str, Any]],
                        others: Sequence[Dict[str, Any]], defences: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """The analysis of a checked reply: the «linea», the «subordinata» within the bounds, v79.19.36.1 the «linea
    difensiva» (a D candidate's, verified)."""
    A = _A()
    entries = {c["id"]: c for c in list(cands) + list(others) + list(defences)}
    own = next((r for r in got["roles"] if r["ruolo"] == DIFENSIVA and r["id"] in entries), None)
    defence = _line(entries[own["id"]], inp, own["perche"], A.VERIFIED) if own else None
    first = next((r for r in got["roles"] if r["ruolo"] == LINEA), None)
    lead: Optional[Dict[str, Any]] = None       # 79.19.40.64 (part 2): none only after note_defence's «no_line»
    if first is not None:
        why = first["perche"]
        if not why and got.get("charge_forced") == first["id"]:     # row 168: the charge's thesis as the failed step
            e = entries[first["id"]]                                  # words it
            why = A.FALLBACK_TESI["penale"].format(rubrica=A._stop(e.get("rubrica") or f"art. {e['article']}"))
        lead = _line(entries[first["id"]], inp, why, A.VERIFIED)
        if attempt_asked(inp) and isinstance(first.get("tentato"), bool):     # 79.19.40.29 (part 3a): the lead's only
            lead["tentato"] = first["tentato"]
    subs: List[Dict[str, Any]] = []         # v79.19.36: every «subordinata», in the reply's order, each article once
    # 3 Dec review (row 158): at most max_subordinates of them, at most max_other_subordinates a listed record (an R
    # id: the model saw its rubrica and grade, not its text) -- 0 / null: no bound, as released. On 24 answers 7 steps
    # returned two or more; one took four R ids as «subordinata» and its answer argued all four (2.3 against 4.0-4.3
    # for the two earlier builds on that case). The ones left out stay records («subs_dropped», their ids)
    cfg = config()
    cap, cap_r = int(cfg.get("max_subordinates") or 0), cfg.get("max_other_subordinates")
    dropped: List[str] = []
    for r in got["roles"]:
        if r["ruolo"] == SUBORDINATA and (first is None or r["article"] != first["article"]) and \
                r["article"] not in [x["articolo"] for x in subs]:
            listed = sum(1 for x in subs if str(x.get("candidato") or "").startswith("R"))
            if (cap and len(subs) >= cap) or (cap_r is not None and r.get("altro") and listed >= int(cap_r)):
                dropped.append(r["id"])
                continue
            subs.append(_line(entries[r["id"]], inp, r["perche"], A.VERIFIED))
    got["subs_dropped"] = dropped
    return build_analysis(inp, lead, subs[0] if subs else None, subs=subs, defence=defence)


def claim_log(inp: Dict[str, Any], analysis: Optional[Dict[str, Any]], cands: Sequence[Dict[str, Any]]
              ) -> Dict[str, Any]:
    """v79.19.36.1: the institution_claim event under the line step, as analysis_step.claim_lines logs it for the old
    step ({istituto, entry, articles, quote, via_rule …, article, outcome, before, after}) -- here nothing moves a
    line: «article» the claim's candidate (its first article that took a place), «outcome» what the step made of it
    («already_leading», «subordinate», «excluded»; «not_candidate» with no claim article among the candidates,
    «not_fitted» with none named), «candidate» its id, «charge_named» the frame's text names an article, «line_step»
    True; logged INSTITUTION_CLAIM_RULE. No claim: nothing logged, {}."""
    A = _A()
    claim = inp.get("institution_claim") or {}
    if not claim:
        return {}
    arts = list(claim.get("articles") or [])
    lines = [x for _, x in A.line_entries(analysis)]
    after = [str(x["articolo"]) for x in lines]
    cand = next((c for c in cands if any(A.same_article(c["article"], a) for a in arts)), None)
    if not arts:
        outcome = "not_fitted"
    elif cand is None:
        outcome = "not_candidate"
    elif lines and lines[0]["articolo"] == cand["article"]:
        outcome = "already_leading"
    elif cand["article"] in after:
        outcome = "subordinate"
    else:
        outcome = "excluded"
    log = {**claim, "article": cand["article"] if cand else "", "outcome": outcome, "candidate": (cand or {}).get("id")
           or "", "before": after, "after": after, "charge_named": bool(inp.get("charge")), "line_step": True}
    _log(A.INSTITUTION_CLAIM_RULE, log)
    return log


def fallback_candidate(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """v79.19.36 (row 152 in this step): the failed step's lead -- the charge's candidate (the settled charge's road,
    else the article the frame's text names: the input's «charge»), else candidate 1. v79.19.36.2 (addendum): never a
    candidate the fit verifiably said «no» to (row 125) -- the first other one; None when every candidate is one."""
    A = _A()
    road = str((config().get("roads") or {}).get("settled_charge") or "addebito definito")
    charge = str(inp.get("charge") or "")
    pool = [c for c in cands if not c.get("fit_no")]
    pool = [c for c in pool if not c.get("fit_said_no")] or pool       # 79.19.40 (row 200): a «no» not verified last
    return next((c for c in pool if c.get("road") == road), None) or \
        next((c for c in pool if charge and A.same_article(c["article"], charge)), None) or (pool[0] if pool else None)


def fallback_analysis(inp: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    A = _A()
    tesi = A.FALLBACK_TESI["penale" if A.penal_frame(inp.get("frame"), cand["article"]) else "civile"].format(
        rubrica=A._stop(cand.get("rubrica") or f"art. {cand['article']}"))
    lead = {**_line(cand, inp, tesi, FALLBACK_STATO), "regola": FALLBACK_RULE, "tesi_modello": ""}
    return build_analysis(inp, lead, None, fallback=True)


def _entry(attempt: int, got: Dict[str, Any]) -> Dict[str, Any]:
    out = {"attempt": attempt, "status": got["status"], "seconds": got["seconds"], "error": got["error"]}
    if got["status"] != _A().OK:                # the failed call kept whole, its prompt with it (step_replay)
        out.update({k: got.get(k) for k in ("reply", "raw", "finish_reason", "max_tokens", "prompt", "partial_reply")
                    if got.get(k) is not None})
    for k in ("tokens_in", "tokens_out"):
        if got.get(k) is not None:
            out[k] = got[k]
    return out


def _reply_entry(attempt: int, got: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.20 (item 2b): one attempt's reply as the model returned it, whatever its status."""
    return {"attempt": attempt, "status": got.get("status"), "reply": str(got.get("reply") or ""),
            **({"partial_reply": got["partial_reply"]} if got.get("partial_reply") else {}),
            **({"error": got["error"]} if got.get("error") else {})}


def given_list(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]],
               defences: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """79.19.40.20 (item 2b): the entries the step's message lists, in its order (the C candidates, the D ones, the R
    records) -- each as the message shows it: «id», «article», «rubrica», «grade» (the word sent), «road» and
    «fit_note» (C and D), «text» (the record's text as sent, "" for an R record: rubrica and grade only); «text_chars»
    the record's whole text; «place» {rerank, fused_rank} -- the order's key, not sent. The grader's reason is never
    sent."""
    places = inp.get("places") or {}
    out: List[Dict[str, Any]] = []
    for kind, entries in (("C", cands), ("D", defences), ("R", others)):
        for e in entries:
            p = places.get(e.get("article")) or {}
            item = {"kind": kind, "id": e.get("id"), "article": e.get("article"), "rubrica": e.get("rubrica") or "",
                    "grade": e.get("grade"), "grade_shown": _grade_word(e.get("grade")),
                    "place": {k: p.get(k) for k in ("rerank", "fused_rank")},
                    **({"capo": e.get("capo"), "capo_ids": list(e.get("capo_ids") or [])} if e.get("capo_ids") else {})}
            if kind != "R":
                item.update(road=e.get("road") or "", fit=e.get("fit") or "", fit_note=e.get("fit_note") or "",
                            text=e.get("text") or "",
                            text_chars=e.get("text_chars"))
            else:
                item.update(text="", text_chars=None)
            out.append(item)
    return out


def allowed_lead(cands: Sequence[Dict[str, Any]], penal: bool, lead_only: Sequence[str] = (), fixed_id: str = "",
                 refused: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """79.19.40.45 (part 3): the C candidates still allowed as the «linea», in the candidates' order -- the fixed charge
    or act alone when one is fixed; else none the fit said «no» to (verified or not), none refused in an attempt, on a
    penal view an offence (or a charged article) only, with a note's lead offered one of them only."""
    if fixed_id:
        return [c for c in cands if c["id"] == fixed_id]
    out = [c for c in cands if not c.get("fit_no") and not c.get("fit_said_no") and c["id"] not in set(refused)]
    if penal:
        out = [c for c in out if c.get("charged") or offence(c["article"])]
    if lead_only:
        out = [c for c in out if c["id"] in set(lead_only)]
    return out


def _renumber(cands: List[Dict[str, Any]]) -> None:
    """The C candidates' ids C1.. again after some were taken out (a Capo's ids with them)."""
    old = {c["id"]: f"C{i + 1}" for i, c in enumerate(cands)}
    for c in cands:
        c["id"] = old[c["id"]]
        if c.get("capo_ids"):
            c["capo_ids"] = [old[x] for x in c["capo_ids"] if x in old]
            if len(c["capo_ids"]) < 2:
                c.pop("capo_ids", None)
                c.pop("capo", None)


def elements_plan(inp: Dict[str, Any], cands: List[Dict[str, Any]], others: List[Dict[str, Any]]
                  ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.46 (part 3b, LINE_BY_ELEMENTS, the input's «elements_test»): (the C candidates, the listed records, the
    plan {excluded, stated?, lead_id, lead_article, open, qualification}). An «escluso» candidate is taken out (never
    «linea» nor «subordinata»: no role), its article not listed either -- never a stated charge's or act's. (1) A
    stated charge or act fixed (fixed_charge, fixed_act): as on .44, its class logged. (2) Else the «accertato»
    candidate established.lead_by_elements picks is fixed as the «linea» (lead_fixed {by «elementi»}). (3) None: the
    qualification open -- the candidates restricted to the «da provare» ones (none: no candidate, the no-line path),
    the analysis' «qualification» {status «aperta», candidates: the first two «da provare»}. Logged lead_fixed."""
    from . import established as E
    plan: Dict[str, Any] = {"excluded": []}
    fixed = fixed_charge(inp, cands)
    act = fixed_act(inp, cands) if not fixed.get("fixed") else {}
    keep = set(fixed.get("charged_ids") or []) | {fixed.get("id") if fixed.get("fixed") else "",
                                                   act.get("id") if act.get("fixed") else ""}
    out = [c for c in cands if c["id"] in keep or E.class_of(inp, c["article"]) != E.ESCLUSO]
    plan["excluded"] = [{"article": c["article"], "reason": str(((inp.get("elements_test") or {}).get(c["article"])
                                                                 or {}).get("reason") or "")}
                        for c in cands if c not in out]
    gone = {x["article"] for x in plan["excluded"]}
    others = [o for o in others if o["article"] not in gone]
    if fixed.get("fixed") or act.get("fixed"):
        stated = fixed if fixed.get("fixed") else act
        plan.update(stated=True)
        _log(E.LEAD_FIXED_EVENT, {"by": "addebito" if fixed.get("fixed") else "atto", "article": stated["article"],
                                  "class": E.class_of(inp, stated["article"]), "changed": False})
        _renumber(out)
        return out, others, plan
    lead = E.lead_by_elements(inp, out, candidate_order(inp)["frame"] == "penale")
    if lead is not None:
        _renumber(out)
        plan.update(lead_id=lead["id"], lead_article=lead["article"],
                    qualification={"status": E.ESTABLISHED, "article": lead["article"]})
        _log(E.LEAD_FIXED_EVENT, {"by": E.BY_ELEMENTS, "article": lead["article"],
                                  "accertati": [c["article"] for c in out if E.class_of(inp, c["article"]) ==
                                                E.ACCERTATO]})
        return out, others, plan
    qualification = E.open_qualification(inp, out)      # 79.19.40.46.1 (part 3): one left, two or more, none
    plan.update(open=True, **({"qualification": qualification} if qualification else {}))
    out = [c for c in out if E.class_of(inp, c["article"]) == E.DA_PROVARE]
    _renumber(out)
    _log(E.LEAD_FIXED_EVENT, {"by": "", "article": "", "open": True,
                              "da_provare": [c["article"] for c in out]})
    return out, others, plan


def missing_roles(got: Optional[Dict[str, Any]], cands: Sequence[Dict[str, Any]], fixed_id: str = "") -> List[str]:
    """79.19.40.45.1 (part 3): the C ids the reply gave no role -- a fixed charge or act's id counts as given (it is the
    «linea» whatever the reply says), a Capo's ids as one slot (any of them given covers the others)."""
    given = {str(r.get("id")) for r in (got or {}).get("roles") or [] if isinstance(r, dict)}
    if fixed_id:
        given.add(fixed_id)
    return [c["id"] for c in cands if c["id"] not in given and not (set(c.get("capo_ids") or ()) & given)]


def roles_note(cands: Sequence[Dict[str, Any]], miss: Sequence[str], got: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.45.1 (part 3): the re-ask's line -- the «linea» the reply gave and the ids it left without a role, by id
    and article (the re-ask's messages are the first's: the model does not see its reply)."""
    by_id = {c["id"]: c for c in cands}
    lead = next((r for r in (got or {}).get("roles") or [] if isinstance(r, dict) and r.get("ruolo") == LINEA), {})
    return str((config().get("labels") or {}).get("retry_roles_missing") or ROLES_MISSING_NOTE).format(
        lead=f"{lead.get('id')} (art. {lead.get('article')})" if lead else "—",
        ids=", ".join(f"{x} (art. {by_id[x]['article']})" for x in miss if x in by_id))


def pool_empty_on() -> bool:
    """79.19.40.45.1 (part 2): the empty pool is read before the call with any of 79.19.40.45's switches on."""
    return from_approved() or guess_open() or fallback_approved()


def pool_refusals(cands: Sequence[Dict[str, Any]], penal: bool, lead_only: Sequence[str] = (),
                  fixed_id: str = "") -> List[Dict[str, Any]]:
    """79.19.40.45.1 (part 2): [] when a C candidate may be the «linea» (allowed_lead); else every candidate with why
    it may not -- «no» (the fit's «no», verified or not), «non è un reato» (a penal view), «non è tra le linee della
    nota» (NOTE_LEAD_ONLY). [] with no candidate (nothing to call: the step's own «no_input»)."""
    if not cands or allowed_lead(cands, penal, lead_only, fixed_id):
        return []
    out = []
    for c in cands:
        why = "no" if c.get("fit_no") or c.get("fit_said_no") else \
            "non è un reato" if penal and not (c.get("charged") or offence(c["article"])) else \
            "non è tra le linee della nota" if lead_only and c["id"] not in set(lead_only) else ""
        out.append({"id": c["id"], "article": c["article"], "why": why,
                    **({"verified": bool(c.get("fit_no"))} if why == "no" else {})})
    return out


def approved_fallback(allowed: Sequence[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str]:
    """79.19.40.45 (part 3): (the lead after a second invalid reply, fallback_by) -- the first allowed candidate with
    the fit's verified «sì» («si»), else the first with a verified «dipende» («dipende»), else candidate 1 of them
    («candidato_1»); (None, "") with none allowed."""
    for want in (FALLBACK_SI, FALLBACK_DIPENDE):
        c = next((x for x in allowed if str(x.get("fit") or "") == want), None)
        if c is not None:
            return c, want
    return (allowed[0], FALLBACK_FIRST) if allowed else (None, "")


def allowed_note(allowed: Sequence[Dict[str, Any]], refused: str = "") -> str:
    """79.19.40.45 (part 3): the re-ask's lines -- the candidates still allowed as «linea», by id; the refused one
    «subordinata» or «esclusa» only."""
    labels = config().get("labels") or {}
    note = str(labels.get("retry_allowed") or ALLOWED_NOTE).format(
        ids=", ".join(f"{c['id']} (art. {c['article']})" for c in allowed) or "—")
    if refused:
        note += " " + str(labels.get("retry_refused") or REFUSED_NOTE).format(id=refused)
    return note


def note_fallback(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], penal: bool, fixed_id: str = "",
                  plan_lead: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """79.19.40.55 (LINE_FALLBACK_NOTE): (the candidate, «ramo» | «lead» | «vincolo») a failed step leads with when a
    note applied -- a chosen branch's lead, else a note «lead», else the first bound lead by fused rank; (None, None)
    with no note applied, a fixed charge, act or element lead (it leads), or no such candidate. A penal view's
    non-offence and a branch not settled never."""
    dist = inp.get("distinction") or {}
    if not dist.get("ids") or fixed_id or plan_lead:
        return None, None

    def ok(c: Dict[str, Any]) -> bool:
        return not c.get("note_sub") and not (penal and not (c.get("charged") or offence(c["article"])))
    pick = next((c for c in cands if c.get("note_branch_lead") and ok(c)), None)
    if pick is not None:
        return pick, FALLBACK_NOTE_BRANCH
    pick = next((c for c in cands if c.get("note_lead") and not c.get("note_branch_lead") and ok(c)), None)
    if pick is not None:
        return pick, FALLBACK_NOTE_LEAD
    order = [str(x) for x in dist.get("bound") or []]
    bound = sorted((c for c in cands if c.get("note_bound") and ok(c)),
                   key=lambda c: order.index(c["article"]) if c["article"] in order else len(order))
    return (bound[0], FALLBACK_NOTE_BOUND) if bound else (None, None)


def note_records(inp: Dict[str, Any], got: Optional[Dict[str, Any]], analysis: Optional[Dict[str, Any]], status: str,
                 note_run: Dict[str, Any], called: bool) -> None:
    """79.19.40.55: the answer's records distinction_notes.apply keeps (inp «distinction» «bound_record»,
    «fallback_record») -- the first step of the answer fills them (a matter's own step after it does not)."""
    dist = inp.get("distinction") or {}
    lead = str(((analysis or {}).get("linea_principale") or {}).get("articolo") or "") or None
    rec = dist.get("bound_record")
    if isinstance(rec, dict) and not rec.get("step"):
        mine = (got or {}).get("bound") or {}
        rec.update(model_line=mine.get("model_line"), line_taken=lead, replaced=bool(mine.get("replaced")),
                   step=status if called else "nessun candidato")
    rec = dist.get("fallback_record")
    if isinstance(rec, dict) and not rec.get("filled"):
        rec["filled"] = True
        if note_run:
            rec.update(note_run)
        elif dist.get("ids") and not called:
            rec.update(ran=True, why="nessun candidato")


def analyse(inp: Dict[str, Any], call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
            started: Optional[float] = None) -> Dict[str, Any]:
    """B: the step on a ready input (analysis_step.inputs / civil_input) -- analysis_step.analyse's result keys and
    «line_step»; logged «line_candidates» and «line_step» (and «analysis_step», as the old step)."""
    A = _A()
    t0 = started if started is not None else time.time()
    deadline = reserve_s()
    counters = A.empty_counters()
    counters.update({k: 0 for k in COUNTERS})
    cands, others = line_candidates(inp)
    fnv_trace: Dict[str, Any] = {}
    if inp.get("fit_not_veto"):         # 79.19.40.68 (A, FIT_NOT_VETO): the admitted articles' «no» lifted
        from . import fit_not_veto
        cands, others, fnv_trace = fit_not_veto.admit_line(inp, cands, others)
    from . import article_pairs, established
    pairs_trace: Dict[str, Any] = {}
    inp.pop(PAIRS_BLOCK_KEY, None)
    if article_pairs.enabled():         # 79.19.40.48 (part 2): a C candidate's pair partner among the R records
        cands, others, pairs_trace = article_pairs.promote(inp, cands, others)
    cards_trace: Dict[str, Any] = {}
    if inp.get("card_rescued"):         # 79.19.40.50 (CARD_RESCUE): a rescued article a C candidate (a verified «no»: R)
        from . import card_checks
        cands, others, cards_trace = card_checks.place(inp, cands, others)
    plan: Dict[str, Any] = {}
    inp.pop("elements_plan", None)
    if established.line_by_elements() and isinstance(inp.get("elements_test"), dict):   # 79.19.40.46 (part 3b)
        cands, others, plan = elements_plan(inp, cands, others)
        inp["elements_plan"] = plan
    if article_pairs.enabled():         # 79.19.40.48 (part 2): both articles of a pair among the step's items
        block, pairs_trace["shown_line"] = article_pairs.line_block(cands, others)
        if block:
            inp[PAIRS_BLOCK_KEY] = block
    unlisted: List[str] = []
    defences = defence_candidates(inp, cands, unlisted)     # v79.19.36.1: an accused's general-part candidates
    counters["line_step_candidates"], counters["line_step_others"] = len(cands), len(others)
    counters["line_step_defences"] = len(defences)
    counters["line_step_defence_unlisted"] = len(unlisted)              # 79.19.37.1 (row 173)
    fixed = fixed_charge(inp, cands)                                    # 79.19.37.1 (row 172)
    counters["line_step_charge_fixed"] = int(bool(fixed.get("fixed")))
    act = fixed_act(inp, cands) if not fixed.get("fixed") else {}       # 79.19.40.14 (item 8)
    if not act:                 # 79.19.40.15 (item 2): act_fixed is logged in every case -- with no act, why none
        act = no_act(inp, fixed)
    counters["line_step_act_fixed"] = int(bool(act.get("fixed")))
    keys = ("id", "article", "rubrica", "grade", "road", "text_chars", "fit", "fit_ids")
    _log("line_candidates", {"candidates": [{k: c.get(k) for k in keys} for c in cands],
                             "others": [o["article"] for o in others],
                             "defences": [{k: d.get(k) for k in keys} for d in defences],
                             "side": str(inp.get("side") or ""), "accused": accused(inp)})
    calls: List[Dict[str, Any]] = []
    replies: List[Dict[str, Any]] = []          # 79.19.40.20 (item 2b): every attempt's raw reply, for ARTICLE_TRACE
    status, error, analysis, got = A.NO_INPUT, "", None, None
    retry_note = ""
    fallback_by = ""                            # 79.19.40.45 (part 3)
    note_run: Dict[str, Any] = {}               # 79.19.40.55 (LINE_FALLBACK_NOTE)
    roles_missing: Dict[str, Any] = {}          # 79.19.40.45.1 (part 3)
    note_def_rec: Dict[str, Any] = {}           # 79.19.40.64 (part 2)
    if cands:
        messages = build_messages(inp, cands, others, defences)
        kwargs = request_kwargs()

        over: List[Dict[str, Any]] = []         # v79.19.36.2 (addendum): every attempt's «line_over_fit_no»
        charge_id = charge_candidate(inp, cands)        # 4 Dec review (row 168)
        if (inp.get(GUARD_KEY) or {}).get("why"):      # 79.19.40.74 (4, CHARGE_GUARD): never forced
            charge_id = ""
        fixed_id = fixed["id"] if fixed.get("fixed") else ""        # 79.19.37.1 (row 172)
        fixed_id = fixed_id or (act["id"] if act.get("fixed") else "")      # 79.19.40.14 (item 8): the act's rule
        fixed_id = fixed_id or str(plan.get("lead_id") or "")             # 79.19.40.46 (part 3b): by the elements

        # 79.19.40.29 (part 2b, NOTE_LEAD_ONLY): the note's lead candidates -- the «linea» one of them
        lead_only = [c["id"] for c in cands if c.get("note_lead")] if note_lead_only() else []
        # 79.19.40.53 (NOTE_BRANCHES): the branches the facts did not settle, the settled one's lead ({} with none)
        branch_kw = {k: v for k, v in (("branch_sub", [c["id"] for c in cands if c.get("note_sub")]),
                                       ("branch_lead", [c["id"] for c in cands if c.get("note_branch_lead")])) if v}
        # 79.19.40.55 (NOTE_BRANCH_BOUND): the bounding note's leads, by fused rank ({} with none)
        bound_order = [str(x) for x in (inp.get("distinction") or {}).get("bound") or []]
        bound_c = sorted((c for c in cands if c.get("note_bound")),
                         key=lambda c: bound_order.index(c["article"]) if c["article"] in bound_order
                         else len(bound_order))
        if bound_c:
            branch_kw["bound"] = [c["id"] for c in bound_c]
        lead_led: List[Dict[str, Any]] = []
        refused_ids: List[str] = []                 # 79.19.40.45 (part 3): refused in an attempt
        asked_messages = messages                   # 79.19.40.45.1 (part 3): the messages the used reply answered
        records_led: List[Dict[str, Any]] = []      # 79.19.40.21 (item 2c): the R records named the «linea»
        non_offence_led: List[Dict[str, Any]] = []  # 79.19.40.24 (item 1c): the non-offences named the «linea»
        ordered = list_order()
        penal = penal_view(inp)
        note_def = note_defence_of(inp)             # 79.19.40.64 (part 2): {} off
        note_charge = charge_id or (fixed["id"] if fixed.get("fixed") else "")

        def parse_for(refuse: bool) -> Callable[[Any], Dict[str, Any]]:
            def parse(raw: Any) -> Dict[str, Any]:
                items, cut = parse_reply(raw)
                return {**check_roles(items, cands, others, defences, refuse_fit_no=refuse, over_log=over,
                                      charge_id=charge_id, fixed_id=fixed_id, refuse_record_line=ordered,
                                      record_log=records_led, refuse_non_offence=penal,
                                      non_offence_log=non_offence_led, lead_only=lead_only,
                                      refuse_lead_only=refuse, lead_only_log=lead_led,
                                      charged_ids=fixed.get("charged_ids") or (), **branch_kw,
                                      **({"note_defence": True} if note_def else {}),
                                      **({"hint": True} if fixed_as_hint() else {})), "truncated": cut}
            return parse
        # 79.19.40.45.1 (part 2): no candidate may be the «linea» -- logged, the step not called to fail twice
        pool_empty = pool_refusals(cands, penal, lead_only, fixed_id) if pool_empty_on() else []
        if pool_empty:
            _log(POOL_EMPTY_EVENT, {"refused": pool_empty})
            first = {"status": A.NO_INPUT, "error": POOL_EMPTY_EVENT, "data": None, "seconds": 0.0}
        else:
            first = A.call_once(messages, call, deadline - (time.time() - t0), attempt=1, kwargs=kwargs,
                                parse=parse_for(True))
            calls.append(_entry(1, first))
            replies.append(_reply_entry(1, first))
        led_first = len(records_led)
        non_first = len(non_offence_led)
        lead_refused = next((x for x in lead_led if x.get("outcome") == "refused"), None)
        if first["status"] != A.OK and not pool_empty:      # one retry, the same input, the reserve's time left
            remaining = deadline - (time.time() - t0)
            if remaining > 0:
                counters["analysis_retried"] = counters["line_step_retried"] = 1
                # v79.19.36.2 (addendum): the retry reads a «linea» on a verified «no» as «esclusa»; after such a
                # refusal its message says so in one line (retry_messages)
                again_messages, retry_note = retry_messages(messages, over, first["error"],
                                                            records_led[-1] if led_first else None,
                                                            non_offence_led[-1] if non_first else None,
                                                            lead_refused)
                if fallback_approved():         # 79.19.40.45 (part 3): the ids still allowed as «linea», by id
                    gone = next((r for r in reversed(list(over)) if r.get("outcome") == "refused"), None)
                    refused_id = str((lead_refused or {}).get("id") or (non_offence_led[-1] if non_first else {}).get(
                        "id") or (records_led[-1] if led_first else {}).get("id") or (gone or {}).get("id") or "")
                    refused_ids.append(refused_id)
                    extra = allowed_note(allowed_lead(cands, penal, lead_only, fixed_id, refused_ids), refused_id)
                    from langchain_core.messages import HumanMessage
                    again_messages = list(again_messages[:-1]) + [
                        HumanMessage(content=f"{again_messages[-1].content}\n\n{extra}")]
                    retry_note = f"{retry_note} {extra}".strip()
                again = A.call_once(again_messages, call, remaining, attempt=2, kwargs=kwargs, parse=parse_for(False))
                calls.append(_entry(2, again))
                replies.append(_reply_entry(2, again))
                first = again
                asked_messages = again_messages
        if first["status"] == A.OK and from_approved():
            # 79.19.40.45.1 (part 3, LINE_FROM_APPROVED): a reply leaving a C candidate without a role -- asked once
            # more, the ids named; the second reply used when it comes back (complete or not), else the first stands
            miss = missing_roles(first["data"], cands, fixed_id)
            if miss:
                roles_missing = {"first": miss, "second": None}
                remaining = deadline - (time.time() - t0)
                if remaining > 0:
                    from langchain_core.messages import HumanMessage
                    note = roles_note(cands, miss, first["data"])
                    attempt = len(calls) + 1
                    again = A.call_once(list(asked_messages[:-1]) + [HumanMessage(
                        content=f"{asked_messages[-1].content}\n\n{note}")], call, remaining, attempt=attempt,
                        kwargs=kwargs, parse=parse_for(False))
                    calls.append(_entry(attempt, again))
                    replies.append(_reply_entry(attempt, again))
                    counters["line_step_roles_reasked"] = 1
                    if again["status"] == A.OK:
                        roles_missing["second"] = missing_roles(again["data"], cands, fixed_id)
                        first = again
                    else:
                        roles_missing["second_status"] = again["status"]
                else:
                    roles_missing["why"] = "nessun tempo residuo"
        status, error = first["status"], first["error"]
        if first["status"] == A.OK:
            got = first["data"]
            counters["line_step_bad_id"] = len(got["bad_ids"])
            counters["line_step_altro"] = len(got["altro"])
            counters["line_step_id_read"] = len(got.get("read_ids") or {})
            counters["line_step_truncated"] = int(bool(got.get("truncated")))
            counters["line_step_ignored"] = len(got.get("ignored") or [])
            got = lead_as_defence(inp, got, cands, fixed)       # 79.19.40.57 (Repair 2): {} off -- as .56
            analysis, note_def_rec, got = note_defence(inp, got, cands, others, defences, note_charge)  # .64: off .63
            counters["line_step_subs_dropped"] = len(got.get("subs_dropped") or [])
            counters["line_step_defence"] = int(bool((analysis or {}).get(A.DEFENCE_LINE)))
            counters["line_step_defence_ignored"] = len(got.get("defence_ignored") or [])
            counters["line_step_demoted"] = len((got.get("charge_fixed") or {}).get("demoted") or [])
        elif pool_empty:            # 79.19.40.45.1 (part 2): the «no line» path at once (step_aside_if_no_line)
            counters["line_step_pool_empty"] = 1
            fallback_by = FALLBACK_NONE
            if fallback_note_on():      # 79.19.40.55 (LINE_FALLBACK_NOTE): no lead -- the note's line, when one may
                note_c, note_from = note_fallback(inp, cands, penal, fixed_id, str(plan.get("lead_id") or ""))
                note_run = {"ran": bool((inp.get("distinction") or {}).get("ids")), "from": note_from,
                            "line": note_c["article"] if note_c else None}
                if note_c is not None:
                    analysis = fallback_analysis(inp, note_c)
        else:
            counters["analysis_failed"] = 1
            counters["analysis_timeouts"] = int(first["status"] == A.TIMEOUT)
            counters["line_step_fallback"] = 1
            lead_c = fallback_candidate(inp, cands)     # v79.19.36.2 (addendum): None -- every candidate a verified «no»
            if ordered and len(records_led) > led_first:
                # 79.19.40.21 (item 2c): the retry named an R record the «linea» again -- the first C candidate leads
                # (never a verified «no»; a «no» not verified last, as fallback_candidate)
                pool = [c for c in cands if not c.get("fit_no")]
                lead_c = next(iter([c for c in pool if not c.get("fit_said_no")] or pool), None)
                counters["line_step_record_lead"] = 1
            if penal and len(non_offence_led) > non_first:
                # 79.19.40.24 (item 1c): the retry named a non-offence the «linea» again -- the best-placed offence
                # candidate leads (never a verified «no»; a «no» not verified last)
                pool = [c for c in cands if offence(c["article"]) and not c.get("fit_no")]
                lead_c = next(iter([c for c in pool if not c.get("fit_said_no")] or pool), None)
                counters["line_step_non_offence_lead"] = 1
            if lead_only:
                # 79.19.40.29 (part 2b, NOTE_LEAD_ONLY): the failed step's lead is the note's lead -- the first offered
                lead_c = next(c for c in cands if c["id"] == lead_only[0])
                counters["line_step_note_lead_fallback"] = 1
            if plan.get("lead_id"):         # 79.19.40.46 (part 3b): the lead the elements fixed leads a failed step
                lead_c = next((c for c in cands if c["id"] == plan["lead_id"]), lead_c)
            if fallback_approved():
                # 79.19.40.45 (part 3, LINE_FALLBACK_APPROVED): the first allowed candidate with a verified «sì», else
                # «dipende», else candidate 1 -- a fixed charge or act leads as before
                if fixed_id:
                    fallback_by = "addebito_fissato"
                    lead_c = next((c for c in cands if c["id"] == fixed_id), lead_c)
                else:
                    pick, fallback_by = approved_fallback(allowed_lead(cands, penal, lead_only, "", refused_ids))
                    lead_c = pick or lead_c
            if lead_c is not None and lead_c.get("note_sub") and branch_kw.get("branch_lead") and \
                    lead_c["id"] not in (fixed_id, str(plan.get("lead_id") or "")):
                # 79.19.40.53 (NOTE_BRANCHES): a branch the facts did not settle never leads a failed step -- the
                # settled branch's lead does
                lead_c = next(c for c in cands if c["id"] == branch_kw["branch_lead"][0])
            if fallback_note_on():      # 79.19.40.55 (LINE_FALLBACK_NOTE): the note's line leads a failed step
                note_c, note_from = note_fallback(inp, cands, penal, fixed_id, str(plan.get("lead_id") or ""))
                note_run = {"ran": bool((inp.get("distinction") or {}).get("ids")), "from": note_from,
                            "line": note_c["article"] if note_c else None}
                lead_c = note_c or lead_c
            analysis = fallback_analysis(inp, lead_c) if lead_c else None
            if analysis is not None and note_def:       # 79.19.40.64 (part 2): the failed step's analysis too
                line = note_defence_line(inp, note_def)
                analysis[A.DEFENCE_LINE] = line
                analysis.setdefault("elementi", {})[line["articolo"]] = record_elements(line["articolo"], inp)
                note_def_rec = {"article": line["articolo"], "note": note_def.get("note"),
                                "branch": note_def.get("branch"),
                                "charge": next((str(c["article"]) for c in cands if c["id"] == note_charge), ""),
                                "reply_had_line": False, "step": status}
                _log(NOTE_DEFENCE_EVENT, note_def_rec)
        counters["line_step_over_fit_no"] = len(over)
        counters["line_step_note_lead_only"] = len(lead_led)
        counters[A.SKIPPED_REASON] = analysis["fallback_skipped_reason"] if analysis else \
            (A.SKIP_NO_INPUT if pool_empty else A.SKIP_STEP_FAILED)
        claimed = claim_log(inp, analysis, cands) if analysis else {}   # v79.19.36.1: as the old step logs it
        if claimed:
            analysis[A.INSTITUTION_CLAIM_RULE] = claimed
        if fixed:               # 79.19.37.1 (row 172): the charge fixed (or why not), what the reply said of it
            fixed = {**fixed, "said": "", "said_perche": "", "demoted": [], **((got or {}).get("charge_fixed") or {}),
                     "forced": bool((got or {}).get("charge_forced")), "status": status,
                     "lead": str(((analysis or {}).get("linea_principale") or {}).get("articolo") or "")}
            _log("charge_fixed", fixed)
        if act:                 # 79.19.40.14 (item 8): the act, and whether it fixed the lead (always: no_act)
            lead_art = str(((analysis or {}).get("linea_principale") or {}).get("articolo") or "")
            act = {**act, "status": status, "lead": lead_art,
                   "fixed_lead": bool(act.get("fixed")) and bool(lead_art) and lead_art == act.get("article"),
                   **({"said": (got or {}).get("charge_fixed", {}).get("said", ""),
                       "demoted": (got or {}).get("charge_fixed", {}).get("demoted", []),
                       "forced": bool((got or {}).get("charge_forced"))} if act.get("fixed") else {})}
            _log("act_fixed", act)
    else:
        if act:
            _log("act_fixed", {**act, "status": status, "lead": "", "fixed_lead": False})
        counters[A.SKIPPED_REASON] = A.SKIP_NO_INPUT
    if plan.get("qualification") and isinstance(analysis, dict):        # 79.19.40.46 (part 3b)
        analysis["qualification"] = dict(plan["qualification"])
    note_records(inp, got, analysis, status, note_run, bool(cands))     # 79.19.40.55: the answer's records
    counters["analysis_calls"] = len(calls)
    counters["line_step_tokens_out"] = sum(int(c.get("tokens_out") or 0) for c in calls)
    seconds = round(time.time() - t0, 3)
    counters["analysis_seconds"] = seconds
    lead = (analysis or {}).get("linea_principale") or {}
    sub = (analysis or {}).get("linea_subordinata") or {}
    defence = (analysis or {}).get(A.DEFENCE_LINE) or {}
    trace = {"candidates": [{k: v for k, v in c.items() if k != "text"} for c in cands], "others": others,
             "defences": [{k: v for k, v in d.items() if k != "text"} for d in defences],     # v79.19.36.1
             "defence": defence.get("articolo") or "", "defence_ignored": (got or {}).get("defence_ignored") or [],
             "roles": (got or {}).get("roles") or [], "bad_ids": (got or {}).get("bad_ids") or [],
             "read_ids": (got or {}).get("read_ids") or {},
             "lead": lead.get("articolo") or "", "subordinate": sub.get("articolo") or "",
             "subordinates": [x.get("articolo") for x in (analysis or {}).get(A.SUBORDINATES) or []],
             "truncated": bool((got or {}).get("truncated")), "ignored": (got or {}).get("ignored") or [],
             "subs_dropped": (got or {}).get("subs_dropped") or [],
             "over_fit_no": list(over) if cands else [], "retry_note": retry_note,           # v79.19.36.2
             "charge_forced": (got or {}).get("charge_forced") or "",                        # 4 Dec review (row 168)
             "charge_fixed": fixed, "defence_unlisted": unlisted,                            # 79.19.37.1
             "act_fixed": act,                                                                # 79.19.40.14
             "fallback": bool(counters["line_step_fallback"]), "tokens_out": counters["line_step_tokens_out"],
             **({"fallback_by": fallback_by} if fallback_by else {}),                       # 79.19.40.45 (part 3)
             **({"roles_missing": roles_missing} if roles_missing else {}),                 # 79.19.40.45.1 (part 3)
             **({"elements_plan": {k: plan[k] for k in ("excluded", "lead_id", "lead_article", "open", "stated",
                                                        "qualification") if k in plan}} if plan else {}),  # .46
             "record_lead_refused": list(records_led) if cands else [],                       # 79.19.40.21 (2c)
             "non_offence_lead_refused": list(non_offence_led) if cands else [],              # 79.19.40.24 (1c)
             "note_lead_only": list(lead_led) if cands else [],                               # 79.19.40.29 (2b)
             "left_out": left_out(inp, cands, others),                                        # 79.19.40.22 (1a)
             **({"distinction_notes": list((inp.get("distinction") or {}).get("ids") or [])}  # 79.19.40.23
                if (inp.get("distinction") or {}).get("ids") else {}),
             **({"pairs": pairs_trace} if pairs_trace else {}),                                # 79.19.40.48
             **({"cards": cards_trace} if cards_trace else {}),                                # 79.19.40.50
             **({"note_bound": (got or {}).get("bound") or {}} if (got or {}).get("bound") else {}),     # .55
             **({"note_fallback": note_run} if note_run else {}),                             # 79.19.40.55
             **({"note_defence": note_def_rec} if note_def_rec else {}),                      # 79.19.40.64
             **({"fit_not_veto": fnv_trace} if fnv_trace else {}),                            # 79.19.40.68 (A)
             "reserve_s": deadline, "prompt_hash": prompt_hash(), **candidate_order(inp)}     # v79.19.36.2
    from . import article_trace
    if article_trace.enabled():     # 79.19.40.20 (item 2b): what the step was given, in order, and its raw replies
        trace["given"] = given_list(inp, cands, others, defences)
        trace["replies"] = replies
    result = {"status": status, "error": error, "analysis": analysis, "counters": counters,
              "prompt_hash": prompt_hash(), "seconds": seconds, "calls": calls, "reasons": [], "rejected": [],
              "deadline_s": deadline, "line_step": trace}
    try:                    # v79.19.4 (rule 2): every live record graded 2+ that is no line, with its reason
        accounted, counters["analysis_silent_records"] = A.account_records(result, inp)
        result["rejected"] = accounted
    except Exception:       # noqa: BLE001 -- the accounting never fails the step
        accounted = []
    if "tentato" in lead:          # 79.19.40.29 (part 3a): the field, logged
        trace["tentato"] = bool(lead["tentato"])
    _log("line_step", {"status": status, "error": error, "seconds": seconds, "lead": trace["lead"],
                       **({"tentato": trace["tentato"]} if "tentato" in trace else {}),
                       "subordinate": trace["subordinate"], "subordinates": trace["subordinates"],
                       "truncated": trace["truncated"], "fallback": trace["fallback"],
                       **({"fallback_by": fallback_by} if fallback_by else {}),
                       **({"roles_missing": roles_missing} if roles_missing else {}),
                       "subs_dropped": trace["subs_dropped"], "defence": trace["defence"],
                       "over_fit_no": trace["over_fit_no"], "retry_note": trace["retry_note"],
                       "charge_forced": trace["charge_forced"], "charge_fixed": trace["charge_fixed"],
                       "defence_ignored": trace["defence_ignored"],
                       "roles": [{k: r[k] for k in ("id", "article", "ruolo", "perche")} for r in trace["roles"]],
                       "bad_ids": trace["bad_ids"], "read_ids": trace["read_ids"], "tokens_out": trace["tokens_out"],
                       "reserve_s": deadline,
                       "calls": [{k: c.get(k) for k in ("attempt", "status", "seconds", "error", "tokens_out")}
                                 for c in calls], "prompt_hash": trace["prompt_hash"]})
    _log("analysis_step", {"prompt_hash": result["prompt_hash"], "status": status, "line_step": True,
                           "fallback_skipped_reason": counters.get(A.SKIPPED_REASON) or "", "error": error,
                           "seconds": seconds, "counters": counters, "lines": A._line_log(analysis),
                           "records_accounted": len(accounted)})
    return result
