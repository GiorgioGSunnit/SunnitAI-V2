"""79.19.40.69 (LINE_CHOICE, default off): the line chosen by the lawyer -- pause, offer, resume.

The answer is written in two halves (interactive_flow._answer_prepare, up to the line step included, and
_answer_finish, from step_aside_if_no_line to the writer). With the switch on, a single-shot case's first answer
stops between them (after_step):

  Offer. The lines come from the wide plan (line_wide, LINE_WIDE) or, with it off or failed, from today's step (its
    lead and up to two subordinates: old_step_lines); 79.19.40.71 (LINE_RANKED, under LINE_CHOICE): by code from
    retrieval's ranking, no model call and no LINE_WIDE call -- the step's lead with its charged articles, the grade-3
    records by rank (three at most), the step's subordinates; four lines at most (ranked_lines). The offer is text written by code (offer_text, «bozza» rows of
    copy_export) in a colleague's voice: each line its article(s), rubrica and one sentence of the case quoted as the
    case writes it (the sentence's id checked against the case's sentences; none found: no quote). The same lines as
    interaction.questions[{id: "linea", kind: "linea", choices: [{id, label, articles, sentence}], free_text: true}]
    (question); the text carries everything. The pending question is the state's (state[KEY]: the session's
    anchors["interactive"]), never a message's metadata; the phase is interactive_flow.LINE_OFFERED.
  Reply (read_reply, deterministic): «linea:L1» (clicked); a number or ordinal, «procedi» / «va bene» (L1) (typed);
    articles typed (citations.article_refs); any other words kept verbatim as «indicazione dell'avvocato», never
    parsed; a «conclusione: …» kept as CONCLUSIONE INDICATA. Nothing readable: asked once more, then L1, said in the
    answer (DEFAULT_SAID). A typed article not in the corpus, or an article reference the parser does not read (a
    special law's): said in one visible line (UNKNOWN_ARTICLE) and asked again. A new narrated case is a new request
    (follow_up's is_new_case, before this).
  Skip. Articles named in the request's own sentences (case_frame.request_texts, not the narrated facts): no question;
    they are the chosen line («skipped»). 79.19.40.74 (6): no longer -- they are offered as one line (with_named),
    after the line of the charge or claim the case states, and the lawyer chooses (n1 r0466: «valuti … il
    proscioglimento ex art. 131 bis c.p.» made 131-bis the line, the charge 385 c.p. a subordinate, without asking).
  Resume (apply): the line result built by code, no model call -- the step's candidates kept, a chosen article not
    among them a candidate of its own (line_step._candidate, road ROAD) and a record (interactive_flow.line_record)
    when it has none, its row read from the graph when the answer has none (opinion_writer.graph_rows); a typed one
    joins the user-named path (intake «named_articles»). Each chosen article its own outcome: main plus at most two
    (writer_plan.OUTCOMES_MAX stays 3). frame_charge_line (view), fixed_charge and fixed_act never replace the choice.
    Then _answer_finish on the same values (kept in this process; after a restart, the state's copy: restored).
  Writer: «LINEA SCELTA DALL'AVVOCATO (vincolante): art. … — {the lawyer's words}», «CONCLUSIONE INDICATA: …» when
    given (writer_block), and the rule WRITER_RULE (the line is not replaced; a fit «no» or a weak fact is discussed as
    a risk; the fit's verdict stays visible). The checks after the writer never delete a sentence or paragraph citing a
    chosen article (protected: opinion_writer.checks records it instead, «chosen_kept»).

Rewrites of the same case (a new fact) keep the choice: applied by code again, no new question. Logged «line_choice»
on every step: the lines offered and their source, the reply as read, clicked / typed / skipped / default, the client
check (client_line), the intervals block (intervals). Off: nothing read, nothing changed.

79.19.40.72: apply records the old step's lines the choice leaves out (not_chosen: its lead, subordinates and
defence line not chosen), which writer_plan puts on the consultation shelf, never as outcomes (left_out); with
CHOSEN_SUPPORT on, each chosen article's element record rebuilt over its whole text (chosen_support.rebuild_all). Under
LINE_RANKED, in a penal frame with the client the injured party (posture.victim), an article of the civil code
(civil_code) is offered as any other; other non-offences are still not offered.
"""
from __future__ import annotations

import copy
import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "LINE_CHOICE"
KEY = "line_choice"                 # state: the pending question and the choice
EVENT = "line_choice"
ROAD = "scelta dell'avvocato"                                                                     # «bozza»
QUESTION_ID = "linea"
KIND_OFFER = "line_offer"           # the response's «kind» while the question is open (no answer, no footer)
MAX_LINES = 3
MIN_LINES = 2                       # 79.19.40.70 (2): fewer from the plan -- topped up from today's step
MAX_ARTICLES = 3                    # main plus two (writer_plan.OUTCOMES_MAX)
SOURCE_WIDE, SOURCE_OLD, SOURCE_FALLBACK = "wide", "old_step", "fallback"
RANKED_FLAG = "LINE_RANKED"         # 79.19.40.71 (1): the offer built by code from retrieval's ranking, no model call
SOURCE_RANKED = "ranked"
RANKED_MAX_LINES = 4
RANKED_GRADE3 = 3                   # the grade-3 articles taken by rank, at most
FROM_LEAD, FROM_GRADE3, FROM_SUB = "lead", "grade 3 by rank", "subordinate"
FROM_FIT_SI = "grade 2, fit «sì» verified"      # 79.19.40.74 (2, FIT_SI_ADMITS): after the grade-3 ones (log)
FROM_NAMED = "named in the request"             # 79.19.40.74 (6): an article the request names (log)
NOT_OFFERED_NON_OFFENCE = "non è un reato (quadro penale)"                                          # «bozza»
HOW_CLICKED, HOW_TYPED, HOW_SKIPPED, HOW_DEFAULT = "clicked", "typed", "skipped", "default"
STATUS_OFFERED, STATUS_ASKED_AGAIN, STATUS_CLIENT, STATUS_CHOSEN = "offered", "asked_again", "client_asked", "chosen"
_MEMORY: Dict[str, Tuple[float, Dict[str, Any]]] = {}       # token -> (when, the paused answer's values)
_MEMORY_MAX = 64

# the offer, in a colleague's voice («bozza»: copy_export rows)
COUNT_WORDS = {1: "una linea", 2: "due linee", 3: "tre linee", 4: "quattro linee"}                                    # «bozza»
OFFER_HEAD = "Il caso può reggersi su {count}."                                                   # «bozza»
OFFER_ONLY = "È {line}"                                                                           # «bozza»
OFFER_FIRST = "La prima è {line}"                                                                 # «bozza»
OFFER_SECOND = "In alternativa {line}"                                                            # «bozza»
OFFER_NEXT = "Oppure {line}"                                                                      # «bozza»
OFFER_WHY = ", perché nel caso «{quote}»"                                                         # «bozza»
OFFER_WHY_FACT = " — {fact}"          # 79.19.40.70 (2): no sentence of its own, the plan's «fatto» as plain text  # «bozza»
NAMED_FACT = "indicata nella richiesta"   # 79.19.40.74 (6): the line of the articles the request names        # «bozza»
OFFER_ASK = ("Su quale imposto il parere? Puoi sceglierne una, oppure scrivere l'articolo o la linea che preferisci, "
             "anche con la conclusione a cui vuoi arrivare.")                                     # «bozza»
REASK = "Non ho capito quale linea preferisci. Se non mi indichi nulla, imposto il parere sulla prima."   # «bozza»
UNKNOWN_ARTICLE = "Non trovo {ref} tra i testi che ho: {why}. Indicami un altro articolo o una delle linee proposte."  # «bozza»
UNKNOWN_WHY_CORPUS = "non è nel corpus"                                                           # «bozza»
UNKNOWN_WHY_READ = "non riesco a leggere il riferimento"                                          # «bozza»
DEFAULT_SAID = "Non avendo un'indicazione sulla linea, ho impostato il parere sulla prima proposta: {line}."   # «bozza»
CHOICE_LABEL = "Linea {n}"                                                                        # «bozza»
WRITER_HEAD = "LINEA SCELTA DALL'AVVOCATO (vincolante)"                                           # «bozza»
WRITER_CONCLUSION = "CONCLUSIONE INDICATA"                                                        # «bozza»
WRITER_RULE = (                                                                                   # «bozza»
    "\n\nLINEA SCELTA DALL'AVVOCATO. Il parere segue la linea scelta dall'avvocato: non sostituirla con un'altra e non "
    "dichiararla infondata. Se il giudizio di applicabilità su un suo articolo è «no» o un fatto che la regge è debole, "
    "discutilo come rischio della linea, dicendo che cosa manca e come rafforzarla. Il giudizio di applicabilità resta "
    "visibile accanto all'articolo. Se è indicata una conclusione, il parere argomenta verso quella conclusione.")

_ORDINALS = {"prima": 1, "primo": 1, "seconda": 2, "secondo": 2, "terza": 3, "terzo": 3}
_FOURTH_RE = re.compile(r"(?:^|\bla\s+|\bil\s+|\blinea\s+)(quarta|quarto)\b", re.IGNORECASE)    # 79.19.40.71: 4 lines
_FOURTH_BARE_RE = re.compile(r"^\s*(?:la\s+)?(?:quarta|quarto)(?:\s+linea)?[\s.!]*$", re.IGNORECASE)
_CLICK_RE = re.compile(r"^\s*linea\s*:\s*L([1-9])\s*$", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^\s*(?:la\s+)?(?:linea\s+)?(?:L|n\.\s*)?([1-9])\b(?!\s*(?:c\.|cod|d\.|l\.|legge|del))",
                        re.IGNORECASE)
_ORDINAL_RE = re.compile(r"(?:^|\bla\s+|\bil\s+|\blinea\s+)(prima|primo|seconda|secondo|terza|terzo)\b", re.IGNORECASE)
_PROCEED_RE = re.compile(r"^\s*(?:procedi|va\s+bene|ok|okay|d'accordo|confermo|sì|si)\b[\s.!]*", re.IGNORECASE)
_BARE_RE = re.compile(r"^\s*(?:linea\s*:\s*L[1-9]|(?:la\s+)?(?:linea\s+)?L?[1-9]|(?:la\s+)?(?:prima|seconda|terza)"
                      r"(?:\s+linea)?|procedi|va\s+bene|ok|okay|d'accordo|confermo|sì|si)[\s.!]*$", re.IGNORECASE)
_ART_MENTION_RE = re.compile(r"\bart(?:t|icol[oi])?\.?\s*\d+", re.IGNORECASE)
_CONCLUSION_RE = re.compile(r"\bconclusion[ei]\b(?:\s+(?:indicata|voluta|cercata))?\s*(?::|è|e'|sia)\s*(.+)$|"
                            r"\bconclusion[ei]\s+(?:che|di|a\s+cui|cui)\s+(.+)$", re.IGNORECASE | re.DOTALL)


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def ranked() -> bool:
    """79.19.40.71 (1): LINE_RANKED, under LINE_CHOICE."""
    from . import feature_flags
    return enabled() and feature_flags.enabled(RANKED_FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001 -- a log never fails the answer
        logger.debug("line_choice: not logged", exc_info=True)


def record(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    got = (state or {}).get(KEY)
    return got if isinstance(got, dict) else {}


def pending(state: Optional[Dict[str, Any]]) -> bool:
    """The question (the lines, or the client first) is open."""
    return record(state).get("status") in (STATUS_OFFERED, STATUS_ASKED_AGAIN, STATUS_CLIENT)


# --- labels and sentences ----------------------------------------------------------------------------------------

def article_label(label: str) -> str:
    from . import corpus_laws
    try:
        return corpus_laws.cited_label(label)
    except Exception:           # noqa: BLE001 -- the label as it is
        return str(label)


def line_text(articles: Sequence[str], rubriche: Dict[str, str]) -> str:
    """«l'art. 9100 c.c. (Rubrica)», «gli artt. 9100 c.c. (R) e 9101 c.c. (S)»."""
    parts = [article_label(a) + (f" ({rubriche[a]})" if rubriche.get(a) else "") for a in articles]
    from . import rubrica_clean
    if rubrica_clean.enabled():         # 79.19.40.83 (6, RUBRICA_CLEAN): no note numbers, no empty parentheses
        parts = [article_label(a) + (f" ({r})" if r else "") for a in articles
                 for r in [rubrica_clean.clean(rubriche.get(a) or "")]]
    if len(parts) == 1:
        return f"l'art. {parts[0]}"
    return "gli artt. " + ", ".join(parts[:-1]) + " e " + parts[-1]


def short_label(articles: Sequence[str], rubriche: Dict[str, str]) -> str:
    from . import rubrica_clean
    if rubrica_clean.enabled():         # 79.19.40.83 (6, RUBRICA_CLEAN)
        return ", ".join(f"art. {article_label(a)}" + (f" ({r})" if r else "") for a in articles
                         for r in [rubrica_clean.clean(rubriche.get(a) or "")])
    return ", ".join(f"art. {article_label(a)}" + (f" ({rubriche[a]})" if rubriche.get(a) else "") for a in articles)


def case_sentence(state: Dict[str, Any], sid: Any) -> Optional[Dict[str, str]]:
    """The case's sentence by its id, when its words are the case's own (verbatim in the case text): {id, text}."""
    from . import interactive_flow as flow
    sid = str(sid or "").strip()
    if not sid:
        return None
    sents = state.get("sentences") or flow.case_sentences(state)
    s = next((x for x in sents if isinstance(x, dict) and str(x.get("id")) == sid), None)
    text = " ".join(str((s or {}).get("text") or "").split())
    if not text:
        return None
    whole = " ".join(flow.case_text(state).split())
    if text not in whole:
        return None
    return {"id": sid, "text": text}


def fit_sentence(state: Dict[str, Any], article: str) -> Optional[Dict[str, str]]:
    """The first case sentence the fit's judgment of the article cites (analysis_step.fit_checks)."""
    from . import analysis_step
    from . import interactive_flow as flow
    try:
        key = flow._key(flow._parse_label(article))
    except Exception:           # noqa: BLE001
        return None
    for sid in (analysis_step.fit_checks(state).get(key) or {}).get("cita_fatti") or []:
        got = case_sentence(state, sid)
        if got:
            return got
    return None


def rubriche_of(state: Dict[str, Any], rows: Sequence[Dict[str, Any]], labels: Sequence[str]) -> Dict[str, str]:
    from . import interactive_flow as flow
    by_key = {flow._key(r["_article"]): r for r in rows or [] if r.get("_article")}
    out = {}
    for label in labels:
        try:
            row = by_key.get(flow._key(flow._parse_label(label)))
        except Exception:       # noqa: BLE001
            row = None
        rub = str(((row or {}).get("s") or {}).get("titolo_articolo") or
                  ((state.get("records") or {}).get(label) or {}).get("rubrica") or "").strip()
        if rub:
            out[label] = rub
    return out


# --- the lines offered --------------------------------------------------------------------------------------------

def old_step_lines(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Today's step: its lead and up to two subordinates, one article each, the sentence the fit cited."""
    from . import analysis_step
    analysis = (verified or {}).get("analysis") or {}
    arts: List[str] = []
    lead = str((analysis.get("linea_principale") or {}).get("articolo") or "")
    if lead and lead != analysis_step.LINE_UNDETERMINED:
        arts.append(lead)
    for sub in analysis.get(analysis_step.SUBORDINATES) or ([analysis["linea_subordinata"]]
                                                            if analysis.get("linea_subordinata") else []):
        a = str((sub or {}).get("articolo") or "")
        if a and a not in arts and len(arts) < MAX_LINES:
            arts.append(a)
    return [{"articles": [a], "sentence": fit_sentence(state, a), "why": ""} for a in arts]


def _fit_ids(state: Dict[str, Any], article: str) -> List[str]:
    """The case sentence ids the fit's judgment of the article cites (analysis_step.fit_checks), in its order."""
    from . import analysis_step
    from . import interactive_flow as flow
    try:
        key = flow._key(flow._parse_label(article))
    except Exception:           # noqa: BLE001
        return []
    return [str(x) for x in (analysis_step.fit_checks(state).get(key) or {}).get("cita_fatti") or [] if str(x).strip()]


def _rank_lookup(state: Dict[str, Any]):
    """label -> the rank article_trace records (fit_not_veto.ranks: the place in «retrieved», else «retrieval_top»)."""
    from . import fit_not_veto
    from . import interactive_flow as flow
    rank = fit_not_veto.ranks(state)
    by_key: Dict[Any, Any] = {}
    for label, r in rank.items():
        try:
            by_key.setdefault(flow._key(flow._parse_label(label)), r)
        except Exception:       # noqa: BLE001 -- an unparseable label: no rank
            continue

    def of(label: str) -> Optional[int]:
        r = rank.get(" ".join(str(label).split()))
        if r is None:
            try:
                r = by_key.get(flow._key(flow._parse_label(label)))
            except Exception:   # noqa: BLE001
                r = None
        return r if isinstance(r, int) else None
    return of


def _grade_of(state: Dict[str, Any], label: str) -> Optional[int]:
    rec = (state.get("records") or {}).get(label)
    try:
        return int(rec["grade"]) if isinstance(rec, dict) and rec.get("grade") is not None else None
    except (TypeError, ValueError):
        return None


def ranked_lines(state: Dict[str, Any], verified: Optional[Dict[str, Any]],
                 skipped: Optional[List[Dict[str, str]]] = None,
                 posture: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """79.19.40.71 (1, LINE_RANKED): the lines by code, no model call. L1 the line step's lead with the subordinates the
    step took by the settled charge's road («addebito definito»: tied to it as charged; at most MAX_ARTICLES); then the
    grade-3 records (live, not dropped) in the order of the rank article_trace records, any already listed skipped, at
    most RANKED_GRADE3; then the step's other subordinates while there is room; at most RANKED_MAX_LINES, one article
    per line but L1's charged group. In a penal frame an article that is not an offence is not offered (skipped: each
    {articolo, why}); no other filter. Each line one case sentence: the first of the ids the fit cited for its articles
    that is a case sentence not used by an earlier line; none -- no sentence (article and rubrica only). Each line its
    «from» (FROM_LEAD / FROM_GRADE3 / FROM_SUB), «rank» and «grade». 79.19.40.72 (5): with the client the injured party
    (posture.victim: «persona_offesa» / «parte_civile»), a civil-code article is offered in a penal frame too (civil_code);
    every other non-offence still is not."""
    from . import analysis_step as A, case_frame, line_step as LS, posture as posture_mod
    analysis = (verified or {}).get("analysis") or {}
    held = case_frame.held(state) if case_frame.enabled() else None
    frame = case_frame._frame(held) if held else {}
    penal = bool(frame) and A.penal_frame(frame)
    skipped = skipped if skipped is not None else []
    injured = penal and posture_mod.victim(posture)     # 79.19.40.72 (5): a wrong penal frame hides no civil line

    def ok(label: str) -> bool:
        if penal and not LS.offence(label):
            if injured and civil_code(label):
                return True
            skipped.append({"articolo": label, "why": NOT_OFFERED_NON_OFFENCE})
            return False
        return True

    rank_of = _rank_lookup(state)
    listed: List[str] = []

    def known(label: str) -> bool:
        return any(A.same_article(label, x) for x in listed)

    groups: List[Tuple[List[str], str]] = []
    lead = str((analysis.get("linea_principale") or {}).get("articolo") or "")
    subs = [s for s in (analysis.get(A.SUBORDINATES) or ([analysis["linea_subordinata"]]
                                                         if analysis.get("linea_subordinata") else [])) if s]
    settled = str((LS.config().get("roads") or {}).get("settled_charge") or "addebito definito")
    charged = [str(s.get("articolo") or "") for s in subs if str(s.get("strada") or "") == settled]
    if lead and lead != A.LINE_UNDETERMINED:
        group = [a for a in [lead] + charged if a and ok(a)]
        group = list(dict.fromkeys(group))[:MAX_ARTICLES]
        if group:
            groups.append((group, FROM_LEAD))
            listed += group
    records = state.get("records") or {}
    grade3 = [str(label) for label, rec in records.items()
              if isinstance(rec, dict) and not rec.get("dropped") and _grade_of(state, label) == 3]
    grade3.sort(key=lambda x: (rank_of(x) is None, rank_of(x) or 0, x))
    taken = 0
    for label in grade3:
        if taken >= RANKED_GRADE3 or len(groups) >= RANKED_MAX_LINES:
            break
        if known(label) or not ok(label):
            continue
        groups.append(([label], FROM_GRADE3))
        listed.append(label)
        taken += 1
    from . import fit_not_veto          # 79.19.40.74 (2, FIT_SI_ADMITS): the verified-«sì» grade-2 ones, by rank
    if fit_not_veto.si_admits():
        si = [str(label) for label, v in fit_not_veto.admitted(state).items()
              if v.get("grade") == 2 and fit_not_veto.verified_si(state, label)]
        si.sort(key=lambda x: (rank_of(x) is None, rank_of(x) or 0, x))
        for label in si:
            if len(groups) >= RANKED_MAX_LINES:
                break
            if known(label) or not ok(label):
                continue
            groups.append(([label], FROM_FIT_SI))
            listed.append(label)
    for s in subs:
        label = str(s.get("articolo") or "")
        if len(groups) >= RANKED_MAX_LINES:
            break
        if not label or known(label) or not ok(label):
            continue
        groups.append(([label], FROM_SUB))
        listed.append(label)
    used: set = set()
    out: List[Dict[str, Any]] = []
    for arts, src in groups:
        sentence = None
        for a in arts:
            for sid in _fit_ids(state, a):
                got = case_sentence(state, sid) if sid not in used else None
                if got:
                    sentence = got
                    break
            if sentence:
                break
        if sentence:
            used.add(sentence["id"])
        out.append({"articles": arts, "sentence": sentence, "why": "", "from": src,
                    "rank": rank_of(arts[0]), "grade": _grade_of(state, arts[0])})
    return out


def civil_code(label: Any) -> bool:
    """79.19.40.72 (5): an article of the civil code (its label ends «c.c.»)."""
    return bool(re.search(r"\sc\.\s?c\.$", str(label or "").strip()))


def offered_lines(state: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """(the lines, their source, the wide plan's record) -- LINE_WIDE's plan, else (off, or failed) today's step.
    79.19.40.71 (1): with LINE_RANKED on, ranked_lines (no LINE_WIDE call), at most RANKED_MAX_LINES."""
    from . import line_wide
    meta: Dict[str, Any] = {}
    lines: List[Dict[str, Any]] = []
    source = SOURCE_OLD
    is_ranked = ranked()
    if is_ranked:
        skipped: List[Dict[str, str]] = []
        lines = ranked_lines(state, ctx.get("verified"), skipped, ctx.get("posture"))
        source = SOURCE_RANKED
        meta = {"not_offered": skipped} if skipped else {}
    elif line_wide.enabled():
        got = line_wide.plan(state, ctx)
        meta = {k: v for k, v in got.items() if k != "lines"}
        if got.get("lines"):
            lines, source = got["lines"], SOURCE_WIDE
        else:
            source = SOURCE_FALLBACK
    if not lines:
        lines = old_step_lines(state, ctx.get("verified"))
    elif len(lines) < MIN_LINES and not is_ranked:     # 79.19.40.70 (2): the plan's lines topped up from today's step, distinct articles
        have = {a for x in lines for a in x["articles"]}
        for x in old_step_lines(state, ctx.get("verified")):
            if len(lines) >= MIN_LINES:
                break
            if not set(x["articles"]) & have:
                lines.append({**x, "filled": SOURCE_OLD})
                have.update(x["articles"])
        meta["filled"] = [x["articles"] for x in lines if x.get("filled")]
    cap = RANKED_MAX_LINES if is_ranked else MAX_LINES
    named = request_articles(state)     # 79.19.40.74 (6): the request's articles, offered -- never the skip
    if named:
        lines, meta["named"] = with_named(state, lines, named, cap)
    used: set = set()               # 79.19.40.70 (2): each line its own sentence -- a repeated one is not shown again
    for x in lines:
        sid = str((x.get("sentence") or {}).get("id") or "")
        if sid and sid in used:
            x["sentence"] = None
        elif sid:
            used.add(sid)
    labels = [a for x in lines for a in x["articles"]]
    rub = rubriche_of(state, ctx.get("all_rows") or [], labels)
    out = []
    for i, x in enumerate(lines[:cap], 1):
        arts = list(dict.fromkeys(x["articles"]))[:MAX_ARTICLES]
        out.append({"id": f"L{i}", "articles": arts, "rubriche": {a: rub[a] for a in arts if a in rub},
                    "sentence": x.get("sentence"), "fact": x.get("fact") or "", "why": x.get("why") or "",
                    **({k: x.get(k) for k in ("from", "rank", "grade")} if "from" in x else {})})
    return out, source, meta


def stated_articles(state: Dict[str, Any]) -> List[str]:
    """79.19.40.74 (6): the charge or claim the case states -- the frame's verified charge (interactive_flow.frame_charged),
    else its charge's label (case_frame.bound «addebito_o_domanda»); [] with none."""
    from . import case_frame, interactive_flow as flow
    got = [str(x) for x in flow.frame_charged(state) if x]
    if got:
        return got
    one = case_frame.bound(state, "addebito_o_domanda") if case_frame.enabled() else None
    return [str(one)] if one else []


def with_named(state: Dict[str, Any], lines: List[Dict[str, Any]], named: Sequence[str], cap: int
               ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.74 (6): the lines with one more holding the request's articles not already offered (NAMED_FACT), placed
    after the line of the charge or claim the case states (stated_articles), first when no line holds it; within the
    cap, the last other line giving way. (the lines, the log {articles, at, already})."""
    from . import analysis_step as A
    offered = [a for x in lines for a in x.get("articles") or []]
    new = [a for a in dict.fromkeys(named) if not any(A.same_article(a, b) for b in offered)][:MAX_ARTICLES]
    log: Dict[str, Any] = {"articles": list(named), "already": [a for a in named if a not in new]}
    if not new:
        return lines, log
    stated = stated_articles(state)
    at = 0
    for i, x in enumerate(lines):
        if any(A.same_article(a, b) for a in x.get("articles") or [] for b in stated):
            at = i + 1
            break
    line = {"articles": new, "sentence": None, "why": "", "fact": NAMED_FACT, "from": FROM_NAMED, "rank": None,
            "grade": None}
    out = list(lines[:at]) + [line] + list(lines[at:])
    while len(out) > max(1, cap):       # the last other line gives way
        drop = next(i for i in range(len(out) - 1, -1, -1) if out[i] is not line)
        out.pop(drop)
    log.update(at=out.index(line) + 1, offered=new)
    return out, log


def offer_text(lines: Sequence[Dict[str, Any]]) -> str:
    parts = [OFFER_HEAD.format(count=COUNT_WORDS.get(len(lines), f"{len(lines)} linee"))]
    for i, x in enumerate(lines):
        head = OFFER_ONLY if len(lines) == 1 else OFFER_FIRST if i == 0 else OFFER_SECOND if i == 1 else OFFER_NEXT
        s = head.format(line=line_text(x["articles"], x.get("rubriche") or {}))
        if (x.get("sentence") or {}).get("text"):
            s += OFFER_WHY.format(quote=x["sentence"]["text"].rstrip(" .;:"))
        elif str(x.get("fact") or "").strip():
            s += OFFER_WHY_FACT.format(fact=str(x["fact"]).strip().rstrip(" .;:"))
        parts.append(s + ".")
    parts.append(OFFER_ASK)
    return " ".join(parts)


def question(lines: Sequence[Dict[str, Any]], text: str) -> Dict[str, Any]:
    return {"id": QUESTION_ID, "kind": QUESTION_ID, "text": text, "free_text": True,
            "choices": [{"id": x["id"], "label": f"{CHOICE_LABEL.format(n=i)}: "
                         + short_label(x["articles"], x.get("rubriche") or {}),
                         "articles": list(x["articles"]), "sentence": x.get("sentence"),
                         **({"fact": x["fact"]} if x.get("fact") else {})}
                        for i, x in enumerate(lines, 1)]}


# --- the skip rule -----------------------------------------------------------------------------------------------

def request_articles(state: Dict[str, Any]) -> List[str]:
    """The articles the request's own sentences name (case_frame.request_texts; the narrated facts are not read)."""
    from . import case_frame, citations
    try:
        texts = case_frame.request_texts(state) or []
    except Exception:           # noqa: BLE001 -- no request read: none
        return []
    out: List[str] = []
    for t in texts:
        out += [citations.label(r) for r in citations.article_refs(str(t)) if len(r) == 2]
    return list(dict.fromkeys(out))[:MAX_ARTICLES]


# --- pause and resume --------------------------------------------------------------------------------------------

def _offerable(state: Dict[str, Any], ctx: Dict[str, Any]) -> str:
    """Why no question can be put here ("" when one can)."""
    from . import interactive_flow as flow
    if not (flow.opinion_flag() and flow.analysis_flag()):
        return "no_opinion_path"
    if state.get("request_form") == flow.FORM_ATTO:
        return "act_form"
    if ctx.get("verified") is None:
        return "no_step"
    return ""


def _remember(ctx: Dict[str, Any]) -> str:
    import uuid
    token = uuid.uuid4().hex
    now = time.time()
    for k in [k for k, (t, _) in _MEMORY.items() if now - t > 24 * 3600]:
        _MEMORY.pop(k, None)
    while len(_MEMORY) >= _MEMORY_MAX:
        _MEMORY.pop(next(iter(_MEMORY)))
    _MEMORY[token] = (now, ctx)
    return token


def carry_of(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """The paused answer's values as JSON (the state's copy, for a resume in another process)."""
    from . import interactive_flow as flow
    return flow._jsonable({k: v for k, v in ctx.items() if k in flow.ANSWER_CARRIED})


def restored(state: Dict[str, Any], carry: Dict[str, Any]) -> Dict[str, Any]:
    """The state's copy back as _answer_finish reads its values (the tuples, the sets, the rows)."""
    from . import interactive_flow as flow
    c = copy.deepcopy(carry or {})
    for k in ("all_rows", "rows", "tool_rows"):
        c[k] = flow._restored_rows(c.get(k) or [])
    c["analysis"] = flow._restored_analysis(c.get("analysis") or {})
    ap = flow._restored_analysis(c.get("analysis_p") or {})
    if isinstance(ap.get("offences"), list):
        ap["offences"] = [tuple(x) for x in ap["offences"]]
    if isinstance(ap.get("topic_refs"), list):
        ap["topic_refs"] = [tuple(x) if isinstance(x, list) else x for x in ap["topic_refs"]]
    c["analysis_p"] = ap
    c["offences"] = [tuple(x) for x in c.get("offences") or []]
    c["dead"] = {tuple(x) for x in c.get("dead") or []}
    c["refs"] = [tuple(x) for x in c.get("refs") or []]
    c["cap_dropped"] = [tuple(x) for x in c.get("cap_dropped") or []]
    c["beyond"] = [(tuple(r), t) for r, t in c.get("beyond") or []]
    for k in flow.ANSWER_CARRIED:
        c.setdefault(k, None)
    return c


def resume_values(state: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    rec = record(state)
    got = _MEMORY.pop(str(rec.get("token") or ""), None)
    if got is not None:
        ctx, how = dict(got[1]), "memory"
    else:
        ctx, how = restored(state, rec.get("carry") or {}), "state"
    ctx["records"] = state.get("records") or {}
    ctx["t0"] = time.time() - float(rec.get("prepare_s") or 0.0)
    return ctx, how


def after_step(state: Dict[str, Any], numbers: Sequence[int], ctx: Dict[str, Any]) -> Optional[Tuple[str, list]]:
    """Between the two halves: a choice already made in this case applied by code (None: the answer goes on); the
    request naming articles -- they are the choice (None); else the lines offered: ("", []) with the question in the
    state (pending). None too when no question can be put (logged why)."""
    rec = record(state)
    why = _offerable(state, ctx)
    if why:
        _log({"step": "not_offered", "why": why})
        return None
    if isinstance(rec.get("choice"), dict) and rec.get("status") == STATUS_CHOSEN:
        apply(state, ctx, rec["choice"])
        return None
    # 79.19.40.74 (6): the request's articles no longer skip the question -- offered among the lines (offered_lines)
    if state.get("mode") != "single_shot" or state.get("last_answer"):
        _log({"step": "not_offered", "why": "not_first_answer"})
        return None
    lines, source, meta = offered_lines(state, ctx)
    if not lines:
        _log({"step": "not_offered", "why": "no_lines", "source": source, **({"wide": meta} if meta else {})})
        return None
    text = offer_text(lines)
    state[KEY] = {"status": STATUS_OFFERED, "lines": lines, "source": source, "text": text, "asked": 0,
                  "numbers": list(numbers), "token": _remember(ctx), "carry": carry_of(ctx),
                  "prepare_s": round(time.time() - float(ctx.get("t0") or time.time()), 1),
                  **({"wide": meta} if meta else {})}
    _log({"step": "offered", "source": source, "lines": [{k: x.get(k) for k in ("id", "articles", "sentence")
                                                           + (("from", "rank", "grade") if "from" in x else ())}
                                                          for x in lines], **({"wide": meta} if meta else {})})
    return "", []


def offer_result(state: Dict[str, Any], t0: float, lead: str = "") -> Dict[str, Any]:
    """The response while the question is open: the offer's text (lead: a line before it), interaction.questions."""
    from . import interactive_flow as flow
    rec = record(state)
    state["state"] = flow.LINE_OFFERED
    flow.touch(state, "line offered")
    field = flow.interaction(state, 3, ("choose_line",))
    if rec.get("status") == STATUS_CLIENT:
        field["questions"] = [dict(rec.get("client_question") or {})]
        text = str((rec.get("client_question") or {}).get("text") or "")
    else:
        text = str(rec.get("text") or offer_text(rec.get("lines") or []))
        field["questions"] = [question(rec.get("lines") or [], text)]
    from . import line_options         # 79.19.40.76 (LINE_OPTIONS): the card -- its groups worded, kept 30 days
    if line_options.enabled():
        text = line_options.offer(state, field) or text
    field["seconds"] = round(time.time() - t0, 1)
    answer = f"{lead}\n\n{text}" if lead else text
    return {"answer": answer, "interaction": field, "state": state, "citations": [], "kind": KIND_OFFER}


# --- the reply ---------------------------------------------------------------------------------------------------

def read_reply(message: str, lines: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The reply as read: {how (clicked | typed | unclear | unknown_article), line ("L1"... or ""), articles,
    words (verbatim, "" for a bare pick), conclusion, unknown [{ref, why}]}."""
    from . import citations
    msg = str(message or "").strip()
    ids = [x["id"] for x in lines]
    out: Dict[str, Any] = {"how": "unclear", "line": "", "articles": [], "words": "", "conclusion": "", "unknown": []}
    m = _CLICK_RE.match(msg)
    if m:
        lid = f"L{m.group(1)}"
        if lid in ids:
            out.update(how=HOW_CLICKED, line=lid)
            return out
    line = ""
    m = _NUMBER_RE.match(msg)
    if m and f"L{m.group(1)}" in ids:
        line = f"L{m.group(1)}"
    if not line:
        m = _ORDINAL_RE.search(msg)
        if m and f"L{_ORDINALS[m.group(1).lower()]}" in ids:
            line = f"L{_ORDINALS[m.group(1).lower()]}"
    if not line and "L4" in ids and _FOURTH_RE.search(msg):        # 79.19.40.71: a fourth line (LINE_RANKED)
        line = "L4"
    if not line and _PROCEED_RE.match(msg) and ids:
        line = ids[0]
    refs = [r for r in citations.article_refs(msg) if len(r) == 2]
    arts = list(dict.fromkeys(citations.label(r) for r in refs))
    if len(_ART_MENTION_RE.findall(msg)) > len(refs):
        read = {m2.start() for m2 in _ART_MENTION_RE.finditer(msg)}
        out["unknown"] = [{"ref": msg[i:i + 40].split(",")[0].split(";")[0].strip(), "why": UNKNOWN_WHY_READ}
                          for i in sorted(read)][len(refs):] or [{"ref": msg[:40], "why": UNKNOWN_WHY_READ}]
    c = _CONCLUSION_RE.search(msg)
    if c:
        out["conclusion"] = " ".join((c.group(1) or c.group(2) or "").split()).strip()
    bare = bool(_BARE_RE.match(msg)) or ("L4" in ids and bool(_FOURTH_BARE_RE.match(msg)))
    # 79.19.40.70: a reply that is only article references carries no words of the lawyer's (the k1 block read
    # «art. 2041 c.c. — art. 2041 c.c.»)
    out["words"] = "" if bare or (arts and refs_only(msg)) else msg
    if out["unknown"]:
        out["how"] = "unknown_article"
        return out
    if line or arts:
        out.update(how=HOW_TYPED, line=line, articles=arts[:MAX_ARTICLES])
        return out
    if len(re.findall(r"\w+", msg)) >= 3 and not msg.endswith("?"):
        out["how"] = HOW_TYPED          # the lawyer's own line, in words: kept, not parsed
    return out


_REF_WORDS = {"art", "artt", "articolo", "articoli", "e", "ed", "del", "dei", "c", "p", "cc", "cp", "cpp", "cpc", "cod",
              "codice", "civile", "penale", "procedura", "l", "legge", "n", "comma", "co"}


def refs_only(msg: str) -> bool:
    """79.19.40.70: the message is article references and nothing else (opinion_writer's article pattern taken out, no
    word left but the references' own)."""
    from . import opinion_writer as ow
    rest = re.sub(ow._ARTICLE_REF_FULL, " ", str(msg or ""), flags=re.IGNORECASE)
    return not [w for w in re.findall(r"[^\W\d_]{1,}", rest.lower()) if w not in _REF_WORDS]


def _in_corpus(state: Dict[str, Any], ctx: Dict[str, Any], label: str, fetch=None) -> Optional[Dict[str, Any]]:
    """The article's row: the answer's, else the graph's (None: not in the corpus)."""
    from . import interactive_flow as flow, opinion_writer
    try:
        key = flow._key(flow._parse_label(label))
    except Exception:           # noqa: BLE001
        return None
    for r in list(ctx.get("all_rows") or []) + flow._restored_rows(state.get("rows") or []):
        if r.get("_article") and flow._key(r["_article"]) == key:
            return r
    from . import line_typed_special    # 79.19.40.82 (2, LINE_TYPED_SPECIAL): a typed special article's row, kept
    kept = line_typed_special.row(state, key)
    if kept is not None:
        return kept
    got = opinion_writer.graph_rows([label], fetch=fetch)
    return got[0] if got else None


def reply(message: str, state: Dict[str, Any], t0: float, fetch=None, documents=None) -> Optional[Dict[str, Any]]:
    """The lawyer's reply to the open question -- the answer written on the choice, or the question again."""
    from . import client_line
    rec = record(state)
    if rec.get("status") == STATUS_CLIENT:
        return client_line.reply(message, state, t0)
    lines = rec.get("lines") or []
    read = read_reply(message, lines)
    from . import line_typed_special    # 79.19.40.82 (2, LINE_TYPED_SPECIAL): a special law's article typed
    if line_typed_special.enabled():
        read, special_missing = line_typed_special.take(message, read, state, fetch, documents, MAX_ARTICLES)
        if special_missing:
            rec["status"] = STATUS_ASKED_AGAIN
            _log({"step": "reply", "message": str(message or "")[:500], "read": read, "asked": rec.get("asked", 0),
                  "special_missing": special_missing})
            return offer_result(state, t0, lead=line_typed_special.NOT_FOUND.format(ref=special_missing))
    _log({"step": "reply", "message": str(message or "")[:500], "read": read, "asked": rec.get("asked", 0)})
    if read["how"] == HOW_TYPED and read["articles"]:
        ctx_probe = {"all_rows": []}
        missing = [a for a in read["articles"] if _in_corpus(state, ctx_probe, a, fetch) is None]
        if missing:
            read.update(how="unknown_article", unknown=[{"ref": f"l'art. {article_label(a)}", "why": UNKNOWN_WHY_CORPUS}
                                                        for a in missing])
    if read["how"] == "unknown_article":
        u = read["unknown"][0]
        rec["status"] = STATUS_ASKED_AGAIN
        return offer_result(state, t0, lead=UNKNOWN_ARTICLE.format(ref=u["ref"], why=u["why"]))
    if read["how"] == "unclear":
        if not rec.get("asked"):
            rec["asked"] = 1
            rec["status"] = STATUS_ASKED_AGAIN
            return offer_result(state, t0, lead=REASK)
        read.update(how=HOW_DEFAULT, line=lines[0]["id"] if lines else "")
    choice = {"how": read["how"], "line": read["line"], "articles": list(read["articles"]),
              "words": read["words"] if read["how"] != HOW_DEFAULT else "", "conclusion": read["conclusion"]}
    return resume(state, choice, t0)


def resume(state: Dict[str, Any], choice: Dict[str, Any], t0: float) -> Dict[str, Any]:
    """The answer on the choice: the paused values, the result built by code (apply), _answer_finish, the single
    shot's tail."""
    from . import interactive_flow as flow
    rec = record(state)
    numbers = list(rec.get("numbers") or [1])
    ctx, how = resume_values(state)
    rec["status"] = STATUS_CHOSEN
    rec["choice"] = choice
    rec.pop("carry", None)
    rec.pop("token", None)
    _log({"step": "resume", "values": how, "choice": choice})
    state["state"] = flow.FRAME_CONFIRMED
    t1 = time.time()
    text, citations = flow.resume_answer(state, numbers, ctx)
    if choice.get("how") == HOW_DEFAULT and text:
        lines = {x["id"]: x for x in rec.get("lines") or []}
        x = lines.get(choice.get("line") or "")
        if x:
            text = DEFAULT_SAID.format(line=line_text(x["articles"], x.get("rubriche") or {})) + "\n\n" + text
    from . import client_line           # 79.19.40.70 (1): the client asked and not named, said once
    return flow.single_shot_done(state, client_line.said(state, text), citations, numbers, t0, t1)


# --- the result built by code ------------------------------------------------------------------------------------

def chosen_articles(state: Dict[str, Any], choice: Dict[str, Any]) -> List[str]:
    rec = record(state)
    arts = list(choice.get("articles") or [])
    if not arts and choice.get("line"):
        x = next((x for x in rec.get("lines") or [] if x["id"] == choice["line"]), None)
        arts = list((x or {}).get("articles") or [])
    return list(dict.fromkeys(arts))[:MAX_ARTICLES]


def typed_fit(state: Dict[str, Any], ctx: Dict[str, Any], art: str, judge=None) -> Dict[str, Any]:
    """79.19.40.70 (3): the fit on a typed article with no verdict, as the candidates had it -- the co-cited path's own
    call on the one article (interactive_flow._co_cited_judge: applicability.judge, the second judge's verdicts), merged
    into state["applicability"]["verdicts"]; a procedure article not judged, as applicability_fit leaves them. {fit,
    calls, seconds, why}."""
    from . import applicability, interactive_flow as flow, opinion_writer as ow
    out: Dict[str, Any] = {"fit": None, "calls": 0, "seconds": 0.0, "why": ""}
    fit = state.get("applicability")
    if not applicability.enabled() or not isinstance(fit, dict) or not isinstance(fit.get("verdicts"), dict):
        out["why"] = "giudizio di applicabilità spento"
        return out
    key = flow._key(flow._parse_label(art))
    if any(flow._key(flow._parse_label(k)) == key for k in fit["verdicts"]):
        out["why"] = "già giudicato"
        return out
    if ow.procedure_article(art, (state.get("records") or {}).get(art)):
        out["why"] = "articolo processuale: non giudicato"
        return out
    rows = list(flow._restored_rows(state.get("rows") or [])) + list(ctx.get("all_rows") or [])
    have = {flow._key(r["_article"]): r for r in rows if isinstance(r, dict) and r.get("_article")}
    t = time.time()
    state.pop("fit_calls_last", None)       # this call's own count, never an earlier fit's
    verdicts = flow._isolated("line_choice_fit", lambda: (judge or flow._co_cited_judge)(
        state, ctx.get("posture") or {}, [art], have), {}) or {}
    out.update(calls=len(state.get("fit_calls_last") or []) or 1, seconds=round(time.time() - t, 2))
    fit["verdicts"].update(verdicts)
    got = next((v for k, v in verdicts.items() if flow._key(flow._parse_label(k)) == key), None)
    out["fit"] = (got or {}).get("fit") if isinstance(got, dict) else None
    if not got:
        out["why"] = "nessun giudizio"
    return out


def not_chosen(step: Optional[Dict[str, Any]], arts: Sequence[str]) -> List[str]:
    """79.19.40.72 (1): the step's lines the choice leaves out -- its lead, its subordinates and its defence line, in that
    order, none of the chosen articles."""
    from . import analysis_step as A
    an = (step or {}).get("analysis") or {}
    if not isinstance(an, dict):
        return []
    found = [str((an.get("linea_principale") or {}).get("articolo") or "")]
    found += [str((s or {}).get("articolo") or "") for s in an.get(A.SUBORDINATES) or
              ([an["linea_subordinata"]] if an.get("linea_subordinata") else []) if isinstance(s, dict)]
    found += [str((an.get(A.DEFENCE_LINE) or {}).get("articolo") or "")] if isinstance(an.get(A.DEFENCE_LINE), dict) \
        else []
    out: List[str] = []
    for x in found:
        if x and x != A.LINE_UNDETERMINED and not any(A.same_article(x, a) for a in arts) and x not in out:
            out.append(x)
    return out


def apply(state: Dict[str, Any], ctx: Dict[str, Any], choice: Dict[str, Any], fetch=None, build=None,
          judge=None, link=None) -> None:
    """The line result built by code on the choice: ctx["verified"] and state["analysis_step"]. No call for the line
    itself; 79.19.40.70 (3): a typed article off the candidates is prepared as they were -- its record linked to the case
    sentences (line_record: one call) and the fit (typed_fit: one call). 79.19.40.72 (1): the step's lines the choice
    leaves out kept in the record («not_chosen»: the writer's consultation shelf); (3, CHOSEN_SUPPORT): each chosen
    article's record rebuilt over its whole text and linked (chosen_support.rebuild: one call each; link: tests)."""
    from . import analysis_step as A, interactive_flow as flow, line_step as LS
    arts = chosen_articles(state, choice)
    left_out = not_chosen(state.get("analysis_step"), arts) if arts else []
    state[KEY] = {**record(state), "status": STATUS_CHOSEN, "choice": choice}
    if not arts:                # the lawyer's words only: the step's lines kept, the words bind the writer
        record(state)["applied"] = {"articles": [], "words": bool(choice.get("words"))}
        _log({"step": "applied", "articles": [], "how": choice.get("how")})
        return
    step = copy.deepcopy(state.get("analysis_step") or {})
    trace = dict(step.get("line_step") or {})
    cands = [dict(c) for c in trace.get("candidates") or []]
    others = [dict(c) for c in trace.get("others") or []]
    named = (state.setdefault("intake", {})).setdefault("named_articles", [])
    rows = flow._restored_rows(state.get("rows") or [])
    have_rows = {flow._key(r["_article"]) for r in rows if r.get("_article")}
    added: List[Dict[str, Any]] = []
    inp = A.inputs(state)
    for i, art in enumerate(arts):
        c = next((c for c in cands + others if A.same_article(c.get("article"), art)), None)
        if c is not None:
            continue
        # a typed article not among the candidates: the user-named path, a candidate and a record of its own
        if not any(A.same_article(x.get("article"), art) for x in named if isinstance(x, dict)):
            named.append({"article": art, "from": ROAD})
        row = _in_corpus(state, ctx, art, fetch)
        key = flow._key(flow._parse_label(art))
        if row is not None and key not in have_rows:
            state.setdefault("rows", []).append(flow._jsonable(row))
            have_rows.add(key)
            if not any(r.get("_article") and flow._key(r["_article"]) == key for r in ctx.get("all_rows") or []):
                ctx["all_rows"] = list(ctx.get("all_rows") or []) + [row]
        made = None
        entry: Dict[str, Any] = {"article": art}
        if art not in (state.get("records") or {}):
            t = time.time()
            made, why = (build or flow.line_record)(state, art, row, LS.reserve_s())
            entry.update(record=made is not None, why=why, record_seconds=round(time.time() - t, 2))
        if row is not None:     # 79.19.40.70 (3): and the fit, as the candidates had it
            entry["fit"] = typed_fit(state, ctx, art, judge)
        if len(entry) > 1:
            added.append(entry)
        inp = A.inputs(state)
        n = next((n for n in inp.get("norms") or [] if A.same_article(n.get("article"), art)), None) or {
            "article": art, "rubrica": rubriche_of(state, [row] if row else [], [art]).get(art, ""),
            "text": str(((row or {}).get("s") or {}).get("plain_text") or "")}
        cands.append(LS._candidate(n, f"A{i + 1}", ROAD, ((state.get("records") or {}).get(art) or {}).get("grade"),
                                   inp))
    from . import chosen_support         # 79.19.40.72 (3, CHOSEN_SUPPORT): off -- nothing read, no call
    support = chosen_support.rebuild_all(state, ctx, arts, rows, fetch, link) if chosen_support.enabled() else None
    inp = A.inputs(state)
    inp[CHOICE_INPUT] = True
    said = {r.get("id"): str(r.get("perche") or "") for r in trace.get("roles") or [] if isinstance(r, dict)}
    words = str(choice.get("words") or "")
    picked = []
    for art in arts:
        c = next(c for c in cands + others if A.same_article(c.get("article"), art))
        why = said.get(c["id"]) or words or ROAD
        line = LS._line(c, inp, why, A.VERIFIED)
        line["scelta_avvocato"] = True
        picked.append(line)
    analysis = LS.build_analysis(inp, picked[0], picked[1] if len(picked) > 1 else None, subs=picked[1:])
    analysis["scelta_avvocato"] = {"articles": arts, "how": choice.get("how"), "words": words,
                                   "conclusion": str(choice.get("conclusion") or "")}
    trace.update(candidates=cands, lead=arts[0], subordinate=arts[1] if len(arts) > 1 else "",
                 subordinates=arts[1:], choice=analysis["scelta_avvocato"])
    result = {**step, "status": A.OK, "analysis": analysis, "line_step": trace}
    state["analysis_step"] = flow._jsonable(result)
    old = ctx.get("verified") or {}
    v = A.view(result, inp)
    for k in ("frame_matters", "parts"):
        if k in old:
            v[k] = old[k]
    ctx["verified"] = v
    record(state)["applied"] = {"articles": arts, "added": added, "not_chosen": left_out,
                                **({"support": support} if support is not None else {})}
    _log({"step": "applied", "articles": arts, "how": choice.get("how"), "added": added, "not_chosen": left_out,
          **({"support": support} if support is not None else {}),
          "lead": str((v.get("analysis") or {}).get("linea_principale", {}).get("articolo") or "")})


def left_out(state: Optional[Dict[str, Any]]) -> List[str]:
    """79.19.40.72 (1): the step's lines the lawyer did not choose ([] with no choice or the switch off)."""
    if not chosen(state):
        return []
    return [str(x) for x in (record(state).get("applied") or {}).get("not_chosen") or []]


CHOICE_INPUT = "lawyer_choice"      # the input's mark: frame_charge_line never replaces the lead (analysis_step.view)


# --- the writer --------------------------------------------------------------------------------------------------

def chosen(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The choice the writer is bound to ({} with none or the switch off)."""
    if not enabled():
        return {}
    rec = record(state)
    if rec.get("status") != STATUS_CHOSEN or not isinstance(rec.get("choice"), dict):
        return {}
    return {**rec["choice"], "articles": chosen_articles(state or {}, rec["choice"])}


def writer_block(state: Optional[Dict[str, Any]]) -> str:
    c = chosen(state)
    if not c:
        return ""
    arts = c.get("articles") or []
    head = f"{WRITER_HEAD}: " + (", ".join(f"art. {article_label(a)}" for a in arts) if arts else "")
    words = str(c.get("words") or "").strip()
    if words:
        head += (" — " if arts else "") + words
    out = head
    if str(c.get("conclusion") or "").strip():
        out += f"\n{WRITER_CONCLUSION}: {c['conclusion'].strip()}"
    return out


def writer_rule(state: Optional[Dict[str, Any]]) -> str:
    return WRITER_RULE if chosen(state) else ""


def protected(state: Optional[Dict[str, Any]]) -> Optional[set]:
    """The keys of the chosen articles: no check after the writer deletes a sentence citing one (None: none)."""
    from .opinion_writer import _key
    arts = chosen(state).get("articles") or []
    out = set()
    for a in arts:
        try:
            out.add(_key(a))
        except Exception:       # noqa: BLE001
            continue
    return out or None
