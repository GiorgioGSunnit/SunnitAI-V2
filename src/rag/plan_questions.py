"""79.19.40.72 (2, PLAN_QUESTIONS, default off; needs WRITER_PLAN): every question of the request gets a section.

The request's questions (opinion_writer.asked_questions: intake's, else the frame's «quesiti»), each in its parts -- the
frame's «sottoquesiti» for it, else intake's «sub_questions», else split by code (split_parts: at a comma or «e» before a
part that asks, case_frame's rule, and at «e» before a second object governed by the same noun, «la correttezza della
qualificazione … e dell'esercizio dell'azione penale»). For each part, by what already exists, no call:

  Ties (ties): a live record (not dropped, graded 2 or more) is tied to the part when its grading's issue
    (record «issue», the trace's grade_issue) takes the part up -- at least half the part's content stems and
    TIE_MIN_SHARED of them (stems as plan_then_write's question check reads them, the request's own verbs and the
    articles left out) --; with a question of one part, also when the fit cites, for the article, the case sentence
    the question is (the fit's cited sentences: analysis_step.fit_checks). At most TIED_MAX, by the article trace's
    rank (line_choice._rank_lookup).
  Answered by an outcome: a part asking the facts' qualification (OUTCOME_STEMS) -- the outcomes are that answer --, or
    one tied to an outcome's lead. Nothing to add.
  Otherwise: an entry of the plan, «DOMANDA n — the part» (n its place among the request's parts), its tied articles
    handed to the writer (into_material «question»: their row from the rows, the reserve, else the graph; never cut by
    the total; with WRITER_SHELVES on the Apply shelf: apply_labels), or, none tied, the line saying it is answered from
    the consultation shelf. The rule (RULE) asks one section per entry after the outcomes, citing its articles.

The check (unanswered, in writer_plan.run_check's single re-ask -- no call of its own): an entry is answered when a
section of the body (must_use.sections) takes the part up (plan_then_write._answers, the matcher the case-analysis
plan's question check uses) and, for an entry with articles, cites one of them. One missing: the writer's re-ask names
it (REASK, REASK_ALSO beside the plan's other gaps); then the answer goes out as written. Logged «plan_questions»
{questions [{n, question, answered_by | articles, how}]} and, in writer_plan's record, questions_unanswered (and
_first). Off: nothing read, no entry, no check.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "PLAN_QUESTIONS"
EVENT = "plan_questions"
KEY = "questions"                       # the plan's entries
MATERIAL = "question"                   # the writer's material key
MATERIAL_OF = "question_of"             # {label: entry number}
TIED_MAX = 3
TIE_MIN_SHARED = 2
OUTCOME_STEMS = ("qualif",)             # «qualificazione», «qualificare»: the outcomes answer it
EXTRA_STOP = {"della", "delle", "dello", "degli", "dalla", "dalle", "dallo", "dagli", "nella", "nelle", "nello",
              "negli", "sulla", "sulle", "sullo", "sugli", "candid", "esamin", "illust", "valuti", "valuta", "indich",
              "espong", "chiari", "verifi", "parere", "assist", "avvoca", "dicono", "rispet", "eventu"}
ANSWERED_OUTCOMES = "esiti del piano"                                                           # «bozza» (log)
ANSWERED_TIED = "articolo di un esito"                                                          # «bozza» (log)
HOW_ISSUE = "questione del grado"                                                               # «bozza» (log)
HOW_FIT = "frase della domanda citata dal giudizio"                                             # «bozza» (log)
BLOCK_HEAD = "DOMANDE DELLA RICHIESTA DA TRATTARE IN UNA SEZIONE PROPRIA, DOPO GLI ESITI:"          # «bozza»
BLOCK_ITEM = "DOMANDA {n} — {question}"                                                           # «bozza»
BLOCK_ARTICLES = "- articoli del materiale: {articles}"                                           # «bozza»
BLOCK_ARTICLE_ISSUE = "art. {label} ({issue})"                                                    # «bozza»
BLOCK_ARTICLE = "art. {label}"                                                                    # «bozza»
BLOCK_SHELF = ("- nessun articolo del materiale vi è collegato: rispondi con gli articoli di consultazione, oppure di' "
               "che cosa manca per rispondere")                                                   # «bozza»
RULE = (" Per ciascuna DOMANDA del piano scrivi una sezione propria dopo gli esiti, intitolata «DOMANDA n — …» come "  # «bozza»
        "nel piano: rispondi applicando ai fatti del caso gli articoli indicati, citandoli; per una domanda senza "
        "articoli indicati rispondi con gli articoli di consultazione, oppure di' che cosa manca per rispondere. Il "
        "parere non si chiude senza una risposta a ciascuna domanda.")
REASK = ("Nella stesura precedente manca la risposta a: {items}. Scrivi di nuovo il parere intero, con una sezione per "  # «bozza»
         "ciascuna di queste domande, che citi gli articoli indicati nel piano.")
REASK_ALSO = (" Rispondi anche, ciascuna in una sezione propria che citi gli articoli indicati nel piano, a: "      # «bozza»
              "{items}.")
REASK_ITEM = "DOMANDA {n} — {question}"                                                           # «bozza»
QUESTION_STATUS = "articolo per la domanda {n} della richiesta"                                   # «bozza»
# 79.19.40.75 (4): a question about procedure gets its procedural articles. n2 r1201: «tutte le modalità di presentazione
# del gravame con attenzione ai termini per l'impugnazione» -- one part of 18 content stems, a tie needs half of them
# shared; art. 585 c.p.p. («Termini per l'impugnazione») shared two, and the fit does not judge procedural articles:
# no article tied, the opinion answered from memory. A procedural part (PROCEDURAL_RE: an appeal or other remedy, time
# limits, jurisdiction or competence, an opposition, an interim measure, the strategy in pending proceedings) lists the
# material's procedural articles (opinion_writer.procedure_article: c.p.c., c.p.p., c.p.a., the procedural special
# laws): those tied first, then grade 3, then grade 2 with a verified «sì» (fit_not_veto.verified_si), by rank, at most
# PROCEDURAL_MAX; never answered by the outcomes. The writer answers it from those texts only (BLOCK_PROCEDURAL,
# RULE_PROCEDURAL). A procedural article the lawyer typed as a line (writer_plan._build_chosen «typed_procedural») is no
# outcome: it joins the first procedural entry, else its own entry TYPED_TITLE.
PROCEDURAL_MAX = 5
PROCEDURAL_RE = re.compile(                                                                           # «bozza»
    r"\b(?:impugn\w*|gravam\w*|appell[oaie]\w*|ricors[oi]\b|reclam[oi]\b|revocazion\w*|rimedi[o]?\b|"
    r"termin[ei]\s+(?:per|di\s+impugn|del\s+ricorso|dell['’]appello|entro)|entro\s+qual\w*\s+termin\w*|"
    r"giurisdizion\w*|competenz[ae]\s+(?:del|dei|per|territorial)\w*|opposizion\w*|opporsi|"
    r"cautelar\w*|sospensiv[ae]|sospensione\s+(?:dell['’](?:atto|esecuzione|efficacia)|del\s+provvedimento)|"
    r"provvedimento\s+d['’]urgenza|misur[ae]\s+(?:cautelar|interdittiv|coercitiv)\w*|"
    r"sequestr[oi]\s+(?:preventiv|conservativ|probatori|giudiziari)\w*|iniziative\s+processual\w*|"
    r"strategi\w*\s+processual\w*|strategi\w*\s+difensiv\w*\s+nel\s+(?:giudizio|processo|procedimento))",
    re.IGNORECASE)
TYPED_TITLE = "Profili processuali indicati dall'avvocato"                                       # «bozza»
TYPED_N = "avvocato"                    # the typed entry's «n» (no place among the request's parts)
TYPED_STATUS = "articolo processuale indicato dall'avvocato"                                     # «bozza»
BLOCK_TYPED_ITEM = "{title}"                                                                      # «bozza»
BLOCK_PROCEDURAL = ("- domanda processuale: rispondi dal testo di questi articoli (chi, come, davanti a quale "  # «bozza»
                    "giudice, entro quale termine), citando l'articolo per ogni affermazione; dove il materiale non "
                    "contiene la regola, di' che manca: non supplirla a memoria")
BLOCK_PROCEDURAL_NONE = ("- domanda processuale: rispondi soltanto dal testo degli articoli processuali di "  # «bozza»
                         "consultazione, citandoli; dove il materiale non contiene la regola, di' che manca: non "
                         "supplirla a memoria")
RULE_PROCEDURAL = (" Per una domanda processuale del piano rispondi dal testo degli articoli processuali indicati (chi, "  # «bozza»
                   "come, davanti a quale giudice, entro quale termine), citando l'articolo per ogni affermazione; dove "
                   "il materiale non contiene la regola, di' che manca: non supplirla a memoria.")
RULE_TYPED = (" Gli articoli processuali indicati dall'avvocato non sono esiti: trattali nella sezione della domanda "  # «bozza»
              "processuale, oppure, se il piano la indica, in una sezione intitolata «" + TYPED_TITLE + "», dal loro "
              "testo e citandoli.")
HOW_PROC_GRADE3, HOW_PROC_SI = "processuale di grado 3", "processuale di grado 2 con «sì» verificato"   # (log)
_OBJECT_SPLIT_RE = re.compile(r"\s+(?:e|ed)\s+(?=(?:dell['’]|sull['’])|(?:del|dello|della|dei|degli|delle|sul|sullo|"
                              r"sulla|sui|sugli|sulle)\s)", re.IGNORECASE)
_GOVERNED_RE = re.compile(r"\b(?:del|dello|della|dei|degli|delle|dell['’]|sul|sullo|sulla|sui|sugli|sulle|sull['’])",
                          re.IGNORECASE)


def enabled() -> bool:
    from . import feature_flags, writer_plan
    return writer_plan.enabled() and feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("plan_questions: not logged", exc_info=True)


def _flat(text: Any) -> str:
    return " ".join(str(text or "").split())


def stems(text: str) -> set:
    """The part's content stems -- plan_then_write's question stems, without the request's own verbs and the articles
    («della», …)."""
    from .plan_then_write import _question_stems
    return {w for w in _question_stems(text) if w not in EXTRA_STOP}


# --- the questions and their parts ---------------------------------------------------------------------------------

def split_parts(question: str) -> List[str]:
    """A question's parts by code: case_frame's cuts (a comma, «e» / «o» before a part that asks), then «e» before a
    second object the same noun governs («… della qualificazione dei fatti e dell'esercizio dell'azione penale») when
    the text before it names one too. Each part needs two content stems, else the question stays whole."""
    from .case_frame import _PART_RE
    body = _flat(question).rstrip("?.! ").strip()
    if not body:
        return []
    cuts = [(m.start(), m.end()) for m in _PART_RE.finditer(body) if m.start() > 0 and m.end() < len(body)]
    for m in _OBJECT_SPLIT_RE.finditer(body):
        if _GOVERNED_RE.search(body[:m.start()]) and m.end() < len(body):
            cuts.append((m.start(), m.end()))
    cuts = sorted(set(cuts))
    if not cuts:
        return [body]
    parts, at = [], 0
    for a, b in cuts:
        if a < at:
            continue
        parts.append(body[at:a].strip(" ,;"))
        at = b
    parts.append(body[at:].strip(" ,;"))
    parts = [p for p in parts if p]
    if len(parts) < 2 or any(len(stems(p)) < 2 for p in parts):
        return [body]
    return parts


def request_questions(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """[{question, parts}] -- each request question with its parts (the frame's «sottoquesiti», else intake's
    «sub_questions», else split_parts)."""
    from .opinion_writer import asked_questions
    from . import case_frame
    asked = asked_questions(state)
    held = case_frame.held(state) if case_frame.enabled() else None
    frame = case_frame._frame(held) if held else {}
    pieces = {_flat(k).lower(): [_flat(x) for x in v if _flat(x)]
              for k, v in ((frame or {}).get("sottoquesiti") or {}).items() if isinstance(v, list)}
    subs = {_flat(k).lower(): [_flat(x) for x in v if _flat(x)]
            for k, v in (((state or {}).get("intake") or {}).get("sub_questions") or {}).items() if isinstance(v, list)}
    out = []
    for q in asked:
        key = _flat(q).lower()
        parts = pieces.get(key) or subs.get(key) or split_parts(q)
        out.append({"question": _flat(q), "parts": parts or [_flat(q)]})
    return out


def _fold(text: Any) -> str:
    return _flat(text).lower().replace("’", "'")


def _question_sids(state: Dict[str, Any], question: str) -> List[str]:
    """The case sentences that hold the question (its first 60 characters, folded)."""
    from .interactive_flow import case_sentences
    probe = _fold(question)[:60].rstrip("?. ")
    if not probe:
        return []
    sents = state.get("sentences") or case_sentences(state)
    return [str(s["id"]) for s in sents or [] if isinstance(s, dict) and s.get("id") and probe in _fold(s.get("text"))]


def ties(state: Dict[str, Any], part: str, sids: Sequence[str], one_part: bool) -> List[Dict[str, Any]]:
    """[{article, how, issue, rank}] -- the live records (not dropped, graded 2 or more) tied to the part (see the
    module's doc), at most TIED_MAX, by rank."""
    from . import line_choice
    mine = stems(part)
    if not mine:
        return []
    rank_of = line_choice._rank_lookup(state)
    out = []
    for label, rec in (state.get("records") or {}).items():
        if not isinstance(rec, dict) or rec.get("dropped") or not isinstance(rec.get("grade"), int) or rec["grade"] < 2:
            continue
        issue = _flat(rec.get("issue"))
        shared = mine & stems(issue) if issue else set()
        how = HOW_ISSUE if len(shared) >= TIE_MIN_SHARED and len(shared) * 2 >= len(mine) else ""
        if not how and one_part and sids and set(line_choice._fit_ids(state, label)) & set(sids):
            how = HOW_FIT
        if how:
            out.append({"article": str(label), "how": how, "issue": issue, "rank": rank_of(label)})
    out.sort(key=lambda x: (x["rank"] is None, x["rank"] or 0, x["article"]))
    return out[:TIED_MAX]


def attach(plan: Optional[Dict[str, Any]], state: Dict[str, Any]) -> None:
    """The plan's question entries (plan[KEY]) -- the parts no outcome answers; logged «plan_questions». Nothing with
    the switch off or no plan."""
    if not enabled() or not plan or not isinstance(state, dict):
        return
    from .writer_plan import _same
    leads = [o["lead"] for o in plan.get("outcomes") or []]
    entries: List[Dict[str, Any]] = []
    logged: List[Dict[str, Any]] = []
    n = 0
    for q in request_questions(state):
        sids = _question_sids(state, q["question"])
        for part in q["parts"]:
            n += 1
            tied = ties(state, part, sids, len(q["parts"]) == 1)
            if procedural_part(part):   # 79.19.40.75 (4): its procedural articles; never answered by the outcomes
                arts = procedural_articles(state, tied)
                picked = arts or tied
                entries.append({"n": n, "question": part, "articles": [t["article"] for t in picked],
                                "issues": {t["article"]: t["issue"] for t in picked if t.get("issue")},
                                "procedural": True})
                logged.append({"n": n, "question": part, "procedural": True,
                               "articles": [t["article"] for t in picked], "how": {t["article"]: t["how"] for t in picked}})
                continue
            if any(w.startswith(OUTCOME_STEMS) for w in stems(part)) and leads:
                logged.append({"n": n, "question": part, "answered_by": ANSWERED_OUTCOMES})
                continue
            on_lead = [t["article"] for t in tied if any(_same(t["article"], x) for x in leads)]
            if on_lead:
                logged.append({"n": n, "question": part, "answered_by": ANSWERED_TIED, "articles": on_lead})
                continue
            entries.append({"n": n, "question": part, "articles": [t["article"] for t in tied],
                            "issues": {t["article"]: t["issue"] for t in tied}})
            logged.append({"n": n, "question": part, "articles": [t["article"] for t in tied],
                           "how": {t["article"]: t["how"] for t in tied}})
    typed = [str(a) for a in plan.get("typed_procedural") or [] if str(a)]
    if typed:                           # 79.19.40.75 (4): the lawyer's procedural articles -- no outcome
        home = next((e for e in entries if e.get("procedural")), None)
        if home is None:
            home = {"n": TYPED_N, "question": TYPED_TITLE, "articles": [], "issues": {}, "procedural": True,
                    "typed": True}
            entries.append(home)
        home["articles"] = typed + [a for a in home["articles"] if not any(_same(a, t) for t in typed)]
        logged.append({"n": home["n"], "question": home["question"], "typed": typed})
    if entries:
        plan[KEY] = entries
    if logged:
        _log({"questions": logged})


def procedural_part(part: str) -> bool:
    """79.19.40.75 (4): the part asks about procedure (PROCEDURAL_RE)."""
    return bool(PROCEDURAL_RE.search(_flat(part)))


def procedural_article(label: Any) -> bool:
    from .opinion_writer import procedure_article
    try:
        return procedure_article(str(label or ""))
    except Exception:           # noqa: BLE001 -- unreadable: not procedural
        return False


def procedural_articles(state: Dict[str, Any], tied: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """79.19.40.75 (4): [{article, how, issue, rank}] -- the material's procedural articles for a procedural part: the
    tied ones, then the live grade-3 records, then the grade-2 ones with a verified «sì», each group by rank, at most
    PROCEDURAL_MAX."""
    from . import fit_not_veto, line_choice
    from .writer_plan import _same
    rank_of = line_choice._rank_lookup(state)
    out = [dict(t) for t in tied if procedural_article(t["article"])]
    live = [(str(k), r) for k, r in (state.get("records") or {}).items()
            if isinstance(r, dict) and not r.get("dropped") and isinstance(r.get("grade"), int)
            and procedural_article(k)]
    order = lambda x: (rank_of(x[0]) is None, rank_of(x[0]) or 0, x[0])      # noqa: E731
    for grade, how in ((3, HOW_PROC_GRADE3), (2, HOW_PROC_SI)):
        for label, rec in sorted((x for x in live if x[1]["grade"] == grade), key=order):
            if grade == 2 and not fit_not_veto.verified_si(state, label):
                continue
            if not any(_same(label, t["article"]) for t in out):
                out.append({"article": label, "how": how, "issue": _flat(rec.get("issue")), "rank": rank_of(label)})
    return out[:PROCEDURAL_MAX]


def entries(plan: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return list((plan or {}).get(KEY) or [])


def apply_labels(plan: Optional[Dict[str, Any]]) -> List[str]:
    """The entries' articles (the Apply shelf beside the outcomes' leads)."""
    return [a for e in entries(plan) for a in e.get("articles") or []]


def into_material(given: Dict[str, Any], plan: Optional[Dict[str, Any]], held_keys: Sequence[str]) -> Dict[str, Any]:
    """The entries' articles no other road hands over, under «question» («question_of» {label: n})."""
    if not entries(plan):
        return given
    from . import distinction_notes as dn
    held = {dn.identity(x) for k in held_keys for x in (given.get(k) or []) if isinstance(given.get(k), (list, tuple))}
    new, of = [], {}
    for e in entries(plan):
        for a in e.get("articles") or []:
            of.setdefault(a, e["n"])
            if dn.identity(a) not in held:
                held.add(dn.identity(a))
                new.append(a)
    return {**given, MATERIAL: new, MATERIAL_OF: of}


def status(label: str, given: Dict[str, Any]) -> str:
    n = (given.get(MATERIAL_OF) or {}).get(label)
    if n == TYPED_N:                    # 79.19.40.75 (4)
        return TYPED_STATUS
    return QUESTION_STATUS.format(n=n) if n is not None else ""


def block_parts(plan: Optional[Dict[str, Any]]) -> List[str]:
    if not entries(plan):
        return []
    from . import corpus_laws
    out = [BLOCK_HEAD]
    for e in entries(plan):
        lines = [BLOCK_TYPED_ITEM.format(title=TYPED_TITLE) if e.get("typed")
                 else BLOCK_ITEM.format(n=e["n"], question=e["question"])]
        if e.get("articles"):
            lines.append(BLOCK_ARTICLES.format(articles="; ".join(
                BLOCK_ARTICLE_ISSUE.format(label=corpus_laws.cited_label(a), issue=e["issues"][a])
                if (e.get("issues") or {}).get(a) else BLOCK_ARTICLE.format(label=corpus_laws.cited_label(a))
                for a in e["articles"])))
        else:
            lines.append(BLOCK_SHELF)
        if e.get("procedural"):         # 79.19.40.75 (4): answered from the procedural texts only
            lines.append(BLOCK_PROCEDURAL if e.get("articles") else BLOCK_PROCEDURAL_NONE)
        out.append("\n".join(lines))
    return out


def rule(plan: Optional[Dict[str, Any]]) -> str:
    got = entries(plan)
    if not got:
        return ""
    out = RULE
    if any(e.get("procedural") for e in got):       # 79.19.40.75 (4)
        out += RULE_PROCEDURAL
    if (plan or {}).get("typed_procedural"):
        out += RULE_TYPED
    return out


# --- the check -------------------------------------------------------------------------------------------------------

def answered(text: str, entry: Dict[str, Any]) -> bool:
    """A section of the body takes the part up (plan_then_write._answers) and, with articles, cites one of them."""
    from . import must_use
    from .plan_then_write import _answers
    for sec in must_use.sections(text or ""):
        if entry.get("typed"):          # 79.19.40.75 (4): the typed articles' section -- one of them cited
            if any(must_use.present(sec, a) for a in entry.get("articles") or []):
                return True
            continue
        if not _answers(entry["question"], sec):
            continue
        if not entry.get("articles") or any(must_use.present(sec, a) for a in entry["articles"]):
            return True
    return False


def unanswered(text: str, plan: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [e for e in entries(plan) if not answered(text, e)]


def reask(gaps: Sequence[Dict[str, Any]], alone: bool) -> str:
    items = "; ".join(TYPED_TITLE if e.get("typed") else REASK_ITEM.format(n=e["n"], question=e["question"])
                      for e in gaps)
    return REASK.format(items=items) if alone else REASK_ALSO.format(items=items)
