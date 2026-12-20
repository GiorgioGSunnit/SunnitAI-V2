"""79.19.40.46 -- one rule for every kind of case: the system establishes what the case is about, with its reasons, before
anything is built on it. What the case states comes first; what it does not state is established by testing each
candidate against the facts, element by element; the main line comes only from what was established; when nothing is
established, the answer says so. Three switches, each default off:

  STATED_ONLY (part 1)          nothing is built on a guess -- a charge the frame did not verify removes nothing
                                (request_blueprint.heavier_than_charge), is never fixed nor called the charge (the line
                                step's guess road, line_step.guess_road_on), never leads a failed step (settled_line).
  REMEDY_BY_FUNCTION (part 2)   an article is classed by what it does -- a procedure code's article that is a graded
                                record, a distinction note's article or the challenged act's is judged by the fit; a
                                verified «sì» / «dipende» with ambito «rimedio» or «fattispecie» makes it a remedy
                                (rec «by_function»: opinion_writer.procedure_article no longer reads it «procedura»);
                                the administration's conduct read by sentence numbers (condotta).
  LINE_BY_ELEMENTS (part 3)     the main line comes from what was established -- each C candidate's element test
                                (elements_test: accertato / da provare / escluso / non provato), an «accertato»
                                candidate fixed as the «linea» (lead_fixed), none: the qualification open.

Every instruction and printed line here is «bozza» (docs/copy_review.md). Off: nothing here is read."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

STATED_ONLY_FLAG = "STATED_ONLY"
REMEDY_FLAG = "REMEDY_BY_FUNCTION"
ELEMENTS_FLAG = "LINE_BY_ELEMENTS"
ELEMENTS_MAX_SETTING = "ELEMENTS_TEST_MAX"
ELEMENTS_MAX_DEFAULT = 8

# part 1
GUESS_SKIPPED = "ipotesi"                   # heavier_than_charge's «skipped» with a guess

# part 2
FUNCTION_KINDS = ("rimedio", "fattispecie")         # the fit's ambito that makes a procedure article a remedy
BY_FUNCTION = "rimedio"                             # rec «by_function»
REMEDY_EVENT = "remedy_by_function"
SRC_PROCEDURE = "procedura_per_funzione"            # the fit feed's source name for these articles
CONDOTTA_KINDS = ("atto", "silenzio", "diniego", "altro")
CONDOTTA_SYSTEM = (                                                                                      # «bozza»
    "Sei un avvocato amministrativista. Leggi i fatti del caso, numerati. Indica che cosa ha fatto l'amministrazione "
    "nei confronti del cliente: «atto» se ha adottato un provvedimento, «silenzio» se non ha provveduto su un'istanza o "
    "una domanda, «diniego» se l'ha rifiutata espressamente, «altro» in ogni altro caso. Indica i numeri delle frasi "
    "che lo dicono. Rispondi solo con un oggetto JSON: {\"condotta\": \"atto|silenzio|diniego|altro\", "
    "\"frasi\": [numeri]}.")
CONDOTTA_FIT_LINE = "Condotta dell'amministrazione (verificata sulle frasi {ids}): {kind}."           # «bozza»
CONDOTTA_STEP_LINE = "Condotta dell'amministrazione: {kind} (frasi {ids})."                          # «bozza»
CONDOTTA_TOKENS = 120
# 79.19.40.46.1 (part 1): the ambito asked in a call of its own when the fit's judgment carries none (FIT_BY_NUMBERS'
# reply has no ambito field: BY_NUMBERS_SYSTEM does not ask for it, numbers_item does not read it)
AMBITO_SYSTEM = (                                                                                        # «bozza»
    "Sei un avvocato italiano. Per ogni articolo che ricevi indica la sua funzione rispetto ai fatti del caso, con una "
    "sola di queste parole: «rimedio» se dà al cliente un'azione, un ricorso o un'altra tutela contro ciò che è "
    "accaduto; «fattispecie» se descrive il fatto da cui la legge fa discendere le conseguenze; «procedura» se regola "
    "soltanto come si svolge il processo o il procedimento (forme, termini, competenza); «scriminante», «circostanza» "
    "o «definizione» negli altri casi. Giudica ogni articolo sul suo testo. Rispondi solo con un oggetto JSON: "
    "{\"ambiti\": [{\"articolo\": l'articolo come ti è dato, \"ambito\": una delle sei parole}]}.")
AMBITO_FROM_FIT, AMBITO_FROM_CALL = "giudizio", "chiamata"           # judged[].ambito_from

# part 3
ACCERTATO, DA_PROVARE, ESCLUSO, NON_PROVATO = "accertato", "da provare", "escluso", "non provato"
# 79.19.40.46.1 (part 2): how the class was reached -- the elements and the fit's verified «sì» agree, the fit's
# verified «no», the elements alone (no «sì» to agree with: at most «da provare»)
BY_BOTH = "elementi e giudizio"                                                                          # «bozza»
BY_FIT_NO = "giudizio no"
BY_ELEMENTS_ONLY = "elementi"
FIT_NOT_CONFIRMED = "il giudizio di applicabilità non lo conferma"                                       # «bozza»
ELEMENTS_EVENT = "elements_test"
LEAD_FIXED_EVENT = "lead_fixed"
BY_ELEMENTS = "elementi"
OPEN = "aperta"
PENDING = "da provare"                      # 79.19.40.46.1 (part 3): one candidate left
ESTABLISHED = "accertata"
ELEMENT_TEXT_CHARS = 140
ELEMENTS_KEPT = "scheda costruita per la prova degli elementi della linea"                              # «bozza»
NOT_TESTED_WHY = {"bound": "oltre il limite ELEMENTS_TEST_MAX", "reserve": "riserva del passo esaurita",   # «bozza»
                  "no_row": "testo dell'articolo non letto", "no_element": "nessun elemento letto nel testo",
                  "link": "collegamento ai fatti non riuscito"}
ELEMENTS_FIXED_NOTE = ("{id} (art. {article}) è la «linea»: i suoi elementi risultano accertati sui fatti. Agli altri "  # «bozza»
                       "candidati assegna «subordinata» o «esclusa», con la ragione di ciascuno.")
OPEN_NOTE = ("Nessun candidato ha tutti gli elementi accertati sui fatti: la qualificazione è aperta. Scegli la «linea» "  # «bozza»
             "tra i candidati C, che hanno elementi ancora da provare.")
QUALIFICATION_KEY = "qualification"
QUALIFICATION_TITLE = "Qualificazione"                                                                   # «bozza»
QUALIFICATION_LINE = "Qualificazione: art. {article} — elementi accertati sui fatti."                    # «bozza»
QUALIFICATION_PENDING_LINE = "Qualificazione: art. {article} — da provare: {element}."             # «bozza»
QUALIFICATION_OPEN_TITLE = "Qualificazione da chiarire"                                                  # «bozza»
QUALIFICATION_OPEN_ITEM = ("Art. {article}: l'elemento «{element}» non risulta ancora dai fatti{question}.")  # «bozza»
QUALIFICATION_OPEN_QUESTION = "; lo chiarirebbe sapere: {question}"                                       # «bozza»
# the roads of a non-penal frame, in their order (part 3b): the claim, the challenged act, the remedies, the map, grade 3
ROAD_ORDER = ("claim", "act", "remedy", "matter_floor", "grade3")


def _flag(name: str) -> bool:
    from . import feature_flags
    return feature_flags.enabled(name, False)


def stated_only() -> bool:
    """Part 1: STATED_ONLY, default off."""
    return _flag(STATED_ONLY_FLAG)


def remedy_by_function() -> bool:
    """Part 2: REMEDY_BY_FUNCTION, default off."""
    return _flag(REMEDY_FLAG)


def line_by_elements() -> bool:
    """Part 3: LINE_BY_ELEMENTS, default off."""
    return _flag(ELEMENTS_FLAG)


def elements_test_max() -> int:
    raw = os.getenv(ELEMENTS_MAX_SETTING)
    try:
        value = int(str(raw).strip()) if raw is not None and str(raw).strip() else ELEMENTS_MAX_DEFAULT
    except ValueError:
        logger.warning("%s=%r is not a number: %d", ELEMENTS_MAX_SETTING, raw, ELEMENTS_MAX_DEFAULT)
        return ELEMENTS_MAX_DEFAULT
    return value if value >= 0 else ELEMENTS_MAX_DEFAULT


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails a step
        pass


def _flow():
    from . import interactive_flow
    return interactive_flow


def _key(label: Any) -> Tuple[str, str]:
    f = _flow()
    return f._key(f._parse_label(str(label)))


# --- part 1: a stated charge ------------------------------------------------------------------------------------------

def stated_charge(state: Dict[str, Any]) -> List[str]:
    """Part 1: the charge the frame verified in the case's sentences (interactive_flow.frame_charged); [] with none."""
    try:
        return [str(x) for x in _flow().frame_charged(state) if x]
    except Exception:           # noqa: BLE001 -- nothing read: none stated
        return []


def guess_skip(state: Dict[str, Any], charge: str, would_remove: Sequence[str]) -> bool:
    """Part 1 (heavier_than_charge): True -- and logged {skipped «ipotesi», charge, would_remove} -- when STATED_ONLY is
    on and no charge is stated: the guess removes nothing. False otherwise (the rule as on .44)."""
    if not stated_only() or stated_charge(state):
        return False
    _vlog("heavier_than_charge", {"skipped": GUESS_SKIPPED, "charge": charge, "would_remove": list(would_remove)})
    return True


# --- part 2: an article classed by what it does ----------------------------------------------------------------------

def is_remedy(rec: Optional[Dict[str, Any]]) -> bool:
    """Part 2: the record was classed a remedy by its function (rec «by_function»), the switch on."""
    return isinstance(rec, dict) and rec.get("by_function") == BY_FUNCTION and remedy_by_function()


def remedy_norm(inp: Optional[Dict[str, Any]], label: Any) -> bool:
    """Part 2: the line step's input holds the article as a remedy (its norm «by_function»)."""
    if not remedy_by_function() or not isinstance(inp, dict):
        return False
    from . import analysis_step
    return any(n.get("by_function") == BY_FUNCTION and analysis_step.same_article(n.get("article"), label)
               for n in list(inp.get("norms") or []) + list(inp.get("fed") or []) if isinstance(n, dict))


def _rito_road(rec: Optional[Dict[str, Any]]) -> bool:
    from . import opinion_writer
    return isinstance(rec, dict) and any(str(k).startswith(opinion_writer.GRADE2_ROADS["rito"])
                                         for k in rec.get("kept") or [])


def procedure_sources(state: Dict[str, Any], inp: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Part 2: [(label, source)] -- the procedure articles (opinion_writer.procedure_article on the label alone) to
    send to the fit: the live records graded 3, then 2 (never one that entered by the rito's road, nor one of the
    input's «rito_procedure»), then the distinction notes' articles (distinction_notes.apply's «candidates» and
    «not_candidates»: records or not), then the
    challenged act's. Each once, in that order."""
    from . import analysis_step, opinion_writer
    records = state.get("records") or {}
    rito = [str(x) for x in inp.get("rito_procedure") or []]
    out: List[Tuple[str, str]] = []
    seen: set = set()

    def add(label: str, source: str) -> None:
        k = _key(label)
        if k in seen or not opinion_writer.procedure_article(label) or \
                any(analysis_step.same_article(label, x) for x in rito):
            return
        seen.add(k)
        out.append((label, source))
    for grade in (3, 2):
        for label, rec in records.items():
            if isinstance(rec, dict) and not rec.get("dropped") and rec.get("grade") == grade and not _rito_road(rec):
                add(str(label), f"grado_{grade}")
    dist = state.get("distinction_notes") if isinstance(state.get("distinction_notes"), dict) else {}
    notes = list((inp.get("distinction") or {}).get("articles") or []) + list(dist.get("candidates") or []) + \
        list((dist.get("not_candidates") or {}).keys())
    for label in notes:
        add(str(label), "nota")
    for label in (inp.get("challenged_act") or {}).get("articles") or []:
        add(str(label), "atto")
    return out


def condotta_messages(sentences: Sequence[Dict[str, Any]]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    lines = [f"{s['id']}. {s.get('text') or ''}" for s in sentences if isinstance(s, dict) and s.get("id")]
    return [SystemMessage(content=CONDOTTA_SYSTEM), HumanMessage(content="FATTI DEL CASO\n" + "\n".join(lines))]


def _condotta_call(messages: List[Any]) -> str:
    from . import fit_feed
    return fit_feed._same_unit_call(messages)


def _id_of(raw: Any, known: Dict[str, str]) -> str:
    s = str(raw or "").strip().upper()
    if s in known:
        return known[s]
    m = re.match(r"^S?\s*(\d+)$", s)
    return known.get(f"S{m.group(1)}", "") if m else ""


def condotta(state: Dict[str, Any], call: Optional[Callable[[List[Any]], str]] = None) -> Dict[str, Any]:
    """Part 2: what the administration did, read from the case's numbered sentences and verified by them as the frame's
    fields are -- {kind (CONDOTTA_KINDS), ids (the case's S-ids the reply gives, each one of the case's)}; {kind: "",
    why} when the reply names no kind of the list, no sentence of the case, or the call fails. One call, its own (no
    other call's format changed). No table maps a kind to an article."""
    sents = [s for s in (state.get("sentences") or _flow().case_sentences(state)) if isinstance(s, dict)
             and s.get("id") and str(s.get("source") or "caso") == "caso"]
    if not sents:
        return {"kind": "", "ids": [], "why": "nessuna frase del caso"}
    known = {str(s["id"]).upper(): str(s["id"]) for s in sents}
    try:
        raw = (call or _condotta_call)(condotta_messages(sents))
        data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip()))
    except Exception as exc:    # noqa: BLE001 -- the call failing: no conduct read
        return {"kind": "", "ids": [], "why": f"chiamata non riuscita: {type(exc).__name__}"}
    kind = str((data or {}).get("condotta") or "").strip().lower() if isinstance(data, dict) else ""
    ids = [x for x in (_id_of(r, known) for r in ((data or {}).get("frasi") or [] if isinstance(data, dict) else []))
           if x]
    ids = list(dict.fromkeys(ids))
    if kind not in CONDOTTA_KINDS:
        return {"kind": "", "ids": [], "why": f"condotta fuori elenco: {kind!r}"}
    if not ids:
        return {"kind": "", "ids": [], "why": "nessuna frase del caso indicata"}
    return {"kind": kind, "ids": ids}


def ambito_messages(state: Dict[str, Any], norms: Sequence[Dict[str, Any]]) -> List[Any]:
    """Part 1 (79.19.40.46.1): the ambito call's messages -- the case's numbered sentences, the conduct's line (when
    read), then each article with its rubrica and its text."""
    from langchain_core.messages import HumanMessage, SystemMessage
    sents = [s for s in (state.get("sentences") or []) if isinstance(s, dict) and s.get("id")]
    facts = "\n".join(f"{s['id']}. {s.get('text') or ''}" for s in sents)
    line = condotta_line(state)
    arts = "\n\n".join(f"art. {n['article']}{' — ' + n['rubrica'] if n.get('rubrica') else ''}\n{n.get('text') or ''}"
                        for n in norms)
    return [SystemMessage(content=AMBITO_SYSTEM),
            HumanMessage(content=f"FATTI DEL CASO\n{facts}" + (f"\n{line}" if line else "") + f"\n\nARTICOLI\n{arts}")]


def ambito_call(state: Dict[str, Any], labels: Sequence[str], have: Dict[Any, Dict[str, Any]],
                call: Optional[Callable[[List[Any]], str]] = None) -> Tuple[Dict[str, str], str]:
    """Part 1 (79.19.40.46.1): ({label: ambito}, error) -- one call of its own (REMEDY_BY_FUNCTION owns it; the fit's
    calls unchanged) for the judged articles whose judgment carries no ambito. An ambito outside the fit's own set
    (data/applicability.json «ambiti») or an article not asked: not read."""
    from . import applicability
    records = state.get("records") or {}
    rows = list(have.values())
    norms = [applicability.norm_input(x, have.get(_key(x)), records.get(x), rows) for x in labels]
    try:
        raw = (call or _condotta_call)(ambito_messages(state, norms))
        data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip()))
    except Exception as exc:    # noqa: BLE001 -- the call failing: no ambito read
        return {}, f"chiamata non riuscita: {type(exc).__name__}"
    items = (data or {}).get("ambiti") if isinstance(data, dict) else None
    allowed = set(applicability.config().get("ambiti") or [])
    by_key = {_key(x): x for x in labels}
    out: Dict[str, str] = {}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        label = by_key.get(_key(str(it.get("articolo") or "")))
        amb = str(it.get("ambito") or "").strip().lower()
        if label and amb in allowed and label not in out:
            out[label] = amb
    return out, "" if isinstance(items, list) else "risposta senza «ambiti»"


def condotta_line(state: Dict[str, Any], template: str = CONDOTTA_FIT_LINE) -> str:
    """Part 2: the one line that gives the conduct's kind (the fit's context, the line step's message); "" with none."""
    c = state.get("condotta") if isinstance(state, dict) and isinstance(state.get("condotta"), dict) else {}
    if not remedy_by_function() or not c.get("kind"):
        return ""
    return template.format(kind=c["kind"], ids=", ".join(c.get("ids") or []))


def with_condotta(state: Dict[str, Any], context: str) -> str:
    """Part 2: the fit's frame context with the conduct's line after it (the switch on and a conduct read)."""
    line = condotta_line(state)
    return f"{context}\n{line}".strip() if line else context


def _administrative(state: Dict[str, Any], inp: Dict[str, Any]) -> bool:
    posture = state.get("posture") if isinstance(state.get("posture"), dict) else {}
    rito = ((inp.get("frame") or {}).get("rito") or {}) if isinstance(inp.get("frame"), dict) else {}
    return posture.get("family") == "amministrativo" or "amministrativ" in str(rito.get("valore") or "") or \
        "amministrativ" in str(rito.get("intake") or "")


def ambito_of(state: Dict[str, Any], label: str) -> str:
    """The ambito of the fit's last kept judgment on the article ("" with none)."""
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    k = _key(label)
    got = ""
    for j in (fit or {}).get("judgments") or []:
        if isinstance(j, dict) and j.get("article") and _key(j["article"]) == k:
            got = str(j.get("ambito") or "")
    return got.strip().lower()


def by_function(state: Dict[str, Any], inp: Optional[Dict[str, Any]], posture: Optional[Dict[str, Any]] = None,
                rows: Sequence[Dict[str, Any]] = (), judge: Optional[Callable] = None, fetch: Optional[Callable] = None,
                call: Optional[Callable] = None, build: Optional[Callable] = None,
                started: Optional[float] = None, ambito_ask: Optional[Callable] = None) -> Dict[str, Any]:
    """Part 2 (REMEDY_BY_FUNCTION): before the line step, after the distinction notes. The conduct read on an
    administrative frame (condotta). The procedure articles of procedure_sources the fit has not judged, sent to it (the
    fit's own judge, interactive_flow._co_cited_judge, its judgments kept), within the fit budget's room
    (FIT_MAX_VERDICTS). Each judged one with a verified «sì» or «dipende» and ambito «rimedio» or «fattispecie» is a
    remedy: its record marked «by_function» (a note's article with no record gets one, as line_records builds one), its
    verdict kept in the fit's verdicts and its norm put in the input (a candidate, by the note's road or its grade);
    any other (ambito «procedura», a «no», no verified verdict) left as today -- its verdict is logged, not kept.
    Logged remedy_by_function {judged, remedies, procedura, condotta} once, uncut; state["remedy_by_function"]."""
    from . import analysis_step, fit_feed, opinion_writer
    out: Dict[str, Any] = {"judged": [], "remedies": [], "procedura": [], "no_ambito": [], "condotta": {}}
    if not remedy_by_function() or not isinstance(inp, dict):
        return out
    flow = _flow()
    t0 = time.time()
    if _administrative(state, inp):
        state["condotta"] = condotta(state, call)
        out["condotta"] = dict(state["condotta"])
        if state["condotta"].get("kind"):
            inp["condotta"] = dict(state["condotta"])
    records = state.setdefault("records", {})
    rows_ = flow._restored_rows(list(rows or []) + list(state.get("rows") or []))
    have = {flow._key(r["_article"]): r for r in rows_ if r.get("_article")}
    fit = state.setdefault("applicability", {"judge": "writer", "verdicts": {}})
    verdicts = fit.setdefault("verdicts", {})
    judged_already = {_key(x) for x in verdicts}
    sources = procedure_sources(state, inp)
    todo = [(x, s) for x, s in sources if _key(x) not in judged_already]
    b = fit_feed.budget(state)
    room = max(0, b["limit"] - b["judged"])
    send, left = todo[:room], todo[room:]
    b["left_out"] += [{"article": x, "source": SRC_PROCEDURE} for x, _ in left]
    missing = [x for x, _ in send if _key(x) not in have]
    if missing:
        for r in opinion_writer.graph_rows(missing, fetch):
            have.setdefault(flow._key(r["_article"]), r)
    labels = [x for x, _ in send if _key(x) in have]
    got: Dict[str, Dict[str, Any]] = {}
    new: List[Dict[str, Any]] = []
    if labels:
        state["_fit_keep_judgments"] = True
        try:
            got = (judge or flow._co_cited_judge)(state, posture or state.get("posture") or {}, labels, have) or {}
        finally:
            state.pop("_fit_keep_judgments", None)
        new = [j for j in state.pop("fit_judgments_last", None) or [] if isinstance(j, dict)]
        b["judged"] += len(labels)
    ambito: Dict[str, str] = {}
    source_of: Dict[str, str] = {}
    for j in new:
        if j.get("article") and str(j.get("ambito") or "").strip():
            ambito[_key(j["article"])] = str(j.get("ambito") or "").strip().lower()
            source_of[_key(j["article"])] = AMBITO_FROM_FIT
    before = []                     # judged before (the fit's own verdict): classed on it
    for x, _ in sources:
        if x in labels or _key(x) not in judged_already:
            continue
        v = next((verdicts[k] for k in verdicts if _key(k) == _key(x)), {})
        before.append((x, v))
        if ambito_of(state, x):
            ambito[_key(x)], source_of[_key(x)] = ambito_of(state, x), AMBITO_FROM_FIT
    # 79.19.40.46.1 (part 1): an approved article whose judgment carries no ambito (the by-numbers reply has none) --
    # asked in one call of its own; still none after it: «no_ambito», classed as today
    need = [x for x in labels if fit_feed.approved(got.get(x) or {}) and not ambito.get(_key(x))] + \
        [x for x, v in before if fit_feed.approved(v) and not ambito.get(_key(x))]
    if need:
        missing_rows = [x for x in need if _key(x) not in have]
        if missing_rows:
            for r in opinion_writer.graph_rows(missing_rows, fetch):
                have.setdefault(flow._key(r["_article"]), r)
        t1 = time.time()
        asked, err = ambito_call(state, need, have, ambito_ask)
        for x, a in asked.items():
            ambito[_key(x)], source_of[_key(x)] = a, AMBITO_FROM_CALL
        out["ambito_call"] = {"asked": list(need), "got": asked, "error": err, "seconds": round(time.time() - t1, 2)}
        out["no_ambito"] = [x for x in need if not ambito.get(_key(x))]
    out["judged"] = [{"article": x, "source": dict(send)[x], "fit": (got.get(x) or {}).get("fit"),
                      "state": (got.get(x) or {}).get("state"), "ambito": ambito.get(_key(x), ""),
                      "ambito_from": source_of.get(_key(x), "")} for x in labels]
    if left:
        out["left_out"] = [x for x, _ in left]
    remedies: List[str] = []
    for x in labels:
        v = got.get(x) or {}
        if fit_feed.approved(v) and ambito.get(_key(x), "") in FUNCTION_KINDS:
            remedies.append(x)
        else:
            out["procedura"].append(x)
    for x, v in before:
        if fit_feed.approved(v) and ambito.get(_key(x), "") in FUNCTION_KINDS:
            remedies.append(x)
    keep = {_key(x) for x in remedies}
    if remedies:
        verdicts.update({x: got[x] for x in remedies if x in got})
        fit["judgments"] = list(fit.get("judgments") or []) + [j for j in new if _key(j.get("article") or "") in keep]
        fit["not_judged"] = [x for x in fit.get("not_judged") or [] if _key(x) not in keep]
    reserve = None
    from . import line_step
    reserve = line_step.reserve_s() - (time.time() - (started if started is not None else t0))
    for x in remedies:
        rec = next((r for k, r in records.items() if isinstance(r, dict) and _key(k) == _key(x)), None)
        label = next((k for k in records if _key(k) == _key(x)), x)
        built_why = ""
        if rec is None:
            rec, built_why = (build or flow.line_record)(state, x, have.get(_key(x)), reserve)
            label = x
        if rec is None:
            out.setdefault("not_built", {})[x] = built_why
            continue
        rec["by_function"] = BY_FUNCTION
        _put_norm(state, inp, label, rec, have.get(_key(x)), rows_, got.get(x) or verdicts.get(x) or {})
        dist = inp.get("distinction") if isinstance(inp.get("distinction"), dict) else None
        if dist is not None and any(_key(a) == _key(x) for a in list(
                ((state.get("distinction_notes") or {}).get("not_candidates") or {}).keys())):
            arts = list(dist.get("articles") or [])
            if label not in arts:
                dist["articles"] = arts + [label]
        out["remedies"].append(label)
    out["seconds"] = round(time.time() - t0, 2)
    state["remedy_by_function"] = out
    _vlog(REMEDY_EVENT, out)
    return out


def _put_norm(state: Dict[str, Any], inp: Dict[str, Any], label: str, rec: Dict[str, Any],
              row: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]], verdict: Dict[str, Any]) -> None:
    """The record as the line step's norm (its fit from the verdict, «by_function»), graded, in the input."""
    from . import analysis_step, applicability
    n = applicability.norm_input(label, row, rec, rows)
    check = analysis_step.verdict_check(verdict)
    if check:
        n["fit_check"] = check
        if check.get("state") == applicability.STATE_VERIFIED:
            n["fit"] = check["fit"]
    shaped = analysis_step.make_input(inp.get("frame"), [n], [])["norms"]
    for s in shaped:
        s["by_function"] = BY_FUNCTION
        s.pop("remedy", None)
    inp["norms"] = [m for m in inp.get("norms") or [] if not analysis_step.same_article(m.get("article"), label)] + \
        shaped
    if isinstance(rec.get("grade"), int):
        inp["graded"] = [g for g in inp.get("graded") or [] if g.get("article") != label] + [
            {"article": label, "grade": rec.get("grade"), "rubrica": str(rec.get("rubrica") or ""),
             "elements": [{"id": str(q.get("id") or ""), "text": str(q.get("text") or ""),
                           "status": str(q.get("status") or ""), "contested": bool(q.get("contested_by"))}
                          for q in rec.get("requisites") or [] if isinstance(q, dict)]}]
        inp.setdefault("places", {})[label] = {k: rec.get(k) for k in ("grade", "rerank", "fused_rank")}


# --- part 3: the element test ----------------------------------------------------------------------------------------

def fit_verdict(state: Dict[str, Any], label: str) -> Dict[str, Any]:
    """Part 2 (79.19.40.46.1): the fit's verdict on the article (state["applicability"]["verdicts"], by article) -- {}
    with none."""
    v = ((state.get("applicability") or {}).get("verdicts") or {}) if isinstance(state, dict) else {}
    k = _key(label)
    return next((x for a, x in v.items() if isinstance(x, dict) and _key(a) == k), {})


def element_class(rec: Optional[Dict[str, Any]], known: set, verdict: Optional[Dict[str, Any]] = None
                  ) -> Dict[str, Any]:
    """79.19.40.46.1 (part 2): the elements' class (elements_class) and the fit's verdict together -- «accertato» only
    when the elements are and the fit gave a verified «sì» (verified or verified with a weak citation, as
    fit_feed.approved reads it); a verified «no»: «escluso» whatever the requisites, the fit's reason its ground; a
    «dipende», no verdict or an unverified one: at most «da provare». Adds fit, fit_state, class_by."""
    from . import applicability, fit_feed
    got = elements_class(rec, known)
    v = verdict or {}
    fit, st = str(v.get("fit") or ""), str(v.get("state") or "")
    got.update(fit=fit, fit_state=st, class_by=BY_ELEMENTS_ONLY)
    if fit == applicability.NO and st == applicability.STATE_VERIFIED:
        got.update({"class": ESCLUSO, "reason": str(v.get("why") or v.get("failing") or "giudizio «no»"),
                    "class_by": BY_FIT_NO})
    elif got["class"] == ACCERTATO:
        if fit_feed.approved(v) == applicability.SI:
            got["class_by"] = BY_BOTH
        else:
            got.update({"class": DA_PROVARE, "reason": FIT_NOT_CONFIRMED})
    return got


def elements_class(rec: Optional[Dict[str, Any]], known: set) -> Dict[str, Any]:
    """Part 3a: {class, verdict, missing [requisite ids], reason} of a tested record. A requisite counts as proven only
    «provato» with at least one supporting sentence id of the case (known). accertato: verdict «applicabile» and every
    live requisite proven; escluso: verdict «non applicabile» (or «argomento del cliente»: the same unmet element),
    reason issue_records.verdict_reason; da provare: the rest (no anchor-comma element «non risulta»), missing the
    requisites not proven; non provato: no record or no requisite."""
    from . import issue_records
    from .interactive_flow import NON_RISULTA, PROVATO
    if not isinstance(rec, dict) or not [r for r in rec.get("requisites") or [] if isinstance(r, dict)]:
        return {"class": NON_PROVATO, "verdict": str((rec or {}).get("verdict") or ""), "missing": [], "reason": ""}
    verdict = issue_records.verdict(rec)
    if verdict in (issue_records.NOT_APPLICABLE, issue_records.CLIENT_ARGUMENT):
        return {"class": ESCLUSO, "verdict": verdict, "missing": [], "reason": issue_records.verdict_reason(rec)}
    reqs = [r for r in rec.get("requisites") or [] if isinstance(r, dict) and r.get("kind") == "requisito"]
    commi: Dict[Any, List[Dict[str, Any]]] = {}
    for r in reqs:
        commi.setdefault(r.get("comma"), []).append(r)
    live = [r for v in commi.values() if not any(x.get("status") == NON_RISULTA for x in v) for r in v]

    def proven(r: Dict[str, Any]) -> bool:
        return r.get("status") == PROVATO and any(str(i) in known for i in r.get("supporting") or [])
    missing = [str(r.get("id") or "") for r in live if not proven(r)]
    if verdict == issue_records.APPLICABLE and live and not missing:
        return {"class": ACCERTATO, "verdict": verdict, "missing": [], "reason": ""}
    return {"class": DA_PROVARE, "verdict": verdict, "missing": missing or [str(r.get("id") or "") for r in reqs
                                                                           if not proven(r)], "reason": ""}


def requisites_log(rec: Optional[Dict[str, Any]], missing: Sequence[str]) -> List[Dict[str, Any]]:
    return [{"id": str(r.get("id") or ""), "text": str(r.get("text") or "")[:ELEMENT_TEXT_CHARS],
             "status": str(r.get("status") or ""), "supporting": list(r.get("supporting") or []),
             "contradicting": list(r.get("contradicting") or []), "missing": str(r.get("id") or "") in set(missing),
             "question": str(r.get("question") or "")}
            for r in (rec or {}).get("requisites") or [] if isinstance(r, dict)]


def _record_of(records: Dict[str, Any], label: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    if isinstance(records.get(label), dict):
        return label, records[label]
    k = _key(label)
    return next(((x, r) for x, r in records.items() if isinstance(r, dict) and _key(x) == k), (label, None))


def elements_test(state: Dict[str, Any], inps: Sequence[Optional[Dict[str, Any]]], started: Optional[float] = None,
                  rows: Sequence[Dict[str, Any]] = (), link: Optional[Callable] = None) -> Dict[str, Dict[str, Any]]:
    """Part 3a (LINE_BY_ELEMENTS): before the line step, the element test of every article the step could take as a C
    candidate (line_step.line_candidates on each input: the penal view's, then the civil view's), at most
    ELEMENTS_TEST_MAX in the candidates' order. A candidate with no record, or a record never linked to the case's
    sentences, gets its requisites as line_records builds them (interactive_flow.build_line_record, one after the
    other: no call) and every such record is linked at once (issue_records.link: one call each, in parallel, inside
    what is left of the line step's reserve); a link not back in time leaves its candidate «non provato». Each input's
    «elements_test» {article: entry}; logged elements_test once, uncut; state["elements_test"]."""
    from . import issue_records, line_step, posture as posture_mod
    tests: Dict[str, Dict[str, Any]] = {}
    if not line_by_elements():
        return tests
    flow = _flow()
    t0 = time.time()
    began = started if started is not None else t0
    records = state.setdefault("records", {})
    sents = state.get("sentences") or flow.case_sentences(state)
    known = {str(s.get("id")) for s in sents if isinstance(s, dict) and s.get("id")}
    rows_ = flow._restored_rows(list(rows or []) + list(state.get("rows") or []))
    have = {flow._key(r["_article"]): r for r in rows_ if r.get("_article")}
    order: List[str] = []
    for inp in inps:
        if not isinstance(inp, dict):
            continue
        with line_step.quiet():
            cands, _ = line_step.line_candidates(inp)
        for c in cands:
            if c["article"] not in order:
                order.append(c["article"])
    bound = elements_test_max()
    tested, beyond = order[:bound], order[bound:]
    to_link: Dict[str, Dict[str, Any]] = {}
    why: Dict[str, str] = {}
    for label in tested:
        name, rec = _record_of(records, label)
        if isinstance(rec, dict) and rec.get("requisites") and rec.get("linked"):
            continue
        if rec is None or not rec.get("requisites"):
            row = have.get(_key(label))
            rec, w = flow.build_line_record(state, label, row, kept=ELEMENTS_KEPT)
            if rec is None or w:
                why[label] = NOT_TESTED_WHY["no_row"] if row is None else (
                    NOT_TESTED_WHY["no_element"] if rec is not None else w)
                continue
            name = label
        to_link[name] = rec
    links = 0
    if to_link:
        left = line_step.reserve_s() - (time.time() - began)
        if left <= 1:
            why.update({x: NOT_TESTED_WHY["reserve"] for x in to_link})
        else:
            labels = list(to_link)
            topics = [{"title": f"{flow.LINE_RECORD_TOPIC}: {x}"} for x in labels]
            try:
                log = (link or issue_records.link)(to_link, topics, [[x] for x in labels], sents,
                                                   seconds=min(issue_records.LINK_SECONDS, left))
            except Exception as exc:    # noqa: BLE001 -- the links failing: the candidates «non provato»
                log = {"topics": [{"topic": t["title"], "error": type(exc).__name__} for t in topics]}
            links = len([e for e in (log or {}).get("topics") or [] if not e.get("cached")])
            failed = {str(e.get("topic") or "") for e in (log or {}).get("topics") or [] if e.get("error")}
            by_id = {x["id"]: x for x in sents if isinstance(x, dict) and x.get("id")}
            for x in labels:
                rec = to_link[x]
                if f"{flow.LINE_RECORD_TOPIC}: {x}" in failed or not rec.get("linked"):
                    why[x] = NOT_TESTED_WHY["link"]
                for q in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
                    issue_records.settle(q, by_id)
                rec["verdict"] = issue_records.verdict(rec)
                records[x] = issue_records.jsonable({x: rec})[x]
                verdicts = ((state.get("applicability") or {}).get("verdicts") or {})
                verdict = next((v for k, v in verdicts.items() if _key(k) == _key(x)), {})
                for inp in inps:
                    if isinstance(inp, dict):
                        _put_norm(state, inp, x, records[x], have.get(_key(x)), rows_, verdict)
    for label in tested:
        name, rec = _record_of(records, label)
        v = fit_verdict(state, label)
        entry = {"article": label, **(element_class(rec, known, v) if label not in why else
                                       {"class": NON_PROVATO, "verdict": "", "missing": [], "reason": why[label],
                                        "fit": str(v.get("fit") or ""), "fit_state": str(v.get("state") or ""),
                                        "class_by": BY_ELEMENTS_ONLY})}
        entry["requisites"] = requisites_log(rec, entry["missing"]) if label not in why else []
        entry["max_pena"] = posture_mod.max_pena(label, rows_)
        tests[label] = entry
    for label in beyond:
        v = fit_verdict(state, label)
        tests[label] = {"article": label, "class": NON_PROVATO, "verdict": "", "missing": [],
                        "reason": NOT_TESTED_WHY["bound"], "requisites": [], "max_pena": None,
                        "fit": str(v.get("fit") or ""), "fit_state": str(v.get("state") or ""),
                        "class_by": BY_ELEMENTS_ONLY}
    for inp in inps:
        if isinstance(inp, dict):
            inp["elements_test"] = tests
    log = {"tested": len(tested), "bound": bound, "links": links, "seconds": round(time.time() - t0, 2),
           "candidates": [{k: e.get(k) for k in ("article", "class", "class_by", "verdict", "fit", "fit_state",
                                                 "reason", "requisites")}
                          for e in tests.values()]}
    state["elements_test"] = {"tests": tests, "links": links}
    _vlog(ELEMENTS_EVENT, log)
    return tests


def class_of(inp: Dict[str, Any], article: str) -> str:
    """The candidate's class in the input's element test (NON_PROVATO when not tested)."""
    tests = inp.get("elements_test") if isinstance(inp.get("elements_test"), dict) else {}
    e = tests.get(article)
    if e is None:
        from . import analysis_step
        e = next((v for k, v in tests.items() if analysis_step.same_article(k, article)), None)
    return str((e or {}).get("class") or NON_PROVATO)


def _road_rank(c: Dict[str, Any], inp: Dict[str, Any]) -> int:
    from . import line_step
    roads = line_step.config().get("roads") or {}
    road = str(c.get("road") or "")

    def starts(name: str, default: str) -> bool:
        return road.startswith(str(roads.get(name) or default).split("{")[0].rstrip(": "))
    if starts("claim", "pretesa o istituto del caso"):
        return 0
    if line_step.act_road(c):
        return 1
    if remedy_norm(inp, c["article"]):
        return 2
    if starts("matter_floor", "mappa della materia: {name}"):
        return 3
    if starts("grade3", "grado 3"):
        return 4
    return 5


def lead_by_elements(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], penal: bool) -> Optional[Dict[str, Any]]:
    """Part 3b (2): the «accertato» candidate fixed as the «linea» -- on a penal frame the highest statutory maximum
    (the element test's max_pena, the figure heavier_than_charge reads; a maximum not known for any of them: the
    candidates' order), on any other frame the roads' order (ROAD_ORDER: the claim, the challenged act, the remedies,
    the matter map, grade 3; then the candidates' order). None with no «accertato» candidate."""
    tests = inp.get("elements_test") or {}
    found = [c for c in cands if class_of(inp, c["article"]) == ACCERTATO]
    if not found:
        return None
    if penal:
        maxima = [(tests.get(c["article"]) or {}).get("max_pena") for c in found]
        if all(isinstance(m, (int, float)) for m in maxima):
            return sorted(zip(found, maxima), key=lambda x: (-x[1], cands.index(x[0])))[0][0]
        return found[0]
    return sorted(found, key=lambda c: (_road_rank(c, inp), cands.index(c)))[0]


def open_qualification(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Part 3b (3), 79.19.40.46.1 (part 3): no «accertato» candidate -- one «da provare» left: it is the qualification,
    {status «da provare», article, element, question}; two or more: {status «aperta», candidates: the first two}; none:
    {} (no line, no block: the no-line path)."""
    pending = open_candidates(inp, cands, n=len(cands) or 1)
    if len(pending) == 1:
        return {"status": PENDING, **pending[0]}
    if len(pending) >= 2:
        return {"status": OPEN, "candidates": pending[:2]}
    return {}


def open_candidates(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], records: Optional[Dict[str, Any]] = None,
                    n: int = 2) -> List[Dict[str, Any]]:
    """Part 3b (3): the first n «da provare» candidates in order, each {article, element {id, text}, question} -- the
    first requisite not proven and the record's open question for it (its «question», "" with none)."""
    tests = inp.get("elements_test") or {}
    out = []
    for c in cands:
        if class_of(inp, c["article"]) != DA_PROVARE:
            continue
        e = tests.get(c["article"]) or {}
        req = next((r for r in e.get("requisites") or [] if r.get("missing")), None) or {}
        question = str(req.get("question") or "")
        out.append({"article": c["article"], "element": {"id": req.get("id") or "", "text": req.get("text") or ""},
                    "question": question})
        if len(out) >= n:
            break
    return out


def printed_qualification(state: Dict[str, Any]) -> Dict[str, Any]:
    """Part 3c: the line step's qualification (its trace's elements_plan) for the computed part; {} with the switch off
    or none."""
    if not line_by_elements():
        return {}
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    plan = ((step or {}).get("line_step") or {}).get("elements_plan") or {}
    q = plan.get("qualification") if isinstance(plan, dict) else None
    return dict(q) if isinstance(q, dict) else {}


def qualification_block(analysis: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Part 3c: the computed part's block -- established: (QUALIFICATION_TITLE, one line); open: (QUALIFICATION_OPEN_TITLE,
    the candidates, each with its element not proven and the question that would settle it). None otherwise. The
    sentence ids are left out: the computed part prints none."""
    q = (analysis or {}).get(QUALIFICATION_KEY) if isinstance((analysis or {}).get(QUALIFICATION_KEY), dict) else {}
    if not q:
        return None
    # 79.19.40.46.1 (part 3): established, or one candidate left «da provare» -- one line, no block (title "")
    if q.get("status") == ESTABLISHED and q.get("article"):
        return "", QUALIFICATION_LINE.format(article=q["article"])
    if q.get("status") == PENDING and q.get("article"):
        element = str((q.get("element") or {}).get("text") or "").rstrip(". ") or FIT_NOT_CONFIRMED
        return "", QUALIFICATION_PENDING_LINE.format(article=q["article"], element=element)
    items = [QUALIFICATION_OPEN_ITEM.format(
        article=c["article"], element=str((c.get("element") or {}).get("text") or "").rstrip(". "),
        question=QUALIFICATION_OPEN_QUESTION.format(question=c["question"].rstrip("?. ") + "?") if c.get("question")
        else "") for c in q.get("candidates") or [] if (c.get("element") or {}).get("text")]
    if q.get("status") == OPEN and items:
        return QUALIFICATION_OPEN_TITLE, "\n".join(f"- {x}" for x in items)
    return None
