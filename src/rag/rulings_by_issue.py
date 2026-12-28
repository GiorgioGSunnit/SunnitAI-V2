"""79.19.40.77: the rulings on the issue, and every outcome article searched.

Part 1, RULINGS_BY_ISSUE (default off): a second channel beside the rulings found by article citation (rulings.build).
For each outcome article, the full-text index of ruling sections («section_fulltext») is searched with the issue the
outcome turns on -- the case's central issue (the frame's «central_issue_candidates»), the article's grading issue
(its record's «issue») and the similarity map's issue keywords (source_tiers.ruling_map, stored under MAP_ISSUES_KEY with
the switch on); on the chosen-line path also the chosen articles' titles and the lawyer's own words (the «indicazione»
and the conclusion). A candidate need not cite any record article. The best CANDIDATES (one section each, the rulings
already kept for the article left out, an order that only declares inadmissibility ranked last) have their sentences
numbered (rulings.numbered_sentences) and go to one call per outcome article that names the issue and answers with at
most PER_OUTCOME rulings and the numbers of the sentences that state the principle, or none. Then the existing check
against the case's facts (rulings.check_against_case, one call for every outcome); what it keeps joins the checked
record with channel «issue», and the writer gets it under the article labelled «sulla questione» (opinion_writer
ISSUE_LEAD, ISSUE_RULE) -- never through the rubrica and institution filters.

Part 3, RULINGS_ALL_OUTCOMES (default off): the rulings check of the writer's material covers every outcome article
(outcome_labels) -- one with no record built on a record read from its text (synthetic_record), one with no row read
from the graph (opinion_writer.graph_rows).

Part 4 (rulings.LOG_FLAG, RULINGS_LOG_WHOLE): each article's funnel, from «found» to «to the writer», by channel
(record_funnel, issue_funnel, log_funnel; logged «rulings_by_article»).
"""
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import feature_flags

logger = logging.getLogger(__name__)

FLAG = "RULINGS_BY_ISSUE"
ALL_FLAG = "RULINGS_ALL_OUTCOMES"
EVENT = "rulings_by_issue"
ALL_EVENT = "rulings_all_outcomes"
FUNNEL_EVENT = "rulings_by_article"
CHANNEL = "issue"
STATE_KEY = "rulings_by_issue"          # the answer's issue-channel log
FUNNEL_KEY = "rulings_by_article"       # the answer's per-article funnel (part 4)
MAP_ISSUES_KEY = "similar_issues"       # the analysis's: the similarity map's issue keywords
CANDIDATES_SETTING = "RULINGS_ISSUE_CANDIDATES"
CANDIDATES_DEFAULT = 4
SENTENCES_SETTING = "RULINGS_ISSUE_SENTENCES"
SENTENCES_DEFAULT = 16
PER_OUTCOME = 2                 # the brief: at most two passages «sulla questione» per outcome article
FRASI_MAX = 3                   # sentences of one passage
FETCH_SECTIONS = 40             # sections asked of the index per outcome (collapsed one per ruling)
QUERY_WORDS = 40                # the query's content words, at most
ISSUE_CHARS = 300               # the issue as the call and the writer read it
CALL_TOKENS = 300
_WORD_RE = re.compile(r"[a-zàèéìòù]{4,}", re.I)
_LUCENE_RE = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')
_INADMISSIBLE_RE = re.compile(r"\binammissibil", re.I)
_PID_RE = re.compile(r"^\[?\s*([DP])\s*(\d+)\s*\]?$", re.I)

QUERY = ("CALL db.index.fulltext.queryNodes('section_fulltext', $q, {limit: $fetch}) YIELD node, score "
         "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'interpretation' "
         "RETURN d.id AS ruling, d.file_name AS file_name, d.name AS name, toString(d.date_enacted) AS date_enacted, "
         "node.id AS section, node.plain_text AS plain_text, score ORDER BY score DESC, ruling, section LIMIT $fetch")

# the call (bozza)
SYSTEM = (
    "Sei un avvocato italiano. Ricevi un esito del parere (l'articolo su cui si fonda), la QUESTIONE su cui quell'esito "
    "si decide e alcune PRONUNCE trovate cercando quella questione (ciascuna con il suo id, D1, D2, …), con le frasi "
    "della motivazione numerate P1, P2, ….\n"
    "Indica al massimo due pronunce in cui la Corte stessa enuncia il principio che decide la questione o la qualifica "
    "e, per ciascuna, le frasi (al massimo tre) che lo enunciano. Non è mai il principio: il racconto dei fatti del "
    "giudizio di quella pronuncia, la tesi di una parte o un motivo di ricorso, la sola dichiarazione di "
    "inammissibilità del ricorso. Se nessuna pronuncia lo enuncia, rispondi con un elenco vuoto.\n"
    "Usa solo gli id che ricevi; non copiare il testo delle frasi. Rispondi solo con un oggetto JSON: "
    "{\"pronunce\": [{\"pronuncia\": \"D2\", \"frasi\": [\"P4\", \"P5\"]}]}")
OUTCOME_TEMPLATE = "ESITO: art. {label}{rubrica}\nQUESTIONE: {issue}\n\nPRONUNCE:"
RULING_TEMPLATE = "PRONUNCIA [D{k}] — {estremi}\n{sentences}"
NO_SENTENCE = "  (nessuna frase)"


def enabled() -> bool:
    """RULINGS_BY_ISSUE, default false."""
    return feature_flags.enabled(FLAG)


def all_outcomes() -> bool:
    """RULINGS_ALL_OUTCOMES, default false."""
    return feature_flags.enabled(ALL_FLAG)


def _setting(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        n = int(str(raw).strip()) if raw is not None and str(raw).strip() else default
    except ValueError:
        logger.warning("%s=%r is not a number: %d", name, raw, default)
        return default
    return n if n > 0 else default


def candidates_n() -> int:
    return _setting(CANDIDATES_SETTING, CANDIDATES_DEFAULT)


def sentences_n() -> int:
    return _setting(SENTENCES_SETTING, SENTENCES_DEFAULT)


def _log(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("rulings_by_issue: %s not logged", event, exc_info=True)


def _plain(text: Any) -> str:
    return " ".join(str(text or "").split())


def _key(label: str) -> Tuple[str, str]:
    from .interactive_flow import _key as k, _parse_label
    return k(_parse_label(str(label)))


# --- the outcome articles ---------------------------------------------------------------------------------------------

def outcome_labels(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> List[str]:
    """The answer's outcome articles before the writer, each once, as the records name them when they hold it: the
    lawyer's chosen articles (writer_plan.chosen_list: on the chosen-line path they are the outcomes, and only they);
    else the step's lead and subordinate articles (opinion_writer.line_roles) and the applied notes' branch leads
    (writer_plan.note_outcomes)."""
    from . import opinion_writer, writer_plan
    out: List[str] = list(writer_plan.chosen_list(state))
    if not out:
        out = [a for a, _ in opinion_writer.line_roles(verified)]
        try:
            out += [str(o.get("lead") or "") for o in writer_plan.note_outcomes(state)]
        except Exception:       # noqa: BLE001 -- no notes read: the step's lines
            logger.debug("rulings_by_issue: note outcomes not read", exc_info=True)
    records = (state or {}).get("records") or {}
    by_key = {}
    for k in records:
        try:
            by_key.setdefault(_key(k), k)
        except Exception:       # noqa: BLE001
            continue
    labels: List[str] = []
    seen = set()
    for a in out:
        if not str(a).strip():
            continue
        try:
            key = _key(a)
        except Exception:       # noqa: BLE001
            key = (str(a), "")
        if key in seen:
            continue
        seen.add(key)
        labels.append(by_key.get(key, str(a)))
    return labels


# --- part 3: every outcome article in the rulings check -----------------------------------------------------------------

def synthetic_record(state: Dict[str, Any], label: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """A record for an outcome article with none: its rubrica and the requisites read from its text
    (chosen_support.whole_requisites, no call), each with an id of its own (E1, E2, …). Never stored in the state's
    records: the rulings build's alone."""
    from . import chosen_support
    from .interactive_flow import _restored_analysis, _row_rubrica
    try:
        reqs = chosen_support.whole_requisites(label, row, _restored_analysis((state or {}).get("analysis") or {}))
    except Exception:           # noqa: BLE001 -- no element: the rulings read on the article alone
        reqs = []
    for i, q in enumerate(reqs, 1):
        q["id"] = f"E{i}"
    return {"article": label, "rubrica": _row_rubrica(row), "topic": "", "grade": None, "issue": "", "kept": [],
            "dropped": None, "requisites": reqs, "synthetic": True}


def with_outcomes(state: Dict[str, Any], verified: Optional[Dict[str, Any]], labels: Sequence[str]
                  ) -> Tuple[List[str], List[str]]:
    """(labels with every outcome article not among them added after them, those added). RULINGS_ALL_OUTCOMES off:
    the labels as they are."""
    if not all_outcomes():
        return list(labels), []
    have = set()
    for x in labels:
        try:
            have.add(_key(x))
        except Exception:       # noqa: BLE001
            have.add((str(x), ""))
    added = []
    for a in outcome_labels(state, verified):
        if _key(a) not in have:
            have.add(_key(a))
            added.append(a)
    if added:
        _log(ALL_EVENT, {"step": "labels", "labels": list(labels), "added": added})
    return list(labels) + added, added


def records_for(state: Dict[str, Any], labels: Sequence[str], rows: Sequence[Dict[str, Any]],
                fetch_rows: Optional[Callable] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """({label: a synthesized record} for each label the state's records lack, the rows read from the graph for them
    (opinion_writer.graph_rows) -- the build reads an article's rulings by its row). Logged «rulings_all_outcomes»
    {step: records, synthesized, rows_read, no_row} when a label lacks its record. RULINGS_ALL_OUTCOMES off: ({}, [])."""
    if not all_outcomes():
        return {}, []
    from . import opinion_writer
    from .interactive_flow import _key as k
    records = (state or {}).get("records") or {}
    missing = [a for a in labels if not isinstance(records.get(a), dict)]
    if not missing:
        return {}, []
    log: Dict[str, Any] = {"step": "records", "synthesized": [], "rows_read": [], "no_row": []}
    rows_by: Dict[Any, Dict[str, Any]] = {}
    for r in rows or []:
        if isinstance(r, dict) and r.get("_article"):
            rows_by.setdefault(k(r["_article"]), r)
    read: List[Dict[str, Any]] = []
    need = [a for a in missing if _key(a) not in rows_by]
    if need:
        for r in (fetch_rows or opinion_writer.graph_rows)(need) or []:
            if isinstance(r, dict) and r.get("_article") and k(r["_article"]) not in rows_by:
                rows_by[k(r["_article"])] = r
                read.append(r)
                log["rows_read"].append(" ".join(map(str, r["_article"])))
    extra: Dict[str, Any] = {}
    for a in missing:
        row = rows_by.get(_key(a))
        if row is None:
            log["no_row"].append(a)
            continue
        extra[a] = synthetic_record(state, a, row)
        log["synthesized"].append(a)
    _log(ALL_EVENT, log)
    return extra, read


# --- part 1: the issue channel -----------------------------------------------------------------------------------------

def central_issues(state: Dict[str, Any]) -> List[str]:
    """The case's central issue: the frame's «central_issue_candidates» names, then the verified frame's institute."""
    from . import case_frame
    out: List[str] = []
    frame = ((state or {}).get("analysis") or {}).get("frame") or {}
    for c in frame.get("central_issue_candidates") or []:
        name = _plain(c.get("nome") if isinstance(c, dict) else c)
        if name:
            out.append(name)
    try:
        held = case_frame.held(state)
        ist = (case_frame._frame(held) if held else {}).get("istituto")
        text = _plain(ist.get("testo") if isinstance(ist, dict) else ist)
        if text:
            out.append(text)
    except Exception:           # noqa: BLE001 -- no frame: the other parts
        logger.debug("rulings_by_issue: no frame institute", exc_info=True)
    return list(dict.fromkeys(out))


def chosen_parts(state: Dict[str, Any]) -> List[str]:
    """On the chosen-line path: the chosen articles' titles (their rubriche) and the lawyer's own words and
    conclusion; [] otherwise."""
    from . import line_choice
    c = line_choice.chosen(state)
    if not c:
        return []
    records = (state or {}).get("records") or {}
    out = [_plain((records.get(a) or {}).get("rubrica")) for a in c.get("articles") or []]
    out += [_plain(c.get("words")), _plain(c.get("conclusion"))]
    return [x for x in out if x]


def issue_parts(state: Dict[str, Any], label: str) -> Dict[str, Any]:
    """The issue an outcome article turns on, by source: {central, grading, map, chosen}."""
    rec = ((state or {}).get("records") or {}).get(label) or {}
    return {"central": central_issues(state), "grading": [x for x in [_plain(rec.get("issue"))] if x],
            "map": [_plain(x) for x in ((state or {}).get("analysis") or {}).get(MAP_ISSUES_KEY) or [] if _plain(x)],
            "chosen": chosen_parts(state)}


def issue_text(parts: Dict[str, Any]) -> str:
    """The issue as the call and the writer read it: the grading issue, the central issue, the lawyer's words, then
    the map's keywords; ISSUE_CHARS at most."""
    items = list(dict.fromkeys(parts.get("grading", []) + parts.get("central", []) + parts.get("chosen", [])
                               + parts.get("map", [])))
    return "; ".join(items)[:ISSUE_CHARS].rstrip(" ;")


def query_text(parts: Dict[str, Any]) -> str:
    """The full-text query: the content words of every part (the words of three letters or fewer, rulings' stop
    words and Lucene's special characters out), each once, QUERY_WORDS at most."""
    from .rulings import _STOP
    words: List[str] = []
    for part in parts.get("central", []) + parts.get("grading", []) + parts.get("chosen", []) + parts.get("map", []):
        for w in _WORD_RE.findall(_LUCENE_RE.sub(" ", str(part))):
            w = w.lower()
            if w not in _STOP and w not in words:
                words.append(w)
    return " ".join(words[:QUERY_WORDS])


def default_search(query: str, fetch: int) -> List[Dict[str, Any]]:
    """The index read (read-only session)."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(QUERY, q=query, fetch=fetch).data()


def inadmissible_only(p: Optional[Dict[str, Any]], text: str) -> bool:
    """An order that only declares inadmissibility: a demoted ruling (Sez. 7, an ordinanza: rulings.demoted) whose
    text declares the appeal inadmissible."""
    from .rulings import demoted
    return demoted(p) and bool(_INADMISSIBLE_RE.search(text or ""))


def candidates(rows: Sequence[Dict[str, Any]], exclude: Sequence[str], label: str, n: int
               ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The index's rows collapsed to their ruling (its best section, by score), the excluded rulings and those whose
    estremi do not parse left out, ranked: an inadmissibility-only order last, then by score; the first n, each with its
    sentences numbered. (candidates, counts {sections, rulings, excluded, unparsed, inadmissible_last, no_sentence})."""
    from . import rulings
    counts = {"sections": len(rows or []), "rulings": 0, "excluded": 0, "unparsed": 0, "inadmissible_last": 0,
              "no_sentence": 0}
    by: Dict[str, Dict[str, Any]] = {}
    for r in rows or []:
        rid = str(r.get("ruling") or "")
        if rid and rid not in by:
            by[rid] = r
    counts["rulings"] = len(by)
    skip = {str(x) for x in exclude}
    ranked = []
    for rid, r in by.items():
        if rid in skip:
            counts["excluded"] += 1
            continue
        p = rulings.parse_estremi(str(r.get("file_name") or ""))
        if p is None:
            counts["unparsed"] += 1
            continue
        text = str(r.get("plain_text") or "")
        last = inadmissible_only(p, text)
        counts["inadmissible_last"] += last
        try:
            score = float(r.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        ranked.append((last, -score, rid, r, p, text))
    ranked.sort(key=lambda x: x[:3])
    out = []
    for last, neg, rid, r, p, text in ranked:
        if len(out) >= n:
            break
        numbered = rulings.numbered_sentences(text, label, None, sentences_n())
        if not numbered:
            counts["no_sentence"] += 1
            continue
        when = rulings.dated(r, p, text)
        out.append({"id": rid, "article": label, "estremi": rulings.render_estremi(p, when), "su": rulings.sezioni_unite(p),
                    "date": when, "section": str(r.get("section") or ""), "score": -neg, "inadmissible_only": last,
                    "numbered": numbered})
    return out, counts


def message(label: str, rubrica: str, issue: str, cands: Sequence[Dict[str, Any]]) -> str:
    parts = [OUTCOME_TEMPLATE.format(label=label, rubrica=f" — {rubrica}" if rubrica else "", issue=issue)]
    for k, c in enumerate(cands, 1):
        lines = "\n".join(f"  [P{i}] {s}" for i, s in enumerate(c["numbered"], 1)) or NO_SENTENCE
        parts.append(RULING_TEMPLATE.format(k=k, estremi=c["estremi"], sentences=lines))
    return "\n\n".join(parts)


def default_call(messages: Sequence[Any], max_tokens: int) -> Any:
    from . import defensive_generation as dg
    return dg._chat_json(list(messages), max_tokens=max_tokens, temperature=0)


def _num(value: Any, letter: str) -> int:
    m = _PID_RE.match(str(value or "").strip())
    return int(m.group(2)) if m and m.group(1).upper() == letter else 0


def picks(raw: Any, cands: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(at most PER_OUTCOME picks {candidate, frasi [P numbers], passage: those sentences joined, in their order}, the
    reply's ids that name nothing). A pick naming no valid sentence is no pick."""
    items = (raw or {}).get("pronunce") if isinstance(raw, dict) else raw
    out: List[Dict[str, Any]] = []
    invalid: List[str] = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or len(out) >= PER_OUTCOME:
            continue
        k = _num(it.get("pronuncia"), "D")
        if not 1 <= k <= len(cands) or any(o["candidate"] is cands[k - 1] for o in out):
            invalid.append(str(it.get("pronuncia") or ""))
            continue
        c = cands[k - 1]
        frasi = it.get("frasi") if isinstance(it.get("frasi"), list) else [it.get("frasi")]
        nums = []
        for f in frasi:
            j = _num(f, "P")
            if 1 <= j <= len(c["numbered"]) and j not in nums:
                nums.append(j)
            elif f:
                invalid.append(f"D{k}.{f}")
        nums = sorted(nums)[:FRASI_MAX]
        if nums:
            out.append({"candidate": c, "frasi": [f"P{j}" for j in nums],
                        "passage": " ".join(c["numbered"][j - 1] for j in nums)})
    return out, invalid


def kept_ids(state: Dict[str, Any], label: str) -> List[str]:
    """The rulings the checked record already keeps for the article (by citation)."""
    rec = (state or {}).get("rulings_record") or {}
    return [str(r.get("id")) for r in rec.get("kept") or [] if r.get("id") and _key(str(r.get("article"))) ==
            _key(label)]


def entry(pick: Dict[str, Any], label: str, issue: str) -> Dict[str, Any]:
    """A kept-entry as rulings.build writes them, with its channel and the issue it was found on."""
    c = pick["candidate"]
    return {"id": c["id"], "article": label, "estremi": c["estremi"], "su": c["su"], "element_id": "",
            "passage": pick["passage"], "verso": "", "pertinenza": None, "in_map": False,
            "date": c["date"].isoformat() if c.get("date") else None, "element": "", "channel": CHANNEL,
            "issue": issue, "frasi_pronuncia": pick["frasi"]}


def attach(state: Dict[str, Any], verified: Optional[Dict[str, Any]], case: str = "",
           search: Optional[Callable] = None, call: Optional[Callable] = None,
           check_call: Optional[Callable] = None) -> Optional[Dict[str, Any]]:
    """Part 1: per outcome article, the index searched on its issue, one call picking at most PER_OUTCOME passages,
    then one check against the case for them all; the kept ones joined to state «rulings_record» with channel
    «issue». Logged «rulings_by_issue» {outcomes [...], check {...}, calls, s}; kept in state STATE_KEY. Nothing with
    the switch off, RULINGS_RECORD off or no rulings check run."""
    from . import rulings
    if not enabled() or not rulings.enabled() or state.get("rulings_check") is None:
        return None
    from langchain_core.messages import HumanMessage, SystemMessage
    t0 = time.time()
    log: Dict[str, Any] = {"outcomes": [], "calls": 0, "searches": 0, "s": 0.0, "chosen_path": bool(chosen_parts(state))}
    pending: List[Dict[str, Any]] = []
    records = state.get("records") or {}
    for label in outcome_labels(state, verified):
        parts = issue_parts(state, label)
        issue, query = issue_text(parts), query_text(parts)
        one: Dict[str, Any] = {"article": label, "issue": issue, "query": query, "parts": parts}
        log["outcomes"].append(one)
        if not query:
            one["why"] = "nessuna questione"
            continue
        t1 = time.time()
        try:
            rows = (search or default_search)(query, FETCH_SECTIONS)
            log["searches"] += 1
        except Exception as exc:        # noqa: BLE001 -- no index: no rulings on the issue
            one.update(why="ricerca fallita", error=f"{type(exc).__name__}: {exc}"[:200])
            continue
        one["search_s"] = round(time.time() - t1, 2)
        cands, counts = candidates(rows, kept_ids(state, label), label, candidates_n())
        one["found"] = counts
        one["sent"] = [{"estremi": c["estremi"], "id": c["id"], "sentences": len(c["numbered"]),
                        "inadmissible_only": c["inadmissible_only"]} for c in cands]
        if not cands:
            one["why"] = "nessuna pronuncia"
            continue
        rubrica = _plain((records.get(label) or {}).get("rubrica"))
        human = message(label, rubrica, issue, cands)
        one["tokens_in"] = rulings._tokens(len(SYSTEM) + len(human))
        t1 = time.time()
        log["calls"] += 1
        try:
            raw = (call or default_call)([SystemMessage(content=SYSTEM), HumanMessage(content=human)], CALL_TOKENS)
        except Exception as exc:        # noqa: BLE001 -- no call: no rulings on the issue
            one.update(why="chiamata fallita", error=f"{type(exc).__name__}: {exc}"[:200],
                       call_s=round(time.time() - t1, 2))
            continue
        one["call_s"] = round(time.time() - t1, 2)
        got, invalid = picks(raw, cands)
        one["picked"] = [{"estremi": p["candidate"]["estremi"], "frasi": p["frasi"]} for p in got]
        if invalid:
            one["invalid_ids"] = invalid
        if not got:
            one["why"] = "nessun principio"
        pending += [entry(p, label, issue) for p in got]
    sentences = [(str(x["id"]), str(x.get("text") or "")) for x in state.get("sentences") or []
                 if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]
    checked, clog = rulings.check_against_case({"kept": pending, "landmarks": {}}, sentences, check_call)
    log["calls"] += int(clog.get("calls") or 0)
    log["check"] = {k: clog.get(k) for k in ("kept", "dropped", "calls", "s", "error")}
    kept = checked.get("kept") or []
    record = state.get("rulings_record")
    if isinstance(record, dict) and kept:
        record["kept"] = list(record.get("kept") or []) + kept
        record["checked"] = True
    for one in log["outcomes"]:
        one["to_writer"] = [r["estremi"] for r in kept if r["article"] == one["article"]]
    log["s"] = round(time.time() - t0, 2)
    state[STATE_KEY] = log
    _log(EVENT, log)
    issue_funnel(state, log)
    return log


# --- part 4: each article's funnel, by channel ------------------------------------------------------------------------

def record_funnel(state: Dict[str, Any], record: Optional[Dict[str, Any]], check: Dict[str, Any]) -> None:
    """The build's per-article funnel (its log «by_article») with the check's counts per article (after_check,
    check_dropped by why) added to state FUNNEL_KEY, channel «article». RULINGS_LOG_WHOLE off: nothing."""
    from . import rulings
    if not rulings.log_whole():
        return
    f = state.setdefault(FUNNEL_KEY, {})
    for label, a in (((record or {}).get("log") or {}).get("by_article") or {}).items():
        mine = {**a, "after_check": sum(1 for x in check.get("kept") or [] if x.get("article") == label
                                         and x.get("kind") == "ruling"), "check_dropped": {}}
        for d in check.get("dropped") or []:
            if d.get("article") == label and d.get("kind") == "ruling":
                why = str(d.get("why") or "")
                mine["check_dropped"][why] = mine["check_dropped"].get(why, 0) + 1
        f.setdefault(str(label), {})[rulings.CHANNEL_ARTICLE] = mine


def issue_funnel(state: Dict[str, Any], log: Dict[str, Any]) -> None:
    """The issue channel's per-article counts in state FUNNEL_KEY: sections, rulings, sent, picked, after_check."""
    from . import rulings
    if not rulings.log_whole():
        return
    f = state.setdefault(FUNNEL_KEY, {})
    kept = (log.get("check") or {}).get("kept") or []
    for one in log.get("outcomes") or []:
        label = one["article"]
        found = one.get("found") or {}
        f.setdefault(str(label), {})[CHANNEL] = {
            "query": one.get("query"), "sections": found.get("sections", 0), "rulings": found.get("rulings", 0),
            "excluded_kept": found.get("excluded", 0), "inadmissible_last": found.get("inadmissible_last", 0),
            "sent": len(one.get("sent") or []), "picked": len(one.get("picked") or []),
            "after_check": sum(1 for x in kept if x.get("article") == label), "why": one.get("why", "")}


def log_funnel(state: Dict[str, Any], texts: Sequence[Dict[str, Any]]) -> None:
    """Once per answer, after the writer's message is built: state FUNNEL_KEY with, per article, the passages that
    reached the writer by channel (to_writer {article, line, rule, issue}); logged «rulings_by_article».
    RULINGS_LOG_WHOLE off: nothing."""
    from . import rulings
    if not rulings.log_whole():
        return
    f = state.setdefault(FUNNEL_KEY, {})
    for t in texts or []:
        if not t.get("text"):
            continue
        ps = t.get("passages") or []
        to = {"article": sum(1 for p in ps if not p.get("norma") and not p.get("line") and not p.get("issue")),
              "line": sum(1 for p in ps if p.get("line")), "rule": sum(1 for p in ps if p.get("norma")),
              "issue": sum(1 for p in ps if p.get("issue"))}
        if any(to.values()) or str(t.get("label")) in f:
            f.setdefault(str(t.get("label")), {})["to_writer"] = to
    _log(FUNNEL_EVENT, {"articles": f})
