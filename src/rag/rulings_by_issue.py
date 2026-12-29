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

# 79.19.40.78 (part 1): candidates by meaning -- the similarity map's search run on the issue (vector and full-text,
# MEANING_K rulings each), the words' full-text hits (QUERY) and the map's own similar rulings (MAP_SIMS_KEY, their
# similarity as the map scored it), collapsed per ruling; POOL_READ of them read on their sections
MAP_SIMS_KEY = "similar_rulings_sims"   # the analysis's: {ruling: its similarity to the case}, the map's
MEANING_K = 20
POOL_READ = 10
# 79.19.40.78 (part 2): each candidate read on its two best sections, the reasoning in law first when marked
SECTIONS_PER_RULING = 2
LAW, FACT = "diritto", "fatto"
HEAD_AT = 120                   # a facts heading is read in the section's first characters only
LAW_HEAD_RE = re.compile(r"\b(?:CONSIDERATO\s+IN\s+DIRITTO|MOTIVI\s+DELLA\s+DECISIONE|RAGIONI\s+DELLA\s+DECISIONE|"
                         r"IN\s+DIRITTO|Considerato\s+in\s+diritto|Motivi\s+della\s+decisione|"
                         r"Ragioni\s+della\s+decisione)\b")
FACT_HEAD_RE = re.compile(r"\b(?:RITENUTO\s+IN\s+FATTO|SVOLGIMENTO\s+DEL\s+PROCESSO|FATTI\s+DI\s+CAUSA|IN\s+FATTO|"
                          r"Ritenuto\s+in\s+fatto|Svolgimento\s+del\s+processo|Fatti\s+di\s+causa)\b")
# 79.19.40.78 (part 5): the appeal declared inadmissible; a principle of law named as such
_DECLARES_RE = re.compile(r"\bdichiar\w*\s+(?:l['’]\s*)?inammissibil|\binammissibil\w*\s+(?:il|del|i|dei)\s+ricors|"
                          r"\bricors\w*\s+(?:è|e'|sono|va|vanno)\s+(?:\w+\s+){0,2}inammissibil", re.I)
_PRINCIPLE_NAMED_RE = re.compile(r"\bprincipi[oi]\s+di\s+diritto\b", re.I)
SECTIONS_QUERY = ("UNWIND $ids AS id MATCH (d:Document {id: id})-[:CONTAINS]->(s:Section) "
                  "WHERE d.document_type = 'interpretation' "
                  "RETURN d.id AS ruling, d.file_name AS file_name, d.name AS name, "
                  "toString(d.date_enacted) AS date_enacted, s.id AS section, s.name AS section_name, "
                  "s.titolo_articolo AS heading, s.plain_text AS plain_text ORDER BY ruling, section")

QUERY = ("CALL db.index.fulltext.queryNodes('section_fulltext', $q, {limit: $fetch}) YIELD node, score "
         "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'interpretation' "
         "RETURN d.id AS ruling, d.file_name AS file_name, d.name AS name, toString(d.date_enacted) AS date_enacted, "
         "node.id AS section, node.plain_text AS plain_text, score ORDER BY score DESC, ruling, section LIMIT $fetch")

# 79.19.40.80 (7, RULINGS_QUERY_PER_ARTICLE, default off): the searches of each outcome article (the map's search by
# meaning and the words' full-text) run on that article's own query -- its rubrica plus the frame's issues that mention
# it (a central issue or the frame's institute sharing a content stem with the rubrica, of the article's code when the
# issue names one); the issue the call reads, the caps and the worker limit unchanged. Logged rulings_issue_query.
PER_ARTICLE_FLAG = "RULINGS_QUERY_PER_ARTICLE"
QUERY_EVENT = "rulings_issue_query"
# 79.19.40.80 (8, RULINGS_PASSAGE_CHARS, a setting): the cap of an issue passage as the writer reads it -- unset:
# rulings.principio as before (PRINCIPIO_CHARS, cut at a word); set: that many characters, cut at a sentence end when
# one falls inside the cap, else at a word
PASSAGE_CHARS_SETTING = "RULINGS_PASSAGE_CHARS"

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
    """The words' index read (read-only session): rows {ruling, …, score}."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(QUERY, q=query, fetch=fetch).data()


def default_meaning(text: str, k: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """79.19.40.78 (part 1): the similarity map's own search (vote_pool._similar_rulings: the vector index of ruling
    sections on the text's embedding, and the full-text index on the text), run on the issue, no article named --
    (vector rows, full-text rows), each {doc_id, score}, k rulings each."""
    import neo4j
    from . import vote_pool
    from .defensive_generation import _CASE_POOL_VECTOR_INDEX
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        vector, fulltext = vote_pool._similar_rulings(session, text, _CASE_POOL_VECTOR_INDEX, k)
    return list(vector), list(fulltext)


def default_sections(ids: Sequence[str]) -> List[Dict[str, Any]]:
    """79.19.40.78 (part 2): every section of the rulings named, with the ruling's metadata."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(SECTIONS_QUERY, ids=list(ids)).data()


def _normalised(rows: Sequence[Dict[str, Any]], id_key: str) -> Dict[str, float]:
    """{ruling: its best score / the channel's best} -- each channel 0..1, as vote_pool.ruling_sims scales them."""
    best: Dict[str, float] = {}
    for r in rows or []:
        rid = str(r.get(id_key) or "")
        try:
            s = float(r.get("score") or 0)
        except (TypeError, ValueError):
            s = 0.0
        if rid and s > best.get(rid, 0.0):
            best[rid] = s
    top = max(best.values(), default=0.0)
    return {k: v / top for k, v in best.items()} if top > 0 else {}


def merge_channels(channels: Dict[str, Dict[str, float]], exclude: Sequence[str]) -> Tuple[List[Dict[str, Any]],
                                                                                             Dict[str, Any]]:
    """79.19.40.78 (part 1): the channels' rulings collapsed per ruling -- its score the best of its channels', its
    channels named --, the excluded ones out, best first (ties by id). (merged, counts {per channel, merged,
    excluded})."""
    skip = {str(x) for x in exclude}
    by: Dict[str, Dict[str, Any]] = {}
    for name, scores in channels.items():
        for rid, s in scores.items():
            e = by.setdefault(rid, {"id": rid, "score": 0.0, "channels": []})
            e["score"] = max(e["score"], s)
            e["channels"].append(name)
    counts: Dict[str, Any] = {name: len(v) for name, v in channels.items()}
    counts["excluded"] = sum(1 for rid in by if rid in skip)
    merged = sorted((e for rid, e in by.items() if rid not in skip), key=lambda e: (-e["score"], e["id"]))
    counts["merged"] = len(merged)
    return merged, counts


def _stems(text: str) -> set:
    from .rulings import _STOP
    return {w.lower()[:6] for w in _WORD_RE.findall(text or "") if w.lower() not in _STOP}


def section_part(section: Dict[str, Any]) -> Tuple[str, str]:
    """79.19.40.78 (part 2): (the part of a section to read, its mark): «diritto» -- its name or heading names the
    reasoning in law, or its text holds the law heading (then only what follows the heading); «fatto» -- it names the
    facts and not the law; «» -- neither. The marks are the headings' own words (LAW_HEAD_RE, FACT_HEAD_RE)."""
    text = str(section.get("plain_text") or "")
    head = f"{section.get('section_name') or ''} {section.get('heading') or ''}"
    if LAW_HEAD_RE.search(head):
        return text, LAW
    m = LAW_HEAD_RE.search(text)
    if m:
        return text[m.end():].lstrip(" .:-–—\n"), LAW
    if FACT_HEAD_RE.search(head) or FACT_HEAD_RE.search(text[:HEAD_AT]):
        return text, FACT
    return text, ""


def states_principle(text: str) -> bool:
    """79.19.40.78 (part 5): a sentence of the text states a rule of law -- the rulings' rule patterns with no
    procedural marker (rulings.quotable, no element), or «principio di diritto» named."""
    from . import rulings
    if _PRINCIPLE_NAMED_RE.search(text or ""):
        return True
    return any(rulings.quotable(s) and not _INADMISSIBLE_RE.search(s) for s in rulings.sentences(text or ""))


def inadmissible_only(parts: Sequence[Tuple[str, str]]) -> bool:
    """79.19.40.78 (part 5): ranked last as «only declares inadmissibility» -- the ruling declares the appeal
    inadmissible (_DECLARES_RE) and none of its sections states a principle in law (states_principle; a section marked
    «fatto» never counts). (.77: any Sez. 7 or ordinanza that says «inammissibil…».)"""
    if not any(_DECLARES_RE.search(t) for t, _ in parts):
        return False
    return not any(states_principle(t) for t, mark in parts if mark != FACT)


def best_sections(parts: Sequence[Tuple[str, str]], words: set) -> List[Tuple[str, str]]:
    """79.19.40.78 (part 2): the two sections that best match the issue's words (shared stems), a section marked
    «diritto» before an unmarked one, a «fatto» one last."""
    order = {LAW: 0, "": 1, FACT: 2}
    scored = sorted(((order[mark], -len(_stems(t) & words), i, t, mark) for i, (t, mark) in enumerate(parts)
                     if t.strip()))
    return [(t, mark) for *_, t, mark in scored[:SECTIONS_PER_RULING]]


def shared_sentences(chosen: Sequence[Tuple[str, str]], label: str, cap: int) -> List[str]:
    """79.19.40.78 (part 2): the sentences of the two sections, the cap shared -- each section half, the half one
    leaves unused taken by the other; the first section's sentences first."""
    from . import rulings
    lists = [rulings.numbered_sentences(t, label, None, cap) for t, _ in chosen]
    if len(lists) < 2:
        return (lists[0] if lists else [])[:cap]
    half = cap // 2
    a = min(len(lists[0]), max(half, cap - len(lists[1])))
    b = min(len(lists[1]), cap - a)
    return lists[0][:a] + lists[1][:b]


def candidates(merged: Sequence[Dict[str, Any]], section_rows: Sequence[Dict[str, Any]], label: str, n: int,
               words: set) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.78 (parts 2, 5): the merged rulings read on their sections -- the unparsed and those with no section
    out --, ranked: an inadmissibility-only ruling last (inadmissible_only), then by the merged score; the first n,
    each with its two best sections' sentences (best_sections, shared_sentences). (candidates, counts)."""
    from . import rulings
    counts = {"read": 0, "unparsed": 0, "no_section": 0, "inadmissible_last": 0, "no_sentence": 0,
              "law_marked": 0}
    sections: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for r in section_rows or []:
        rid = str(r.get("ruling") or "")
        if rid:
            sections.setdefault(rid, []).append(r)
            meta.setdefault(rid, r)
    ranked = []
    for e in merged:
        rid = e["id"]
        if rid not in sections:
            counts["no_section"] += 1
            continue
        counts["read"] += 1
        p = rulings.parse_estremi(str(meta[rid].get("file_name") or ""))
        if p is None:
            counts["unparsed"] += 1
            continue
        parts = [section_part(s) for s in sorted(sections[rid], key=lambda s: str(s.get("section") or ""))]
        last = inadmissible_only(parts)
        counts["inadmissible_last"] += last
        counts["law_marked"] += any(mark == LAW for _, mark in parts)
        ranked.append((last, -e["score"], rid, e, p, parts))
    ranked.sort(key=lambda x: x[:3])
    out = []
    for last, neg, rid, e, p, parts in ranked:
        if len(out) >= n:
            break
        chosen = best_sections(parts, words)
        numbered = shared_sentences(chosen, label, sentences_n())
        if not numbered:
            counts["no_sentence"] += 1
            continue
        whole = " ".join(t for t, _ in parts)
        when = rulings.dated(meta[rid], p, whole)
        out.append({"id": rid, "article": label, "estremi": rulings.render_estremi(p, when),
                    "su": rulings.sezioni_unite(p), "date": when, "score": -neg, "channels": e["channels"],
                    "inadmissible_only": last, "marks": [mark for _, mark in chosen], "numbered": numbered})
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


def workers(n: int) -> int:
    """79.19.40.78 (part 3): the outcomes' jobs at once -- the fit check's limit (applicability's «concurrency», 4;
    one under SEQUENTIAL_JUDGES: deterministic_calls.workers), never more than the jobs."""
    from . import applicability, deterministic_calls
    try:
        limit = int(applicability.config().get("concurrency") or 4)
    except Exception:           # noqa: BLE001
        limit = 4
    return deterministic_calls.workers(max(1, min(limit, n)))


def per_article() -> bool:
    from . import feature_flags
    return feature_flags.enabled(PER_ARTICLE_FLAG)


def article_query(state: Dict[str, Any], label: str) -> Dict[str, Any]:
    """79.19.40.80 (7): {rubrica, issues, text} -- the article's rubrica and the frame's issues that mention it."""
    rec = ((state or {}).get("records") or {}).get(label) or {}
    rubrica = _plain(rec.get("rubrica"))
    code = str(_key(label)[1] or "").lower() if _key(label) else ""
    stems = _stems(rubrica)
    issues: List[str] = []
    frame = ((state or {}).get("analysis") or {}).get("frame") or {}
    found = [(c.get("nome"), c.get("codice")) if isinstance(c, dict) else (c, "")
             for c in frame.get("central_issue_candidates") or []]
    try:
        from . import case_frame
        held = case_frame.held(state)
        ist = (case_frame._frame(held) if held else {}).get("istituto")
        found.append((ist.get("testo") if isinstance(ist, dict) else ist, ""))
    except Exception:           # noqa: BLE001 -- no frame: the central issues
        logger.debug("rulings_by_issue: no frame institute", exc_info=True)
    for name, codice in found:
        text = _plain(name)
        codice = " ".join(str(codice or "").lower().split())
        if not text or (codice and code and codice != code) or not (stems & _stems(text)):
            continue
        if text not in issues:
            issues.append(text)
    words = "; ".join([x for x in [rubrica] if x] + issues)
    return {"rubrica": rubrica, "issues": issues, "text": words[:ISSUE_CHARS * 2].rstrip(" ;")}


def passage_chars() -> Optional[int]:
    """79.19.40.80 (8): RULINGS_PASSAGE_CHARS, None unset (not a number, or below 1: None, as unset)."""
    raw = str(os.getenv(PASSAGE_CHARS_SETTING) or "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


_SENTENCE_END_RE = re.compile(r"[.!?…][»\"”)]*(?=\s+[A-ZÀ-Ý«(\"]|\s*$)")


def passage_text(text: str) -> str:
    """79.19.40.80 (8): an issue passage as the writer reads it -- unset: rulings.principio; set: at most that many
    characters, cut after the last sentence end inside the cap (a «.» of an abbreviation is not one: the next word must
    open with a capital), else at a word with «…»."""
    from .rulings import principio
    cap = passage_chars()
    if cap is None:
        return principio(text)
    t = " ".join(str(text or "").split())
    if len(t) <= cap:
        return t
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(t) if m.end() <= cap]
    if ends and ends[-1] >= cap // 3:
        return t[:ends[-1]].rstrip()
    return principio(t, cap)


def outcome_job(state: Dict[str, Any], label: str, case: str, search: Callable, meaning: Callable,
                read_sections: Callable, call: Callable) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """79.19.40.78 (parts 1-3): one outcome article's search and pick call -- (its log entry, its picks as entries).
    Its candidates: the map's search on the issue (meaning: vector and full-text; with no issue, on the case text),
    the words' full-text hits (search) and the map's own similar rulings, merged per ruling; the POOL_READ best read
    on their sections (read_sections); then candidates, the call (message, picks)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import rulings
    records = state.get("records") or {}
    parts = issue_parts(state, label)
    issue, query = issue_text(parts), query_text(parts)
    one: Dict[str, Any] = {"article": label, "issue": issue, "query": query, "parts": parts}
    meaning_text = issue or _plain(case)[:ISSUE_CHARS * 4]
    if per_article():                   # 79.19.40.80 (7): this article's own query for both searches
        aq = article_query(state, label)
        one["article_query"] = aq
        _log(QUERY_EVENT, {"article": label, "query": aq["text"], "issues": aq["issues"]})
        if aq["text"]:
            meaning_text, query = aq["text"], query_text({"central": [aq["text"]]})
            one["query"] = query
    if not meaning_text and not query:
        one["why"] = "nessuna questione"
        return one, []
    t1 = time.time()
    channels: Dict[str, Dict[str, float]] = {}
    errors = []
    if meaning_text:
        one["meaning_on"] = "articolo" if one.get("article_query", {}).get("text") else \
            "questione" if issue else "caso"
        try:
            vector, fulltext = meaning(meaning_text, MEANING_K)
            channels["vector"] = _normalised(vector, "doc_id")
            channels["map_fulltext"] = _normalised(fulltext, "doc_id")
        except Exception as exc:        # noqa: BLE001 -- the other channels stand
            errors.append(f"meaning: {type(exc).__name__}: {exc}"[:200])
    if query:
        try:
            channels["words"] = _normalised(search(query, FETCH_SECTIONS), "ruling")
        except Exception as exc:        # noqa: BLE001
            errors.append(f"words: {type(exc).__name__}: {exc}"[:200])
    sims = ((state.get("analysis") or {}).get(MAP_SIMS_KEY) or {})
    if isinstance(sims, dict) and sims:
        channels["map"] = {str(k): float(v) for k, v in sims.items() if isinstance(v, (int, float)) and v > 0}
    if errors:
        one["error"] = "; ".join(errors)
    merged, mcounts = merge_channels(channels, kept_ids(state, label))
    one["merged"] = mcounts
    pool = merged[:POOL_READ]
    if not pool:
        one.update(why="ricerca fallita" if errors and not any(channels.values()) else "nessuna pronuncia",
                   search_s=round(time.time() - t1, 2))
        return one, []
    try:
        rows = read_sections([e["id"] for e in pool])
    except Exception as exc:            # noqa: BLE001
        one.update(why="lettura fallita", error=f"{type(exc).__name__}: {exc}"[:200],
                   search_s=round(time.time() - t1, 2))
        return one, []
    one["search_s"] = round(time.time() - t1, 2)
    cands, counts = candidates(pool, rows, label, candidates_n(), _stems(" ".join([issue, query])))
    one["found"] = {**mcounts, **counts}
    one["sent"] = [{"estremi": c["estremi"], "id": c["id"], "sentences": len(c["numbered"]), "channels": c["channels"],
                    "marks": c["marks"], "inadmissible_only": c["inadmissible_only"]} for c in cands]
    if not cands:
        one["why"] = "nessuna pronuncia"
        return one, []
    rubrica = _plain((records.get(label) or {}).get("rubrica"))
    human = message(label, rubrica, issue or meaning_text[:ISSUE_CHARS], cands)
    one["tokens_in"] = rulings._tokens(len(SYSTEM) + len(human))
    t1 = time.time()
    one["calls"] = 1
    try:
        raw = call([SystemMessage(content=SYSTEM), HumanMessage(content=human)], CALL_TOKENS)
    except Exception as exc:            # noqa: BLE001 -- no call: no rulings on the issue
        one.update(why="chiamata fallita", error=f"{type(exc).__name__}: {exc}"[:200], call_s=round(time.time() - t1, 2))
        return one, []
    one["call_s"] = round(time.time() - t1, 2)
    got, invalid = picks(raw, cands)
    one["picked"] = [{"estremi": p["candidate"]["estremi"], "frasi": p["frasi"]} for p in got]
    if invalid:
        one["invalid_ids"] = invalid
    if not got:
        one["why"] = "nessun principio"
    return one, [entry(p, label, issue) for p in got]


def attach(state: Dict[str, Any], verified: Optional[Dict[str, Any]], case: str = "",
           search: Optional[Callable] = None, call: Optional[Callable] = None,
           check_call: Optional[Callable] = None, meaning: Optional[Callable] = None,
           read_sections: Optional[Callable] = None) -> Optional[Dict[str, Any]]:
    """Part 1: per outcome article its job (outcome_job: the search by meaning and by words, the sections read, one
    call picking at most PER_OUTCOME passages), the jobs run `workers` at once (79.19.40.78, part 3); then one check
    against the case for them all; the kept ones joined to state «rulings_record» with channel «issue». Logged
    «rulings_by_issue» {outcomes [...], check {...}, calls, searches, workers, s}; kept in state STATE_KEY. Nothing
    with the switch off, RULINGS_RECORD off or no rulings check run."""
    from concurrent.futures import ThreadPoolExecutor
    from . import rulings
    if not enabled() or not rulings.enabled() or state.get("rulings_check") is None:
        return None
    t0 = time.time()
    labels = outcome_labels(state, verified)
    n = workers(len(labels)) if labels else 1
    log: Dict[str, Any] = {"outcomes": [], "calls": 0, "searches": 0, "s": 0.0, "workers": n,
                           "chosen_path": bool(chosen_parts(state))}
    jobs = [lambda label=label: outcome_job(state, label, case, search or default_search, meaning or default_meaning,
                                            read_sections or default_sections, call or default_call)
            for label in labels]
    results: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="rulings_by_issue") as pool:
            futures = [pool.submit(j) for j in jobs]
            for label, f in zip(labels, futures):
                try:
                    results.append(f.result())
                except Exception as exc:        # noqa: BLE001 -- one outcome's failure is its own
                    results.append(({"article": label, "why": "errore",
                                     "error": f"{type(exc).__name__}: {exc}"[:200]}, []))
    pending: List[Dict[str, Any]] = []
    for one, got in results:
        log["outcomes"].append(one)
        log["calls"] += int(one.get("calls") or 0)
        log["searches"] += int("search_s" in one)
        pending += got
    log["jobs_s"] = round(time.time() - t0, 2)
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
            "query": one.get("query"), "by_channel": {k: found.get(k, 0) for k in ("vector", "map_fulltext", "words",
                                                                                  "map") if k in found},
            "merged": found.get("merged", 0), "read": found.get("read", 0), "excluded_kept": found.get("excluded", 0),
            "inadmissible_last": found.get("inadmissible_last", 0), "law_marked": found.get("law_marked", 0),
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


# --- part 4 of 79.19.40.78: a passage «sulla questione» supplied and not used ---------------------------------------

UNUSED_EVENT = "rulings_issue_unused"


def supplied(texts: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """{article: [{estremi, text}]} of the passages «sulla questione» in the writer's message ({} with none)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for t in texts or []:
        if not t.get("text"):
            continue
        for p in t.get("passages") or []:
            if p.get("issue") and p.get("estremi"):
                out.setdefault(str(t.get("label")), []).append({"estremi": p["estremi"], "text": p.get("text") or ""})
    return out


def log_unused(state: Dict[str, Any], checked: Dict[str, Any], given: Dict[str, List[Dict[str, Any]]]) -> None:
    """After the writer's single re-ask: the passages «sulla questione» supplied, those its first draft left out, those
    still left out (the text as it is) -- logged «rulings_issue_unused» and kept in state STATE_KEY. Nothing with
    none supplied."""
    if not given:
        return
    rec = {"supplied": sum(len(v) for v in given.values()), "unused_first": list(checked.get("issue_unused_first")
                                                                                 or checked.get("issue_unused") or []),
           "unused": list(checked.get("issue_unused") or []), "reasked": bool(checked.get("reasked"))}
    if isinstance(state.get(STATE_KEY), dict):
        state[STATE_KEY]["unused"] = rec
    _log(UNUSED_EVENT, rec)

