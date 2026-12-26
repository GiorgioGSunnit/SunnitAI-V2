"""79.19.40.39 (Part 1): search finds, the fit check decides, the writer uses what the fit check approved.

Every behaviour below has its own switch, default off (GENERAL_PART_GATE default true: the gate as today); all off,
nothing here changes what runs. The writer's path only (OPINION_WRITER): the fit there is the writer's second judge.

1a GENERAL_PART_GATE (default true). False: the general-part gate (cenni.general_part_gate) cuts nothing; the articles
   it would have cut go on to the grading like any other, and their fit is asked last (1f). What else read the gate's
   output: nothing in src/ (state["general_part_gate"] is copied into the state and read by two measure scripts,
   scripts/retrieval_recall.py and scripts/diagnose_long.py); ARTICLE_TRACE sees the cut through gate_of only. The gate's
   «kept_as_records» (an accused's evidenced set) only kept rows -- with the gate off every row is kept. The log line
   stays: general_part_gate {dropped: [], off: true, not_cut: [...]}.
1b FIT_GRADE2. No article graded 2 or 3 is withheld for want of a road: a grade-2 record with no road is handed over on
   the fit's «sì» or «dipende»; every graded 2 or 3 article the fit has not judged is judged after the line step. What
   stays in grade2_withheld names its why (grade2_withheld_why).
1c FIT_SAME_UNIT (FIT_SAME_UNIT_K, 4). The main line's article: the headings of its smallest structural unit (Sezione,
   else Capo; the graph's Unit -[:HAS_ARTICLE]-> Section), one call by numbers (json object, SAME_UNIT_SYSTEM): which
   could exclude, reduce or extinguish the liability or the claim on these facts; at most K chosen, judged by the fit
   whatever their grade. One rule for every text; a text with no unit: nothing found, logged. Logged same_unit.
1d NAME_STEP_BY_MEANING (NAME_STEP_K, 3). An institute of the first reading whose word match kept nothing, or kept only
   articles that were then refused (graded below 2, cut, dead, or judged «no»): its top K articles by meaning (the
   primary vector index; the query its name and the case sentence it was read from; only the codes and the texts the
   first reading searched) -- judged by the fit, never delivered without a verdict. Logged name_step per institute
   {name, by: word|meaning|none, candidates, verdicts}.
1e WRITER_APPROVED (WRITER_APPROVED_CAP 15, WRITER_MUST_ADDRESS 8). The writer is handed the line articles, then the
   articles with a «sì», then those with a «dipende» (inside each, the existing rank); at most CAP beyond the line, cut
   from the end (logged); the not-judged-by-design material as today (the procedure the fit does not judge, the
   contract type, the limiting articles, the distinction notes). The first MUST «sì» articles in that order: the
   opinion argues each or sets it aside in one sentence with its reason; writer_coverage gains {must_address, argued,
   set_aside, ignored}; one repair call for the ignored ones.
1f FIT_MAX_VERDICTS (60). With any of 1a-1d on, the fit is fed in this order and stops at the bound: the line
   candidates and records as today; (procedural articles not judged, as today); 1c; grade 3; grade 2; 1d; the general
   part. Logged fit_budget {limit, judged, left_out [article, source], seconds}. Nothing left out is delivered.
1g No silent loss (no switch: a log line). Every article that entered the pool and did not reach the fit check leaves
   one line «article_fate» {article, step, why}.

Every printed line and instruction below is a draft («bozza», docs/copy_review.md).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

GENERAL_PART_GATE_FLAG = "GENERAL_PART_GATE"
FIT_GRADE_FLAG = "FIT_GRADE2"
SAME_UNIT_FLAG = "FIT_SAME_UNIT"
SAME_UNIT_K_SETTING, SAME_UNIT_K_DEFAULT = "FIT_SAME_UNIT_K", 4
NAME_STEP_FLAG = "NAME_STEP_BY_MEANING"
NAME_STEP_K_SETTING, NAME_STEP_K_DEFAULT = "NAME_STEP_K", 3
WRITER_APPROVED_FLAG = "WRITER_APPROVED"
APPROVED_CAP_SETTING, APPROVED_CAP_DEFAULT = "WRITER_APPROVED_CAP", 15
MUST_SETTING, MUST_DEFAULT = "WRITER_MUST_ADDRESS", 8
# 79.19.40.40 (part 3c): the institutes form's own number -- how many approved articles the form must argue or set
# aside; 0 (default): the form written as before 79.19.40.39.1 (no list, no rule, no duty). WRITER_MUST_ADDRESS then
# governs the opinion form only.
MUST_FORM_SETTING, MUST_FORM_DEFAULT = "WRITER_MUST_ADDRESS_FORM", 0
MAX_SETTING, MAX_DEFAULT = "FIT_MAX_VERDICTS", 60
# 79.19.40.45 (part 1, LINE_FROM_APPROVED, default off): the fit fed before the line step for every source that does
# not need the line (before_line); the same unit after it, as today (after_line)
LINE_FROM_APPROVED_FLAG = "LINE_FROM_APPROVED"
# 79.19.40.45 (part 2, CHARGE_GUESS_OPEN, default off): a guessed charge is never fixed; on a penal frame its unit's
# other offences (at most CHARGE_GUESS_K) are judged before the line step (charge_alternatives)
CHARGE_GUESS_FLAG = "CHARGE_GUESS_OPEN"
CHARGE_GUESS_K_SETTING, CHARGE_GUESS_K_DEFAULT = "CHARGE_GUESS_K", 3
PHASE_BEFORE, PHASE_AFTER = "before_line", "after_line"

# the fit's feed, in the order of 1f (the first: today's line candidates and records)
SRC_RECORDS, SRC_SAME_UNIT, SRC_GRADE3, SRC_GRADE2, SRC_NAME, SRC_GENERAL = (
    "record", "stessa_unita", "grado_3", "grado_2", "nome_per_significato", "parte_generale")
SRC_CHARGE_ALT = "alternativa_all_ipotesi"          # 79.19.40.45 (part 2b)
FEED_ORDER = (SRC_SAME_UNIT, SRC_GRADE3, SRC_GRADE2, SRC_NAME, SRC_GENERAL)
BEFORE_ORDER = (SRC_GRADE3, SRC_CHARGE_ALT, SRC_GRADE2, SRC_NAME, SRC_GENERAL)     # 79.19.40.45 (part 1a, 2b)
APPROVED = ("si", "dipende")
APPROVED_STATES = ("verified", "verified_weak")
SAME_UNIT_FORMAT = {"type": "json_object"}

# --- printed lines and instructions («bozza») ------------------------------------------------------------------------
SAME_UNIT_SYSTEM = (
    "Sei un avvocato italiano. Ricevi le frasi del caso numerate (S1, S2, …), l'articolo su cui si fonda la linea "
    "principale e le rubriche degli altri articoli della stessa partizione del testo, numerate (R1, R2, …). Indica "
    "quali di queste rubriche potrebbero escludere, ridurre o estinguere la responsabilità o la pretesa su questi "
    "fatti. Rispondi solo con un oggetto JSON: {\"scelte\": [\"R…\", …]} (al più {k} id; nessuno se nessuna). Non "
    "copiare le rubriche.")
# 79.19.40.45 (part 2b): the guessed charge's unit, read with another question (CHARGE_GUESS_OPEN's own call, the
# same reply format as SAME_UNIT_SYSTEM's)
CHARGE_ALT_SYSTEM = (
    "Sei un avvocato penalista italiano. Ricevi le frasi del caso numerate (S1, S2, …), il reato ipotizzato dalla prima "
    "lettura (nessun addebito è stato formulato) e le rubriche degli altri articoli della stessa partizione del codice, "
    "numerate (R1, R2, …). Indica quali di questi altri reati potrebbero essere la qualificazione giuridica corretta "
    "dei fatti. Rispondi solo con un oggetto JSON: {\"scelte\": [\"R…\", …]} (al più {k} id; nessuno se nessuna). Non "
    "copiare le rubriche.")
CHARGE_ALT_TITLE = "REATO IPOTIZZATO"             # 79.19.40.45 (part 2b): the guess's label in that call's message
MUST_ADDRESS_LEAD = "Articoli da trattare uno per uno"
MUST_ADDRESS_RULE = (
    "\nPer ciascuno degli «Articoli da trattare uno per uno»: argomentalo sul caso, oppure accantonalo in una frase che "
    "ne dice il motivo (ad esempio: «L'art. … non si applica perché …»). Non ometterne nessuno.")
# 79.19.40.39.1 (part 5a): the institutes form's own wording of the duty
MUST_ADDRESS_RULE_FORM = (
    "\nPer ciascuno degli «Articoli da trattare uno per uno»: trattalo come istituto in un suo paragrafo, oppure "
    "accantonalo in una frase che ne dice il motivo (ad esempio: «L'art. … non rileva perché …»). Non ometterne nessuno.")
REPAIR_SYSTEM = (
    "Sei un avvocato italiano. Il parere già scritto non tratta gli articoli elencati. Per ciascuno scrivi una o due "
    "frasi, sul caso e sul testo dell'articolo che ti è dato: o lo argomenti, o lo accantoni dicendone il motivo. Cita "
    "ciascuno con il suo numero e il suo codice. Scrivi solo quelle frasi, una riga per articolo, senza titoli né "
    "premesse.")
REPAIR_HEAD = "Altri articoli considerati"
SET_ASIDE_RE = re.compile(
    r"\bnon\s+(?:si\s+applica\w*|è\s+applicabil\w*|sono\s+applicabil\w*|trova\w*\s+applicazione|rilev\w+|viene\s+in\s+"
    r"rilievo|vengono\s+in\s+rilievo|ricorr\w+|sussist\w+|soccorr\w+|giov\w+|pertinent\w+|riguard\w+|attien\w*|"
    r"interess\w+)\b|\besul\w+\b|\baccanton\w+\b|\binapplicabil\w+\b|\bestrane\w+\b|\bnon\s+è\s+pertinent\w+\b",
    re.IGNORECASE)


def _flag(name: str, default: bool = False) -> bool:
    from . import feature_flags
    return feature_flags.enabled(name, default)


def _int(name: str, default: int, floor: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", name, raw, default)
        return default
    return value if value >= floor else default


def general_part_gate_on() -> bool:
    """1a: GENERAL_PART_GATE, default true (the gate as today)."""
    return _flag(GENERAL_PART_GATE_FLAG, True)


def grade2_on() -> bool:
    return _flag(FIT_GRADE_FLAG)


def same_unit_on() -> bool:
    return _flag(SAME_UNIT_FLAG)


def same_unit_k() -> int:
    return _int(SAME_UNIT_K_SETTING, SAME_UNIT_K_DEFAULT, 1)


def name_step_on() -> bool:
    return _flag(NAME_STEP_FLAG)


def name_step_k() -> int:
    return _int(NAME_STEP_K_SETTING, NAME_STEP_K_DEFAULT, 1)


def approved_on() -> bool:
    return _flag(WRITER_APPROVED_FLAG)


def approved_cap() -> int:
    return _int(APPROVED_CAP_SETTING, APPROVED_CAP_DEFAULT, 0)


def must_address_n() -> int:
    return _int(MUST_SETTING, MUST_DEFAULT, 0)


def must_address_form_n() -> int:
    """79.19.40.40 (part 3c): WRITER_MUST_ADDRESS_FORM."""
    return _int(MUST_FORM_SETTING, MUST_FORM_DEFAULT, 0)


def max_verdicts() -> int:
    return _int(MAX_SETTING, MAX_DEFAULT, 1)


def line_from_approved() -> bool:
    """79.19.40.45 (part 1): LINE_FROM_APPROVED, default off."""
    return _flag(LINE_FROM_APPROVED_FLAG)


def charge_guess_open() -> bool:
    """79.19.40.45 (part 2): CHARGE_GUESS_OPEN, default off."""
    return _flag(CHARGE_GUESS_FLAG)


def charge_guess_k() -> int:
    return _int(CHARGE_GUESS_K_SETTING, CHARGE_GUESS_K_DEFAULT, 1)


def bound_on() -> bool:
    """1f: the bound applies when a feed of 1a-1d is on (all off: the fit as today, unbounded)."""
    return grade2_on() or same_unit_on() or name_step_on() or not general_part_gate_on()


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails a step
        pass


def _flow():
    from . import interactive_flow
    return interactive_flow


def key_of(label: Any) -> Tuple[str, str]:
    f = _flow()
    return f._key(f._parse_label(str(label)))


def label_of(key: Sequence[str]) -> str:
    return _flow()._label(key)


# --- 1f: the bound ------------------------------------------------------------------------------------------------------

def budget(state: Dict[str, Any]) -> Dict[str, Any]:
    """The answer's fit budget (state["fit_budget"]): {limit, judged, left_out [{article, source}], seconds}."""
    got = state.get("fit_budget")
    if not isinstance(got, dict):
        got = {"limit": max_verdicts(), "judged": 0, "left_out": [], "seconds": 0.0}
        state["fit_budget"] = got
    return got


def first_labels(state: Dict[str, Any], labels: Sequence[str]) -> List[str]:
    """1f, the first fit (applicability_fit, before the line step): today's labels, the gate-open general part
    (state["general_part_open"], 1a) held back for the last place of the post-line feed; with the bound on, at most
    FIT_MAX_VERDICTS of them (the rest left out, logged with the source «record»). Off: labels unchanged."""
    if not bound_on():
        return list(labels)
    held = {key_of(x) for x in state.get("general_part_open") or []}
    own = [x for x in labels if key_of(x) not in held]
    b = budget(state)
    room = max(0, b["limit"] - b["judged"])
    kept, out = own[:room], own[room:]
    b["judged"] += len(kept)
    b["left_out"] += [{"article": x, "source": SRC_RECORDS} for x in out]
    return kept


# --- 1c: the line article's own unit ---------------------------------------------------------------------------------------
UNIT_QUERY = (
    "MATCH (d:Document {id: $doc})-[:CONTAINS]->(s:Section) WHERE s.name = $num OR s.name STARTS WITH $num + '.' "
    "MATCH (u:Unit)-[:HAS_ARTICLE]->(s) WHERE u.level IN ['SEZIONE', 'CAPO'] "
    "MATCH (u)-[:HAS_ARTICLE]->(t:Section) "
    "RETURN elementId(u) AS unit, u.level AS level, u.name AS unit_name, t.name AS name, "
    "t.titolo_articolo AS heading")


def unit_query(doc: str, num: str) -> List[Dict[str, Any]]:
    """UNIT_QUERY on the graph, read-only."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return session.run(UNIT_QUERY, doc=doc, num=num).data()


def smallest_unit(records: Sequence[Dict[str, Any]], own_number: str) -> Dict[str, Any]:
    """The smallest unit of the article (a Sezione where it has one, else its Capo): {unit, level, name, headings
    [{number, heading}] in the code's order, the article itself left out}; {} when it is in none."""
    from . import limiting
    units: Dict[str, Dict[str, Any]] = {}
    for r in records or []:
        u = units.setdefault(str(r.get("unit")), {"unit": str(r.get("unit")), "level": str(r.get("level") or ""),
                                                  "name": str(r.get("unit_name") or ""), "headings": {}})
        n = limiting.number_of(r.get("name"))
        if n and n != own_number and n not in u["headings"]:
            u["headings"][n] = " ".join(str(r.get("heading") or "").split())
    if not units:
        return {}
    pick = sorted(units.values(), key=lambda u: (0 if u["level"].upper() == "SEZIONE" else 1, len(u["headings"])))[0]
    heads = [{"number": n, "heading": h} for n, h in sorted(pick["headings"].items(),
                                                            key=lambda x: limiting.order(x[0]))]
    return {**{k: pick[k] for k in ("unit", "level", "name")}, "headings": heads}


def same_unit_kwargs() -> Dict[str, Any]:
    """The same-unit call's own bind kwargs (FIT_SAME_UNIT's; owned): the fit's base and the json object reply."""
    from . import applicability
    return {**applicability.base_kwargs(), "response_format": dict(SAME_UNIT_FORMAT)}


def _same_unit_call(messages: List[Any]) -> str:
    from . import applicability
    return applicability._default_call(messages, same_unit_kwargs())


def same_unit_choice(lead: str, rubrica: str, headings: Sequence[Dict[str, str]], facts: Sequence[Dict[str, Any]],
                     k: int, call: Optional[Callable[[List[Any]], str]] = None,
                     system: str = "", lead_title: str = "") -> Tuple[List[str], str]:
    """One call: (the chosen article numbers, at most k, in the reply's order; the error when the reply is invalid).
    79.19.40.45 (part 2b): system / lead_title -- charge_alternatives' own question (CHARGE_ALT_SYSTEM, «REATO
    IPOTIZZATO»); empty: same_unit's, unchanged."""
    from langchain_core.messages import HumanMessage, SystemMessage
    ids = {f"R{i}": h["number"] for i, h in enumerate(headings, 1)}
    human = ("FRASI DEL CASO:\n" + "\n".join(f"{f.get('id')} {f.get('text')}" for f in facts or [])
             + f"\n\n{lead_title or 'ARTICOLO DELLA LINEA'}: {lead}{' — ' + rubrica if rubrica else ''}\n\nRUBRICHE:\n"
             + "\n".join(f"R{i} art. {h['number']} — {h['heading'] or '(senza rubrica)'}"
                         for i, h in enumerate(headings, 1)))
    try:
        raw = str((call or _same_unit_call)([SystemMessage(content=(system or SAME_UNIT_SYSTEM).replace("{k}", str(k))),
                                             HumanMessage(content=human)]) or "")
    except Exception as exc:        # noqa: BLE001 -- no choice: nothing added, logged
        return [], f"chiamata fallita: {type(exc).__name__}"
    try:
        got = json.loads(raw[raw.find("{"):raw.rfind("}") + 1]) if "{" in raw else None
    except ValueError:
        got = None
    if not isinstance(got, dict) or not isinstance(got.get("scelte"), list):
        return [], "risposta non valida"
    out = [ids[x] for x in dict.fromkeys(str(x).strip() for x in got["scelte"]) if x in ids]
    return out[:k], ""


def same_unit_read(lead: str, have: Dict[Tuple[str, str], Dict[str, Any]],
                   query: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None,
                   fetch: Optional[Callable] = None) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """1c's read, before any call (79.19.40.44, part 4: scripts/smoke_corpus.py reads it alone): (the lead's smallest
    unit -- smallest_unit --, its row, why nothing could be read: "" when the unit has headings). The row from have,
    else the graph (opinion_writer.graph_rows; kept in have)."""
    from . import opinion_writer
    num, _ = _flow()._parse_label(lead)
    row = have.get(key_of(lead))
    if row is None:
        got = opinion_writer.graph_rows([lead], fetch)
        row = got[0] if got else None
        if row is not None:
            have[key_of(lead)] = row
    doc = str(((row or {}).get("d") or {}).get("id") or "")
    if not doc:
        return {}, row, "documento della linea non letto"
    try:
        unit = smallest_unit((query or unit_query)(doc, str(num)), str(num))
    except Exception as exc:            # noqa: BLE001 -- the graph unread: nothing found
        return {}, row, f"lettura delle partizioni fallita: {type(exc).__name__}"
    if not unit or not unit.get("headings"):
        return unit or {}, row, "nessuna partizione per l'articolo"
    return unit, row, ""


def same_unit(state: Dict[str, Any], lead: str, have: Dict[Tuple[str, str], Dict[str, Any]],
              query: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None,
              call: Optional[Callable[[List[Any]], str]] = None,
              fetch: Optional[Callable] = None) -> List[str]:
    """1c: the labels the call chose in the lead's smallest unit (at most FIT_SAME_UNIT_K). Logged same_unit {article,
    unit, headings_n, chosen, already_present} (and why, when nothing could be asked)."""
    from . import applicability
    log: Dict[str, Any] = {"article": lead, "unit": "", "headings_n": 0, "chosen": [], "already_present": []}
    num, code = _flow()._parse_label(lead)
    unit, row, why = same_unit_read(lead, have, query, fetch)
    if why:
        log["why"] = why
        _vlog("same_unit", log)
        return []
    log.update(unit=f"{unit['level']} {unit['name']}".strip(), headings_n=len(unit["headings"]))
    rubrica = str(((row or {}).get("s") or {}).get("titolo_articolo") or "")
    facts = applicability.facts_input(state.get("sentences") or _flow().case_sentences(state))
    chosen, error = same_unit_choice(lead, rubrica, unit["headings"], facts, same_unit_k(), call)
    if error:
        log["why"] = error
    labels = [label_of((n, code)) for n in chosen]
    judged = judged_keys(state)
    log["chosen"] = labels
    log["already_present"] = [x for x in labels if key_of(x) in judged]
    _vlog("same_unit", log)
    state["same_unit"] = log
    return labels


# --- 1d: the name step by meaning -------------------------------------------------------------------------------------------
NEAREST_QUERY = (
    "CALL db.index.vector.queryNodes($index, $fetch, $embedding) YIELD node, score "
    "WHERE 'Section' IN labels(node) AND node.plain_text IS NOT NULL AND node.plain_text <> '' "
    "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'primary' "
    "AND (any(p IN $prefixes WHERE d.name STARTS WITH p) OR d.name IN $names) "
    "RETURN node.name AS name, d.name AS doc_name, score ORDER BY score DESC, doc_name, name")


def meaning_nearest(query: str, codes: Sequence[str], names: Sequence[str], n: int) -> List[Tuple[str, str]]:
    """The primary index's nearest sections of the codes and documents in scope, one per article, best first: refs."""
    import neo4j
    from . import defensive_generation as dg
    from .main import NEO4J_DATABASE, driver
    prefixes = [dg._CODE_PREFIXES[c] for c in codes if dg._CODE_PREFIXES.get(c)]
    if not prefixes and not names:
        return []
    embedding = list(dg.embedding_model.embed_query(query))
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        found = session.run(NEAREST_QUERY, index=(dg._CASE_POOL_PRIMARY_INDEX or "").strip(), fetch=max(50, n * 20),
                            embedding=embedding, prefixes=prefixes, names=list(names)).data()
    out: List[Tuple[str, str]] = []
    for row in dg.one_per_article(found)[0]:
        ref = dg._row_to_fusion_ref({"s": {"name": row.get("name")}, "d": {"name": row.get("doc_name")}})
        if ref and tuple(ref) not in out:
            out.append(tuple(ref))
        if len(out) >= n:
            break
    return out


def refused_keys(state: Dict[str, Any]) -> set:
    """The keys an article of the word match counts as refused by: graded below 2, cut by a gate or the cap, dead,
    or judged «no» by the fit."""
    refused = set()
    for label, gate in (state.get("gate_of") or {}).items():
        refused.add(key_of(label))
    for label, grade in (state.get("round1_graded") or {}).items():
        if isinstance(grade, int) and grade < 2:
            refused.add(key_of(label))
    for label, v in verdicts(state).items():
        if isinstance(v, dict) and v.get("fit") == "no":
            refused.add(key_of(label))
    for x in state.get("fit_removed") or []:
        refused.add(key_of(x.get("article")))
    return refused


def name_step(state: Dict[str, Any], nearest: Optional[Callable[[str, Sequence[str], Sequence[str], int],
                                                                  List[Tuple[str, str]]]] = None) -> List[Tuple[str, str]]:
    """1d: [(label, institute)] -- for each institute of the first reading whose word match kept nothing, or only
    refused articles, its top NAME_STEP_K articles by meaning. Logged name_step {institutes: [{name, by, candidates}]}
    (the verdicts added by after_line)."""
    log = (state.get("first_read_search") or {}) if isinstance(state.get("first_read_search"), dict) else {}
    hits = log.get("hits") or {}
    claims = log.get("claims") or {}
    names = list(dict.fromkeys(list(claims) + list(hits)))
    codes = [str(c) for c in log.get("codes") or []]
    docs = [str(d) for d in log.get("laws") or [] if d]
    refused = refused_keys(state)
    out: List[Tuple[str, str]] = []
    entries = []
    for name in names:
        kept = [x for x in hits.get(name) or [] if key_of(x) not in refused]
        if kept:
            entries.append({"name": name, "by": "word", "candidates": list(hits.get(name) or [])})
            continue
        query = " ".join(f"{name}. {claims.get(name) or ''}".split())
        try:
            refs = (nearest or meaning_nearest)(query, codes, docs, name_step_k())
        except Exception as exc:        # noqa: BLE001 -- the search failing: nothing by meaning
            logger.info("fit_feed: the name step's search failed: %s", exc)
            refs = []
        labels = [label_of(r) for r in refs][:name_step_k()]
        entries.append({"name": name, "by": "meaning" if labels else "none", "candidates": labels,
                        "word": list(hits.get(name) or [])})
        out += [(x, name) for x in labels]
    state["name_step"] = {"institutes": entries}
    return out


# --- the post-line feed (1b, 1c, 1d, 1a under the bound) -------------------------------------------------------------------

def verdicts(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    return dict((fit or {}).get("verdicts") or {})


def judged_keys(state: Dict[str, Any]) -> set:
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    return {key_of(x) for x in list(verdicts(state)) + list((fit or {}).get("not_judged") or [])}


def graded_unjudged(state: Dict[str, Any], grade: int) -> List[str]:
    """1b: the articles graded «grade» (the records' grade, else round 1's) the fit has not judged, in the records'
    order then round 1's."""
    out: List[str] = []
    for label, rec in (state.get("records") or {}).items():
        if isinstance(rec, dict) and rec.get("grade") == grade:
            out.append(label)
    for label, g in (state.get("round1_graded") or {}).items():
        if g == grade and label not in out:
            out.append(label)
    return out


# --- 79.19.40.45 (part 2): a guessed charge ---------------------------------------------------------------------------------

def stated_charge(state: Dict[str, Any]) -> List[str]:
    """Part 2: the charge the frame verified (interactive_flow.frame_charged: the «charged» candidates); [] none."""
    try:
        return [str(x) for x in _flow().frame_charged(state) if x]
    except Exception:           # noqa: BLE001 -- nothing read: no stated charge
        return []


def charge_guess(state: Dict[str, Any]) -> Dict[str, Any]:
    """Part 2: {"guess": the first reading's charge with no verified charge behind it -- posture.choose_charge's
    article (state["charge"]), else the first of the readings' offences --, "readings", "stated": the verified charge,
    "penal": the held frame is penal on it}. «guess» "" with a stated charge or none read."""
    from . import analysis_step, case_frame
    charge = state.get("charge") if isinstance(state.get("charge"), dict) else {}
    readings = [str(x) for x in (charge or {}).get("readings") or [] if x]
    stated = stated_charge(state)
    guess = "" if stated else str((charge or {}).get("article") or "") or next(iter(readings), "")
    try:
        held = case_frame.held(state)
        frame = case_frame._frame(held) if held else {}
        penal = bool(guess) and analysis_step.penal_frame(frame, guess)
    except Exception:           # noqa: BLE001 -- the frame unread: not penal
        penal = False
    return {"guess": guess, "readings": readings, "stated": stated, "penal": penal}


ANCHOR_GUESS, ANCHOR_GRADE3, ANCHOR_GRADE2 = "guess", "grade3", "grade2"     # 79.19.40.45.1 (part 2): anchor_from


def record_anchor(state: Dict[str, Any]) -> Tuple[str, str]:
    """79.19.40.45.1 (part 2): with no guess -- (the first offence among the live records graded 3, in the records'
    order, whatever the fit said of it, ANCHOR_GRADE3); none graded 3: the first graded 2 (ANCHOR_GRADE2); ("", "")
    with neither."""
    from . import line_step
    records = state.get("records") or {}
    for grade, source in ((3, ANCHOR_GRADE3), (2, ANCHOR_GRADE2)):
        for label, rec in records.items():
            if isinstance(rec, dict) and not rec.get("dropped") and rec.get("grade") == grade and \
                    line_step.offence(label):
                return str(label), source
    return "", ""


def charge_anchor(state: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.45.1 (part 2, CHARGE_GUESS_OPEN): {"anchor", "anchor_from", "penal"} -- what charge_alternatives reads
    its unit from: the guess (charge_guess, ANCHOR_GUESS); with no guess and no stated charge, record_anchor's offence;
    «penal» the held frame is penal on it. {} with the switch off; «anchor» "" with a stated charge or nothing."""
    from . import analysis_step, case_frame
    if not charge_guess_open():
        return {}
    guess = charge_guess(state)
    if guess.get("guess"):
        return {"anchor": guess["guess"], "anchor_from": ANCHOR_GUESS, "penal": bool(guess.get("penal"))}
    if guess.get("stated"):
        return {"anchor": "", "anchor_from": "", "penal": False}
    anchor, source = record_anchor(state)
    try:
        held = case_frame.held(state)
        frame = case_frame._frame(held) if held else {}
        penal = bool(anchor) and analysis_step.penal_frame(frame, anchor)
    except Exception:           # noqa: BLE001 -- the frame unread: not penal
        penal = False
    return {"anchor": anchor, "anchor_from": source, "penal": penal}


def charge_alternatives(state: Dict[str, Any], guess: str, have: Dict[Tuple[str, str], Dict[str, Any]],
                        query: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None,
                        call: Optional[Callable[[List[Any]], str]] = None,
                        fetch: Optional[Callable] = None,
                        anchor_from: str = ANCHOR_GUESS) -> Tuple[List[str], Dict[str, Any]]:
    """Part 2b: (the labels the call chose in the guess's smallest unit -- same_unit_read --, at most CHARGE_GUESS_K;
    the log {guess, unit, headings, chosen, verdicts, seconds} -- the verdicts added by before_line). One call, by
    numbers, same_unit's call and deadline with CHARGE_ALT_SYSTEM's question. A text with no unit: nothing, its why.
    79.19.40.45.1 (part 2): «guess» the anchor (charge_anchor: the guess, else a record's offence), «anchor_from»."""
    from . import applicability
    t0 = time.time()
    log: Dict[str, Any] = {"guess": guess, "anchor_from": anchor_from, "unit": "", "headings": 0, "chosen": [],
                           "verdicts": {}, "seconds": 0.0}
    num, code = _flow()._parse_label(guess)
    unit, row, why = same_unit_read(guess, have, query, fetch)
    if why:
        log.update(why=why, seconds=round(time.time() - t0, 2))
        return [], log
    log.update(unit=f"{unit['level']} {unit['name']}".strip(), headings=len(unit["headings"]))
    rubrica = str(((row or {}).get("s") or {}).get("titolo_articolo") or "")
    facts = applicability.facts_input(state.get("sentences") or _flow().case_sentences(state))
    chosen, error = same_unit_choice(guess, rubrica, unit["headings"], facts, charge_guess_k(), call,
                                     system=CHARGE_ALT_SYSTEM, lead_title=CHARGE_ALT_TITLE)
    if error:
        log["why"] = error
    labels = [label_of((n, code)) for n in chosen]
    log.update(chosen=labels, seconds=round(time.time() - t0, 2))
    return labels, log


# --- 79.19.40.45 (part 1a): the fit before the line step ------------------------------------------------------------------

def before_line_on() -> bool:
    """Part 1a / 2b: the «before_line» phase runs -- LINE_FROM_APPROVED, or CHARGE_GUESS_OPEN (its alternatives only)."""
    return line_from_approved() or charge_guess_open()


def _phase_log(state: Dict[str, Any], phase: str, feed_log: Dict[str, Any], send: Sequence[Tuple[str, str]],
               order: Sequence[str]) -> None:
    b = budget(state)
    _vlog("fit_feed", {**{k: v for k, v in feed_log.items() if k != "sources"}, "phase": phase,
                       "by_source": {s: sum(1 for _, y in send if y == s) for s in order}})
    _vlog("fit_budget", {**b, "phase": phase})


def before_line(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]], dead: set,
                judge: Optional[Callable] = None, fetch: Optional[Callable] = None,
                query: Optional[Callable] = None, call: Optional[Callable] = None,
                nearest: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """Part 1a: the fit fed before the line step, for every source that does not need the line -- the records graded
    3 then 2 the fit has not judged (FIT_GRADE2), the guessed charge's alternatives (part 2b: CHARGE_GUESS_OPEN, a
    penal frame, after grade 3), the name step (NAME_STEP_BY_MEANING), the general part (GENERAL_PART_GATE false) --
    in BEFORE_ORDER, under the FIT_MAX_VERDICTS bound, with after_line's judge and log lines (phase «before_line»).
    LINE_FROM_APPROVED off: the alternatives alone. What the judge reads: the rows (have), the records, the sentences,
    the held frame's context, the posture's role and the case text -- nothing the line step produces. The verdicts
    merged into state["applicability"]["verdicts"], the judge's judgments (when it gives them: _co_cited_judge under
    state["_fit_keep_judgments"]) appended to its «judgments» (the line step reads the cited facts there); the rows read
    kept in state["rows"] (analysis_step.inputs reads an article with no record from them) and returned (the writer's).
    state["fit_feed_before"] {sources, judged} -- the line step's feed (analysis_step.inputs: «fed»)."""
    from . import opinion_writer
    if not before_line_on():
        return []
    flow = _flow()
    t0 = time.time()
    records = state.get("records") or {}
    have = {flow._key(r["_article"]): r for r in rows or [] if r.get("_article")}
    for r in flow._restored_rows(list(state.get("reserve") or []) + list(state.get("general_part_rows") or [])):
        if r.get("_article"):
            have.setdefault(flow._key(r["_article"]), r)
    full = line_from_approved()
    feed: List[Tuple[str, str]] = []
    phases: Dict[str, float] = {}
    if full and grade2_on():
        feed += [(x, SRC_GRADE3) for x in graded_unjudged(state, 3)]
    alt_log: Optional[Dict[str, Any]] = None
    anchor = charge_anchor(state)          # 79.19.40.45.1 (part 2): the guess, else a record's offence
    if anchor.get("anchor") and anchor.get("penal"):        # part 2b: penal only
        t = time.time()
        alts, alt_log = charge_alternatives(state, anchor["anchor"], have, query, call, fetch,
                                            anchor_from=anchor["anchor_from"])
        feed += [(x, SRC_CHARGE_ALT) for x in alts]
        phases["charge_alternatives"] = round(time.time() - t, 2)
    if full and grade2_on():
        feed += [(x, SRC_GRADE2) for x in graded_unjudged(state, 2)]
    named: Dict[str, str] = {}
    if full and name_step_on():
        t = time.time()
        for x, inst in name_step(state, nearest):
            feed.append((x, SRC_NAME))
            named[x] = inst
        phases["name_step"] = round(time.time() - t, 2)
    if full and not general_part_gate_on():
        feed += [(x, SRC_GENERAL) for x in state.get("general_part_open") or []]
    judged = judged_keys(state)
    seen: set = set()
    todo: List[Tuple[str, str]] = []
    skipped: List[Dict[str, str]] = []
    for label, source in feed:
        k = key_of(label)
        if k in seen:
            continue
        seen.add(k)
        if k in judged:
            continue
        if k in dead:
            skipped.append({"article": label, "source": source, "why": "escluso (abrogato o rimosso)"})
            continue
        if opinion_writer.procedure_article(label, records.get(label)):
            skipped.append({"article": label, "source": source, "why": "procedura: non giudicato"})
            continue
        todo.append((label, source))
    b = budget(state)
    room = max(0, b["limit"] - b["judged"])
    send, left = todo[:room], todo[room:]
    b["left_out"] += [{"article": x, "source": s} for x, s in left]
    missing = [x for x, _ in send if key_of(x) not in have]
    t = time.time()
    added = opinion_writer.graph_rows(missing, fetch) if missing else []
    if missing:
        phases["rows"] = round(time.time() - t, 2)
    for r in added:
        have.setdefault(flow._key(r["_article"]), r)
    labels = [x for x, _ in send if key_of(x) in have]
    no_text = [x for x, _ in send if key_of(x) not in have]
    got: Dict[str, Dict[str, Any]] = {}
    calls: List[Dict[str, Any]] = []
    if labels:
        t = time.time()
        state.pop("fit_calls_last", None)
        state["_fit_keep_judgments"] = True
        try:
            got = (judge or flow._co_cited_judge)(state, posture, labels, have) or {}
        finally:
            state.pop("_fit_keep_judgments", None)
        phases["judge"] = round(time.time() - t, 2)
        calls = [{k: c.get(k) for k in ("batch", "norms", "seconds", "status", "retried", "retry", "deadline_s")
                  if c.get(k) is not None} for c in state.pop("fit_calls_last", None) or [] if isinstance(c, dict)]
        fit = state.setdefault("applicability", {"judge": "writer", "verdicts": {}})
        fit.setdefault("verdicts", {}).update(got)
        new = [j for j in state.pop("fit_judgments_last", None) or [] if isinstance(j, dict)]
        if new:
            fit["judgments"] = list(fit.get("judgments") or []) + new
    if added:
        state["rows"] = list(state.get("rows") or []) + [flow._compact_row(r) for r in added]
    b["judged"] += len(labels)
    seconds = round(time.time() - t0, 2)
    b["seconds"] = round(float(b.get("seconds") or 0) + seconds, 2)
    sources = {x: s for x, s in send}
    feed_log = {"sources": sources, "judged": labels, "left_out": [{"article": x, "source": s} for x, s in left],
                "no_text": no_text, "skipped": skipped,
                "verdicts": {x: (got.get(x) or {}).get("fit") for x in labels}, "seconds": seconds,
                "phases": phases, **({"calls": calls} if calls else {})}
    prior = state.get("fit_feed") if isinstance(state.get("fit_feed"), dict) else {}
    state["fit_feed"] = {**prior, **feed_log, "sources": {**(prior.get("sources") or {}), **sources}}
    state["fit_feed_before"] = {"sources": dict(sources), "judged": list(labels),
                                "alternatives": list((alt_log or {}).get("chosen") or [])}
    if named and isinstance(state.get("name_step"), dict):
        for e in state["name_step"]["institutes"]:
            if e["by"] == "meaning":
                e["verdicts"] = {x: (got.get(x) or {}).get("fit") for x in e["candidates"]}
        _vlog("name_step", state["name_step"])
    if alt_log is not None:
        alt_log["verdicts"] = {x: (got.get(x) or verdicts(state).get(x) or {}).get("fit") for x in alt_log["chosen"]}
        state["charge_alternatives"] = alt_log
        _vlog("charge_alternatives", alt_log)
    _phase_log(state, PHASE_BEFORE, feed_log, send, BEFORE_ORDER)
    return added


def after_line(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any],
               rows: Sequence[Dict[str, Any]], dead: set, judge: Optional[Callable] = None,
               fetch: Optional[Callable] = None, query: Optional[Callable] = None,
               call: Optional[Callable] = None, nearest: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """1b-1d and 1a after the line step: the feed in the order of 1f, each candidate once, not dead, not judged, not a
    procedure article (the fit does not judge them, as today); cut at what the bound leaves; their rows read (rows,
    reserve, else the graph: fetch); judged by the fit alone (judge: interactive_flow._co_cited_judge) and merged into
    state["applicability"]["verdicts"]. state["fit_feed"] {sources {label: source}, judged, left_out, verdicts,
    seconds}; logged fit_feed and fit_budget. Returns the rows read (for the writer). Nothing on: []."""
    from . import opinion_writer
    if not (grade2_on() or same_unit_on() or name_step_on() or not general_part_gate_on()):
        return []
    flow = _flow()
    t0 = time.time()
    records = state.get("records") or {}
    have = {flow._key(r["_article"]): r for r in rows or [] if r.get("_article")}
    for r in flow._restored_rows(list(state.get("reserve") or []) + list(state.get("general_part_rows") or [])):
        if r.get("_article"):
            have.setdefault(flow._key(r["_article"]), r)
    lines = opinion_writer.line_labels(verified)
    feed: List[Tuple[str, str]] = []
    phases: Dict[str, float] = {}           # 79.19.40.39.1 (part 5d): where the seconds go
    t = time.time()
    if same_unit_on() and lines:
        feed += [(x, SRC_SAME_UNIT) for x in same_unit(state, lines[0], have, query, call, fetch)]
        phases["same_unit"] = round(time.time() - t, 2)
    moved = line_from_approved()        # 79.19.40.45 (part 1a): every source but the same unit fed before the line
    if grade2_on() and not moved:
        feed += [(x, SRC_GRADE3) for x in graded_unjudged(state, 3)]
        feed += [(x, SRC_GRADE2) for x in graded_unjudged(state, 2)]
    named: Dict[str, str] = {}
    if name_step_on() and not moved:
        t = time.time()
        for x, inst in name_step(state, nearest):
            feed.append((x, SRC_NAME))
            named[x] = inst
        phases["name_step"] = round(time.time() - t, 2)
    if not general_part_gate_on() and not moved:
        feed += [(x, SRC_GENERAL) for x in state.get("general_part_open") or []]
    judged = judged_keys(state)
    line_keys = {key_of(x) for x in lines}
    seen: set = set()
    todo: List[Tuple[str, str]] = []
    skipped: List[Dict[str, str]] = []
    for label, source in feed:
        k = key_of(label)
        if k in seen:
            continue
        seen.add(k)
        if k in judged or k in line_keys:
            continue
        if k in dead:
            skipped.append({"article": label, "source": source, "why": "escluso (abrogato o rimosso)"})
            continue
        if opinion_writer.procedure_article(label, records.get(label)):
            skipped.append({"article": label, "source": source, "why": "procedura: non giudicato"})
            continue
        todo.append((label, source))
    b = budget(state)
    room = max(0, b["limit"] - b["judged"])
    send, left = todo[:room], todo[room:]
    b["left_out"] += [{"article": x, "source": s} for x, s in left]
    missing = [x for x, _ in send if key_of(x) not in have]
    t = time.time()
    added = opinion_writer.graph_rows(missing, fetch) if missing else []
    if missing:
        phases["rows"] = round(time.time() - t, 2)
    for r in added:
        have.setdefault(flow._key(r["_article"]), r)
    labels = [x for x, _ in send if key_of(x) in have]
    no_text = [x for x, _ in send if key_of(x) not in have]
    got: Dict[str, Dict[str, Any]] = {}
    calls: List[Dict[str, Any]] = []
    if labels:
        t = time.time()
        state.pop("fit_calls_last", None)
        from . import fit_passage       # 79.19.40.66 (E, WRITER_FIT_PASSAGE): the judgments' passages kept apart
        keep = fit_passage.enabled()
        if keep:
            state["_fit_keep_judgments"] = True
        try:
            got = (judge or flow._co_cited_judge)(state, posture, labels, have) or {}
        finally:
            if keep:
                state.pop("_fit_keep_judgments", None)
        phases["judge"] = round(time.time() - t, 2)
        calls = [{k: c.get(k) for k in ("batch", "norms", "seconds", "status", "retried", "retry", "deadline_s")
                  if c.get(k) is not None} for c in state.pop("fit_calls_last", None) or [] if isinstance(c, dict)]
        fit = state.setdefault("applicability", {"judge": "writer", "verdicts": {}})
        fit.setdefault("verdicts", {}).update(got)
        if keep:
            fit_passage.keep_late(state, state.pop("fit_judgments_last", None))
    b["judged"] += len(labels)
    seconds = round(time.time() - t0, 2)
    b["seconds"] = round(float(b.get("seconds") or 0) + seconds, 2)
    sources = {x: s for x, s in send}
    feed_log = {"sources": sources, "judged": labels, "left_out": [{"article": x, "source": s} for x, s in left],
                "no_text": no_text, "skipped": skipped,
                "verdicts": {x: (got.get(x) or {}).get("fit") for x in labels}, "seconds": seconds,
                "phases": phases, **({"calls": calls} if calls else {})}
    prior = state.get("fit_feed") if isinstance(state.get("fit_feed"), dict) else {}
    state["fit_feed"] = {**prior, **feed_log, "sources": {**(prior.get("sources") or {}), **sources}}
    if name_step_on() and not moved and isinstance(state.get("name_step"), dict):
        for e in state["name_step"]["institutes"]:
            if e["by"] == "meaning":
                e["verdicts"] = {x: (got.get(x) or {}).get("fit") for x in e["candidates"]}
        _vlog("name_step", state["name_step"])
    if "fit_feed_before" in state:      # 79.19.40.45 (part 1a): once per phase, each with its «phase»
        _phase_log(state, PHASE_AFTER, feed_log, send, FEED_ORDER)
        return added
    _vlog("fit_feed", {**{k: v for k, v in feed_log.items() if k != "sources"},
                       "by_source": {s: sum(1 for _, y in send if y == s) for s in FEED_ORDER}})
    _vlog("fit_budget", b)
    return added


# --- 1b and 1e: what the writer is handed --------------------------------------------------------------------------------

def approved(v: Optional[Dict[str, Any]]) -> str:
    """«si» / «dipende» for a verdict that approves (verified, or verified with a weak citation); "" otherwise."""
    if isinstance(v, dict) and v.get("fit") in APPROVED and v.get("state") in APPROVED_STATES:
        return str(v["fit"])
    return ""


def _verdict_of(state: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    k = key_of(label)
    return next((v for x, v in verdicts(state).items() if key_of(x) == k), None)


def withheld_why(state: Dict[str, Any], label: str, material: Dict[str, Any]) -> str:
    """1b: why a graded article stays withheld -- the fit's «no», the bound, the law road's cap, no verdict."""
    v = _verdict_of(state, label)
    if label in (material.get("law_road_capped") or []):
        return "limite della legge di una linea (LAW_ROAD_CAP)"
    if isinstance(v, dict) and v.get("fit") == "no":
        return "giudizio: no"
    if isinstance(v, dict) and v.get("fit") in APPROVED:
        return f"giudizio «{v['fit']}» non verificato"
    k = key_of(label)
    if any(key_of(x.get("article")) == k for x in budget(state).get("left_out") or []):
        return "non giudicato: limite FIT_MAX_VERDICTS"
    fit = state.get("applicability") or {}
    if any(key_of(x) == k for x in fit.get("not_judged") or []):
        return "procedura: non giudicato"
    return "non giudicato"


def _rank(state: Dict[str, Any], labels: Sequence[str]) -> List[str]:
    """The existing rank among approved articles: the records' reranker place, else their fused rank, else their
    order; an article with no record after them, in the feed's order."""
    records = state.get("records") or {}
    order = {x: i for i, x in enumerate(records)}
    feed = {x: i for i, x in enumerate((state.get("fit_feed") or {}).get("sources") or {})}

    def key(x: str) -> Tuple:
        rec = records.get(x) if isinstance(records.get(x), dict) else {}
        rr, fr = rec.get("rerank"), rec.get("fused_rank")
        return (0 if rec else 1, rr if isinstance(rr, (int, float)) else float("inf"),
                fr if isinstance(fr, (int, float)) else float("inf"), order.get(x, feed.get(x, 10 ** 6)))
    return sorted(labels, key=key)


def writer_material(state: Dict[str, Any], material: Dict[str, Any]) -> Dict[str, Any]:
    """What the writer is handed, under 1b and 1e (material: opinion_writer.material's). 1b (FIT_GRADE2): a grade-2
    record no road hands over goes on a «sì» or «dipende» (grade2_why «giudizio di applicabilità: …»), every other one
    keeps its why (grade2_withheld_why); a feed article (1a-1d) the fit approved is added under «approved». 1e
    (WRITER_APPROVED): the lines, then every approved article -- «sì» before «dipende», by rank -- at most
    WRITER_APPROVED_CAP beyond the lines (the rest cut, logged «approved_cut»); general_part, grade3, grade2 and the
    «Possibili» replaced by «approved»; the not-judged-by-design keys as they are. Logged writer_approved."""
    out = dict(material)
    if grade2_on():
        still, why = [], {}
        for label in material.get("grade2_withheld") or []:
            got = approved(_verdict_of(state, label))
            if got:
                out["grade2"] = list(out.get("grade2") or []) + [label]
                out["grade2_why"] = {**(out.get("grade2_why") or {}), label: f"giudizio di applicabilità: {got}"}
            else:
                still.append(label)
                why[label] = withheld_why(state, label, material)
        out["grade2_withheld"] = still
        if why:
            out["grade2_withheld_why"] = why
    from .opinion_writer import HANDED_KEYS
    handed = {key_of(x) for k in HANDED_KEYS + ("distinction_note", "limiting") for x in out.get(k) or []}
    feed = (state.get("fit_feed") or {}).get("sources") or {}
    extra = [x for x in feed if approved(_verdict_of(state, x)) and key_of(x) not in handed]
    if not approved_on():
        if extra:
            out["approved"] = _rank(state, extra)
            out["approved_source"] = {x: feed[x] for x in out["approved"]}
        return out
    lines = list(out.get("lines") or [])
    line_keys = {key_of(x) for x in lines}
    pool: List[str] = []
    for k in ("contract_type", "general_part", "general_part_possible", "grade3", "grade2"):
        pool += [x for x in out.get(k) or [] if x not in pool]
    pool += [x for x in material.get("grade2_withheld") or [] if x not in pool]
    pool += [x for x in material.get("general_part_withheld") or [] if x not in pool]
    pool += [x for x in verdicts(state) if x not in pool]
    pool += [x for x in feed if x not in pool]
    seen: set = set(line_keys)
    si, dip, not_approved = [], [], []
    for x in pool:
        k = key_of(x)
        if k in seen:
            continue
        seen.add(k)
        got = approved(_verdict_of(state, x))
        (si if got == "si" else dip if got == "dipende" else not_approved).append(x)
    ordered = _rank(state, si) + _rank(state, dip)
    cap = approved_cap()
    keep, cut = ordered[:cap], ordered[cap:]
    contract = [x for x in out.get("contract_type") or [] if key_of(x) not in {key_of(y) for y in keep}]
    for k in ("general_part", "general_part_possible", "grade3", "grade2"):
        out[k] = []
    out["contract_type"] = contract if contract else []
    if not out["contract_type"]:
        out.pop("contract_type", None)
    out["approved"] = keep
    out["approved_fit"] = {x: approved(_verdict_of(state, x)) for x in keep}
    from . import fit_not_veto      # 79.19.40.68 (A, FIT_NOT_VETO): an admitted article the fit did not approve stays
    if fit_not_veto.enabled():
        from .opinion_writer import _key as _wkey
        adm = fit_not_veto.admitted_keys(state)
        kept_adm = [x for x in not_approved if _wkey(x) in adm and _wkey(x) not in {_wkey(y) for y in keep}]
        if kept_adm:
            out["admitted"] = kept_adm
    if cut:
        out["approved_cut"] = cut
    # 79.19.40.39.1 (part 1): the procedural search's articles, which the fit does not judge by design, delivered as
    # their own group (outside WRITER_APPROVED_CAP, never in WRITER_MUST_ADDRESS) -- as before 79.19.40.39
    first: List[Dict[str, str]] = []            # 79.19.40.42 (part 2): each event's first result
    proc, proc_out = procedural_group(state, {key_of(x) for x in lines + keep}, first)
    search_keys = {key_of(x) for x in procedural_labels(state)}
    if proc:
        out["procedural"] = proc
        out["procedural_grade"] = {x: ((state.get("records") or {}).get(x) or {}).get("grade") for x in proc}
    log = {"lines": lines, "si": [x for x in keep if x in si], "dipende": [x for x in keep if x in dip],
           "cut": cut, "cap": cap, "not_approved": len(not_approved), "procedural": proc,
           "procedural_other_channel": [x for x in proc if key_of(x) not in search_keys],    # 79.19.40.40 (3b)
           **({"procedural_left": proc_out} if proc_out else {}),
           **({"procedural_first": first} if first else {})}
    state["writer_approved"] = log
    _vlog("writer_approved", log)
    return out


def procedural_labels(state: Dict[str, Any]) -> List[str]:
    """79.19.40.39.1 (part 1): the articles of «interactive_procedural_places» (the procedural search's places: those
    placed outside the cap, then those already in the cap's set), in that order, each once."""
    log = state.get("procedural_search") if isinstance(state.get("procedural_search"), dict) else {}
    places = (log or {}).get("places") if isinstance((log or {}).get("places"), dict) else {}
    placed = [str(x.get("article")) for x in (places or {}).get("placed") or [] if isinstance(x, dict)]
    funnel = (state.get("grade_funnel") or {}).get("procedural_places") or []
    return list(dict.fromkeys([x for x in placed + list((places or {}).get("in_cap") or []) + list(funnel) if x]))


# 79.19.40.40 (part 3b): the procedural law of each rito's view (followup.own_rito_view) -- a procedural article of the
# case's own rito, graded 2 or 3, is delivered in the procedural group whatever channel found it (on .39.1 a remedy in
# the pool, «procedura: non giudicato», was left out for not coming through the procedural search's places)
OWN_PROCEDURE = {"penale": ("c.p.p.", "giudice_pace_penale_274_2000"), "civile": ("c.p.c.", "riti_semplificati_150_2011"),
                 "amministrativo": ("c.p.a.",)}


def own_procedure(state: Dict[str, Any], label: str, rec: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.40 (part 3b): a procedural article (procedure) of the case's own rito's procedural law (OWN_PROCEDURE
    by followup.own_rito_view; a record that entered by the rito's road is the rito's own)."""
    if not procedure(label, rec):
        return False
    try:
        from . import followup, opinion_writer, special_laws
        view = followup.own_rito_view(state)
        if isinstance(rec, dict) and any(str(k).startswith(opinion_writer.GRADE2_ROADS["rito"])
                                         for k in rec.get("kept") or []):
            return True
        code = opinion_writer._key(label)[1]
        law = (special_laws.law_of(code) or {}).get("id")
    except Exception:           # noqa: BLE001 -- no rito read: not the rito's own
        return False
    return bool(view) and (code in OWN_PROCEDURE.get(view, ()) or law in OWN_PROCEDURE.get(view, ()))


def group_limit() -> int:
    """79.19.40.40 (part 3b): the procedural group's limit -- the procedural search's own places
    (read_procedural.places_limit: PROCEDURAL_SEARCH_K x PROCEDURAL_SEARCH_EVENTS)."""
    try:
        from . import read_procedural
        return max(1, int(read_procedural.places_limit()))
    except Exception:           # noqa: BLE001
        return 18


def first_results(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """79.19.40.42 (part 2): [(event, article)] -- each procedural search event's first result (its «top»'s first, the
    reranker's order), in the events' order, each article once."""
    log = state.get("procedural_search") if isinstance(state.get("procedural_search"), dict) else {}
    out: List[Tuple[str, str]] = []
    seen: set = set()
    for e in (log or {}).get("events") or []:
        top = e.get("top") or [] if isinstance(e, dict) else []
        if not top:
            continue
        first = top[0][0] if isinstance(top[0], (list, tuple)) else top[0]
        if first and key_of(first) not in seen:
            seen.add(key_of(first))
            out.append((str(e.get("sentence") or e.get("name") or ""), str(first)))
    return out


def procedural_group(state: Dict[str, Any], taken: set, first_log: Optional[List[Dict[str, str]]] = None
                     ) -> Tuple[List[str], List[Dict[str, str]]]:
    """79.19.40.39.1 (part 1, WRITER_APPROVED): (the procedural search's articles the writer is handed as their own
    group, those left with why) -- a live record graded 2 or 3 (as grade3 / grade2 handed them before 79.19.40.39),
    not a line nor an approved article (taken: their keys), not removed or abrogated. Each by its record's label.
    79.19.40.40 (part 3b): then every other record of a procedural article of the case's own rito (own_procedure)
    graded 2 or 3, whatever channel found it (grade 3 first, then the records' order) -- the group group_limit() at
    most, the search's places first; one past it left «oltre il limite del gruppo»."""
    records = state.get("records") or {}
    by_key = {key_of(x): x for x in records}
    gone = {key_of(x.get("article")) for x in state.get("fit_removed") or []} | \
        {key_of(x) for x in state.get("abrogated_out") or []} | {key_of(x) for x in state.get("abrogated") or []}
    out: List[str] = []
    left: List[Dict[str, str]] = []
    limit = group_limit()
    search = procedural_labels(state)
    search_keys = {key_of(x) for x in search}
    others = [x for x in records if key_of(x) not in search_keys and isinstance(records.get(x), dict)
              and records[x].get("grade") in (2, 3) and own_procedure(state, x, records[x])]
    others = [x for x in others if records[x].get("grade") == 3] + [x for x in others if records[x].get("grade") != 3]
    # 79.19.40.42 (part 2): each event's first result delivered whatever its grade -- live (not removed, not repealed)
    # and of the case's own rito (own_procedure); a grade-1 drop does not stop it. On 79.19.40.41 the grader gave such
    # a result 1 («scheda esclusa: grado 1») and the opinion gave the event to another article. The grade still orders
    # the rest of the group and decides for the other results.
    for event, label in first_results(state):
        k = key_of(label)
        have = by_key.get(k)
        rec = records.get(have) if have else None
        if k in taken or (have and have in out) or label in out or k in gone:
            continue
        if not own_procedure(state, have or label, rec if isinstance(rec, dict) else None):
            continue
        out.append(have or label)
        if first_log is not None:
            first_log.append({"event": event, "article": have or label,
                              "grade": (rec or {}).get("grade") if isinstance(rec, dict) else None})
    for label in search + others:
        k = key_of(label)
        have = by_key.get(k)
        if k in taken or (have and have in out) or label in out:
            continue
        rec = records.get(have) if have else None
        if not isinstance(rec, dict):
            left.append({"article": label, "why": "nessuna scheda"})
        elif rec.get("dropped"):
            left.append({"article": label, "why": f"scheda esclusa: {rec['dropped']}"})
        elif k in gone:
            left.append({"article": label, "why": "escluso (abrogato o rimosso)"})
        elif rec.get("grade") not in (2, 3):
            left.append({"article": label, "why": f"voto {rec.get('grade')}"})
        elif len(out) >= limit:
            left.append({"article": label, "why": f"oltre il limite del gruppo ({limit})"})
        else:
            out.append(have)
    return out, left


def must_address(state: Dict[str, Any], material: Dict[str, Any], form: bool = False) -> List[str]:
    """1e: the delivered articles with a «sì», in the order handed (the lines first), the first WRITER_MUST_ADDRESS.
    79.19.40.40 (part 3c): in the institutes form (form) the first WRITER_MUST_ADDRESS_FORM (0: none)."""
    if not approved_on():
        return []
    n = must_address_form_n() if form else must_address_n()
    if n <= 0:
        return []
    order = list(material.get("lines") or []) + list(material.get("approved") or [])
    return [x for x in order if approved(_verdict_of(state, x)) == "si"][:n]


def same_text(label: Any) -> str:
    """79.19.40.39.1 (part 5b): an article as one text -- its number and its law's identity (distinction_notes.identity:
    «art. 52 c.p.» and «art. 52 Codice penale» the same); the key's spelling when the identity cannot be read."""
    try:
        from . import distinction_notes
        return distinction_notes.identity(label)
    except Exception:           # noqa: BLE001
        return "|".join(key_of(label))


def repair_list(ignored: Sequence[str], lines: Sequence[str]) -> List[str]:
    """79.19.40.39.1 (part 5b): the articles the repair asks for -- the ignored ones, each text once (same_text), no line
    article (the line is the opinion's own, never «Altri articoli considerati»)."""
    line_ids = {same_text(x) for x in lines or []}
    out: List[str] = []
    seen: set = set()
    for x in ignored or []:
        k = same_text(x)
        if k in line_ids or k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out


def repair_lines(added: str, asked: Sequence[str], lines: Sequence[str], text: str = "") -> Tuple[str, List[str]]:
    """79.19.40.39.1 (part 5b): the repair's lines kept -- one per asked article (its first citation one of asked, by
    same_text), each text once; a line about a line article, an article asked once already, or one the opinion
    already argues (text) out. (the lines kept, the lines dropped)."""
    from . import citations
    want = {same_text(x) for x in asked or []}
    line_ids = {same_text(x) for x in lines or []}
    already = {same_text(citations.label(r)) for r in citations.article_refs(text or "")} - want
    kept, dropped, seen = [], [], set()
    for row in (added or "").split("\n"):
        if not row.strip():
            continue
        refs = citations.article_refs(row)
        first = same_text(citations.label(refs[0])) if refs else ""
        if not first or first not in want or first in seen or first in line_ids or first in already:
            dropped.append(row.strip()[:200])
            continue
        seen.add(first)
        kept.append(row.strip())
    return "\n".join(kept), dropped


def must_block(labels: Sequence[str]) -> str:
    return f"{MUST_ADDRESS_LEAD}:\n" + "\n".join(f"- art. {x}" for x in labels) if labels else ""


def duty(text: str, labels: Sequence[str]) -> Dict[str, List[str]]:
    """1e: {must_address, argued, set_aside, ignored} -- an article cited in a sentence that sets it aside
    (SET_ASIDE_RE) and in no other: set aside; cited otherwise: argued; never cited: ignored."""
    from . import citations, opinion_writer
    cited: Dict[str, List[bool]] = {}
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip():
            continue
        for sentence in opinion_writer._sentences(paragraph):
            aside = bool(SET_ASIDE_RE.search(sentence))
            for r in citations.article_refs(sentence):
                cited.setdefault(same_text(citations.label(r)), []).append(aside)
    out: Dict[str, List[str]] = {"must_address": list(labels), "argued": [], "set_aside": [], "ignored": []}
    for x in labels:
        marks = cited.get(same_text(x))     # 79.19.40.39.1 (part 5b): an article by its text, whatever its law's name
        if not marks:
            out["ignored"].append(x)
        elif all(marks):
            out["set_aside"].append(x)
        else:
            out["argued"].append(x)
    return out


def repair(text: str, missing: Sequence[str], texts: Sequence[Dict[str, Any]], case: str,
           call: Optional[Callable[[List[Any], int], str]] = None) -> Tuple[str, str]:
    """1e: one call asking only for the missing sentences (each ignored article, its text, the case); (the added lines,
    the error). The caller checks them and puts them in."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import opinion_writer
    by = {opinion_writer._key(t["label"]): t for t in texts or [] if t.get("label")}
    blocks = []
    for x in missing:
        t = by.get(opinion_writer._key(x)) or {}
        blocks.append(f"art. {x}: {str(t.get('text') or '')[:3000]}")
    human = f"CASO:\n{case}\n\nARTICOLI NON TRATTATI:\n" + "\n\n".join(blocks)
    try:
        raw = str((call or opinion_writer._default_call)([SystemMessage(content=REPAIR_SYSTEM),
                                                          HumanMessage(content=human)], 900) or "")
    except Exception as exc:            # noqa: BLE001 -- no repair: the opinion as written
        return "", f"{type(exc).__name__}: {exc}"[:200]
    return raw.strip(), ""


def placed(text: str, added: str) -> str:
    """1e: the repair's sentences as a short section before the opinion's last «## » section (its conclusions), else at
    its end."""
    block = f"## {REPAIR_HEAD}\n\n{added.strip()}"
    heads = [m.start() for m in re.finditer(r"^##\s", text or "", re.MULTILINE)]
    if len(heads) >= 2:
        at = heads[-1]
        return text[:at].rstrip() + "\n\n" + block + "\n\n" + text[at:]
    return (text or "").rstrip() + "\n\n" + block


# --- 1g: no silent loss ------------------------------------------------------------------------------------------------------
FATE_UNRECORDED = "nessun passo registrato"


def fates(state: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """1g: {label: {step, why}} for every article that entered the pool (state["retrieved"], the feeds' additions) and
    did not reach the fit check -- the first step that stopped it, from what the steps left in the state."""
    f = _flow()
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    judged = {key_of(x) for x in verdicts(state)}
    not_judged = {key_of(x) for x in (fit or {}).get("not_judged") or []}
    gate_of = state.get("gate_of") or {}
    demoted_by = state.get("gate_demoted_by") or {}
    funnel = state.get("grade_funnel") or {}
    capped = {key_of(x) for k in ("capped", "cut") for x in funnel.get(k) or []}
    noted = state.get("pool_fates") or {}
    records = {key_of(x): (x, r) for x, r in (state.get("records") or {}).items() if isinstance(r, dict)}
    graded = {key_of(x): g for x, g in (state.get("round1_graded") or {}).items()}
    left = {key_of(x.get("article")): x.get("source") for x in budget(state).get("left_out") or []} \
        if isinstance(state.get("fit_budget"), dict) else {}
    feed_skipped = {key_of(x.get("article")): x.get("why") for x in (state.get("fit_feed") or {}).get("skipped") or []}
    no_text = {key_of(x) for x in (state.get("fit_feed") or {}).get("no_text") or []}
    dead = {key_of(x.get("article")) for x in state.get("fit_removed") or []}
    abrogated = {key_of(x) for x in state.get("abrogated_out") or []}
    skipped = {key_of(j.get("article")): str(j.get("reason") or j.get("why") or "")
               for j in (fit or {}).get("judgments") or [] if isinstance(j, dict) and j.get("state") == "skipped"}
    proc = state.get("procedural_search") if isinstance(state.get("procedural_search"), dict) else {}
    over_limit = {key_of(x) for x in ((proc or {}).get("places") or {}).get("over_limit") or []} \
        if isinstance((proc or {}).get("places"), dict) else set()
    pool = list(dict.fromkeys(list(state.get("retrieved") or []) + list((state.get("fit_feed") or {}).get("sources")
                                                                         or {})))
    out: Dict[str, Dict[str, str]] = {}
    charged = {key_of(x) for x in ((state.get("charge_fetch") or {}).get("charged") or [])} \
        if isinstance(state.get("charge_fetch"), dict) else set()
    for label in pool:
        k = key_of(label)
        if k in charged:            # 79.19.40.42 (part 1): a verified charge -- charged, never graded nor judged
            from .interactive_flow import CHARGE_FATE_STEP, CHARGE_FATE_WHY
            out[label] = {"step": CHARGE_FATE_STEP, "why": CHARGE_FATE_WHY}
            continue
        if k in judged:
            continue
        if k in not_judged or k in {key_of(x) for x, w in feed_skipped.items() if w == "procedura: non giudicato"}:
            out[label] = {"step": "fit", "why": "procedura: non giudicato"}
        elif label in gate_of:
            g = str(gate_of[label])
            out[label] = {"step": g, "why": "voto 0 della graduazione" if g == "grading" else f"tagliato da {g}"}
        elif k in noted or label in noted:
            n = noted.get(label) or noted.get(f"{k[0]} {k[1]}")
            out[label] = {"step": str(n.get("step")), "why": str(n.get("why") or "")}
        elif k in left:
            out[label] = {"step": "fit_budget", "why": f"limite FIT_MAX_VERDICTS ({left[k]})"}
        elif k in feed_skipped:
            out[label] = {"step": "fit_feed", "why": str(feed_skipped[k])}
        elif k in no_text:
            out[label] = {"step": "fit_feed", "why": "testo non letto"}
        elif k in skipped:
            out[label] = {"step": "fit", "why": f"non giudicato: {skipped[k] or 'saltato'}"}
        elif k in dead:
            out[label] = {"step": "fit", "why": "rimosso dal giudizio"}
        elif k in abrogated:
            out[label] = {"step": "abrogated_out", "why": "abrogato"}
        elif k in records and records[k][1].get("dropped"):
            out[label] = {"step": "records", "why": f"scheda esclusa: {records[k][1]['dropped']}"}
        elif k in capped:
            out[label] = {"step": "grade_cap", "why": "oltre il limite della graduazione"}
        elif label in demoted_by:
            out[label] = {"step": str(demoted_by[label]), "why": "retrocesso e non graduato"}
        elif k in graded and isinstance(graded[k], int) and graded[k] < 2 and k not in records:
            out[label] = {"step": "grading", "why": f"voto {graded[k]}, nessuna scheda"}
        # 79.19.40.39.1 (part 5c): the steps the .39 run left unrecorded -- mostly procedural articles
        elif procedure(label, records.get(k, (label, None))[1]):
            out[label] = {"step": "fit", "why": "procedura: non giudicato"}
        elif k in records:
            out[label] = {"step": "fit", "why": "scheda viva non sottoposta al giudizio"}
        elif k in over_limit:
            out[label] = {"step": "procedural_places", "why": "oltre i posti della ricerca procedurale"}
        elif k in graded and isinstance(graded[k], int):
            out[label] = {"step": "records", "why": f"voto {graded[k]}, nessuna scheda"}
        elif graded or records:
            out[label] = {"step": "grading", "why": "non graduato: fuori dall'insieme graduato"}
        else:
            out[label] = {"step": "", "why": FATE_UNRECORDED}
    return out


def procedure(label: str, rec: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.39.1 (part 5c): an article the fit does not judge by design (opinion_writer.procedure_article)."""
    try:
        from . import opinion_writer
        return opinion_writer.procedure_article(label, rec if isinstance(rec, dict) else None)
    except Exception:           # noqa: BLE001
        return False


def log_fates(state: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """1g: one line «article_fate» per article that did not reach the fit check; the unrecorded ones counted in
    «pool_fates_unrecorded» (to be 0)."""
    got = fates(state)
    for label, fate in got.items():
        _vlog("article_fate", {"article": label, **fate})
    unrecorded = [x for x, v in got.items() if v["why"] == FATE_UNRECORDED]
    state.setdefault("block_counters", {})["pool_fates_unrecorded"] = len(unrecorded)
    _vlog("pool_fates", {"pool": len(state.get("retrieved") or []), "not_judged": len(got),
                         "unrecorded": unrecorded})
    return got


def note_fate(store: Dict[str, Any], labels: Sequence[str], step: str, why: str) -> None:
    """1g: a step that drops articles without a per-article line records them (store: _retrieve's out, later the
    state's «pool_fates»)."""
    fates_ = store.setdefault("pool_fates", {})
    for x in labels:
        fates_.setdefault(str(x), {"step": step, "why": why})
