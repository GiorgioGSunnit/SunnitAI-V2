"""INTERACTIVE_FLOW (default false): a narrative case answered in rounds instead of one parere. Off, or on a request the
router reads as "direct", nothing changes: the single-shot pipeline (defensive_generation._case_analysis_pipeline) is
neither called differently nor edited; this module only imports its parts.

1. analyse_case(): on a narrative case message, the facts (fact_signals: regimes, terms, mediation, the parties with the
   current-owner rule, the procedural tools, the action gate), the frame, retrieval as the pipeline runs it, the topics
   (topic_step) with their articles' texts read once, and the rendered computed block (render_computed). No plan, no
   writing. The whole object is the session's state (new_state), kept in the session's anchors under STATE_KEY with a
   TTL of TTL_HOURS and a version that every later change raises; a follow-up reads no corpus.
2. Round 1 (round1): "Argomenti individuati" (each topic: title, anchor articles, its «da verificare» line), "Fatti
   accertati" (parties with roles, dates, the computed terms), "Da chiarire" (at most MAX_QUESTIONS questions, from the
   unknown fact fields that change a term or a requisite, ranked by how much they change: questions()), and
   INSTRUCTION. State TOPICS_OFFERED.
3. A reply (parse_reply): numbers -> topics, "procedi / ok / vai / genera" -> confirm, "tutti" -> every topic, without a
   model; anything else one bounded JSON call (_REPLY_SYSTEM): the open questions' answers as fact values, an angle (free
   text matched against the topics), corrections to parties and dates. apply_reply() puts them into the facts and
   recomputes the terms, the rules, the requisites and the computed block (recompute()), every change logged.
4. Round 2 (round2): the frame that will be written, ending with CONFIRM_LINE. State FRAME_RESTATED; a confirmation
   -> FRAME_CONFIRMED and the answer; a correction back to 3. "procedi" at round 1 skips round 2.
5. The topic answer (write_answer): a plan on the chosen topics' articles (at most TOPIC_ARTICLES each) and the
   procedural tools' rows; ANSWER_TITLES: Risposta e strategia; Norme applicate ai fatti (the topic's rules quoted,
   rule_quote, each requisite «provato» / «da provare» from the fact fields only: requisite_status); Obiezioni e
   repliche (objections(): the «da verificare» items, tolleranza / ritardo / cortili e giardini for a real action, at
   most MAX_OBJECTIONS, one reply each); Profili processuali (the rendered block, not written); Conclusioni. Then
   TERM_CONSISTENCY (term_consistency), UNSUPPORTED_OUT (unsupported_out: an article with no requisite the facts support
   goes to OTHER_PROFILES_TITLE -- a chosen topic's anchor excepted), the RULE_QUOTE check with the extended verbs, the repetition guard, the citation check
   against the topic set and the block (citation_check), the rubrica stamp with its text check (the 1061 fix:
   RUBRICA_TEXT_CHECK). It ends with "Posso approfondire: <the other topics>". "approfondisci N" answers another topic
   from the cache; "aggiungi che ..." is a new fact: recomputed, and the answer offered again.

v54 (round-1 quality): the topics as topic_step builds them -- no generic rubrica anchor, the frame's unsupported
institutions as "altri profili" (others), every open term a topic, a decided one a fact, gated actions out of the titles;
the questions per topic from its anchor's requisites unknown in the facts (_REQUISITE_FACTS -> _FAMILY), on the client's
side; the writer's requisite statuses enforced (strict_status) and a requisite «da provare» putting every sentence on it
in the conditional (conditional_on_unknown). Every text the rounds show comes from interaction_copy (no model wording).

v60 (INTERACTIVE_CASE_FIRST; the PO's A-H): the first read beside retrieval (case_read), the topics from the graded rows
(topic_groups), round-1 grading limited to two rounds on the embedding prefilter's top N and the chosen topics' rest graded
in the answer step (grade_chosen); always: the procedural facts from the article's text in §4 and against the writer's
sentences (procedural_facts), the client settled before writing (settle_client), the read-back pass (readback), replies
read for their intent with one clarifying question as the fallback (follow_up), closing lines that dictate no string.

Every step is isolated (_isolated): a failure is logged with its traceback (interactive_step_failed) and the turn goes
on without it. The API response carries `interaction` (interaction()): {schema, version, state, round, topics, facts,
questions, chosen, changes, actions}.
"""

import copy
import json
import logging
import os
import re
import time
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import feature_flags
from . import interaction_copy as C
from . import progress
from . import stage_meter            # 79.19.40.48.1 (part 1): single_shot under a session (in_session)
from . import suffixes_full as _suffixes_full     # 79.19.40.55.1 (Repair 3)
from .topic_step import CODE_BOOKS, OPEN_TERM_STATUS

logger = logging.getLogger(__name__)

FLAG = "INTERACTIVE_FLOW"
STATE_KEY = "interactive"
SCHEMA = 1
TTL_HOURS = 24
MAX_QUESTIONS = 5
TOPIC_ARTICLES = 8
MAX_OBJECTIONS = 4
ROW_TEXT_CHARS = 6000           # an article's text kept in the session
NEW_CASE_CHARS = 400            # a narrative this long, in an open interaction, is a new case
_REPLY_TOKENS = 600

TOPICS_OFFERED, FRAME_RESTATED, FRAME_CONFIRMED, ANSWERED = "topics_offered", "frame_restated", "frame_confirmed", "answered"
LINE_OFFERED = "line_offered"   # 79.19.40.69 (LINE_CHOICE): the lines offered, the lawyer's choice awaited (line_choice)
INSTRUCTION = C.INSTRUCTION
CONFIRM_LINE = C.CONFIRM_LINE
ANSWER_TITLES = C.SECTION_TITLES
OTHER_PROFILES_TITLE = C.OTHER_PROFILES_SECTION
CONCLUSIONS_TOKENS = 1000       # v54: +300, so the conclusions' list completes
RULES_TITLE = "REGOLE DELLE NORME DELL'ARGOMENTO"
RULES_TEXT = ("Enuncia la regola di ciascuna norma riportando il comma tra «…» con il suo numero («co. N») o con parole tue "
              "che restano dentro quel comma. Ogni requisito numerato è già segnato «provato» o «da provare» dai fatti: "
              "riporta quello stato, non cambiarlo, non aggiungere requisiti; per un requisito da provare indica la prova "
              "da acquisire.")
PROVATO, DA_PROVARE, NON_RISULTA = C.STATUS_PROVATO, C.STATUS_DA_PROVARE, C.STATUS_NON_RISULTA
CASE_KEY = "_case_text"         # the case as written, in the analysis: what "the case states" is read against


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


# v60: the case-first method (A first read, B topics from the graded rows, G round-1 grading limits)
CASE_FIRST_FLAG = "INTERACTIVE_CASE_FIRST"
ROUND1_GRADE_ROUNDS = 2         # G: expansion rounds; the answer step grades the chosen topics' rest. v60o: never the
                                # kept set's limit -- round 1 grades every candidate the prefilter keeps (grade_kept)
RESERVE_MAX = 12                # G: ungraded rows kept for the answer step (the chosen topics' Sezione / Capo)
# v79.10 (A5): the family gate's dropped retrieval rows graded in shadow after round 1's grading -- recorded only
# (out["family_gate"]["dropped_graded"], the nightly's alarm); off: a proxy count, never graded
FAMILY_SHADOW_GRADE_FLAG = "FAMILY_GATE_SHADOW_GRADE"
FAMILY_SHADOW_MAX = 40          # distinct dropped articles graded in shadow, by retrieval order
FAMILY_SHADOW_STAGE = "family_shadow"   # (review) its round-1 stage: out of round1_llm, its seconds out of total_s


def case_first_enabled() -> bool:
    return feature_flags.enabled(CASE_FIRST_FLAG) or single_shot_enabled()


# v60k: single shot on the case-first pipeline -- one message in, one complete parere out (single_shot); round 1 runs
# inside it, never shown. On, it is the narrative case's path whatever INTERACTIVE_FLOW says (the rounds stay behind it).
SINGLE_SHOT_FLAG = "CASE_FIRST_SINGLE_SHOT"
SINGLE_SHOT_ARTICLES = 15       # the article cap of the single-shot answer (the rounds' TOPIC_ARTICLES: 8)
OPEN_POINTS_ENV = "OPEN_POINTS_MAX"
OPEN_POINTS_MAX = 0             # v60q: no «Punti da precisare» block -- every missing fact «da verificare» where it counts
SINGLE_SHOT_TARGET_S = 240      # the PO's target, logged against (single_shot_timings)
SINGLE_SHOT_TOPICS = 5          # v60n: the topics the single-shot answer covers (covered_topics); the rest, one line each
SINGLE_SHOT_TOPICS_MIN = 3      # v60q: at least this many covered where as many exist (covered_topics)


def single_shot_enabled() -> bool:
    return feature_flags.enabled(SINGLE_SHOT_FLAG)


def turns_on() -> bool:
    """The API's gate: a narrative case goes to this module -- in rounds (INTERACTIVE_FLOW) or single shot."""
    return enabled() or single_shot_enabled()


def single_mode(state: Optional[Dict[str, Any]]) -> bool:
    """The state is a single-shot one (single_shot made it): its answer, its follow-ups."""
    return (state or {}).get("mode") == "single_shot"


def method_notes(state: Optional[Dict[str, Any]]) -> str:
    """v72: under the method, the lawyer's notes di inquadramento of the records (lawyer_method.notes_block) for the
    norms writer; "" otherwise."""
    if not method_mode(state):
        return ""
    from . import lawyer_method
    return lawyer_method.notes_block((state or {}).get("records") or {})


def method_mode(state: Optional[Dict[str, Any]]) -> bool:
    """v70 (LAWYER_METHOD): the single-shot answer with records is written by the lawyer's method, in his ten sections."""
    from . import lawyer_method
    return lawyer_method.enabled() and single_mode(state) and bool((state or {}).get("records")) \
        and not (state or {}).get("method_refused")             # v75: the placeholder thesis -- the standard body


# --- logging and isolation -------------------------------------------------------------------------------------------

def _log(event: str, data: Any, duration_ms: Optional[float] = None, bare: bool = False) -> None:
    """vlog «interactive_<event>»; bare (79.19.40.44, part 1): the event under its own name, as the other steps log
    theirs («charge_fetch», as «frame_call» and «line_step»)."""
    try:
        from .verbose_logger import vlog
        vlog(event if bare else f"interactive_{event}", data, duration_ms)
    except Exception:           # logging never fails a turn
        logger.debug("interactive: %s not logged", event, exc_info=True)


def grade3_cited_log(logs: Any) -> Dict[str, Any]:
    """v79.19.16 (item 2): round 1's grade-3 re-asks (defensive_generation._cited_threes, one per grading call) as one
    log -- {asked, kept, to_2, unanswered, errors, calls, s}."""
    out: Dict[str, Any] = {"asked": 0, "kept": [], "to_2": [], "unanswered": [], "errors": [], "calls": 0, "s": 0.0}
    for log in logs or []:
        if not isinstance(log, dict):
            continue
        out["asked"] += int(log.get("asked") or 0)
        out["calls"] += int(log.get("calls") or 0)
        out["s"] = round(out["s"] + float(log.get("s") or 0), 2)
        for k in ("kept", "to_2", "unanswered", "errors"):
            out[k] += list(log.get(k) or [])
    return out


def _isolated(step: str, run: Callable[[], Any], default: Any = None) -> Any:
    """run(), or default on any exception -- logged with its full traceback (interactive_step_failed). v79.19.36 (E):
    the step's name the traced graph queries carry while it runs (stage_meter.STEP)."""
    from .stage_meter import STEP
    token = STEP.set(step)
    try:
        return run()
    except Exception as exc:
        logger.exception("interactive: step %s failed, going on without it", step)
        _log("step_failed", {"step": step, "error": f"{type(exc).__name__}: {exc}"[:500],
                             "traceback": traceback.format_exc()[-4000:]})
        return default
    finally:
        STEP.reset(token)


# --- the state, in the session ---------------------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _jsonable(value: Any) -> Any:
    def default(obj):
        if isinstance(obj, (set, frozenset)):
            return sorted(obj, key=str)
        return str(obj)
    return json.loads(json.dumps(value, ensure_ascii=False, default=default))


def _label(ref: Sequence[str]) -> str:
    return f"{ref[0]} {ref[1]}"


def _key(ref: Sequence[str]) -> Tuple[str, str]:
    from .topic_step import _code
    return str(ref[0]), _code(ref[1])


def _parse_label(label: str) -> Tuple[str, str]:
    number, _, code = str(label).partition(" ")
    return number, code


_STATUS_KEYS = ("abrogato", "abrogata", "abrogated", "repealed", "soppresso", "status", "stato", "vigenza")


def _compact_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """A pool row as the session keeps it: its article, its section's name, rubrica and text (cut), its document, and
    its simple tags."""
    s, d = row.get("s") or {}, row.get("d") or {}
    out: Dict[str, Any] = {
        "_article": list(row["_article"]) if row.get("_article") else None,
        "s": {k: (str(s.get(k))[:ROW_TEXT_CHARS] if k in ("plain_text", "abstract") else s.get(k))
              for k in ("name", "titolo_articolo", "title", "plain_text", "abstract", *_STATUS_KEYS)      # v79.6: the
              if s.get(k) is not None},                                                                    # status kept
        "d": {k: d.get(k) for k in ("id", "name", "type") if d.get(k) is not None}}
    for k, v in row.items():
        if k.startswith("_") and k != "_article":
            try:
                json.dumps(v)
            except (TypeError, ValueError):
                continue
            out[k] = v
    return out


def _restored_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows or []:
        row = copy.deepcopy(row)
        if row.get("_article"):
            row["_article"] = tuple(row["_article"])
        out.append(row)
    return out


def _restored_analysis(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """The analysis after JSON: the tuples the code compares again tuples."""
    analysis = copy.deepcopy(analysis or {})
    signals = analysis.get("fact_signals") or {}
    for tool in signals.get("tools") or []:
        if isinstance(tool, dict) and tool.get("refs"):
            tool["refs"] = [tuple(r) for r in tool["refs"]]
    return analysis


def active(anchors: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The session's interactive state, unless missing, of another schema or past its TTL."""
    state = (anchors or {}).get(STATE_KEY)
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        return None
    try:
        if datetime.fromisoformat(state["expires"]) < _now():
            return None
    except (KeyError, ValueError, TypeError):
        return None
    return state


def touch(state: Dict[str, Any], why: str) -> Dict[str, Any]:
    """The state one version on, its TTL renewed."""
    state["version"] = int(state.get("version") or 0) + 1
    state["updated"] = _now().isoformat()
    state["expires"] = (_now() + timedelta(hours=TTL_HOURS)).isoformat()
    state.setdefault("history", []).append({"version": state["version"], "why": why, "at": state["updated"]})
    state["history"] = state["history"][-30:]
    return state


def store(anchors: Optional[Dict[str, Any]], state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The session's anchors with the state (or without one). A new case's state replacing an earlier one takes the
    version after it, so the versions of a session only grow."""
    anchors = dict(anchors or {})
    if state is None:
        anchors.pop(STATE_KEY, None)
        return anchors
    old = anchors.get(STATE_KEY) if isinstance(anchors.get(STATE_KEY), dict) else {}
    if old and old.get("created") != state.get("created"):
        state["version"] = max(int(state.get("version") or 0), int(old.get("version") or 0) + 1)
    anchors[STATE_KEY] = _jsonable(state)
    return anchors


# --- routing --------------------------------------------------------------------------------------------------------

def routes_here(message: str) -> bool:
    """A case the router reads as narrative (a "direct" question keeps the old path)."""
    from . import query_router
    try:
        return query_router.classify(message or "", tie_break=False, log=False)["route"] == "narrative"
    except Exception as exc:
        logger.warning("interactive: router failed, the old path: %s", exc)
        return False


def is_new_case(message: str) -> bool:
    return len(message or "") >= NEW_CASE_CHARS and routes_here(message)


# --- 1. the analysis ------------------------------------------------------------------------------------------------

def _signals(analysis: Dict[str, Any]) -> Dict[str, Any]:
    return (analysis or {}).get("fact_signals") or {}


def _facts(analysis: Dict[str, Any]) -> Dict[str, Any]:
    return _signals(analysis).get("facts") or {}


def _areas(analysis: Dict[str, Any]) -> List[str]:
    return (analysis.get("frame") or {}).get("areas") or _signals(analysis).get("areas") or []


def party(analysis: Dict[str, Any]) -> str:
    from . import defensive_generation as dg
    name = str((analysis or {}).get("parte_assistita") or "").strip()
    if not name:
        side = str(_facts(analysis).get("client_side") or "").strip()
        name = re.split(r"\s*[(,]", side)[0] if side else ""
    return dg._stance_party({**(analysis or {}), "parte_assistita": name}) if name else "la parte assistita"


def capped_refs(topics: Sequence[Dict[str, Any]], cap: int = None, records: Optional[Dict[str, Any]] = None,
                dropped: Optional[List[Tuple[str, str]]] = None, available: Optional[set] = None) -> List[Tuple[str, str]]:
    """v57 (C: v55 h5 «2, 3, 5» -> 19 extras): the chosen topics' articles, at most TOPIC_ARTICLES across them -- every
    topic's matched article(s) first, in the topics' order, then the topics' other articles taken in turn. v60f (A4: v59
    c3, 1460 c.c. cut by position): with the records of graded topics, by legal weight instead -- each topic's best
    article first, then the rest by (identified offence, grade, element support: issue_records.support), the position
    only last; dropped gets the articles the cap leaves out."""
    cap = TOPIC_ARTICLES if cap is None else cap
    out: List[Tuple[str, str]] = []
    seen: set = set()

    def put(ref):
        if len(out) < cap and _key(ref) not in seen:
            seen.add(_key(ref))
            out.append(ref)
    if records is not None and any(t.get("grades") for t in topics):
        from . import issue_records

        def score(t, i, ref):
            label = issue_records._label(ref)
            rec = records.get(label) or {}
            grade = rec.get("grade") if rec.get("grade") is not None else (t.get("grades") or {}).get(label)
            return (label in (t.get("offences") or []), int(grade or 0), issue_records.support(rec), -i)
        def candidates(t):          # every graded article of the topic, not only its first TOPIC_ARTICLES
            grades = t.get("grades") or {}
            listed = _topic_refs(t, all_=True) if grades else _topic_refs(t)
            out = [r for r in listed if (not grades or issue_records._label(r) in grades)
                   and (available is None or _key(r) in available or r in _topic_refs(t))]
            return out or _topic_refs(t)
        ranked = [sorted(((score(t, i, r), r) for i, r in enumerate(candidates(t))), key=lambda x: x[0], reverse=True)
                  for t in topics]
        for mine in ranked:
            if mine:
                put(mine[0][1])
        for _, ref in sorted((x for mine in ranked for x in mine[1:]), key=lambda x: x[0], reverse=True):
            put(ref)
        if dropped is not None:
            dropped += [r for mine in ranked for _, r in mine if _key(r) not in seen and r not in dropped]
        return out
    for t in topics:
        for a in [t.get("anchor") or ""] + list(t.get("matched") or []):
            if a and _parse_label(a) in _topic_refs(t, all_=True):
                put(_parse_label(a))
    rest = [[r for r in _topic_refs(t) if _key(r) not in seen] for t in topics]
    for i in range(max((len(x) for x in rest), default=0)):
        for x in rest:
            if i < len(x):
                put(x[i])
    if dropped is not None:
        dropped += [r for t in topics for r in _topic_refs(t) if _key(r) not in seen and r not in dropped]
    return out


def _topic_refs(topic: Dict[str, Any], all_: bool = False) -> List[Tuple[str, str]]:
    """A topic's planned articles (its first TOPIC_ARTICLES; all_: every one listed)."""
    arts = topic.get("articles") or []
    cut = min(TOPIC_ARTICLES, int(topic.get("planned") or len(arts)))       # v57: never the listed-only tail
    return [_parse_label(a) for a in (arts if all_ else arts[:cut])]


# --- v60d: the first read's institutions as searches ------------------------------------------------------------------
# Each institution the first read names is searched in the codes of the case's area (AREA_CODES: the frame's areas'
# families; none known: CIVIL_CODES and the criminal ones) by fact_resolver.resolve -- its rubrica (heading index and
# heading full text) and the code's text full text, within the code. What it finds joins the candidates as an ordinary
# one (no tier, no exemption) and is graded outside the prefilter's cap (grading_limits "prefilter_keep").
AREA_CODES = {"penale": ("c.p.", "c.p.p."), "amministrativo": ("c.p.a.",), "civile": ("c.c.", "c.p.c.")}
FIRST_READ_MAX = 8          # institutions searched, the main line's first
_RESOLVER_TAGS = ("_fact_institution", "_heading_match", "_fact_related", "_tier", "_tier_why")


def area_codes(analysis: Dict[str, Any]) -> List[str]:
    """The codes of the case's areas, in the areas' order (the first area's first)."""
    from . import fact_signals
    out: List[str] = []
    for area in _areas(analysis):
        out += list(AREA_CODES.get(fact_signals.family(area), ()))
    return list(dict.fromkeys(out)) or ["c.c.", "c.p.", "c.p.c.", "c.p.p."]


# v60i (3): the c.p.a. only in an administrative frame -- with c.p.a. units in the graph (article_links) its Titoli and
# Capi reach the index channel and the topic grouping; a case whose frame (or analysis) has no administrative area gets
# no c.p.a. article, unless the user's text names it. Unknown areas: not administrative.
# v60q: the code-area gate, general (area_gate) -- an article of a code outside the frame's area (CODE_FAMILY: c.c.
# outside civile, c.p. and c.p.p. outside penale, c.p.a. outside amministrativo) is a candidate only when a first-read
# institution found it (its row's _first_read), a fired rule or table names it (its topic's anchor or own articles:
# topic_step's "matched") or the user's text names it; otherwise it is one of the «altri profili», never graded nor a
# topic. Each admission logged with its reason. The frame's areas unknown: no gate (logged).
CPA_CODE = "c.p.a."
CODE_FAMILY = {"c.c.": "civile", "c.p.": "penale", "c.p.p.": "penale", "c.p.a.": "amministrativo"}
AREA_OUT_WHY = "fuori dall'area del caso"


def administrative_frame(analysis: Dict[str, Any]) -> bool:
    return "amministrativo" in frame_families(analysis)


def frame_families(analysis: Dict[str, Any]) -> List[str]:
    """The families (civile, penale, amministrativo) of the frame's areas and the analysis' area."""
    from . import fact_signals
    areas = list(_areas(analysis or {})) + [str((analysis or {}).get("area") or "")]
    return sorted({fact_signals.family(a) for a in areas} - {""})


_QUERELA_RE = re.compile(r"\bquerel\w*", re.IGNORECASE)


def frame_party_label(analysis: Dict[str, Any], case: str = "", role: str = "") -> str:
    """v60r (5): the label of the party the action is directed at, from the frame's first area -- penale: «querelato»
    when the case or its facts speak of a querela, else «indagato»; civile: «convenuto»; any other: "". The party's
    extracted role holding the same word gives its ending («convenuta»): never guessed from the name."""
    from . import fact_signals
    areas = list(_areas(analysis or {})) + [str((analysis or {}).get("area") or "")]
    family = next((fact_signals.family(a) for a in areas if fact_signals.family(a)), "")
    if family == "penale":
        said = f"{case or ''}\n{fact_signals._texts(_facts(analysis or {}))}"
        label = C.FRAME_PARTY_LABELS.get("penale_querela" if _QUERELA_RE.search(said) else "penale", "")
    else:
        label = C.FRAME_PARTY_LABELS.get(family, "")
    m = re.search(rf"\b{re.escape(label[:-1])}[oaie]\b", str(role or ""), re.IGNORECASE) if label else None
    return m.group(0).lower() if m else label


def rule_named(rule_topics: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], str]:
    """{article key: the rule or table that names it} -- each fired rule's or table's topic's own articles (anchor and
    matched)."""
    out: Dict[Tuple[str, str], str] = {}
    for t in rule_topics or []:
        for label in [t.get("anchor") or ""] + list(t.get("matched") or []):
            if label:
                out.setdefault(_key(_parse_label(label)), str(t.get("source") or t.get("title") or "regola"))
    return out


def warn_lost_rules(lost: Sequence[str], rule_topics: Sequence[Dict[str, Any]], out: Dict[str, Any],
                    graded: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """v79.19.35 (row 129, the PM's case A): a fired rule's or table's topic attached to no group (topic_groups.
    attach_rules' «lost_rules», read by nothing before) -- warned and logged with its articles (anchor, matched) and
    which of them round 1 graded (graded: the labels); out «lost_rules_detail». Its required articles pass the scope
    gate since row 122."""
    titles = set(str(x) for x in lost or [] if x)
    if not titles:
        return []
    graded = set(graded or ())
    detail = [{"rule": str(t.get("title") or ""), "source": str(t.get("source") or ""),
               "articles": [a for a in dict.fromkeys([t.get("anchor") or ""] + list(t.get("matched") or [])) if a]}
              for t in rule_topics or [] if str(t.get("title") or "") in titles]
    for d in detail:
        d["graded"] = [a for a in d["articles"] if a in graded]
    logger.warning("topic_groups: %d fired rule(s) attached to no topic: %s", len(detail),
                   "; ".join(f"{d['rule']} ({', '.join(d['articles']) or '-'})" for d in detail))
    out["lost_rules_detail"] = detail
    _log("lost_rules", {"rules": detail})
    return detail


def rule_required_labels(analysis: Dict[str, Any]) -> List[str]:
    """v79.19.35 (row 122, the PM's cases): the labels of the articles the fired rules require -- the analysis'
    «rule_required» (defensive_generation._required_rows), else the fired rules' own «requires»; each once."""
    refs = (analysis or {}).get("rule_required") or [ref for rule in _signals(analysis or {}).get("fired") or []
                                                     for ref in rule.get("requires") or []]
    out: List[str] = []
    for ref in refs:
        try:
            out.append(_label(_key(tuple(ref))))
        except Exception:           # noqa: BLE001 -- an unreadable reference: none
            continue
    return list(dict.fromkeys(out))


def rule_required_off_frame(analysis: Dict[str, Any], frame_matters: Any) -> List[str]:
    """v79.19.36.1 (row 166): the labels of rule_required_labels that only fired rules of no family among the frame's
    matters (matter_floor.frame_families; fact_signals.rule_families) require -- [] with no frame matter known."""
    from . import fact_signals, matter_floor
    families = matter_floor.frame_families(frame_matters)
    if not families:
        return []
    own: List[str] = []
    other: List[str] = []
    for rule in _signals(analysis or {}).get("fired") or []:
        keep = bool(fact_signals.rule_families(rule) & families) if rule.get("area") or rule.get("families") else True
        for ref in rule.get("requires") or []:
            try:
                (own if keep else other).append(_label(_key(tuple(ref))))
            except Exception:       # noqa: BLE001 -- an unreadable reference: none
                continue
    return [x for x in dict.fromkeys(other) if x not in own]


def code_scope(rows: Sequence[Dict[str, Any]], case: str, first_read: Optional[Dict[str, Any]],
               anchors: Sequence[str] = (), held: Sequence[str] = ()) -> Dict[str, Any]:
    """v79.12.1: the Capo-scope gate on every book (topic_groups.code_scope_gate) -- the first read's institutions by
    their names and rubricated names (lawyer_method.institution_names of read_institutions), the articles the user
    names and the actions of the modules active on the same input as the answer stage's (lawyer_method.module_input)
    in scope; anchors (the rules' and tables'): kept, never widening the scope. v79.19.3 (row 77, fix 1): held (the
    labels cap_anchors computes -- a row the similar rulings voted, `_vote`; a map hypothesis, `_map`; MIN_RULINGS or
    more similar rulings applying it, `_vote_stats`) kept the same way: what the grade cap would hold is not dropped
    before it; logged «anchors_held». The gate's log with «_rows» (the rows kept) and «modules» (the modules' ids with
    their signal)."""
    from . import defensive_generation as dg, lawyer_method, topic_groups
    insts = read_institutions(first_read) if first_read else []
    mods = lawyer_method.active_modules(lawyer_method.module_input(case, insts)) if insts else []
    named = [_label(_key(r)) for r in dg._refs_in(case or "") if len(r) == 2]
    keep = list(dict.fromkeys(named + [str(a) for m in mods for a in m.get("actions") or []]))
    log: Dict[str, Any] = {"modules": lawyer_method.modules_active(mods), "anchors_held": list(held or ())}
    kept = topic_groups.code_scope_gate(rows, lawyer_method.institution_names(insts), keep, anchors, log,
                                        held=held)
    return {**log, "_rows": kept}


def area_gate(rows: Sequence[Dict[str, Any]], analysis: Dict[str, Any], case: str,
              named_by_rules: Optional[Dict[Tuple[str, str], str]] = None, log: Optional[Dict[str, Any]] = None
              ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(the rows admitted, the rows outside the frame's area for the «altri profili»). log: {"families", "admitted":
    [{article, why}] (an outside article and its reason), "altri_profili": [labels], "off"} filled in."""
    from . import defensive_generation as dg
    log = log if log is not None else {}
    families = frame_families(analysis)
    log["families"] = families
    if not families:
        log["off"] = "areas unknown"
        return list(rows or []), []
    named = {_key(r) for r in dg._refs_in(case or "") if len(r) == 2}
    rules = named_by_rules or {}
    kept, outside = [], []
    for row in rows or []:
        ref = row.get("_article")
        key = _key(ref) if ref and len(ref) == 2 else None
        family = CODE_FAMILY.get(key[1]) if key else None
        if not family or family in families:
            kept.append(row)
            continue
        label = _label(key)
        why = ("nominato dall'utente" if key in named else
               f"istituto della prima lettura «{row['_first_read']}»" if row.get("_first_read") else
               f"regola «{rules[key]}»" if key in rules else
               f"regola «{row['_rule_anchor']}»" if row.get("_rule_anchor") else "")
        if why:
            kept.append(row)
            if label not in {x["article"] for x in log.get("admitted") or []}:
                log.setdefault("admitted", []).append({"article": label, "why": why})
        else:
            outside.append(row)
            if label not in (log.get("altri_profili") or []):
                log.setdefault("altri_profili", []).append(label)
    return kept, outside


ALTERNATIVES_MAX = 3        # v60g (7): the first read's alternative qualifications searched, beyond FIRST_READ_MAX


def read_institutions(read: Dict[str, Any], top: int = FIRST_READ_MAX) -> List[Dict[str, str]]:
    """The first read's institutions, each once: the main line's, then the subordinate's, then the other side's; each
    {"name": its own wording, "rubricated": its name as the code rubricates it (v60e; "" when the read gave none),
    "claim": the hypothesis sentence}. v60g (7): then the alternative qualifications of the same facts (their «perché»
    as the claim, "alternative": True), ALTERNATIVES_MAX of them beyond top. 79.19.38 addendum (B1 (2)): a read made
    twice -- the lines' and the alternatives' institutions both readings give first, then the rest of the union (the
    caps as they are)."""
    alternatives = []
    for a in (read or {}).get("alternatives") or []:
        if a.get("name"):
            alternatives.append({"name": " ".join(str(a["name"]).split()),
                                 "rubricated": " ".join(str(a.get("rubricated") or "").split()),
                                 "claim": str(a.get("why") or ""), "alternative": True,
                                 **({"_one": True} if a.get("readings") else {})})
    # 79.19.38 addendum (B1 (2)): a read made twice -- the alternatives both readings give first (stable), then the
    # others
    alternatives = [{k: v for k, v in a.items() if k != "_one"} for a in sorted(alternatives, key=lambda a: bool(
        a.get("_one")))]
    lines = _line_institutions(read, top)
    framed = (read or {}).get("frame_institution") or {}
    if framed.get("testo"):         # v79.14.0 (CASE_FRAME): the frame's institution first, in the lawyer's words
        name = " ".join(str(framed["testo"]).split())
        lines = [{"name": name, "rubricated": "", "claim": str(framed.get("frase") or ""), "frame": True}] + \
            [x for x in lines if _low(x["name"]) != _low(name)]
    have = {_low(x["name"]) for x in lines}
    return lines + [a for a in alternatives if _low(a["name"]) not in have][:ALTERNATIVES_MAX]


def _line_institutions(read: Dict[str, Any], top: int) -> List[Dict[str, str]]:
    """The lines' institutions, each once, the main line's first. 79.19.38 addendum (B1 (2)): a read made twice (its
    «pair» of two) -- those both readings name first (each in its lines' order), then the rest of the union; the cap
    unchanged."""
    from . import case_read
    rank = {"principale": 0, "subordinata": 1, "controparte": 2}
    hyps = sorted(read.get("hypotheses") or [], key=lambda h: rank.get(h.get("line"), 3))
    seen: Dict[str, Dict[str, str]] = {}
    readings: Dict[str, set] = {}
    for h in hyps:
        rubricated = list(h.get("rubricated") or [])
        for i, inst in enumerate(h.get("institutions") or []):
            key = _low(inst)
            if not key:
                continue
            readings.setdefault(key, set()).update(case_read.readings_of(h))
            if key not in seen:
                seen[key] = {"name": " ".join(str(inst).split()),
                             "rubricated": " ".join(str(rubricated[i]).split()) if i < len(rubricated) else "",
                             "claim": str(h.get("claim") or "")}
    out = list(seen.values())
    if ((read.get("pair") or {}).get("n") or 0) == 2:       # stable: the shared ones first, each group in line order
        out.sort(key=lambda x: 0 if readings.get(_low(x["name"])) == {1, 2} else 1)
    return out[:top]


_NOUN_STOP = set("""della dello delle degli dalla dalle nella nelle sulla sulle alla alle questo questa quello quella
essere avere sono stato stata parte cliente controparte caso fatto fatti quando perché poiché anche ancora sempre
proprio propria dovuto dovuta potrebbe possono deve devono rispetto contro senza""".split())


def claim_nouns(claim: str, top: int = 4) -> str:
    """v60e: the content nouns of a hypothesis sentence (no verb forms, no function words), for a rubrica search."""
    words = [w for w in re.findall(r"[a-zà-ü]{5,}", _low(claim)) if w not in _NOUN_STOP
             and not re.search(r"(?:are|ere|ire|ato|ata|ati|ate|ito|ita|iti|ando|endo|ebbe|ono)$", w)]
    return " ".join(list(dict.fromkeys(words))[:top])


def round_defence(frame: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.19.12 (item 4): the client accused in a penal frame at round 1 -- the request's case frame (its verified
    fields): analysis_step.client_side on its ruolo and the client's party (no posture yet: an unverified side is none),
    analysis_step.penal_frame on its rito, else its article; ANALYSIS_STEP on (the step keeps the set from the lines:
    never_line). {"accused", "side", "why", "penal"}; {} without a frame."""
    from . import analysis_step
    f = (frame or {}).get("frame") if isinstance(frame, dict) else None
    if not isinstance(f, dict):
        return {}
    client = str((f.get("cliente") or {}).get("nome") or "") if isinstance(f.get("cliente"), dict) else ""
    side, why = analysis_step.client_side(f, client)
    claim = f.get("addebito_o_domanda") if isinstance(f.get("addebito_o_domanda"), dict) else {}
    penal = analysis_step.penal_frame(f, str(claim.get("articolo") or ""))
    return {"accused": bool(analysis_step.enabled() and side == analysis_step.SIDE_DEFENCE and penal),
            "side": side, "why": why, "penal": penal}


def co_cited_lead_of(frame: Optional[Dict[str, Any]]) -> str:
    """v79.19.20 (item 4): the lead of round 1's co-cited anchors -- the request's case frame's charge / claim article
    (case_frame.charge_label: its verified article, the first of its charges); "" without one, or with the anchors off
    (co_cited.enabled: OPINION_WRITER, case-first)."""
    from . import case_frame, co_cited
    if not isinstance(frame, dict) or not co_cited.enabled():
        return ""
    return case_frame.charge_label(frame) or ""


def matters_areas(analysis: Dict[str, Any], frame: Optional[Dict[str, Any]], text: str) -> List[Tuple[str, str]]:
    """v79.19.34: a civil pretesa beside a penal frame (analysis_step.frame_matters on the request's frame; a frame
    whose rito is unverified is penal when the case's areas say so -- penal_hint) -- the civil area joins the case's
    areas (the analysis' frame «areas»), so the area gate (frame_families), the first read's codes (area_codes) and the
    topics read the civil code too; logged frame_matters_round1 {matters, areas before / after, claims}. Returns the
    civil matter's claim articles [(article, its «pretese» entry)] -- candidates of their own in round 1 (claim_rows)
    and floored ([] without such a matter)."""
    from . import analysis_step, fact_signals
    f = (frame or {}).get("frame") if isinstance(frame, dict) else None
    before = list(_areas(analysis))
    penal_hint = "penale" in {fact_signals.family(a) for a in before}
    matters = analysis_step.frame_matters(f, text, penal_hint=penal_hint) if isinstance(f, dict) else []
    after = list(before)
    if {"penale", "civile"} <= {m.get("matter") for m in matters} and \
            "civile" not in {fact_signals.family(a) for a in before}:
        after = before + ["civile"]
        if isinstance(analysis.get("frame"), dict):
            analysis["frame"]["areas"] = after
        else:
            analysis["frame"] = {"areas": after}
    claims = [(a, f"pretesa civile: {m.get('entry')}") for m in matters if m.get("matter") == "civile"
              and len(matters) > 1 for a in m.get("articles") or []]
    if len(matters) > 1:
        _log("frame_matters_round1", {"matters": matters, "areas_before": before, "areas_after": after,
                                      "claims": [a for a, _ in claims]})
    return claims


def rito_family(analysis: Dict[str, Any], frame: Optional[Dict[str, Any]]) -> str:
    """v79.19.35 (row 142, the 79.19.33 review): the family of the posture's rito is always among the case's families
    -- the request's frame's rito (its verified «valore», else the intake's; analysis_step.UNKNOWN_RITI none), its
    family (posture.family) joins the areas when the frame's areas lack it, so the area gate never sends the criminal
    articles of a case read as penal to «altri profili» (case C run 2 of 2 Dec: families «civile», rito «penale»).
    .34's two-matter reading (matters_areas) adds the civil area beside a penal frame only. The family added (""
    none), logged rito_family_round1."""
    from . import analysis_step, posture
    f = (frame or {}).get("frame") if isinstance(frame, dict) else None
    rito = (f or {}).get("rito") if isinstance(f, dict) else None
    if not isinstance(rito, dict):
        return ""
    value = next((str(rito.get(k) or "") for k in ("valore", "intake")
                  if str(rito.get(k) or "") and str(rito.get(k)) not in analysis_step.UNKNOWN_RITI), "")
    family = posture.family(value)
    before = frame_families(analysis)
    if not family or family in before:
        return ""
    areas = list(_areas(analysis)) + [family]
    if isinstance(analysis.get("frame"), dict):
        analysis["frame"]["areas"] = areas
    else:
        analysis["frame"] = {"areas": areas}
    _log("rito_family_round1", {"rito": value, "family": family, "families_before": before})
    return family


def verified_matter(frame: Optional[Dict[str, Any]]) -> str:
    """v79.19.11 (items 2, 3): the case frame's verified rito (case_frame: «valore» is set only when its quote is found
    in the text); "" without one."""
    rito = (((frame or {}).get("frame") or {}).get("rito") or {}) if isinstance(frame, dict) else {}
    return str(rito.get("valore") or "") if isinstance(rito, dict) else ""


def first_read_documents(documents: Sequence[Dict[str, Any]], analysis: Dict[str, Any], read: Optional[Dict[str, Any]],
                         frame_matter: str = "") -> Dict[str, Any]:
    """v79.19.11 (item 2): the documents the first read's institutions are searched in -- every primary document
    (corpus_laws.names: document_type «primary»; dottrina and the CCNL never), in order: the codes (the case's area
    codes; v79.19.13: those only -- 79.19.11 added the other codes after them), then the leggi speciali of the families the frame's verified matter
    (special_laws.rito_families) and the first read's words (special_laws.signals on read_text) name, then the rest.
    {"codes": [siglas], "laws": [document dicts], "families": [...], "in_families": n, "rest": n}; the primary names not
    read: the area codes alone, as before ("why")."""
    from . import corpus_laws, defensive_generation as dg, family_gate
    codes = list(area_codes(analysis))
    primary = corpus_laws.names()
    if primary is None:
        return {"codes": codes, "laws": [], "families": [], "in_families": 0, "rest": 0,
                "why": "nomi dei documenti primari non letti: i codici dell'area"}
    wanted = {corpus_laws.norm(n) for n in primary}
    docs, seen = [], set()
    for d in documents or []:
        name = corpus_laws.norm((d or {}).get("name"))
        if name in wanted and name not in seen and d.get("id"):
            seen.add(name)
            docs.append(d)
    # v79.19.13: the area's codes only (79.19.11 added the other codes after them): a word of an institution matched
    # rubriche of every code -- 603-ter c.p., 320 c.p.p., 133 c.p.a. in a payment-order case -- and a first-read hit
    # passes the area gate; no key article of the 12 recall cases came from a code outside the area (79.19.11, 79.19.12)
    code_prefixes = tuple(dg._CODE_PREFIXES[a].lower() for a in family_gate._ORDINARY_CODES)
    laws = [d for d in docs if not corpus_laws.norm(d["name"]).lower().startswith(code_prefixes)]
    families = set(case_families(read, frame_matter))
    mine = [d for d in laws if family_gate.classify(d["name"], d["name"])[0] in families]
    rest = [d for d in laws if d not in mine]
    return {"codes": codes, "laws": mine + rest, "families": sorted(families), "in_families": len(mine),
            "rest": len(rest), "matter": frame_matter}


PENAL_MATTERS = ("penale", "penale_gdp")
CAUTELARE_ARTICLES = {("696", "c.p.c."), ("696-bis", "c.p.c."), ("700", "c.p.c.")}
# v79.19.32: a consumer in the frame -- a party (or the client's role) said to be a consumer, or a counterparty that sells
# or supplies to a client the frame never calls a business (the frame names the seller, the client is its buyer:
# «il venditore -- venditore dello smartphone», the client «ricorrente»)
_CONSUMER_RE = re.compile(r"\bconsumat(?:or|ric)\w*", re.IGNORECASE)
_SELLER_RE = re.compile(r"\b(?:vendit\w*|negozi\w*|sito\b|e-commerce|fornitor\w*|concessionari\w*|rivenditor\w*|"
                        r"produttor\w*|gestor\w*|operator\w*|compagnia|banca|istituto\s+di\s+credito|finanziari\w*|"
                        r"agenzia|tour\s+operator|vettore|professionist\w*)", re.IGNORECASE)
_BUSINESS_CLIENT_RE = re.compile(r"\b(?:impres\w*|societ\w*|aziend\w*|ditta|professionist\w*|partita\s+iva|"
                                 r"commerciant\w*|imprenditor\w*|s\.r\.l\.|s\.p\.a\.|srl|spa)\b", re.IGNORECASE)
# v79.19.32: a seller the case calls private -- no professional on the other side, no consumer contract (the 2 Dec
# measure: «Ho comprato da un privato, Bruno Galli, una barca» had the frame's «venditore della barca» admit the Codice
# del consumo in 4 of 4 runs and lead the line with it; 1495 c.c. graded 1 in 3 of them)
_PRIVATE_SELLER_RE = re.compile(r"\bda\s+(?:un|una)\s+privat[oa]\b|\b(?:tra|fra)\s+privati\b|"
                                r"\bvenditor\w*\s+(?:è\s+)?(?:un\s+|una\s+)?privat[oa]\b|\bprivat[oa]\s+venditor",
                                re.IGNORECASE)
# v79.19.32: a consumer sale's channel in the case's own words (a shop, a website, a dealer, a carrier ...) -- the inferred
# buyer is a consumer only with one of these; the 2 Dec replay of the frame-only inference: 15 of 59 frames, one of them
# a consumer contract (house sales, bank loans, a supplier's injunction, the Agenzia delle entrate, a penal case)
_CONSUMER_CHANNEL_RE = re.compile(r"\bon-?line\b|\bsu\s+internet\b|\b(?:da|su|sul|nel|in)\s+(?:un\s+)?sito\b|"
                                  r"\be-commerce\b|\b(?:da|in|nel|presso)\s+(?:un\s+)?negozio\b|\bconcessionari\w*|"
                                  r"\bcentro\s+commerciale\b|\bsupermercat\w*|\bcompagnia\s+aerea\b|"
                                  r"\boperatore\s+telefonic\w*|\btour\s+operator\b|\bagenzia\s+(?:di\s+)?viaggi\b",
                                  re.IGNORECASE)
# the client's own business in the case's words («per la mia pizzeria»)
_BUSINESS_USE_RE = re.compile(r"\bper\s+(?:la\s+mia|il\s+mio|la\s+nostra|il\s+nostro)\s+(?:pizzeri\w*|ristorant\w*|bar\b|"
                              r"negozi\w*|attivit\w*|aziend\w*|ditt\w*|impres\w*|studio\b|officin\w*|albergo\b|"
                              r"hotel\b|laboratori\w*|societ\w*)|\bsono\s+(?:il|la)\s+titolare\b", re.IGNORECASE)


def penal_case(frame_matter: str, analysis: Optional[Dict[str, Any]] = None) -> bool:
    """v79.19.32: a penal case -- the frame's verified rito, else the area's codes (c.p. among them)."""
    if frame_matter:
        return frame_matter in PENAL_MATTERS
    return "c.p." in set(area_codes(analysis or {}))


def cautelare_article(article: Any) -> bool:
    """v79.19.32: c.p.c. 696, 696-bis or 700 (the procedura cautelare the first read never drops on a civil case)."""
    try:
        return tuple(_key(article)) in CAUTELARE_ARTICLES
    except Exception:           # noqa: BLE001
        return False


def area_code_kept(found: Sequence[Dict[str, Any]], inst: str, civil: bool, area_log: Dict[str, Any]
                   ) -> List[Dict[str, Any]]:
    """v60n: a substantive institution's hits in a procedural code are dropped (its area's substantive code answers it),
    logged area_log[inst]["dropped"]. v79.19.32: on a civil case c.p.c. 696, 696-bis and 700 (cautelare_article) are
    kept, logged «kept_cautelare» -- the rows kept."""
    rows = [r for r in found or [] if r.get("_article")]
    kept = [r for r in rows if civil and cautelare_article(r["_article"])]
    gone = [_label(r["_article"]) for r in rows if r not in kept]
    if gone:
        area_log.setdefault(inst, {"procedural": False})["dropped"] = gone
    if kept:
        area_log.setdefault(inst, {"procedural": False})["kept_cautelare"] = [_label(r["_article"]) for r in kept]
    return kept


def frame_consumer(frame: Optional[Dict[str, Any]], text: str = "") -> str:
    """v79.19.32: the frame's consumer party, as the signal that names it, "" with none -- a party or the client's role
    said to be a consumer («Mario Rossi: consumatore»); else a counterparty that sells or supplies («il venditore:
    venditore») to a client the frame never describes as a business («cliente: acquirente di il venditore»), only when
    the case's text names a consumer sale's channel (online, a website, a shop, a dealer: _CONSUMER_CHANNEL_RE) and
    neither calls the seller private («da un privato», «tra privati») nor puts the purchase to the client's business
    («per la mia pizzeria», «sono il titolare»); never for a penal frame."""
    f = (frame or {}).get("frame") if isinstance((frame or {}).get("frame"), dict) else {}
    if str((f.get("rito") or {}).get("valore") or "").startswith("penale"):
        return ""                               # a penal frame: no consumer contract to admit
    parties = [p for p in f.get("parti") or [] if isinstance(p, dict)]
    role = f.get("ruolo") or {}
    client_words = " ".join([str(role.get("valore") or ""), str(role.get("perche") or "")]
                            + [f"{p.get('nome') or ''} {p.get('ruolo_nel_fatto') or ''}" for p in parties
                               if str(p.get("lato") or "") == "cliente"])
    for p in parties:
        m = _CONSUMER_RE.search(f"{p.get('ruolo_nel_fatto') or ''}")
        if m:
            return f"{p.get('nome') or 'una parte'}: {m.group(0)}"
    if _CONSUMER_RE.search(client_words):
        return "cliente: consumatore"
    text = str(text or "")
    if _BUSINESS_CLIENT_RE.search(client_words) or _PRIVATE_SELLER_RE.search(text) or _BUSINESS_USE_RE.search(text) \
            or not _CONSUMER_CHANNEL_RE.search(text):
        return ""
    for p in parties:
        if str(p.get("lato") or "") == "controparte":
            m = _SELLER_RE.search(f"{p.get('nome') or ''} {p.get('ruolo_nel_fatto') or ''}")
            if m:
                return f"cliente: acquirente di {p.get('nome') or 'la controparte'} ({m.group(0)})"
    return ""


def frame_party_names(frame: Optional[Dict[str, Any]]) -> List[str]:
    """v79.19.29 (E): the names of the verified frame's parties («parti»: the client's among them), in order; [] with no
    frame."""
    f = (frame or {}).get("frame") if isinstance((frame or {}).get("frame"), dict) else {}
    return [str(p.get("nome")) for p in f.get("parti") or [] if isinstance(p, dict) and str(p.get("nome") or "").strip()]


def case_families(read: Optional[Dict[str, Any]], frame_matter: str = "") -> List[str]:
    """v79.19.11 (item 2): the case's registered families -- the frame's verified matter's (special_laws.rito_families)
    and those whose law's signal the first read's words carry (special_laws.signals on read_text), sorted. v79.19.12
    (item 3): the gates read them too (family_gate.context «case_families», for a rito that takes them: civile)."""
    from . import special_laws
    families = set(special_laws.rito_families(frame_matter))
    if read:
        on = special_laws.signals(special_laws.read_text(read))
        families |= {special_laws.family_of(law_id) for law_id, hit in on.items() if hit}
    families.discard("")
    return sorted(families)


LAW_SEARCH_WORKERS = 6          # v79.19.29 (C1): the leggi speciali's per-law rubrica searches at once


FIRST_READ_CHAPTER_PULL = False     # v79.19.36 (F): the first read pulls no Capo / Sezione (row 144: the case analysis')


# v79.19.36 (hole 3, Flav): a first-read institution that is a bare article -- «art. 73», «articolo 73, comma 5», «art.
# 612-bis», a number alone («73»: on the graph it resolved to 72 Depenalizzazione) -- names no law; it resolves only to
# a law of the case's matter (bare_article_keep)
_BARE_ARTICLE_RE = re.compile(
    r"^\s*(?:(?:l['’]\s*)?(?:art(?:icol[oi]|t)?\.?)\s*)?\d+(?:\s*-?\s*(?:bis|ter|quater|quinquies|sexies|septies|octies|"
    r"novies|decies)\b)?(?:\s*,?\s*(?:comma|co\.|c\.)\s*\d+(?:\s*-?\s*(?:bis|ter|quater))?)?\s*[.;:]?\s*$", re.I)
# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the article's suffix by the shared full list (suffixes_full.ALT)
_BARE_ARTICLE_FULL_RE = re.compile(
    r"^\s*(?:(?:l['’]\s*)?(?:art(?:icol[oi]|t)?\.?)\s*)?\d+(?:\s*-?\s*(?:" + _suffixes_full.ALT + r")\b)?"
    r"(?:\s*,?\s*(?:comma|co\.|c\.)\s*\d+(?:\s*-?\s*(?:bis|ter|quater))?)?\s*[.;:]?\s*$", re.I)


def bare_article(item: Dict[str, Any]) -> bool:
    """v79.19.36 (hole 3): the institution names an article and nothing else -- its name (and its rubricated name, when
    it has one) a bare article reference."""
    names = [str(item.get(k) or "") for k in ("name", "rubricated") if str(item.get(k) or "").strip()]
    rx = _BARE_ARTICLE_FULL_RE if _suffixes_full.on() else _BARE_ARTICLE_RE        # 79.19.40.55.1 (Repair 3)
    return bool(names) and all(rx.match(x) for x in names)


def bare_article_keep(searches: Sequence[Dict[str, Any]], pairs: Sequence[Tuple[Dict[str, Any], str]],
                      results: Sequence[Any], light_results: Sequence[Any], text: Optional[str],
                      log: Dict[str, Dict[str, List[str]]]) -> Dict[str, set]:
    """v79.19.36 (hole 3): {bare institution: the keys of its rows to keep} -- the rows of a special law of the case's
    matter (special_laws.signals on the case's words: its signal fires); none of those, the rows of the codes searched
    (the case's own, by its areas); never another law's. log {institution: {"kept", "dropped"}} (labels)."""
    from . import special_laws
    bare = [item["name"] for item in searches if bare_article(item)]
    if not bare:
        return {}
    fired = {k for k, v in special_laws.signals(text or "").items() if v}

    def matter_law(doc: str) -> bool:
        law = special_laws.law_of(doc)
        return bool(law) and law["id"] in fired

    out: Dict[str, set] = {}
    for inst in bare:
        coded: List[Tuple[Tuple[str, str], str]] = []          # (key, document) of the codes' rows
        for (item, code), got in zip(pairs, results):
            if item["name"] == inst and not isinstance(got, Exception) and got:
                coded += [(_key(r["_article"]), code) for r in got[0] or [] if r.get("_article")]
        lawed: List[Tuple[Tuple[str, str], str]] = []
        for item, got in zip(searches, light_results):
            if item["name"] == inst and not isinstance(got, Exception) and got:
                lawed += [(_key(r["_article"]), doc) for doc, found in got[0] for r in found if r.get("_article")]
        kept = [key for key, doc in lawed if matter_law(doc)] or [key for key, _ in coded]
        out[inst] = set(kept)
        log[inst] = {"kept": list(dict.fromkeys(_label(k) for k in kept)),
                     "dropped": list(dict.fromkeys(_label(k) for k, _ in coded + lawed if k not in out[inst]))}
    return out


def first_read_search(driver, database: str, documents: List[Dict[str, Any]], institutions: Sequence[Any],
                      codes: Sequence[str], session=None, resolve=None, text_search=None, index_search=None,
                      user_text: Optional[str] = None, concept_fetch=None, laws: Sequence[Dict[str, Any]] = (),
                      text_many=None, chapter=None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(rows, log): each institution searched in each code (fact_resolver.resolve; jobs on their own graph sessions,
    serially on session without a driver) -- v60e: its rubricated name first, then its own wording, then the nouns of
    its hypothesis sentence, the first that finds rows -- each row tagged _first_read (the institution) and
    _first_read_code, the resolver's tier tags dropped. log: {"institutions", "codes", "hits": {institution: [labels]},
    "tried": {institution: [[query, how, code, n]]}}. v60h (4): the rubrica match missing in a code, (2) the rubricated
    name and the hypothesis' nouns against the code's article texts (fact_resolver.text_channel), (3) both missing, the
    code's institutions index (fact_resolver.index_channel); each row tagged _first_read_channel («rubrica», «testo»,
    «indice»); log "channels": {institution: {label: channel}}. v60n: a substantive institution's hits in a
    procedural code (c.p.p., c.p.c.) are dropped -- its area's substantive code answers it (procedural_institutions);
    log "procedural" (the names) and "area_code" ({institution: {procedural, why, dropped}}). v65: user_text given, the
    rubrica channel is gated (fact_resolver.rubrica_admits: two content words of the name, or a term the user names;
    a generic legal word never alone). v75: a procedural ask («sequestro», «costituirsi parte civile», «querela»)
    resolves through the concepts table (cenni.procedural_refs: sequestro -> 253, 321, 262 c.p.p.; parte civile -> 74-79
    c.p.p.), its rows read by concept_fetch (the graph's), channel «concetto» -- never through a rubrica search, where
    one shared word («Confisca», «Querela») brings any article; log "concepts": {institution: [labels]}.
    v79.19.11 (item 2): laws -- the other primary documents (first_read_documents: the leggi speciali, in order), searched
    after the codes: each institution's rubricated name, name and nouns against each document's rubriche (resolve,
    «solo_rubrica»: the heading and text indexes per document are the codes' channels), then one text channel over the
    documents no rubrica found (text_many: fact_resolver.text_channel_docs); rows tagged as the codes' (_first_read_code
    the document's name); log "laws": [names], "laws_hits": {institution: [labels]}. v79.19.29 (C1): with a driver, the
    leggi speciali's per-law rubrica searches LAW_SEARCH_WORKERS (6) at a time beside the codes' jobs (light_parallel),
    then each institution's text channel -- the rows, tries and order light_job gives one law after another.
    v79.19.35 (row 144): a code's hits all in one chapter bring its other articles (fact_resolver.chapter_rows; chapter
    replaces it, tests), channel «capo», tagged _chapter_candidate -- never a hit; log "chapter": {institution: [labels]}.
    v79.19.36 (F, Flav): no pull from the first read (FIRST_READ_CHAPTER_PULL off) -- only the case analysis'
    resolutions (institution, fact, rule: defensive_generation.chapter_candidates) pull a chapter; Leonardo's query: the
    first read's «via di fatto» and «proprietà» pulled the labour Capo, the rescissione, the affitto and the forme degli
    atti (113 articles). v79.19.36 (hole 3, Flav): an institution that is a bare article («art. 73», bare_article)
    resolves only to a law of the case's matter (bare_article_keep: a special law whose signal the case's words fire;
    none holding it, the codes searched -- the case's own), else to nothing; log "bare_article" {institution: {kept,
    dropped}}. pen_stupefacenti (.35): «art. 73» resolved to the casellario giudiziale's 73 as well as the stupefacenti's,
    and the read's hypothesis made the casellario's the settled charge."""
    from . import cenni, defensive_generation as dg, fact_resolver, topic_groups
    resolve = resolve or fact_resolver.resolve
    text_search = text_search or fact_resolver.text_channel
    index_search = index_search or fact_resolver.index_channel
    chapter = chapter or fact_resolver.chapter_rows
    searches = [{"name": x, "rubricated": "", "claim": ""} if isinstance(x, str) else dict(x) for x in institutions]
    by_concept: Dict[str, List[Tuple[str, str]]] = {}
    for item in searches:
        concept, refs = cenni.procedural_refs(f"{item['name']} {item.get('rubricated') or ''}")
        if refs:
            by_concept[item["name"]] = refs
    concept_rows: List[Dict[str, Any]] = []
    if by_concept:
        fetch = concept_fetch or cenni.graph_tools(lambda: documents)[0]
        wanted = list(dict.fromkeys(ref for refs in by_concept.values() for ref in refs))
        got = _isolated("concept_fetch", lambda: fetch(wanted), []) or []
        have = {_key(r["_article"]): r for r in got if r.get("_article")}
        for inst, refs in by_concept.items():
            for ref in refs:
                row = have.get(_key(ref))
                if row is not None:
                    concept_rows.append({**{k: v for k, v in row.items() if k not in _RESOLVER_TAGS},
                                         "_first_read": inst, "_first_read_code": ref[1],
                                         "_first_read_channel": "concetto"})
        searches = [s for s in searches if s["name"] not in by_concept]
    alternatives = [s["name"] for s in searches if s.get("alternative")]

    def attempts(item):
        out = [(item.get("rubricated"), "rubricato"), (item["name"], "istituto"), (claim_nouns(item.get("claim")), "tesi")]
        seen, kept = set(), []
        for query, how in out:
            if query and _low(query) not in seen:
                seen.add(_low(query))
                kept.append((query, how))
        return kept

    def with_chapter(own, found, inst):         # v79.19.35 (row 144): any channel -- the one chapter's other articles;
        if not FIRST_READ_CHAPTER_PULL:         # v79.19.36 (F): none from the first read -- the case analysis' only
            return found
        more = _isolated("chapter_rows", lambda: chapter(own, found, inst, found[0].get("_first_read_channel", "")),
                         ([], [])) or ([], [])
        return found + [{**r, "_first_read_channel": "capo"} for r in more[0]]

    def job_for(item, code):
        def job(own):
            tried = []
            for query, how in attempts(item):
                got = resolve(own, documents, {"nome": query, "codice": code,
                                               **({"testo_utente": user_text} if user_text is not None else {})})
                found = (got[0] if isinstance(got, tuple) else got) or []
                tried.append([query, how, code, len(found)])
                if found:
                    return with_chapter(own, [{**r, "_first_read_channel": "rubrica"} for r in found], item["name"]), \
                        tried
            query = item.get("rubricated") or item["name"]          # v60h (4): the second and third channels
            nouns = claim_nouns(item.get("claim"))
            for channel, search in (("testo", text_search), ("indice", index_search)):
                try:
                    got = search(own, documents, query, code, nouns)
                except Exception as exc:        # noqa: BLE001 -- a channel failing is a channel missing
                    logger.info("first read search: channel %s failed: %s", channel, exc)
                    got = []
                found = (got[0] if isinstance(got, tuple) else got) or []
                tried.append([query, channel, code, len(found)])
                if found:
                    return with_chapter(own, [{**r, "_first_read_channel": channel} for r in found], item["name"]), \
                        tried
            return [], tried
        return job
    text_many = text_many or fact_resolver.text_channel_docs
    light = [d for d in laws or [] if isinstance(d, dict) and d.get("id") and d.get("name")]

    def light_job(item):                # v79.19.11 (item 2): the leggi speciali, after the codes
        def job(own):
            found_all, tried, missed = [], [], []
            for doc in light:
                got_rows = []
                for query, how in attempts(item):
                    got = resolve(own, [doc], {"nome": query, "codice": doc["name"], "documento": doc,
                                               "solo_rubrica": True,
                                               **({"testo_utente": user_text} if user_text is not None else {})})
                    found = (got[0] if isinstance(got, tuple) else got) or []
                    if found:
                        tried.append([query, how, doc["name"], len(found)])
                        got_rows = [{**r, "_first_read_channel": "rubrica"} for r in found]
                        break
                if got_rows:
                    found_all.append((doc["name"], got_rows))
                else:
                    missed.append(doc)
            if missed:
                query = item.get("rubricated") or item["name"]
                try:
                    got = text_many(own, missed, query, claim_nouns(item.get("claim")))
                except Exception as exc:        # noqa: BLE001 -- a channel failing is a channel missing
                    logger.info("first read search: the leggi speciali's text channel failed: %s", exc)
                    got = []
                rows_t = (got[0] if isinstance(got, tuple) else got) or []
                tried.append([query, "testo", "leggi speciali", len(rows_t)])
                by_doc: Dict[str, List[Dict[str, Any]]] = {}
                for r in rows_t:
                    if r.get("_article"):
                        by_doc.setdefault(str(r["_article"][1]), []).append({**r, "_first_read_channel": "testo"})
                found_all += [(name, by_doc[name]) for name in [d["name"] for d in missed] if name in by_doc]
            return found_all, tried
        return job
    # v79.19.15 (Part A): one job per institution, as 79.19.11 -- item 4's chunked pass measured slower (first-read
    # search 21.0 -> 26.2 s a case on the 12 recall cases), undone
    pairs = [(item, code) for item in searches for code in codes]
    jobs = [job_for(item, code) for item, code in pairs] + ([light_job(item) for item in searches] if light else [])

    def doc_job(item, doc):             # v79.19.29 (C1): one law's rubrica pass for one institution, as light_job's
        def job(own):
            for query, how in attempts(item):
                got = resolve(own, [doc], {"nome": query, "codice": doc["name"], "documento": doc, "solo_rubrica": True,
                                           **({"testo_utente": user_text} if user_text is not None else {})})
                found = (got[0] if isinstance(got, tuple) else got) or []
                if found:
                    return [query, how, doc["name"], len(found)], [{**r, "_first_read_channel": "rubrica"} for r in found]
            return None, []
        return job

    def text_job(item, missed):         # light_job's text channel over the laws no rubrica found
        def job(own):
            query = item.get("rubricated") or item["name"]
            try:
                got = text_many(own, missed, query, claim_nouns(item.get("claim")))
            except Exception as exc:        # noqa: BLE001 -- a channel failing is a channel missing
                logger.info("first read search: the leggi speciali's text channel failed: %s", exc)
                got = []
            return query, (got[0] if isinstance(got, tuple) else got) or []
        return job

    def light_parallel() -> List[Any]:
        """v79.19.29 (C1): light_job's results, its per-law rubrica searches LAW_SEARCH_WORKERS at a time (one job per
        institution and law, each on its own session), then each institution's text channel over the laws it missed --
        the same rows, tries and order as light_job's; an institution with a failed search gets that exception."""
        per = [(i, doc) for i in range(len(searches)) for doc in light]
        got = dg.graph_parallel(driver, database, [doc_job(searches[i], doc) for i, doc in per],
                                workers=LAW_SEARCH_WORKERS)
        out: List[Any] = []
        texts_for: List[Tuple[int, List[Dict[str, Any]]]] = []
        for i in range(len(searches)):
            mine = [(doc, r) for (j, doc), r in zip(per, got) if j == i]
            failed = next((r for _, r in mine if isinstance(r, Exception)), None)
            if failed is not None:
                out.append(failed)
                continue
            found_all = [(doc["name"], r[1]) for doc, r in mine if r[1]]
            tried = [r[0] for _, r in mine if r[1]]
            missed = [doc for doc, r in mine if not r[1]]
            out.append((found_all, tried))
            if missed:
                texts_for.append((i, missed))
        texts = dg.graph_parallel(driver, database, [text_job(searches[i], missed) for i, missed in texts_for])
        for (i, missed), r in zip(texts_for, texts):
            if isinstance(r, Exception):
                out[i] = r
                continue
            query, rows_t = r
            found_all, tried = out[i]
            tried.append([query, "testo", "leggi speciali", len(rows_t)])
            by_doc: Dict[str, List[Dict[str, Any]]] = {}
            for row in rows_t:
                if row.get("_article"):
                    by_doc.setdefault(str(row["_article"][1]), []).append({**row, "_first_read_channel": "testo"})
            found_all += [(name, by_doc[name]) for name in [d["name"] for d in missed] if name in by_doc]
        return out
    results = []
    if driver is not None and light and callable(getattr(driver, "session", None)):
        # v79.19.29 (C1): the codes' searches as before, the leggi speciali's beside them (light_parallel)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="first_read") as both:
            codes_f = both.submit(dg.graph_parallel, driver, database, jobs[:len(pairs)])
            light_f = both.submit(light_parallel)
            results = list(codes_f.result()) + list(light_f.result())
    elif driver is not None:
        results = dg.graph_parallel(driver, database, jobs)
    if not results and session is not None:
        results = []
        for job in jobs:
            try:
                results.append(job(session))
            except Exception as exc:        # noqa: BLE001 -- one search failing is no search
                results.append(exc)
    light_results = results[len(pairs):]
    results = results[:len(pairs)]
    bare_log: Dict[str, Dict[str, List[str]]] = {}
    keep_bare = bare_article_keep(searches, pairs, results, light_results, user_text, bare_log)    # v79.19.36 (3)
    rows: List[Dict[str, Any]] = []
    hits: Dict[str, List[str]] = {item["name"]: [] for item in searches}
    tried: Dict[str, List[list]] = {item["name"]: [] for item in searches}
    channels: Dict[str, Dict[str, str]] = {item["name"]: {} for item in searches}
    chapter_log: Dict[str, List[str]] = {}
    seen = set()
    civil = "c.c." in set(codes or ()) and "c.p." not in set(codes or ())      # v79.19.32: a civil case's codes
    procedural, area_log = procedural_institutions(searches, pairs, results)          # v60n: area-code priority
    for (item, code), got in zip(pairs, results):
        inst = item["name"]
        if isinstance(got, Exception) or not got:
            continue
        found, attempts_made = got
        tried[inst] += attempts_made
        if code in topic_groups.PROCEDURAL_CODES and inst not in procedural:
            found = area_code_kept(found, inst, civil, area_log)      # v79.19.32: the procedura cautelare stays
            if not found:
                continue
        for row in found or []:
            if not row.get("_article") or (inst in keep_bare and _key(row["_article"]) not in keep_bare[inst]):
                continue
            row = {k: v for k, v in row.items() if k not in _RESOLVER_TAGS}
            row["_first_read"], row["_first_read_code"] = inst, code
            row.setdefault("_first_read_channel", "rubrica")
            key = _key(row["_article"])
            if row.get("_chapter_candidate"):           # v79.19.35 (row 144): a candidate, never the institution's hit
                if _label(key) not in chapter_log.setdefault(inst, []):
                    chapter_log[inst].append(_label(key))
            elif _label(key) not in hits[inst]:
                hits[inst].append(_label(key))
                channels[inst][_label(key)] = row["_first_read_channel"]
            if key not in seen:
                seen.add(key)
                rows.append(row)
            elif not row.get("_chapter_candidate"):     # v79.19.35: another institution's hit -- the hit's row
                rows = [row if r.get("_chapter_candidate") and _key(r["_article"]) == key else r for r in rows]
    laws_hits: Dict[str, List[str]] = {}
    for item, got in zip(searches, light_results):      # v79.19.11 (item 2): the leggi speciali's, after the codes'
        inst = item["name"]
        if isinstance(got, Exception) or not got:
            continue
        found_all, attempts_made = got
        tried[inst] += attempts_made
        for doc_name, found in found_all:
            for row in found:
                if not row.get("_article") or (inst in keep_bare and _key(row["_article"]) not in keep_bare[inst]):
                    continue
                row = {k: v for k, v in row.items() if k not in _RESOLVER_TAGS}
                row["_first_read"], row["_first_read_code"] = inst, doc_name
                key = _key(row["_article"])
                if _label(key) not in hits[inst]:
                    hits[inst].append(_label(key))
                    channels[inst][_label(key)] = row["_first_read_channel"]
                    laws_hits.setdefault(inst, []).append(_label(key))
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
    for item in searches:               # the anchoring looks the hits up by either name
        if item.get("rubricated"):
            hits.setdefault(item["rubricated"], hits[item["name"]])
            tried.setdefault(item["rubricated"], tried[item["name"]])
    concepts_log: Dict[str, List[str]] = {}
    for row in concept_rows:            # v75: the procedural asks, by the concepts table
        key, inst = _key(row["_article"]), row["_first_read"]
        concepts_log.setdefault(inst, []).append(_label(key))
        hits.setdefault(inst, []).append(_label(key))
        channels.setdefault(inst, {})[_label(key)] = "concetto"
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows, {"institutions": [s["name"] for s in searches] + list(by_concept), "alternatives": alternatives,
                  "concepts": concepts_log,
                  "rubricated": {s["name"]: s.get("rubricated") for s in searches if s.get("rubricated")},
                  "codes": list(codes), "hits": hits, "tried": tried, "channels": channels,
                  "laws": [d["name"] for d in light], "laws_hits": laws_hits, "chapter": chapter_log,
                  **({"bare_article": bare_log} if bare_log else {}),            # v79.19.36 (hole 3)
                  "procedural": sorted(procedural | {s.get("rubricated") for s in searches
                                                     if s["name"] in procedural and s.get("rubricated")}),
                  "area_code": area_log}


def procedural_institutions(searches: Sequence[Dict[str, Any]], pairs: Sequence[tuple], results: Sequence[Any]
                            ) -> Tuple[set, Dict[str, Dict[str, Any]]]:
    """v60n: (the names of the procedural institutions, the log): an institution is procedural when its name or its
    rubricated name says so (topic_groups.procedural), or when its rubrica hits (channel «rubrica») are all in a
    procedural code -- the store rubricates it there only."""
    from . import topic_groups
    rubrica_codes: Dict[str, set] = {}
    for (item, code), got in zip(pairs, results):
        if isinstance(got, Exception) or not got:
            continue
        if any(r.get("_first_read_channel", "rubrica") == "rubrica" for r in got[0] or []):
            rubrica_codes.setdefault(item["name"], set()).add(code)
    out, log = set(), {}
    for item in searches:
        inst = item["name"]
        if topic_groups.procedural(inst) or topic_groups.procedural(item.get("rubricated")):
            out.add(inst)
            log[inst] = {"procedural": True, "why": "nome"}
        elif rubrica_codes.get(inst) and rubrica_codes[inst] <= set(topic_groups.PROCEDURAL_CODES):
            out.add(inst)
            log[inst] = {"procedural": True, "why": f"rubrica solo in {', '.join(sorted(rubrica_codes[inst]))}"}
    return out, log


CUTTING_SHARE = 0.8         # v60d: of the prefilter's N kept, more than this share graded 2+: the prefilter is cutting


GRADE_CAP = 80           # v79.8 (A2): the articles round 1 grades, at most; v79.19.9 (C, row 109): 30 -> 50 -- below
#                          GRADE_PREFILTER_N (50, defensive_generation) nothing else moves; the cost is logged
#                          (grading_calls: calls, grading_s; grade_funnel: cap); v79.19.14 (b): 50 -> 80, round 1's
#                          prefilter at least the cap (round1_prefilter_n), the grading's seconds in grade_funnel too
# 79.19.40.31 (part 5): the cap a setting -- GRADE_CAP (default GRADE_CAP, 80); not a number or below 1: 80
GRADE_CAP_SETTING = "GRADE_CAP"


def grade_cap_n() -> int:
    """79.19.40.31 (part 5): the env GRADE_CAP (default 80, the constant); not a number or below 1: 80."""
    raw = os.getenv(GRADE_CAP_SETTING)
    if raw is None or not str(raw).strip():
        return GRADE_CAP
    try:
        n = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not a number: %d", GRADE_CAP_SETTING, raw, GRADE_CAP)
        return GRADE_CAP
    return n if n > 0 else GRADE_CAP


def round1_prefilter_n() -> int:
    """v79.19.14 (b): round 1's embedding prefilter -- GRADE_PREFILTER_N, raised to the grade cap (79.19.40.31:
    grade_cap_n) so the cap alone decides what round 1 grades (79.19.9: the cap below the prefilter); 0 or less (no
    prefilter) stays."""
    from . import defensive_generation as dg
    n = dg.grade_prefilter_n()
    return max(n, grade_cap_n()) if n > 0 else n


# 79.19.40.20 (item 1, GRADE_CAP_BY_RANK, default true): the grade cap's free slots filled in the fused ranking's order
# (_fused_rank, ties by the article id; a row no search ranked after every ranked one, in its place) -- the evidence
# tier, the reranker's place and a gate's demotion no longer reorder them. The reserved slots unchanged (grading_keep:
# the articles the case names, the rules' and tables' anchors, the first read's hits, the rito's procedure, the
# charge's co-cited anchors, the claim articles; cap_anchors: the similar rulings' and the rule topics'). The grader
# then grades the cap's set and no other (cap_labels): GATES_DEMOTE's demoted rows past the cap stay ungraded, as the
# embedding prefilter's cut leaves them -- it no longer picks the graded ones among them. Off: 79.19.40.19's order.
GRADE_CAP_BY_RANK_FLAG = "GRADE_CAP_BY_RANK"


def grade_cap_by_rank() -> bool:
    return feature_flags.enabled(GRADE_CAP_BY_RANK_FLAG, True)


def _fused_order(row: Dict[str, Any], position: int) -> tuple:
    """79.19.40.20: (fused rank, article id, position) -- no demotion, no tier, no reranker."""
    from . import evidence_tiers
    fused = row.get("_fused_rank")
    if isinstance(fused, (int, float)):
        return (fused, evidence_tiers.ref_key(_key(row["_article"])), position)
    return (10 ** 6, ("", 0, ""), position)


def _cap_rank(rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Any]:
    """{article key: its best fused rank over its rows} (None: no search ranked it)."""
    out: Dict[Tuple[str, str], Any] = {}
    for r in rows or []:
        if not r.get("_article"):
            continue
        k, fused = _key(r["_article"]), r.get("_fused_rank")
        if isinstance(fused, (int, float)) and (out.get(k) is None or fused < out[k]):
            out[k] = fused
        else:
            out.setdefault(k, None)
    return out


# 79.19.40.21 (item 1, GRADE_TOP_RANK_N, default 15; 0: off): the top N articles of the fused ranking that passed the
# gates (no gate's demotion mark) are graded beside the cap's set, whatever the reserved slots hold -- on a real run the
# reserved slots took all 80 and the article ranked 1st, brought by four channels, was cut. Logged grade_top_rank
# {n, added}; grade_funnel «top_rank_added»; the article trace marks them («graded_by_rank»).
GRADE_TOP_RANK_SETTING = "GRADE_TOP_RANK_N"
GRADE_TOP_RANK_DEFAULT = 15


def grade_top_rank_n() -> int:
    """GRADE_TOP_RANK_N (default 15): the fused ranking's top articles always graded; 0 or less: none."""
    raw = os.getenv(GRADE_TOP_RANK_SETTING)
    try:
        n = int(str(raw).strip()) if raw is not None and str(raw).strip() else GRADE_TOP_RANK_DEFAULT
    except ValueError:
        logger.warning("%s=%r is not a number: %d", GRADE_TOP_RANK_SETTING, raw, GRADE_TOP_RANK_DEFAULT)
        n = GRADE_TOP_RANK_DEFAULT
    return max(0, n)


def top_rank_rows(rows: Sequence[Dict[str, Any]], kept: Sequence[Dict[str, Any]], n: int
                  ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """79.19.40.21 (item 1): (the rows of the fused ranking's top n articles among those that passed the gates -- a
    fused rank, no «_demoted» mark -- that the cap's set (kept) leaves out, their labels in rank order). Ties by the
    article id (_fused_order)."""
    if n <= 0:
        return [], []
    have = {_key(r["_article"]) for r in kept or [] if r.get("_article")}
    order = sorted(((i, r) for i, r in enumerate(rows or []) if r.get("_article")
                    and isinstance(r.get("_fused_rank"), (int, float)) and not r.get("_demoted")),
                   key=lambda x: _fused_order(x[1], x[0]))
    top = list(dict.fromkeys(_key(r["_article"]) for _, r in order))[:n]
    added = [k for k in top if k not in have]
    return [r for r in rows or [] if r.get("_article") and _key(r["_article"]) in set(added)], \
        [_label(k) for k in added]


def grade_cap(rows: Sequence[Dict[str, Any]], keep: Sequence[str], cap: Optional[int] = None, anchors: Sequence[str] = (),
              reranked: Optional[Dict[Tuple[str, str], int]] = None, by_rank: Optional[bool] = None
              ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """v79.8 (A2): the rows the applicability grading reads -- every row of a kept label (grading_keep: the articles
    the user names, the rules' and tables' anchors, the first read's institution articles: always inside the cap),
    then the others by the retrieval's rank until cap articles. (rows, {"kept": n, "dropped": [labels]}). v79.10.4
    (D2): anchors (cap_anchors: what the similar rulings point to, the anchor's own section) are inside the cap too,
    whatever their rank; "anchors_kept" lists those the rank alone would have dropped. v79.19.13: the others in the
    evidence tiers' order (evidence_tiers, Rule 1: T1, then T2, then the rest, each by rank) -- the rank alone dropped
    T2 articles, found by two channels or applied by the similar rulings (633/642 c.p.c., 27-28 L. 392/1978);
    "evidenced_kept" lists those the rank alone would have dropped, "evidenced_dropped" the T1/T2 still past the cap
    (target none). Rows without a tier: by rank, as before. v79.19.25 (RERANK_CANDIDATES): reranked ({label key:
    position}, rerank_candidates) takes the retrieval rank's place within each tier -- a demoted row still after every
    undemoted one, a row the reranker did not score after every scored one, the rank breaking ties; the kept labels
    and the anchors as before. 79.19.40.20 (GRADE_CAP_BY_RANK; by_rank None: the switch): the others in the fused
    ranking's order (_fused_order), tier and reranker aside. The log, either way: «by_rank», «reserved» (the kept
    labels and anchors among the rows), «cut» {label: {rank, tier, demoted, rerank}} of each article past the cap and
    «last_in» {article, rank} -- the last article the free slots took (None: the reserved filled the cap)."""
    from . import evidence_tiers
    cap = grade_cap_n() if cap is None else cap        # 79.19.40.31 (part 5): the setting
    fused_first = grade_cap_by_rank() if by_rank is None else bool(by_rank)

    def chosen_by(want: set, order: Sequence[Tuple[tuple, Dict[str, Any]]]) -> List[Tuple[str, str]]:
        picked = [k for k in dict.fromkeys(_key(r["_article"]) for _, r in order) if k in want]
        for _, r in order:
            k = _key(r["_article"])
            if len(picked) >= cap:
                break
            if k not in picked:
                picked.append(k)
        return picked
    want = {_key(_parse_label(x)) for x in keep or ()}
    held = {_key(_parse_label(x)) for x in anchors or ()}
    ranked = [(_rank_of(r, i), r) for i, r in enumerate(rows or []) if r.get("_article")]
    by_rank_order = sorted(ranked, key=lambda x: x[0])
    if fused_first:
        order = sorted(ranked, key=lambda x: _fused_order(x[1], x[0][2]))
    elif reranked:
        last = len(reranked)
        order = sorted(ranked, key=lambda x: (evidence_tiers.tier(x[1]) or evidence_tiers.T3,
                                              1 if x[1].get("_demoted") else 0,
                                              reranked.get(_key(x[1]["_article"]), last)) + x[0])
    else:
        order = sorted(ranked, key=lambda x: (evidence_tiers.tier(x[1]) or evidence_tiers.T3,) + x[0])
    chosen = chosen_by(want | held, order)
    by_rank = set(chosen_by(want, order)) if held else set(chosen)
    kept = set(chosen)
    rank_alone = set(chosen_by(want | held, by_rank_order))
    evidenced = {_key(r["_article"]) for _, r in ranked if evidence_tiers.evidenced(r)}
    out = [r for r in rows or [] if not r.get("_article") or _key(r["_article"]) in kept]
    dropped = list(dict.fromkeys(_label(_key(r["_article"])) for r in rows or []
                                 if r.get("_article") and _key(r["_article"]) not in kept))
    saved = [_label(k) for k in chosen if k in held and k not in want and k not in by_rank]
    log = {"kept": len(kept), "dropped": dropped, "anchors_kept": saved}
    # 79.19.40.20 (item 1c): each article past the cap with its fused rank, and the last one the free slots took
    present = {_key(r["_article"]) for _, r in ranked}
    reserved = [k for k in dict.fromkeys(_key(r["_article"]) for _, r in order) if k in (want | held)]
    fused = _cap_rank(rows)
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for _, r in ranked:
        k = _key(r["_article"])
        entry = best.setdefault(k, {"tier": evidence_tiers.tier(r), "demoted": [], "rerank": (reranked or {}).get(k)})
        if evidence_tiers.tier(r) and (entry["tier"] is None or evidence_tiers.tier(r) < entry["tier"]):
            entry["tier"] = evidence_tiers.tier(r)
        marks = r.get("_demoted") or []
        entry["demoted"] = list(dict.fromkeys(entry["demoted"] + ([marks] if isinstance(marks, str) else list(marks))))
    free = [k for k in chosen if k not in set(reserved)]
    log.update(by_rank=fused_first, reserved=len([k for k in reserved if k in present]),
               cut={_label(k): {"rank": fused.get(k), **best.get(k, {})}
                    for k in dict.fromkeys(_key(r["_article"]) for r in rows or [] if r.get("_article"))
                    if k not in kept},
               last_in={"article": _label(free[-1]), "rank": fused.get(free[-1])} if free else None)
    if evidenced:
        log["evidenced_kept"] = [_label(k) for k in chosen if k in evidenced and k not in rank_alone]
        log["evidenced_dropped"] = [x for x in dropped if _key(_parse_label(x)) in evidenced]
    return out, log


# v79.19.25: the reranker orders the candidate pool before the grade cap (RERANK_CANDIDATES, default off; scripts/
# serve_test.sh: on). Each candidate article -- its rubrica and the first RERANK_TEXT_CHARS of its text -- scored against
# the case's text (its first RERANK_QUERY_CHARS) by the reranker service (reranker.score: the legacy chat path's
# client, RERANKER_URL / RERANKER_MODEL), every article of a case in at most RERANK_REQUESTS requests, all back within
# RERANK_TIMEOUT_S; grade_cap then orders by the score within each tier. Late, failed or incomplete: today's order,
# logged rerank_candidates.fallback. The kept labels and the anchors pass as before; the cap, the grader and the fit
# unchanged.
RERANK_CANDIDATES_FLAG = "RERANK_CANDIDATES"
RERANK_TEXT_CHARS = 1500
RERANK_QUERY_CHARS = 4000
RERANK_TIMEOUT_S = 5.0
RERANK_REQUESTS = 2


def rerank_candidates_enabled() -> bool:
    return feature_flags.enabled(RERANK_CANDIDATES_FLAG)


def rerank_document(row: Dict[str, Any]) -> str:
    """The text a candidate is scored on: «Art. <label> -- <rubrica>», then its first RERANK_TEXT_CHARS characters."""
    from . import article_text
    s = row.get("s") or {}
    rubrica = article_text.heading(s) if hasattr(s, "get") else ""
    text = " ".join(str((s.get("plain_text") if hasattr(s, "get") else "") or "").split())[:RERANK_TEXT_CHARS]
    head = f"Art. {_label(_key(row['_article']))}" + (f" — {rubrica}" if rubrica else "")
    return f"{head}\n{text}" if text else head


def rerank_candidates(rows: Sequence[Dict[str, Any]], case: str, keep: Sequence[str] = (), anchors: Sequence[str] = (),
                      score: Optional[Callable[..., List[float]]] = None) -> Optional[Dict[Tuple[str, str], int]]:
    """v79.19.25: {label key: position by the reranker's score} for every candidate article of the rows (one text per
    article: its best-ranked row's), or None -- nothing to score, or the reranker late, failing or incomplete (logged
    rerank_candidates.fallback: grade_cap keeps today's order). Logged rerank_candidates: {n, seconds, moved_into_cap,
    moved_out_of_cap} -- the articles the order brings inside the cap and those it leaves out, against today's order.
    score(query, documents, timeout=, requests_max=) replaces the service (tests)."""
    from . import reranker
    order = sorted(((_rank_of(r, i), r) for i, r in enumerate(rows or []) if r.get("_article")), key=lambda x: x[0])
    first: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for _, r in order:
        first.setdefault(_key(r["_article"]), r)
    if not first:
        return None
    keys = list(first)
    t0 = time.time()
    from . import channel_guard

    def scored() -> List[float]:
        got = (score or reranker.score)(" ".join(str(case or "").split())[:RERANK_QUERY_CHARS],
                                        [rerank_document(first[k]) for k in keys],
                                        timeout=RERANK_TIMEOUT_S, requests_max=RERANK_REQUESTS)
        if len(got) != len(keys):
            raise ValueError(f"{len(got)} scores for {len(keys)} articles")
        return got
    try:
        # 79.19.40.18 (part 1): late or failed, asked once more; the second failure one channel_missing line
        scores = channel_guard.retried("rerank_candidates", scored)
    except Exception as exc:            # noqa: BLE001 -- today's order
        _log("rerank_candidates.fallback", {"n": len(keys), "seconds": round(time.time() - t0, 2),
                                            "error": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    seconds = round(time.time() - t0, 2)
    from . import evidence_tiers          # 79.19.40.17 (part B3): a tie broken by the article id
    ranked = sorted(range(len(keys)), key=lambda i: (-scores[i], evidence_tiers.ref_key(keys[i]), i))
    positions = {keys[i]: n for n, i in enumerate(ranked)}
    before = {_key(r["_article"]) for r in grade_cap(rows, keep, anchors=anchors)[0] if r.get("_article")}
    after = {_key(r["_article"]) for r in grade_cap(rows, keep, anchors=anchors, reranked=positions)[0]
             if r.get("_article")}
    _log("rerank_candidates", {"n": len(keys), "seconds": seconds,
                               "moved_into_cap": [_label(k) for k in keys if k in after - before],
                               "moved_out_of_cap": [_label(k) for k in keys if k in before - after]})
    return positions


GENERAL_PART_BY = {"_map": "mappa delle sentenze", "_vote": "voto delle sentenze", "_first_read": "prima lettura"}


def general_part_evidenced(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """v79.19.15 (item 3): {label: by} for the general-part rows (analysis_step.in_defence_set) the rulings map
    («_map»: a confirmed map hypothesis; «_vote»: voted by the similar rulings) or the first read («_first_read»)
    brought -- an accused's general part kept as records; one the vector search alone found is not (79.19.14: 83 kept
    over three penal cases, 10 of the 13 at the writer noise)."""
    from . import analysis_step
    out: Dict[str, str] = {}
    for r in rows or []:
        if not r.get("_article"):
            continue
        label = _label(_key(r["_article"]))
        if label in out or not analysis_step.in_defence_set(label):
            continue
        by = next((why for tag, why in GENERAL_PART_BY.items() if r.get(tag)), "")
        if by:
            out[label] = by
    return out


def own_families(rito: str, case_fams: Sequence[str]) -> List[str]:
    """v79.19.15 (item 1): the case's own families -- the register's families of its rito (special_laws.rito_families;
    rito_procedure.rito_of: the frame's verified rito, else the text's) and, for a rito that takes them (civile), the
    case's registered families (case_families)."""
    from . import special_laws
    out = list(special_laws.rito_families(rito))
    if special_laws.takes_case_families(rito):
        out += [f for f in case_fams or () if f and f not in out]
    return out


# v79.19.15 (item 5): the frame's own queries -- one per quesito, one for the pretesa / addebito sentence -- against the
# primary Sections' vector index only (defensive_generation._CASE_POOL_PRIMARY_INDEX), FRAME_QUERY_K refs each (env
# FRAME_QUERY_K; 0: none), merged into round 1 before the gates (tag _frame_query). Today's vector query is the case
# as a whole; these ask what the frame says the case is about.
FRAME_QUERY_K = 10
FRAME_QUERIES_MAX = 6           # quesiti read (the addebito's sentence besides)
FRAME_QUERY_OVERFETCH = 3       # the index asked for k x this, so k article refs survive the name and code filters
FRAME_ADDEBITO = "addebito"     # the addebito's query's kind (frame_queries)


def frame_query_k() -> int:
    try:
        return max(0, int(os.getenv("FRAME_QUERY_K", str(FRAME_QUERY_K))))
    except ValueError:
        return FRAME_QUERY_K


def frame_queries(frame: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """v79.19.15 (item 5): [(kind, text)] -- each verified quesito («quesito 1», ...; at most FRAME_QUERIES_MAX), then the
    principal pretesa / addebito's sentence («addebito»: its frase, else its descrizione); each text once, three words
    at least; [] with no frame (CASE_FRAME off, a failed read)."""
    from . import case_frame
    f = (frame or {}).get("frame") if isinstance(frame, dict) else None
    if not isinstance(f, dict):
        return []
    out: List[Tuple[str, str]] = []
    seen: set = set()

    def add(kind: str, text: Any) -> None:
        t = " ".join(str(text or "").split())
        if len(t.split()) >= 3 and t.lower() not in seen:
            seen.add(t.lower())
            out.append((kind, t))
    for i, q in enumerate(list(f.get("quesiti") or [])[:FRAME_QUERIES_MAX], 1):
        add(f"quesito {i}", q.get("testo") if isinstance(q, dict) else q)
    charges = case_frame._addebiti(f)
    if charges:
        add(FRAME_ADDEBITO, charges[0].get("frase") or charges[0].get("descrizione"))
    return out


def frame_query_rows(session, documents: List[Dict[str, Any]], store, rows: List[Dict[str, Any]],
                     queries: Sequence[Tuple[str, str]], out: Dict[str, Any], embed=None, fetch=None
                     ) -> List[Dict[str, Any]]:
    """v79.19.15 (item 5): the rows with the frame queries' hits -- each query embedded (one embed_documents call;
    embed: tests), the primary index asked for its nearest Sections, FRAME_QUERY_K article refs kept per query (codes and
    laws by name: defensive_generation._clean_refs); a candidate already there tagged «_frame_query» (the query's kind),
    a new one read from the graph (fetch: defensive_generation._fetch_any) and added at its place in its query's list
    (_fused_rank 1..k, its best over the queries -- the grade cap orders by it inside a tier), tagged too. Logged
    frame_query {index, k, queries [{kind, text, refs}], tagged, added, missing, errors, embed_s, search_s, s};
    out["frame_query"] the same. No query, k 0: rows as given. v79.19.35.2 (row 150): a row the addebito's query found
    (whatever its best kind) tagged «_frame_addebito» too (addebito_floor; logged «addebito»)."""
    from . import article_text, defensive_generation as dg
    k = frame_query_k()
    if not queries or k <= 0:
        return list(rows)
    t0 = time.time()
    index = (dg._CASE_POOL_PRIMARY_INDEX or "").strip()
    log: Dict[str, Any] = {"index": index, "k": k, "queries": [], "tagged": [], "added": [], "missing": [],
                           "errors": {}}
    try:
        vectors = list((embed or dg.embedding_model.embed_documents)([t for _, t in queries]))
    except Exception as exc:        # noqa: BLE001 -- no embedding: no frame query, round 1 as before
        log["errors"]["embedding"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        vectors = []
    log["embed_s"] = round(time.time() - t0, 2)
    t1 = time.time()
    best: Dict[Tuple[str, str], Tuple[int, str, tuple]] = {}
    by_addebito: set = set()
    for (kind, text), vector in zip(queries, vectors):
        try:
            found = session.run(
                "CALL db.index.vector.queryNodes($index, $fetch, $embedding) YIELD node, score "
                "WHERE 'Section' IN labels(node) AND node.plain_text IS NOT NULL AND node.plain_text <> '' "
                "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'primary' "
                "RETURN node.name AS name, d.name AS doc_name, score ORDER BY score DESC, doc_name, name",
                index=index, fetch=k * FRAME_QUERY_OVERFETCH, embedding=list(vector)).data()
        except Exception as exc:    # noqa: BLE001 -- that query only
            log["errors"][kind] = f"{type(exc).__name__}: {str(exc)[:160]}"
            continue
        refs = dg._clean_refs(found, k)
        log["queries"].append({"kind": kind, "text": text[:200], "refs": [_label(_key(r)) for r in refs]})
        for rank, ref in enumerate(refs, 1):
            key = _key(ref)
            if kind == FRAME_ADDEBITO:          # v79.19.35.2 (row 150)
                by_addebito.add(key)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, kind, ref)
    log["search_s"] = round(time.time() - t1, 2)
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    wanted = []
    for key, (rank, kind, ref) in best.items():
        if key in have:
            have[key].setdefault("_frame_query", kind)
            if key in by_addebito:
                have[key]["_frame_addebito"] = True
            log["tagged"].append(_label(key))
        else:
            wanted.append((key, rank, kind, ref))
    added: List[Dict[str, Any]] = []
    if wanted:
        fetch = fetch or (lambda refs: dg._fetch_any(session, documents, refs, store))
        got = {}
        for row in fetch([ref for _, _, _, ref in wanted]) or []:
            if row.get("_article"):
                got.setdefault(_key(row["_article"]), row)
        from . import evidence_tiers      # 79.19.40.17 (part B3): a tie broken by the article id
        for key, rank, kind, _ in sorted(wanted, key=lambda w: (w[1], evidence_tiers.ref_key(w[0]))):
            row = got.get(key)
            if row is None:
                log["missing"].append(_label(key))
                continue
            row["_frame_query"] = kind
            if key in by_addebito:
                row["_frame_addebito"] = True
            if not isinstance(row.get("_fused_rank"), (int, float)):
                row["_fused_rank"] = rank
            added.append(row)
        if added:
            _isolated("frame_query_texts", lambda: article_text.fill_texts(session, added, store))
    log["added"] = [_label(_key(r["_article"])) for r in added]
    log["addebito"] = [_label(key) for key in best if key in by_addebito]
    if not log["errors"]:
        log.pop("errors")
    log["s"] = round(time.time() - t0, 2)
    out["frame_query"] = log
    _log("frame_query", log)
    return list(rows) + added


ADDEBITO_FLOOR_TOP = 10         # 3 Dec review (row 159): the reranker's places (from 0) the addebito floor may raise


def addebito_floor(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.19.35.2 (row 150): each graded row (an int «_grade») the frame's addebito search found (frame_query_rows:
    «_frame_addebito») below matter_floor.FLOOR_GRADE is graded FLOOR_GRADE, the grader's grade in «_grade_grader» (a
    row the distinctive-link demotion took down: its grade before) -- as 79.19.34 floors the civil matter's claim
    articles (matter_floor.apply's claims). {"raised" [{article, grader_grade}], "held" [labels graded 2 or more
    already]}. The PM's pio, run 1: 624-bis c.p., found by the addebito's search (rerank 5, fused rank 2), graded 1
    and dropped; run 2 graded it 2 and it was a line."""
    from .matter_floor import FLOOR_GRADE
    log: Dict[str, Any] = {"raised": [], "held": []}
    # 3 Dec review (row 159): only a row within the reranker's first ADDEBITO_FLOOR_TOP places is raised -- 79.19.36 on
    # 24 answers raised 15 rows (places 2, 12 .. 95), one of them the fraud case's «99 Depenalizzazione …» (place 33)
    # that the writer then used to call the querela late; 624-bis, the row the floor was made for, had place 5. With no
    # place on any row (the reranker off) the floor is as released
    ranked = any(isinstance(r.get("_rerank"), int) for r in rows or [])
    for r in rows or []:
        if not r.get("_frame_addebito") or not r.get("_article") or not isinstance(r.get("_grade"), int):
            continue
        label = _label(_key(r["_article"]))
        if r["_grade"] >= FLOOR_GRADE:
            log["held"].append(label)
            continue
        if ranked and not (isinstance(r.get("_rerank"), int) and r["_rerank"] < ADDEBITO_FLOOR_TOP):
            log.setdefault("passed", []).append({"article": label, "rerank": r.get("_rerank")})
            continue
        demoted = r.get("_demoted") is True and isinstance(r.get("_grade_before"), int)
        grader = r["_grade_before"] if demoted else r["_grade"]
        log["raised"].append({"article": label, "grader_grade": grader})
        r["_grade_grader"] = grader
        r["_grade"] = FLOOR_GRADE
    return log


def rito_procedure_rows(session, documents: List[Dict[str, Any]], store, rows: List[Dict[str, Any]], must: List[str],
                        case: str, frame_matter: str, families: Sequence[str], accused: bool, out: Dict[str, Any],
                        fetch=None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """v79.19.14 (d): (the rows with the rito's procedure articles, must with their labels) -- rito_procedure.articles
    for the case's rito (rito_of: the frame's verified one, else the text's), its family and words; a label no stage
    found read from the graph (fetch: defensive_generation._fetch_any), each such row tagged «_rito_procedure» (its
    why: issue_records' kept «procedura del rito: …»); their labels join must (grading_keep: graded first, inside the
    cap). Logged rito_procedure {rito, from, articles, held, added, missing}; nothing to add: rows and must as given."""
    from . import defensive_generation as dg, rito_procedure
    rito, source = rito_procedure.rito_of(frame_matter, case)
    wanted = rito_procedure.articles(rito, case, families, accused) if rito else []
    if not wanted:
        return rows, must
    why_of = {_key(_parse_label(label)): why for label, why in wanted}
    have = {_key(r["_article"]) for r in rows if r.get("_article")}
    held = [label for label, _ in wanted if _key(_parse_label(label)) in have]
    refs = [tuple(_parse_label(label)) for label, _ in wanted if _key(_parse_label(label)) not in have]
    fetch = fetch or (lambda refs: dg._fetch_any(session, documents, refs, store))
    added: List[Dict[str, Any]] = []
    for row in (fetch(refs) or []) if refs else []:
        k = _key(row["_article"]) if row.get("_article") else None
        if k in why_of and k not in have:
            have.add(k)
            added.append(row)
    labels: List[str] = []
    for row in list(rows) + added:
        k = _key(row["_article"]) if row.get("_article") else None
        if k in why_of:
            row["_rito_procedure"] = why_of[k]
            labels.append(f"{row['_article'][0]} {row['_article'][1]}")
    found = {_key(_parse_label(x)) for x in labels}
    out["rito_procedure"] = {"rito": rito, "from": source, "articles": [label for label, _ in wanted], "held": held,
                             "added": [_label(_key(r["_article"])) for r in added],
                             "missing": [label for label, _ in wanted if _key(_parse_label(label)) not in found]}
    _log("rito_procedure", out["rito_procedure"])
    return list(rows) + added, list(dict.fromkeys(list(must) + labels))


# v79.19.20 (item 4, OPINION_WRITER): the co-cited anchors (co_cited.py) -- the articles the rulings citing the frame's
# settled charge / claim cite most often beside it; always candidates: past the scope and matter gates, graded first
# inside the cap, their rows kept past a topic's TOPIC_ARTICLES. CO_CITED_GATES: the gates they pass.
CO_CITED_GATES = ("area_gate", "capo_gate", "code_scope_gate", "matter_gate")
# v79.19.35 (gates): the gates GATES_LEGACY restores (feature_flags.gates_legacy); the writer's two in opinion_writer
GATES_REMOVED = ("matter_gate", "family_gate", "distinctive_link")     # v79.19.35.1: the general-part gate back on


def co_cited_rows(session, documents: List[Dict[str, Any]], store, rows: List[Dict[str, Any]], lead: str,
                  out: Dict[str, Any], query=None, fetch=None) -> List[Dict[str, Any]]:
    """v79.19.20 (item 4): the rows with the lead's co-cited anchors (co_cited.anchors) -- one a stage already found
    tagged «_co_cited» (the lead), one no stage found read from the graph (fetch: defensive_generation._fetch_any, its text
    filled) and tagged so. out["co_cited_anchors"] {lead, rulings, anchors: [[article, rulings]], cites, s, present,
    added, missing}; no anchor: rows as given (the log still kept)."""
    from . import article_text, co_cited, defensive_generation as dg, topic_step
    got = (query or (lambda lead_: co_cited.anchors(session, lead_)))(lead)
    log: Dict[str, Any] = {**got, "present": [], "added": [], "missing": []}
    out["co_cited_anchors"] = log
    want = {_key(_parse_label(label)): label for label, _ in got.get("anchors") or []}
    if not want:
        _log("co_cited_anchors", log)
        return rows
    have = {_key(r["_article"]) for r in rows if r.get("_article")}
    log["present"] = [label for k, label in want.items() if k in have]
    by_code = {topic_step._code(d.get("name")): d.get("name") for d in documents or [] if d.get("name")}
    refs = [(k[0], k[1] if k[1] in dg._CODE_PREFIXES else by_code.get(k[1], k[1])) for k in want if k not in have]
    fetch = fetch or (lambda refs_: dg._fetch_any(session, documents, refs_, store))
    added: List[Dict[str, Any]] = []
    for row in (fetch(refs) or []) if refs else []:
        k = _key(row["_article"]) if row.get("_article") else None
        if k in want and k not in have:
            have.add(k)
            added.append(row)
    if added:
        _isolated("co_cited_texts", lambda: article_text.fill_texts(session, added, store))
    for row in list(rows) + added:
        if row.get("_article") and _key(row["_article"]) in want:
            row["_co_cited"] = str(lead)
    log["added"] = [want[_key(r["_article"])] for r in added]
    log["missing"] = [label for k, label in want.items() if k not in have]
    _log("co_cited_anchors", log)
    return list(rows) + added


def claim_rows(session, documents: List[Dict[str, Any]], store, rows: List[Dict[str, Any]],
               claims: Sequence[Tuple[str, str]], out: Dict[str, Any], fetch=None) -> List[Dict[str, Any]]:
    """v79.19.34: the rows of the civil matter's claim articles (analysis_step.frame_matters: a civil pretesa beside a
    penal frame; claims [(article, the «pretese» entry)]) -- one a stage already found tagged «_claim», one no stage
    found read from the graph (fetch: defensive_generation._fetch_any, its text filled) and tagged so: kept through
    the scope and matter gates (keep_co_cited), graded first (claim_keep), floored at grade 2 (matter_floor.apply).
    out["frame_claims"] {claims, present, added, missing}; logged frame_claims."""
    from . import article_text, defensive_generation as dg, topic_step
    want = {_key(_parse_label(label)): (label, entry) for label, entry in claims or []}
    log: Dict[str, Any] = {"claims": [list(c) for c in claims or []], "present": [], "added": [], "missing": []}
    out["frame_claims"] = log
    if not want:
        return rows
    have = {_key(r["_article"]) for r in rows if r.get("_article")}
    log["present"] = [lab for k, (lab, _) in want.items() if k in have]
    by_code = {topic_step._code(d.get("name")): d.get("name") for d in documents or [] if d.get("name")}
    refs = [(k[0], k[1] if k[1] in dg._CODE_PREFIXES else by_code.get(k[1], k[1])) for k in want if k not in have]
    fetch = fetch or (lambda refs_: dg._fetch_any(session, documents, refs_, store))
    added: List[Dict[str, Any]] = []
    for row in (fetch(refs) or []) if refs else []:
        k = _key(row["_article"]) if row.get("_article") else None
        if k in want and k not in have:
            have.add(k)
            added.append(row)
    if added:
        _isolated("claim_texts", lambda: article_text.fill_texts(session, added, store))
    for row in list(rows) + added:
        if row.get("_article") and _key(row["_article"]) in want:
            row["_claim"] = want[_key(row["_article"])][1]
    log["added"] = [want[_key(r["_article"])][0] for r in added]
    log["missing"] = [lab for k, (lab, _) in want.items() if k not in have]
    _log("frame_claims", log)
    return list(rows) + added


def claim_keep(rows: Sequence[Dict[str, Any]], must: Sequence[str], out: Dict[str, Any]) -> List[str]:
    """v79.19.34: must with the claim articles still candidates after the gates (graded first, inside the cap);
    out["frame_claims"]["kept"] their labels."""
    kept = list(dict.fromkeys(_label(_key(r["_article"])) for r in rows or [] if r.get("_claim") and r.get("_article")))
    out.setdefault("frame_claims", {})["kept"] = kept
    return list(dict.fromkeys(list(must) + kept))


# 79.19.40.16 (item 2): the chapter gates (capo_gate, code_scope_gate) let a strong candidate through to the grader --
# one brought by two or more channels (found_by's stages, a search's sub-indexes one channel: «vector·primary» and
# «vector·shared» are «vector»), or ranked within the fused ranking's first CAPO_GATE_TOP_N. N = RANKED_TOP (10): the
# fused top the retrieval table, the ranked trace and the nightly already read as the retrieval's own ranking; at most
# 10 more rows before a grade cap of 80 (GRADE_CAP). No run measured offline: env CAPO_GATE_TOP_N moves it.
CAPO_GATE_STRONG_FLAG = "CAPO_GATE_STRONG_PASS"
CAPO_GATE_TOP_N = 10
STRONG_CHANNELS = 2


def capo_strong_pass() -> bool:
    """79.19.40.16 (item 2); 79.19.40.17 (part C): default false -- on real runs the rule let about 60 articles past the
    gate instead of a few; the switch and its code stay. 79.19.40.21 (item 3): default true again -- with the cap's free
    slots by fused rank (GRADE_CAP_BY_RANK) the articles it lets through no longer crowd the grading."""
    return feature_flags.enabled(CAPO_GATE_STRONG_FLAG, True)


def capo_gate_top_n() -> int:
    try:
        return max(0, int(os.getenv("CAPO_GATE_TOP_N", str(CAPO_GATE_TOP_N))))
    except ValueError:
        return CAPO_GATE_TOP_N


def strong_channels(row: Dict[str, Any], retrieved_by: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """The distinct channels that brought the row (found_by and retrieved_by's stages, each search once; «pool» none)."""
    label = _label(_key(row["_article"])) if row.get("_article") else ""
    stages = list(found_by(row)) + list((retrieved_by or {}).get(label) or [])
    return list(dict.fromkeys(str(s).split("·")[0] for s in stages if s and str(s) != "pool"))


def strong_pass(gate: str, before: Sequence[Dict[str, Any]], after: Sequence[Dict[str, Any]],
                retrieved_by: Optional[Dict[str, List[str]]], out: Dict[str, Any],
                gate_log: Optional[Dict[str, Any]] = None, log_key: str = "") -> List[Dict[str, Any]]:
    """79.19.40.16 (item 2): the rows the gate kept, with those it cut that are strong candidates (two or more channels,
    or within the fused ranking's first capo_gate_top_n) back in their place -- each marked «_strong_pass» (the gate)
    and out of the gate's own log (gate_log[log_key]: its cut list). out["gate_strong_pass"][gate] {cut, passed, on,
    top_n}: what the gate cut, what passed; logged «capo_gate_strong_pass». Switch off: nothing passes (logged too)."""
    on = capo_strong_pass()
    n = capo_gate_top_n()
    kept = {id(r) for r in after}
    cut = [r for r in before or [] if id(r) not in kept and r.get("_article")]
    passed: List[Dict[str, Any]] = []
    back: set = set()
    for r in cut:
        channels = strong_channels(r, retrieved_by)
        rank = r.get("_fused_rank")
        why = ([f"{len(channels)} canali"] if len(channels) >= STRONG_CHANNELS else []) + \
            ([f"rango {rank} nei primi {n}"] if isinstance(rank, (int, float)) and 0 < rank <= n else [])
        if why and on:
            r["_strong_pass"] = gate
            back.add(id(r))
            passed.append({"article": _label(_key(r["_article"])), "channels": channels, "rank": rank,
                           "why": "; ".join(why)})
    labels = {p["article"] for p in passed}
    if gate_log is not None and log_key and labels:
        gate_log[log_key] = [x for x in gate_log.get(log_key) or [] if not (isinstance(x, dict)
                                                                          and x.get("article") in labels)]
        gate_log["strong_pass"] = sorted(labels)
    entry = {"on": on, "top_n": n, "cut": [_label(_key(r["_article"])) for r in cut if id(r) not in back],
             "passed": passed}
    out.setdefault("gate_strong_pass", {})[gate] = entry
    _log("capo_gate_strong_pass", {"gate": gate, "cut_n": len(entry["cut"]), "passed_n": len(passed), **entry})
    if not back:
        return list(after)
    ids = kept | back
    return [r for r in before if id(r) in ids] + [r for r in after if id(r) not in {id(b) for b in before}]


def keep_co_cited(before: Sequence[Dict[str, Any]], after: Sequence[Dict[str, Any]], gate: str,
                  out: Dict[str, Any]) -> List[Dict[str, Any]]:
    """v79.19.20 (item 4): the co-cited anchors' rows a scope or matter gate dropped (before minus after, by identity)
    back after the kept ones; out["co_cited_anchors"]["bypassed"][gate] their labels."""
    ids = {id(r) for r in after}
    back = [r for r in before or [] if (r.get("_co_cited") or r.get("_claim")) and id(r) not in ids]   # v79.19.34
    if not back:
        return list(after)
    log = out.setdefault("co_cited_anchors", {})
    labels = [_label(_key(r["_article"])) for r in back if r.get("_article")]
    log.setdefault("bypassed", {})[gate] = list(dict.fromkeys(list(log.get("bypassed", {}).get(gate) or []) + labels))
    return list(after) + back


def sources_missing(session, documents: Sequence[Dict[str, Any]], analysis: Dict[str, Any],
                    rows: Sequence[Dict[str, Any]], store=None, fetch: Optional[Callable] = None) -> List[str]:
    """79.19.40.6 (item 3): the articles the case analysis names (its questioni's «norme»: defensive_generation.
    _norm_refs) that the fetch does not find in the primary corpus -- those not among the selection's rows read once
    more (fetch: defensive_generation._fetch_any, the primary documents), the ones with no row holding a text
    returned as labels, in the analysis' order. Logged «sources_missing» {named, missing}."""
    from . import defensive_generation as dg
    named = list(dict.fromkeys(_key(tuple(r)) for r in dg._norm_refs(analysis or {})))
    if not named:
        return []
    have = {_key(r["_article"]) for r in rows or [] if r.get("_article")
            and str((r.get("s") or {}).get("plain_text") or "").strip()}
    wanted = [k for k in named if k not in have]
    got: set = set()
    if wanted:
        found = (fetch or dg._fetch_any)(session, list(documents or []), [tuple(k) for k in wanted], store)
        got = {_key(r["_article"]) for r in found or [] if r.get("_article")
               and str((r.get("s") or {}).get("plain_text") or "").strip()}
    missing = [_label(k) for k in wanted if k not in got]
    _log("sources_missing", {"named": [_label(k) for k in named], "missing": missing})
    return missing


ROUND1_MEASURE_KEYS = ("rerank_positions", "gates_removed", "gates_shadow", "gates_shadow_distinctive_s", "chapter_pulls",
                      "procedural_search")        # 79.19.40.38 (part 2a): the search's log, completed after the fit


def in_force_rows(rows: Sequence[Dict[str, Any]], case: str, out: Optional[Dict[str, Any]] = None
                  ) -> List[Dict[str, Any]]:
    """79.19.40.13 (item 1): the rows whose law is in force for this request and these facts (law_currency.gate_rows:
    the day of the request, the case's facts); the dropped ones in out["not_in_force"], logged «not_in_force»."""
    from . import corpus_laws, law_currency
    log: Dict[str, Any] = {}
    kept = _isolated("not_in_force", lambda: law_currency.gate_rows(
        rows, case, loaded=corpus_laws.names(), log=log, label=lambda r: _label(_key(r["_article"]))), None)
    if kept is None:
        return list(rows or [])
    if log.get("dropped") and out is not None:
        have = out.setdefault("not_in_force", {"dropped": [], "laws": {}})
        have["dropped"] += [x for x in log["dropped"] if x not in have["dropped"]]
        have["laws"].update(log.get("laws") or {})
        _log("not_in_force", log)
    return kept


def shadow_gate(name: str, before: Sequence[Dict[str, Any]], kept: Sequence[Dict[str, Any]], out: Dict[str, Any]
                ) -> None:
    """v79.19.35 (the measure, GATES_SHADOW): a removed gate's would-be removals (before minus kept, by identity; the
    co-cited and claim rows it gives back aside), never applied -- out["gates_shadow"][name] their labels."""
    ids = {id(r) for r in kept or []}
    gone = [_label(_key(r["_article"])) for r in before or [] if r.get("_article") and id(r) not in ids
            and not (r.get("_co_cited") or r.get("_claim"))]
    have = out.setdefault("gates_shadow", {}).setdefault(name, [])
    have += [x for x in dict.fromkeys(gone) if x not in have]


def co_cited_keep(rows: Sequence[Dict[str, Any]], must: Sequence[str], gate_of: Dict[str, str],
                  out: Dict[str, Any]) -> List[str]:
    """v79.19.20 (item 4): must with the co-cited anchors still candidates after the gates (grading_keep: graded first,
    past the prefilter, inside the grade cap); out["co_cited_anchors"]["kept"] their labels, ["gated"] {label: gate}
    the ones another gate (the general part, the special laws, the families, the labour rito) took out."""
    log = out.setdefault("co_cited_anchors", {})
    kept = list(dict.fromkeys(_label(_key(r["_article"])) for r in rows or [] if r.get("_co_cited") and r.get("_article")))
    log["kept"] = kept
    have = {_key(_parse_label(x)) for x in kept}
    log["gated"] = {label: gate_of.get(label) or "?" for label, _ in log.get("anchors") or []
                    if _key(_parse_label(label)) not in have and label not in (log.get("missing") or [])}
    return list(dict.fromkeys(list(must) + kept))


def co_cited_grades(out: Dict[str, Any]) -> None:
    """v79.19.20 (item 4): out["co_cited_anchors"]["grades"] {label: round 1's grade (the grading's every grade, 0
    included), None when not graded} of the anchors kept; logged co_cited_anchors_graded."""
    log = out.get("co_cited_anchors") or {}
    every = {_key(_parse_label(x)): g for x, g in ((out.get("grading") or {}).get("grades") or {}).items()}
    log["grades"] = {label: every.get(_key(_parse_label(label))) for label in log.get("kept") or []}
    _log("co_cited_anchors_graded", {"lead": log.get("lead"), "grades": log["grades"]})


def co_cited_past_topics(topics: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]], wanted: Sequence[tuple]
                         ) -> List[tuple]:
    """v79.19.20 (item 4): the co-cited anchors a topic lists past its TOPIC_ARTICLES (_topic_refs) and grades 2 or
    more -- their rows saved too (the writer reads their text); refs not already wanted, in the topics' order."""
    anchors = {_key(r["_article"]) for r in rows or [] if r.get("_article") and r.get("_co_cited")}
    if not anchors:
        return []
    have = {_key(r) for r in wanted or ()}
    out: List[tuple] = []
    for t in topics or []:
        grades = t.get("grades") or {}
        for ref in _topic_refs(t, all_=True):
            k = _key(ref)
            if k in anchors and k not in have and int(grades.get(_label(ref)) or 0) >= 2:
                have.add(k)
                out.append(ref)
    return out


def cap_anchors(rows: Sequence[Dict[str, Any]], rule_topics: Sequence[Dict[str, Any]] = (),
                anchors: Sequence[str] = ()) -> List[str]:
    """v79.10.4 (D2): the labels the grade cap keeps whatever their rank, among the rows -- those the similar-rulings
    step points to (a row the similar rulings voted, `_vote`; a confirmed map hypothesis, `_map`; one MIN_RULINGS or
    more similar rulings apply, `_vote_stats`) and the planned articles of a rule topic whose anchor is still a kept
    anchor (anchors: the rules' and tables' anchors past the gates) -- its own Sezione's and what it cites
    (topic_step.articles_split)."""
    from . import evidence_tiers
    have = {_key(r["_article"]): f"{r['_article'][0]} {r['_article'][1]}" for r in rows or [] if r.get("_article")}
    out: List[str] = []
    for r in rows or []:
        if not r.get("_article"):
            continue
        voted = int((r.get("_vote_stats") or {}).get("rulings") or 0) >= evidence_tiers.MIN_RULINGS
        if r.get("_vote") or r.get("_map") or voted:
            out.append(have[_key(r["_article"])])
    live = {_key(_parse_label(a)) for a in anchors or ()}
    for t in rule_topics or []:
        if not t.get("anchor") or _key(_parse_label(t["anchor"])) not in live:
            continue
        for k in [_key(x) for x in _topic_refs(t)]:
            if k in have:
                out.append(have[k])
    return list(dict.fromkeys(out))


def grading_keep(rows: Sequence[Dict[str, Any]], case: str, anchors: Sequence[str], first_read: Sequence[str]
                 ) -> List[str]:
    """v60o: the labels round 1 grades first, past the prefilter -- the candidates the user's text names, then the
    rules' and tables' anchors, then the first read's hits (anchors, first_read: the grader's labels), each once."""
    from . import defensive_generation as dg
    named = {_key(r) for r in dg._refs_in(case or "") if len(r) == 2}
    labels = [f"{r['_article'][0]} {r['_article'][1]}" for r in rows or [] if r.get("_article") and _key(r["_article"]) in named]
    return list(dict.fromkeys(labels + list(anchors or []) + list(first_read or [])))


def grading_invariant(limits: Dict[str, Any]) -> Dict[str, Any]:
    """v60o: the invariant graded == kept of one run, as the check wrote it back (dg._grade_kept): {kept, graded, ok,
    missing: the kept labels with no grade, first: the labels graded first}. No candidate: nothing to grade, ok; the
    check failing before it graded: not ok, said why."""
    inv = limits.get("invariant")
    if inv:
        return {k: inv.get(k) for k in ("kept", "graded", "ok", "missing", "first", "no_text")}
    if not limits.get("candidates_n"):
        return {"kept": 0, "graded": 0, "ok": True, "missing": [], "first": []}
    return {"kept": None, "graded": limits.get("graded_n"), "ok": False, "missing": [],
            "first": [], "why": "the kept set was not graded (the check failed before grading)"}


def grading_breadth(rows: Sequence[Dict[str, Any]], limits: Dict[str, Any]) -> Dict[str, Any]:
    """v60d: candidates / kept by the prefilter / graded 2 or more, for one run. cutting: the prefilter's kept articles
    graded 2+ are more than CUTTING_SHARE of its N (40 of 50) -- relevant articles likely left below the cut."""
    grades: Dict[str, int] = {}
    for r in rows:
        if r.get("_article") and isinstance(r.get("_grade"), int):
            label = f"{r['_article'][0]} {r['_article'][1]}"
            grades[label] = max(grades.get(label, 0), r["_grade"])
    kept = list(limits.get("prefilter_kept") or [])
    n = int(limits.get("prefilter") or 0)
    kept_2 = sum(1 for label in kept if grades.get(label, 0) >= 2)
    return {"candidates": limits.get("candidates_n"), "prefilter_n": n, "prefilter_kept": len(kept),
            "outside_cap": len(limits.get("prefilter_keep") or []), "kept": limits.get("kept_n"),     # v60o
            "graded": limits.get("graded_n"),
            "graded_2plus": sum(1 for g in grades.values() if g >= 2), "kept_graded_2plus": kept_2,
            "cutting": bool(n) and kept_2 > CUTTING_SHARE * n}


def _retrieve(text: str, request: str, lang: str, analysis: Dict[str, Any], pending=None, frame_matter: str = "",
              accused: bool = False, frame_queries: Sequence[Tuple[str, str]] = (), co_cited_lead: str = "",
              frame_parties: Sequence[str] = (), frame_consumer: str = "",
              frame_claims: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """Retrieval as _case_analysis_pipeline runs it, up to its pool texts, then the topics and their articles' texts:
    {"article_rows", "regime_rows", "topics", "topic_rows"}. v79.19.11: frame_matter -- the case frame's verified rito
    (verified_matter): the first read's search orders the leggi speciali by its families, the special-law and family
    gates admit them (items 2, 3). v79.19.12 (item 4): accused -- the client accused in a penal frame (round_defence):
    the general-part gate keeps the defence set (analysis_step.in_defence_set) for the records and the grading.
    v79.19.15 (item 5): frame_queries -- the frame's own queries (frame_queries: its quesiti, its addebito's sentence),
    their hits on the primary index merged after the first read's, before the gates (frame_query_rows). v79.19.20 (item
    4): co_cited_lead -- the frame's settled charge / claim article: its co-cited anchors (co_cited_rows) join before the
    gates, the scope and matter gates keep them (keep_co_cited), the grading takes them first inside the cap, a topic
    keeps their rows past its TOPIC_ARTICLES (co_cited_past_topics)."""
    import neo4j
    from . import (article_text, comma_material, defensive_generation as dg, pool_gates, query_router, source_tiers,
                   topic_step)
    from .doc_lookup import _fetch_doc_names
    from .main import NEO4J_DATABASE, driver

    from . import stage_meter
    stage_meter.mark("route")
    case = dg._case_text(text, request)
    route = query_router.route_for_pipeline(case, analysis)
    analysis["route"] = route["route"]
    hybrid = source_tiers.hybrid_enabled(route["route"])
    v2 = feature_flags.enabled(dg.CASE_ANALYSIS_FLAG)
    fusion = v2 and feature_flags.enabled(dg._CASE_POOL_FUSION_FLAG)
    store_ = article_text.ArticleStore()
    out: Dict[str, Any] = {"article_rows": [], "regime_rows": [], "topics": [], "others": [], "topic_rows": []}
    stage_meter.mark("doc_names")
    graph = stage_meter.counted(driver)         # v60: every graph query of round 1 counted per stage
    documents = _fetch_doc_names(graph, NEO4J_DATABASE)
    with graph.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        select = dg._select_articles_fusion if fusion else (dg._select_articles_v2 if v2 else dg._select_articles)
        stage_meter.mark("select")
        picked = select(session, graph, NEO4J_DATABASE, text, request, analysis, store=store_)
        stage_meter.mark("method_candidates")
        picked = dg._add_method_candidates(session, graph, NEO4J_DATABASE, analysis, picked, store=store_)
        stage_meter.mark("regime_candidates")
        picked = dg._add_regime_candidates(session, graph, NEO4J_DATABASE, analysis, picked, store=store_)
        pulled = {}             # v79.19.35 (row 144): the case analysis' chapter pulls
        for r in picked.get("article_rows") or []:
            if r.get("_chapter_candidate") and r.get("_article"):
                pulled.setdefault(f"{r.get('_chapter_of') or ''} -> {r['_chapter_candidate']}", []).append(
                    _label(_key(r["_article"])))
        if pulled:
            out.setdefault("chapter_pulls", {})["case_analysis"] = pulled
        from . import opinion_note
        if opinion_note.enabled():          # 79.19.40.6 (item 3): the analysis' articles not in the primary corpus
            out["sources_missing"] = _isolated("sources_missing", lambda: sources_missing(
                session, documents, analysis, picked.get("article_rows") or [], store_), []) or []
        stage_meter.mark("regime_rows")
        regime_rows = dg._regime_rows(session, graph, NEO4J_DATABASE, analysis, store=store_)
        stage_meter.mark("tiers_gates")
        if picked.get("tiers"):
            from . import evidence_tiers
            for row in regime_rows:
                row["_regime"] = True
            evidence_tiers.annotate(picked["article_rows"] + regime_rows,
                                    set(picked.get("named") or []) | set(picked.get("keep") or []),
                                    picked.get("fact_resolved") or [], picked.get("heading_exact") or [])
        article_rows = picked["article_rows"]
        # 79.19.40.13 (item 1): a law not yet in force (or not for these facts) is no line, no source -- its rows out
        article_rows = in_force_rows(article_rows, case, out)
        regime_rows = in_force_rows(regime_rows, case, out)
        top = retrieval_top(article_rows)       # v79.7 (item 3): the retrieval's top-ranked, each gate that drops one
        gates: Dict[str, str] = {}
        every = retrieval_top(article_rows, 10 ** 6)    # v79.19.13: every retrieved article, the gate that drops it
        gate_of: Dict[str, str] = {}
        retrieved_by: Dict[str, List[str]] = {}         # v79.19.17 (answer_trace): the stages that found each one
        _isolated("retrieved_by", lambda: note_found(retrieved_by, article_rows))

        def track_gates(stage: str, rows: Sequence[Dict[str, Any]]) -> None:
            track_gate(top, gates, stage, rows)
            track_gate(every, gate_of, stage, rows)
        if hybrid:
            article_rows = source_tiers.keep_types(session, article_rows, source_tiers.AUTHORITY_TYPES, "authority")
            regime_rows = source_tiers.keep_types(session, regime_rows, source_tiers.AUTHORITY_TYPES, "authority_regimes")
            track_gates("authority", article_rows)
        if pool_gates.enabled():
            article_rows = _isolated("pool_gates", lambda: pool_gates.apply(session, article_rows, analysis, case)[0],
                                     article_rows)
            track_gates("pool_gates", article_rows)
        case_first = case_first_enabled()
        must: List[str] = []
        search_log: Dict[str, Any] = {}
        first_read: Optional[Dict[str, Any]] = None
        if case_first and pending is not None:      # v60d: the first read's institutions searched, before the grading
            stage_meter.mark("first_read_search")
            read = pending.result()
            first_read = read
            institutions = read_institutions(read)
            if institutions:
                t_search = time.time()
                # v79.19.11 (item 2): every primary document -- the codes first, then the leggi speciali of the
                # families the frame's matter and the first read name, then the rest (dottrina never: document_type)
                order = _isolated("first_read_documents", lambda: first_read_documents(
                    documents, analysis, read, frame_matter), None) or {"codes": area_codes(analysis), "laws": []}
                found_rows, search_log = _isolated("first_read_search", lambda: first_read_search(
                    graph, NEO4J_DATABASE, documents, institutions, order["codes"], session, user_text=case,
                    laws=order["laws"]), ([], {})) or ([], {})
                have = {_key(r["_article"]): r for r in article_rows if r.get("_article")}
                added = []
                for row in found_rows:
                    key = _key(row["_article"])
                    if row.get("_chapter_candidate"):   # v79.19.35 (row 144): a chapter's other articles -- the
                        if key not in have:             # reranker's candidates under the cap, never graded first
                            have[key] = row
                            added.append(row)
                        continue
                    if key in have:         # already a candidate: tagged, and graded outside the cap too
                        have[key].setdefault("_first_read", row["_first_read"])
                        have[key].setdefault("_first_read_code", row["_first_read_code"])
                        have[key].setdefault("_first_read_channel", row.get("_first_read_channel"))
                    else:
                        added.append(row)
                    must.append(f"{row['_article'][0]} {row['_article'][1]}")
                    for r in article_rows:
                        if r.get("_article") and _key(r["_article"]) == key:
                            must.append(f"{r['_article'][0]} {r['_article'][1]}")
                if added:
                    _isolated("first_read_texts", lambda: article_text.fill_texts(session, added, store_))
                article_rows = list(article_rows) + added
                _isolated("retrieved_by", lambda: note_found(retrieved_by, found_rows, every))     # v79.19.17
                search_log = {**search_log, "new": len(added), "s": round(time.time() - t_search, 1),
                              # 79.19.40.39 (part 1d): each institute's sentence, and the documents searched
                              "claims": {str(x.get("name")): str(x.get("claim") or "") for x in institutions
                                         if isinstance(x, dict) and x.get("name")},
                              "codes": list(order.get("codes") or []),
                              "laws": [d.get("name") for d in order.get("laws") or [] if isinstance(d, dict)]}
                if search_log.get("chapter"):       # v79.19.35 (row 144): the first read's chapter pulls
                    out.setdefault("chapter_pulls", {})["first_read"] = dict(search_log["chapter"])
                _log("first_read_search", {"documents": {k: v for k, v in order.items() if k != "laws"} | {
                    "laws": [d.get("name") for d in order.get("laws") or []]},
                    "hits": search_log.get("hits") or {}, "seconds": search_log["s"]})
        procedural = getattr(pending, "procedural", None) if case_first and pending is not None else None
        proc_places: Optional[Dict[Any, Dict[str, Any]]] = None      # 79.19.40.38 (part 2a): the search's own places
        if procedural is not None:          # 79.19.40.35 (part 2, READ_PROCEDURAL): its institutes, the rito's code
            stage_meter.mark("read_procedural")
            from . import read_procedural, rito_procedure
            rito = rito_procedure.rito_of(frame_matter, case)[0]
            if read_procedural.search_on():     # 79.19.40.36 (part 2): by the event's sentence, not by title
                have_keys = {_key(r["_article"]) for r in article_rows if r.get("_article")}
                from . import issue_records, reranker
                # 79.19.40.39: its own log -- on 79.19.40.36-.38 it took the first read's name (search_log), and the
                # first read's hits per institute were saved as the procedural search's
                proc_rows, proc_log = _isolated("procedural_search", lambda: read_procedural.search_rows(
                    procedural, case, rito, issue_records.sentences(case), have_keys,
                    lambda q, code, n: procedural_nearest(session, q, code, n),
                    lambda refs: dg._fetch_any(session, documents, refs, store_),
                    lambda q, docs: reranker.score(q, docs), key_of=_key), ([], {})) or ([], {})
                proc_places = {}
                if proc_log:
                    out["procedural_search"] = proc_log       # 79.19.40.38 (part 2a): kept, read after the fit
            else:
                proc_rows, _ = _isolated("read_procedural", lambda: read_procedural.pool_rows(
                    procedural, case, rito, lambda insts, codes: first_read_search(
                        graph, NEO4J_DATABASE, documents, insts, codes, session, user_text=case)), ([], {})) \
                    or ([], {})
            added = read_procedural.merged(article_rows, proc_rows, must, places=proc_places)
            if added:
                _isolated("read_procedural_texts", lambda: article_text.fill_texts(session, added, store_))
            article_rows = list(article_rows) + added
            _isolated("retrieved_by", lambda: note_found(retrieved_by, proc_rows, every))
        if case_first and frame_queries:    # v79.19.15 (item 5): the frame's own queries, gated like every hit
            stage_meter.mark("frame_query")
            article_rows = _isolated("frame_query", lambda: frame_query_rows(
                session, documents, store_, article_rows, frame_queries, out), article_rows) or article_rows
            _isolated("retrieved_by", lambda: note_found(                                        # v79.19.17
                retrieved_by, [r for r in article_rows if r.get("_frame_query")], every))
        links = topic_step.GraphLinks(session, documents)
        anchor_keep: List[str] = []
        if case_first:          # v60n: the fired rules' and tables' anchors -- candidates, graded like any other
            stage_meter.mark("rule_anchors")
            pre = _isolated("rule_anchor_topics", lambda: topic_step.build(analysis, article_rows + regime_rows, links,
                                                                           case, others=[]), []) or []
            added, anchor_log = _isolated("rule_anchors", lambda: rule_anchor_rows(
                session, documents, pre, article_rows, regime_rows, store_), ([], {})) or ([], {})
            article_rows = list(article_rows) + list(added)
            _isolated("retrieved_by", lambda: note_found(                                        # v79.19.17
                retrieved_by, [r for r in article_rows if r.get("_rule_anchor")], every))
            anchor_keep = list(anchor_log.get("keep") or [])
            out["rule_anchors"] = anchor_log
            _log("rule_anchors", anchor_log)
        if case_first and co_cited_lead:    # v79.19.20 (item 4): the charge's co-cited anchors, always candidates
            stage_meter.mark("co_cited_anchors")
            article_rows = _isolated("co_cited_anchors", lambda: co_cited_rows(
                session, documents, store_, article_rows, co_cited_lead, out), article_rows) or article_rows
            _isolated("retrieved_by", lambda: note_found(                                        # v79.19.20
                retrieved_by, [r for r in article_rows if r.get("_co_cited")], every))
            stage_meter.mark("rule_anchors")        # the gates' seconds where they were (rule_anchors')
        if case_first and frame_claims:     # v79.19.34: the civil matter's claim articles, always candidates
            article_rows = _isolated("frame_claims", lambda: claim_rows(
                session, documents, store_, article_rows, frame_claims, out), article_rows) or article_rows
            _isolated("retrieved_by", lambda: note_found(
                retrieved_by, [r for r in article_rows if r.get("_claim")], every))
        scope: Dict[str, Any] = {}
        gate_log: Dict[str, Any] = {}
        outside: List[Dict[str, Any]] = []
        if case_first:          # v60q: a code outside the frame's area only when the first read, a rule or the user names
            area_log: Dict[str, Any] = {}                                # the article (v60i: the c.p.a. alone, dropped)
            by_rules = rule_named(pre)
            gated = _isolated("area_gate", lambda: (area_gate(article_rows, analysis, case, by_rules, area_log),
                                                    area_gate(regime_rows, analysis, case, by_rules, area_log)), None)
            if gated is not None:
                before_area = article_rows
                (article_rows, out_a), (regime_rows, out_r) = gated
                article_rows = keep_co_cited(before_area, article_rows, "area_gate", out)      # v79.19.20 (item 4)
                back = {id(r) for r in article_rows}
                outside = [r for r in out_a if id(r) not in back] + out_r
                track_gates("area_gate", article_rows)
                gone = {_key(r["_article"]) for r in outside}
                anchor_keep = [a for a in anchor_keep if _key(_parse_label(a)) not in gone]
                must = [a for a in must if _key(_parse_label(a)) not in gone]
            out["area_gate"] = area_log
            _log("area_gate", area_log)
        if case_first:          # v60q: Titolo III c.c., a Capo only for the case's own contract type
            from . import topic_groups
            scope = _isolated("capo_scope", lambda: topic_groups.contract_scope(analysis, case), {}) or {}
            before_capo = article_rows
            article_rows = _isolated("capo_gate", lambda: topic_groups.gate_rows(article_rows, scope, gate_log),
                                     article_rows)
            # 79.19.40.16 (item 2, CAPO_GATE_STRONG_PASS): a strong candidate passes to the grader
            article_rows = strong_pass("capo_gate", before_capo, article_rows, retrieved_by, out, gate_log, "rows")
            article_rows = keep_co_cited(before_capo, article_rows, "capo_gate", out)          # v79.19.20 (item 4)
            track_gates("capo_gate", article_rows)
            gone = {x["article"] for x in gate_log.get("rows") or []}
            anchor_keep = [a for a in anchor_keep if a not in gone]
            must = [a for a in must if a not in gone]
        held_scope: List[str] = []      # v79.19.5 (item 6): the matter gate reads the same list
        if case_first:          # v79.12.1: the Capo-scope gate on every book -- a code article of a Titolo / Capo outside
            # v79.19.3 (row 77, fix 1): what the grade cap holds (cap_anchors: the rows the similar rulings point to,
            # tagged in the fusion select; the anchors' sections) passes the gate too -- kept, never widening the scope
            held_scope = _isolated("cap_anchors_scope", lambda: cap_anchors(article_rows, pre, anchor_keep), []) or []
            # v79.19.35 (row 122): the fired rules' required articles pass with the anchors -- kept, never widening the
            # scope (case A of 1 Dec: «usucapione di servitù apparente» required 1158 c.c., the gate dropped it)
            required = _isolated("rule_required", lambda: rule_required_labels(analysis), []) or []
            code_log = _isolated("code_scope", lambda: code_scope(article_rows, case, first_read,           # the case's
                                                                  list(dict.fromkeys(anchor_keep + required)),
                                                                  held_scope), None)        # institutions
            if code_log is not None and required:
                code_log["rule_required"] = required
            if code_log is not None:
                before_code = article_rows
                kept_code = strong_pass("code_scope_gate", article_rows, code_log.pop("_rows"), retrieved_by, out,
                                        code_log, "dropped")         # 79.19.40.16 (item 2)
                article_rows = demote_instead("code_scope_gate", article_rows, kept_code, out)   # v79.19.1
                article_rows = keep_co_cited(before_code, article_rows, "code_scope_gate", out)   # v79.19.20 (4)
                track_gates("code_scope_gate", article_rows)
                gone = {x["article"] for x in code_log.get("dropped") or []}
                must = [a for a in must if a not in gone]
                out["code_scope"] = code_log
                _log("code_scope_gate", code_log)
        # v79.19.35 (gates): the matter gate, the general-part gate, the family gate and the distinctive-link demotion
        # only under GATES_LEGACY (feature_flags.gates_legacy) -- the .34 run: the matter gate's noise 94% below the
        # grade cap, the general-part gate's 63%; the family gate and the demotion each removed a required lead
        legacy = feature_flags.gates_legacy()
        if not legacy:
            out["gates_removed"] = list(GATES_REMOVED)
        # v79.19.35 (the measure): the removed gates' would-be removals -- v79.19.35.1 (Flav: saved every run): the matter
        # and family gates' (no call) whenever they are removed; the distinctive link's (its calls) under GATES_SHADOW
        shadow = case_first and not legacy
        if shadow:
            from . import topic_groups
            named_labels = [_label(_key(r)) for r in dg._refs_in(case) if len(r) == 2]
            _isolated("matter_gate_shadow", lambda: shadow_gate("matter_gate", article_rows, topic_groups.matter_gate(
                article_rows, list(anchor_keep) + list(must) + named_labels, {}, every=True, held=held_scope), out))
        if case_first and legacy:   # v79.6 (item 6): a keyword hit outside the case's matters, every book, before grading
            from . import topic_groups
            matter_log: Dict[str, Any] = {}
            named_labels = [_label(_key(r)) for r in dg._refs_in(case) if len(r) == 2]
            # v79.19.5 (item 6, row 85): the held labels (cap_anchors) as a separate argument -- never dropped, their
            # matter not added to the case's (through keep the whole matter would come in)
            before_matter = article_rows
            article_rows = demote_instead("matter_gate", article_rows, _isolated("matter_gate", lambda: topic_groups.matter_gate(
                article_rows, list(anchor_keep) + list(must) + named_labels, matter_log, every=True, held=held_scope),
                article_rows), out)
            article_rows = keep_co_cited(before_matter, article_rows, "matter_gate", out)      # v79.19.20 (item 4)
            track_gates("matter_gate", article_rows)
            if matter_log.get("dropped") or matter_log.get("held"):
                gone = {x["article"] for x in matter_log.get("dropped") or []}
                anchor_keep = [a for a in anchor_keep if a not in gone]
                must = [a for a in must if a not in gone]
                out["matter_gate"] = matter_log
                _log("matter_gate", matter_log)
        if case_first:          # v64: a general-part article (c.p. Libro I) is never a grading candidate -- the user's
            from . import cenni                       # named ones aside (cenni: its own roads into the norms section)
            named_keys = {_key(r) for r in dg._refs_in(case) if len(r) == 2}
            out["defence_gate"] = defence_ranked(article_rows, top)  # v79 (D1): before the gate drops them
        if case_first:              # v79.19.35.1 (Flav): the general-part gate back on, whatever GATES_LEGACY
            # v79.19.12 (item 4): an accused in a penal frame -- the defence set stays, to the records and the grading;
            # v79.19.14 (c): every general-part article a stage found for the case (the 79.19.8 list no more);
            # v79.19.15 (item 3): only those the rulings map or the first read brought, never the vector search alone
            from . import analysis_step as step_mod
            evidenced = general_part_evidenced(article_rows + regime_rows) if accused else {}
            keep_set = evidenced.__contains__ if accused else None
            kept_as: List[str] = []
            # v79.19.32: the querela title (c.p. 120-131, 152, 155) goes on to grading in any penal case
            exempt = cenni.querela_title if penal_case(frame_matter, analysis) else None
            kept_general, general_out = cenni.general_part_gate(article_rows, named_keys, keep_set, kept_as, exempt)
            from . import fit_feed
            if not fit_feed.general_part_gate_on():
                # 79.19.40.39 (part 1a, GENERAL_PART_GATE false): nothing cut -- what the gate would have cut goes on to
                # the grading like any other, its fit asked last (fit_feed, 1f); the log line says so
                kept_regime, regime_out = cenni.general_part_gate(regime_rows, named_keys, keep_set, [], exempt)
                out["general_part_open"] = list(dict.fromkeys(general_out + regime_out))
                out["general_part_gate"] = {"dropped": [], "off": True, "not_cut": out["general_part_open"]}
                _log("general_part_gate", out["general_part_gate"])
                general_out, regime_out, kept_as = [], [], []
                kept_general, kept_regime = article_rows, regime_rows
            article_rows = demote_instead("general_part_gate", article_rows, kept_general, out)      # v79.19.1 (6a)
            track_gates("general_part_gate", article_rows)
            if fit_feed.general_part_gate_on():
                kept_regime, regime_out = cenni.general_part_gate(regime_rows, named_keys, keep_set, kept_as, exempt)
            regime_rows = demote_instead("general_part_gate", regime_rows, kept_regime, out)
            if general_out or regime_out or kept_as:
                gone = {_key(_parse_label(x)) for x in general_out + regime_out}
                anchor_keep = [a for a in anchor_keep if _key(_parse_label(a)) not in gone]
                must = [a for a in must if _key(_parse_label(a)) not in gone]
                out["general_part_gate"] = {"dropped": general_out + regime_out,
                                            **({"kept_as_records": {"articles": kept_as,          # v79.19.15 (3)
                                                                    "by": {x: evidenced[x] for x in kept_as
                                                                           if x in evidenced}}} if kept_as else {})}
                _log("general_part_gate", out["general_part_gate"])
        # v74: every route -- a special law's article without its signal never reaches grading
        from . import special_laws             # v65: a special law only with its domain signal in the first read
        named_keys = {_key(r) for r in dg._refs_in(case) if len(r) == 2}
        words = special_laws.read_text(first_read) if first_read else case
        # v79.10 (A5, review): the family context before the special-law gate -- its override doors reach the table's
        # laws (a row special_laws.gate drops stays when a door admits it), its dropped rows reach the alarm
        from . import family_gate
        fams_case = _isolated("case_families", lambda: case_families(first_read, frame_matter), []) or []
        # v79.19.21 (item 2): the laws the rulings map points to -- one of the three ways a table law is admitted
        mapped = _isolated("mapped_laws", lambda: family_gate.mapped_laws(
            list(article_rows) + list(regime_rows) + list(outside)), []) or []
        fam_ctx = family_gate.context(case, words, read_institutions(first_read) if first_read else [],
                                      frame_matter=frame_matter,            # v79.19.11 (item 3): the frame's families
                                      case_families=fams_case,              # v79.19.12 (item 3): civile's
                                      mapped=mapped,                        # v79.19.21 (item 2)
                                      frame_parties=frame_parties,          # v79.19.29 (E): a public party
                                      consumer_party=frame_consumer)        # v79.19.32: a consumer in the frame
        special_overrides: List[Dict[str, Any]] = []
        frame_kept: List[str] = []
        frame_by: Dict[str, Dict[str, str]] = {}
        registered_kept: Dict[str, str] = {}

        def special_door(row: Dict[str, Any]) -> bool:
            # v79.19.29 (E): a law the register admits only on its own conditions (the Codice degli Appalti: a tender,
            # the code named, a public party in the frame) -- no other door for it
            only = _isolated("restricted_law", lambda: family_gate.restricted(row, fam_ctx), None)
            if only is not None:
                if only and row.get("_article"):
                    registered_kept.setdefault(_label(_key(row["_article"])), only)
                return bool(only)
            if _isolated("family_override", lambda: family_gate.rescued(row, fam_ctx, named_keys, "special_law_gate",
                                                                         special_overrides), False):
                return True
            # v79.19.11 (item 3): a row of a law of the family the frame's verified matter admits, the first read's
            # words aside
            family = _isolated("frame_family", lambda: family_gate.frame_family(row, fam_ctx), "")
            if family:
                label = _label(_key(row["_article"])) if row.get("_article") else ""
                if label and label not in frame_kept:
                    frame_kept.append(label)
                    frame_by[label] = {"family": family,            # v79.19.12 (item 3): by the rito or the case's
                                       "from": (fam_ctx.get("frame_sources") or {}).get(family, "rito")}
                return True
            # v79.19.21 (item 2): a row of a law an institution or the rulings map admits, its signal aside
            by = _isolated("registered_family", lambda: family_gate.registered_by(row, fam_ctx), "")
            if by and row.get("_article"):
                registered_kept.setdefault(_label(_key(row["_article"])), by)
            return bool(by)
        special_before = list(article_rows)
        article_rows, special_out = special_laws.gate(article_rows, words, named_keys, special_door)
        regime_rows, special_regime = special_laws.gate(regime_rows, words, named_keys, special_door)
        special_kept = {id(r) for r in article_rows}
        special_dropped_rows = [r for r in special_before if id(r) not in special_kept]
        track_gates("special_law_gate", article_rows)
        if special_out or special_regime:
            gone = {_key(_parse_label(x.split(" (", 1)[0])) for x in special_out + special_regime}
            anchor_keep = [a for a in anchor_keep if _key(_parse_label(a)) not in gone]
            must = [a for a in must if _key(_parse_label(a)) not in gone]
            out["special_law_gate"] = {"dropped": special_out + special_regime,
                                       "from": "prima lettura" if first_read else "testo del caso"}
            _log("special_law_gate", out["special_law_gate"])
        # v79.9 (C1): the document-level allowlist per matter family -- every row, the first read's and the rules'
        # anchors' included, and the area gate's «altri profili» rows (family_gate)
        fam = {"modules": fam_ctx["modules"], "dropped": [], "admitted": [], "overrides": list(special_overrides),
               "modules_active": dict(fam_ctx.get("modules_active") or {}),        # v79.12.1: each with its signal
               # v79.12.5 (item 10): the counterparty's qualification -- professional, and the word that made it
               "professional": bool(fam_ctx.get("professional")), "qualifier": str(fam_ctx.get("qualifier") or ""),
               # v79.14.1 (item 3): the administrative act against the client (its words) and the modules refused
               # for lack of it
               "admin_act": list(fam_ctx.get("admin_act_words") or []),
               "modules_refused_no_act": list(fam_ctx.get("modules_refused_no_act") or [])}
        if special_overrides:
            _log("family_override", {"source": "special_law_gate", "overrides": special_overrides})
        if frame_kept:                  # v79.19.11 (item 3): what the frame's matter kept at the special-law gate
            out["special_law_gate_frame"] = {"matter": frame_matter, "families": list(fam_ctx.get("frame_families") or []),
                                             "kept": frame_kept, "by": frame_by,     # v79.19.12 (item 3)
                                             "case_families": [f for f, x in (fam_ctx.get("frame_sources") or {}).items()
                                                               if x == "caso"]}
            _log("special_law_gate_frame", out["special_law_gate_frame"])
        if registered_kept:             # v79.19.21 (item 2): what an institution or the rulings map kept there
            out["special_law_gate_registered"] = registered_kept
            _log("special_law_gate_registered", registered_kept)
        family_frame_kept: List[Dict[str, Any]] = []        # v79.19.12 (item 3): what the frame's families admit there
        # v79.10 (A5): the retrieval's rows the gate dropped (shadow) -- (review) the special-law gate's too
        fam_dropped_rows: List[Dict[str, Any]] = list(special_dropped_rows)
        family_parts = (("retrieval", "article_rows"), ("regimes", "regime_rows"), ("altri profili", "outside")) \
            if legacy else ()                   # v79.19.35 (gates): the family gate only under GATES_LEGACY
        if shadow:              # v79.19.35 (the measure): the family gate's would-be removals of the retrieval's rows
            def family_shadow():
                got_ = family_gate.gate(article_rows, fam_ctx, named_keys, "retrieval", [], [])
                if got_ is not None:
                    shadow_gate("family_gate", article_rows, got_[0], out)
            _isolated("family_gate_shadow", family_shadow)
        for name, part in family_parts:
            rows_now = {"article_rows": article_rows, "regime_rows": regime_rows, "outside": outside}[part]
            call_overrides: List[Dict[str, Any]] = []
            got = _isolated("family_gate", lambda: family_gate.gate(rows_now, fam_ctx, named_keys, name,
                                                                    call_overrides, family_frame_kept), None)
            if got is None:
                continue
            kept_rows, gone_rows, admitted_docs = got
            seen = {(x["doc"], x["article"], x["door"]) for x in fam["overrides"]}      # (review) a row the special-
            call_overrides = [x for x in call_overrides                                 # law gate's doors kept: once
                              if (x["doc"], x["article"], x["door"]) not in seen]
            if call_overrides:                          # v79.10 (A5): each override door, logged per gate call
                fam["overrides"] += call_overrides
                _log("family_override", {"source": name, "overrides": call_overrides})
            if part == "article_rows" and gone_rows:
                kept_ids = {id(r) for r in kept_rows}
                fam_dropped_rows += [r for r in rows_now if id(r) not in kept_ids]
            fam["dropped"] += gone_rows
            fam["admitted"] += [x for x in admitted_docs if x not in fam["admitted"]]
            if part == "article_rows":
                article_rows = kept_rows
            elif part == "regime_rows":
                regime_rows = kept_rows
            else:
                outside = kept_rows
        track_gates("family_gate", article_rows)
        if fam["dropped"]:
            gone = {_key(_parse_label(x["article"])) for x in fam["dropped"]}
            anchor_keep = [a for a in anchor_keep if _key(_parse_label(a)) not in gone]
            must = [a for a in must if _key(_parse_label(a)) not in gone]
        # v79.19.21 (item 2): each table law admitted by the matter, an institution or the rulings map; the rows refused
        # with their signal alone (what admitted them before)
        fam["admitted_by"] = family_gate.admissions(fam["admitted"])
        fam["refused_signal_only"] = [{k: x[k] for k in ("article", "doc", "family", "signal_only", "source")}
                                      for x in fam["dropped"] if x.get("signal_only")]
        fam["institution_laws"] = dict(fam_ctx.get("institution_laws") or {})        # v79.19.22 (item 0)
        fam["mapped_laws"] = list(fam_ctx.get("mapped_laws") or [])
        out["family_gate"] = fam
        _log("family_gate", fam)
        if family_frame_kept:           # v79.19.12 (item 3): the rows the frame's families admitted at the family gate
            out["family_gate_frame"] = {"matter": frame_matter, "families": list(fam_ctx.get("frame_families") or []),
                                        "kept": family_frame_kept}
            _log("family_gate_frame", out["family_gate_frame"])
        if case_first:
            from . import intake as intake_mod      # v69: c.p.c. 409-447 only when the case's rito is «lavoro»
            labour = intake_mod.rito_rule(case)[0] == "lavoro"
            article_rows, labour_out = special_laws.labour_gate(article_rows, labour, named_keys)
            regime_rows, labour_regime = special_laws.labour_gate(regime_rows, labour, named_keys)
            track_gates("labour_gate", article_rows)
            if labour_out or labour_regime:
                gone = {_key(_parse_label(x)) for x in labour_out + labour_regime}
                anchor_keep = [a for a in anchor_keep if _key(_parse_label(a)) not in gone]
                must = [a for a in must if _key(_parse_label(a)) not in gone]
                out["labour_gate"] = {"dropped": labour_out + labour_regime}
                _log("labour_gate", out["labour_gate"])
        if case_first:          # v79.19.14 (d): the rito's procedure articles -- after the gates, graded first, in the cap
            article_rows, must = _isolated("rito_procedure", lambda: rito_procedure_rows(
                session, documents, store_, article_rows, must, case, frame_matter, fams_case, accused, out),
                (article_rows, must))
            _isolated("retrieved_by", lambda: note_found(                                        # v79.19.17
                retrieved_by, [r for r in article_rows if r.get("_rito_procedure")], every))
        cap_n = grade_cap_n()   # 79.19.40.31 (part 5): GRADE_CAP, read once per answer
        if case_first and out.get("co_cited_anchors"):     # v79.19.20 (item 4): graded first, inside the cap
            must = _isolated("co_cited_keep", lambda: co_cited_keep(article_rows, must, gate_of, out), must) or must
        if case_first and out.get("frame_claims"):         # v79.19.34: the claim articles graded first too
            must = _isolated("claim_keep", lambda: claim_keep(article_rows, must, out), must) or must
        if case_first:          # v79.8 (A2): at most GRADE_CAP articles graded -- the user's, the anchors' and the first
            keep_now = grading_keep(article_rows, case, anchor_keep, must)       # read's always, then by retrieval rank
            hits_n = len({_key(r["_article"]) for r in article_rows if r.get("_article")})
            held = _isolated("cap_anchors", lambda: cap_anchors(article_rows, pre, anchor_keep), []) or []   # v79.10.4
            reranked = _isolated("rerank_candidates", lambda: rerank_candidates(                      # v79.19.25
                article_rows, case, keep_now, held), None) if rerank_candidates_enabled() else None
            for r in article_rows if reranked else ():      # v79.19.35 (Flav): the place, kept on the records
                if r.get("_article") and _key(r["_article"]) in reranked:   # (opinion_writer.no_road_order)
                    r["_rerank"] = reranked[_key(r["_article"])]
            if reranked:                # v79.19.35 (the measure): every candidate's place
                out["rerank_positions"] = {_label(k): p for k, p in reranked.items()}
            capped_rows, cap_log = grade_cap(article_rows, keep_now, cap_n, anchors=held, reranked=reranked)   # (D2)
            # 79.19.40.21 (item 1): the fused ranking's top GRADE_TOP_RANK_N graded too, whatever the reserved hold
            top_n = grade_top_rank_n()
            top_rows, top_added = top_rank_rows(article_rows, capped_rows, top_n)
            if top_rows:
                capped_rows = list(capped_rows) + top_rows
                gone = set(top_added)
                cap_log["dropped"] = [x for x in cap_log["dropped"] if x not in gone]
                cap_log["cut"] = {k: v for k, v in (cap_log.get("cut") or {}).items() if k not in gone}
            _log("grade_top_rank", {"n": top_n, "added": top_added})
            # 79.19.40.38 (part 2a, PROCEDURAL_SEARCH): the search's articles graded in places of their own, outside
            # the cap -- whatever a gate or the cap did to them (read_procedural.procedural_places)
            place_rows: List[Dict[str, Any]] = []
            if proc_places:
                from . import read_procedural
                place_rows, place_log = read_procedural.procedural_places(proc_places, capped_rows,
                                                                          cap_log["dropped"], _key)
                if place_rows:
                    capped_rows = list(capped_rows) + place_rows
                    back = {_label(_key(r["_article"])) for r in place_rows}
                    cap_log["dropped"] = [x for x in cap_log["dropped"] if x not in back]
                    cap_log["cut"] = {k: v for k, v in (cap_log.get("cut") or {}).items() if k not in back}
                if isinstance(out.get("procedural_search"), dict):
                    out["procedural_search"]["places"] = place_log
                _log("procedural_places", place_log)
            article_rows = demote_instead("grade_funnel", article_rows, capped_rows, out)        # v79.19.1 (item 6a)
            track_gates("grade_cap", article_rows)
            out["grade_funnel"] = {"retrieved": len({_key(r["_article"]) for r in picked["article_rows"]
                                                     if r.get("_article")}),
                                   "matter_gated": len((out.get("matter_gate") or {}).get("dropped") or []),
                                   "hits": hits_n, "capped": cap_log["dropped"], "graded": cap_log["kept"],
                                   "anchors_kept": cap_log["anchors_kept"],            # v79.10.4 (D2)
                                   **{k: cap_log[k] for k in ("evidenced_kept", "evidenced_dropped")
                                      if k in cap_log},                                # v79.19.13
                                   # 79.19.40.20 (item 1): the order used, the reserved, each cut's rank, the last in
                                   **{k: cap_log[k] for k in ("by_rank", "reserved", "cut", "last_in")},
                                   "top_rank_n": top_n, "top_rank_added": top_added,   # 79.19.40.21 (item 1)
                                   **({"procedural_places": [_label(_key(r["_article"])) for r in place_rows]}
                                      if place_rows else {}),                          # 79.19.40.38 (part 2a)
                                   "cap": cap_n}                                       # v79.19.9 (C)
            # 79.19.40.20 (item 1b): by rank, the cap's set is what the grader grades -- no row past it, demoted or not
            cap_labels = list(dict.fromkeys(f"{r['_article'][0]} {r['_article'][1]}" for r in capped_rows
                                            if r.get("_article"))) if cap_log.get("by_rank") else None
            _log("grade_funnel", out["grade_funnel"])
            progress.emit("search", f"{out['grade_funnel']['retrieved']} trovati")    # v79.19.22: display only
        stage_meter.mark("grading")
        if case_first:          # v60 (G): round 1's graded check -- the embedding prefilter's top N
            # v60o: every kept candidate graded (grade_kept) -- the user-named articles, the rules' and tables' anchors
            # and the first read's hits first, past the prefilter and in a call of their own; the invariant graded == kept
            limits = {"graded": True, "grade_kept": True, "grade_all": True, "rounds": ROUND1_GRADE_ROUNDS,
                      "prefilter": round1_prefilter_n(),                            # v79.19.14 (b)
                      "prefilter_keep": list(dict.fromkeys(grading_keep(article_rows, case, anchor_keep, must)
                                                           + list(held)))}     # v79.10.4 (D2): past the prefilter too
            if cap_labels is not None:
                limits["cap_labels"] = cap_labels
            if top_rows:                # 79.19.40.21 (item 1): graded first, past the prefilter, in either cap order
                limits["prefilter_keep"] = list(dict.fromkeys(list(limits["prefilter_keep"]) + [
                    f"{r['_article'][0]} {r['_article'][1]}" for r in top_rows]))
            if place_rows:              # 79.19.40.38 (part 2a): the procedural search's places, past the prefilter too
                limits["prefilter_keep"] = list(dict.fromkeys(list(limits["prefilter_keep"]) + [
                    f"{r['_article'][0]} {r['_article'][1]}" for r in place_rows]))
            t_grade = time.time()
            with dg.grading_limits(limits):
                graded = _isolated("grading", lambda: dg._filter_applicable_articles(text, request, article_rows, analysis),
                                   None)
            if graded is not None:
                kept = {tuple(g["_article"]) for g in graded if g.get("_article")}
                have = {tuple(g["_article"]) for g in graded if g.get("_article") and isinstance(g.get("_grade"), int)}
                ungraded = [r for r in graded if r.get("_article") and tuple(r["_article"]) in kept - have]
                article_rows = graded
                track_gates("grading", article_rows)
            else:
                ungraded = []
            out["grading"] = {"s": round(time.time() - t_grade, 1), "rounds": limits.get("rounds_run"),
                              "graded": limits.get("graded_n"), "prefilter_ms": limits.get("prefilter_ms"),
                              "prefilter_dropped": limits.get("prefilter_dropped") or [],
                              **({"cap_ungraded": limits["cap_ungraded"]} if "cap_ungraded" in limits else {})}
            if out.get("grade_funnel"):     # v79.19.14 (b): the cap's cost beside it -- the grading's seconds and calls
                out["grade_funnel"].update(grading_s=out["grading"]["s"], graded_n=limits.get("graded_n"),
                                           calls=(limits.get("calls") or {}).get("calls"))
                _log("grade_funnel_cost", {k: out["grade_funnel"].get(k) for k in ("cap", "hits", "graded", "graded_n",
                                                                                     "calls", "grading_s")})
            out["grading"]["grades"] = dict(limits.get("grades_all") or {})      # v79.19.16 (item 2): the flip rate's
            from . import article_trace
            if article_trace.enabled():     # 79.19.40.15 (item 6): the grader's sentences, kept for the trace only
                out["grade_verdicts"] = dict(limits.get("grade_verdicts") or {})
            if out.get("co_cited_anchors"):     # v79.19.20 (item 4): what the grader made of the anchors
                _isolated("co_cited_grades", lambda: co_cited_grades(out))
            out["grade3_cited"] = grade3_cited_log(limits.get("grade3_cited"))    # the re-ask on the 3s
            _log("grade3_cited_round1", out["grade3_cited"])
            out["grading"]["breadth"] = grading_breadth(article_rows, limits)
            out["grading"]["invariant"] = grading_invariant(limits)                     # v60o: graded == kept
            out["grading"]["calls"] = limits.get("calls") or {}         # v60p: calls, wall time, the longest call
            _log("grading_breadth", out["grading"]["breadth"])
            _log("grading_invariant", out["grading"]["invariant"])
            _log("grading_calls", {**out["grading"]["calls"], "grading_s": out["grading"]["s"],
                                   "cap": cap_n, "hits": hits_n})              # v79.19.9 (C): the cost per case
            # v79.10 (A5): the shadow grading -- (review) on a meter of its own, its seconds a stage of their own: never
            # the request's grading_s, round1_llm, llm_calls or total_s (the nightly's counters measure the pipeline)
            t_shadow = time.time()
            stage_meter.mark(FAMILY_SHADOW_STAGE)
            with stage_meter.side() as shadow_meter:
                fam["dropped_graded"] = _isolated("family_shadow_grade", lambda: family_shadow_grade(
                    text, request, fam_dropped_rows, analysis), {}) or {}
            fam["shadow_grading"] = {"calls": int(shadow_meter.total("llm")), "s": round(time.time() - t_shadow, 1)}
            stage_meter.mark("grading")
            if search_log:
                grades = {f"{r['_article'][0]} {r['_article'][1]}": r.get("_grade") for r in article_rows
                          if r.get("_article") and r.get("_first_read")}
                search_log["graded"] = {inst: {label: grades.get(label) for label in labels}
                                        for inst, labels in (search_log.get("hits") or {}).items()}
                search_log["graded_2plus"] = sum(1 for g in grades.values() if isinstance(g, int) and g >= 2)
                out["first_read_search"] = search_log
                _log("first_read_search", search_log)
        if "dropped_graded" not in fam:         # v79.10 (A5): no round-1 grading -- the proxy count
            fam["dropped_graded"] = _isolated("family_shadow_proxy", lambda: family_shadow_proxy(fam_dropped_rows),
                                              {}) or {}
        fam["alarm"] = _isolated("family_alarm", lambda: family_gate.alarm(fam["dropped_graded"]), []) or []
        if fam["alarm"]:
            _log("family_alarm", fam["alarm"])
            # v79.19.1 (item 6a, GATES_DEMOTE): the alarm's articles back as demoted candidates, with their shadow grade
            back = _isolated("family_alarm_readmit", lambda: readmit_alarm_rows(fam, fam_dropped_rows, article_rows,
                                                                                 out), []) or []
            if back:
                article_rows = list(article_rows) + back
                fam["readmitted"] = [_label(_key(r["_article"])) for r in back]
        if case_first and graded is not None and legacy:   # v60g (1), v60m: an article whose distinctive element the
            from . import issue_records   # case contradicts or the facts exclude: grade 1 (never one the case is silent on;
            # v79.19.35 (gates): only under GATES_LEGACY)
            stage_meter.mark("distinctive_link")
            named = [issue_records._label(r) for r in dg._refs_in(case)]
            out["distinctive"] = _isolated("distinctive_link", lambda: issue_records.demote_contradicted(
                article_rows, case, analysis, keep=named), {}) or {}
            out["grading"]["distinctive"] = dict(out["distinctive"])     # v60m: each demotion with why, for the sim
            _log("distinctive_link", out["distinctive"], out["distinctive"].get("ms"))
        elif shadow and graded is not None and feature_flags.gates_shadow():    # the demotion on copies, its calls
            from . import issue_records
            stage_meter.mark("distinctive_shadow")
            copies = [dict(r) for r in article_rows]
            named = [issue_records._label(r) for r in dg._refs_in(case)]
            dlog = _isolated("distinctive_shadow", lambda: issue_records.demote_contradicted(
                copies, case, analysis, keep=named), {}) or {}
            out.setdefault("gates_shadow", {})["distinctive_link"] = [
                _label(_key(c["_article"])) for c, r in zip(copies, article_rows)
                if c.get("_article") and c.get("_grade") == 1 and isinstance(r.get("_grade"), int) and r["_grade"] >= 2]
            out["gates_shadow_distinctive_s"] = round(float(dlog.get("ms") or 0) / 1000, 1)
        if graded is not None:
            # v79.19.32: the matter map's grade floor -- an approved entry article with 3 or more co-citing rulings for a
            # matter the case names is graded 2 at least (the grader's grade kept beside it); a record, never a road to
            # the writer of its own. After the distinctive-link demotion (the .32 measure: 5 floored rows demoted back
            # to 1 and cut), the demotion logged beside the grader's grade
            from . import matter_floor
            floor_log = _isolated("map_floor", lambda: matter_floor.apply(article_rows, case, claims=frame_claims),
                                  None)         # v79.19.34: the civil matter's claim articles floored too
            if floor_log and (floor_log.get("raised") or floor_log.get("held")):
                out["map_floor"] = floor_log
                _log("map_floor", floor_log)
            # v79.19.35.2 (row 150): the frame's addebito search's rows floored the same way
            addebito_log = _isolated("addebito_floor", lambda: addebito_floor(article_rows), None)
            if addebito_log and (addebito_log.get("raised") or addebito_log.get("held")):
                out["addebito_floor"] = addebito_log
                _log("addebito_floor", addebito_log)
        article_rows = in_force_rows(article_rows, case, out)        # 79.19.40.13 (item 1): the rows added since
        regime_rows = in_force_rows(regime_rows, case, out)
        out.update(article_rows=article_rows, regime_rows=regime_rows)
        if case_first:          # v60e: a rubrica not its text's, confirmed by a neighbour, is never a topic's
            stage_meter.mark("misaligned")
            _isolated("misaligned", lambda: article_text.confirm_misaligned(
                session, [r for r in article_rows if isinstance(r.get("_grade"), int) and r["_grade"] >= 1]))
        stage_meter.mark("topic_step")
        others: List[Dict[str, Any]] = []
        topics = _isolated("topic_step", lambda: topic_step.build(analysis, article_rows + regime_rows, links, case,
                                                                   others=others), [])
        out["topics"], out["others"] = topics, others
        out["retrieval_top"] = [{**t, **({"gate": gates[t["article"]]} if t["article"] in gates else {})}
                                for t in top]           # v79.7 (item 3): the nightly's table
        out["ranked"] = ranked_labels(out["retrieval_top"])     # v79 (D2), v79.7: the retrieval's own ranking
        out["retrieved"] = [t["article"] for t in every]        # v79.19.13: every article retrieved, before the gates,
        out["gate_of"] = dict(gate_of)                           # and the gate each dropped one went at
        out["retrieved_by"] = dict(retrieved_by)                 # v79.19.17 (answer_trace): the stages that found it
        if case_first:          # v60 (B): the topics from the graded rows; the rules' and tables' attach to them
            from . import topic_groups
            stage_meter.mark("topic_groups")
            t_topics = time.time()
            unit_of = _isolated("units", lambda: topic_groups.units(session, article_rows + ungraded + outside),
                                {}) or {}
            from . import rito_procedure        # v79.19.15 (item 1): a topic of the case's own family never spills
            fams_own = _isolated("own_families", lambda: own_families(rito_procedure.rito_of(frame_matter, case)[0],
                                                                      fams_case), []) or []
            built = _isolated("topic_groups", lambda: topic_groups.build(article_rows, unit_of, (), topics,
                                                                         own_families=fams_own), None)
            out["unit_of"] = unit_of
            out["units"] = {topic_groups._label(topic_groups._ref(r)): sorted(set(unit_of[topic_groups.unit_key(r)]
                                                                                  .values()))
                            for r in article_rows + ungraded + outside
                            if topic_groups._ref(r) and unit_of.get(topic_groups.unit_key(r))}   # v60r (2)
            if built is not None:
                out["topics"], out["others"] = built["topics"], built["others"]
                out["lost_rules"] = built["lost_rules"]
                _isolated("lost_rules", lambda: warn_lost_rules(built["lost_rules"], topics, out, {   # row 129
                    _label(_key(r["_article"])) for r in article_rows if r.get("_article") and r.get("_grade")}))
                own_kept = [{"title": t.get("title"), "code": t.get("code"), "family": t["own_family"]}
                            for t in built["topics"] if t.get("own_family")]
                out["topic_own_family"] = {"families": fams_own, "kept": own_kept}       # v79.19.15 (item 1)
                _log("topic_own_family", out["topic_own_family"])
                out["rubriche"] = topic_groups.rubriche_of(article_rows)
                units = {t.get("unit") for t in built["topics"] if t.get("unit")}
                reserve = [r for r in ungraded
                           if (unit_of.get(topic_groups.unit_key(r)) or {}).get("SEZIONE") in units
                           or (unit_of.get(topic_groups.unit_key(r)) or {}).get("CAPO") in units]
                out["reserve"] = [{**r, "_unit": next(u for u in (unit_of.get(topic_groups.unit_key(r)) or {}).values()
                                                       if u in units)} for r in reserve[:RESERVE_MAX]]
            if outside:         # v60q: the code-area gate's articles, «altri profili» (never graded, never a topic)
                out["others"] = list(out["others"]) + (_isolated("area_profiles", lambda: topic_groups.outside_profiles(
                    outside, unit_of, AREA_OUT_WHY), []) or [])
            co_kept = [_label(_key(r["_article"])) for r in article_rows                     # v79.19.20 (item 4)
                       if (r.get("_co_cited") or r.get("_strong_pass")) and r.get("_article")]    # 79.19.40.16 (2)
            out["topics"] = _isolated("capo_gate_topics", lambda: topic_groups.gate_topics(    # v60q: the anchors the
                out["topics"], scope, gate_log, keep=co_kept), out["topics"])                  # rules attached after
            out["others"] = _isolated("capo_gate_others", lambda: topic_groups.gate_topics(    # the rows' gate
                out["others"], scope, gate_log, "others", keep=co_kept), out["others"])
            out["capo_gate"] = {k: v for k, v in scope.items()} | gate_log
            _log("capo_gate", out["capo_gate"])
            out["grading"]["topics_s"] = round(time.time() - t_topics, 1)
            topics = out["topics"]
            stage_meter.mark("anchor_vectors")      # v60: the graded rows' rubrica vectors, the units' titles
            out["vectors"] = _isolated("anchor_vectors", lambda: topic_groups.topic_vectors(session, out["topics"],
                                                                                           article_rows), None)
        stage_meter.mark("topic_texts")
        pool = {}
        for row in article_rows + regime_rows:
            if row.get("_article"):
                pool.setdefault(_key(row["_article"]), row)
        wanted = list(dict.fromkeys(ref for t in topics for ref in _topic_refs(t)))
        if out.get("co_cited_anchors"):     # v79.19.20 (item 4): an anchor past a topic's TOPIC_ARTICLES, its row kept
            past = _isolated("co_cited_topics", lambda: co_cited_past_topics(topics, article_rows, wanted), []) or []
            if past:
                wanted += past
                out["co_cited_anchors"]["past_topic_limit"] = [_label(_key(r)) for r in past]
        missing = [ref for ref in wanted if ref not in pool]
        by_code = {topic_step._code(d.get("name")): d.get("name") for d in documents if d.get("name")}
        fetch = [(n, c if c in dg._CODE_PREFIXES else by_code.get(c, c)) for n, c in missing]
        fetched = _isolated("topic_texts", lambda: dg._fetch_any(session, documents, fetch, store_), []) if fetch else []
        for row in fetched:
            if row.get("_article"):
                pool.setdefault(_key(row["_article"]), row)
        rows = [pool[ref] for ref in wanted if ref in pool]
        reserve_rows = list(out.get("reserve") or [])
        _isolated("fill_texts", lambda: article_text.fill_texts(session, rows + regime_rows + reserve_rows, store_))
        if case_first:          # v60e: the rows read now checked too; the confirmed ones logged per code
            _isolated("misaligned", lambda: article_text.confirm_misaligned(session, rows))
            _isolated("misaligned_log", lambda: log_misaligned(list(article_rows) + rows))
        out["topics"] = prune_abrogated(out["topics"], rows, out)  # v60c: their texts read, the abrogated ones out
        from . import procedural_facts           # v60 (C): the procedural facts of the topics' criminal / procedural articles
        stage_meter.mark("procedural_facts")
        _isolated("procedural_facts", lambda: procedural_facts.attach(session, rows))
        from . import article_notes             # v72: the lawyer's note di inquadramento, from the store
        _isolated("article_notes", lambda: article_notes.attach(session, rows))
        from . import landmark_rulings, rulings  # v78: his pronunce di riferimento, from the store
        if rulings.enabled():
            _isolated("landmark_rulings", lambda: landmark_rulings.attach(session, rows))
        stage_meter.mark("commi")
        if comma_material.enabled():
            _isolated("commi", lambda: comma_material.attach(session, rows, "strategy", store=store_))
        out["topic_rows"] = rows
        if case_first:          # v79.19.11 (item 5, count only): the graded-2+ articles past a topic's saved rows
            out["topic_rows_cap"] = _isolated("topic_rows_cap", lambda: topic_rows_cap(out.get("topics") or [],
                                                                                    out.get("others") or []), {})
            _log("topic_rows_cap", out["topic_rows_cap"])
    return out


def topic_rows_cap(topics: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """v79.19.11 (item 5, count only -- nothing cut differently): each topic keeps its first TOPIC_ARTICLES planned
    articles as saved rows (_topic_refs); the articles graded 2 or more it lists past them ({limit, past, articles}),
    and those of the topics spilled past TOPICS_MAX ({spilled: {limit, count, articles}})."""
    from . import topic_groups

    def graded(t: Dict[str, Any], label: str) -> int:
        try:
            return int((t.get("grades") or {}).get(label) or 0)
        except (TypeError, ValueError):
            return 0
    past: List[str] = []
    for t in topics or []:
        kept = {_key(r) for r in _topic_refs(t)}
        past += [a for a in t.get("articles") or [] if _key(_parse_label(a)) not in kept and graded(t, a) >= 2
                 and a not in past]
    spilled = [a for t in others or [] if isinstance(t, dict) for a in t.get("articles") or [] if graded(t, a) >= 2]
    return {"limit": TOPIC_ARTICLES, "past": len(past), "articles": past,
            "spilled": {"limit": topic_groups.TOPICS_MAX, "count": len(dict.fromkeys(spilled)),
                        "articles": list(dict.fromkeys(spilled))}}


def family_shadow_rows(rows: Sequence[Dict[str, Any]], top: int = FAMILY_SHADOW_MAX) -> List[Dict[str, Any]]:
    """v79.10 (A5): the family gate's dropped retrieval rows to grade in shadow -- distinct articles, at most top, by
    retrieval order; copies (the shadow grading never touches a row of the pipeline)."""
    out, seen = [], set()
    for r in rows or []:
        ref = r.get("_article")
        if not ref or len(ref) != 2 or _key(ref) in seen:
            continue
        seen.add(_key(ref))
        out.append(copy.copy(r))
        if len(out) >= top:
            break
    return out


def _shadow_doc(row: Dict[str, Any]) -> str:
    return str((row.get("d") or {}).get("name") or (row.get("_article") or ("", ""))[1])


def family_shadow_proxy(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.10 (A5): FAMILY_GATE_SHADOW_GRADE off (or no grading) -- per dropped document, its distinct dropped articles,
    never graded: {doc: {"dropped_articles": n, "articles": [labels], "proxy": True}} («stima (non graduati)»)."""
    out: Dict[str, Any] = {}
    for r in family_shadow_rows(rows, top=10 ** 6):
        x = out.setdefault(_shadow_doc(r), {"dropped_articles": 0, "articles": [], "proxy": True})
        x["articles"].append(_label(r["_article"]))
        x["dropped_articles"] = len(x["articles"])
    return out


def family_shadow_grade(text: str, request: str, rows: Sequence[Dict[str, Any]], analysis: Dict[str, Any]
                        ) -> Dict[str, Any]:
    """v79.10 (A5): the alarm's grading -- with FAMILY_GATE_SHADOW_GRADE on, the family gate's dropped retrieval rows
    (family_shadow_rows: distinct, at most FAMILY_SHADOW_MAX, retrieval order) graded by round 1's grader
    (dg._filter_applicable_articles under the same grading_limits shape, in its own _isolated call), recorded ONLY:
    {doc: {"graded_relevant": n (grade >= 2), "articles": [the labels graded 2 or more]}} -- every graded document,
    nothing else reads it. Off, the grader failing, or nothing dropped: the proxy (family_shadow_proxy)."""
    rows = list(rows or [])
    if not rows:
        return {}
    if not feature_flags.enabled(FAMILY_SHADOW_GRADE_FLAG):
        return family_shadow_proxy(rows)
    from . import defensive_generation as dg
    shadow = family_shadow_rows(rows)
    limits = {"graded": True, "grade_kept": True, "grade_all": True, "rounds": ROUND1_GRADE_ROUNDS,
              "prefilter": dg.grade_prefilter_n(),
              "prefilter_keep": [f"{r['_article'][0]} {r['_article'][1]}" for r in shadow]}
    with dg.grading_limits(limits):
        graded = _isolated("family_shadow_grading", lambda: dg._filter_applicable_articles(
            text, request, shadow, analysis), None)
    if graded is None:
        return family_shadow_proxy(rows)
    out: Dict[str, Any] = {}
    for r in shadow:
        out.setdefault(_shadow_doc(r), {"graded_relevant": 0, "articles": []})
    for g in graded or []:
        if not g.get("_article") or not isinstance(g.get("_grade"), int) or g["_grade"] < 2:
            continue
        x = out.setdefault(_shadow_doc(g), {"graded_relevant": 0, "articles": []})
        label = _label(g["_article"])
        if label not in x["articles"]:
            x["articles"].append(label)
            x["graded_relevant"] = len(x["articles"])
            x.setdefault("grades", {})[label] = int(g["_grade"])      # v79.19.1 (item 6a): read by readmit_alarm_rows
    return out


def rule_anchor_rows(session, documents: List[Dict[str, Any]], rule_topics: Sequence[Dict[str, Any]],
                     article_rows: Sequence[Dict[str, Any]], regime_rows: Sequence[Dict[str, Any]], store=None
                     ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """v60n: the fired rules' and tables' anchor articles (topic_step's topics: each its anchor) as candidates, graded
    like any other (the caller keeps them past the prefilter) -- they make a topic only when graded 2 or more
    (topic_groups.build). One already a candidate is tagged _rule_anchor (its topic's source); one among the tools' rows
    is copied (their tags left); the others read. (the rows added, the log {"anchors", "already", "from_tools", "read",
    "unread", "keep": the grader's labels of every anchor now a candidate})."""
    from . import article_text, defensive_generation as dg, topic_step
    have = {_key(r["_article"]): r for r in article_rows or [] if r.get("_article")}
    tools = {_key(r["_article"]): r for r in regime_rows or [] if r.get("_article")}
    anchors: Dict[Tuple[str, str], str] = {}
    for rt in rule_topics or []:
        if rt.get("anchor"):
            anchors.setdefault(_key(_parse_label(rt["anchor"])), str(rt.get("source") or rt.get("title") or ""))
    log: Dict[str, Any] = {"anchors": [_label(k) for k in anchors], "already": [], "from_tools": [], "read": [],
                           "unread": []}
    added, missing = [], []
    for key, source in anchors.items():
        if key in have:
            have[key].setdefault("_rule_anchor", source)
            log["already"].append(_label(key))
        elif key in tools:
            row = {k: v for k, v in tools[key].items() if not k.startswith("_") or k == "_article"}
            added.append({**row, "_rule_anchor": source})
            log["from_tools"].append(_label(key))
        else:
            missing.append((key, source))
    if missing:
        by_code = {topic_step._code(d.get("name")): d.get("name") for d in documents if d.get("name")}
        fetch = [(n, c if c in dg._CODE_PREFIXES else by_code.get(c, c)) for (n, c), _ in missing]
        got: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in dg._fetch_any(session, documents, fetch, store) or []:
            if row.get("_article"):
                got.setdefault(_key(row["_article"]), row)
        for key, source in missing:
            if key in got:
                added.append({**got[key], "_rule_anchor": source})
                log["read"].append(_label(key))
            else:
                log["unread"].append(_label(key))
    if added:
        article_text.fill_texts(session, added, store)
    log["keep"] = [f"{r['_article'][0]} {r['_article'][1]}" for r in added] + \
        [f"{have[_key(_parse_label(label))]['_article'][0]} {have[_key(_parse_label(label))]['_article'][1]}"
         for label in log["already"]]
    return added, log


def attach_side(topics: List[Dict[str, Any]], hypotheses: Sequence[Dict[str, Any]], vectors: Optional[Dict[str, Any]],
                rubriche: Optional[Dict[str, str]], search: Optional[Dict[str, Any]] = None, codes: Sequence[str] = ()
                ) -> Tuple[List[Dict[str, Any]], str]:
    """(unanchored, method): the topics' hypotheses replaced by these (v60c: the rubriche by stems, then the titles by
    similarity; the embedding failing, by words). v60e: an unanchored one logs what was searched for it -- its
    institutions, their rubricated names and the first-read search's hits for them. v60n: a procedural code's topic
    anchors only a procedural institution, the area's substantive code first (codes; search["procedural"])."""
    from . import topic_groups
    for t in topics:
        t["hypotheses"] = []
    hypotheses = list(hypotheses or [])
    unanchored: List[Dict[str, Any]] = []
    method = "none"
    procedural = list((search or {}).get("procedural") or [])
    if vectors is not None and hypotheses:
        matched = _isolated("anchor_hypotheses", lambda: topic_groups.anchor_by_similarity(
            topics, vectors, hypotheses, rubriche=rubriche or {}, codes=codes, procedural_names=procedural), None)
        if matched is not None:
            unanchored, entries = matched
            method = "rubrica/titolo"
            hits = (search or {}).get("hits") or {}
            tried = (search or {}).get("tried") or {}
            for entry, h in zip(entries, hypotheses):
                if not entry.get("attached"):
                    names = list(h.get("rubricated") or []) + list(h.get("institutions") or [])
                    entry["searched"] = {"names": names, "tried": {n: tried.get(n) for n in names if n in tried},
                                         "hits": {n: hits.get(n) for n in names if n in hits}}
                entry["party"] = h.get("party")
                _log("hypothesis_anchor", entry)
    if method == "none" and rubriche is not None:      # the embedding failed: by words, as before
        unanchored = topic_groups.attach_hypotheses(topics, hypotheses, rubriche, procedural)
        method = "words"
    elif method == "none":
        unanchored = list(hypotheses)
    return unanchored, method


def _pool_rubriche_labels(state: Dict[str, Any]) -> Dict[str, str]:
    """{"N code": rubrica} of the session's pool and rows, for re-anchoring."""
    from . import topic_groups
    out = {f"{p['_article'][0]} {topic_groups.topic_step._code(p['_article'][1])}": p.get("rubrica") or ""
           for p in state.get("pool") or [] if p.get("_article")}
    out.update(topic_groups.rubriche_of(_restored_rows(state.get("rows"))))
    return out


def reside(state: Dict[str, Any], client: str = "", renumber: Sequence[List[int]] = (), reorder: bool = True
           ) -> Dict[str, Any]:
    """v60e: the client settled (stated, answered, or the one an answer assumes: client), its side drives the case-first
    topics -- its own lines of the first read attached (case_read.side), re-read once for it (bounded, READ_SECONDS)
    when the read has none of its lines, then the topics re-ordered (topic_groups.order), so the immediate answer
    (default_choice) is its. renumber: lists of topic numbers (1-based) remapped in place to the new order, as is
    state["chosen"]. Logged; {} when nothing to do."""
    from . import case_read, topic_groups
    topics = state.get("topics") or []
    if not case_first_enabled() or not state.get("read") or not _case_first_topics(topics):
        return {}
    analysis = _restored_analysis(state["analysis"])
    client = (client or str(analysis.get("parte_assistita") or (state.get("answered") or {}).get("parte_assistita")
                            or "")).strip()
    if not client:
        return {}
    if state.get("read_side") and case_read.same_party(state["read_side"], client):
        _log("reside", {"client": client, "skipped": "lette già per questa parte", "read_side": state["read_side"],
                        "lines": len(case_read.side(state["read"].get("hypotheses") or [], client)), "verified": True})
        return {}
    read = dict(state["read"])
    hyps = list(read.get("hypotheses") or [])
    mine = case_read.side(hyps, client)
    before_parties = sorted({h.get("party") for h in hyps if h.get("party")})
    rerun_ms = None
    if not mine:
        t0 = time.time()
        reread = case_read.start(state.get("text") or "", state.get("request") or "", state.get("lang") or "it",
                                 reader=lambda t, r, lang: case_read.read(t, r, lang, client=client)).result()
        rerun_ms = round((time.time() - t0) * 1000)
        mine = [{**h, "party": client} for h in reread.get("hypotheses") or []]
        read["hypotheses"] = hyps + mine
        read["unknown"] = list(read.get("unknown") or []) or list(reread.get("unknown") or [])
        state["read"] = _jsonable(read)
    before = list(topics)
    unanchored, method = attach_side(topics, mine, topic_groups.topic_vectors(None, topics), _pool_rubriche_labels(state),
                                     {"procedural": state.get("procedural") or []}, area_codes(analysis))
    if reorder:                 # the answer step (topics already chosen) only re-attaches
        topic_groups.order(topics)
    where = {id(t): i for i, t in enumerate(topics, 1)}
    remap = {i: where[id(t)] for i, t in enumerate(before, 1)}
    for numbers in list(renumber) + [state.setdefault("chosen", [])]:
        numbers[:] = [remap.get(n, n) for n in numbers]
    state["unanchored"] = _jsonable(unanchored)
    state["read_side"] = client
    # v60g (4): the re-read verified -- the client's own lines, each its party, attached to the topics
    verified = bool(mine) and all(case_read.same_party(h.get("party"), client) for h in mine)
    entry = {"client": client, "lines": len(mine), "rerun_ms": rerun_ms, "reread": rerun_ms is not None,
             "method": method, "anchored": len(mine) - len(unanchored), "verified": verified,
             "parties_read": before_parties, "attached": sum(len(t.get("hypotheses") or []) for t in topics),
             **({} if verified else {"why": "la rilettura non ha dato linee della parte" if rerun_ms is not None
                                     else "nessuna linea della parte"}),
             "order": [t.get("title") for t in topics],
             "moved": {before[i - 1].get("title"): j for i, j in remap.items() if i != j}}
    _log("reside", entry)
    return entry


def log_misaligned(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    """v60e: the rows whose rubrica is not their text's (article_text.row_misaligned), per code, with their node ids --
    one journal line for ingestion."""
    from .article_text import row_misaligned
    out: Dict[str, List[Dict[str, str]]] = {}
    seen = set()
    for r in rows:
        bad = row_misaligned(r) if r.get("_article") else None
        if not bad:
            continue
        s, d = r.get("s") or {}, r.get("d") or {}
        node = str(s.get("id") or f"{d.get('id') or ''}::{s.get('name') or ''}")
        if node in seen:
            continue
        seen.add(node)
        out.setdefault(_key(r["_article"])[1], []).append({"article": r["_article"][0], "id": node, **bad})
    if out:
        _log("misaligned", {"by_code": out})
    return out


def anchor_channel(row: Dict[str, Any]) -> str:
    """v60h (4): the channel that brought an article: the first read's («rubrica», «testo», «indice»), else the
    retrieval's own («ricerca»)."""
    if row.get("_first_read"):
        return str(row.get("_first_read_channel") or "rubrica")
    return "ricerca"


def log_anchor_channels(topics: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v60h (4): per topic, its anchor and the channel that found it (anchor_channel); logged as anchor_channels."""
    by_label = {}
    for r in rows or []:
        if r.get("_article"):
            by_label.setdefault(_label(_key(r["_article"])), r)
    out = []
    for t in topics or []:
        anchor = str(t.get("anchor") or "")
        row = by_label.get(_label(_key(_parse_label(anchor)))) if anchor else None
        out.append({"topic": t.get("title"), "anchor": anchor,
                    "channel": anchor_channel(row) if row else "fuori dal pool",
                    "institution": (row or {}).get("_first_read") or ""})
    counts: Dict[str, int] = {}
    for x in out:
        counts[x["channel"]] = counts.get(x["channel"], 0) + 1
    _log("anchor_channels", {"anchors": out, "by_channel": counts})
    return out


def _with_texts(found: Dict[str, Any]) -> None:
    """The topics' planned articles a late step added (an offence) among the rows kept with their text."""
    have = {_key(r["_article"]) for r in found.get("topic_rows") or [] if r.get("_article")}
    pool = {_key(r["_article"]): r for r in found.get("article_rows") or [] if r.get("_article")}
    for t in found.get("topics") or []:
        for label in _topic_refs(t):
            key = _key(label)
            if key not in have and key in pool:
                found.setdefault("topic_rows", []).append(pool[key])
                have.add(key)


def _case_branches_early(text: str, request: str):
    """v60b: the pool fusion's case-only branches (its baseline search, its distill call and searches) started beside
    the analysis, whose four calls are a chain (frame and facts at once, then the fact issues, then the analysis): the
    retrieval takes their results (defensive_generation.prefetch_case_branches). Nothing without the fusion."""
    import contextlib
    from . import defensive_generation as dg, stage_meter
    if not (feature_flags.enabled(dg.CASE_ANALYSIS_FLAG) and feature_flags.enabled(dg._CASE_POOL_FUSION_FLAG)):
        return contextlib.nullcontext()
    try:
        from .main import NEO4J_DATABASE, driver
    except Exception as exc:          # no graph: the retrieval runs them itself
        logger.warning("interactive: the case branches not started early: %s", exc)
        return contextlib.nullcontext()
    return dg.prefetch_case_branches(stage_meter.counted(driver), NEO4J_DATABASE, text, request)


def prune_abrogated(topics: List[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                    fates: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """v60c: an article whose text is its abrogation (article_text.row_abrogated) is no topic's article, planned,
    matched or anchor (the next article anchors); a topic left with none is gone. Logged. 79.19.40.39 (part 1g): fates
    -- each one's fate recorded (fit_feed.note_fate)."""
    from .article_text import row_abrogated, row_misaligned
    gone = {_label(_key(r["_article"])) for r in rows if r.get("_article") and row_abrogated(r)}
    wrong = {_label(_key(r["_article"])) for r in rows if r.get("_article") and row_misaligned(r)}   # v60e
    gone |= wrong
    if not gone:
        return topics
    if fates is not None:
        from . import fit_feed
        fit_feed.note_fate(fates, sorted(gone - wrong), "abrogated_out", "testo abrogato")
        fit_feed.note_fate(fates, sorted(wrong), "abrogated_out", "rubrica non del suo testo")
    out = []
    for t in topics:
        arts = list(t.get("articles") or [])
        planned = int(t.get("planned") or len(arts))
        kept = [a for a in arts if _label(_key(_parse_label(a))) not in gone]
        if not kept:
            continue
        t = {**t, "articles": kept, "planned": len([a for a in arts[:planned] if a in kept]) or 1,
             "matched": [a for a in t.get("matched") or [] if a in kept]}
        if _label(_key(_parse_label(t.get("anchor") or ""))) in gone or t.get("anchor") not in kept:
            t["anchor"] = kept[0]
        out.append(t)
    _log("abrogated_out", {"articles": sorted(gone - wrong), "misaligned": sorted(wrong), "topics_before": len(topics),
                           "topics_after": len(out)})
    return out


def rules_in_area(analysis: Dict[str, Any]) -> List[str]:
    """v60d (INTERACTIVE_CASE_FIRST; a servitù rule on a succession): a fired rule fires only on a case whose areas (the
    frame's) hold the rule's own area -- not merely its family (civile) -- unless the rule names its families. The ids
    taken out (logged); nothing without the case's areas."""
    from . import fact_signals
    signals = _signals(analysis)
    areas = set(_areas(analysis))
    if not case_first_enabled() or not areas or not signals.get("fired"):
        return []
    explicit = {r["id"] for r in _isolated("rules", fact_signals.load_rules, []) or [] if r.get("families")}
    out = [r for r in signals["fired"] if r.get("area") and r["area"] not in areas and r.get("id") not in explicit]
    if out:
        gone = {r["id"] for r in out}
        signals["fired"] = [r for r in signals["fired"] if r.get("id") not in gone]
        _log("rules_area", {"areas": sorted(areas), "not_fired": [f"{r['id']} ({r['area']})" for r in out]})
    return [r["id"] for r in out]


def procedural_nearest(session, query: str, code: str, n: int) -> List[Dict[str, Any]]:
    """79.19.40.36 (part 2, PROCEDURAL_SEARCH): the procedural code's sections nearest the query -- the query embedded
    (embed_query, as the article searches), the primary index asked for its n nearest primary Sections, only those of
    the document the code's name opens kept (defensive_generation._CODE_PREFIXES), one per article: [{ref, score}] best
    first."""
    from . import defensive_generation as dg
    prefix = dg._CODE_PREFIXES.get(code)
    if not prefix:
        return []
    embedding = list(dg.embedding_model.embed_query(query))
    found = session.run(
        "CALL db.index.vector.queryNodes($index, $fetch, $embedding) YIELD node, score "
        "WHERE 'Section' IN labels(node) AND node.plain_text IS NOT NULL AND node.plain_text <> '' "
        "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.document_type = 'primary' AND d.name STARTS WITH $prefix "
        "RETURN node.name AS name, d.name AS doc_name, score ORDER BY score DESC, doc_name, name",
        index=(dg._CASE_POOL_PRIMARY_INDEX or "").strip(), fetch=int(n), embedding=embedding, prefix=prefix).data()
    out, seen = [], set()
    for row in dg.one_per_article(found)[0]:
        ref = dg._row_to_fusion_ref({"s": {"name": row.get("name")}, "d": {"name": row.get("doc_name")}})
        if ref and ref[1] == code and ref not in seen:
            seen.add(ref)
            out.append({"ref": ref, "score": float(row.get("score") or 0.0)})
    return out


def _analysed_and_retrieved(text: str, request: str, lang: str, analysis: Dict[str, Any], t0: float, meter,
                            pending=None, frame_matter: str = "", accused: bool = False,
                            frame_queries: Sequence[Tuple[str, str]] = (), co_cited_lead: str = "",
                            frame_parties: Sequence[str] = (), frame_consumer: str = "",
                            frame_claims: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """The analysis' last steps and retrieval, under the request's stage meter; the times as "_t1", "_t2"."""
    from . import defensive_generation as dg
    meter.mark("unstated_rules")
    if case_first_enabled():        # v60d: §4's criminal content only from the store, for the topics' offences
        analysis["store_offences_only"] = True
    _isolated("rules_area", lambda: rules_in_area(analysis))
    analysis[CASE_KEY] = dg._case_text(text, request)
    _isolated("unstated_rules", lambda: mark_unstated(analysis))
    t1 = time.time()
    found = _isolated("retrieval", lambda: _retrieve(text, request, lang, analysis, pending,
                                                     **({"frame_matter": frame_matter} if frame_matter else {}),
                                                     **({"accused": True} if accused else {}),
                                                     **({"frame_queries": frame_queries} if frame_queries else {}),
                                                     **({"co_cited_lead": co_cited_lead} if co_cited_lead else {}),
                                                     **({"frame_parties": frame_parties} if frame_parties else {}),
                                                     **({"frame_consumer": frame_consumer} if frame_consumer else {}),
                                                     **({"frame_claims": list(frame_claims)} if frame_claims else {})),
                      {"article_rows": [], "regime_rows": [], "topics": [], "others": [], "topic_rows": []})
    meter.stop()
    return {**found, "_t1": t1, "_t2": time.time()}


def framed_args(intake: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.14.0: analyse_case's frame argument -- {"frame": the intake's case frame} with CASE_FRAME on and a frame, {}
    otherwise (the call as 79.13.0's)."""
    got = intake_frame(intake)
    return {"frame": got} if got is not None else {}


def intake_frame(intake: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """v79.14.0: the case frame an intake carries (CASE_FRAME on), else None."""
    from . import case_frame
    got = (intake or {}).get("case_frame") if isinstance(intake, dict) else None
    return got if case_frame.enabled() and isinstance(got, dict) and isinstance(got.get("frame"), dict) else None


def analyse_case(text: str, request: str = "", lang: str = "it", frame: Optional[Dict[str, Any]] = None
                 ) -> Dict[str, Any]:
    """Step 1: the analysis object, as a new state (TOPICS_OFFERED is set by round1). v79.14.0: frame -- the request's
    case frame (CASE_FRAME): its institution the first read's first (frame_institution), its client the read's."""
    from . import case_read, defensive_generation as dg, line_step, render_computed, stage_meter
    t0 = time.time()
    reserve = line_step.reserve_log() if line_step.enabled() else None     # v79.19.36 (C): the step's seconds
    if reserve:                                                             # reserved before retrieval runs
        _log("step_reserve", reserve)
    pending = case_read.start(text, request, lang) if case_first_enabled() else None     # v60 (A): beside the rest
    if pending is not None:     # 79.19.40.35 (part 2, READ_PROCEDURAL): the procedural reading beside the first
        from . import read_procedural
        pending.procedural = _isolated("read_procedural_start", lambda: read_procedural.start(text, request))
    framed_client = str((((frame or {}).get("frame") or {}).get("cliente") or {}).get("nome") or "")
    if pending is not None and frame_institution(frame):
        pending = _FramedRead(pending, frame_institution(frame))
    meter = stage_meter.Meter("round1")         # v60: seconds and calls per stage, one journal line
    with meter.active(), _case_branches_early(text, request):
        meter.mark("analysis")
        analysis = dg._analyse_case_for_pipeline(text, lang, request)
        _isolated("relative_periods", lambda: relative_periods(analysis, text, request))      # v60g (6)
        _isolated("terms_untriggered", lambda: trigger_terms(analysis, text, request))         # v60h (3)
        defence = _isolated("round_defence", lambda: round_defence(frame), {}) or {}     # v79.19.12 (item 4)
        queries = _isolated("frame_queries", lambda: frame_queries(frame), []) or []    # v79.19.15 (item 5)
        lead = _isolated("co_cited_lead", lambda: co_cited_lead_of(frame), "") or ""      # v79.19.20 (item 4)
        parties = _isolated("frame_parties", lambda: frame_party_names(frame), []) or []     # v79.19.29 (E)
        consumer = _isolated("frame_consumer", lambda: frame_consumer(frame, f"{text} {request}"), "") or ""   # v79.19.32
        claims = _isolated("matters_areas", lambda: matters_areas(analysis, frame, f"{text} {request}"), []) or []
        _isolated("rito_family", lambda: rito_family(analysis, frame))          # v79.19.35 (row 142)
        found = _analysed_and_retrieved(text, request, lang, analysis, t0, meter, pending,
                                        frame_matter=verified_matter(frame),     # v79.19.11 (items 2, 3)
                                        **({"accused": True} if defence.get("accused") else {}),
                                        **({"frame_queries": queries} if queries else {}),
                                        **({"co_cited_lead": lead} if lead else {}),
                                        **({"frame_parties": parties} if parties else {}),       # v79.19.29 (E)
                                        **({"frame_consumer": consumer} if consumer else {}),    # v79.19.32
                                        **({"frame_claims": claims} if claims else {}))          # v79.19.34
    t1, t2 = found.pop("_t1"), found.pop("_t2")
    round1_stages = meter.as_log()
    _log("retrieval", round1_stages)
    if reserve:                 # v79.19.36 (C): what retrieval took against its budget (the answer's target less the
        reserve = {**reserve, "retrieval_s": round(t2 - t0, 1),                                  # step's reserve)
                   "over_budget": round(t2 - t0, 1) > reserve["retrieval_budget_s"]}
        _log("retrieval_budget", reserve)
    read = pending.result() if pending is not None else {}
    from . import reading_store             # 79.19.40.18 (part 2): every call that reads the case is back -- stored
    _isolated("reading_store", reading_store.finish)
    unanchored: List[Dict[str, Any]] = []
    read_side = ""
    if pending is not None:
        from . import topic_groups
        hypotheses = read.get("hypotheses") or []
        # v60e: the client known now (the analysis', else the read's): its lines; unknown: every party's
        known = str(analysis.get("parte_assistita") or (read.get("client") or {}).get("name") or "").strip()
        if framed_client:           # v79.14.0: the frame's client, whatever the extraction or the read say
            from . import case_frame
            if known and not case_frame.same_value("cliente", known, framed_client):
                case_frame.conflict(frame, "cliente", "first_read.client", known, framed_client)
            known = framed_client
        mine = case_read.side(hypotheses, known) if known else []
        read_side = known if mine else ""
        unanchored, method = attach_side(found["topics"], mine or hypotheses, found.get("vectors"),
                                         found.get("rubriche"), found.get("first_read_search"), area_codes(analysis))
        if found.get("rubriche") is not None:       # v60c: every identified offence in a topic
            found["offences"] = _isolated("offences", lambda: topic_groups.ensure_offences(
                found["topics"], found.setdefault("others", []), found["article_rows"], found.get("unit_of") or {},
                hypotheses), []) or []
            _with_texts(found)
        topic_groups.mark_area(found["topics"], area_codes(analysis))     # v60d: the area's code first, by institution
        topic_groups.order(found["topics"])
        _log("topic_order", {"codes": area_codes(analysis),
                             "topics": [{"title": t.get("title"), "code": t.get("code"), "in_area": t.get("in_area"),
                                         "institutions": sorted(topic_groups.institutions_of(t))}
                                        for t in found["topics"]]})
        _isolated("anchor_channels", lambda: log_anchor_channels(found["topics"], found["article_rows"]))   # v60h (4)
        _log("first_read_parties", {          # v60g (4): every named party's lines while the client is not known
            "client_known": bool(known), "parties": [p.get("name") for p in read.get("parties") or []],
            "with_lines": sorted({h.get("party") for h in hypotheses if h.get("party")}),
            "missing": case_read.missing_parties(read), "topped_up": read.get("topped_up"),
            "alternatives": [a.get("name") for a in read.get("alternatives") or []]})
        _log("hypotheses", {"n": len(hypotheses), "anchored": len(hypotheses) - len(unanchored),
                            "unanchored": len(unanchored), "method": method,
                            "ms": round(pending.ms) if pending.ms is not None else None,
                            "wait_ms": round(pending.wait_ms or 0), "llm": pending.llm, "timed_out": pending.timed_out,
                            "budget_s": case_read.READ_SECONDS})
    rendered = _isolated("render_computed", lambda: render_computed.render(analysis, party(analysis)), "") or ""
    state = {
        "schema": SCHEMA, "version": 0, "state": "", "created": _now().isoformat(), "lang": lang,
        "text": text, "request": request, "additions": [],
        "analysis": _jsonable({**{k: v for k, v in analysis.items() if k != "topics"},
                               CASE_KEY: dg._case_text(text, request)}),
        "topics": _jsonable(found["topics"]), "others": _jsonable(found.get("others") or []),
        "units": _jsonable(found.get("units") or {}),            # v60r (2): each article's Sezione / Capo
        "rows": [_compact_row(r) for r in found["topic_rows"]],
        "ranked": list(found.get("ranked") or []),                         # v79 (D2)
        "retrieval_top": _jsonable(found.get("retrieval_top") or []),      # v79.7 (item 3)
        "retrieved": list(found.get("retrieved") or []),                   # v79.19.13
        "gate_of": dict(found.get("gate_of") or {}),                       # v79.19.13
        "retrieved_by": _jsonable(found.get("retrieved_by") or {}),        # v79.19.17 (scripts/answer_trace.py)
        "gate_strong_pass": _jsonable(found.get("gate_strong_pass") or {}),  # 79.19.40.16 (item 2)
        **({"grade_verdicts": _jsonable(found["grade_verdicts"])} if found.get("grade_verdicts") else {}),   # .15 (6)
        "defence_gate": _jsonable(found.get("defence_gate") or {}),         # v79 (D1, D4)
        "family_gate": _jsonable(found.get("family_gate") or {}),           # v79.9 (C1, C2)
        "code_scope": _jsonable(found.get("code_scope") or {}),             # v79.12.1: the Capo-scope gate, every book
        "tool_rows": [_compact_row(r) for r in found["regime_rows"]],
        "pool": [{"_article": list(r["_article"]), "_multi_signal": bool(r.get("_multi_signal")),
                  "rubrica": str((r.get("s") or {}).get("titolo_articolo") or "")}
                 for r in found["article_rows"] if r.get("_article")],
        "rendered": rendered, "answered": {}, "chosen": [], "angle": "", "changes": [], "answers": {},
        "timings": {"analysis_s": round(t1 - t0, 1), "retrieval_s": round(t2 - t1, 1),
                    "round1_stages": {k: v for k, v in round1_stages.items() if k.endswith("_s")},
                    "round1_llm": round1_stages.get("total_llm"),                   # v79.8 (A5)
                    "graded_round1": (found.get("grading") or {}).get("graded"),
                    **({"step_reserve": reserve} if reserve else {}),              # v79.19.36 (C)
                    **({f"{k}": v for k, v in round1_stages.items() if k.endswith("_queries")})},   # (E)
        "grade_funnel": _jsonable(found.get("grade_funnel") or {}),
        "rito_procedure": _jsonable(found.get("rito_procedure") or {}),           # v79.19.14 (d)
        "frame_query": _jsonable(found.get("frame_query") or {}),                 # v79.19.15 (item 5)
        "co_cited_anchors": _jsonable(found.get("co_cited_anchors") or {}),       # v79.19.20 (item 4)
        "round1_graded": dict((found.get("grading") or {}).get("grades") or {}),  # v79.19.16 (item 2)
        "grade3_cited": _jsonable(found.get("grade3_cited") or {}),               # v79.19.16 (item 2)
        "topic_own_family": _jsonable(found.get("topic_own_family") or {}),       # v79.19.15 (item 1)
        "general_part_gate": _jsonable(found.get("general_part_gate") or {}),     # v79.19.14 (c)
        # 79.19.40.39 (part 1): the gate-open general part (1a), the first read's log (1d), the pool's fates (1g)
        **({"general_part_open": list(found["general_part_open"])} if found.get("general_part_open") else {}),
        **({"first_read_search": _jsonable(found["first_read_search"])}
           if isinstance(found.get("first_read_search"), dict) else {}),
        **({"pool_fates": _jsonable(found["pool_fates"])} if found.get("pool_fates") else {}),
        "map_floor": _jsonable(found.get("map_floor") or {}),                     # v79.19.32 (3)
        "addebito_floor": _jsonable(found.get("addebito_floor") or {}),           # v79.19.35.2 (row 150)
        "gate_demoted_by": dict(found.get("gate_demoted_by") or {}),              # v79.19.1 (item 6a, GATES_DEMOTE)
        "gate_demoted": _jsonable(found.get("gate_demoted") or {}),
        "sources_missing": list(found.get("sources_missing") or []),             # 79.19.40.6 (item 3)
        # v79.19.35 (the measure): the reranker's places, the removed gates and their shadows, the chapter pulls --
        # the .35 measure's round 1 computed them and this state left them out (saved empty)
        **{k: _jsonable(found.get(k)) for k in ROUND1_MEASURE_KEYS if found.get(k) is not None}}
    if pending is not None:     # v60: the first read, the hypotheses no topic anchors, the rows for the answer step
        state.update(read=_jsonable(read), unanchored=_jsonable(unanchored), read_side=read_side,
                     procedural=list((found.get("first_read_search") or {}).get("procedural") or []),   # v60n
                     reserve=[_compact_row(r) for r in found.get("reserve") or []],
                     grading=_jsonable(found.get("grading") or {}), lost_rules=list(found.get("lost_rules") or []),
                     capo_gate=_jsonable(found.get("capo_gate") or {}),                 # v60q
                     area_gate=_jsonable(found.get("area_gate") or {}))
        state["timings"].update(first_read_llm=pending.llm if isinstance(pending.llm, int) else None,       # v79.8
                                first_read_s=round(pending.ms / 1000, 1) if pending.ms is not None else None,
                                first_read_wait_s=round((pending.wait_ms or 0) / 1000, 1),
                                grading_s=(found.get("grading") or {}).get("s"),
                                topics_s=(found.get("grading") or {}).get("topics_s"))
    state["questions"] = _isolated("questions", lambda: questions(_restored_analysis(state["analysis"]), (),
                                                                  state["topics"], state["rows"]), [])
    if pending is not None:     # v60c (5): what the case does not say, asked (after the rules' and tables' questions)
        state["read_unknown"] = list(read.get("unknown") or [])     # v60d: after the rules' questions, never before
        dropped: List[Dict[str, Any]] = []
        state["questions"] = with_read_questions(state["questions"], state["read_unknown"], {}, dropped,
                                                 case=case_text(state), names=party_names_of(state),
                                                 client=client_of(state))
        state["qualifications"] = [d["point"] for d in dropped if d.get("dropped") == "qualificazione"]    # v60l
        state["states_of_mind"] = [d["point"] for d in dropped if d.get("dropped") == "stato soggettivo"]  # v60q
        _log("first_read_questions", {"raw": state["read_unknown"], "raw_reply": read.get("unknown_raw"),
                                      "asked": [q["id"] for q in state["questions"] if q["id"].startswith("read_")],
                                      "dropped": dropped})
    if pending is not None:     # v60f: the per-article records, the intermediate representation the answer carries on
        _isolated("records", lambda: build_records(state, list(found["topic_rows"]) + list(found["article_rows"])))
    touch(state, "analysis")
    _log("analysis", {"topics": [t.get("title") for t in state["topics"]], "rows": len(state["rows"]),
                      "questions": [q["id"] for q in state["questions"]], "rendered_chars": len(rendered),
                      "timings": state["timings"]}, (time.time() - t0) * 1000)
    return state


# --- 2c. the questions ----------------------------------------------------------------------------------------------

def _low(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _blank(value: Any) -> bool:
    return not str(value or "").strip()


def _present_year(facts: Dict[str, Any]) -> int:
    from . import fact_signals
    now = fact_signals.present(facts)
    if now:
        return now[1][0].year
    latest = fact_signals.latest_fact(facts)
    return latest[1][0].year if latest else _now().year


_DETENTION_RE = r"conduttor|inquilin|locatari|comodatari|affittuari|locazion|comodat|affitt|detenzion"

# a requisite's words -> the fact it needs (requisite_status reads the facts; the questions ask the unknown ones)
_REQUISITE_FACTS: Tuple[Tuple[str, str], ...] = (
    (r"visibil|apparent|permanent", "work_visible"),
    (r"stato dal quale risulta|post[eoa] o lasciat", "work_at_separation"),
    (r"stesso proprietario|unico proprietario|cessarono di appartenere", "common_owner"),
    (r"alienazion|divisione|separa|attualmente divisi|cessarono di appartenere", "separation_act"),
    (r"intercluso|chiuso|uscita sulla via pubblica|accesso alla via pubblica|circondato da fondi", "landlocked"),
    (r"insufficient|inadatt|disagevol|ampliament", "access_insufficient"),
    (r"vent\w* anni|ventenn|possesso continuato|continuat\w* per|per (?:dieci|venti) anni", "possession_years"),
    (r"violen|clandestin|pacific", "possession_peaceful"),
    (r"titolo\b|trascritt|trascrizion", "title_from_non_owner"),
    # v56: art. 52 co. 2 c.p.
    (r"legittimamente detenut", "weapon_lawful"),
    (r"desistenza", "no_desistance"),
    (r"pericolo d['’]\s*aggression", "aggression_danger"),
)
# the fact -> the question family that asks it (a fact with none is never asked)
_FAMILY = {"work_visible": "opera_separazione", "work_at_separation": "opera_separazione",
           "common_owner": "atto_separazione", "separation_act": "atto_separazione",
           "possession_years": "possesso_inizio", "landlocked": "accesso_alternativo",
           "access_insufficient": "accesso_alternativo", "fact_date": "data_fatto", "notice_date": "data_messa_in_mora",
           "act_notice_date": "atto_notifica", "measure_date": "data_misura", "weapon_lawful": "arma_detenuta",
           "no_desistance": "desistenza", "aggression_danger": "pericolo_aggressione", "elusive_act_date": "data_atto_elusivo",
           "judgment_date": "data_giudicato"}
# a table topic's question families (topic_tables "questions") -> the fact each asks
_FAMILY_FACT = {"data_fatto": "fact_date", "data_messa_in_mora": "notice_date", "atto_notifica": "act_notice_date",
                "data_misura": "measure_date", "arma_detenuta": "weapon_lawful", "desistenza": "no_desistance",
                "pericolo_aggressione": "aggression_danger", "data_atto_elusivo": "elusive_act_date",
                "data_giudicato": "judgment_date"}
# v56: the defence's facts (art. 52 co. 2 c.p.), in facts["defence"][0]: fact -> (its field, the question asks it inverted)
_DEFENCE = {"weapon_lawful": ("weapon_lawful", False), "no_desistance": ("no_desistance", True),
            "aggression_danger": ("aggression_danger", False)}
# an open term's topic asks the date its term runs from: the fact (prescription, querela) or the notice (a contract's)
_TERM_FACTS = {"querela": "fact_date", "prescrizione_extracontrattuale": "fact_date", "prescrizione_circolazione": "fact_date",
               "prescrizione_ordinaria": "notice_date", "denuncia_vizi_vendita": "notice_date",
               "denuncia_difformita_appalto": "notice_date", "denuncia_conformita_consumo": "notice_date",
               "denuncia_gravi_difetti": "notice_date", "ricorso_tar": "act_notice_date", "ricorso_tar_appalti": "act_notice_date",
               "nullita_giudicato": "elusive_act_date", "ottemperanza": "judgment_date"}
_TAR_TERMS = ("ricorso_tar", "ricorso_tar_appalti")
_MEASURE_RE = r"ordinanz\w* cautelar|misur\w* cautelar|custodia cautelare|arresti domiciliari|arrest"
_NOTICE_RE = r"diffid|messa in mora|mett\w* in mora|contestaz|reclam|denunci|raccomandat|pec\b"
# an anchor whose text is not in the session: the facts its requisites name, by number (c.c.)
_ANCHOR_FACTS = {"1062": ("work_at_separation", "common_owner", "separation_act"), "1061": ("work_visible",),
                 "1158": ("possession_years",), "1159": ("possession_years", "title_from_non_owner"),
                 "1051": ("landlocked",), "1052": ("access_insufficient",), "1054": ("landlocked", "separation_act")}
# v60d (a servitù question on a succession): each family's area -- asked only when the case's areas (the frame's) hold
# it, and a real-rights family only for a topic whose anchor is in the c.c.'s property, real rights and possession
# (Libro III, artt. 810-1172); a family with no area here (the dates, the client) is every area's
_FAMILY_AREA = {"opera_separazione": "diritti_reali", "atto_separazione": "diritti_reali",
                "possesso_inizio": "diritti_reali", "accesso_alternativo": "diritti_reali",
                "arma_detenuta": "penale", "desistenza": "penale", "pericolo_aggressione": "penale", "data_misura": "penale",
                "atto_notifica": "amministrativo", "data_atto_elusivo": "amministrativo",
                "data_giudicato": "amministrativo"}
_REAL_RIGHTS_RANGE = (810, 1172)


def family_fits(family: str, areas: Sequence[str], anchor: str = "") -> bool:
    """v60d: the family's area among the case's (no areas known: yes), and a real-rights family's topic anchored in
    the c.c.'s Libro III (no anchor: by the areas only)."""
    area = _FAMILY_AREA.get(family)
    if not area:
        return True
    if areas and area not in areas:
        return False
    if area == "diritti_reali" and anchor:
        number, code = _key(_parse_label(anchor))
        m = re.match(r"\d+", number or "")
        if code not in ("c.c.", "") or not m or not _REAL_RIGHTS_RANGE[0] <= int(m.group(0)) <= _REAL_RIGHTS_RANGE[1]:
            return False
    return True


_KIND = {"opera_separazione": "yesno", "atto_separazione": "transfer", "possesso_inizio": "date",
         "accesso_alternativo": "yesno", "data_fatto": "date", "data_messa_in_mora": "date", "atto_notifica": "date",
         "data_misura": "date", "arma_detenuta": "yesno", "desistenza": "yesno", "pericolo_aggressione": "yesno",
         "data_atto_elusivo": "date", "data_giudicato": "date"}


def _names_in(text: str) -> List[str]:
    low = _low(text)
    return list(dict.fromkeys(name for pattern, name in _REQUISITE_FACTS if re.search(pattern, low)))


def _anchor_facts(topic: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> List[str]:
    """The facts the topic's anchor's requisites name: from its operative commi's requisites (rule_quote.requisites; a
    comma with none, its whole text), else, with no text in the session, _ANCHOR_FACTS."""
    from . import rule_quote
    term = re.match(r"termine (\S+)", str(topic.get("source") or ""))
    extra = [_TERM_FACTS[term.group(1)]] if term and term.group(1) in _TERM_FACTS else []
    number, code = _parse_label(topic.get("anchor") or "")
    if number == "1062" and _key((number, code))[1] in ("c.c.", ""):      # 1062: both its questions, always considered
        extra += ["work_at_separation", "separation_act"]
    extra += [_FAMILY_FACT[f] for f in topic.get("questions") or [] if f in _FAMILY_FACT]     # v55: a table's questions
    return list(dict.fromkeys(_anchor_text_facts(topic, rows) + extra))


def _anchor_text_facts(topic: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> List[str]:
    from . import rule_quote
    number, code = _parse_label(topic.get("anchor") or "")
    row = next((r for r in rows or [] if r.get("_article") and _key(r["_article"]) == _key((number, code))), None)
    if row is not None:
        names: List[str] = []
        for _, comma in rule_quote.row_commi(row):
            for piece in rule_quote.requisites(comma) or [comma]:
                names += _names_in(piece)
        if names:
            return list(dict.fromkeys(names))
    return list(_ANCHOR_FACTS.get(number, ())) if _key((number, code))[1] in ("c.c.", "") else []


def _client_names(facts: Dict[str, Any]) -> List[str]:
    side = str(facts.get("client_side") or "")
    names = [w for w in re.findall(r"[A-ZÀ-Ü][\w'’-]+", side.split("(")[0])]
    names += [p["name"] for p in facts.get("parties") or [] if p.get("name") and re.search(r"\bcliente\b", _low(p.get("role")))]
    return list(dict.fromkeys(names))


def _client_side(who: str, facts: Dict[str, Any]) -> bool:
    low = _low(who)
    return bool(re.search(r"\bcliente\b|assistit", low)) or any(_low(n) in low for n in _client_names(facts) if n)


def _counterparty_matters(facts: Dict[str, Any], signals: Dict[str, Any]) -> bool:
    """The regime that needs the other side's possession: a client resisting a servitude or claiming ownership (the
    counterparty's usucapione is then the issue)."""
    from . import fact_signals
    try:
        roles = fact_signals.client_roles(facts, signals.get("fired") or [])
    except Exception:
        return False
    return bool({"resists_servitude", "claims_ownership"} & set(roles))


def _family_questions(family: str, facts: Dict[str, Any], signals: Dict[str, Any],
                      case_text: str = "") -> List[Dict[str, Any]]:
    """The questions of one family on the facts' unknown fields, each with its template filled (interaction_copy.
    QUESTIONS); a question whose template is missing or cannot be filled is not asked."""
    from . import fact_signals
    out: List[Dict[str, Any]] = []

    def add(qid, key, target, slots, **extra):
        from . import party_names           # v60h (9): a party named by role reads as a role
        slots = {k: party_names.label(v, case_text) if k in ("who", "client", "counterparty", "owner")
                 and isinstance(v, str) else v for k, v in slots.items()}
        text = C.fill(C.QUESTIONS.get(key), **slots)
        text = party_names.contract(text) if text else text
        if text:
            out.append({"id": qid, "family": family, "template": key, "kind": _KIND[family], "target": target,
                        "text": text, "short": C.QUESTION_SHORT.get(key) or family, **extra})
    if family == "opera_separazione":
        works = [(i, w) for i, w in enumerate(facts.get("works_or_signs") or [])
                 if not re.search(fact_signals._CLOSURE_USE_RE, _low(w.get("what")))]       # a gate is the obstruction
        if fact_state("work_at_separation", facts, signals, case_text) != DA_PROVARE:
            return out          # the case text states it (or a field says no): nothing to ask
        for i, w in works:
            if not any(_low(w.get(f)) in ("no", "false") for f in ("visible", "before_separation")):
                add(f"opera_separazione_{i}", "opera_separazione", ["works_or_signs", i, ["visible", "before_separation"]],
                    {"work": str(w.get("what") or "")})
    elif family == "atto_separazione":
        if fact_state("separation_act", facts, signals, case_text) != DA_PROVARE:
            return out          # stated in the case text: a deduced or filled-in value never silences it
        i, entry = _split_entry(facts)
        owner = str(entry.get("owner") or "")
        add("atto_separazione", "atto_separazione", ["property_history", i, ["ended_by"]], {"owner": owner})
    elif family == "possesso_inizio":
        if fact_signals._duration_stated(facts):
            return out
        banned = fact_signals._not_start_years(facts) if facts.get("_regimes") else set()
        owners = {_low(h.get("owner")) for h in facts.get("property_history") or [] if h.get("owner")}
        owners |= {_low(x.get("name")) for x in facts.get("parties") or [] if re.search(r"proprietar", _low(x.get("role")))}
        other_side = _counterparty_matters(facts, signals)
        for i, p in enumerate(facts.get("possession") or []):
            who = str(p.get("who") or "")
            if re.search(fact_signals._CLOSURE_USE_RE, _low(p.get("use"))) or not who:
                continue
            if not _client_side(who, facts) and not other_side:       # the other side's possession: not asked
                continue
            if not re.search(fact_signals._WAY, _low(f"{p.get('asset')} {p.get('use')}")):
                # 79.19.40.36 (3f): the question asks since when a way is used to reach the land -- its own matter, a
                # right of way: never for a possession that is no use of a way (a house, a field, a car), owner or not
                _log("question_not_asked", {"family": "possesso_inizio", "entry": i, "why": "nessun passaggio",
                                            "asset": str(p.get("asset") or "")[:80], "use": str(p.get("use") or "")[:80]})
                continue
            if re.search(_DETENTION_RE, _low(f"{who} {p.get('use')} {p.get('how')}")):
                continue            # a tenant detains
            since = str(p.get("since") or "")
            if since.strip() and fact_signals.parse_date(since) and not set(re.findall(r"\b(1[89]\d\d|20\d\d)\b", since)) & banned:
                continue
            client = next((n for n in _client_names(facts) if _low(n) in _low(who)), "") if _client_side(who, facts) else ""
            add(f"possesso_inizio_{i}", "possesso_inizio", ["possession", i, ["since"]],
                {"who": client or who, "what": _with_article(_head_noun(p.get("asset"))),
                 "land": _with_article(_client_land_noun(facts))})
    elif family == "accesso_alternativo":
        access = facts.get("access") or []
        others = [n for n in (p.get("name") for p in facts.get("parties") or []) if n and not _client_side(n, facts)]
        client = (_client_names(facts) or [""])[0]
        for i, a in enumerate(access):
            asset = str(a.get("asset") or "")
            if not _blank(a.get("landlocked")) or any(re.search(rf"\b{re.escape(n)}\b", asset) for n in others):
                continue            # known, or another party's land
            add(f"accesso_alternativo_{i}", "accesso_alternativo", ["access", i, ["landlocked"]], {"client": client},
                invert=True)
        if not access:
            add("accesso_alternativo", "accesso_alternativo", ["access", None, ["landlocked"]], {"client": client},
                invert=True, new_item={"asset": _client_land(facts)})
    elif family in ("arma_detenuta", "desistenza", "pericolo_aggressione"):
        name = _FAMILY_FACT[family]
        if fact_state(name, facts, signals, case_text) != DA_PROVARE:
            return out
        field, invert = _DEFENCE[name]
        client = (_client_names(facts) or [""])[0] or C.DEFENDER
        index = 0 if facts.get("defence") else None
        add(family, family, ["defence", index, [field]], {"client": client}, invert=invert, new_item={})
    elif family in ("atto_notifica", "data_misura", "data_atto_elusivo", "data_giudicato"):
        events = facts.get("events") or []
        if family == "atto_notifica":       # v55: only while a TAR term is open (its start, the act's notification)
            if not any(t.get("id") in _TAR_TERMS and t.get("status") in OPEN_TERM_STATUS for t in signals.get("terms") or []):
                return out
            pattern, item = fact_signals._ACT, {"what": "notifica del provvedimento impugnato", "kind": "notifica"}
        elif family == "data_atto_elusivo":
            pattern, item = fact_signals._REISSUED, {"what": "nuovo provvedimento in contrasto con la sentenza",
                                                     "kind": "provvedimento"}
        elif family == "data_giudicato":
            pattern, item = fact_signals._JUDGMENT, {"what": "sentenza passata in giudicato", "kind": "altro"}
        else:
            pattern, item = _MEASURE_RE, {"what": "esecuzione o notifica dell'ordinanza cautelare", "kind": "notifica"}
        if fact_state(_FAMILY_FACT[family], facts, signals, case_text) != DA_PROVARE:
            return out
        i = next((k for k, e in enumerate(events) if _blank(e.get("date")) and re.search(pattern, _low(e.get("what")))), None)
        add(family, family, ["events", i, ["date"]], {}, new_item=item)
    elif family in ("data_fatto", "data_messa_in_mora"):
        events = facts.get("events") or []
        if family == "data_fatto":
            patterns = [t.start for t in fact_signals.TERMS if t.id in _TERM_FACTS and _TERM_FACTS[t.id] == "fact_date"
                        and t.start]
            i = next((k for k, e in enumerate(events) if _blank(e.get("date"))
                      and any(re.search(pt, _low(e.get("what"))) for pt in patterns)), None)
            add("data_fatto", "data_fatto", ["events", i, ["date"]], {},
                new_item={"what": "il fatto da cui decorrono i termini", "kind": "altro"})
        else:
            i = next((k for k, e in enumerate(events) if _blank(e.get("date"))
                      and (_low(e.get("kind")) in ("diffida", "denuncia/reclamo") or re.search(_NOTICE_RE, _low(e.get("what"))))),
                     None)
            parties = facts.get("parties") or []
            other = next((p.get("name") for p in parties if re.search(r"controparte", _low(p.get("role")))), "") or \
                next((p.get("name") for p in parties if p.get("name") and not _client_side(p["name"], facts)), "")
            from . import party_names           # v60i (7): «all'inquilino», never «a Inquilino»
            add("data_messa_in_mora", "data_messa_in_mora", ["events", i, ["date"]], {"counterparty": other},
                new_item={"what": party_names.contract(f"messa in mora o contestazione a {party_names.label(other)}"),
                          "kind": "diffida"})
    return out


def _head_noun(text: Any) -> str:
    """The noun a phrase opens with, its article and adjectives dropped ("strada sterrata" -> "strada")."""
    words = re.findall(r"[^\W\d_]+", str(text or "").lower())
    words = [w for w in words if w not in ("il", "lo", "la", "i", "gli", "le", "l", "un", "una", "uno")]
    return words[0] if words else ""


_FEMININE_E = {"corte", "parte", "fonte", "rete", "sorgente", "abitazione", "costruzione", "proprietà"}


def _client_land_noun(facts: Dict[str, Any]) -> str:
    """The noun of the client's land as the facts name it (an access, then a property entry naming the client -- "terreni
    di Leonardo" -> "terreni" -- then the client's own entry), else "fondo"."""
    names = [_low(n) for n in _client_names(facts) if n]
    assets = [a.get("asset") for a in facts.get("access") or []] + [h.get("asset") for h in facts.get("property_history") or []]
    for asset in assets:
        if asset and any(re.search(rf"\bdi\s+{re.escape(n)}\b", _low(asset)) for n in names):
            return _head_noun(asset)
    own = next((h.get("asset") for h in facts.get("property_history") or [] if _low(h.get("owner")) in names and h.get("asset")),
               "")
    return _head_noun(own) or "fondo"


def _with_article(noun: str) -> str:
    """The noun with its definite article, by its ending ("strada" -> "la strada", "terreni" -> "i terreni")."""
    if not noun:
        return ""
    vowel = noun[0] in "aeiouàèéìòù"
    if noun.endswith("i"):
        return f"gli {noun}" if vowel or re.match(r"s[^aeiou]|z|gn|ps|x", noun) else f"i {noun}"
    if noun.endswith("a"):
        return f"l’{noun}" if vowel else f"la {noun}"
    if noun.endswith("e") and noun in _FEMININE_E:
        return f"l’{noun}" if vowel else f"la {noun}"
    return f"l’{noun}" if vowel else (f"lo {noun}" if re.match(r"s[^aeiou]|z|gn|ps|x", noun) else f"il {noun}")


def _client_land(facts: Dict[str, Any]) -> str:
    """The client's land as the facts name it ("il terreno di Leonardo"), for a question on its access."""
    names = [_low(n) for n in _client_names(facts)]
    owner = next((h for h in facts.get("property_history") or []
                  if h.get("owner") and _low(h["owner"]) in names and h.get("asset")), None)
    named = next((h["asset"] for h in facts.get("property_history") or []
                  if h.get("asset") and any(re.search(rf"\bdi\s+{re.escape(n)}\b", _low(h["asset"])) for n in names)), "")
    if owner:
        asset = owner["asset"]
        return asset if re.search(r"\bdi\s+[A-ZÀ-Ü]", asset) else f"{asset} di {owner['owner']}"
    name = (_client_names(facts) or [""])[0]
    from . import party_names               # v60i (7): «il fondo del proprietario», never «di il proprietario»
    if named and name:
        return party_names.contract(f"il terreno di {party_names.label(name)}")
    return party_names.contract(f"il fondo di {party_names.label(name)}") if name else "il fondo del cliente"


def _with_answer(facts: Dict[str, Any], question: Dict[str, Any], value: str) -> Dict[str, Any]:
    """facts (changed in place) with the question's field set to value."""
    from . import fact_signals
    key, index, fields = question["target"]
    items = facts.setdefault(key, [])
    if index is None or index >= len(items):
        items.append(dict(question.get("new_item") or {"asset": question.get("asset") or ""}))
        index = len(items) - 1
        question["target"] = [key, index, fields]
    item = items[index]
    if question.get("invert") and value in ("sì", "no"):       # "has it another access?" -- sì: not landlocked
        value = "no" if value == "sì" else "sì"
    for field in fields:
        item[field] = value
        item.pop(f"{field}_how", None)          # stated now, no longer deduced
        item[f"{field}_stated"] = True          # v55: the client said it (stated_in_case)
        if question["kind"] == "date":
            parsed = fact_signals.parse_date(value)
            item[f"{field}_iso"] = parsed[2] if parsed else ""
    return facts


def _derived(facts: Dict[str, Any], areas: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """({fired rule: its conclusion}, {term: its status}) of facts, no logging."""
    from . import fact_signals
    terms = fact_signals.compute_terms(facts, areas)
    fired = fact_signals.fire_rules(facts, terms, areas=areas)
    terms = terms + fact_signals._non_use_for_a_servitude(facts, terms, fired) + fact_signals.no_prescription_terms(facts, fired)
    return ({r["id"]: str(r.get("conclusion") or "") for r in fired},
            {t["id"]: str(t.get("status") or "") for t in terms})


def _rule_names() -> Dict[str, str]:
    from . import fact_signals
    try:
        return {r["id"]: (fact_signals._institutions(r) or [r["id"]])[0] for r in fact_signals.load_rules()}
    except Exception:
        return {}


def _changed(base, after, terms: Optional[Sequence[Dict[str, Any]]] = None) -> List[str]:
    """The changes from base to after, in the copy's words (CHANGE_*): the rules by their institution, the terms by
    their label."""
    rules0, terms0 = base
    rules1, terms1 = after
    rule_name = _rule_names()
    label = {t.get("id"): t.get("label") for t in terms or [] if t.get("id")}

    def rname(k):
        return C.capital(str(rule_name.get(k) or k).replace("_", " "))
    out = [C.fill(C.CHANGE_RULE_ON if k in rules1 else C.CHANGE_RULE_OFF, rule=rname(k))
           for k in sorted(set(rules0) ^ set(rules1))]
    out += [C.fill(C.CHANGE_RULE_TEXT, rule=rname(k)) for k in sorted(set(rules0) & set(rules1)) if rules0[k] != rules1[k]]
    out += [C.fill(C.CHANGE_TERM, term=C.capital(str(label.get(k) or k).replace("_", " ")), before=terms0.get(k) or "—",
                   after=terms1.get(k) or "—")
            for k in sorted(set(terms0) | set(terms1)) if terms0.get(k) != terms1.get(k)]
    return [c for c in out if c]


def _trial_values(question: Dict[str, Any], facts: Dict[str, Any]) -> List[str]:
    if question["kind"] == "date":
        year = _present_year(facts)
        return [str(year - 25), str(year - 5)]
    if question["kind"] == "transfer":
        return ["divisione", "compravendita"]
    return ["sì", "no"]


def questions(analysis: Dict[str, Any], answered: Sequence[str] = (), topics: Optional[Sequence[Dict[str, Any]]] = None,
              rows: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Per topic, from its anchor's requisites unknown in the facts (_anchor_facts, _fact_holds, _FAMILY): the question
    families' questions (_family_questions, client's side only); each once, with "topics" (the anchors it serves) and
    "unlocks" (the rules, terms and requisites it would change: _changed and the topics' requisites flipping, the most
    of the values tried); ranked by how many, at most MAX_QUESTIONS. No topics given: every family is tried."""
    facts, signals = _facts(analysis), _signals(analysis)
    if not facts:
        return []
    case = str(analysis.get(CASE_KEY) or "")
    areas = _areas(analysis)
    rows = _restored_rows(rows or [])
    wanted: Dict[str, List[Dict[str, Any]]] = {}        # family -> the topics asking it
    unfit: Dict[str, str] = {}
    for topic in topics if topics is not None else [{"anchor": ""}]:
        names = _anchor_facts(topic, rows) if topics is not None else list(_FAMILY)
        for name in names:
            family = _FAMILY.get(name)
            if family and not family_fits(family, areas, topic.get("anchor") or ""):
                unfit.setdefault(family, str(topic.get("anchor") or ""))
                continue
            if family and fact_state(name, facts, signals, case) == DA_PROVARE:
                wanted.setdefault(family, []).append(topic)
    if unfit:
        _log("questions_area", {"areas": list(areas), "not_asked": unfit})
    base = _derived(copy.deepcopy(facts), areas)
    ranked = []
    order = 0
    for family, asking in wanted.items():
        reqs = [n for t in asking for n in (_anchor_facts(t, rows) if topics is not None else list(_FAMILY))
                if _FAMILY.get(n) == family]
        for q in _family_questions(family, facts, signals, case):
            order += 1
            if q["id"] in answered:
                continue
            best: List[str] = []
            for value in _trial_values(q, facts):
                trial = _with_answer(copy.deepcopy(facts), copy.deepcopy(q), value)
                changes = _changed(base, _derived(trial, areas), signals.get("terms"))
                trial_signals = {**signals, "facts": trial}
                changes += [f"requisito: {n}" for n in dict.fromkeys(reqs)
                            if fact_state(n, facts, signals, case) != PROVATO and _fact_holds(n, trial, trial_signals)]
                if len(changes) > len(best):
                    best = changes
            ranked.append((generic_question(q), -len(best), order,
                           {**q, "unlocks": best, "topics": list(dict.fromkeys(t.get("anchor") or "" for t in asking))}))
    ranked.sort(key=lambda x: x[:3])            # v60k: a generic template after every specific one
    first = client_question(facts, answered, case)
    return (first + [q for *_, q in ranked])[:MAX_QUESTIONS]


# v60k: the two question defects, both modes -- a question the case already answers is never asked (asked_in_case: the
# nouns of its core in one case sentence, with a date or a number there when it asks a date); a rule question whose
# template names nothing of the case (generic_question: «Quando è avvenuto il fatto?») ranks below the first read's
# specific ones and goes first at the cap
_ASKS_DATE_RE = re.compile(r"\b(?:quando|da quando|in (?:quale|che) (?:data|anno|giorno|mese)|(?:quale|che) (?:data|anno)|"
                           r"da quale anno)\b", re.IGNORECASE)
_VALUE_RE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?\b|\b(?:1[89]|20)\d{2}\b|\b\d{1,2}\s+(?:gennaio|febbraio|"
                       r"marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)\b|\b(?:ieri|oggi|"
                       r"stamattina|stamane)\b", re.IGNORECASE)
_QUESTION_STOP = {"quand", "quale", "quali", "quant", "data", "anno", "giorn", "fatto", "fatti", "serve", "decor",
                  "termi", "dipen", "valut", "indic", "altro", "altri", "anche", "quest", "ancor", "esatt", "punto",
                  "preci", "risul"}


def generic_question(q: Dict[str, Any]) -> bool:
    """A rule question whose template has no slot for a fact of the case (a name, a work, a party): «Quando è avvenuto
    il fatto?». The first read's questions and the client's are never generic."""
    if q.get("kind") == "free" or str(q.get("id") or "").startswith("read_") or q.get("id") == "parte_assistita":
        return False
    template = C.QUESTIONS.get(str(q.get("template") or q.get("family") or q.get("id") or ""))
    return bool(template) and "{" not in template


def question_nouns(q: Dict[str, Any], names: Sequence[str] = ()) -> set:
    """The nouns of the question's core (its first clause: what it asks), five-letter stems, no party's name."""
    from . import issue_records
    text = str(q.get("point") or q.get("text") or "")
    core = re.split(r"[?;(]|,\s|\s—\s|\banche se\b", text, maxsplit=1)[0]
    party = {w[:5] for n in names for w in re.findall(r"[a-zà-ü]{4,}", _low(n))}
    return {n for n in issue_records.element_nouns(core) if n not in _QUESTION_STOP and n not in party}


def asked_in_case(q: Dict[str, Any], sentences: Sequence[str], names: Sequence[str] = ()) -> str:
    """The case sentence already answering the question, "" when none: a question asking a date -- one sentence holding
    the nouns of its core (two, or its one) and a date or a number; any other -- one sentence holding every noun of its
    core (two at least). The client's question never."""
    from . import fact_signals
    if q.get("id") == "parte_assistita":
        return ""
    nouns = question_nouns(q, names)
    if not nouns:
        return ""
    date = q.get("kind") == "date" or bool(_ASKS_DATE_RE.search(str(q.get("point") or q.get("text") or "")))
    for sentence in sentences or []:
        have = {w[:5] for w in re.findall(r"[a-zà-ü]{4,}", _low(sentence))}
        if date:
            if len(nouns & have) >= min(2, len(nouns)) and (_VALUE_RE.search(sentence) or fact_signals.relative_date(sentence)):
                return sentence
        elif len(nouns) >= 2 and nouns <= have:
            return sentence
    return ""


# v60l: a point that asks for a legal characterisation, never a fact a client can state (an event, a date, a document, a
# quantity, a party's act or status): the parere's own job -- never a question nor an open point; in §2 «da verificare»
# (C.QUALIFIED_STATUS) without a question. A closed list: the PO's three («la natura giuridica di…», «se si tratta di…»,
# «la qualificazione di…») and their own variants
_QUALIFICATION_RE = re.compile(r"\bnatura\s+giuridica\b|\bqualificazion[ei]\b|\bqualificar[ei]\b|\bqualificabil[ei]\b|"
                               r"\binquadrament[oi]\s+giuridic[oi]\b|\bse\s+si\s+tratt(?:a|i|asse)\s+di\b|"
                               r"^(?:si\s+)?tratt(?:a|i|asse)\s+di\b", re.IGNORECASE)


def qualification(point: Any) -> bool:
    """A point (a question, or its words) asking for a legal characterisation (_QUALIFICATION_RE)."""
    text = point if isinstance(point, str) else str((point or {}).get("point") or (point or {}).get("text") or "")
    return bool(_QUALIFICATION_RE.search(" ".join(text.split())))


# v60q: a party's state of mind -- what the parere argues from the facts it has, never a fact to ask nor one to list as
# missing: the PO's five (deliberato, intenzionale, consapevole, in mala fede, dolo) and their own variants, a closed list
_STATE_OF_MIND_RE = re.compile(
    r"\bdeliberat\w*|\bintenzional\w*|\bintenzion[ei]\b|\bconsapevol\w*|\b(?:mala|buona|cattiva)\s*fede\b|"
    r"\bdolo\b|\bdolos\w*|\bvolontariamente\b|\bdi\s+proposito\b|\bscientemente\b|\bsapendo\s+che\b|"
    r"\b(?:era|fosse|sia)\s+a\s+conoscenza\b|\bconoscev\w+\b|\bsapev\w+\b", re.IGNORECASE)


def state_of_mind(point: Any, client: str = "", names: Sequence[str] = ()) -> bool:
    """v60q: a point (a question, or its words) on a party's state of mind (_STATE_OF_MIND_RE) -- never the client's own:
    a point naming the client and no other party (names) is a fact the client can state."""
    text = point if isinstance(point, str) else str((point or {}).get("point") or (point or {}).get("text") or "")
    text = " ".join(text.split())
    if not _STATE_OF_MIND_RE.search(text):
        return False
    def named(name: str) -> bool:
        words = [w for w in re.findall(r"[^\W\d_]{3,}", str(name or "")) if w[:1].isupper()]
        return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)
    others = [n for n in names or () if n and n != client]
    return not (client and named(client) and not any(named(n) for n in others))


def client_of(state: Dict[str, Any]) -> str:
    """The client's name: the one the answer settled, else the extraction's. v79.14.0: the frame's, when it holds one."""
    from . import case_frame
    framed = case_frame.bound(state, "cliente")
    if framed:
        return str(framed)
    if case_frame.no_client(state):     # the frame left no client: never the extraction's (a counterparty, a guess)
        return ""
    name = str((state.get("client") or {}).get("name") or "")
    return name or (_client_name(_restored_analysis(state["analysis"])) if state.get("analysis") else "")


def opinion_client(state: Dict[str, Any]) -> str:
    """79.19.38 (C3): whom the opinion is for, as its title line names them -- the several clients' names joined
    («Pio e Esposito»: clients_of), else the client (client_of); "" when none is known."""
    names: List[str] = []
    try:
        names = [str(c.get("name") or "").strip() for c in clients_of(state) if isinstance(c, dict)]
    except Exception:           # noqa: BLE001 -- no several clients read: the one client
        names = []
    names = [n for n in dict.fromkeys(names) if n]
    if len(names) > 1:
        return ", ".join(names[:-1]) + " e " + names[-1]
    return names[0] if names else client_of(state)


def _case_first_topics(topics: Sequence[Dict[str, Any]]) -> bool:
    return any("graded" in t for t in topics or [])


def default_choice(state: Dict[str, Any]) -> List[int]:
    """What «procedi» with no topic chosen takes: v60c, case-first topics -- the immediate answer (topic_groups.immediate:
    the identified offences' topics, the first, the next within the 8 articles); else the first topic."""
    topics = state.get("topics") or []
    if _case_first_topics(topics):
        from . import topic_groups
        return topic_groups.immediate(topics) or [1]
    return [1]


READ_QUESTIONS_MIN = 2      # v60d: the room the first read's own questions keep among the MAX_QUESTIONS


def with_read_questions(asked: List[Dict[str, Any]], unknown: Sequence[str], answered: Dict[str, Any],
                        log: Optional[List[Dict[str, Any]]] = None, case: str = "",
                        names: Sequence[str] = (), client: str = "") -> List[Dict[str, Any]]:
    """v60c (5): the first read's «what the case does not say», each a question after the rules' and the tables', not
    one they already ask (half its words in one of theirs), not answered, at most MAX_QUESTIONS in all. v60d: the read's
    questions keep READ_QUESTIONS_MIN places (the client's question first, then the rules' that fit); each point not
    asked is in log with its reason ("empty", "answered", "dedup" with the question it repeats, "cap"). v60k, both
    modes: case given, a question a case sentence already answers is dropped ("nel caso", asked_in_case: never the
    user's own message); a generic rule question (generic_question) comes after the read's, dropped first at the cap.
    v60l, both modes: a point asking a legal characterisation (qualification) is never a question ("qualificazione").
    v60q, both modes: nor one on a party's state of mind, the client's own aside (state_of_mind: "stato soggettivo")."""
    log = log if log is not None else []
    rules = [q for q in asked if not str(q.get("id") or "").startswith("read_")]
    mine_q: List[Dict[str, Any]] = []
    for i, point in enumerate(unknown or [], 1):
        qid = f"read_{i}"
        point = " ".join(str(point or "").split()).rstrip(" .;")
        if not point:
            log.append({"point": point, "dropped": "empty"})
            continue
        if qid in answered:
            log.append({"point": point, "dropped": "answered"})
            continue
        if qualification(point):        # v60l: the parere's own job, never asked
            log.append({"point": point, "dropped": "qualificazione"})
            continue
        if state_of_mind(point, client, names):     # v60q: argued from the facts, never asked
            log.append({"point": point, "dropped": "stato soggettivo"})
            continue
        mine = _stems(point)
        twin = next((q for q in rules + mine_q
                     if mine and len(mine & (_stems(q.get("text")) | _stems(q.get("short")))) * 2 >= len(mine)), None)
        if twin is not None:
            log.append({"point": point, "dropped": "dedup", "as": twin.get("id")})
            continue
        text = C.fill(C.QUESTION_FROM_READ, point=point[:1].lower() + point[1:])
        if not text:
            log.append({"point": point, "dropped": "empty"})
            continue
        mine_q.append({"id": qid, "family": "lettura", "template": "lettura", "kind": "free", "target": None,
                       "text": text, "short": point if len(point) <= 60 else point[:57].rsplit(" ", 1)[0] + "…",
                       "unlocks": [], "topics": [], "point": point})
    if case:                    # v60k: never a fact the case states
        from . import fact_signals
        sentences = fact_signals.case_sentences(case)
        kept = []
        for q in rules + mine_q:
            said = asked_in_case(q, sentences, names)
            if said:
                log.append({"question": q.get("id"), **({"point": q["point"]} if q.get("point") else {}),
                            "dropped": "nel caso", "sentence": said[:160]})
            else:
                kept.append(q)
        rules = [q for q in rules if q in kept]
        mine_q = [q for q in mine_q if q in kept]
    client = [q for q in rules if q.get("id") == "parte_assistita"]
    generic = [q for q in rules if generic_question(q)]
    specific = [q for q in rules if q not in client and q not in generic]
    room = max(0, MAX_QUESTIONS - len(client) - min(READ_QUESTIONS_MIN, len(mine_q)))
    kept_rules = client + specific[:room]
    kept_read = mine_q[:MAX_QUESTIONS - len(kept_rules)]
    kept_generic = generic[:max(0, MAX_QUESTIONS - len(kept_rules) - len(kept_read))]
    for q in mine_q[len(kept_read):]:
        log.append({"point": q["point"], "dropped": "cap"})
    for q in specific[room:]:
        log.append({"question": q.get("id"), "dropped": "cap (room for the first read)"})
    for q in generic[len(kept_generic):]:
        log.append({"question": q.get("id"), "dropped": "cap (generica, dopo le domande specifiche)"})
    return kept_rules + kept_read + kept_generic


def party_names_of(state: Dict[str, Any]) -> List[str]:
    """The parties' names of the state's facts."""
    facts = _facts(_restored_analysis(state["analysis"])) if state.get("analysis") else {}
    return [str(p.get("name")) for p in facts.get("parties") or [] if isinstance(p, dict) and p.get("name")]


ASSISTED_ROLES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                   "data", "assisted_party_roles.json")      # 79.19.40.35 (part 8f)


def no_counsel_patterns(key: str = "no_counsel_roles") -> List["re.Pattern"]:
    """79.19.40.35 (part 8f): data/assisted_party_roles.json's «no_counsel_roles», compiled ([] without the file).
    79.19.40.36 (3d): key -- «lawyer_roles» / «lawyer_names» likewise."""
    try:
        with open(ASSISTED_ROLES_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return [re.compile(str(p), re.IGNORECASE) for p in data.get(key) or [] if str(p).strip()]


def counsel_parties(names: Sequence[str], parties: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, str]]]:
    """79.19.40.35 (part 8f): (the names of parties who can have a lawyer in the proceeding, those left out with their
    role) -- a party whose role matches a no_counsel_patterns entry (a witness, the prosecutor, the judge, the court's
    expert, the police) is never an option of the question about who is assisted, in any rito; a name with no party
    record (or no role) stays."""
    rx = no_counsel_patterns() + no_counsel_patterns("lawyer_roles")    # 79.19.40.36 (3d): never a lawyer either
    by_name = no_counsel_patterns("lawyer_names")
    role_of = {str(p.get("name") or ""): _low(p.get("role")) for p in parties or [] if isinstance(p, dict)}
    kept, out = [], []
    for n in names or []:
        role = role_of.get(n, "")
        if (role and any(r.search(role) for r in rx)) or any(r.search(str(n)) for r in by_name):
            out.append({"name": n, "role": role})
        else:
            kept.append(n)
    return kept, out


def client_question(facts: Dict[str, Any], answered: Sequence[str] = (), case: str = "") -> List[Dict[str, Any]]:
    """v57 (H): the parties the extraction left as possible clients (fact_signals.one_client: client_ambiguous) -- asked
    first, "Chi assisti …?"; v58: also whenever no party is the client (the parties named, no public body); [] when the
    client is known or the question answered."""
    dead = set(deceased(facts, case))           # v60d: the deceased is never a client option
    names = [n for n in facts.get("client_ambiguous") or [] if n and n not in dead]
    parties = [p for p in facts.get("parties") or [] if isinstance(p, dict) and str(p.get("name") or "").strip()
               and p["name"] not in dead]
    if not any("cliente" in _low(p.get("role")).split(", ") for p in parties):
        # v58 (v57-l3, p2, h7: no party tagged cliente, no question): every time, the parties the case names
        names = names or [p["name"] for p in parties if not re.search(r"pubblica amministrazione|autorit", _low(p.get("role")))]
    names, no_counsel = counsel_parties(names, parties)     # 79.19.40.35 (part 8f): only who can have a lawyer
    if no_counsel:
        _log("assisted_party_options", {"offered": names, "left_out": no_counsel})
    if not names or "parte_assistita" in answered:
        return []
    from . import request_blueprint         # 79.19.40.38 (part 6a, REQUEST_TYPES): one option is no question
    if len(names) == 1 and request_blueprint.enabled():
        _log("assisted_party_not_asked", {"why": "una sola opzione", "option": names[0]})
        return []
    from . import party_names               # v60h (9): the options by role where the case names no one
    shown = [party_names.label(n, case) for n in names]
    joined = shown[0] if len(shown) == 1 else C.LIST_COMMA.join(shown[:-1]) + C.CLIENT_JOIN + shown[-1]
    text = C.fill(C.QUESTIONS.get("parte_assistita"), names=joined)
    if not text:
        return []
    return [{"id": "parte_assistita", "family": "parte_assistita", "template": "parte_assistita", "kind": "party",
             "target": ["parties", None, ["role"]], "text": text, "short": C.QUESTION_SHORT.get("parte_assistita") or
             "parte assistita", "unlocks": ["parte assistita"], "topics": [], "names": names}]


# --- 2. round 1 -----------------------------------------------------------------------------------------------------

def carried_terms(terms: Sequence[Dict[str, Any]], topics: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v59 (v58-l3: «L'usucapione va verificata», the negatoria's and the rivendicazione's lines, no such topic): the
    computed terms a listed topic carries (topic_step.carries_term); with no topic, all."""
    from . import topic_step
    if not topics:
        return list(terms)
    return [t for t in terms if topic_step.carries_term(t, topics)]


def _criminal_topics(topics: Sequence[Dict[str, Any]]) -> bool:
    from .plan_then_write import _code_key
    return any(_code_key(r[1]) in ("c.p.", "c.p.p.") for t in topics for r in _topic_refs(t, all_=True))


def question_wording(question: Dict[str, Any], topics: Sequence[Dict[str, Any]]) -> str:
    """The question's text; v59 (v58-h10 q.3: «… di prescrizione e di querela» in an administrative case): the date of
    the fact asked for the prescription alone when no listed topic is criminal."""
    if question.get("family") == "data_fatto" and topics and not _criminal_topics(topics) \
            and C.QUESTIONS.get("data_fatto_civile"):
        return C.QUESTIONS["data_fatto_civile"]
    return question.get("text") or ""


def _same_item(short: str, item: str) -> bool:
    """A question's label the topic's condition already says: more than half its words, two at least."""
    words = _stems(short)
    shared = len(words & _stems(item))
    return shared >= 2 and shared * 2 > len(words)


def _to_verify(topic: Dict[str, Any], open_questions: Sequence[Dict[str, Any]]) -> List[str]:
    """A topic's «da verificare» items: its rule's conditions to verify, then the open questions it asks (by its anchor),
    each named by QUESTION_REF."""
    out = [f[len("da verificare: "):] for f in topic.get("facts") or [] if str(f).startswith("da verificare: ")]
    asked = [q for q in open_questions if topic.get("anchor") in (q.get("topics") or [])]
    if asked:           # a term's own item says no more than the question that asks for its date
        out = [i for i in out if not re.search(r": termine (?:da verificare|incerto|non verificabile)$", i)]
    for n, q in enumerate(open_questions, 1):
        if topic.get("anchor") not in (q.get("topics") or []):
            continue
        ref = C.fill(C.QUESTION_REF, short=q.get("short") or q.get("family"), n=n)
        if ref and not any(_same_item(q.get("short") or "", item) for item in out):
            out.append(ref)
    return list(dict.fromkeys(out))


def _articles_line(topic: Dict[str, Any]) -> str:
    """The topic's articles, by code: "1051, 1052, 1054 c.c." (several codes: "52, 55 c.p.; 2044 c.c.")."""
    refs = _topic_refs(topic)
    by_code: Dict[str, List[str]] = {}
    for n, c in refs:
        by_code.setdefault(c, []).append(n)
    return "; ".join(f"{', '.join(ns)} {c}" for c, ns in by_code.items())


def _decides(topic: Dict[str, Any]) -> str:
    """What the topic decides, as the data says it: the fact rule's own "why" (the topic's rule, or the rule of its term),
    else its anchor's rubrica when it says more than the title; "" otherwise."""
    from . import fact_signals, topic_step
    m = re.match(r"(?:regola(?: da verificare)?|termine) (\S+)", str(topic.get("source") or ""))
    why = ""
    if m:
        try:            # the rule's why speaks of its first institution: only that topic, or the rule's own term's
            rule = next((r for r in fact_signals.load_rules() if r.get("id") == m.group(1)), None)
            first = (fact_signals._institutions(rule) or [""])[0] if rule else ""
            if rule and (str(topic.get("source")).startswith("termine")
                         or set(topic_step.content_words(first)) & set(topic_step.content_words(topic.get("title")))):
                why = str(rule.get("why") or "")
        except Exception:
            why = ""
    if not why and topic.get("rubrica") and \
            sorted(topic_step.tokens(topic["rubrica"])) != sorted(topic_step.tokens(topic.get("title"))):
        why = str(topic["rubrica"])
    why = " ".join(why.split()).rstrip(" .")
    why = why[:1].lower() + why[1:] if len(why) > 1 and why[1:2].islower() else why
    if why and str(topic.get("source") or "").startswith("regola da verificare"):       # v55: never a fixed conclusion
        return C.fill(C.DECIDES_TO_VERIFY, decides=why) or why
    return why


def _term_sentence(term: Dict[str, Any]) -> str:
    """A computed term in the copy's words (TERM_TEXTS by term and status, every usucapione term as one), else its own
    computed line."""
    tid, status = str(term.get("id") or ""), str(term.get("status") or "")
    key = ("usucapione" if tid.startswith("usucapione") else tid, status)
    years = re.findall(r"\b(1[89]\d\d|20\d\d)\b", str((term.get("from") or {}).get("date") or ""))
    year = str(term.get("expires") or "") if tid == "non_uso_servitu" else (years[0] if years else "")
    text = C.fill(C.TERM_TEXTS.get(key), year=year)
    line = " ".join(str(term.get("text") or "").split()).rstrip(" .")
    return text or C.fill(C.TERM_LINE, text=C.capital(line) + "." if line else "") or ""


def events_sentence(facts_list: Sequence[Dict[str, str]]) -> str:
    """The dated events as one sentence in chronological order (EVENT_IN / EVENT_ON, joined by LIST_JOIN)."""
    parts = []
    for f in facts_list:
        if f["kind"] != "date" or f.get("source") != "event":
            continue
        start = re.search(r"\binizio\s+del(?:l['’])?\s*(\d{4})", str(f["date"]), re.IGNORECASE)
        day = re.search(r"\b\d{1,2}\s+[a-z]+\s+\d{4}\b|\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", str(f["date"]))
        part = (C.fill(C.EVENT_START, year=start.group(1), what=f["what"]) if start else
                C.fill(C.EVENT_ON if day else C.EVENT_IN, date=f["date"], what=f["what"]))
        if part:
            parts.append(part)
    return C.capital(C.LIST_JOIN.join(parts)) + "." if parts else ""


def _sold(facts: Dict[str, Any], name: str) -> bool:
    """The party's sale or transfer is in the facts (fact_signals._transferred), or its own ownership ended by one."""
    from . import fact_signals
    history = facts.get("property_history") or []
    if fact_signals._transferred(facts, name, history):
        return True
    return any(_low(h.get("owner")) == _low(name) and _low(h.get("ended_by")) in fact_signals._SEPARATING | {"compravendita"}
               and _low(h.get("ended_by")) != "successione" for h in history)


def known_facts(analysis: Dict[str, Any], request: str = "") -> List[Dict[str, str]]:
    """The facts as they stand: parties with roles, the dated events, the computed terms (in the copy's words). v60: an
    event that is the user's request (request: the message's request, the stated angle) is no fact."""
    from .case_read import not_request
    signals, facts = _signals(analysis), _facts(analysis)
    out: List[Dict[str, str]] = []
    client = _low(facts.get("client_side"))
    for p in facts.get("parties") or []:
        if not p.get("name"):
            continue
        role = p.get("role") or ""
        if re.search(r"\bproprietari[oa]\b", role, re.IGNORECASE) and _sold(facts, p["name"]):
            # v56: who sold before the dispute owns nothing now (h3: Sempronio sold to Domitilla in 2003)
            role = re.sub(r"\b(?:ex\s+)?proprietari([oa])\b", lambda m: C.FORMER_OWNER[m.group(1)], role,
                          flags=re.IGNORECASE)
        from . import party_names           # v60h (9): a role reads as a role, never as a name
        shown = party_names.label(p["name"], str(analysis.get(CASE_KEY) or ""))
        text = C.fill(C.PARTY, name=shown, role=role) if role else C.fill(C.PARTY_NO_ROLE, name=shown)
        if client and _low(p["name"]) in client:
            text = C.fill(C.PARTY_CLIENT, party=text) or text
        out.append({"kind": "party", "name": p["name"], "role": role, "text": text or p["name"]})
    dated = [(e.get("date_iso") or "", e.get("date"), e.get("what")) for e in facts.get("events") or []
             if e.get("date") and e.get("what") and (not request or not_request(str(e.get("what")), request))]
    for iso, date, what in sorted(dated, key=lambda x: x[0] or "9999"):
        what = " ".join(str(what).split()).rstrip(" .")
        out.append({"kind": "date", "source": "event", "date": str(date), "what": what, "text": f"{date}: {what}"})
    shown: set = set()
    for t in signals.get("terms") or []:
        text = _term_sentence(t)
        if text and text not in shown:
            shown.add(text)
            out.append({"kind": "term", "id": str(t.get("id") or ""), "status": str(t.get("status") or ""), "text": text,
                        "ref": str(t.get("ref") or ""), "label": str(t.get("label") or "")})
    return out


def interaction(state: Dict[str, Any], round_: int, actions: Sequence[str]) -> Dict[str, Any]:
    """The structured field of the API response (the frontend's)."""
    open_q = state.get("questions") or []
    return {"schema": SCHEMA, "version": state.get("version"), "state": state.get("state"), "round": round_,
            "topics": [{"n": i, "title": t.get("title"), "anchor": t.get("anchor"),
                        "articles": [_label(r) for r in _topic_refs(t)], "to_verify": _to_verify(t, open_q),
                        "answered": str(i) in (state.get("answers") or {})}
                       for i, t in enumerate(state.get("topics") or [], 1)],
            "other_profiles": [{"title": t.get("title"), "articles": [_label(r) for r in _topic_refs(t)],
                                "why": t.get("why") or ""} for t in state.get("others") or []],
            "facts": known_facts(_restored_analysis(state.get("analysis") or {})),
            "questions": [{"id": q["id"], "n": i, "text": q["text"], "kind": q["kind"], "family": q.get("family"),
                           "topics": q.get("topics") or [], "unlocks": len(q.get("unlocks") or [])}
                          for i, q in enumerate(open_q, 1)],
            "chosen": list(state.get("chosen") or []), "changes": list(state.get("changes") or []),
            "actions": list(actions)}


def _capo_label(name: str) -> str:
    """A Capo's name as the corpus writes it ("CAPO II – DELLE SERVITU’ COATTIVE") in sentence case ("Capo II – Delle
    servitu’ coattive")."""
    m = re.match(r"\s*(capo\s+[ivxlcdm\d]+(?:-?[a-z]+)?)\s*[–—-]?\s*(.*)$", str(name or ""), re.IGNORECASE)
    if not m:
        return C.capital(str(name or "").strip().lower())
    head = "Capo " + m.group(1).split(None, 1)[1].upper()
    rest = m.group(2).strip().lower()
    return f"{head} – {C.capital(rest)}" if rest else head


def other_profile_lines(others: Sequence[Dict[str, Any]]) -> List[str]:
    """The «altri profili», one line per anchor Capo (OTHER_PROFILE_LINE: its articles together), else by title."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for t in others:
        groups.setdefault(_capo_label(t["capo"]) if t.get("capo") else "", []).append(t)
    lines = []
    for capo, topics in groups.items():
        if capo:
            refs = list(dict.fromkeys(a for t in topics for a in (t.get("articles") or [])[:TOPIC_ARTICLES]))
            lines.append(C.fill(C.OTHER_PROFILE_LINE, capo=capo, articles=_articles_line({"articles": refs})))
        else:
            lines += [C.fill(C.OTHER_PROFILE_LINE_TITLE, title=t["title"], articles=_articles_line(t)) for t in topics]
    return [x for x in lines if x]


def _client_name(analysis: Dict[str, Any]) -> str:
    facts = _facts(analysis)
    return (_client_names(facts) or [str(analysis.get("parte_assistita") or "").strip()])[0]


def round1(state: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Round 1, every line from interaction_copy."""
    analysis = _restored_analysis(state["analysis"])
    open_q = state.get("questions") or []
    from . import party_names               # v60h (9): roles are not names
    case = str(analysis.get(CASE_KEY) or state.get("text") or "")
    opening = C.fill(C.ROUND1_OPENING, client=party_names.label(_client_name(analysis), case))
    lines = [party_names.contract(opening) if opening else opening, ""]
    if state.get("angle"):          # v60: the question the user asked, the stated focus
        lines += [C.fill(C.ANGLE_STATED_CHOSEN if state.get("angle_first") else C.ANGLE_STATED, angle=state["angle"]), ""]
    lines += [C.TOPICS_TITLE, ""]
    several = len({_low(h.get("party")) for t in state.get("topics") or [] for h in t.get("hypotheses") or []
                   if h.get("party")}) > 1
    if state.get("topics"):
        for i, t in enumerate(state["topics"], 1):
            line = (C.fill(C.TOPIC_LINE, n=i, title=t["title"], articles=_articles_line(t), decides=_decides(t))
                    or C.fill(C.TOPIC_LINE_SHORT, n=i, title=t["title"], articles=_articles_line(t)) or t["title"])
            point = C.fill(C.TOPIC_POINT, point=C.LIST_JOIN.join(_to_verify(t, open_q)))
            lines.append(line + (point or ""))
            lines += [C.fill(C.HYPOTHESIS_LINE_PARTY, line=h.get("line"), party=party_names.label(h.get("party") or "", case),
                             claim=h.get("claim"))
                      if several and h.get("party") else C.fill(C.HYPOTHESIS_LINE, line=h.get("line"), claim=h.get("claim"))
                      for h in t.get("hypotheses") or []]       # v60 (A, B); v60e: whose line, when the client is open
    else:
        lines.append(C.NO_TOPICS)
    if state.get("unanchored"):         # v60 (B): a hypothesis no row found anchors: to verify, never asserted
        lines += ["", C.UNANCHORED_TITLE, ""]
        lines += [C.fill(C.UNANCHORED_LINE, claim=h.get("claim")) for h in state["unanchored"]]
    if state.get("others"):
        lines += ["", C.OTHER_PROFILES_TITLE, ""]
        lines += other_profile_lines(state["others"])
    facts = known_facts(analysis, " ".join(x for x in (state.get("request"), state.get("angle")) if x))
    lines += ["", C.FACTS_INTRO, ""]
    parties = [f["text"] for f in facts if f["kind"] == "party"]
    if parties:
        lines.append(C.fill(C.PARTIES_LINE, parties=C.LIST_JOIN.join(parties)))
    events = events_sentence(facts)
    if events:
        lines.append(events)
    terms = " ".join(f["text"] for f in carried_terms([f for f in facts if f["kind"] == "term"], state.get("topics") or []))
    if terms:
        lines.append(terms)
    if not facts:
        lines.append(C.NO_FACTS)
    if open_q:
        lines += ["", C.QUESTIONS_TITLE, ""]
        lines += [C.fill(C.QUESTION_LINE, n=i, text=question_wording(q, state.get("topics") or []))
                  for i, q in enumerate(open_q, 1)]
    lines += ["", C.INSTRUCTION]
    state["state"] = TOPICS_OFFERED
    text = "\n".join(l for l in lines if l is not None)
    state["round1_text"] = text             # v60 (E): the read-back's lint reads the topics as listed
    return text, interaction(state, 1, ("choose_topic", "answer_questions", "proceed"))


# --- 3. the reply ---------------------------------------------------------------------------------------------------

# v60 (H): the shortcuts read without the model -- the same meanings the interpreter gives them
_CONFIRM_RE = re.compile(r"^\W*(?:procedi|procediamo|ok(?:ay)?|vai|genera|sì|si|confermo|conferma|va bene|d['’]accordo|"
                         r"esatto|perfetto|certo|scrivi(?: (?:pure|il parere|la risposta))?|"
                         r"(?:dammi|scrivimi|fammi) (?:il|un) parere|ok così|vai (?:pure|avanti)|avanti|prosegui)"
                         r"\W*(?:pure|grazie|così)?\W*$", re.IGNORECASE)
_ALL_RE = re.compile(r"^\W*(?:tutti|tutte|tutti gli argomenti|tutto)\W*$", re.IGNORECASE)
_NUMBERS_RE = re.compile(r"^\W*(?:(?:approfondisci|argoment[oi]|tema|punto|n\.?|numer[oi])\s*)?"
                         r"(\d{1,2})((?:\s*(?:,|;|e|ed|\+|/|\s)\s*\d{1,2})*)\W*$", re.IGNORECASE)
_ADD_RE = re.compile(r"^\W*(?:aggiungi|aggiungo|inoltre|preciso|precisazione|correggi|correzione)\b", re.IGNORECASE)

# v60 (H): what a reply inside the interaction can do -- the interpreter's intents
INTENTS = ("scegli", "rispondi", "fatti", "nuovo_argomento", "focus", "procedi", "documento", "domanda_flusso",
           "nuovo_caso")
_REPLY_SYSTEM = (
    "Sei l'assistente di uno studio legale. L'utente risponde, con parole sue, a un messaggio che gli proponeva degli "
    "ARGOMENTI numerati e delle DOMANDE con un id. Riporta la sua risposta in un JSON con ESATTAMENTE queste chiavi:\n"
    "- intents: la lista di ciò che chiede, tra: \"scegli\" (sceglie uno o più argomenti, per numero, per nome o "
    "descrivendoli), \"rispondi\" (risponde a domande), \"fatti\" (aggiunge o corregge fatti), \"nuovo_argomento\" "
    "(chiede un profilo non elencato), \"focus\" (cambia l'angolo o la priorità), \"procedi\" (chiede la risposta o "
    "il parere, con qualunque parola: procedi, vai, scrivi, dammi il parere, ok così…), \"documento\" (chiede il "
    "documento, la bozza, il file), \"domanda_flusso\" (una domanda su come funziona questo scambio), \"nuovo_caso\" "
    "(descrive un caso diverso, da capo);\n"
    "- topics: i numeri degli argomenti che sceglie (lista, anche vuota): se li indica per nome o li descrive, il numero "
    "dell'argomento che corrisponde;\n"
    "- confirm: true se chiede di procedere con la risposta, altrimenti false;\n"
    "- answers: {id della domanda: risposta in breve} solo per le domande a cui risponde davvero; per sì/no scrivi «sì» "
    "o «no»; per una data, la data come la scrive; per l'atto di separazione, il tipo (vendita, divisione, donazione, "
    "successione) e la data se la dice;\n"
    "- angle: il profilo o l'angolo che chiede se non è uno degli argomenti, in poche parole; altrimenti \"\";\n"
    "- corrections: le correzioni ai fatti, ciascuna {kind: \"party\", name, role} o {kind: \"date\", event, date};\n"
    "- statements: i fatti nuovi che afferma, ciascuno in una frase, come li dice;\n"
    "- question: la domanda sul funzionamento dello scambio, se ne fa una; altrimenti \"\".\n"
    "Non dedurre nulla che l'utente non scriva. Rispondi SOLO con il JSON.")


def _numbers(text: str, top: int) -> List[int]:
    m = _NUMBERS_RE.match(text or "")
    if not m:
        return []
    found = [int(n) for n in re.findall(r"\d{1,2}", m.group(0))]
    return [n for n in dict.fromkeys(found) if 1 <= n <= top]


def parse_reply(message: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """{"how": "numbers" | "confirm" | "all" | "model" | "none", "topics", "confirm", "answers", "angle", "corrections",
    "statements"} -- deterministic first, then one bounded JSON call."""
    top = len(state.get("topics") or [])
    empty = {"topics": [], "confirm": False, "answers": {}, "angle": "", "corrections": [], "statements": [],
             "intents": [], "question": ""}
    text = (message or "").strip()
    if _CONFIRM_RE.match(text):
        return {**empty, "how": "confirm", "confirm": True, "intents": ["procedi"]}
    if _ALL_RE.match(text):
        return {**empty, "how": "all", "topics": list(range(1, top + 1)), "intents": ["scegli"]}
    numbers = _numbers(text, top)
    if numbers:
        return {**empty, "how": "numbers", "topics": numbers, "intents": ["scegli"]}
    parsed = _isolated("reply_json", lambda: _reply_call(text, state), None)
    if not isinstance(parsed, dict):
        return {**empty, "how": "none"}
    return {**_clean_reply(parsed, state), "how": "model"}


def _reply_call(text: str, state: Dict[str, Any]) -> Any:
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import defensive_generation as dg
    topics = "\n".join(f"{i}. {t['title']}" for i, t in enumerate(state.get("topics") or [], 1)) or "-"
    asked = "\n".join(f"[{q['id']}] {q['text']}" for q in state.get("questions") or []) or "-"
    human = f"ARGOMENTI:\n{topics}\n\nDOMANDE:\n{asked}\n\nRISPOSTA DELL'UTENTE:\n{text}"
    t0 = time.time()
    try:
        return dg._chat_json([SystemMessage(content=_REPLY_SYSTEM), HumanMessage(content=human)], max_tokens=_REPLY_TOKENS,
                             temperature=0)
    finally:
        _log("reply_llm", {"chars": len(text)}, (time.time() - t0) * 1000)


def _yes_no(value: str) -> str:
    low = _low(value)
    if re.match(r"^(?:s[iì]|yes|vero|certo|esatto|confermo)\b", low):
        return "sì"
    if re.match(r"^(?:no|non|falso|mai)\b", low):
        return "no"
    return ""


def _clean_reply(raw: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    """The model's reply kept only where it holds: topics in range, answers to open questions in their kind's form,
    corrections with a name or an event and a parseable date."""
    from . import fact_signals
    top = len(state.get("topics") or [])
    by_id = {q["id"]: q for q in state.get("questions") or []}
    topics = [int(n) for n in raw.get("topics") or [] if str(n).isdigit() and 1 <= int(n) <= top]
    answers: Dict[str, str] = {}
    relative: List[str] = []
    for qid, value in (raw.get("answers") or {}).items() if isinstance(raw.get("answers"), dict) else []:
        q = by_id.get(str(qid))
        value = " ".join(str(value or "").split())
        if not q or not value:
            continue
        if q["kind"] == "date":
            parsed = fact_signals.parse_date(value)
            if parsed:
                answers[q["id"]] = value
            elif fact_signals.relative_date(value):          # v60d: «2 giorni fa», «ieri», «a marzo»
                answers[q["id"]] = fact_signals.relative_date(value)
                relative.append(q["id"])
        elif q["kind"] == "party":          # v60d: the client named -- never dropped as a non yes/no (apply_stated)
            answers[q["id"]] = value[:120]
        elif q["kind"] == "transfer":
            kind = fact_signals._enum(value, fact_signals.TRANSFER_KINDS, fact_signals._TRANSFER_SYNONYMS)
            if kind and kind != "altro" or re.search(r"vend|divis|don|succe|eredit", value, re.IGNORECASE):
                answers[q["id"]] = value
        elif q["kind"] == "free":           # v60c (5): a first-read question, answered in the user's words
            answers[q["id"]] = value[:300]
        elif _yes_no(value):
            answers[q["id"]] = _yes_no(value)
    corrections = []
    for c in raw.get("corrections") or []:
        if not isinstance(c, dict):
            continue
        if c.get("kind") == "party" and str(c.get("name") or "").strip():
            corrections.append({"kind": "party", "name": " ".join(str(c["name"]).split()),
                                "role": " ".join(str(c.get("role") or "").split())})
        elif c.get("kind") == "date" and str(c.get("event") or "").strip() and fact_signals.parse_date(str(c.get("date") or "")):
            corrections.append({"kind": "date", "event": " ".join(str(c["event"]).split()),
                                "date": " ".join(str(c["date"]).split())})
    statements = [" ".join(str(s).split()) for s in raw.get("statements") or [] if str(s or "").strip()][:5]
    intents = [i for i in (raw.get("intents") or []) if isinstance(i, str) and i in INTENTS] \
        if isinstance(raw.get("intents"), list) else []
    confirm = bool(raw.get("confirm")) or "procedi" in intents
    return {"topics": topics, "confirm": confirm, "answers": answers,
            "angle": " ".join(str(raw.get("angle") or "").split())[:200], "corrections": corrections,
            "statements": statements, "intents": intents,
            "question": " ".join(str(raw.get("question") or "").split())[:300], "relative_dates": relative}


def reply_stated(message: str, state: Dict[str, Any], parsed: Dict[str, Any]) -> Dict[str, Any]:
    """v60d: what the reply's own words settle, whatever the interpreter read: the client in the first person or by its
    role («Assisto X», «difendo l'imputato», «il mio cliente è X»: parsed["client"]) and a relative date («2 giorni fa»,
    «ieri») as the answer of the open date-of-the-fact question (parsed["answers"], parsed["relative_dates"]). Logged."""
    from . import fact_signals
    said = stated(message)
    out = dict(parsed)
    if said.get("client") or said.get("client_role"):
        out["client"] = {"client": said.get("client") or "", "client_role": said.get("client_role") or ""}
        out["answers"] = {k: v for k, v in (out.get("answers") or {}).items() if k != "parte_assistita"}
    answered = set(state.get("answered") or {})
    date_q = next((q for q in state.get("questions") or [] if q.get("family") == "data_fatto"
                   and q.get("id") not in answered), None)
    if said.get("date") and date_q is not None:
        current = (out.get("answers") or {}).get(date_q["id"])
        if not current or not fact_signals.parse_date(current):
            out["answers"] = {**(out.get("answers") or {}), date_q["id"]: said["date"]}
            out["relative_dates"] = list(dict.fromkeys(list(out.get("relative_dates") or []) + [date_q["id"]]))
    if out.get("client") or said.get("date"):
        _log("reply_stated", {"client": out.get("client"), "date": said.get("date"),
                              "date_question": date_q["id"] if date_q else None})
    return out


def _stems(text: str) -> set:
    return {w[:6] for w in re.findall(r"[a-zà-ü]{4,}", _low(text))}


def _apply_answer(facts: Dict[str, Any], question: Dict[str, Any], value: str) -> None:
    from . import fact_signals
    if question["kind"] == "free":          # v60c: a first-read question -- the answer joins the case as a precisazione
        return
    if question["kind"] == "party":         # v57: the client the user names becomes the only one
        chosen = next((n for n in question.get("names") or [] if _low(n) and _low(n) in _low(value)), "")
        if chosen:
            for p in facts.get("parties") or []:
                if p.get("name") == chosen and "cliente" not in _low(p.get("role")).split(", "):
                    p["role"] = ", ".join(["cliente"] + [r for r in str(p.get("role") or "").split(", ") if r])
            facts["client_side"] = chosen
            facts.pop("client_ambiguous", None)
            fact_signals.one_client(facts, "")
        return
    if question["kind"] == "transfer":
        kind = fact_signals._enum(value, fact_signals.TRANSFER_KINDS, fact_signals._TRANSFER_SYNONYMS)
        _with_answer(facts, question, kind if kind and kind != "altro" else value)
        parsed = fact_signals.parse_date(value)
        key, index, _ = question["target"]
        if parsed and index is not None and index < len(facts.get(key) or []):
            facts[key][index]["to"] = parsed[2]
            facts[key][index]["to_iso"] = parsed[2]
        return
    _with_answer(facts, question, value)


def _apply_correction(facts: Dict[str, Any], correction: Dict[str, str]) -> str:
    from . import fact_signals
    if correction["kind"] == "party":
        parties = facts.setdefault("parties", [])
        match = next((p for p in parties if _low(p.get("name")) == _low(correction["name"])), None)
        if match is None:
            parties.append({"name": correction["name"], "role": correction["role"], "age": ""})
            return C.fill(C.CHANGE_PARTY_ADDED, name=correction["name"]) or correction["name"]
        before = match.get("role") or ""
        if correction["role"]:
            match["role"] = correction["role"]
        return C.fill(C.CHANGE_PARTY_ROLE, name=match["name"], before=before or "—", after=match.get("role") or "—") or ""
    events = facts.setdefault("events", [])
    wanted = _stems(correction["event"])
    best = max(events, key=lambda e: len(wanted & _stems(e.get("what"))), default=None)
    parsed = fact_signals.parse_date(correction["date"])
    if best is not None and wanted & _stems(best.get("what")):
        before = best.get("date") or "—"
        best["date"], best["date_iso"] = correction["date"], parsed[2] if parsed else ""
        return C.fill(C.CHANGE_DATE, what=best.get("what") or "—", before=before, after=correction["date"]) or ""
    events.append({"date": correction["date"], "date_iso": parsed[2] if parsed else "", "what": correction["event"],
                   "who": "", "kind": "altro"})
    return C.fill(C.CHANGE_EVENT_ADDED, date=correction["date"], what=correction["event"]) or ""


# v60h (8): a yes/no answer restated as the fact it settles, affirmative or negative -- never the question's text. A
# rule's question: its statement in the copy (RESTATE_YES_NO); a first read's point «se il lavoratore abbia firmato …»:
# the clause, its subjunctive made indicative, «non» before its verb (and the verb's clitics) for a «no».
_SUBJUNCTIVE = (("ci fossero", "c'erano"), ("ci fosse", "c'era"), ("ci siano", "ci sono"), ("ci sia", "c'è"),
                ("abbiano", "hanno"), ("abbia", "ha"), ("siano", "sono"), ("sia", "è"), ("fossero", "erano"),
                ("fosse", "era"), ("avessero", "avevano"), ("avesse", "aveva"), ("possano", "possono"), ("possa", "può"),
                ("potesse", "poteva"), ("debba", "deve"), ("dovesse", "doveva"), ("vengano", "vengono"),
                ("venga", "viene"), ("esistano", "esistono"), ("esista", "esiste"), ("esistesse", "esisteva"),
                ("risulti", "risulta"), ("sapesse", "sapeva"), ("conoscesse", "conosceva"), ("facesse", "faceva"),
                ("facessero", "facevano"), ("svolgesse", "svolgeva"), ("ricevesse", "riceveva"))
_FINITE = {"ha", "hanno", "è", "sono", "era", "erano", "aveva", "avevano", "ebbe", "può", "possono", "poteva",
           "potevano", "deve", "devono", "doveva", "dovevano", "viene", "vengono", "veniva", "venivano", "esiste",
           "esistono", "esisteva", "risulta", "risultano", "c'è", "c'era", "c'erano", "fu", "furono", "sa", "sapeva",
           "conosceva", "fa", "faceva", "facevano"}
_CLITICS = {"si", "gli", "le", "lo", "la", "li", "ne", "ci", "vi", "mi", "ti", "l'", "c'"}
_IMPERFECT_RE = re.compile(r"[a-zà-ù]{3,}(?:ava|avano|eva|evano|iva|ivano)$")


def _clause_of(point: str) -> str:
    """«se il lavoratore abbia firmato …» -> «il lavoratore ha firmato …»; "" when the point is no «se» clause."""
    text = " ".join(str(point or "").split()).strip(" .;:?")
    m = re.match(r"^(?:(?:il caso non dice|non è chiaro|non si sa|da chiarire)\s+)?se\s+", text, re.IGNORECASE)
    if not m:
        return ""
    text = text[m.end():]
    for subj, ind in _SUBJUNCTIVE:
        text = re.sub(rf"\b{re.escape(subj)}\b", ind, text)
    return text


def _negated(clause: str) -> str:
    """The clause with «non» before its first finite verb (and that verb's clitics); "" when none is found."""
    words = clause.split(" ")
    for i, w in enumerate(words):
        low = w.lower().strip(",;")
        if i == 0 and low not in _FINITE:
            continue
        if low in _FINITE or _IMPERFECT_RE.match(low):
            j = i
            while j > 0 and words[j - 1].lower() in _CLITICS:
                j -= 1
            if j > 0 and words[j - 1].lower() == "non":
                return clause
            return " ".join(words[:j] + ["non"] + words[j:])
    return ""


def stated_fact(question: Dict[str, Any], value: str) -> str:
    """The fact a yes/no answer to the question settles, in words ("" when the answer is no «sì»/«no» or the question
    gives no statement): RESTATE_YES_NO for a rule's question, the point's clause for a first read's."""
    yes = _yes_no(value)
    if not yes:
        return ""
    pair = C.RESTATE_YES_NO.get(str(question.get("template") or question.get("family") or ""))
    if pair:
        return pair[0] if yes == "sì" else pair[1]
    clause = _clause_of(question.get("point") or "")
    if not clause:
        return ""
    return clause if yes == "sì" else _negated(clause)


def _party_named(value: str, state: Dict[str, Any]) -> str:
    """The party of the facts a free answer names («Rossi», «assisto Mario Rossi»), "" when none."""
    facts = _facts(_restored_analysis(state["analysis"]))
    low = _low(value)
    for p in facts.get("parties") or []:
        name = str((p or {}).get("name") or "") if isinstance(p, dict) else ""
        if name and (_low(name) in low or any(len(w) > 3 and re.search(rf"\b{re.escape(w)}\b", low)
                                              for w in _low(name).split())):
            return name
    return stated(value).get("client") or ""


def restatement(state: Dict[str, Any], phase_answered: bool = False) -> str:
    """v60e: after a reply that answers questions, before any answer -- two prose sentences: the client (RESTATE_CLIENT,
    else RESTATE_NO_CLIENT); what the reply answered, in the answers' words (RESTATE_ANSWERS, each once); then what
    comes next (the topics to treat, or the answer to rewrite). Never the questions' text, arrows or repeats."""
    analysis = _restored_analysis(state["analysis"])
    client = str(analysis.get("parte_assistita") or (state.get("answered") or {}).get("parte_assistita") or "").strip()
    from . import party_names               # v60h (9)
    first = party_names.contract(C.fill(C.RESTATE_CLIENT, client=party_names.label(
        client, str(analysis.get(CASE_KEY) or state.get("text") or ""))) or "") if client \
        else C.RESTATE_NO_CLIENT
    seen, items = set(), []
    for item in state.get("said_items") or []:
        key = _low(item).strip(" .")
        if key and key not in seen and not (client and key.endswith(_low(client))):
            seen.add(key)
            items.append(item.strip().rstrip("."))
    second = C.fill(C.RESTATE_ANSWERS, items=C.LIST_JOIN.join(items)) if items else ""
    numbers = (state.get("pending_regenerate") if phase_answered else state.get("chosen")) or default_choice(state)
    titles = C.LIST_JOIN.join(state["topics"][n - 1]["title"] for n in numbers if 0 < n <= len(state.get("topics") or []))
    nxt = C.fill(C.RESTATE_NEXT_ANSWERED if phase_answered else C.RESTATE_NEXT_TOPICS, titles=titles, topics=titles)
    return " ".join(x for x in (first, second) if x) + ("\n\n" + nxt if nxt else "")


def apply_reply(state: Dict[str, Any], parsed: Dict[str, Any]) -> List[str]:
    """The reply's answers, corrections and statements put into the facts (the case text gains them as the client's
    precisazioni); then recompute(). The changes, in words (also in state["changes"])."""
    said: List[str] = []
    client_note = ""
    by_id = {q["id"]: q for q in state.get("questions") or []}
    client = dict(parsed.get("client") or {})
    party_answer = (parsed.get("answers") or {}).get("parte_assistita")
    if party_answer and by_id.get("parte_assistita") and not client:
        client = {"client": _party_named(party_answer, state) or party_answer.strip(" ."), "client_role": ""}
    if client.get("client") or client.get("client_role"):      # v60d: the client the reply names, as round 1 takes it
        _isolated("reply_client", lambda: apply_stated(state, client, [parsed.get("topics") or []]))
        name = (state.get("answered") or {}).get("parte_assistita")
        if name:
            state["answered_in_reply"] = True
            client_note = C.fill(C.CHANGE_CLIENT, name=name) or name
            said.append(C.fill(C.ADDITION_ANSWER, question=C.QUESTION_SHORT.get("parte_assistita") or "parte assistita",
                               answer=name) or name)
    by_id = {q["id"]: q for q in state.get("questions") or []}
    analysis = _restored_analysis(state["analysis"])
    facts = _facts(analysis)
    before = _derived(copy.deepcopy(facts), _areas(analysis)) if facts else None
    items: List[str] = []           # v60e: what this reply answered, in its words (the restatement)
    for qid, value in (parsed.get("answers") or {}).items():
        q = by_id.get(qid)
        if not q or not facts or qid == "parte_assistita":
            continue
        point = C.QUESTION_SHORT.get(q.get("template") or "") or q.get("short") or q.get("family") or ""
        fact = stated_fact(q, value)        # v60h (8): a yes/no answer as the fact it settles
        items.append(fact or C.fill(C.RESTATE_ITEM, point=point, answer=value) or value)
        _apply_answer(facts, q, value)
        state.setdefault("answered", {})[qid] = value
        state["answered_in_reply"] = True
        said.append(C.capital(fact) + "." if fact else C.fill(C.ADDITION_ANSWER, question=q["text"], answer=value)
                    or value)
    if facts and any(qid in (state.get("answered") or {}) for qid in parsed.get("relative_dates") or []) \
            and not str(facts.get("present_date") or "").strip():
        from . import fact_signals          # v60d: a date the user gave relative to today: today is the case's present
        facts["present_date"] = fact_signals._written_day(fact_signals.reply_today())
    notes = [n for n in (_apply_correction(facts, c) for c in parsed.get("corrections") or [] if facts) if n]
    said += notes
    items += [f"{c['name']}, {c['role']}" if c.get("kind") == "party" and c.get("role") else
              f"{c.get('event')}: {c.get('date')}" if c.get("kind") == "date" else str(c.get("name") or "")
              for c in parsed.get("corrections") or []]
    items += [str(x).rstrip(" .") for x in parsed.get("statements") or []]
    state["said_items"] = list(dict.fromkeys(x for x in items if x.strip()))
    said += list(parsed.get("statements") or [])
    state.setdefault("additions", []).extend(s for s in said if s not in state["additions"])
    if not said:
        return []
    state["analysis"] = _jsonable(analysis)
    changes = ([client_note] if client_note else []) + notes + recompute(state, before)
    state["changes"] = changes
    touch(state, "reply")
    _log("reply_applied", {"answers": parsed.get("answers"), "corrections": parsed.get("corrections"),
                           "statements": parsed.get("statements"), "changes": changes})
    return changes


def recompute(state: Dict[str, Any], before: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None) -> List[str]:
    """The terms, the rules, the tools, the requisites' facts and the computed block again from the facts; the topics'
    «da verificare» lines from the rules; the open questions. No corpus read: a term's article text is the one read
    before. The changes, in words."""
    from . import defensive_generation as dg, fact_signals, render_computed
    analysis = _restored_analysis(state["analysis"])
    old = _signals(analysis)
    facts = old.get("facts")
    if not facts:
        return []
    areas = _areas(analysis)
    before = before or _derived(copy.deepcopy(facts), areas)       # the facts before the reply's edits, when given
    new = _signals_again(analysis, facts, state.get("request") or "", case_text(state))
    _isolated("rules_area", lambda: rules_in_area(analysis))         # v60d
    _isolated("unstated_rules", lambda: mark_unstated(analysis))
    changes = _changed(before, _derived(copy.deepcopy(new.get("facts") or facts), areas), new.get("terms"))
    rendered = _isolated("render_computed", lambda: render_computed.render(analysis, party(analysis)), state.get("rendered"))
    if (rendered or "") != (state.get("rendered") or ""):
        changes.append(C.CHANGE_PROCEDURAL)
    state["rendered"] = rendered or ""
    state["analysis"] = _jsonable(analysis)
    _isolated("refresh_topics", lambda: _refresh_topics(state, analysis))
    state["questions"] = _isolated("questions", lambda: questions(analysis, list(state.get("answered") or {}),
                                                                  state.get("topics") or [], state.get("rows") or []), [])
    state["questions"] = with_read_questions(state["questions"], state.get("read_unknown") or [],
                                             state.get("answered") or {}, case=case_text(state),
                                             names=party_names_of(state))          # v60c (5); v60k: the case's own
    _isolated("records_refresh", lambda: refresh_records(state))                   # v60f
    _log("recomputed", {"changes": changes, "questions": [q["id"] for q in state["questions"]],
                        "terms_untriggered": [d.get("id") for d in new.get("terms_untriggered") or []]})
    return changes


def _signals_again(analysis: Dict[str, Any], facts: Dict[str, Any], request: str, case: str) -> Dict[str, Any]:
    """The terms, the rules, the tools again from the facts (no corpus read), into analysis["fact_signals"]."""
    from . import defensive_generation as dg, fact_signals
    old = _signals(analysis)
    new = fact_signals.signals_from(copy.deepcopy(facts), old.get("problem") or "", _areas(analysis), request=request,
                                    case=case if case_first_enabled() else None)     # v60h (3): terms need their fact
    if fact_signals.regimes_enabled():
        new["posture"] = fact_signals.claim_posture(case, new.get("facts"))
        _isolated("fit_to_role", lambda: fact_signals.fit_to_role(new, dg._stance_party(analysis)))
        have = {t["id"] for t in new.get("tools") or []}
        keyed = _isolated("regime_tools", lambda: [t for t in fact_signals.regime_tools(new, {**analysis, "fact_signals": new})
                                                   if t["id"] not in have], [])
        new["tools"] = list(new.get("tools") or []) + list(keyed or [])
    sources = {t.get("ref"): t.get("sources") for t in old.get("terms") or [] if t.get("sources")}
    for t in new.get("terms") or []:
        if t.get("ref") in sources:
            t.setdefault("sources", sources[t["ref"]])
    for k, v in old.items():
        new.setdefault(k, v)
    analysis["fact_signals"] = new
    return new


def relative_periods(analysis: Dict[str, Any], text: str, request: str = "") -> List[Dict[str, str]]:
    """v60g (6): the case's dates written relative to its present («tre mesi fa», «da circa due anni», «l'estate
    scorsa») as their dates or ranges (fact_signals.resolve_relative: against the case's own present, else the day the
    user writes), and the terms computed again on them -- an uncertain start is a range, its term DECORSO, NON DECORSO
    or INCERTO by both ends. Logged; the resolved fields."""
    from . import defensive_generation as dg, fact_signals
    facts = _signals(analysis).get("facts")
    if not facts:
        return []
    done = fact_signals.resolve_relative(facts)
    if not done:
        return []
    new = _signals_again(analysis, facts, request, dg._case_text(text, request))
    _log("relative_periods", {"resolved": done, "present_date": facts.get("present_date"),
                              "terms": [f"{t.get('id')}: {t.get('status')}" for t in new.get("terms") or []]})
    return done


def trigger_terms(analysis: Dict[str, Any], text: str, request: str = "") -> List[Dict[str, str]]:
    """v60h (3, INTERACTIVE_CASE_FIRST): the terms computed again with each one's triggering fact required in a case
    sentence (fact_signals.TERM_TRIGGERS: a delivered good for the vizi and conformità terms, a notified act for the
    TAR's, a judgment for the appeal's, …): a term without it is neither computed nor rendered. Logged as
    terms_untriggered (the dropped, and the kept with the sentence that triggers each); the dropped."""
    from . import defensive_generation as dg
    facts = _signals(analysis).get("facts")
    if not facts or not case_first_enabled():
        return []
    new = _signals_again(analysis, facts, request, dg._case_text(text, request))
    dropped = list(new.get("terms_untriggered") or [])
    _log("terms_untriggered", {"dropped": dropped,
                               "kept": [{"id": t.get("id"), "trigger": t.get("trigger")} for t in new.get("terms") or []]})
    return dropped


def _refresh_topics(state: Dict[str, Any], analysis: Dict[str, Any]) -> None:
    """A topic of a rule to verify: its «da verificare» lines from the rule now (none once it fires); v55: a fired rule
    marked unstated (mark_unstated) is one to verify, its conditions those that fail without the unstated fields."""
    from . import topic_step
    signals = _signals(analysis)
    fired = {r["id"]: r for r in signals.get("fired") or []}
    pending = {r["id"]: r for r in topic_step.rules_to_verify(signals, _areas(analysis))}
    for topic in state.get("topics") or []:
        m = re.match(r"regola( da verificare)? (\S+)", str(topic.get("source") or ""))
        rule = fired.get(m.group(2)) if m else None
        if not m or (not m.group(1) and not (rule or {}).get("unstated")):
            continue
        m = re.match(r"regola(?: da verificare)? (\S+)", str(topic["source"]))
        rest = [f for f in topic.get("facts") or [] if not str(f).startswith("da verificare: ")]
        if rule is not None and rule.get("unstated"):        # v55: fired on a field the case does not state
            topic["source"] = f"regola da verificare {m.group(1)}"
            topic["facts"] = [f"da verificare: {c}" for c in rule.get("unstated_conditions") or []] + rest
        elif rule is not None:
            topic["source"] = f"regola {m.group(1)}"
            topic["facts"] = rest
        elif m.group(1) in pending:
            topic["facts"] = [f"da verificare: {c}" for c in pending[m.group(1)]["to_verify"]] + rest


def match_angle(state: Dict[str, Any], angle: str) -> List[int]:
    """The topics an angle names (by the stems it shares with the title, the rubrica and the articles' rubriche); none:
    a topic anchored on the pool article whose rubrica shares most of them, its articles read (topic_step.articles)."""
    wanted = _stems(angle)
    if not wanted:
        return []
    rubriche = {_label(_key(r["_article"])): r.get("rubrica") or "" for r in state.get("pool") or []}
    for row in state.get("rows") or []:
        if row.get("_article"):
            rubriche.setdefault(_label(_key(row["_article"])), str((row.get("s") or {}).get("titolo_articolo") or ""))
    scored = []
    for i, t in enumerate(state.get("topics") or [], 1):
        words = _stems(f"{t.get('title')} {t.get('rubrica')} " + " ".join(rubriche.get(a, "") for a in t.get("articles") or []))
        hit = len(wanted & words)
        if hit:
            scored.append((-hit, i))
    if scored:
        best = min(scored)[0]
        return [i for s, i in sorted(scored) if s == best]
    need = 1 if len(wanted) <= 2 else 2
    pool = [(len(wanted & _stems(r)), label) for label, r in rubriche.items() if r]
    pool = [p for p in pool if p[0] >= need]
    if not pool:
        return []
    label = max(pool)[1]
    topic = _isolated("angle_topic", lambda: _angle_topic(state, angle, _parse_label(label)), None)
    if not topic:
        return []
    state["topics"].append(topic)
    return [len(state["topics"])]


def _angle_topic(state: Dict[str, Any], angle: str, ref: Tuple[str, str]) -> Dict[str, Any]:
    import neo4j
    from . import article_text, defensive_generation as dg, topic_step
    from .doc_lookup import _fetch_doc_names
    from .main import NEO4J_DATABASE, driver
    documents = _fetch_doc_names(driver, NEO4J_DATABASE)
    pool = {_key(r["_article"]): {"_article": tuple(r["_article"]), "_multi_signal": r.get("_multi_signal")}
            for r in state.get("pool") or []}
    analysis = _restored_analysis(state["analysis"])
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        links = topic_step.GraphLinks(session, documents)
        refs = topic_step.articles(ref, links, pool, topic_step.allowed(analysis, case_text(state)), angle)
        have = {_key(r["_article"]) for r in state.get("rows") or [] if r.get("_article")}
        by_code = {topic_step._code(d.get("name")): d.get("name") for d in documents if d.get("name")}
        fetch = [(n, c if c in dg._CODE_PREFIXES else by_code.get(c, c)) for n, c in refs[:TOPIC_ARTICLES]
                 if (n, c) not in have]
        rows = dg._fetch_any(session, documents, fetch) if fetch else []
        article_text.fill_texts(session, rows)
    state["rows"] = list(state.get("rows") or []) + [_compact_row(r) for r in rows]
    title = " ".join(angle.split())
    return {"title": title[:1].upper() + title[1:], "anchor": _label(ref), "how": "angle", "rubrica": "",
            "articles": [_label(r) for r in refs], "facts": [], "source": "angolo dell'utente", "merged": []}


# --- 4. round 2 -----------------------------------------------------------------------------------------------------

def _parties_line(analysis: Dict[str, Any]) -> str:
    """The full «Parti da convenire» line as the procedural section renders it (render_computed: the PARTIES_ENFORCED
    line, else each party to sue with why), without its own label."""
    from . import render_computed
    body = next((b for t, b in _isolated("parties_line", lambda: render_computed.blocks(analysis, party(analysis)), [])
                 or [] if t == "Parti da convenire"), "")
    body = re.sub(r"^\s*Parti da convenire(?: in giudizio)?\s*:\s*", "", " ".join(str(body).split()))
    return body.rstrip(" .")


def round2(state: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Round 2: the copy's ROUND2, its sentences with nothing to say left out."""
    analysis = _restored_analysis(state["analysis"])
    chosen = state.get("chosen") or [1]
    topics = [state["topics"][n - 1] for n in chosen if 0 < n <= len(state.get("topics") or [])]
    open_q = state.get("questions") or []
    facts = known_facts(analysis)
    based = [events_sentence(facts).rstrip(".")] + list(dict.fromkeys(state.get("said_items") or []))     # v60e
    verify = list(dict.fromkeys(re.sub(r"\s*\(domanda \d+\)$", "", v) for t in topics for v in _to_verify(t, open_q)))
    text = C.fill_parts(C.ROUND2, topics=C.LIST_JOIN.join(t["title"] for t in topics),
                        facts=C.LIST_JOIN.join(b for b in based if b), points=C.LIST_JOIN.join(verify),
                        parties=_parties_line(analysis))
    state["state"] = FRAME_RESTATED
    return text or C.CONFIRM_LINE, interaction(state, 2, ("confirm", "correct"))


# --- 5. the topic answer --------------------------------------------------------------------------------------------

def case_sentences(state: Dict[str, Any]) -> List[Dict[str, str]]:
    """v60f: the case's numbered sentences with their certainty (issue_records.sentences): the message, the client's
    precisazioni, and the system's assumptions (an assumed client, the facts' deduced fields)."""
    from . import defensive_generation as dg, issue_records
    assumed = []
    client = state.get("client") or {}
    if client.get("how") == "assunta" and client.get("name"):
        assumed.append(f"Parte assistita assunta: {client['name']}")
    facts = _facts(_restored_analysis(state["analysis"])) if state.get("analysis") else {}
    for key, items in facts.items() if isinstance(facts, dict) else []:
        for item in items if isinstance(items, list) else []:
            for field, how in (item.items() if isinstance(item, dict) else []):
                if field.endswith("_how") and how and item.get(field[:-4]):
                    assumed.append(f"{key}: {field[:-4]} = {item.get(field[:-4])} (dedotto: {how})")
    asks = [str(b.get("subject") or "") for b in (state.get("intake") or {}).get("requested_blocks") or []
            if b.get("kind") == "quesito"]                  # v75: the ask is never a fact
    whole = dg._case_text(state.get("text") or "", state.get("request") or "")
    sents = issue_records.sentences(whole, state.get("additions") or [], assumed[:10], asks)
    mark_sides(sents, state)
    if issue_records.whole_on():        # 79.19.40.60 (part 1, SENTENCES_WHOLE): logged once per case text
        _isolated("sentences_log", lambda: issue_records.log_pieces(state, whole, sents))
    return sents


# v60t: an attributed sentence's speaker -- a party named just before an alleging verb («Sempronio sostiene che…») or
# after «secondo» / «a detta di»; one other than the client speaks for the counterparty (issue_records.COUNTERPARTY:
# never support, the contradiction path); the client's own, or no speaker named, is the client's account
_SAYS_RE = (r"(?:sosten(?:endo|eva|evano|ne|nero)\b|(?:sostien|sosteng|sostenut|afferm|lament|riferisc|riferit|dichiar|ritien|pretend|eccepi|contest|denunci|accus|"
            r"asseris|asserit)\w*|neg(?:a|ano|ava|avano|ato|ata|ando|ò|arono)\b)")     # v78: «sostenendo», «aveva negato»


def attributed_to(sentence: str, names: Sequence[str]) -> str:
    """The party a sentence attributes its content to (names: the case's parties), "" when none is named."""
    for name in sorted({str(n) for n in names or () if n}, key=len, reverse=True):
        for word in [w for w in re.findall(r"[^\W\d_]{3,}", name) if w[:1].isupper()]:
            w = re.escape(word)
            if re.search(rf"\b{w}\b(?:\s+[\w'’]+){{0,3}}?\s+{_SAYS_RE}", sentence) or \
                    re.search(rf"\b(?:secondo|a detta d\w*|stando a)\s+(?:\w+\s+)?{w}\b", sentence, re.IGNORECASE):
                return name
    return ""


def mark_sides(sents: Sequence[Dict[str, Any]], state: Dict[str, Any]) -> None:
    """In place: each attributed sentence's speaker ("by") and side ("side": the counterparty's when the speaker is a
    party other than the client -- client_of: settled, else the extraction's; unknown client: no side). v79.14.3 (item
    1): each allegation's other party ("alleged_by": alleging_party), what makes an element it alone supports
    «contestato» (issue_records.settle)."""
    from . import issue_records
    names, client = party_names_of(state), _low(client_of(state))
    for s in sents:
        by = attributed_to(s.get("text") or "", names) if s.get("certainty") == issue_records.ALLEGATO else ""
        s["by"] = by
        mine = bool(client) and (_low(by) == client or _low(by) in client or client in _low(by))
        s["side"] = issue_records.COUNTERPARTY if by and client and not mine else ("cliente" if by and mine else "")
        s["alleged_by"] = alleging_party(s, state, names, client)


# v79.14.3 (item 1): an allegation's speaker when attributed_to names none -- the words right before §2's own alleging
# verb (_SAYS_RE: «La società sostiene che…»), or after «secondo» / «a detta di» («Secondo la società, …»); at most
# SPEAKER_WORDS words, from the last article or determiner on. A speaker naming the client (a word of the client's
# name) or the client's own side (CLIENT_SIDE_STEMS: the client, the assisted party, the defence) is the client's own
# statement -- never an allegation of another party. (review) So is a speaker named by the client's own procedural role
# (client_roles: the verified frame's «ruolo» under CASE_FRAME, else intake's, the posture's and the parties' role for
# the client -- «L'indagato dichiara…» when the client is the indagato). The subject is read past an elided article
# («L'azienda»: the article split off), past an inciso between commas («La società, con una lettera…, sostiene»: the
# words before it), and without a verb coordinated with the alleging one or a trailing auxiliary (SPEAKER_TRAIL:
# «L'imputato ammette e dichiara» -> «L'imputato»)
SPEAKER_WORDS = 4
CLIENT_SIDE_STEMS = ("client", "assistit", "difes")
SPEAKER_TRAIL = ("ha", "hanno", "aveva", "avevano", "avrebbe", "avrebbero", "abbia", "abbiano", "non", "anche",
                 "inoltre", "invece", "poi", "sempre")
_SECONDO_RE = re.compile(r"\b(?:secondo|a\s+detta\s+d\w*|stando\s+a)\s+([^,;:.]{2,60})", re.IGNORECASE)
_DETERMINER_RE = re.compile(r"^(?:il|lo|la|i|gli|le|l['’]|un|uno|una|un['’])$", re.IGNORECASE)
_ELIDED_RE = re.compile(r"\b(l|un|dell|dall|nell|all|sull|quest|quell)(['’])(?=[^\W\d_])", re.IGNORECASE)


def speaker_phrase(sentence: str, names: Sequence[str] = ()) -> str:
    """v79.14.3 (item 1): who an attributed sentence says it -- a party attributed_to names, else the subject words
    before the first alleging verb (_SAYS_RE) or after «secondo» / «a detta di»; "" when none is written."""
    text = str(sentence or "")
    by = attributed_to(text, names)
    if by:
        return by
    m = _SECONDO_RE.search(text)
    if m:
        words = _ELIDED_RE.sub(r"\1\2 ", m.group(1)).split()[:SPEAKER_WORDS]
    else:
        v = re.search(rf"\b{_SAYS_RE}", text, re.IGNORECASE)
        if not v:
            return ""
        parts = re.split(r"[,;:()«»\"“”]", text[:v.start()])
        head = parts[-1]
        if not head.strip() and len(parts) >= 3:        # «X, <inciso>, sostiene»: the subject is before the inciso
            head = parts[-3]
        words = _ELIDED_RE.sub(r"\1\2 ", head).split()
        if len(words) >= 2 and words[-1].lower() in ("e", "ed"):    # «ammette e dichiara»: a verb coordinated with it
            words = words[:-2]
        while words and words[-1].lower() in SPEAKER_TRAIL:
            words = words[:-1]
        words = words[-SPEAKER_WORDS:]
    cut = max((i for i, w in enumerate(words) if _DETERMINER_RE.match(w)), default=0)
    words = words[cut:]
    if not any(re.search(r"[^\W\d_]{3,}", w) and not _DETERMINER_RE.match(w) for w in words):
        return ""
    return re.sub(r"(['’]) ", r"\1", " ".join(words)).strip(" .")


def client_roles(state: Dict[str, Any]) -> List[str]:
    """(review, item 1) The client's procedural role words: the verified frame's «ruolo» when it holds one (CASE_FRAME),
    else intake's role, the posture's and the parties' role for the client (posture.client_role_words); an unknown
    role is none."""
    from . import case_frame, posture as posture_mod, request_blueprint
    st = state or {}
    settled = request_blueprint.settled_role(st)        # 79.19.40.39 (part 3b): the settled role, one source
    framed = case_frame.bound(st, "ruolo") if case_frame.held(st) is not None and not settled else None
    if settled:
        roles = [str(settled["role"])]
    elif framed:
        roles = [str(framed)]
    else:
        roles = [str((st.get("intake") or {}).get("role") or ""), str((st.get("posture") or {}).get("role") or "")]
        try:
            roles += posture_mod.client_role_words(st)
        except Exception:               # noqa: BLE001 -- no role read: the client's name and side words only
            pass
    cfg = case_frame.config()
    ruoli, sinonimi = cfg.get("ruoli") or {}, cfg.get("ruoli_sinonimi") or {}
    unknown = {"", str(cfg.get("unknown") or "sconosciuto"), "ignoto", "unknown"}
    canon = lambda r: ruoli.get(r) or ruoli.get(sinonimi.get(r) or "") or r     # noqa: E731 -- the pipeline's value
    out: List[str] = []
    for r in (_low(x) for x in roles):
        if r in unknown:
            continue
        value = canon(r)        # every way the frame's own vocabulary (data/case_frame.json) writes that role
        same = [r] + [k for k in ruoli if ruoli[k] == value] + [k for k in sinonimi if canon(k) == value]
        out += [w.replace("_", " ").strip() for k in same for w in k.split("/")]
    return list(dict.fromkeys(w for w in out if w and w not in unknown))


def _speaks_as_role(who: str, roles: Sequence[str]) -> bool:
    """(review, item 1) The speaker phrase names one of the client's roles: every content word of the role, by its stem
    (gender and number: «indagato» / «indagata» / «indagati»), as a word of the phrase («coindagato» is not)."""
    words = re.findall(r"[^\W\d_]+", _low(who))
    for role in roles or ():
        stems = [w[:-1] if len(w) >= 5 else w for w in re.findall(r"[^\W\d_]{3,}", role)]
        if stems and all(any(x.startswith(st) and len(x) - len(st) <= 2 for x in words) for st in stems):
            return True
    return False


def alleging_party(sentence: Dict[str, Any], state: Dict[str, Any], names: Sequence[str] = (),
                   client: str = "") -> str:
    """v79.14.3 (item 1): the party other than the client an allegation (§2's «allegazione»: certainty allegato) is
    attributed to -- its speaker (speaker_phrase: the parties the extraction or the verified frame lists, else the
    sentence's own subject words); "" for a fact narrated as certain, an unattributed allegation, one the client makes
    (his own statement, even against himself) or any while the client is not known (client_of: the verified frame's
    under CASE_FRAME, else the settled one)."""
    from . import case_frame, issue_records
    if sentence.get("certainty") != issue_records.ALLEGATO or sentence.get("source") == "sistema" or not client:
        return ""
    held = case_frame.held(state)
    listed = list(names) + [str(p.get("nome")) for p in (case_frame._frame(held).get("parti") or [] if held else [])
                            if isinstance(p, dict) and p.get("nome")]
    who = speaker_phrase(str(sentence.get("text") or ""), listed)
    if not who:
        return ""
    low = _low(who)
    own = {w for w in re.findall(r"[^\W\d_]{3,}", client)}
    if any(w in re.findall(r"[^\W\d_]{3,}", low) for w in own) or low in client or \
            any(re.search(rf"\b{stem}", low) for stem in CLIENT_SIDE_STEMS) or _speaks_as_role(who, client_roles(state)):
        return ""
    return who


def build_records(state: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> None:
    """v60f: the per-article records and the case's sentences, in the state (issue_records.build); timed and logged."""
    from . import issue_records
    t0 = time.time()
    analysis = _restored_analysis(state["analysis"])
    records = issue_records.build(state.get("topics") or [], rows, analysis, state.get("questions") or [],
                                  state.get("others") or [], state.get("grading") or {},
                                  rubriche=_isolated("record_rubriche", lambda: _pool_rubriche_labels(state), {}) or {},
                                  stated=_isolated("stated_charges", lambda: stated_charges(state), []) or [])
    state["sentences"] = case_sentences(state)
    issue_records.refresh(records, analysis, state.get("questions") or [], state["sentences"])   # v60g: round 1's links
    state["records"] = issue_records.jsonable(records)
    paths = {x: r["element_path"] for x, r in records.items() if r.get("element_path")}
    if paths:                                   # v79.11 (6): ELEMENT_SCHEMAS only -- for the nightly
        state["element_paths"] = {**(state.get("element_paths") or {}), **paths}
    ms = round((time.time() - t0) * 1000)
    state.setdefault("timings", {})["records_s"] = round(ms / 1000, 2)
    _log("records_built", {"articles": len(records), "requisites": sum(len(r["requisites"]) for r in records.values()),
                           "dropped": sum(1 for r in records.values() if r.get("dropped")),
                           "sentences": len(state["sentences"]),
                           "certainty": {k: sum(1 for x in state["sentences"] if x["certainty"] == k)
                                         for k in ("accertato", "allegato", "ipotizzato", "assunto")}}, ms)


def refresh_records(state: Dict[str, Any]) -> None:
    """v60f: after a reply -- the sentences with the new precisazioni, every status and open question again."""
    from . import issue_records
    if not state.get("records"):
        return
    state["sentences"] = case_sentences(state)
    issue_records.refresh(state["records"], _restored_analysis(state["analysis"]), state.get("questions") or [],
                          state["sentences"])


def persist_client(state: Dict[str, Any], client: str, assumption: str = "") -> None:
    """v60f (B8): the client the answer settles, in the state -- state["client"] {name, how: «indicata dall'utente» |
    «dal caso» | «assunta»} and the analysis' parte_assistita -- so the next answer, the plan and the records read it."""
    analysis = state.get("analysis") or {}
    if (state.get("answered") or {}).get("parte_assistita"):
        how = "indicata dall'utente"
    elif str(analysis.get("parte_assistita") or "").strip() and \
            _low(analysis.get("parte_assistita")) == _low(client) and not assumption:
        how = "dal caso"
    else:
        how = "assunta"
    state["client"] = {"name": client, "how": how}
    if isinstance(state.get("analysis"), dict):
        state["analysis"]["parte_assistita"] = client
    _log("client_persisted", state["client"])


DECOMPOSED_TOPIC = "norme dell'addebito, qualificazioni alternative e norme nominate"   # the link call's title (v74)
LINKED_OUTSIDE_MAX = 6      # v79.19.35 (row 124): the records outside the chosen topics linked after the fit, at most


def linked_after_fit(state: Dict[str, Any], topics: Sequence[Dict[str, Any]], dead: set) -> List[str]:
    """v79.19.35 (row 124, the PM's case A): the records outside the chosen topics whose requisites are linked all the
    same, once the fit has judged -- a verified fit «sì» first (its cited sentences are the facts the link would find:
    1062 c.c., fit «sì» citing S3, kept every requisite «da provare» in an unchosen topic and the step took no line on
    it), then the fired rules' required articles (rule_required_labels); records only, never a dead one, at most
    LINKED_OUTSIDE_MAX."""
    from . import applicability
    records = state.get("records") or {}
    in_topics = {_label(_key(r)) for t in topics for r in _topic_refs(t, all_=True)}
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    yes = [str(j.get("article")) for j in (fit or {}).get("judgments") or [] if isinstance(j, dict)
           and str(j.get("fit") or "") == "si"
           and ((j.get("state") == applicability.STATE_VERIFIED) if j.get("state") else bool(j.get("verified")))]
    out: List[str] = []
    for label in yes + rule_required_labels(state.get("analysis") or {}):
        try:
            key = _key(_parse_label(label))
        except Exception:       # noqa: BLE001 -- an unreadable label: none
            continue
        if label in in_topics or key in dead or not (records.get(label) or {}).get("requisites") \
                or (records.get(label) or {}).get("dropped") is not None:
            continue
        out.append(label)
    return list(dict.fromkeys(out))[:LINKED_OUTSIDE_MAX]


def link_records(state: Dict[str, Any], topics: Sequence[Dict[str, Any]], dead: set,
                 extra: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """v60f (b): the chosen topics' requisites linked to the case's sentences (issue_records.link: one bounded call per
    topic, in parallel), in state["records"]; timed and logged. v74: extra -- the records decompose_records split
    outside the topics (the charge, the alternatives, the named articles), linked as one more call."""
    from . import issue_records
    records = state.get("records") or {}
    if not records:
        return None
    sents = state.get("sentences") or case_sentences(state)
    mark_sides(sents, state)                    # v60t: the client is settled now -- whose account each sentence is
    state["sentences"] = sents
    # v79.19.9 (A): every writable record of the topic (the planned ones and those writable by grade), not only the
    # first TOPIC_ARTICLES -- a record made writable by its grade is linked with its topic
    labels = [[issue_records._label(r) for r in _topic_refs(t, all_=True) if _key(r) not in dead
               and (r in _topic_refs(t) or (records.get(issue_records._label(r)) or {}).get("dropped") is None
                    and issue_records._label(r) in records)] for t in topics]
    in_topics = {x for group in labels for x in group}
    extra = [x for x in extra if x not in in_topics and records.get(x)]
    if extra:
        topics, labels = list(topics) + [{"title": DECOMPOSED_TOPIC}], labels + [extra]
    log = issue_records.link(records, topics, labels, sents)
    by_id = {s["id"]: s for s in sents}
    for rec in records.values():                # a topic linked before (cached) settled again on today's sides
        for r in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
            issue_records.settle(r, by_id)
        rec["verdict"] = issue_records.verdict(rec)
    state.setdefault("timings", {})["records_link_s"] = round(log["total_ms"] / 1000, 2)
    _log("records_link", log, log["total_ms"])
    return log


def plan_inputs(state: Dict[str, Any], analysis: Dict[str, Any], topics: Sequence[Dict[str, Any]],
                refs: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """v60f (c, M8): into the analysis the plan reads -- the chosen topics as its fixed issues, each with its planned
    articles and their records (ptw.PLAN_ISSUES_KEY), and the user's question (ptw.PLAN_ANGLE_KEY). The issues ([] with
    no records: the legacy topics, the plan as before)."""
    from . import issue_records, plan_then_write as ptw
    angle = str(state.get("angle") or "").strip()
    if angle:
        analysis[ptw.PLAN_ANGLE_KEY] = angle
    records = state.get("records") or {}
    issues: List[Dict[str, Any]] = []
    if records:
        wanted = {_key(r) for r in refs}
        by_topic = [[r for r in _topic_refs(t, all_=True) if _key(r) in wanted] for t in topics]   # v79.19.9 (A)
        issues = issue_records.plan_issues(topics, by_topic, records, state.get("sentences") or [])
        if issues:
            analysis[ptw.PLAN_ISSUES_KEY] = issues
    _log("plan_inputs", {"issues": [{"titolo": i["titolo"], "norme": [f"{n} {c}" for n, c in i["norme"]]} for i in issues],
                         "angle": angle, "chars": sum(len(i.get("scheda") or "") for i in issues)})
    return issues


def main_line_topic(topics: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """v60t (2): the answer's main line -- the topic holding the first read's main-line hypothesis, else the first."""
    topics = list(topics or [])
    return next((t for t in topics if any(h.get("line") == "principale" for h in t.get("hypotheses") or [])),
                topics[0] if topics else None)


def anchor_blocks(state: Dict[str, Any], topics: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v60p: the anchor article of each covered topic (the topics this answer covers -- grade 3, the main line, a
    user-named article) always earns its §2 block (issue_records.block_due: rec["anchor_due"]), never one «non
    applicabile» (v60r 6: its silent elements «da provare», no longer «da verificare»). Every
    record's flag set anew for this answer. Logged; the entries. v60t (2), single shot: the main line's anchor alone
    (main_line_topic; state["main_anchor"]) -- every other article's block needs a proven element (rec["needs_proof"])."""
    from . import issue_records
    records = state.get("records") or {}
    single = single_mode(state)
    for rec in records.values():
        rec.pop("anchor_due", None)
        if single:                          # v60t (2): single shot, a block needs a proven element
            rec["needs_proof"] = True
        else:
            rec.pop("needs_proof", None)
    main = main_line_topic(topics)
    state["main_anchor"] = issue_records._label(_parse_label(main["anchor"])) if main and main.get("anchor") else ""
    out = []
    by_id = {s["id"]: s for s in state.get("sentences") or [] if s.get("id")}
    for t in ([main] if single and main else topics or []):     # v60t (2): single shot, the main line's anchor only
        if not t.get("anchor"):
            continue
        label = issue_records._label(_parse_label(t["anchor"]))
        rec = records.get(label)
        if rec is None:
            out.append({"topic": t.get("title"), "anchor": label, "record": False})
            continue
        before = issue_records.block_due(rec, by_id, open_questions(state))
        rec["anchor_due"] = str(t.get("title") or True)
        out.append({"topic": t.get("title"), "anchor": label, "verdict": rec.get("verdict"), "earned_before": before,
                    "block": issue_records.block_due(rec, by_id, open_questions(state)),
                    "silent": sum(1 for r in rec.get("requisites") or [] if r.get("status") == DA_PROVARE
                                  and not r.get("supporting") and not r.get("contradicting"))})
    _log("anchor_blocks", out)
    return out


def offence_issue(topic: Dict[str, Any]) -> bool:
    """v60s (1): an issue titled after an offence unit -- its anchor (whose Sezione / Capo, else rubrica, names it) is an
    article of c.p. Libro II (rule_quote.offence)."""
    from . import rule_quote
    anchor = topic.get("anchor") or (topic.get("articles") or [""])[0]
    return bool(anchor) and rule_quote.offence(_key(_parse_label(anchor)))


def surviving_issues(state: Dict[str, Any], topics: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                     dead: set) -> List[Dict[str, Any]]:
    """v60s (1): after the qualification check (the record's verdicts, link_records), an offence issue (offence_issue)
    keeps at least one offence article -- c.p. Libro II, a pena in the procedural store (its row's "_proc", else read
    from its text: procedural_facts), not abrogated or misaligned (dead), its record not «non applicabile»; otherwise the
    issue goes with every article it lists -- a procedural or ancillary article never survives its removed offence (in
    another surviving issue it stays that issue's). Each dropped issue logged (issue_dropped). The issues kept."""
    from . import issue_records, procedural_facts, rule_quote
    records = state.get("records") or {}
    by_key = {_key(r["_article"]): r for r in rows if r.get("_article")}
    out = []
    for t in topics:
        if not offence_issue(t):
            out.append(t)
            continue
        refs = [_key(r) for r in _topic_refs(t, all_=True)]
        kept, why = [], {}
        for key in refs:
            if not rule_quote.offence(key):
                continue
            row = by_key.get(key) or {}
            pena = procedural_facts.facts_of(row).get("pena")
            verdict = (records.get(_label(key)) or {}).get("verdict")
            if key in dead:
                why[_label(key)] = "abrogato o non allineato"
            elif not pena:
                why[_label(key)] = "nessuna pena nel testo"
            elif verdict == issue_records.NOT_APPLICABLE:
                why[_label(key)] = "non applicabile"
            else:
                kept.append(_label(key))
        if kept:
            out.append(t)
            continue
        _log("issue_dropped", {"issue": t.get("title"), "anchor": t.get("anchor"), "offences": why,
                               "articles": [_label(k) for k in refs]})
    return out


def own_analysis(state: Dict[str, Any], topics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v60p: the parere's own analysis for §4's triggers (render_computed.own_trigger): the first read's hypothesis lines
    (claim, institutions, their rubricated names) and the covered topics (title, rubrica, unit, their articles'
    rubriche; their articles)."""
    from . import issue_records
    read = state.get("read") or {}
    lines = [" ".join(str(x) for x in [h.get("claim") or ""] + list(h.get("institutions") or [])
                      + list(h.get("rubricated") or []) if x) for h in read.get("hypotheses") or []]
    records = state.get("records") or {}
    out = []
    for t in topics or []:
        arts = [issue_records._label(_parse_label(a)) for a in t.get("articles") or []]
        text = " ".join(str(x) for x in [t.get("title"), t.get("rubrica"), t.get("unit")]
                        + [(records.get(a) or {}).get("rubrica") for a in arts] if x)
        out.append({"title": str(t.get("title") or ""), "text": text, "articles": arts})
    return {"lines": [x for x in lines if x.strip()], "topics": out}


def record_verdicts(state: Dict[str, Any]) -> Dict[str, str]:
    """v60g: {"N code": the record's verdict} (issue_records.verdict)."""
    from . import issue_records
    return {label: rec.get("verdict") or issue_records.verdict(rec) for label, rec in (state.get("records") or {}).items()}


def open_questions(state: Dict[str, Any]) -> List[str]:
    """v60j: the ids of the round-1 questions still open (asked, not answered)."""
    answered = set((state or {}).get("answered") or {})
    return [str(q["id"]) for q in (state or {}).get("questions") or [] if q.get("id") and q["id"] not in answered]


def record_lines(state: Dict[str, Any], sanctions: Optional[Dict[Tuple[str, str], Optional[tuple]]] = None,
                 beyond: Optional[Dict[str, str]] = None, cap: int = 0) -> Dict[str, Tuple[str, str]]:
    """v60i (1): {"N code": (line, reason)} -- each article with no §2 block due (issue_records.block_due: «non
    applicabile», or «da provare» with no sentence of the case for it), its line and reason (line_reason); a sanction
    article whose obligation is not treated, «non trattata» as such."""
    from . import issue_records
    by_id = {s["id"]: s for s in state.get("sentences") or [] if s.get("id")}
    asked = open_questions(state)
    out: Dict[str, Tuple[str, str]] = {}
    for label, rec in (state.get("records") or {}).items():
        got = issue_records.line_reason(rec, by_id, asked)
        if got:
            out[label] = got
    for key, target in (sanctions or {}).items():
        if target is None:
            out[_label(key)] = (issue_records.LINE_NOT_TREATED, C.LINE_REASON_SANCTION)
    for label, topic in (beyond or {}).items():         # v60k (single shot): the cap's, with its topic
        out[label] = (issue_records.LINE_NOT_TREATED, C.fill(C.LINE_REASON_CAP, topic=topic, cap=cap)
                      or C.LINE_REASON_NOT_WRITTEN)
    return out


# v60i (2): the articles the counterparty relies on -- a line of the other side (the client's «controparte» line, or
# another party's own) anchored on the article (its rubrica; else its topic's anchor), and the action gate's adverse
# ones -- none the client's own lines rest on too
_ANCHORED_ART_RE = re.compile(r"^art\.\s+(\S+)\s+(.+?):\s")


def counterparty_articles(state: Dict[str, Any]) -> Dict[str, str]:
    """{"N code": why} of the articles the other side relies on; {} while the client is not known."""
    from . import case_read
    analysis = state.get("analysis") or {}
    client = str((state.get("client") or {}).get("name") or analysis.get("parte_assistita")
                 or (state.get("answered") or {}).get("parte_assistita") or "").strip()
    if not client:
        return {}
    theirs: Dict[str, str] = {}
    mine: set = set()
    for t in state.get("topics") or []:
        for h in t.get("hypotheses") or []:
            party, line = str(h.get("party") or ""), str(h.get("line") or "")
            own = case_read.same_party(party, client) if party else True
            m = _ANCHORED_ART_RE.match(str(h.get("anchored_by") or ""))
            label = f"{m.group(1)} {m.group(2)}" if m else str(t.get("anchor") or "")
            if not label:
                continue
            if (own and line == "controparte") or (not own and line in ("principale", "subordinata")):
                theirs.setdefault(label, " ".join(str(h.get("claim") or h.get("anchor_institution") or
                                                      "linea della controparte").split())[:160])
            elif own and line in ("principale", "subordinata"):
                mine.add(label)
    for label in (analysis.get("action_gate") or {}):
        theirs.setdefault(str(label), "azione che spetta alla controparte")
    return {k: v for k, v in theirs.items() if k not in mine}


def role_verdicts(state: Dict[str, Any]) -> Dict[str, Any]:
    """v60i (2): each record marked with the counterparty's reliance (rec["relied_by"]), its verdict again
    (issue_records.verdict: «argomento del cliente» for such an article whose elements fail). Logged; the log."""
    from . import issue_records
    records = state.get("records") or {}
    relied = counterparty_articles(state)
    for label, rec in records.items():
        if label in relied:
            rec["relied_by"] = relied[label]
        else:
            rec.pop("relied_by", None)
        rec["verdict"] = issue_records.verdict(rec)
    out = {"relied": relied, "client_arguments": [label for label, rec in records.items()
                                                  if rec.get("verdict") == issue_records.CLIENT_ARGUMENT]}
    _log("role_verdicts", out)
    return out


def check_context(state: Dict[str, Any], rows: Sequence[Dict[str, Any]], refs: Sequence[tuple],
                  glossed: Sequence[tuple], allowed: Sequence[tuple], documents: Sequence[Dict[str, Any]], case: str,
                  rules: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v60g (e): what record_check reads -- the records, the articles the answer may cite (the topic's, the computed
    material's: _allowed, and those the case names), the ones the writer applies, each article's text, rubrica and
    commi, the client. v65: each article's numbered and lettered items (record_check.article_items)."""
    from . import citations, defensive_generation as dg, record_check
    texts, rubriche, names = {}, {}, {}
    for r in rows:
        if r.get("_article"):
            s = r.get("s") or {}
            label = citations.label(r["_article"])
            texts.setdefault(label, str(s.get("plain_text") or ""))
            rubriche.setdefault(label, str(s.get("titolo_articolo") or ""))
            if r.get("_first_read"):
                names[label] = f"{names.get(label, '')} {r['_first_read']}".strip()
    for label, rec in (state.get("records") or {}).items():      # the institution its topic is named after
        if rec.get("topic"):
            names[label] = f"{names.get(label, '')} {rec['topic']}".strip()
    commi = {citations.label(rule["ref"]): {k for k, _ in rule.get("commi") or [] if isinstance(k, int)}
             for rule in rules or []}
    allowed_labels = {citations.label(r) for r in list(allowed) + list(refs) + list(dg._refs_in(case or "")) if len(r) == 2}
    # v79 (D3): never removed for scope -- an article of the record, or one the thesis candidates rest on
    allowed_labels |= {x for x, r in (state.get("records") or {}).items() if not r.get("dropped")} \
        | set(state.get("candidate_articles") or [])
    return {"records": state.get("records") or {}, "sentences": state.get("sentences") or [],
            "open_questions": open_questions(state), "single_shot": single_mode(state), "allowed": allowed_labels,
            "glossed": {citations.label(r) for r in glossed}, "texts": texts, "rubriche": rubriche, "names": names,
            "commi": commi,
            "documents": list(documents or []) + ref_documents(list(refs) + list(glossed), rows),
            "client": str((state.get("client") or {}).get("name") or ""), "parties": party_names_of(state),   # v60q
            "skip": {ANSWER_TITLES[3], OTHER_PROFILES_TITLE}, "norms_title": ANSWER_TITLES[1],
            "numbering": list(glossed),
            # v64: the threats' recorded elements, all §1 and the conclusions may say they require; v68: every
            # recorded article's elements, in every section the writer writes
            "asserting": list(REQUIREMENT_TITLES), "threats": requirement_context(state),
            "items": {label: record_check.article_items(text, ROW_TEXT_CHARS) for label, text in texts.items()},
            # v65: the alternatives no fact of the case holds, never in §1
            "lead": ANSWER_TITLES[0], "unfounded": sorted(k for k, r in (state.get("records") or {}).items()
                                                          if r.get("alternative_facts") == "no")}


# v68: the sections a requirement claim is checked in -- every one the writer writes (the procedure is the code's)
REQUIREMENT_TITLES = tuple(t for t in ANSWER_TITLES if t != ANSWER_TITLES[3])


def requirement_context(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """v68: {label: {"rubrica", "elements"}} of every record with a recorded element -- a threat or a weapon: whatever a
    sentence says an article requires must be one of its elements (an application record, no element counted, is
    outside the check)."""
    from . import issue_records
    out = {}
    for label, rec in (state.get("records") or {}).items():
        elements = issue_records.threat_elements(rec)
        if elements:
            out[label] = {"rubrica": str(rec.get("rubrica") or ""), "elements": elements}
    return out


def threat_context(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """v64: {label: {"rubrica", "elements"}} of each threat record (issue_records.threat_elements)."""
    from . import issue_records
    return {label: {"rubrica": str(rec.get("rubrica") or ""), "elements": issue_records.threat_elements(rec)}
            for label, rec in (state.get("records") or {}).items() if rec.get("side") == issue_records.THREAT}


def _template_re(template: str, slots: Dict[str, str]) -> "re.Pattern":
    """A copy template as a line pattern: its words escaped, each slot its own pattern (slots), anchored."""
    out, at = "", 0
    for m in re.finditer(r"\{(\w+)\}", template):
        out += re.escape(template[at:m.start()]) + slots.get(m.group(1), r".+?")
        at = m.end()
    return re.compile("^" + out + re.escape(template[at:]) + "$")


_COMMA_SLOT = r"(?:co\. \S+|" + re.escape(C.COMMA_LABEL_ONLY) + ")"
_ROW_LINE_RES = [_template_re(t, {"comma": _COMMA_SLOT, "requisite": ".+", "status": ".+", "number": r"\S+",
                                  "code": ".+?", "rubrica": ".+"})
                 for t in (C.REQUISITE_LINE, C.COMMA_LINE, C.SANCTION_LINE_RUBRICA, C.SANCTION_LINE) if t]
_SANCTION_ART_RE = re.compile(r"art\.\s*(\S+)\s+(.+?)(?:\s+—\s+.*)?\.$")


ASSERTING_TITLES = (ANSWER_TITLES[0], ANSWER_TITLES[4])     # v60t (3): «Risposta e strategia», «Conclusioni»


def asserted_only(draft: str, state: Dict[str, Any], log: Optional[List[Dict[str, Any]]] = None) -> str:
    """v60s (4): the answer's opening and closing sections (ASSERTING_TITLES -- v60t: by title, the numbers shift when
    «Obiezioni e repliche» is empty; never «Profili processuali», whose lines the code writes) assert only the articles
    whose record allows it (issue_records.assertable: «applicabile», or «da provare» with a proven element); a sentence
    naming another article with a record gets «(da valutare: art. N …)» (TO_EVALUATE_MARK) unless it says so already.
    Outside the rule: an article with no record (the computed material's, the procedure's), an «argomento del cliente»
    (the client's argument against it) and (v60t) the main line's anchor (state["main_anchor"]), always written with its
    own status. v63: nor an article a «cenni» subject brought in (v64: any general road: rec["applicazione"] -- an
    application, no verdict), nor -- the client
    imputato or convenuto -- one of the client's alternative qualifications (rec["alternative"]): an alternative needs
    no proven element to be argued. v68: nor a weapon (rec["side"] «weapon»: the client's own article) -- no marker on
    the client's weapons, whatever the role."""
    from . import answer_ledger, citations, issue_records, posture as posture_mod, record_check
    from .plan_then_write import _sentence_spans
    records = state.get("records") or {}
    if not records:
        return draft
    documents = ref_documents([_parse_label(k) for k in records])
    main = str(state.get("main_anchor") or "")
    defending = (state.get("posture") or {}).get("role") in posture_mod.ACCUSED_ROLES
    exempt = {k for k, r in records.items() if r.get("applicazione") or defending and r.get("alternative")
              or r.get("side") == issue_records.WEAPON}
    out = []
    for title, text in answer_ledger.sections_of(draft):
        if title not in ASSERTING_TITLES or not (text or "").strip():
            out.append((title, text))
            continue
        marks: Dict[Tuple[int, int], str] = {}
        for s, e in _sentence_spans(text):
            sentence = text[s:e]
            if "da valutare" in sentence.lower():
                continue
            labels = list(dict.fromkeys(citations.label(r) for r in citations.refs_in(sentence, documents)))
            weak = [x for x in labels if x in records and x != main and x not in exempt
                    and not issue_records.assertable(records[x])
                    and (records[x].get("verdict") or issue_records.verdict(records[x])) != issue_records.CLIENT_ARGUMENT]
            if not weak:
                continue
            items = C.LIST_COMMA.join(C.fill(C.TO_EVALUATE_ITEM, number=_parse_label(x)[0],
                                             code=_parse_label(x)[1]) or x for x in weak)
            marks[(s, e)] = record_check._mark(sentence, C.fill(C.TO_EVALUATE_MARK, articles=items) or "")
            if log is not None:
                log.append({"section": title, "articles": weak, "sentence": " ".join(sentence.split())[:200]})
        for (s, e) in sorted(marks, reverse=True):
            text = text[:s] + marks[(s, e)] + text[e:]
        out.append((title, text))
    return answer_ledger.rejoin(draft, out)


_LABEL_WORDS = {"art", "artt", "articolo", "articoli", "c", "p", "a", "codice", "civile", "penale", "procedura",
                "di", "del", "della", "dei", "co", "comma", "e", "ed"}


def _bare_article_line(line: str, heading: str, records: Dict[str, Dict[str, Any]]) -> bool:
    """v60s (5): a line of a §2 block that is an article's label alone -- «art. 1062 c.c.», «[1] Art. 1062 c.c. —
    Destinazione del padre di famiglia», a «[N]» mark alone: no word beyond the label's, its code's and a rubrica's
    (the block's heading's, the records')."""
    st = line.strip()
    if not st:
        return False
    if re.fullmatch(r"\[\d{1,2}\]", st):
        return True
    if not re.match(r"^\W*(?:\[\d{1,2}\]\s*)?\W*art(?:icol[oi]|t)?\.?\s*\d", st, re.IGNORECASE):
        return False
    rubriche = " ".join([heading.split(" — ", 1)[1] if " — " in heading else ""] +
                        [str(r.get("rubrica") or "") for r in records.values()])
    allowed = _LABEL_WORDS | set(re.findall(r"[a-zà-ü’']+", rubriche.lower()))
    return all(w in allowed for w in re.findall(r"[a-zà-ü’']+", st.lower()))


APPLICATION_FACT_STEMS = 2         # v64: a case's content stems an «applicazione» paragraph shares, beyond its article's


def grounded_application(body: str, label: str, state: Dict[str, Any], text: str = "", rubrica: str = "") -> bool:
    """v64: an «applicazione» paragraph touches the case -- it names the client or a party, or shares
    APPLICATION_FACT_STEMS content stems with the case's sentences that neither its article's text nor its rubrica
    holds (a paragraph restating the rubrica touches nothing)."""
    from .topic_step import GENERIC_STEMS, _content_stems
    low = _low(body)
    names = [str((state.get("client") or {}).get("name") or "")] + party_names_of(state)
    if any(n and re.search(rf"\b{re.escape(_low(n))}\b", low) for n in names if len(n.strip()) > 2):
        return True
    case = " ".join(str(x.get("text") or "") for x in state.get("sentences") or []) or case_text(state)
    own = set(_content_stems(f"{text} {rubrica}")) | GENERIC_STEMS | set(_content_stems(label))
    return len((set(_content_stems(body)) & set(_content_stems(case))) - own) >= APPLICATION_FACT_STEMS


def ledger_out(draft: str, state: Dict[str, Any], log: Optional[Dict[str, Any]] = None,
               texts: Optional[Dict[str, str]] = None, retry: Optional[Callable[[str], str]] = None
               ) -> Tuple[str, List[Dict[str, Any]]]:
    """v60r (1, single shot): the record's rows never in the body. §2's status lines (REQUISITE_LINE, COMMA_LINE), its
    sanction lines and its closing lines naming articles («Altre norme del tema non trattate», «Norme considerate e non
    applicabili») leave the text, and so does a block left with its heading alone; each block keeps its heading, ONE
    status sentence (ARTICLE_STATUS, the record's verdict) and the writer's paragraphs. (the text, the rows for the
    article citations: per article one row {article, comma None, requisite None, status (its verdict or its line),
    reason, in_body}, then one per element {article, comma, requisite, status (issue_records.element_status: «da provare»
    for one no fact touches, v60r 6), supporting_sentence, contradicting_sentence}.) log: what moved. v64: an
    «applicazione» block whose paragraph touches neither the client nor a fact of the case (grounded_application;
    texts: {label: the article's text}) leaves the body -- the article is a row of the citations only. v68: an article
    the user named (or the main line's anchor) whose block the writer left empty gets a second writer call for it alone
    (retry(label) -> its paragraph); still empty, a named article is a row of the citations, never a bare heading (the
    main anchor keeps its heading and status, v60t)."""
    from . import answer_ledger, issue_records, rule_quote
    log = log if log is not None else {}
    records = state.get("records") or {}
    said = {x["id"]: x.get("text") or "" for x in state.get("sentences") or [] if x.get("id")}
    sections = answer_ledger.sections_of(draft)
    if ANSWER_TITLES[1] not in dict(sections):
        return draft, []
    articles: Dict[str, Dict[str, Any]] = {}          # label -> {"in_body", "line", "reason"} in order of appearance

    def seen(label: str, **info) -> None:
        articles.setdefault(label, {"in_body": False, "line": "", "reason": ""}).update(
            {k: v for k, v in info.items() if v or k == "in_body"})

    def norms(text: str) -> str:
        lines = text.split("\n")
        pre: List[str] = []
        blocks: List[Dict[str, Any]] = []
        i = 0
        while i < len(lines):
            line, st = lines[i], lines[i].strip()
            h = _NORM_HEADING_RE.match(st)
            if h:
                label = f"{h.group(1)} {_code_label(h.group(2).strip())}"
                seen(label)                     # the articles in the order §2 gives them
                blocks.append({"label": label, "heading": line, "body": [], "rows": 0})
                i += 1
                while i < len(lines) and lines[i].strip() and any(r.match(lines[i].strip()) for r in _ROW_LINE_RES):
                    m = _SANCTION_ART_RE.search(lines[i].strip()) if "Sanzione" in lines[i] else None
                    if m:
                        seen(f"{m.group(1)} {_code_label(m.group(2).strip())}", line="sanzione",
                             reason=f"sanziona l'art. {label}")
                    blocks[-1]["rows"] += 1
                    i += 1
                continue
            closing = _OTHER_NORMS_RE.match(st) or _NOT_APPLICABLE_RE.match(st)
            if closing:
                kind = issue_records.LINE_NOT_TREATED if _OTHER_NORMS_RE.match(st) else issue_records.LINE_NOT_APPLICABLE
                for number, code, reason in _line_items(closing.group(1)):
                    if number:
                        seen(f"{number} {_code_label(code)}", line=kind, reason=reason)
                log.setdefault("closing_lines", []).append(kind)
                i += 1
                continue
            (blocks[-1]["body"] if blocks else pre).append(line)
            i += 1
        out = ["\n".join(pre).strip("\n")] if "\n".join(pre).strip() else []
        main = str(state.get("main_anchor") or "")
        if main and main in records and main not in {b["label"] for b in blocks}:
            # v60t (2): the main line's anchor is always written, with its honest status -- first, as the main line
            rec = records[main]
            number, code = _parse_label(main)
            heading = C.fill(C.NORM_HEADING_RUBRICA, number=number, code=code,
                             rubrica=rule_quote.clean_rubrica(rec.get("rubrica") or "").rstrip(" .")) or \
                C.fill(C.NORM_HEADING, number=number, code=code)
            blocks.insert(0, {"label": main, "heading": heading, "body": [], "rows": 0})
            rest = {k: v for k, v in articles.items() if k != main}         # first in the citations too, its line gone
            articles.clear()
            seen(main)
            articles.update(rest)
            log["main_anchor_added"] = main
        for label, rec in records.items():      # v65: an article the user names always has its block
            if rec.get("named_due") and label not in {b["label"] for b in blocks}:
                number, code = _parse_label(label)
                heading = C.fill(C.NORM_HEADING_RUBRICA, number=number, code=code,
                                 rubrica=rule_quote.clean_rubrica(rec.get("rubrica") or "").rstrip(" .")) or \
                    C.fill(C.NORM_HEADING, number=number, code=code)
                blocks.append({"label": label, "heading": heading, "body": [], "rows": 0})
                seen(label)
                log.setdefault("named_added", []).append(label)
        blocks.sort(key=lambda b: block_rank(b["label"], records.get(b["label"]) or {}, main))   # v69: the strongest first
        shown = 0

        def capped(label: str) -> bool:     # v69: past BODY_BLOCKS_MAX, a row of the citations
            if shown < BODY_BLOCKS_MAX:
                return False
            seen(label, line=issue_records.LINE_NOT_TREATED, reason=C.LINE_REASON_CAPPED)
            log.setdefault("capped", []).append(label)
            return True
        for b in blocks:
            kept = [x for x in b["body"] if not _bare_article_line(x, b["heading"], records)]      # v60s (5)
            if len(kept) < len(b["body"]):
                log.setdefault("bare_lines", {})[b["label"]] = [" ".join(x.split()) for x in b["body"] if x not in kept]
            body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip("\n")
            always = b["label"] == main or (records.get(b["label"]) or {}).get("named_due")      # v65: the user's too
            if not body.strip() and always and b["label"] in records and retry:     # v68: a call for it alone
                body = (_isolated("named_retry", lambda: retry(b["label"]), "") or "").strip("\n")
                log.setdefault("named_retry", {})[b["label"]] = "written" if body.strip() else "empty"
            if not body.strip() and always and b["label"] in records and b["label"] == main:     # v60t (2)
                if capped(b["label"]):
                    continue
                shown += 1
                seen(b["label"], in_body=True)
                rec = records[b["label"]]
                status = status_sentence(b["label"], rec, state, proved=issue_records.proven(rec))     # v62
                out.append(b["heading"] + (f"\n{status}" if status else ""))
                continue
            if not body.strip():            # a heading alone: the article is a row of the citations only
                seen(b["label"], line=issue_records.LINE_NOT_TREATED, reason=C.LINE_REASON_NOT_WRITTEN)
                log.setdefault("bare", []).append(b["label"])
                continue
            rec = records.get(b["label"]) or {}
            if rec and not always and issue_records.applied(b["label"], rec) and not grounded_application(
                    body, b["label"], state, (texts or {}).get(b["label"]) or "", rec.get("rubrica") or ""):
                seen(b["label"], line=issue_records.APPLICATION, reason=C.LINE_REASON_NO_FACT)     # v64
                log.setdefault("ungrounded_applications", []).append(b["label"])
                continue
            if capped(b["label"]):
                continue
            shown += 1
            seen(b["label"], in_body=True)
            status = status_sentence(b["label"], rec, state)       # v62: by side, never for a non-fattispecie
            out.append(b["heading"] + (f"\n{status}" if status else "") + "\n\n" + body)
            log.setdefault("status_lines", {})[b["label"]] = b["rows"]
        return "\n\n".join(out)
    new = [(t, (x[:len(x) - len(x.lstrip("\n"))] + norms(x.strip("\n")) + x[len(x.rstrip("\n")):])
            if t == ANSWER_TITLES[1] else x) for t, x in sections]
    rows: List[Dict[str, Any]] = []
    for label, info in articles.items():
        rec = records.get(label) or {}
        verdict = (rec.get("verdict") or issue_records.verdict(rec)) if rec else ""
        applied = bool(rec) and issue_records.applied(label, rec)     # v62; v63: a cenni's article too
        if applied:
            verdict = issue_records.APPLICATION
        rows.append({"article": label, "comma": None, "requisite": None,
                     "status": verdict if info["in_body"] else (info["line"] or verdict),
                     "reason": info["reason"] if not info["in_body"] else "", "in_body": info["in_body"],
                     **({"side": rec["side"]} if rec.get("side") else {})})
        for r in ([] if applied else rec.get("requisites") or []):
            sup = next((said[x] for x in r.get("supporting") or [] if said.get(x)), None)
            con = next((said[x] for x in r.get("contradicting") or [] if said.get(x)), None)
            rows.append({"article": label, "comma": r.get("comma"), "requisite": r.get("text") or None,
                         "status": issue_records.element_status(rec, r), "supporting_sentence": sup,
                         "contradicting_sentence": con})
    log["articles"] = {k: ("body" if v["in_body"] else v["line"]) for k, v in articles.items()}
    return answer_ledger.rejoin(draft, new), rows


def folded_norms(draft: str, verdicts: Optional[Dict[str, str]], log: List[Dict[str, Any]],
                 lines: Optional[Dict[str, Tuple[str, str]]] = None) -> str:
    """v60g: after the check, §2's blocks left bare named in its closing lines (norms_final), the section's spacing
    kept. v60i (1): lines, the record's one-line articles with their reasons."""
    from . import answer_ledger
    sections = answer_ledger.sections_of(draft)
    out = []
    for title, text in sections:
        if title == ANSWER_TITLES[1]:
            lead = text[:len(text) - len(text.lstrip("\n"))]
            trail = text[len(text.rstrip("\n")):]
            text = lead + norms_final(text.strip("\n"), log, verdicts, lines) + trail
        out.append((title, text))
    return answer_ledger.rejoin(draft, out)


BUCKET_WRITTEN, BUCKET_NOT_APPLICABLE, BUCKET_NOT_TREATED, BUCKET_CAP = (
    "scritto", "non applicabile", "non trattato", "oltre il limite")
REASON_UNEARNED = "nessuna applicazione chiesta al redattore (earned_refs)"
REASON_UNSUPPORTED = "nessuna applicazione chiesta al redattore: il record non ha fatti a sostegno"
REASON_NOT_WRITTEN = "il redattore non l'ha scritto"
REASON_LOST = "perso senza rimozione registrata"


def bucket_articles(refs: Sequence[Tuple[str, str]], glossed: Sequence[Tuple[str, str]], draft: str, ledger,
                    cap_dropped: Sequence[Tuple[str, str]] = (), rows: Sequence[Dict[str, Any]] = (),
                    records: Optional[Dict[str, Dict[str, Any]]] = None,
                    sanctions: Optional[Dict[Tuple[str, str], Optional[tuple]]] = None,
                    cap: int = TOPIC_ARTICLES) -> Dict[str, Dict[str, Any]]:
    """v60f: each planned article in exactly one bucket -- scritto (its §2 block has a paragraph), non applicabile (the
    «Norme considerate e non applicabili» line), non trattato with the reason (not asked of the writer, not written by
    it, or removed: the first step that removed its sentences, from the ledger); the cap's drops «oltre il limite».
    v60g (records): «non applicabile» is the record's verdict, with its ground; a removal's reason is the check's."""
    from . import answer_ledger, citations, issue_records
    docs = ref_documents(list(refs) + list(glossed), rows)
    norms = dict(answer_ledger.sections_of(draft)).get(ANSWER_TITLES[1], "")
    na_prefix = C.NOT_APPLICABLE_LINE.split("{", 1)[0]
    nt_prefix = C.OTHER_NORMS_LINE.split("{", 1)[0]
    blocks: Dict[str, str] = {}
    na, nt, current = set(), set(), None
    for line in norms.splitlines():
        h = citations.heading(line)
        if h:
            current = f"{h[0]} {h[1]}"
            blocks.setdefault(current, "")
            continue
        if line.startswith(na_prefix):
            na |= {citations.label(r) for r in citations.refs_in(line, docs)}
            current = None
        elif line.startswith(nt_prefix):
            nt |= {citations.label(r) for r in citations.refs_in(line, docs)}
            current = None
        elif current and line.strip() and not line.lstrip().startswith("- "):
            blocks[current] += line + "\n"
    asked = {citations.label(r) for r in glossed}
    out: Dict[str, Dict[str, Any]] = {}
    for ref in refs:
        label = citations.label(ref)
        if label in out:
            continue
        removals = ledger.removals(label) if ledger is not None else []
        rec = (records or {}).get(label) or {}
        verdict = (rec.get("verdict") or issue_records.verdict(rec)) if rec else ""
        if sanctions and _key(ref) in sanctions:      # v60h (6): a line under its obligation's block, or «non trattate»
            target = sanctions[_key(ref)]
            if target and blocks.get(citations.label(target)) is not None:
                entry = {"bucket": BUCKET_WRITTEN, "reason": f"sanzione: riga sotto art. {citations.label(target)}"}
            else:
                entry = {"bucket": BUCKET_NOT_TREATED, "reason": "sanzione: la norma di obbligo che sanziona non è "
                         "trattata", "where": "elenco «non trattate»" if label in nt else "assente dal §2"}
            entry["removed_sentences"] = len(removals)
            out[label] = entry
            continue
        if records is not None and verdict == issue_records.NOT_APPLICABLE:
            entry = {"bucket": BUCKET_NOT_APPLICABLE, "reason": issue_records.verdict_reason(rec) or "esito del record",
                     "written": bool(blocks.get(label, "").strip())}
        elif records is not None and verdict == issue_records.CLIENT_ARGUMENT and blocks.get(label, "").strip():
            entry = {"bucket": BUCKET_WRITTEN, "reason": f"argomento del cliente: la controparte vi si fonda "
                     f"({rec.get('relied_by') or ''}), ma {issue_records.verdict_reason(rec)}"}
        elif records is None and label in na:
            entry = {"bucket": BUCKET_NOT_APPLICABLE, "reason": "la glossa dichiara la norma non applicabile"}
        elif blocks.get(label, "").strip():
            entry = {"bucket": BUCKET_WRITTEN, "reason": ""}
        else:
            where = ("elenco «non trattate»" if label in nt else "solo intestazione e righe di stato" if label in blocks
                     else "assente dal §2")
            if label not in asked:
                reason = REASON_UNEARNED if records is None else REASON_UNSUPPORTED
            elif removals:
                reason = f"rimosso da {removals[0]['step']}" + (f": {removals[0]['reason']}"
                                                                if removals[0].get("reason") and
                                                                removals[0]["reason"] != removals[0]["step"] else "")
            elif ledger is not None and not ledger.written(label):
                reason = REASON_NOT_WRITTEN
            else:
                reason = REASON_LOST
            entry = {"bucket": BUCKET_NOT_TREATED, "reason": reason, "where": where}
        entry["removed_sentences"] = len(removals)
        out[label] = entry
    for ref in cap_dropped:
        label = citations.label(ref)
        out.setdefault(label, {"bucket": BUCKET_CAP, "reason": f"limite di {cap} articoli, ordinati per grado "
                               "e sostegno degli elementi", "removed_sentences": 0})
    return out


def record_answer(state: Dict[str, Any], buckets: Dict[str, Dict[str, Any]], ledger, unaccounted: Sequence[str],
                  numbers: Sequence[int]) -> None:
    """v60f: each article's bucket and removals into its record (record["answer"]), the ledger into the state; logged.
    An article lost with no recorded removal, or a sentence missing with none, is logged as an invariant breach."""
    records = state.setdefault("records", {})
    for label, entry in buckets.items():
        rec = records.setdefault(label, {"article": label, "rubrica": "", "topic": "", "grade": None, "issue": "",
                                         "kept": [], "dropped": None, "requisites": [], "linked": "", "answer": {}})
        rec["answer"] = {**entry, "version": state.get("version"), "topics": list(numbers),
                         "removals": [{k: e[k] for k in ("step", "sentence")} for e in ledger.removals(label)][:5]}
    log = ledger.as_log()
    unreasoned = ledger.unreasoned()
    state["ledger"] = {"topics": list(numbers), "steps": log["steps"], "defer": log["defer"],
                       "removed_by_step": log["removed_by_step"], "proposed_by_step": log["proposed_by_step"],
                       "removed_by_reason": log["removed_by_reason"], "entries": log["entries"][:300],
                       "unaccounted": list(unaccounted), "unreasoned": unreasoned[:20]}
    _log("answer_buckets", {label: [e["bucket"], e.get("reason") or ""] for label, e in buckets.items()})
    _log("answer_ledger", {"defer": log["defer"], "removed_by_step": log["removed_by_step"],
                           "proposed_by_step": log["proposed_by_step"], "removed_by_reason": log["removed_by_reason"],
                           "entries": len(log["entries"]), "unaccounted": list(unaccounted)[:10],
                           "unreasoned": len(unreasoned),
                           "lost": [label for label, e in buckets.items() if e.get("reason") == REASON_LOST]})


def case_text(state: Dict[str, Any]) -> str:
    """The case as the writer reads it: the message, then the client's precisazioni given in the rounds."""
    from . import defensive_generation as dg
    case = dg._case_text(state.get("text") or "", state.get("request") or "")
    if state.get("additions"):
        case += "\n\nPRECISAZIONI DEL CLIENTE (fornite dopo il caso):\n" + "\n".join(f"- {a}" for a in state["additions"])
    return case


def _works(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import fact_signals
    return [w for w in facts.get("works_or_signs") or [] if not re.search(fact_signals._CLOSURE_USE_RE, _low(w.get("what")))]


def _split_entry(facts: Dict[str, Any]) -> Tuple[Optional[int], Dict[str, Any]]:
    """(index, entry) of the property history's owner whose land was split (fact_signals._the_split), else its first
    owner; (None, {}) without a history."""
    from . import fact_signals
    history = facts.get("property_history") or []
    owner = _low(fact_signals._the_split(facts).get("owner"))
    i = next((k for k, h in enumerate(history) if owner and _low(h.get("owner")) == owner), None)
    if i is None:
        i = next((k for k, h in enumerate(history) if h.get("owner")), None)
    return (i, history[i]) if i is not None else (None, {})


_SEPARATION_WORDS = r"divis|divid|separa|frazion|vend|alien|ced[eu]t|don|succe|eredit|lasci"
_EXISTED_WORDS = r"già|esistev|preesist|c['’]er|present|tracciat"
_YEAR_RE = r"\b(1[5-9]\d\d|20\d\d)\b"


def _case_sentences(case_text: str) -> List[str]:
    return [x for x in re.split(r"(?<=[.;!?])\s+|\n+", case_text or "") if x.strip()]


def stated_in_case(name: str, facts: Dict[str, Any], case_text: str) -> bool:
    """Whether the case text itself states the fact a 1062 question asks (a value deduced from the owners' sequence, or
    filled in by the extraction from other words, never counts): work_at_separation -- a sentence naming a work (or an
    opera) with words of existing and of the separation; separation_act -- a sentence naming the split owner with an act
    of separation and a year."""
    sentences = _case_sentences(case_text)
    if name == "work_at_separation":
        if any(w.get("before_separation_stated") for w in _works(facts)):        # answered in a round
            return True
        works = [w for w in _works(facts) if w.get("what")]
        stems = {x for w in works for x in _stems(w["what"])} | {"opera", "strada", "sentie", "passag"}
        return any(_stems(x) & stems and re.search(_EXISTED_WORDS, x, re.IGNORECASE)
                   and re.search(_SEPARATION_WORDS, x, re.IGNORECASE) for x in sentences)
    if name == "separation_act":
        if _split_entry(facts)[1].get("ended_by_stated"):
            return True
        owner = str(_split_entry(facts)[1].get("owner") or "")
        return bool(owner) and any(re.search(rf"\b{re.escape(owner)}\b", x) and re.search(_SEPARATION_WORDS, x, re.IGNORECASE)
                                   and re.search(_YEAR_RE, x) for x in sentences)
    return True


_TEXT_STATED = ("work_at_separation", "separation_act")      # provato only when the case text states it


def unstated_blanked(facts: Dict[str, Any], case_text: str) -> Tuple[Dict[str, Any], List[str]]:
    """(a copy of facts with the _TEXT_STATED fields the extraction filled but the case text does not state left blank,
    the facts so blanked): the works' before_separation, the split owner's ended_by."""
    from . import fact_signals
    out, names = copy.deepcopy(facts or {}), []
    if not stated_in_case("work_at_separation", facts, case_text):
        for w in _works(out):
            if fact_signals._yes(w.get("before_separation")):
                w["before_separation"] = ""
                names.append("work_at_separation")
    if not stated_in_case("separation_act", facts, case_text):
        i, entry = _split_entry(out)
        if entry and _low(entry.get("ended_by")) in fact_signals._SEPARATING:
            out["property_history"][i]["ended_by"] = ""
            names.append("separation_act")
    return out, list(dict.fromkeys(names))


def mark_unstated(analysis: Dict[str, Any]) -> List[str]:
    """v55: a fired fact rule that does not fire once the fields the case text does not state are blank (unstated_blanked)
    rests on the extraction, not on the case: it gets "unstated" (the question families of those fields) and
    "unstated_conditions" (its conditions that fail without them). It is then a rule to verify -- topic_step's
    institutions, the topic line, §2's statuses, the conclusions (fact_signals.conclusions_block leaves it out; the
    answer's material lists it among CONCLUSIONS_TO_VERIFY) -- never a fixed conclusion; the question for the field is
    asked. Marked again on every recompute (an answer states the field). The ids marked."""
    from . import fact_signals
    signals = _signals(analysis)
    fired, facts = signals.get("fired") or [], signals.get("facts")
    for rule in fired:
        rule.pop("unstated", None)
        rule.pop("unstated_conditions", None)
    if not fired or not facts:
        return []
    blanked, names = unstated_blanked(facts, str(analysis.get(CASE_KEY) or ""))
    if not names:
        return []
    terms, areas = signals.get("terms") or [], _areas(analysis)
    still = {r["id"] for r in fact_signals.fire_rules(blanked, terms, areas=areas)}
    explained = {r["id"]: r for r in fact_signals.explain_rules(blanked, terms, areas=areas)}
    marked = []
    for rule in fired:
        if rule["id"] in still:
            continue
        rule["unstated"] = list(dict.fromkeys(_FAMILY[n] for n in names))
        rule["unstated_conditions"] = [c["text"] for c in (explained.get(rule["id"]) or {}).get("conditions") or []
                                       if not c["matched"]]
        marked.append(rule["id"])
    if marked:
        _log("unstated_rules", {"rules": marked, "fields": names})
    return marked


def _defence(facts: Dict[str, Any]) -> Dict[str, Any]:
    """The defence's answers, every facts["defence"] item merged (each answer may add its own)."""
    out: Dict[str, Any] = {}
    for item in facts.get("defence") or []:
        if isinstance(item, dict):
            out.update({k: v for k, v in item.items() if str(v or "").strip()})
    return out


def _fact_false(name: str, facts: Dict[str, Any], signals: Dict[str, Any]) -> bool:
    """The fact a requisite names is known not to hold (a field saying no, a term known not run)."""
    from . import fact_signals
    works = _works(facts)
    if name == "work_visible":
        return bool(works) and all(_low(w.get("visible")) in ("no", "false") for w in works)
    if name == "work_at_separation":
        return bool(works) and all(_low(w.get("before_separation")) in ("no", "false") for w in works)
    if name == "landlocked":
        access = facts.get("access") or []
        return bool(access) and all(_low(a.get("landlocked")) in ("no", "false") for a in access)
    if name == "possession_years":
        return any(str(t.get("id") or "").startswith("usucapione") and t.get("status") == "NON DECORSO"
                   for t in signals.get("terms") or [])
    if name == "possession_peaceful":
        return any(re.search(r"violent|clandestin", _low(p.get("how"))) for p in facts.get("possession") or [])
    if name in _DEFENCE:
        return _low(_defence(facts).get(_DEFENCE[name][0])) in ("no", "false")
    return False


def fact_state(name: str, facts: Dict[str, Any], signals: Dict[str, Any], case_text: str = "") -> str:
    """PROVATO, NON_RISULTA or DA_PROVARE for the fact a requisite names, from the fact fields (and, for _TEXT_STATED,
    only when the case text states it)."""
    if name in _TEXT_STATED and not stated_in_case(name, facts, case_text):
        return DA_PROVARE
    if _fact_holds(name, facts, signals):
        return PROVATO
    return NON_RISULTA if _fact_false(name, facts, signals) else DA_PROVARE


def _fact_holds(name: str, facts: Dict[str, Any], signals: Dict[str, Any]) -> bool:
    """Whether the fact a requisite names holds on the extracted facts and the computed terms (never on the model)."""
    from . import fact_signals
    terms = signals.get("terms") or []
    possession = facts.get("possession") or []
    if name == "work_visible":
        return any(fact_signals._yes(w.get("visible")) for w in _works(facts))
    if name == "work_at_separation":
        return any(fact_signals._yes(w.get("before_separation")) for w in _works(facts))
    if name == "common_owner":
        return bool(fact_signals._p_common_owner(facts, terms, {}))
    if name == "separation_act":            # stated for the owner whose land was split, never deduced from the sequence
        entry = _split_entry(facts)[1]
        return bool(entry) and _low(entry.get("ended_by")) in fact_signals._SEPARATING and \
            entry.get("ended_by_how") != fact_signals.SEQUENCE_DEDUCED
    if name == "landlocked":
        return bool(fact_signals._p_landlocked(facts, terms, {}))
    if name == "access_insufficient":
        return any(re.search(r"insufficient|inadatt|disagevol", _low(a.get("how_reached"))) for a in facts.get("access") or [])
    if name == "possession_years":
        return any(str(t.get("id") or "").startswith("usucapione") and t.get("status") == "DECORSO" for t in terms)
    if name == "possession_peaceful":
        return bool(possession) and all(_low(p.get("how")) and not re.search(r"violent|clandestin", _low(p.get("how")))
                                        for p in possession)
    if name == "title_from_non_owner":
        return bool(fact_signals._title_from_non_owner(facts))
    if name in _DEFENCE:                  # v56: the client's answer (art. 52 co. 2 c.p.)
        return fact_signals._yes(_defence(facts).get(_DEFENCE[name][0]))
    if name in ("elusive_act_date", "judgment_date"):          # v57: a dated event of its kind
        pattern = fact_signals._REISSUED if name == "elusive_act_date" else fact_signals._JUDGMENT
        return any(not _blank(e.get("date")) and fact_signals.parse_date(str(e.get("date")))
                   and re.search(pattern, _low(e.get("what"))) for e in facts.get("events") or [])
    if name in ("fact_date", "act_notice_date", "measure_date"):     # v55: a dated event of its kind
        if name == "act_notice_date" and any(t.get("id") in _TAR_TERMS and t.get("status") in OPEN_TERM_STATUS
                                             for t in terms):
            return False
        pattern = {"fact_date": fact_signals._OFFENCE + "|" + fact_signals._DAMAGE, "act_notice_date": fact_signals._ACT,
                   "measure_date": _MEASURE_RE}[name]
        return any(not _blank(e.get("date")) and fact_signals.parse_date(str(e.get("date")))
                   and re.search(pattern, _low(e.get("what"))) for e in facts.get("events") or [])
    return False


def requisite_status(requisite: str, analysis: Dict[str, Any]) -> str:
    """The requisite's status. v60g (d): while an answer is written, the record's (issue_records.recorded_status: the
    facts' settled with the case's sentences) -- one status source for the status lines, the writer and the checks;
    else, and for a requisite no record holds, the facts' (facts_status)."""
    from . import issue_records
    recorded = issue_records.recorded_status(requisite)
    return recorded if recorded else facts_status(requisite, analysis)


def shown_status(requisite: str, analysis: Dict[str, Any]) -> str:
    """The status a §2 line shows: requisite_status; v60k (single shot, issue_records.points_from active), a «da provare»
    whose missing fact an open question asks reads «da verificare: il caso non dice …» (C.OPEN_POINT); v60l, one whose
    open matter is a legal characterisation, «da verificare» (C.QUALIFIED_STATUS), no question."""
    from . import issue_records
    status = requisite_status(requisite, analysis)
    if status == DA_PROVARE:
        point = issue_records.recorded_point(requisite)
        if point:
            return C.fill(C.OPEN_POINT, fact=point) or status
        if issue_records.recorded_qualified(requisite):
            return C.QUALIFIED_STATUS
    return status


def facts_status(requisite: str, analysis: Dict[str, Any]) -> str:
    """The requisite's status from the facts the requisite's words name (fact_state, each): NON_RISULTA when one is known
    not to hold, PROVATO when every one holds, else DA_PROVARE -- from the extracted facts, the computed terms and the
    case text only, never from the model."""
    facts, signals = _facts(analysis), _signals(analysis)
    named = list(dict.fromkeys(name for pattern, name in _REQUISITE_FACTS if re.search(pattern, _low(requisite))))
    if not named or not facts:
        return DA_PROVARE
    states = [fact_state(n, facts, signals, str((analysis or {}).get(CASE_KEY) or "")) for n in named]
    return NON_RISULTA if NON_RISULTA in states else PROVATO if all(x == PROVATO for x in states) else DA_PROVARE


def excluding_facts(requisite: str, analysis: Dict[str, Any]) -> List[str]:
    """v60m: the facts the requisite's words name that the extracted facts say do not hold (fact_state «non risulta»)."""
    facts, signals = _facts(analysis), _signals(analysis)
    if not facts:
        return []
    named = list(dict.fromkeys(name for pattern, name in _REQUISITE_FACTS if re.search(pattern, _low(requisite))))
    case = str((analysis or {}).get(CASE_KEY) or "")
    return [n for n in named if fact_state(n, facts, signals, case) == NON_RISULTA]


_REAL_ACTION_RE = re.compile(r"servit|confessori|negatori|rivendic|passagg|usucapi|propriet|possess", re.IGNORECASE)


# v58 (v57-l3: h3's servitù objections in a condominium water-damage case): each objection of the copy, the chosen
# topics' sources (their rule, regime or term: topic_step's "source") it belongs to; no such topic, no objection
OBJECTION_SOURCES = {
    "tolleranza": ("destinazione_padre_famiglia", "usucapione_servitu_apparente", "usucapione_ordinaria", "possesso_vizioso",
                   "possessoria_preclusa", "possessoria_in_termine", "ostruzione_in_corso", "fondo_intercluso",
                   "azione_reale_immobiliare", "usucapione", "passaggio_coattivo", "non_uso_servitu"),
    "ritardo": ("destinazione_padre_famiglia", "usucapione_servitu_apparente", "possessoria_preclusa",
                "possessoria_in_termine", "ostruzione_in_corso", "azione_reale_immobiliare", "non_uso_servitu",
                "fondo_intercluso", "passaggio_coattivo"),
    "cortili_giardini": ("fondo_intercluso", "passaggio_coattivo"),
}
# the questions whose objection a topic of these sources raises (OBJECTIONS_BY_QUESTION)
QUESTION_OBJECTION_SOURCES = {"opera_separazione": ("destinazione_padre_famiglia",),
                              "possesso_inizio": ("usucapione_ordinaria", "usucapione_abbreviata", "usucapione_servitu_apparente",
                                                  "usucapione")}


def _topic_sources(topics: Sequence[Dict[str, Any]]) -> set:
    """The rule, regime, term and table ids of the chosen topics and of the topics merged into them."""
    out = set()
    for t in topics:
        for src in [t.get("source")] + list(t.get("merged_sources") or []):
            m = re.match(r"(?:regola(?: da verificare)?|regime|termine|tabella)\s+(\S+)", str(src or ""))
            if m:
                out.add(m.group(1))
    return out


def objections(state: Dict[str, Any], topics: Sequence[Dict[str, Any]], allowed: Sequence[Tuple[str, str]]) -> List[str]:
    """At most MAX_OBJECTIONS objection titles, each the copy's (one with no template is not raised), from the chosen
    topics only (v58): the open questions' (OBJECTIONS_BY_QUESTION) when a topic of their sources is chosen
    (QUESTION_OBJECTION_SOURCES); then tolleranza, ritardo and cortili e giardini, each when a chosen topic's source
    is one of its (OBJECTION_SOURCES). None: no objections section (never another topic's or case's)."""
    sources = _topic_sources(topics)
    out: List[Optional[str]] = []
    for q in state.get("questions") or []:
        if set(QUESTION_OBJECTION_SOURCES.get(q.get("family"), ())) & sources:
            out.append(C.fill(C.OBJECTIONS_BY_QUESTION.get(q.get("family"))))
    for key in ("tolleranza", "ritardo", "cortili_giardini"):
        if set(OBJECTION_SOURCES[key]) & sources:
            out.append(C.fill(C.OBJECTIONS.get(key)))
    return list(dict.fromkeys(o for o in out if o))[:MAX_OBJECTIONS]


_REPLY_MARK_RE = re.compile(r"(?m)^\s*\[(\d{1,2})\]\s*")


def _marked(text: str, count: int) -> Optional[Dict[int, str]]:
    """{N: the writer's text after "[N]"}; with no mark, the paragraphs one per item when they match in number; None
    otherwise."""
    marks = list(_REPLY_MARK_RE.finditer(text or ""))
    if marks:
        return {int(m.group(1)): text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))].strip()
                for i, m in enumerate(marks)}
    paragraphs = [x.strip() for x in re.split(r"\n\s*\n", text or "") if x.strip()]
    return {i: x for i, x in enumerate(paragraphs, 1)} if paragraphs and len(paragraphs) == count else None


def section_refs(plan: Dict[str, Any], rows: Sequence[Dict[str, Any]], refs: Sequence[Tuple[str, str]]) -> List[tuple]:
    """v56: §2's articles, one block each, in the writer's numbering: the topic's articles with text (_rule_refs), then
    every other article the plan names among the topic's (a heading of its own even with no text read -- v55-p1: the
    writer's 52 and 56 c.p. under art. 42's heading)."""
    from .plan_then_write import _plan_refs
    own = _rule_refs(rows, refs)
    topic = {_key(r) for r in refs}
    seen = {_key(r) for r in own}
    out = list(own)
    for ref in _plan_refs(plan) if (plan or {}).get("questioni") else []:
        ref = tuple(ref)
        if len(ref) == 2 and _key(ref) in topic and _key(ref) not in seen:
            seen.add(_key(ref))
            out.append(ref)
    return out


_ART_RE = re.compile(r"\bart(?:t)?\.\s*(\d+(?:-[a-z]+)?)\s+([a-z.]+(?:\s?[a-z.]+)?)", re.IGNORECASE)


def earned_refs(topics: Sequence[Dict[str, Any]], analysis: Dict[str, Any], case: str,
                planned: Sequence[tuple]) -> List[tuple]:
    """v57 (B: v55-all's 37 misused, all glossed §2 blocks): the planned articles that earned an application to the
    facts -- a chosen topic's matched article(s) (its anchor, a table's or a regime's own), an article a fired rule rests
    on (its requires, its conclusion's), an article the user's text names -- in plan order."""
    from . import citations
    keys = set()
    documents = ref_documents(planned)          # v60e: a code named with spaces read too
    for t in topics:
        keys |= {_key(_parse_label(a)) for a in [t.get("anchor") or ""] + list(t.get("matched") or []) if a}
    signals = _signals(analysis)
    for rule in signals.get("fired") or []:
        keys |= {_key(tuple(r)) for r in rule.get("requires") or [] if len(r) == 2}
        keys |= {_key(r) for r in citations.refs_in(str(rule.get("conclusion") or ""), documents)}
    # v58 (v57-l3: 1122-ter's «non si applica» paragraph): never a rule institution's resolved articles -- retrieval
    # resolved "uso delle parti comuni" to the videosurveillance article -- only what the rule itself names
    keys |= {_key(r) for r in citations.refs_in(case or "", documents)}
    return [r for r in planned if _key(r) in keys]


def record_mode(state: Dict[str, Any]) -> bool:
    """v60g: the answer reads the per-article records (case-first: state["records"]) -- the writer applies them (d),
    one check against them removes (e)."""
    return bool((state or {}).get("records"))


# v60h (6): a sanction article never gets a block -- its rubrica opens with «Sanzioni», or (outside the criminal codes,
# whose offences carry their own pena) its text is penalties only, each citing the article it sanctions. It is one line
# under the planned obligation article it cites (SANCTION_LINE); none planned: the «non trattate» line.
_SANCTION_RUBRICA_RE = re.compile(r"^\W*sanzion", re.IGNORECASE)
_PENALTY_RE = re.compile(r"\b(?:(?:è|sono) punit[oiea]|si applica(?:no)? (?:la|le) sanzion|sanzion\w* amministrativ|"
                         r"sanzion\w* pecuniari|(?:è|sono) soggett\w* alla sanzion|con l['’]arresto|con l['’]ammenda|"
                         r"con la multa|con la reclusione|si applica la pena|(?:è|sono) punibil)", re.IGNORECASE)
_CITED_RE = re.compile(r"\b(?:articol[oi]|artt?\.)\s*((?:\d+(?:-[a-z]+)?(?:\s*,\s*|\s+e\s+|\s+o\s+)?)+)", re.IGNORECASE)
# the obligation a penalty sanctions -- «per la violazione dell'articolo 18», «che viola l'articolo 21», «inosservanza»
# (an offence of another code, «Fuori dai casi previsti dall'art. 2622 … sono puniti», sanctions no obligation)
_VIOLATION_RE = re.compile(r"\bviolazion\w*|\bviola(?:no)?\b|\binosservanz\w*|\bnon osserva|\bnon ottempera|"
                           r"\bcontravvien\w*|\bin difformità", re.IGNORECASE)
PENALTY_SHARE = 0.8


def _row_of(ref: Sequence[str], rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return next((r for r in rows or [] if r.get("_article") and _key(r["_article"]) == _key(ref)), {})


def is_sanction(row: Dict[str, Any]) -> bool:
    """v60h (6): a sanction article -- its rubrica opens with «Sanzioni», or, outside c.p. / c.p.p., at least
    PENALTY_SHARE of its sentences state a penalty, each of them cites an article and one names the violation."""
    from . import rule_quote
    s = row.get("s") or {}
    if _SANCTION_RUBRICA_RE.match(rule_quote.clean_rubrica(str(s.get("titolo_articolo") or ""))):
        return True
    ref = row.get("_article")
    if not ref or _key(ref)[1] in ("c.p.", "c.p.p."):
        return False
    text = rule_quote.clean_text(str(s.get("plain_text") or ""))
    sentences = [x for x in re.split(r"(?<=[.;])\s+", text) if len(x.split()) >= 4]
    penal = [x for x in sentences if _PENALTY_RE.search(x)]
    return bool(sentences) and len(penal) >= PENALTY_SHARE * len(sentences) and all(_CITED_RE.search(x) for x in penal) \
        and any(_VIOLATION_RE.search(x) for x in penal)


def sanctioned(row: Dict[str, Any]) -> List[str]:
    """The article numbers a sanction article's text cites (its own aside), in order."""
    from . import rule_quote
    text = rule_quote.clean_text(str((row.get("s") or {}).get("plain_text") or ""))
    own = str((row.get("_article") or [""])[0])
    out: List[str] = []
    for m in _CITED_RE.finditer(text):
        for n in re.findall(r"\d+(?:-[a-z]+)?", m.group(1)):
            if n != own and n not in out:
                out.append(n)
    return out


def sanction_map(refs: Sequence[tuple], rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Optional[tuple]]:
    """{sanction key: the planned obligation article it sanctions (the first it cites, of its code, planned and no
    sanction itself), or None} for the planned sanction articles."""
    sanctions = {_key(r): _row_of(r, rows) for r in refs if is_sanction(_row_of(r, rows))}
    out: Dict[Tuple[str, str], Optional[tuple]] = {}
    for key, row in sanctions.items():
        planned = {_key(r)[0]: r for r in refs if _key(r)[1] == key[1] and _key(r) not in sanctions}
        out[key] = next((planned[n] for n in sanctioned(row) if n in planned), None)
    return out


def glossed_refs(state: Dict[str, Any], topics: Sequence[Dict[str, Any]], analysis: Dict[str, Any], case: str,
                 planned: Sequence[tuple], rows: Sequence[Dict[str, Any]] = ()) -> List[tuple]:
    """The planned articles the writer applies, in plan order: those that earned an application (earned_refs); v60g
    (d), with records, also every one whose record has a requisite proved or a case sentence for it
    (issue_records.support) -- the record, not the topic's anchor alone, says what is argued. v60h: never a «non
    applicabile» article (5) nor, rows given, a sanction article (6: a line under its obligation's block). v60i (1): with
    records, exactly the articles a §2 block is due to (issue_records.block_due: «applicabile», «argomento del
    cliente», or «da provare» with a sentence of the case for it or, v60j, a missing fact an open round-1 question
    asks); an article with no record, as earned."""
    from . import issue_records
    earned = {_key(r) for r in earned_refs(topics, analysis, case, planned)}
    records = (state or {}).get("records") or {}
    if records:
        by_id = {s["id"]: s for s in (state or {}).get("sentences") or [] if s.get("id")}
        asked = open_questions(state)
        due = {_key(r) for r in planned if records.get(issue_records._label(r))
               and issue_records.block_due(records[issue_records._label(r)], by_id, asked)}
        earned = {k for k in earned if not records.get(_label(k))} | due
    if rows:
        earned -= set(sanction_map(planned, rows))
    chosen = [r for r in planned if _key(r) in earned]
    if records:                 # v69: at most BODY_BLOCKS_MAX blocks, the strongest first (block_rank)
        chosen = sorted(chosen, key=lambda r: block_rank(_label(_key(r)), records.get(_label(_key(r))) or {},
                                                         str((state or {}).get("main_anchor") or "")))
        if len(chosen) > BODY_BLOCKS_MAX:
            _log("body_blocks_cap", {"kept": [_label(_key(r)) for r in chosen[:BODY_BLOCKS_MAX]],
                                     "out": [_label(_key(r)) for r in chosen[BODY_BLOCKS_MAX:]]})
        chosen = chosen[:BODY_BLOCKS_MAX]
    return chosen


# v69: the norms section's cap -- blocks, not topics: at most seven, in this order -- the main line's anchor, the
# «applicabile» ones, the «da provare» with an element proven, the user's named ones, the rest; the others are rows of
# the article citations (LINE_REASON_CAPPED)
BODY_BLOCKS_MAX = 7


def block_rank(label: str, rec: Dict[str, Any], main: str = "") -> int:
    """v69: a §2 block's place (lower first): 0 the main anchor, 1 «applicabile», 2 «da provare» with an element
    proven, 3 named by the user, 4 the rest."""
    from . import issue_records
    if label and label == main:
        return 0
    verdict = rec.get("verdict") or (issue_records.verdict(rec) if rec else "")
    if verdict == issue_records.APPLICABLE:
        return 1
    if verdict == issue_records.TO_PROVE and issue_records.proven(rec):
        return 2
    if rec.get("named_due"):
        return 3
    return 4


def norm_blocks(rules: List[Dict[str, Any]], analysis: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                refs: Optional[Sequence[tuple]] = None, rubriche: Optional[Dict[Tuple[str, str], str]] = None,
                brief: Optional[set] = None, matched: Optional[set] = None) -> List[str]:
    """Per article of the topic, in order (refs: section_refs; default, the rules'): its heading (NORM_HEADING, with its
    rubrica when read), then each selected comma's status lines -- each requisite with its status (REQUISITE_LINE), or
    a comma with no requisite with the comma's own (COMMA_LINE) -- from the fact fields (requisite_status). An article
    with no text read: its heading only. v60 (v59-p3: 585 c.p., the lesioni table's, «non trattate»): a matched article
    (matched: keys -- a chosen topic's anchor, a table's own) with text and no line gets its first selected comma's."""
    from . import article_text, plan_then_write as ptw, rule_quote
    out = []
    brief = brief or set()          # v57: articles that earned no application (earned_refs): no requisite lines
    by_key = {_key(r["ref"]): r for r in rules}
    for ref in refs if refs is not None else [r["ref"] for r in rules]:
        rule = by_key.get(_key(ref)) or {"ref": tuple(ref), "commi": []}
        number, code = str(rule["ref"][0]), ptw._code_key(rule["ref"][1])
        row = next((r for r in rows if r.get("_article") and _key(r["_article"]) == _key(rule["ref"])), {})
        rubrica = str(article_text.heading(row.get("s")) or "") if row else ""
        rubrica = rule_quote.clean_rubrica(rubrica or (rubriche or {}).get(_key(ref)) or "").rstrip(" .")
        lines = [C.fill(C.NORM_HEADING_RUBRICA, number=number, code=code, rubrica=rubrica)
                 or C.fill(C.NORM_HEADING, number=number, code=code)]
        chosen = [(k, t) for k, t in rule.get("commi") or [] if k in (rule.get("selected") or [])] or rule.get("commi") or []
        if rule.get("how") in ("all", "none") and chosen:
            # v57 (v56-p1 589 c.p.: the road-traffic aggravanti): no comma is the role's -- the first, and those naming a
            # fact the case's questions read (1061 co. 2's visible works)
            chosen = chosen[:1] + [(k, t) for k, t in chosen[1:] if _names_in(t)]
        for k, comma in chosen:
            reqs = (rule.get("requisites") or {}).get(k) or [] if _key(rule["ref"]) not in brief else []
            label = C.fill(C.COMMA_LABEL, k=k) if k else C.COMMA_LABEL_ONLY
            if reqs:
                lines += [C.fill(C.REQUISITE_LINE, comma=label, requisite=r, status=shown_status(r, analysis))
                          for r in reqs]
            elif _names_in(comma) or k in (rule.get("referring") or []):
                # v57: a comma line only where the comma names a fact (never «testo: da provare»); v59 (v58-h7 321): or
                # where it extends other articles' penalties -- its line, never a penalty as a requisite
                lines.append(C.fill(C.COMMA_LINE, comma=label, status=shown_status(comma, analysis)))
        if len(lines) == 1 and chosen and _key(rule["ref"]) in (matched or set()):
            k, comma = chosen[0]
            lines.append(C.fill(C.COMMA_LINE, comma=C.fill(C.COMMA_LABEL, k=k) if k else C.COMMA_LABEL_ONLY,
                                status=shown_status(comma, analysis)))
        out.append("\n".join(x for x in lines if x))
    return out


_QUOTE_RE = re.compile(r"«([^»]{20,})»")
_COMMA_LEAD_RE = re.compile(r"^\s*(?:«\s*co\.\s*(\d+)[^»]{0,12}»|\(co\.\s*(\d+)\))\s*[—–-]?\s*")


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-zà-ü0-9]+", str(text or "").lower()))


def _paragraphs(text: str) -> List[Tuple[Optional[int], str]]:
    """The writer's §2 as [(its "[N]" mark -- a paragraph after a marked one, in the same mark, carries it too --,
    paragraph)]."""
    out: List[Tuple[Optional[int], str]] = []
    marks = list(_REPLY_MARK_RE.finditer(text or ""))
    pieces = [(None, (text or "")[:marks[0].start()] if marks else (text or ""))]
    pieces += [(int(m.group(1)), text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))])
               for i, m in enumerate(marks)]
    for mark, body in pieces:
        out += [(mark, x.strip()) for x in re.split(r"\n\s*\n", body or "") if x.strip()]
    return out


def ref_documents(refs: Sequence[tuple], rows: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """v60e: the documents the topic's articles belong to, by name (the codes that are no sigla, the rows' documents):
    what citations reads a «art. N <name>» against."""
    from . import citations
    names = [citations.code_key(r[1]) for r in refs if len(r) == 2]
    names += [str((r.get("d") or {}).get("name") or "") for r in rows or []]
    out, seen = [], set()
    for name in names:
        if name and name not in seen and not re.match(r"^c\.\s?[cpd]", name):
            seen.add(name)
            out.append({"id": name, "name": name, "aliases": []})
    return out


def _paragraph_article(paragraph: str, mark: Optional[int], refs: Sequence[tuple],
                       commi: Dict[int, List[str]], documents: Optional[Sequence[Dict[str, Any]]] = None) -> Optional[int]:
    """The block (1-based) a paragraph belongs to: the block whose own comma it quotes («…», v58: first); else its mark's
    article when it cites it; else the first block article it cites; v57 (v56-p1: "Ai sensi del comma 2, …" under art. 42): else the
    block whose comma holds RULE_QUOTE's share (rule_quote.SHARE) of one of its sentences' content words, the most; else
    its mark; None when nothing says."""
    from . import citations, rule_quote
    index = {_key(r): i for i, r in enumerate(refs, 1)}
    documents = documents if documents is not None else ref_documents(refs)
    # v58 (v57-h7: 320's comma, quoted, under 318 because it cites 318 and 319): the article whose own comma holds the
    # quotation first; the cited numbers only then
    for quote in _QUOTE_RE.findall(paragraph):
        q = _plain(quote)
        hits = [i for i, texts in commi.items() if q and any(q in _plain(t) for t in texts)]
        if hits:
            return mark if mark in hits else hits[0]
    # v60e: every citation form, a code named with spaces too (citations)
    cited = list(dict.fromkeys(index[_key(r)] for r in citations.refs_in(paragraph, documents) if _key(r) in index))
    if mark in cited:
        return mark
    if cited:
        return cited[0]
    sentences = [x for x in re.split(r"(?<=[.;:!?])\s+", paragraph) if len(x.split()) >= 5]
    best = max(((rule_quote.share(x, t), i) for x in sentences for i, texts in commi.items() for t in texts),
               default=(0.0, None))
    if best[1] is not None and best[0] >= rule_quote.SHARE:
        return best[1]
    return mark if mark and 1 <= mark <= len(refs) else None


def assemble_norms(text: str, rules: List[Dict[str, Any]], analysis: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                   log: List[Dict[str, Any]], refs: Optional[Sequence[tuple]] = None,
                   rubriche: Optional[Dict[Tuple[str, str], str]] = None,
                   glossed: Optional[Sequence[tuple]] = None, matched: Optional[Sequence[tuple]] = None,
                   keep: bool = False, sanctions: Optional[Dict[Tuple[str, str], Optional[tuple]]] = None,
                   beyond: Sequence[tuple] = ()) -> str:
    """§2: one block per article (norm_blocks: heading and status lines, the code's, never the writer's), then the
    writer's paragraphs on it. v56: each paragraph goes to the article it cites, or whose comma it quotes, else to its
    "[N]" mark's (_paragraph_article) -- never to the previous heading because it follows it; a paragraph nothing places
    goes with the one before it, and before any placed one after the blocks (logged). No marks and as many paragraphs
    as articles, none citing: one per article, in order. v57 (B): glossed, the articles that earned an application
    (earned_refs), in the writer's numbering ("[N]" is the N-th of them); another article's block is its heading and
    comma line only, a paragraph placed on it is dropped (logged). v60: a matched article (a chosen topic's anchor, a
    table's own) the writer skips keeps its block with its comma line (norm_blocks), never «non trattate». keep (v60g e:
    the answer with records): no paragraph is dropped here -- one on an unearned or a textless article stays in its
    block, a comma no article holds stays where it is; the check run last (record_check) decides. sanctions (v60h 6:
    sanction_map): a sanction article has no block -- one line (SANCTION_LINE) under its obligation's block, a paragraph
    placed on it goes to that block; none planned, it is named in the «non trattate» line. beyond (v60k, single shot):
    the articles the cap left out, named in that line too (their reason, with the topic: record_lines)."""
    from . import rule_quote
    refs = list(refs) if refs is not None else [r["ref"] for r in rules]
    sanctions = sanctions or {}
    earned = {_key(r) for r in glossed} if glossed is not None else {_key(r) for r in refs}
    blocks = norm_blocks(rules, analysis, rows, refs, rubriche, {_key(r) for r in refs} - earned,
                         {_key(tuple(r)) for r in matched or []})
    if not blocks:
        return text
    by_key = {_key(r["ref"]): r for r in rules}
    commi = {i: [t for _, t in (by_key.get(_key(ref)) or {}).get("commi") or []] for i, ref in enumerate(refs, 1)}
    position = {_key(r): i for i, r in enumerate(refs, 1)}
    numbering = [position.get(_key(r)) for r in (glossed if glossed is not None else refs)]
    paragraphs = [((numbering[m - 1] if m and m <= len(numbering) else None), p) for m, p in _paragraphs(text)]
    placed: Dict[int, List[str]] = {}
    orphans: List[str] = []
    documents = ref_documents(refs, rows)
    where = [_paragraph_article(p, m, refs, commi, documents) for m, p in paragraphs]
    if not any(m for m, _ in paragraphs) and not any(where) and len(paragraphs) == len(blocks):
        where = list(range(1, len(blocks) + 1))
    last = None
    moved = []
    for (mark, paragraph), i in zip(paragraphs, where):
        i = i or last
        if i is None:
            orphans.append(paragraph)
            continue
        if mark and i != mark:
            moved.append({"mark": mark, "to": _label(refs[i - 1])})
        placed.setdefault(i, []).append(paragraph)
        last = i
    wrong: List[Dict[str, Any]] = []
    placed = commi_moved(placed, refs, by_key, wrong, keep=keep)
    placed = {i: v for i, v in placed.items() if v}
    unearned = {} if keep else {i: placed.pop(i) for i in list(placed) if _key(refs[i - 1]) not in earned}
    # v58 (v57-h5, l3, h7, p2: bare headings, 3 of the 5 misuses left): an article whose text was not read gets no
    # block -- its paragraphs dropped --, nor one whose block would be its heading alone; both are named in one closing
    # line (OTHER_NORMS_LINE)
    textless = {i for i, ref in enumerate(refs, 1) if not (by_key.get(_key(ref)) or {}).get("commi")}
    no_text = {} if keep else {i: placed.pop(i) for i in list(placed) if i in textless}
    under: Dict[int, List[str]] = {}            # v60h (6): the sanction lines, by their obligation's block
    sanction_at = {i for i, ref in enumerate(refs, 1) if _key(ref) in sanctions}
    lined: set = set()
    for i in sorted(sanction_at):
        ref = refs[i - 1]
        target = sanctions.get(_key(ref))
        j = position.get(_key(target)) if target else None
        if j and j not in sanction_at:
            row = _row_of(ref, rows)
            from . import article_text
            rubrica = rule_quote.clean_rubrica(str(article_text.heading(row.get("s")) or "") if row else ""
                                               or (rubriche or {}).get(_key(ref)) or "").rstrip(" .")
            line = (C.fill(C.SANCTION_LINE_RUBRICA, number=ref[0], code=_code_label(ref[1]), rubrica=rubrica)
                    or C.fill(C.SANCTION_LINE, number=ref[0], code=_code_label(ref[1])))
            under.setdefault(j, []).append(line)
            lined.add(i)
            if placed.get(i):
                placed.setdefault(j, []).extend(placed.pop(i))
        elif placed.get(i):
            orphans.extend(placed.pop(i))
    out, untreated = [], []
    for i, b in enumerate(blocks, 1):
        if i in sanction_at:
            if i not in lined:
                untreated.append(refs[i - 1])
            continue
        if under.get(i):
            b = b + "".join(f"\n{x}" for x in under[i] if x)
        if (i in textless and not placed.get(i)) or (len(b.split("\n")) == 1 and not placed.get(i)):
            untreated.append(refs[i - 1])
            continue
        out.append(b + "".join(f"\n\n{p}" for p in placed.get(i, [])))
    log.append({"norms": len(blocks), "applied": sorted(placed), "moved": moved, "unplaced": len(orphans), "commi": wrong,
                "sanctions": {_label(refs[i - 1]): (_label(sanctions[_key(refs[i - 1])])
                                                    if sanctions.get(_key(refs[i - 1])) else None) for i in sanction_at},
                "dropped_unearned": {_label(refs[i - 1]): len(v) for i, v in unearned.items()},
                "dropped_no_text": {_label(refs[i - 1]): len(v) for i, v in no_text.items()},
                "untreated": [_label(r) for r in untreated]})
    have = {_key(r) for r in list(refs) + list(untreated)}
    untreated += [r for r in beyond or () if _key(r) not in have]
    closing = C.fill(C.OTHER_NORMS_LINE, articles=C.OTHER_NORMS_JOIN.join(
        C.fill(C.OTHER_NORMS_ITEM, number=r[0], code=_code_label(r[1])) or _label(r) for r in untreated).rstrip(".")
    ) if untreated else ""
    return "\n\n".join(out + orphans + ([closing] if closing else []))


def commi_moved(placed: Dict[int, List[str]], refs: Sequence[tuple], by_key: Dict[Tuple[str, str], Dict[str, Any]],
                log: List[Dict[str, Any]], keep: bool = False) -> Dict[int, List[str]]:
    """v57 (I: v56-h10 «co. 4» of 31 c.p.a. under 21-septies, which has two commi): a paragraph opening on a comma
    («co. N») its block's article does not have goes to the article whose comma N holds RULE_QUOTE's share of its first
    sentence, else is dropped; placed: {block (1-based): [paragraph]}; v59: also a line opening on it inside a
    paragraph."""
    from . import rule_quote
    numbers = {i: [k for k, _ in (by_key.get(_key(ref)) or {}).get("commi") or []] for i, ref in enumerate(refs, 1)}
    out = {i: list(v) for i, v in placed.items()}
    for i in list(out):
        for paragraph in list(out[i]):
            if not numbers.get(i) or None in numbers[i]:
                continue
            lines = paragraph.split("\n")
            bad = [n for n, line in enumerate(lines) for m in [_COMMA_LEAD_RE.match(line)]
                   if m and int(m.group(1) or m.group(2)) not in numbers[i]]
            if not bad:
                continue
            first = bad[0]
            m = _COMMA_LEAD_RE.match(lines[first])
            k, body = int(m.group(1) or m.group(2)), "\n".join(lines[first:])[m.end():]
            holder = max(((rule_quote.share(body.split(".")[0], t), j) for j, ref in enumerate(refs, 1)
                          for kk, t in (by_key.get(_key(ref)) or {}).get("commi") or [] if kk == k), default=(0.0, None))
            moved = "\n".join(lines[first:])
            kept = "\n".join(lines[:first]).strip()
            if keep and not (holder[1] is not None and holder[0] >= rule_quote.SHARE):
                log.append({"from": _label(refs[i - 1]), "comma": k, "to": None, "kept": True})
                continue        # v60g: no article holds it -- it stays, the check decides
            at = out[i].index(paragraph)
            if kept:
                out[i][at] = kept
            else:
                out[i].remove(paragraph)
            if holder[1] is not None and holder[0] >= rule_quote.SHARE:
                out.setdefault(holder[1], []).append(moved)
            log.append({"from": _label(refs[i - 1]), "comma": k,
                        "to": _label(refs[holder[1] - 1]) if holder[1] and holder[0] >= rule_quote.SHARE else None})
    return out


def _code_label(code: str) -> str:
    from .plan_then_write import _code_key
    return _code_key(code)


def assemble_objections(text: str, titles: Sequence[str], log: List[Dict[str, Any]]) -> str:
    """The objections section: each objection's title from the copy (OBJECTION_TITLE), then the writer's reply to it
    ("[N]"); an objection with no reply is left out, and with no reply at all the section is empty (never a
    placeholder, never the writer's own wording of an objection)."""
    replies = _marked(text, len(titles)) or {}
    kept = [(t, replies.get(i)) for i, t in enumerate(titles, 1) if replies.get(i)]
    log.append({"objections": len(titles), "replied": len(kept)})
    return "\n\n".join(f"{C.fill(C.OBJECTION_TITLE, n=n, text=t)}\n\n{r}" for n, (t, r) in enumerate(kept, 1))


def _offences(topics: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """The chosen topics' matched articles that are delitti (rule_quote.offence: c.p. Libro II), each with its rubrica
    (cleaned), for render_computed's «Procedibilità e competenza»; 79.19.40.16 (item 3): never one posture.not_offence
    marks nor posture.circumstance (a circumstance: 625, 576, 577 c.p. …, by its rubrica or the method's table)."""
    from . import article_text, posture as posture_mod, rule_quote
    rubrica = {_key(r["_article"]): rule_quote.clean_rubrica(article_text.heading(r.get("s"))) for r in rows
               if r.get("_article")}
    out = []
    for t in topics:
        for a in [t.get("anchor") or ""] + list(t.get("matched") or []):
            ref = _parse_label(a) if a else None
            # 79.19.40.16 (item 3): a circumstance (or any c.p. article cp_offences marks as no offence) is never
            # listed as an offence
            if ref and rule_quote.offence(ref) and not posture_mod.circumstance(_label(ref), rubrica.get(_key(ref), "")) \
                    and (ref[0], rubrica.get(_key(ref), "")) not in out:
                out.append((ref[0], rubrica.get(_key(ref), "")))
    return out


def _matched_refs(topics: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """The chosen topics' anchors and matched articles."""
    return list(dict.fromkeys(_parse_label(a) for t in topics for a in [t.get("anchor") or ""]
                              + list(t.get("matched") or []) if a))


def _pool_rubriche(state: Dict[str, Any]) -> Dict[Tuple[str, str], str]:
    return {_key(r["_article"]): str(r.get("rubrica") or "") for r in state.get("pool") or [] if r.get("_article")}


def _fallback_plan(state: Dict[str, Any], analysis: Dict[str, Any], topics: Sequence[Dict[str, Any]],
                   refs: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """A plan with no model call when make_plan gives none: one issue per topic, its articles."""
    name = str(analysis.get("parte_assistita") or "").strip()
    return {"parte_assistita": name, "posizione": str(analysis.get("posizione") or ""), "obiettivo": "",
            "questione_centrale": topics[0]["title"] if topics else "", "risposte": [], "subordinate": [],
            "punti_deboli": [], "questioni": [{"titolo": t["title"],
                                              "norme": [r for r in _topic_refs(t, all_=True) if r in refs],   # v79.19.9 (A)
                                              "pronunce": [], "argomento": "", "obiezione": "", "replica": "",
                                              "ancore": []} for t in topics]}


def _rule_refs(rows: Sequence[Dict[str, Any]], refs: Sequence[Tuple[str, str]]) -> List[tuple]:
    """The topic's articles as the rows name them (their own code spelling), in the topic's order."""
    by_key = {_key(r["_article"]): r["_article"] for r in rows if r.get("_article")}
    return [tuple(by_key[_key(ref)]) for ref in refs if _key(ref) in by_key]


CONCLUSIONS_TO_VERIFY = "CONCLUSIONI DA VERIFICARE (dipendono da un fatto che il caso non dice)"
CONCLUSIONS_TO_VERIFY_RULE = ("Non sono accertate: riportale solo come condizionate al fatto indicato («se …»), mai come "
                              "punti fermi.")


def to_verify_block(analysis: Dict[str, Any]) -> str:
    """v55: the fired rules marked unstated (mark_unstated), each its conclusion with the conditions to verify."""
    lines = [f"- {r['conclusion']} Da verificare: {'; '.join(r.get('unstated_conditions') or []) or 'il fatto indicato'}."
             for r in _signals(analysis).get("fired") or [] if r.get("unstated") and r.get("conclusion")]
    return f"{CONCLUSIONS_TO_VERIFY}:\n" + "\n".join(lines) + f"\n{CONCLUSIONS_TO_VERIFY_RULE}" if lines else ""


def relationships_block(state: Dict[str, Any], analysis: Dict[str, Any]) -> str:
    """v60d: for the writer -- the case's sentences stating a relationship (relationships()), and who died
    (deceased()): never a party, never the client."""
    case = case_text(state)
    lines = [f"- {x}" for x in relationships(case)]
    dead = deceased(_facts(analysis), case)
    if dead:
        lines.append(f"- {', '.join(dead)}: deceduto/a (non è una parte)")
    if not lines:
        return ""
    _log("relationships", {"sentences": len(lines) - (1 if dead else 0), "deceased": dead})
    return f"{RELATIONSHIPS_TITLE}:\n" + "\n".join(lines) + f"\n{RELATIONSHIPS_RULE}"


def penal_posture(state: Dict[str, Any]) -> bool:
    """v62: the threats read in the penal words («dall'accusa») -- a penal posture, or an imputato; a civil posture or a
    convenuto: «dalla controparte»."""
    posture = state.get("posture") or {}
    if posture.get("family") == "civile" or posture.get("role") == "convenuto":
        return False
    return True


def defending_posture(state: Dict[str, Any]) -> bool:
    """v65: the client defends -- imputato or convenuto (the posture's role)."""
    from . import posture as posture_mod
    return (state.get("posture") or {}).get("role") in posture_mod.ACCUSED_ROLES


def status_sentence(label: str, rec: Dict[str, Any], state: Dict[str, Any], proved: Optional[int] = None
                    ) -> Optional[str]:
    """v62: §2's one status sentence of an article -- none for an article whose requisites are not counted
    (issue_records.counted: c.p. Libro I, procedural, general, definitional); for a threat, the defence's reading
    (issue_records.threat_status), never «applicabile, N su N»; else the record's verdict and count (ARTICLE_STATUS)."""
    from . import issue_records, lawyer_method
    reqs = rec.get("requisites") or []
    if not reqs or issue_records.applied(label, rec) or method_mode(state):     # v70: §4's table, never «N su M»
        return None
    if rec.get("side") == issue_records.THREAT:
        return issue_records.threat_status(rec, penal_posture(state))
    verdict = rec.get("verdict") or issue_records.verdict(rec)
    if lawyer_method.enabled():     # v79.14.1 (item 8): the method's other prose paths (the step-aside, a turn the
        if isinstance(state, dict):     # method does not write) -- the verdict alone, never «N su M»; counted
            state["count_sentences_source"] = int(state.get("count_sentences_source") or 0) + 1
        return C.fill(C.ARTICLE_STATUS_VERDICT, verdict=verdict)
    count = proved if proved is not None else sum(1 for r in reqs if r.get("status") == PROVATO)
    return C.fill(C.ARTICLE_STATUS, verdict=verdict, proved=str(count), total=str(len(reqs)))


def threat_elements_rule(records: Dict[str, Dict[str, Any]], threats: Sequence[str]) -> str:
    """v63: §1's and the conclusions' rule on the threats -- each threat article with its record's elements, by name
    (issue_records.threat_elements): all they may contest."""
    from . import issue_records, writer_rules
    items = []
    for label in threats:
        elements = issue_records.threat_elements(records.get(label) or {})
        items.append(C.fill(writer_rules.THREAT_ELEMENTS_ITEM, article=label,
                            elements=C.LIST_COMMA.join(f"«{e}»" for e in elements)) if elements else
                     C.fill(writer_rules.THREAT_ELEMENTS_NONE, article=label))
    return C.fill(writer_rules.THREAT_ELEMENTS_RULE, items="; ".join(x for x in items if x)) or "" if items else ""


def sections_note() -> str:
    """v60f (P9): the answer's sections, one number and one set of titles, for the writer's system and its jobs."""
    names = [t.lower() for t in ANSWER_TITLES]
    words = {3: "tre", 4: "quattro", 5: "cinque", 6: "sei"}
    return f"La risposta ha {words.get(len(names), len(names))} sezioni ({'; '.join(names)})"


def _jobs(state, plan, analysis, rows, refs, topics, rendered, documents) -> List[Tuple[str, str, str, int]]:
    """The four sections' jobs. v60g (d), with records: §2 reads the SCHEDE (issue_records.writer_block) and the case's
    sentences with their certainty instead of the flat facts, under writer_rules' instruction and rules text; the
    parties to sue under its rule; every job its scope note (P4)."""
    from . import (defensive_generation as dg, issue_records, plan_then_write as ptw, protected_sources, render_computed,
                   rule_quote, writer_rules)
    records = (state.get("records") or {}) if record_mode(state) else {}
    who = plan.get("parte_assistita") or "la parte assistita"
    case = f"CASO:\n{case_text(state)}"
    titles = "; ".join(t["title"] for t in topics)
    shape = (f" {sections_note()} ({ANSWER_TITLES[3]}: già redatti). Tratta solo l'argomento indicato: {titles}."
             + (writer_rules.SCOPE_NOTE if records else ""))

    def block(title: str, body: str) -> str:
        return f"{title}:\n{body}" if str(body or "").strip() else ""

    def material(*parts: str) -> str:
        return protected_sources.with_rule("\n\n".join(p for p in parts if p))
    fixed = block(ptw._CONCLUSIONS_TITLE, f"{ptw._conclusions(analysis)}\n{ptw._CONCLUSIONS_RULE}"
                  if ptw._conclusions(analysis) else "")
    fixed = "\n\n".join(b for b in (fixed, to_verify_block(analysis), unknown_block(state)) if b)
    to_sue = block(ptw._DEFENDANTS_TITLE, f"{ptw._defendants(analysis)}\n"
                   f"{writer_rules.DEFENDANTS_RULE if records else ptw._DEFENDANTS_RULE}"
                   if ptw._defendants(analysis) else "")
    topic_lines = "\n".join(f"- {t['title']} ({_articles_line(t)})" + "".join(
        f"\n  da verificare: {v}" for v in _to_verify(t, state.get("questions") or [])) for t in topics)
    glossed = glossed_refs(state, topics, analysis, case_text(state), section_refs(plan, rows, refs), rows)
    rule_refs = [r for r in _rule_refs(rows, refs) if _key(r) in {_key(x) for x in glossed}]
    references = single_mode(state)          # v60q: single shot, an article is a reference -- never its quoted text
    rules = rule_quote.material_block(plan, rows, analysis, rule_refs, status=lambda r: requisite_status(r, analysis),
                                      title=RULES_TITLE, rule_text=writer_rules.RULES_TEXT_REFERENCES if references
                                      else writer_rules.RULES_TEXT if records else RULES_TEXT, force=True)
    numbered = "\n".join(f"{i}. art. {n} {ptw._code_key(c)}" for i, (n, c) in enumerate(glossed, 1))
    rules = f"{rules}\n\nNORME NELL'ORDINE DEI PARAGRAFI:\n{numbered}" if rules and numbered else rules
    schede = issue_records.writer_block(records, glossed, state.get("sentences") or [], state.get("questions") or [],
                                        penal=penal_posture(state), defending=defending_posture(state)) \
        if records else ""               # v60g (d): the record, as the writer applies it; v62: threats, applications
    facts = issue_records.facts_block(state.get("sentences") or []) if records and state.get("sentences") else \
        block("FATTI DEL CASO", ptw._facts_list(analysis))
    texts = ptw._with_headings(dg._source_block([r for r in rows if r.get("_article") in rule_refs], dg._ARTICLE_CHARS),
                               ptw._headings(rows))
    read_only = render_computed.read_only_block(rendered or "", ANSWER_TITLES[3])       # v60f (P9): its real name
    objected = objections(state, topics, refs)
    gated = render_computed.objections_block(plan)
    lines_of_case = hypotheses_block(topics)          # v60 (A): the first read's lines the chosen topics anchor
    people = relationships_block(state, analysis)     # v60d: the relationships the case states, the deceased
    no_rulings = " Non citare pronunce."
    if rulings_writer_block(state):     # v78: the registry's rulings, with their estremi -- the only ones
        from . import rulings
        no_rulings = rulings.WRITER_RULE
    main_topic = main_line_topic(topics)          # v60s (4): §1's norms; v60t (3): the main line's anchor among them
    main_anchor = issue_records._label(_parse_label(main_topic["anchor"])) if main_topic and main_topic.get("anchor") \
        else ""
    ok = [label for label, rec in records.items() if issue_records.assertable(rec) or label == main_anchor]
    asserted = (C.fill(writer_rules.ASSERTABLE_RULE, articles=", ".join(f"art. {x}" for x in ok)) if ok else
                writer_rules.NONE_ASSERTABLE_RULE) if records else ""
    weapons = [label for label, rec in records.items() if label not in ok and rec.get("side") == issue_records.WEAPON]
    if weapons:                 # v68: the client's own articles not yet assertable -- argued, never «da valutare»
        asserted += C.fill(writer_rules.WEAPON_TO_PROVE_RULE, articles=", ".join(f"art. {x}" for x in weapons)) or ""
    threats = [label for label, rec in records.items() if rec.get("side") == issue_records.THREAT]
    if threats:                 # v62: the charge or the claim is contested in §1 and §5, never asserted
        asserted += C.fill(writer_rules.THREAT_ASSERT_RULE, articles=", ".join(f"art. {x}" for x in threats),
                           who=who) or ""
        asserted += threat_elements_rule(records, threats)     # v63: only the record's elements, by name
    unfounded = [label for label, rec in records.items() if rec.get("alternative_facts") == "no"]
    lead_only = C.fill(writer_rules.UNFOUNDED_ALTERNATIVES_RULE, articles=", ".join(f"art. {x}" for x in unfounded)) \
        if unfounded else ""                                    # v65: no fact holds them: never in §1
    budget = writer_budget(len(glossed), len(topics)) if single_mode(state) else {
        "lead": 900, "norms": 1700, "conclusions": CONCLUSIONS_TOKENS}
    short = collapsed(state)        # v68: five or more requested blocks -- a summary, the norms, the procedure
    if short:
        asked = [str(b.get("subject") or b.get("kind")) for b in requested_kinds(state)]
        asserted += C.fill(writer_rules.COLLAPSED_LEAD_NOTE, questions="; ".join(f"«{q}»" for q in asked)) or ""
    jobs = [
        (ANSWER_TITLES[0],
         f"SEZIONE: Risposta e strategia. La risposta diretta a {who} sull'argomento, in due-quattro paragrafi: che cosa "
         "può ottenere, con quale azione e su quale norma, e la strategia consigliata (prima la domanda principale, poi "
         "le subordinate). Non illustrare le norme nel dettaglio (sezione successiva)." + asserted + (lead_only or "")
         + shape + no_rulings,
         material(case, fixed, people, block("ARGOMENTO", topic_lines), lines_of_case,
                  ptw._plan_text(plan, answers=True, rulings=False), read_only), budget["lead"]),
        (ANSWER_TITLES[1],
         (writer_rules.NORMS_INSTRUCTION_REFERENCES if references else writer_rules.NORMS_INSTRUCTION if records else
          f"SEZIONE: Norme applicate ai fatti. Per ciascuna norma di {RULES_TITLE}, nell'ordine, un paragrafo aperto dal "
          "numero della norma nell'elenco tra parentesi quadre su una riga nuova («[1] ...», «[2] ...»), senza titolo: la "
          "regola, riportando il comma tra «…» con il suo numero o restando dentro le sue parole, e come si applica ai "
          "fatti del caso, con il fatto che prova ciascun requisito o la prova da acquisire. Lo stato di ogni requisito è "
          "già scritto sopra il paragrafo: non ripeterlo e non contraddirlo. Solo le norme dell'elenco: le altre norme "
          "dell'argomento hanno già il loro titolo e non vanno commentate.") + shape + no_rulings,
         material(case, fixed, to_sue, people, facts, schede, rules, block("TESTI DELLE NORME", texts),
                  method_notes(state), rulings_writer_block(state)), budget["norms"]),
        (ANSWER_TITLES[2],
         f"SEZIONE: Obiezioni e repliche. Per ciascuna delle OBIEZIONI DELLA CONTROPARTE DA TRATTARE, nell'ordine e senza "
         f"aggiungerne: solo la replica di {who}, in due-tre frasi, sui fatti del caso e sulle norme fornite, aperta dal "
         "numero dell'obiezione tra parentesi quadre su una riga nuova («[1] ...», «[2] ...»); non riscrivere "
         "l'obiezione. Se la replica dipende da un fatto da verificare, dillo e indica la prova." + (f" Le norme di {render_computed.OBJECTIONS_TITLE} solo come argomento "
                                                  "della controparte." if gated else "") + shape + no_rulings,
         material(case, fixed, block("OBIEZIONI DELLA CONTROPARTE DA TRATTARE",
                                     "\n".join(f"{i}. {o}" for i, o in enumerate(objected, 1))), gated, lines_of_case,
                  block("TESTI DELLE NORME", texts)), 1100),
        (ANSWER_TITLES[4],
         f"SEZIONE: Conclusioni. In due paragrafi: l'esito probabile per {who} su questo argomento; i rischi, cioè i "
         "requisiti da provare e le obiezioni più forti; la condotta consigliata e le prove da acquisire." + asserted
         + shape + no_rulings,
         material(fixed, people, lines_of_case, ptw._plan_text(plan, subordinate=True, weak=True, rulings=False), rules,
                  read_only),
         budget["conclusions"]),
    ]
    jobs = [j for j in jobs if j[0] != ANSWER_TITLES[2] or objected]       # v58: no objection of the topic, no §3
    if method_mode(state):      # v70: the method plan writes the questione, the solutions, the objections, the conclusions
        return [j for j in jobs if j[0] == ANSWER_TITLES[1]]
    return [j for j in jobs if j[0] not in (ANSWER_TITLES[2], ANSWER_TITLES[4])] if short else jobs


# v60k: the single-shot writer's budget, by the articles §2 writes and the topics the other sections cover
NORMS_TOKENS_BASE, NORMS_TOKENS_PER_ARTICLE, NORMS_TOKENS_MAX = 400, 220, 4000
TOPIC_TOKENS, LEAD_TOKENS_MAX, CONCLUSIONS_TOKENS_MAX = 150, 1600, 1800


def writer_budget(articles: int, topics: int) -> Dict[str, int]:
    """{"lead", "norms", "conclusions"}: never below the rounds' (900, 1700, CONCLUSIONS_TOKENS); §2 by its articles,
    §1 and §5 by the topics beyond the first."""
    more = max(0, topics - 1)
    out = {"lead": min(LEAD_TOKENS_MAX, 900 + TOPIC_TOKENS * more),
           "norms": min(NORMS_TOKENS_MAX, max(1700, NORMS_TOKENS_BASE + NORMS_TOKENS_PER_ARTICLE * articles)),
           "conclusions": min(CONCLUSIONS_TOKENS_MAX, CONCLUSIONS_TOKENS + TOPIC_TOKENS * more)}
    _log("writer_budget", {"articles": articles, "topics": topics, **out})
    return out


def fact_wording_inputs(state: Dict[str, Any]) -> Tuple[List[str], str, bool]:
    """v74: (the fatti certi -- the case's certain sentences, as the method's facts read them --, the client's name,
    whether the client is the accused) for the fact-noun check (fact_terms)."""
    from . import lawyer_method, posture as posture_mod
    certi = [str(s.get("text") or "") for s in state.get("sentences") or []
             if s.get("certainty") in lawyer_method.CERTAIN and s.get("source") != "sistema"]
    client = str((state.get("client") or {}).get("name") or "")
    role = str((state.get("posture") or {}).get("role") or (state.get("intake") or {}).get("role") or "")
    return certi, client, role in posture_mod.ACCUSED_ROLES


def term_consistency(sections: List[Tuple[str, str]], context: Dict[str, Any], analysis: Dict[str, Any],
                     log: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """TERM_CONSISTENCY: every computed term is a fixed conclusion. A sentence contradicting one (plan_then_write's term
    checks) is rewritten: to the conditional form when it asserts usucapione on an unknown start, else to the term's own
    line (once per section); a second one in the same section is dropped."""
    from . import plan_then_write as ptw
    terms = context.get("terms") or []
    lines = {t.get("id"): " ".join(str(t.get("text") or "").split()) for t in _signals(analysis).get("terms") or []}
    if not terms:
        return sections
    out = []
    for title, text in sections:
        changes: Dict[Tuple[int, int], str] = {}
        given: set = set()
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            why = (ptw._term_conflict(sentence, terms) or ptw._other_term(sentence, terms, context.get("case_durations") or [])
                   or (ptw._case_statement(sentence, context) if "possession's start unknown" in
                       ptw._case_statement(sentence, context) else ""))
            if not why:
                continue
            term = next((t for t in terms if (ptw._term_marker(t) and ptw._term_marker(t).search(sentence))), None)
            if "start" in why or (term and term.get("start_unknown") and re.search(r"usucapi", sentence, re.IGNORECASE)):
                now = ptw.conditional_form(sentence)
            elif term and lines.get(term.get("id")) and term.get("id") not in given:
                given.add(term.get("id"))
                line = lines[term["id"]]
                now = C.fill(C.TERM_FIXED, text=(line[:1].lower() + line[1:]).rstrip(".")) or ""
            else:
                now = ""
            changes[(s, e)] = now
            log.append({"section": title, "why": why, "how": "rewritten" if now else "dropped",
                        "sentence": " ".join(sentence.split())[:300], "now": now[:300]})
        for (s, e) in sorted(changes, reverse=True):
            text = text[:s] + changes[(s, e)] + text[e:]
        out.append((title, re.sub(r"[ \t]{2,}", " ", text).strip()))
    return out


# v60q: the statuses are the code's (§2's status lines, its «da verificare: il caso non dice …» and «(da verificare: …)»
# marks) -- the writer's prose never uses their words as ordinary words («non è da provare che…», «è provato che…», «non
# risulta che…»): each becomes a plain word of the same meaning (a closed list), quotations and the open-point formula
# untouched. Run on the writer's sections before any step adds a mark.
_STATUS_WORDS = ((re.compile(r"\bda provare\b", re.IGNORECASE), "da dimostrare"),
                 (re.compile(r"\bprovat([oaie])\b", re.IGNORECASE), r"dimostrat\1"),
                 (re.compile(r"\bnon risulta\b", re.IGNORECASE), "non emerge"),
                 (re.compile(r"\bnon risultano\b", re.IGNORECASE), "non emergono"),
                 (re.compile(r"\bda verificare\b(?!\s*:\s*il caso non (?:dice|indica))", re.IGNORECASE), "da accertare"))
_KEEP_SPANS_RE = re.compile(r"«[^»]*»|“[^”]*”|\(da verificare:[^)]*\)")


def status_words_out(sections: List[Tuple[str, str]], log: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """The writer's sections with the status words it uses as ordinary words replaced (_STATUS_WORDS); each change
    logged with its sentence."""
    from .plan_then_write import _sentence_spans

    def plain(piece: str) -> str:
        for pattern, word in _STATUS_WORDS:
            piece = pattern.sub(lambda m: _same_case(m.group(0), m.expand(word)), piece)
        return piece
    out = []
    for title, text in sections:
        if title == ANSWER_TITLES[3] or not text:
            out.append((title, text))
            continue
        pieces, at = [], 0
        for m in _KEEP_SPANS_RE.finditer(text):
            pieces += [plain(text[at:m.start()]), m.group(0)]
            at = m.end()
        new = "".join(pieces + [plain(text[at:])])
        if new != text:
            before = {text[a:b].strip() for a, b in _sentence_spans(text)}
            for a, b in _sentence_spans(new):
                if new[a:b].strip() not in before:
                    log.append({"section": title, "now": " ".join(new[a:b].split())[:300]})
        out.append((title, new))
    return out


def _same_case(old: str, new: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


# v57 (G: v56-p1 §3 "- [3] art. 589 c.p.", §2 "art. 43 c.p."): a line the writer gives only to an article's label,
# the list it was given echoed back
_SCAFFOLD_RE = re.compile(r"(?m)^[ \t]*(?:[-•][ \t]*)?(\[\d{1,2}\][ \t]*)?artt?\.[ \t]*\d+(?:-[a-z]+)?[ \t]+[^\n]{0,60}$")
SCAFFOLD_WORDS = 8
_CODE_WORDS = {"del", "della", "dello", "dei", "delle", "sul", "sulla", "di", "e", "n.", "n"}


def scaffolding_out(text: str) -> str:
    """The writer's text without its label-only lines ("[3] art. 589 c.p.": the mark kept, the label gone); a line of
    more than SCAFFOLD_WORDS words, or holding a sentence, is kept."""
    def strip(m):
        line = m.group(0)
        words = re.sub(r"\[\d{1,2}\]|[-•]", " ", line).split()
        label = re.sub(r"^.*?artt?\.\s*\d+(?:-[a-z]+)?\s+", "", line).split()
        codeish = all("." in w or w[:1].isupper() or w[:1].isdigit() or w.lower() in _CODE_WORDS for w in label)
        if len(words) > SCAFFOLD_WORDS or not codeish or re.search(r"[;:!?]\s+\S", line):
            return line
        return m.group(1) or ""
    return re.sub(r"\n{3,}", "\n\n", _SCAFFOLD_RE.sub(strip, text or "")).strip("\n")


_BOTH_WAYS_RE = re.compile(r"in via subordinata,?\s+ma\s+(?:in via\s+)?prioritari\w*", re.IGNORECASE)


_COMMA_OF_RE = re.compile(r"\b(?:comma|co\.)\s*(\d{1,2})\s*,?\s*(?:dell['’]\s*|dello\s+|del\s+)?art(?:icolo|\.)\s*"
                          r"(\d+(?:-[a-z]+)?)", re.IGNORECASE)
_ART_COMMA_RE = re.compile(r"\bart(?:icolo|\.)\s*(\d+(?:-[a-z]+)?)\s*(?:[a-z.]{2,8}\s*)?,?\s*(?:comma|co\.)\s*(\d{1,2})\b",
                           re.IGNORECASE)


def phantom_commi_out(sections: List[Tuple[str, str]], rules: List[Dict[str, Any]], log: List[Dict[str, Any]]
                      ) -> List[Tuple[str, str]]:
    """v58 (v57-h5: «come richiesto dal comma 9 dell'art. 628 c.p.»): a sentence citing a comma an article read here does
    not have (its commi numbered) is dropped whole; the rendered section is never read. v65: a number or a letter it
    does not have too (record_check.phantom_item: «art. 61, n. 22 c.p.», «lettera f) dell'art. 7»)."""
    from . import plan_then_write as ptw
    from . import citations, record_check
    commi: Dict[str, set] = {}
    items: Dict[str, Dict[str, Any]] = {}
    for rule in rules:
        numbers = [k for k, _ in rule.get("commi") or []]
        if numbers and None not in numbers:
            commi.setdefault(str(rule["ref"][0]), set()).update(numbers)
        text = " ".join(str(t or "") for _, t in rule.get("commi") or [])
        if text.strip():            # v65: its numbered and lettered items too
            items[citations.label(rule["ref"])] = record_check.article_items(text)
    if not commi and not items:
        return sections
    documents = ref_documents([tuple(r["ref"]) for r in rules if r.get("ref")])
    out = []
    for title, text in sections:
        if title == ANSWER_TITLES[3]:
            out.append((title, text))
            continue
        spans = []
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            pairs = [(m.group(2), m.group(1)) for m in _COMMA_OF_RE.finditer(sentence)] + \
                    [(m.group(1), m.group(2)) for m in _ART_COMMA_RE.finditer(sentence)]
            if any(n in commi and int(k) not in commi[n] for n, k in pairs) or \
                    record_check.phantom_item(sentence, documents, items):
                spans.append((s, e))
                log.append({"section": title, "sentence": " ".join(sentence.split())[:300]})
        out.append((title, ptw._drop_spans(text, spans) if spans else text))
    return out


_HEADLESS_RE = re.compile(r"^\s*(?:[,;:)\]–—-]|[a-zà-ù])")


def _headless(text: str) -> bool:
    """A sentence cut at its head: a comma, a closing mark, a lower-case word -- an «a)» item or «art. N» aside."""
    return bool(_HEADLESS_RE.match(text) and not re.match(r"\s*(?:[a-zà-ù]\)|artt?\.\s*\d|ex\s+art)", text))


def headless_out(sections: List[Tuple[str, str]], log: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """v58 (v57-l3 §4: «-, che attribuisce al condominio…»): a sentence that starts with a comma, a closing mark or a
    lower-case word -- cut at a removed citation -- is dropped whole, never left headless; a list item's or a line's
    own start is a start. The rendered section is never read."""
    from . import plan_then_write as ptw
    out = []
    for title, text in sections:
        if title == ANSWER_TITLES[3]:
            out.append((title, text))
            continue
        spans = []
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            line_start = s == 0 or text[s - 1] == "\n" or re.match(r"\s*[-•*]\s", text[text.rfind("\n", 0, s) + 1:s] + " ")
            body = re.sub(r"^\s*[-•*]\s+", "", sentence) if line_start else sentence
            if _headless(body):
                spans.append((s, e))
                log.append({"section": title, "sentence": " ".join(sentence.split())[:300]})
        out.append((title, ptw._drop_spans(text, spans) if spans else text))
    return out


def cosmetic_fixes(sections: List[Tuple[str, str]], titles: Sequence[str], log: List[Dict[str, Any]]
                   ) -> List[Tuple[str, str]]:
    """v57 (K): "in via subordinata, ma prioritariamente" (v56-h3 §1) is "in via principale". v60f (P9): no section name
    is repaired here any more -- the writer is told the answer's real sections (sections_note, read_only_block)."""
    out = []
    for title, text in sections:
        out.append((title, _BOTH_WAYS_RE.sub("in via principale", text or "")))
    return out


def unsupported_out(sections: List[Tuple[str, str]], rules: List[Dict[str, Any]], analysis: Dict[str, Any],
                    documents: List[Dict[str, Any]], log: List[Dict[str, Any]],
                    keep: Sequence[tuple] = ()) -> List[Tuple[str, str]]:
    """UNSUPPORTED_OUT: an article with requisites none of which the facts support has its sentences moved out of the
    answer and the norms sections into OTHER_PROFILES_TITLE (inserted before the conclusions). The chosen topics'
    anchors (keep) stay: the topic asked for is answered, its requisites «da provare». v57 (G): a sentence only stating an
    article's rule (rule_quote.rule_sentence: "L'art. 589 c.p. punisce …") is dropped, never moved."""
    from . import plan_then_write as ptw, rule_quote
    out_refs = []
    kept = {_key(r) for r in keep}
    for rule in rules:
        if _key(rule["ref"]) in kept:
            continue
        reqs = [r for k in rule.get("selected") or [] for r in (rule.get("requisites") or {}).get(k) or []]
        if reqs and not any(requisite_status(r, analysis) == PROVATO for r in reqs):
            out_refs.append(tuple(rule["ref"]))
    if not out_refs:
        return sections
    moved: List[str] = []
    done = []
    for title, text in sections:
        if title not in (ANSWER_TITLES[0], ANSWER_TITLES[1]):
            done.append((title, text))
            continue
        cited = ptw._citing(text, out_refs, documents)
        spans = sorted({span for c in cited for span in ptw._sentence_spans(text) if span[0] <= c[0] < span[1]})
        for s, e in spans:
            if rule_quote.rule_sentence(text[s:e], (), rule_quote.EXTENDED_VERB_RE) or \
                    not scaffolding_out(text[s:e]).strip() or _headless(text[s:e]):
                log.append({"section": title, "dropped": " ".join(text[s:e].split())[:300]})
                continue
            moved.append(" ".join(text[s:e].split()))
            log.append({"section": title, "articles": [_label(r) for c in cited if c[0] in range(s, e) for r in c[2]],
                        "sentence": " ".join(text[s:e].split())[:300]})
        done.append((title, ptw._drop_spans(text, spans) if spans else text))
    if not moved:
        return sections
    labels = ", ".join(f"art. {n} {ptw._code_key(c)}" for n, c in out_refs)
    body = (C.fill(C.OTHER_PROFILES_BODY, articles=labels) + "\n\n"
            + "\n".join(C.fill(C.OTHER_PROFILES_ITEM, sentence=m) for m in dict.fromkeys(moved)))
    at = next((i for i, (t, _) in enumerate(done) if t == ANSWER_TITLES[4]), len(done))
    return done[:at] + [(OTHER_PROFILES_TITLE, body)] + done[at:]


_SAID_PROVED_RE = re.compile(r"\b(?<!da\s)(?<!non\s)(?:(è|sono|risulta|risultano|appare|appaiono)\s+(?:già\s+)?)?"
                             r"(provat[oaie]|dimostrat[oaie]|soddisfatt[oaie]|integrat[oaie])\b", re.IGNORECASE)


def _covers(sentence: str, requisite: str) -> bool:
    """The sentence speaks of the requisite: half its content stems, two at least."""
    words = _stems(requisite)
    return len(words) >= 2 and len(words & _stems(sentence)) * 2 >= len(words)


def strict_status(sections: List[Tuple[str, str]], rules: List[Dict[str, Any]], analysis: Dict[str, Any],
                  log: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """A requisite's status is the facts' (requisite_status), never the writer's: a sentence on a requisite «da provare»
    calling it proved (provato, dimostrato, soddisfatto, integrato) says «da provare» instead."""
    open_reqs = [r for rule in rules for k in rule.get("selected") or [] for r in (rule.get("requisites") or {}).get(k) or []
                 if requisite_status(r, analysis) == DA_PROVARE]
    if not open_reqs:
        return sections
    from . import plan_then_write as ptw
    out = []
    for title, text in sections:
        changes: Dict[Tuple[int, int], str] = {}
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            if not _SAID_PROVED_RE.search(sentence) or not any(_covers(sentence, r) for r in open_reqs):
                continue
            now = _SAID_PROVED_RE.sub(lambda m: ("sono da provare" if (m.group(1) or "").lower() in ("sono", "risultano",
                                                                                                   "appaiono")
                                                 else "è da provare" if m.group(1) else "da provare"), sentence)
            if now != sentence:
                changes[(s, e)] = now
                log.append({"section": title, "sentence": " ".join(sentence.split())[:300], "now": " ".join(now.split())[:300]})
        for (s, e) in sorted(changes, reverse=True):
            text = text[:s] + changes[(s, e)] + text[e:]
        out.append((title, text))
    return out


_ALREADY_CONDITIONAL_RE = re.compile(r"\b(?:se|qualora|ove|purché|purche|nel caso in cui|a condizione che|sempre che|"
                                     r"subordinat\w*|condizionat\w*|a condizione|in caso di|laddove|ipotesi)\b|"
                                     r"da provare|da verificare|da accertare|occorre provare|va provat|andrà provat|prova|"
                                     r"potrebbe|potrebbero|\bva\w*\s+(?:verificat|accertat)\w*",
                                     re.IGNORECASE)


def marked(sentence: str, points: Sequence[str]) -> Optional[str]:
    """v58: the sentence with the copy's marker (UNKNOWN_MARK, «(da verificare: …)») before its final stop -- once: a
    sentence already marked, or with no final stop of its own (a span cut inside a sentence), None."""
    if "(da verificare:" in sentence or not points:
        return None
    body = sentence.rstrip()
    stop = re.search(r"[.!?]+$", body)
    if not stop:
        return None
    mark = C.fill(C.UNKNOWN_MARK, point=C.LIST_JOIN.join(dict.fromkeys(points)))
    if not mark:
        return None
    if stop.group(0) == "." and _ABBREVIATION_END_RE.search(body):      # «… art. 1062 c.c.»: the code keeps its dot
        return body + mark + "." + sentence[len(body):]
    return body[:stop.start()] + mark + stop.group(0) + sentence[len(body):]


_ABBREVIATION_END_RE = re.compile(r"(?:\b[a-z]\.){2,}$|\b(?:ecc|art|artt|co|lett|n|cfr)\.$", re.IGNORECASE)
_LOWER_FIRST = {"il", "lo", "la", "l", "i", "gli", "le", "un", "uno", "una", "nessuna", "nessun", "ai", "al", "alla", "allo",
                "in", "per", "con", "dal", "dalla", "questo", "questa", "tale", "ne", "si", "non", "è", "anche", "inoltre",
                "pertanto", "quindi", "dunque"}


def _conditional(sentence: str, conditions: Sequence[str]) -> str:
    """The sentence opened by the copy's conditions ("Se ..., "), several joined by CONDITIONS_JOIN."""
    lead = re.match(r"^\s*", sentence).group(0)
    body = sentence[len(lead):]
    first = re.match(r"[^\W\d_]+", body)
    if first and first.group(0).lower() in _LOWER_FIRST:
        body = body[:1].lower() + body[1:]
    parts = [c.strip().rstrip(",").strip() for c in conditions if c.strip()]
    opening = parts[0] + "".join(C.CONDITIONS_JOIN + p[:1].lower() + p[1:] for p in parts[1:])
    return f"{lead}{C.capital(opening)}, {body}"


def conditional_on_unknown(sections: List[Tuple[str, str]], rules: List[Dict[str, Any]], analysis: Dict[str, Any],
                           documents: List[Dict[str, Any]], names: Sequence[str],
                           log: List[Dict[str, Any]], single: bool = False) -> List[Tuple[str, str]]:
    """A requisite «da provare» marks every sentence relying on it: a sentence citing its article (not a rule sentence,
    not already conditional or speaking of the proof) gets the copy's marker with the requisite's question label
    (marked: «(da verificare: …)», once per sentence, before its final stop) for a fact the copy conditions
    (CONDITIONS, by family:article or family). v58 (v57-h3: «Se le opere risultano esistenti alla separazione,» three
    times, once mid-paragraph: «, Questi fatti»): never a prefix."""
    from . import plan_then_write as ptw, rule_quote
    by_article: Dict[Tuple[str, str], List[str]] = {}
    for rule in rules:
        number = str(rule["ref"][0])
        own, general = [], []           # the copy's condition written for this article wins over the families' own
        for k in rule.get("selected") or []:
            for r in (rule.get("requisites") or {}).get(k) or []:
                if requisite_status(r, analysis) != DA_PROVARE:
                    continue
                names = _names_in(r)
                for name in names:
                    family = _FAMILY.get(name)
                    # the separation's condition speaks of the interclusion: only for a requisite that does (art. 1054)
                    if family == "atto_separazione" and "landlocked" not in names:
                        continue
                    point = C.QUESTION_SHORT.get(family) or family      # v58: the marker's words, never a prefix
                    if single:                                          # v60k: «il caso non dice …»
                        point = open_point_label({"template": family, "family": family}) or point
                    if family and C.CONDITIONS.get(f"{family}:{number}"):
                        own.append(point)
                    elif family and C.CONDITIONS.get(family):
                        general.append(point)
        if own or general:
            by_article[_key(rule["ref"])] = list(dict.fromkeys(own or general))
    if not by_article:
        return sections
    out = []
    for title, text in sections:
        changes: Dict[Tuple[int, int], str] = {}
        cited = ptw._citations(text, documents)
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            if sentence.lstrip().startswith(("**", "#", "[")) or _ALREADY_CONDITIONAL_RE.search(sentence) \
                    or rule_quote.rule_sentence(sentence, names, rule_quote.EXTENDED_VERB_RE):
                continue
            conds = [c for start, _, refs in cited if s <= start < e for r in refs for c in by_article.get(_key(r), [])]
            now = marked(sentence, list(dict.fromkeys(conds))) if conds else None
            if now:
                changes[(s, e)] = now
                log.append({"section": title, "sentence": " ".join(sentence.split())[:300], "now": " ".join(now.split())[:300]})
        for (s, e) in sorted(changes, reverse=True):
            text = text[:s] + changes[(s, e)] + text[e:]
        out.append((title, text))
    return out


# v56 (v55-h3: «fin dal 1900», «non sarebbe dovuta alcuna indennità»): a sentence asserting the answer of a round-1
# question left unanswered, by family -- the possession's start, the separation's act (and art. 1054's consequence), the
# works at the separation, the access, the dates
_YEAR = r"(?:1[5-9]\d\d|20\d\d)"
_DAY = r"\b\d{1,2}(?:°)? (?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre) " + _YEAR
ASSERTS = {
    "possesso_inizio": (r"possed\w*|possesso|\busa\w*|utilizz\w*|transit\w*|passaggio|esercit\w*|percorr\w*",
                        rf"\b(?:fin\s+)?dal(?:l['’])?\s*(?:inizio del\s+|primi del\s+)?{_YEAR}\b|\bda (?:oltre |più di |almeno "
                        r"|circa )?(?:\d+|venti|trenta|quaranta|cinquanta|cento) anni\b|ultraventennal\w*|"
                        r"ventennal\w*|vent['’]anni|\boltre un secolo|da (?:sempre|tempo immemorabile)"),
    "atto_separazione": (r"", r"senza (?:alcuna |pagare (?:alcuna )?)?indennit\w*|non (?:è|sarebbe|sarà|era) dovut\w* "
                         r"(?:alcuna )?indennit\w*|(?:separazione|divisione|alienazione|vendita) (?:dei fondi |dei terreni )?"
                         r"(?:è |sono )?(?:avvenut\w*|intervenut\w*|operat\w*)|per effetto (?:della|dell['’]) (?:divisione|"
                         rf"vendita|alienazione)|(?:separat|divis|vendut|alienat)\w* (?:i fondi |i terreni )?nel {_YEAR}"),
    "opera_separazione": (r"", r"(?:esistev\w*|era\w* già|preesist\w*|già (?:presente|esistente|tracciat\w*))[^.;]{0,80}"
                          r"(?:separazion|divisio|alienazion)|(?:al momento della|alla|all['’]atto della) (?:separazione|"
                          r"divisione)[^.;]{0,80}(?:esistev|già|presente|visibil)"),
    "accesso_alternativo": (r"", r"(?:non ha|privo di|priva di|senza) (?:alcun |altro |alcun altro )?(?:accesso|uscita)|"
                            r"(?:è|risulta|sia) (?:totalmente |del tutto )?intercluso"),
    "data_fatto": (r"fatto|aggression\w*|evento|sinistro|reato|accadut\w*|avvenut\w*", rf"{_DAY}|\bnel {_YEAR}\b"),
    "data_messa_in_mora": (r"messa in mora|diffid\w*|contestazion\w*|raccomandat\w*", rf"{_DAY}"),
    "atto_notifica": (r"notific\w*|pubblicat\w*|comunicat\w*|provvediment\w*|ricorso",
                      rf"{_DAY}|(?:è|risulta|sia) (?:ancora )?(?:tempestiv\w*|in termine|nei termini|tardiv\w*)"),
    "data_misura": (r"ordinanz\w*|misura|custodia|arrest\w*|riesame", rf"{_DAY}|(?:è|risulta) (?:ancora )?(?:tempestiv\w*|"
                    r"in termine|tardiv\w*)"),
}


def unanswered(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The round-1 questions the user did not answer (the open ones), each once by family."""
    answered = set(state.get("answered") or {})
    out, seen = [], set()
    for q in state.get("questions") or []:
        if q.get("id") in answered or q.get("family") in seen:
            continue
        seen.add(q.get("family"))
        out.append(q)
    return out


def open_points_list(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """v60k: every open question but the client's -- each its own point (unanswered keeps one per family, and the first
    read's questions are all of one). v60l: never a legal characterisation (qualification); v60q: nor a party's state of
    mind (state_of_mind)."""
    answered = set(state.get("answered") or {})
    client, names = client_of(state), party_names_of(state)
    return [q for q in state.get("questions") or [] if q.get("id") not in answered and q.get("id") != "parte_assistita"
            and not qualification(q) and not state_of_mind(q, client, names)]


def open_point_label(q: Dict[str, Any], names: Sequence[str] = ()) -> str:
    """The open point inside a writer's sentence marker (UNKNOWN_MARK «(da verificare: …)»): «il caso non dice …»."""
    return (C.fill(C.OPEN_POINT, fact=open_point_fact(q, names)) or "").split(": ", 1)[-1]


def open_point_fact(q: Dict[str, Any], names: Sequence[str] = ()) -> str:
    """v60k: the fact an open question asks, as «il caso non dice …» reads it -- its template's (C.OPEN_POINT_FACTS),
    else the first read's own words, else its short label. v60l: lowercase after «il caso non dice» (lowered_start)."""
    fact = C.OPEN_POINT_FACTS.get(str(q.get("template") or q.get("family") or q.get("id") or ""))
    text = " ".join(str(fact or q.get("point") or q.get("short") or q.get("text") or "").split()).rstrip(" .?")
    return lowered_start(text, names)


def lowered_start(text: str, names: Sequence[str] = ()) -> str:
    """v60l: the text with a lowercase first letter -- not when its first word is a party's name (names) or an acronym
    (two capitals or more)."""
    m = re.match(r"[^\W\d_][\w'’.-]*", text or "")
    if not m:
        return text or ""
    word = m.group(0).split("'")[0].split("’")[0]
    own = {w for n in names or () for w in re.findall(r"[^\W\d_]+", str(n))}
    if word in own or (len(word) >= 2 and word.isupper()):
        return text
    return text[:1].lower() + text[1:]


def unknown_block(state: Dict[str, Any]) -> str:
    """v56: the open questions for the writer, each «non noto» (UNKNOWN_TITLE, the copy's UNKNOWN_LINE). v60k (single
    shot): each the fact the case does not state, «da verificare: il caso non dice …», never a question (the copy's
    OPEN_POINTS_WRITER_*). v60l (single shot): the legal characterisations the first read left open, the parere's own
    to settle (the copy's QUALIFICATIONS_WRITER_*). v60q (single shot): the parties' states of mind it left as missing,
    to argue from the facts (STATES_OF_MIND_WRITER_*)."""
    if single_mode(state):
        names = party_names_of(state)
        lines = [f"- {C.fill(C.OPEN_POINT, fact=open_point_fact(q, names))}" for q in open_points_list(state)
                 if open_point_fact(q, names)]
        block = f"{C.OPEN_POINTS_WRITER_TITLE}:\n" + "\n".join(lines) + f"\n{C.OPEN_POINTS_WRITER_RULE}" if lines else ""
        quals = [f"- {lowered_start(' '.join(str(x).split()).rstrip(' .?'), names)}"
                 for x in state.get("qualifications") or [] if str(x).strip()]
        if quals:
            block = "\n\n".join(b for b in (block, f"{C.QUALIFICATIONS_WRITER_TITLE}:\n" + "\n".join(quals)
                                             + f"\n{C.QUALIFICATIONS_WRITER_RULE}") if b)
        minds = [f"- {lowered_start(' '.join(str(x).split()).rstrip(' .?'), names)}"     # v60q
                 for x in state.get("states_of_mind") or [] if str(x).strip()]
        if minds:
            block = "\n\n".join(b for b in (block, f"{C.STATES_OF_MIND_WRITER_TITLE}:\n" + "\n".join(minds)
                                             + f"\n{C.STATES_OF_MIND_WRITER_RULE}") if b)
        return block
    lines = [C.fill(C.UNKNOWN_LINE, point=q.get("short") or q.get("family"), question=q.get("text")) for q in unanswered(state)]
    lines = [x for x in lines if x]
    return f"{C.UNKNOWN_TITLE}:\n" + "\n".join(lines) + f"\n{C.UNKNOWN_RULE}" if lines else ""


def unanswered_out(sections: List[Tuple[str, str]], state: Dict[str, Any], log: List[Dict[str, Any]],
                   names: Sequence[str] = ()) -> List[Tuple[str, str]]:
    """v56: a sentence asserting the answer of an open question (ASSERTS: its subject's words, when the family has them,
    and the assertion) -- not already conditional or speaking of the proof, not a heading -- gets the copy's marker
    (UNKNOWN_MARK, «da verificare: …») before its last stop: never an answer the user did not give. The rendered
    procedural section is never read; a rule sentence (the norm's own requisite, rule_quote.rule_sentence) neither."""
    from . import plan_then_write as ptw, rule_quote
    open_q = [q for q in unanswered(state) if q.get("family") in ASSERTS]
    if not open_q:
        return sections
    out = []
    for title, text in sections:
        if title == ANSWER_TITLES[3]:
            out.append((title, text))
            continue
        changes: Dict[Tuple[int, int], str] = {}
        for s, e in ptw._sentence_spans(text):
            sentence = text[s:e]
            if sentence.lstrip().startswith(("**", "#")) or _ALREADY_CONDITIONAL_RE.search(sentence) \
                    or rule_quote.rule_sentence(sentence, names, rule_quote.EXTENDED_VERB_RE):
                continue
            hit = [q for q in open_q for subject, claim in [ASSERTS[q["family"]]]
                   if re.search(claim, sentence, re.IGNORECASE)
                   and (not subject or re.search(subject, sentence, re.IGNORECASE))]
            if not hit:
                continue
            now = marked(sentence, [open_point_label(q, names) if single_mode(state) else q.get("short") or q["family"]
                                    for q in hit])
            if not now:
                continue
            changes[(s, e)] = now
            log.append({"section": title, "families": [q["family"] for q in hit],
                        "sentence": " ".join(sentence.split())[:300]})
        for (s, e) in sorted(changes, reverse=True):
            text = text[:s] + changes[(s, e)] + text[e:]
        out.append((title, text))
    return out


def citation_check(sections: List[Tuple[str, str]], allowed: Sequence[tuple], documents: List[Dict[str, Any]],
                   log: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Every citation within the topic set and the computed block: a sentence citing another article goes
    (plan_then_write.remove_citations)."""
    from . import plan_then_write as ptw
    out = []
    for title, text in sections:
        bad = list(dict.fromkeys(r for _, _, refs in ptw._unsupported(text, list(allowed), documents) for r in refs))
        if bad:
            text, entries = ptw.remove_citations(text, bad, documents, title=title)
            log.extend({"section": title, **{k: v for k, v in e.items() if k in ("how", "kind", "removed", "sentence")}}
                       for e in entries)
        out.append((title, text))
    return out


def _allowed(state, analysis, refs, tool_rows, rendered, documents) -> List[tuple]:
    """The topic's articles, the tools' and the terms' articles, the fired rules' conclusions' and the rendered block's."""
    from . import defensive_generation as dg, plan_then_write as ptw
    out = list(refs) + [tuple(r["_article"]) for r in tool_rows if r.get("_article")]
    signals = _signals(analysis)
    texts = [str(t.get("ref") or "") for t in signals.get("terms") or []]
    texts += [str(r.get("conclusion") or "") for r in signals.get("fired") or []]
    texts += [rendered or "", str((signals.get("mediation") or {}).get("ref") or "")]
    for text in texts:
        out += [r for _, _, rs in ptw._citations(text, documents) for r in rs]
        out += dg._refs_in(text)
    return list(dict.fromkeys(tuple(r) for r in out))


def _split_draft(draft: str, titles: Sequence[str]) -> Optional[List[Tuple[str, str]]]:
    parts = re.split(r"(?m)^\*\*\d+\. ([^*\n]+)\*\*\s*$", draft)
    sections = [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
    return sections if [t for t, _ in sections] == list(titles) else None


def _join(sections: Sequence[Tuple[str, str]]) -> str:
    return "\n\n".join(f"**{i}. {title}**\n\n{text}" for i, (title, text) in enumerate(sections, 1))


# --- v60: before and after writing ---------------------------------------------------------------------------------

def grade_chosen(state: Dict[str, Any], topics: Sequence[Dict[str, Any]]) -> List[str]:
    """G: the rows round 1 left ungraded in the chosen topics' Sezione or Capo (state["reserve"]) graded now; each graded
    2 or more joins its topic (an article of it, matched) and the session's rows. The labels added."""
    from . import defensive_generation as dg
    units = {t.get("unit") for t in topics if t.get("unit")}
    reserve = _restored_rows(state.get("reserve"))
    mine = [r for r in reserve if r.get("_unit") in units]
    if not mine:
        return []
    analysis = _restored_analysis(state["analysis"])
    limits = {"graded": True}
    with dg.grading_limits(limits):
        graded = dg._filter_applicable_articles(state.get("text") or "", state.get("request") or "", mine, analysis)
    added = []
    for row in graded:
        grade = row.get("_grade")
        topic = next((t for t in topics if t.get("unit") == row.get("_unit")), None)
        if not isinstance(grade, int) or grade < 2 or topic is None or not row.get("_article"):
            continue
        label = _label(_key(row["_article"]))
        if label in topic.get("articles") or []:
            continue
        planned = int(topic.get("planned") or len(topic.get("articles") or []))
        topic["articles"] = list(topic.get("articles") or [])[:planned] + [label] + list(topic.get("articles") or [])[planned:]
        topic["planned"] = min(planned + 1, TOPIC_ARTICLES)
        topic["matched"] = list(dict.fromkeys(list(topic.get("matched") or []) + [label]))
        topic.setdefault("grades", {})[label] = grade
        state["rows"] = list(state.get("rows") or []) + [_compact_row(row)]
        added.append(label)
    done = {_key(r["_article"]) for r in mine if r.get("_article")}
    state["reserve"] = [r for r in state.get("reserve") or [] if not r.get("_article") or _key(r["_article"]) not in done]
    _log("answer_grading", {"candidates": len(mine), "added": added, "graded": limits.get("graded_n")})
    state.setdefault("timings", {})["graded_answer"] = limits.get("graded_n")          # v79.8 (A5)
    return added


def general_part_grading(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                         fetch: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, Any]]]] = None) -> List[str]:
    """v79.19.8 (item 6, row 97): for an accused in a penal frame (analysis_step.client_side «difesa», penal_frame) the
    records whose article is in the defence's general-part set (analysis_step.in_defence_set; v79.19.14 (c): every c.p.
    general-part article, 79.19.8's data list no more) and that hold no grade -- any source, a dropped record too -- are graded now
    (defensive_generation._filter_applicable_articles on their rows, as grade_chosen grades), the grade written on the
    record. Grading only: the general-part gate still keeps them out of the line candidates (remedy_articles.json
    unchanged), nothing else about them changes. [] when the side is not the defence, the frame not penal, or nothing is
    to grade. The labels graded.
    v79.19.10 (item 5, row 104): the decision logged on every call -- general_part_gate {graded_for_defence: {ran, why,
    side, side_why, charge, penal, held, articles, grades, graded_0, ungraded, fetched, no_row, writable}}: «why» the condition that
    stopped it (GENERAL_PART_WHY), «held» the set's records with their grades before; once graded, «graded_0» the
    articles the grader judged 0 -- it removes a grade-0 row from what it returns («grade 0 is removed»), so 79.19.8
    wrote and logged nothing for them, the page reading as if the step never ran -- and «ungraded» the ones it returned
    without a grade (the record keeps no grade either way). A record of the set with no row in the rows or the reserve
    (a listed record the build left unwritable: no text) is read from the graph first (fetch: cenni.graph_tools, as
    decompose_records reads its own; «fetched»), its row kept in state["general_part_rows"] (the opinion writer reads
    its text); «no_row» what the graph did not give either. The penal test reads the posture too («penal»: «rito»,
    «accusa», «postura»): the settled charge is set after this step (posture.mark_sides), so with no verified rito
    79.19.8's test read an empty charge and stopped on every first answer. v79.19.15 (item 4): a record the build
    left «non scrivibile» (no grade then) and graded 2+ now is writable (issue_records.graded_later; «writable»)."""
    from . import analysis_step, case_frame, defensive_generation as dg
    records = state.get("records") or {}
    gate: Dict[str, Any] = {"ran": False, "why": ""}

    def stop(why: str) -> List[str]:
        gate["why"] = why
        _log("general_part_gate", {"graded_for_defence": gate})
        return []
    if not records:
        return stop(GENERAL_PART_WHY["records"])
    if not analysis_step.enabled():
        return stop(GENERAL_PART_WHY["step"])
    held = case_frame.held(state)
    frame = case_frame._frame(held) if held else {}
    client = (frame.get("cliente") or {}).get("nome") or (state.get("client") or {}).get("name") or ""
    try:
        roles = client_roles(state)
    except Exception:           # noqa: BLE001
        roles = []
    side, side_why = analysis_step.client_side(frame, client, roles)
    charge = str((state.get("charge") or {}).get("article") or "") if isinstance(state.get("charge"), dict) else ""
    framed = (frame.get("addebito_o_domanda") or {}).get("articolo") if isinstance(
        frame.get("addebito_o_domanda"), dict) else ""
    rito = frame.get("rito") if isinstance(frame.get("rito"), dict) else {}
    if rito.get("valore") or rito.get("intake"):          # a verified rito decides (penal_frame)
        penal = "rito" if analysis_step.penal_frame(frame, charge) else ""
    elif analysis_step.penal_frame(frame, charge or framed or ""):
        penal = "accusa"
    else:                       # no rito verified, no charge settled yet: the posture's (intake's) rito or family
        penal = "postura" if case_frame._penal_posture(posture) else ""
    gate.update(side=side, side_why=side_why, charge=charge or str(framed or ""), penal=penal,
                held={label: rec.get("grade") for label, rec in records.items()
                      if isinstance(rec, dict) and analysis_step.in_defence_set(label)})
    if side != analysis_step.SIDE_DEFENCE:
        return stop(GENERAL_PART_WHY["side"])
    if not penal:
        return stop(GENERAL_PART_WHY["penal"])
    todo = [label for label, rec in records.items() if isinstance(rec, dict) and analysis_step.in_defence_set(label)
            and not isinstance(rec.get("grade"), int)]
    if not todo:
        return stop(GENERAL_PART_WHY["graded"] if gate["held"] else GENERAL_PART_WHY["none"])
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    have.update({_key(r["_article"]): r for r in _restored_rows(state.get("reserve")) if r.get("_article")
                 and _key(r["_article"]) not in have})
    mine, no_row = [], []
    for label in todo:
        row = have.get(_key(_parse_label(label)))
        (mine if row is not None else no_row).append(row if row is not None else label)
    fetched: List[str] = []
    if no_row:                  # v79.19.10 (item 5): a record with no row -- its text from the graph
        from . import cenni
        fetch = fetch or cenni.graph_tools(_documents)[0]
        wanted = [_key(_parse_label(x)) for x in no_row]
        got = {_key(r["_article"]): r for r in _isolated("general_part_fetch", lambda: fetch(wanted), []) or []
               if r.get("_article")}
        fetched = [x for x in no_row if _key(_parse_label(x)) in got]
        mine += [got[_key(_parse_label(x))] for x in fetched]
        no_row = [x for x in no_row if x not in fetched]
        if fetched:
            state["general_part_rows"] = [_compact_row(got[_key(_parse_label(x))]) for x in fetched]
    grades: Dict[str, Any] = {}
    returned: set = set()
    writable: List[str] = []
    from . import issue_records
    if mine:
        analysis = _restored_analysis(state["analysis"])
        limits = {"graded": True}
        with dg.grading_limits(limits):
            graded = dg._filter_applicable_articles(state.get("text") or "", state.get("request") or "", mine, analysis)
        for row in graded or []:
            if not row.get("_article"):
                continue
            returned.add(_key(row["_article"]))
            if not isinstance(row.get("_grade"), int):
                continue
            label = _label(_key(row["_article"]))
            rec = records.get(label) or next((r for x, r in records.items() if _key(_parse_label(x)) ==
                                              _key(row["_article"])), None)
            if rec is not None:
                rec["grade"] = row["_grade"]
                rec["graded_for_defence"] = True
                grades[label] = row["_grade"]
                # v79.19.15 (item 4): the build's «non scrivibile» (no grade then) cleared by a grade 2+ written now
                if issue_records.graded_later(rec, row["_grade"]):
                    writable.append(label)
    sent = [_label(_key(r["_article"])) for r in mine]
    gate.update(ran=True, articles=list(grades), grades=grades, no_row=no_row, fetched=fetched, writable=writable,
                graded_0=[x for x in sent if _key(_parse_label(x)) not in returned],
                ungraded=[x for x in sent if _key(_parse_label(x)) in returned and x not in grades])
    if not grades:
        gate["why"] = GENERAL_PART_WHY["no_grade"]
    _log("general_part_gate", {"graded_for_defence": gate})
    state.setdefault("block_counters", {})["general_part_graded_for_defence"] = len(grades)
    return list(grades)


# v79.19.10 (item 5): why general_part_grading wrote no grade -- the condition, in the log
GENERAL_PART_WHY = {"records": "nessun record", "step": "passo di analisi spento (ANALYSIS_STEP)",
                    "side": "il cliente non è dalla parte della difesa", "penal": "quadro non penale",
                    "graded": "ogni articolo del set ha già un grado", "none": "nessun articolo del set tra i record",
                    "no_grade": "nessun grado scritto (graduati 0, senza grado o senza riga)"}


_CHARGED_RE = re.compile(r"a carico|indagat|imputat|convenut|ricorrent|accusat|denunciat", re.IGNORECASE)
# v60s (7): the extraction writes a convenuto as «controparte» (fact_signals._ROLE_SYNONYMS) -- with no client tagged,
# the party the action is directed at
_COUNTERPARTY_RE = re.compile(r"\bcontroparte\b", re.IGNORECASE)


def _assumed_party(state: Dict[str, Any], analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The party an answer assumes as the client when none is settled: the one the case puts a carico, convenuto or
    ricorrente (never the deceased)."""
    facts = _facts(analysis)
    dead = set(deceased(facts, case_text(state)))         # v60d: the deceased is never the client
    parties = [p for p in facts.get("parties") or [] if isinstance(p, dict) and p.get("name") and p["name"] not in dead]
    try:                        # v79.14.1 (item 1): the intake's side first -- never the counterparty «a carico» when
        _, side = intake_side(state, analysis)      # the intake reads the client as the claimant
    except Exception:           # noqa: BLE001
        side = ""
    if side in ("accused", "victim"):
        from . import intake as intake_mod
        threatening = intake_mod.threat_parties(case_text(state), "")
        sides = [(p, party_side(p, threatening)) for p in parties]
        mine = [p for p, x in sides if x == side]
        if mine:
            return mine[0]
        # never a party read on the other side: the old order among the others (a carico, controparte), else one with
        # no side read, else none (the derived role, no party assumed)
        parties = [p for p, x in sides if x not in ("accused", "victim")]
        if len(parties) != len(sides):
            return next((p for p in parties if _CHARGED_RE.search(str(p.get("role") or ""))), None) or \
                (parties[0] if parties else None)
    return next((p for p in parties if _CHARGED_RE.search(str(p.get("role") or ""))), None) or \
        next((p for p in parties if _COUNTERPARTY_RE.search(str(p.get("role") or ""))), None)      # v60s (7)


def prepare_side(state: Dict[str, Any]) -> None:
    """v60e: before the immediate answer picks its topics -- the client settled, else the one the answer will assume
    (settle_client) -- its side drives the topics' order (reside)."""
    analysis = _restored_analysis(state["analysis"])
    client = str(analysis.get("parte_assistita") or (state.get("answered") or {}).get("parte_assistita") or "")
    if not client and any(q.get("id") == "parte_assistita" for q in state.get("questions") or []):
        pick = _assumed_party(state, analysis)
        client = str((pick or {}).get("name") or "")
    if client:
        _isolated("reside", lambda: reside(state, client))


def role_reading_line(state: Dict[str, Any], assumption: str = "") -> str:
    """v79.6 (item 5): the one line saying which role the parere read and why, when nothing in the text decided it
    (intake's role_reading); "" otherwise, or when the client line already states the role (CLIENT_DERIVED)."""
    got = state.get("intake") or {}
    why = str(got.get("role_reading") or "")
    if not why or (assumption and "il parere è impostato per la parte" in assumption):
        return ""
    from . import client_position       # 79.19.40.60 (part 3): the one side line is client_position.side_line
    if client_position.always():
        return ""
    return C.fill(C.ROLE_READING, role=str(got.get("role") or "").replace("_", " "), why=why) or ""


def lawyer_method_on() -> bool:
    from . import lawyer_method
    return lawyer_method.enabled()


def derived_role(state: Dict[str, Any], analysis: Dict[str, Any]) -> str:
    """v79 (C5): the client's role the posture will use when nobody says who the client is -- intake's, else the one
    intake.resolve derives from the analysis; "" when neither has one."""
    from . import intake
    got = state.get("intake") or {}
    role = str(got.get("role") or "")
    if role in ("", intake.UNKNOWN):
        role = str((intake.resolve(got, analysis) or {}).get("role") or "") if got else ""
    return "" if role in ("", intake.UNKNOWN) else role


def settle_client(state: Dict[str, Any], analysis: Dict[str, Any]) -> Tuple[str, str]:
    """D: (the client, the line saying it was assumed). Stated or answered: (it, ""). Asked and unanswered: the party the
    case puts a carico, convenuto or ricorrente (never the first name), set in this answer's analysis only, with
    CLIENT_ASSUMED; none: ("", CLIENT_UNKNOWN). Not asked (the facts name the client): ("", ""). v79.14.0
    (CASE_FRAME): the frame's client is the client (another, answered or assumed, logged frame_conflict); a verified
    «sconosciuto» role with no frame client -- no party assumed, the honesty line (CLIENT_UNKNOWN; with a client the
    rules name, ROLE_UNKNOWN_CLIENT): neither side's wording."""
    from . import case_frame
    if case_frame.held(state) is not None:
        framed = _isolated("settle_client_frame", lambda: settle_framed(state, analysis), None)
        if framed is not None:
            return framed
    answered = (state.get("answered") or {}).get("parte_assistita")
    if answered:
        client = str(analysis.get("parte_assistita") or answered)
        return client, (known_client_line(state, analysis, client) if single_mode(state) else "")      # v60s (7)
    if not any(q.get("id") == "parte_assistita" for q in state.get("questions") or []):
        known = _client_name(analysis) if single_mode(state) else ""      # v60s (7): named by the facts
        return "", (known_client_line(state, analysis, known) if known else "")
    facts = _facts(analysis)
    pick = _assumed_party(state, analysis)
    from . import client_line           # 79.19.40.69 (CLIENT_LINE): the assumed party logged, not applied
    if pick is not None and client_line.log_only("assumed_party", str(pick.get("name") or "")):
        pick = None
    # v60d: after a reply that answered a question, never «Non mi hai indicato…» (the assumption is only logged);
    # v60k: a single-shot parere says it every time it is assumed (its first line)
    quiet = bool(state.get("answered_in_reply")) and not single_mode(state)
    if pick is None:
        derived = derived_role(state, analysis) if single_mode(state) and lawyer_method_on() else ""
        if derived and client_line.log_only("derived_role", derived):      # 79.19.40.69 (CLIENT_LINE)
            derived = ""
        if derived:             # v79 (C5): the method writes a parere anyway -- from the role derived, said in one line
            _log("client_settled", {"how": "derived_role", "role": derived, "line": not quiet})
            # v79.19.0 (item 4): one sentence for a side read from the facts -- the brief's banner, no question
            return "", "" if quiet else (C.fill(C.CLIENT_DEDUCED, parte=f"la parte {derived.replace('_', ' ')}")
                                         or "")
        _log("client_settled", {"how": "unknown", "line": not quiet})
        return "", "" if quiet else C.CLIENT_UNKNOWN
    label = frame_party_label(analysis, str(analysis.get(CASE_KEY) or ""), str(pick.get("role") or ""))   # v60r (5)
    role = label or str(pick.get("role") or "").strip()
    _log("party_label", {"party": pick["name"], "label": label, "extracted": pick.get("role") or ""})
    _apply_answer(facts, {"kind": "party", "names": [pick["name"]]}, pick["name"])
    analysis["parte_assistita"] = pick["name"]
    _log("client_settled", {"how": "assumed", "client": pick["name"], "line": not quiet})
    from . import party_names               # v60h (9)
    shown = party_names.label(pick["name"], str(analysis.get(CASE_KEY) or ""))
    if single_mode(state):                  # v60k: «Il parere è reso nell'interesse di X; se assisti un'altra parte…»
        line = (C.fill(C.SINGLE_SHOT_CLIENT_ROLE, client=shown, role=label) if label and label != _low(shown) else None) \
            or C.fill(C.SINGLE_SHOT_CLIENT, client=shown)                   # v60r (5): with the frame's label
        return pick["name"], "" if quiet else party_names.contract(line or "")
    return pick["name"], "" if quiet else party_names.contract(C.fill(C.CLIENT_ASSUMED, name=shown, role=role) or "")


def settle_framed(state: Dict[str, Any], analysis: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """v79.14.0: settle_client under the frame -- (client, line) when the frame decides it, None when the rules do."""
    from . import case_frame, party_names
    framed = case_frame.bound(state, "cliente")
    quiet = bool(state.get("answered_in_reply")) and not single_mode(state)
    answered = str((state.get("answered") or {}).get("parte_assistita") or "")
    if framed:
        case_frame.defer(state, "cliente", "settle_client", answered or str(analysis.get("parte_assistita") or ""))
        analysis["parte_assistita"] = framed
        if case_frame.role_unknown_held(state):
            line = C.fill(C.ROLE_UNKNOWN_CLIENT, client=party_names.label(framed, str(analysis.get(CASE_KEY) or "")))
            return framed, "" if quiet else party_names.contract(line or "")
        if case_frame.role_deduced(state):      # v79.19.0 (item 4): the side deduced from the facts, said -- no stop,
            line = deduced_client_line(state, analysis, framed)      # no question
            _log("client_settled", {"how": "frame_role_deduced", "client": framed, "line": not quiet})
            return framed, "" if quiet else line
        return framed, (known_client_line(state, analysis, framed) if single_mode(state) and not quiet else "")
    if not case_frame.role_unknown_held(state):
        if answered:
            return None
        asked = any(q.get("id") == "parte_assistita" for q in state.get("questions") or [])
        would = (str((_assumed_party(state, analysis) or {}).get("name") or "") if asked else
                 (_client_name(analysis) if single_mode(state) else ""))
        others = case_frame.counterparty_names(case_frame.held(state))
        if asked and not would:     # v79.14.1: item 1's assumption (the party on the role's side) found none -- the
            would = _client_name(analysis)      # extraction's client is what would stand: refused if a controparte
        if would and any(case_frame.same_party(would, x) for x in others):
            # a party the frame lists as controparte is never the client -- neither assumed nor read from the facts
            case_frame.conflict(state, "cliente", "settle_client", would, "")
            framed_no_client(state, analysis)
            _log("client_settled", {"how": "frame_counterparty_refused", "refused": would, "line": not quiet})
            return "", "" if quiet else C.CLIENT_UNKNOWN
        return None
    if answered:                    # the user's own words named one (the rules' client): never a side's label
        line = C.fill(C.ROLE_UNKNOWN_CLIENT, client=party_names.label(answered, str(analysis.get(CASE_KEY) or "")))
        return answered, "" if quiet else party_names.contract(line or "")
    would = (_client_name(analysis) if not any(q.get("id") == "parte_assistita" for q in state.get("questions") or [])
             else str((_assumed_party(state, analysis) or {}).get("name") or ""))
    if would:
        case_frame.conflict(state, "cliente", "settle_client", would, "")
    framed_no_client(state, analysis)
    _log("client_settled", {"how": "frame_role_unknown", "line": not quiet})
    return "", "" if quiet else C.CLIENT_UNKNOWN


def side_only_line(state: Dict[str, Any], posture: Optional[Dict[str, Any]]) -> str:
    """79.19.40.43 (part 2): the header's line when the frame is held with no client and the posture has settled a role
    -- «Il parere è scritto per la parte …» (C.CLIENT_SIDE_ONLY, the posture's role word: posture.role_label); "" with
    no frame, a failed one (its read not «ok» or nothing verified: as the flag off), a frame client, no role, or after
    a reply in the rounds (quiet, as settle_client). Logged client_settled «side_only»."""
    from . import case_frame, posture as posture_mod
    got = case_frame.held(state)
    # a frame read (not failed, some field verified) that left the client empty -- a failed frame is the flag off
    if got is None or got.get("status", case_frame.OK) != case_frame.OK or not got.get("verified") or \
            case_frame.bound(state, "cliente"):
        return ""
    if bool(state.get("answered_in_reply")) and not single_mode(state):     # quiet, as every client line
        return ""
    p = posture or {}
    role = str(p.get("role") or "")
    word = posture_mod.role_label(role, str(p.get("stage") or "")) if role not in ("", "sconosciuto", "neutro") else ""
    if not word:
        return ""
    _log("client_settled", {"how": "side_only", "role": role, "line": True})
    return C.fill(C.CLIENT_SIDE_ONLY, parte=word) or ""


def deduced_client_line(state: Dict[str, Any], analysis: Dict[str, Any], client: str) -> str:
    """v79.19.0 (item 4): the banner when the frame deduced the client's side from the facts (nothing in the text
    states it): «Il parere è impostato per <parte>, dedotto dai fatti: dimmi se assisti un'altra parte» -- the party
    its name and role word (party_names.label; the frame's role in the posture's words)."""
    from . import case_frame, party_names, posture as posture_mod
    role = case_frame.bound(state, "ruolo") or ""
    shown = party_names.label(client, str(analysis.get(CASE_KEY) or ""))
    word = posture_mod.role_label(role, case_frame.bound(state, "stadio") or "") if role else ""
    parte = f"{shown} ({word})" if word and word.lower() not in shown.lower() else shown
    return party_names.contract(C.fill(C.CLIENT_DEDUCED, parte=parte) or "")


def frame_plan(state: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """v79.14.0 (CASE_FRAME): the plan under the frame -- its parte_assistita the frame's client (none when the frame
    leaves none; never a party the frame lists as controparte), its posizione the frame role's side
    (case_frame.position: another side logged frame_conflict «plan.posizione», it loses; «sconosciuto»: none). The
    client it serves kept in state["plan_client"] (the audit's role_flip). Unchanged with no frame held."""
    from . import case_frame
    got = case_frame.held(state)
    if got is None:
        return plan
    out = dict(plan)
    who = str(out.get("parte_assistita") or "")
    framed = case_frame.bound(state, "cliente")
    if framed:
        if who and not case_frame.same_value("cliente", who, framed):
            case_frame.conflict(state, "cliente", "plan.parte_assistita", who, framed)
        out["parte_assistita"] = framed
    elif case_frame.no_client(state) or any(case_frame.same_party(who, x) for x in
                                             case_frame.counterparty_names(got) if who):
        if who:
            case_frame.conflict(state, "cliente", "plan.parte_assistita", who, "")
        out["parte_assistita"] = ""
    pos = case_frame.position(state, out.get("posizione"), "plan.posizione")
    if pos is not None:
        out["posizione"] = pos
    state["plan_client"] = str(out.get("parte_assistita") or "")
    return out


def framed_no_client(state: Dict[str, Any], analysis: Dict[str, Any]) -> None:
    """v79.14.0 (CASE_FRAME): the frame leaves no client (the honesty line) -- the extraction's client gone from this
    answer's analysis and the state's (parte_assistita, the facts' client_side), the state's client marked
    case_frame.NO_CLIENT_HOW: client_of, the plan, mark_sides and the method serve no party."""
    from . import case_frame
    for a in (analysis, state.get("analysis")):
        if not isinstance(a, dict):
            continue
        a["parte_assistita"] = ""
        facts = (a.get("fact_signals") or {}).get("facts") if isinstance(a.get("fact_signals"), dict) else None
        if isinstance(facts, dict) and facts.get("client_side"):
            facts["client_side"] = ""
    state["client"] = {"name": "", "how": case_frame.NO_CLIENT_HOW}


PARTY_SIDES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                "party_sides.json")
_PARTY_SIDES: Dict[str, Any] = {}


def party_side_words() -> Dict[str, List["re.Pattern"]]:
    """v79.14.1 (item 1): data/party_sides.json compiled -- {accused: [rx], victim: [rx]}; empty when missing."""
    if "d" not in _PARTY_SIDES:
        try:
            with open(PARTY_SIDES_FILE, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("interactive_flow: %s not read: %s", PARTY_SIDES_FILE, exc)
            raw = {}
        _PARTY_SIDES["d"] = {k: [re.compile(p, re.IGNORECASE) for p in raw.get(k) or []] for k in ("accused", "victim")}
    return _PARTY_SIDES["d"]


def party_side(party: Dict[str, Any], threatening: Sequence[str] = ()) -> str:
    """v79.14.1 (item 1): a party's side -- accused | victim | terzo | "": a party threatening to sue while demanding
    (intake.threat_parties) is the claiming side; else its role word's (intake.side_of: imputato, persona offesa,
    attore, convenuto …), else data/party_sides.json's words (debitore, creditore …); "" when nothing says."""
    name = _low(party.get("name"))
    if name and any(_low(t) and (_low(t) in name or name in _low(t)) for t in threatening or ()):
        return "victim"
    side = _party_side(party)
    if side:
        return side
    role = str(party.get("role") or "")
    hits = [k for k, rxs in party_side_words().items() if any(rx.search(role) for rx in rxs)]
    return hits[0] if len(hits) == 1 else ""


def _parties_live(state: Dict[str, Any], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    facts = _facts(analysis)
    dead = set(deceased(facts, case_text(state)))
    return [p for p in facts.get("parties") or [] if isinstance(p, dict) and p.get("name") and p["name"] not in dead]


def intake_side(state: Dict[str, Any], analysis: Dict[str, Any]) -> Tuple[str, str]:
    """v79.14.1 (item 1): (the intake's resolved role, its side) -- derived_role (the intake's, else resolve's from the
    analysis); ("", "") when none. v79.14.1: under the frame (CASE_FRAME) its verified role -- a verified «sconosciuto»
    reads no side (the honesty line: neither side's wording)."""
    from . import case_frame, intake as intake_mod
    if case_frame.role_unknown_held(state):
        return "", ""
    role = derived_role(state, analysis)
    return role, intake_mod.side_of(role)


def case_frame_client(state: Dict[str, Any]) -> str:
    """v79.14.1: the client the verified case frame binds (CASE_FRAME on, its «cliente» verified); "" otherwise -- then
    item 1's rules (apply_intake_client, client_on_intake_side, plan_client) are the fallback."""
    from . import case_frame
    try:
        return str(case_frame.bound(state, "cliente") or "")
    except Exception:           # noqa: BLE001 -- unreadable: no frame client
        return ""


def client_on_intake_side(state: Dict[str, Any], analysis: Dict[str, Any], client: str, assumption: str = ""
                          ) -> Optional[Tuple[str, str]]:
    """v79.14.1 (item 1): the method's client on the intake's side. The client the answer settled (or the one the facts
    name) read on the other side (party_side: its role word, its own threat to sue) while nobody stated it -- the
    counterparty taken as client (a first read or a frame naming the counterparty as the assisted party, the assumed
    party «a carico» while the intake reads the claimant, the party_threat path) -- is replaced by the party on the
    intake's side, when the facts hold one: (client, the assumption line naming it). The user's own client (stated or
    answered) wins: the request itself says otherwise, logged. None when nothing changes. Logged (role_decision);
    state["role_check"] keeps what was read. v79.14.1: the fallback under the frame (CASE_FRAME) -- a client the
    verified frame binds is never moved (the move it would make is logged frame_conflict «client_on_intake_side» and
    loses; the frame's client is no user statement), and the party it moves to is never one the frame lists as
    controparte."""
    from . import case_frame, intake as intake_mod, party_names
    role, side = intake_side(state, analysis)
    current = client or client_of(state)
    framed = case_frame_client(state)
    stated_by_user = bool((state.get("answered") or {}).get("parte_assistita")) and not framed
    check = {"client": current, "intake_role": role, "intake_side": side, "client_side": "", "moved": False,
             "stated_by_user": stated_by_user, "frame_client": framed}
    state["role_check"] = check
    if not current or side not in ("accused", "victim"):
        return None
    case = case_text(state)
    threatening = intake_mod.threat_parties(case, "")
    parties = _parties_live(state, analysis)
    mine = next((p for p in parties if _low(p["name"]) == _low(current)), None) or {"name": current, "role": ""}
    check["client_side"] = party_side(mine, threatening)
    if not check["client_side"] or check["client_side"] == side or check["client_side"] not in ("accused", "victim"):
        return None
    if stated_by_user:
        _log("role_decision", {"won": ROLE_FROM_REQUEST, "client": current, "client_side": check["client_side"],
                               "intake_role": role, "why": "la richiesta nomina il cliente"})
        return None
    against = case_frame.counterparty_names(case_frame.held(state))
    other = [p for p in parties if _low(p["name"]) != _low(current) and party_side(p, threatening) == side
             and not any(case_frame.same_party(p["name"], x) for x in against)]
    if not other:
        _log("role_decision", {"won": ROLE_FROM_FRAME if framed else ROLE_FROM_INTAKE, "client": current,
                               "client_side": check["client_side"], "intake_role": role,
                               "why": "nessuna parte dal lato dell'intake tra i fatti"})
        return None
    new = str(other[0]["name"])
    if framed:                  # v79.14.1: the frame's client stands -- this rule's move logged, it loses
        case_frame.conflict(state, "cliente", "client_on_intake_side", new, framed)
        _log("role_decision", {"won": ROLE_FROM_FRAME, "client": current, "refused": new, "intake_role": role,
                               "why": "il cliente del quadro del caso (verificato) prevale"})
        return None
    case_ = str(analysis.get(CASE_KEY) or "")
    shown_old, shown_new = party_names.label(current, case_), party_names.label(new, case_)
    analysis["parte_assistita"] = new
    if isinstance(state.get("analysis"), dict):
        state["analysis"]["parte_assistita"] = new
    line = assumption.replace(shown_old, shown_new) if assumption and shown_old in assumption else assumption
    check.update({"client": new, "client_side": side, "moved": True, "from": current})
    _log("role_decision", {"won": ROLE_FROM_INTAKE, "client_before": current, "client": new, "intake_role": role,
                           "why": f"«{current}» è dal lato opposto al ruolo risolto ({role}): "
                                  f"il cliente è «{new}»"})
    persist_client(state, new, line or "assunta")
    return new, line


def _same_name(a: Any, b: Any) -> bool:
    a, b = _low(a), _low(b)
    return bool(a) and bool(b) and (a == b or a in b or b in a or a.split()[0] == b.split()[0])


def plan_client(state: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """v79.14.1 (item 1): with no client settled by this answer, the client the facts name (client_of) is the plan's
    -- a plan whose model wrote another party as the assisted one (the counterparty) is corrected, logged
    (role_decision). The plan. v79.14.1: the fallback -- never called when the frame binds the client (frame_plan)."""
    known = client_of(state)
    said = str(plan.get("parte_assistita") or "")
    if not known or not said or _same_name(known, said):
        return plan
    _log("role_decision", {"won": ROLE_FROM_INTAKE, "client_before": said, "client": known,
                           "why": "il piano nominava un'altra parte come assistita: vale il cliente dei fatti"})
    return {**plan, "parte_assistita": known}


def plan_party(state: Dict[str, Any], plan: Dict[str, Any], client: str) -> Dict[str, Any]:
    """The plan's assisted party: v60 (D) the client settled (stated, answered or assumed); else v79.14.1 (item 1,
    plan_client) the client the facts name over the plan's model-written party -- the fallback, never consulted when
    the verified frame binds the client (case_frame_client); then v79.14.0 (CASE_FRAME, frame_plan) the frame's client
    and position. state["method_client"]: the party the method writes for (role_flip reads it)."""
    if client:
        plan = {**plan, "parte_assistita": client}
    elif not case_frame_client(state):
        plan = plan_client(state, plan)
    if state.get("case_frame"):
        plan = _isolated("frame_plan", lambda: frame_plan(state, plan), plan) or plan
    state["method_client"] = str(plan.get("parte_assistita") or "")
    return plan


ROLE_FLIP_ROLE, ROLE_FLIP_COUNTERPARTY = "ruolo", "controparte"      # v79.14.1: role_flip's shared reasons


def role_flip_reasons(state: Dict[str, Any], posture: Dict[str, Any]) -> Tuple[List[str], int]:
    """v79.14.1 (item 1): (the role_flip reasons, role_request_wins) -- each a distinct flip, so the same flip read by
    two definitions is counted once (case_frame.audit unions its own with these): «ruolo» the method's role differing
    from the intake's resolved role (the posture's «intake_role»: the frame's under CASE_FRAME); «ruolo:<client>»
    with several clients a client's method role differing from the intake's (a role the request itself states for
    it aside: role_request_wins, allowed); «controparte» the counterparty taken as client -- the method writing for
    another party than the one settled on the intake's side, or the client read on the side opposite to the intake's
    while nobody (neither the user nor the verified frame) stated it."""
    reasons: List[str] = []
    intake_role = str(posture.get("intake_role") or posture.get("role") or "")
    if str(posture.get("role") or "") != intake_role:
        reasons.append(ROLE_FLIP_ROLE)
    request_wins = 0
    from . import intake as intake_mod
    for m in state.get("method_roles") or []:
        ref = str(m.get("intake_role") or "")
        if m.get("from") == ROLE_FROM_REQUEST:
            request_wins += int(m.get("role") != ref)
        elif ref in ("", intake_mod.UNKNOWN) or m.get("role") == ref:
            continue            # nothing to disagree with (no resolved role), or the same role
        elif ROLE_FLIP_ROLE in reasons and m.get("role") == posture.get("role"):
            continue            # v79.14.1 (review): the posture's own flip, carried to this client -- the same flip, once
        else:
            reasons.append(f"{ROLE_FLIP_ROLE}:{m.get('client')}")
    check = state.get("role_check") or {}
    if state.get("method_client") and check.get("client") and not state.get("method_roles") and \
            not _same_name(state["method_client"], check["client"]):
        reasons.append(ROLE_FLIP_COUNTERPARTY)      # the method writes for another party than the one settled
    if check.get("client_side") and check.get("intake_side") in ("accused", "victim") and \
            check["client_side"] in ("accused", "victim") and check["client_side"] != check["intake_side"] \
            and not check.get("stated_by_user") and not check.get("frame_client"):
        reasons.append(ROLE_FLIP_COUNTERPARTY)
    return list(dict.fromkeys(reasons)), request_wins


def role_counted(state: Dict[str, Any], posture: Dict[str, Any]) -> Dict[str, int]:
    """v79.14.1 (item 1): role_flip -- the distinct flips role_flip_reasons reads (must be 0); role_request_wins -- a
    client's role the request itself states, differing from the intake's (allowed, counted); role_client_moved."""
    reasons, request_wins = role_flip_reasons(state, posture)
    check = state.get("role_check") or {}
    return {"role_flip": len(reasons), "role_request_wins": request_wins,
            "role_client_moved": int(bool(check.get("moved")))}


def intake_labels(state: Dict[str, Any], case: str = "") -> Tuple[str, str]:
    """v65: (the client's label, the counterparty's) from intake's role and stage (posture.role_label,
    counterparty_label: the opposite role); ("", "") when intake did not read the role."""
    from . import posture as posture_mod
    read = state.get("intake") or {}
    role, stage = str(read.get("role") or ""), str(read.get("stage") or "")
    if not role or role == posture_mod.UNKNOWN:
        return "", ""
    civil_party = bool(posture_mod.re.search(r"\bparte civile\b", case or "", posture_mod.re.IGNORECASE))
    return posture_mod.role_label(role, stage), posture_mod.counterparty_label(role, stage, civil_party)


def known_client_line(state: Dict[str, Any], analysis: Dict[str, Any], client: str) -> str:
    """v60s (7): the single-shot first line for a client the user stated or the facts name -- with the frame's label
    (frame_party_label) when the client is the party the action is directed at (its role: _CHARGED_RE), else with the
    counterparty's (a party a carico, else the extraction's «controparte»); neither: the client alone. Logged."""
    from . import party_names
    case = str(analysis.get(CASE_KEY) or "")
    facts = _facts(analysis)
    dead = set(deceased(facts, case_text(state)))
    parties = [p for p in facts.get("parties") or [] if isinstance(p, dict) and p.get("name") and p["name"] not in dead]
    mine = next((p for p in parties if _low(p["name"]) == _low(client)), {})
    shown = party_names.label(client, case)
    line, how = None, "solo cliente"
    labels = intake_labels(state, case)         # v65: the client's role read, its opposite the counterparty's
    if mine and _CHARGED_RE.search(str(mine.get("role") or "")):
        label = labels[0] or frame_party_label(analysis, case, str(mine.get("role") or ""))
        line, how = C.fill(C.SINGLE_SHOT_CLIENT_KNOWN_ROLE, client=shown, role=label), "cliente destinatario"
    else:
        others = [p for p in parties if _low(p["name"]) != _low(client)]
        other = next((p for p in others if _CHARGED_RE.search(str(p.get("role") or ""))), None) or \
            next((p for p in others if _COUNTERPARTY_RE.search(str(p.get("role") or ""))), None)
        if other:
            label = labels[1] or frame_party_label(analysis, case, str(other.get("role") or ""))
            line = C.fill(C.SINGLE_SHOT_CLIENT_COUNTERPARTY, client=shown, party=party_names.label(other["name"], case),
                          role=label)
            how = f"controparte {other['name']}" if line else how
    line = line or C.fill(C.SINGLE_SHOT_CLIENT_KNOWN, client=shown) or ""
    _log("client_line", {"client": client, "how": how, "line": line})
    return party_names.contract(line)


def hypotheses_block(topics: Sequence[Dict[str, Any]]) -> str:
    """A: the first read's hypotheses the chosen topics anchor, for the writer (never the unanchored ones)."""
    lines = []
    for t in topics:
        for h in t.get("hypotheses") or []:
            parts = [f"istituti: {', '.join(h['institutions'])}" if h.get("institutions") else "",
                     f"da provare: {'; '.join(h['to_prove'])}" if h.get("to_prove") else "",
                     f"prove: {'; '.join(h['evidence'])}" if h.get("evidence") else ""]
            extra = "; ".join(p for p in parts if p)
            whose = f" per {h['party']}" if h.get("party") else ""          # v60e
            lines.append(f"- linea {h.get('line')}{whose}: {h.get('claim')}" + (f" ({extra})" if extra else ""))
    return (HYPOTHESES_TITLE + ":\n" + "\n".join(lines) + "\n" + HYPOTHESES_RULE) if lines else ""


HYPOTHESES_TITLE = "LINEE DEL CASO (primo esame, prima della ricerca delle norme)"
HYPOTHESES_RULE = ("Usale per impostare la strategia principale e subordinata, la linea della controparte e le prove; "
                   "affermale solo dove i fatti e le norme fornite le sostengono, altrimenti scrivi che vanno verificate.")


def _read_back(draft: str, state: Dict[str, Any], analysis: Dict[str, Any], rules: Sequence[Dict[str, Any]],
               rows: Sequence[Dict[str, Any]], rendered: str, numbers: Sequence[int], log: Dict[str, Any],
               names: Sequence[str] = ()) -> str:
    """E (readback): the sources are the case (its text, the upload, the answered questions: case_text), the articles'
    texts and the computed block; the statuses, each rule's requisites' (v60g: the record's while it is active). v60g
    (2): the case's tagged sentences and the parties' names, for the acts of a party (readback.party_acts)."""
    from . import readback
    from .plan_then_write import _code_key
    statuses: Dict[str, List[str]] = {}
    for rule in rules or []:
        code = re.sub(r"\s+", "", _code_key(str(rule["ref"][1])).lower())
        label = f"{rule['ref'][0]} {code}"
        statuses[label] = [requisite_status(x, analysis) for reqs in (rule.get("requisites") or {}).values() for x in reqs]
    sources = [case_text(state), rendered] + [str((r.get("s") or {}).get("plain_text") or "") for r in rows]
    articles, rubriche = {}, {}     # v60c: what each article provides, for the grounding check
    for r in rows:
        if r.get("_article"):
            code = re.sub(r"\s+", "", _code_key(str(r["_article"][1])).lower())
            s = r.get("s") or {}
            label = f"{r['_article'][0]} {code}"
            articles[label] = f"{s.get('titolo_articolo') or ''} {s.get('plain_text') or ''}"
            rubriche[label] = str(s.get("titolo_articolo") or "")
    return readback.read_back(draft, sources, statuses, (ANSWER_TITLES[3],), log, state.get("round1_text") or "",
                              ", ".join(str(n) for n in numbers), articles=articles, case=case_text(state),
                              rubriche=rubriche, documents=ref_documents([tuple(r["_article"]) for r in rows
                                                                          if r.get("_article")], rows),
                              sentences=state.get("sentences") or case_sentences(state),
                              parties=party_names(state, analysis, names))


def party_names(state: Dict[str, Any], analysis: Dict[str, Any], names: Sequence[str] = ()) -> List[str]:
    """v60g (2): the parties' names -- the writer's (rule_quote.party_names), the client, the extracted parties'."""
    out = [str(n) for n in names or [] if str(n or "").strip()]
    client = str((state.get("client") or {}).get("name") or analysis.get("parte_assistita") or "")
    if client:
        out.append(client)
    for p in (_facts(analysis).get("parties") or []):
        if isinstance(p, dict) and str(p.get("name") or "").strip():
            out.append(str(p["name"]))
    return list(dict.fromkeys(x.strip() for x in out if x.strip()))


def write_answer(state: Dict[str, Any], numbers: Sequence[int]) -> Tuple[str, List[Dict[str, Any]]]:
    """Step 5: the answer on the chosen topics, from the cache (no retrieval). (text, citations). v60: under a stage
    meter, one journal line [VERBOSE:interactive_answer_stages] with each stage's seconds and calls."""
    from . import lawyer_method, stage_meter
    meter = stage_meter.Meter("answer")
    with meter.active(), lawyer_method.scope():     # v70: the method's writer rules, once the posture is known
        try:
            return _write_answer(state, numbers)
        finally:
            meter.stop()
            stages = meter.as_log()
            _log("answer_stages", stages)
            state.setdefault("timings", {})["answer_stages"] = {k: v for k, v in stages.items()
                                                                 if k.endswith("_s")}      # v60k
            state["timings"]["answer_llm"] = stages.get("total_llm")                        # v79.8 (A5)


def resume_answer(state: Dict[str, Any], numbers: Sequence[int], ctx: Dict[str, Any]
                  ) -> Tuple[str, List[Dict[str, Any]]]:
    """79.19.40.69 (LINE_CHOICE): the answer's second half on the paused values (line_choice.resume) -- under a stage
    meter and the method's scope, as write_answer; the choice applied by code first (line_choice.apply)."""
    from . import lawyer_method, line_choice, stage_meter
    meter = stage_meter.Meter("answer")
    with meter.active(), lawyer_method.scope():
        try:
            choice = line_choice.record(state).get("choice") or {}
            _isolated("line_choice_apply", lambda: line_choice.apply(state, ctx, choice))
            return _answer_finish(state, numbers, ctx)
        finally:
            meter.stop()
            stages = meter.as_log()
            _log("answer_stages", stages)
            state.setdefault("timings", {})["answer_stages"] = {k: v for k, v in stages.items() if k.endswith("_s")}
            state["timings"]["answer_llm"] = stages.get("total_llm")


def _write_answer(state: Dict[str, Any], numbers: Sequence[int]) -> Tuple[str, List[Dict[str, Any]]]:
    """79.19.40.69 (LINE_CHOICE): the answer in two halves -- _answer_prepare (up to the line step, included) and
    _answer_finish (from step_aside_if_no_line to the writer). With LINE_CHOICE on the lawyer may be offered the lines
    between them (line_choice.after_step: the offer, ("", []) and the state paused); off: the two halves in a row,
    as .68's one function. CLIENT_LINE with LINE_CHOICE: a client the frame does not show is asked first
    (client_line.before_prepare), through the same pause."""
    from . import line_choice
    if line_choice.enabled():
        from . import client_line
        asked = _isolated("client_line_ask", lambda: client_line.before_prepare(state, numbers), None)
        if asked is not None:
            return asked
    ctx = _answer_prepare(state, numbers)
    if "done" in ctx:
        return ctx["done"]
    if line_choice.enabled():
        paused = _isolated("line_choice", lambda: line_choice.after_step(state, numbers, ctx), None)
        if paused is not None:
            return paused
    return _answer_finish(state, numbers, ctx)


ANSWER_CARRIED = (
    "all_rows", "alternatives_done", "analysis", "analysis_p", "articles", "asked_blocks", "assumption", "beyond",
    "cap", "cap_dropped", "case", "client", "dead", "documents", "fit_on", "grounds", "lang", "offence_facts",
    "offences", "plan", "plan_skipped", "planned", "posture", "records", "refs", "rendered", "rites", "rows",
    "single", "t0", "tool_rows", "topics", "verified", "who",
)   # 79.19.40.69: what _answer_prepare hands _answer_finish


def _answer_prepare(state: Dict[str, Any], numbers: Sequence[int]) -> Dict[str, Any]:
    """79.19.40.69: _write_answer up to the line step (included) -- {"done": (text, citations)} when the answer ends
    there, else its values for _answer_finish (ANSWER_CARRIED)."""
    from .stage_meter import mark
    from . import (defensive_generation as dg, plan_then_write as ptw, render_computed, repetition_guard, rule_quote,
                   text_tidy)
    t0 = time.time()
    state.pop("method_refused", None)       # v75: each answer decides it again
    state.pop("method_refused_lines", None)     # v79.10.1 (A1): likewise
    state.pop("method_refused_clients", None)   # v79.10.1 (A1, review): likewise
    for key in ("method_refused_reason", "method_refused_article", "method_refused_why", "method_aside",
                "method_dropped"):              # v79.19.4 (rule 3): the hypotheses dropped at this answer's decomposition
        state.pop(key, None)                    # v79.19.3 (row 76): likewise -- each answer's own step-aside record
    for key in ("method_roles", "role_check", "method_client", "role_flip_reasons"):     # v79.14.1 (item 1): each
        # answer reads them anew
        state.pop(key, None)
    state.pop("count_sentences_source", None)   # v79.14.1 (item 8): the count sentences this answer dropped at source
    state.pop(PASSAGE_CACHE_KEY, None)          # 79.19.40.46.2 (part 2): each answer chooses its passages anew
    from . import article_pairs                 # 79.19.40.48 (ARTICLE_PAIRS): each answer's own record and log
    article_pairs.begin(state)
    from . import card_checks                   # 79.19.40.50 (CARD_RESCUE, CARD_AT_FIT): likewise
    card_checks.begin(state)
    from . import distinction_notes             # 79.19.40.51 (NOTE_FACTS_EACH): likewise
    distinction_notes.begin(state)
    lang = state.get("lang") or "it"
    analysis = _restored_analysis(state["analysis"])
    topics = [state["topics"][n - 1] for n in numbers if 0 < n <= len(state.get("topics") or [])]
    if not topics:
        return {"done": (C.NO_TOPIC_TO_ANSWER, [])}
    mark("grade_chosen")
    t_grade = time.time()
    _isolated("grade_chosen", lambda: grade_chosen(state, topics))         # v60 (G): the chosen topics' rest graded
    state.setdefault("timings", {})["answer_grading_s"] = round(time.time() - t_grade, 1)
    mark("settle_client")
    if state.get("request_form") == FORM_ISTITUTI and not (state.get("answered") or {}).get("parte_assistita"):
        client, assumption = "", ""     # 79.19.40.37 (REQUEST_TYPES): the institutes form takes no side -- none assumed
    else:
        client, assumption = _isolated("settle_client", lambda: settle_client(state, analysis), ("", "")) or ("", "")
    # v79.14.1 (item 1): the client on the intake's side -- never the counterparty (a party the case reads on the other
    # side: its role word, its own threat to sue) unless the user named it (logged: which wins and why)
    moved = _isolated("client_side_check", lambda: client_on_intake_side(state, analysis, client, assumption), None)
    from . import client_line           # 79.19.40.69 (CLIENT_LINE): the move logged, not applied
    if moved and client_line.log_only("client_on_intake_side", list(moved)):
        moved = None
    if moved:
        client, assumption = moved
    if client:                  # v60e: the client's lines for the writer, the chosen topics as they are
        _isolated("reside", lambda: reside(state, client, reorder=False))
        persist_client(state, client, assumption)                           # v60f (B8)
    from . import posture as posture_mod      # v62: the client's posture (intake's rito, role, stage) and its consumers
    posture = _isolated("posture", lambda: posture_mod.of(state, analysis), None) or {}
    # v79.10.2 (B1): the client read as resisting a demand -- the defending role, never the claimant
    state.setdefault("block_counters", {})["role_resisting"] = int(bool(posture.get("resisting")))
    state["posture"] = _jsonable(posture)
    from . import request_blueprint as _bp_mod      # 79.19.40.38 (part 3c): the blueprint's stage the title's
    if _bp_mod.enabled():
        _isolated("request_blueprint_stage", lambda: _bp_mod.sync_stage(state))
        posture["stage"] = state["posture"].get("stage", posture.get("stage"))
        # 79.19.40.39 (part 2b / 3b): the blueprint client's role settled once -- the line step's side, the header and
        # the act table read it (request_blueprint.settle_role; never «neutro»)
        from . import client_position as _cp_mod      # 79.19.40.59 (part 1, CLIENT_POSITION): the record, not a reading
        if not (_cp_mod.enabled() and isinstance(state.get(_cp_mod.KEY), dict)) and \
                _isolated("request_blueprint_role", lambda: _bp_mod.settle_role(state), None):
            posture["role"] = state["posture"].get("role", posture.get("role"))
            posture["role_why"] = state["posture"].get("role_why", posture.get("role_why"))
            posture["family"] = state["posture"].get("family", posture.get("family"))     # 79.19.40.39.1 (part 2)
    from . import client_position as _cp_mod2      # 79.19.40.59 (part 1, CLIENT_POSITION): every consumer's side
    if _cp_mod2.enabled() and isinstance(state.get(_cp_mod2.KEY), dict) and \
            _isolated("client_position_settle", lambda: _cp_mod2.settle(state), None):
        posture["role"] = state["posture"].get("role", posture.get("role"))
        posture["role_why"] = state["posture"].get("role_why", posture.get("role_why"))
    _log("posture", posture)
    if not client and not assumption:   # 79.19.40.43 (part 2): no client from the frame, a role settled -- the side said
        assumption = _isolated("client_side_line", lambda: side_only_line(state, posture), "") or ""
    from . import client_position as _cp60      # 79.19.40.60 (part 3, CLIENT_POSITION_ALWAYS): the one side line, from
    if _cp60.always():                          # the result, in place of every client line (the opinion's own text
        assumption = _isolated("client_position_side_line", lambda: _cp60.side_line(state), "") or ""   # takes it
        # in opinion_answer, or OPINION_NOTE's party sentence)
    from . import case_frame as case_frame_mod      # v79.19.0 (item 2): the posture's correction pass, once
    _isolated("frame_settle_posture", lambda: case_frame_mod.settle_posture(state, posture))
    # 79.19.40.42 (part 1, FRAME_BY_NUMBERS): every article of the verified charge in the rows, the pool and the records
    _isolated("charge_fetch", lambda: charge_fetch(state, posture))
    # 79.19.40.43 (part 1): no charge read where the act states one -- said, never a search line as the charge
    _isolated("charge_unread", lambda: charge_unread(state, posture))
    if article_pairs.enabled():     # 79.19.40.48 (part 1): a pair's other article brought in, before the fit
        _isolated("article_pairs_fetch", lambda: article_pairs.bring_in(state, posture))
    all_rows = _restored_rows(state.get("rows"))
    from .article_text import row_abrogated, row_misaligned     # v60c: an abrogated article is never written; v60e:
    dead = {_key(r["_article"]) for r in all_rows if r.get("_article") and (row_abrogated(r) or row_misaligned(r))}
    state["abrogated"] = abrogated_labels(all_rows)         # v79.6 (item 3): never a charge, a line, a candidate
    if card_checks.rescue_on():     # 79.19.40.50 (CARD_RESCUE): a left-out article whose card the case meets, back
        if _isolated("card_rescue", lambda: card_checks.rescue(state, posture, dead), []):
            all_rows = _restored_rows(state.get("rows"))
    from . import applicability
    if applicability.enabled():         # v79.13.0 (review): a removal the user now names, or made on other facts, back
        _isolated("fit_readmit", lambda: fit_readmit(state, posture))
    elif state.get("fit_removed") or state.get("applicability"):    # the flag off after an answer with it on: the
        _isolated("fit_clear", lambda: fit_clear(state))            # earlier judgment's effects undone
    records = state.get("records") or {}
    extra: List[str] = []
    fit_on = bool(records) and applicability.enabled()      # v79.13.0: the applicability judgment (default off)
    def judged(wanted, have):                   # v79.13.0: the step, on its own stage of the meter
        mark("applicability_fit")
        try:
            return _isolated("applicability_fit", lambda: applicability_fit(state, posture, all_rows, dead, wanted,
                                                                              have), set())
        finally:
            mark("decompose_records")
    fit_hook = judged if fit_on else None
    if fit_on:                  # an earlier answer's removals stay removed; each answer judges its candidates anew
        dead |= fit_removed_keys(state)
    if records and method_mode(state):      # v74: every record decomposed -- the charge, the alternatives, the named
        extra, fetched = _isolated("decompose_records", lambda: decompose_records(state, posture, all_rows, dead,
                                                                                    fit=fit_hook),
                                   ([], [])) or ([], [])
        all_rows = all_rows + [r for r in fetched if _key(r["_article"]) not in
                               {_key(x["_article"]) for x in all_rows if x.get("_article")}]
        # v79.19.8 (item 6, row 97): an accused's general-part records (41, 52, 55, 56, 59-62-bis c.p.) graded now --
        # grading only, they stay out of the line candidates
        _isolated("general_part_grading", lambda: general_part_grading(state, posture, all_rows), [])
    elif fit_hook is not None:  # v79.13.0: no decomposition step -- the records' candidates alone
        fit_hook([], {})
    if card_checks.rescued(state):  # 79.19.40.50 (CARD_RESCUE): a rescued record no later step drops
        _isolated("card_rescue_hold", lambda: card_checks.hold(state, "dopo il giudizio di applicabilità"))
    if fit_on:                  # v79.13.0: the «dipende» elements «da provare», on the records as decomposed now
        _isolated("applicability_force", lambda: fit_force(state))
        keys = fit_removed_keys(state)
        topics = [t for t in topics if t.get("articles") or "articles" not in t]    # one left with no article: gone
        if not topics:
            return {"done": (C.NO_TOPIC_TO_ANSWER, [])}
        all_rows = [r for r in all_rows if not (r.get("_article") and _key(r["_article"]) in keys)]
    if state.get("procedural_search"):      # 79.19.40.38 (part 2a): each search article's grade and fit, logged
        from . import read_procedural
        _isolated("procedural_search_outcome", lambda: read_procedural.outcome(state))
    mark("records_link")        # v60f: each chosen topic's requisites linked to the case's sentences, in parallel
    after_fit = _isolated("linked_after_fit", lambda: linked_after_fit(state, topics, dead), []) or []   # row 124
    if after_fit:
        extra = list(dict.fromkeys(list(extra) + after_fit))
        _log("records_linked_after_fit", {"articles": after_fit})
    _isolated("records_link", lambda: link_records(state, topics, dead, extra))
    if records:                 # v60i (2): the counterparty's articles whose elements fail are the client's argument
        _isolated("role_verdicts", lambda: role_verdicts(state))
    if records:                 # v62: each record a weapon or a threat for the client (the charge, the claim)
        _isolated("record_sides", lambda: posture_mod.mark_sides(state, posture))
    if records and fit_on:      # 79.19.37.1 (row 172): the fit on every charged record, the charge now marked
        topped = _isolated("fit_charged_topup", lambda: fit_charged_topup(state, posture, all_rows), []) or []
        waiting = (state.get("charge") or {}).get("unconfirmed") if isinstance(state.get("charge"), dict) else None
        if set(topped) & set(waiting or []):    # 79.19.40.14 (item 1): an offence judged now -- the charge anew
            _isolated("record_sides_after_fit", lambda: posture_mod.mark_sides(state, posture))
    if records:                 # v60s (1): an offence issue with no offence article left goes, with all its articles
        topics = _isolated("issue_survival", lambda: surviving_issues(state, topics, all_rows, dead), topics) or []
        if not topics:
            return {"done": (C.NO_TOPIC_TO_ANSWER, [])}
    if records:                 # v60p: each covered topic's anchor earns its §2 block
        _isolated("anchor_blocks", lambda: anchor_blocks(state, topics))
    rites = _isolated("charge_rites", lambda: charge_rites(state, posture, all_rows), []) or []     # v79.10.3 (C1)
    state["rites"] = rites              # v79.19.37 (A): the opinion's check reads the charge's table
    cap_dropped: List[Tuple[str, str]] = []
    single = single_mode(state)
    cap = SINGLE_SHOT_ARTICLES if single else TOPIC_ARTICLES          # v60k: the single-shot answer's cap
    refs = capped_refs(topics, cap=cap, records=records if records else None, dropped=cap_dropped,  # v60f (A4): by weight
                       available={_key(r["_article"]) for r in all_rows if r.get("_article")})
    refs = [r for r in refs if _key(r) not in dead]
    beyond: List[Tuple[tuple, str]] = []
    if single:                  # v60k: what the cap leaves out, each with its topic, for the «non trattate» line
        for ref in cap_dropped:
            if _key(ref) in dead or _key(ref) in {_key(r) for r, _ in beyond}:     # v60q: once, with its first topic
                continue
            topic = next((t for t in topics if _key(ref) in {_key(r) for r in _topic_refs(t, all_=True)}), {})
            beyond.append((tuple(ref), str(topic.get("title") or "")))
        _log("single_shot_cap", {"cap": cap, "planned": [_label(r) for r in refs],
                                 "beyond": [{"article": _label(r), "topic": t} for r, t in beyond]})
    all_rows = [r for r in all_rows if not (r.get("_article") and _key(r["_article"]) in dead)]
    asked_blocks = (state.get("intake") or {}).get("requested_blocks") or []
    subjects = [str(b["subject"]) for b in asked_blocks if b.get("kind") == "cenni" and b.get("subject")]
    grounds: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if subjects:                # v63: the cenni's articles, resolved once -- each an «applicazione» paragraph in §2
        grounds = _isolated("cenni_rows", lambda: cenni_rows(state, subjects, analysis, rows=all_rows), {}) or {}
    if records:                 # v64: the general part only through its own roads -- the cenni, the charge's element
        named_keys = set(user_named(state))                                              # kinds, the sanctions
        named_keys |= card_checks.rescued_keys(state)       # 79.19.40.50 (CARD_RESCUE): never held as general part
        refs = general_part_out(refs, named_keys)
        roads = _isolated("general_rows", lambda: general_rows(state, posture, grounds or {}, analysis, all_rows),
                          {}) or {}
        all_rows, refs = _isolated("general_applications", lambda: general_applications(
            state, roads, all_rows, refs, dead), (all_rows, refs)) or (all_rows, refs)
    rows = [r for r in all_rows if r.get("_article") and _key(r["_article"]) in {_key(x) for x in refs}]
    for row in rows:            # v56: no footnote marker or editorial note reaches the writer or §2
        sec = row.get("s") or {}
        row["s"] = {**sec, "plain_text": rule_quote.clean_text(sec.get("plain_text")) if sec.get("plain_text") else
                    sec.get("plain_text"), "titolo_articolo": rule_quote.clean_rubrica(sec.get("titolo_articolo"))
                    if sec.get("titolo_articolo") else sec.get("titolo_articolo")}
    tool_rows = _restored_rows(state.get("tool_rows"))
    mark("documents")
    documents = _isolated("documents", _documents, []) or []
    case = case_text(state)
    articles = dg._source_block(rows, dg._ARTICLE_CHARS)
    mark("plan")

    def page_plan() -> Tuple[Dict[str, Any], Dict[str, Any], bool]:     # 79.19.40.69: _page_plan, the answer's
        return _page_plan(state, analysis, topics, refs, case, articles, rows, tool_rows, client, posture, rites)

    # v79.19.29 (F): with the opinion writer, the page's plan is made only when the opinion path reads it
    # (page_plan_skip) -- else after a failed opinion, for the page (below)
    plan_skipped = _isolated("page_plan_skip", lambda: page_plan_skip(analysis, asked_blocks), "") or ""
    if plan_skipped:
        _log("page_plan_skipped", {"why": plan_skipped})
        state.setdefault("block_counters", {})["page_plan_skipped"] = 1
        plan = plan_party(state, {"questioni": []}, client)       # the client fields, without the model's plan
        plan, analysis_p = ptw.for_the_plan(plan, analysis)
        planned = False
    else:
        plan, analysis_p, planned = page_plan()
    who = f"{plan.get('parte_assistita') or ''} {plan.get('posizione') or ''}".strip() or party(analysis)
    from . import procedural_facts
    offences = _offences(topics, rows)
    focus_log: Dict[str, Any] = {}
    alternatives_done: Optional[Dict[str, Any]] = None
    if records and any(b.get("kind") == "alternative" for b in asked_blocks):
        def write_early(jobs_):         # v64: the alternatives written before §4 -- their verdicts decide its lines
            return ptw.write_sections(plan, jobs_, lang, dg._refs_in(case), documents, rows + tool_rows, case,
                                      context=ptw.statement_context(analysis_p), sections_note="")
        alternatives_done = _isolated("alternatives_written", lambda: write_alternatives(
            state, all_rows, case, write_early), None)
    if records:                 # v63: the charged articles and (v64) the alternatives that fit, never a rejected one
        offences, focus_log = posture_mod.procedure_offences(
            records, offences, alternatives_done["fits"] if alternatives_done else None)
        if focus_log:
            _log("procedure_offences", focus_log)
    offence_facts = procedure_facts_for(state, offences, rows, all_rows)       # 4 Dec review (row 170); v60h (1)
    # v79.19.30: the offences' procedibilità as the block renders it, for the opinion's reconciliation
    state["offence_procedure"] = {n: {"rubrica": r, "facts": offence_facts[n]} for n, r in offences
                                  if n in offence_facts}
    analysis_p = {**analysis_p, "posture": posture,     # v62: §4 by the stage (render_computed.stage_blocks)
                  "rites": rites,                       # v79.10.3 (C1): §8's riti, the charge's
                  "own_analysis": own_analysis(state, topics),   # v60p: §4's terms by the parere's own
                  "offences": offences,          # v58 (J): §4's delitti
                  "procedure_focus": [n for n, _ in offences] if focus_log else [],      # v63: the charge's, the table's
                  "charge_stated": any(r.get("charged") for r in records.values()),     # v64: no querela term then
                  "special_signals": special_signals(state),       # v65: a special law's term lines need its domain
                  "offence_facts": offence_facts,              # v60 (C): from the text; v60h (1): with the statuses
                  "topic_refs": _matched_refs(topics),                       # v59: the mediation of the topics' matter
                  "listed_topics": [{"title": t.get("title"), "articles": t.get("articles"), "source": t.get("source"),
                                     **({"grades": t["grades"]} if t.get("grades") else {})}
                                    for t in state.get("topics") or []]}     # v59: §4's terms, the listed topics' only;
                                                                             # v60g (5): by their articles graded 2+
    if render_computed.store_only(analysis_p) and render_computed.mediation_rito(posture):   # v60h (2); v75: intake's
        listed = _isolated("mediation_list", lambda: render_computed.listed_mediation(analysis_p), None)
        if listed is not None:
            analysis_p = {**analysis_p, "fact_signals": {**_signals(analysis_p), "mediation": {
                k: v for k, v in listed.items() if k != "matters"}}}
            _log("mediation_list", listed)
        labour = _isolated("labour_list", lambda: render_computed.labour_of(analysis_p), None)    # v60i (9)
        if labour is not None and (labour.get("matter") or labour.get("refused")):     # .29 (part 1): refused too
            _log("labour_list", labour)
    store_terms = _isolated("store_terms", lambda: store_terms_for(posture, analysis_p, all_rows), {}) or {}
    analysis_p = {**analysis_p, "store_terms": store_terms}        # v66: §4's terms are the store's
    from . import case_frame as _cf_req     # 79.19.40.44 (part 5b): «Nel caso:» never quotes the request
    analysis_p["request_sentences"] = _isolated("request_sentences", lambda: _cf_req.request_texts(state), []) or []
    if frame_charged(state) or ((state.get("charge_fetch") or {}).get("missing")):      # 79.19.40.42 (part 1)
        # 79.19.40.44 (part 1): «che il corpus non contiene» only for a text the corpus lacks; an article of a text
        # it holds that was not read, named as not read; a repealed one as repealed
        gone = (state.get("charge_fetch") or {}).get("missing") or []
        analysis_p = {**analysis_p, "charge_missing": [m["article"] for m in gone
                                                       if m.get("kind", "not_in_corpus") == "not_in_corpus"],
                      "charge_not_read": [m["article"] for m in gone if m.get("kind") in CHARGE_UNREAD_KINDS],
                      "charge_abrogated": [m["article"] for m in gone if m.get("kind") == "abrogated"],
                      "frame_charged": frame_charged(state),
                      "charge_unread": bool(state.get("charge_unread"))}         # 79.19.40.43 (part 1)
    mark("render")
    rendered = render_procedure(state, analysis_p, who, single)
    # v79.15.0 (build B, ANALYSIS_STEP): the verified analysis step -- after the frame and applicability_fit, on the
    # records as decomposed and linked; its view decides the method's §1, §4's tables, §6, §9, the counts and the
    # answers' line (None: the flag off -- 79.14.3's rendering; no records: the step has no input, «da determinare»)
    verified = None
    state.pop("rulings_check", None)        # v79.19.33: the check may run before the step (step_rulings)
    state.pop("rulings_funnel", None)       # 79.19.40.30 (part 3a): this answer's own
    state.pop("rulings_on_rule", None)      # 79.19.40.30 (part 3b): the writer's, this answer's own
    state.pop("fit_feed_before", None)      # 79.19.40.45 (part 1a): this answer's own
    state.pop("charge_alternatives", None)
    if card_checks.rescued(state):  # 79.19.40.50 (CARD_RESCUE)
        _isolated("card_rescue_hold", lambda: card_checks.hold(state, "prima del passo della linea"))
    if analysis_flag():
        if opinion_flag():          # v79.19.33 (RULINGS_REASONING): the rulings on the step's likely lines, checked
            mark("rulings_check")   # against the case before it -- a kept one's rule an element the step may take
            _isolated("rulings_before_step", lambda: step_rulings(state, all_rows, case))
        from . import fit_feed
        if opinion_flag() and fit_feed.before_line_on():
            # 79.19.40.45 (part 1a, LINE_FROM_APPROVED; 2b, CHARGE_GUESS_OPEN): the fit fed before the line step for
            # every source that does not need the line -- its verdicts are the line step's (line_candidates)
            mark("fit_feed_before")
            all_rows = list(all_rows) + list(_isolated("fit_feed_before", lambda: fit_feed.before_line(
                state, posture, all_rows, dead), []) or [])
        mark("analysis_step")
        from . import analysis_step         # a step that raised: the leading line «da determinare», never the old one
        verified = _isolated("analysis_step", lambda: analysis_step_run(state), None) or analysis_step.view(None, None)
    return {"all_rows": all_rows, "alternatives_done": alternatives_done, "analysis": analysis,
            "analysis_p": analysis_p, "articles": articles, "asked_blocks": asked_blocks, "assumption": assumption,
            "beyond": beyond, "cap": cap, "cap_dropped": cap_dropped, "case": case, "client": client, "dead": dead,
            "documents": documents, "fit_on": fit_on, "grounds": grounds, "lang": lang,
            "offence_facts": offence_facts, "offences": offences, "plan": plan, "plan_skipped": plan_skipped,
            "planned": planned, "posture": posture, "records": records, "refs": refs, "rendered": rendered,
            "rites": rites, "rows": rows, "single": single, "t0": t0, "tool_rows": tool_rows, "topics": topics,
            "verified": verified, "who": who}


def _answer_finish(state: Dict[str, Any], numbers: Sequence[int], ctx: Dict[str, Any]
                   ) -> Tuple[str, List[Dict[str, Any]]]:
    """79.19.40.69: _write_answer from step_aside_if_no_line to the writer, on _answer_prepare's values (ctx; after a
    pause, line_choice.restored: the state's)."""
    from .stage_meter import mark
    from . import defensive_generation as dg, plan_then_write as ptw
    from . import article_pairs, card_checks, distinction_notes
    (all_rows, alternatives_done, analysis, analysis_p, articles, asked_blocks, assumption, beyond, cap,
      cap_dropped, case, client, dead, documents, fit_on, grounds, lang, offence_facts, offences, plan,
      plan_skipped, planned, posture, records, refs, rendered, rites, rows, single, t0, tool_rows, topics, verified,
      who) = (ctx[k] for k in ANSWER_CARRIED)

    def page_plan() -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        return _page_plan(state, analysis, topics, refs, case, articles, rows, tool_rows, client, posture, rites)

    if analysis_flag():
        _isolated("step_aside_if_no_line", lambda: step_aside_if_no_line(state, verified), False)   # v79.19.4 (rule 3)
        from . import established       # 79.19.40.46 (part 3c): the qualification, in the computed part
        qualification = established.printed_qualification(state)
        if qualification:
            analysis_p = {**analysis_p, established.QUALIFICATION_KEY: qualification}
            rendered = render_procedure(state, analysis_p, who, single)
    # 79.19.40.15 (item 1): no charge confirmed and the step leading with an offence -- the procedural block (exposure,
    # riti, art. 131-bis c.p., procedibilità) computed on that lead, printed as the opinion's hypothesis; the exposure's
    # source logged in every case (procedure_exposure)
    # 79.19.40.28 (part 3, NO_LEAD_NO_EXPOSURE): the line step ended with no valid lead -- no pena, no riti, no
    # tenuità: never computed on an article from «others» or any other fallback; one line says they depend on the
    # qualification of the fact (render_computed.NO_LEAD_LINE)
    state.pop("no_lead_exposure", None)
    unled = _isolated("no_lead_exposure", lambda: lead_unsettled(state, verified, posture), "") or ""
    # 79.19.40.29 (part 3, ATTEMPT_EXPOSURE): the valid lead offence attempted -- the block on the attempt's range
    state.pop("attempt_lead", None)
    attempt = "" if unled else (_isolated("attempt_lead", lambda: attempt_lead(state, verified, posture), "") or "")
    if attempt:
        state["attempt_lead"] = attempt
    on_lead = None
    if not unled:
        on_lead = _isolated("procedure_on_lead", lambda: procedure_on_lead(state, verified, posture, all_rows,
                                                                            offences, attempt=attempt), None)
    if unled:
        from . import render_computed
        lead_art = str((((verified or {}).get("analysis") or {}).get("linea_principale") or {}).get("articolo") or "")
        state["no_lead_exposure"] = {"why": unled, "lead": lead_art}
        _log("no_lead_exposure", {"why": unled, "lead": lead_art,
                                  "status": str((state.get("analysis_step") or {}).get("status") or ""),
                                  "rites_dropped": [x.get("id") for x in rites or []],
                                  "charge": str((rites[0].get("charge") if rites else "") or "")})
        _log("procedure_exposure", {"source": EXPOSURE_NONE, "article": "", "lead": lead_art,
                                    "why": f"no_valid_lead: {unled}"})
        state.setdefault("block_counters", {})["procedure_exposure_lead"] = 0
        rites = []
        state["rites"] = []
        analysis_p = {**analysis_p, "rites": [], render_computed.NO_LEAD_KEY: True}
        rendered = render_procedure(state, analysis_p, who, single)
    if _isolated("lead_without_figures", lambda: lead_without_figures(state, verified, posture, rites, on_lead,
                                                                       unled), None) is not None:
        from . import render_computed       # 79.19.40.46.2 (part 3, STATED_ONLY): the line for a lead with no figures
        analysis_p = {**analysis_p, "rites": [], render_computed.NO_LEAD_KEY: True}
        rendered = render_procedure(state, analysis_p, who, single)
    if on_lead:
        rites = on_lead["rites"]
        state["rites"] = rites
        offences = on_lead["offences"]
        offence_facts = procedure_facts_for(state, offences, rows, all_rows)
        state["offence_procedure"] = {n: {"rubrica": r, "facts": offence_facts[n]} for n, r in offences
                                      if n in offence_facts}
        analysis_p = {**analysis_p, "rites": rites, "offences": offences, "offence_facts": offence_facts,
                      "procedure_focus": [], "hypothesis_lead": on_lead["lead"]}
        rendered = render_procedure(state, analysis_p, who, single)
    if attempt and not on_lead:     # 79.19.40.29 (part 3): a stated charge that is the attempted lead -- on the attempt
        again = _isolated("attempt_rites", lambda: attempt_rites(state, posture, all_rows, attempt, rites), None)
        if again is not None:
            rites = again
            state["rites"] = rites
        offence_facts = procedure_facts_for(state, offences, rows, all_rows)
        state["offence_procedure"] = {n: {"rubrica": r, "facts": offence_facts[n]} for n, r in offences
                                      if n in offence_facts}
        analysis_p = {**analysis_p, "rites": rites, "offence_facts": offence_facts}
        rendered = render_procedure(state, analysis_p, who, single)
    # 79.19.40.24 (item 1d): a penal rito's block lists the step's lead and the confirmed offences only
    listed = _isolated("procedure_offences_listed", lambda: block_offences(state, verified, posture, offences), None)
    if listed is not None:
        offences = listed
        offence_facts = procedure_facts_for(state, offences, rows, all_rows)
        state["offence_procedure"] = {n: {"rubrica": r, "facts": offence_facts[n]} for n, r in offences
                                      if n in offence_facts}
        kept = {str(n) for n, _ in offences}
        analysis_p = {**analysis_p, "offences": offences, "offence_facts": offence_facts,
                      "procedure_focus": [x for x in analysis_p.get("procedure_focus") or [] if str(x) in kept]}
        rendered = render_procedure(state, analysis_p, who, single)
    # v79.19.9 (Part 2, OPINION_WRITER): one call on the case, the live records' article texts (the step's lines first)
    # and the rendered procedural section -- the opinion, checked (opinion_writer.checks), is what the user gets
    # (opinion_answer). v79.19.10 (item 4): the page is no longer built beside it. Off: nothing called, nothing changes.
    state.pop("opinion_writer", None)
    state.pop("opinion_text", None)
    state.pop("page_text", None)
    state.pop("co_cited_lines", None)
    if state.get("request_form") == FORM_ATTO:
        # 79.19.40.37 (REQUEST_TYPES, step 3.1): an act asked -- the analysis to the line, the notes and the rulings
        # exactly as for an opinion (the co-cited anchors and the rulings check too), then its material kept for the
        # act's brief (act_drafting): no opinion written
        if opinion_flag():
            mark("co_cited_lines")
            all_rows = list(all_rows) + list(_isolated("co_cited_lines", lambda: line_anchors(
                state, verified, posture, all_rows, dead), []) or [])
            mark("rulings_check")
            _isolated("rulings_check", lambda: writer_rulings_after_step(state, verified, all_rows, case))
        state["act_material"] = {"verified": verified, "rows": list(all_rows), "case": case,
                                 "rendered": rendered or ""}
        _isolated("article_pairs_log", lambda: article_pairs.log_once(state))      # 79.19.40.48
        _isolated("card_checks_log", lambda: card_checks.log_once(state))          # 79.19.40.50
        _isolated("distinction_notes_log", lambda: distinction_notes.log_once(state))      # 79.19.40.51
        from . import judging_fixed     # 79.19.40.60 (part 2, JUDGING_FIXED): once per answer, uncut
        if judging_fixed.enabled():
            _isolated("judging_fixed_log", lambda: judging_fixed.log_once(state))
        return "", []
    if offers_act(state):       # 79.19.40.39 (part 2f): the opinion offers the act -- its material kept for the brief
        state["act_material"] = {"verified": verified, "rows": list(all_rows), "case": case,
                                 "rendered": rendered or ""}
    if opinion_flag():
        from . import opinion_writer
        mark("co_cited_lines")      # v79.19.20 (item 4): each verified line's co-cited anchors, graded and judged
        all_rows = list(all_rows) + list(_isolated("co_cited_lines", lambda: line_anchors(
            state, verified, posture, all_rows, dead), []) or [])
        # 79.19.40.39 (part 1): after the line step, the fit fed in the order of 1f (1c, grade 3, grade 2, 1d, the
        # general part) within FIT_MAX_VERDICTS; then (1g) every pool article that did not reach the fit, one line each
        from . import fit_feed
        mark("fit_feed")
        all_rows = list(all_rows) + list(_isolated("fit_feed", lambda: fit_feed.after_line(
            state, verified, posture, all_rows, dead), []) or [])
        _isolated("pool_fates", lambda: fit_feed.log_fates(state))
        mark("rulings_check")       # v79.19.20: the rulings checked against the case, before the writer and the section
        # v79.19.33: the material's articles the check before the step did not see (else, as before, all of them)
        _isolated("rulings_check", lambda: writer_rulings_after_step(state, verified, all_rows, case))
        from . import remedy_by_stage   # 79.19.40.56 (REMEDY_BY_STAGE): the stage's remedy, after the line step
        if remedy_by_stage.enabled():
            _isolated("remedy_by_stage", lambda: remedy_by_stage.prepare(state, case), None)
        from . import co_cited as _cc60, companion_lift     # 79.19.40.60 (part 4, COMPANION_BY_LIFT): every outcome
        if companion_lift.enabled() and _cc60.enabled():    # lead's anchors and their base shares, before the writer
            mark("companion_lift")
            _isolated("companion_lift", lambda: companion_lift.prepare(state, verified, all_rows), None)
        mark("opinion_writer")
        state["opinion_writer"] = _isolated("opinion_writer", lambda: opinion_writer.write(
            state, verified, all_rows, case, rendered or ""), None)
        if remedy_by_stage.enabled():   # 79.19.40.56: once per answer, uncut
            _isolated("remedy_by_stage_log", lambda: remedy_by_stage.log_once(state))
    _isolated("article_pairs_log", lambda: article_pairs.log_once(state))      # 79.19.40.48: once per answer
    _isolated("card_checks_log", lambda: card_checks.log_once(state))          # 79.19.40.50: once per answer
    _isolated("distinction_notes_log", lambda: distinction_notes.log_once(state))      # 79.19.40.51: once per answer
    from . import article_trace     # 79.19.40.15 (item 6, ARTICLE_TRACE): every article's path, uncut -- a diagnostic
    _isolated("article_trace", lambda: article_trace.write(state, verified))
    from . import judging_fixed         # 79.19.40.60 (part 2, JUDGING_FIXED): once per answer, uncut
    if judging_fixed.enabled():
        _isolated("judging_fixed_log", lambda: judging_fixed.log_once(state))
    if opinion_flag():
        # v79.19.10 (item 4): an opinion with text is the answer -- the page's method and write stages are not run
        # (records, the analysis step, render_computed and the rulings section are); a failed call: the page as today
        if state.get("opinion_writer") is not None and not state["opinion_writer"].get("text"):
            # v79.19.12 (item 2): the material handed over, logged on the page's path too (the opinion's event below)
            _log("opinion_writer", {"opinion_text": "", "material": state["opinion_writer"].get("material") or {},
                                    "error": state["opinion_writer"].get("error") or "",
                                    **{k: state["opinion_writer"].get(k) for k in WRITER_SIZE_KEYS}})
        if (state.get("opinion_writer") or {}).get("text"):
            from . import followup
            if followup.enabled():      # 79.19.40.2: what the section is rendered from, for a later fact on it alone
                state["_procedure_input"] = _jsonable({"analysis": {k: v for k, v in analysis_p.items()
                                                                    if k != "fact_signals"}, "who": who})
            done = _isolated("opinion_only", lambda: opinion_only(state, numbers, all_rows, rows + tool_rows,
                                                                  documents, case, rendered or "", t0), None)
            if done is not None:
                return done
    if plan_skipped:            # v79.19.29 (F): the opinion failed -- the page's plan after all, as without the skip
        plan, _, planned = page_plan()
    method_ctx: Optional[Dict[str, Any]] = None
    method_plan: Dict[str, Any] = {}
    method_clients = None
    if method_mode(state):      # v70: the lawyer's method -- his rules in every writer call, its context, the thesis
        from . import lawyer_method                                                       # selection (thinking on)
        lawyer_method.begin(posture.get("rito") or "", _areas(analysis))
        mark("method")
        clients = clients_of(state)             # v79.6 (item 2): more than one client -- a method per client
        state.setdefault("block_counters", {})["clients_detected"] = len(clients)       # v79.10.2 (B3)
        # v79.19.8 (item 1, row 95): the verified analysis goes INTO method_inputs / method_inputs_clients -- set on
        # each context before the objections call (method_objections inside them), so the objections argue the step's
        # line (lawyer_method.step_selection, thesis_source «step»); 79.15.0 set it here, after both had returned
        method_clients = _isolated("lawyer_method_clients", lambda: method_inputs_clients(
            state, posture, plan, topics, refs, all_rows, case, clients, verified=verified), None) if clients else None
        if method_clients:
            method_ctx, method_plan = method_clients[0][1], method_clients[0][2]
        else:
            method_ctx, method_plan = _isolated("lawyer_method_plan", lambda: method_inputs(
                state, posture, plan, topics, refs, all_rows, case, verified=verified), (None, {})) or (None, {})
        if method_ctx is not None:      # v79.8 (D1): the special commi made records of their own
            state.setdefault("block_counters", {})["special_comma_records"] = len(
                (method_ctx.get("records_view") or {}).get("special_commi") or [])
        state["ranked_trace"] = _isolated("ranked_trace", lambda: ranked_trace(state, method_ctx), []) or []
        _log("ranked_trace", state["ranked_trace"])     # v79.7 (item 3): the retrieval's top-ranked, each one's fate
        # v79.10.1 (A1): every client's selection read (client_refusal); with no norm conferring an action the why is
        # the no-action sentence -- the method steps aside to the prose answer as 79.6 did, never «Linea principale»;
        # (review) with several clients only when none has a line -- else the refused ones are said, the others kept
        items = list(method_clients) if method_clients else [("", method_ctx, method_plan)]
        refusals = _isolated("lawyer_method_refusal", lambda: [lawyer_method.client_refusal(c, p) for _, c, p in items],
                             []) if method_ctx is not None else []
        refusals = list(refusals or []) + [{}] * (len(items) - len(refusals or []))
        if verified is not None and any(refusals):      # v79.15.0 (build B): the old engine's placeholder decides
            _log("legacy_refusal_ignored", {"tesi": [r.get("tesi") for r in refusals if r]})     # nothing: logged
            refusals = [{}] * len(items)
        refusal = refusals[0] if refusals and all(refusals) else {}
        state.setdefault("block_counters", {})["no_action_prose"] = int(any(r.get("no_action") for r in refusals))
        if method_clients and not refusal and any(refusals):
            kept = [x for x, r in zip(items, refusals) if not r]
            refused = [(x[0], r) for x, r in zip(items, refusals) if r]
            state["method_refused_clients"] = lawyer_method.refused_clients_notes(refused)
            method_clients = kept if len(kept) > 1 else None
            method_ctx, method_plan = kept[0][1], kept[0][2]
            _log("lawyer_method_refused_clients", {n: {"why": "no_action" if r.get("no_action") else "placeholder",
                                                       "tesi": r["tesi"]} for n, r in refused})
        if refusal:             # v75: a placeholder thesis is a failure state -- never printed: the standard body
            state["method_refused"] = refusal["why"]                    # v76: said in the answer
            state["method_refused_lines"] = list(refusal.get("lines") or [])     # v79.10.1 (A1): kept in the prose
            # v79.19.2 (item 4): the reason in a closed vocabulary (STEP_ASIDE_REASONS) and what the method computed
            # before stepping aside -- its records, charge, lines and plan -- saved in the state (method_aside), not
            # lost with the context; no rule changes
            reason = STEP_ASIDE_NO_ACTION if refusal.get("no_action") else STEP_ASIDE_PLACEHOLDER
            state["method_refused_reason"] = reason
            charge_held = dict(state.get("charge") or {})         # v79.19.3 (row 76): the article and its rule too
            state["method_refused_article"] = str(charge_held.get("article") or "")
            state["method_refused_why"] = {k: v for k, v in charge_held.items() if k != "article"}
            state["method_aside"] = _jsonable(method_aside_record(reason, refusal, items,
                                                                  article=state["method_refused_article"],
                                                                  charge=state["method_refused_why"]))
            _log("lawyer_method_aside", state["method_aside"])
            lawyer_method.end()
            method_ctx, method_plan, method_clients = None, {}, None
            _log("lawyer_method_refused", {"why": reason, "tesi": refusal["tesi"]})
        # v79.10.7 (review): the plan's and §8's riti the method's (graded); 79.19.40.28 (part 3): none with no valid lead;
        # 79.19.40.29 (part 3): nor over the attempt's
        if method_ctx is not None and not state.get("no_lead_exposure") and not state.get("attempt_lead"):
            plan, rites, analysis_p = _isolated("method_rites", lambda: method_rites(
                plan, posture, rites, method_ctx, analysis_p), None) or (plan, rites, analysis_p)
    mark("jobs")
    analysis_p = {**analysis_p, CASE_KEY: analysis.get(CASE_KEY) or case}
    context = ptw.statement_context(analysis_p)
    named = dg._refs_in(case)
    from . import answer_ledger, citation_ledger, issue_records
    records_on = record_mode(state)
    # v60g (d): while the answer is written every status is the record's -- the jobs' rules block, the §2 status lines,
    # the checks, the read-back; (e) the ledger defers every removal to the one check run last (record_check)
    names_ = party_names_of(state)
    points = {q["id"]: open_point_fact(q, names_) for q in open_points_list(state)} if single and records_on else {}
    quals = list(state.get("qualifications") or []) if single and records_on else []      # v60l: «da verificare»
    # v60r (6): an element no fact touches is «da provare» -- v60p's «da verificare» for the anchors' silent ones is gone
    with issue_records.statuses_from(state.get("records") if records_on else None), \
            issue_records.points_from(state.get("records") if points or quals else None, points, quals):   # v60k
        jobs = _jobs(state, plan, analysis_p, rows + tool_rows, refs, topics, rendered, documents)
        glossed = glossed_refs(state, topics, analysis_p, case, section_refs(plan, rows, refs), rows)
        ledger = answer_ledger.Ledger(glossed, ref_documents(list(refs) + list(glossed), rows), defer=records_on)
        with answer_ledger.active(ledger):      # v60f: every removal after writing recorded, with the step's name
            citation_ledger.protect(list(dict.fromkeys(list(refs) + list(glossed))))     # v60f (X7): tidy's guard set
            try:
                draft = _reviewed(state, plan, analysis, analysis_p, jobs, lang, named, documents, rows, tool_rows, case,
                                  context, refs, topics, rendered, numbers, t0, planned, glossed, beyond, cap)
            finally:
                citation_ledger.protect(())
    if draft is None:
        return C.ANSWER_FAILED, []
    final = answer_ledger.sections_of(draft)
    unaccounted = ledger.unaccounted(final)
    buckets = bucket_articles(refs, glossed, draft, ledger, cap_dropped, rows,
                              state.get("records") if records_on else None,
                              _isolated("sanctions", lambda: sanction_map(section_refs(plan, rows, refs), rows), {}),
                              cap=cap)
    record_answer(state, buckets, ledger, unaccounted, numbers)
    if single:                                  # v60r (1): the record's rows go to the article citations only
        moved: Dict[str, Any] = {}
        texts = {_label(_key(r["_article"])): str((r.get("s") or {}).get("plain_text") or "") for r in all_rows
                 if r.get("_article")}
        def retry(label: str) -> str:           # v68: a named article the writer skipped, written alone
            return named_retry(state, label, texts, lambda jobs_: ptw.write_sections(
                plan, jobs_, lang, named, documents, rows + tool_rows, case, context=context, sections_note=""))
        draft, state["ledger_rows"] = _isolated("ledger_out", lambda: ledger_out(draft, state, moved, texts, retry),
                                                (draft, [])) or (draft, [])
        _log("ledger_rows", {**moved, "rows": len(state["ledger_rows"])})
    from . import party_names                   # v60h (9): a party named by role never capitalised as a name
    roles = party_names.role_names(_facts(analysis).get("parties") or [], case)
    if roles:
        lowered = party_names.lower_roles(draft, roles)
        if lowered != draft:
            _log("roles_lowered", {"roles": roles})
        draft = lowered
    if single:                                  # v60k: «Punti da precisare», v60q: at most OPEN_POINTS_MAX (0: none)
        found = _isolated("open_points", lambda: open_points(state, list(refs) + [r for r, _ in beyond]), None)
        if found and found.get("block"):
            draft = f"{draft}\n\n{found['block']}"
    if records_on:                              # v60s (4): §1 and §4 assert only what the record allows
        weak: List[Dict[str, Any]] = []
        draft = _isolated("asserted_only", lambda: asserted_only(draft, state, weak), draft) or draft
        if weak:
            _log("asserted_only", {"marked": weak})
    merged: List[str] = []                      # v60r (4): consecutive «(da verificare…)» markers, one
    draft = merged_markers(draft, merged)
    if merged:
        _log("markers_merged", {"runs": merged})
    banned: List[str] = []                      # v65: «non verificabile» nowhere -- «da verificare»
    draft = banned_words_out(draft, banned)
    if banned:
        _log("banned_words", {"rewritten": banned})
    if records:                                 # v65: a term or an amount §1 states for an article: the store's
        number_log: List[Dict[str, Any]] = []
        draft = _isolated("store_numbers", lambda: store_numbers_out(
            draft, store_numbers(all_rows), ref_documents(list(refs), all_rows), number_log), draft) or draft
        if number_log:
            _log("store_numbers", {"rewritten": [x for x in number_log if x.get("now")],
                                   "left": [x for x in number_log if not x.get("now")]})
    fragments: List[str] = []                   # v64: a paragraph left starting with «(» or a lowercase word, gone
    draft = fragment_paragraphs(draft, fragments)
    if fragments:
        _log("fragment_paragraphs", {"dropped": fragments})
    if asked_blocks:                            # v62: the explicit asks, sections in the asked order
        def write_requested(jobs_):
            return ptw.write_sections(plan, jobs_, lang, named, documents, rows + tool_rows, case, context=context,
                                      sections_note="")
        quesiti_material = _isolated("quesito_material", lambda: quesito_material(state, glossed, all_rows, rendered),
                                     "") if any(b.get("kind") == "quesito" for b in asked_blocks) else ""
        draft = _isolated("requested_sections", lambda: requested_sections(
            state, draft, asked_blocks, write_requested, analysis_p, case, grounds=grounds, rows=all_rows,
            alternatives_done=alternatives_done, quesito_material=quesiti_material or ""), draft) or draft
    if method_ctx is not None:                  # v70: his ten sections, from ours and the method plan
        from . import lawyer_method
        rest = _isolated("other_profiles", lambda: single_profiles(state, numbers, analysis), []) or []
        compose_log: Dict[str, Any] = {}
        texts_of_cenni = cenni_article_texts(grounds or {})     # v79.12.7 (item 7): a cenno's rule on its article
        for c in ([c for _, c, _ in method_clients] if method_clients else [method_ctx]):
            c["cenni_texts"] = texts_of_cenni
        if method_clients:                      # v79.6 (item 2): one §1 per client, the differing sections per client
            draft = _isolated("lawyer_method_compose", lambda: lawyer_method.compose_clients(
                answer_ledger.sections_of(draft), method_clients, rest, compose_log), draft) or draft
            # v79.10.2 (B3): the sections printed once for every client (with the note), and any printed twice (0)
            counters = state.setdefault("block_counters", {})
            counters["clients_shared_sections"] = len(compose_log.get("shared_sections") or [])
            counters["clients_sections_twice"] = len(_isolated("printed_twice", lambda: lawyer_method.printed_twice(
                draft), []) or [])
        else:
            draft = _isolated("lawyer_method_compose", lambda: lawyer_method.compose(
                answer_ledger.sections_of(draft), method_ctx, method_plan, rest, compose_log), draft) or draft
        state["output_sources"] = method_ctx.get("output_sources") or {}       # v79 (B3): the nightly's output check
        if verified is not None:                # v79.15.0 (build B): the old engine logged and compared, never printed
            _isolated("legacy_plan", lambda: legacy_plan_logged(state, [c for _, c, _ in method_clients]
                                                                if method_clients else [method_ctx]))
        # v79.12.5 (item 2): the answers kept in ten sections with no admitted claim, and §1's corpus line
        composed = [c for _, c, _ in method_clients] if method_clients else [method_ctx]
        counters = state.setdefault("block_counters", {})
        counters["no_claim_sections"] = sum(1 for c in composed if c.get("no_claim_sections"))
        counters["corpus_line"] = sum(1 for c in composed if c.get("corpus_line"))
        # v79.12.5 (item 10): §8's closed-list sentences (the ATP, the 700 lines) kept from the rule check
        counters["closed_list_kept"] = sum(int(c.get("closed_list_kept") or 0) for c in composed)
        # v79.12.7 (item 2): a circumstance called excluded the record does not exclude -- rewritten, and left (must be 0)
        counters["circumstance_exclusions_rewritten"] = sum(int(c.get("circumstance_exclusions_rewritten") or 0)
                                                            for c in composed)
        counters["circumstance_excluded_unsupported"] = sum(int(c.get("circumstance_excluded_unsupported") or 0)
                                                            for c in composed)
        # v79.12.5 (item 10): the written sentences compose's scope check still removed (the general clauses and the
        # stage table's articles are in the scope by default)
        counters["articles_out_of_scope"] = sum(int(c.get("articles_out_of_scope") or 0) for c in composed)
        # v79.12.7 (item 7): the cenni's rule statements removed and left (must be 0); the sections printing the main
        # line more than once (must be 0)
        for key in ("cenni_rules_removed", "cenni_rules_unsourced", "main_line_repeated"):
            counters[key] = sum(int(c.get(key) or 0) for c in composed)
        # v79.10.5 (E1): the thesis call's legal question naming another charge, refused (the code's on the charge)
        # v79.10.6 (E1): §1's summary too, wherever a thesis text could replace the charge
        refused = [log_.get(k) for log_ in [compose_log] + list((compose_log.get("clients") or {}).values())
                   for k in ("charge_refused", "charge_refused_summary")]
        state.setdefault("block_counters", {})["charge_thesis_refused"] = sum(1 for x in refused if x)
        # v79 (E3): compose's, «removed» -- v79.10.5 (E3): with several clients every client's, each tagged with its
        # client by compose_clients (another client's own block may keep the sentence)
        merge_removals(state, method_ctx.get("compose_removals") or [])
        _log("method_timings", {k: state.get("timings", {}).get(k) for k in ("thesis_selection_s", "writer_s")})
    if fit_on and method_ctx is None:           # v79.13.0 (review): the prose answer -- a kept named or charged norm's
        draft = _isolated("fit_prose", lambda: fit_prose(state, posture, draft), draft) or draft     # «no», printed
    # v79.10.3 (C1): no rito the charge does not admit offered anywhere (the prose path's writer, the method's §8 as
    # written) -- dropped into the ledger, «removed»; what is left counted (rites_unavailable_offered, must be 0)
    draft = _isolated("rites_out", lambda: rites_checked(state, draft, rites, method_ctx, method_clients, posture),
                      draft) or draft
    if state.get("method_refused"):             # v76: the method never steps aside silently -- the answer says so
        from . import lawyer_method
        # v79.12.1: the step-aside prose keeps Block B's grounded-rule check and prints §5 for the articles it cites
        draft = _isolated("step_aside_answer", lambda: step_aside_answer(state, draft, all_rows, case, rendered or ""),
                          draft) or draft
        draft = "\n\n".join([lawyer_method.not_applied_note(state["method_refused"])]     # v79.10.1 (A1): the
                              + list(state.get("method_refused_lines") or []) + [draft])    # missing-laws line too
    elif state.get("method_refused_clients"):   # v79.10.1 (A1, review): the clients with no line, said; the others'
        draft = "\n\n".join(list(state["method_refused_clients"]) + [draft])      # sections kept
    reading = role_reading_line(state, assumption)       # v79.6 (item 5): the role read, in one line
    if reading:
        draft = f"{reading}\n\n{draft}"
    if state.get("charge_unread"):              # 79.19.40.43 (part 1): the charge not read from the act, said
        draft = f"{CHARGE_UNREAD_HEADER}\n\n{draft}"
    if assumption:                              # v60 (D): the client assumed, said first
        draft = f"{assumption}\n\n{draft}"
    others = [C.fill(C.CLOSING_TOPIC, n=i, title=t["title"]) for i, t in enumerate(state["topics"], 1) if i not in numbers]
    others = [o for o in others if o]          # v56: no other topic, no closing (never «Oppure dimmi…» alone)
    closing = C.fill_parts(C.CLOSING, topics=C.LIST_JOIN.join(others)) if others else \
        (C.SINGLE_SHOT_CLOSING if single else "")
    if single and method_ctx is None:           # v60n: the topics not covered, one line each under «Altri profili»
        rest = _isolated("other_profiles", lambda: single_profiles(state, numbers, analysis), []) or []    # v60r (2)
        if rest:
            draft += "\n\n" + "\n".join([C.OTHER_PROFILES_TITLE, ""] + rest)
        closing = C.SINGLE_SHOT_CLOSING
    if closing:
        draft += "\n\n" + closing
    # v79.10.5 (E3): the ledger and the final text agree -- every sentence logged as removed is absent (settled)
    draft = _isolated("ledger_settle", lambda: ledger_settled(state, draft), draft) or draft
    # v79.12.5 (item 8): never a document title in the text -- each mapped special law's in its legal citation; after
    # the settle, which reads the ledger's sentences as they were written
    draft = _isolated("law_titles", lambda: law_titles_cited(state, draft, documents), draft) or draft
    # v79.12.7 (item 7): the last text step -- no element code, stance mark, internal note or headless citation left by
    # a path that bypassed compose's checks (the head, the answers, the step-aside prose) or by a later step
    method_ctxs = [c for _, c, _ in method_clients] if method_clients else ([method_ctx] if method_ctx else [])
    # v79.14.1 (item 8): never the «requisiti provati N su M» count in prose under the method -- the step-aside prose,
    # the writer's own sentences, any path; what is removed and what is left (must be 0) counted
    draft = _isolated("count_sentences_out", lambda: count_sentences_out(state, draft), draft) or draft
    draft = _isolated("text_residue", lambda: text_residue(state, draft, method_ctxs), draft) or draft
    if fit_on:                  # v79.13.0: a removed norm never in the delivered answer, whatever path printed it
        draft = _isolated("fit_removed_out", lambda: fit_removed_out(state, draft), draft) or draft
    _isolated("names_counted", lambda: names_counted(state, draft))         # v79.10.5 (E2): names left in passages
    _isolated("text_counted", lambda: text_counted(state, draft))           # v79.12.5 (items 8, 9)
    _isolated("objections_counted", lambda: objections_counted(state, draft, method_ctxs))     # v79.14.1 (item 6)
    # v79.14.1 (item 3): no c.p.a. article in a case with no administrative act against the client, whatever path
    # printed it; the amministrativo admissions counted
    draft = _isolated("admin_act_out", lambda: admin_act_out(state, draft, method_ctxs), draft) or draft
    # v79.14.1 (items 1, 2): role_flip (must be 0) and the honesty line on a code institution (must be 0)
    _isolated("role_corpus_counted", lambda: role_corpus_counted(state, draft, method_ctxs, posture))
    for n in numbers:
        state.setdefault("answers", {})[str(n)] = {"version": state.get("version"), "chars": len(draft)}
    if (state.get("opinion_writer") or {}).get("text"):     # v79.19.9 (Part 2): the opinion is the page returned --
        page = draft                                        # the page kept beside it (page_text), logged with its checks
        draft = _isolated("opinion_answer", lambda: opinion_answer(state, page, all_rows, case, rendered or ""),
                          draft) or draft
    mark("citations")
    cited = rows + tool_rows
    citations = _isolated("citations", lambda: [c for c in dg._rows_to_sources(dg._draft_sources(draft, cited, [], documents))
                                                if c.get("sections")], []) or []
    state.setdefault("timings", {})["answer_s"] = round(time.time() - t0, 1)
    _log("answer_timings", {k: v for k, v in state["timings"].items() if k.startswith("answer") or k == "records_link_s"})
    return draft, citations


def _page_plan(state: Dict[str, Any], analysis: Dict[str, Any], topics: List[Dict[str, Any]], refs: List[Any],
               case: str, articles: str, rows: List[Dict[str, Any]], tool_rows: List[Dict[str, Any]], client: str,
               posture: Dict[str, Any], rites: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """(the page's plan, the analysis as the sections read it, whether the model made it): ptw.make_plan (its
    fallback), the chosen topics fixed into it, ptw.for_the_plan, the party, the posture's act, the asks, the gated
    objections."""
    from . import plan_then_write as ptw, posture as posture_mod, render_computed
    issues = plan_inputs(state, analysis, topics, refs)    # v60f (c, M8): the chosen topics, their records, the angle
    plan_ = _isolated("plan", lambda: ptw.make_plan(case, "", analysis, articles, "", "", rows + tool_rows, {}),
                      None)
    planned_ = plan_ is not None
    if plan_ is None:
        plan_ = _fallback_plan(state, analysis, topics, _rule_refs(rows, refs))
    if issues:              # v60f (c): the plan argues the chosen topics, it never selects the issues
        from . import issue_records
        fix_log: List[Dict[str, Any]] = []
        plan_ = issue_records.fix_plan(plan_, issues, fix_log)
        _log("plan_fixed", {"issues": [i["titolo"] for i in issues], "log": fix_log})
    for key in (ptw.PLAN_ISSUES_KEY, ptw.PLAN_ANGLE_KEY):
        analysis.pop(key, None)
    plan_, analysis_p_ = ptw.for_the_plan(plan_, analysis)
    plan_ = plan_party(state, plan_, client)        # v60 (D), v79.14.1 (item 1), v79.14.0 (CASE_FRAME)
    if posture.get("entry"):    # v62: the main line's act and goal from the posture (the default cell: today's)
        plan_ = posture_mod.apply_plan(plan_, posture, rites)     # v79.10.3 (C1): the riti the charge admits
        _log("plan_posture", {"atto": plan_.get("atto"), "obiettivo": plan_.get("obiettivo")})
    blocks = (state.get("intake") or {}).get("requested_blocks") or []
    if blocks:              # v61: the explicit asks the intake read, passed through (not consumed yet)
        plan_ = {**plan_, "requested_blocks": blocks}
    if "obiezioni_norme" not in plan_:
        plan_ = _isolated("move_gated", lambda: render_computed.move_gated(plan_, analysis_p_)[0], plan_)
    return plan_, analysis_p_, planned_


def _row_text(row: Dict[str, Any]) -> str:
    s = (row or {}).get("s") or {}
    return str(s.get("plain_text") or s.get("abstract") or "")


def abrogated_labels(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """v79.6 (item 3): the labels of the rows whose article is repealed (article_text.row_abrogated: the text a repeal
    reference alone, a repeal note at its head, or a status property)."""
    from .article_text import row_abrogated
    return list(dict.fromkeys(_label(_key(r["_article"])) for r in rows or [] if r.get("_article") and row_abrogated(r)))


# v79.10.2 (B3): the second person and the role forms too -- «sei l'avvocato di X e Y», «difendi X e Y», «assisti X e
# Y», «in qualità di difensore di X e di Y»
_MULTI_CLIENT_RE = re.compile(r"\b(?i:assisto|assistiamo|assisti|assistete|difendo|difendiamo|difendi|difendete|rappresento|"
                              r"rappresentiamo|rappresenti|rappresentate|(?:lei|ella)\s+(?:assiste|difende|rappresenta)|"
                              r"(?:sono|sei|siamo|siete|(?:lei|ella)\s+è|come|quale|in\s+qualità\s+di|"
                              r"nelle\s+vesti\s+di)\s+(?:il\s+|la\s+|l['’]\s*|i\s+|gli\s+)?(?:avvocat[oaei]\s+)?(?:difensor[ei]|"
                              r"legal[ei]|avvocat[oaei])\s+(?:di\s+fiducia\s+)?di)\s+"
                              r"([A-ZÀ-Ü][\wà-ÿ'’]+)\s+(?i:e)\s+(?i:di\s+)?([A-ZÀ-Ü][\wà-ÿ'’]+)")


def clients_of(state: Dict[str, Any]) -> List[Dict[str, str]]:
    """_clients_of (below); v79.14.0 (CASE_FRAME): the rules' several clients stand when the frame's client is one of
    them and none is a party the frame lists on another side (controparte, terzo, autorità): the multi-client parere;
    otherwise they contradict the frame -- logged frame_conflict («clients_of») and lose ([]: the single-client
    parere). The frame leaving no client (case_frame.no_client): none either."""
    found = _clients_of(state)
    from . import case_frame
    got = case_frame.held(state)
    if got is None or not found:
        return found
    framed = case_frame.bound(state, "cliente")
    others = [p["nome"] for p in (got.get("frame") or {}).get("parti") or [] if p.get("lato") != "cliente"]
    clash = any(case_frame.same_party(c["name"], x) for c in found for x in others)
    if framed and any(case_frame.same_party(c["name"], framed) for c in found) and not clash:
        return found
    if framed or clash or case_frame.no_client(state):
        case_frame.conflict(state, "cliente", "clients_of", ", ".join(c["name"] for c in found), framed or "")
        return []
    return found


def _clients_of(state: Dict[str, Any]) -> List[Dict[str, str]]:
    """v79.6 (item 2): the parties the user assists, [{name, role}] -- the first read's «clienti», else the user's own
    words («Sono il difensore di Tizio e di Caio»); fewer than two: [] (the single-client parere). v79.10.2 (B3): the
    plural also in the second person and the role forms («sei l'avvocato di X e Y», «difendi X e Y», «assisti X e Y»,
    «avvocato di entrambi»), or a first read listing two parties on the same side when the request addresses both
    (same_side_clients)."""
    read = state.get("read") or {}
    case = case_text(state)
    m = _MULTI_CLIENT_RE.search(case)
    plural = bool(m) or bool(_BOTH_CLIENTS_RE.search(case))     # v79.8 (E2): only on the user's explicit plural
    if not plural:
        same = same_side_clients(read, case)
        if same:
            _log("method_clients_same_side", {"clients": [c["name"] for c in same]})
            return same
        if len([c for c in read.get("clients") or [] if isinstance(c, dict) and c.get("name")]) >= 2:
            _log("method_clients_refused", {"why": "nessun cliente plurale esplicito", "read": read.get("clients")})
        return []
    found = [c for c in read.get("clients") or [] if isinstance(c, dict) and c.get("name")]
    if len(found) < 2:
        found = [{"name": m.group(1), "role": ""}, {"name": m.group(2), "role": ""}] if m else []
    if len(found) < 2:      # v79.10.2 (B3, review): «avvocato di entrambi» -- the read's same-side parties
        found = same_side_clients(read, case, addressed=True)
    if len(found) >= 2 and adversaries(case, found[0]["name"], found[1]["name"]):
        _log("method_clients_refused", {"why": "le due parti della lite", "clients": [c["name"] for c in found]})
        return []                           # the two parties of a dispute are never both clients
    return found if len(found) >= 2 else []


_BOTH_CLIENTS_RE = re.compile(r"\b(?:difensore|difensori|legale|legali|avvocat[oaei])\s+di\s+(?:entramb[ie]|ambedue|"
                              r"tutt[ie]\s+e\s+due)\b|\b(?:assisto|assistiamo|assisti|difendo|difendiamo|difendi|rappresento|"
                              r"rappresenti|(?:lei|ella)\s+(?:assiste|difende|rappresenta))\s+(?:entramb[ie]|ambedue|"
                              r"tutt[ie]\s+e\s+due)\b", re.IGNORECASE)
# v79.10.2 (B3): the request addresses several parties at once
_ADDRESSES_ALL_RE = re.compile(r"\b(?:ciascun[oa]|ognun[oa]|entramb[ie]|ambedue|tutt[ie]\s+e\s+due|per\s+(?:i|le)\s+due|"
                               r"di\s+(?:i|le)\s+due)\b", re.IGNORECASE)
# v79.10.2 (B3, review): ... about the parties -- «per ciascuno», «ciascuno dei due», «entrambi gli imputati», never
# «per ciascuno dei due reati»: the noun after the word, when there is one, names persons
_ALL_NOUN_RE = re.compile(r"\s+(?:(?:di|dei|degli|delle|de['’]|tra|fra)\s+)?(?:(?:i|gli|le|l['’])\s*)?(?:due\s+)?"
                          r"([a-zà-ü]{3,})", re.IGNORECASE)
_PERSON_NOUN_RE = re.compile(r"(?:imputat|indagat|client|assistit|soci|coniug|eredi|convenut|attor|ricorrent|resistent|"
                             r"part[ie]$|fratell|sorell|genitor|lavorator|debitor|creditor|condebitor|person|interessat|"
                             r"societ|aziend|impres|danneggiat|vittim|offes|figl|minor|amic|loro|voi|noi|due$|quest)",
                             re.IGNORECASE)


def _addresses_all(ask: str) -> bool:
    """v79.10.2 (B3, review): the ask speaks to all the parties (_ADDRESSES_ALL_RE), its word not about things."""
    for m in _ADDRESSES_ALL_RE.finditer(ask or ""):
        noun = _ALL_NOUN_RE.match(ask, m.end())
        if not noun or _PERSON_NOUN_RE.match(noun.group(1)):
            return True
    return False


def _party_side(party: Dict[str, Any]) -> str:
    from . import intake as intake_mod
    return intake_mod.side_of(intake_mod._role_of_words(str(party.get("role") or "")))


def same_side_clients(read: Dict[str, Any], case: str, addressed: bool = False) -> List[Dict[str, str]]:
    """v79.10.2 (B3): two or more parties the first read lists (its «clienti», else its «parti») on the same side
    (intake.side_of their role: accused, victim, terzo), when the request addresses them all -- names each in its
    request (the sentences that ask: «?», an imperative, a wish -- intake's ask marks) or speaks to all of them («per
    ciascuno», «entrambi»); [] otherwise, and never two parties of the same dispute (adversaries). Review: from the
    read's «parti», the group must hold the client the read or the user already names (never its counterparties);
    addressed -- the user's explicit «avvocato di entrambi» (clients_of) -- stands for the ask's address."""
    from . import intake as intake_mod
    ask = " ".join(x for x in intake_mod.sentences(case or "") if intake_mod._ASK_MARK_RE.search(x))
    to_all = addressed or _addresses_all(ask)
    one = str(stated(case or "").get("client") or "")       # «Assisto Tizio»: one client, unless the ask speaks to all
    if one and not to_all:
        return []
    known = {str(c["name"]).split()[0].lower() for c in read.get("clients") or [] if isinstance(c, dict) and c.get("name")}
    known |= {one.split()[0].lower()} if one else set()
    for key in ("clients", "parties"):
        listed = [c for c in read.get(key) or [] if isinstance(c, dict) and c.get("name")]
        by_side: Dict[str, List[Dict[str, Any]]] = {}
        for c in listed:
            side = _party_side(c)
            if side:
                by_side.setdefault(side, []).append(c)
        for side, group in by_side.items():
            named = [c for c in group if re.search(rf"\b{re.escape(str(c['name']).split()[0])}\b", ask)]
            chosen = named if len(named) >= 2 else group if len(group) >= 2 and to_all else []
            if key == "parties" and known and not any(str(c["name"]).split()[0].lower() in known for c in chosen):
                continue                        # the known client's counterparties, never its co-clients
            if len(chosen) >= 2 and not adversaries(case, chosen[0]["name"], chosen[1]["name"]):
                return [{"name": str(c["name"]), "role": str(c.get("role") or "")} for c in chosen]
    return []
_ADVERSE_RE = r"(?:ha\s+convenuto|ha\s+citato|cita|conviene|contro|nei\s+confronti\s+di|ha\s+denunciato|ha\s+querelato|" \
              r"ha\s+sporto\s+(?:denuncia|querela)\s+(?:contro|nei\s+confronti\s+di)|chiede\s+a|agisce\s+contro)"


def adversaries(case: str, a: str, b: str) -> bool:
    """v79.8 (E2): a sentence of the case sets a against b (or b against a): one acts against the other."""
    for x, y in ((a, b), (b, a)):
        if re.search(rf"\b{re.escape(x)}\b[^.;]{{0,80}}?\b{_ADVERSE_RE}\b[^.;]{{0,40}}?\b{re.escape(y)}\b", case or "",
                     re.IGNORECASE):
            return True
    return False


ROLE_FROM_INTAKE, ROLE_FROM_REQUEST = "intake", "richiesta"
ROLE_FROM_FRAME = "quadro"         # v79.14.1: the verified case frame decided (CASE_FRAME)


def role_for_client(state: Dict[str, Any], posture: Dict[str, Any], client: Dict[str, Any], case: str = ""
                    ) -> Tuple[str, str]:
    """v79.14.1 (item 1): (the role the method uses for one of several clients, who decided it) -- the role the request
    itself states for this client (intake._current_role, intake._said_of on its name in the request: «Caio si è
    costituito parte civile», «Tizio, imputato») -- «richiesta»; else the intake's resolved role (the posture's) --
    «intake», whatever the first read's role word says (a model's word never overrides the intake). Logged
    (role_decision) when the read's word differed. v79.14.1: under the frame (CASE_FRAME) the client the verified
    frame binds takes the frame's verified role -- «quadro»; what this rule would give instead is logged frame_conflict
    («role_for_client») and loses; the other clients' roles by this rule (the fallback)."""
    from . import case_frame, intake as intake_mod
    name = str(client.get("name") or "")
    intake_role = str(posture.get("role") or "")
    text = str(state.get("request") or "") or case or case_text(state)
    stated_role = ""
    if name:
        stated_role = intake_mod._current_role(name, text)[0] or intake_mod._said_of(name, text)[0]
    read_role = intake_mod._role_of_words(str(client.get("role") or "")) if client.get("role") else ""
    if stated_role and stated_role in intake_mod.ROLES:
        role, won, why = stated_role, ROLE_FROM_REQUEST, "la richiesta dichiara il ruolo del cliente"
    elif intake_role and intake_role != intake_mod.UNKNOWN:
        role, won, why = intake_role, ROLE_FROM_INTAKE, "il ruolo risolto dall'intake"
    elif case_frame.bound(state, "ruolo") == intake_mod.UNKNOWN:
        # v79.14.1 (review): the verified frame reads the role «sconosciuto» -- no client takes a side's wording (79.14.0)
        role, won, why = intake_mod.UNKNOWN, ROLE_FROM_FRAME, "il quadro del caso (verificato) non decide il ruolo"
    else:           # no intake role: the read's word, as before (nothing to disagree with)
        role, won, why = (read_role if read_role in intake_mod.ROLES else intake_role), ROLE_FROM_INTAKE, \
            "nessun ruolo dall'intake: la parola della prima lettura"
    framed_client, framed_role = case_frame_client(state), case_frame.bound(state, "ruolo")
    if framed_client and framed_role and name and case_frame.same_value("cliente", name, framed_client):
        if role and role != framed_role:
            case_frame.conflict(state, "ruolo", "role_for_client", role, framed_role)
        role, won, why = str(framed_role), ROLE_FROM_FRAME, "il ruolo del quadro del caso (verificato)"
    if read_role and read_role != role or stated_role or won == ROLE_FROM_FRAME and read_role:
        _log("role_decision", {"client": name, "role": role, "won": won, "why": why, "intake_role": intake_role,
                               "read_role": read_role, "request_role": stated_role})
    return role, won


def method_role(state: Dict[str, Any], posture: Dict[str, Any], client: Dict[str, Any], case: str = ""
                ) -> Dict[str, Any]:
    """v79.14.1 (item 1): one client's entry of state["method_roles"] -- {client, role, intake_role, from}: its role and
    who decided it (role_for_client), and the role it is checked against (role_flip_reasons). v79.14.1 (review): that
    reference is the frame's for the client the verified frame binds (or the frame's verified «sconosciuto»), the
    intake's resolved role (the posture's «intake_role») for the others -- never the posture's role itself, which a
    later step may have flipped (that flip is the posture's «ruolo» reason, counted once)."""
    role, won = role_for_client(state, posture, client, case)
    ref = role if won == ROLE_FROM_FRAME else str(posture.get("intake_role") or posture.get("role") or "")
    return {"client": str(client.get("name") or ""), "role": role, "intake_role": ref, "from": won}


def method_inputs_clients(state: Dict[str, Any], posture: Dict[str, Any], plan: Dict[str, Any],
                          topics: Sequence[Dict[str, Any]], refs: Sequence[tuple], rows: Sequence[Dict[str, Any]],
                          case: str, clients: Sequence[Dict[str, str]], verified: Optional[Dict[str, Any]] = None
                          ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """v79.6 (item 2): one method per client -- each with its posture (its role when the read gives one), its records'
    sides and charge marked on the clauses that name it (posture.client_text: another client's offence never enters
    its charge), its candidates, its thesis call and its objections call; the rulings record is built once and shared.
    Cost per extra client: the thesis call (one request, n samples), its argument binding review, the objections call
    and its reply binding review -- four calls, five with circumstances to grade. [(name, ctx, plan)]."""
    import copy
    from . import intake as intake_mod, posture as posture_mod
    names = [c["name"] for c in clients]
    out: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    record: Optional[Dict[str, Any]] = None
    counts: Dict[str, Any] = {}
    shadows: Dict[str, Any] = {}
    articles: List[str] = []
    method_roles: List[Dict[str, Any]] = []
    state["method_roles"] = method_roles            # v79.14.1 (item 1): each client's method role, the counter's
    for c in clients:
        view = {**state, "records": copy.deepcopy(state.get("records") or {}),
                "client_scope": {"name": c["name"], "others": [x for x in names if x != c["name"]]},
                "case_id": f"{state.get('case_id') or 'caso'}_{re.sub(r'[^A-Za-z0-9]+', '_', c['name'])}"}
        view.pop("schema_shadow", None)     # v79.11: the client's own shadow admission only (method_inputs sets it)
        # v79.14.1 (item 1): the client's role is the intake's resolved role (the posture's) unless the request itself
        # states this client's role -- never the first read's word alone (role_for_client: logged, which wins and why)
        entry = method_role(state, posture, c, case)
        role, won = entry["role"], entry["from"]
        posture_c = {**posture, "role": role, "role_from": won}
        method_roles.append(entry)
        posture_mod.mark_sides(view, posture_c)
        ctx, mplan = method_inputs(view, posture_c, {**plan, "parte_assistita": c["name"]}, topics, refs, rows, case,
                                   shared_record=record, with_objections=False, verified=verified)
        record = record if record is not None else view.get("rulings_record")
        counts[c["name"]] = view.get("thesis_counts") or {}
        if isinstance(view.get("schema_shadow"), dict):         # v79.11 (6): ELEMENT_SCHEMAS only
            shadows[c["name"]] = view["schema_shadow"]
        articles += list(view.get("candidate_articles") or [])
        out.append((c["name"], ctx, mplan))
    # v79.8 (A4): the clients' objections calls (each with its reply binding review) are independent -- concurrently
    out = [(name, ctx, mplan) for (name, ctx, _), mplan in zip(out, concurrently(
        [(lambda ctx=ctx, mplan=mplan: method_objections(ctx, mplan)) for _, ctx, mplan in out]))]
    said = False                # v79.12.1: the missing-laws line once per answer -- the first client's §1 only
    for _, ctx, _ in out:
        if ctx.get("missing_laws"):
            if said:
                ctx["missing_laws"] = {}
            said = True
    state["thesis_counts_by_client"] = counts
    from . import penal_lines           # (review, v79.12.7 item 3): each client's view absorbed its titles; the state's
    for _, ctx, _ in out:               # records (the flow's own paths) the same
        if ctx.get("absorbed"):
            penal_lines.absorb_into(state.get("records"), {"absorbed": ctx["absorbed"]})
            ctx["flow_records"] = state.get("records")
    if shadows:
        state["schema_shadow_by_client"] = shadows
    state["candidate_articles"] = list(dict.fromkeys(articles))
    if record is not None:
        state["rulings_record"] = record
    _log("method_clients", {"clients": names, "counts": counts})
    return out


def procedure_facts_for(state: Dict[str, Any], offences: Sequence[Tuple[str, str]], rows: Sequence[Dict[str, Any]],
                        all_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The procedural block's offences' facts (offence_facts_of) -- with records, each d'ufficio condition with its
    record status (v60h (1)) and the ones the case frame settles (v79.19.30), logged «procedibilita»."""
    from . import procedural_facts
    records = state.get("records") or {}
    offence_facts = attempt_marked(state, offence_facts_of(offences, rows, all_rows))
    if not records:
        return offence_facts
    offence_facts = {n: procedural_facts.with_statuses(f, (records.get(offence_label(n)) or {}).get("procedibilita")
                                                       or [])
                     for n, f in offence_facts.items()}
    # v79.19.30: a condition the case frame settles (an employee: art. 61 n. 11; a charged 625) «provato»
    offence_facts = _isolated("procedibilita_frame", lambda: frame_settled_facts(state, offence_facts),
                              offence_facts) or offence_facts
    _log("procedibilita", {offence_label(n): {"esito": f.get("ufficio_esito") or "", "condizioni": [
        {"comma": c.get("comma"), "text": c.get("text", "")[:160], "status": c.get("status"), "why": c.get("why"),
         **({"by": c["by"]} if c.get("by") else {})}
        for c in f.get("ufficio_condizioni") or []]} for n, f in offence_facts.items() if f.get("querela")})
    return offence_facts


def attempt_marked(state: Dict[str, Any], offence_facts: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """79.19.40.29 (part 3): the attempted lead's offence facts marked «attempt» (procedural_facts.line names it as
    attempted, with the attempt's pena); the others as they are."""
    attempt = str(state.get("attempt_lead") or "")
    number = _parse_label(attempt)[0] if attempt else ""
    if number and number in (offence_facts or {}):
        return {**offence_facts, number: {**offence_facts[number], "attempt": True}}
    return offence_facts


def attempt_lead(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any]) -> str:
    """79.19.40.29 (part 3, ATTEMPT_EXPOSURE): the step's lead when it is an offence the step states attempted
    («tentato» true) and a valid lead (lead_unsettled ""); "" otherwise or with the switch off. Logged
    «attempt_exposure» {article}."""
    from . import lawyer_method
    if not lawyer_method.attempt_exposure() or lead_unsettled(state, verified, posture):
        return ""
    lead = (((verified or {}).get("analysis") or {}).get("linea_principale") or {})
    art = str(lead.get("articolo") or "")
    if lead.get("tentato") is not True or not lead_offence(art, posture):
        return ""
    _log("attempt_exposure", {"article": art})
    return art


def attempt_rites(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]], attempt: str,
                  rites: Sequence[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """79.19.40.29 (part 3): a stated charge's riti (charge_rites) again on the attempt's range when the charge is the
    attempted lead's article; None when it is another article or they already are."""
    from . import lawyer_method
    if not rites or rites[0].get("attempt") or _key(_parse_label(str(rites[0].get("charge") or ""))) != \
            _key(_parse_label(attempt)):
        return None
    records = state.get("records") or {}
    circ = lawyer_method.circumstance_records(lawyer_method.circumstance_candidates(case_text(state), records,
                                                                                    posture or {}))
    return lawyer_method.charge_rites(records, rows, posture, article=attempt, circumstances=circ, attempt=True)


def render_procedure(state: Dict[str, Any], analysis_p: Dict[str, Any], who: str, single: bool) -> str:
    """The procedural block (render_computed.render) -- in the single-shot form its open points' wording (v60k) and
    its «il caso non dice …» lines once (79.19.38 (C2))."""
    from . import render_computed
    rendered = _isolated("render_computed", lambda: render_computed.render(analysis_p, who), state.get("rendered")) or ""
    if single:
        rendered = open_points_wording(rendered)
        once = _isolated("unknown_once", lambda: unknown_once(rendered), None)
        if once is not None and once[1]:
            rendered = once[0]
            _log("repetition_removed", {"where": "computed", **once[1]})
    return rendered


# 79.19.40.15 (item 1), 79.19.40.16 (item 3): who set the procedural block's exposure (procedure_exposure's «source»),
# in this order: a charge the case states, an offence the user names, the line step's leading offence, a confirmed
# hypothesis (the fit's «sì», the frame's reconstruction, a reading's charge); none of them: as before
EXPOSURE_STATED = "stated"            # the case's charge sentences, the intake's contestazione, an offence named by rubrica
EXPOSURE_USER = "user"                # an offence the user's text names (user_named), no charge stated
EXPOSURE_LEAD = "lead"                # the line step's leading offence, the opinion's hypothesis
EXPOSURE_HYPOTHESIS = "hypothesis"    # a charged record by the fit, the frame or the reading -- no stated charge
EXPOSURE_THREAT = "threat_record"     # nothing above: the first threat record (as before)
EXPOSURE_NONE = "none"                # nothing computed (no penal charge, no threat)
EXPOSURE_CHARGE = EXPOSURE_STATED     # .15's name


def lead_offence(label: str, posture: Optional[Dict[str, Any]]) -> bool:
    """79.19.40.15 (item 1): the label is an offence -- a penal posture, a c.p. delitto or contravvenzione
    (rule_quote.offence: Libro II-III) that cp_offences does not mark as no offence (posture.not_offence: a
    circumstance, a rule on competence or procedure), or a special law's offence (special_offence, 79.19.40.41-42);
    any other code's or law's article: False."""
    from . import lawyer_method, posture as posture_mod, rule_quote
    if not label or lawyer_method._family_key(posture or {}) != "penale":
        return False
    try:
        ref = _parse_label(label)
    except Exception:           # noqa: BLE001 -- an unparseable label is no offence
        return False
    if bool(ref) and rule_quote.offence(ref) and not posture_mod.not_offence(label):
        return True
    return special_offence(label)


_CODE_KEYS = ("cp", "cc", "cpc", "cpp", "cpa", "cost")


def offence_id(label: str) -> str:
    """79.19.40.42 (part 3b): an offence's id in the procedural block's list -- a c.p. article's number (as before), any
    other article's whole label (its own law: «323 d.lgs. 14/2019»), never its number alone as if of the c.p."""
    number, code = _parse_label(label)
    if not code.strip() or _key((number, code))[1] == "c.p.":
        return number
    return str(label)


def offence_label(n: Any) -> str:
    """79.19.40.42 (part 3b): the label of an offence id (offence_id) -- «640» is «640 c.p.», a law's label as it is."""
    n = str(n or "")
    return n if " " in n.strip() else f"{n} c.p."


def special_offence(label: str) -> bool:
    """79.19.40.41 (part 2a): the label is a penal law's offence -- an article of a law (not a code) that
    case_frame.is_penal holds penal (data «penal_provisions»: d.lgs. 14/2019 artt. 322-347, d.lgs. 74/2000 artt. 2-11
    …). A charge under such a law was never an offence here («lead_not_offence»), so the block computed nothing."""
    from . import case_frame
    try:
        art = case_frame.parse_article(label)
    except Exception:           # noqa: BLE001 -- an unparseable label is no offence
        return False
    if not art.get("number") or not art.get("code") or art["code"] in _CODE_KEYS:
        return False
    return case_frame.is_penal(art)


# --- 79.19.40.42 (part 1, FRAME_BY_NUMBERS): a verified charge is fetched and is the line ---------------------------------
# On a scanned notice the frame verified a charge of two articles; search returned one, the other was never a candidate,
# the line step chose among what it had, and the block printed «non è indicata un'imputazione». Now every article of the
# verified charge is read from the graph by its number and law (through the alias to its store document), enters the pool
# with fate «addebito», gets a record marked charged (no grade asked of the grader, no fit verdict), and is the one list
# the line step's fixed charge, the exposure, the block and the writer's «Articoli contestati» read.
CHARGE_FETCH_EVENT = "charge_fetch"
CHARGE_FATE_STEP = "addebito"
CHARGE_FATE_WHY = "addebito verificato dal quadro: né graduato né giudicato"           # «bozza»
CHARGE_RECORD_KEPT = "addebito verificato dal quadro del caso"                         # «bozza»
CHARGE_MISSING_WHY = {"not_in_corpus": "non presente nel corpus", "fetch_failed": "lettura dal grafo non riuscita",
                      "abrogated": "abrogato",
                      # 79.19.40.44 (part 1): the text is in the corpus, the article was not read from it
                      "unread": "testo presente nel corpus, articolo non letto"}          # «bozza»
CHARGE_UNREAD_KINDS = ("unread", "fetch_failed")       # the block names these «not read», never «not in the corpus»


def frame_charged(state: Dict[str, Any], read_only: bool = False) -> List[str]:
    """79.19.40.42 (part 1): the verified charge's articles as the pipeline names them, in the charge's order; [] before
    charge_fetch ran, with FRAME_BY_NUMBERS or CASE_FRAME off, or no verified charge. 79.19.40.44 (part 1): every
    article of the charge (charge_fetch's «charge»: the store's label where it was read, the frame's label where it
    was not) -- the charge the defence answers, read or not; read_only: the ones read (charge_fetch's «charged»)."""
    got = (state or {}).get("charge_fetch")
    if not isinstance(got, dict):
        return []
    from . import case_frame
    if not (case_frame.enabled() and case_frame.numbers_on()):
        return []
    labels = got.get("charged") if read_only or "charge" not in got else got.get("charge")
    return [str(x) for x in labels or []]


def frame_charged_keys(state: Dict[str, Any]) -> set:
    out = set()
    for x in frame_charged(state):
        try:
            out.add(_key(_parse_label(x)))
        except Exception:           # noqa: BLE001
            continue
    return out


def charge_store_label(label: str, documents: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """79.19.40.44 (part 1): where an article of the charge is read in the corpus -- {label, store (the label the
    store's rows carry: its number and the document's name), alias (the law's entry), document, in_corpus (True / False;
    None when the documents are not known)}. A main code (the fetch's own path): the label as written. A special law:
    its entry in data/special_laws.json (special_laws.law_of: the same alias the labels use -- «d.lgs. 14/2019»,
    «CCII», «codice della crisi» are one law), else in data/corpus_expected.json (corpus_laws.law_for), its archive
    names; else the documents' names (issue_spotting.resolve_code). The document: the first archive name among the
    documents (the first archive name when they are not known); in_corpus: whether that document is one of them."""
    from . import corpus_laws, special_laws
    from .defensive_generation import _CODE_PREFIXES
    number, code = _parse_label(label)
    out: Dict[str, Any] = {"label": label, "store": label, "alias": "", "document": "", "in_corpus": None}
    key = _key((number, code))
    if key[1] in _CODE_PREFIXES:
        out["in_corpus"] = True if documents is None else any(
            str(d.get("name") or "").startswith(_CODE_PREFIXES[key[1]]) for d in documents)
        return out
    names: List[str] = []
    law = special_laws.law_of(code)
    if law and law.get("archive_names"):
        names, out["alias"] = [str(x) for x in law["archive_names"]], str(law.get("id") or "")
    if not names:
        cited = corpus_laws.law_for(code)
        if cited and corpus_laws.archive_names(cited):
            names, out["alias"] = corpus_laws.archive_names(cited), str(cited)
    have = [str(d.get("name") or "") for d in documents or [] if d.get("name")]
    if not names and documents is not None:
        from .issue_spotting import resolve_code
        doc = resolve_code(code, list(documents))
        if doc and doc.get("name"):
            names, out["alias"] = [str(doc["name"])], "documento"
    if not names:
        out["in_corpus"] = None if documents is None else False
        return out
    held = [n for n in names if corpus_laws.norm(n) in {corpus_laws.norm(x) for x in have}]
    out["document"] = held[0] if held else names[0]
    out["store"] = f"{number} {out['document']}"
    out["in_corpus"] = bool(held) if documents is not None else None
    return out


def charge_fetch(state: Dict[str, Any], posture: Optional[Dict[str, Any]] = None, fetch=None,
                 documents: Optional[Callable[[], List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """79.19.40.42 (part 1, FRAME_BY_NUMBERS): every article of the verified charge (case_frame.charges, in order) read
    from the graph when the rows lack it (fetch: cenni.graph_tools' by default); each one found joins the rows, the pool
    (state["retrieved"], fate «addebito»: fit_feed.fates) and the records -- a new record carries CHARGE_RECORD_KEPT and
    grade 3 as given (the grader is not asked), an existing one is kept (a dropped one revived), each marked
    «charged_by_frame». 79.19.40.44 (part 1): the law resolved to the corpus's own text first (charge_store_label: the
    alias the labels use -- the fetch asked the graph for «322 d.lgs. 14/2019», a name no document carries, and found
    nothing); a row search already returned is used (the label's own key, a known alias, the store's label, the same
    law's row: special_law_aliases). An article not read is listed «missing» with its kind: the text not in the corpus
    («not_in_corpus»), the text there and the article not read («unread»), the read failed, repealed. Kept in
    state["charge_fetch"] {charge (every article, in order: the store's label where read), charged, fetched, missing,
    resolved}; logged «charge_fetch» (its own name) in every run with a verified penal charge, a failure too.
    {} with the switch off or no charge."""
    from . import case_frame
    if not (case_frame.enabled() and case_frame.numbers_on()) or case_frame.held(state) is None:
        state.pop("charge_fetch", None)
        return {}
    labels = [x for x in case_frame.charges(state) if x and case_frame.is_penal(case_frame.parse_article(x))]
    if not labels:
        state.pop("charge_fetch", None)
        return {}
    try:
        return _charge_fetch(state, labels, fetch, documents)
    except Exception as exc:        # noqa: BLE001 -- logged under its own name all the same, then the step's failure
        _log(CHARGE_FETCH_EVENT, {"charge": labels, "error": f"{type(exc).__name__}: {exc}"[:300]}, bare=True)
        raise


def _charge_fetch(state: Dict[str, Any], labels: List[str], fetch, documents,
                  rows_out: Optional[Dict[str, Any]] = None, quiet: bool = False) -> Dict[str, Any]:
    """charge_fetch's work on the labels (79.19.40.44, part 4: scripts/smoke_corpus.py calls it on a state of its own);
    rows_out: {label: the row read for it}. 79.19.40.48: quiet -- its log line not written (article_pairs.bring_in's
    reading, on a state of its own)."""
    from . import cenni, fit_feed
    from .article_text import row_abrogated
    rows = _restored_rows(state.get("rows") or [])
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    try:
        docs = (documents or _documents)()
    except Exception as exc:        # noqa: BLE001 -- the documents not known: no article is said absent from the corpus
        logger.info("charge_fetch: the documents were not read: %s", exc)
        docs = None
    resolved = {label: charge_store_label(label, docs) for label in labels}
    aliases = {**(state.get("charge_aliases") or {})}
    keys: Dict[str, Tuple[str, str]] = {}
    for label in labels:            # the row search returned (its own key, a known alias), else the store's label
        own = _key(_parse_label(label))
        if own in have:
            keys[label] = own
        elif label in aliases and _key(_parse_label(aliases[label])) in have:
            keys[label] = _key(_parse_label(aliases[label]))
        else:
            keys[label] = _key(_parse_label(resolved[label]["store"]))
    found = special_law_aliases({x: k for x, k in keys.items() if k not in have}, have)    # the same law's row
    for label, alias in found.items():
        keys[label] = _key(_parse_label(alias))
    wanted = [k for k in dict.fromkeys(keys.values()) if k not in have]
    failed = False
    fetched_rows: List[Dict[str, Any]] = []
    if wanted:
        try:
            fetch = fetch or cenni.graph_tools(lambda: docs if docs is not None else _documents())[0]
            fetched_rows = [r for r in fetch(wanted) or [] if r.get("_article")]
        except Exception as exc:    # noqa: BLE001 -- what was read stays; the rest is logged missing
            logger.info("charge_fetch: the graph read failed: %s", exc)
            failed = True
        for r in fetched_rows:
            have.setdefault(_key(r["_article"]), r)
    records = state.get("records")
    if not isinstance(records, dict):
        records = state["records"] = {}
    charge, charged, fetched, missing = [], [], [], []
    new_rows: List[Dict[str, Any]] = []
    known = {_key(r["_article"]) for r in rows if r.get("_article")}
    named: Dict[str, str] = {}
    for label in labels:
        key = keys[label]
        row = have.get(key)
        if row is None:
            res = resolved[label]
            kind = "fetch_failed" if failed else "not_in_corpus" if res["in_corpus"] is False else "unread"
            missing.append({"article": label, "why": CHARGE_MISSING_WHY[kind], "kind": kind,
                            "document": res["document"]})
            charge.append(label)
            continue
        if row_abrogated(row):
            missing.append({"article": label, "why": CHARGE_MISSING_WHY["abrogated"], "kind": "abrogated",
                            "document": resolved[label]["document"]})
            charge.append(label)
            continue
        if rows_out is not None:
            rows_out[label] = row
        name = label if key == _key(_parse_label(label)) else _label(key)      # the store's label, as search's
        if name != label:
            named[label] = name
        if key not in known:
            new_rows.append(row)
            known.add(key)
            fetched.append(name)
        rec = records.get(name)
        if not isinstance(rec, dict):
            records[name] = {"article": name, "rubrica": _row_rubrica(row) or "", "topic": "", "grade": 3,
                             "issue": "", "kept": [CHARGE_RECORD_KEPT], "dropped": None, "requisites": [],
                             "linked": "", "answer": {}, "charged_by_frame": True}
        else:
            if rec.get("dropped"):
                rec["revived_from"] = rec["dropped"]
                rec["dropped"] = None
            rec["charged_by_frame"] = True
        charged.append(name)
        charge.append(name)
    if named:
        state["charge_aliases"] = {**(state.get("charge_aliases") or {}), **named}
    if new_rows:
        state["rows"] = list(state.get("rows") or []) + [_compact_row(r) for r in new_rows]
    state["retrieved"] = list(dict.fromkeys(list(state.get("retrieved") or []) + charged))
    fit_feed.note_fate(state, charged, CHARGE_FATE_STEP, CHARGE_FATE_WHY)
    out = {"charge": charge, "charged": charged, "fetched": fetched, "missing": missing,
           "resolved": {x: {k: r[k] for k in ("store", "alias", "document", "in_corpus")} for x, r in resolved.items()}}
    state["charge_fetch"] = out
    if not quiet:
        _log(CHARGE_FETCH_EVENT, out, bare=True)
    return out


# 79.19.40.43 (part 1, FRAME_BY_NUMBERS): with no charge read in a penal matter whose act's title or stage names an act
# that states one, the answer says the charge could not be read -- never a line taken from search as the charge
CHARGE_UNREAD_EVENT = "charge_unread"
CHARGE_ACT_ARTICLES = ("292 c.p.p.", "369 c.p.p.", "405 c.p.p.", "415-bis c.p.p.", "416 c.p.p.", "417 c.p.p.",   # «bozza»
                       "429 c.p.p.", "450 c.p.p.", "456 c.p.p.", "460 c.p.p.", "546 c.p.p.", "552 c.p.p.")
CHARGE_STAGES = ("primo_grado", "impugnazione", "esecuzione")                                            # «bozza»
CHARGE_UNREAD_HEADER = ("Non è stato possibile leggere dal documento l'imputazione contestata: la linea del parere è "  # «bozza»
                        "ricostruita dai fatti e va verificata sull'imputazione dell'atto.")


def charge_unread(state: Dict[str, Any], posture: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """79.19.40.43 (part 1): {title, stage} when FRAME_BY_NUMBERS is on, the matter is penal, no charge was read (no
    frame charge, none fetched, no intake contestazione) and the act's title names an act that states a charge
    (CHARGE_ACT_ARTICLES: posture «stage_reading» «title_article» / «titles») or the stage is one where a charge stands
    (CHARGE_STAGES); kept in state["charge_unread"], logged CHARGE_UNREAD_EVENT; else {} (and none kept)."""
    from . import case_frame, lawyer_method, posture as posture_mod, render_computed
    state.pop("charge_unread", None)
    p = posture or {}
    if not (case_frame.enabled() and case_frame.numbers_on()) or lawyer_method._family_key(p) != "penale":
        return {}
    if frame_charged(state) or case_frame.charges(state) or posture_mod.intake_charges(p):
        return {}
    reading = p.get("stage_reading") or {}
    acts = {render_computed._article_key(x) for x in CHARGE_ACT_ARTICLES}
    title = next((t for t in [reading.get("title_article")] + list(reading.get("titles") or [])
                  if t and render_computed._article_key(t) in acts), "")
    stage = str(p.get("stage") or "")
    if not title and stage not in CHARGE_STAGES:
        return {}
    out = {"title": str(title), "stage": stage if stage in CHARGE_STAGES else ""}
    state["charge_unread"] = out
    _log(CHARGE_UNREAD_EVENT, out)
    return out


def exposure_stated(state: Dict[str, Any], posture: Optional[Dict[str, Any]]) -> List[str]:
    """exposure_sources' «stated» list, in its order: the frame's verified charge (frame_charged, the rows read), the
    records charged as named in the case (posture.NAMED_WHY: the user's article, one the case names by its rubrica),
    the intake's contestazione, the case's charge sentences. 79.19.40.47: its own function, so the computed part and
    request_blueprint.heavier_than_charge (HEAVIER_ONLY_STATED) read the one definition."""
    from . import lawyer_method, posture as posture_mod
    records = state.get("records") or {}
    charged = lawyer_method._charged(records)
    # 79.19.40.42 (part 1): the frame's verified charge (charge_fetch's list) first -- the one list the block, the
    # exposure and the writer read
    stated = [x for x in frame_charged(state, read_only=True)]     # .44 (part 1): the block computes on rows read
    stated += [x for x in charged if (records.get(x) or {}).get("side_why") == posture_mod.NAMED_WHY
               and x not in stated]
    stated += [x for x in posture_mod.intake_charges(posture or {}) + posture_mod.charge_labels(case_text(state))
               if x not in stated]
    return stated


def exposure_sources(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any]
                     ) -> Dict[str, List[str]]:
    """79.19.40.16 (item 3): {source: labels} -- stated (the records charged as named in the case: posture.NAMED_WHY;
    the intake's contestazione; the case's charge sentences), user (the offences the user's text names, user_named,
    not stated), lead (the step's leading line, when an offence: lead_offence), hypothesis (every other charged record).
    Each list in its order, an offence only where the source can hold another article (stated: the charge as before)."""
    from . import lawyer_method, posture as posture_mod
    records = state.get("records") or {}
    charged = lawyer_method._charged(records)
    stated = exposure_stated(state, posture)
    try:
        named = [_label(k) for k in user_named(state)]
    except Exception:           # noqa: BLE001 -- nothing read: no named offence
        named = []
    def offence(x: str) -> bool:         # an offence of its own: never a circumstance (posture.circumstance)
        return lead_offence(x, posture) and not posture_mod.circumstance(x, str((records.get(x) or {}).get("rubrica")
                                                                                 or ""))
    user = [x for x in named if x not in stated and offence(x)]
    lead = str((((verified or {}).get("analysis") or {}).get("linea_principale") or {}).get("articolo") or "")
    if lead and lead_unsettled(state, verified, posture):     # 79.19.40.28 (part 3): a fallback lead is no lead
        lead = ""
    hyp = [x for x in charged if x not in stated and x not in user and offence(x)]
    from . import established
    if established.stated_only():       # 79.19.40.46.2 (part 3): a guess is no exposure -- a lead with no figures gets none
        hyp = []
    return {EXPOSURE_STATED: stated, EXPOSURE_USER: user,
            EXPOSURE_LEAD: [lead] if offence(lead) else [], EXPOSURE_HYPOTHESIS: hyp,
            "_lead": [lead] if lead else []}


NO_LEAD_FLAG = "NO_LEAD_NO_EXPOSURE"
NO_FIGURES_WHY = "lead_senza_cifre"     # 79.19.40.46.2 (part 3): no_lead_exposure's why -- nothing stated, no figures


def no_lead_no_exposure() -> bool:
    """79.19.40.28 (part 3, NO_LEAD_NO_EXPOSURE, default true)."""
    return feature_flags.enabled(NO_LEAD_FLAG, True)


def lead_unsettled(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any]) -> str:
    """79.19.40.28 (part 3, NO_LEAD_NO_EXPOSURE): why the line step ended with no valid lead in a penal matter -- the
    step failed, malformed or timed out (step_<status>), its lead a fallback (the
    failed call's candidate, «fallback»; the settled charge, a fitted article, the frame's charge: «stato_<stato>»), or
    no lead («no_lead»); "" when the lead is a verified one, the switch is off, the step is off, had no input or left
    no status (a step that raised: its view's «no_input», no lead -- as on .27), or the matter is not penal. A valid lead: status ok, no fallback, an article, stato «verificata»."""
    from . import analysis_step as A, lawyer_method
    if verified is None or not no_lead_no_exposure() or lawyer_method._family_key(posture or {}) != "penale":
        return ""
    if frame_charged(state):        # 79.19.40.42 (part 1): the block is computed on the verified charge, not the lead
        return ""
    step = state.get("analysis_step")
    if not isinstance(step, dict):          # the step's state not kept (it raised): the view's status
        step = {"status": (verified or {}).get("status")}
    status = str(step.get("status") or "")
    if not status or status in (A.NO_INPUT, A.OFF):
        return ""
    if status != A.OK:
        return f"step_{status or A.FAILED}"
    if (step.get("line_step") or {}).get("fallback"):
        return "fallback"
    lead = ((verified or {}).get("analysis") or {}).get("linea_principale") or {}
    if not lead.get("articolo"):
        return "no_lead"
    if str(lead.get("stato") or "") != A.VERIFIED:
        return f"stato_{lead.get('stato') or '-'}"
    return ""


def lead_without_figures(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any],
                         rites: Sequence[Dict[str, Any]], on_lead: Optional[Dict[str, Any]], unled: str) -> Optional[str]:
    """79.19.40.46.2 (part 3, STATED_ONLY): a penal matter where nothing is stated, the step's lead is valid but has no
    figures (a special law's article, or no c.p. offence: procedure_on_lead computed nothing) and no riti were computed
    -- no pena, no riti, never the guess's: the lead (its article, "" with none) with state «no_lead_exposure» {why
    NO_FIGURES_WHY, lead}, logged, for the line on a lead whose figures are not known (render_computed.NO_LEAD_LINE).
    None otherwise (the switch off, a lead that failed: lead_unsettled's own path, a block computed)."""
    from . import established, lawyer_method
    if unled or on_lead or rites or not established.stated_only() or \
            lawyer_method._family_key(posture or {}) != "penale":
        return None
    src = exposure_sources(state, verified, posture)
    if src.get(EXPOSURE_STATED) or src.get(EXPOSURE_USER):      # something stated or named: not this line
        return None
    lead_art = str((((verified or {}).get("analysis") or {}).get("linea_principale") or {}).get("articolo") or "")
    state["no_lead_exposure"] = {"why": NO_FIGURES_WHY, "lead": lead_art}
    _log("no_lead_exposure", {"why": NO_FIGURES_WHY, "lead": lead_art, "rites_dropped": [], "charge": ""})
    return lead_art


def confirmed_charged(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any]) -> List[str]:
    """The charged offences the procedural block counts as confirmed: the records charged (lawyer_method._charged);
    79.19.40.46.2 (part 3, STATED_ONLY): only what is stated (exposure_sources' «stated»: the frame's verified charge, a
    charge named in the case, the intake's contestazione, the case's charge sentences) -- never the first reading's
    guess."""
    from . import established, lawyer_method
    if established.stated_only():
        return list(exposure_sources(state, verified, posture).get(EXPOSURE_STATED) or [])
    return list(lawyer_method._charged(state.get("records") or {}))


def block_offences(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any],
                   offences: Sequence[Tuple[str, str]]) -> Optional[List[Tuple[str, str]]]:
    """79.19.40.24 (item 1d, LINE_LIST_ORDER on, a penal posture): the procedural block's offences -- only the step's
    lead (exposure_sources' «_lead», when it is an offence: lead_offence) and the confirmed offences (charged, or a
    verified «sì» of the fit: posture.positive_fit); an offence that is neither is not listed. None when nothing
    changes (the switch off, another family, every one listed); logged «procedure_offences_listed» {lead, kept,
    dropped}."""
    from . import established, lawyer_method, line_step, posture as posture_mod
    ordered = line_step.list_order()
    stated_only = established.stated_only()
    if not (ordered or stated_only) or lawyer_method._family_key(posture or {}) != "penale" or not offences:
        return None
    records = state.get("records") or {}
    lead = next(iter(exposure_sources(state, verified, posture).get("_lead") or []), "")
    lead_n = offence_id(lead) if lead and lead_offence(lead, posture) else ""
    charged = {offence_id(x) for x in confirmed_charged(state, verified, posture) if lead_offence(x, posture)}
    # 79.19.40.46.2 (part 3, STATED_ONLY, LINE_LIST_ORDER off): only a guess (charged, not stated) leaves the list
    guess = {offence_id(x) for x in lawyer_method._charged(records)} - charged if stated_only else set()

    def keep(number: str) -> bool:
        fit = bool(posture_mod.positive_fit(state, offence_label(number)).get("confirmed"))
        if not ordered:
            return number not in guess or number == lead_n or fit
        return number == lead_n or number in charged or fit
    kept = [tuple(o) for o in offences if keep(str(o[0]))]
    if len(kept) == len(offences):
        return None
    _log("procedure_offences_listed", {"lead": lead, "kept": [str(o[0]) for o in kept],
                                       "dropped": [str(o[0]) for o in offences if not keep(str(o[0]))]})
    return kept


def procedure_on_lead(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any],
                      rows: Sequence[Dict[str, Any]], offences: Sequence[Tuple[str, str]] = (), attempt: str = ""
                      ) -> Optional[Dict[str, Any]]:
    """79.19.40.15 (item 1), 79.19.40.16 (item 3): the procedural block's exposure by exposure_sources' order -- a
    charge the case states keeps the block as it was (None); otherwise the first of the user's named offence, the step's
    leading offence, a confirmed hypothesis sets it: {lead {article, rubrica, source}, rites, offences} -- the riti, the
    pena and art. 131-bis on it (lawyer_method.charge_rites, hypothesis), it first under procedibilità and after it
    only the other confirmed offences (charged, or a verified «sì» of the fit: posture.positive_fit), never a
    circumstance or another article that is no offence. None of them: None (the block as before). Always logged
    «procedure_exposure» {source, article, lead, charged, why}."""
    from . import lawyer_method, posture as posture_mod
    records = state.get("records") or {}
    rites = state.get("rites") or []
    src = exposure_sources(state, verified, posture)
    lead = (src.get("_lead") or [""])[0]
    source, label, why = "", "", ""
    for name in (EXPOSURE_STATED, EXPOSURE_USER, EXPOSURE_LEAD, EXPOSURE_HYPOTHESIS):
        if src.get(name):
            source, label = name, src[name][0]
            break
    if not source:
        source = EXPOSURE_THREAT if rites else EXPOSURE_NONE
        why = "no_lead" if not lead else "lead_not_offence"
    out = None
    if source in (EXPOSURE_USER, EXPOSURE_LEAD, EXPOSURE_HYPOTHESIS):
        circ = lawyer_method.circumstance_records(lawyer_method.circumstance_candidates(case_text(state), records,
                                                                                        posture or {}))
        new = lawyer_method.charge_rites(records, rows, posture, circumstances=circ, hypothesis=label,
                                         attempt=bool(attempt) and _key(_parse_label(attempt)) == _key(
                                             _parse_label(label)))      # 79.19.40.29 (part 3): the attempted lead
        number = offence_id(label)          # 79.19.40.42 (part 3b): a law's article keeps its law
        rubrica = next((str(o[1]) for o in offences or [] if str(o[0]) == number and o[1]), "") or \
            str((records.get(label) or {}).get("rubrica") or "")
        if not rubrica:
            from . import article_text, rule_quote
            rubrica = next((rule_quote.clean_rubrica(article_text.heading(r.get("s"))) for r in rows
                            if r.get("_article") and _key(r["_article"]) == _key(_parse_label(label))), "")
        charged = set(confirmed_charged(state, verified, posture))       # 79.19.40.46.2 (part 3): STATED_ONLY

        def confirmed(x: str) -> bool:
            return x in charged or bool(posture_mod.positive_fit(state, x).get("confirmed"))
        others = [tuple(o) for o in offences or [] if str(o[0]) != number
                  and lead_offence(offence_label(o[0]), posture) and confirmed(offence_label(o[0]))
                  and not posture_mod.circumstance(offence_label(o[0]), str(o[1] or ""))]
        listed = {str(o[0]) for o in others} | {number}
        others += [(offence_id(x), str((records.get(x) or {}).get("rubrica") or "")) for x in charged
                   if lead_offence(x, posture) and offence_id(x) not in listed
                   and not posture_mod.circumstance(x, str((records.get(x) or {}).get("rubrica") or ""))]
        out = {"lead": {"article": label, "rubrica": rubrica, "source": source}, "rites": new,
               "offences": [(number, rubrica)] + others}
        rites = new
    _log("procedure_exposure", {"source": source, "article": label or ((rites[0].get("charge") if rites else "") or ""),
                                "lead": lead, "charged": src.get(EXPOSURE_STATED, []) + src.get(EXPOSURE_HYPOTHESIS, []),
                                **({"why": why} if why else {}),
                                **({"pena": rites[0].get("pena") or ""} if rites else {})})
    state.setdefault("block_counters", {})["procedure_exposure_lead"] = int(source == EXPOSURE_LEAD)
    return out


def charge_rites(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]]
                 ) -> List[Dict[str, Any]]:
    """v79.10.3 (C1): the riti's statuses for the case's charge (lawyer_method.charge_rites: the records' main threat,
    else the intake's charge; the pena from the procedural store) -- [] outside a penal matter; logged. v79.10.7: the
    case's circumstance candidates, ungraded here -- (review) so none is held (held_attenuanti needs a fact of the
    case): the patteggiamento's best case on the minimum alone; the method grades them and its statuses replace these
    (method_rites)."""
    from . import established, lawyer_method
    records = state.get("records") or {}
    if established.stated_only() and lawyer_method._family_key(posture or {}) == "penale":
        # 79.19.40.46.2 (part 3): the riti on what is stated only -- a charged record not stated (the guess) is not read;
        # nothing stated: none
        stated = set(confirmed_charged(state, None, posture))
        guesses = [k for k in lawyer_method._charged(records) if k not in stated]
        if not stated:
            _log("charge_rites", {"skipped": established.GUESS_SKIPPED, "guess": guesses})
            return []
        records = {k: v for k, v in records.items() if k not in guesses}
    circ = lawyer_method.circumstance_records(lawyer_method.circumstance_candidates(case_text(state), records,
                                                                                    posture or {}))
    out = lawyer_method.charge_rites(records, rows, posture, circumstances=circ)
    if out:
        _log("charge_rites", {"charge": out[0].get("charge"), "pena": out[0].get("pena"),
                              "attenuanti": out[0].get("attenuanti"),
                              "rites": {x["id"]: [x["status"], x["why"]] for x in out}})
    return out


def method_rites(plan: Dict[str, Any], posture: Dict[str, Any], rites: Sequence[Dict[str, Any]],
                 method_ctx: Optional[Dict[str, Any]], analysis_p: Dict[str, Any]
                 ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """v79.10.7 (review): the riti statuses of the method when it ran (prepare's charge_rites, with the circumstances it
    graded: the patteggiamento's best case on the attenuanti the record holds) replace the flow's earlier ones
    (charge_rites, before any grading) -- in the plan's subordinate lines (posture.reapply_rites) and §8
    (analysis_p["rites"]), so the plan, §8 and the sweep say the same of each rito. (plan, rites, analysis_p), unchanged when the method computed none
    or the same lines; logged."""
    from . import posture as posture_mod
    new = [dict(x) for x in (method_ctx or {}).get("rites") or []]
    if not new or [x.get("line") for x in new] == [x.get("line") for x in rites or []]:
        return plan, list(rites or []), analysis_p
    _log("method_rites", {"before": {x.get("id"): x.get("status") for x in rites or []},
                          "after": {x.get("id"): x.get("status") for x in new},
                          "attenuanti": new[0].get("attenuanti")})
    return posture_mod.reapply_rites(plan, posture, rites, new), new, {**analysis_p, "rites": new}


def rites_checked(state: Dict[str, Any], draft: str, rites: Sequence[Dict[str, Any]], method_ctx=None,
                  method_clients=None, posture: Optional[Dict[str, Any]] = None) -> str:
    """v79.10.3 (C1): the answer with no sentence offering a rito the charge does not admit (lawyer_method.rites_out:
    precluded by the pena, or the pena unknown and not said «da verificare»), each removal into the ledger
    («rites_out», removed); the counters rites_unavailable_offered (what is left: must be 0), rites_precluded and
    rites_to_verify. The method's statuses when it ran (each client's), else the answer's own. (review) Only the
    imputato's answer before the sentence is gated (lawyer_method._rites_posture, the method's ctx["rites"] likewise):
    the persona offesa's, an appeal's or the execution's may describe any rito."""
    from . import answer_ledger, lawyer_method
    ctxs = [c for _, c, _ in method_clients or []] or ([method_ctx] if method_ctx else [])
    statuses = [x for c in ctxs for x in (c or {}).get("rites") or []] if ctxs else \
        list(rites or []) if posture is None or lawyer_method._rites_posture(posture) else []
    removed: List[str] = []
    out = lawyer_method.rites_out(draft, statuses, removed)
    if removed:
        ledger = answer_ledger.Ledger()
        ledger.record("rites_out", [("", draft)], [("", out)])
        merge_removals(state, [e for e in ledger.entries if e["kind"] in ("removed", "rewritten")])
        _log("rites_out", {"removed": removed})
    counters = state.setdefault("block_counters", {})
    counters["rites_unavailable_offered"] = len(lawyer_method.rites_offered_unavailable(out, statuses))
    # (review, v79.12.7 item 6): the written sentences on a computed rito -- a figure the computation does not print, a
    # reduction asserted with none -- dropped (rites_prose_removed); those left (must be 0) add to case_counters'
    # rites_computation_mismatch / rites_without_computation
    left: List[str] = []
    lawyer_method.rite_prose_out(out, statuses, left, rewrite=False)
    counters["rites_prose_removed"] = sum(1 for x in removed if x.startswith(("mismatch:", "uncomputed:")))
    counters["rites_prose_mismatch"] = sum(1 for x in left if x.startswith("mismatch:"))
    counters["rites_prose_uncomputed"] = sum(1 for x in left if x.startswith("uncomputed:"))
    counters["rites_precluded"] = len({x["id"] for x in statuses if x.get("status") == lawyer_method.PRECLUDED})
    counters["rites_to_verify"] = len({x["id"] for x in statuses if x.get("status") == lawyer_method.TO_VERIFY_RITE})
    return out


def ledger_settled(state: Dict[str, Any], draft: str) -> str:
    """v79.10.5 (E3): the final text with every sentence the ledger logs as «removed» absent -- removal and logging in
    one function (answer_ledger.settle): a sentence a later step reprinted is struck again where the removal held (the
    one check's section, the client's own text); one it cannot strike (part of a longer sentence or a heading, the
    code's own text) is «kept», never «removed». v79.10.6 (E3): a copy outside the removal's scope (another section for
    the one check's per-section rules, another client's block, the sentence a repetition repeated) is no presence
    (answer_ledger.misplaced): never struck, never relabelled -- the entry stays «removed». The counters ledger_struck, ledger_kept and ledger_removed_present (what is still there after it:
    must be 0, the nightly's ledger_removed_absent); logged (ledger_settle). v79.12.5 (item 9): ledger_kept_contained
    and ledger_kept_code (why each kept one stays), ledger_settle_failed (entries the settle could not read: 0), each
    set only when not 0; a settle that raises leaves the counts computed on the text as it is, never stale."""
    from . import answer_ledger
    ledger = state.get("ledger")
    entries = (ledger or {}).get("entries") or []
    counters = state.setdefault("block_counters", {})
    if not entries:
        counters.update({"ledger_struck": 0, "ledger_kept": 0, "ledger_removed_present": 0})
        return draft
    code = ((state.get("output_sources") or {}).get("code") or [])
    removed = [e for e in entries if isinstance(e, dict) and e.get("kind") == "removed"]
    try:
        out, report = answer_ledger.settle(draft, entries, code)
    except Exception as exc:            # noqa: BLE001 -- v79.12.5 (item 9): never a stale count over an unsettled text
        _log("step_failed", {"step": "ledger_settle", "error": f"{type(exc).__name__}: {exc}"[:500]})
        out, report = draft, {"struck": [], "kept": [], "present": [], "failed": ["*"]}
    by_step = dict(ledger.get("removed_by_step") or {})
    for e in removed:
        if e.get("kind") == "kept" and by_step.get(e.get("step")):
            by_step[e["step"]] -= 1             # no longer a removal: the counts by step say so
    ledger["removed_by_step"] = by_step
    counters["ledger_struck"] = len(report["struck"])
    counters["ledger_kept"] = len(report["kept"])
    counters["ledger_removed_present"] = len(answer_ledger.removed_present(out, entries))
    # v79.12.5 (item 9): why each kept one stays («contained»: part of a longer sentence or a heading; «code»), and
    # the entries the settle could not read (must be 0)
    kept_why: Dict[str, int] = {}
    for e in entries:
        if isinstance(e, dict) and e.get("kind") == "kept" and e.get("was") == "removed":
            kept_why[str(e.get("kept_why") or "")] = kept_why.get(str(e.get("kept_why") or ""), 0) + 1
    for key, n in (("ledger_kept_contained", kept_why.get("contained", 0)), ("ledger_kept_code", kept_why.get("code", 0)),
                   ("ledger_settle_failed", len(report.get("failed") or []))):
        if n:                           # set only when there is one (0 is their state, and the table's absence)
            counters[key] = n
    if report["present"] or report.get("failed"):
        _log("ledger_settle", {**report, "removed_present": counters["ledger_removed_present"]})
    return out


def law_titles_cited(state: Dict[str, Any], draft: str, documents: Sequence[Dict[str, Any]] = ()) -> str:
    """v79.12.5 (item 8): the answer with every special law's document title in its legal citation
    (corpus_laws.cite_titles: data/corpus_expected.json's archive names -- «Testo Unico sugli Stupefacenti 2026» ->
    «d.P.R. 309/1990», «Riforma del Lavoro Fornero 2026» -> «L. 92/2012»); the counters law_titles_cited (the titles
    replaced) and law_titles_left (an answer document's name still printed, a code's aside -- a title no entry maps:
    must be 0, else a mapping to add); logged."""
    from . import corpus_laws
    from .defensive_generation import _CODE_PREFIXES
    log: List[Dict[str, str]] = []
    out = corpus_laws.cite_titles(draft, log)
    left = []
    for d in documents or []:
        name = " ".join(str((d or {}).get("name") or "").split())
        if not name or any(name.lower().startswith(p.lower()) for p in _CODE_PREFIXES.values()) \
                or name.lower().startswith("costituzione"):
            continue
        # review: the title with or without its year, in any case -- the forms a writer prints
        if any(re.search(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in form.split()) + r"(?!\w)", out, re.IGNORECASE)
               for form in corpus_laws.title_forms(name)):
            left.append(name)
    counters = state.setdefault("block_counters", {})
    counters["law_titles_cited"] = len(log)
    counters["law_titles_left"] = len(dict.fromkeys(left))
    if log or left:
        _log("law_titles", {"cited": log[:20], "left": list(dict.fromkeys(left))[:10]})
    return out


# v79.12.5 (item 8): «v. punto 3», «(v. punti 2 e 4)» -- a reference to another point of the answer
_SEE_POINT_RE = re.compile(r"\bv\.\s*punt[oi]\s+\d+", re.IGNORECASE)
_TO_VERIFY_RE = re.compile(r"\bda\s+verificare\b", re.IGNORECASE)
_DATE_ND = "(data n.d.)"


def role_corpus_counted(state: Dict[str, Any], draft: str, method_ctxs: Sequence[Dict[str, Any]] = (),
                        posture: Optional[Dict[str, Any]] = None) -> None:
    """v79.14.1: the delivered answer's counters -- (item 1) role_flip, role_request_wins, role_client_moved
    (role_counted; with several clients each client's party read on the intake's side too); (item 2) corpus_line_code:
    the honesty line «Il corpus non contiene ancora informazioni sufficienti su …» printed on a code institution
    (its
    governing law a code: lawyer_method.corpus_line_on_code), must be 0."""
    from . import intake as intake_mod, lawyer_method
    counters = state.setdefault("block_counters", {})
    got = role_counted(state, posture or state.get("posture") or {})
    reasons, _ = role_flip_reasons(state, posture or state.get("posture") or {})
    roles = state.get("method_roles") or []
    if roles:                   # several clients: each one's party on the intake's side, unless the request names it
        analysis = _restored_analysis(state["analysis"]) if state.get("analysis") else {}
        _, side = intake_side(state, analysis)
        threatening = intake_mod.threat_parties(case_text(state), "")
        parties = _parties_live(state, analysis)
        for m in roles:
            party = next((p for p in parties if _low(p["name"]) == _low(m.get("client"))), None)
            mine = party_side(party, threatening) if party else ""
            if side in ("accused", "victim") and mine in ("accused", "victim") and mine != side and \
                    m.get("from") not in (ROLE_FROM_REQUEST, ROLE_FROM_FRAME):
                reasons.append(f"{ROLE_FLIP_COUNTERPARTY}:{m.get('client')}")
    reasons = list(dict.fromkeys(reasons))
    state["role_flip_reasons"] = reasons        # v79.14.1: case_frame.audit's role_flip unions its own with these
    got["role_flip"] = len(reasons)
    counters.update(got)
    ctx0 = next((c for c in method_ctxs or [] if isinstance(c, dict)), {})
    view = {"institutions": ctx0.get("institutions") if ctx0 else read_institutions(state.get("read") or {}),
            "records": ctx0.get("records") or state.get("records") or {}}
    counters["corpus_line_code"] = len(lawyer_method.corpus_line_on_code(draft, view))
    for c in method_ctxs or []:         # v79.14.3 (item 4): what compose dropped too (§4's blocks, §5, §7)
        if isinstance(c, dict) and c.get("excluded_dropped"):
            counters["excluded_dropped"] = list(dict.fromkeys(list(counters.get("excluded_dropped") or [])
                                                              + list(c["excluded_dropped"])))
    counters["corpus_line"] = max(int(counters.get("corpus_line") or 0),
                                  len(lawyer_method._CORPUS_LINE_RE.findall(draft or "")))
    if got["role_flip"] or counters["corpus_line_code"]:
        _log("role_corpus_counted", {**got, "reasons": reasons, "corpus_line_code": counters["corpus_line_code"],
                                     "role_check": state.get("role_check"), "method_roles": roles})


def admin_act_words(state: Dict[str, Any]) -> List[str]:
    """v79.14.1 (item 3): the administrative act against the client the case states -- the retrieval's family gate read
    (state["family_gate"]["admin_act"]), else read now on the case's words and the first read's institution names."""
    from . import family_gate
    fam = state.get("family_gate") or {}
    if "admin_act" in fam:
        return list(fam.get("admin_act") or [])
    return family_gate.administrative_act(family_gate.act_text(case_text(state), read_institutions(state.get("read")
                                                                                                    or {})))


def admin_act_out(state: Dict[str, Any], draft: str, method_ctxs: Sequence[Dict[str, Any]] = ()) -> str:
    """v79.14.1 (item 3): with no administrative act against the client (admin_act_words), a sentence citing a c.p.a.
    article the user did not name is dropped from the delivered answer (counted: act_last_pass_stripped -- a path that
    bypassed the family gate and the scope check when not 0). Counters: amministrativo_refused_no_act -- the admissions
    refused for lack of the act (the modules, the family gate's rows, the scope check's articles, this pass's
    sentences); amministrativo_without_act -- what is still admitted without it (the amministrativo module active by
    the case's words or the read, a c.p.a. or amministrativo-family record the user did not name, a c.p.a. article
    cited in the answer): must be 0. The draft."""
    from . import citations, family_gate, lawyer_method
    counters = state.setdefault("block_counters", {})
    fam = state.get("family_gate") or {}
    act = admin_act_words(state)
    refused = len(fam.get("modules_refused_no_act") or [])
    refused += sum(1 for x in fam.get("dropped") or [] if x.get("why") == family_gate.NO_ACT_WHY)
    refused += sum(len(c.get("act_scope_refused") or []) for c in method_ctxs or [] if isinstance(c, dict))
    if act:
        counters["amministrativo_refused_no_act"] = refused
        counters["amministrativo_without_act"] = 0
        counters["act_last_pass_stripped"] = 0
        return draft
    case = case_text(state)
    named = {_label(k) for k in user_named(state)}
    view = {"case": case, "admin_act_words": []}

    def gated(text: str) -> List[str]:
        labels = [citations.label(r) for r in citations.article_refs(text)]
        return sorted(lawyer_method.act_gated_labels(view, labels) - named)
    stripped: List[str] = []

    def review(sentence: str) -> str:
        hit = gated(sentence)
        if hit:
            stripped.append(f"{', '.join(hit)}: {sentence[:120]}")
            return ""
        return sentence
    out = lawyer_method._by_sentence(draft, review) if gated(draft) else draft
    counters["act_last_pass_stripped"] = len(stripped)
    refused += len(stripped)
    left = gated(out)
    records = [x for x in state.get("records") or {} if x not in named and (
        family_gate.act_gated_code(str(x).partition(" ")[2])
        or family_gate.classify(str(x).partition(" ")[2])[0] in family_gate.act_table()["families"])]
    active = dict((counters.get("modules_active") or fam.get("modules_active") or {}))
    modules = [m for m in lawyer_method.act_modules() if m in active and not str(active[m]).startswith("articolo")]
    counters["amministrativo_refused_no_act"] = refused
    counters["amministrativo_without_act"] = len(left) + len(records) + len(modules)
    if stripped or left or records or modules:
        _log("admin_act_out", {"stripped": stripped[:10], "left": left, "records": records, "modules": modules})
    return out


def count_sentences_out(state: Dict[str, Any], draft: str) -> str:
    """v79.14.1 (item 8): under the lawyer's method (LAWYER_METHOD) the delivered prose never holds the «requisiti
    provati N su M» count, whatever path printed it -- the step-aside prose (status_sentence prints the verdict alone
    there, counted at source as count_sentences_source), a writer's own sentence, a later step: a parenthetical count
    is cut, a sentence still holding one removed (lawyer_method.count_out). Counters count_sentences_removed (at source
    and here) and count_sentences_left (lawyer_method.count_left on what is delivered: must be 0). With the method off
    the v62 status sentence stays (the legacy prose)."""
    from . import lawyer_method
    counters = state.setdefault("block_counters", {})
    if not lawyer_method.enabled():
        counters["count_sentences_removed"] = counters["count_sentences_left"] = 0
        return draft
    found: List[str] = []
    out = lawyer_method.count_out(draft, found)
    counters["count_sentences_removed"] = int(state.get("count_sentences_source") or 0) + len(found)
    counters["count_sentences_left"] = len(lawyer_method.count_left(out))
    if found or counters["count_sentences_left"]:
        _log("count_sentences_out", {"removed": found[:10], "source": state.get("count_sentences_source") or 0,
                                     "left": counters["count_sentences_left"]})
    return out


def objections_counted(state: Dict[str, Any], draft: str, contexts: Sequence[Dict[str, Any]] = ()) -> None:
    """v79.14.1 (item 6): with every element of the main record «da provare», §7 is one model-written objection on the
    strongest element, grounded as every rule statement (objection_grounded), or the line saying none is
    (objection_none) -- per composed client; objection_template_repeated: the per-element «da provare» template printed
    beyond the first in a §7, or at all in the all-open one, in the delivered answer (lawyer_method.template_repeats:
    must be 0)."""
    from . import lawyer_method
    counters = state.setdefault("block_counters", {})
    counters["objection_grounded"] = sum(int(c.get("objection_grounded") or 0) for c in contexts or [])
    counters["objection_none"] = sum(int(c.get("objection_none") or 0) for c in contexts or [])
    counters["objection_template_repeated"] = lawyer_method.template_repeats(draft)
    if counters["objection_template_repeated"]:
        _log("objection_template_repeated", {"n": counters["objection_template_repeated"]})


def text_counted(state: Dict[str, Any], draft: str) -> None:
    """v79.12.5 (item 8): the counters see_point (the «v. punto N» references) and to_verify (the «da verificare») per
    answer; (item 9) rulings_printed (the rulings' estremi printed) and rulings_date_nd (those printed «data n.d.»),
    so the nightly reads «data n.d.» against the rulings printed, never alone. v79.14.1 (item 8):
    rulings_passage_irrelevant_dropped (the rulings whose quoted passage never names the record's institution, dropped
    from §5: rulings.passage_names_institution)."""
    from . import rulings
    counters = state.setdefault("block_counters", {})
    counters["see_point"] = len(_SEE_POINT_RE.findall(draft or ""))
    counters["to_verify"] = len(_TO_VERIFY_RE.findall(draft or ""))
    printed = rulings.estremi_printed(draft or "")
    counters["rulings_printed"] = len(printed)
    counters["rulings_date_nd"] = sum(1 for x in printed if x.endswith(_DATE_ND))
    # v79.14.1 (item 8): the rulings whose quoted passage never names the record's institution, dropped from §5
    record = (state.get("rulings_record") or {}) if rulings.enabled() else {}
    counters["rulings_passage_irrelevant_dropped"] = len((record.get("log") or {}).get("passage_irrelevant_dropped")
                                                         or [])


def cenni_article_texts(grounds: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    """v79.12.7 (item 7): {label: text} of the articles the cenni rest on (cenni_rows) -- what a cenno's rule statement
    must be grounded in (text_hygiene.cenni_check)."""
    out: Dict[str, str] = {}
    for rows in (grounds or {}).values():
        for row in rows or []:
            if row.get("_article"):
                sec = row.get("s") or {}
                out.setdefault(_label(_key(row["_article"])), str(sec.get("plain_text") or row.get("text") or ""))
    return out


def residue_known(state: Dict[str, Any], contexts: Sequence[Dict[str, Any]] = ()) -> Dict[str, Dict[str, Any]]:
    """v79.12.7 (item 7): the element codes an answer may hold -- every method context's records and circumstances,
    else the state's records."""
    from . import lawyer_method
    known: Dict[str, Dict[str, Any]] = {}
    for c in contexts or []:
        for k, v in lawyer_method.elements_by_id(c.get("records") or {}, c.get("circumstances") or {}).items():
            known.setdefault(k, v)
    if not known:
        known = lawyer_method.elements_by_id(state.get("records") or {})
    return known


def text_residue(state: Dict[str, Any], draft: str, contexts: Sequence[Dict[str, Any]] = ()) -> str:
    """v79.12.7 (item 7): the delivered answer's last pass (text_hygiene.residue_out) -- element codes outside the
    tables and the quoted passages, a ruling's stance mark («(contro)»), a list's draft status («elenco interno»), a
    headless reference or a date left without it («11.04.2025)») -- wherever compose's checks did not reach (the head,
    the step-aside prose, a later step). Counters: residue_codes_stripped, residue_stance_stripped,
    internal_notes_removed, headless_citations_removed (what this pass found: a path to fix when not 0), residue_left
    (what is still there: must be 0), and the procedural acts the facts narrate (procedural_acts_certain: classed
    certain; procedural_acts_uncertain: still allegato or ipotizzato -- their remainder attributed or hedged)."""
    from . import issue_records, text_hygiene
    known = residue_known(state, contexts)
    found: Dict[str, List[str]] = {}
    out = text_hygiene.residue_out(draft, known, found)
    left = text_hygiene.residue_left(out, known)
    counters = state.setdefault("block_counters", {})
    counters["residue_codes_stripped"] = len(found.get("codes") or [])
    counters["residue_stance_stripped"] = len(found.get("stance") or [])
    counters["internal_notes_removed"] = len(found.get("internal_notes") or [])
    counters["headless_citations_removed"] = len(found.get("headless") or [])
    counters["residue_left"] = sum(left.values())
    acts = [x for x in state.get("sentences") or [] if isinstance(x, dict) and x.get("act")]
    counters["procedural_acts_certain"] = sum(1 for x in acts if x.get("certainty") == issue_records.ACCERTATO)
    counters["procedural_acts_uncertain"] = len(acts) - counters["procedural_acts_certain"]
    if any(found.values()) or any(left.values()):
        _log("text_residue", {"found": {k: v[:10] for k, v in found.items() if v}, "left": left})
    return out


def names_counted(state: Dict[str, Any], draft: str) -> None:
    """v79.10.5 (E2): the counters names_redacted (the «[omissis]» in the answer's quoted passages) and
    names_unredacted (the names left there: rulings.unredacted_names -- must be 0)."""
    from . import rulings
    passages = rulings.passages_in(draft)
    counters = state.setdefault("block_counters", {})
    counters["names_redacted"] = sum(p.count(rulings.REDACTED) for p in passages)
    left = rulings.unredacted_names(draft)
    counters["names_unredacted"] = len(left)
    if left:
        _log("names_unredacted", {"names": left[:10]})


def merge_removals(state: Dict[str, Any], entries: Sequence[Dict[str, Any]]) -> None:
    """v79 (E3): compose's removals into the answer's ledger -- compose runs last on the method's path, so they are
    «removed», never «proposed»; the counts by step updated."""
    if not entries:
        return
    ledger = state.setdefault("ledger", {})
    ledger["entries"] = list(ledger.get("entries") or []) + [dict(e) for e in entries]
    by_step = dict(ledger.get("removed_by_step") or {})
    for e in entries:
        if e.get("kind") == "removed":
            by_step[e["step"]] = by_step.get(e["step"], 0) + 1
    ledger["removed_by_step"] = by_step


def penal_route_text(route: Tuple[str, str], rows: Sequence[Dict[str, Any]], fetch=None) -> Dict[str, str]:
    """v79.8 (E3): the penal route's line -- the offence's procedibilità from the store (the row's procedural facts,
    the graph's when no row holds the article), «da verificare» when none is read."""
    from . import cenni, lawyer_method, procedural_facts
    art, name = route
    key = _key(_parse_label(art))
    row = next((r for r in rows or [] if r.get("_article") and _key(r["_article"]) == key), None)
    if row is None:
        fetch = fetch or cenni.graph_tools(_documents)[0]
        row = next((r for r in _isolated("penal_route_fetch", lambda: fetch([key]), []) or [] if r.get("_article")),
                   None)
    facts = procedural_facts.facts_of(row)        # v79.12.3: the schema's procedibilità block too
    proc = procedural_facts.procedibilita_text(facts) if facts else ""
    out = lawyer_method.penal_route_line(art, name, proc)
    _log("penal_route", {"article": art, "row": row is not None, "procedibilita": proc[:160]})     # §1 and §9
    return out


def concurrently(jobs: Sequence[Callable[[], Any]]) -> List[Any]:
    """v79.8 (A4): independent jobs at once, each in a copy of this context (the stage meter, the ledger), the results
    in the jobs' order; one job: run here."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    if len(jobs) <= 1:
        return [j() for j in jobs]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(contextvars.copy_context().run, j) for j in jobs]
        return [f.result() for f in futures]


def method_objections(ctx: Dict[str, Any], mplan: Dict[str, Any]) -> Dict[str, Any]:
    """v73: the objections written after the selection, given the selected line and the barred list."""
    from . import lawyer_method
    return _isolated("lawyer_method_objections", lambda: lawyer_method.objections_plan(ctx, mplan), mplan) or mplan


def method_inputs(state: Dict[str, Any], posture: Dict[str, Any], plan: Dict[str, Any], topics: Sequence[Dict[str, Any]],
                  refs: Sequence[tuple], rows: Sequence[Dict[str, Any]], case: str,
                  shared_record: Optional[Dict[str, Any]] = None, with_objections: bool = True,
                  verified: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """v70: the method's context (lawyer_method.prepare: the client, the main line's anchor, §3's order, the retrieved
    rulings with their document id and massima -- the only citable ones (v71) --, the open questions, the first read's
    lines, the named articles the ingestion marks abrogated, our
    objections as the fallback) and its plan (the thesis selection, timed). v79.19.8 (item 1, row 95): `verified`
    (analysis_step.view) is set on the context (ctx["verified_analysis"]) before the plan and the objections call --
    the objections argue the step's line (lawyer_method.step_selection)."""
    from . import defensive_generation as dg, issue_records, lawyer_method
    from .article_text import row_abrogated
    main_topic = main_line_topic(topics)
    main = issue_records._label(_parse_label(main_topic["anchor"])) if main_topic and main_topic.get("anchor") else ""
    client = str(plan.get("parte_assistita") or (state.get("client") or {}).get("name") or "")
    order = [_label(_key(r)) for r in refs]
    rulings = []                # v71: the retrieved rulings -- document id, label, massima -- the only citable ones
    for r in rows:
        d = r.get("d") or {}
        sec = r.get("s") or {}
        massima = r.get("_passage") or " ".join(str(sec.get("plain_text") or sec.get("abstract") or "").split())
        if not r.get("_article") and d.get("id") and massima and d["id"] not in {x["id"] for x in rulings}:
            rulings.append({"id": str(d["id"]), "label": dg._ruling_label(r) or str(d.get("name") or d["id"]),
                            "massima": massima})
    lines = [f"linea {h.get('line')}: {h.get('claim')}" for t in topics for h in t.get("hypotheses") or []
             if h.get("claim")]
    named = {_key(k) for k in user_named(state)}
    from .article_text import repeal_note
    # v79.6 (item 3): a repealed article the user names is mentioned only as «abrogato», with the repealing law
    abrogated = [_label(_key(r["_article"])) + (f", {repeal_note(_row_text(r))}" if repeal_note(_row_text(r)) else "")
                 for r in _restored_rows(state.get("rows")) if r.get("_article")
                 and _key(r["_article"]) in named and row_abrogated(r)]
    areas = _areas(_restored_analysis(state["analysis"])) if state.get("analysis") else []
    ctx = lawyer_method.prepare(state, posture, rows, case, client, main, order, rulings, lines, abrogated,
                                objections(state, topics, refs), frame_areas=areas, questions=unanswered(state),
                                case_id_=str(state.get("case_id") or ""))
    if verified is not None:        # v79.19.8 (item 1, row 95): the verified analysis before the objections are asked
        ctx["verified_analysis"] = verified
    from . import intake as intake_mod
    ctx["asked"] = list((state.get("intake") or {}).get("questions") or []) or intake_mod.questions(case)   # v79.6 (1)
    ctx["sub_questions"] = dict((state.get("intake") or {}).get("sub_questions") or {})    # v79.19.16 (item 1)
    route = lawyer_method.penal_route(state.get("sentences") or [], posture)      # v79.8 (E3): one line, §1 and §9
    if route:
        ctx["penal_route"] = _isolated("penal_route", lambda: penal_route_text(route, rows), {}) or {}
        state.setdefault("block_counters", {})["penal_route"] = route[0]
    ctx["missing_laws"] = _isolated("missing_laws", lambda: lawyer_method.missing_laws(ctx), {}) or {}    # v79.9 (B2)
    counters = state.setdefault("block_counters", {})
    counters["missing_laws_lines"] = max(int(counters.get("missing_laws_lines") or 0), int(bool(ctx["missing_laws"])))
    if "modules_active" not in counters:        # v79.12.1: the answer stage's modules, each with the signal that
        counters["modules_active"] = _isolated("modules_active", lambda: lawyer_method.modules_active(   # switched it on
            lawyer_method.active_modules(ctx)), {}) or {}
    from . import rulings as rulings_mod
    ctx["similar_rulings"] = similar_rulings(state)          # 79.19.40.7 (item 3): ranked first among an article's
    passage_ctx(ctx, state)                     # 79.19.40.46.1 (part 4): the case's sentences and questions
    record = shared_record if shared_record is not None else (    # v79.6 (item 2): one record for every client
        _isolated("rulings_for_record", lambda: rulings_record(ctx, rows), None) if rulings_mod.enabled() else None)
    if record is not None:      # v78: the registry -- the only citable rulings, the material of every call
        ctx["rulings_record"], ctx["rulings"] = record, rulings_mod.citable(record)
        state["rulings_record"] = record
    mplan = lawyer_method.method_plan(ctx)      # v79: the realism cap of v78 inside it, before the counts
    if (ctx.get("frame_binding") or {}).get("applied"):     # v79.14.2 (B): the candidates the binding refused too
        lawyer_method.binding_counters(state.setdefault("block_counters", {}), ctx["frame_binding"])
    lawyer_method.method_counters(state.setdefault("block_counters", {}), ctx)     # v79.14.3: items 1, 3, 4
    state["thesis_counts"] = ctx.get("selection_counts") or {}
    if isinstance(ctx.get("schema_shadow"), dict):     # v79.11 (6): ELEMENT_SCHEMAS only -- the shadow admission whole
        state["schema_shadow"] = shadow_state(ctx["schema_shadow"])  # (the nightly's reasons; the counts keep numbers)
    state["candidate_articles"] = lawyer_method.candidate_articles(ctx)     # v79 (D3): the writer's check keeps them
    if with_objections:         # v79.8 (A4): the several clients' run concurrently (method_inputs_clients)
        mplan = method_objections(ctx, mplan)
    for key in ("thesis_selection_s", "objections_s"):
        state.setdefault("timings", {})[key] = (ctx.get("timings") or {}).get(key)
    return ctx, mplan


def similar_rulings(state: Dict[str, Any]) -> List[str]:
    """79.19.40.7 (item 3): the case's similar rulings' ids, best first -- what the vote or the map read
    (vote_pool.SIMILAR_KEY in the analysis); [] when neither ran."""
    from . import vote_pool
    return [str(x) for x in ((state or {}).get("analysis") or {}).get(vote_pool.SIMILAR_KEY) or []]


PASSAGE_CACHE_KEY = "passage_cache"      # 79.19.40.46.2 (part 2): state's, one answer's


def passage_ctx(ctx: Dict[str, Any], state: Dict[str, Any]) -> None:
    """79.19.40.46.1 (part 4, PASSAGE_BY_NUMBERS): the passage call's case material in the rulings' ctx -- the case's
    sentences as the fit receives them (applicability.facts_input; the system's assumptions never) and the case's
    questions (the intake's; ctx «asked» kept when set). Nothing with the switch off."""
    from . import applicability, rulings as rulings_mod
    if not rulings_mod.passage_by_numbers():
        return
    ctx["sentences"] = applicability.facts_input([s for s in state.get("sentences") or [] if isinstance(s, dict)
                                                  and s.get("source") != "sistema"])
    if not ctx.get("asked"):
        ctx["asked"] = list((state.get("intake") or {}).get("questions") or [])
    # 79.19.40.46.2 (part 2): the passages chosen in this answer, kept for its next build (cleared per answer)
    ctx["passage_cache"] = state.setdefault(PASSAGE_CACHE_KEY, {})


def rulings_record(ctx: Dict[str, Any], rows: Sequence[Dict[str, Any]], call=None) -> Dict[str, Any]:
    """v78 (RULINGS_RECORD): the answer's rulings record (rulings.build, on the graph, read-only), the lawyer's pronunce
    di riferimento of its articles (landmark_rulings: the store's, else his file's), and what the nightly reads: the
    charge, and whether it is a c.c. fattispecie of the record."""
    import neo4j
    from . import landmark_rulings, rulings
    from .main import NEO4J_DATABASE, driver
    records = ctx.get("records") or {}
    marks, sources = landmark_rulings.for_records(list(records), rows)
    # v79.19.29 (C2): the records' rulings fetched rulings.FETCH_WORKERS at once, then the record built as before
    prefetched = _isolated("rulings_prefetch", lambda: rulings.prefetch(ctx, rows, driver, NEO4J_DATABASE), {}) or {}
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        record = rulings.build(ctx, rows, session, call=call, landmarks=marks, prefetched=prefetched)
    charge = str((ctx.get("assessment") or {}).get("article") or "")
    record.update(charge=charge, charge_cc_fattispecie=charge.endswith(" c.c.") and charge in records,
                  landmark_sources=sources)
    return record


STEP_ASIDE_NO_CANDIDATE = {"id": "step_aside", "contesta": []}     # v79.12.1: no selection, so no controverted point


def writer_rulings(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]], case: str,
                   build: Optional[Callable] = None, call: Optional[Callable] = None,
                   labels: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
    """v79.19.20 (OPINION_WRITER, RULINGS_RECORD): the rulings record of the writer's material articles (its roads:
    opinion_writer.material) built as step_aside_answer builds its own (rulings_record; build: tests), then checked
    against the case (rulings.check_against_case: one batched call, the case's sentences by S-id -- state «sentences»,
    the system's assumptions never --): state["rulings_record"] the checked record (the writer's passages, and the
    section's: step_aside_answer prints its part the prose cites), state["rulings_check"] the log, logged
    rulings_check {kept, dropped, orientations_dropped, calls, s, error}. RULINGS_RECORD off: nothing. v79.19.33:
    labels -- these articles in place of the material's (step_rulings, writer_rulings_after_step); the log's
    «articles» the articles checked."""
    from . import opinion_writer, rulings as rulings_mod
    if not rulings_mod.enabled():
        return None
    if labels is None:
        m = opinion_writer.material(state, verified)
        labels = list(dict.fromkeys(m["lines"] + m.get("contract_type", []) + m["general_part"] + m["grade3"]
                                    + m["grade2"]))         # v79.19.28: the contract type's defining article too
    labels = list(labels)
    records = state.get("records") or {}
    chosen = {k: records[k] for k in labels if isinstance(records.get(k), dict)}
    record: Dict[str, Any] = {"kept": [], "orientations": [], "landmarks": {}, "log": {}}
    if chosen:
        ctx = {"records": chosen, "circumstances": {}, "case": case, "candidates": [dict(STEP_ASIDE_NO_CANDIDATE)],
               "assessment": {}, "similar_rulings": similar_rulings(state)}        # 79.19.40.7 (item 3)
        passage_ctx(ctx, state)                     # 79.19.40.46.1 (part 4): the case's sentences and questions
        record = (build or rulings_record)(ctx, rows) or record
    sentences = [(str(x["id"]), str(x.get("text") or "")) for x in state.get("sentences") or []
                 if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]
    checked, log = rulings_mod.check_against_case(record, sentences, call)
    log["articles"] = labels
    from . import found_listed      # 79.19.40.59 (part 6, FOUND_LISTED): the main articles and companions the labels
    extra = _isolated("found_listed_labels", lambda: found_listed.extra_labels(state, verified, labels, rows), []) \
        if found_listed.enabled() else []     # miss -- their own build, its rulings past the filters kept alone
    if extra:
        ectx = {"records": {k: records[k] for k in extra}, "circumstances": {}, "case": case,
                "candidates": [dict(STEP_ASIDE_NO_CANDIDATE)], "assessment": {},
                "similar_rulings": similar_rulings(state)}
        passage_ctx(ectx, state)
        more = _isolated("found_listed_build", lambda: (build or rulings_record)(ectx, rows), None) or {}
        if more.get(found_listed.AFTER_FILTERS):
            checked = {**checked, found_listed.AFTER_FILTERS: {**(checked.get(found_listed.AFTER_FILTERS) or {}),
                                                               **more[found_listed.AFTER_FILTERS]}}
        log["found_listed_extra"] = extra
    state["rulings_record"], state["rulings_check"] = checked, log
    _log("rulings_check", log)
    funnel_add(state, record, log)      # 79.19.40.30 (part 3a)
    return checked


# 79.19.40.30 (part 3a): the rulings' funnel per answer, from «found» to the check (state «rulings_funnel», summed over
# the check before the step and the one after it); opinion_writer.write adds what reached the writer and logs it
FUNNEL_ARTICLE_KEYS = ("found", "linked", "unparsed", "off_rubrica", "in_map", "graded", "kept", "passages")
FUNNEL_BUILD_KEYS = ("shortlisted", "linked_kept", "after_filters", "with_passage")


def funnel_add(state: Dict[str, Any], record: Optional[Dict[str, Any]], check: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.30 (part 3a): the record's build counts (each article's, then the funnel's) and the check's (judged,
    kept, dropped by why) added to state «rulings_funnel»."""
    f = state.setdefault("rulings_funnel", {})
    log = (record or {}).get("log") or {}
    arts = log.get("articles") or {}
    f["articles"] = int(f.get("articles") or 0) + len(arts)
    for k in FUNNEL_ARTICLE_KEYS:
        f[k] = int(f.get(k) or 0) + sum(int((v or {}).get(k) or 0) for v in arts.values())
    for k in FUNNEL_BUILD_KEYS:
        f[k] = int(f.get(k) or 0) + int((log.get("funnel") or {}).get(k) or 0)
    dropped = check.get("dropped") or []
    f["check_judged"] = int(f.get("check_judged") or 0) + len(check.get("kept") or []) \
        + sum(1 for d in dropped if d.get("id"))
    f["check_kept"] = int(f.get("check_kept") or 0) + len(check.get("kept") or [])
    why = f.setdefault("check_dropped", {})
    for d in dropped:
        why[str(d.get("why") or "")] = int(why.get(str(d.get("why") or "")) or 0) + 1
    return f


def step_ruling_labels(state: Dict[str, Any]) -> List[str]:
    """v79.19.33: the articles whose rulings are checked before the analysis step -- the step's likely lines: the live
    records (not dropped, not taken out by the fit) graded 3, the settled charge's (posture.choose_charge) and the
    frame's verified institution's claim articles (analysis_step.claim_entry) among the live records."""
    from . import analysis_step, case_frame
    records = state.get("records") or {}
    removed = fit_removed_keys(state)
    live = [label for label, rec in records.items() if isinstance(rec, dict) and not rec.get("dropped")
            and _key(_parse_label(label)) not in removed]
    held = case_frame.held(state)
    frame = case_frame._frame(held) if held else {}
    charge = str((state.get("charge") or {}).get("article") or "") if isinstance(state.get("charge"), dict) else ""
    text = " ".join(str(x.get("text") or "") for x in state.get("sentences") or [] if isinstance(x, dict))
    entry = analysis_step.claim_of(frame, charge, text, analysis_step.is_contractual(frame)).get("entry")   # v79.19.34
    from . import established       # 79.19.40.46 (part 1, STATED_ONLY): no rulings anchored on a guess
    if established.stated_only() and not established.stated_charge(state):
        charge = ""
    wanted = [label for label in live if (charge and analysis_step.same_article(label, charge))
              or any(analysis_step.claim_article(label, a) for a in (entry or {}).get("articles") or [])]
    return list(dict.fromkeys([label for label in live if records[label].get("grade") == 3] + wanted))


def step_rulings(state: Dict[str, Any], rows: Sequence[Dict[str, Any]], case: str, build: Optional[Callable] = None,
                 call: Optional[Callable] = None) -> Optional[Dict[str, Any]]:
    """v79.19.33 (RULINGS_REASONING, OPINION_WRITER): the rulings of the step's likely lines (step_ruling_labels)
    built and checked against the case before the analysis step (writer_rulings on those articles) -- the step reads
    the kept ones as elements (analysis_step.ruling_elements); the log marked «before_step». Off, RULINGS_RECORD off
    or no such article: nothing (the check runs after the step on the material, as before)."""
    from . import rulings as rulings_mod
    if not (rulings_mod.enabled() and rulings_mod.reasoning()):
        return None
    labels = step_ruling_labels(state)
    if not labels:
        return None
    checked = writer_rulings(state, None, rows, case, build=build, call=call, labels=labels)
    if state.get("rulings_check") is not None:
        state["rulings_check"]["before_step"] = True
    return checked


def writer_rulings_after_step(state: Dict[str, Any], verified: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                              case: str, build: Optional[Callable] = None, call: Optional[Callable] = None
                              ) -> Optional[Dict[str, Any]]:
    """v79.19.33: the rulings check for the writer -- no check before the step: writer_rulings as before (the
    material's articles); else the material's articles that check did not see, checked now (their own build and
    call) and merged into its record and log (kept and landmarks joined; «after_step» the articles checked now);
    none left: its record as it is."""
    from . import opinion_writer
    pre = state.get("rulings_check")
    if not (isinstance(pre, dict) and pre.get("before_step")):
        return writer_rulings(state, verified, rows, case, build=build, call=call)
    m = opinion_writer.material(state, verified)
    labels = list(dict.fromkeys(m["lines"] + m.get("contract_type", []) + m["general_part"] + m["grade3"]
                                + m["grade2"]))
    seen = {_key(_parse_label(x)) for x in pre.get("articles") or []}
    rest = [x for x in labels if _key(_parse_label(x)) not in seen]
    before = state.get("rulings_record") or {}
    if not rest:
        return before
    after = writer_rulings(state, verified, rows, case, build=build, call=call, labels=rest) or {}
    log = state.get("rulings_check") or {}
    marks = {k: list(v) for k, v in (before.get("landmarks") or {}).items()}
    for k, v in (after.get("landmarks") or {}).items():
        marks.setdefault(k, []).extend(v)
    record = {**before, "kept": list(before.get("kept") or []) + list(after.get("kept") or []), "landmarks": marks,
              "orientations": [], "checked": True,
              "checked_dropped": int(before.get("checked_dropped") or 0) + int(after.get("checked_dropped") or 0)}
    if "on_rule_pool" in before or "on_rule_pool" in after:       # 79.19.40.30 (part 3b): both checks' pools
        record["on_rule_pool"] = {**(before.get("on_rule_pool") or {}), **(after.get("on_rule_pool") or {})}
    if "line_pool" in before or "line_pool" in after:             # 79.19.40.33 (part 1): both builds' fixed sets
        record["line_pool"] = {**(before.get("line_pool") or {}), **(after.get("line_pool") or {})}
    from . import found_listed          # 79.19.40.59 (part 6, FOUND_LISTED): both builds' rulings past the filters
    if found_listed.AFTER_FILTERS in before or found_listed.AFTER_FILTERS in after:
        record[found_listed.AFTER_FILTERS] = {**(before.get(found_listed.AFTER_FILTERS) or {}),
                                              **(after.get(found_listed.AFTER_FILTERS) or {})}
    if before.get("on_rule_checked") or after.get("on_rule_checked"):   # 79.19.40.32 (part 2b): both checks' third
        record["on_rule_checked"] = True                                # answers
        record["on_rule_ok"] = list(before.get("on_rule_ok") or []) + list(after.get("on_rule_ok") or [])
    merged = {"kept": list(pre.get("kept") or []) + list(log.get("kept") or []),
              "dropped": list(pre.get("dropped") or []) + list(log.get("dropped") or []),
              "calls": int(pre.get("calls") or 0) + int(log.get("calls") or 0),
              "s": round(float(pre.get("s") or 0) + float(log.get("s") or 0), 2),
              "error": "; ".join(x for x in (pre.get("error"), log.get("error")) if x),
              "orientations_dropped": int(pre.get("orientations_dropped") or 0) + int(log.get("orientations_dropped")
                                                                                      or 0),
              "articles": list(pre.get("articles") or []) + rest, "before_step": True, "after_step": rest}
    if "on_rule_judged" in pre or "on_rule_judged" in log:          # 79.19.40.32 (part 2b)
        merged["on_rule_judged"] = list(pre.get("on_rule_judged") or []) + list(log.get("on_rule_judged") or [])
        merged["on_rule_ok"] = int(pre.get("on_rule_ok") or 0) + int(log.get("on_rule_ok") or 0)
    state["rulings_record"], state["rulings_check"] = record, merged
    return record


CO_CITED_LINE_WHY = "citato con la linea {lead} dalle sentenze"       # v79.19.20 (item 4): a line anchor's record


def _co_cited_query(lead: str) -> Dict[str, Any]:
    import neo4j
    from . import co_cited
    from .main import NEO4J_DATABASE, driver
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return co_cited.anchors(session, lead)


def _co_cited_grade(state: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows graded as grade_chosen grades them (a grade-0 row is not returned)."""
    from . import defensive_generation as dg
    analysis = _restored_analysis(state["analysis"])
    limits = {"graded": True}
    with dg.grading_limits(limits):
        return dg._filter_applicable_articles(state.get("text") or "", state.get("request") or "", rows, analysis)


def _co_cited_judge(state: Dict[str, Any], posture: Dict[str, Any], labels: List[str],
                    have: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The fit on these labels alone (applicability.judge, as applicability_fit calls it), as the second judge's
    verdicts (applicability.second_judge)."""
    from . import applicability, case_frame
    records = state.get("records") or {}
    norms = [applicability.norm_input(x, have.get(_key(_parse_label(x))), records.get(x), list(have.values()))
             for x in labels]
    facts = applicability.facts_input(state.get("sentences") or case_sentences(state))
    context = case_frame.fit_context(case_frame.held(state)) if case_frame.enabled() else ""
    from . import established       # 79.19.40.46 (part 2, REMEDY_BY_FUNCTION): the conduct's kind, one line
    context = established.with_condotta(state, context)
    result = applicability.judge(norms, facts, str((posture or {}).get("role") or ""), started=time.time(),
                                 frame_context=context, case_text=case_text(state))
    # 79.19.40.39.1 (part 5d): the calls' own times (status, seconds, a retry, the form re-ask) for fit_feed's log
    state["fit_calls_last"] = list(((result or {}).get("timing") or {}).get("calls") or []) \
        if isinstance(result, dict) else []
    if state.get("_fit_keep_judgments") and isinstance(result, dict):   # 79.19.40.45 (part 1a): fit_feed.before_line
        state["fit_judgments_last"] = [{k: r.get(k) for k in FIT_KEPT_KEYS} for r in result.get("judgments") or [] if r]
    return applicability.second_judge(result)


def line_anchors(state: Dict[str, Any], verified: Optional[Dict[str, Any]], posture: Dict[str, Any],
                 rows: Sequence[Dict[str, Any]], dead: set, query: Optional[Callable] = None,
                 fetch: Optional[Callable] = None, grade: Optional[Callable] = None,
                 judge: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """v79.19.20 (item 4, OPINION_WRITER): each verified line's co-cited anchors (co_cited.anchors; query: tests) -- a
    line other than round 1's lead (the frame's charge: state["co_cited_anchors"]). An anchor with a graded record is a
    candidate as it is (its row read when the rows hold none: the writer reads its text); one dead (abrogated, removed)
    is left; any other -- no record, or a record with no grade -- has its row (the rows', the reserve's, else the
    graph's: fetch) graded now (grade: as grade_chosen grades), a grade 2 or 3 written on its record (a new one:
    «citato con la linea … dalle sentenze»; an ungraded one made writable), its row kept in state["rows"]. The new
    records judged by the fit alone (judge: applicability.judge on them, OPINION_WRITER's second judge -- the verdicts
    merged into state["applicability"]["verdicts"], no other verdict moves; the procedure articles not judged, as
    applicability_fit leaves them). state["co_cited_lines"] [{lead, rulings, anchors, cites, s, stage «answer», already,
    dead, graded, records, fit}]; logged co_cited_anchors. The rows added (for the writer's rows); [] with nothing to do."""
    from . import applicability, co_cited, opinion_writer
    state.pop("co_cited_lines", None)
    records = state.get("records")
    if not co_cited.enabled() or not isinstance(records, dict):
        return []
    done = {_key(_parse_label(x)) for x in [(state.get("co_cited_anchors") or {}).get("lead")] if x}
    leads = [x for x in dict.fromkeys(opinion_writer.line_labels(verified)) if _key(_parse_label(x)) not in done]
    if not leads:
        return []
    query = query or _co_cited_query
    by_key = {_key(_parse_label(x)): x for x in records}
    have = {_key(r["_article"]): r for r in rows or [] if r.get("_article")}
    for r in _restored_rows(list(state.get("reserve") or []) + list(state.get("general_part_rows") or [])):
        if r.get("_article"):
            have.setdefault(_key(r["_article"]), r)
    logs: List[Dict[str, Any]] = []
    todo: Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]] = {}       # key -> (label, its lead's log)
    row_only: List[Tuple[str, str]] = []
    for lead in leads:
        got = _isolated("co_cited_query", lambda: query(lead), None) or {"lead": lead, "rulings": 0, "anchors": []}
        log = {**got, "stage": "answer", "already": [], "dead": [], "graded": {}, "records": [], "fit": {}}
        logs.append(log)
        for label, _ in got.get("anchors") or []:
            k = _key(_parse_label(label))
            rec = records.get(by_key.get(k, ""))
            if k in dead:
                log["dead"].append(label)
            elif isinstance(rec, dict) and isinstance(rec.get("grade"), int):
                log["already"].append(label)
                if k not in have and not rec.get("dropped") and k not in row_only:
                    row_only.append(k)
            elif k not in todo:
                todo[k] = (label, log)
    wanted = [k for k in list(todo) + row_only if k not in have]
    added: List[Dict[str, Any]] = []
    if wanted:
        from . import cenni
        fetch = fetch or cenni.graph_tools(_documents)[0]
        for r in _isolated("co_cited_fetch", lambda: fetch(wanted), []) or []:
            if r.get("_article") and _key(r["_article"]) not in have:
                have[_key(r["_article"])] = r
                if _key(r["_article"]) in row_only:
                    added.append(r)
    graded_rows = [have[k] for k in todo if k in have]
    judged: List[str] = []
    if graded_rows:
        got_rows = _isolated("co_cited_grading", lambda: (grade or _co_cited_grade)(state, graded_rows), []) or []
        grades = {_key(r["_article"]): r.get("_grade") for r in got_rows if r.get("_article")}
        for k, (label, log) in todo.items():
            g = grades.get(k) if k in have else None
            log["graded"][label] = g if isinstance(g, int) else (0 if k in have else None)
            if not isinstance(g, int) or g < 2:
                continue
            why = CO_CITED_LINE_WHY.format(lead=log["lead"])
            have_label = by_key.get(k)
            rec = records.get(have_label) if have_label else None
            if isinstance(rec, dict):           # an ungraded record: graded now, writable
                rec["grade"] = g
                if rec.get("dropped"):
                    rec["dropped"] = None
                rec["kept"] = [f"grado {g}", why] + [x for x in rec.get("kept") or [] if not str(x).startswith("grado ")
                                                     and x != "elencato nel tema"]
                name = have_label
            else:
                row = have[k]
                name = label
                records[name] = {"article": name, "rubrica": _row_rubrica(row) or "", "topic": "", "grade": g,
                                 "issue": str(row.get("_grade_issue") or ""), "kept": [f"grado {g}", why],
                                 "dropped": None, "requisites": [], "linked": "", "answer": {}, "co_cited": log["lead"]}
            log["records"].append(name)
            judged.append(name)
            added.append(have[k])
    if added:
        state["rows"] = list(state.get("rows") or []) + [_compact_row(r) for r in added]
    fit = state.get("applicability")
    if judged and applicability.enabled() and isinstance(fit, dict) and isinstance(fit.get("verdicts"), dict):
        skip = [x for x in judged if opinion_writer.procedure_article(x, records.get(x))]
        ask = [x for x in judged if x not in skip]
        from . import fit_passage       # 79.19.40.66 (E, WRITER_FIT_PASSAGE): the judgments' passages kept apart
        keep = fit_passage.enabled() and bool(ask)
        if keep:
            state["_fit_keep_judgments"] = True
        try:
            verdicts = (_isolated("co_cited_fit", lambda: (judge or _co_cited_judge)(state, posture, ask, have), {})
                        or {}) if ask else {}
        finally:
            if keep:
                state.pop("_fit_keep_judgments", None)
        fit["verdicts"].update(verdicts)
        if keep:
            fit_passage.keep_late(state, state.pop("fit_judgments_last", None))
        if skip:
            fit["not_judged"] = list(dict.fromkeys(list(fit.get("not_judged") or []) + skip))
        for log in logs:
            log["fit"] = {x: (verdicts.get(x) or {}).get("fit") for x in log["records"] if x in ask}
    state["co_cited_lines"] = _jsonable(logs)
    for log in logs:
        _log("co_cited_anchors", log)
    return added
# v79.19.2 (item 4): why the method stepped aside -- a closed vocabulary, the one word both events carry
STEP_ASIDE_NO_ACTION = "no_action"          # no norm confers an action on the claimant (lawyer_method.client_refusal)
STEP_ASIDE_PLACEHOLDER = "placeholder"      # the main line is the placeholder thesis (no candidate line)
# v79.19.3 (row 76): the decomposition's own two -- the decisive article's text not fetched, or split into no element
STEP_ASIDE_UNREAD = "unread"                # lawyer_method.NOT_APPLIED_WHY["unread"] (decompose_records)
STEP_ASIDE_UNDECOMPOSED = "undecomposed"    # lawyer_method.NOT_APPLIED_WHY["undecomposed"] (decompose_records)
STEP_ASIDE_UNKNOWN = "unknown"              # the state carries no reason: logged as such, never read as the placeholder
STEP_ASIDE_REASONS = (STEP_ASIDE_NO_ACTION, STEP_ASIDE_PLACEHOLDER, STEP_ASIDE_UNREAD, STEP_ASIDE_UNDECOMPOSED)


def step_aside_reason(reason: Any) -> str:
    """v79.19.3 (row 76): the reason as the events carry it -- one of STEP_ASIDE_REASONS, else STEP_ASIDE_UNKNOWN."""
    return str(reason) if reason in STEP_ASIDE_REASONS else STEP_ASIDE_UNKNOWN


def method_aside_record(reason: str, refusal: Dict[str, Any], items: Sequence[Any], article: str = "",
                        charge: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """v79.19.2 (item 4): what the method had computed when it stepped aside, kept in state["method_aside"] -- per
    client: the records it assessed (label, status counts), the charge it held, the candidate lines (tesi, argued) and
    the plan's main line; with the refusal's reason, why and tesi. v79.19.3 (row 76): the article it stepped aside
    on and the charge rule that produced it («charge_rule»: {rule, scores…}, posture.choose_charge's or the
    decomposition's source)."""
    out: Dict[str, Any] = {"reason": step_aside_reason(reason), "why": str(refusal.get("why") or ""),
                           "tesi": str(refusal.get("tesi") or ""), "article": str(article or ""),
                           "charge_rule": dict(charge or {}), "clients": []}
    for name, ctx, plan in items or []:
        ctx, plan = ctx or {}, plan or {}
        records = ctx.get("records") or {}
        sols = plan.get("soluzioni") or ctx.get("candidates") or []
        out["clients"].append({
            "client": str(name or ctx.get("client") or ""),
            "charge": dict(ctx.get("charge") or {}),
            "records": {str(x): {"status": {k: sum(1 for r in (rec.get("requisites") or []) if r.get("status") == k)
                                            for k in ("provato", "da_provare", "escluso", "non_risulta", "contestato")},
                                 "dropped": bool(rec.get("dropped")), "charged": bool(rec.get("charged"))}
                        for x, rec in records.items() if isinstance(rec, dict)},
            "lines": [{"tesi": str(t.get("tesi") or "")[:200], "article": t.get("article") or t.get("articolo"),
                       "argued": t.get("argued"), "placeholder": bool(t.get("placeholder"))}
                      for t in sols if isinstance(t, dict)][:12],
            "main": str((plan.get("principale") or plan.get("linea_principale") or "") if isinstance(plan, dict)
                        else "")[:200],
            "no_action": str(ctx.get("no_action") or "")[:200]})
    return out


def _same_spacing(old: str, new: str) -> str:
    """new with old's leading and trailing whitespace (a section's body as answer_ledger.rejoin puts it back)."""
    old = old or ""
    return old[:len(old) - len(old.lstrip())] + (new or "").strip() + old[len(old.rstrip()):]


def step_aside_cited(state: Dict[str, Any], draft: str) -> List[str]:
    """v79.12.1: the record labels the prose cites, in the prose's order."""
    from . import citations
    records = state.get("records") or {}
    by_key = {_key(_parse_label(label)): label for label in records}
    return list(dict.fromkeys(by_key[_key(ref)] for ref in citations.article_refs(draft or "") if _key(ref) in by_key))


def step_aside_own(state: Dict[str, Any], case: str = "") -> List[str]:
    """v79.12.1 (review): the case's own articles on the step-aside path -- the records', the one the method stepped
    aside on (its why and lines), the ones the case text names."""
    from . import citations
    texts = [str(state.get("method_refused") or "")] + [str(x) for x in state.get("method_refused_lines") or []] + \
        [case or ""]
    return list(dict.fromkeys(list(state.get("records") or {})
                              + [citations.label(r) for t in texts for r in citations.article_refs(t)]))


# v79.19.15 (release): the writer's actual size and call time, in both «opinion_writer» events
WRITER_SIZE_KEYS = ("prompt_chars", "material_chars", "omitted", "call_s", "seconds")


PAGE_PLAN_SKIP_WHY = "il parere non legge il piano: nessun termine imprescrittibile, nessun blocco danni, nessuna alternativa"


def page_plan_skip(analysis: Dict[str, Any], asked_blocks: Sequence[Dict[str, Any]] = ()) -> str:
    """v79.19.29 (F): why the page's plan (ptw.make_plan and its checks) is not made before the opinion -- "" when it
    is. With OPINION_WRITER on, the opinion path reads the plan only (a) through the procedural section the writer is
    given (render_computed.render): the no-prescription terms ptw.for_the_plan keeps (those whose action the plan
    names) and the party (the plan's parte_assistita and posizione), which only the damages block reads
    (client_damaged, the side); (b) through the alternatives written early (a requested «alternative» block). None in
    play -- no no-prescription term, no damages signal, no alternative asked -- the plan feeds the page alone: skipped,
    and made after all when the opinion fails and the page is written. OPINION_WRITER off: never skipped."""
    from . import fact_signals
    if not opinion_flag():
        return ""
    if any(isinstance(b, dict) and b.get("kind") == "alternative" for b in asked_blocks or []):
        return ""
    signals = _signals(analysis)
    if any(isinstance(t, dict) and t.get("status") == fact_signals.NO_PRESCRIPTION_STATUS
           for t in signals.get("terms") or []):
        return ""
    if signals.get("damages"):
        return ""
    return PAGE_PLAN_SKIP_WHY


def opinion_flag() -> bool:
    """v79.19.9 (Part 2): OPINION_WRITER (opinion_writer.enabled)."""
    from . import opinion_writer
    return opinion_writer.enabled()


def offence_facts_of(offences: Sequence[Tuple[str, str]], rows: Sequence[Dict[str, Any]],
                     all_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """4 Dec review (row 170): {number: procedural facts} of the procedure block's offences -- the planned rows'
    (procedural_facts.by_number(rows), as before), else the offence's own row among all the live rows. posture.
    procedure_offences keeps the charged offence whether or not the page's cap planned it (capped_refs); read from the
    planned rows only, a charge that is no planned reference had no facts and the block printed PROCEDURE_UNKNOWN: on
    the PM's fraud case 5 of 8 saved runs (640 c.p. among «single_shot_cap.planned» 3 of 8: exactly the 3 computed),
    its record holding the d'ufficio condition in 8 of 8. Logged «procedure_facts_own_row» {articles}."""
    from . import procedural_facts
    facts = procedural_facts.by_number(rows)
    for n, _ in offences:           # 79.19.40.42 (part 3b): a law's article -- its own row's facts
        if " " in str(n).strip() and n not in facts:
            got = procedural_facts.law_facts(str(n), list(rows or []) + list(all_rows or []))
            if got:
                facts[n] = got
    missing = [n for n, _ in offences if n not in facts]
    if missing:
        own = procedural_facts.by_number(all_rows)
        found = [n for n in dict.fromkeys(missing) if n in own]
        facts.update({n: own[n] for n in found})
        if found:
            _log("procedure_facts_own_row", {"articles": [f"{n} c.p." for n in found]})
    return {n: facts[n] for n, _ in offences if n in facts}


def frame_settled_facts(state: Dict[str, Any], offence_facts: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """v79.19.30: each offence's d'ufficio conditions read against the case frame (procedural_facts.settled_by_frame:
    an offender-side party employed by, or in office with, the offended -- art. 61 n. 11; a charged 625 c.p.), the
    verdict again; logged «procedibilita_frame» {article: [{condition, why}]} when one is settled."""
    from . import case_frame, procedural_facts
    got = case_frame.held(state)
    if got is None:
        return offence_facts
    frame = got["frame"]
    charges = case_frame.charges(state)
    words = " ".join(str(a.get("frase") or a.get("descrizione") or "") for a in case_frame._addebiti(frame))
    out, settled = {}, {}
    for n, f in offence_facts.items():
        out[n] = procedural_facts.settled_by_frame(f, frame, charges, words)
        new = [{"condition": c.get("text", "")[:160], "why": c.get("why")} for c in out[n].get("ufficio_condizioni") or []
               if c.get("by") == "frame"]
        if new:
            settled[f"{n} c.p."] = new
    if settled:
        _log("procedibilita_frame", settled)
    return out


def opinion_answer(state: Dict[str, Any], page: str, rows: Sequence[Dict[str, Any]], case: str, rendered: str) -> str:
    """v79.19.9 (Part 2, OPINION_WRITER): the opinion as the answer -- the checked prose with the code-rendered
    procedural section as its own section (opinion_writer.final_text), then through step_aside_answer (the grounded-rule
    check on the prose, the code-made rulings section for the record articles it cites), as the step-aside path prints
    today. The page stays in state["page_text"], the opinion in state["opinion_text"]; logged «opinion_writer»
    {opinion_text, opinion_checks, articles, lines, texts, seconds, error, page_chars, opinion_chars}. v79.19.10 (item
    3): after step_aside_answer, every mapped document title in its legal citation (corpus_laws.cite_titles, as the
    page's law_titles step does), the replacements logged «titles_cited». 79.19.40.11 (item 1): a case on a matter
    data/out_of_corpus_matters.json lists carries out_of_corpus.limits' block under the text when the matter's readiness
    record or the case shows a gap (logged «matter_limits»). 79.19.40.11 (item 3, SOURCES_CURRENCY): the sources block
    last (law_currency.block_for on the lines and the articles the text cites), logged «sources_block»."""
    from . import corpus_laws, opinion_writer
    op = dict(state.get("opinion_writer") or {})
    unavailable = str((op.get("procedure_unavailable") or {}).get("line") or "")     # 79.19.40.12 (F)
    from . import found_listed          # 79.19.40.59 (part 6): the rulings past the filters, before the record is cut
    after59 = (state.get("rulings_record") or {}).get(found_listed.AFTER_FILTERS) if found_listed.enabled() else None
    text = step_aside_answer(state, opinion_writer.final_text(op.get("text") or "", rendered, unavailable), rows, case,
                             rendered)
    from . import client_position       # 79.19.40.59 (part 1, CLIENT_POSITION): no verified position, said in one line
    unsettled = client_position.not_established_line(state)
    if unsettled and text:
        text = f"{unsettled}\n\n{text}"
    if client_position.always() and text:    # 79.19.40.60 (part 3): the one side line -- OPINION_NOTE's party sentence
        from . import opinion_note as _on60  # when that prints, else here (the page's header lines are not this text)
        line60 = "" if _on60.enabled() else client_position.side_line(state)
        if line60:
            text = f"{line60}\n\n{text}"
    titles: List[Dict[str, str]] = []
    text = corpus_laws.cite_titles(text, titles, op.get("articles") or [])     # 79.19.40.12 (G): the given labels
    from . import followup, opinion_note    # 79.19.40 (OPINION_NOTE): the note above, the closing line under -- by code
    if opinion_note.enabled() or followup.enabled():
        # 79.19.40.5 (item 1): the conversation's side, read from the frame at the first turn and kept with the session
        _isolated("conversation_side", lambda: followup.settle_side(state, followup_side))
    from . import out_of_corpus     # 79.19.40.11 (item 1): a listed matter's limits block -- by code
    state.pop("matter_limits", None)
    if out_of_corpus.case_matter(state):
        limits_log: Dict[str, Any] = {}
        block = _isolated("matter_limits", lambda: out_of_corpus.limits(state, case, limits_log, answer_rows=rows),
                          "") or ""
        _log("matter_limits", {**limits_log, "block": block})
        if block:
            state["matter_limits"] = block          # OPINION_NOTE: printed by opinion_note.apply, before the closing
            if not opinion_note.enabled():
                text = "\n\n".join(x for x in ((text or "").strip(), block) if x)
    if opinion_note.enabled():
        note_log: Dict[str, Any] = {}
        text = _isolated("opinion_note", lambda: opinion_note.apply(text, state, note_log), text) or text
        _log("opinion_note", note_log)
    if found_listed.enabled():      # 79.19.40.59 (part 6, FOUND_LISTED): the two code blocks, before the sources
        text = _isolated("found_listed", lambda: found_listed.apply(state, text, after59), text) or text
    from . import law_currency      # 79.19.40.11 (item 3, SOURCES_CURRENCY): the sources block, last -- by code
    state.pop("sources_block", None)
    if law_currency.enabled():
        src_log: Dict[str, Any] = {}
        given = [str(a) for a in (op.get("articles") or [])]
        labels = [a for _, a in opinion_note.state_lines(state)] + opinion_note.cited(text, given)
        block = _isolated("sources_block", lambda: law_currency.block_for(labels, list(rows or []) +
                                                                          list(state.get("rows") or []), src_log,
                                                                          case=case), "") or ""
        _log("sources_block", {**src_log, "block": block})
        if block:
            state["sources_block"] = block
            text = "\n\n".join(x for x in ((text or "").strip(), block) if x)
    state["page_text"], state["opinion_text"] = page, text
    _log("opinion_writer", {"opinion_text": text, "opinion_checks": op.get("checks") or {}, "articles": op.get("articles"),
                            "lines": op.get("lines"), "texts": op.get("texts"), "seconds": op.get("seconds"),
                            "error": op.get("error") or "", "prompt_chars": op.get("prompt_chars"),
                            "page_chars": len(page or ""), "opinion_chars": len(text), "titles_cited": titles[:20],
                            "material": op.get("material") or {},        # v79.19.12 (item 2)
                            **{k: op.get(k) for k in WRITER_SIZE_KEYS}})
    return text


OPINION_SKIPPED_STAGES = ("method", "write")


def opinion_only(state: Dict[str, Any], numbers: Sequence[int], rows: Sequence[Dict[str, Any]],
                 cited_rows: Sequence[Dict[str, Any]], documents: Sequence[Dict[str, Any]], case: str, rendered: str,
                 t0: float) -> Tuple[str, List[Dict[str, Any]]]:
    """v79.19.10 (item 4, OPINION_WRITER): the answer with an opinion written -- opinion_answer on no page (the
    lawyer's method and the page's sections are not run: the stage meter has no method_s, jobs_s, write_s nor the
    review stages), then the citations, as _write_answer ends. state["page_text"] is "". Logged opinion_page_skipped
    {stages, answer_s, opinion_s}: the stages not run and this answer's seconds -- the seconds the page cost are
    those of the same case run with the page (method_s + jobs_s + write_s and the review stages of answer_stages)."""
    from .stage_meter import mark
    from . import defensive_generation as dg
    # 79.19.40 (FOLLOWUP_NARROW): the writer's annotated texts (opinion_writer.write hands them over with the flag on)
    # saved with the session as the working set -- never kept twice in the state
    working = (state.get("opinion_writer") or {}).pop("working_texts", None)
    procedure_input = state.pop("_procedure_input", None)
    draft = opinion_answer(state, "", rows, case, rendered)
    if working is not None:
        from . import followup
        _isolated("followup_set", lambda: followup.build(state, working, rendered, procedure_input))
    for n in numbers:
        state.setdefault("answers", {})[str(n)] = {"version": state.get("version"), "chars": len(draft)}
    mark("citations")
    citations = _isolated("citations", lambda: [c for c in dg._rows_to_sources(dg._draft_sources(
        draft, list(cited_rows), [], documents)) if c.get("sections")], []) or []
    state.setdefault("timings", {})["answer_s"] = round(time.time() - t0, 1)
    _log("opinion_page_skipped", {"stages": list(OPINION_SKIPPED_STAGES), "answer_s": state["timings"]["answer_s"],
                                  "opinion_s": (state.get("opinion_writer") or {}).get("seconds")})
    _log("answer_timings", {k: v for k, v in state["timings"].items() if k.startswith("answer") or k == "records_link_s"})
    return draft, citations


def step_aside_answer(state: Dict[str, Any], draft: str, rows: Sequence[Dict[str, Any]], case: str = "",
                      rendered: str = "", build: Optional[Callable] = None) -> str:
    """v79.12.1: the method stepped aside (state["method_refused"]) -- the prose answer keeps the method's checks:
    Block B's grounded-rule check on every written section (the rendered procedural section, code-written, aside), in
    the form a plain opinion allows (rule_statements.check_declared): the decisive article has no record elements here,
    so the full check would strip every rule on the case's own norms -- only a sentence declaring another norm
    applicable («applicabile», «si applica», «configurabile», «ricorre la fattispecie», «integra il reato») and naming
    an article outside the case's own (step_aside_own) with no record element or registry passage on it is removed,
    «removed» in the ledger; then §5 (rulings.section_text) from the rulings record built for the record articles the
    prose cites (rulings_for_record; build: rulings_record), after the «Norme e giurisprudenza» section (or last). No
    thesis was selected: no point is controverted, so no orientation -- each ruling is graded on its article's elements.
    Logged (step_aside_answer). v79.19.20: with the writer's checked record (state «rulings_check», writer_rulings) no
    record is built -- its part the prose cites is printed (rulings.cited_part), nothing the check has not seen."""
    from . import answer_ledger, plan_then_write as ptw, rule_statements, rulings as rulings_mod
    records = state.get("records") or {}
    cited = step_aside_cited(state, draft)
    record = None
    used: Optional[List[str]] = None
    checked = state.get("rulings_record") if state.get("rulings_check") is not None else None
    if checked is not None and rulings_mod.reasoning():
        # v79.19.33: the rulings the prose used (by their number and year), wherever their article; the other kept
        # rulings on the articles it cites -- «Pronunce» the first, «Altre pronunce» the rest (section_text's used)
        used = rulings_mod.rulings_used(checked, draft)
        part = rulings_mod.cited_part(checked, cited)
        record = {**part, "kept": [r for r in checked.get("kept") or [] if r.get("estremi") in used
                                   or r.get("article") in set(cited)],
                  "landmarks": {k: v for k, v in (checked.get("landmarks") or {}).items()
                                if k in set(cited) or any(x.get("estremi") in used for x in v or [])}}
        if not record["kept"] and not record["landmarks"] and not cited:
            record = None
        state["rulings_record"] = record or rulings_mod.cited_part(checked, [])
    elif checked is not None:   # v79.19.20: the writer's checked record -- no ruling the check has not seen
        record = rulings_mod.cited_part(checked, cited) if cited else None
        state["rulings_record"] = record or rulings_mod.cited_part(checked, [])     # what is printed, as before
    elif cited and rulings_mod.enabled():
        ctx = {"records": {k: records[k] for k in cited}, "circumstances": {}, "case": case,
               "candidates": [dict(STEP_ASIDE_NO_CANDIDATE)], "assessment": {}}
        record = _isolated("rulings_for_record", lambda: (build or rulings_record)(ctx, rows), None)
    if checked is not None and used is not None and state.get("line_fixed") and rulings_mod.line_fixed():
        # 79.19.40.34 (part 1): the line's articles' rulings -- those the prose cites, then RULINGS_LINE_PRINT others
        from . import opinion_writer
        record, used, line_print = rulings_mod.line_printed(
            record or rulings_mod.cited_part(checked, []), state["line_fixed"], draft, used,
            lambda a, b: opinion_writer._key(a) == opinion_writer._key(b))
        state["rulings_record"] = record
        opinion_writer.log_line_printed(state, line_print)
    if checked is not None and state.get("rulings_on_rule"):     # 79.19.40.30 (part 3c): the rulings given on the
        record = {**(record or rulings_mod.cited_part(checked, [])), "on_rule": list(state["rulings_on_rule"])}  # rule
    if record is not None:
        state["rulings_record"] = record
    src = rule_statements.sources({"records": records, "circumstances": {}, "rulings_record": record or {}}, rows)
    skip = {ptw.SECTION_TITLES[4]} if rendered else set()
    rules_log: List[Dict[str, str]] = []
    before = answer_ledger.sections_of(draft)
    own = step_aside_own(state, case)
    after = [(t, x if t in skip else _same_spacing(x, rule_statements.check_declared(x, src, own, rules_log)))
             for t, x in before]
    if rules_log:
        from . import opinion_writer     # 79.19.40.14 (item 4a): one line per removal
        opinion_writer.log_removals([{"check": "step_aside:rules", "reason": str(e.get("reason") or ""),
                                      "text": str(e.get("sentence") or "")[:300]} for e in rules_log], "step_aside")
        ledger = answer_ledger.Ledger()
        ledger.record("step_aside:rules", before, after)
        merge_removals(state, [e for e in ledger.entries if e["kind"] in ("removed", "rewritten")])
        draft = answer_ledger.rejoin(draft, after)
    if record is not None:
        section = rulings_mod.section_text(record, used=used)        # v79.19.33: used None -- as before
        parts = answer_ledger.sections_of(draft)
        norms = ptw.SECTION_TITLES[2]
        if any(t == norms for t, _ in parts):
            draft = answer_ledger.rejoin(draft, [(t, _same_spacing(x, f"{x.strip()}\n\n{section}") if t == norms
                                                  else x) for t, x in parts])
        else:
            draft = f"{draft.rstrip()}\n\n{section}"
    # v79.19.2 (item 4): the closed vocabulary; v79.19.3 (row 76): a missing reason is «unknown», never the placeholder;
    # the article the method stepped aside on and the charge rule that produced it
    _log("step_aside_answer", {"reason": step_aside_reason(state.get("method_refused_reason")),
                               "article": str(state.get("method_refused_article") or ""),
                               "why": dict(state.get("method_refused_why") or {}),
                               "cited": cited, "own": own, "kept": len((record or {}).get("kept") or []),
                               "rule_statements_removed": rules_log,
                               **({"rulings_used": used} if used is not None else {})})      # v79.19.33
    return draft


def rulings_writer_block(state: Optional[Dict[str, Any]]) -> str:
    """v78: the registry for the norms writer ("" without one)."""
    from . import rulings
    return rulings.registry_block((state or {}).get("rulings_record")) if method_mode(state) else ""


# --- v62: the requested blocks (intake's requested_blocks), sections in the asked order -----------------------------------
CENNI_TOKENS, ALTERNATIVES_TOKENS = 450, 700
QUESITO_TOKENS, QUESITO_TITLE_CHARS = 700, 160


def quesito_material(state: Dict[str, Any], refs: Sequence[tuple], rows: Sequence[Dict[str, Any]], rendered: str
                     ) -> str:
    """v65: what a «quesito» is answered from -- the record (the SCHEDE of the answer's articles: issue_records.
    writer_block), the procedural section the code rendered, and the store's facts of the answer's articles
    (procedural_facts, by code)."""
    from . import issue_records, procedural_facts
    parts = []
    records = state.get("records") or {}
    schede = issue_records.writer_block(records, list(refs), state.get("sentences") or [], state.get("questions") or [],
                                        penal=penal_posture(state), defending=defending_posture(state)) \
        if records else ""
    if schede:
        parts.append(schede)
    if (rendered or "").strip():
        parts.append(f"PROFILI PROCESSUALI (calcolati dal codice):\n{rendered.strip()}")
    lines, quoted = [], []
    for code in procedural_facts.CODES:
        for number, facts in procedural_facts.by_number(rows, code).items():
            label = f"{number} {code}"
            items = [f"{k}: {v}" for k, v in facts.items() if isinstance(v, str) and v and k in STORE_FACT_KEYS]
            terms, info = procedural_facts.term_lines(facts, label)          # v66: the one accessor
            items += terms + procedural_facts.from_lines(facts, label)
            if info["ambiguous"]:
                quoted.append(label)
            if items:
                lines.append(f"- art. {label}: " + "; ".join(x for x in items if x))
    if quoted:
        _log("store_terms", {"where": "quesito", "ambiguous": quoted})
    if lines:
        parts.append("FATTI PROCESSUALI DEL CODICE (dal testo degli articoli):\n" + "\n".join(lines))
    return "\n\n".join(parts)


STORE_FACT_KEYS = ("procedibilita", "querela_termine", "remissione", "competenza", "pena")      # v66: the terms apart


def store_terms_for(posture: Dict[str, Any], analysis: Dict[str, Any], rows: Sequence[Dict[str, Any]], fetch=None
                    ) -> Dict[str, Dict[str, Any]]:
    """v66: {label: the store's facts} of the articles whose terms §4 shows -- the closed list's «store» articles
    (render_computed.store_articles) and the computed terms' (fact_signals) -- from the answer's rows, the others read in
    one call (fetch: the graph's). Logged."""
    from . import cenni, procedural_facts, render_computed
    labels = list(render_computed.store_articles(posture))
    labels += [x for x in (render_computed.ref_label(t.get("ref")) for t in _signals(analysis).get("terms") or [])
               if x and x.split(" ", 1)[1] in procedural_facts.CODES]
    labels = [x for x in dict.fromkeys(labels) if x.split(" ", 1)[1] in procedural_facts.CODES]
    if not labels:
        return {}
    have = {_label(_key(r["_article"])): r for r in rows if r.get("_article")}
    missing = [_parse_label(x) for x in labels if x not in have]
    if missing:
        fetch = fetch or cenni.graph_tools(_documents)[0]
        for r in _isolated("store_terms_fetch", lambda: fetch(missing), []) or []:
            if r.get("_article"):
                have.setdefault(_label(_key(r["_article"])), r)
    out: Dict[str, Dict[str, Any]] = {}
    for label in labels:
        row = have.get(label)
        if row is None:
            continue
        number, code = _parse_label(label)
        facts = procedural_facts.by_number([{**row, "_article": (number, code)}], code).get(number)
        if facts:
            out[label] = facts
    _log("store_terms", {"where": "lettura", "articles": labels, "read": sorted(out),
                         "ambiguous": sorted(x for x, f in out.items() if f.get("termine_ambiguo"))})
    return out


def quesito_title(question: str) -> str:
    """v65: a «quesito» section's heading -- the question itself, one line, capitalised, cut at a word."""
    text = " ".join(str(question or "").replace("*", "").split())
    text = text if len(text) <= QUESITO_TITLE_CHARS else text[:QUESITO_TITLE_CHARS].rsplit(" ", 1)[0] + "…"
    return C.capital(text)
CENNI_TEXT_CHARS = 2400


def _row_rubrica(row: Dict[str, Any]) -> str:
    from . import rule_quote
    sec = row.get("s") or {}
    return rule_quote.clean_rubrica(str(sec.get("titolo_articolo") or row.get("rubrica") or "")).rstrip(" .")


def cenni_rows(state: Dict[str, Any], subjects: Sequence[str], analysis: Dict[str, Any], search=None, fetch=None,
               index=None, rows: Sequence[Dict[str, Any]] = ()) -> Dict[str, List[Dict[str, Any]]]:
    """{subject: the rows of the articles grounding its «cenni»} -- v63 (cenni.resolve): a general concept on its
    general-part articles (the concepts table, else the institutions index's general articles), an article the subject
    names by its rubrica, nothing else ([]: the cenni cite none). The case's rows (rows, state's rows and reserve)
    first; search (the rubrica search: first_read_search), fetch (articles by number) and index default to the graph's.
    Logged."""
    from . import cenni
    pool = list(rows or []) + _restored_rows(state.get("rows")) + _restored_rows(state.get("reserve"))
    if search is None:
        def search(names):
            from .main import NEO4J_DATABASE, driver
            return first_read_search(driver, NEO4J_DATABASE, _documents(), names, area_codes(analysis),
                                     user_text=case_text(state))[0]
    if fetch is None or index is None:
        graph_fetch, graph_index = cenni.graph_tools(_documents)
        fetch, index = fetch or graph_fetch, index or graph_index

    def guarded(name, call):
        return lambda *a: _isolated(name, lambda: call(*a), []) or []
    out, log = cenni.resolve(subjects, pool, area_codes(analysis), fetch=guarded("cenni_fetch", fetch),
                             index=guarded("cenni_index", index), search=guarded("cenni_search", search))
    _log("cenni_rows", log)
    return out


def special_signals(state: Dict[str, Any]) -> Optional[Dict[str, bool]]:
    """v65: {special law id: its domain signal is in the first read} (special_laws); None without a first read."""
    from . import special_laws
    read = state.get("read")
    return special_laws.signals(special_laws.read_text(read)) if read else None


def general_part_out(refs: Sequence[tuple], named: set) -> List[tuple]:
    """v64: the answer's articles without a general-part one (c.p. Libro I) the user does not name -- it enters only
    through general_rows' roads. Logged."""
    from . import cenni
    out = [r for r in refs if not cenni.general_part(r) or _key(r) in named]
    if len(out) < len(refs):
        _log("general_part_out", {"dropped": [_label(_key(r)) for r in refs if r not in out]})
    return out


DECOMPOSE_WHY = {"charge": "addebito", "alternative": "qualificazione alternativa", "named": "nominata dall'utente",
                 "defence": "difesa di parte generale", "ranked": "candidata dalla classifica del recupero",   # v79
                 "claim": "domanda (ipotesi principale della prima lettura)",
                 "hypothesis": "addebito (ipotesi di reato della prima lettura)",      # v79 (C4)
                 "remedy": "rimedio civile della persona offesa",                     # v79.12.4 (item 1)
                 "frame_alternative": "altro addebito o articolo letto dal quadro",    # v79.19.0 (items 3, 5)
                 "posture_demoted": "ipotesi della lettura respinta dall'evento, retrocessa",  # v79.19.1 (item 6a)
                 "distinction": "articolo di una nota di distinzione"}                     # 79.19.40.23


def read_source(records: Dict[str, Any], labels: Sequence[str], hypothesis: Optional[Dict[str, Any]] = None
                ) -> Dict[str, Any]:
    """v79.19.3 (row 76): a candidate read from the first read's hypothesis -- {"rule": "read_hypothesis", "line": the
    hypothesis's line, "scores": {label: [provato, escluso, elements]} for the hypothesis's articles that hold a
    record (posture.element_score, the numbers choose_charge ranks by)}."""
    from . import posture as posture_mod
    return {"rule": "read_hypothesis", "line": str((hypothesis or {}).get("line") or ""),
            "scores": {x: list(posture_mod.element_score(records[x])) for x in labels
                       if isinstance((records or {}).get(x), dict)}}


def step_aside_at(state: Dict[str, Any], reason: str, label: str, source: Dict[str, Any]) -> None:
    """v79.19.3 (row 76): the method steps aside at the decomposition -- the decisive article's text unread or split
    into no element. The sentence in state["method_refused"] as before (lawyer_method.NOT_APPLIED_WHY); beside it the
    reason (STEP_ASIDE_REASONS), the article and the rule it came by (method_refused_reason / _article / _why); the
    lawyer_method_aside event fires here too (no client computed yet). Logging only: no behaviour change."""
    from . import lawyer_method
    sentence = lawyer_method.NOT_APPLIED_WHY[reason].format(art=label)
    state["method_refused"] = sentence
    state["method_refused_reason"] = reason
    state["method_refused_article"] = label
    state["method_refused_why"] = dict(source or {})
    state["method_aside"] = _jsonable(method_aside_record(reason, {"why": sentence}, [], article=label,
                                                          charge=source))
    _log("lawyer_method_aside", state["method_aside"])


# v79.19.4 (rule 3): only the settled charge may stop the method -- a decisive candidate that fails the decomposition
# makes it step aside only when it came by choose_charge's own rules (the user's article, the rubrica match; 79.19.40.12
# (B): the frame's charge when the text itself states it -- stated_charges(state, frame=False)); one read from the
# facts (a first-read hypothesis, the frame's charge the text does not state) is dropped (case_frame.drop_hypothesis)
# and the method runs on the remaining verified lines -- none left: it steps aside after the analysis step
# (step_aside_if_no_line)
CHARGE_STOPS_METHOD = ("user_article", "rubrica_match")


def decisive_failed(state: Dict[str, Any], reason: str, label: str, source: Dict[str, Any]) -> None:
    """v79.19.4 (rule 3): a decisive candidate unread or undecomposed -- the settled charge: the method steps aside
    (step_aside_at, as 79.19.3); a hypothesis: dropped, recorded in state["method_dropped"] for step_aside_if_no_line."""
    from . import case_frame
    rule = str((source or {}).get("rule") or "")
    if rule in CHARGE_STOPS_METHOD or (rule == "case_frame" and _key(_parse_label(label)) in
                                       {_key(_parse_label(x)) for x in stated_charges(state, frame=False)}):
        step_aside_at(state, reason, label, source)
        return
    case_frame.drop_hypothesis(state, label, reason, rule)
    state.setdefault("method_dropped", []).append({"article": label, "reason": reason, "source": dict(source or {})})
    _log("decisive_candidate_dropped", {"article": label, "reason": reason, "rule": rule})


def step_aside_if_no_line(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> bool:
    """v79.19.4 (rule 3): after the analysis step -- a hypothesis was dropped at the decomposition (method_dropped) and
    no verified line remains (analysis_step.has_verified_line): the method steps aside as before, the dropped
    candidate's reason logged (step_aside_at). False when a verified line exists or nothing was dropped."""
    from . import analysis_step
    dropped = state.get("method_dropped") or []
    if not dropped or state.get("method_refused") or analysis_step.has_verified_line(verified):
        return False
    first = dropped[0]
    step_aside_at(state, str(first.get("reason") or STEP_ASIDE_UNDECOMPOSED), str(first.get("article") or ""),
                  dict(first.get("source") or {}))
    _log("step_aside_no_line", {"dropped": [d.get("article") for d in dropped], "reason": first.get("reason")})
    return True


def fit_removed_keys(state: Dict[str, Any]) -> set:
    """v79.13.0: the keys of the norms an applicability judgment removed (this answer's or an earlier one's) -- never
    back through any later step or answer (read as dead). Empty with the flag off: nothing ever writes the list."""
    from . import applicability
    if not applicability.enabled():     # (review) never read with the flag off, whatever an earlier answer left
        return set()
    return {_key(_parse_label(e["article"])) for e in state.get("fit_removed") or []
            if isinstance(e, dict) and e.get("article")}


def fit_charged(state: Dict[str, Any], posture: Dict[str, Any]) -> List[str]:
    """v79.13.0 (review): the norms the text charges -- intake's contestazione, the case's charge or claim sentences
    (posture.charge_labels), a record marked charged -- each also as its store document's article
    (state["charge_aliases"]: «73 d.P.R. 309/1990» is «73 Testo Unico …»)."""
    from . import posture as posture_mod
    out = posture_mod.intake_charges(posture) + posture_mod.charge_labels(case_text(state))
    out += [x for x, r in (state.get("records") or {}).items() if isinstance(r, dict) and r.get("charged")]
    return _with_aliases(state, out)


# a judgment as state["applicability"]["judgments"] keeps it -- 79.19.37.1 (addendum, Flav, 4 Dec): with its
# «cita_fatti», the S-ids it cites (the line step's fit note lists them: analysis_step.fit_checks, line_step.fit_note;
# dropped here before, the note showed no fact on 116 of 116 verified verdicts of 79.19.37)
FIT_KEPT_KEYS = ("article", "fit", "verified", "reason", "added_content", "passage", "perche", "condizione", "ambito",
                 "state", "failing", "why", "cita_fatti")


def fit_charged_topup(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                      judge: Optional[Callable] = None) -> List[str]:
    """79.19.37.1 (Flav, 4 Dec, row 172): the fit runs on every charged record. The charge is marked after the fit ran
    (posture.mark_sides: rec["charged"]); a live charged record -- or the settled charge (state["charge"]) -- with no
    judgment in state["applicability"] is judged now on its own (judge: applicability.judge, as the co-cited anchors
    are), its judgment added to «judgments» (the line step's fit_checks / fit_no_verified read them) and its verdict to
    «verdicts» (the writer's second judge). Never one the fit removed, a dropped record or one left out of the judgment
    («not_judged»: the procedure). Logged «fit_charged_topup» {articles, fit}; counted fit_charged_topup. The labels
    judged now ([] -- the usual case: on the 72 saved answers of 2-4 Dec every charged record had a judgment).
    79.19.38 (B): the readings' offences when the two first readings name different articles (state["charge"]
    ["readings"]) too."""
    from . import applicability, case_frame
    fit = state.get("applicability")
    records = state.get("records") or {}
    if not applicability.enabled() or not isinstance(fit, dict):
        return []
    key_of = lambda x: _key(_parse_label(x))

    def keys(labels: Iterable[Any]) -> set:
        out = set()
        for x in labels:
            try:
                out.add(key_of(str(x)))
            except Exception:           # noqa: BLE001 -- an unparseable label: none
                continue
        return out
    judged = keys(j.get("article") for j in fit.get("judgments") or [] if isinstance(j, dict) and j.get("article"))
    judged |= keys(fit.get("verdicts") or {})
    skip = keys(fit.get("not_judged") or []) | fit_removed_keys(state) | frame_charged_keys(state)   # .42 (part 1)
    charged = [x for x, r in records.items() if isinstance(r, dict) and r.get("charged") and not r.get("dropped")]
    settled = str((state.get("charge") or {}).get("article") or "") if isinstance(state.get("charge"), dict) else ""
    # 79.19.38 (B, READ_TWICE): with the two readings apart, each reading's offence -- a candidate with its fit verdict
    readings = list((state.get("charge") or {}).get("readings") or []) if isinstance(state.get("charge"), dict) else []
    # 79.19.40.14 (item 1): the offences left out of the charge for want of a verified «sì» -- the unjudged ones judged
    # now (the flow then marks the sides again: posture.mark_sides)
    readings += list((state.get("charge") or {}).get("unconfirmed") or []) if isinstance(state.get("charge"), dict) \
        else []
    for x in [settled] + readings:
        if x in records and isinstance(records[x], dict) and not records[x].get("dropped"):
            charged.append(x)
    todo = [x for x in dict.fromkeys(charged) if not keys([x]) & (judged | skip)]
    if not todo:
        return []
    have = {_key(r["_article"]): r for r in rows or [] if r.get("_article")}
    norms = [applicability.norm_input(x, have.get(key_of(x)), records.get(x), list(have.values())) for x in todo]
    facts = applicability.facts_input(state.get("sentences") or case_sentences(state))
    context = case_frame.fit_context(case_frame.held(state)) if case_frame.enabled() else ""
    result = (judge or applicability.judge)(norms, facts, str((posture or {}).get("role") or ""), started=time.time(),
                                            frame_context=context, case_text=case_text(state))
    new = [{k: r.get(k) for k in FIT_KEPT_KEYS} for r in result.get("judgments") or [] if r]
    fit["judgments"] = list(fit.get("judgments") or []) + new
    if isinstance(fit.get("verdicts"), dict):
        fit["verdicts"].update(applicability.second_judge(result))
    state.setdefault("block_counters", {})["fit_charged_topup"] = len(todo)
    _log("fit_charged_topup", {"articles": todo, "fit": {str(j.get("article")): [j.get("fit"), j.get("state")]
                                                         for j in new}})
    return todo


def _with_aliases(state: Dict[str, Any], labels: Sequence[str]) -> List[str]:
    aliases = state.get("charge_aliases") or {}
    out = list(labels)
    out += [aliases[x] for x in labels if x in aliases]
    out += [a for a, b in aliases.items() if b in labels]
    return list(dict.fromkeys(out))


def fit_protected(state: Dict[str, Any], posture: Dict[str, Any]) -> List[str]:
    """v79.13.0: the norms a «no» never removes -- the ones the user names (user_named: intake's, the case's text) and
    the ones the text charges (intake's contestazione, the case's charge or claim sentences: posture.charge_labels; a
    record marked charged or named). v79.15.0 (item 3): and the verified frame's addebito/domanda article
    (case_frame.charge_label of the held frame -- CASE_FRAME on, the article verified)."""
    from . import case_frame
    out = [_label(k) for k in user_named(state)] + fit_charged(state, posture)
    framed = case_frame.charge_label(case_frame.held(state)) if case_frame.held(state) is not None else ""
    # v79.19.0 (item 5): a disputed article is not protected -- the judgment decides between the text's article and
    # the facts' (case_frame.apply_fit), never the number alone
    if framed and not case_frame.disputed(state):
        out.append(framed)
    elif framed:
        out = [x for x in out if x != framed]
    out += [x for x, r in (state.get("records") or {}).items()
            if isinstance(r, dict) and (r.get("named_due") or r.get("decomposed_for") == DECOMPOSE_WHY["named"])]
    from . import card_checks       # 79.19.40.50 (CARD_RESCUE): a rescued article is never removed by a «no»
    out += card_checks.rescued(state)
    return _with_aliases(state, list(dict.fromkeys(out)))      # (review) a special law's charge as its store's article


def analysis_flag() -> bool:
    """v79.15.0: ANALYSIS_STEP (analysis_step.enabled)."""
    from . import analysis_step
    return analysis_step.enabled()


LINE_RECORD_TOPIC = "linea dal giudizio di applicabilità"      # 79.19.40.45 (part 1d): the built record's topic «bozza»
LINE_RECORD_KEPT = "linea scelta tra gli articoli approvati dal giudizio"   # its «kept» reason «bozza»
LINE_RECORD_EVENT = "line_record"
LINE_RECORD_WHY = {"no_row": "testo dell'articolo non letto", "reserve": "riserva del passo esaurita",      # «bozza»
                   "build": "costruzione fallita: {error}", "no_element": "nessun elemento letto nel testo",
                   "link": "collegamento ai fatti fallito: {error}"}


def build_line_record(state: Dict[str, Any], label: str, row: Optional[Dict[str, Any]],
                      kept: str = LINE_RECORD_KEPT) -> Tuple[Optional[Dict[str, Any]], str]:
    """79.19.40.46 (part 3a, split out of line_record): (the record of an article with none, built as any record is --
    issue_records.build on one topic of it, its requisites numbered after the records' --, why it was not built). The
    record kept in state["records"] at once (the next build numbers after it), not linked; no call."""
    from . import issue_records
    if row is None:
        return None, LINE_RECORD_WHY["no_row"]
    try:
        analysis = _restored_analysis(state.get("analysis") or {})
        built = issue_records.build([{"title": LINE_RECORD_TOPIC, "articles": [label], "planned": 1}], [row],
                                    analysis, state.get("questions") or [])
        rec = built.get(label) or next(iter(built.values()), None)
    except Exception as exc:        # noqa: BLE001 -- the build failing: the role stands, the elements unread
        return None, LINE_RECORD_WHY["build"].format(error=type(exc).__name__)
    if not isinstance(rec, dict):
        return None, LINE_RECORD_WHY["build"].format(error="nessuna scheda")
    rec["kept"] = list(dict.fromkeys(list(rec.get("kept") or []) + [kept]))
    records = state.setdefault("records", {})
    n = max([int(m.group(1)) for r in records.values() if isinstance(r, dict) for q in r.get("requisites") or []
             for m in [re.match(r"R(\d+)$", str(q.get("id") or ""))] if m] or [0])
    p = max([int(m.group(1)) for r in records.values() if isinstance(r, dict) for q in r.get("procedibilita") or []
             for m in [re.match(r"P(\d+)$", str(q.get("id") or ""))] if m] or [0])
    for q in rec.get("requisites") or []:
        n += 1
        q["id"] = f"R{n}"
    for q in rec.get("procedibilita") or []:
        p += 1
        q["id"] = f"P{p}"
    records[label] = rec
    return rec, "" if rec.get("requisites") else LINE_RECORD_WHY["no_element"]


def line_record(state: Dict[str, Any], label: str, row: Optional[Dict[str, Any]], seconds: float,
                link: Optional[Callable] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """79.19.40.45 (part 1d): (the record of an article with none, built as any record is -- issue_records.build on one
    topic of it, its requisites numbered after the records', then linked to the case's sentences by
    issue_records.link, one bounded call --, why its elements could not be read: "" when read). The record (when
    built) kept in state["records"]; None when the row is missing or the build raised. 79.19.40.46: the build is
    build_line_record."""
    from . import issue_records
    if row is None:
        return None, LINE_RECORD_WHY["no_row"]
    if seconds <= 1:
        return None, LINE_RECORD_WHY["reserve"]
    rec, _ = build_line_record(state, label, row)
    if rec is None:
        return None, _
    records = state.setdefault("records", {})
    why = ""
    if not rec.get("requisites"):
        why = LINE_RECORD_WHY["no_element"]
    else:
        sents = state.get("sentences") or case_sentences(state)
        try:
            log = (link or issue_records.link)({label: rec}, [{"title": LINE_RECORD_TOPIC}], [[label]], sents,
                                               seconds=min(issue_records.LINK_SECONDS, seconds))
            err = next((e.get("error") for e in (log or {}).get("topics") or [] if e.get("error")), "")
            why = LINE_RECORD_WHY["link"].format(error=err) if err else ""
        except Exception as exc:    # noqa: BLE001 -- the link failing: the elements unread
            why = LINE_RECORD_WHY["link"].format(error=type(exc).__name__)
        by_id = {x["id"]: x for x in sents if isinstance(x, dict) and x.get("id")}
        for q in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
            issue_records.settle(q, by_id)
        rec["verdict"] = issue_records.verdict(rec)
    records[label] = issue_records.jsonable({label: rec})[label]
    return records[label], why


def line_records(state: Dict[str, Any], inp: Optional[Dict[str, Any]], result: Dict[str, Any], started: float,
                 build: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """79.19.40.45 (part 1d, LINE_FROM_APPROVED): each candidate with no record (a fed article: the name step's, the
    guess's alternatives, the general part's) the step named «linea» or «subordinata» gets a record (line_record; build:
    tests), inside the step's reserve (line_step.reserve_s from the step's start). The input then holds it as a norm
    and a graded record, and the analysis' «elementi» of the line are read from it (line_step.record_elements). A build
    that fails leaves the role; the analysis lists the article in «elementi_non_letti» (the writer: «elementi non
    letti»). Logged line_record {article, role, built, read, why, elements, seconds} per article."""
    from . import analysis_step, fit_feed, line_step
    analysis = (result or {}).get("analysis")
    if not fit_feed.line_from_approved() or not isinstance(inp, dict) or not isinstance(analysis, dict):
        return []
    cands = {c["article"]: c for c in ((result or {}).get("line_step") or {}).get("candidates") or []
             if isinstance(c, dict) and c.get("no_record")}
    out: List[Dict[str, Any]] = []
    rows = _restored_rows(state.get("rows") or [])
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    for kind, line in analysis_step.line_entries(analysis):
        label = str(line.get("articolo") or "")
        if kind == analysis_step.DEFENCE_LINE or label not in cands:
            continue
        t = time.time()
        left = line_step.reserve_s() - (time.time() - started)
        row = have.get(_key(_parse_label(label)))
        rec, why = (build or line_record)(state, label, row, left)
        elements: List[Dict[str, Any]] = []
        if rec is not None:
            fed = next((n for n in inp.get("fed") or [] if n.get("article") == label), {})
            norm = _ap_norm(label, row, rec, rows, fed)
            shaped = analysis_step.make_input(inp.get("frame"), [norm], [])["norms"]
            inp["norms"] = [n for n in inp.get("norms") or [] if n.get("article") != label] + shaped
            inp["graded"] = [g for g in inp.get("graded") or [] if g.get("article") != label] + [
                {"article": label, "grade": rec.get("grade"), "rubrica": str(rec.get("rubrica") or ""),
                 "elements": [{"id": str(q.get("id") or ""), "text": str(q.get("text") or ""),
                               "status": str(q.get("status") or ""), "contested": bool(q.get("contested_by"))}
                              for q in rec.get("requisites") or [] if isinstance(q, dict)]}]
            elements = line_step.record_elements(label, inp)
        analysis.setdefault("elementi", {})[label] = elements
        if why or not elements:
            unread = analysis.setdefault("elementi_non_letti", [])
            if label not in unread:
                unread.append(label)
        entry = {"article": label, "role": kind, "built": rec is not None, "read": not why and bool(elements),
                 "why": why, "elements": len(elements), "seconds": round(time.time() - t, 2)}
        out.append(entry)
        _log(LINE_RECORD_EVENT, entry)
    return out


def _ap_norm(label: str, row: Optional[Dict[str, Any]], rec: Dict[str, Any], rows: Sequence[Dict[str, Any]],
             fed: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.45 (part 1d): the new record as the step's norm (applicability.norm_input), its fit as the fed one's."""
    from . import applicability
    n = applicability.norm_input(label, row, rec, rows)
    for k in ("fit", "fit_check", "fit_no_verified"):
        if fed.get(k) not in (None, ""):
            n[k] = fed[k]
    return n


def analysis_step_run(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """v79.15.0 (build B, ANALYSIS_STEP): the verified analysis step on the answer's state (analysis_step.run: the held
    frame's verified fields, the records left after applicability_fit, the sentences, the questions) -- its result in
    state["analysis_step"], its counters (analysis_step.COUNTERS; the rendering's, RENDER_COUNTERS, at 0 until compose
    sets them) into block_counters; the rendering's view returned (analysis_step.view: a step that failed or did not
    run gives the leading line «da determinare», never the old engine's). None with the flag off: nothing read, nothing
    called, 79.14.3's rendering."""
    from . import analysis_step
    if not analysis_step.enabled():
        return None
    t0 = time.time()
    try:
        inp: Optional[Dict[str, Any]] = analysis_step.inputs(state)
    except Exception:           # noqa: BLE001 -- run() reads it again and returns the failure, logged
        inp = None
    # v79.19.34: the case's matters (analysis_step.frame_matters) -- a civil pretesa beside a penal frame gets the step
    # of its own on the frame's civil view (civil_input), beside the penal one
    text = " ".join(str(s.get("text") or "") for s in (inp or {}).get("sentences") or [])
    charge = str((inp or {}).get("settled_charge") or (inp or {}).get("charge") or "")      # a penal charge settled
    matters = _isolated("frame_matters", lambda: analysis_step.frame_matters((inp or {}).get("frame"), text, charge),
                        []) or []
    state["frame_matters"] = matters
    _log("frame_matters", {"matters": matters})
    if inp is not None:         # v79.19.36.1 (row 166): the line step's map places only for these matters
        inp["frame_matters"] = matters
    from . import distinction_notes     # 79.19.40.23 (DISTINCTION_NOTES): the notes that apply, before the line step
    _isolated("distinction_notes", lambda: distinction_notes.apply(state, inp))
    from . import card_checks           # 79.19.40.50 (CARD_RESCUE): the rescued articles, the line step's C (or R)
    if inp is not None and card_checks.rescued(state):
        inp["card_rescued"] = card_checks.rescued(state)
    from . import established           # 79.19.40.46 (part 2, REMEDY_BY_FUNCTION): procedure articles by function
    spent = 0.0     # 79.19.40.46.1 (question 1): the seconds .46's passes take, given back to the line step's reserve
    if established.remedy_by_function() and inp is not None:
        t1 = time.time()
        _isolated("remedy_by_function", lambda: established.by_function(state, inp, started=t1))
        spent += time.time() - t1
    civ_inp = _isolated("civil_input", lambda: analysis_step.civil_input(inp or {}, matters), None) if inp else None
    if civ_inp is not None and (inp or {}).get("distinction"):      # 79.19.40.23: the civil part's step shown it too
        civ_inp["distinction"] = dict(inp["distinction"])
    if civ_inp is not None and (inp or {}).get("card_rescued"):     # 79.19.40.50: and the rescued articles
        civ_inp["card_rescued"] = list(inp["card_rescued"])
    if established.line_by_elements() and inp is not None:      # 79.19.40.46 (part 3a): each candidate's element test
        t1 = time.time()
        _isolated("elements_test", lambda: established.elements_test(state, [inp, civ_inp], started=t1))
        spent += time.time() - t1
    civil = None
    if civ_inp is not None:
        import contextvars
        from concurrent.futures import ThreadPoolExecutor
        from . import line_step             # v79.19.36: the civil part's line decided the same way
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis_civil")
        civil = pool.submit(contextvars.copy_context().run,
                            line_step.analyse if line_step.enabled() else analysis_step.analyse, civ_inp)
        pool.shutdown(wait=False)
    if spent:       # 79.19.40.46.1 (question 1): the step's call no longer starved by the passes before it
        _log("line_step_reserve_restored", {"seconds": round(spent, 2)})
    result = analysis_step.run(state, inp=inp, started=t0 + spent)
    # 79.19.40.45 (part 1d): a line with no record gets one, inside the step's reserve
    _isolated("line_records", lambda: line_records(state, inp, result, t0 + spent))
    for taken in ((result.get("analysis") or {}).get("element_from_ruling") or []):      # v79.19.33
        _log("element_from_ruling", {k: taken.get(k) for k in ("article", "ruling", "sids", "esito", "eid")})
    state["analysis_step"] = _jsonable({k: result.get(k) for k in ("status", "error", "analysis", "counters",
                                                                   "prompt_hash", "seconds", "calls", "reasons",
                                                                   "rejected", "line_step") if k in result
                                        or k != "line_step"})
    counters = state.setdefault("block_counters", {})
    for k in analysis_step.COUNTERS:
        counters[k] = (result.get("counters") or {}).get(k, 0)
    for k in analysis_step.RENDER_COUNTERS:
        counters[k] = 0
    v = analysis_step.view(result, inp)
    v["frame_matters"] = matters
    if civil is not None:       # v79.19.34: the civil matter's step -- its lines a part of their own
        res_c = _isolated("analysis_step_civil", lambda: civil.result(), None) or {}
        matter = next((m for m in matters if m.get("matter") == "civile"), {})
        part = {"matter": "civile", "pretesa": matter.get("pretesa") or "", "status": res_c.get("status") or "failed",
                "analysis": analysis_step.view(res_c, civ_inp)["analysis"]}
        v["parts"] = [part]
        state["analysis_step"]["civil"] = _jsonable({**{k: res_c.get(k) for k in ("status", "error", "analysis",
                                                                                 "counters", "seconds", "rejected",
                                                                                 "calls", "line_step")},
                                                     "pretesa": part["pretesa"]})
        _log("analysis_step_civil", {"pretesa": part["pretesa"], "status": part["status"],
                                     "lines": [str((part["analysis"].get(k) or {}).get("articolo") or "")
                                               for k in analysis_step.LINE_KINDS]})
    return v


def legacy_plan_logged(state: Dict[str, Any], contexts: Sequence[Optional[Dict[str, Any]]]) -> None:
    """v79.15.0 (build B): the old engine's plan of each composed client (lawyer_method.legacy_plan, compared with the
    verified analysis) logged «legacy_plan» -- never rendered; the counters legacy_disagrees_line,
    legacy_disagrees_esito, qa_sentences_dropped (the Q&A statements of a norm with no verified counterpart, removed)
    and norms_sentences_dropped (§4's, likewise) -- v79.15.1 (item 4): every other prose counter of
    analysis_step.RENDER_COUNTERS too -- summed over the clients into block_counters; state["legacy_plan"] the
    plans."""
    from .verbose_logger import vlog
    ctxs = [c for c in contexts or [] if c]
    plans = [c["legacy_plan"] for c in ctxs if isinstance(c.get("legacy_plan"), dict)]
    counters = state.setdefault("block_counters", {})
    counters["legacy_disagrees_line"] = sum(int(p.get("legacy_disagrees_line") or 0) for p in plans)
    counters["legacy_disagrees_esito"] = sum(int(p.get("legacy_disagrees_esito") or 0) for p in plans)
    from . import analysis_step       # v79.15.1 (item 4): every prose counter of the rendering, the new ones included
    for k in analysis_step.RENDER_COUNTERS:
        if k not in ("legacy_disagrees_line", "legacy_disagrees_esito"):
            counters[k] = sum(int(c.get(k) or 0) for c in ctxs)
    state["legacy_plan"] = _jsonable(plans)
    for p in plans:
        vlog("legacy_plan", p)


def applicability_fit(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]], dead: set,
                      wanted: Sequence[str] = (), have: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None
                      ) -> set:
    """v79.13.0 (APPLICABILITY_FIT): the applicability judgment, once per answer, on every admitted candidate -- the
    records' live articles (the topics' graded ones, past the family gate and the cap) and the ones the decomposition
    would split (wanted: the charge, the read's hypotheses, the alternatives, the named, the defences, the ranked) --
    before they are decomposed (applicability.judge: the model judges, the code verifies). The verified judgments'
    effects (applicability.effects): a «no» removes the norm from the records, the topics and every later route (its key
    into dead and state["fit_removed"]) unless the user names it or the text charges it (kept: the defence's contest,
    state["applicability"]["kept_named"]); a «dipende» is marked on its elements after the decomposition (fit_force)
    and asked in §10. The counters into block_counters; logged. Returns the labels removed."""
    from . import applicability
    started = time.time()                       # the step's total_s from here (v79.19.26: each fit call its own 20 s)
    records = state.get("records") or {}
    have = dict(have or {})
    for r in rows or []:
        if r.get("_article"):
            have.setdefault(_key(r["_article"]), r)
    labels = [x for x, r in records.items() if isinstance(r, dict) and not r.get("dropped")]
    labels += [x for x in wanted or [] if x not in labels]
    labels = [x for x in labels if _key(_parse_label(x)) not in dead]
    charged_keys = frame_charged_keys(state)    # 79.19.40.42 (part 1): a verified charge is charged, never judged
    if charged_keys:
        left = [x for x in labels if _key(_parse_label(x)) in charged_keys]
        labels = [x for x in labels if x not in left]
        if left:
            _log("fit_charged_out", {"articles": left})
    not_judged: List[str] = []
    if opinion_flag():          # v79.19.15 (release): the procedure is not the fit's to judge (the writer's path)
        from . import opinion_writer
        not_judged = [x for x in labels if opinion_writer.procedure_article(x, records.get(x))]
        labels = [x for x in labels if x not in not_judged]
    from . import article_pairs, fit_feed
    if article_pairs.enabled():     # 79.19.40.48 (part 1): the pairs' records judged after the records graded 3
        labels = article_pairs.fit_order(labels, records)
    from . import card_checks
    if card_checks.rescued(state):  # 79.19.40.50 (CARD_RESCUE): the rescued after the other records graded 3,
        b = fit_feed.budget(state) if fit_feed.bound_on() else None     # inside FIT_MAX_VERDICTS
        labels = card_checks.fit_order(labels, state, max(0, b["limit"] - b["judged"]) if b else None)
    if fit_feed.bound_on():
        # 79.19.40.39 (part 1f): today's labels first, at most FIT_MAX_VERDICTS (the gate-open general part held for
        # the post-line feed's last place); (part 1g) a label with no row read from the graph -- on .38 a record past its
        # topic's saved rows was skipped by the fit («testo dell'articolo mancante») and left no line of its own
        labels = fit_feed.first_labels(state, labels)
        missing = [x for x in labels if _key(_parse_label(x)) not in have]
        if missing:
            from . import opinion_writer
            for r in opinion_writer.graph_rows(missing):
                have.setdefault(_key(r["_article"]), r)
    norms = [applicability.norm_input(x, have.get(_key(_parse_label(x))), records.get(x), list(have.values()))
             for x in labels]
    sents = state.get("sentences") or case_sentences(state)
    facts = applicability.facts_input(sents)
    role = str((posture or {}).get("role") or "")
    from . import case_frame                    # v79.14.0 (CASE_FRAME): the verified frame as the judgment's context
    context = case_frame.fit_context(case_frame.held(state)) if case_frame.enabled() else ""    # v79.19.0: settled
    # v79.15.0 (item 3): every judgment verified by the ids it cites (the facts' S-ids, the article's period ids)
    result = applicability.judge(norms, facts, role, started=started, frame_context=context,
                                 case_text=case_text(state))
    protected = fit_protected(state, posture)
    if opinion_flag():          # v79.19.15 (Part B): the writer's second judge -- the records, the frame, the lines kept
        return fit_second_judge(state, result, protected, labels, facts, started, not_judged)
    done = applicability.effects(result, protected)
    # v79.19.0 (item 5): a disputed article settled by the judgment, into the one frame (a correction, logged)
    _isolated("frame_apply_fit", lambda: case_frame.apply_fit(state, result.get("judgments") or []))
    known = [f["id"] for f in facts]
    sig = applicability.facts_signature(facts)
    removed: set = set()
    entries: Dict[Any, Dict[str, Any]] = {}
    order = list(records)
    for e in done["removed"]:
        label = str(e["article"])
        key = _key(_parse_label(label))
        removed.add(label)
        dead.add(key)
        # v79.14.2 (A): the removal's log line -- the discard line's event, its reason the removal's
        applicability._log("applicability_fit_discard", {"article": label, "reason": applicability.REMOVED_REASON,
                                                         "fit": e.get("fit"), "perche": str(e.get("perche") or "")[:300],
                                                         **({"kind": "verdict"} if applicability.form_reask_on()
                                                            else {})})      # 79.19.40.35 (part 7)
        # (review) what the removal took, to put back when the user names it or the facts change (fit_readmit)
        entries[key] = {"article": label, "passage": e.get("passage") or "", "perche": e.get("perche") or "",
                        "facts": list(e.get("facts") or []), "ambito": e.get("ambito"), "facts_sig": sig,
                        "record": records.pop(label, None), "record_pos": order.index(label) if label in order
                        else None}
    if removed:
        keys = set(entries)
        key_of = lambda x: _key(_parse_label(x))
        marks_t: Dict[Any, List[Dict[str, Any]]] = {}
        marks_o: Dict[Any, List[Dict[str, Any]]] = {}
        state["topics"] = applicability.strip_topics(state.get("topics") or [], keys, key_of, marks=marks_t)
        state["others"] = applicability.strip_topics(state.get("others") or [], keys, key_of, drop_empty=True,
                                                     marks=marks_o)
        ranked = list(state.get("ranked") or [])
        state["ranked"] = [x for x in ranked if key_of(x) not in keys]
        for key, entry in entries.items():
            entry.update(topics=marks_t.get(key) or [], others=marks_o.get(key) or [],
                         ranked=[[i, x] for i, x in enumerate(ranked) if key_of(x) == key])
            state["fit_removed"] = [x for x in state.get("fit_removed") or []
                                    if x.get("article") != entry["article"]] + [entry]
    texts = {n["article"]: n["text"] for n in norms}
    state["applicability"] = {
        "prompt_hash": result.get("prompt_hash"), "removed": done["removed"], "kept_named": done["kept_named"],
        "open": done["open"], "texts": {e["article"]: texts.get(e["article"], "") for e in done["open"]},
        "facts": known, "protected": protected, "charged": fit_charged(state, posture), "facts_sig": sig,
        "timing": result.get("timing") or {},
        "judgments": [{k: r.get(k) for k in ("article", "fit", "verified", "reason", "added_content", "passage",
                                             "perche", "condizione", "ambito", "cita_fatti")}      # 79.19.37.1
                      for r in result.get("judgments") or [] if r]}
    counters = state.setdefault("block_counters", {})
    counters.update({k: int(v) for k, v in (result.get("counters") or {}).items()})
    counters["norms_removed_by_fit"] = len(removed)
    counters["fit_removed"] = len(removed)          # v79.14.2 (A): the brief's name for it
    counters["fit_kept_named"] = len(done["kept_named"])
    counters["fit_protected_kept"] = len(done["kept_named"])     # v79.15.0 (item 3): a verified «no» on a protected norm
    # a judgment rejected for unquoted content never has an effect (must be 0: verify never passes one)
    counters["fit_added_content_in_effects"] = sum(1 for part in done.values() for e in part if e.get("added_content"))
    counters["fit_seconds"] = round(time.time() - started, 3)     # the whole step: inputs, judgment, effects
    state.setdefault("timings", {})["applicability_s"] = counters["fit_seconds"]
    _log("applicability_effects", {"prompt_hash": result.get("prompt_hash"), "candidates": labels,
                                   "removed": [{k: e.get(k) for k in ("article", "passage", "perche")}
                                               for e in done["removed"]],
                                   "kept_named": [{k: e.get(k) for k in ("article", "passage", "perche")}
                                                  for e in done["kept_named"]],
                                   "open": [{k: e.get(k) for k in ("article", "condizione", "touches")}
                                            for e in done["open"]],
                                   "counters": {k: counters.get(k) for k in applicability.FLOW_COUNTERS}})
    return removed


def fit_second_judge(state: Dict[str, Any], result: Dict[str, Any], protected: Sequence[str],
                     labels: Sequence[str], facts: Sequence[Dict[str, Any]], started: float,
                     not_judged: Sequence[str] = ()) -> set:
    """v79.19.15 (Part B, OPINION_WRITER on): the fit as the writer's second judge. Every verdict's state by id
    (applicability.verdict_state: verified / verified_weak / unverified, the failing field) kept in
    state["applicability"]["verdicts"]; nothing else moves -- no record removed, no topic stripped, no frame article
    settled, no element forced «da provare» (the analysis step's lines are the step's alone). opinion_writer.material
    reads the verdicts: a «no» that counts (applicability.counts_for_no) takes the article out of the writer's material
    (a line never; a protected article never -- fit_protected), a verified «sì» confirms it and hands a grade-2 record
    over. The counters into block_counters (fit_state_*; fit_removed 0); logged «applicability_second_judge». Returns
    no label (nothing removed). v79.19.15 (release): not_judged -- the procedure articles left out of the judgment
    (opinion_writer.procedure_article), kept in state["applicability"]["not_judged"], counted fit_procedure_not_judged."""
    from . import applicability
    verdicts = applicability.second_judge(result)
    state["applicability"] = {
        "prompt_hash": result.get("prompt_hash"), "judge": "writer", "verdicts": verdicts,
        "by_failing": dict(result.get("by_failing") or {}), "protected": list(protected),
        "removed": [], "kept_named": [], "open": [], "texts": {}, "facts": [f["id"] for f in facts],
        "facts_sig": applicability.facts_signature(facts), "timing": result.get("timing") or {},
        "not_judged": list(not_judged),
        "judgments": [{k: r.get(k) for k in FIT_KEPT_KEYS} for r in result.get("judgments") or [] if r],  # 79.19.37.1
        **({"form_depends": list(result["form_depends"])} if "form_depends" in result else {})}   # 79.19.40.68 (B)
    counters = state.setdefault("block_counters", {})
    counters.update({k: int(v) for k, v in (result.get("counters") or {}).items()})
    counters.update(norms_removed_by_fit=0, fit_removed=0, fit_kept_named=0, fit_protected_kept=0,
                    fit_added_content_in_effects=0, fit_seconds=round(time.time() - started, 3),
                    fit_procedure_not_judged=len(not_judged))
    state.setdefault("timings", {})["applicability_s"] = counters["fit_seconds"]
    _log("applicability_second_judge", {"prompt_hash": result.get("prompt_hash"), "candidates": list(labels),
                                        "not_judged": list(not_judged),
                                        "verdicts": verdicts, "by_failing": state["applicability"]["by_failing"],
                                        "counters": {k: counters.get(k) for k in applicability.FLOW_COUNTERS}})
    return set()


def fit_force(state: Dict[str, Any]) -> Dict[str, List[str]]:
    """v79.13.0: the «dipende» judgments on the records as they are now decomposed (applicability.force_open): the
    elements each condizione touches «da provare» for good (issue_records.settle reads rec «fit_open»)."""
    from . import applicability
    fit = state.get("applicability") or {}
    done = applicability.force_open(state.get("records") or {}, fit.get("open") or [], fit.get("texts") or {},
                                    fit.get("facts") or [])
    fit["forced"] = done
    return done


def fit_removed_out(state: Dict[str, Any], draft: str) -> str:
    """v79.13.0: the delivered answer's last pass for the removed norms -- a sentence citing one dropped (whatever path
    printed it). Counters: fit_removed_stripped (what this pass found: a path to fix when not 0), fit_removed_left
    (still cited after it: must be 0)."""
    from . import applicability
    keys = fit_removed_keys(state)
    counters = state.setdefault("block_counters", {})
    found: List[str] = []
    out = applicability.removed_out(draft, keys, _key, found)
    counters["fit_removed_stripped"] = len(found)
    counters["fit_removed_left"] = len(applicability.removed_cited(out, keys, _key))
    if found:
        _log("fit_removed_out", {"stripped": found[:10]})
    return out


def fit_readmit(state: Dict[str, Any], posture: Dict[str, Any], everything: bool = False) -> List[str]:
    """v79.13.0 (review): an earlier answer's removal undone -- the norm the user now names or the text now charges
    (fit_protected: a «no» never removes it), or every removal made on facts other than the case's now (facts_signature:
    a fact added or corrected -- the judgment is judged again); everything: all of them (fit_clear, the flag off). The
    record back at its place, the topics' and «others»' lists, the ranked list; out of state["fit_removed"]. Logged,
    counted (fit_readmitted). The labels put back."""
    from . import applicability
    entries = [e for e in state.get("fit_removed") or [] if isinstance(e, dict) and e.get("article")]
    if not entries:
        return []
    key_of = lambda x: _key(_parse_label(x))
    if everything:
        protected, sig = set(), ""
    else:
        protected = {key_of(x) for x in fit_protected(state, posture)}
        sig = applicability.facts_signature(applicability.facts_input(state.get("sentences") or case_sentences(state)))
    back: List[Tuple[Dict[str, Any], str]] = []
    keep: List[Dict[str, Any]] = []
    for e in entries:
        key = key_of(e["article"])
        why = "flag_off" if everything else "named_or_charged" if key in protected else \
            "facts_changed" if e.get("facts_sig") and e["facts_sig"] != sig else ""
        (back.append((e, why)) if why else keep.append(e))
    if not back:
        return []
    state["fit_removed"] = keep
    records = state.get("records")
    if records is None:
        records = state["records"] = {}
    seen: List[Any] = []
    for e, why in back:
        key = key_of(e["article"])
        if isinstance(e.get("record"), dict) and e["article"] not in records:
            items = list(records.items())
            pos = e.get("record_pos")
            pos = len(items) if not isinstance(pos, int) else min(pos, len(items))
            items.insert(pos, (e["article"], e["record"]))
            records.clear()
            records.update(items)
        for field in ("topics", "others"):
            marks = [m for m in e.get(field) or [] if not (m.get("dropped") and m.get("before") in seen)]
            seen += [m.get("before") for m in marks if m.get("dropped")]
            state[field] = applicability.restore_topics(state.get(field) or [], key, marks, key_of)
        ranked = list(state.get("ranked") or [])
        for i, x in e.get("ranked") or []:
            if x not in ranked:
                ranked.insert(min(int(i), len(ranked)), x)
        if e.get("ranked"):
            state["ranked"] = ranked
    if keep:                    # a topic put back whole holds a norm still removed: out again
        keys = {key_of(e["article"]) for e in keep}
        state["topics"] = applicability.strip_topics(state.get("topics") or [], keys, key_of)
        state["others"] = applicability.strip_topics(state.get("others") or [], keys, key_of, drop_empty=True)
    labels = [e["article"] for e, _ in back]
    state.setdefault("block_counters", {})["fit_readmitted"] = len(labels)
    _log("fit_readmit", {"readmitted": [{"article": e["article"], "why": why} for e, why in back]})
    return labels


def fit_clear(state: Dict[str, Any]) -> None:
    """v79.13.0 (review): APPLICABILITY_FIT off after an answer that ran it -- the earlier judgment's effects undone
    (every removal put back, every «dipende» mark cleared, its state and counters out): the answer is the one the flag
    off writes."""
    from . import applicability
    fit_readmit(state, {}, everything=True)
    applicability.force_open(state.get("records") or {}, [])
    for k in ("applicability", "fit_removed"):
        state.pop(k, None)
    counters = state.get("block_counters") or {}
    for k in list(applicability.FLOW_COUNTERS) + ["fit_removed_stripped", "fit_removed_left", "fit_readmitted"]:
        counters.pop(k, None)
    _log("fit_clear", {})


def fit_prose(state: Dict[str, Any], posture: Dict[str, Any], draft: str) -> str:
    """v79.13.0 (review): the prose answer (no method sections) -- a «no» on a norm the user names or the text charges
    is kept, its judgment printed: the defence's contest of a charged norm, else the other side's objection to the
    client's own (lawyer_method.fit_kept_lines); a block after the answer. The draft."""
    from . import lawyer_method
    lines = lawyer_method.fit_kept_lines(state, posture, state.get("records") or {})
    if not lines:
        return draft
    from .applicability import FIT_PROSE_TITLE
    return f"{draft}\n\n**{FIT_PROSE_TITLE}**\n\n" + "\n".join(f"- {x}" for x in lines)


def decompose_records(state: Dict[str, Any], posture: Dict[str, Any], rows: Sequence[Dict[str, Any]], dead: set,
                      fetch=None, fit: Optional[Callable[[List[str], Dict[Tuple[str, str], Dict[str, Any]]], set]] =
                      None) -> Tuple[List[str], List[Dict[str, Any]]]:
    """v74 (LAWYER_METHOD): every article that gets a record is split into elements the way the charge is -- the
    charge (intake's and the case text's), the first read's alternative qualifications, the articles the user names;
    the topics' own are already. The same decomposition as the topics' (issue_records._requisites), only its read
    requisites kept (a whole-comma text is no element); the gate first (issue_records.decomposed_by_gate: never a
    procedural code's article nor c.p. Libro I's, a cause di giustificazione aside). An article that cannot be
    decomposed gets no record (an existing one marked «undecomposed»: the method leaves it out). The rows no row
    holds read in one call (fetch: the graph's). Returns (the labels to link, the rows fetched); logged."""
    from . import cenni, issue_records, lawyer_method, posture as posture_mod, procedural_facts
    from .article_text import row_abrogated as row_abrogated_
    records = state.get("records")
    if records is None:
        return [], []
    analysis = _restored_analysis(state["analysis"])
    case = case_text(state)
    wanted: Dict[str, str] = {}
    # v79.19.3 (row 76): the rule each candidate came by (case_frame / user_article / read_hypothesis, the hypothesis's
    # element scores) -- said when the method steps aside on it (step_aside_at); choose_charge has not run yet here
    sources: Dict[str, Dict[str, Any]] = {}
    victim = posture_mod.victim(posture)
    from . import case_frame
    framed = case_frame.bound(state, "addebito_o_domanda", posture)
    if framed:                  # v79.14.0 (CASE_FRAME): the frame's charge decomposed first, whatever the rules read
        wanted[framed] = DECOMPOSE_WHY["charge"]
        sources[framed] = {"rule": posture_mod.FRAME_CHARGE_RULE}
    for x in case_frame.alternative_charges(state):     # v79.19.0 (items 3, 5): the other charges, the disputed one
        wanted.setdefault(x, DECOMPOSE_WHY["frame_alternative"])
    for x in posture_mod.intake_charges(posture) + posture_mod.charge_labels(case):
        # v79.12.4 (item 1): the victim's charge is the querela's offence -- a civil article its remedy, never decisive
        wanted.setdefault(x, DECOMPOSE_WHY["remedy"] if victim and not posture_mod.penal_article(x)
                          else DECOMPOSE_WHY["charge"])
        sources.setdefault(x, {"rule": "user_article"})
    if not any(why == DECOMPOSE_WHY["charge"] for why in wanted.values()):
        # v75: a civil claim naming no article -- the first read's principal hypothesis for it; v79 (C4)
        why = DECOMPOSE_WHY["hypothesis" if str(posture.get("family") or "") == "penale" else "claim"]
        claimed = posture_mod.claim_from_read(state, posture, rows)
        line = posture_mod.PENAL_LINE if str(posture.get("family") or "") == "penale" \
            else posture_mod.CLAIM_ROLES.get(str(posture.get("role") or ""), "")     # the line claim_from_read reads
        for x in claimed:
            wanted.setdefault(x, why)
            sources.setdefault(x, read_source(records, claimed, {"line": line}))
        if str(posture.get("family") or "") == "penale":
            # v79.12.4 (item 3): every hypothesis of the first read split too, so the charge rule scores each
            # (posture.choose_charge) -- never one the certain facts' event does not fit
            event = posture_mod.certain_event(state, case)
            demoted_posture: List[str] = []
            for h, labels in posture_mod.read_hypotheses(state, posture, rows):
                for x in labels:
                    sources.setdefault(x, read_source(records, labels, h))
                    if not posture_mod.event_refuses(x, event, h):     # (review) an attempt's never refused
                        wanted.setdefault(x, posture_mod.READ_CANDIDATE_WHY)
                    elif gates_demote() and x not in wanted:   # v79.19.1 (item 6a): refused by the event -- demoted,
                        wanted[x] = DECOMPOSE_WHY["posture_demoted"]    # still decomposed, graded by the fit; never the charge
                        demoted_posture.append(x)
            if demoted_posture:
                count_demoted(state, "posture", len(dict.fromkeys(demoted_posture)), list(dict.fromkeys(demoted_posture)))
    charged = any(why != DECOMPOSE_WHY["remedy"] for why in wanted.values())
    for x in posture_mod.alternative_labels(state, rows):
        wanted.setdefault(x, DECOMPOSE_WHY["alternative"])
    for ref in user_named(state):
        wanted.setdefault(_label(ref), DECOMPOSE_WHY["named"])
    routes = defence_wanted(state, charged) if str(posture.get("family") or "") != "civile" else {}
    for x in routes:            # v79 (D1): a penal case's general-part defence, by concept, by rank, by the charge
        wanted.setdefault(x, DECOMPOSE_WHY["defence"])
    gate = state.get("defence_gate")
    if isinstance(gate, dict) and gate.get("dropped"):      # v79.7: «dropped» is what entered by no route at all
        gate["dropped"] = [x for x in gate["dropped"] if x not in routes]
        gate["entered"] = dict(routes)
    for x in state.get("ranked") or []:     # v79 (D2): a top-ranked article not in the record -- a candidate to grade
        if x not in records or (records[x] or {}).get("dropped"):      # v79.7: a dropped one's stub is no record
            wanted.setdefault(x, DECOMPOSE_WHY["ranked"])
    from . import distinction_notes      # 79.19.40.23 (DISTINCTION_NOTES): the matching notes' «fetch» articles, read
    for x in _isolated("distinction_prefetch", lambda: distinction_notes.prefetch(state, list(wanted)), []) or []:
        wanted.setdefault(x, DECOMPOSE_WHY["distinction"])     # exactly, judged by the fit, decomposed
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    keys = {label: _key(_parse_label(label)) for label in wanted}
    missing = [k for k in dict.fromkeys(keys.values()) if k not in have and k not in dead]
    fetched: List[Dict[str, Any]] = []
    if missing:
        fetch = fetch or cenni.graph_tools(_documents)[0]
        fetched = [r for r in _isolated("decompose_fetch", lambda: fetch(missing), []) or [] if r.get("_article")]
        for r in fetched:
            have.setdefault(_key(r["_article"]), r)
    aliases = special_law_aliases(keys, have)      # v79 (C3): «73 d.P.R. 309/1990» is its store document's article
    if aliases:
        state["charge_aliases"] = {**(state.get("charge_aliases") or {}), **aliases}
        wanted = {aliases.get(x, x): why for x, why in wanted.items()}
        keys = {aliases.get(x, x): (_key(_parse_label(aliases[x])) if x in aliases else k) for x, k in keys.items()}
    log: Dict[str, Any] = {"split": {}, "gated": [], "undecomposed": [], "unread": [], "already": [],
                           "aliases": aliases, "defence_routes": routes}
    if fit is not None:         # v79.13.0 (APPLICABILITY_FIT): the judgment before the decomposition -- on the records'
        fit(list(wanted), have)                         # candidates and these; a «no» removed: its key now in dead
    removed = fit_removed_keys(state)                   # v79.13.0: empty with the flag off
    link: List[str] = []
    outcome: Dict[str, str] = {}        # v79.7 (item 3): what became of each, for the ranked trace
    paths: Dict[str, Dict[str, str]] = {}       # v79.11 (6): ELEMENT_SCHEMAS only
    for label, why in wanted.items():
        key = keys[label]
        if key in removed:      # v79.13.0: judged not to govern the facts -- never decomposed, never a record
            outcome[label] = "fit_removed"
            continue
        rec = records.get(label)
        row = have.get(key)
        # v79.12.1: the article's own heading (its row's, the store's) before what a record built from a topic holds
        rubrica = str((_row_rubrica(row) if row else "") or (rec or {}).get("rubrica") or "")
        if rec is not None and rubrica and rec.get("rubrica") != rubrica:
            rec["rubrica"] = rubrica
        if key in dead:
            outcome[label] = "abrogated"
            continue
        if row is not None and row_abrogated_(row):          # v79.6 (item 3): fetched now -- repealed, no record
            log.setdefault("abrogated", []).append(label)
            state["abrogated"] = list(dict.fromkeys(list(state.get("abrogated") or []) + [label]))
            outcome[label] = "abrogated"
            continue
        line, line_why = issue_records.schema_line(row) if row is not None else (None, "")     # v79.11 (6)
        if not issue_records.decomposed_by_gate(label, rubrica, defence=why == DECOMPOSE_WHY["defence"],
                                                **({"schema": line} if line is not None else {})):
            log["gated"].append(label)
            outcome[label] = "gated"
            continue
        stub = bool(rec) and bool(rec.get("dropped"))
        if rec and issue_records.decomposed(rec) and not rec.get("not_fattispecie") and not stub:
            log["already"].append(label)
            if why == DECOMPOSE_WHY["defence"] and not rec.get("defence_by"):
                rec["defence_by"] = routes.get(label, "")
            continue
        decisive = why in (DECOMPOSE_WHY["charge"], DECOMPOSE_WHY["claim"], DECOMPOSE_WHY["hypothesis"]) \
            and not lawyer_method.damages_measure(label)        # v79.12.1: 1223-1227 measure a claim, never one
        if row is None:
            log["unread"].append(label)
            outcome[label] = "unread"
            if decisive:            # v76: the charge or the claim unread -- the method cannot be applied, said
                decisive_failed(state, STEP_ASIDE_UNREAD, label, sources.get(label) or {"rule": why})   # v79.19.3, .4
            continue
        frags: List[Dict[str, str]] = []
        reqs = [r for r in issue_records._requisites(row, analysis, frags) if r.get("kind") == "requisito"]
        path = issue_records.element_path(row, reqs, line, line_why)        # v79.11 (6): None with the flag off
        if path:
            paths[label] = path
            issue_records.log_element_path(label, path)
        if not reqs:
            log["undecomposed"].append(label)
            outcome[label] = "undecomposed"
            if rec is not None:
                rec["undecomposed"] = True
            if decisive:            # v76: even the general penal splitter found no element -- said in the answer
                decisive_failed(state, STEP_ASIDE_UNDECOMPOSED, label, sources.get(label) or {"rule": why})  # .3, .4
            continue
        if rec is None:
            rec = records[label] = {"article": label, "rubrica": rubrica, "topic": "", "grade": None, "issue": "",
                                    "kept": [why], "dropped": None, "linked": "", "answer": {}}
        if why == DECOMPOSE_WHY["ranked"]:          # v79 (D2): graded as a candidate, never a record of the answer
            rec["ranked_candidate"] = True          # (v79.7: a dropped article's stub too)
        if why == DECOMPOSE_WHY["defence"]:         # v79 (D1): a topic's general-part record, a defence's now
            rec.pop("not_fattispecie", None)
            rec["defence_by"] = routes.get(label, "")       # v79.7: concetto / rango / addebito
        rec.update(requisites=reqs, decomposed_for=why, **({"fragments": frags} if frags else {}))
        if path:                                    # v79.11 (6): how its elements were read, and its schema
            rec["element_path"] = path
            if line is not None:
                rec["schema"] = issue_records.schema_summary(line)
        if not rec.get("procedibilita"):        # v76: its d'ufficio conditions, graded by the link like the topics'
            rec["procedibilita"] = issue_records._conditions(row)
        if path:                                # v79.12.3: where its procedibilità was read (the schema's block a source)
            proc_source = procedural_facts.facts_of(row).get("procedibilita_source")
            if proc_source:
                rec["procedibilita_source"] = proc_source
        rec.pop("undecomposed", None)
        issue_records.seed(rec, row)
        link.append(label)
        log["split"][label] = {"why": why, "elements": len(reqs), "by": reqs[0].get("split") or "articolo"}
    if link:
        issue_records.number(records)
        issue_records.refresh(records, analysis, state.get("questions") or [], state.get("sentences") or [])
    state["decompose_why"] = outcome
    # 79.19.40.55.1 (Repair 1): a note's lead read here that became no live record (gated, undecomposed, removed by the
    # fit) -- its row kept, the line step offers it as a lead with no record (distinction_notes.lead_norm)
    _isolated("distinction_lead_rows", lambda: distinction_notes.keep_lead_rows(state, have, keys, aliases, outcome), {})
    if paths:                                   # v79.11 (6): for the nightly
        state["element_paths"] = {**(state.get("element_paths") or {}), **paths}
    _log("decompose_records", log)
    return link, fetched


RANKED_TOP = 10          # v79 (D1, D2): the retrieval step's top-ranked articles


def _rank_of(row: Dict[str, Any], position: int) -> tuple:
    """(rank, tie, position). 79.19.40.17 (part B3): two rows of one fused rank in the article id's order
    (evidence_tiers.ref_key); a row with no rank (10**6) keeps its place -- it holds no score to tie on."""
    from . import evidence_tiers
    fused = row.get("_fused_rank")
    ranked = isinstance(fused, (int, float))
    rank = fused if ranked else 10 ** 6
    if row.get("_demoted"):         # v79.19.1 (item 6a, GATES_DEMOTE): a demoted row after every undemoted one
        rank += 10 ** 7
    tie = evidence_tiers.ref_key(_key(row["_article"])) if ranked and row.get("_article") else ("", 0, "")
    return (rank, tie, position)


# v79.19.17 (scripts/answer_trace.py): a candidate's source tag as the stage that found it
SOURCE_STAGES = {"broaden_article_crossref": "crossref", "method_candidates": "method_list",
                 "regime_candidate": "regime", "issue_spotting": "issue_spotting", "ruling_support": "ruling_support"}


def found_by(row: Dict[str, Any]) -> List[str]:
    """v79.19.17 (answer_trace): the stages that found a candidate row -- the fusion's searches (_found_by:
    defensive_generation.fusion_stages), its source tag (SOURCE_STAGES, else the tag itself), «relations», «first_read»
    (with its channel), «frame_query», «rule_anchor», «rito» (the rito's procedure articles), «co_cited» (v79.19.20: the
    charge's co-cited anchors); «pool» when nothing says."""
    out = list(row.get("_found_by") or [])
    if row.get("_source"):
        out.append(SOURCE_STAGES.get(str(row["_source"]), str(row["_source"])))
    if row.get("_related"):
        out.append("relations")
    if row.get("_first_read"):
        channel = row.get("_first_read_channel")
        out.append(f"first_read·{channel}" if channel else "first_read")
    if row.get("_chapter_candidate"):       # v79.19.35 (row 144): a chapter pull's
        out.append("chapter")
    if row.get("_frame_query"):
        out.append("frame_query")
    if row.get("_rule_anchor"):
        out.append("rule_anchor")
    if row.get("_rito_procedure"):
        out.append("rito")
    if row.get("_co_cited"):            # v79.19.20 (item 4): the charge's co-cited anchors
        out.append("co_cited")
    if row.get("_claim"):               # v79.19.34: the civil matter's claim articles
        out.append("frame_claim")
    return list(dict.fromkeys(out)) or ["pool"]


def note_found(found: Dict[str, List[str]], rows: Sequence[Dict[str, Any]], every: Optional[List[Dict[str, Any]]] = None
               ) -> None:
    """v79.19.17 (answer_trace): each row's stages (found_by) into found {label: [stage]}; with `every` (round 1's
    every retrieved article), a label new to it appended -- the first read's, the frame query's, the rule anchors' and
    the rito's own rows, so the gates after them are tracked for them too (gate_of)."""
    have = {t["article"] for t in every} if every is not None else set()
    for r in rows or []:
        if not r.get("_article"):
            continue
        label = _label(_key(r["_article"]))
        found[label] = list(dict.fromkeys(list(found.get(label) or []) + found_by(r)))
        if every is not None and label not in have:
            every.append({"article": label, "rank": len(every) + 1})
            have.add(label)


def retrieval_top(rows: Sequence[Dict[str, Any]], n: int = RANKED_TOP) -> List[Dict[str, Any]]:
    """v79.7 (item 3): the retrieval step's top-ranked articles, as it returned them (before any gate): [{article,
    rank}] -- its fused rank, else its place in the list."""
    order = sorted(((_rank_of(r, i), r) for i, r in enumerate(rows or []) if r.get("_article")), key=lambda x: x[0])
    out: List[Dict[str, Any]] = []
    for (fused, _tie, position), r in order:      # 79.19.40.17 (B3): _rank_of carries the tie
        label = _label(_key(r["_article"]))
        if label not in {x["article"] for x in out}:
            out.append({"article": label, "rank": fused if fused < 10 ** 6 else position + 1})
        if len(out) >= n:
            break
    return out


# v79.19.1 (item 6a, GATES_DEMOTE, default off; .env.v45 true): the retrieval gates demote, never drop -- an article
# the matter gate, the Capo-scope gate, the general-part gate, the grade cap (the grade funnel), the family alarm (the
# family gate's dropped documents the shadow grading found relevant) or the posture (a read hypothesis the certain
# event refuses) would drop is kept with a demotion mark (`_demoted`: the gates' names) and ranked after the undemoted
# (_rank_of); it still goes to grading and to the fit; the fit's «no» is the only removal. gate_demoted_by[name].
GATES_DEMOTE_FLAG = "GATES_DEMOTE"


def gates_demote() -> bool:
    return feature_flags.enabled(GATES_DEMOTE_FLAG)


def demote_instead(name: str, before: Sequence[Dict[str, Any]], kept: Sequence[Dict[str, Any]],
                   out: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The rows a gate would drop (before minus kept, by identity) appended after the kept ones with `_demoted` += name
    and counted out["gate_demoted_by"][name]; the flag off: kept as it is."""
    if not gates_demote():
        return list(kept)
    kept_ids = {id(r) for r in kept}
    gone = [r for r in before or [] if id(r) not in kept_ids]
    for r in gone:
        r["_demoted"] = list(dict.fromkeys(list(r.get("_demoted") or []) + [name]))
    if gone:
        count_demoted(out, name, len(gone), [_label(_key(r["_article"])) for r in gone if r.get("_article")])
    return list(kept) + gone


def count_demoted(out: Optional[Dict[str, Any]], name: str, n: int, labels: Sequence[str] = ()) -> None:
    if out is None or not n:
        return
    by = out.setdefault("gate_demoted_by", {})
    by[name] = int(by.get(name) or 0) + int(n)
    names = out.setdefault("gate_demoted", {})
    names[name] = list(dict.fromkeys(list(names.get(name) or []) + list(labels)))
    _log("gate_demoted", {"gate": name, "n": n, "articles": list(labels)})


def readmit_alarm_rows(fam: Dict[str, Any], dropped_rows: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                       out: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """v79.19.1 (item 6a): the family alarm's articles (family_gate.alarm: the dropped documents holding graded-relevant
    articles) back among the candidates, demoted «family_alarm», each with the grade the shadow grading gave it
    (family_shadow_grade «grades»); a proxy alarm (no shadow grade) re-admits nothing: no grade is invented."""
    if not gates_demote():
        return []
    grades: Dict[str, int] = {}
    for entry in fam.get("alarm") or []:
        doc = (fam.get("dropped_graded") or {}).get(entry.get("doc")) or {}
        if entry.get("proxy") or not isinstance(doc.get("grades"), dict):
            continue
        for label in entry.get("articles") or []:
            if isinstance(doc["grades"].get(label), int):
                grades[label] = doc["grades"][label]
    have = {_key(r["_article"]) for r in rows or [] if r.get("_article")}
    back: List[Dict[str, Any]] = []
    for r in dropped_rows or []:
        if not r.get("_article"):
            continue
        label = _label(_key(r["_article"]))
        if label not in grades or _key(r["_article"]) in have:
            continue
        r["_grade"] = grades[label]
        r["_demoted"] = list(dict.fromkeys(list(r.get("_demoted") or []) + ["family_alarm"]))
        back.append(r)
    if back:
        count_demoted(out, "family_alarm", len({_key(r["_article"]) for r in back}),
                      list(dict.fromkeys(_label(_key(r["_article"])) for r in back)))
    return back


def track_gate(top: Sequence[Dict[str, Any]], gates: Dict[str, str], stage: str, rows: Sequence[Dict[str, Any]]
               ) -> None:
    """v79.7: in gates, the first stage after which a top-ranked article is no longer among the rows."""
    present = {_label(_key(r["_article"])) for r in rows or [] if r.get("_article")}
    for t in top or []:
        if t["article"] not in present and t["article"] not in gates:
            gates[t["article"]] = stage


def defence_ranked(rows: Sequence[Dict[str, Any]], top: Sequence[Dict[str, Any]] = ()) -> Dict[str, List[str]]:
    """v79 (D1): the general-part defence articles (issue_records.DEFENCE_ARTICLES) among the retrieved rows, before the
    general-part gate drops them: {"ranked": those among the retrieval's top-ranked (v79.7: its own ranking, before any
    gate -- top) -- they enter the record --, "dropped": the others (the gate drops them; the nightly counts them)}."""
    from . import issue_records
    order = sorted(((_rank_of(r, i), r) for i, r in enumerate(rows or []) if r.get("_article")), key=lambda x: x[0])
    best = {t["article"] for t in top} if top else {_label(_key(r["_article"])) for _, r in order[:RANKED_TOP]}
    seen = list(dict.fromkeys(_label(_key(r["_article"])) for _, r in order
                              if issue_records.defence_article(_label(_key(r["_article"])))))
    return {"ranked": [x for x in seen if x in best], "dropped": [x for x in seen if x not in best]}


def ranked_labels(top: Sequence[Dict[str, Any]]) -> List[str]:
    """v79 (D2): the articles the retrieval ranks among its top -- v79.7: its own ranking (retrieval_top), no grade
    needed, every one no gate dropped; the ones not in the record are graded as candidates (decompose_records)."""
    return [t["article"] for t in top or [] if not t.get("gate")]


CHARGE_DEFENCES = ("40 c.p.", "41 c.p.", "43 c.p.")     # v79.7 (item 3): causation and fault, with every charge
DEFENCE_ROUTES = {"concept": "concetto", "rank": "rango", "charge": "addebito"}


def defence_wanted(state: Dict[str, Any], charged: bool = False) -> Dict[str, str]:
    """v79 (D1): {defence article: its route} -- the first read or the case's facts name its concept
    (data/general_concepts.json; v79.7: the case's own words too), it is among the retrieval's top-ranked
    (state["defence_gate"]["ranked"]), or (v79.7) causation and fault (40, 41, 43 c.p.) whenever a charge is
    recorded."""
    from . import cenni, issue_records, special_laws
    words = " \n".join(x for x in (special_laws.read_text(state.get("read") or {}), case_text(state)) if x)
    out: Dict[str, str] = {}
    for c in cenni.concepts() if words.strip() else []:
        if c.get("procedural") or str(c.get("code") or "") != "c.p.":
            continue
        if any(re.search(p, words, re.IGNORECASE) for p in c.get("patterns") or []):
            for a in c.get("articles") or []:
                if issue_records.defence_article(f"{a} c.p."):
                    out.setdefault(f"{a} c.p.", DEFENCE_ROUTES["concept"])
    for x in (state.get("defence_gate") or {}).get("ranked") or []:
        out.setdefault(x, DEFENCE_ROUTES["rank"])
    for x in CHARGE_DEFENCES if charged else ():
        out.setdefault(x, DEFENCE_ROUTES["charge"])
    return out


RANKED_WHY = {   # v79.7 (item 3): the nightly's reasons, per top-ranked article (never printed in a parere)
    "in_record": "nella scheda del caso",
    "candidate": "valutato e ammesso come candidato",
    "gate": "escluso prima della valutazione ({gate})",
    "graded_out": "valutato come candidato: nessun elemento provato, o uno escluso",
    "no_line": "valutato come candidato, ma non dà una linea per il ruolo del cliente",
    "gated": "parte generale (non difesa) o norma processuale: nessun elemento",
    "undecomposed": "il testo non si scompone in elementi",
    "unread": "testo non letto",
    "abrogated": "abrogato",
    "not_wanted": "non una fattispecie né una difesa del caso",
    "record_dropped": "scartato nella scheda ({why})",
    "fit_removed": "giudicato non applicabile ai fatti (giudizio di applicabilità)"}        # v79.13.0


def ranked_trace(state: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """v79.7 (item 3): each of the retrieval's top-ranked articles and what became of it -- «in record», «candidate»
    (graded and admitted as a thesis candidate) or «dropped», with the reason (RANKED_WHY)."""
    records = state.get("records") or {}
    cands = set(state.get("candidate_articles") or [])
    view = (ctx or {}).get("records_view") or {}
    decomposed = state.get("decompose_why") or {}
    removed = fit_removed_keys(state)                   # v79.13.0: empty with the flag off
    out = []
    for t in state.get("retrieval_top") or []:
        label = t["article"]
        rec = records.get(label) or {}
        if rec.get("ranked_candidate"):
            if label in cands:
                status, why = "candidate", RANKED_WHY["candidate"]
            else:
                status, why = "dropped", RANKED_WHY["graded_out" if label in (view.get("ranked_dropped") or [])
                                                    else "no_line"]
        elif rec and not rec.get("dropped") and (rec.get("requisites") or rec.get("applicazione")):
            status, why = "in record", RANKED_WHY["in_record"]           # a defence by its rank too (D1)
        elif _key(_parse_label(label)) in removed:            # v79.13.0: judged not to govern the facts
            status, why = "dropped", RANKED_WHY["fit_removed"]
        elif t.get("gate"):
            status, why = "dropped", RANKED_WHY["gate"].format(gate=t["gate"])
        elif decomposed.get(label) in RANKED_WHY:
            status, why = "dropped", RANKED_WHY[decomposed[label]]
        elif rec.get("dropped"):
            status, why = "dropped", RANKED_WHY["record_dropped"].format(why=rec["dropped"])
        else:
            status, why = "dropped", RANKED_WHY["not_wanted"]
        out.append({"rank": t.get("rank"), "article": label, "status": status, "why": why,
                    **({"line": True} if label in cands else {})})
    return out


def special_law_aliases(keys: Dict[str, tuple], have: Dict[tuple, Dict[str, Any]]) -> Dict[str, str]:
    """v79 (C3): {«73 d.P.R. 309/1990»: the label of the row holding art. 73 of that act under its store document's
    name} -- a wanted special-law label no row holds by that key, matched to a row of the same number whose code or
    document belongs to the same law of data/special_laws.json."""
    from . import special_laws
    out: Dict[str, str] = {}
    for label, key in keys.items():
        if key in have:
            continue
        law = special_laws.law_of(key[1])
        if not law:
            continue
        for k, row in have.items():
            doc = str((row.get("d") or {}).get("name") or "")
            if k[0] == key[0] and (special_laws.law_of_row(k[1], doc) or {}).get("id") == law["id"]:   # v79.10 (A4)
                out[label] = _label(k)
                break
    return out


def general_rows(state: Dict[str, Any], posture: Dict[str, Any], grounds: Dict[str, List[Dict[str, Any]]],
                 analysis: Dict[str, Any], rows: Sequence[Dict[str, Any]], fetch=None) -> Dict[str, List[Dict[str, Any]]]:
    """v64: {why: rows} -- the articles the answer applies without a record of their own, by road: each «cenni»
    subject's (grounds); for each threat, the general-part articles of its elements' kinds (cenni.element_refs:
    «cagiona» -> 40, 41 c.p.); for an imputato, the posture table's sanction articles (entry["sanctions"]). The
    articles no row holds read in one call (fetch: the graph's). Logged. v65: every article the user names
    (user_named), its block always due."""
    from . import cenni, issue_records
    out: Dict[str, List[Dict[str, Any]]] = {}
    for subject, found in (grounds or {}).items():
        if found:
            out[C.fill(C.APPLICATION_VIA_CENNI, subject=subject) or subject] = list(found)
    wanted: List[Tuple[str, Tuple[str, str]]] = []
    codes = area_codes(analysis)
    for label, rec in (state.get("records") or {}).items():
        if rec.get("side") == issue_records.THREAT:
            for element in issue_records.threat_elements(rec):
                why = C.fill(C.APPLICATION_VIA_ELEMENT, article=label) or label
                wanted += [(why, ref) for ref in cenni.element_refs(element, codes)]
    entry = (posture or {}).get("entry") or {}
    if (posture or {}).get("role") == "imputato":
        wanted += [(C.APPLICATION_VIA_SANCTION, _parse_label(x)) for x in entry.get("sanctions") or []]
    wanted += [(C.APPLICATION_VIA_NAMED, ref) for ref in user_named(state)]          # v65: always its block
    have = {_key(r["_article"]): r for r in rows if r.get("_article")}
    missing = list(dict.fromkeys(ref for _, ref in wanted if _key(ref) not in have))
    if missing:
        fetch = fetch or cenni.graph_tools(_documents)[0]
        for r in _isolated("general_fetch", lambda: fetch(missing), []) or []:
            if r.get("_article"):
                have.setdefault(_key(r["_article"]), r)
    for why, ref in wanted:
        row = have.get(_key(ref))
        if row is not None and _key(ref) not in {_key(x["_article"]) for x in out.get(why, [])}:
            out.setdefault(why, []).append(row)
    _log("general_rows", {why: [_label(_key(r["_article"])) for r in found] for why, found in out.items()}
         | ({"unread": [_label(_key(r)) for r in missing if _key(r) not in have]} if missing else {}))
    return out


def user_named(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """v65: the articles the user names -- intake's named_articles, and those the case's text cites -- each once.
    79.19.40.12 (A): in a criminal case the text is read with its bare charge numbers as c.p. articles
    (intake._articles_text)."""
    from . import defensive_generation as dg
    out: List[Tuple[str, str]] = []
    for a in (state.get("intake") or {}).get("named_articles") or []:
        if isinstance(a, dict) and a.get("article"):
            out.append(_key(_parse_label(a["article"])))
    from . import citations, intake as _intake
    text = _intake._articles_text(case_text(state), str((state.get("intake") or {}).get("rito") or ""))
    out += [_key(r) for r in citations.article_refs(text) if len(r) == 2]     # v72: the shared parser
    return list(dict.fromkeys(out))


def stated_charges(state: Dict[str, Any], frame: bool = True) -> List[str]:
    """79.19.40.12 (B): the charge or claim as stated -- the articles the user names (user_named), the intake's and the
    case's charge sentences (posture.intake_charges, posture.charge_labels) and the frame's verified charge
    (case_frame.bound; frame=False: the text's own only) -- as labels, each once. Never dropped from the first
    hypotheses (issue_records.build: writable whatever its grade; decisive_failed: a frame's charge the text states
    stops the method as the user's does)."""
    from . import case_frame, intake as _intake, posture
    out = [_label(k) for k in user_named(state)]
    out += posture.intake_charges(state.get("intake") or {})
    text = _intake._articles_text(case_text(state), str((state.get("intake") or {}).get("rito") or ""))
    out += posture.charge_labels(text)
    framed = case_frame.bound(state, "addebito_o_domanda") if frame else None
    if framed:
        out.append(str(framed))
    return list(dict.fromkeys(x for x in out if x))


def general_applications(state: Dict[str, Any], roads: Dict[str, List[Dict[str, Any]]],
                         all_rows: List[Dict[str, Any]], refs: List[tuple], dead: set
                         ) -> Tuple[List[Dict[str, Any]], List[tuple]]:
    """v63 (the cenni), v64 (every road: general_rows): each article enters the answer -- its row among the rows, its
    reference among the answer's (after the cap: asked for), and, without a record of its own, a record with no
    requisite (rec["applicazione"]: why it is there) -- so the norms section gives it an «applicazione» paragraph
    (issue_records.applied, block_due); ledger_out keeps it only when it touches the client or a fact of the case.
    Logged."""
    records = state.get("records") or {}
    have = {_key(r["_article"]) for r in all_rows if r.get("_article")}
    keys = {_key(r) for r in refs}
    rows_out, refs_out, added = list(all_rows), list(refs), {}
    from .article_text import row_abrogated
    for why, found in (roads or {}).items():
        for row in found or []:
            key = _key(row["_article"])
            if key in dead or row_abrogated(row):       # v79.6 (item 3): the general part's re-entry never repealed
                continue
            if key not in have:
                have.add(key)
                rows_out.append(row)
            if key not in keys:
                keys.add(key)
                refs_out.append(tuple(row["_article"]))
            label = _label(key)
            if label not in records:
                records[label] = {"rubrica": _row_rubrica(row), "requisites": [], "applicazione": why}
                added[label] = why
            if why == C.APPLICATION_VIA_NAMED:      # v65: the user's article, its block always due
                records[label]["named_due"] = True
    _log("general_applications", {"added": added, "refs": [_label(_key(r)) for r in refs_out if _key(r) not in
                                                            {_key(x) for x in refs}]})
    return rows_out, refs_out


ALTERNATIVE_MARK_RE = re.compile(r"(?m)^\s*\[(\d{1,2})\]\s*")


def requested_jobs(state: Dict[str, Any], blocks: Sequence[Dict[str, Any]],
                   grounds: Dict[str, List[Dict[str, Any]]], case: str,
                   alternatives: Sequence[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = (),
                   quesito_material: str = "") -> Tuple[List[tuple], Dict[int, str]]:
    """(the writer's jobs, {block index: a fixed text}) for the «cenni» and «alternative» blocks: a cenni job on its
    articles' rubriche and texts (writer_rules.CENNI_*); the alternatives' job (v63) on the alternatives whose article
    is known (posture.alternative_rows), numbered -- one sentence each; none: ALTERNATIVES_NONE, no call. v65: each
    «quesito» its own job, headed by the question, answered from the record and the store (quesito_material)."""
    from . import writer_rules
    jobs, fixed = [], {}
    for i, b in enumerate(blocks):
        if b.get("kind") == "quesito" and b.get("subject"):
            title = quesito_title(str(b["subject"]))
            jobs.append((f"{i}:{title}", writer_rules.QUESITO_INSTRUCTION.format(question=b["subject"]),
                         f"CASO:\n{case}" + (f"\n\n{quesito_material}" if quesito_material else ""), QUESITO_TOKENS))
            continue
        if b.get("kind") == "cenni" and b.get("subject"):
            subject = str(b["subject"])
            found = grounds.get(subject) or []
            title = C.fill(C.CENNI_SECTION, subject=C.capital(subject)) or subject
            instruction = writer_rules.CENNI_INSTRUCTION.format(subject=subject) + (
                writer_rules.CENNI_GROUNDED if found else writer_rules.CENNI_UNGROUNDED)
            parts = []
            for row in found:
                sec = row.get("s") or {}
                text = " ".join(str(sec.get("plain_text") or row.get("text") or "").split())[:CENNI_TEXT_CHARS]
                parts.append(f"NORMA: art. {_label(_key(row['_article']))} — {_row_rubrica(row)}\nTESTO:\n{text}")
            jobs.append((f"{i}:{title}", instruction, "\n\n".join(parts), CENNI_TOKENS))
        elif b.get("kind") == "alternative":
            known = [(a, r) for a, r in alternatives if r]
            if not known:
                fixed[i] = C.ALTERNATIVES_NONE
                continue
            listed = "\n".join(f"[{n}] art. {_label(_key(r['_article']))} — {_row_rubrica(r)} ({a.get('name')})"
                               + (f": {a['why']}" if a.get("why") else "")
                               + (f" — {C.ALTERNATIVE_NO_FACTS}" if a.get("facts") == "no" else "")
                               for n, (a, r) in enumerate(known, 1))
            jobs.append((f"{i}:{C.ALTERNATIVES_SECTION}", writer_rules.ALTERNATIVES_INSTRUCTION,
                         f"CASO:\n{case}\n\nQUALIFICAZIONI ALTERNATIVE:\n{listed}", ALTERNATIVES_TOKENS))
    return jobs, fixed


_ALTERNATIVE_VERDICT_RE = re.compile(r"^\s*(S[IÌ]|NO)\b\s*[:—–.,-]?\s*", re.IGNORECASE)
FITS, REJECTED = "si", "no"


def parse_alternatives(written: str, alternatives: Sequence[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]
                       ) -> Tuple[List[Dict[str, Any]], bool]:
    """v64: ([{alt, row, verdict, sentence}] for each alternative with an article, in order; whether the writer left
    text under no number) -- the writer's item «[N] SÌ|NO: frase»: its verdict (FITS, REJECTED, "" when not given) and
    its first sentence ("" when none)."""
    from .plan_then_write import _sentence_spans
    known = [(a, r) for a, r in alternatives if r]
    marks = list(ALTERNATIVE_MARK_RE.finditer(written or ""))
    said: Dict[int, Tuple[str, str]] = {}
    for j, m in enumerate(marks):
        chunk = (written[m.end():marks[j + 1].start()] if j + 1 < len(marks) else written[m.end():]).strip()
        tag = _ALTERNATIVE_VERDICT_RE.match(chunk)
        verdict = (REJECTED if tag.group(1).upper() == "NO" else FITS) if tag else ""
        chunk = C.capital(chunk[tag.end():]) if tag else chunk
        spans = _sentence_spans(chunk)
        sentence = chunk[spans[0][0]:spans[0][1]].strip() if spans else ""
        if int(m.group(1)) not in said:
            said[int(m.group(1))] = (verdict, sentence)
    orphan = bool(marks and (written or "")[:marks[0].start()].strip()) or (not marks and bool((written or "").strip()))
    return [{"alt": a, "row": r, "sentence": said.get(n, ("", ""))[1],
             # v65: an alternative no fact of the case holds (the first read's verdict) is a NO, whatever the writer says
             "verdict": REJECTED if a.get("facts") == "no" else said.get(n, ("", ""))[0]}
            for n, (a, r) in enumerate(known, 1)], orphan


def alternatives_text(written: str, alternatives: Sequence[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
                      log: Optional[Dict[str, Any]] = None, event: str = "") -> str:
    """v63: the alternatives section as the code writes it -- per alternative with an article, «art. N — rubrica» and
    the writer's one sentence numbered for it (its first sentence; v64: its «SÌ»/«NO» verdict read and left out); the
    writer's text under no number is dropped, and so is an alternative with no article or no sentence. None left:
    ALTERNATIVES_NONE. v79.10.3 (C2, review): event -- the certain facts' (certain_event); an alternative the event does
    not fit (lawyer_method.event_mismatch) is printed only as the writer's «NO», never offered (log["refused_event"])."""
    from . import lawyer_method
    items, orphan = parse_alternatives(written, alternatives)
    out, dropped, refused = [], [], []
    for item in items:
        if not item["sentence"]:
            dropped.append(str(item["alt"].get("name") or ""))
            continue
        label = _label(_key(item["row"]["_article"]))
        if item["verdict"] != REJECTED and lawyer_method.event_mismatch(label, event):
            refused.append(label)
            continue
        number, code = _parse_label(label)
        out.append(C.fill(C.ALTERNATIVE_ITEM, number=number, code=code, rubrica=_row_rubrica(item["row"]),
                          sentence=item["sentence"]))
    if log is not None:
        log.update(written=len(out), dropped=dropped + [str(a.get("name") or "") for a, r in alternatives if not r],
                   orphan=orphan, verdicts={_label(_key(i["row"]["_article"])): i["verdict"] for i in items})
        if refused:
            log["refused_event"] = {"event": event, "articles": refused}
    return "\n\n".join(x for x in out if x) or C.ALTERNATIVES_NONE


def sound_alternative(rec: Optional[Dict[str, Any]]) -> bool:
    """v65: a «SÌ» stands only on a record with no contradicted element (issue_records.contradicted)."""
    from . import issue_records
    return bool(rec) and not issue_records.contradicted(rec)


def certain_event(state: Dict[str, Any]) -> str:
    """v79.10.3 (C2): the event the case's certain facts narrate (lawyer_method.event_of: «morte», «lesioni», "")."""
    from . import issue_records, lawyer_method
    return lawyer_method.event_of(" ".join(str(x.get("text") or "") for x in state.get("sentences") or []
                                           if issue_records.certain_fact(x)))


def alternatives_event_counted(state: Dict[str, Any], text: str, written: str,
                               alternatives: Sequence[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]], event: str
                               ) -> None:
    """v79.10.3 (C3, review): the prose path's alternatives section into requalify_event_mismatch -- an alternative the
    certain facts' event does not fit printed under its «Art. N» heading, unless the writer's verdict (written) was
    «NO» (block_counters «alternatives_event_mismatch», case_counters adds it); must be 0."""
    from . import lawyer_method
    rejected = {_label(_key(i["row"]["_article"])) for i in parse_alternatives(written or "", alternatives)[0]
                if i["verdict"] == REJECTED}
    printed = 0
    for _, row in alternatives or []:
        if not row:
            continue
        label = _label(_key(row["_article"]))
        if label in rejected:
            continue
        number, code = _parse_label(label)
        if lawyer_method.event_mismatch(label, event) and re.search(
                rf"\bArt\.\s*{re.escape(str(number))}\s+{re.escape(str(code))}", text or ""):
            printed += 1
    counters = state.setdefault("block_counters", {})
    counters["alternatives_event_mismatch"] = int(counters.get("alternatives_event_mismatch") or 0) + printed


def write_alternatives(state: Dict[str, Any], rows: Sequence[Dict[str, Any]], case: str, write
                       ) -> Dict[str, Any]:
    """v64: the alternatives section written before the procedural section -- {"text": the section (alternatives_text),
    "fits": the labels of the alternatives the writer says fit the facts («SÌ»), "log"}: the procedural section covers
    the charge and these, never a rejected one. write(jobs) -> [(title, text)]. Logged. v65: one the first read finds
    no fact for is a NO; a «SÌ» needs a record with no contradicted element (sound_alternative)."""
    from . import posture as posture_mod
    alternatives = posture_mod.alternative_rows(state, rows)
    jobs, fixed = requested_jobs(state, [{"kind": "alternative"}], {}, case, alternatives)
    written = dict(write(jobs) or []) if jobs else {}
    raw = next((str(x) for x in written.values() if x and str(x).strip()), "")
    log: Dict[str, Any] = {}
    event = certain_event(state)            # v79.10.3 (C2): never an alternative the certain facts' event does not fit
    text = fixed.get(0) or alternatives_text(raw, alternatives, log, event)     # (review): nor printed as one
    items = parse_alternatives(raw, alternatives)[0] if raw else []
    records = state.get("records") or {}
    fits = [_label(_key(i["row"]["_article"])) for i in items if i["verdict"] == FITS and i["sentence"]
            and sound_alternative(records.get(_label(_key(i["row"]["_article"]))))]
    from . import lawyer_method
    unfit = [x for x in fits if lawyer_method.event_mismatch(x, event)]
    if unfit:
        log["refused_event"] = {"event": event, "articles": unfit}
        fits = [x for x in fits if x not in unfit]
    alternatives_event_counted(state, text, raw, alternatives, event)
    _log("alternatives_written", {**log, "fits": fits})
    return {"text": text, "fits": fits, "log": log}


def requested_sections(state: Dict[str, Any], draft: str, blocks: Sequence[Dict[str, Any]], write, analysis: Dict[str, Any],
                       case: str, search=None, grounds: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                       rows: Sequence[Dict[str, Any]] = (), fetch=None, index=None,
                       alternatives_done: Optional[Dict[str, Any]] = None, quesito_material: str = "") -> str:
    """The answer with the requested blocks as sections, in the asked order: each «cenni» a short institution paragraph
    on its articles (cenni_rows -- grounds when the answer already resolved them; no record, no count), «alternative»
    the first read's alternative qualifications each «art. N — rubrica» with one sentence on why it fits or not
    (alternatives_text), «parere» the normal body (its sections) -- where none is asked, the body after the cenni. The
    other kinds are the body's. write(jobs) -> [(title, text)] (the writer). Numbered anew (_join); logged. v64:
    alternatives_done -- the section the answer already wrote (write_alternatives), never written twice. v65: each
    «quesito» a section headed by its question, answered from the record and the store (quesito_material), in the
    asked order; the standard body after them, where no parere is asked. v68: the requested blocks always first, in the
    asked order, the body after them wherever the parere is asked (civil and penal alike); five or more, the body
    short (collapsed_body)."""
    from . import answer_ledger, posture as posture_mod
    kinds = [str(b.get("kind") or "") for b in blocks]
    if not any(k in ("cenni", "alternative", "quesito") for k in kinds):
        return draft
    subjects = [str(b["subject"]) for b in blocks if b.get("kind") == "cenni" and b.get("subject")]
    if grounds is None:
        grounds = cenni_rows(state, subjects, analysis, search, fetch, index, rows) if subjects else {}
    alternatives = posture_mod.alternative_rows(state, rows) if "alternative" in kinds else []
    asked = [b for b in blocks if not (alternatives_done and b.get("kind") == "alternative")]
    jobs, fixed = requested_jobs(state, asked, grounds, case, alternatives, quesito_material)
    index_of = [i for i, b in enumerate(blocks) if not (alternatives_done and b.get("kind") == "alternative")]
    jobs = [(f"{index_of[int(t.split(':', 1)[0])]}:{t.split(':', 1)[1]}", *rest) for t, *rest in jobs]
    fixed = {index_of[i]: x for i, x in fixed.items()}
    written = dict(write(jobs) or []) if jobs else {}
    texts = {**fixed, **{int(t.split(":", 1)[0]): x for t, x in written.items() if x and str(x).strip()}}
    required: List[Dict[str, Any]] = []     # v68: the requested sections too -- a requirement no record holds goes
    texts = {i: requirement_out(str(x), state, rows, required) if kinds[i] in REQUESTED_KINDS else x
             for i, x in texts.items()}
    miscited: List[Dict[str, Any]] = []     # v69: and an institution with another article's number (record_check's)
    texts = {i: rubrica_out(str(x), state, rows, miscited) if kinds[i] in REQUESTED_KINDS else x
             for i, x in texts.items()}
    alt_log: Dict[str, Any] = {}
    for i, k in enumerate(kinds):
        if k == "alternative" and alternatives_done:
            texts[i] = str(alternatives_done.get("text") or C.ALTERNATIVES_NONE)
        elif k == "alternative" and i not in fixed:
            event = certain_event(state)    # v79.10.3 (C2, review): never an alternative the event does not fit
            written_alt = str(texts.get(i) or "")
            texts[i] = alternatives_text(written_alt, alternatives, alt_log, event)
            alternatives_event_counted(state, texts[i], written_alt, alternatives, event)
    sections = answer_ledger.sections_of(draft)
    head = "".join(x for t, x in sections if not t).strip("\n")
    body = [(t, x.strip("\n")) for t, x in sections if t]
    out: List[Tuple[str, str]] = []
    for i, b in enumerate(blocks):          # v68: the requested blocks first, in the asked order, then the body --
        if i in texts and b.get("kind") in ("cenni", "alternative", "quesito"):     # civil and penal alike
            title = (C.fill(C.CENNI_SECTION, subject=C.capital(str(b["subject"]))) if b.get("kind") == "cenni"
                     else quesito_title(str(b["subject"])) if b.get("kind") == "quesito" else C.ALTERNATIVES_SECTION)
            out.append((title, str(texts[i]).strip("\n")))
    at = len(out)
    repeated: List[str] = []
    if sum(1 for k in kinds if k in REQUESTED_KINDS) >= COLLAPSE_AT:
        body = collapsed_body(body, [x for _, x in out], repeated)
    out += body
    _log("requested_sections", {"blocks": kinds, "written": sorted(texts), "body_at": at,
                                **({"collapsed": [t for t, _ in body], "repeated": repeated}
                                   if sum(1 for k in kinds if k in REQUESTED_KINDS) >= COLLAPSE_AT else {}),
                                **({"unrecorded_requirements": required} if required else {}),
                                **({"istituto_rubrica": miscited} if miscited else {}),
                                "grounded": {x: [_label(_key(r["_article"])) for r in v] for x, v in grounds.items()},
                                **({"alternatives": alt_log} if alt_log else {})})
    return (f"{head}\n\n" if head else "") + _join(out)


NAMED_RETRY_TOKENS = 700
NAMED_TEXT_CHARS = 2400
_PARAGRAPH_MARK_RE = re.compile(r"(?m)^\s*\[\d{1,2}\]\s*")


def named_retry(state: Dict[str, Any], label: str, texts: Optional[Dict[str, str]], write) -> str:
    """v68: the paragraph of one article the writer left without one (ledger_out's retry) -- one §2 job on that article
    alone: the case, its facts, the article's record (issue_records.writer_block) and its text, NORMS_INSTRUCTION with
    NAMED_RETRY_NOTE. write(jobs) -> [(title, text)]; its «[1]» mark dropped; "" when nothing comes back."""
    from . import issue_records, protected_sources, writer_rules
    records = state.get("records") or {}
    ref = _parse_label(label)
    scheda = issue_records.writer_block({label: records.get(label) or {}}, [ref], state.get("sentences") or [],
                                        state.get("questions") or [], penal=penal_posture(state),
                                        defending=defending_posture(state)) if label in records else ""
    facts = issue_records.facts_block(state.get("sentences") or []) if state.get("sentences") else ""
    text = " ".join(str((texts or {}).get(label) or "").split())[:NAMED_TEXT_CHARS]
    material = protected_sources.with_rule("\n\n".join(p for p in (
        f"CASO:\n{case_text(state)}", facts, scheda, f"NORME NELL'ORDINE DEI PARAGRAFI:\n1. art. {label}",
        f"TESTI DELLE NORME:\n[art. {label}]\n{text}" if text else "") if p))
    instruction = (writer_rules.NORMS_INSTRUCTION_REFERENCES if single_mode(state) else writer_rules.NORMS_INSTRUCTION) \
        + (C.fill(writer_rules.NAMED_RETRY_NOTE, article=f"art. {label}") or "")
    written = dict(write([(ANSWER_TITLES[1], instruction, material, NAMED_RETRY_TOKENS)]) or [])
    paragraph = _PARAGRAPH_MARK_RE.sub("", str(written.get(ANSWER_TITLES[1]) or "")).strip()
    _log("named_retry", {"article": label, "written": bool(paragraph), "chars": len(paragraph)})
    return paragraph


# v68: the requested blocks come first, the body after them; five or more, and the body is short -- its lead a summary
# («Sintesi e strategia»), its norms («Norme»), the procedure, no objections nor conclusions, no sentence a requested
# section already says
REQUESTED_KINDS = ("cenni", "alternative", "quesito")
COLLAPSE_AT = 5
REPEAT_OVERLAP = 0.7            # the share of a body sentence's words a requested section's sentence holds


def requested_kinds(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [b for b in (state.get("intake") or {}).get("requested_blocks") or [] if b.get("kind") in REQUESTED_KINDS]


def collapsed(state: Dict[str, Any]) -> bool:
    """v68: five or more requested blocks -- the body is written short (_jobs) and rendered short (collapsed_body)."""
    return len(requested_kinds(state)) >= COLLAPSE_AT


def _words_of(text: str) -> set:
    return {w[:7] for w in re.findall(r"[a-zà-ü]{4,}", (text or "").lower())}


def requirement_out(text: str, state: Dict[str, Any], rows: Sequence[Dict[str, Any]], log: List[Dict[str, Any]]) -> str:
    """v68: a requested section (quesito, cenni, alternative -- written after the review) without a sentence stating
    a requirement of an article that is not among its recorded elements (record_check's word test on
    requirement_context); each removal logged."""
    from . import record_check
    from .plan_then_write import _sentence_spans
    context = requirement_context(state)
    if not context or not (text or "").strip():
        return text
    documents = ref_documents([_parse_label(k) for k in context], list(rows or []))
    names = [str((state.get("client") or {}).get("name") or "")] + list(party_names_of(state))
    cut = []
    for s, e in _sentence_spans(text):
        why = record_check._unrecorded_requirement(text[s:e], context, documents, names)
        if why:
            cut.append((s, e))
            log.append({"sentence": " ".join(text[s:e].split())[:200], "why": why})
    for s, e in reversed(cut):
        text = text[:s] + text[e:]
    return re.sub(r"[ \t]{2,}", " ", text).strip() if cut else text


def rubrica_out(text: str, state: Dict[str, Any], rows: Sequence[Dict[str, Any]], log: List[Dict[str, Any]]) -> str:
    """v69: a requested section (written after record_check) with record_check's rubrica rule -- «istituto (art. N)»,
    «istituto ai sensi dell'art. N» whose rubrica no source clears: the record's article for the institution, else no
    citation (record_check._institution, _cited_instead); each logged."""
    from . import citations, record_check
    from .plan_then_write import _sentence_spans
    records = state.get("records") or {}
    rubriche, texts, names = {}, {}, {}
    for r in rows or []:
        if r.get("_article"):
            s = r.get("s") or {}
            label = citations.label(r["_article"])
            rubriche.setdefault(label, str(s.get("titolo_articolo") or ""))
            texts.setdefault(label, str(s.get("plain_text") or ""))
            if r.get("_first_read"):
                names[label] = f"{names.get(label, '')} {r['_first_read']}".strip()
    for label, rec in records.items():
        if rec.get("topic"):
            names[label] = f"{names.get(label, '')} {rec['topic']}".strip()
    if not (text or "").strip() or not (rubriche or records):
        return text
    documents = ref_documents([_parse_label(k) for k in set(records) | set(rubriche)], list(rows or []))
    edits = []
    for s, e in _sentence_spans(text):
        hit = record_check._institution(text[s:e], documents, rubriche, texts, names, [], None, records)
        if hit:
            now = record_check._cited_instead(text[s:e], hit, documents)
            edits.append((s, e, now))
            log.append({"article": hit[0], "institution": hit[1], "now_article": hit[4] or "",
                        "sentence": " ".join(text[s:e].split())[:200], "now": " ".join(now.split())[:200]})
    for s, e, now in reversed(edits):
        text = text[:s] + now + text[e:]
    return text


def collapsed_body(body: List[Tuple[str, str]], asked: Sequence[str], repeated: List[str]) -> List[Tuple[str, str]]:
    """v68: the body after five or more requested sections -- «Risposta e strategia» as «Sintesi e strategia», the
    norms as «Norme», «Profili processuali»; objections and conclusions gone; a sentence whose words a requested
    section's sentence holds (REPEAT_OVERLAP) dropped (logged in repeated), headings and list lines kept."""
    from .plan_then_write import _sentence_spans
    names = {ANSWER_TITLES[0]: C.SUMMARY_SECTION, ANSWER_TITLES[1]: C.NORMS_SHORT_SECTION, ANSWER_TITLES[3]: ANSWER_TITLES[3]}
    theirs = [w for text in asked for s, e in _sentence_spans(text) for w in [_words_of(text[s:e])] if len(w) >= 6]
    out = []
    for title, text in body:
        if title not in names:
            continue
        if title != ANSWER_TITLES[3]:
            cut = []
            for s, e in _sentence_spans(text):
                sentence = text[s:e]
                mine = _words_of(sentence)
                if sentence.lstrip().startswith(("**", "- ")) or len(mine) < 6:
                    continue
                if any(len(mine & w) >= REPEAT_OVERLAP * len(mine) for w in theirs):
                    cut.append((s, e))
                    repeated.append(" ".join(sentence.split())[:160])
            for s, e in reversed(cut):
                text = text[:s] + text[e:]
            text = re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()
        if text:
            out.append((names[title], text))
    return out


def _reviewed(state, plan, analysis, analysis_p, jobs, lang, named, documents, rows, tool_rows, case, context, refs,
              topics, rendered, numbers, t0, planned, glossed=None, beyond=(), cap=TOPIC_ARTICLES) -> Optional[str]:
    """The sections written and every pass after them, to the final draft (before the client line and the closing);
    None when the writer fails. Every pass runs through plan_then_write._step or the answer ledger (v60f). v60g, with
    records: the writer under writer_rules (d); no pass deletes -- the ledger defers their removals -- and the one
    check against the record (record_check) runs last (e); unsupported_out is not run (every planned article is
    written, «da provare» when its record says so)."""
    from .stage_meter import mark
    from . import (answer_ledger, defensive_generation as dg, plan_then_write as ptw, record_check, render_computed,
                   repetition_guard, rule_quote, text_tidy, writer_rules)
    records_on = record_mode(state)
    rules_text = writer_rules.system_rules(plan.get("parte_assistita") or "", references=single_mode(state)) \
        if records_on else ""
    mark("write")
    # v68: every article with recorded elements -- the client's weapons too -- in every section the writer writes
    threats_now = {label: t["elements"] for label, t in requirement_context(state).items()} if records_on else {}
    review = {"threats": threats_now, "sections": list(REQUIREMENT_TITLES)} if threats_now else None      # v65
    method = method_mode(state)
    t_write = time.time()
    sections = _isolated("write", lambda: ptw.write_sections(plan, jobs, lang, named, documents, rows + tool_rows, case,
                                                             context=context, sections_note=sections_note(),
                                                             writer_rules=rules_text, review_extra=review,
                                                             thinking=True if method else None), None)
    if method:                  # v70 (3): the writer's duration, beside the thesis selection's
        state.setdefault("timings", {})["writer_s"] = round(time.time() - t_write, 1)
    if not sections:
        _log("answer_failed", {"topics": [t["title"] for t in topics], "planned": planned})
        return None
    mark("review:scaffolding_cosmetic")
    sections = ptw._step("scaffolding_out", sections, lambda secs: [(t, scaffolding_out(x)) for t, x in secs])  # v57 (G)
    logs_k: List[Dict[str, Any]] = []
    sections = ptw._step("cosmetic_fixes", sections, lambda secs: cosmetic_fixes(
        secs, list(ANSWER_TITLES) + [OTHER_PROFILES_TITLE], logs_k))                                            # v57 (K)
    if records_on:              # v60q: the statuses are the code's -- never the writer's ordinary words
        status_log: List[Dict[str, Any]] = []
        sections = ptw._step("status_words", sections, lambda secs: status_words_out(secs, status_log))
        _log("status_words", {"rewritten": status_log})
    logs: Dict[str, List[Dict[str, Any]]] = {"term_consistency": [], "unsupported_out": [], "citation_check": [],
                                             "strict_status": [], "conditional": [], "objections": []}
    rule_refs = _rule_refs(rows, refs)
    mark("article_rules")
    rules = _isolated("article_rules", lambda: rule_quote.article_rules(plan, rows, analysis_p, rule_refs), []) or []
    sections = ptw._step("term_consistency", sections,
                         lambda secs: term_consistency(secs, context, analysis_p, logs["term_consistency"]))
    logs["fact_wording"] = []   # v74: the term check extended to fact nouns -- the act and the parties in the case's words
    from . import fact_terms
    certi, client_, accused = fact_wording_inputs(state)
    sections = ptw._step("fact_wording", sections, lambda secs: fact_terms.apply_sections(
        secs, certi, case, client_, accused, logs["fact_wording"]))
    from . import procedural_facts
    offences = analysis_p.get("offences") or []
    logs["procedural_consistency"] = []         # v60 (C): the writer's procedural sentences against the article's text
    sections = ptw._step("procedural_consistency", sections, lambda secs: procedural_facts.consistency(
        secs, analysis_p["offence_facts"], {n: r for n, r in offences}, logs["procedural_consistency"],
        skip=(ANSWER_TITLES[3],)))

    def quoted(secs):           # v60q (single shot): references, never the comma's text -- a failing rule sentence goes
        done, log = rule_quote.check_sections(secs, plan, rows, analysis_p, documents, verbs=rule_quote.EXTENDED_VERB_RE,
                                              refs=rule_refs, quote=not single_mode(state))
        logs["rule_quote"] = [log]
        return done
    sections = ptw._step("rule_quote", sections, quoted)
    sections = ptw._step("strict_status", sections, lambda secs: strict_status(secs, rules, analysis_p,
                                                                              logs["strict_status"]))
    logs["phantom_commi"] = []
    sections = ptw._step("phantom_commi", sections, lambda secs: phantom_commi_out(secs, rules, logs["phantom_commi"]))
    mark("party_names")
    names = _isolated("party_names", lambda: rule_quote.party_names(analysis_p, plan), []) or []
    sections = ptw._step("conditional_on_unknown", sections, lambda secs: conditional_on_unknown(
        secs, rules, analysis_p, documents, names, logs["conditional"], single=single_mode(state)))
    logs["unanswered"] = []
    sections = ptw._step("unanswered_out", sections, lambda secs: unanswered_out(secs, state, logs["unanswered"], names))
    if plan.get("obiezioni_norme"):
        sections = ptw._step("gated_as_support", sections, lambda secs: [
            (title, render_computed.gated_as_support(title, text, plan, documents)[0] or text) for title, text in secs])
    sections = ptw._step("repetition_guard", sections, lambda secs: repetition_guard.guard_sections(secs, "interactive")[0])
    mark("allowed")
    allowed = _allowed(state, analysis_p, rule_refs or refs, tool_rows, rendered, documents)
    allowed = list(allowed) + [r for r, _ in beyond or ()]      # v60k: named in the «non trattate» line, never argued
    sections = ptw._step("citation_check", sections, lambda secs: citation_check(secs, allowed, documents,
                                                                                logs["citation_check"]))
    logs["headless"] = []
    sections = ptw._step("headless", sections, lambda secs: headless_out(secs, logs["headless"]))
    if dg.feature_flags.enabled(dg.RUBRICA_TEXT_CHECK_FLAG):
        sections = ptw._step("rubrica_stamp", sections, lambda secs: _stamped(secs, analysis_p, rows + tool_rows,
                                                                              documents, case))
    else:
        logs["rubrica_stamp"] = [{"skipped": "RUBRICA_TEXT_CHECK off: no stamp without its text check"}]
    before = list(sections)
    # v59 (v58-p1: 52 c.p.'s sentences moved to «Altri profili»): a topic's matched articles -- a table's own -- stay too
    anchors = list(dict.fromkeys(_parse_label(a) for t in topics for a in [t.get("anchor") or ""]
                                 + list(t.get("matched") or []) if a))
    mark("review:unsupported_out")
    if records_on:              # v60g (e): the record keeps every planned article in §2, its statuses as they are
        logs["unsupported_out"] = [{"skipped": "record: every planned article is written"}]
    else:
        sections = _isolated("unsupported_out", lambda: unsupported_out(sections, rules, analysis_p, documents,
                                                                        logs["unsupported_out"], anchors), sections) or before
        answer_ledger.note("unsupported_out", before, sections)    # v60f: it may add «Altri profili»: noted, not _step
    at = next((i for i, (t, _) in enumerate(sections) if t == ANSWER_TITLES[4]), len(sections))
    if rendered:            # nothing computed: no procedural section (never a placeholder)
        sections = sections[:at] + [(ANSWER_TITLES[3], with_copy_mediation(rendered, analysis_p))] + sections[at:]
    mark("assemble")
    titles = objections(state, topics, refs)
    logs["norms"] = []
    if glossed is None:
        glossed = glossed_refs(state, topics, analysis_p, case, section_refs(plan, rows, refs), rows)
    sanctions = _isolated("sanctions", lambda: sanction_map(section_refs(plan, rows, refs), rows), {}) or {}
    if sanctions:
        _log("sanctions", {_label(k): _label(v) if v else None for k, v in sanctions.items()})
    sections = ptw._step("assemble", sections, lambda secs: [
        (t, assemble_objections(x, titles, logs["objections"]) if t == ANSWER_TITLES[2]
         else assemble_norms(x, rules, analysis_p, rows, logs["norms"], section_refs(plan, rows, refs),
                             _pool_rubriche(state), glossed, anchors, keep=records_on, sanctions=sanctions,
                             beyond=[r for r, _ in beyond or ()])
         if t == ANSWER_TITLES[1] else x) for t, x in secs])
    before = list(sections)
    sections = [(t, x) for t, x in sections if (x or "").strip()]      # an objections section with no reply: gone
    answer_ledger.note("empty_sections", before, sections)
    draft = _join(sections)
    mark("tidy_final")
    draft = answer_ledger.draft_step("tidy", draft, lambda d: text_tidy.tidy(d)[0])
    logs["final"] = []
    verdicts = record_verdicts(state) if records_on else None
    lines = record_lines(state, sanctions, {_label(_key(r)): t for r, t in beyond or ()}, cap) \
        if records_on else None                                                     # v60i (1); v60k: the cap's
    if records_on:
        from . import issue_records
        asked_now = open_questions(state)
        _log("norm_blocks", {"blocks": [_label(_key(r)) for r in glossed],
                             "by_question": {label: issue_records.asked(state["records"][label], asked_now)
                                             for label in (_label(_key(r)) for r in glossed)
                                             if label in (state.get("records") or {})
                                             and issue_records.asked(state["records"][label], asked_now)},
                             "lines": {label: list(v) for label, v in (lines or {}).items()
                                       if label in {_label(_key(r)) for r in section_refs(plan, rows, refs)}}})
    draft = answer_ledger.draft_step("answer_final", draft, lambda d: answer_final(d, logs["final"], verdicts, lines))
    mark("readback")
    logs["readback"] = {}                       # v60 (E): contradictions, facts in no source, the lint
    draft = answer_ledger.draft_step("readback", draft, lambda d: _read_back(
        d, state, analysis_p, rules, rows + tool_rows, rendered, numbers, logs["readback"], names))
    if records_on:              # v60g (e): the one check, last, against the record -- the only one that removes
        mark("record_check")
        ctx = check_context(state, rows + tool_rows, refs, glossed, allowed, documents, case, rules)
        ctx["requirement_review"] = review or {}        # v65: the writer review's verdicts on the threats' requirements
        if review:
            _log("requirement_review", {k: review.get(k) for k in ("ran", "failed", "flagged")})
        checked, logs["record_check"] = _isolated("record_check", lambda: record_check.check(
            answer_ledger.sections_of(draft), ctx, answer_ledger.current()), (None, {"error": "failed"})) \
            or (None, {"error": "failed"})
        if checked is not None:
            draft = answer_ledger.rejoin(draft, checked)
            draft = folded_norms(draft, verdicts, logs["final"], lines)
        _log("record_check", {k: v for k, v in logs["record_check"].items() if k != "rejected"}
             | {"rejected": len(logs["record_check"].get("rejected") or [])})
    _log("answer", {"topics": [t["title"] for t in topics], "planned": planned, "articles": [_label(r) for r in rule_refs],
                    "objections": len(titles), "rendered_chars": len(rendered),
                    **{k: v for k, v in logs.items()}}, (time.time() - t0) * 1000)
    return draft


# --- v59: the final pass, on the answer as the user reads it (after tidy, which can still empty a block) -------------

_NORM_HEADING_RE = re.compile(r"^\*\*Art\.\s+(\S+)\s+(.+?)(?:\s+—\s+.*?)?\*\*\s*$")
# v60d: a §2 gloss that declares its article inapplicable to the case («non si applica al caso», «non trova applicazione
# nella fattispecie», «la norma non è applicabile») -- outside quotations, not conditional, not about one comma, and no
# sentence of the gloss applying it
_NOT_APPLY_RE = re.compile(
    r"\bnon\s+(?:si\s+applica|(?:è|risulta|appare|sembra|sarebbe)\s+(?:direttamente\s+)?(?:applicabile|pertinente|"
    r"invocabile|rilevante)|trova\s+applicazione|viene\s+in\s+rilievo|può\s+(?:essere\s+)?(?:applicat\w+|invocat\w+))"
    r"|\b(?:è|risulta)\s+inapplicabile|\besula\s+dal(?:la)?\s+(?:caso|fattispecie|vicenda)"
    r"|^\W*(?:norma\s+)?non\s+applicabile\b", re.IGNORECASE)
_CASE_REF_RE = re.compile(r"\b(?:al|nel|alla|nella|ai|nei|per il|per la)\s+(?:presente\s+)?(?:caso|fattispecie|vicenda|"
                          r"fatti|specie)\b|\bqui\b|\bin concreto\b|\bin esame\b"
                          # v60i (6): «non si applica in questo caso», «nel caso di specie»
                          r"|\bin\s+(?:questo|quest['’]|tale|codesto)\s*(?:caso|fattispecie|vicenda|ipotesi)\b"
                          r"|\bnel\s+caso\s+(?:di\s+specie|concreto|in\s+esame)\b", re.IGNORECASE)
_NORM_SUBJECT_RE = re.compile(r"^\W*(?:(?:la|questa|tale)\s+(?:norma|disposizione|previsione)|(?:l['’]|quest['’]|"
                              r"tale\s+)\s*articolo|l['’]art\.\s*\d+|essa|non\s+si\s+applica|norma\s+non\s+"
                              r"applicabile|non\s+applicabile)\b", re.IGNORECASE)
# v60e: phrasings that declare it whatever their subject («non rileva (direttamente)», «non costituisce un problema»,
# «mantiene la sua efficacia», «non trova applicazione», «non è pertinente», «non si pone»)
# v60i (6): the PO's phrasings from the live answers -- «non è rilevante», «non è scaduto», «non costituisce una norma
# sostanziale», «è ancora in corso» (a term that bars nothing yet)
_NOT_APPLY_STRONG_RE = re.compile(
    r"\bnon\s+rileva(?:\s+direttamente)?\b|\bnon\s+costituisce\s+(?:un\s+|alcun\s+)?problema|\bmantiene\s+(?:la\s+sua\s+|"
    r"intatta\s+la\s+(?:sua\s+)?)?efficacia|\bnon\s+trova\s+applicazione|\bnon\s+(?:è|risulta|appare)\s+pertinente|"
    r"\bnon\s+si\s+pone\b"
    r"|\bnon\s+(?:è|risulta|appare|sembra)\s+(?:direttamente\s+)?rilevante|\bnon\s+(?:è|risulta)\s+(?:ancora\s+)?scadut[oa]\b"
    r"|\bnon\s+costituisce\s+(?:una\s+)?norma\s+sostanziale|\b(?:è|risulta)\s+ancora\s+in\s+corso\b", re.IGNORECASE)
_APPLIES_RE = re.compile(r"(?<!non )\b(?:si applica|è applicabile|trova applicazione|si applicano|sono applicabili)\b",
                         re.IGNORECASE)
_PARTIAL_RE = re.compile(r"\b(?:comma|co\.|ma|tuttavia|invece|bensì|salvo|se|qualora|ove|purché|nella misura)\b",
                         re.IGNORECASE)


_ABBREV_SAFE_SPLIT_RE = re.compile(r"(?<!\bn\.)(?<!\bnn\.)(?<!\bco\.)(?<!\bart\.)(?<!\bartt\.)(?<!\blett\.)(?<!\bss\.)"
                                   r"(?<!\bcfr\.)(?<=[.;!?])\s+", re.IGNORECASE)


def declares_inapplicable(gloss: str) -> bool:
    """v60d: the gloss says its article does not apply to the case (one sentence, _NOT_APPLY_RE with the case or the
    norm as its subject), and none of its sentences applies it."""
    plain = re.sub(r"«[^»]*»|\"[^\"]*\"", " ", gloss or "")
    # v60i (6): never split after an abbreviation («(comma 2, n. 2) non è rilevante» is one sentence about one comma)
    sentences = [x.strip() for x in _ABBREV_SAFE_SPLIT_RE.split(" ".join(plain.split())) if x.strip()]
    said = any((_NOT_APPLY_RE.search(x) and (_CASE_REF_RE.search(x) or _NORM_SUBJECT_RE.search(x))
                or _NOT_APPLY_STRONG_RE.search(x)) and not _PARTIAL_RE.search(x) for x in sentences)
    applied = any(_APPLIES_RE.search(x) and not _NOT_APPLY_RE.search(x) and not _NOT_APPLY_STRONG_RE.search(x)
                  for x in sentences)
    return said and not applied
_OTHER_NORMS_RE = re.compile(r"^" + re.escape(C.OTHER_NORMS_LINE.split("{", 1)[0]) + r"\s*(.*?)\.?\s*$")
_OTHER_ITEM_RE = re.compile(r"art\.\s*(\S+)\s+(.+?)\s*$")
_NOT_APPLICABLE_RE = re.compile(r"^" + re.escape(C.NOT_APPLICABLE_LINE.split("{", 1)[0]) + r"\s*(.*?)\.?\s*$")


_ITEM_RE = re.compile(r"^art\.\s*(\S+)\s+(.+?)(?:\s+\((.*)\))?\s*$")


def _line_items(text: str) -> List[Tuple[str, str, str]]:
    """v60i (1): the items of a closing line as (number, code, reason) -- split at the join outside «…» and (…), so a
    reason holding a comma stays one item. v60k: the last item's code given back the dot the line's own full stop took
    («c.c» -> «c.c.»)."""
    join = C.OTHER_NORMS_JOIN or ", "
    pieces, cur, depth, i = [], "", 0, 0
    while i < len(text or ""):
        ch = text[i]
        if ch in "(«":
            depth += 1
        elif ch in ")»":
            depth = max(0, depth - 1)
        if depth == 0 and text.startswith(join, i):
            pieces.append(cur)
            cur, i = "", i + len(join)
            continue
        cur += ch
        i += 1
    pieces.append(cur)
    out = []
    for piece in (x.strip() for x in pieces if x.strip()):
        m = _ITEM_RE.match(piece)
        if not m:
            out.append(("", piece, ""))
            continue
        code = m.group(2).strip()
        if re.fullmatch(r"(?:[a-z]{1,4}\.\s?)+[a-z]{1,4}", code):          # an abbreviation cut at its last dot
            code += "."
        out.append((m.group(1), code, m.group(3) or ""))
    return out


def norms_final(text: str, log: Optional[List[Dict[str, Any]]] = None,
                verdicts: Optional[Dict[str, str]] = None,
                lines: Optional[Dict[str, Tuple[str, str]]] = None) -> str:
    """§2 as read: an article heading followed by nothing (v58-h5 625, 52, 628-bis, 53; v58-p1 52, 53; v58-l3 1117,
    1118 -- tidy and the checks after assembly can empty a block) is no block; it is named once in the closing line
    (OTHER_NORMS_LINE) with those already there. verdicts (v60g P1: {"N code": the record's verdict}): «non
    applicabile» is the record's, never the gloss' -- no gloss is read for it (declares_inapplicable) and none goes; a bare
    block of a «non applicabile» article is named in NOT_APPLICABLE_LINE. lines (v60i 1: {"N code": (line, reason)},
    record_lines -- the articles with no block due): such an article with no paragraph left is one item of its line,
    its reason with it (a paragraph on it is the check's to remove first); every item of the record's lines carries its
    reason."""
    from . import issue_records
    lines = lines or {}
    rows = (text or "").split("\n")
    out: List[str] = []
    untreated: Dict[str, Tuple[str, str, str]] = {}
    inapplicable: Dict[str, Tuple[str, str, str]] = {}

    def label_of(number: str, code: str) -> str:
        return f"{number} {_code_label(code)}" if number else code

    def add(target, number, code, reason=""):
        key = label_of(number, code)
        reason = reason or (target.get(key) or ("", "", ""))[2] or (lines.get(key) or ("", ""))[1]
        target[key] = (number, code, reason)
    i = 0
    while i < len(rows):
        line = rows[i]
        m = _OTHER_NORMS_RE.match(line.strip())
        if m:
            for number, code, reason in _line_items(m.group(1)):
                add(untreated, number, code, reason)
            i += 1
            continue
        m = _NOT_APPLICABLE_RE.match(line.strip())
        if m:
            for number, code, reason in _line_items(m.group(1)):
                add(inapplicable, number, code, reason)
            i += 1
            continue
        h = _NORM_HEADING_RE.match(line.strip())
        if not h:
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(rows) and not _NORM_HEADING_RE.match(rows[j].strip()) and not _OTHER_NORMS_RE.match(rows[j].strip()) \
                and not _NOT_APPLICABLE_RE.match(rows[j].strip()):
            j += 1
        body_ij = "\n".join(rows[i + 1:j]).strip()
        number, code = h.group(1), h.group(2).strip()
        label = f"{number} {_code_label(code)}"
        if verdicts is not None:            # v60g: the record decides; a block with its gloss stays as written
            prose = any(x.strip() and not x.lstrip().startswith("- ") for x in rows[i + 1:j])
            due = lines.get(label)
            if due and not prose:
                # v60i (1): no block due (the verdict not «applicabile», or «da provare» with no sentence of the case
                # for it): one item of its line, with its reason
                add(inapplicable if due[0] == issue_records.LINE_NOT_APPLICABLE else untreated, number, code, due[1])
                if log is not None:
                    log.append({"one_line": label, "line": due[0], "reason": due[1]})
            elif verdicts.get(label) == issue_records.NOT_APPLICABLE and not prose:
                # v60h (5): a «non applicabile» article is one item of the line, never a block (its status lines go
                # with it; a paragraph on it is the check's to remove: record_check norma_non_applicabile)
                add(inapplicable, number, code)
                if log is not None:
                    log.append({"not_applicable": label, "by": "record"})
            elif body_ij:
                out += rows[i:j]
            elif verdicts.get(label) == issue_records.NOT_APPLICABLE:
                add(inapplicable, number, code)
                if log is not None:
                    log.append({"not_applicable": label, "by": "record"})
            else:
                add(untreated, number, code, C.LINE_REASON_NOT_WRITTEN if lines else "")
                if log is not None:
                    log.append({"bare": label})
            i = j
            continue
        if body_ij and declares_inapplicable(body_ij):      # v60d: one item of NOT_APPLICABLE_LINE, not a block
            add(inapplicable, number, code)
            if log is not None:
                log.append({"not_applicable": f"{number} {code}", "gloss": " ".join(body_ij.split())[:300]})
        elif body_ij:
            out += rows[i:j]
        else:
            add(untreated, number, code)
            if log is not None:
                log.append({"bare": f"{number} {code}"})
        i = j

    def item(number, code, reason, plain):
        if not number:
            return code
        if reason:
            return C.fill(C.NORM_ITEM_REASON, number=number, code=code, reason=reason) or f"art. {number} {code}"
        return C.fill(plain, number=number, code=code) or f"art. {number}"
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")
    for key in [k for k in untreated if k in inapplicable]:
        untreated.pop(key)
    closings = []
    if inapplicable:
        closings.append(C.fill(C.NOT_APPLICABLE_LINE, articles=C.OTHER_NORMS_JOIN.join(
            item(n, c, r, C.NOT_APPLICABLE_ITEM) for n, c, r in inapplicable.values()).rstrip(".")))
    if untreated:
        closings.append(C.fill(C.OTHER_NORMS_LINE, articles=C.OTHER_NORMS_JOIN.join(
            item(n, c, r, C.OTHER_NORMS_ITEM) for n, c, r in untreated.values()).rstrip(".")))
    closing = "\n\n".join(c for c in closings if c)
    if not closing:
        return body
    return f"{body}\n\n{closing}" if body else closing


_LEADING_CUT_RE = re.compile(r"^[ \t]+(?=\S)")
_BULLET_TAIL_RE = re.compile(r"^-\s*([,;:)\]].*)$")
_LABEL_BULLET_RE = re.compile(r"^\s*[-•*]\s+(?:\[\d{1,2}\]\s*)?(?:\*\*)?artt?\.\s*\d+(?:-[a-z]+)?(?:\s+[\w.]+){0,5}(?:\*\*)?\.?"
                              r"(?:\s+—\s+«[^»]*»?.*)?$", re.IGNORECASE)
_FINITE_VERB_RE = re.compile(
    r"\b(?:è|e'|sono|ha|hanno|può|possono|deve|devono|va|vanno|sta|fa|dà|era|erano|fu|sarà|saranno|sarebbe|sarebbero|"
    r"viola|violano|include|includono|presenta|presentano|integrano|integrino|indica|indicano|contesta|sostiene|"
    r"rileva|evidenzia|mostra|determina|implica|produce|ricorre|accerta|attesta|vieta|obbliga|autorizza|precisa|"
    r"chiarisce|ritiene|osserva|afferma|nega|limita|esclude|aggrava|attenua|condiziona|"
    r"risulta|risultano|sussiste|sussistono|richiede|richiedono|prevede|prevedono|dispone|consente|esclude|comporta|"
    r"applica|applicano|rientra|rientrano|costituisce|costituiscono|configura|spetta|impone|attribuisce|stabilisce|"
    r"deriva|dipende|manca|mancano|occorre|serve|basta|emerge|emergono|appare|appaiono|resta|restano|rimane|integra|"
    r"punisce|tutela|regola|disciplina|estende|riguarda|permette|presuppone|esige|giustifica|legittima|opera|"
    r"trova|trovano|risponde|rispondono|incide|grava|consiste|vale|valgono|segue|conferma|confermano|dimostra|"
    r"dimostrano|prova|provano|qualifica|chiede|chiedono|ottiene|nega|esclud\w+|\w+(?:ano|ono|ava|eva|iva|avano|evano|"
    r"rebbe|rebbero|erà|irà|ato|ata|ati|ate|ito|ita|iti|ite|uto|uta|uti|ute|ndo))\b", re.IGNORECASE)


def _drop_first_sentence(text: str) -> str:
    """text without its first sentence (a head cut at a removed citation: «(relativo all'uso dell'arma) costituisce …»)."""
    m = re.search(r"[.!?](?:[»”\"])?(?=\s+[A-ZÀ-Ü«(\[\-]|\s*$)", text)
    return text[m.end():].lstrip() if m else ""


def _fragment_start(text: str) -> bool:
    return _headless(text) or text.startswith("(")


def _orphans_out(text: str, log: List[Dict[str, Any]]) -> str:
    """v59 (v58-h5 §1 « (relativo all'uso dell'arma)…», v58-h7 §1 « La responsabilità di Caio…», §3 «(art. 321 c.p.\n-),
    non è sufficiente»): a line cut where a sentence head went -- its indent gone, a headless first sentence dropped; a
    bullet's tail on its own line («-), …») joined back to its bullet."""
    out: List[str] = []
    for line in (text or "").split("\n"):
        tail = _BULLET_TAIL_RE.match(line)
        if tail and out and out[-1].strip():
            out[-1] = out[-1].rstrip() + tail.group(1)
            log.append({"joined": tail.group(1)[:80]})
            continue
        if (not out or not out[-1].strip()) and re.match(r"^[—–]\s+(?=[A-ZÀ-Ü«])", line):
            line = re.sub(r"^[—–]\s+", "", line)                  # a paragraph opening on the dash of a cut head
            log.append({"dash": line[:80]})
        cut = _LEADING_CUT_RE.match(line)
        if cut and not re.match(r"^[ \t]+(?:[-*•]|\d+[.)])\s", line):
            line = line[cut.end():]
            line = re.sub(r"^[—–]\s+(?=[A-ZÀ-Ü«])", "", line)     # «— I contraenti possono …»: the head's dash only
            if _fragment_start(line):
                log.append({"headless": line[:120]})
                line = _drop_first_sentence(line)
                if not line.strip():
                    continue
        elif line and (not out or not out[-1].strip()) and _headless(line) and not re.match(r"^[-•*]\s+\S", line):
            log.append({"headless": line[:120]})
            line = _drop_first_sentence(line)
            if not line.strip():
                continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


_OPENER_RE = (r"(?:Questi|Questo|Questa|Queste|Tale|Tali|Il|Lo|La|Le|Gli|I|In|Per|Inoltre|Pertanto|Quindi|Ciò|Non|"
              r"Ne|Nel|Nella|Dal|Dalla|Ai|Al|Alla)\b")


def _markers_once(text: str, log: List[Dict[str, Any]]) -> str:
    """v59 (v57-h3 §5: «Se le opere risultano esistenti alla separazione,» twice, once before «Questi fatti»): in a
    paragraph, a «(da verificare: …)» or a copy's condition («Se …, », CONDITIONS) said once; a marker inside a sentence
    goes to its end."""
    prefixes = [c.strip() for c in C.CONDITIONS.values() if c.strip()]
    out = []
    for paragraph in re.split(r"(\n[ \t]*\n)", text or ""):
        seen: set = set()

        def once(m):
            key = m.group(0).strip().lower()
            if key in seen:
                log.append({"repeated": m.group(0).strip()[:80]})
                return ""
            seen.add(key)
            return m.group(0)
        paragraph = re.sub(r"\s*\(da verificare:[^)]*\)", once, paragraph)
        for prefix in prefixes:
            hits = list(re.finditer(re.escape(prefix) + r"\s*", paragraph))
            for k, m in reversed(list(enumerate(hits))):
                follows = paragraph[m.end():m.end() + 1]
                glued = re.match(_OPENER_RE, paragraph[m.end():])         # «…, Questi fatti»: a sentence's own start
                if k > 0 or glued:
                    rest = paragraph[m.end():]
                    if k > 0 and not follows.isupper():
                        rest = rest[:1].upper() + rest[1:]
                    paragraph = paragraph[:m.start()] + rest
                    log.append({"repeated": prefix[:80]})

        moved = []
        for m in re.finditer(r"\s*\(da verificare:[^)]*\)", paragraph):
            after = paragraph[m.end():]
            if after.strip() and not re.match(r"^[»”\"]?\s*[.!?;]", after):
                moved.append(m)
        for m in reversed(moved):
            after = paragraph[m.end():]
            stop = re.search(r"[.!?](?=\s|$)", after)
            if not stop:
                continue
            mark = m.group(0)
            paragraph = paragraph[:m.start()] + after[:stop.start()] + mark + after[stop.start():]
            log.append({"moved": mark.strip()[:80]})
        out.append(paragraph)
    return "".join(out)


def _scaffold_bullets_out(text: str, glosses: bool, log: List[Dict[str, Any]]) -> str:
    """v59 (v57-p1 §3, v55 «- [3] art. 1492 c.c.»): a bullet only an article's label; in «Altri profili» and the
    objections, a one-line gloss with no verb."""
    out = []
    for line in (text or "").split("\n"):
        m = re.match(r"^\s*[-•*]\s+(.*)$", line)
        plain = re.sub(r"«[^»]*»|\([^)]*\)", " ", m.group(1)) if m else ""
        if m and (_LABEL_BULLET_RE.match(line) or glosses and not _FINITE_VERB_RE.search(plain)
                  and not re.search(r"\bnon\s+(?:si\s+|lo\s+|la\s+|ne\s+|vi\s+|ci\s+)?[a-zà-ù]{2,}|\w+isc(?:e|ono)\b", plain)):
            log.append({"bullet": line.strip()[:120]})
            continue
        out.append(line)
    return "\n".join(out)


def answer_final(draft: str, log: Optional[List[Dict[str, Any]]] = None,
                 verdicts: Optional[Dict[str, str]] = None, lines: Optional[Dict[str, Tuple[str, str]]] = None) -> str:
    """v59: the last pass on the answer before its closing offer -- §2's bare headings into the closing line
    (norms_final); in every written section the cut lines (_orphans_out), a marker or a condition said once
    (_markers_once), a label-only bullet or, in «Altri profili» and
    the objections, a verbless one (_scaffold_bullets_out). The procedural section is the code's and stays as rendered.
    A section left with no sentence goes."""
    log = log if log is not None else []
    titles = list(ANSWER_TITLES) + [OTHER_PROFILES_TITLE]
    marks = [m for m in re.finditer(r"(?m)^\*\*(\d+)\.\s+([^*\n]+)\*\*\s*$", draft or "")
             if m.group(2).strip() in titles]
    if not marks:
        return draft
    head = draft[:marks[0].start()]
    sections = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(draft)
        sections.append((m.group(2).strip(), draft[m.end():end].strip("\n")))
    present = [t for t, _ in sections]
    out = []
    for title, text in sections:
        if title != ANSWER_TITLES[3]:
            text = _orphans_out(text, log)
            text = _markers_once(text, log)        # v60f (P9): _references_fixed gone, the writer names real sections
            text = _scaffold_bullets_out(text, title in (OTHER_PROFILES_TITLE, ANSWER_TITLES[2]), log)
        if title == ANSWER_TITLES[1]:
            text = norms_final(text, log, verdicts, lines)
        if title == OTHER_PROFILES_TITLE and not re.search(r"(?m)^\s*[-•*]\s+\S", text):
            log.append({"section_out": title})
            continue                # the intro alone, every item gone: no section
        if re.search(r"[A-Za-zÀ-ü]{3}", text):
            out.append((title, text.strip("\n")))
    return head + _join(out)


def with_copy_mediation(rendered: str, analysis: Dict[str, Any]) -> str:
    """The rendered procedural section with its mediation paragraph in the copy's words (MEDIATION), when mediation is a
    condition of the action."""
    from . import render_computed
    if not render_computed.mediation_of(analysis).get("required") or not C.MEDIATION \
            or "**" + render_computed.NEGOTIATION_TITLE + "**" in (rendered or ""):     # v60e: negotiation instead
        return rendered
    return re.sub(r"(\*\*Mediazione\*\*\n\n)[^\n]+", lambda m: m.group(1) + C.MEDIATION, rendered, count=1)


def _documents() -> List[Dict[str, Any]]:
    from .doc_lookup import _fetch_doc_names
    from .main import NEO4J_DATABASE, driver
    return _fetch_doc_names(driver, NEO4J_DATABASE)


def _stamped(sections, analysis, rows, documents, case) -> List[Tuple[str, str]]:
    """The rubrica stamp (dg._check_qualifications) with its text check (RUBRICA_TEXT_CHECK: the 1061 fix), over the
    written sections at once."""
    import neo4j
    from . import defensive_generation as dg
    from .main import NEO4J_DATABASE, driver
    titles = [t for t, _ in sections]
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        draft = dg._check_qualifications(_join(sections), analysis, rows, session, documents, case, one_stem=True)
    return _split_draft(draft, titles) or sections


# --- the turn -------------------------------------------------------------------------------------------------------

# v60 (journal 19:12:19): what the user's own words already answer -- the client («Sei l'avvocato di Tizio») and the
# question they ask (the angle)
# 79.19.40.12 (D): a company's form after its name belongs to it («Alfa S.r.l.», never «Alfa S»)
_FORM = r"(?i:s\.\s?r\.\s?l\.?|s\.\s?p\.\s?a\.?|s\.\s?n\.\s?c\.?|s\.\s?a\.\s?s\.?|srl\b|spa\b|snc\b|sas\b)"
_NAME = r"([A-ZÀ-Ü][\w'’-]+(?:\s+(?!" + _FORM + r")[A-ZÀ-Ü][\w'’-]+)?(?:\s+" + _FORM + r")?)"
# v60d: a courtesy title or a «la società» before the name is not the name
_TITLE = r"(?i:(?:il\s+|la\s+|lo\s+|l['’]\s*)?(?:sig\.(?:ra)?\s*|signor[ae]?\s+|sig\.na\s*|dott\.(?:ssa)?\s*|" \
         r"dottor(?:essa)?\s+|ing\.\s*|avv\.\s*|prof\.(?:ssa)?\s*|societ[àa]\s+|ditta\s+|impresa\s+|(?:il|la)\s+))?"
_CLIENT_STATED_RE = re.compile(
    r"\b(?i:sei|sono|siamo|in qualit[àa] di|come|quale|nelle vesti di|assunte le vesti di)\s+(?i:l['’]\s*|il\s+|la\s+)?"
    r"(?i:avvocat[oa]|difensore|legale|consulente)\s+(?i:di|del|della|dello|dei|delle)\s+" + _TITLE + _NAME
    + r"|\b(?i:assisti|difendi|rappresenti|tuteli)\s+" + _TITLE + _NAME
    # v60d: the first person -- «Assisto X», «difendo X», «rappresento X», «seguo X», «il mio cliente è X»
    + r"|\b(?i:assisto|assistiamo|difendo|difendiamo|rappresento|rappresentiamo|tutelo|seguo|patrocino|agisco per(?: conto di)?)"
      r"\s+" + _TITLE + _NAME
    + r"|\b(?i:(?:il|la)\s+mi[oa]\s+(?:cliente|assistit[oa])|(?:il|la)\s+nostr[oa]\s+(?:cliente|assistit[oa]))"
      r"\s*(?i:è|e'|si chiama|:)?\s*" + _TITLE + _NAME
    # 79.19.40.12 (D): the defence asked for -- «Redigi la difesa della società Alfa S.r.l.», «difendere la società X»
    + r"|\b(?i:redig\w*|scriv\w*|prepar\w*|predispo\w*|impost\w*|cur[ao]|curare|elabor\w*|assum\w*)\s+"
      r"(?i:la\s+|una\s+)?(?i:difesa)\s+(?:(?i:di|del|della|dello|dei|delle)\s+|(?i:dell['’])\s*)" + _TITLE + _NAME
    + r"|\b(?i:difendere)\s+" + _TITLE + _NAME
    # 79.19.40.15 (item 4): whose defence or whose lawyer the opinion is for, in any rito -- «parere per la difesa di
    # X», «in favore della difesa di X», «nell'interesse di X», «assunta la difesa di X», «l'avvocato di X, rediga …»
    + r"|\b(?i:per\s+la|in\s+favore\s+della|a\s+favore\s+della|nell['’]interesse\s+della|assunt[oa]\s+la|"
      r"assunt[oa]|assumendo\s+la)\s+(?i:difesa)\s+(?:(?i:di|del|della|dello|dei|delle)\s+|(?i:dell['’])\s*)"
    + _TITLE + _NAME
    + r"|\b(?i:parere|difesa)\s+(?:(?i:\w+)\s+){0,2}?(?i:nell['’]interesse|in\s+favore|a\s+favore|per\s+conto)\s+"
      r"(?:(?i:di|del|della|dello|dei|delle)\s+|(?i:dell['’])\s*)" + _TITLE + _NAME
    + r"|(?:^|[.;:]\s+)(?i:l['’]\s*|il\s+|la\s+)(?i:avvocat[oa]|difensore|legale)\s+(?i:di|del|della|dello)\s+"
    + _TITLE + _NAME + r"(?=\s*,?\s+(?i:redig|predispong|prepar[ai]|scriv[ai]|formul[ai]|elabor[ai]|"
      r"esprim[ai]))")        # the opinion's drafting verbs only: «il legale di Tizio chiede …» is the other side
# v60d: the client by the role the case gives it («difendo l'imputato», «assisto la persona offesa», «il mio cliente è
# il convenuto»): the party whose role holds the word
_ROLE_WORDS = (r"imputat[oa]|indagat[oa]|persona offesa|vittima|querelante|denunciante|attore|attrice|convenut[oa]|"
               r"ricorrente|resistente|appellante|appellat[oa]|locatore|locatrice|conduttore|conduttrice|venditore|"
               r"venditrice|acquirente|committente|appaltatore|datore di lavoro|lavorator[ea]|creditore|debitore|"
               r"erede|eredi|danneggiat[oa]|danneggiante|proprietari[oa]|condomin[oa]|amministratore|"
               # v60i (8): the roles a case names its parties by
               r"inquilin[oa]|affittuari[oa]|comproprietari[oa]|societ[àa]|aziend[ae]|ditt[ae]|impres[ae]|"
               r"vicin[oa]|consumator[ea]|fornitore|professionista|dipendente|compratore|compratrice|comodatari[oa]|"
               r"comodante|usufruttuari[oa]|mutuatari[oa]|legittimari[oa]|paziente|struttura|banca|"
               r"assicurazione|compagnia|condominio|comune|ente")
_ROLE_WORDS_LATE = _ROLE_WORDS          # 79.19.40.36 (3d): read by _READER_LAWYER_RE
# v60i (8): the lawyer of a role -- «sono l'avvocato dell'inquilino», «come legale del proprietario» -- or, at the start
# of the message (a reply to «Chi assisti?»), «l'avvocato dell'inquilino» alone; inside a narrative («il legale del
# proprietario ha scritto») it is the other side's lawyer, never the client
_LAWYER_OF = (r"(?:il\s+|la\s+|l['’]\s*)?(?:legale|avvocat[oa]|difensore)\s+(?:del(?:la|lo|l['’])?|dei|degli|delle|di)")
_CLIENT_ROLE_RE = re.compile(
    r"(?:\b(?:assisto|assistiamo|difendo|difendiamo|rappresento|rappresentiamo|tutelo|seguo|patrocino|"
    r"(?:il|la)\s+mi[oa]\s+(?:cliente|assistit[oa])\s+(?:è|e'))"
    r"|\b(?:sono|sei|siamo|come|quale|in\s+qualit[àa]\s+di|nelle\s+vesti\s+di|assunte\s+le\s+vesti\s+di)\s+" + _LAWYER_OF
    + r")\s*(?:il|lo|la|l['’]|i|gli|le|un|una|uno|un['’])?\s*(" + _ROLE_WORDS + r")\b",
    re.IGNORECASE)
# v79 (C5): «Assisto un/una/il/la/l' <noun>» -- any noun in lower case, the client named by what it is
_CLIENT_NOUN_RE = re.compile(r"\b(?i:assisto|assistiamo|difendo|difendiamo|rappresento|rappresentiamo)\s+"
                             r"(?i:un|una|uno|il|lo|la|l['’]|un['’])\s*([a-zà-ù][a-zà-ù]{2,})\b")
_CLIENT_ROLE_BARE_RE = re.compile(r"^\W*" + _LAWYER_OF + r"\s*(?:il|lo|la|l['’]|i|gli|le)?\s*(" + _ROLE_WORDS
                                  + r")\b(?=\s*(?:[.,;:!?]|$))", re.IGNORECASE)
# v60i (8): a role word and the words that name the same party in the facts (its name or its role)
_ROLE_SYNONYMS = (
    (r"inquilin|conduttor|conduttric|affittuari|locatari", r"inquilin|conduttor|conduttric|affittuari|locatari"),
    (r"locator|locatric", r"locator|locatric"),
    (r"proprietari|comproprietari", r"proprietari"),
    (r"societ|aziend|ditt|impres", r"societ|aziend|ditt[ae]\b|impres|\bs\.?\s?r\.?\s?l\b|\bs\.?\s?p\.?\s?a\b|"
                                   r"\bs\.?\s?n\.?\s?c\b|\bs\.?\s?a\.?\s?s\b|\bsrl\b|\bspa\b"),
    (r"datore", r"datore|datrice|aziend|societ|ditt[ae]\b|impres"),
    (r"lavorator|dipendent", r"lavorator|dipendent|operai"),
    (r"acquirent|comprator|compratric", r"acquirent|comprator|compratric|consumator"),
    (r"venditor|venditric", r"venditor|venditric|alienant"),
)


def role_party(role: str, parties: Sequence[Dict[str, Any]], exclude: Sequence[str] = ()) -> str:
    """v60i (8): the one party a role word names -- its name or its role holds the word or a synonym of it
    (_ROLE_SYNONYMS: «l'inquilino» is the conduttore, «la società» the S.r.l.); "" when none or several."""
    low = _low(role)
    words = next((names for pattern, names in _ROLE_SYNONYMS if re.match(pattern, low)), re.escape(low[:6]))
    hits = [p["name"] for p in parties or [] if isinstance(p, dict) and p.get("name") and p["name"] not in exclude
            and re.search(words, f"{_low(p['name'])} | {_low(p.get('role'))}")]
    return hits[0] if len(set(hits)) == 1 else ""
_QUESTION_RE = re.compile(r"[^.?!\n]*\?")


# 79.19.40.36 (3d): the request tells the reader whose lawyer or defender they are -- a lawyer's noun (avvocato,
# difensore, legale, patrocinatore, procuratore legale) with «di fiducia» optional, then the party (a role word and/or a
# name: «dell'indagato Beta Bianchi», «della società Alfa S.r.l.») or «incaricato / nominato da» the party; told to the
# reader by a lead before it in the same sentence (READER_LEAD: «sei», «fai», «agisci come», «in qualità di», «nel
# ruolo di», «vesti i panni del», «immedesimati nel», «immagina di essere», «ti chiedo di essere» …); or «Rappresenta X»
# opening a sentence. In a narrative with no lead («il legale di Tizio ha scritto») it is the other side's lawyer.
_LAWYER_NOUN = r"(?:avvocat[oa]|difensor[ea]|legale(?!\s+rappresentant)|patrocinatore|procuratore\s+legale)"
_READER_LEAD = re.compile(
    r"\b(?:sei|sarai|sono|siamo|essere|fai|fare|agisci|agire|interpreta(?:re)?|ricopri(?:re)?|svolgi|svolgere|assumi|"
    r"assumere|immedesimati|immedesimarti|immagina|vesti|vestire|veste|vesti|qualit[àa]|ruolo|panni|come|quale|"
    r"nominat[oa]|incaricat[oa])\b", re.IGNORECASE)
_READER_LAWYER_RE = re.compile(
    r"(?i:\b(?:l['’]\s*|il\s+|la\s+|lo\s+|un\s+|una\s+|uno\s+|nel\s+|nella\s+|del\s+|della\s+|dell['’]\s*)?)"
    r"(?i:" + _LAWYER_NOUN + r")(?i:\s+di\s+fiducia)?\s+"
    r"(?:(?i:incaricat[oa]|nominat[oa]|scelt[oa])\s+(?i:da|dal|dalla|dallo|dall['’])\s*|"
    r"(?i:di|del|della|dello|dei|degli|delle)\s+|(?i:dell['’])\s*)"
    r"(?:(?P<role>(?i:" + _ROLE_WORDS_LATE + r"))\b\s*)?(?:" + _TITLE + r"(?P<name>[A-ZÀ-Ü][\w'’-]+(?:\s+(?!" + _FORM
    + r")[A-ZÀ-Ü][\w'’-]+)?(?:\s+" + _FORM + r")?))?")
_REPRESENT_RE = re.compile(r"(?:^|[.;:!?\n]\s*)(?i:rappresenta|difendi|assisti|agisci\s+per\s+conto\s+di|"
                           r"agisci\s+nell['’]interesse\s+di)\s+" + _TITLE + _NAME)


def reader_lawyer_of(text: str) -> Dict[str, str]:
    """79.19.40.36 (3d): {"name", "role" (the role word), "phrase"} of the party the request tells the reader to act
    as the lawyer or defender of; {} when it says none."""
    for m in _READER_LAWYER_RE.finditer(text or ""):
        if not (m.group("name") or m.group("role")):
            continue
        start = max((text or "").rfind(x, 0, m.start()) for x in ".;!?\n") + 1
        before = (text or "")[start:m.start()]
        leads = [x.group(0).lower() for x in _READER_LEAD.finditer(before[-60:])]
        if not leads:
            continue
        if set(leads) <= {"come", "quale"} and re.match(r"(?i:l['’]|il\s|la\s|lo\s)", m.group(0)):
            continue            # «come il legale di Tizio ha sostenuto»: a comparison, not the reader's role
        return {"name": (m.group("name") or "").strip(), "role": (m.group("role") or "").lower(),
                "phrase": " ".join((before[-40:] + m.group(0)).split())}
    m = _REPRESENT_RE.search(text or "")
    if m:
        return {"name": m.group(1).strip(), "role": "", "phrase": " ".join(m.group(0).split())}
    return {}


def stated(text: str) -> Dict[str, str]:
    """{"client": the name the user says they assist, "client_role": the role word when they name it by its role,
    "angle": the last question the text asks, "date": a relative date resolved (fact_signals.relative_date)} (each ""
    if none). 79.19.40.36 (3d): with none of the forms below, whose lawyer the request tells the reader to be
    (reader_lawyer_of)."""
    from . import fact_signals
    m = _CLIENT_STATED_RE.search(text or "")
    client = next((g for g in m.groups() if g), "") if m else ""
    role = ""
    reader = reader_lawyer_of(text or "")
    if not client and reader.get("name"):
        client = reader["name"]
    elif not client and reader.get("role"):
        role = reader["role"]
    told = reader.get("phrase", "") if reader.get("name") and client and \
        (_low(reader["name"]) in _low(client) or _low(client) in _low(reader["name"])) else ""
    if not client and not role:
        r = _CLIENT_ROLE_RE.search(text or "") or _CLIENT_ROLE_BARE_RE.search((text or "").strip()) \
            or _CLIENT_NOUN_RE.search(text or "")
        role = r.group(1).lower() if r else ""
    questions = [" ".join(q.split()) for q in _QUESTION_RE.findall(text or "") if len(q.split()) >= 3]
    angle = re.sub(r"^(?:e|ma|quindi|dunque|allora)\s+", "", questions[-1], flags=re.IGNORECASE) if questions else ""
    return {"client": client, "client_role": role, "angle": angle[:1].upper() + angle[1:] if angle else "",
            "date": fact_signals.relative_date(text or ""), **({"told": told} if told else {})}


_DECEASED_RE = re.compile(r"defunt|decedut|de cuius|\bmort[oa]\b|scompars[oa]\b|venut[oa] a mancare|ereditand",
                          re.IGNORECASE)


def deceased(facts: Dict[str, Any], case: str = "") -> List[str]:
    """v60d: the parties who died -- by their role («de cuius», «defunto», «deceduto») or by the case's words about them
    («la morte di X», «X è deceduto», «il defunto X»). Never a party to advise, never a client option."""
    out = []
    low = _low(case)
    for p in facts.get("parties") or []:
        if not isinstance(p, dict) or not str(p.get("name") or "").strip():
            continue
        name = str(p["name"]).strip()
        if _DECEASED_RE.search(str(p.get("role") or "")):
            out.append(name)
            continue
        n = re.escape(_low(name))
        if low and re.search(rf"(?:morte|decesso|scomparsa|defunt[oa]|de cuius|eredità|successione)\s+(?:del(?:la|lo)?\s+|di\s+)?"
                             rf"(?:sig\.(?:ra)?\s+|signor[ae]?\s+)?{n}\b|\b{n}\b[^.;]{{0,40}}?\b(?:è|era|sono)\s+"
                             rf"(?:mort[oa]|decedut[oa]|venut[oa] a mancare|scompars[oa])", low):
            out.append(name)
    return list(dict.fromkeys(out))


_RELATION_RE = re.compile(r"\b(?:figli[oae]?|coniug[ei]|moglie|marito|convivent[ei]|compagn[oa] di vita|unione civile|"
                          r"genitor[ei]|padre|madre|fratell[oi]|sorell[ae]|nipot[ei]|nonn[oi]|vedov[oa]|suocer[oa]|"
                          r"cognat[oa]|ered[ei]|legittimari[oa]|figliastr[oa])\b", re.IGNORECASE)


def relationships(case: str, top: int = 8) -> List[str]:
    """v60d: the case's sentences that state a relationship between persons (figli, coniuge, convivente ...), as the
    case writes them: facts the writer is given, never deduced."""
    out = []
    for sentence in re.split(r"(?<=[.;!?])\s+|\n+", case or ""):
        sentence = " ".join(sentence.split())
        if 8 <= len(sentence) <= 400 and _RELATION_RE.search(sentence) and sentence not in out:
            out.append(sentence)
    return out[:top]


RELATIONSHIPS_TITLE = "RAPPORTI TRA LE PERSONE (come il caso li dice)"
RELATIONSHIPS_RULE = ("Sono fatti del caso: tienine conto per le parti, la legittimazione e le pretese; non aggiungerne "
                      "altri. Chi è deceduto non è una parte e non è la parte assistita.")


def apply_stated(state: Dict[str, Any], said: Dict[str, str], renumber: Sequence[List[int]] = ()) -> None:
    """The client the user named is the client (no «Chi assisti» question); the question they asked is the angle: the
    topics it matches listed first and chosen ("procedi" takes them), every topic still listed."""
    name = said.get("client") or ""
    if not name and said.get("client_role"):        # v60d: by its role; v60i (8): its name or role, or a synonym
        facts0 = _facts(_restored_analysis(state["analysis"]))
        dead = set(deceased(facts0, case_text(state)))
        name = role_party(said["client_role"], facts0.get("parties") or [], list(dead))
        _log("client_by_role", {"role": said["client_role"], "party": name})
    if name:
        analysis = _restored_analysis(state["analysis"])
        facts = _facts(analysis)
        if facts:
            before = _derived(copy.deepcopy(facts), _areas(analysis))
            parties = facts.setdefault("parties", [])
            match = next((p for p in parties if p.get("name") and (_low(name) in _low(p["name"])
                                                                   or _low(p["name"]) in _low(name))), None)
            if match is None:
                match = {"name": name, "role": "", "age": ""}
                parties.append(match)
            _apply_answer(facts, {"kind": "party", "names": [match["name"]]}, match["name"])
            name = match["name"]
        analysis["parte_assistita"] = name
        state.setdefault("answered", {})["parte_assistita"] = name
        state["analysis"] = _jsonable(analysis)
        if facts:
            recompute(state, before)
        state["questions"] = [q for q in state.get("questions") or [] if q.get("id") != "parte_assistita"]
        _isolated("reside", lambda: reside(state, name, renumber))       # v60e: the client's side drives the topics
    angle = said.get("angle") or ""
    hits: List[int] = []
    if angle:
        state["angle"] = angle
        hits = _isolated("angle", lambda: match_angle(state, angle), []) or []
        topics = state.get("topics") or []
        if hits and _case_first_topics(topics):     # v60c: the angle orders last (topic_groups.order); procedi: immediate
            from . import topic_groups
            first = topics[hits[0] - 1]
            topic_groups.order(topics, angle=hits)
            state["angle_first"] = topics[0] is first
        elif hits:
            state["topics"] = [topics[i - 1] for i in hits] + [t for i, t in enumerate(topics, 1) if i not in hits]
            state["chosen"] = list(range(1, len(hits) + 1))
            state["angle_first"] = True
    _log("stated", {"client": name, "angle": angle, "angle_topics": hits})


def apply_intake_client(state: Dict[str, Any], said: Dict[str, str]) -> str:
    """v79.14.1 (item 1): the client the intake's rules read in the request (intake.client_rule: «il mio cliente X»,
    «assunte le vesti del legale di X», «il legale di X») and the user's words did not state (stated) -- the client
    over the extraction's, which may name the counterparty as the assisted party (apply_stated; logged role_decision).
    "" when nothing changes. v79.14.1: the fallback under the frame (CASE_FRAME) -- a client the verified frame binds is
    said's already (bound_said: nothing to do); a name the frame lists as controparte is never applied (logged
    frame_conflict «apply_intake_client», it loses)."""
    from . import case_frame, intake as intake_mod
    if said.get("client") or (state.get("answered") or {}).get("parte_assistita") or case_frame_client(state):
        return ""
    got = state.get("intake") or {}
    name = str((got.get("client") or {}).get("name") or "").strip()
    if not name or not name[:1].isupper() or name.lower() in ("il", "la", "lo") or name == intake_mod.UNKNOWN:
        return ""                   # a name, never a role word
    if any(case_frame.same_party(name, x) for x in case_frame.counterparty_names(case_frame.held(state))):
        case_frame.conflict(state, "cliente", "apply_intake_client", name, "")
        return ""

    analysis = _restored_analysis(state["analysis"]) if state.get("analysis") else {}
    before = _client_name(analysis) if analysis else ""
    if before and (_low(name) in _low(before) or _low(before) in _low(name)):
        return ""
    _log("role_decision", {"won": ROLE_FROM_INTAKE, "client_before": before, "client": name,
                           "why": "il cliente che la richiesta nomina (regole dell'intake), "
                                  "non quello dell'estrazione"})
    apply_stated(state, {"client": name, "client_role": "", "angle": "", "date": ""})
    return name


def take_intake(state: Dict[str, Any], intake: Optional[Dict[str, Any]], message: str, request: str = "") -> None:
    """v61: the request's intake in the state (state["intake"], every later stage reads it) -- the API's, else read here
    (intake.request_intake: the request the message when the case is an upload), its default role and rito filled from
    the analysis (intake.resolve). Logged. v73: state["intake_source"] -- «request» (read before the flow, as the API
    and the sims do), «flow» (read here: a caller that skipped it; the sims fail on it)."""
    from . import intake as intake_mod
    state["intake_source"] = "request" if intake is not None else "flow"
    if intake is None:
        intake = intake_mod.request_intake(request or message, message if request else "",
                                           refers_to_upload=bool(request))
    state["intake"] = intake_mod.resolve(intake, state.get("analysis") or {})
    _isolated("case_frame", lambda: hold_frame(state))        # v79.14.0 (CASE_FRAME): the frame, in the state
    _log("intake_state", {**intake_mod.log_view(state["intake"]), "source": state["intake_source"]})


def hold_frame(state: Dict[str, Any]) -> None:
    """v79.14.0 (CASE_FRAME): the intake's case frame kept in the state (state["case_frame"], once: the intake keeps
    only its outcome) -- the single source of its fields for every later step (case_frame.bound / defer); the first
    read's institution the frame's (frame_institution, when the analysis ran without it). Flag off: nothing."""
    from . import case_frame
    got = (state.get("intake") or {}).pop("case_frame", None) if isinstance(state.get("intake"), dict) else None
    from . import client_position       # 79.19.40.59 (part 1, CLIENT_POSITION): the position, read once, at intake
    if not case_frame.enabled() or not isinstance(got, dict):
        if client_position.enabled():
            _isolated("client_position", lambda: client_position.run(state))
        return
    state["case_frame"] = got
    case_frame.settle(state)            # v79.19.0 (item 2): state["frame"], the corrected frame, written once
    if client_position.enabled():       # before any reader of the frame's role
        _isolated("client_position", lambda: client_position.run(state))
    if isinstance(state.get("analysis"), dict):     # the extraction's «posizione»: the frame role's side
        pos = case_frame.position(state, state["analysis"].get("posizione"), "analysis.posizione")
        if pos is not None:
            state["analysis"]["posizione"] = pos
    framed = case_frame.bound(state, "istituto")
    if framed and isinstance(state.get("read"), dict) and not state["read"].get("frame_institution"):
        state["read"]["frame_institution"] = frame_institution(got)
    _log("case_frame_held", {"status": got.get("status"), "verified": got.get("verified"),
                             "fallback": got.get("fallback"), "prompt_hash": got.get("prompt_hash")})


def frame_institution(frame: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """v79.14.0: the frame's verified institution as the first read carries it (read["frame_institution"]): {testo,
    frase}; {} without one."""
    inst = ((frame or {}).get("frame") or {}).get("istituto") or {}
    return {"testo": str(inst.get("testo") or ""), "frase": str(inst.get("frase") or "")} if inst.get("testo") else {}


class _FramedRead:
    """v79.14.0: the first read's pending call, its result carrying the frame's institution (frame_institution) --
    every reader of the read's institutions (read_institutions: the first-read search, the family gate, module
    activation at both stages) takes the frame's first."""

    def __init__(self, pending: Any, institution: Dict[str, str]):
        self._pending, self._institution = pending, institution

    def result(self, *args, **kwargs):
        got = self._pending.result(*args, **kwargs)
        if isinstance(got, dict) and not got.get("frame_institution"):
            got["frame_institution"] = dict(self._institution)
        return got

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pending, name)


def request_said(state: Dict[str, Any], said: Dict[str, str]) -> Dict[str, str]:
    """79.19.40.38 (parts 4f, 6a; REQUEST_TYPES): the client the request's blueprint names (request_blueprint.read:
    «nell'interesse di X», «essendo il legale di X» …, X a party of the case; or the forms stated reads) is the
    request's own -- «told», so bound_said keeps it over the frame's; logged client_by_blueprint. Unchanged with the
    switch off, no blueprint client, or the same client stated."""
    from . import request_blueprint
    if not request_blueprint.enabled():
        return said
    bp = (state.get("intake") or {}).get("blueprint") or {}
    name = str(bp.get("client") or "")
    if not name or name == request_blueprint.UNKNOWN:
        return said
    if said.get("client") and (_low(name) in _low(said["client"]) or _low(said["client"]) in _low(name)):
        return said if said.get("told") else {**said, "told": str(bp.get("client_phrase") or name)}
    _log("client_by_blueprint", {"client": name, "stated": said.get("client") or "",
                                 "phrase": str(bp.get("client_phrase") or "")[:160]})
    return {**said, "client": name, "client_role": "", "told": str(bp.get("client_phrase") or name)}


def blueprint_client(state: Dict[str, Any]) -> str:
    """79.19.40.38 (part 6a): the blueprint's client ("" with the switch off or none)."""
    from . import request_blueprint
    if not request_blueprint.enabled():
        return ""
    name = str(((state.get("intake") or {}).get("blueprint") or {}).get("client") or "")
    return "" if name == request_blueprint.UNKNOWN else name


def bound_said(state: Dict[str, Any], said: Dict[str, str]) -> Dict[str, str]:
    """v79.14.0 (CASE_FRAME): the user's stated client (stated) bound to the frame's -- a different one is logged
    frame_conflict («interactive_flow.stated») and loses; unchanged with no frame client."""
    from . import case_frame
    framed = case_frame.bound(state, "cliente")
    if not framed:
        return said
    # 79.19.40.36 (3d): whose lawyer the request tells the reader to be is the client, by rule -- over the frame's
    if said.get("client") and said.get("told") and not case_frame.same_party(said["client"], framed):
        _log("client_by_request", {"client": said["client"], "frame": framed, "phrase": said["told"][:160]})
        return said
    case_frame.defer(state, "cliente", "interactive_flow.stated", said.get("client") or "")
    return {**said, "client": framed, "client_role": ""}


def entry_args(message: str, case: Optional[str] = None) -> Tuple[str, str]:
    """v73: (text, request) of the case-first flow as the API starts it (api._interactive_start): an upload's text the
    case and the message its request; without one, the message the case."""
    return (case, message) if case is not None else (message, "")


def request_case_first(message: str, lang: str = "it", upload: str = "", case_id: str = "",
                       refers_to_upload: bool = True, upload_role: str = "") -> Dict[str, Any]:
    """v73: one request as the API serves it, for the sims (scripts/diagnose_long.py --interactive-sim, scripts/
    nightly_sim.py): the intake first -- intake.request_intake, the API's function with the API's inputs (a new
    session: no history; an upload sent with the message: about it) --, then the case-first flow with it
    (single_shot), the case the upload when the intake reads it there (api: intake case_in «upload»), else the message.
    The result as single_shot's, with "intake" (its log view) and "api_route" (the route the API takes: a route other
    than case-first means the API would not have run this flow)."""
    from . import intake as intake_mod
    read = intake_mod.request_intake(message, upload or "", (), refers_to_upload=bool(upload) and refers_to_upload,
                                     upload_role=upload_role)
    case = upload if (upload or "").strip() and read.get("case_in") == "upload" else None
    text, request = entry_args(message, case)
    result = single_shot(text, lang, request, intake=read, case_id=case_id)
    result["intake"] = intake_mod.log_view(read)
    result["api_route"] = read.get("route")
    return result


def start(message: str, lang: str = "it", request: str = "", intake: Optional[Dict[str, Any]] = None
          ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """A narrative case: (reply, interaction, state) of round 1. v60: the client and the question the user's own words
    state (the request when the case is an upload, else the message) are consumed (apply_stated). v61: the intake kept
    in the state (take_intake)."""
    t0 = time.time()
    state = analyse_case(message, request, lang, **framed_args(intake))      # v79.14.0: with its frame
    _isolated("intake", lambda: take_intake(state, intake, message, request))
    said = bound_said(state, request_said(state, stated(request or message)))   # v79.14.0; 79.19.40.38 (4f, 6a)
    _isolated("stated", lambda: apply_stated(state, said))
    _isolated("intake_client", lambda: apply_intake_client(state, said))     # v79.14.1 (item 1)
    reply, field = round1(state)
    state["timings"]["round1_s"] = round(time.time() - t0, 1)
    field["seconds"] = state["timings"]["round1_s"]
    _log("round1", {"topics": len(state["topics"]), "questions": len(state["questions"]),
                    **{k: v for k, v in state["timings"].items() if v is not None}}, (time.time() - t0) * 1000)   # v60 (G)
    return reply, field, state


# --- v60k: single shot (CASE_FIRST_SINGLE_SHOT) ------------------------------------------------------------------------
# One message in, one complete parere out, the five sections: round 1 runs inside (first read, retrieval, grouping,
# records, demotion) and is never shown. The client from the message (stated, apply_stated), else assumed from the case
# (settle_client: SINGLE_SHOT_CLIENT, the parere's first line); its lines order the topics (reside). Every topic with
# graded rows is covered, the cap SINGLE_SHOT_ARTICLES. What the case does not state is «da verificare: il caso non dice
# …» where it counts; v60q: no «Punti da precisare» unless OPEN_POINTS_MAX says (open_points). A later message
# updates the parere from the cached analysis, the changed parts marked «(aggiornato)» (_single_update).

OTHER_PROFILES_MAX = 5          # v60r (2): the single-shot «Altri profili» lines, the best by score


# v68: the books an «Altri profili» article must share with a covered topic's (topic_step.CODE_BOOKS, and the c.p.c.'s:
# I disposizioni generali, II cognizione, III esecuzione, IV procedimenti speciali); a code with no ranges: the code
# v76: c.c. Libro IV by its Titoli (obbligazioni in generale, contratti in generale, singoli contratti, promesse
# unilaterali, titoli di credito, gestione di affari, indebito, arricchimento, fatti illeciti) -- a covered vendita
# never admits a gestione d'affari profile; the other Libri whole
PROFILE_BOOKS = {**CODE_BOOKS,
                 "c.c.": [(1, 455), (456, 809), (810, 1172), (1173, 1320), (1321, 1469), (1470, 1986), (1987, 1991),
                          (1992, 2027), (2028, 2032), (2033, 2040), (2041, 2042), (2043, 2059), (2060, 2642),
                          (2643, 2969)],
                 "c.p.c.": [(1, 162), (163, 473), (474, 632), (633, 840)]}


def profile_book(label: str) -> Tuple[str, Optional[int]]:
    """v68: (code, book number or None) of an article label."""
    number, code = _key(_parse_label(label))
    base = re.match(r"\d+", str(number))
    for i, (lo, hi) in enumerate(PROFILE_BOOKS.get(code, [])):
        if base and lo <= int(base.group(0)) <= hi:
            return code, i + 1
    return code, None


def single_profiles(state: Dict[str, Any], numbers: Sequence[int], analysis: Dict[str, Any]) -> List[str]:
    """v60r (2): the single-shot «Altri profili» -- one line per topic not covered, its articles those inside the
    Sezione / Capo it is named by (state["units"]: an article known to lie outside it leaves the line; its anchor, the
    first left), past the code-area gate (an article of a code outside the frame's area only when admitted: area_gate's
    log); a line left with none goes. Ordered by score (the best grade, then the graded rows) and cut at
    OTHER_PROFILES_MAX. Logged with what each check took out. v68: an article only in the code and book (Libro) of a
    covered topic's article (profile_book; a code with no book ranges: the code), or in the posture's table (its
    articles, its sanctions) -- never a Libro the answer does not touch («Mezzadria» in a contract case)."""
    units = state.get("units") or {}
    topics_all = state.get("topics") or []
    covered = {profile_book(_label(_key(r))) for i, t in enumerate(topics_all, 1) if i in numbers for r in _topic_refs(t)}
    if state.get("main_anchor"):
        covered.add(profile_book(str(state["main_anchor"])))
    entry = (state.get("posture") or {}).get("entry") or {}
    table = {str(x) for x in list(entry.get("articles") or []) + list(entry.get("sanctions") or [])}

    def in_book(label: str) -> bool:
        code, book = profile_book(label)
        return label in table or not covered or (code, book) in covered if book else \
            label in table or not covered or code in {c for c, _ in covered}
    gate = state.get("area_gate") or {}
    families = gate.get("families") if "families" in gate else frame_families(analysis)
    admitted = {x.get("article") for x in gate.get("admitted") or []}

    def in_area(label: str) -> bool:
        family = CODE_FAMILY.get(_key(_parse_label(label))[1])
        return not family or not families or family in families or label in admitted
    log: Dict[str, Any] = {"outside_unit": {}, "outside_area": {}, "outside_book": {}, "dropped": [], "reanchored": {}}
    items = []
    for i, t in enumerate(topics_all, 1):
        if i in numbers:
            continue
        arts = [_label(_key(r)) for r in _topic_refs(t)]
        unit = str(t.get("unit") or "") if t.get("source") in ("sezione", "capo") else ""
        inside = [a for a in arts if not unit or a not in units or unit in units[a]]
        if len(inside) < len(arts):
            log["outside_unit"][t.get("title") or str(i)] = [a for a in arts if a not in inside]
        kept = [a for a in inside if in_area(a)]
        if len(kept) < len(inside):
            log["outside_area"][t.get("title") or str(i)] = [a for a in inside if a not in kept]
        booked = [a for a in kept if in_book(a)]            # v68: the Libro of a covered topic, or the posture's table
        if len(booked) < len(kept):
            log["outside_book"][t.get("title") or str(i)] = [a for a in kept if a not in booked]
        kept = booked
        if not kept:
            log["dropped"].append(t.get("title") or str(i))
            continue
        if arts and kept[0] != arts[0]:
            log["reanchored"][t.get("title") or str(i)] = kept[0]
        items.append(((int(t.get("best_grade") or 0), int(t.get("graded") or 0)), i, t, kept))
    items.sort(key=lambda x: (-x[0][0], -x[0][1], x[1]))
    log["listed"] = [{"topic": t.get("title"), "score": list(score), "articles": kept}
                     for score, _, t, kept in items[:OTHER_PROFILES_MAX]]
    log["cut"] = [t.get("title") for _, _, t, _ in items[OTHER_PROFILES_MAX:]]
    _log("single_shot_profiles", log)
    lines = [C.fill(C.OTHER_PROFILE_LINE_TITLE, title=t["title"], articles=_articles_line({"articles": kept}))
             for _, _, t, kept in items[:OTHER_PROFILES_MAX]]
    return [x for x in lines if x]


# v60r (4): consecutive «(da verificare…)» markers -- the writer's, conditional_on_unknown's, the record check's -- one
_MARKER_RUN_RE = re.compile(r"(?:[ \t]*\(da verificare(?::[^()]*)?\)){2,}", re.IGNORECASE)
_MARKER_RE = re.compile(r"\(da verificare(?::\s*([^()]*))?\)", re.IGNORECASE)


# --- v65: the numbers of §1 and the conclusions against the store ------------------------------------------------------
NUMBER_TITLES = (ANSWER_TITLES[0], ANSWER_TITLES[4])
_UNIT_KEYS = {"gior": "giorni", "mes": "mesi", "ann": "anni"}
_EURO_RE = re.compile(r"(?:euro|€)\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?|(\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?\s*(?:euro|€)",
                      re.IGNORECASE)


def _unit(word: str) -> str:
    low = (word or "").lower()
    return next((v for k, v in _UNIT_KEYS.items() if low.startswith(k)), "")


def store_numbers(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """v65: {label: {"terms": [(qty, unit, subject)], "amounts": [euro]}} the store holds for the answer's articles
    (procedural_facts by code: the termini, the querela's term, the pena's euro amounts)."""
    from . import procedural_facts as pf
    out: Dict[str, Dict[str, Any]] = {}
    for code in pf.CODES:
        for number, facts in pf.by_number(rows, code).items():
            terms = [(int(t["qty"]), _unit(t.get("unit")), str(t.get("subject") or ""))
                     for t in procedural_facts_terms(facts) if str(t.get("qty")).isdigit()]
            ambiguous = sorted({_unit(t.get("unit")) for t in procedural_facts_terms(facts, ambiguous=True)})
            q = re.match(pf._QTY + r"\s+(giorni|mesi|anni)", str(facts.get("querela_termine") or ""), re.IGNORECASE)
            if q and pf._n(q.group(1)) is not None:
                terms.append((pf._n(q.group(1)), _unit(q.group(2)), "querela"))
            amounts = [int(x.replace(".", "")) for x in re.findall(r"euro\s*(\d{1,3}(?:\.\d{3})+|\d+)",
                                                                  str(facts.get("pena") or ""), re.IGNORECASE)]
            if terms or amounts or ambiguous:
                out[f"{number} {code}"] = {"terms": terms, "amounts": amounts, "ambiguous": ambiguous}
    return out


def procedural_facts_terms(facts: Dict[str, Any], ambiguous: bool = False) -> List[Dict[str, Any]]:
    """v66: the store's terms through its accessor -- the clear ones, or (ambiguous) the ones the law states twice."""
    from . import procedural_facts as pf
    return [t for t in pf.terms_of(facts) if bool(t.get("ambiguous")) == ambiguous]


def store_numbers_out(draft: str, store: Dict[str, Dict[str, Any]], documents, log: Optional[List[Dict[str, Any]]] = None
                      ) -> str:
    """v65: in §1 and the conclusions (NUMBER_TITLES), a sentence citing one article the store has numbers for: each
    term («trenta giorni») and each euro amount it states for it must be the store's -- a different one is rewritten
    to the store's number (the store's term of that unit whose subject the sentence names, else its only one of that
    unit; the amounts one for one when as many) and logged; an ambiguous one is logged, left."""
    from . import answer_ledger, citations, procedural_facts as pf
    from .plan_then_write import _sentence_spans
    if not store:
        return draft
    term_re = re.compile(r"\b" + pf._QTY + r"\s+(giorni|giorno|mesi|mese|anni|anno)\b", re.IGNORECASE)
    out = []
    for title, text in answer_ledger.sections_of(draft):
        if title not in NUMBER_TITLES or not (text or "").strip():
            out.append((title, text))
            continue
        edits: List[Tuple[int, int, str]] = []
        for s, e in _sentence_spans(text):
            sentence = text[s:e]
            labels = list(dict.fromkeys(citations.label(r) for r in citations.refs_in(sentence, documents)))
            mine = [x for x in labels if x in store]
            if len(mine) != 1:
                continue
            label, have = mine[0], store[mine[0]]
            low = sentence.lower()
            for m in term_re.finditer(sentence):
                said, unit = pf._n(m.group(1)), _unit(m.group(2))
                pool = [t for t in have["terms"] if t[1] == unit]
                if unit in (have.get("ambiguous") or ()):       # v66: the law gives two numbers -- never rewritten
                    if log is not None:
                        log.append({"section": title, "article": label, "said": m.group(0), "store": "ambiguo"})
                    continue
                if said is None or not pool or said in [t[0] for t in pool]:
                    continue
                named = [t for t in pool if t[2] and t[2] in low]
                target = named[0] if len(named) == 1 else pool[0] if len(pool) == 1 else None
                entry = {"section": title, "article": label, "said": m.group(0), "store": [f"{t[0]} {t[1]}" for t in pool]}
                if target:
                    entry["now"] = f"{target[0]} {target[1]}"
                    edits.append((s + m.start(), s + m.end(), entry["now"]))
                if log is not None:
                    log.append(entry)
            found = [(m, int((m.group(1) or m.group(2)).replace(".", ""))) for m in _EURO_RE.finditer(sentence)]
            wrong = [(m, v) for m, v in found if have["amounts"] and v not in have["amounts"]]
            if wrong:
                pairs = list(zip(found, have["amounts"])) if len(found) == len(have["amounts"]) else \
                    [(found[0], have["amounts"][0])] if len(found) == 1 == len(have["amounts"]) else []
                for (m, v), right in pairs:
                    if v != right:
                        g = 1 if m.group(1) else 2
                        edits.append((s + m.start(g), s + m.end(g), f"{right:,}".replace(",", ".")))
                if log is not None:
                    log.append({"section": title, "article": label, "said": [m.group(0) for m, _ in wrong],
                                "store": have["amounts"], **({"now": have["amounts"]} if pairs else {})})
        for a, b, new in sorted(edits, reverse=True):
            text = text[:a] + new + text[b:]
        out.append((title, text))
    return answer_ledger.rejoin(draft, out)


_BANNED_RE = re.compile(r"\b(?:non\s+verificabil[ei](?:\s+con\s+le\s+date\s+del\s+caso)?|NON\s+VERIFICABILE)\b",
                        re.IGNORECASE)


def banned_words_out(draft: str, log: Optional[List[str]] = None) -> str:
    """v65: «non verificabile» never in the answer, any section -- «da verificare» in its place, each one logged."""
    def one(m: "re.Match") -> str:
        if log is not None:
            log.append(m.group(0))
        return "da verificare"
    return _BANNED_RE.sub(one, draft or "")


_FRAGMENT_PARAGRAPH_RE = re.compile(r"^\s*[(a-zà-ù]")


def fragment_paragraphs(draft: str, log: Optional[List[str]] = None) -> str:
    """v64: the writer's sections (the procedural section and the code's lists aside) without a paragraph that starts
    with a parenthesis or a lowercase letter -- a fragment left by a removal or a marker («(lesione personale dolosa)
    o all'art. 590 …»); each dropped paragraph logged."""
    from . import answer_ledger
    titles = {ANSWER_TITLES[0], ANSWER_TITLES[1], ANSWER_TITLES[2], ANSWER_TITLES[4]}
    out = []
    for title, text in answer_ledger.sections_of(draft):
        if title not in titles or not (text or "").strip():
            out.append((title, text))
            continue
        lead, trail = text[:len(text) - len(text.lstrip("\n"))], text[len(text.rstrip("\n")):]
        paragraphs = re.split(r"\n[ \t]*\n", text.strip("\n"))
        kept = [p for p in paragraphs if not _FRAGMENT_PARAGRAPH_RE.match(p)]
        if len(kept) < len(paragraphs) and log is not None:
            log += [" ".join(p.split())[:200] for p in paragraphs if _FRAGMENT_PARAGRAPH_RE.match(p)]
        out.append((title, lead + "\n\n".join(kept) + trail if len(kept) < len(paragraphs) else text))
    return answer_ledger.rejoin(draft, out)


def merged_markers(text: str, log: Optional[List[str]] = None) -> str:
    """The text with each run of adjacent «(da verificare…)» markers as one, its contents deduplicated («; »)."""
    def one(m: "re.Match") -> str:
        items = list(dict.fromkeys(" ".join(x.split()) for x in _MARKER_RE.findall(m.group(0)) if x.strip()))
        lead = m.group(0)[:len(m.group(0)) - len(m.group(0).lstrip())]
        if log is not None:
            log.append(" ".join(m.group(0).split())[:200])
        return lead + (f"(da verificare: {'; '.join(items)})" if items else "(da verificare)")
    return _MARKER_RUN_RE.sub(one, text or "")


def covered_topics(state: Dict[str, Any]) -> List[int]:
    """The topics the single-shot answer covers. v60n: at most SINGLE_SHOT_TOPICS, those holding an article the user's
    text names, the main-line hypothesis or a row graded 3 (in that priority), in their order; none: the immediate
    answer's (default_choice). The rest, one line each under «Altri profili» (_write_answer). Logged. v60q: the
    criteria order every topic -- a named article, the main line, a row graded 3, then the topics meeting none, each
    group in the topics' order -- and the answer covers the first SINGLE_SHOT_TOPICS of that order, in that order: at
    least SINGLE_SHOT_TOPICS_MIN where as many exist (logged with the order)."""
    from . import defensive_generation as dg
    named = {_key(r) for r in dg._refs_in(case_text(state)) if len(r) == 2}
    why: Dict[int, List[str]] = {}
    for i, t in enumerate(state.get("topics") or [], 1):
        reasons = []
        if named & {_key(_parse_label(a)) for a in t.get("articles") or []}:
            reasons.append("articolo nominato")
        if any(h.get("line") == "principale" for h in t.get("hypotheses") or []):
            reasons.append("linea principale")
        if any(isinstance(g, int) and g >= 3 for g in (t.get("grades") or {}).values()):
            reasons.append("grado 3")
        if reasons:
            why[i] = reasons
    rank = ("articolo nominato", "linea principale", "grado 3")
    count = len(state.get("topics") or [])
    order = sorted(range(1, count + 1), key=lambda i: (min(rank.index(r) for r in why[i]) if i in why else len(rank), i))
    chosen = order[:SINGLE_SHOT_TOPICS] or default_choice(state)[:SINGLE_SHOT_TOPICS]
    floor = min(SINGLE_SHOT_TOPICS_MIN, count)
    _log("single_shot_topics", {"covered": chosen, "order": order,
                                "why": {str(i): why.get(i) or ["nessun criterio: per ordine"] for i in chosen},
                                "rest": [i for i in range(1, count + 1) if i not in chosen],
                                "beyond_cap": sorted(set(why) - set(chosen)),
                                "floor": {"min": floor, "ok": len([i for i in chosen if 0 < i <= count]) >= floor}})
    return chosen


FORM_ISTITUTI, FORM_ATTO = "istituti", "atto"      # 79.19.40.37 (REQUEST_TYPES): the recipe's forms the flow reads


def request_form(state: Dict[str, Any]) -> str:
    """79.19.40.37 (REQUEST_TYPES): the form the request's recipe gave (intake «form»: «istituti», «atto»), "" for the
    opinion as today -- and always "" with the switch off."""
    from . import act_drafting, request_blueprint
    if not request_blueprint.enabled():
        return ""
    form = str((state.get("intake") or {}).get("form") or "")
    if form == FORM_ATTO and not act_drafting.drafting_on():    # 79.19.40.41 (part 1): no act drafted -- the opinion
        return ""
    return form if form in (FORM_ISTITUTI, FORM_ATTO) else ""


def offers_act(state: Dict[str, Any]) -> bool:
    """79.19.40.39 (part 2f, REQUEST_TYPES): the request is a parere with also [atto] («la soluzione e l'atto più
    adeguato») -- the opinion closes with one line offering the act, and the act's brief is kept for the reply «sì»."""
    from . import act_drafting, request_blueprint
    if not request_blueprint.enabled() or state.get("request_form") == FORM_ATTO or not act_drafting.drafting_on():
        return False            # 79.19.40.41 (part 1): ACT_DRAFTING off -- the act named, never offered (names_act)
    bp = (state.get("intake") or {}).get("blueprint") or {}
    return bp.get("asked") == "parere" and "atto" in (bp.get("also") or [])


def names_act(state: Dict[str, Any]) -> bool:
    """79.19.40.41 (part 1, REQUEST_TYPES on, ACT_DRAFTING off): the opinion closes naming the act that fits
    (act_drafting.named_section) -- a request sorted «atto» answered with the opinion, or a parere with also [atto]."""
    from . import act_drafting, request_blueprint
    if not request_blueprint.enabled() or act_drafting.drafting_on():
        return False
    bp = (state.get("intake") or {}).get("blueprint") or {}
    return bp.get("asked") == "atto" or "atto" in (bp.get("also") or [])


def act_offer(state: Dict[str, Any], seconds: float = 0.0) -> Optional[Dict[str, Any]]:
    """79.19.40.39 (part 2f): {"line", "pending"} -- the opinion's closing line offering the act (naming it when the
    act table gives exactly one) and the pending question kept with the answer (act_drafting.STAGE_OFFER: the brief,
    the premise, the choice); None when the opinion offers none (offers_act) or its material was not kept."""
    if not offers_act(state) or "act_material" not in state:
        return None
    from . import act_drafting
    prep = act_drafting.prepared(state, seconds)
    prep.pop("state", None)
    if prep.get("not_drafted"):         # 79.19.40.40 (part 3d): a defence with no ground of its own -- no act offered
        _log("act_offer", {"acts": [], "named": False, "not_drafted": True})
        return None
    line = act_drafting.offer_line(prep.get("choice") or {})
    _log("act_offer", {"acts": [a.get("name") for a in (prep.get("choice") or {}).get("acts") or []],
                       "named": len((prep.get("choice") or {}).get("acts") or []) == 1})
    return {"line": line, "pending": act_drafting.pending_of(prep, act_drafting.STAGE_OFFER)}


@stage_meter.in_session
def single_shot(message: str, lang: str = "it", request: str = "", intake: Optional[Dict[str, Any]] = None,
                case_id: str = "") -> Dict[str, Any]:
    """v60k: the complete parere for a narrative case -- {"answer", "interaction", "state", "citations", "kind"}, as
    follow_up's. Round 1 internally (analyse_case), the client the message states (apply_stated) or the one the answer
    assumes, whose side orders the topics (prepare_side); every graded topic answered (write_answer); timed
    (single_shot_timings). v61: the intake kept in the state (take_intake), its requested blocks passed to the plan.
    79.19.40.48.1 (part 1): under a stage-meter session (stage_meter.in_session: every model call of the answer, for
    the «stage_calls» line)."""
    t0 = time.time()
    state = analyse_case(message, request, lang, **framed_args(intake))      # v79.14.0: with its frame
    progress_round1(state)      # v79.19.22: round 1's two counts as the progress' details (display only)
    state["mode"] = "single_shot"
    if case_id:                 # v71: the run's id, for the thesis log (logs/thesis_<case>.json)
        state["case_id"] = case_id
    _isolated("intake", lambda: take_intake(state, intake, message, request))
    form = request_form(state)          # 79.19.40.37 (REQUEST_TYPES): «istituti» / «atto» from the recipe, else ""
    if form or blueprint_client(state):     # 79.19.40.38 (part 6a): a client the blueprint knows is never asked
        if form:
            state["request_form"] = form
        state["questions"] = [q for q in state.get("questions") or [] if q.get("id") != "parte_assistita"]
    said = bound_said(state, request_said(state, stated(request or message)))   # v79.14.0; 79.19.40.38 (4f, 6a)
    _isolated("stated", lambda: apply_stated(state, said))
    _isolated("intake_client", lambda: apply_intake_client(state, said))     # v79.14.1 (item 1)
    if not (state.get("answered") or {}).get("parte_assistita") and form != FORM_ISTITUTI:
        _isolated("prepare_side", lambda: prepare_side(state))       # the assumed client's lines order the topics
    numbers = covered_topics(state)
    state["chosen"] = numbers
    t1 = time.time()
    state["state"] = FRAME_CONFIRMED
    text, citations = write_answer(state, numbers)
    from . import line_choice
    if line_choice.enabled() and line_choice.pending(state):   # 79.19.40.69: the lines offered, the answer paused
        return line_choice.offer_result(state, t0)
    return single_shot_done(state, text, citations, numbers, t0, t1)


def single_shot_done(state: Dict[str, Any], text: str, citations: List[Dict[str, Any]], numbers: Sequence[int],
                     t0: float, t1: float) -> Dict[str, Any]:
    """single_shot after write_answer (79.19.40.69: also after line_choice.resume) -- the act, the request line, the
    state answered, the timings, the interaction, the article citations."""
    if state.get("request_form") == FORM_ATTO and "act_material" in state:
        from . import act_drafting       # 79.19.40.37 (REQUEST_TYPES, step 3): the brief and the act chosen, no opinion
        return act_drafting.prepared(state, time.time() - t0, act_path=True)       # 79.19.40.52: the act asked
    offer = _isolated("act_offer", lambda: act_offer(state, time.time() - t0), None)      # 79.19.40.39 (part 2f)
    state.pop("act_material", None)
    if offer and text:
        text = f"{text.rstrip()}\n\n{offer['line']}"
    if text and names_act(state):       # 79.19.40.41 (part 1, ACT_DRAFTING off): the act named, not drafted
        from . import act_drafting
        named = _isolated("act_named", lambda: act_drafting.named_section(state, case_text(state)), "")
        if named:
            text = f"{text.rstrip()}\n\n{named}"
    from . import request_blueprint
    if text and request_blueprint.states_request_on():     # 79.19.40.49 (part 3): the request read, the first line
        stated_line = _isolated("request_line", lambda: request_blueprint.request_line(
            (state.get("intake") or {}).get("blueprint")), "")
        if stated_line:
            text = f"{stated_line}\n\n{text.lstrip()}"
    state["state"] = ANSWERED
    state["last_answer"], state["last_snapshot"] = text, _snapshot(state)
    touch(state, "single shot")
    if state.get("case_frame"):         # v79.14.0 (CASE_FRAME): the frame against the delivered answer
        _isolated("case_frame_audit", lambda: _log("case_frame_audit", frame_audit(state)))
    timings = single_shot_timings(state, t0, t1)
    _log("single_shot_funnel", single_shot_funnel(state, numbers))
    field = interaction(state, 3, ("deepen", "add_fact"))
    field["seconds"] = timings["total_s"]
    articles = _isolated("article_citations", lambda: article_citations(state, text), []) or []     # v60q
    from .. import version          # v77: the answer ends with «SunnitAI <version>» (state["last_answer"] without it)
    # v79.12.7 (item 8): the version is the response's metadata («version»); in the body only under FOOTER_IN_BODY
    out = {"answer": with_version(text), "interaction": field, "state": state, "citations": citations,
           "kind": "answer", "article_citations": articles, "version": version.current()}
    if state.get("opinion_text"):       # v79.19.9 (Part 2, OPINION_WRITER): both texts, the page beside the opinion
        out["opinion_text"], out["page_text"] = state["opinion_text"], state.get("page_text") or ""
    if offer and text:                  # 79.19.40.39 (part 2f): «sì» drafts the act from the kept brief
        out["act_pending"] = offer["pending"]
    return out


def footer_in_body() -> bool:
    """v79.12.7 (item 8): FOOTER_IN_BODY (default on: the live output unchanged) -- the case-first answer ends with
    «SunnitAI <version>»; off, the body carries no footer and the version is only the response's metadata («version»
    in the payload, ChatResponse.version), for the frontend to render outside the text."""
    from .feature_flags import enabled
    return enabled("FOOTER_IN_BODY", True)


def with_version(text: str) -> str:
    """v79.12.7 (item 8): the answer's body -- with exactly one footer under FOOTER_IN_BODY, else with none."""
    from .. import version
    return version.with_footer(text) if footer_in_body() else version.strip_footer(text or "").rstrip()


def article_citations(state: Dict[str, Any], text: str) -> List[Dict[str, Any]]:
    """v60q (single shot): the articles the parere cites, for the frontend to show on demand -- the body cites them as
    references and never quotes them. v60r (1): with the record's rows the body no longer prints (ledger_out). [{"id":
    "1062 c.c.", "number", "code", "rubrica", "commi": [{"n", "text"}] (none when its text was not read), "status" (its
    verdict, or its line: «non applicabile», «non trattata»), "reason", "in_body", "rows": [{"article", "comma",
    "requisite", "status", "supporting_sentence", "contradicting_sentence"}]}], in the order the parere first cites them,
    then the ones only the rows hold; an article with neither text nor rows is not listed. The record check reads the
    same texts server-side (check_context). Logged."""
    from . import article_text, citations, rule_quote
    rows = _restored_rows(state.get("rows")) + _restored_rows(state.get("tool_rows"))
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        if row.get("_article"):
            by_key.setdefault(_key(row["_article"]), row)
    documents = ref_documents(list(by_key), rows)
    ledger: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in state.get("ledger_rows") or []:
        ledger.setdefault(_key(_parse_label(r["article"])), []).append(r)
    order = list(dict.fromkeys([_key(r) for r in citations.refs_in(text or "", documents) if len(r) == 2] + list(ledger)))
    out = []
    for key in order:
        row = by_key.get(key)
        commi = rule_quote.row_commi(row) if row else []
        mine = ledger.get(key) or []
        if not commi and not mine:
            continue
        head = next((r for r in mine if r.get("requisite") is None and r.get("comma") is None), {})
        rubrica = rule_quote.clean_rubrica(str(article_text.heading(row.get("s")) or "")).rstrip(" .") if row else ""
        out.append({"id": _label(key), "number": key[0], "code": key[1], "rubrica": rubrica,
                    "commi": [{"n": k, "text": t} for k, t in commi], "status": head.get("status") or "",
                    "reason": head.get("reason") or "", "in_body": bool(head.get("in_body", True)),
                    "rows": [{k: r.get(k) for k in ("article", "comma", "requisite", "status", "supporting_sentence",
                                                    "contradicting_sentence")} for r in mine if r is not head]})
    _log("article_citations", {"articles": [a["id"] for a in out], "rows": sum(len(a["rows"]) for a in out),
                               "chars": sum(len(c["text"]) for a in out for c in a["commi"])})
    return out


def grading_counters(state: Dict[str, Any]) -> Dict[str, Any]:
    """v79.8 (C4): elements «provato» with no fatto certo among their supporting sentences (must be 0), the fragments
    dropped at decomposition per article, the d'ufficio conditions graded on half a condition (must be 0) and those
    the store had split and the code rejoined. v79.10.4 (D1): the terms graded by outcome and termine_excluded_inside
    (must be 0)."""
    from . import issue_records
    by_id = {s["id"]: s for s in state.get("sentences") or [] if s.get("id")}
    uncertain, fragments, half, rejoined = 0, {}, 0, 0
    for label, rec in (state.get("records") or {}).items():
        for r in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
            if r.get("status") == PROVATO and not any(issue_records.certain_fact(by_id[i], r.get("text") or "")
                                                      for i in r.get("supporting") or [] if i in by_id):
                uncertain += 1
        if rec.get("fragments"):
            fragments[label] = len(rec["fragments"])
        for c in rec.get("procedibilita") or []:
            half += issue_records.dangling(c.get("text") or "")
            rejoined += bool(c.get("rejoined"))
    out = {"uncertain_integrated": uncertain, "fragments_dropped": fragments, "conditions_half": half,
           "conditions_rejoined": rejoined}
    out.update(issue_records.polarity_counters(state.get("records") or {}, by_id))                  # v79.9 (A4)
    out.update(issue_records.termine_counters(state.get("records") or {}, by_id))                   # v79.10.4 (D1)
    out.update(issue_records.negated_counters(state.get("records") or {}, by_id))                   # v79.12.1
    out["fragments_in_tables"] = len(surviving_fragments(state))                                    # v79.9 (D2)
    out.update(element_counters(state))                                                            # v79.11 (6)
    return out


ELEMENT_PATHS = ("schema", "reviewed", "text")


def element_counters(state: Dict[str, Any]) -> Dict[str, Any]:
    """v79.11 (6): ELEMENT_SCHEMAS -- elements_per_article (the mean «requisito» elements of a decomposed record, one
    decimal; None with none), the same by path (schema / reviewed / text), element_paths {path: n} (every decomposition
    tried: state["element_paths"]), schema_rejected {why: n} (a schema there but not used: hash_mismatch, unusable:<check>,
    reviewed_stale, schema_empty), rules_selected {rule: n} (the schema elements' grading_rule). Neutral (None / {})
    with the flag off. v79.12.3: schema_vocabulary_mapped (the synonyms the checker mapped in the records' schemas:
    element_schemas.normalize, their summary's «mapped» actions) and schema_elements_dropped (the elements its checks
    dropped); schema_procedibilita_moved (the elements moved out of the offence into the procedibilità block:
    element_schemas.split_procedibilita) and procedibilita_from_schema (the records whose procedibilità took a key from
    the schema's block: procedural_facts.with_schema)."""
    from . import element_schemas
    out: Dict[str, Any] = {"elements_per_article": None, "elements_per_article_by_path": {}, "element_paths": {},
                           "schema_rejected": {}, "rules_selected": {}, "schema_vocabulary_mapped": 0,
                           "schema_elements_dropped": 0, "schema_procedibilita_moved": 0, "procedibilita_from_schema": 0}
    if not element_schemas.enabled():
        return out
    sizes: Dict[str, List[int]] = {}
    rules: Dict[str, int] = {}
    for rec in (state.get("records") or {}).values():
        for a in ((rec.get("schema") or {}) if isinstance(rec.get("schema"), dict) else {}).get("dropped") or []:
            if isinstance(a, dict) and a.get("action") in ("mapped", "dropped", "moved"):
                key = {"mapped": "schema_vocabulary_mapped", "dropped": "schema_elements_dropped",
                       "moved": "schema_procedibilita_moved"}[a["action"]]
                out[key] += 1
        out["procedibilita_from_schema"] += rec.get("procedibilita_source") in ("schema", "reviewed")
        reqs = [r for r in rec.get("requisites") or [] if r.get("kind") == "requisito"]
        for r in reqs:
            rule = (r.get("grading_rule") or {}).get("rule")
            if rule:
                rules[rule] = rules.get(rule, 0) + 1
        if not reqs:
            continue
        sizes.setdefault("", []).append(len(reqs))
        path = (rec.get("element_path") or {}).get("path")
        if path:
            sizes.setdefault(path, []).append(len(reqs))
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    paths: Dict[str, int] = {}
    rejected: Dict[str, int] = {}
    for p in (state.get("element_paths") or {}).values():
        paths[p.get("path") or "text"] = paths.get(p.get("path") or "text", 0) + 1
        why = str(p.get("why") or "")
        if p.get("path") == "text" and why not in ("", "no_schema", "off"):
            rejected[why] = rejected.get(why, 0) + 1
    out.update(elements_per_article=mean(sizes.get("", [])),
               elements_per_article_by_path={k: mean(sizes[k]) for k in ELEMENT_PATHS if sizes.get(k)},
               element_paths=paths, schema_rejected=rejected, rules_selected=rules)
    return out


def surviving_fragments(state: Dict[str, Any]) -> List[str]:
    """v79.9 (D2): every element still in a record (what §4's tables print) that is a fragment by rule_quote.fragment_why
    -- «<article>: <text> (<why>)»; must be none. v79.10.4 (D4): fragment_why's new kinds (a category, a confiscation
    or medicinal clause, a modal permission in its wider forms: rule_quote.fragment_kind), each with its kind."""
    from . import rule_quote
    out: List[str] = []
    for label, rec in (state.get("records") or {}).items():
        for r in rec.get("requisites") or []:
            if r.get("kind", "requisito") != "requisito":
                continue
            why = rule_quote.fragment_why(r.get("text") or "")
            if why:
                out.append(f"{label}: {str(r.get('text') or '')[:80]} ({why})")
    return out


def _lm_penal_keys() -> Tuple[str, ...]:
    """v79.12.7: lawyer_method.penal_counts' keys (PENAL_COUNT_KEYS)."""
    from .lawyer_method import PENAL_COUNT_KEYS
    return tuple(PENAL_COUNT_KEYS)


def case_counters(state: Dict[str, Any], total_s: Optional[float] = None) -> Dict[str, Any]:
    """v79.8: the counters each block adds -- in the timings line and the nightly. A: graded_articles (round 1's and the
    answer's grading), samples_used (thesis samples, every client), llm_calls (round 1, the first read, the answer),
    total_s; the grading funnel (retrieved / matter-gated / hits / capped / graded)."""
    t = state.get("timings") or {}
    num = lambda *keys: sum(int(t.get(k) or 0) for k in keys)
    by_client = state.get("thesis_counts_by_client") or {}
    samples = sum(int(c.get("samples") or 0) for c in by_client.values()) if by_client else \
        int((state.get("thesis_counts") or {}).get("samples") or 0)
    funnel = state.get("grade_funnel") or {}
    out: Dict[str, Any] = {"graded_articles": num("graded_round1", "graded_answer"), "samples_used": samples,
                           "llm_calls": num("round1_llm", "first_read_llm", "answer_llm"),
                           "total_s": total_s if total_s is not None else t.get("single_shot_s"),
                           "funnel": {k: (len(v) if isinstance(v, list) else v) for k, v in funnel.items()}}
    counts = list(by_client.values()) or [state.get("thesis_counts") or {}]
    out["unadmitted_candidates"] = sum(int(c.get("unadmitted") or 0) for c in counts)              # v79.8 (B4)
    out["main_outside_institution"] = sum(1 for c in counts if c.get("main_outside_institution"))
    # v79.10.1 (A1): v79.8.5's no_action_lines is gone (the no-action line is never a candidate): no_action_prose, set
    # where the method steps aside (block_counters); (A2) the matter articles refused outside the read's family; (A3)
    # the circumstances and «elemento escluso» fragments kept out of the main line
    for k in ("claims_refused_family", "main_demoted", "reductions_offered",     # v79.10.2 (B1): the reductions
              "promoted_by_pertinence",                                           # v79.12.1 (row 16)
              # v79.12.4 (items 1, 4, 5, 7: lawyer_method.item_counts)
              "victim_charge_civil", "main_fragment", "main_other_threat", "event_narrated_proven",
              "event_narrated_unproven", "event_narrated_causal", "defence_lines_40_43", "main_weak_defence",
              "claims_refused_expired", "claims_expired_minority", "claims_expired_sustainable") + \
            _lm_penal_keys():                                     # v79.12.7 (items 1, 3, 4, 5: penal_counts)
        out[k] = sum(int(c.get(k) or 0) for c in counts)
    # v79.10.2 (B1): the client read as resisting a demand (its role the defending one, never the claimant); the
    # answer's posture sets it (block_counters), else the intake's
    out["role_resisting"] = int(bool((state.get("intake") or {}).get("resisting")))
    out.update(role_counters(state.get("intake") or {}))                                           # v79.12.5 (item 6)
    for k in ("riqualificazione_out_of_code", "requalify_refused_code", "requalify_unnamed",       # v79.9 (A3)
              "candidates_out_of_family", "candidates_family_dropped",                             # v79.9 (C2)
              "requalify_event_mismatch", "requalify_refused_event"):                              # v79.10.3 (C2)
        out[k] = sum(int(c.get(k) or 0) for c in counts)
    # v79.10.3 (C3, review): the prose path's alternatives section printing one the event does not fit
    out["requalify_event_mismatch"] += int((state.get("block_counters") or {}).get("alternatives_event_mismatch") or 0)
    # (review, v79.12.7 item 6): the delivered text's written rito sentences the computation does not back
    blk = state.get("block_counters") or {}
    out["rites_computation_mismatch"] = int(out.get("rites_computation_mismatch") or 0) + int(
        blk.get("rites_prose_mismatch") or 0)
    out["rites_without_computation"] = int(out.get("rites_without_computation") or 0) + int(
        blk.get("rites_prose_uncomputed") or 0)
    fam = state.get("family_gate") or {}                                                            # v79.9 (C2)
    # v79.12.1: the modules active with the signal that switched each on -- the answer stage's (block_counters, set
    # below), else the retrieval's; code_articles_out_of_scope: the code articles of a Titolo / Capo outside the
    # case's institutions kept from grading (topic_groups.code_scope_gate)
    out["modules_active"] = dict(fam.get("modules_active") or {})
    out["code_articles_out_of_scope"] = len((state.get("code_scope") or {}).get("dropped") or [])
    # v79.12.5 (item 10): the general clauses and the stage table's procedure articles the gate kept by default
    out["code_articles_admitted_default"] = len((state.get("code_scope") or {}).get("admitted_default") or {})
    out["family_gate_dropped"] = len(fam.get("dropped") or [])
    # v79.12.5 (item 10): the counterparty professional (by a qualifier word anywhere in the case), and the consumer
    # code's sale block (128-135) kept out of a case that is no sale
    from . import lawyer_method as _lm
    out["counterparty_professional"] = int(bool(fam.get("professional")))
    out["counterparty_by_qualifier"] = int(bool(fam.get("qualifier")))
    out["consumer_sale_block_out"] = sum(1 for x in fam.get("dropped") or [] if x.get("why") == _lm.CONSUMER_SALE_ONLY)
    out["family_admitted_outside_codes"] = len(fam.get("admitted") or [])
    out["family_overrides"] = len(fam.get("overrides") or [])                                       # v79.10 (A5)
    shadow_run = fam.get("shadow_grading") or {}            # (review) the shadow grading's own cost, never the pipeline's
    out["family_shadow_llm"] = int(shadow_run.get("calls") or 0)
    out["family_shadow_s"] = float(shadow_run.get("s") or 0)
    if isinstance(out.get("total_s"), (int, float)) and out["family_shadow_s"]:
        out["total_s"] = round(max(0.0, out["total_s"] - out["family_shadow_s"]), 1)
    out["family_alarm"] = len(fam["alarm"]) if isinstance(fam.get("alarm"), list) else len(
        _family_alarm(fam.get("dropped_graded") or {}))
    # v79.19.1 (item 6a, GATES_DEMOTE): the articles each gate demoted instead of dropping (the retrieval's, the posture's)
    out["gate_demoted_by"] = {k: int(v) for k, v in (state.get("gate_demoted_by") or {}).items()}
    out["gate_demoted"] = sum(out["gate_demoted_by"].values())
    out.update(grading_counters(state))                                                             # v79.8 (C4)
    out["cap_anchors_kept"] = len(funnel.get("anchors_kept") or [])                                 # v79.10.4 (D2)
    out.update(shadow_counters(counts))                                                             # v79.11 (6)
    out["questions_extracted"] = len(asked_questions(state))                                        # v79.10.2 (B2)
    out.update(state.get("block_counters") or {})          # v79.8 D-E: their counters, set where they are computed
    if state.get("case_frame"):         # v79.14.0 (CASE_FRAME): the frame's counters on the delivered answer
        out.update({k: v for k, v in frame_audit(state).items() if k != "frame_audit"})
    return out


def frame_audit(state: Dict[str, Any]) -> Dict[str, Any]:
    """v79.14.0: case_frame.audit on the state ({} on a failure, logged)."""
    from . import case_frame
    try:
        return case_frame.audit(state)
    except Exception as exc:          # noqa: BLE001 -- a counter never fails the answer
        _log("case_frame_audit_failed", {"error": f"{type(exc).__name__}: {exc}"[:200]})
        return {}


def role_counters(got: Dict[str, Any]) -> Dict[str, int]:
    """v79.12.5 (item 6, row 54): role_threat_not_claim -- a named demanding party's «agire / citare in giudizio» read
    as its threat (the client resisting), never the client's claim; role_unknown_on_demand -- a payment demand in the
    text, no client named and no task deciding the side: the role left unknown (never the claimant by default). From
    the intake's why (the rule's) or resolve's (role_why)."""
    from . import intake
    said = " ".join([str((got.get("why") or {}).get("role") or ""), str(got.get("role_why") or "")])
    return {"role_threat_not_claim": int(intake.THREAT_WHY.split("»: ")[1] in said),
            "role_unknown_on_demand": int(intake.UNKNOWN_DEMAND_WHY in said
                                          and str(got.get("role") or "") in ("", intake.UNKNOWN))}


def asked_questions(state: Dict[str, Any]) -> List[str]:
    """v79.10.2 (B2): the request's questions as the answer reads them (the method's ctx["asked"]) -- the intake's,
    else the case's own (intake.questions: a sentence with «?», a request phrased as one, a task); [] on any failure."""
    try:
        from . import intake as intake_mod
        got = list((state.get("intake") or {}).get("questions") or [])
        return got or intake_mod.questions(case_text(state) if (state.get("text") or state.get("request")) else "")
    except Exception as exc:          # noqa: BLE001 -- a counter never fails the answer
        _log("asked_questions_failed", {"error": f"{type(exc).__name__}: {exc}"[:200]})
        return []


def _family_alarm(dropped_graded: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import family_gate
    return family_gate.alarm(dropped_graded)


def shadow_state(shadow: Dict[str, Any]) -> Dict[str, Any]:
    """v79.11 (6): lawyer_method.schema_shadow as the state keeps it for the nightly -- every key but the per-record
    items (current/schema maps, agree, false_exclusions [article, cat, why], extra, no_schema, recall), JSON-safe."""
    return _jsonable({k: v for k, v in (shadow or {}).items() if k != "items"})


def shadow_counters(counts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.11 (6): ELEMENT_SCHEMAS -- over the clients' selection counts: schema_shadow {agree, false_exclusions, extra,
    candidate_recall (the current admissions the schema admits too / the current admissions, on records with a schema;
    None with none)} and main_lines_by_rule {the main line's admitting rule: n}. Neutral with the flag off."""
    from . import element_schemas
    shadow: Dict[str, Any] = {"agree": 0, "false_exclusions": 0, "extra": 0, "candidate_recall": None}
    out: Dict[str, Any] = {"schema_shadow": shadow, "main_lines_by_rule": {}}
    if not element_schemas.enabled():
        return out
    hit = of = 0
    for c in counts:
        sh = c.get("schema_shadow") or {}
        for k in ("agree", "false_exclusions", "extra"):
            shadow[k] += int(sh.get(k) or 0)
        hit, of = hit + int(sh.get("recall_hit") or 0), of + int(sh.get("recall_of") or 0)
        if "main_admitted_by" in c:
            rule = str(c.get("main_admitted_by") or "")
            out["main_lines_by_rule"][rule] = out["main_lines_by_rule"].get(rule, 0) + 1
    shadow["candidate_recall"] = round(hit / of, 3) if of else None
    return out


def progress_round1(state: Dict[str, Any]) -> None:
    """v79.19.22: round 1's counts as the answer's progress details -- «N trovati» (the articles retrieved), «N valutati»
    (the articles graded); a stage the progress is already past is ignored there (progress.emit). Display only."""
    try:
        found = len(state.get("retrieved") or []) or len(state.get("rows") or [])
        graded = len(state.get("round1_graded") or {}) or sum(len(t.get("grades") or {}) for t in state.get("topics")
                                                             or [] if isinstance(t, dict))
        progress.emit("search", f"{found} trovati" if found else "")
        progress.emit("grading", f"{graded} valutati" if graded else "")
    except Exception:           # noqa: BLE001 -- the progress never fails an answer
        logger.debug("progress: round 1's counts not emitted", exc_info=True)


def single_shot_timings(state: Dict[str, Any], t0: float, t1: float) -> Dict[str, Any]:
    """[VERBOSE:interactive_single_shot_timings]: round 1's steps and stages, the answer's, the total against
    SINGLE_SHOT_TARGET_S."""
    timings = state.setdefault("timings", {})
    now = time.time()
    out = {"round1_s": round(t1 - t0, 1), "answer_s": round(now - t1, 1), "total_s": round(now - t0, 1),
           "target_s": SINGLE_SHOT_TARGET_S,
           "round1": {k: timings.get(k) for k in ("analysis_s", "retrieval_s", "first_read_s", "first_read_wait_s",
                                                  "grading_s", "topics_s", "records_s") if timings.get(k) is not None},
           "round1_stages": timings.get("round1_stages") or {},
           "answer": {k: v for k, v in timings.items() if k.startswith(("answer_", "records_link")) and
                      not isinstance(v, dict)},
           "answer_stages": timings.get("answer_stages") or {}}
    out["over_target"] = out["total_s"] > SINGLE_SHOT_TARGET_S
    out["counters"] = case_counters(state, out["total_s"])         # v79.8: every block's counter, one place
    timings["single_shot_s"] = out["total_s"]
    state["single_shot_timings"] = out
    _log("single_shot_timings", out)
    _isolated("stage_calls", lambda: stage_calls_log(now))      # 79.19.40.48.1 (part 1)
    return out


def stage_calls_log(now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """79.19.40.48.1 (part 1): the «stage_calls» line (uncut) -- the open session's calls per stage of each meter
    (stage_meter.summary); no session open (an answer not run by single_shot): no line, None."""
    from . import stage_meter
    got = stage_meter.session_calls(now)
    if got is not None:
        _log("stage_calls", got, bare=True)
    return got


def single_shot_funnel(state: Dict[str, Any], numbers: Sequence[int]) -> Dict[str, Any]:
    """The answer's funnel: topics listed and covered, the articles by their bucket, the open points asked."""
    from collections import Counter
    buckets = Counter((rec.get("answer") or {}).get("bucket") for rec in (state.get("records") or {}).values()
                      if rec.get("answer"))
    points = state.get("open_points") or {}
    return {"topics": len(state.get("topics") or []), "covered": list(numbers),
            "articles": {k: v for k, v in buckets.items() if k}, "open_points": len(points.get("points") or []),
            "asked": len(points.get("asked") or []), "dropped": len(points.get("dropped") or [])}


_TERM_CHANGE_RE = re.compile("^" + re.sub(r"\\\{\w+\\\}", ".+", re.escape(C.CHANGE_TERM)) + "$")
_RULE_CHANGE_RE = re.compile("^(?:" + "|".join(re.sub(r"\\\{\w+\\\}", ".+", re.escape(t))
                                               for t in (C.CHANGE_RULE_ON, C.CHANGE_RULE_OFF)) + ")$")


def open_points_max() -> int:
    """v60q: the «Punti da precisare» the single-shot answer asks -- OPEN_POINTS_MAX (the environment's, a number of 0 or
    more), default 0: no block."""
    try:
        return max(0, int(os.getenv(OPEN_POINTS_ENV) or OPEN_POINTS_MAX))
    except ValueError:
        return OPEN_POINTS_MAX


def open_points(state: Dict[str, Any], refs: Sequence[tuple]) -> Dict[str, Any]:
    """v60k: the facts the case does not state (each open question's: open_point_fact) and the ones asked in «Punti da
    precisare» -- at most open_points_max() (v60q: default 0, no block), each kept only when (a) its answer changes a term (its trial changes
    one: unlocks), a procedibilità verdict (it asks a d'ufficio condition of a planned offence) or an article's verdict
    (it asks a requisite of a planned article, or flips one or a rule), (b) it is specific to a named fact -- a generic
    rule question (generic_question) only when a computed term depends on it and the case states no date --, (c) no
    case sentence already answers it (asked_in_case). Specific before generic, then the most it changes. Logged
    (open_points | asked | dropped with the reason); in the state; {"points", "asked", "dropped", "block"}. v60l: a
    point is a fact a client can state -- a legal characterisation (qualification: the first read's, dropped when the
    questions were built, state["qualifications"], or any open question's) is never one, dropped "qualificazione"."""
    from . import fact_signals, issue_records
    labels = {issue_records._label(r) for r in refs}
    records = state.get("records") or {}
    by_q: Dict[str, set] = {}
    for label in labels:
        rec = records.get(label) or {}
        for r in rec.get("requisites") or []:
            if r.get("question") and r.get("status") == DA_PROVARE:
                by_q.setdefault(str(r["question"]), set()).add("esito")
        for c in rec.get("procedibilita") or []:
            if c.get("question") and c.get("status") == DA_PROVARE:
                by_q.setdefault(str(c["question"]), set()).add("procedibilità")
    sentences = fact_signals.case_sentences(case_text(state))
    dated = any(_VALUE_RE.search(x) or fact_signals.relative_date(x) for x in sentences)
    names = party_names_of(state)
    points, kept, dropped = [], [], []
    dropped += [{"point": " ".join(str(x).split())[:160], "reason": "qualificazione"}
                for x in state.get("qualifications") or [] if str(x).strip()]
    answered = set(state.get("answered") or {})
    dropped += [{"question": q["id"], "reason": "qualificazione"} for q in state.get("questions") or []
                if q.get("id") not in answered and q.get("id") != "parte_assistita" and qualification(q)]
    client = client_of(state)           # v60q: a party's state of mind -- argued, never a point
    dropped += [{"point": " ".join(str(x).split())[:160], "reason": "stato soggettivo"}
                for x in state.get("states_of_mind") or [] if str(x).strip()]
    dropped += [{"question": q["id"], "reason": "stato soggettivo"} for q in state.get("questions") or []
                if q.get("id") not in answered and q.get("id") != "parte_assistita" and not qualification(q)
                and state_of_mind(q, client, names)]
    for i, q in enumerate(open_points_list(state)):
        fact = open_point_fact(q, names)
        if fact:
            points.append({"question": q["id"], "point": C.fill(C.OPEN_POINT, fact=fact)})
        kinds = set(by_q.get(str(q.get("id"))) or ())
        unlocks = [str(u) for u in q.get("unlocks") or []]
        if any(_TERM_CHANGE_RE.match(u) for u in unlocks):
            kinds.add("termine")
        if any(u.startswith("requisito:") or _RULE_CHANGE_RE.match(u) for u in unlocks):
            kinds.add("esito")
        if not kinds:
            dropped.append({"question": q["id"], "reason": "la risposta non cambia termini, procedibilità né esiti"})
            continue
        said = asked_in_case(q, sentences, names)
        if said:
            dropped.append({"question": q["id"], "reason": f"nel caso: «{said[:120]}»"})
            continue
        generic = generic_question(q)
        if generic and "termine" not in kinds:
            dropped.append({"question": q["id"], "reason": "generica: nessun termine calcolato ne dipende"})
            continue
        if generic and dated:
            dropped.append({"question": q["id"], "reason": "generica: il caso indica una data"})
            continue
        kept.append((generic, -len(kinds), i, q, sorted(kinds)))
    kept.sort(key=lambda x: x[:3])
    most = open_points_max()            # v60q: default 0 -- no block; the points stay «da verificare» in the parere
    asked = kept[:most]
    beyond = f"oltre i {most} punti" if most else "nessun blocco (OPEN_POINTS_MAX 0): «da verificare» nel parere"
    dropped += [{"question": q["id"], "reason": beyond} for *_, q, _ in kept[most:]]
    items = [C.fill(C.OPEN_POINT_ITEM, n=n, question=q.get("text")) for n, (*_, q, _) in enumerate(asked, 1)]
    items = [x for x in items if x]
    block = f"**{C.OPEN_POINTS_TITLE}**\n\n" + "\n".join(items) if items else ""
    out = {"points": points, "asked": [{"question": q["id"], "changes": kinds} for *_, q, kinds in asked],
           "dropped": dropped, "block": block}
    state["open_points"] = {k: v for k, v in out.items() if k != "block"}
    _log("open_points", state["open_points"])
    return out


# v60k: §4's own wording of a fact the case does not state -- the computed terms' «DA VERIFICARE[, …]: il caso non
# indica …» and the procedure's «Data del fatto: non nota.» -- in the single-shot form (C.OPEN_POINT)
_TERM_UNKNOWN_RE = re.compile(r"\bda verificare(?:,[^:\n]*)?:\s*il caso non indica\b", re.IGNORECASE)
_DATE_UNKNOWN_RE = re.compile(r"\bData del fatto: non nota\.")


def open_points_wording(rendered: str) -> str:
    """The rendered procedural section with its open points as «da verificare: il caso non dice …»."""
    lead = C.OPEN_POINT.split("{fact}", 1)[0].rstrip()                 # «da verificare: il caso non dice»
    out = _TERM_UNKNOWN_RE.sub(lead, rendered or "")
    date = C.fill(C.OPEN_POINT, fact=C.OPEN_POINT_FACTS.get("data_fatto") or "la data del fatto")
    return _DATE_UNKNOWN_RE.sub((C.capital(date) + ".") if date else "Data del fatto: non nota.", out)


# 79.19.38 (C2): a computed line's open point -- «… — da verificare: il caso non dice <fact> (art. N).», «<label>:
# da verificare: il caso non dice <fact>.», «- Da verificare: il caso non dice <fact>. <what it decides> (art. N).»
_UNKNOWN_CLAUSE_RE = re.compile(r"^(?P<head>.*?)\s*(?:—|:)?\s*\bda verificare:\s*il caso non dice\s+(?P<fact>.+?)\s*$",
                                re.IGNORECASE)
_TRAILING_REF_RE = re.compile(r"\s*(\(artt?\.[^()]*\))\s*\.?\s*$")
UNKNOWN_ONCE = "Da verificare, il caso non dice: {facts}."


def unknown_once(rendered: str) -> Tuple[str, Dict[str, Any]]:
    """79.19.38 (C2): the computed section's «il caso non dice …» lines, when more than one, collapsed into one line
    listing each missing fact with the items it leaves open (UNKNOWN_ONCE: «<fact> — <item>, <item>; <fact> — …»), at
    the first one's place: a term's line keeps its term and article without the clause, a line that was only the
    clause goes. (the text, {"facts": [...], "lines": the lines changed or removed}); unchanged with one or none."""
    lines = (rendered or "").split("\n")
    hits = [i for i, line in enumerate(lines) if _UNKNOWN_CLAUSE_RE.match(line.strip())]
    if len(hits) < 2:
        return rendered, {}
    facts: Dict[str, Tuple[str, List[str]]] = {}
    out: List[str] = []
    first_at, bullet = None, ""
    for i, line in enumerate(lines):
        if i not in hits:
            out.append(line)
            continue
        m = _UNKNOWN_CLAUSE_RE.match(line.strip())
        head, fact = m.group("head").strip(), m.group("fact").strip().rstrip(".")
        if first_at is None:            # the collapsed line takes the first one's form (an item or a line)
            bullet = "- " if line.strip().startswith("-") else ""
        head = re.sub(r"^-\s*", "", head).strip()
        ref_m = _TRAILING_REF_RE.search(fact)
        ref = ref_m.group(1) if ref_m else ""
        fact = fact[:ref_m.start()].strip() if ref_m else fact
        item = ""
        if not head:                    # «Da verificare: il caso non dice <fact>. <what it decides> (art. N).»
            parts = re.split(r"\.\s+(?=[A-ZÀ-Ý])", fact, maxsplit=1)      # never at «dell'art. 2653 c.c. si …»
            fact, item = (parts[0], (parts[1][:1].lower() + parts[1][1:]).rstrip(".")) if len(parts) > 1 else (fact, "")
            item = f"{item} {ref}".strip() if item else ref
        else:
            label = head.split(":", 1)[0].strip() if ":" in head else head
            item = f"{label} {ref}".strip() if ref and ref not in label else label
        key = " ".join(fact.lower().split())
        facts.setdefault(key, (fact, []))
        if item and item not in facts[key][1]:
            facts[key][1].append(item)
        if ":" in head and head.split(":", 1)[1].strip():       # a term's line: its term and article, no clause
            out.append(f"- {head}" + (f" {ref}" if ref else "") + "." if line.strip().startswith("-") else
                       f"{head}" + (f" {ref}" if ref else "") + ".")
        if first_at is None:
            first_at = len(out)
    listed = "; ".join(f"{fact} — {', '.join(items)}" if items else fact for fact, items in facts.values())
    out.insert(first_at, bullet + C.capital(UNKNOWN_ONCE.format(facts=listed)))
    return "\n".join(out), {"facts": [f for f, _ in facts.values()], "lines": [lines[i].strip()[:200] for i in hits]}


def _snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """What an update compares: each record's verdict and each requisite's status and open question (an answered point
    changes its status line), each term's status and article."""
    analysis = _restored_analysis(state["analysis"]) if state.get("analysis") else {}
    return {"records": {label: [rec.get("verdict") or "", [[r.get("status"), r.get("question") or ""]
                                                           for r in rec.get("requisites") or []]]
                        for label, rec in (state.get("records") or {}).items()},
            "terms": {str(t.get("id")): [t.get("status") or "", str(t.get("ref") or "")]
                      for t in _signals(analysis).get("terms") or []}}


def changed_labels(before: Dict[str, Any], after: Dict[str, Any]) -> set:
    """The articles an update changed: a record's verdict or a requisite's status, a term's status (its article)."""
    out = {label for label, v in (after.get("records") or {}).items() if (before.get("records") or {}).get(label) != v}
    for tid, (status, ref) in (after.get("terms") or {}).items():
        if ((before.get("terms") or {}).get(tid) or [None])[0] != status:
            m = re.search(r"(\d+(?:-[a-z]+)?)\s+(.+)$", re.sub(r"^\s*artt?\.\s*", "", ref))
            if m:
                out.add(_label(_key((m.group(1), m.group(2).strip()))))
    return out


_SECTION_HEAD_RE = re.compile(r"^\*\*\d+\.\s+(.+?)\*\*\s*$")


def _bare(text: str) -> str:
    return " ".join(str(text or "").replace(C.UPDATED_MARK.strip(), " ").split()).strip()


def mark_updated(text: str, old: str, labels: set, words: str, log: Optional[Dict[str, Any]] = None) -> str:
    """v60k: the parts of an updated parere that changed, each marked «(aggiornato)» (C.UPDATED_MARK): a part is one the
    old parere does not hold (word for word) and that the update touches -- in «Profili processuali» (the code's) any
    new line; elsewhere a §2 block of a changed article (labels), a paragraph or line citing one, or holding two of the
    new facts' words. Section titles, the client line and «Punti da precisare» never."""
    if not old:
        return text
    from . import citations
    old_lines = {_bare(x) for x in old.split("\n") if x.strip()}
    old_paras = {_bare(x) for x in re.split(r"\n\s*\n", old) if x.strip()}
    new_words = _stems(words)
    section, article, n = "", "", 0

    def touched(chunk: str) -> bool:
        cited = {citations.label(r) for r in citations.refs_in(chunk)}
        return article in labels or bool(cited & labels) or len(_stems(chunk) & new_words) >= 2

    out = []
    for chunk in re.split(r"(\n\s*\n)", text):
        if not chunk.strip() or re.fullmatch(r"\n\s*\n", chunk):
            out.append(chunk)
            continue
        first = chunk.strip().split("\n")[0].strip()
        head = _SECTION_HEAD_RE.match(first)
        if head:
            section, article = head.group(1).strip(), ""
        elif first == f"**{C.OPEN_POINTS_TITLE}**":
            section, article = C.OPEN_POINTS_TITLE, ""
        if head or section == C.OPEN_POINTS_TITLE or not section:
            out.append(chunk)
            continue
        lines = chunk.split("\n")
        if any(x.lstrip().startswith(("- ", "**")) for x in lines):
            for j, line in enumerate(lines):
                h = _NORM_HEADING_RE.match(line.strip())
                if h:
                    article = f"{h.group(1)} {_code_label(h.group(2).strip())}"
                    if article in labels and _bare(chunk) not in old_paras:
                        lines[j], n = line.rstrip() + C.UPDATED_MARK, n + 1
                elif line.strip() and _bare(line) not in old_lines and (section == ANSWER_TITLES[3] or touched(line)):
                    lines[j], n = line.rstrip() + C.UPDATED_MARK, n + 1
            out.append("\n".join(lines))
        elif _bare(chunk) not in old_paras and (section == ANSWER_TITLES[3] or touched(chunk)):
            out.append(chunk.rstrip() + C.UPDATED_MARK + chunk[len(chunk.rstrip()):])
            n += 1
        else:
            out.append(chunk)
    if log is not None:
        log.update(marked=n, labels=sorted(labels))
    return "".join(out)


def _reply_words(parsed: Dict[str, Any], angle: str = "") -> str:
    """The words of what a reply adds: its answers, statements, corrections and angle."""
    def flat(value):
        if isinstance(value, dict):
            return " ".join(flat(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return " ".join(flat(v) for v in value)
        return str(value or "")
    return " ".join(flat(parsed.get(k)) for k in ("answers", "statements", "corrections")) + " " + (angle or "")


def _single_update(message: str, state: Dict[str, Any], parsed: Dict[str, Any], t0: float) -> Dict[str, Any]:
    """v60k: a message after a single-shot parere -- answers, a new fact, «approfondisci X», «e se…» (the reply
    interpreter's reading; a message it reads nothing in is an angle) -- the parere written again from the cached
    analysis, every topic it covered plus the ones the message names, the changed parts marked (mark_updated)."""
    from . import issue_records
    intents = parsed.get("intents") or []

    def out(answer, kind, citations=None):
        field = interaction(state, 3, ("deepen", "add_fact"))
        field["seconds"] = round(time.time() - t0, 1)
        state.setdefault("timings", {})[f"{kind}_s"] = field["seconds"]
        articles = (_isolated("article_citations", lambda: article_citations(state, answer), []) or []) \
            if kind == "regenerate" else []                                                         # v60q
        from .. import version      # v77: the parere written again ends with the footer, as single_shot's
        return {"answer": with_version(answer) if kind == "regenerate" else answer, "interaction": field,
                "state": state, "citations": citations or [], "kind": kind,
                **({"article_citations": articles} if articles else {}),
                **({"version": version.current()} if kind == "regenerate" else {})}     # v79.12.7 (item 8)
    gives = bool(parsed.get("answers") or parsed.get("corrections") or parsed.get("statements") or parsed.get("client"))
    if "domanda_flusso" in intents and len(intents) == 1 and not gives:
        touch(state, "flow question")
        return out(C.SINGLE_SHOT_HELP, "flow_help")
    if "documento" in intents and not gives:
        return {**out("", "document_request"), "document": True}
    before = state.get("last_snapshot") or _snapshot(state)
    if gives:
        apply_reply(state, parsed)
    angle = str(parsed.get("angle") or "")
    if not (gives or parsed.get("topics") or angle):
        angle = " ".join(message.split())[:300]           # «e se…», «approfondisci il possesso»: the angle
    hits = match_angle(state, angle) if angle else []
    if angle:
        state["angle"] = angle
    deepened = list(dict.fromkeys(list(parsed.get("topics") or []) + hits))
    numbers = list(dict.fromkeys(list(state.get("chosen") or covered_topics(state)) + deepened))
    numbers = [n for n in numbers if 0 < n <= len(state.get("topics") or [])]
    state["chosen"] = numbers
    state["state"] = FRAME_CONFIRMED
    text, citations = write_answer(state, numbers)
    state["state"] = ANSWERED
    after = _snapshot(state)
    labels = changed_labels(before, after) | {issue_records._label(r) for n in deepened
                                              for r in _topic_refs(state["topics"][n - 1])}
    log: Dict[str, Any] = {}
    text = mark_updated(text, state.get("last_answer") or "", labels, _reply_words(parsed, angle), log)
    state["last_answer"], state["last_snapshot"] = text, after
    state["pending_regenerate"] = []
    touch(state, "single shot update")
    _log("single_shot_update", {"intents": intents, "gave": gives, "angle": angle, "deepened": deepened, **log})
    return out(text, "regenerate", citations)


FOLLOWUP_LINK_TOPIC = "Linee toccate dal fatto aggiunto"        # 79.19.40: the re-read's one link call


def followup_reread(state: Dict[str, Any], labels: Sequence[str], link: Optional[Callable] = None
                    ) -> Dict[str, List[Dict[str, Any]]]:
    """79.19.40 (FOLLOWUP_NARROW): a fact the user added or corrected (already in state["additions"]) -- the elements
    of the lines it touches read again: the case's sentences with the new precisazione (case_sentences), the lines'
    records linked to them in one call (issue_records.link: the fingerprint moved, so it asks again; link: tests),
    every requisite settled, then each line's elements with the records' verdicts (line_step.record_elements on
    analysis_step.inputs -- no model) written back into state["analysis_step"]. {label: followup.element_items}; {}
    with no record to read. Logged followup_reread {lines, link, changed}."""
    from . import analysis_step, followup, issue_records, line_step
    records = state.get("records") or {}
    labels = [x for x in labels if isinstance(records.get(x), dict)]
    if not labels:
        return {}
    sents = case_sentences(state)
    state["sentences"] = sents
    log = (link or issue_records.link)(records, [{"title": FOLLOWUP_LINK_TOPIC}], [labels], sents)
    by_id = {s["id"]: s for s in sents}
    for label in labels:
        rec = records[label]
        for r in list(rec.get("requisites") or []) + list(rec.get("procedibilita") or []):
            issue_records.settle(r, by_id)
        rec["verdict"] = issue_records.verdict(rec)
    inp = analysis_step.inputs(state)
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    changed: Dict[str, Dict[str, int]] = {}
    for analysis in (step.get("analysis"), (step.get("civil") or {}).get("analysis")):
        held_ = (analysis or {}).get("elementi") if isinstance(analysis, dict) else None
        for label in labels if isinstance(held_, dict) else []:
            if label not in held_:
                continue
            before = {str(e.get("id")): e.get("esito") for e in held_[label] or [] if isinstance(e, dict)}
            fresh = _jsonable(line_step.record_elements(label, inp))
            if not fresh:               # the record reads no element now: the line's elements as they were
                continue
            held_[label] = fresh
            changed[label] = {"elements": len(fresh), "moved": sum(
                1 for e in fresh if before.get(str(e.get("id"))) != e.get("esito"))}
    _log("followup_reread", {"lines": labels, "link": log, "changed": changed})
    return {label: followup.element_items(state, label) for label in labels}


def _followup_search(question: str, k: int) -> List[Dict[str, Any]]:
    """The question searched on the primary index (frame_query_rows, as the frame's own queries are): the rows found,
    their texts read."""
    import neo4j
    from .main import NEO4J_DATABASE, driver
    documents = _documents()
    out: Dict[str, Any] = {}
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        return frame_query_rows(session, documents, None, [], [("followup", question)], out)[:k]


def followup_expand(state: Dict[str, Any], message: str, named: Sequence[str], free: bool,
                    fetch: Optional[Callable] = None, search: Optional[Callable] = None,
                    grade: Optional[Callable] = None, judge: Optional[Callable] = None) -> Dict[str, Any]:
    """79.19.40 (FOLLOWUP_NARROW): the retrieval beyond the working set, for the user's question only -- the articles
    the message names that the set lacks read from the graph (fetch: cenni.graph_tools'), and, for a «fuori» message
    (free), the question searched on the primary index (search: _followup_search, data «search_k»); then the first
    turn's grading (grade: defensive_generation._filter_applicable_articles under grading_limits, the request the
    user's question) and fit (judge: _co_cited_judge -- applicability.judge, the writer's second judge; a procedure
    article not judged; applicability.counts_for_no decides, as for the writer's material). {"rows" [{label, rubrica,
    text, grade, fit}] what passed (grade data «pass_grade» or more -- an article the user names is exempt from the
    grade, as in the first turn: grade None --, no counting «no»), "lacking" (named, not in the
    corpus), "abrogated" (named, repealed), "not_passed" (named, below the grade or refused by the fit), "in_set" (found
    by the search, already in the set), "untied" (79.19.40.1: named, refused by the fit -- its text for this turn's
    answer, never joined to the set), "searched", "graded" {label: grade}, "fit" {label: verdict}}; the rows that
    passed join state["rows"]. Logged followup_expand."""
    from . import applicability, cenni, defensive_generation as dg, followup, opinion_writer
    from .article_text import row_abrogated, row_misaligned
    cfg = followup.config()
    ws = followup.held(state) or {"items": []}
    in_set = {_key(_parse_label(i["label"])): i["label"] for i in ws["items"]}
    wanted = [_parse_label(x) for x in named]
    rows: List[Dict[str, Any]] = []
    if wanted:
        fetch = fetch or cenni.graph_tools(_documents)[0]
        rows += [r for r in (fetch([tuple(w) for w in wanted]) or []) if r.get("_article")]
    got_keys = {_key(r["_article"]) for r in rows}
    lacking = [_label(w) for w in wanted if _key(w) not in got_keys]
    searched: List[str] = []
    found_in_set: List[str] = []
    if free:
        hits = (search or _followup_search)(message, int(cfg.get("search_k") or 10)) or []
        for r in hits:
            if not r.get("_article"):
                continue
            k = _key(r["_article"])
            searched.append(_label(k))
            if k in in_set:
                found_in_set.append(in_set[k])
            elif k not in got_keys:
                got_keys.add(k)
                rows.append(r)
    named_keys = {_key(w) for w in wanted}
    # 79.19.40.13 (item 1): a law not yet in force (or not for the case's facts) -- never read here; a named article said
    not_log: Dict[str, Any] = {}
    rows = in_force_rows(rows, case_text(state), not_log)
    not_in_force = [x["article"] for x in (not_log.get("not_in_force") or {}).get("dropped") or []]
    abrogated = [_label(_key(r["_article"])) for r in rows if row_abrogated(r) or row_misaligned(r)]
    rows = [r for r in rows if _label(_key(r["_article"])) not in abrogated
            and str((r.get("s") or {}).get("plain_text") or "").strip()]
    lacking += [_label(k) for k in named_keys if k in got_keys and _label(k) not in abrogated
                and k not in {_key(r["_article"]) for r in rows}]           # a row with no text: no text to give
    grades: Dict[str, Any] = {}
    verdicts: Dict[str, Dict[str, Any]] = {}
    passed: List[Dict[str, Any]] = []
    untied: List[Dict[str, Any]] = []
    if rows:
        def default_grade(state_, rows_):
            limits = {"graded": True}
            with dg.grading_limits(limits):
                return dg._filter_applicable_articles(case_text(state_), message, list(rows_),
                                                      _restored_analysis(state_["analysis"]))
        graded_rows = (grade or default_grade)(state, rows) or []
        by_key = {_key(r["_article"]): r for r in graded_rows if r.get("_article")}
        floor = int(cfg.get("pass_grade") or 2)
        ok = []
        for r in rows:
            label = _label(_key(r["_article"]))
            g = (by_key.get(_key(r["_article"])) or {}).get("_grade")
            # an article the user names is exempt from the grade, as in the first turn (defensive_generation.
            # _exempt_articles: the grader returns it with no grade) -- it goes on to the fit (grade None)
            exempt = not isinstance(g, int) and _key(r["_article"]) in named_keys
            grades[label] = g if isinstance(g, int) else (None if exempt else 0)
            if exempt or (isinstance(g, int) and g >= floor):
                ok.append((label, by_key.get(_key(r["_article"])) or r, g if isinstance(g, int) else None))
        ask = [label for label, _, _ in ok if not opinion_writer.procedure_article(label, None)]
        if ask and applicability.enabled():
            have = {_key(r["_article"]): r for _, r, _ in ok}
            verdicts = (judge or _co_cited_judge)(state, state.get("posture") or {}, ask, have) or {}
        for label, r, g in ok:
            v = verdicts.get(label)
            entry = {"label": label, "rubrica": _row_rubrica(r),
                     "text": " ".join(str((r.get("s") or {}).get("plain_text") or "").split())[
                         :opinion_writer.PER_ARTICLE_CHARS],
                     "grade": g, "fit": str((v or {}).get("fit") or ""), "_row": r}
            if applicability.counts_for_no(v, 2 if g is None else g, opinion_writer.procedure_article(label, None)):
                if _key(r["_article"]) in named_keys:       # 79.19.40.1: answered from its text, not joined to the set
                    untied.append(entry)
                continue
            passed.append(entry)
    passed_labels = {p["label"] for p in passed}
    not_passed = [_label(k) for k in named_keys if _label(k) in grades and _label(k) not in passed_labels
                  and _label(k) not in {u["label"] for u in untied}]
    if passed:
        state["rows"] = list(state.get("rows") or []) + [_compact_row(p["_row"]) for p in passed]
    out = {"rows": [{k: v for k, v in p.items() if k != "_row"} for p in passed],
           "untied": [{k: v for k, v in u.items() if k != "_row"} for u in untied],
           "lacking": [x for x in lacking if x not in not_in_force],
           "abrogated": [x for x in abrogated if _key(_parse_label(x)) in named_keys], "not_passed": not_passed,
           "not_in_force": [x for x in not_in_force if _key(_parse_label(x)) in named_keys],   # 79.19.40.13 (item 1)
           "in_set": found_in_set, "searched": searched, "graded": grades,
           "fit": {k: (v or {}).get("fit") for k, v in verdicts.items()}}
    _log("followup_expand", {**{k: v for k, v in out.items() if k not in ("rows", "untied")},
                             "untied_labels": [u["label"] for u in untied],
                             "named": list(named), "free": free, "passed": sorted(passed_labels)})
    return out


def followup_procedure(state: Dict[str, Any], message: str, fact: str, parse: Optional[Callable] = None,
                       render: Optional[Callable] = None) -> Optional[Dict[str, Any]]:
    """79.19.40.2 (FOLLOWUP_NARROW): a fact the mapping tied to the procedural section alone -- the section computed
    again with it. The message is read as a reply of the interaction (parse: parse_reply + reply_stated -- its
    answers, corrections and statements) and put into the facts (apply_reply: the precisazioni, the facts, recompute's
    terms, rules and tools from them); a message that reads as none: the fact joins the precisazioni and recompute runs
    on the case text with it. Then the section rendered as the first turn rendered it (render: render_computed.render)
    on the working set's «procedure_input» (the first turn's posture, rites, offences and store terms) with the new
    fact signals, in the single-shot wording. {"rendered", "changed", "changes"}; None with no input saved (an opinion
    of 79.19.40 / .40.1) or a failed render -- the section as it was. Logged followup_procedure."""
    from . import followup, render_computed
    ws = followup.held(state) or {}
    saved = ws.get("procedure_input")
    if not isinstance(saved, dict) or not isinstance(saved.get("analysis"), dict):
        return None
    parsed = (parse or (lambda m, st: reply_stated(m, st, parse_reply(m, st))))(message, state) or {}
    gives = bool(parsed.get("answers") or parsed.get("corrections") or parsed.get("statements") or parsed.get("client"))
    changes: List[str] = []
    if gives:
        changes = apply_reply(state, parsed)
    additions = list(state.get("additions") or [])
    if not gives or not additions:
        if fact not in additions:
            state["additions"] = additions + [fact]
        changes = recompute(state)
    analysis = _restored_analysis(state["analysis"])
    analysis_p = {**saved["analysis"], "fact_signals": _signals(analysis)}
    rendered = (render or render_computed.render)(analysis_p, str(saved.get("who") or ""))
    if not (rendered or "").strip():
        return None
    rendered = open_points_wording(rendered)
    once = unknown_once(rendered)
    if once is not None and once[1]:
        rendered = once[0]
    before = str(ws.get("procedure") or "").strip()
    out = {"rendered": rendered.strip(), "changed": rendered.strip() != before, "changes": list(changes or [])}
    _log("followup_procedure", {"fact": fact, "read_as": {k: bool(parsed.get(k)) for k in (
        "answers", "corrections", "statements")}, "changed": out["changed"], "changes": out["changes"],
        "chars_before": len(before), "chars_after": len(out["rendered"])})
    return out


def followup_side(state: Dict[str, Any]) -> str:
    """79.19.40.3 (row 203): the client's role as the case frame holds it (case_frame.bound «ruolo»: attore,
    convenuto, imputato, persona_offesa) -- "" with no frame, no role or «sconosciuto»: the rules' guess is not the
    frame's side. 79.19.40.6 (item 2): the administrative rite's sides in the frame's own words -- a verified
    «ricorrente» / «resistente» (the pipeline's attore / convenuto) as the frame wrote it (followup.in_view carries
    it over to the view's words)."""
    from . import case_frame, followup, request_blueprint
    settled = request_blueprint.settled_role(state)     # 79.19.40.39 (part 3b): the header reads the settled role
    if settled.get("role") in RECORDED_SIDE:
        _log("conversation_side_recorded", {"role": RECORDED_SIDE[settled["role"]], "why": "ruolo stabilito",
                                            "by": settled.get("by"), "client": settled.get("client")})
        return RECORDED_SIDE[settled["role"]]
    got = case_frame.held(state)
    role = str(case_frame.bound(state, "ruolo") or "") if got is not None else ""
    unknown = str(case_frame.config().get("unknown") or "sconosciuto")
    named = blueprint_client(state)         # 79.19.40.38 (part 6a): the header follows the client the request names
    framed = str(case_frame.bound(state, "cliente") or "") if named and got is not None else ""   # read only when named
    if named and not (framed and case_frame.same_party(named, framed)):
        recorded = recorded_side(state)     # the role read for that client (the posture's, else the intake's)
        _log("conversation_side_recorded", {"role": recorded, "frame": role or "", "why": "cliente della richiesta",
                                            "client": named, "frame_client": framed})
        return recorded
    if not role or role == unknown:
        # 79.19.40.15 (item 4): no side in the frame, but a role recorded for the client (the posture's, else the
        # intake's) -- that side; the note never says the case does not indicate the assisted party while one is
        recorded = recorded_side(state)
        if recorded:
            _log("conversation_side_recorded", {"role": recorded, "frame": role or ""})
        return recorded
    own = str(((got.get("frame") or {}).get("ruolo") or {}).get("valore") or "")
    return own if own in followup.SAME_SIDE and followup.SAME_SIDE[own] == role else role


# 79.19.40.15 (item 4): a recorded role in the conversation's side words (followup.SIDE_VIEW)
RECORDED_SIDE = {"imputato": "imputato", "indagato": "imputato", "persona_offesa": "persona_offesa",
                 "parte_civile": "persona_offesa", "attore": "attore", "convenuto": "convenuto",
                 "ricorrente": "ricorrente", "resistente": "resistente"}


def recorded_side(state: Dict[str, Any]) -> str:
    """79.19.40.15 (item 4): the client's role the case recorded -- the posture's (intake.resolve's, the opinion's own),
    else the intake's -- in the side's words (RECORDED_SIDE); "" when none is (unknown, «terzo») or no client is held
    (the frame's honesty line: case_frame.NO_CLIENT_HOW)."""
    from . import case_frame
    if str((state.get("client") or {}).get("how") or "") == case_frame.NO_CLIENT_HOW:
        return ""
    for source in (state.get("posture"), state.get("intake")):
        role = str((source or {}).get("role") or "") if isinstance(source, dict) else ""
        if role in RECORDED_SIDE:
            return RECORDED_SIDE[role]
    return ""


def followup_turn(message: str, state: Dict[str, Any], t0: float) -> Dict[str, Any]:
    """79.19.40 (FOLLOWUP_NARROW): one turn on the session's working set (followup.turn, with this module's re-read
    and retrieval) as a reply of the interaction -- kind «followup», the answer's footer and article citations as a
    parere's. The opinion (state["opinion_text"], «last_answer») is not touched."""
    from . import followup
    from .. import version
    got = followup.turn(message, state, reread=followup_reread, expand=followup_expand,
                        procedure=followup_procedure, side=followup_side)
    answer = got["answer"]
    # 79.19.40.8 (B1): the turn's answer with every document title in its legal citation and no loading year, as the
    # opinion's (corpus_laws.cite_titles); the replacements logged «titles_cited»
    from . import corpus_laws
    titles: List[Dict[str, str]] = []
    given = [str(i.get("label") or "") for i in ((followup.held(state) or {}).get("items") or [])     # 79.19.40.12
             if isinstance(i, dict)] + list((state.get("opinion_writer") or {}).get("articles") or [])    # (G)
    answer = _isolated("followup_titles", lambda: corpus_laws.cite_titles(answer, titles, given), answer) or answer
    if titles:
        _log("titles_cited", {"where": "followup", "titles": titles})
    touch(state, "follow-up")
    field = interaction(state, 3, ("deepen", "add_fact"))
    field["seconds"] = round(time.time() - t0, 1)
    state.setdefault("timings", {})["followup_s"] = field["seconds"]
    articles = _isolated("article_citations", lambda: article_citations(state, answer), []) or []
    return {"answer": with_version(answer), "interaction": field, "state": state, "citations": [],
            "kind": followup.KIND, **({"article_citations": articles} if articles else {}),
            "version": version.current()}


def follow_up(message: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A reply within the interaction: {"answer", "interaction", "state", "citations", "kind"}, or None when this
    message is not one (a new case, or a question the interaction does not hold) -- the old path then."""
    t0 = time.time()
    phase = state.get("state")
    if is_new_case(message):
        return None
    if phase == LINE_OFFERED:           # 79.19.40.69 (LINE_CHOICE): the lawyer's reply to the lines offered
        from . import line_choice
        done = _isolated("line_choice_reply", lambda: line_choice.reply(message, state, t0), None)
        if done is not None:
            return done
    from . import followup, intake
    # 79.19.40 (FOLLOWUP_NARROW): after an opinion with a working set, every later message is a turn on it -- a named
    # article too (in the set: its text; not in it: retrieval for the question, followup_expand)
    if followup.enabled() and single_mode(state) and phase == ANSWERED and followup.held(state) is not None:
        done = _isolated("followup_turn", lambda: followup_turn(message, state, t0), None)
        if done is not None:
            return done
    if intake.direct_article_question(message):     # v79.19.30: «parlami dell'art. 100 c.p.p.» is no reply to the case
        _log("reply", {"phase": phase, "how": "a direct article question: the plain article path"})
        return None
    parsed = parse_reply(message, state)
    parsed = reply_stated(message, state, parsed)         # v60d: the client and a relative date, from the words
    intents = parsed.get("intents") or []
    _log("reply", {"phase": phase, "how": parsed["how"], "intents": intents, "topics": parsed["topics"],
                   "confirm": parsed["confirm"], "answers": list(parsed["answers"]), "angle": parsed["angle"],
                   "corrections": len(parsed["corrections"]), "statements": len(parsed["statements"])})
    if single_mode(state) and phase == ANSWERED:           # v60k: the parere again, its changed parts marked
        return _single_update(message, state, parsed, t0)
    rnd = 1 if phase == TOPICS_OFFERED else 3 if phase == ANSWERED else 2

    def out(answer, field, kind, citations=None):
        field["seconds"] = round(time.time() - t0, 1)
        state.setdefault("timings", {})[f"{kind}_s"] = field["seconds"]
        return {"answer": answer, "interaction": field, "state": state, "citations": citations or [], "kind": kind}

    def answer(numbers, kind):
        state["state"] = FRAME_CONFIRMED
        text, citations = write_answer(state, numbers)
        state["state"] = ANSWERED
        state["pending_regenerate"] = []
        touch(state, kind)
        return out(text, interaction(state, 3, ("deepen", "add_fact")), kind, citations)

    def clarify():          # v60 (H): one clarifying question, never a fresh round 1
        question = {1: C.CLARIFY_TOPICS, 2: C.CLARIFY_CONFIRM, 3: C.CLARIFY_ANSWERED}[rnd]
        touch(state, "unclear")
        return out(C.fill(C.UNCLEAR, next=question) or question,
                   interaction(state, rnd, ("choose_topic", "proceed") if rnd < 3 else ("deepen", "add_fact")), "unclear")
    if "nuovo_caso" in intents and len(intents) == 1:
        return clarify()                # a new case is a narrative (is_new_case, above); a short message is none
    if "domanda_flusso" in intents and len(intents) == 1:
        touch(state, "flow question")
        return out(C.FLOW_HELP, interaction(state, rnd, ("choose_topic", "proceed") if rnd < 3 else ("deepen", "add_fact")),
                   "flow_help")
    if "documento" in intents and not (parsed["answers"] or parsed["corrections"] or parsed["statements"]
                                       or parsed.get("client")):
        if phase == ANSWERED:           # the API wraps the last topic answer (api._interactive_document)
            return {**out("", interaction(state, 3, ("deepen", "add_fact")), "document_request"), "document": True}
        if phase == TOPICS_OFFERED and not state.get("chosen"):
            if not parsed["topics"]:
                prepare_side(state)         # v60e: the client's side orders the topics the answer takes
            state["chosen"] = parsed["topics"] or default_choice(state)
        return {**answer(parsed["topics"] or state.get("chosen") or default_choice(state), "answer"), "document": True}
    changes = []
    if parsed["answers"] or parsed["corrections"] or parsed["statements"] or parsed.get("client"):
        changes = apply_reply(state, parsed)
    if parsed["angle"]:
        hits = match_angle(state, parsed["angle"])
        state["angle"] = parsed["angle"]
        _log("angle", {"angle": parsed["angle"], "topics": hits})
        parsed["topics"] = list(dict.fromkeys(list(parsed["topics"]) + hits))
    if parsed["topics"]:
        state["chosen"] = parsed["topics"]
    if phase == ANSWERED:
        if parsed["topics"] and not changes:
            return answer(parsed["topics"], "deepen")
        answered = bool(parsed["answers"] or parsed["corrections"] or parsed["statements"] or parsed.get("client"))
        if (changes or answered) and (parsed["confirm"] or "documento" in intents):
            return answer(list(state.get("chosen") or [1]), "regenerate")      # v60e: it asks for the answer too
        if changes or answered:
            state["pending_regenerate"] = list(state.get("chosen") or [1])
            touch(state, "new fact")
            text = restatement(state, phase_answered=True)       # v60e: one behaviour, the restatement
            return out(text, interaction(state, 3, ("regenerate", "deepen")), "new_fact")
        if parsed["confirm"] and state.get("pending_regenerate"):
            return answer(state["pending_regenerate"], "regenerate")
        return clarify()                # v60 (H): never the old path (a fresh round 1) inside the interaction
    if parsed["confirm"]:
        if phase == TOPICS_OFFERED and not state.get("chosen"):
            prepare_side(state)             # v60e
            state["chosen"] = default_choice(state)
        return answer(state.get("chosen") or default_choice(state), "answer")
    if not (changes or parsed["answers"] or parsed["corrections"] or parsed["statements"] or parsed["topics"]
            or parsed["angle"] or parsed.get("client")):
        return clarify()
    touch(state, "round 2")
    text, field = round2(state)
    if parsed["answers"] or parsed["corrections"] or parsed["statements"] or parsed.get("client"):
        text = restatement(state)           # v60e: a reply that answers questions: the restatement, one behaviour
    return out(text, field, "round2")
