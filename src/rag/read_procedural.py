"""79.19.40.35 (part 2, READ_PROCEDURAL, default false): a second reading that looks only for procedural institutes.

The first reading names institutes mostly by the substantive heading of the matter; a procedural institute raised by an
event inside the narrative (an act of an authority, a notice given or omitted, a statement taken in one capacity and
later another, a measure, a term) entered the pool only when that reading happened to name it. On, on a first turn of
a case-first route (interactive_flow.analyse_case), one more reading call is made beside the first reading (start: a
thread, no wall time beyond the slower of the two). It is asked only which procedural events the text states and, for
each, the procedural institute it raises, named where possible with the rubric's wording of the procedural code
(SYSTEM, «bozza»: it names no article and gives no example from a real matter).

  start(text, request)   the call beside the first reading -- a step of the reading store («read_procedural»:
                         READING_STORE and READ_MERGE_N cover it like the other reading steps); Pending.
  items(raw, case)       the reply's events: each must carry the sentence of the case that states it, checked by the
                         case frame's quote check (case_frame.quote_check); one without a verified quote is dropped.
  code_of(rito)          the procedural code of the case's rito (CODES): c.p.p. for the penal ones, c.p.c. for the
                         civil ones, c.p.a. for the administrative; none: nothing resolved.
  pool_rows(...)         the institutes resolved by the first reading's own resolution (interactive_flow.
                         first_read_search) on that code only; a row of another code (a concept's article elsewhere)
                         not added. The rows enter the pool as the first reading's do (tagged _first_read, plus
                         _read_procedural) and are graded like any other article: this adds candidates, it promotes
                         nothing.

Logged read_procedural {events, institutes, resolved, unresolved, dropped_no_quote, seconds}. Off: no call.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "READ_PROCEDURAL"
STEP = "read_procedural"
EVENT = "read_procedural"
TOKENS = 1200
MAX_EVENTS = 10
TEXT_CHARS = 300
WAIT_SECONDS = 60.0             # case_read's two READ_SECONDS: the most the call is waited for from its start
CODES = {"penale": "c.p.p.", "penale_gdp": "c.p.p.", "civile": "c.p.c.", "lavoro": "c.p.c.", "famiglia": "c.p.c.",
         "esecuzione": "c.p.c.", "fallimentare": "c.p.c.", "amministrativo": "c.p.a."}

# 79.19.40.39 (part 3c): the kinds of event done with or to a person during the investigation, a closed list (bozza) --
# read as the other events (by sentence id), each feeding PROCEDURAL_SEARCH; «tipo» one of them, else «altro»
INVESTIGATION_KINDS = (
    ("dichiarazioni", "dichiarazioni rese da una persona prima o dopo che diventasse indagata"),
    ("interrogatorio", "interrogatorio o esame della persona"),
    ("perquisizione", "perquisizione personale, locale o informatica"),
    ("sequestro", "sequestro di cose, documenti o dati"),
    ("intercettazione", "intercettazione di conversazioni o comunicazioni"),
    ("accertamento_tecnico", "accertamento tecnico, anche non ripetibile"),
    ("arresto_fermo", "arresto o fermo"),
    ("identificazione", "identificazione della persona"),
    ("nomina_difensore", "nomina o designazione del difensore"),
)
KIND_OTHER = "altro"
SYSTEM = (
    "Sei un avvocato esperto di procedura. Leggi il caso e cerca SOLO gli eventi processuali che il testo racconta: atti "
    "compiuti da un'autorità o da una parte; avvisi, comunicazioni o notifiche dati oppure omessi; dichiarazioni "
    "raccolte (da chi, in quale veste, e se quella veste è poi cambiata); provvedimenti e misure; termini e date. "
    "Cerca anche ciò che durante le indagini è stato fatto con la persona o nei suoi confronti, di questi tipi: "
    "dichiarazioni (dichiarazioni rese da una persona prima o dopo che diventasse indagata); "
    "interrogatorio (interrogatorio o esame della persona); perquisizione (perquisizione personale, "
    "locale o informatica); sequestro (sequestro di cose, documenti o dati); intercettazione "
    "(intercettazione di conversazioni o comunicazioni); accertamento_tecnico (accertamento tecnico, "
    "anche non ripetibile); arresto_fermo (arresto o fermo); identificazione (identificazione della "
    "persona); nomina_difensore (nomina o designazione del difensore)"
    ". Per ciascun evento indica in «tipo» uno di questi tipi, oppure «altro». Per "
    "ciascun evento indica l'istituto processuale che esso solleva, chiamandolo, quando puoi, con le parole della "
    "rubrica del codice di procedura. Non indicare mai numeri di articolo. Non considerare gli istituti di diritto "
    "sostanziale: solo quelli processuali. Non inventare eventi: ogni evento deve essere detto dal testo. Le frasi del "
    "caso sono numerate (S1, S2, …): per ciascun evento indica l'id della frase che lo racconta, senza copiarla. Se il "
    "testo non racconta eventi processuali, rispondi con una lista vuota. Rispondi SOLO con un JSON: {\"eventi\": "
    "[{\"evento\": \"…\", \"tipo\": \"…\", \"frase\": \"S…\", \"istituto\": \"…\", \"rubricato\": \"…\"}]}.")
SENTENCES_KEY = "_frasi"        # 79.19.40.38 (part 2b): the numbered sentences the call was given, kept with its reply
_SID_RE = re.compile(r"^\s*S\s*(\d+)\s*$", re.IGNORECASE)


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def code_of(rito: Any) -> str:
    return CODES.get(str(rito or "").strip().lower(), "")


def _flat(value: Any, chars: int = TEXT_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= chars else text[:chars].rsplit(" ", 1)[0]


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001 -- the log never fails the answer
        pass


def case_sentences(case: str) -> List[Dict[str, str]]:
    """79.19.40.38 (part 2b): the case's own sentences numbered as the note facts check numbers them
    (issue_records.sentences: S1, S2, …; the system's assumptions left out) -- [{id, text}]."""
    from . import issue_records
    return [{"id": str(s["id"]), "text": str(s.get("text") or "")} for s in issue_records.sentences(case or "")
            if isinstance(s, dict) and s.get("id") and s.get("source") != "sistema"]


def call(text: str, request: str = "") -> Any:
    """The reading call (the store's step «read_procedural»: the stored reply of this case, else the model, asked once
    more on a failure). 79.19.40.38 (part 2b): the case given as its numbered sentences (case_sentences); the reply
    names each event's sentence by its id and copies nothing -- the sentences given kept with the reply
    (SENTENCES_KEY), never stored with it."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import defensive_generation as dg
    case = dg._case_text(text, request)
    sents = case_sentences(case)
    numbered = "\n".join(f"{s['id']} {' '.join(s['text'].split())}" for s in sents)
    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=f"CASO (frasi numerate):\n{numbered}")]
    raw = dg._reading_call(STEP, messages, lambda: dg._chat_json(messages, max_tokens=TOKENS, temperature=0),
                           ok=lambda p: isinstance(p, dict))
    if isinstance(raw, dict):
        raw = {**raw, SENTENCES_KEY: sents}
    return raw


def _sentence_of(value: Any, sents: Sequence[Dict[str, str]], case: str) -> Tuple[str, str, str]:
    """(sentence id, its text, how) of an event's «frase»: an id among the sentences given («id»); a copied sentence the
    case holds (case_frame.quote_check), read as the sentence that holds it («citazione»: a reply in the old form);
    ("", "", why) otherwise."""
    from . import case_frame
    by_id = {s["id"].upper(): s for s in sents}
    text = _flat(value, 600)
    m = _SID_RE.match(text)
    if m:
        got = by_id.get(f"S{int(m.group(1))}")
        return (got["id"], got["text"], "id") if got else ("", "", f"id di frase inesistente: {text}")
    if text:
        ok, _, why = case_frame.quote_check(case, text)
        if ok:
            sid = sentence_id(text, sents)
            got = by_id.get(sid.upper()) if sid else None
            return (got["id"], got["text"], "citazione") if got else ("", text, "citazione")
        return "", "", why
    return "", "", "nessun id di frase"


def kind_of(value: Any) -> str:
    """Part 3c: the event's kind in the closed list (INVESTIGATION_KINDS), else «altro»."""
    v = re.sub(r"[\s-]+", "_", str(value or "").strip().lower())
    return v if v in {k for k, _ in INVESTIGATION_KINDS} else KIND_OTHER


def items(raw: Any, case: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """(the events kept, the events dropped): each {event, quote, institute, rubricated, sentence, by}; one with no
    institute is no event. 79.19.40.38 (part 2b): the event's sentence is the case sentence its id names (the
    sentences the call was given, else the case's own: case_sentences) -- «quote» that sentence's text; an id not
    among them, or no id, drops the event (a copied sentence the case holds is still read: _sentence_of)."""
    events = raw.get("eventi") if isinstance(raw, dict) else None
    sents = raw.get(SENTENCES_KEY) if isinstance(raw, dict) and isinstance(raw.get(SENTENCES_KEY), list) \
        else case_sentences(case)
    kept: List[Dict[str, str]] = []
    dropped: List[Dict[str, str]] = []
    for e in events if isinstance(events, list) else []:
        if not isinstance(e, dict):
            continue
        item = {"event": _flat(e.get("evento")), "quote": "", "sentence": "",
                "institute": _flat(e.get("istituto"), 120), "rubricated": _flat(e.get("rubricato"), 120),
                "kind": kind_of(e.get("tipo"))}                 # 79.19.40.39 (part 3c)
        if not item["institute"]:
            continue
        sid, text, how = _sentence_of(e.get("frase"), sents, case)
        if not text:
            dropped.append({**item, "why": how})
            continue
        item.update(quote=_flat(text, 600), sentence=sid, by=how)
        if len(kept) < MAX_EVENTS:
            kept.append(item)
    return kept, dropped


class Pending:
    """The call running beside the first reading; result() the reply ({} on a failure or past WAIT_SECONDS)."""

    def __init__(self, text: str, request: str = "", caller: Optional[Callable[[str, str], Any]] = None):
        self.t0 = time.time()
        self.text, self.request = text, request
        self.seconds: Optional[float] = None
        self.error = ""
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="read_procedural")
        caller = caller or call

        def run():
            try:
                return caller(text, request)
            finally:
                self.seconds = round(time.time() - self.t0, 2)
        self._future = self._pool.submit(run)
        self._pool.shutdown(wait=False)

    def result(self) -> Any:
        wait([self._future], timeout=max(0.0, WAIT_SECONDS - (time.time() - self.t0)))
        if not self._future.done():
            self.error = f"oltre {WAIT_SECONDS:g} s"
            return {}
        try:
            return self._future.result()
        except Exception as exc:        # noqa: BLE001 -- a failed reading adds nothing
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            return {}


def start(text: str, request: str = "", caller=None) -> Optional[Pending]:
    """The call beside the first reading; None with the switch off."""
    return Pending(text, request, caller) if enabled() else None


def pool_rows(pending: Pending, case: str, rito: str,
              search: Callable[[List[Dict[str, str]], List[str]], Tuple[List[Dict[str, Any]], Dict[str, Any]]]
              ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(the rows to add to the pool, the log): the events with a verified quote, their institutes resolved by search
    (the first reading's resolution, on the rito's procedural code only); a row of another code dropped."""
    raw = pending.result()
    kept, dropped = items(raw, case)
    code = code_of(rito)
    institutes = list(dict.fromkeys(i["institute"] for i in kept))
    log: Dict[str, Any] = {"events": len(kept) + len(dropped), "institutes": institutes, "resolved": {},
                           "unresolved": [], "dropped_no_quote": [d["event"] or d["institute"] for d in dropped],
                           "seconds": pending.seconds, "rito": rito, "code": code,
                           **({"error": pending.error} if pending.error else {})}
    rows: List[Dict[str, Any]] = []
    if not kept or not code:
        if kept and not code:
            log["unresolved"] = institutes
            log["why"] = "nessun codice di procedura per il rito"
        _log(log)
        return rows, log
    searches, seen = [], set()
    for i in kept:
        if i["institute"] in seen:
            continue
        seen.add(i["institute"])
        searches.append({"name": i["institute"], "rubricated": i["rubricated"], "claim": i["quote"]})
    try:
        found, _ = search(searches, [code])
    except Exception as exc:        # noqa: BLE001 -- a failed search adds nothing
        found, log["error"] = [], f"{type(exc).__name__}: {exc}"[:200]
    other: List[str] = []
    for row in found or []:
        ref = row.get("_article")
        if not ref or len(ref) != 2:
            continue
        label = f"{ref[0]} {ref[1]}"
        if str(ref[1]) != code or row.get("_chapter_candidate"):
            other.append(label)
            continue
        inst = str(row.get("_first_read") or "")
        if label not in log["resolved"].setdefault(inst, []):
            log["resolved"][inst].append(label)
        rows.append({**row, "_read_procedural": True})
    log["resolved"] = {k: v for k, v in log["resolved"].items() if v}
    log["unresolved"] = [i for i in institutes if i not in log["resolved"]]
    if other:
        log["not_added"] = list(dict.fromkeys(other))
    _log(log)
    return rows, log


# --- 79.19.40.36 (part 2, PROCEDURAL_SEARCH, default false; with READ_PROCEDURAL on, else nothing) ------------------
# The institutes' names resolved by title (first_read_search) brought articles that only share a word with the event.
# On: no title resolution. For each event with a verified quote, in the order of the text, at most
# PROCEDURAL_SEARCH_EVENTS (6): the query is the case's quoted sentence with the name the model gave (and its rubric
# wording when another) appended; the primary vector index is asked for the nearest sections of the rito's procedural
# code only (the document the code's name opens -- a section of any other document never taken), the reranker orders
# them (reranker.score, the case's instruction; it failing: the vector's order, logged), the first PROCEDURAL_SEARCH_K
# (3) are taken. The rows enter the pool as the reading's (merged: graded and fit-checked like any article, nothing
# promoted), tagged _procedural_search (the sentence id) and channel SEARCH_CHANNEL. Logged procedural_search
# {events: [{sentence, name, top: [[article, score]], added}], code, k, max_events, skipped}. Off: 79.19.40.35.1.
SEARCH_FLAG = "PROCEDURAL_SEARCH"
SEARCH_EVENT = "procedural_search"
SEARCH_CHANNEL = "ricerca procedurale"
K_SETTING, K_DEFAULT = "PROCEDURAL_SEARCH_K", 3
EVENTS_SETTING, EVENTS_DEFAULT = "PROCEDURAL_SEARCH_EVENTS", 6
OVERFETCH = 200                 # the nearest sections asked of the index before the code's own are kept
RERANK_POOL = 12                # the code's nearest sections the reranker orders, per event


def search_on() -> bool:
    """PROCEDURAL_SEARCH on and READ_PROCEDURAL on (alone it does nothing)."""
    from .feature_flags import enabled as _enabled
    return _enabled(SEARCH_FLAG, False) and enabled()


def _setting(name: str, default: int) -> int:
    import os
    raw = os.getenv(name)
    try:
        n = int(str(raw).strip()) if raw is not None and str(raw).strip() else default
    except ValueError:
        logger.warning("%s=%r is not a number: %d", name, raw, default)
        return default
    return n if n >= 0 else default


def search_k() -> int:
    return _setting(K_SETTING, K_DEFAULT)


def search_events() -> int:
    return _setting(EVENTS_SETTING, EVENTS_DEFAULT)


def in_text_order(kept: Sequence[Dict[str, str]], case: str) -> List[Dict[str, str]]:
    """The events in the order their quotes occur in the case (case_frame.found_at; one not placed after, as given)."""
    from . import case_frame
    placed = []
    for i, e in enumerate(kept):
        m = _SID_RE.match(str(e.get("sentence") or ""))    # 79.19.40.38 (part 2b): by the sentence's number
        at = int(m.group(1)) if m else None
        if at is None:
            found = case_frame.found_at(case, e.get("quote") or "")
            at = (found if found is not None else len(case) + i) + 10 ** 9      # after every numbered one
        placed.append((at, i, e))
    return [e for _, _, e in sorted(placed, key=lambda x: (x[0], x[1]))]


def sentence_id(quote: str, sentences: Sequence[Dict[str, Any]]) -> str:
    """The id of the case's sentence that holds the quote (or that the quote holds); "" when none."""
    from . import case_frame
    for s in sentences or []:
        if not isinstance(s, dict) or not s.get("id") or s.get("source") == "sistema":
            continue
        text = str(s.get("text") or "")
        if case_frame.found_at(text, quote) is not None or (text.strip() and case_frame.found_at(quote, text) is not None):
            return str(s["id"])
    return ""


def query_of(event: Dict[str, str]) -> str:
    """The event's search: its quoted sentence, the name the model gave appended (and its rubric wording when another)."""
    names = [event.get("institute") or ""]
    if (event.get("rubricated") or "").strip() and event["rubricated"].lower() != names[0].lower():
        names.append(event["rubricated"])
    kind = dict(INVESTIGATION_KINDS).get(str(event.get("kind") or ""))     # 79.19.40.39 (part 3c): the kind's words
    if kind:
        names.append(kind)
    return " ".join(x for x in [event.get("quote") or ""] + names if x.strip())


def kinds_first(ordered: Sequence[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """79.19.40.39 (part 3c): the events the search takes within the cap (PROCEDURAL_SEARCH_EVENTS) -- the first event
    of each investigation kind first (so each kind feeds the search), then the others in text order; returned in text
    order, the ones past the cap after them."""
    ordered = list(ordered)
    if cap <= 0 or len(ordered) <= cap:
        return ordered
    seen, firsts = set(), []
    for i, e in enumerate(ordered):
        k = str(e.get("kind") or KIND_OTHER)
        if k != KIND_OTHER and k not in seen:
            seen.add(k)
            firsts.append(i)
    take = set(firsts[:cap])
    for i in range(len(ordered)):
        if len(take) >= cap:
            break
        take.add(i)
    return [e for i, e in enumerate(ordered) if i in take] + [e for i, e in enumerate(ordered) if i not in take]


def search_rows(pending: "Pending", case: str, rito: str, sentences: Sequence[Dict[str, Any]], have: set,
                nearest: Callable[[str, str, int], List[Dict[str, Any]]],
                fetch: Callable[[List[tuple]], List[Dict[str, Any]]],
                score: Callable[[str, List[str]], List[float]],
                key_of: Callable[[Any], Any] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(the rows to add, the log): PROCEDURAL_SEARCH's search, per event with a verified quote. nearest(query, code, n):
    the code's nearest sections [{ref: (number, code), score}] best first (the vector index); fetch(refs): their rows;
    score(query, documents): the reranker's scores. have: the pool's keys (key_of(ref)) -- a row already there is not
    added again (its event lists it under top, not added)."""
    from . import reranker
    key_of = key_of or (lambda ref: (str(ref[0]), str(ref[1])))
    raw = pending.result()
    kept, dropped = items(raw, case)
    code = code_of(rito)
    k, cap = search_k(), search_events()
    ordered = kinds_first(in_text_order(kept, case), cap)       # 79.19.40.39 (part 3c)
    log: Dict[str, Any] = {"events": [], "code": code, "k": k, "max_events": cap, "rito": rito,
                           "dropped_no_quote": [d["event"] or d["institute"] for d in dropped],
                           "skipped": [e["institute"] for e in ordered[cap:]], "seconds": pending.seconds,
                           **({"error": pending.error} if pending.error else {})}
    rows: List[Dict[str, Any]] = []
    if not code:
        log["why"] = "nessun codice di procedura per il rito"
    seen = set(have or ())
    pooled = set(have or ())         # 79.19.40.38 (part 2a): a top article the pool already holds, tagged once
    for e in ordered[:cap] if code and k else []:
        query = query_of(e)
        entry: Dict[str, Any] = {"sentence": e.get("sentence") or sentence_id(e["quote"], sentences),
                                 "name": e["institute"], "top": [], "added": [], "in_pool": [],
                                 "kind": e.get("kind") or KIND_OTHER}         # 79.19.40.39 (part 3c)
        try:
            near = [h for h in nearest(query, code, OVERFETCH) or [] if tuple(h.get("ref") or ())[1:] == (code,)]
            refs = list(dict.fromkeys(tuple(h["ref"]) for h in near))[:RERANK_POOL]
            vscore = {tuple(h["ref"]): float(h.get("score") or 0.0) for h in reversed(near)}
            got = {}
            for row in (fetch(refs) or []) if refs else []:
                ref = tuple(row.get("_article") or ())
                if len(ref) == 2 and ref[1] == code and ref not in got:
                    got[ref] = row
            refs = [r for r in refs if r in got]
            scored: List[Tuple[tuple, float]] = []
            try:
                vals = score(query, [reranker._format_for_reranker(got[r]) for r in refs]) if refs else []
                scored = sorted(zip(refs, vals), key=lambda x: -x[1])
                entry["by"] = "reranker"
            except Exception as exc:        # noqa: BLE001 -- the vector's order then
                scored = [(r, vscore.get(r, 0.0)) for r in refs]
                entry["by"], entry["rerank_error"] = "vettore", f"{type(exc).__name__}: {exc}"[:160]
        except Exception as exc:            # noqa: BLE001 -- this event adds nothing
            entry["error"] = f"{type(exc).__name__}: {exc}"[:160]
            log["events"].append(entry)
            continue
        for ref, val in scored[:k]:
            label = f"{ref[0]} {ref[1]}"
            entry["top"].append([label, round(float(val), 4)])
            if key_of(ref) in seen:
                if key_of(ref) in pooled:       # 79.19.40.38 (part 2a): in the pool already -- tagged, its own place
                    pooled.discard(key_of(ref))
                    rows.append({**got[ref], "_read_procedural": True, "_procedural_search": entry["sentence"] or True,
                                 "_first_read": e["institute"], "_first_read_code": code,
                                 "_first_read_channel": SEARCH_CHANNEL, "_procedural_in_pool": True})
                    entry["in_pool"].append(label)
                continue
            seen.add(key_of(ref))
            rows.append({**got[ref], "_read_procedural": True, "_procedural_search": entry["sentence"] or True,
                         "_first_read": e["institute"], "_first_read_code": code,
                         "_first_read_channel": SEARCH_CHANNEL})
            entry["added"].append(label)
        log["events"].append(entry)
    try:
        from .verbose_logger import vlog
        vlog(SEARCH_EVENT, log)
    except Exception:           # noqa: BLE001
        pass
    return rows, log


def merged(article_rows: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]], must: List[str],
           places: Optional[Dict[Any, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The rows not yet in the pool (to add), as the first reading's are merged (interactive_flow._retrieve): one
    already a candidate is tagged (_first_read, _read_procedural) and graded outside the cap too; each label in must.
    79.19.40.38 (part 2a): places (PROCEDURAL_SEARCH) -- the search's rows are not put in must (no place of the cap
    taken): each pool row (the one already there, else the new one) kept in places by its key, tagged
    _procedural_search; procedural_places gives them their own places after the gates and the cap."""
    from .interactive_flow import _key
    have = {_key(r["_article"]): r for r in article_rows if r.get("_article")}
    added: List[Dict[str, Any]] = []
    for row in rows:
        key = _key(row["_article"])
        if key in have:
            have[key].setdefault("_first_read", row.get("_first_read"))
            have[key].setdefault("_first_read_code", row.get("_first_read_code"))
            have[key].setdefault("_first_read_channel", row.get("_first_read_channel"))
            have[key]["_read_procedural"] = True
            if row.get("_procedural_search"):
                have[key].setdefault("_procedural_search", row["_procedural_search"])
        else:
            have[key] = row
            added.append(row)
        if places is not None and row.get("_procedural_search"):
            places.setdefault(key, have[key])
            continue
        label = f"{row['_article'][0]} {row['_article'][1]}"
        if label not in must:
            must.append(label)
    return added


def places_limit() -> int:
    """79.19.40.38 (part 2a): the procedural search's own places -- PROCEDURAL_SEARCH_K x PROCEDURAL_SEARCH_EVENTS."""
    return search_k() * search_events()


def procedural_places(places: Dict[Any, Dict[str, Any]], capped: Sequence[Dict[str, Any]], dropped: Sequence[str],
                      key_of: Callable[[Any], Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """79.19.40.38 (part 2a): (the rows to grade beside the cap's, the log) -- every article of the procedural search
    (places, in the search's order) the cap's set (capped) does not hold, at most places_limit(), whatever the gates
    or the cap did to it: graded like any other, outside the cap. dropped: the cap's dropped labels (why «cap»; an
    article neither in the cap's set nor among them was taken by a gate: «gate»). Log {limit, placed: [{article,
    why}], in_cap: [articles], over_limit: [articles]}."""
    have = {key_of(r["_article"]) for r in capped or [] if r.get("_article")}
    cut = set(dropped or ())
    limit = places_limit()
    rows: List[Dict[str, Any]] = []
    log: Dict[str, Any] = {"limit": limit, "placed": [], "in_cap": [], "over_limit": []}
    for key, row in (places or {}).items():
        label = f"{row['_article'][0]} {row['_article'][1]}"
        if key in have:
            log["in_cap"].append(label)
            continue
        if len(log["placed"]) >= limit:
            log["over_limit"].append(label)
            continue
        row["_procedural_place"] = True
        rows.append(row)
        log["placed"].append({"article": label, "why": "cap" if label in cut else "gate"})
    return rows, log


def outcome(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """79.19.40.38 (part 2a): the procedural search's articles after the fit -- state["procedural_search"] (the
    search's log, kept by analyse_case) gains «articles» [{article, event (its sentence), added (new to the pool),
    graded (round 1's grade, None: not graded), fit (the fit's verdict; «non giudicato: procedura» for an article the
    writer's path leaves out of the fit; None: no fit ran), placed (graded in a place of its own, outside the cap)}],
    logged procedural_search {.., "phase": "esito"}. None
    with no search."""
    log = state.get("procedural_search")
    if not isinstance(log, dict) or not log.get("events"):
        return None
    grades = dict(state.get("round1_graded") or {})
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else None
    verdicts: Dict[str, str] = {}
    if fit:
        for j in fit.get("judgments") or []:
            if isinstance(j, dict) and j.get("article"):
                verdicts[str(j["article"])] = str(j.get("fit") or "")
        for label, v in (fit.get("verdicts") or {}).items() if isinstance(fit.get("verdicts"), dict) else ():
            verdicts.setdefault(str(label), str((v or {}).get("fit") if isinstance(v, dict) else v or ""))
        for label in fit.get("not_judged") or []:
            verdicts.setdefault(str(label), "non giudicato: procedura")
    placed = {str(x.get("article")) for x in (log.get("places") or {}).get("placed") or [] if isinstance(x, dict)}
    articles: List[Dict[str, Any]] = []
    seen = set()
    for e in log.get("events") or []:
        for label, _score in e.get("top") or []:
            if label in seen:
                continue
            seen.add(label)
            articles.append({"article": label, "event": e.get("sentence") or "",
                             "added": label in (e.get("added") or []), "placed": label in placed,
                             "graded": grades.get(label), "fit": verdicts.get(label) if fit is not None else None})
    out = {**log, "articles": articles, "phase": "esito"}
    state["procedural_search"] = out
    try:
        from .verbose_logger import vlog
        vlog(SEARCH_EVENT, out)
    except Exception:           # noqa: BLE001
        pass
    return out
