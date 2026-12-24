#!/usr/bin/env python3
"""79.19.40.61 (part B): every distinction note tested against cases, without writing an opinion.

    venv/bin/python scripts/notes_selftest.py --env .env.v45 \\
        --notes DIR --cases FILE --map FILE --out DIR \\
        [--only id1,id2] [--limit N] [--workers N] [--resume] [--with-meaning] [--with-retrieval] [--quotes]
        [--batch-as-production N] [--force]

Only the note steps run, with the production functions and the env file's settings, per (note, case):
  1. the sentences: interactive_flow.case_sentences on the case (its asks read by intake.requested_blocks, as the
     answer leaves them out; SENTENCES_WHOLE as the env sets it), the same ids;
  2. the facts: distinction_notes.facts_each for that one note -- its prompt (each_messages), its call (_facts_call:
     defensive_generation._chat -> ai_chat._call_chat, temperature 0 and the seed as the answer sends them), its
     NOTE_FACTS_TIMEOUT_S; one note a call (--batch-as-production N: a case's notes N a call, as the answer batches);
  3. the decision: each_decide's rule (every fact on a sentence, no contrary fact), match's reason string;
  4. the branches: branch_record (NOTE_BRANCHES, NOTE_LEAD, NOTE_BRANCH_BOUND as the env sets them) -- each branch's
     «when», the one met, the chosen one, the lead;
  5. --with-meaning: meaning_top / meaning_run over every loaded note of the case's rito (NOTES_BY_MEANING's pool,
     NOTES_MEANING_TOP, NOTES_MEANING_MIN): the note's rank, similarity, whether it passes;
  6. --with-retrieval: round 1's selection up to the pool (the analysis call, the selection the flags pick, the method
     and regime candidates -- no gate, no grading, no fit, no writer), cached per case: whether each of the note's
     groups has an article in the pool and «min_groups» is met. Reads the graph, writes nothing.
Never: an opinion, the writer, a graph write, READING_STORE (off for the process; its folder refused), a file outside
--out. A timeout or a transport error is no verdict: asked again twice with a pause, then «error», out of the rates.

Output in --out: results.jsonl (one object a pair, no case text; --quotes: the cited piece's first 120 characters),
summary.json (totals and per note), report.md (ids and counts only). Exit 0 when the run completed, whatever the
notes' results; 2 when it refused to start."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RETRIES = 2                     # a timeout or a transport error asked again so many times
BACKOFF_S = (3.0, 10.0)         # the pause before each retry
QUOTE_CHARS = 120
PROGRESS_EVERY = 50
ESTIMATE_AFTER = 10
WORKERS = 2
RESULTS, SUMMARY, REPORT = "results.jsonl", "summary.json", "report.md"
OWN, OTHER = "own", "other"
OK, ERROR = "ok", "error"
SWITCHES = ("DISTINCTION_NOTES", "NOTES_DIR_LOAD", "NOTE_FACTS_EACH", "NOTE_BRANCHES", "NOTE_LEAD", "NOTE_LEAD_ONLY",
            "NOTE_BRANCH_BOUND", "NOTE_BOUND_NEEDS_HELD", "NOTES_BY_MEANING", "SENTENCES_WHOLE", "JUDGING_FIXED",
            "DETERMINISTIC_CALLS")
SETTINGS = ("NOTE_FACTS_TIMEOUT_S", "NOTES_JUDGE_MAX", "NOTES_MAX", "NOTES_MEANING_TOP", "NOTES_MEANING_MIN",
            "NOTES_MEANING_TIMEOUT_S", "LLM_THINKING")


class Refused(Exception):
    """The run does not start (exit 2)."""


def say(line: Any) -> None:
    print(line if isinstance(line, str) else json.dumps(line, ensure_ascii=False), flush=True)


# --- before the run ---------------------------------------------------------------------------------------------------

def load_env(env: str) -> None:
    """The env file loaded first (dotenv, variables already exported win), never printed."""
    if env:
        from dotenv import load_dotenv
        if not os.path.isfile(env):
            raise Refused(f"env file not found: {env}")
        load_dotenv(env, override=False)


STORE_TOUCHED: List[str] = []


def store_off() -> None:
    """READING_STORE off for this process and its folder refused: a stored reading would replay an old verdict, a new
    one would pollute the live readings. Any attempt is recorded (STORE_TOUCHED) and raises."""
    os.environ["READING_STORE"] = "false"
    from src.rag import reading_store

    def refused(*_a: Any, **_k: Any) -> str:
        STORE_TOUCHED.append("folder")
        raise RuntimeError("READING_STORE is off in notes_selftest")
    reading_store.folder = refused


def forbidden_out(out: str) -> str:
    """Why --out cannot be used ("" when it can): inside data/ or the state folder (or the checkout's state/)."""
    from src import state_paths
    real = os.path.realpath(out)
    for name, where in (("data/", os.path.join(ROOT, "data")), ("state/", state_paths.state_dir()),
                        ("state/", os.path.join(ROOT, "state"))):
        w = os.path.realpath(where)
        if real == w or real.startswith(w + os.sep):
            return f"--out is inside {name}: {out}"
    return ""


def repeat_runs() -> List[str]:
    """The processes running scripts/repeat_run.py (pid and command), this one left out."""
    try:
        got = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=10).stdout
    except Exception:           # noqa: BLE001 -- no process list: none seen
        return []
    me = str(os.getpid())
    return [ln.strip() for ln in got.splitlines() if "repeat_run.py" in ln and ln.split()[:1] != [me]
            and "notes_selftest" not in ln]


def read_json(path: str, what: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise Refused(f"{what} not read: {path}: {type(exc).__name__}")


def load_cases(path: str) -> Tuple[Dict[str, str], List[str]]:
    """({id: traccia}, the ids in order): only «id» and «traccia» of each object are read; any other key ignored."""
    data = read_json(path, "--cases")
    if not isinstance(data, list):
        raise Refused("--cases is not a JSON array")
    out: Dict[str, str] = {}
    order: List[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        cid, text = str(item.get("id") or "").strip(), str(item.get("traccia") or "")
        if cid and text.strip() and cid not in out:
            out[cid] = text
            order.append(cid)
    return out, order


def load_map(path: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    data = read_json(path, "--map")
    if not isinstance(data, dict):
        raise Refused("--map is not a JSON object")
    out = {}
    for nid, v in data.items():
        v = v if isinstance(v, dict) else {}
        out[str(nid)] = {OWN: [x for x in v.get(OWN) or [] if isinstance(x, dict) and x.get("case")],
                         OTHER: [x for x in v.get(OTHER) or [] if isinstance(x, dict) and x.get("case")]}
    return out


def plan(notes: Sequence[Dict[str, Any]], cases: Dict[str, str], mapping: Dict[str, Any],
         only: Sequence[str] = (), limit: Optional[int] = None) -> Dict[str, Any]:
    """{pairs [{note, case, kind, expected}], not_mapped [ids], case_missing [{note, case, kind}], note_unknown [ids]}
    in the map's order (own before other)."""
    loaded = {str(n["id"]): n for n in notes}
    pairs: List[Dict[str, Any]] = []
    missing: List[Dict[str, str]] = []
    unknown = [nid for nid in mapping if nid not in loaded]
    for nid, entry in mapping.items():
        if nid not in loaded or (only and nid not in only):
            continue
        for kind in (OWN, OTHER):
            for x in entry[kind]:
                cid = str(x["case"])
                if cid not in cases:
                    missing.append({"note": nid, "case": cid, "kind": kind})
                    continue
                pairs.append({"note": nid, "case": cid, "kind": kind,
                              "expected": (None if x.get("branch") in (None, "") else str(x["branch"]))
                              if kind == OWN else None})
    if limit is not None and limit >= 0:
        pairs = pairs[:limit]
    return {"pairs": pairs, "not_mapped": [nid for nid in loaded if nid not in mapping],
            "case_missing": missing, "note_unknown": unknown}


def pair_key(p: Dict[str, Any]) -> Tuple[str, str, str]:
    return str(p["note"]), str(p["case"]), str(p["kind"])


# --- per case ---------------------------------------------------------------------------------------------------------

def case_state(traccia: str) -> Dict[str, Any]:
    """The state the note steps read: the case's text, its asks (intake.requested_blocks, no model) and its sentences
    as the answer numbers them (interactive_flow.case_sentences)."""
    from src.rag import intake, interactive_flow as flow
    state: Dict[str, Any] = {"text": traccia, "request": "", "lang": "it",
                             "intake": {"requested_blocks": intake.requested_blocks(traccia)}}
    state["sentences"] = flow.case_sentences(state)
    return state


def fresh(base: Dict[str, Any]) -> Dict[str, Any]:
    """A pair's own state: the case's, with no note run in it."""
    return {k: v for k, v in base.items() if k in ("text", "request", "lang", "intake", "sentences")}


def rito_pool(notes: Sequence[Dict[str, Any]], rito: str) -> List[Dict[str, Any]]:
    """The notes match() keeps before its groups: the status DISTINCTION_NOTES allows, the case's rito."""
    from src.rag import distinction_notes as dn
    which = dn.mode()
    return [n for n in notes if (which == dn.ALL or str(n.get("status") or "") == dn.APPROVED)
            and dn.family(rito) in [dn.family(x) for x in n.get("rito") or []]]


def default_retrieve(traccia: str) -> List[str]:
    """Round 1's selection up to the pool (interactive_flow._analysed_and_retrieved's first part): the analysis, the
    selection the flags pick, the method and regime candidates -- the labels of its rows. No gate, no grading."""
    import neo4j
    from src.rag import article_text, defensive_generation as dg, feature_flags, interactive_flow as flow, query_router
    from src.rag.main import NEO4J_DATABASE, driver
    analysis = dg._analyse_case_for_pipeline(traccia, "it", "")
    route = query_router.route_for_pipeline(dg._case_text(traccia, ""), analysis)
    analysis["route"] = route["route"]
    v2 = feature_flags.enabled(dg.CASE_ANALYSIS_FLAG)
    fusion = v2 and feature_flags.enabled(dg._CASE_POOL_FUSION_FLAG)
    store = article_text.ArticleStore()
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        select = dg._select_articles_fusion if fusion else (dg._select_articles_v2 if v2 else dg._select_articles)
        picked = select(session, driver, NEO4J_DATABASE, traccia, "", analysis, store=store)
        picked = dg._add_method_candidates(session, driver, NEO4J_DATABASE, analysis, picked, store=store)
        picked = dg._add_regime_candidates(session, driver, NEO4J_DATABASE, analysis, picked, store=store)
    return list(dict.fromkeys(flow._label(flow._key(r["_article"])) for r in picked.get("article_rows") or []
                              if r.get("_article")))


class Cases:
    """Per case, once a run: the state (sentences), the meaning ranking, the retrieval pool -- thread-safe."""

    def __init__(self, cases: Dict[str, str], notes: Sequence[Dict[str, Any]], with_meaning: bool,
                 with_retrieval: bool, retrieve: Callable[[str], List[str]]):
        self.cases, self.notes = cases, list(notes)
        self.with_meaning, self.with_retrieval, self.retrieve = with_meaning, with_retrieval, retrieve
        self._lock = threading.Lock()
        self._locks: Dict[Tuple[str, str], threading.Lock] = {}
        self._held: Dict[Tuple[str, str], Any] = {}
        self.retrieval_seconds: Dict[str, float] = {}

    def _once(self, what: str, cid: str, make: Callable[[], Any]) -> Any:
        with self._lock:
            lock = self._locks.setdefault((what, cid), threading.Lock())
        with lock:
            if (what, cid) not in self._held:
                self._held[(what, cid)] = make()
            return self._held[(what, cid)]

    def state(self, cid: str) -> Dict[str, Any]:
        return self._once("state", cid, lambda: case_state(self.cases[cid]))

    def meaning(self, cid: str) -> Dict[str, Any]:
        """{rito, pool, sims {id: sim}, top [ids], error} -- NOTES_BY_MEANING's own functions on the case."""
        def make() -> Dict[str, Any]:
            from src.rag import distinction_notes as dn
            st = fresh(self.state(cid))
            rito = dn.case_rito(st)
            pool = rito_pool(self.notes, rito)
            top = dn.meaning_top(st, pool) if pool else []
            rec = dn.meaning_run(st)
            return {"rito": rito, "pool": [str(n["id"]) for n in pool], "sims": dict(rec.get("sims") or {}),
                    "top": top, "error": str(rec.get("error") or "")}
        return self._once("meaning", cid, make)

    def pool(self, cid: str) -> Dict[str, Any]:
        def make() -> Dict[str, Any]:
            t0 = time.time()
            try:
                labels, error = self.retrieve(self.cases[cid]), ""
            except Exception as exc:        # noqa: BLE001 -- no pool: said in the pair
                labels, error = [], f"{type(exc).__name__}: {exc}"[:200]
            self.retrieval_seconds[cid] = round(time.time() - t0, 2)
            return {"labels": labels, "error": error}
        return self._once("pool", cid, make)


# --- per note and case ------------------------------------------------------------------------------------------------

class Transient(Exception):
    """A timeout or a transport error: no verdict."""


def judge(notes: Sequence[Dict[str, Any]], base: Dict[str, Any], call: Optional[Callable] = None
          ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(the state the check ran in, {note id: NOTE_FACTS_EACH's entry}) -- facts_each on these notes (one, or a case's
    batch), as the answer calls it; a failed or late call raises Transient."""
    from src.rag import distinction_notes as dn
    st = fresh(base)
    dn.begin(st)
    dn.facts_each(st, list(notes), [], call=call)
    run = dn.each_run(st)
    if run.get("failed"):
        raise Transient(str(run.get("error") or dn.FACTS_FAILED))
    return st, {str(n["id"]): dict(run["per_note"].get(str(n["id"])) or {}) for n in notes}


def judged(notes: Sequence[Dict[str, Any]], base: Dict[str, Any], call: Optional[Callable] = None,
           sleep: Callable[[float], None] = time.sleep) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], str, int]:
    """judge with RETRIES more tries after a pause (BACKOFF_S): (state, entries, error, tries)."""
    error = ""
    for attempt in range(RETRIES + 1):
        if attempt:
            sleep(BACKOFF_S[min(attempt - 1, len(BACKOFF_S) - 1)])
        try:
            st, got = judge(notes, base, call)
            return st, got, "", attempt + 1
        except Transient as exc:
            error = str(exc)
        except Exception as exc:        # noqa: BLE001 -- a transport error the call did not catch
            error = f"{type(exc).__name__}: {exc}"[:200]
    return None, {}, error, RETRIES + 1


def _piece(sid: str, texts: Dict[str, str], quotes: bool) -> Dict[str, Any]:
    return {"quote": texts.get(sid, "")[:QUOTE_CHARS]} if quotes and sid in texts else {}


def result_of(note: Dict[str, Any], pair: Dict[str, Any], st: Dict[str, Any], entry: Dict[str, Any],
              ctx: "Context", seconds: float) -> Dict[str, Any]:
    """One pair's record from NOTE_FACTS_EACH's entry: facts, not_facts, applies and why (match's reason string), the
    branches (branch_record) and the lead; the candidate readings when asked."""
    from src.rag import distinction_notes as dn
    from src.rag.feature_flags import enabled as flag
    nid = str(note["id"])
    texts = dict(dn._case_sentences(st))
    applies = bool(entry.get("applies"))    # facts_each's, by each_decide (an unanswered note: «non risposto»)
    why = "" if applies else dn.FACTS_WHY + str(entry.get("why") or dn.FACTS_UNSEEN)    # match()'s reason string
    facts = [{"i": k, "met": v != dn.NO, "piece": v if v != dn.NO else None,
              **(_piece(v, texts, ctx.quotes) if v != dn.NO else {})} for k, v in (entry.get("facts") or {}).items()]
    not_facts = [{"i": k, "met": v != dn.NO, "piece": v if v != dn.NO else None,
                  **(_piece(v, texts, ctx.quotes) if v != dn.NO else {})}
                 for k, v in (entry.get("not_facts") or {}).items()]
    branches: List[Dict[str, Any]] = []
    chosen = None
    lead: List[str] = []
    bound: List[str] = []
    if dn.branches_of(note):
        st[dn.EACH_RUN]["per_note"][nid] = dict(entry)
        rec = dn.branch_record(st, [note] if applies else [], {"why": {nid: why}})
        per = (rec.get("per_note") or {}).get(nid) or {}
        for bid, b in (per.get("branches") or {}).items():
            branches.append({"id": bid, "met": bool(b.get("met")),
                             "when": [{"i": w, "met": s != dn.NO, "piece": s if s != dn.NO else None,
                                       **(_piece(s, texts, ctx.quotes) if s != dn.NO else {})}
                                      for w, s in (b.get("when") or {}).items()]})
        chosen = per.get("chosen")
        if applies:
            lead = list(rec.get("lead") or [])
            bound = [x["lead"] for x in (rec.get("bound") or {}).get("leads") or []]
    if applies and not lead and dn.note_lead():
        lead = dn.lead_labels([note])
    out: Dict[str, Any] = {"note": nid, "case": pair["case"], "kind": pair["kind"], "status": OK,
                           "candidate": {"by_meaning": ctx.by_meaning(nid, pair["case"]),
                                         "by_groups": ctx.by_groups(note, pair["case"])},
                           "facts": facts, "not_facts": not_facts, "applies": applies, "why": why,
                           "branches": branches, "chosen": chosen, "expected": pair.get("expected"), "lead": lead,
                           **({"bound": bound} if bound else {}),
                           "lead_fixed": bool(applies and lead and flag("NOTE_LEAD_ONLY", False)),
                           "seconds": round(seconds, 2)}
    return out


def error_of(pair: Dict[str, Any], error: str, seconds: float, tries: int) -> Dict[str, Any]:
    return {"note": pair["note"], "case": pair["case"], "kind": pair["kind"], "status": ERROR, "error": error,
            "tries": tries, "expected": pair.get("expected"), "seconds": round(seconds, 2)}


class Context:
    def __init__(self, notes: Dict[str, Dict[str, Any]], cases: Cases, quotes: bool, call: Optional[Callable],
                 sleep: Callable[[float], None]):
        self.notes, self.cases, self.quotes, self.call, self.sleep = notes, cases, quotes, call, sleep

    def by_meaning(self, nid: str, cid: str) -> Optional[Dict[str, Any]]:
        if not self.cases.with_meaning:
            return None
        from src.rag import distinction_notes as dn
        got = self.cases.meaning(cid)
        if got["error"]:
            return {"rank": None, "sim": None, "passes": False, "error": got["error"]}
        if nid not in got["pool"]:
            return {"rank": None, "sim": None, "passes": False, "rito": got["rito"] or None}
        order = {k: i for i, k in enumerate(got["pool"])}
        ranked = sorted((k for k in got["sims"] if k in order), key=lambda k: (-got["sims"][k], order[k]))
        sim = got["sims"].get(nid)
        return {"rank": ranked.index(nid) + 1 if nid in ranked else None,
                "sim": round(float(sim), 4) if sim is not None else None, "passes": nid in got["top"],
                "pool": len(got["pool"]), "top_n": dn.meaning_top_n(), "min": dn.meaning_min()}

    def by_groups(self, note: Dict[str, Any], cid: str) -> Optional[Dict[str, Any]]:
        if not self.cases.with_retrieval:
            return None
        from src.rag import distinction_notes as dn
        got = self.cases.pool(cid)
        need = int(note.get("min_groups") or 1)
        met = dn.groups_hit(note, got["labels"])
        return {"groups_met": met, "min_groups": need, "passes": met >= need, "pool": len(got["labels"]),
                **({"error": got["error"]} if got["error"] else {})}

    def unit(self, pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """One check: the pairs of one case (one pair, or with --batch-as-production the case's batch)."""
        t0 = time.time()
        cid = pairs[0]["case"]
        try:
            base = self.cases.state(cid)
        except Exception as exc:        # noqa: BLE001 -- the case not split: each pair an error
            return [error_of(p, f"sentences: {type(exc).__name__}: {exc}"[:200], time.time() - t0, 0) for p in pairs]
        notes = list({p["note"]: self.notes[p["note"]] for p in pairs}.values())
        st, got, error, tries = judged(notes, base, self.call, self.sleep)
        each = (time.time() - t0) / max(1, len(notes))
        if error or st is None:
            return [error_of(p, error, each, tries) for p in pairs]
        out = []
        for p in pairs:
            one = fresh(st)
            from src.rag import distinction_notes as dn
            dn.begin(one)
            run = dn.each_run(one)
            run["judged"] = [p["note"]]
            run["per_note"] = {p["note"]: dict(got[p["note"]])}
            try:
                r = result_of(self.notes[p["note"]], p, one, got[p["note"]], self, each)
                if tries > 1:           # asked again after a timeout or a transport error
                    r["tries"] = tries
                out.append(r)
            except Exception as exc:    # noqa: BLE001 -- the record not built: an error, said
                out.append(error_of(p, f"{type(exc).__name__}: {exc}"[:200], each, tries))
        return out


# --- the summary and the report -----------------------------------------------------------------------------------------

def _rate(n: int, d: int) -> Optional[float]:
    return round(n / d, 4) if d else None


def summarize(results: Sequence[Dict[str, Any]], planned: Dict[str, Any], loaded: Dict[str, Any],
              settings: Dict[str, Any], retrieval_seconds: Dict[str, float]) -> Dict[str, Any]:
    per: Dict[str, Dict[str, Any]] = {}
    for r in results:
        n = per.setdefault(r["note"], {"own": 0, "applied": 0, "missed_by_fact": {}, "own_missed_cases": [],
                                       "other": 0, "wrongly_applied": 0, "hits_on_other_by_fact": {},
                                       "other_applied_cases": [], "branch": {"right": 0, "wrong": 0, "none_chosen": 0,
                                                                             "several_met": 0},
                                       "branch_rows": [], "errors": 0, "error_cases": [], "fact_hits": {},
                                       "pairs_ok": 0, "candidate_by_meaning": {"own": 0, "passes": 0},
                                       "candidate_by_groups": {"own": 0, "passes": 0}, "own_cases": [],
                                       "other_cases": []})
        n[f"{r['kind']}_cases"].append(r["case"])
        if r["status"] != OK:
            n["errors"] += 1
            n["error_cases"].append(r["case"])
            continue
        n["pairs_ok"] += 1
        for f in r["facts"] + r["not_facts"]:
            n["fact_hits"][f["i"]] = n["fact_hits"].get(f["i"], 0) + (1 if f["met"] else 0)
        if r["kind"] == OWN:
            n["own"] += 1
            if r["applies"]:
                n["applied"] += 1
            else:
                n["own_missed_cases"].append(r["case"])
            for f in r["facts"]:
                n["missed_by_fact"][f["i"]] = n["missed_by_fact"].get(f["i"], 0) + (0 if f["met"] else 1)
            for f in r["not_facts"]:
                if f["met"]:
                    n["missed_by_fact"][f["i"]] = n["missed_by_fact"].get(f["i"], 0) + 1
            if r.get("expected") is not None or r["branches"]:
                met = [b["id"] for b in r["branches"] if b["met"]]
                state = "right" if r["chosen"] is not None and r["chosen"] == r.get("expected") else \
                    "wrong" if r["chosen"] is not None else "several_met" if len(met) >= 2 else "none_chosen"
                n["branch"][state] += 1
                if state != "right":
                    n["branch_rows"].append({"case": r["case"], "expected": r.get("expected"), "chosen": r["chosen"],
                                             "met": met, "when": {b["id"]: {w["i"]: w["piece"] or "no"
                                                                            for w in b["when"]}
                                                                  for b in r["branches"]}})
            for key, name in (("by_meaning", "candidate_by_meaning"), ("by_groups", "candidate_by_groups")):
                cand = (r.get("candidate") or {}).get(key)
                if cand is not None:
                    n[name]["own"] += 1
                    n[name]["passes"] += 1 if cand.get("passes") else 0
        else:
            n["other"] += 1
            if r["applies"]:
                n["wrongly_applied"] += 1
                n["other_applied_cases"].append({"case": r["case"], "chosen": r["chosen"]})
                for f in r["facts"]:
                    if f["met"]:
                        n["hits_on_other_by_fact"][f["i"]] = n["hits_on_other_by_fact"].get(f["i"], 0) + 1
    for n in per.values():
        n["never_met"] = sorted(k for k, v in n["fact_hits"].items() if v == 0 and n["pairs_ok"])
        n["always_met"] = sorted(k for k, v in n["fact_hits"].items() if v == n["pairs_ok"] and n["pairs_ok"])
    ok = [r for r in results if r["status"] == OK]
    own = [r for r in ok if r["kind"] == OWN]
    other = [r for r in ok if r["kind"] == OTHER]
    with_branch = [r for r in own if r.get("expected") is not None]
    meaning = [r for r in own if (r.get("candidate") or {}).get("by_meaning") is not None]
    groups = [r for r in own if (r.get("candidate") or {}).get("by_groups") is not None]
    return {
        "settings": settings,
        "notes": {"loaded": loaded["loaded"], "skipped": loaded["skipped"], "mapped_run": len(per),
                  "not_mapped": planned["not_mapped"], "note_unknown": planned["note_unknown"]},
        "cases_missing": planned["case_missing"],
        "totals": {"pairs": len(results), "ok": len(ok), "errors": len(results) - len(ok), "own": len(own),
                   "other": len(other)},
        "rates": {"applies_on_own": _rate(sum(1 for r in own if r["applies"]), len(own)),
                  "right_branch_on_own": _rate(sum(1 for r in with_branch if r["chosen"] == r["expected"]),
                                               len(with_branch)),
                  "applies_on_other": _rate(sum(1 for r in other if r["applies"]), len(other)),
                  "candidate_by_meaning_on_own": _rate(sum(1 for r in meaning if r["candidate"]["by_meaning"]
                                                           .get("passes")), len(meaning)) if meaning else None,
                  "candidate_by_groups_on_own": _rate(sum(1 for r in groups if r["candidate"]["by_groups"]
                                                          .get("passes")), len(groups)) if groups else None},
        "seconds": {"pairs": round(sum(float(r.get("seconds") or 0) for r in results), 2),
                    "per_pair": _rate(sum(float(r.get("seconds") or 0) for r in ok), len(ok)) if ok else None,
                    **({"retrieval_per_case": dict(sorted(retrieval_seconds.items()))} if retrieval_seconds
                       else {})},
        "per_note": per,
    }


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def report_md(summary: Dict[str, Any]) -> str:
    s, t, r, per = summary["settings"], summary["totals"], summary["rates"], summary["per_note"]
    pct = (lambda x: "-" if x is None else f"{x * 100:.1f}%")
    lines = ["# Notes self-test", "", "## Settings", ""]
    lines += [f"- {k}: {'; '.join(str(x) for x in v) if isinstance(v, list) else v}" for k, v in s.items()]
    lines += ["", f"Notes loaded: {summary['notes']['loaded']}, skipped by the loader: "
                  f"{len(summary['notes']['skipped'])}" + (" (" + ", ".join(f"{x['id'] or x.get('file', '')}: "
                                                                             f"{x['why']}" for x in
                                                                             summary['notes']['skipped']) + ")"
                                                           if summary['notes']['skipped'] else ""),
              f"Pairs run: {t['pairs']} ({t['own']} own, {t['other']} other); errors: {t['errors']}", "",
              "## Rates", "",
              f"- applies on its own cases: {pct(r['applies_on_own'])}",
              f"- right branch on its own cases: {pct(r['right_branch_on_own'])}",
              f"- applies on other cases: {pct(r['applies_on_other'])}",
              f"- candidate by meaning on its own cases: {pct(r['candidate_by_meaning_on_own'])}"
              + ("" if r["candidate_by_meaning_on_own"] is not None else " (not asked)"),
              f"- candidate by groups on its own cases: {pct(r['candidate_by_groups_on_own'])}"
              + ("" if r["candidate_by_groups_on_own"] is not None else " (not asked)"), ""]
    fail = [(nid, n) for nid, n in per.items() if n["own"] and n["applied"] < n["own"]]
    fail.sort(key=lambda x: (x[1]["applied"] / x[1]["own"], -x[1]["own"], x[0]))
    rows = []
    for nid, n in fail:
        worst = max(n["missed_by_fact"].items(), key=lambda kv: (kv[1], -int(kv[0][1:] or 0)), default=("-", 0))
        rows.append((nid, n["own"], n["applied"], f"{worst[0]} ({worst[1]})", ", ".join(n["own_missed_cases"])))
    lines += ["## Notes that fail on their own cases", ""]
    lines += _table(("note", "own cases", "applied", "fact failed most", "cases"), rows) if rows else ["None."]
    wrong = [(nid, n) for nid, n in per.items() if n["wrongly_applied"]]
    wrong.sort(key=lambda x: (-x[1]["wrongly_applied"], x[0]))
    lines += ["", "## Notes that apply where they must not", ""]
    lines += _table(("note", "other cases", "wrongly applied", "cases", "branch chosen"),
                    [(nid, n["other"], n["wrongly_applied"], ", ".join(x["case"] for x in n["other_applied_cases"]),
                      ", ".join(str(x["chosen"] or "-") for x in n["other_applied_cases"])) for nid, n in wrong]) \
        if wrong else ["None."]
    brows = [(nid, b["case"], b["expected"] or "-", b["chosen"] or "-",
              "; ".join(f"{bid}: " + ", ".join(f"{w}={v}" for w, v in ws.items()) for bid, ws in b["when"].items()))
             for nid, n in per.items() for b in n["branch_rows"]]
    lines += ["", "## Wrong or missing branches", ""]
    lines += _table(("note", "case", "expected", "chosen", "when facts"), brows) if brows else ["None."]
    frows = [(nid, ", ".join(n["never_met"]) or "-", ", ".join(n["always_met"]) or "-", n["pairs_ok"])
             for nid, n in per.items() if n["never_met"] or n["always_met"]]
    lines += ["", "## Facts that never match and facts that always match", ""]
    lines += _table(("note", "never met (dead)", "always met (separates nothing)", "pairs"), frows) if frows \
        else ["None."]
    erows = [(nid, n["errors"], ", ".join(n["error_cases"])) for nid, n in per.items() if n["errors"]]
    if erows:
        lines += ["", "## Errors (out of the rates)", ""] + _table(("note", "errors", "cases"), erows)
    lines += ["", "## Not run", "",
              "Notes not mapped: " + (", ".join(summary["notes"]["not_mapped"]) or "none"),
              "Notes in the map, not loaded: " + (", ".join(summary["notes"]["note_unknown"]) or "none"),
              "Cases missing: " + (", ".join(f"{x['case']} ({x['note']}, {x['kind']})"
                                             for x in summary["cases_missing"]) or "none"), ""]
    return "\n".join(lines)


# --- the run ----------------------------------------------------------------------------------------------------------

def settings_now(forced: Sequence[str], batch: Optional[int], args: Optional[argparse.Namespace] = None
                 ) -> Dict[str, Any]:
    from src.rag import ai_chat, distinction_notes as dn
    from src.rag.feature_flags import enabled as flag
    out: Dict[str, Any] = {"model": str((getattr(ai_chat, "_chat_kwargs", {}) or {}).get("model")
                                        or os.getenv("LLM_MODEL") or "")}
    out["DISTINCTION_NOTES"] = dn.mode()
    for k in SWITCHES[1:]:
        out[k] = bool(flag(k, k in ("DETERMINISTIC_CALLS",)))
    for k in SETTINGS:
        out[k] = os.getenv(k) if os.getenv(k) not in (None, "") else "default"
    out["READING_STORE"] = "off (this tool)"
    out["batching"] = f"as production, {batch} notes a call" if batch else "one note a call"
    if args is not None:
        out["options"] = ", ".join(x for x, on in (("--with-meaning", args.with_meaning),
                                                   ("--with-retrieval", args.with_retrieval),
                                                   ("--quotes", args.quotes)) if on) or "none"
    warn = []
    if dn.mode() == "off":
        warn.append("DISTINCTION_NOTES is off in this env: the answer applies no note")
    if args is not None and args.with_meaning and not out.get("NOTES_BY_MEANING"):
        warn.append("NOTES_BY_MEANING is off in this env: the meaning ranking is what it would give if on")
    if forced:
        out["forced_on_for_this_tool"] = list(forced)
        warn += [f"{k} is off in this env: switched on for this tool" for k in forced]
    if warn:
        out["warnings"] = warn
    return out


def main(argv: Optional[Sequence[str]] = None, call: Optional[Callable] = None,
         retrieve: Optional[Callable[[str], List[str]]] = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", default="")
    ap.add_argument("--notes", default="", help="a notes folder (default: the env's NOTES_DIR)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--with-meaning", action="store_true")
    ap.add_argument("--with-retrieval", action="store_true")
    ap.add_argument("--quotes", action="store_true")
    ap.add_argument("--batch-as-production", type=int, default=None, metavar="N")
    ap.add_argument("--force", action="store_true", help="start even with a repeat_run.py running")
    args = ap.parse_args(argv)
    try:
        load_env(args.env)
        why = forbidden_out(args.out)
        if why:
            raise Refused(why)
        running = repeat_runs()
        if running and not args.force:
            raise Refused("a repeat_run.py is running (--force to start anyway): " + "; ".join(running))
        return run(args, call, retrieve, sleep)
    except Refused as exc:
        say(f"refused: {exc}")
        return 2


def run(args: argparse.Namespace, call: Optional[Callable], retrieve: Optional[Callable[[str], List[str]]],
        sleep: Callable[[float], None]) -> int:
    store_off()
    forced = []
    if os.getenv("NOTE_FACTS_EACH", "").strip().lower() not in ("1", "true", "yes", "on"):
        os.environ["NOTE_FACTS_EACH"] = "true"     # the check under test; the answer runs it only with this on
        forced.append("NOTE_FACTS_EACH")
    from src.rag import distinction_notes as dn
    batch = args.batch_as_production
    if batch:
        dn.EACH_BATCH = max(1, int(batch))       # this process only
        if dn.PER_CALL_RANGE[0] <= int(batch) <= dn.PER_CALL_RANGE[1]:      # 79.19.40.64: the setting too
            os.environ[dn.PER_CALL_SETTING] = str(int(batch))
        else:                                   # beyond the setting's range: EACH_BATCH alone, as before
            os.environ.pop(dn.PER_CALL_SETTING, None)
        os.environ[dn.JUDGE_MAX_SETTING] = "100000"    # every note of the case judged: the cap is a selection, not a check
    where = args.notes or dn.notes_dir()
    got = dn.folder_notes(where)
    loaded = {"loaded": len(got["notes"]), "data": got["data"], "folder": got["folder"],
              "replaced": got["replaced"], "skipped": [{"id": x["id"], "file": x.get("file", ""), "why": x["why"]}
                                                       for x in got["skipped"]]}
    say({"notes_loaded": loaded["loaded"], "from_data_file": loaded["data"], "from_folder": loaded["folder"],
         "replaced": loaded["replaced"], "skipped": len(loaded["skipped"]), "folder": where})
    for x in loaded["skipped"]:
        say({"skipped": x})
    notes = {str(n["id"]): n for n in got["notes"]}
    served = list(got["notes"])
    dn.notes = lambda: list(served)     # this process: the answer's note lookups (branch_record) read --notes
    cases, _ = load_cases(args.cases)
    mapping = load_map(args.map)
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    planned = plan(got["notes"], cases, mapping, only, args.limit)
    pairs = planned["pairs"]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, RESULTS)
    kept: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if args.resume and os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("status") == OK:
                    kept[(str(r["note"]), str(r["case"]), str(r["kind"]))] = r
    todo = [p for p in pairs if pair_key(p) not in kept]
    settings = settings_now(forced, batch, args)
    say({"pairs": len(pairs), "to_run": len(todo), "resumed": len(pairs) - len(todo), "workers": args.workers,
         "not_mapped": len(planned["not_mapped"]), "cases_missing": len(planned["case_missing"])})
    cache = Cases(cases, got["notes"], args.with_meaning, args.with_retrieval, retrieve or default_retrieve)
    ctx = Context(notes, cache, args.quotes, call, sleep)
    if batch:
        by_case: Dict[str, List[Dict[str, Any]]] = {}
        for p in todo:
            by_case.setdefault(p["case"], []).append(p)
        units = list(by_case.values())
    else:
        units = [[p] for p in todo]
    order = {pair_key(p): i for i, p in enumerate(pairs)}
    done: Dict[Tuple[str, str, str], Dict[str, Any]] = dict(kept)
    with open(path, "w", encoding="utf-8") as fh:       # the kept verdicts first, in the plan's order
        for p in pairs:
            if pair_key(p) in kept:
                fh.write(json.dumps(kept[pair_key(p)], ensure_ascii=False) + "\n")
    lock = threading.Lock()
    pending: Dict[int, Dict[str, Any]] = {}
    nxt = [0]
    new_order = [pair_key(p) for p in todo]
    t0 = time.time()
    count = [0]
    estimated = [False]

    def flush(fh_) -> None:             # results written in the plan's order, as soon as the ones before are done
        while nxt[0] < len(new_order) and nxt[0] in pending:
            fh_.write(json.dumps(pending.pop(nxt[0]), ensure_ascii=False) + "\n")
            nxt[0] += 1
        fh_.flush()
    index = {k: i for i, k in enumerate(new_order)}
    with open(path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(ctx.unit, u) for u in units]
        for f in as_completed(futs):
            for r in f.result():
                with lock:
                    done[pair_key(r)] = r
                    pending[index[pair_key(r)]] = r
                    count[0] += 1
                    flush(fh)
                    if not estimated[0] and count[0] >= min(ESTIMATE_AFTER, len(todo)):
                        estimated[0] = True
                        per = (time.time() - t0) / count[0]
                        say({"estimate_s": round(per * (len(todo) - count[0]), 1), "from_pairs": count[0],
                             "per_pair_s": round(per, 2)})
                    if count[0] % PROGRESS_EVERY == 0:
                        say({"progress": count[0], "of": len(todo), "seconds": round(time.time() - t0, 1)})
    results = sorted(done.values(), key=lambda r: order.get(pair_key(r), 10 ** 9))
    with open(path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(results, planned, loaded, settings, cache.retrieval_seconds)
    with open(os.path.join(args.out, SUMMARY), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, REPORT), "w", encoding="utf-8") as fh:
        fh.write(report_md(summary))
    say({"done": len(results), "errors": summary["totals"]["errors"], "rates": summary["rates"],
         "seconds": round(time.time() - t0, 1), "store_touched": len(STORE_TOUCHED)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
