"""79.19.40.18 (part 2, READING_STORE, default true; READ_MERGE_N, default 1): the same case gets the same reading.

The model calls that read a case before retrieval -- the intake, the case frame (case_frame.read and the analysis'
own frame), the first read and its top-up, the fact signals, the fact issues and their renaming, the case analysis
(and the structured analysis' two calls), the distill bullets that write the fusion's search queries -- are stored on
a first turn, under STATE_DIR/reading_store/<key>.json. The key: a hash of the build version (src/version.py) and the
case text normalised (normalise: line ends, trailing tabs and every run of white space as one space, the quote and
apostrophe forms as one). A later first turn with the same key reuses them: through() returns the stored reply and
makes no call. Inside an entry each call is found by its step and a hash of its own input, normalised the same way
(79.19.40.19), so a call whose input changed in its words is made (and logged: reading_store miss, its step).

  open(text, first_turn)   at the request's intake: a first turn binds the entry (loaded: a hit; none: a miss); a
                           follow-up binds none (nothing read, nothing written). Logged: reading_store {result, key}.
  through(step, inputs, call)
                           at each call: the stored reply (a hit), else the call; READ_MERGE_N above 1: the call made N
                           times at once and the N replies merged (merge: the union of every list -- what feeds a search
                           --, the majority of every single value -- role, stage, rito, side --, ties to the first
                           reading); what each reading contributed logged (reading_merge).
  finish()                 when the first read is taken (after retrieval): the entry written when any call was made and
                           no step went missing (channel_guard), then unbound.
  status(sid)              what the session's last first turn did: hit / partial (stored, some input changed: those
                           calls made) / miss / follow_up / off -- for the article
                           trace and scripts/repeat_check.py.

A new build never reuses an old entry: the version is in the key and in the entry (checked when loaded); an unknown
version (no VERSION file) stores nothing. scripts/reading_store.py lists, shows and clears the entries.

79.19.40.22 (READING_STORE_ACROSS_BUILDS, default false -- a test copy's setting, never set on live): the key leaves
out the build version (ACROSS_BUILD in its place), so a test copy runs two builds on one stored reading. Each stored
call keeps a hash of its step's prompt (the messages' system part: prompt_of; fact_signals' its extraction prompt),
and the entry the steps' hashes («prompts»). Another build's entry is reused step by step while each step's prompt
hash is one the entry holds for it; the first step whose prompt changed (or whose hash the entry lacks) refuses the
entry: from that step on every call is made, the turn's status «refused» {step, why, from_build}, a warning logged.
Another build's entry is never written over (finish: not saved). The steps reused before the refusal had their
prompts unchanged."""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _enabled

import builtins as _builtins
_builtin_open = _builtins.open          # «open» below is the store's own verb

logger = logging.getLogger(__name__)

FLAG = "READING_STORE"
ACROSS_FLAG = "READING_STORE_ACROSS_BUILDS"      # 79.19.40.22: a test copy's setting -- never set on live
ACROSS_BUILD = "across-builds"                  # the key's build part when it is on
MERGE_SETTING = "READ_MERGE_N"
MERGE_MAX = 5
OWN_SID = "reading-"            # the session bound for a case read with none (a script, a sim): the worker threads find
                                # the entry by it
MAX_BOUND = 200                 # entries held for requests at once, at most
FOLDER = "reading_store"
EVENT = "reading_store"
MERGE_EVENT = "reading_merge"
HIT, MISS, PARTIAL, FOLLOW_UP, OFF = "hit", "miss", "partial", "follow_up", "off"
REFUSED = "refused"             # 79.19.40.22: another build's entry, a step's prompt changed
# the steps stored (their names in the entry and the log)
STEPS = ("intake", "case_frame", "frame", "first_read", "first_read_topup", "fact_signals", "fact_issues",
         "fact_issues_rename", "case_analysis", "structured_facts", "structured_grid", "distill",
         "read_procedural")     # 79.19.40.35 (part 2, READ_PROCEDURAL)

_DOUBLE = "“”„‟«»″〝〞"
_SINGLE = "‘’‚‛‹›′´`"
_QUOTES = str.maketrans({**{c: '"' for c in _DOUBLE}, **{c: "'" for c in _SINGLE}})
# the item keys a list's dicts are told apart by (merge), in this order
_ITEM_KEYS = ("nome", "name", "testo", "text", "article", "articolo", "fatto", "claim", "label")

_LOCK = threading.Lock()
_ACTIVE: "contextvars.ContextVar[Optional[Entry]]" = contextvars.ContextVar("reading_entry", default=None)
_BY_SID: Dict[str, "Entry"] = {}           # the worker threads find the entry by the answer's session (answer_log)
_STATUS: Dict[str, Dict[str, Any]] = {}


def enabled() -> bool:
    return _enabled(FLAG, True)


_WARNED = {"across": False}


def across() -> bool:
    """79.19.40.22: READING_STORE_ACROSS_BUILDS (default false): the key leaves out the build version."""
    return _enabled(ACROSS_FLAG, False)


def merge_n() -> int:
    """READ_MERGE_N (default 1, at most MERGE_MAX): the readings a new entry is built from."""
    try:
        n = int(str(os.getenv(MERGE_SETTING) or "1").strip())
    except ValueError:
        logger.warning("%s=%r is not a number: 1", MERGE_SETTING, os.getenv(MERGE_SETTING))
        n = 1
    return max(1, min(MERGE_MAX, n))


def normalise(text: Any) -> str:
    """The case text as the key reads it: the quote and apostrophe forms as one, line ends, trailing tabs and every run
    of white space as one space."""
    return " ".join(str(text or "").translate(_QUOTES).split())


def version() -> str:
    from .. import version as _version
    return _version.current()


def key_of(text: Any, build: Optional[str] = None) -> str:
    """The entry's key: the build version (ACROSS_BUILD with READING_STORE_ACROSS_BUILDS on) and the case normalised."""
    build = (ACROSS_BUILD if across() else version()) if build is None else build
    return hashlib.sha256(f"{build}\n{normalise(text)}".encode("utf-8")).hexdigest()[:24]


def folder() -> str:
    from .. import state_paths
    return os.path.join(state_paths.state_dir(), FOLDER)


def path_of(key: str) -> str:
    return os.path.join(folder(), f"{re.sub(r'[^0-9a-f]', '', key)}.json")


def inputs_of(messages: Sequence[Any]) -> str:
    """A call's input as one text: each message's kind and content."""
    out = []
    for m in messages or []:
        out.append(f"{getattr(m, 'type', type(m).__name__)}:{getattr(m, 'content', m)}")
    return "\n".join(out)


def prompt_of(messages: Sequence[Any]) -> str:
    """79.19.40.22: a call's prompt -- its system messages' content, in order."""
    return "\n".join(str(getattr(m, "content", "")) for m in messages or [] if getattr(m, "type", "") == "system")


def prompt_hash(prompt: Any) -> str:
    """79.19.40.22: the prompt normalised as the case is (normalise), hashed."""
    return hashlib.sha256(normalise(prompt).encode("utf-8")).hexdigest()[:16]


def call_key(step: str, inputs: Any) -> str:
    """The step and a hash of its input normalised as the entry's key reads the case (normalise) -- 79.19.40.19 (item
    1): one notion of «same case», a paste that differs only in white space, line ends or quote forms finds every step
    (on .18 the input was hashed raw: 7 of 8 steps remade)."""
    text = inputs if isinstance(inputs, str) else json.dumps(inputs, ensure_ascii=False, sort_keys=True, default=str)
    return f"{step}:{hashlib.sha256(normalise(text).encode('utf-8')).hexdigest()[:16]}"


def _sid() -> str:
    from . import answer_log
    return answer_log.SID.get() or ""


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the step
        pass


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


class Entry:
    """One first turn's reading: stored (loaded from the file), fresh (made in this turn), and what was reused."""

    def __init__(self, key: str, build: str, text: str):
        self.key, self.version, self.text = key, build, text
        self.stored: Dict[str, Dict[str, Any]] = {}
        self.fresh: Dict[str, Dict[str, Any]] = {}
        self.hit = False
        self.other_build = ""               # 79.19.40.22: the build that wrote the entry, when another (ACROSS)
        self.refused: Dict[str, Any] = {}   # 79.19.40.22: {step, why} -- another build's entry no longer reused
        self.reused: List[str] = []
        self.made: List[str] = []
        self.lock = threading.Lock()

    def load(self) -> bool:
        try:
            with _builtin_open(path_of(self.key), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or data.get("key") != self.key or not isinstance(data.get("calls"), dict):
            return False
        if data.get("version") != self.version:
            if not across():
                return False
            self.other_build = str(data.get("version") or "")     # 79.19.40.22: checked step by step (through)
        self.stored = data["calls"]
        self.hit = bool(self.stored)
        return self.hit


def active() -> Optional[Entry]:
    """The entry bound to this request: by the answer's session when one is bound (answer_log: the worker threads carry
    it, a pool thread's leftover context never does), else this context's (a script, a test)."""
    sid = _sid()
    if sid:
        with _LOCK:
            return _BY_SID.get(sid)
    return _ACTIVE.get()


def _bind(entry: Optional[Entry]) -> None:
    sid = _sid()
    if sid:
        with _LOCK:
            if entry is None:
                _BY_SID.pop(sid, None)
            else:
                _BY_SID[sid] = entry
                while len(_BY_SID) > MAX_BOUND:         # a session never back: its entry not held for ever
                    _BY_SID.pop(next(iter(_BY_SID)))
        return
    _ACTIVE.set(entry)


def _set_status(result: str, **more: Any) -> None:
    with _LOCK:
        _STATUS[_sid()] = {"result": result, **more}


def status(sid: Optional[str] = None) -> Dict[str, Any]:
    """{"result": hit | miss | follow_up | off, ...} for the session's current request; {} when nothing opened."""
    with _LOCK:
        got = dict(_STATUS.get(_sid() if sid is None else sid) or {})
    entry = active() if sid is None else None
    if entry is not None:
        got.update(reused=len(entry.reused), made=len(entry.made))
    return got


def end(sid: Optional[str] = None) -> None:
    """A new request of the session: no entry left bound from the last one, its status cleared."""
    sid = _sid() if sid is None else str(sid or "")
    with _LOCK:
        _BY_SID.pop(sid, None)
        _STATUS.pop(sid, None)
    _ACTIVE.set(None)


def open(text: Any, first_turn: bool) -> Optional[Entry]:          # noqa: A001 -- the store's own verb
    """A first turn: the case's entry bound (a hit when stored for this build); a follow-up, the store off or no build
    version: none bound (logged)."""
    _bind(None)
    if not enabled():
        _set_status(OFF)
        return None
    if not first_turn:
        _set_status(FOLLOW_UP)
        _log(EVENT, {"result": FOLLOW_UP})
        return None
    build = version()
    if not build or build == "unknown":
        _set_status(OFF, why="no build version")
        _log(EVENT, {"result": OFF, "why": "no build version"})
        return None
    wide = across()
    if wide and not _WARNED["across"]:
        _WARNED["across"] = True
        logger.warning("reading_store: %s is on -- the key leaves out the build: a test copy's setting, never live",
                       ACROSS_FLAG)
    entry = Entry(key_of(text, ACROSS_BUILD if wide else build), build, normalise(text))
    from . import answer_log
    answer_log.install()                # the pools hand the session to their tasks (the API installs it at import)
    sid = answer_log.SID.get()
    if not sid or sid.startswith(OWN_SID):          # a script or a sim with no session bound: one for this case
        answer_log.SID.set(OWN_SID + entry.key[:12])
    entry.load()
    _bind(entry)
    result = HIT if entry.hit else MISS
    _set_status(result, key=entry.key, **({"from_build": entry.other_build} if entry.other_build else {}))
    _log(EVENT, {"result": result, "key": entry.key, "calls": len(entry.stored), "version": build,
                 **({"across": True, "from_build": entry.other_build} if wide else {})})
    return entry


def prompt_refusal(entry: Entry, step: str, digest: Optional[str]) -> str:
    """79.19.40.22: why another build's entry cannot answer the step ("" when it can): the step's prompt not given,
    the entry holding no hash for the step's calls, or none of them this build's."""
    held = [c for c in entry.stored.values() if isinstance(c, dict) and c.get("step") == step]
    if not held:
        return ""                   # the step was never stored: it is made, as on any build
    if digest is None:
        return "prompt not given"
    hashes = {c.get("prompt") for c in held}
    if None in hashes or "" in hashes:
        return "no prompt hash in the entry"
    return "" if digest in hashes else "prompt changed"


def refuse(entry: Entry, step: str, why: str) -> None:
    """79.19.40.22: another build's entry no longer reused, from this step on (status «refused», a warning)."""
    with entry.lock:
        if entry.refused:
            return
        entry.refused = {"step": step, "why": why}
    logger.warning("reading_store: the entry of build %s refused at %s: %s", entry.other_build, step, why)
    _log(EVENT, {"result": REFUSED, "key": entry.key, "step": step, "why": why, "from_build": entry.other_build})
    _set_status(REFUSED, key=entry.key, step=step, why=why, from_build=entry.other_build)


def through(step: str, inputs: Any, call: Callable[[], Any], prompt: Optional[str] = None) -> Any:
    """The stored reply of this step and input (a hit: no call), else call() -- READ_MERGE_N times, merged -- kept for
    the entry. No entry bound (a follow-up, the store off): call() as it is. 79.19.40.22: «prompt» the step's prompt,
    its hash kept with the call; another build's entry (READING_STORE_ACROSS_BUILDS) answers only while the step's
    prompt hash is one it holds (prompt_refusal), else it is refused from this step on."""
    entry = active()
    if entry is None:
        return call()
    key = call_key(step, inputs)
    digest = prompt_hash(prompt) if prompt is not None else None
    if entry.other_build and not entry.refused:
        why = prompt_refusal(entry, step, digest)
        if why:
            refuse(entry, step, why)
    got = (None if entry.refused else entry.stored.get(key)) or entry.fresh.get(key)
    if got is not None and "output" in got:
        with entry.lock:
            entry.reused.append(step)
        return _copy(got["output"])
    if entry.hit:
        _log(EVENT, {"result": MISS, "step": step, "key": entry.key, "why": "input not stored"})
    n = merge_n()
    if n <= 1:
        out = call()
        readings = 1
    else:
        out, readings = merged_readings(step, call, n)
    with entry.lock:
        entry.made.append(step)
        try:
            entry.fresh[key] = {"step": step, "output": _copy(out), "readings": readings,
                                **({"prompt": digest} if digest is not None else {})}
        except (TypeError, ValueError):
            logger.info("reading_store: %s not storable", step)
    return out


def merged_readings(step: str, call: Callable[[], Any], n: int) -> Tuple[Any, int]:
    """call() n times at once; the replies merged (merge), what each contributed logged. A reading that failed is left
    out; none back: the first failure raised."""
    from . import answer_log
    sid = answer_log.SID.get()
    entry = active()

    def one(_: int):
        token = answer_log.SID.set(sid)
        bound = _ACTIVE.set(None if sid else entry)
        try:
            return call()
        finally:
            _ACTIVE.reset(bound)
            answer_log.SID.reset(token)
    outs: List[Any] = []
    errors: List[BaseException] = []
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="reading") as pool:
        futures = [pool.submit(one, i) for i in range(n)]
        for fut in futures:                                 # in the order started: a fixed order, never arrival
            try:
                outs.append(fut.result())
            except Exception as exc:        # noqa: BLE001 -- a reading left out
                errors.append(exc)
    if not outs:
        raise errors[0]
    out, contributed = merge(outs)
    _log(MERGE_EVENT, {"step": step, "readings": len(outs), "failed": len(errors), "contributed": contributed})
    return out, len(outs)


# --- merging N readings ------------------------------------------------------------------------------------------------

def _canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _item_key(item: Any) -> str:
    if isinstance(item, dict):
        for k in _ITEM_KEYS:
            if str(item.get(k) or "").strip():
                return f"{k}={normalise(item[k]).lower()}"
    if isinstance(item, str):
        return normalise(item).lower()
    return _canon(item)


def _json_object(text: str) -> Any:
    m = re.search(r"[\[{].*[\]}]", text or "", re.DOTALL)
    if not m:
        raise ValueError("no JSON")
    return json.loads(m.group(0))


def merge(outs: Sequence[Any]) -> Tuple[Any, List[Dict[str, Any]]]:
    """N readings as one: lists the union (each item once, by its name or text; the first reading's order, then each
    new item where its reading put it), single values the majority (ties: the first reading's), dicts key by key.
    Replies that are text holding JSON merged as JSON and written back; other texts the majority. Also, per reading,
    what it contributed: {"added": items no earlier reading had, "outvoted": single values the majority set aside}."""
    contributed = [{"reading": i + 1, "added": 0, "outvoted": []} for i in range(len(outs))]
    if all(isinstance(o, str) for o in outs):
        try:
            parsed = [_json_object(o) for o in outs]
        except ValueError:
            parsed = None
        if parsed is not None:
            value = _merge_values(parsed, list(range(len(outs))), contributed, "")
            return json.dumps(value, ensure_ascii=False), contributed
    return _merge_values(list(outs), list(range(len(outs))), contributed, ""), contributed


def _merge_values(values: List[Any], who: List[int], contributed: List[Dict[str, Any]], path: str) -> Any:
    if not values:
        return None
    if all(isinstance(v, dict) for v in values):
        keys = list(dict.fromkeys(k for v in values for k in v))
        out = {}
        for k in keys:
            have = [(v[k], w) for v, w in zip(values, who) if k in v]
            out[k] = _merge_values([h for h, _ in have], [w for _, w in have], contributed, f"{path}.{k}" if path else k)
        return out
    if all(isinstance(v, list) for v in values):
        out: List[Any] = []
        seen: Dict[str, int] = {}
        for v, w in zip(values, who):
            for item in v:
                k = _item_key(item)
                if k in seen:
                    continue
                seen[k] = len(out)
                out.append(item)
                if w != who[0]:
                    contributed[w]["added"] += 1
        return out
    votes = Counter(_canon(v) for v in values)
    best = max(votes.values())
    winner = next(v for v in values if votes[_canon(v)] == best)       # ties: the earliest reading's
    for v, w in zip(values, who):
        if _canon(v) != _canon(winner):
            contributed[w]["outvoted"].append(path or "(risposta)")
    return winner


# --- the turn's end ----------------------------------------------------------------------------------------------------

# 79.19.40.45 (part 5): a read-only run (scripts/smoke_corpus.py line) -- the store read as ever, never written
_NO_WRITE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("reading_store_no_write", default=False)


class no_write:
    """with reading_store.no_write(): finish unbinds the turn's entry and writes nothing (logged «not_saved», why
    «read-only run»)."""

    def __enter__(self):
        self._token = _NO_WRITE.set(True)
        return self

    def __exit__(self, *exc):
        _NO_WRITE.reset(self._token)
        return False


def finish() -> Optional[str]:
    """The entry written (its path) when this turn made any call and no step went missing; then unbound. Never fails.
    79.19.40.45: inside no_write, nothing written."""
    entry = active()
    if entry is None:
        return None
    _bind(None)
    if _NO_WRITE.get():
        _log(EVENT, {"result": "not_saved", "key": entry.key, "why": "read-only run"})
        return None
    from . import channel_guard
    gone = channel_guard.seen()
    _set_status(REFUSED if entry.refused else (HIT if entry.hit and not entry.made else (PARTIAL if entry.hit else MISS)),
                key=entry.key, reused=len(entry.reused), made=len(entry.made),
                **({"missing": [g["step"] for g in gone]} if gone else {}), **entry.refused,
                **({"from_build": entry.other_build} if entry.other_build else {}))
    if not entry.fresh:
        return None
    if entry.other_build:           # 79.19.40.22: another build's entry is never written over
        _log(EVENT, {"result": "not_saved", "key": entry.key, "why": "another build's entry",
                     "from_build": entry.other_build})
        return None
    if gone:
        _log(EVENT, {"result": "not_saved", "key": entry.key, "why": "steps missing",
                     "steps": [g["step"] for g in gone]})
        return None
    try:
        os.makedirs(folder(), exist_ok=True)
        data = {"key": entry.key, "version": entry.version, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "text": entry.text[:400], "chars": len(entry.text), "readings": merge_n(),
                "calls": {**entry.stored, **entry.fresh}}
        prompts: Dict[str, List[str]] = {}          # 79.19.40.22: each step's prompt hashes
        for c in data["calls"].values():
            if isinstance(c, dict) and c.get("prompt"):
                prompts.setdefault(str(c.get("step")), [])
                if c["prompt"] not in prompts[str(c.get("step"))]:
                    prompts[str(c.get("step"))].append(c["prompt"])
        data["prompts"] = prompts
        if entry.key == key_of(entry.text, ACROSS_BUILD):
            data["across"] = True
        tmp = path_of(entry.key) + ".tmp"
        with _builtin_open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path_of(entry.key))
        _log(EVENT, {"result": "saved", "key": entry.key, "calls": len(data["calls"]), "steps": sorted(
            {c.get("step") for c in data["calls"].values()})})
        return path_of(entry.key)
    except Exception as exc:        # noqa: BLE001 -- the store never fails the answer
        logger.warning("reading_store: not written: %s", exc)
        return None


# --- the entries (scripts/reading_store.py) ------------------------------------------------------------------------------

def entries() -> List[Dict[str, Any]]:
    """Every entry: key, version, at, chars, calls, steps, the case's opening -- newest first."""
    out = []
    try:
        names = sorted(os.listdir(folder()))
    except OSError:
        return []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with _builtin_open(os.path.join(folder(), name), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        calls = data.get("calls") or {}
        out.append({"key": data.get("key") or name[:-5], "version": data.get("version") or "", "at": data.get("at") or "",
                    "chars": data.get("chars"), "calls": len(calls), "readings": data.get("readings", 1),
                    "steps": sorted({str(c.get("step")) for c in calls.values()}), "text": data.get("text") or ""})
    return sorted(out, key=lambda e: e["at"], reverse=True)


def show(key: str) -> Optional[Dict[str, Any]]:
    try:
        with _builtin_open(path_of(key), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clear(key: Optional[str] = None, other_builds: bool = False) -> int:
    """Remove one entry (key), the entries of builds other than this one (other_builds), or every entry. The count."""
    gone = 0
    for e in entries():
        if key and e["key"] != key:
            continue
        if other_builds and e["version"] == version():
            continue
        try:
            os.remove(path_of(e["key"]))
            gone += 1
        except OSError:
            pass
    return gone
