"""v60 (instrumentation): seconds, chat-model calls, embedding calls and graph queries per stage of one request.

    meter = stage_meter.Meter()
    with meter.active():
        meter.mark("select")            # every mark closes the stage before it
        ...
        meter.mark("grading")
        ...
    meter.stop(); meter.as_log()        # {"select_s": 12.3, "select_llm": 4, "select_graph": 31, ...}

A mark anywhere in the code (stage_meter.mark("fusion:distill")) acts on the request's active meter and is a no-op with
none, so library code can name its sub-steps without knowing who measures. The stages form a timeline: time and calls
between two marks go to the first; a name marked twice adds up.

v60h (11): each chat call also records itself (call(): the asking function, its seconds, input and output tokens,
its start from the meter's), so a stage's calls are listed one by one -- the retrieval line carries the analysis
stage's ("analysis_calls").

Counting: ai_chat._call_chat (and _call_chat_with_tools) calls count("llm"); the embedding model's embed_query and
embed_documents are wrapped once (count("embed")); graph queries are counted through counted(session) / counted(driver)
(each .run()). A call made on a worker thread (the graded check's batches) has no context of its own: it counts on the
meter last made active -- exact for one request at a time (the simulation), approximate under concurrent requests.
"""

import contextlib
import contextvars
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_ACTIVE: "contextvars.ContextVar[Optional[Meter]]" = contextvars.ContextVar("stage_meter", default=None)
_LAST: List[Optional["Meter"]] = [None]
_LOCK = threading.Lock()
_INSTALLED = [False]
_LISTENERS: List[Callable[[str], None]] = []     # v79.19.22: told each mark's name (progress.on_mark)
# v79.19.36 (E): the stages whose every graph query is logged, one line each («graph_query_timing»: its start in the
# stage, its run and fetch seconds, the step running it, its first characters) and kept on the meter (as_log's
# «<stage>_queries») -- Leonardo's 193 s inside rule_anchors had no timestamp to place them
TRACED_STAGES = ("rule_anchors",)
TRACED_QUERY_CHARS = 140
STEP: "contextvars.ContextVar[str]" = contextvars.ContextVar("stage_meter_step", default="")     # the flow's step
# 79.19.40.48.1 (part 1): the session (session()) -- every model call of one answer, wherever it is counted, with its
# exact start and end, and the meters made while it is open; read by session_calls() for the «stage_calls» line. A
# thread with no context of its own records on the session last opened (as a meter's calls fall back to _LAST).
_SESSION: "contextvars.ContextVar[Optional[Session]]" = contextvars.ContextVar("stage_meter_session", default=None)
_LAST_SESSION: List[Optional["Session"]] = [None]
END = "__end__"


def add_listener(fn: Callable[[str], None]) -> None:
    """v79.19.22: fn(name) on every mark of every meter, after it is recorded; a listener's failure is ignored."""
    if fn not in _LISTENERS:
        _LISTENERS.append(fn)


class Meter:
    def __init__(self, label: str = ""):
        self.label = label                  # 79.19.40.48.1: «round1», «first_read», «answer», «side» (stage_calls)
        self.marks: List[Tuple[float, str]] = []        # 79.19.40.48.1: (time, name) of every mark, in order
        self.ended: Optional[float] = None  # 79.19.40.48.1: a meter never stopped (the first read's): its end
        self.stages: Dict[str, Dict[str, float]] = {}
        self.order: List[str] = []
        self.current: Optional[str] = None
        self.started = time.time()
        self.t = self.started
        self.calls: List[Dict[str, Any]] = []
        self.queries: Dict[str, List[Dict[str, Any]]] = {}      # v79.19.36 (E): a traced stage's graph queries
        session = current_session()
        if session is not None:
            session.add_meter(self)

    def _bucket(self, name: str) -> Dict[str, float]:
        if name not in self.stages:
            self.stages[name] = {"s": 0.0, "llm": 0, "embed": 0, "graph": 0}
            self.order.append(name)
        return self.stages[name]

    def mark(self, name: str) -> None:
        now = time.time()
        with _LOCK:
            if self.current is not None:
                self._bucket(self.current)["s"] += now - self.t
            self.current, self.t = name, now
            self._bucket(name)
            self.marks.append((now, name))
        for fn in list(_LISTENERS):         # v79.19.22: the answer's progress (src/rag/progress.py)
            try:
                fn(name)
            except Exception:               # noqa: BLE001 -- a listener never fails a mark
                pass

    def count(self, kind: str, n: int = 1) -> None:
        with _LOCK:
            self._bucket(self.current or "other")[kind] += n

    def call(self, name: str, seconds: float, tokens_in: Optional[int], tokens_out: Optional[int],
             started: Optional[float] = None) -> None:
        with _LOCK:
            self.calls.append({"stage": self.current or "other", "call": name, "s": round(seconds, 1),
                               "in": tokens_in, "out": tokens_out,
                               "at": round((started or time.time() - seconds) - self.started, 1)})

    def stage_calls(self, stage: str) -> List[Dict[str, Any]]:
        return [{k: v for k, v in c.items() if k != "stage"} for c in self.calls if c["stage"] == stage]

    def stop(self) -> None:
        self.mark(END)
        with _LOCK:
            self.stages.pop(END, None)
            if END in self.order:
                self.order.remove(END)
            self.current = None

    def total(self, kind: str) -> float:
        return sum(b[kind] for b in self.stages.values())

    def as_log(self) -> Dict[str, Any]:
        """Flat keys, in stage order: <stage>_s, and <stage>_llm / _embed / _graph when not 0."""
        out: Dict[str, Any] = {}
        for name in self.order:
            b = self.stages[name]
            key = name.replace(":", "_").replace(" ", "_")
            out[f"{key}_s"] = round(b["s"], 1)
            for kind in ("llm", "embed", "graph"):
                if b[kind]:
                    out[f"{key}_{kind}"] = int(b[kind])
        out["total_s"] = round(sum(b["s"] for b in self.stages.values()), 1)
        if "analysis" in self.stages:            # v60h (11): the analysis stage's calls, one by one
            out["analysis_calls"] = self.stage_calls("analysis")
            out["analysis_tokens_in"] = sum(c["in"] or 0 for c in out["analysis_calls"])
            out["analysis_tokens_out"] = sum(c["out"] or 0 for c in out["analysis_calls"])
        out["total_llm"], out["total_embed"], out["total_graph"] = (int(self.total("llm")), int(self.total("embed")),
                                                                    int(self.total("graph")))
        for name, rows in self.queries.items():      # v79.19.36 (E)
            out[f"{name}_queries"] = list(rows)
        return out

    def traced(self) -> Optional[Tuple[str, float]]:
        """(the current stage, its start) when it is one of TRACED_STAGES, else None."""
        with _LOCK:
            return (self.current, self.t) if self.current in TRACED_STAGES else None

    def query(self, stage: str, entry: Dict[str, Any]) -> None:
        with _LOCK:
            self.queries.setdefault(stage, []).append(entry)

    @contextlib.contextmanager
    def active(self):
        install()
        token = _ACTIVE.set(self)
        _LAST[0] = self
        try:
            yield self
        finally:
            _ACTIVE.reset(token)


@contextlib.contextmanager
def own(meter: "Meter"):
    """A side task's own meter (a thread of its own: the first read), never the request's fallback (_LAST)."""
    token = _ACTIVE.set(meter)
    try:
        yield meter
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def side():
    """v79.10 (A5, review): a side task run inline that must not count on the request's meter (the family gate's
    shadow grading, interactive_flow): a fresh Meter, active for the task and the worker threads' fallback (_LAST)
    meanwhile -- the request's fallback restored after; yields it (its total("llm"))."""
    meter = Meter("side")
    last = _LAST[0]
    try:
        with meter.active():
            meter.mark("side")
            yield meter
    finally:
        _LAST[0] = last
        meter.stop()


def current() -> Optional[Meter]:
    return _ACTIVE.get() or _LAST[0]


def mark(name: str) -> None:
    meter = _ACTIVE.get()
    if meter is not None:
        meter.mark(name)


def call(name: str, seconds: float, tokens_in: Optional[int] = None, tokens_out: Optional[int] = None,
         started: Optional[float] = None, llm_name: Optional[str] = None) -> None:
    """v60h (11): one chat call on the request's meter (the active one, else the last made active); never fails.
    79.19.40.48.1: also on the open session (current_session), under llm_name -- the name the call's «llm_call» line
    gives it (ai_chat._stage_call), else name -- with the meter it was counted on."""
    meter = current()
    if meter is not None:
        try:
            meter.call(name, seconds, tokens_in, tokens_out, started)
        except Exception:
            pass
    session = current_session()
    if session is not None:
        try:
            session.record(meter, llm_name or name, seconds, tokens_in, tokens_out, started)
        except Exception:       # noqa: BLE001 -- the session never fails a call
            pass


def count(kind: str, n: int = 1) -> None:
    meter = current()
    if meter is not None:
        try:
            meter.count(kind, n)
        except Exception:
            pass


class _TracedResult:
    """v79.19.36 (E): a traced stage's query result -- its consumption (data, single, values, value, fetch, consume,
    iteration) timed; the query's line logged once, when the result is first consumed (or at once: «at_once»)."""

    _CONSUMERS = ("data", "single", "values", "value", "fetch", "consume", "to_df", "to_eager_result")

    def __init__(self, inner, meter: "Meter", stage: str, entry: Dict[str, Any]):
        self._inner, self._meter, self._stage, self._entry = inner, meter, stage, entry
        self._done = False

    def _finish(self, fetch_s: float, rows: Optional[int] = None) -> None:
        if self._done:
            return
        self._done = True
        entry = {**self._entry, "fetch_s": round(fetch_s, 3)}
        entry["s"] = round(entry["run_s"] + entry["fetch_s"], 3)
        if rows is not None:
            entry["rows"] = rows
        self._meter.query(self._stage, entry)
        _trace_log(self._stage, entry)

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name not in self._CONSUMERS or not callable(attr):
            return attr

        def timed(*args, **kwargs):
            t0 = time.time()
            try:
                got = attr(*args, **kwargs)
            finally:
                fetch_s = time.time() - t0
            self._finish(fetch_s, len(got) if isinstance(got, list) else None)
            return got
        return timed

    def __iter__(self):
        t0, n = time.time(), 0
        try:
            for record in self._inner:
                n += 1
                yield record
        finally:
            self._finish(time.time() - t0, n)


def _trace_log(stage: str, entry: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog("graph_query_timing", {"stage": stage, **entry})
    except Exception:       # noqa: BLE001 -- the trace never fails a query
        pass


class _CountedSession:
    def __init__(self, inner):
        self._inner = inner

    def run(self, *args, **kwargs):
        count("graph")
        meter = current()
        traced = meter.traced() if meter is not None else None
        if traced is None:
            return self._inner.run(*args, **kwargs)
        stage, stage_t = traced                 # v79.19.36 (E): one line per graph query of a traced stage
        t0 = time.time()
        result = self._inner.run(*args, **kwargs)
        query = " ".join(str(args[0] if args else kwargs.get("query") or "").split())[:TRACED_QUERY_CHARS]
        entry = {"t": round(t0 - stage_t, 3), "at": round(t0 - meter.started, 3), "run_s": round(time.time() - t0, 3),
                 "step": STEP.get(), "query": query}
        return _TracedResult(result, meter, stage, entry)

    def __enter__(self):
        entered = self._inner.__enter__()
        return _CountedSession(entered)

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _CountedDriver:
    def __init__(self, inner):
        self._inner = inner

    def session(self, *args, **kwargs):
        return _CountedSession(self._inner.session(*args, **kwargs))

    def execute_query(self, *args, **kwargs):
        count("graph")
        return self._inner.execute_query(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def counted(obj):
    """A graph session or driver whose queries count on the active meter; the object itself otherwise unchanged."""
    if isinstance(obj, (_CountedSession, _CountedDriver)) or obj is None:
        return obj
    return _CountedDriver(obj) if hasattr(obj, "session") and not hasattr(obj, "run") else _CountedSession(obj)


def install() -> None:
    """Once: the embedding model's calls counted (the chat calls count in ai_chat itself)."""
    if _INSTALLED[0]:
        return
    _INSTALLED[0] = True
    try:
        from . import ai_chat
        model = ai_chat.embedding_model
        for name in ("embed_query", "embed_documents"):
            real = getattr(model, name)

            def wrapped(*args, _real=real, **kwargs):
                count("embed")
                return _real(*args, **kwargs)
            object.__setattr__(model, name, wrapped)
    except Exception:
        pass


# --- 79.19.40.48.1 (part 1): the session's calls, per stage --------------------------------------------------------------

class Session:
    """One answer's model calls (record) and the meters made while it is open (add_meter); summary() is the
    «stage_calls» line."""

    def __init__(self):
        self.started = time.time()
        self.meters: List[Meter] = []
        self.calls: List[Dict[str, Any]] = []

    def add_meter(self, meter: Meter) -> None:
        with _LOCK:
            if meter not in self.meters:
                self.meters.append(meter)

    def record(self, meter: Optional[Meter], name: str, seconds: float, tokens_in: Optional[int],
               tokens_out: Optional[int], started: Optional[float]) -> None:
        end = time.time()
        t0 = started if started is not None else end - seconds
        with _LOCK:
            self.calls.append({"meter": meter, "call": name, "t0": t0, "t1": t0 + seconds, "in": tokens_in,
                               "out": tokens_out})

    def summary(self, now: Optional[float] = None) -> Dict[str, Any]:
        return summary(self, now)


@contextlib.contextmanager
def session():
    """79.19.40.48.1: a session open for the block (one answer: interactive_flow.single_shot) -- the context's and the
    worker threads' fallback; the one before restored after."""
    s = Session()
    token = _SESSION.set(s)
    last = _LAST_SESSION[0]
    _LAST_SESSION[0] = s
    try:
        yield s
    finally:
        _SESSION.reset(token)
        _LAST_SESSION[0] = last


def in_session(fn: Callable[..., Any]) -> Callable[..., Any]:
    """79.19.40.48.1: fn run inside session() (interactive_flow.single_shot); its source and name kept (functools.wraps)."""
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with session():
            return fn(*args, **kwargs)
    return wrapped


def current_session() -> Optional[Session]:
    return _SESSION.get() or _LAST_SESSION[0]


def _label(meter: Meter, i: int) -> str:
    if meter.label:
        return meter.label
    first = next((n for _, n in meter.marks if n != END), "")
    return first or f"meter{i + 1}"


def _spans(meter: Meter, now: float) -> Tuple[Dict[str, List[Tuple[float, float]]], bool]:
    """{stage: [(start, end)]} from the meter's marks, and whether its last stage is still open (no stop, no end: it
    runs to now)."""
    out: Dict[str, List[Tuple[float, float]]] = {}
    marks = list(meter.marks)
    still_open = False
    for i, (t, name) in enumerate(marks):
        if name == END:
            continue
        if i + 1 < len(marks):
            end = marks[i + 1][0]
        else:
            end = meter.ended if meter.ended is not None else now
            still_open = meter.ended is None
        out.setdefault(name, []).append((t, max(t, end)))
    return out, still_open


def stage_at(meter: Meter, t: float) -> Optional[str]:
    """The meter's stage at time t: the last mark at or before it; None before its first mark or after it stopped."""
    got = None
    for when, name in meter.marks:
        if when > t:
            break
        got = name
    return None if got in (None, END) else got


def _union(intervals: List[Tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def _clip(intervals: List[Tuple[float, float]], spans: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    return [(max(a, s), min(b, e)) for a, b in intervals for s, e in spans if min(b, e) > max(a, s)]


def _calls_row(calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    durations = [c["t1"] - c["t0"] for c in calls]
    row = {"calls": len(calls), "calls_s": round(sum(durations), 1), "longest_s": round(max(durations), 1)
           if durations else 0.0,
           "tokens_in": sum(int(c["in"] or 0) for c in calls), "tokens_out": sum(int(c["out"] or 0) for c in calls),
           "side_by_side": sum(1 for c in calls if c["beside"])}
    unknown = sum(1 for c in calls if c["in"] is None or c["out"] is None)
    if unknown:
        row["tokens_unknown"] = unknown
    return row


def summary(sess: Session, now: Optional[float] = None) -> Dict[str, Any]:
    """The «stage_calls» line: for each meter's stage, in the order the stages ran -- its seconds («s», the marks'
    timeline), the model calls that started in it (calls, their seconds summed and the longest, tokens in and out,
    how many ran side by side with another call of the session), «other_s» (the stage's seconds with no model call of
    its meter in flight: the graph, the reranker, the embeddings, the code, a wait on another thread) and its graph and
    embedding counts; «unattributed»: the calls no stage of the session holds, by the name of their «llm_call» line
    and where they fell; «totals»."""
    now = time.time() if now is None else now
    with _LOCK:
        calls = [dict(c) for c in sess.calls]
        meters = list(sess.meters)
    for c in calls:
        c["beside"] = any(o is not c and o["t0"] < c["t1"] and c["t0"] < o["t1"] for o in calls)
    stages: List[Dict[str, Any]] = []
    held = set()
    for i, meter in enumerate(meters):
        label = _label(meter, i)
        spans, still_open = _spans(meter, now)
        own = [c for c in calls if c["meter"] is meter]
        by_stage: Dict[str, List[Dict[str, Any]]] = {}
        for c in own:
            st = stage_at(meter, c["t0"])
            if st is not None:
                by_stage.setdefault(st, []).append(c)
                held.add(id(c))
        flight = [(c["t0"], c["t1"]) for c in own]
        names = [n for n in dict.fromkeys(n for _, n in meter.marks) if n != END]
        last = names[-1] if names else None
        for name in names:
            seconds = sum(b - a for a, b in spans.get(name, []))
            busy = _union(_clip(flight, spans.get(name, [])))
            bucket = meter.stages.get(name) or {}
            row = {"meter": label, "stage": name, "s": round(seconds, 1), **_calls_row(by_stage.get(name, [])),
                   "other_s": round(max(0.0, seconds - busy), 1)}
            for kind in ("graph", "embed"):
                if bucket.get(kind):
                    row[kind] = int(bucket[kind])
            if still_open and name == last:
                row["open"] = True
            stages.append(row)
    rest: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in calls:
        if id(c) in held:
            continue
        meter = c["meter"]
        if meter is None or meter not in meters:
            where = "no meter of the session"
        else:
            label = _label(meter, meters.index(meter))
            first = next((t for t, n in meter.marks if n != END), None)
            where = f"{label}: before its first stage" if first is None or c["t0"] < first else \
                f"{label}: after its last stage"
        rest.setdefault((where, c["call"]), []).append(c)
    unattributed = [{"call": name, "where": where, **_calls_row(group)} for (where, name), group in rest.items()]
    totals = {"session_s": round(now - sess.started, 1), **_calls_row(calls),
              "unattributed": sum(len(g) for g in rest.values())}
    return {"stages": stages, "unattributed": unattributed, "totals": totals}


def session_calls(now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The open session's summary (None with none open)."""
    sess = current_session()
    return summary(sess, now) if sess is not None else None
