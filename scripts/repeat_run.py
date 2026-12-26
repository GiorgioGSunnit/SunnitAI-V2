#!/usr/bin/env python3
"""79.19.40.19 (item 2): one case sent N times to the test server, each as a new conversation's first turn, and the runs
compared.

    scripts/repeat_run.py CASE_FILE [--n 2] [--port P] [--out DIR] [--then "<text>"]

Run from the checkout scripts/serve_test.sh serves (/root/v38), with that server up. The exact text of CASE_FILE (read
as UTF-8, nothing stripped) is POSTed to http://127.0.0.1:PORT/api/chat with no session id -- a new conversation, its
first turn -- N times, one after the other. Each reply is saved to DIR (run<i>.json: the API's reply; run<i>.md: the
answer; trace_run<i>.json: the session's article trace, when ARTICLE_TRACE is on in the env file). Then, for each pair
of runs: the repeat_check comparison (scripts/repeat_check.py: whether each used a stored reading, the steps missing,
the channels, the grades, the lines, the lead), each run's Query line (from serve_test.log) and its seconds.

The port: only the one scripts/serve_test.sh recorded (serve_test.pid, its process alive); --port must be that one.
Never the live service: 8000 and 8010 are refused whatever the pid file says, and no pid file is no run. The env file
(ENV_FILE, default .env.v45, as serve_test.sh reads it) gives STATE_DIR, where the server writes the traces.

79.19.40.38 (part 5b): --then "<text>" -- after each run's first answer, that text sent as the next turn of the same
conversation (its session id) and both answers saved (run<i>_then.json, run<i>_then.md): an act request is tested past
the question «quale atto» or «quale variante». The comparison stays on the first turns.

79.19.40.62 (part 3): with RUN_RECORD on in the env file -- DIR's parent folder (the run, one case folder each) gets
run_header.json, written once: version, the env file's name and sha256, every switch it sets at the start (its
entries with a switch word as value, and DISTINCTION_NOTES; never a secret's), the flags serve_test.sh forces, the
case ids in order (each later case appended; a changed env file listed under «env_changed»); and each run's
«run_record» line (src/rag/run_record.py, read from serve_test.log by the session id) is saved beside the answer as
stages.json (run 1; stages_run<i>.json for the others).

DIR default: repeat_run_<YYYYmmdd_HHMMSS>/ in the checkout. Exit 0 when every run answered, 1 when one did not, 2 on
bad arguments or a refused port."""
from __future__ import annotations

import itertools
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REFUSED_PORTS = (8000, 8010)        # the live service and the old model port: never
TIMEOUT_S = 1800                    # one answer: the server keeps the reply alive past its own limits


def env_values(path: str) -> Dict[str, str]:
    """The env file's KEY=VALUE lines as serve_test.sh reads them: comments and blanks skipped, «export» allowed,
    surrounding quotes removed."""
    out: Dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return out
    for line in lines:
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line.rstrip("\r"))
        if not m or re.match(r"^\s*(#|$)", line):
            continue
        value = m.group(2)
        for q in ('"', "'"):
            if value.startswith(q):
                value = value[1:]
            if value.endswith(q):
                value = value[:-1]
        out[m.group(1)] = value
    return out


def served_port(root: str) -> Tuple[Optional[int], str]:
    """(port, "") of the server scripts/serve_test.sh started from this checkout, else (None, why)."""
    try:
        with open(os.path.join(root, "serve_test.pid"), encoding="utf-8") as f:
            pid, port = f.read().split()[:2]
        pid_n, port_n = int(pid), int(port)
    except (OSError, ValueError):
        return None, "no serve_test.pid here: start scripts/serve_test.sh first"
    try:
        os.kill(pid_n, 0)
    except OSError:
        return None, f"the server of serve_test.pid (pid {pid_n}) is not running: scripts/serve_test.sh start"
    return port_n, ""


def choose_port(root: str, asked: Optional[int]) -> Tuple[Optional[int], str]:
    """The test server's port, or (None, why): never 8000 / 8010, never a port serve_test.sh did not record."""
    if asked in REFUSED_PORTS:
        return None, f"port {asked} refused: the live service"
    port, why = served_port(root)
    if port is None:
        return None, why
    if port in REFUSED_PORTS:
        return None, f"port {port} refused: the live service"
    if asked is not None and asked != port:
        return None, f"port {asked} is not the test server's (serve_test.pid: {port})"
    return port, ""


def post_chat(port: int, message: str, session_id: str = "", timeout: float = TIMEOUT_S) -> Dict[str, Any]:
    """POST /api/chat {"message"} on 127.0.0.1:port -- no session id: a new conversation; 79.19.40.38 (part 5b): with
    one, the next turn of that conversation. The reply's JSON (the keep-alive spaces before it skipped)."""
    payload: Dict[str, Any] = {"message": message}
    if session_id:
        payload["session_id"] = session_id
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8").strip())


def query_line(log_path: str, sid: str) -> str:
    """The answer's Query line in the server's log (answer_log.log_summary: «[sid=<sid>] Query: …»), the last one."""
    mark = f"[sid={sid}] Query:"
    found = ""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                at = line.find(mark)
                if at >= 0:
                    found = line[at + len(f"[sid={sid}] "):].rstrip("\n")
    except OSError:
        return ""
    return found


SERVE_TEST_FORCED = {"INTERACTIVE_FLOW": "true", "TOPIC_STEP": "true", "TOPIC_TABLES": "true",
                     "INTERACTIVE_CASE_FIRST": "true"}          # scripts/serve_test.sh exports these whatever the file


def file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def write_header(out_dir: str, env_path: str, env: Dict[str, str], case_path: str) -> str:
    """79.19.40.62: run_header.json in out_dir's parent -- created at a run's first case, the case appended after."""
    from src import version
    from src.rag import run_record
    path = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "run_header.json")
    case_id = os.path.splitext(os.path.basename(case_path))[0]
    sha = file_sha256(env_path)
    head: Dict[str, Any] = {}
    try:
        with open(path, encoding="utf-8") as f:
            head = json.load(f)
    except (OSError, ValueError):
        head = {}
    if not head:
        head = {"version": version.current(), "env_file": os.path.basename(env_path), "env_sha256": sha,
                "switches": run_record.header_switches(env),
                "serve_test_forced": {**SERVE_TEST_FORCED, "CLAIMS_FIRST": env.get("CLAIMS_FIRST") or "false"},
                "cases": []}
    if case_id not in head["cases"]:
        head["cases"].append(case_id)
    if sha != head.get("env_sha256"):
        head.setdefault("env_changed", []).append({"case": case_id, "env_sha256": sha})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(head, f, ensure_ascii=False, indent=1)
    return path


def main(argv: Optional[Sequence[str]] = None, root: str = ROOT,
         post: Optional[Callable[[int, str], Dict[str, Any]]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    opts: Dict[str, str] = {}
    rest: List[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--n", "--port", "--out", "--then"):
            if i + 1 >= len(args):
                print(f"repeat_run: {args[i]} needs a value", file=sys.stderr)
                return 2
            opts[args[i][2:]] = args[i + 1]
            i += 2
            continue
        rest.append(args[i])
        i += 1
    if len(rest) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        n = int(opts.get("n", "2"))
        asked_port = int(opts["port"]) if "port" in opts else None
    except ValueError:
        print("repeat_run: --n and --port take numbers", file=sys.stderr)
        return 2
    if n < 1:
        print("repeat_run: --n at least 1", file=sys.stderr)
        return 2
    port, why = choose_port(root, asked_port)
    if port is None:
        print(f"repeat_run: {why}", file=sys.stderr)
        return 2
    try:
        with open(rest[0], encoding="utf-8", newline="") as f:
            text = f.read()                     # the exact text: nothing stripped, line ends as written
    except (OSError, UnicodeDecodeError) as exc:
        print(f"repeat_run: cannot read {rest[0]}: {exc}", file=sys.stderr)
        return 2
    if not text.strip():
        print("repeat_run: the case file is empty", file=sys.stderr)
        return 2
    then = opts.get("then")
    if then is not None and not then.strip():
        print("repeat_run: --then needs a text", file=sys.stderr)
        return 2

    env = env_values(os.path.join(root, os.environ.get("ENV_FILE") or ".env.v45"))
    if env.get("STATE_DIR"):
        os.environ["STATE_DIR"] = env["STATE_DIR"]          # where the server writes its traces
    from src.rag import answer_log, article_trace
    import importlib.util
    spec = importlib.util.spec_from_file_location("repeat_check", os.path.join(ROOT, "scripts", "repeat_check.py"))
    repeat_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repeat_check)

    out_dir = opts.get("out") or os.path.join(root, time.strftime("repeat_run_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    trace_on = str(env.get("ARTICLE_TRACE") or "").strip().lower() in ("1", "true", "yes", "on")
    record_on = str(env.get("RUN_RECORD") or "").strip().lower() in ("1", "true", "yes", "on")     # 79.19.40.62
    if record_on:
        write_header(out_dir, os.path.join(root, os.environ.get("ENV_FILE") or ".env.v45"), env, rest[0])
    print(f"repeat_run: {n} run(s) on port {port}, {len(text)} characters, out {out_dir}"
          + ("" if trace_on else " -- ARTICLE_TRACE is not on in the env file: no trace to compare"))
    post = post or post_chat
    runs: List[Dict[str, Any]] = []
    failed = False
    for k in range(1, n + 1):
        t0 = time.time()
        try:
            reply = post(port, text)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            seconds = round(time.time() - t0, 1)
            print(f"run {k}: no answer after {seconds} s: {exc}", file=sys.stderr)
            runs.append({"n": k, "sid": "", "seconds": seconds, "trace": {}, "query": ""})
            failed = True
            continue
        seconds = round(time.time() - t0, 1)
        sid = answer_log.clean_sid(reply.get("session_id"))
        with open(os.path.join(out_dir, f"run{k}.json"), "w", encoding="utf-8") as f:
            json.dump(reply, f, ensure_ascii=False, indent=1)
        with open(os.path.join(out_dir, f"run{k}.md"), "w", encoding="utf-8") as f:
            f.write(str(reply.get("answer") or ""))
        trace: Dict[str, Any] = {}
        try:
            with open(article_trace.path_of(sid), encoding="utf-8") as f:
                trace = json.load(f)
            with open(os.path.join(out_dir, f"trace_run{k}.json"), "w", encoding="utf-8") as f:
                json.dump(trace, f, ensure_ascii=False, indent=1)
        except (OSError, ValueError):
            pass
        line = query_line(os.path.join(root, "serve_test.log"), sid)
        if record_on:                   # 79.19.40.62: the answer's run_record beside it
            from src.rag import run_record
            got = run_record.from_log(os.path.join(root, "serve_test.log"), sid)
            if got is None:
                print(f"run {k}: no run_record line for session {sid} in serve_test.log")
            else:
                with open(os.path.join(out_dir, "stages.json" if k == 1 else f"stages_run{k}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(got, f, ensure_ascii=False, indent=1)
            from src.rag import answer_messages     # 79.19.40.68: the writer and legal-check messages
            for kind, part in answer_messages.parts(sid).items():
                name = answer_messages.FILE_NAMES.get(kind, kind)
                with open(os.path.join(out_dir, f"{name}_run{k}.json"), "w", encoding="utf-8") as f:
                    json.dump(part, f, ensure_ascii=False, indent=1)
        runs.append({"n": k, "sid": sid, "seconds": seconds, "trace": trace, "query": line})
        print(f"run {k}: session {sid}, {seconds} s")
        if then is not None:            # 79.19.40.38 (part 5b): the second turn of the same conversation
            t1 = time.time()
            try:
                second = post(port, then, str(reply.get("session_id") or ""))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                print(f"run {k} (--then): no answer after {round(time.time() - t1, 1)} s: {exc}", file=sys.stderr)
                failed = True
                continue
            with open(os.path.join(out_dir, f"run{k}_then.json"), "w", encoding="utf-8") as f:
                json.dump(second, f, ensure_ascii=False, indent=1)
            with open(os.path.join(out_dir, f"run{k}_then.md"), "w", encoding="utf-8") as f:
                f.write(str(second.get("answer") or ""))
            print(f"run {k} (--then): {round(time.time() - t1, 1)} s")

    for one, two in itertools.combinations(runs, 2):
        print("")
        print(f"=== run {one['n']} / run {two['n']}")
        for r in (one, two):
            print(f"run {r['n']}: {r['seconds']} s -- {r['query'] or '(no Query line in serve_test.log)'}")
        a, b = repeat_check.answer_of(one["trace"], 1), repeat_check.answer_of(two["trace"], 1)
        if not a or not b:
            missing = [str(r["n"]) for r, t in ((one, a), (two, b)) if not t]
            print(f"(no article trace for run {', '.join(missing)}: ARTICLE_TRACE on in the env file?)")
            continue
        print("\n".join(repeat_check.report(a, b)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
