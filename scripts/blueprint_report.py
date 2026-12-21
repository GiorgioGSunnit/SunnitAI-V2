#!/usr/bin/env python3
"""79.19.40.37 (REQUEST_TYPES, step 1): the request's blueprint for every text file in a folder -- the four boxes
(asked, given, client, stage) and the act reading, nothing after them: no pipeline, no analysis, no retrieval.

    python scripts/blueprint_report.py <folder> [--rules-only] [--json]

Each «*.txt» or «*.md» file is one request (the message). A file «<name>.upload.txt» beside «<name>.txt» is that
request's uploaded document (the system's upload); it is not a request of its own. The intake's rules run without their
model call (intake.safe_detect(model=False): the client and the stage the existing logic reads); the blueprint's own
model call runs only where its rules do not settle «asked», and never with --rules-only (then «by» is «default»). The
switch REQUEST_TYPES is not needed: this script reads the blueprint whatever it says.

79.19.40.49:

    python scripts/blueprint_report.py <folder> --expect <file.json> [--switches A,B,C] [--rules-only]

--switches A,B,C   turns the named switches on inside this process only (os.environ of the run: nothing written, the
                   shell and the .env files untouched), before anything is read -- e.g. REQUEST_OBJECT_DECIDES,
                   REQUEST_CONFIRM, CLIENT_INITIALS. Names are upper-case words; an unknown name is set all the same.
--expect FILE      a JSON object mapping a request file's name to the «asked» expected: a string («parere», «atto»,
                   «istituti» …), or a list -- the things asked, «asked» first then «also» (["atto", "parere"]: an act,
                   and an opinion as well). Each request is read as the intake reads it (request_blueprint.applied, no
                   log line: part 1's alignment and part 2's reasons included when their switches are on); the lines
                   per file as without --expect, then:
                     - the table expected × read («asked», or «asked+also» where the expectation is a list), with counts;
                     - the files that differ: expected, «asked», «also», «by» and the patterns that fired (the rules'
                       hits, and part 1's verbs and objects);
                     - the readings by «by» (rule / model / default);
                     - how many would stop at part 2's question (REQUEST_CONFIRM on), by reason U1-U4 (a file may
                       count under several), and of those how many had the expected reading anyway.
                   A file in --expect but not in the folder is listed as missing; a file not in --expect is read and
                   printed, never counted.
Nothing is written but the output (stdout).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

UPLOAD_SUFFIX = ".upload.txt"


def requests_in(folder):
    """[(name, message, upload)] in file-name order."""
    out = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or name.endswith(UPLOAD_SUFFIX) or not name.endswith((".txt", ".md")):
            continue
        with open(path, encoding="utf-8") as fh:
            message = fh.read()
        stem = name.rsplit(".", 1)[0]
        upload_path = os.path.join(folder, stem + UPLOAD_SUFFIX)
        upload = ""
        if os.path.isfile(upload_path):
            with open(upload_path, encoding="utf-8") as fh:
                upload = fh.read()
        out.append((name, message, upload))
    return out


def blueprint_of(message, upload, rules_only=False):
    """The blueprint alone: the intake's rules (no model), then request_blueprint.read (its model only when needed)."""
    from src.rag import intake, request_blueprint
    base = intake.safe_detect(message, upload, model=False)

    def refuse(_messages):
        raise RuntimeError("--rules-only")
    return request_blueprint.read(message, upload, base, call=refuse if rules_only else None, log=False)


def reading_of(message, upload, rules_only=False):
    """79.19.40.49 (--expect): the intake's result as request_blueprint.applied leaves it (no log line) -- the
    blueprint in «blueprint», part 2's reasons in «confirm» (with REQUEST_CONFIRM on)."""
    from src.rag import intake, request_blueprint
    base = intake.safe_detect(message, upload, model=False)

    def refuse(_messages):
        raise RuntimeError("--rules-only")
    return request_blueprint.applied(base, message, upload, call=refuse if rules_only else None, log=False)


def expected_key(want):
    """The expectation as the table prints it: «parere», or «atto+parere» for a list."""
    return "+".join(want) if isinstance(want, list) else str(want)


def read_key(bp, want):
    """The reading as the table prints it, in the expectation's own form (a list: «asked» then «also» in order)."""
    if isinstance(want, list):
        return "+".join([bp.get("asked") or ""] + [k for k in bp.get("also") or []])
    return str(bp.get("asked") or "")


def matches(bp, want):
    """The reading is the expected one: «asked» equal (a string), or «asked» the list's first and «also» its others."""
    if isinstance(want, list):
        return bool(want) and bp.get("asked") == want[0] and set(bp.get("also") or []) == set(want[1:])
    return bp.get("asked") == want


def patterns_of(bp):
    hits = ";".join(f"{k}:{','.join(str(i) for i in v)}" for k, v in (bp.get("rule_hits") or {}).items())
    obj = bp.get("request_object") or {}
    verbs = ",".join(obj.get("verbs") or [])
    objects = ",".join(f"{o.get('kind')}«{o.get('phrase')}»" for o in obj.get("objects") or [])
    parts = [hits] + ([f"verb:{verbs}"] if verbs else []) + ([f"object:{objects}"] if objects else [])
    return " ".join(p for p in parts if p) or "-"


def expect_report(rows, expect):
    """The --expect summary: [lines]. rows: [(name, result)] with result the applied intake."""
    from collections import Counter
    out = []
    names = {name for name, _ in rows}
    counted = [(name, res) for name, res in rows if name in expect]
    table = Counter((expected_key(expect[name]), read_key(res["blueprint"], expect[name])) for name, res in counted)
    out.append("")
    out.append("== expected × read ==")
    exp_keys = sorted({e for e, _ in table})
    read_keys = sorted({r for _, r in table})
    out.append("\t".join(["expected \\ read"] + read_keys + ["total"]))
    for e in exp_keys:
        cells = [str(table.get((e, r), 0)) for r in read_keys]
        out.append("\t".join([e] + cells + [str(sum(table.get((e, r), 0) for r in read_keys))]))
    good = sum(1 for name, res in counted if matches(res["blueprint"], expect[name]))
    out.append(f"as expected: {good} of {len(counted)}")
    missing = sorted(set(expect) - names)
    if missing:
        out.append(f"missing from the folder: {', '.join(missing)}")
    out.append("")
    out.append("== differing ==")
    for name, res in counted:
        bp = res["blueprint"]
        if matches(bp, expect[name]):
            continue
        out.append(f"{name}\texpected={expected_key(expect[name])}\tasked={bp.get('asked')}\t"
                   f"also={','.join(bp.get('also') or []) or '-'}\tby={bp.get('by')}\tpatterns={patterns_of(bp)}")
    out.append("")
    out.append("== by ==")
    by = Counter(res["blueprint"].get("by") for _, res in counted)
    for k in ("rule", "model", "default"):
        out.append(f"{k}\t{by.get(k, 0)}")
    for k in sorted(set(by) - {"rule", "model", "default"}):
        out.append(f"{k}\t{by[k]}")
    out.append("")
    out.append("== would stop at the question (part 2) ==")
    stopped = [(name, res) for name, res in counted if (res.get("confirm") or {}).get("why")]
    reasons = Counter(r for _, res in stopped for r in res["confirm"]["why"])
    for r in ("U1", "U2", "U3", "U4"):
        out.append(f"{r}\t{reasons.get(r, 0)}")
    anyway = sum(1 for name, res in stopped if matches(res["blueprint"], expect[name]))
    out.append(f"stopped: {len(stopped)} of {len(counted)}; of those, read as expected anyway: {anyway}")
    return out


def switched_on(names):
    """--switches: each name set «true» in this process's environment (nothing else changed)."""
    import re
    got = [n.strip() for n in (names or "").split(",") if n.strip()]
    bad = [n for n in got if not re.fullmatch(r"[A-Z][A-Z0-9_]*", n)]
    if bad:
        raise ValueError(f"not a switch name: {', '.join(bad)}")
    for n in got:
        os.environ[n] = "true"
    return got


def line(name, bp):
    act = bp.get("act") or {}
    act_text = (f"named «{act.get('name')}»" if act.get("named") else "not named") if bp.get("asked") == "atto" else "-"
    also = ",".join(bp.get("also") or []) or "-"
    hits = ";".join(f"{k}:{','.join(str(i) for i in v)}" for k, v in (bp.get("rule_hits") or {}).items()) or "-"
    return (f"{name}\tasked={bp['asked']}\talso={also}\tgiven={bp['given']}\tclient={bp['client']}\t"
            f"stage={bp['stage']}\tact={act_text}\tsentences={','.join(bp['request_sentences'])}\tby={bp['by']}"
            f"\tpatterns={hits}" + (f"\tconfirm={','.join(bp['confirm'])}" if bp.get("confirm") else ""))
    # 79.19.40.38 (part 4b): which pattern of data/request_kinds.json sorted it; 79.19.40.49: part 2's reasons


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--rules-only", action="store_true", help="never call the model (by: default where rules fail)")
    ap.add_argument("--json", action="store_true", help="one JSON object a line")
    ap.add_argument("--expect", metavar="FILE", help="79.19.40.49: JSON {file name: expected asked (string or list)}")
    ap.add_argument("--switches", metavar="A,B,C", help="79.19.40.49: switches turned on in this process only")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.folder):
        ap.error(f"not a folder: {args.folder}")
    try:
        on = switched_on(args.switches)
    except ValueError as exc:
        ap.error(str(exc))
    expect = None
    if args.expect:
        try:
            with open(args.expect, encoding="utf-8") as fh:
                expect = json.load(fh)
        except (OSError, ValueError) as exc:
            ap.error(f"--expect: {exc}")
        if not isinstance(expect, dict) or not all(isinstance(v, (str, list)) for v in expect.values()):
            ap.error("--expect: a JSON object {file name: string or list}")
    if on:
        print(f"switches on in this run: {', '.join(on)}", file=sys.stderr)
    found = requests_in(args.folder)
    rows = []
    for name, message, upload in found:
        if expect is not None:
            res = reading_of(message, upload, args.rules_only)
            rows.append((name, res))
            bp = dict(res["blueprint"])
            if res.get("confirm"):
                bp["confirm"] = res["confirm"]["why"]
        else:
            bp = blueprint_of(message, upload, args.rules_only)
        print(json.dumps({"file": name, **bp}, ensure_ascii=False) if args.json else line(name, bp))
    if not found:
        print("no request files (*.txt, *.md) in the folder", file=sys.stderr)
    if expect is not None:
        for text in expect_report(rows, expect):
            print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
