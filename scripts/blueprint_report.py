#!/usr/bin/env python3
"""79.19.40.37 (REQUEST_TYPES, step 1): the request's blueprint for every text file in a folder -- the four boxes
(asked, given, client, stage) and the act reading, nothing after them: no pipeline, no analysis, no retrieval.

    python scripts/blueprint_report.py <folder> [--rules-only] [--json]

Each «*.txt» or «*.md» file is one request (the message). A file «<name>.upload.txt» beside «<name>.txt» is that
request's uploaded document (the system's upload); it is not a request of its own. The intake's rules run without their
model call (intake.safe_detect(model=False): the client and the stage the existing logic reads); the blueprint's own
model call runs only where its rules do not settle «asked», and never with --rules-only (then «by» is «default»). The
switch REQUEST_TYPES is not needed: this script reads the blueprint whatever it says.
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


def line(name, bp):
    act = bp.get("act") or {}
    act_text = (f"named «{act.get('name')}»" if act.get("named") else "not named") if bp.get("asked") == "atto" else "-"
    also = ",".join(bp.get("also") or []) or "-"
    hits = ";".join(f"{k}:{','.join(str(i) for i in v)}" for k, v in (bp.get("rule_hits") or {}).items()) or "-"
    return (f"{name}\tasked={bp['asked']}\talso={also}\tgiven={bp['given']}\tclient={bp['client']}\t"
            f"stage={bp['stage']}\tact={act_text}\tsentences={','.join(bp['request_sentences'])}\tby={bp['by']}"
            f"\tpatterns={hits}")     # 79.19.40.38 (part 4b): which pattern of data/request_kinds.json sorted it


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--rules-only", action="store_true", help="never call the model (by: default where rules fail)")
    ap.add_argument("--json", action="store_true", help="one JSON object a line")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.folder):
        ap.error(f"not a folder: {args.folder}")
    found = requests_in(args.folder)
    for name, message, upload in found:
        bp = blueprint_of(message, upload, args.rules_only)
        print(json.dumps({"file": name, **bp}, ensure_ascii=False) if args.json else line(name, bp))
    if not found:
        print("no request files (*.txt, *.md) in the folder", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
