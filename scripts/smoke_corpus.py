#!/usr/bin/env python3
"""79.19.40.44 (part 4): a read-only check of one pipeline step on the real corpus, in seconds.

same_unit, the search by meaning and the charge fetch each passed their synthetic tests and failed, or were first
exercised, on the real corpus during a long run. Each subcommand runs one such step alone -- calling the functions
the pipeline calls, never a copy -- and prints JSON lines (one per article, institute or field, then a summary).

READ-ONLY: every graph read is a READ session (MATCH / RETURN); nothing is written to the graph, to the reading
store, to data/ or to any file. The settings are read as the app reads them (the environment; --env FILE loaded
first with dotenv, variables already exported win) and are never printed. «frame» and «role» make the model call
the pipeline makes (one call, its re-ask when the pipeline would make one).

Subcommands (docs/SMOKE_CORPUS.md has one example of each):
  fetch --articles LABEL [LABEL ...]   what charge_fetch resolves for each label (as a charge gives it): the alias,
                                       the corpus text, found or not, the heading, the text's length
  same-unit --article LABEL            what FIT_SAME_UNIT reads: the unit, its number of headings, the first ten
  name-step --name NAME --rito RITO    what the word match keeps and what the search by meaning returns
  frame --file PATH [--rito RITO]      the frame call alone: the frame_call line, each field with its ids and verified
  role --file PATH --client NAME [--rito RITO]
                                       the role call alone: client, ids, kinds, role

Exit code: 0 done; 1 the step found nothing (fetch: an article not read; same-unit: no unit; name-step: nothing by
either road; frame: status not ok; role: no id); 2 the step could not run (settings, graph, model).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def emit(obj: Dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False, default=str), flush=True)


def _setup(env: str) -> None:
    if env:
        from dotenv import load_dotenv
        load_dotenv(env, override=False)


# --- fetch ---------------------------------------------------------------------------------------------------------------

def charge_labels(raw: str) -> List[str]:
    """The labels a charge gives for what the operator writes («322 d.lgs. 14/2019», «art. 640 c.p.»): the frame's
    own reading of an «articolo» (case_frame.value_articles), each as the frame labels it."""
    from src.rag import case_frame
    out = []
    for a in case_frame.value_articles(raw):
        if a.get("number"):
            label = case_frame._article_text(a)
            if label and label not in out:
                out.append(label)
    return out or [raw]


def cmd_fetch(args) -> int:
    from src.rag import interactive_flow as flow
    labels: List[str] = []
    for raw in args.articles:
        labels += [x for x in charge_labels(raw) if x not in labels]
    rows: Dict[str, Any] = {}
    state: Dict[str, Any] = {}          # the step's own state, in memory only
    out = flow._charge_fetch(state, labels, None, None, rows_out=rows)
    missing = {m["article"]: m for m in out.get("missing") or []}
    for label in labels:
        res = (out.get("resolved") or {}).get(label) or {}
        row = rows.get(label) or {}
        s = row.get("s") or {}
        emit({"label": label, "alias": res.get("alias"), "store": res.get("store"), "corpus_text": res.get("document"),
              "text_in_corpus": res.get("in_corpus"), "found": label in rows,
              "missing_why": (missing.get(label) or {}).get("why", ""),
              "heading": str(s.get("titolo_articolo") or s.get("name") or "") if row else "",
              "text_chars": len(str(s.get("plain_text") or "")) if row else 0})
    emit({"summary": "fetch", "articles": len(labels), "found": sum(1 for x in labels if x in rows)})
    return 0 if all(x in rows for x in labels) else 1


# --- same-unit -------------------------------------------------------------------------------------------------------

def cmd_same_unit(args) -> int:
    from src.rag import fit_feed
    unit, row, why = fit_feed.same_unit_read(args.article, {})
    heads = (unit or {}).get("headings") or []
    emit({"article": args.article, "document": str(((row or {}).get("d") or {}).get("name") or ""),
          "unit": f"{unit.get('level', '')} {unit.get('name', '')}".strip() if unit else "",
          "headings_n": len(heads), "first_ten": [f"{h['number']} {h['heading']}".strip() for h in heads[:10]],
          "why": why, "k": fit_feed.same_unit_k()})
    return 0 if heads else 1


# --- name-step -------------------------------------------------------------------------------------------------------

def cmd_name_step(args) -> int:
    from src.rag import fit_feed, interactive_flow as flow, posture
    from src.rag.main import NEO4J_DATABASE, driver
    codes = list(flow.AREA_CODES.get(posture.family(args.rito)) or ())
    documents = flow._documents()
    rows, log = flow.first_read_search(driver, NEO4J_DATABASE, documents, [args.name], codes, user_text=args.name)
    hits = list((log.get("hits") or {}).get(args.name) or [])
    query = " ".join(f"{args.name}. {args.claim or ''}".split())
    try:
        refs = fit_feed.meaning_nearest(query, codes, [], fit_feed.name_step_k())
        error = ""
    except Exception as exc:        # noqa: BLE001 -- the search failing is a result too
        refs, error = [], f"{type(exc).__name__}: {exc}"[:200]
    meaning = [flow._label(r) for r in refs][:fit_feed.name_step_k()]
    emit({"name": args.name, "rito": args.rito, "codes": codes, "word_match": hits,
          "tried": (log.get("tried") or {}).get(args.name) or [], "by_meaning": meaning,
          "query": query, **({"error": error} if error else {})})
    emit({"summary": "name-step", "word": len(hits), "meaning": len(meaning)})
    return 0 if hits or meaning else 1


# --- frame -----------------------------------------------------------------------------------------------------------

def cmd_frame(args) -> int:
    from src.rag import case_frame
    text = Path(args.file).read_text(encoding="utf-8")
    seen: List[tuple] = []
    own_log = case_frame._log

    def keep(event, data):          # the step's own log lines, captured as they are written (and written as ever)
        seen.append((event, data))
        own_log(event, data)
    case_frame._log = keep
    try:
        result = case_frame.read(text, rito_hint=args.rito or "", case_text=text)
    finally:
        case_frame._log = own_log
    call = next((d for e, d in seen if e == case_frame.FRAME_CALL_EVENT), None)
    emit({"frame_call": call, "numbers": case_frame.numbers_on(), "status": result.get("status"),
          "error": result.get("error", "")})
    fields = {d.get("field"): d for e, d in seen if e == case_frame.NUMBERS_EVENT}
    frame = result.get("frame") or {}
    for field in case_frame.FIELDS:
        got = fields.get(field) or {}
        emit({"field": field, "ids": got.get("ids", []),
              "verified": field in (result.get("verified") or []), "why": got.get("why", ""),
              "value": frame.get(field)})
    return 0 if result.get("status") == case_frame.OK else 1


# --- role ------------------------------------------------------------------------------------------------------------

def cmd_role(args) -> int:
    from src.rag import request_blueprint as rb
    text = Path(args.file).read_text(encoding="utf-8")
    got = rb.role_by_numbers(text, args.client, named=True)
    kinds = [got["kinds"][i] for i in got["ids"]]
    side = rb.role_from_kinds(kinds, args.rito or "")[0]
    defending, claiming = rb.roles_of(args.rito or "")
    role = defending if side == rb.SIDE_DEFENCE else claiming if side == rb.SIDE_CLAIM else ""
    emit({"client": args.client, "rito": args.rito or "", "ids": got["ids"], "kinds": got["kinds"],
          "side": side, "role": role or "(quello dell'intake)", "mixed": rb.mixed_kinds(kinds, args.rito or ""),
          "reasked": bool(got.get("reasked")), "dropped": got.get("dropped") or [],
          **({"error": got["error"]} if got.get("error") else {})})
    return 0 if got["ids"] else 1


def main(argv: Sequence[str] = ()) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", default="", help="an env file loaded first (never printed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--articles", nargs="+", required=True)
    p = sub.add_parser("same-unit")
    p.add_argument("--article", required=True)
    p = sub.add_parser("name-step")
    p.add_argument("--name", required=True)
    p.add_argument("--rito", required=True)
    p.add_argument("--claim", default="", help="the case sentence the institute was read from (as the pipeline's)")
    p = sub.add_parser("frame")
    p.add_argument("--file", required=True)
    p.add_argument("--rito", default="")
    p = sub.add_parser("role")
    p.add_argument("--file", required=True)
    p.add_argument("--client", required=True)
    p.add_argument("--rito", default="")
    args = ap.parse_args(list(argv) or None)
    _setup(args.env)
    run = {"fetch": cmd_fetch, "same-unit": cmd_same_unit, "name-step": cmd_name_step, "frame": cmd_frame,
           "role": cmd_role}[args.cmd]
    try:
        return run(args)
    except Exception as exc:        # noqa: BLE001 -- the step could not run: said, the settings never printed
        emit({"error": f"{type(exc).__name__}: {str(exc)[:300]}", "cmd": args.cmd})
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
