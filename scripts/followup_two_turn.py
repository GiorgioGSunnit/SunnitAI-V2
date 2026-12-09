#!/usr/bin/env python3
"""79.19.40: the follow-up on the working set, counted on synthetic two-turn cases.

For each case (scripts/retrieval_recall.py's synthetic CASES, or --case-file) the first turn runs as the API serves it
(interactive_flow.request_case_first: intake, then the single-shot opinion) with OPINION_WRITER and FOLLOWUP_NARROW on;
then each second message of SECOND (a named line, «what must be proved», a free question, an article outside the set, a
fact added) runs on a copy of the first turn's state (interactive_flow.follow_up), so every second turn starts from the
same working set. Per turn: the «followup» log's subset size (kept), the set's size, expanded, added, the articles
cited outside the subset (must be 0) and the seconds; the answers are saved in the JSON for reading, never scored.

Runs against the real graph and model: on the test copy through /root/r791910/run.sh (never the API). No flag of any
.env file is changed: the two switches are set in this process only.

  followup_two_turn.py --out OUT.json [--md OUT.md] [--cases id,id] [--case-file cases.json] [--env FILE]
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_CASES = ("civ_vizi_barca", "pen_stupefacenti", "loc_morosita")
# the second turn's messages -- general wording, the same for every case ({out}: an article no opinion of these
# cases stands on, to show the road beyond the set; 9999 c.c. does not exist: the corpus lacks it)
SECOND = (("linea", "Approfondisci la linea principale."),
          ("prova", "Cosa devo provare?"),
          ("libero", "Quali sono i punti deboli della mia posizione?"),
          ("fuori_articolo", "Parlami dell'art. 2697 c.c."),
          ("assente", "Cosa dice l'art. 9999 c.c.?"),
          ("fatto", "Preciso che ho conservato tutte le comunicazioni scritte scambiate con la controparte."))
KEYS = ("turn", "set_size", "kept", "expanded", "added", "cited_outside_subset", "seconds")


def run_case(case: Dict[str, Any], flow: Any, followup: Any, second: Sequence = SECOND) -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {"id": case["id"], "turns": []}
    try:
        first = flow.request_case_first(case["text"])
    except Exception as exc:        # noqa: BLE001 -- the case's row says so
        return {**out, "error": f"first turn: {type(exc).__name__}: {exc}"[:300]}
    state = first.get("state") or {}
    ws = followup.held(state)
    out.update(first_s=round(time.time() - t0, 1), first_kind=first.get("kind"), first_chars=len(first.get("answer") or ""),
               opinion=bool(state.get("opinion_text")), set_size=len((ws or {}).get("items") or []),
               lines=[i["label"] for i in (ws or {}).get("items") or [] if i.get("line")],
               articles=[i["label"] for i in (ws or {}).get("items") or [] if not i.get("line")],
               first_answer=first.get("answer") or "")
    if ws is None:
        return {**out, "error": "no working set after the first turn (no opinion written)"}
    for kind, message in second:
        st = copy.deepcopy(state)
        t1 = time.time()
        row: Dict[str, Any] = {"kind": kind, "message": message}
        try:
            got = flow.follow_up(message, st)
        except Exception as exc:    # noqa: BLE001
            got, row["error"] = None, f"{type(exc).__name__}: {exc}"[:300]
        row["wall_s"] = round(time.time() - t1, 1)
        if got is None:
            row.setdefault("error", "follow_up returned None (the old path)")
        else:
            log = ((followup.held(st) or {}).get("log") or [{}])[-1]
            row.update({k: log.get(k) for k in KEYS})
            if "side" in log:           # 79.19.40.3: «what must be proved» -- the side read, the burden line printed
                row.update(side=log.get("side") or "", burden=log.get("burden") or "",
                           defence_burden=log.get("defence_burden"),
                           first_line=(got.get("answer") or "").split("\n")[0])
            row.update(reply_kind=got.get("kind"), answer=got.get("answer") or "",
                       added_articles=[i["label"] for i in (followup.held(st) or {}).get("items") or []
                                       if i.get("turn") == log.get("turn")])
        out["turns"].append(row)
    return out


def markdown(results: Sequence[Dict[str, Any]], head: str = "") -> str:
    lines = [f"# Follow-up on the working set — two-turn synthetic cases{(' — ' + head) if head else ''}", "",
             "| case | first turn s | set | second message | kept | set after | expanded | added | cited outside | s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    outside = 0
    for r in results:
        if r.get("error"):
            lines.append(f"| {r['id']} | {r.get('first_s', '')} | {r.get('set_size', '')} | — {r['error']} | | | | | | |")
        for t in r.get("turns") or []:
            if t.get("error"):
                lines.append(f"| {r['id']} | {r.get('first_s')} | {r.get('set_size')} | {t['kind']} — {t['error']} "
                             f"| | | | | | {t.get('wall_s')} |")
                continue
            outside += int(t.get("cited_outside_subset") or 0)
            lines.append(f"| {r['id']} | {r.get('first_s')} | {r.get('set_size')} | {t['kind']} | {t.get('kept')} | "
                         f"{t.get('set_size')} | {t.get('expanded')} | {t.get('added')} | "
                         f"{t.get('cited_outside_subset')} | {t.get('seconds')} |")
    proofs = [(r["id"], t) for r in results for t in r.get("turns") or [] if "side" in t]
    if proofs:
        lines += ["", "| case | side read | burden | sentences putting a proof on the defence | first line printed |",
                  "|---|---|---|---|---|"]
        lines += [f"| {cid} | {t.get('side') or '(none)'} | {t.get('burden') or '(asked)'} | "
                  f"{'—' if t.get('defence_burden') is None else t.get('defence_burden')} | {t.get('first_line')} |"
                  for cid, t in proofs]
    done = [t for r in results for t in r.get("turns") or [] if not t.get("error")]
    secs = [float(t["seconds"]) for t in done if t.get("seconds") is not None]
    lines += ["", f"Second turns run: {len(done)}; articles cited outside the subset, total: {outside} (must be 0); "
                  f"seconds per second turn: mean {round(sum(secs) / len(secs), 1) if secs else '-'}, "
                  f"max {max(secs) if secs else '-'}."]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None, flow: Any = None, followup: Any = None,
         cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the JSON results (an absolute path under run.sh)")
    ap.add_argument("--md", help="the markdown table (default: printed)")
    ap.add_argument("--cases", help="comma-separated case ids (default: three)")
    ap.add_argument("--case-file", help="{\"cases\": [{id, text}]} instead of retrieval_recall's")
    ap.add_argument("--env", help="an env file to load first (dotenv; already exported variables win)")
    ap.add_argument("--head", default="")
    ap.add_argument("--only", help="comma-separated kinds of second message (default: all six), e.g. prova")
    args = ap.parse_args(argv)
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    for flag in ("OPINION_WRITER", "FOLLOWUP_NARROW", "OPINION_NOTE"):     # this process only
        os.environ[flag] = "true"
    if cases is None:
        if args.case_file:
            with open(args.case_file, encoding="utf-8") as fh:
                cases = json.load(fh)["cases"]
        else:
            import retrieval_recall
            cases = list(retrieval_recall.CASES)
    wanted = [x.strip() for x in (args.cases or ",".join(DEFAULT_CASES)).split(",") if x.strip()]
    if not args.case_file or args.cases:
        cases = [c for c in cases if c["id"] in wanted]
    if flow is None:
        from src.rag import followup as followup_, interactive_flow as flow_
        flow, followup = flow_, followup_
    results = []
    second = [x for x in SECOND if not args.only or x[0] in {k.strip() for k in args.only.split(",")}]
    for c in cases:
        results.append(run_case(c, flow, followup, second))
        with open(args.out, "w", encoding="utf-8") as fh:              # after every case: a cut run keeps its rows
            json.dump({"results": results}, fh, ensure_ascii=False, indent=1)
    text = markdown(results, args.head)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return {"results": results}


if __name__ == "__main__":
    main()
