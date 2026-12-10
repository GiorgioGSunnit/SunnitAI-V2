#!/usr/bin/env python3
"""79.19.40.17 (part B4): two runs of the same case compared from their article traces (ARTICLE_TRACE on:
src/rag/article_trace.py).

    scripts/repeat_check.py SID1 SID2              the first answer of each session
    scripts/repeat_check.py SID1 SID2 --answer N   the N-th answer of each (1 = the first)
    scripts/repeat_check.py A.json B.json          trace files given by their paths

Prints, per channel (the stage as the trace names it: «vector·primary», «frame_query», «first_read·testo» …), how many
articles each run has and how many they share; then the same for the graded articles (any grade, grade 2 or more, grade
3), the step's lines (an article and its kind) and the lead (linea_principale): each run's and whether they are the
same. 79.19.40.18: first, whether each run used a stored reading of the case (READING_STORE) and the steps that
failed twice (channel_missing). No model call, no graph: JSON in, lines out."""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LEAD = "linea_principale"


def trace_path(sid_or_file: str) -> str:
    if sid_or_file.endswith(".json") or os.sep in sid_or_file:
        return sid_or_file
    from src.rag import article_trace
    return article_trace.path_of(sid_or_file)


def answer_of(data: Dict[str, Any], n: int = 1) -> Dict[str, Any]:
    answers = list((data or {}).get("answers") or [])
    return answers[n - 1] if 0 < n <= len(answers) else {}


def _norm(label: Any) -> str:
    return " ".join(str(label or "").split())


def channels(answer: Dict[str, Any]) -> Dict[str, Set[str]]:
    """{channel: the articles it brought}."""
    out: Dict[str, Set[str]] = {}
    for e in answer.get("articles") or []:
        for c in e.get("channels") or []:
            out.setdefault(str(c), set()).add(_norm(e.get("article")))
    return out


def graded(answer: Dict[str, Any], least: int = 0) -> Set[str]:
    return {_norm(e.get("article")) for e in answer.get("articles") or []
            if isinstance(e.get("grade"), int) and e["grade"] >= least}


def lines(answer: Dict[str, Any]) -> Set[Tuple[str, str]]:
    """{(article, its line's kind)} from the fate's «line» steps."""
    return {(_norm(e.get("article")), str(f.get("what") or "")) for e in answer.get("articles") or []
            for f in e.get("fate") or [] if f.get("stage") == "line"}


def lead(answer: Dict[str, Any]) -> str:
    return next((a for a, kind in sorted(lines(answer)) if kind == LEAD), "")


def row(name: str, a: Set[Any], b: Set[Any], width: int) -> str:
    return f"{name:<{width}} {len(a):>6} {len(b):>6} {len(a & b):>7}"


def reading(answer: Dict[str, Any]) -> str:
    """79.19.40.18 (part 2e): whether the run used a stored reading of the case -- «memorizzata» (hit), «in parte»
    (partial: some calls made), «nuova» (miss: made and stored), «seguito» (a follow-up), «spenta» (off), «-» (none)."""
    got = (answer or {}).get("reading_store") or {}
    word = {"hit": "memorizzata", "partial": "in parte", "miss": "nuova", "follow_up": "seguito",
            "off": "spenta"}.get(str(got.get("result") or ""), "-")
    more = [f"{k} {got[k]}" for k in ("reused", "made") if got.get(k) is not None]
    return word + (f" ({', '.join(more)})" if more else "")


def missing(answer: Dict[str, Any]) -> str:
    """79.19.40.18 (part 1b): the steps that failed twice in the run (channel_missing), «nessuno» when none."""
    got = [f"{m.get('step')} ({m.get('reason')})" for m in (answer or {}).get("channel_missing") or []]
    return "; ".join(got) or "nessuno"


def report(one: Dict[str, Any], two: Dict[str, Any]) -> List[str]:
    ca, cb = channels(one), channels(two)
    names = sorted(set(ca) | set(cb))
    width = max([len(n) for n in names] + [24])
    out = [f"lettura del caso: run 1 {reading(one)}, run 2 {reading(two)}",
           f"canali mancanti: run 1 {missing(one)}; run 2 {missing(two)}", ""]
    out += [f"{'canale':<{width}} {'run 1':>6} {'run 2':>6} {'comuni':>7}"]
    out += [row(n, ca.get(n, set()), cb.get(n, set()), width) for n in names]
    out += ["", f"{'graduati':<{width}} {'run 1':>6} {'run 2':>6} {'comuni':>7}"]
    for name, least in (("qualsiasi grado", 0), ("grado 2 o più", 2), ("grado 3", 3)):
        out.append(row(name, graded(one, least), graded(two, least), width))
    la, lb = lines(one), lines(two)
    out += ["", f"{'linee':<{width}} {'run 1':>6} {'run 2':>6} {'comuni':>7}", row("articolo e tipo", la, lb, width),
            row("solo l'articolo", {a for a, _ in la}, {a for a, _ in lb}, width)]
    for a, kind in sorted(la - lb):
        out.append(f"  solo run 1: {a} ({kind})")
    for a, kind in sorted(lb - la):
        out.append(f"  solo run 2: {a} ({kind})")
    pa, pb = lead(one), lead(two)
    out += ["", f"linea principale: run 1 {pa or '-'}, run 2 {pb or '-'} -- {'uguale' if pa == pb else 'diversa'}"]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    n = 1
    if "--answer" in args:
        i = args.index("--answer")
        try:
            n = int(args[i + 1])
        except (IndexError, ValueError):
            print("repeat_check: --answer needs a number", file=sys.stderr)
            return 2
        del args[i:i + 2]
    if len(args) != 2 or any(a in ("-h", "--help") for a in args):
        print(__doc__)
        return 0 if args and args[0] in ("-h", "--help") else 2
    data = []
    for sid in args:
        path = trace_path(sid)
        try:
            with open(path, encoding="utf-8") as f:
                data.append(json.load(f))
        except (OSError, ValueError) as exc:
            print(f"repeat_check: cannot read {path}: {exc}", file=sys.stderr)
            return 1
    one, two = answer_of(data[0], n), answer_of(data[1], n)
    if not one or not two:
        print(f"repeat_check: answer {n} missing in {'the first' if not one else 'the second'} trace", file=sys.stderr)
        return 1
    print(f"sessioni {data[0].get('sid') or args[0]} / {data[1].get('sid') or args[1]}, risposta {n}")
    print("\n".join(report(one, two)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
