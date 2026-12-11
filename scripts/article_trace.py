#!/usr/bin/env python3
"""79.19.40.15 (item 6): one session's article trace (ARTICLE_TRACE on: src/rag/article_trace.py), in plain lines.

    scripts/article_trace.py SID                 every article of every answer of the session, one block each
    scripts/article_trace.py SID ARTICLE         one article's path («640 c.p.», «art. 21-quinquies l. 241/1990»)
    scripts/article_trace.py FILE.json [ARTICLE] a trace file given by its path
    scripts/article_trace.py SID --line          79.19.40.20: per answer, the list the line step was given (in its
                                                 order: C candidates, D, R records) and its raw reply

SID is read from <logs>/article_trace/<SID>.json (state_paths.logs_dir(): STATE_DIR/logs). Nothing truncated. No model
call, no graph: JSON in, lines out. Synthetic or the user's own runs only."""
from __future__ import annotations

import json
import os
import sys
from typing import List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def trace_path(sid_or_file: str) -> str:
    if sid_or_file.endswith(".json") or os.sep in sid_or_file:
        return sid_or_file
    from src.rag import article_trace
    return article_trace.path_of(sid_or_file)


def lines(data: dict, article: str = "", line: bool = False) -> List[str]:
    from src.rag import article_trace
    out: List[str] = [f"sessione {data.get('sid') or '-'}"]
    answers = list(data.get("answers") or [])
    if line:                # 79.19.40.20 (item 2b)
        for i, a in enumerate(answers, 1):
            out += ["", f"risposta {i} ({a.get('at') or '-'})"] + article_trace.line_step_lines(a)
        return out
    if article:
        found = False
        for i, a in enumerate(answers, 1):
            for e in article_trace.find([a], article):
                out += ["", f"risposta {i} ({a.get('at') or '-'})"] + article_trace.article_lines(e)
                found = True
        if not found:
            out.append(f"art. {article}: non presente nella traccia")
        return out
    for i, a in enumerate(answers, 1):
        out += ["", f"risposta {i} ({a.get('at') or '-'}): {len(a.get('articles') or [])} articoli"]
        for name, g in (a.get("gates") or {}).items():
            out.append(f"  {name}: tagliati {g.get('cut')}, passati come candidati forti {g.get('passed')}")
        for e in a.get("articles") or []:
            out += [""] + article_trace.article_lines(e)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    path = trace_path(args[0])
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"article_trace: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    rest = [a for a in args[1:] if a != "--line"]
    print("\n".join(lines(data, " ".join(rest).strip(), line="--line" in args[1:])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
