#!/usr/bin/env python3
"""79.19.40.18 (part 2c): the stored readings of cases (READING_STORE: src/rag/reading_store.py), under
STATE_DIR/reading_store/.

    scripts/reading_store.py list                  every entry: key, build, when, calls, steps, the case's opening
    scripts/reading_store.py show KEY              one entry, whole (JSON)
    scripts/reading_store.py clear KEY             remove one entry
    scripts/reading_store.py clear --old           remove the entries of builds other than this checkout's VERSION
    scripts/reading_store.py clear --all           remove every entry

No model call, no graph: files in, lines out. Exit 2 on bad arguments, 1 on a key not found."""
from __future__ import annotations

import json
import os
import sys
from typing import Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from src.rag import reading_store
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    verb, rest = args[0], args[1:]
    if verb == "list" and not rest:
        got = reading_store.entries()
        print(f"{len(got)} letture in {reading_store.folder()} (build attuale {reading_store.version()})")
        for e in got:
            print(f"{e['key']}  {e['version']}  {e['at']}  chiamate {e['calls']}  letture {e['readings']}  "
                  f"{', '.join(e['steps'])}")
            print(f"    {' '.join(str(e['text']).split())[:120]}")
        return 0
    if verb == "show" and len(rest) == 1:
        data = reading_store.show(rest[0])
        if data is None:
            print(f"reading_store: no entry {rest[0]}", file=sys.stderr)
            return 1
        print(json.dumps(data, ensure_ascii=False, indent=1))
        return 0
    if verb == "clear" and len(rest) == 1:
        if rest[0] == "--all":
            n = reading_store.clear()
        elif rest[0] == "--old":
            n = reading_store.clear(other_builds=True)
        else:
            n = reading_store.clear(key=rest[0])
            if not n:
                print(f"reading_store: no entry {rest[0]}", file=sys.stderr)
                return 1
        print(f"rimosse {n}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
