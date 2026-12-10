#!/usr/bin/env python3
"""79.19.40.11 (item 2): the day each Document was loaded, read from the BE ingest log -- for scripts/law_currency.py
--load-days. The graph stores no load date on a Document; post_process logs «document_hash=<hash>» at every ingestion,
on a line that starts with the day (YYYY-MM-DD), as SunnitAI-BE's scripts/delete_old_editions.py reads it. The latest day
a hash appears is its load day (a re-load moves it).

Standard library only: copy it to be2 and run it there (read-only: it reads the logs and writes one JSON file).

    python3 ingest_load_days.py --out /tmp/load_days.json                       # /var/log/sunnitai-ingest.log*
    python3 ingest_load_days.py --log /path/a.log --log /path/b.log.gz --out /tmp/load_days.json

Output: {"read": [files], "unreadable": [...], "first": day, "last": day, "days": {hash: day}}.
"""
import argparse
import glob
import gzip
import json
import re
import sys
from pathlib import Path

DEFAULT_LOG = "/var/log/sunnitai-ingest.log"
_DAY = re.compile(r"^\s*\[?(\d{4}-\d{2}-\d{2})")
_HASH = re.compile(r"document_hash=([0-9a-f]{64})")


def log_files(given):
    if given:
        return [Path(p) for p in given]
    return [Path(p) for p in sorted(glob.glob(DEFAULT_LOG + "*"))]


def read(paths):
    out = {"read": [], "unreadable": [], "first": None, "last": None, "days": {}}
    for path in paths:
        try:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    m = _DAY.match(line)
                    if not m:
                        continue
                    day = m.group(1)
                    out["first"] = day if out["first"] is None or day < out["first"] else out["first"]
                    out["last"] = day if out["last"] is None or day > out["last"] else out["last"]
                    for h in _HASH.findall(line):
                        if day > out["days"].get(h, ""):
                            out["days"][h] = day
            out["read"].append(str(path))
        except (OSError, EOFError) as exc:
            out["unreadable"].append(f"{path} ({exc.__class__.__name__})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", action="append", help="an ingest log (repeatable; .gz read); default the main log and "
                                                   "its rotations")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    got = read(log_files(args.log))
    Path(args.out).write_text(json.dumps(got, indent=1), encoding="utf-8")
    print(f"{len(got['days'])} hashes, days {got['first']} .. {got['last']}; read {len(got['read'])} files, "
          f"unreadable {len(got['unreadable'])}; {args.out}")
    return 0 if got["read"] else 1


if __name__ == "__main__":
    sys.exit(main())
