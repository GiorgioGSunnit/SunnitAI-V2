#!/usr/bin/env python3
"""79.19.40.62 (part 4): NOTE_FACT_STATES and NOTE_AUTHORITY replayed on a saved baseline run -- no model call.

    scripts/notes_replay.py BASELINE_DIR NOTES_DIR --out OUT_DIR [--states on|off] [--authority on|off]

BASELINE_DIR: a run made with RUN_RECORD on (scripts/repeat_run.py: run_header.json, and one folder a case with its
stages.json). NOTES_DIR: a notes folder (the format NOTES_DIR_LOAD reads; each file checked as the loader checks it).
--states / --authority (default off): the two switches for the replay; every other switch as the case's record says.

The baseline is never written: every file is opened read-only, OUT_DIR inside BASELINE_DIR is refused, and the sha256
of every baseline file read goes into the output and is checked again at the end (a change: exit 1).

For each case, from the saved fact replies (stages.json «notes» «per_note»: facts, not_facts, branches), each judged
note's state and authority level before (as the record has them; a level the record does not carry is computed with
the record's own switches, and said so) and after; what would be handed to the line step under each key (the note
articles by label, not resolved against the answer's norms; a «fetch» or guide article the fit said «no» to left
out); and the main article:
  determined        a «fix» level sets it (the article);
  same as baseline  the baseline's line is still allowed (in the bound set when there is one; not a line only a note's
                    pin gave that the replay no longer gives);
  needs the model   otherwise -- the model's choice is never guessed.
A case whose record holds no fact replies is said so, never rebuilt.

Output: replay.jsonl (one line per case and note), replay.md (the case-by-case table and the counts), and
replay_summary.json (the counts, the hashes). Exit 0, 1 when a baseline file changed, 2 on bad arguments.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.rag import distinction_notes as DN  # noqa: E402

HANDED_KEYS = ("lead", "branch_lead", "subordinate", "bound", "recommended", "articles")
FETCH_ONLY = "fetch"                # .61 with no lead and no branch: the note's «fetch» articles only
NOT_APPLIED = "not_applied"         # judged, applies, kept out by «yields_to» or NOTES_MAX
MAIN_DETERMINED, MAIN_SAME, MAIN_MODEL = "determined", "same as baseline", "needs the model"
NOTE_SWITCHES = ("DISTINCTION_NOTES", "NOTE_FACTS_EACH", "NOTE_BRANCHES", "NOTE_BRANCH_BOUND", "NOTE_LEAD",
                 "NOTE_FACT_STATES", "NOTE_AUTHORITY", "NOTES_DIR_LOAD", "NOTE_FACTS_CHECK")
WHY_NO_RECORD = "nessuno stages.json per il caso"                                                   # «bozza»
WHY_NO_REPLIES = "il record non ha le risposte sui fatti (per_note)"                                # «bozza»
WHY_NOTE_MISSING = "nota assente dalla cartella"                                                    # «bozza»


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str) -> Any:
    with open(path, "rb") as f:                 # read-only
        return json.loads(f.read().decode("utf-8"))


def inside(path: str, folder: str) -> bool:
    p, f = os.path.realpath(path), os.path.realpath(folder)
    return p == f or os.path.commonpath([p, f]) == f


@contextlib.contextmanager
def switches(values: Dict[str, Any]) -> Iterator[None]:
    """The note switches set as given (a bool: true / false; a word as it is), the others of NOTE_SWITCHES unset."""
    keys = set(NOTE_SWITCHES) | set(values)
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in values.items():
            os.environ[k] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def load_notes(folder: str) -> Dict[str, Dict[str, Any]]:
    """{id: note} of the folder's files (name order), each checked as the loader checks it (a skipped note absent);
    an id in two files absent."""
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".json"))
    seen: Dict[str, List[Dict[str, Any]]] = {}
    for n in names:
        for note, _ in DN._read_notes_file(os.path.join(folder, n))["notes"]:
            seen.setdefault(note["id"], []).append(note)
    return {k: v[0] for k, v in seen.items() if len(v) == 1}


def case_switches(stages: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in (stages.get("switches") or {}).items() if k in NOTE_SWITCHES}


def entry_after(note: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
    """The entry the replay's switches give from the saved reply (facts, not_facts, branches)."""
    got = {"facts": dict(entry.get("facts") or {}), "not_facts": dict(entry.get("not_facts") or {})}
    out: Dict[str, Any] = {**got, **({"branches": entry["branches"]} if "branches" in entry else {})}
    if DN.states_on():
        st = DN.each_state(got, note)
        out.update(applies=st["state"] in (DN.FULL, DN.OPEN), why=st["why"], state=st["state"],
                   fact_states=st["fact_states"], contradicted_soft=st["contradicted_soft"],
                   depends_on=st["depends_on"])
    else:
        applies, why = DN.each_decide(got)
        out.update(applies=applies, why=why)
    return out


def level_of(note: Dict[str, Any], entry: Dict[str, Any], choice: Dict[str, Any],
             escape: Optional[Dict[str, Any]]) -> str:
    """The level under the switches set: NOTE_AUTHORITY's table; else an open note «guide»; else .61's (a chosen
    branch or a note «lead»: fix; branches none chosen: bound; neither: fetch)."""
    st = DN._state_of(entry)
    if st == DN.OUT:
        return DN.REJECT
    if DN.authority_on():
        return DN.authority(note, entry, choice, escape)
    if DN.states_on() and st == DN.OPEN:
        return DN.GUIDE
    if DN.branches_of(note):
        return DN.FIX if choice.get("chosen") else DN.BOUND
    return DN.FIX if note.get("lead") and DN.note_lead() else FETCH_ONLY


def applied_order(judged: Sequence[str], entries: Dict[str, Dict[str, Any]], notes: Dict[str, Dict[str, Any]],
                  limit: int) -> List[str]:
    """match's order with NOTE_FACTS_EACH: the notes that apply, «yields_to» out, more facts first, then the judging
    order; at most «limit»."""
    fits = [nid for nid in judged if nid in notes and entries.get(nid, {}).get("applies")]
    yielded = {nid for nid in fits if any(str(y) in fits for y in notes[nid].get("yields_to") or [])}
    fits = [nid for nid in fits if nid not in yielded]
    fits.sort(key=lambda nid: (-len(DN.facts_of(notes[nid])[0]), list(judged).index(nid)))
    return fits[:limit]


def said_no(fit: Dict[str, Any], label: str) -> bool:
    for k, v in (fit.get("verdicts") or {}).items():
        if DN.identity(k) == DN.identity(label) and isinstance(v, dict) and str(v.get("fit") or "") == "no":
            return True
    return False


def handed(items: Sequence[Tuple[Dict[str, Any], str, Dict[str, Any]]], fit: Dict[str, Any]) -> Dict[str, List[str]]:
    """What the line step would be handed, by key, from the applied notes' levels (apply's and branch_record's
    rules, by label)."""
    out: Dict[str, List[str]] = {k: [] for k in HANDED_KEYS}
    settling = [(n, c) for n, lv, c in items if lv == DN.FIX]
    line_from = next((n for n, c in settling if c.get("chosen")), None)
    for n, lv, c in items:
        out["articles"] += [x for x in DN.fetch_labels([n]) if not said_no(fit, x)]
    for n, c in settling:
        bid = c.get("chosen")
        mine = next((b for b in DN.branches_of(n) if b["id"] == bid), None) if bid else None
        if mine is not None:
            if n is line_from:
                out["lead"].append(mine["lead"])
                out["branch_lead"].append(mine["lead"])
            else:
                out["subordinate"].append(mine["lead"])
            out["subordinate"] += [b["lead"] for b in DN.branches_of(n) if b["id"] != bid]
        if DN.note_lead():
            out["lead"] += DN.lead_labels([n])
    settled = line_from is not None or bool(out["lead"])
    if DN.bound_on():
        eligible = [(n, c) for n, lv, c in items if lv == DN.BOUND and DN.branches_of(n)]
        for i, (n, c) in enumerate(eligible):
            met = [b for b in DN.branches_of(n) if ((c.get("branches") or {}).get(b["id"]) or {}).get("met")]
            mine = met if len(met) >= 2 else DN.branches_of(n)
            if settled or i > 0:
                out["subordinate"] += [b["lead"] for b in DN.branches_of(n)]
            else:
                out["bound"] += [b["lead"] for b in mine]
                out["subordinate"] += [b["lead"] for b in DN.branches_of(n) if b not in mine]
    for n, lv, c in items:
        if lv == DN.RECOMMEND:
            out["recommended"] += DN.recommended_of(n, c)
        elif lv == DN.GUIDE:
            out["articles"] += [x for x in DN.guide_of(n) if not said_no(fit, x)]
    pinned = {DN.identity(x) for x in out["lead"] + out["bound"]}
    out["subordinate"] = [x for x in out["subordinate"] if DN.identity(x) not in pinned]
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def main_article(base_line: str, before: Dict[str, List[str]], after: Dict[str, List[str]]) -> Dict[str, str]:
    """{outcome, article?}: a fix lead -- determined; the baseline's line still allowed -- same as baseline; else the
    model."""
    if after.get("branch_lead") or after.get("lead"):
        return {"outcome": MAIN_DETERMINED, "article": (after.get("branch_lead") or after["lead"])[0]}
    if not base_line:
        return {"outcome": MAIN_MODEL}
    k = DN.identity(base_line)
    if after.get("bound"):
        ok = any(DN.identity(x) == k for x in after["bound"])
        return {"outcome": MAIN_SAME if ok else MAIN_MODEL}
    pinned_before = any(DN.identity(x) == k for x in list(before.get("lead") or []) + list(before.get("bound") or []))
    offered_after = any(DN.identity(x) == k for x in list(after.get("recommended") or []) +
                        list(after.get("articles") or []))
    only_sub = any(DN.identity(x) == k for x in after.get("subordinate") or [])
    if only_sub or (pinned_before and not offered_after):
        return {"outcome": MAIN_MODEL}
    return {"outcome": MAIN_SAME}


def replay_case(case: str, stages: Dict[str, Any], notes_dir: str, states: bool, auth: bool) -> List[Dict[str, Any]]:
    rec_notes = stages.get("notes") or {}
    per = {k: v for k, v in (rec_notes.get("per_note") or {}).items() if isinstance(v, dict)}
    if not per or not any("facts" in v for v in per.values()):
        return [{"case": case, "note": None, "no_fact_replies": True, "why": WHY_NO_REPLIES}]
    judged = [str(x) for x in rec_notes.get("judged") or list(per)]
    known = {str(s.get("id")) for s in stages.get("sentences") or [] if isinstance(s, dict)}
    fit = stages.get("fit") or {}
    base_sw = case_switches(stages)
    limit = int((stages.get("settings") or {}).get("NOTES_MAX") or DN.MAX_APPLIED)
    base_line = str((stages.get("line_step") or {}).get("line") or "")
    recorded_handed = rec_notes.get("handed") if isinstance(rec_notes.get("handed"), dict) else None
    recorded_auth = rec_notes.get("authority") or {}
    recorded_guide = set(rec_notes.get("guide") or [])
    applied_before = [str(x) for x in rec_notes.get("applied") or []]
    rows: Dict[str, Dict[str, Any]] = {}
    with switches(base_sw):
        notes = load_notes(notes_dir)
        items_before = []
        for nid in judged:
            entry = per.get(nid) or {}
            note = notes.get(nid)
            row = rows.setdefault(nid, {"case": case, "note": nid})
            if note is None or "facts" not in entry:
                row["why"] = WHY_NOTE_MISSING if note is None else WHY_NO_REPLIES
                continue
            choice = DN.branch_choice(note, entry, known)
            row["state_before"] = DN._state_of(entry)
            if nid in recorded_auth:
                row["level_before"], row["level_before_source"] = recorded_auth[nid].get("level"), "recorded"
            elif nid in recorded_guide:
                row["level_before"], row["level_before_source"] = DN.GUIDE, "recorded"
            else:
                lv = level_of(note, entry, choice, DN.escape_of(fit, note, entry, known))
                row["level_before"], row["level_before_source"] = lv, "computed (the record's switches)"
            if row["state_before"] != DN.OUT and nid not in applied_before:
                row["level_before"] = NOT_APPLIED
            row["applied_before"] = nid in applied_before
            if nid in applied_before:
                items_before.append((note, row["level_before"], choice))
        before_handed = recorded_handed if recorded_handed is not None else handed(items_before, fit)
    after_sw = {**base_sw, "NOTE_FACT_STATES": states, "NOTE_AUTHORITY": auth}
    with switches(after_sw):
        notes = load_notes(notes_dir)
        entries = {nid: entry_after(notes[nid], per[nid]) for nid in judged
                   if nid in notes and "facts" in (per.get(nid) or {})}
        applied_after = applied_order(judged, entries, notes, limit)
        items_after = []
        for nid in judged:
            row = rows[nid]
            if nid not in entries:
                continue
            note, entry = notes[nid], entries[nid]
            choice = DN.branch_choice(note, entry, known)
            esc = DN.escape_of(fit, note, entry, known)
            lv = level_of(note, entry, choice, esc)
            row["state_after"] = DN._state_of(entry)
            row["level_after"] = lv if lv == DN.REJECT or nid in applied_after else NOT_APPLIED
            row["applied_after"] = nid in applied_after
            row["escape_after"] = esc
            if nid in applied_after:
                items_after.append((note, lv, choice))
        after_handed = handed(items_after, fit)
    main = main_article(base_line, before_handed, after_handed)
    out = []
    for nid in judged:
        row = rows[nid]
        row.update(baseline_line=base_line, handed_before=before_handed,
                   handed_before_source="recorded" if recorded_handed is not None else "computed",
                   handed_after=after_handed, main=main)
        out.append(row)
    return out


def counts(lines: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cases: Dict[str, Dict[str, Any]] = {}
    out = {"cases": 0, "notes": 0, "changed_states": 0, "changed_levels": 0,
           "main": {MAIN_DETERMINED: 0, MAIN_SAME: 0, MAIN_MODEL: 0}, "main_changed": 0, "cases_without_replies": []}
    for x in lines:
        cases.setdefault(x["case"], x)
        if x.get("no_fact_replies") or x.get("no_record"):
            continue
        if x.get("note") is not None and "state_after" in x:
            out["notes"] += 1
            out["changed_states"] += x.get("state_before") != x.get("state_after")
            out["changed_levels"] += x.get("level_before") != x.get("level_after")
    out["cases"] = len(cases)
    for case, x in cases.items():
        if x.get("no_fact_replies") or x.get("no_record"):
            out["cases_without_replies"].append(case)
            continue
        m = x.get("main") or {}
        out["main"][m.get("outcome") or MAIN_MODEL] += 1
        if m.get("outcome") == MAIN_DETERMINED and DN.identity(m.get("article")) != DN.identity(x.get("baseline_line")):
            out["main_changed"] += 1
    return out


def markdown(lines: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    c = summary["counts"]
    out = [f"# Notes replay ({summary['baseline']})", "",
           f"Notes folder: {summary['notes_dir']}. NOTE_FACT_STATES {summary['states']}, NOTE_AUTHORITY "
           f"{summary['authority']}. Baseline files unchanged: {summary['baseline_unchanged']}.", "",
           "| case | note | state before → after | level before → after | main article |",
           "|---|---|---|---|---|"]
    for x in lines:
        if x.get("no_fact_replies") or x.get("no_record"):
            out.append(f"| {x['case']} | — | {x.get('why')} | | |")
            continue
        m = x.get("main") or {}
        main = m.get("outcome", "") + (f" ({m['article']})" if m.get("article") else "")
        if "state_after" not in x:
            out.append(f"| {x['case']} | {x['note']} | {x.get('why', '')} | | {main} |")
            continue
        out.append(f"| {x['case']} | {x['note']} | {x.get('state_before')} → {x.get('state_after')} | "
                   f"{x.get('level_before')} → {x.get('level_after')} | {main} |")
    out += ["", "## Counts", "",
            f"- cases: {c['cases']}",
            f"- notes replayed: {c['notes']}",
            f"- changed states: {c['changed_states']}",
            f"- changed levels: {c['changed_levels']}",
            f"- main article determined: {c['main'][MAIN_DETERMINED]}",
            f"- main article same as baseline: {c['main'][MAIN_SAME]}",
            f"- main article needs the model: {c['main'][MAIN_MODEL]}",
            f"- main article changed (determined, not the baseline's): {c['main_changed']}",
            f"- cases without fact replies: {len(c['cases_without_replies'])}"
            + (f" ({', '.join(c['cases_without_replies'])})" if c["cases_without_replies"] else "")]
    return "\n".join(out) + "\n"


def baseline_cases(base: str) -> Tuple[List[str], Optional[str]]:
    """(the case folders in the header's order, then any other with a stages.json in name order; the header's path)."""
    head = os.path.join(base, "run_header.json")
    order: List[str] = []
    if os.path.isfile(head):
        order = [str(x) for x in (read_json(head).get("cases") or [])]
    others = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and d not in order)
    return order + [d for d in others if os.path.isfile(os.path.join(base, d, "stages.json"))], \
        head if os.path.isfile(head) else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    opts: Dict[str, str] = {}
    rest: List[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--out", "--states", "--authority"):
            if i + 1 >= len(args):
                print(f"notes_replay: {args[i]} needs a value", file=sys.stderr)
                return 2
            opts[args[i][2:]] = args[i + 1]
            i += 2
            continue
        rest.append(args[i])
        i += 1
    if len(rest) != 2 or "out" not in opts:
        print(__doc__, file=sys.stderr)
        return 2
    base, notes_dir = rest
    flags = {}
    for k in ("states", "authority"):
        v = opts.get(k, "off").lower()
        if v not in ("on", "off"):
            print(f"notes_replay: --{k} takes on or off", file=sys.stderr)
            return 2
        flags[k] = v == "on"
    if not os.path.isdir(base) or not os.path.isdir(notes_dir):
        print("notes_replay: the baseline and the notes folder must be folders", file=sys.stderr)
        return 2
    out_dir = opts["out"]
    if inside(out_dir, base):
        print("notes_replay: the output may not be inside the baseline folder", file=sys.stderr)
        return 2
    cases, head = baseline_cases(base)
    read = ([head] if head else []) + [os.path.join(base, c, "stages.json") for c in cases
                                       if os.path.isfile(os.path.join(base, c, "stages.json"))]
    hashes = {os.path.relpath(p, base): sha256_of(p) for p in read}
    lines: List[Dict[str, Any]] = []
    for case in cases:
        path = os.path.join(base, case, "stages.json")
        if not os.path.isfile(path):
            lines.append({"case": case, "note": None, "no_record": True, "why": WHY_NO_RECORD})
            continue
        lines += replay_case(case, read_json(path), notes_dir, flags["states"], flags["authority"])
    again = {rel: sha256_of(os.path.join(base, rel)) for rel in hashes}
    unchanged = again == hashes
    os.makedirs(out_dir, exist_ok=True)
    summary = {"baseline": os.path.abspath(base), "notes_dir": os.path.abspath(notes_dir),
               "states": "on" if flags["states"] else "off", "authority": "on" if flags["authority"] else "off",
               "counts": counts(lines), "baseline_sha256": hashes, "baseline_unchanged": unchanged,
               **({} if unchanged else {"baseline_changed": sorted(k for k in hashes if again.get(k) != hashes[k])})}
    with open(os.path.join(out_dir, "replay.jsonl"), "w", encoding="utf-8") as f:
        for x in lines:
            f.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    with open(os.path.join(out_dir, "replay.md"), "w", encoding="utf-8") as f:
        f.write(markdown(lines, summary))
    with open(os.path.join(out_dir, "replay_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, sort_keys=True)
    c = summary["counts"]
    print(f"notes_replay: {c['cases']} case(s), {c['notes']} note(s); states changed {c['changed_states']}, levels "
          f"changed {c['changed_levels']}; main {c['main']}; out {out_dir}")
    if not unchanged:
        print("notes_replay: a baseline file changed during the replay", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
