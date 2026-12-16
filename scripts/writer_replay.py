#!/usr/bin/env python3
"""v79.19.37 (C, lever 1b): the writer replayed on saved material -- one call per case with the «Linee» and the
«Confermati» the fit confirmed only (at most --cap texts, 8), against the full table the run gave it. Runs when Flav
opens the card (about 30 s a case). Nothing else of the pipeline runs.

The material is a diagnose_long run's case folder (cases/<id>.json and cases/<id>/llm/NN_*.txt): the writer's saved
call (the dump whose SYSTEM opens with WRITER_LEAD) -- its system text, its message and its reply. The reduced message
is the same message with the article blocks of «TESTI DEGLI ARTICOLI» kept only for the lines (LINEE) and the
«Confermati» the fit confirmed -- the status «confermato dal giudizio», or a verified «sì» judgment in the case's
applicability -- the lines first, at most --cap; the case, the points to clarify and the «Profili processuali
(calcolati)» unchanged. One call (opinion_writer._default_call: the writer's own settings) gives the reduced draft; the
full-table draft is the saved reply. Both go through the same code checks (opinion_writer.checks: each with the
articles its own message gave) and get the same procedural section (final_text), so a reviewer reads two answers alike.

Output, in OUT_DIR: blind/<case>.md (the two drafts as «Bozza A» and «Bozza B», the order drawn per case with
--seed), key.json ({case: {"A": "completo" | "ridotto", "B": …}} -- kept apart from the blind files), drafts.json (per
case: the texts kept and left out, the two drafts, their checks, the call's seconds and error).

    python scripts/writer_replay.py OUT_DIR CASES_DIR [CASES_DIR ...] [--cases id,id] [--cap 8] [--seed 37]

With several CASES_DIR (one a run), each case is named r<i>_<id>, i the folder's place in the arguments.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WRITER_LEAD = "Sei un avvocato italiano con lunga esperienza. Scrivi un parere legale"
ARTICLE_RE = re.compile(r"^ARTICOLO: (.+?)(?: — .*)?$")
STATUS_RE = re.compile(r"^STATO: (.*)$")
FIT_CONFIRMED = "confermato dal giudizio"
FULL, REDUCED = "completo", "ridotto"


def read_dump(path):
    """A saved call: {"header" {key: value}, "system", "user", "reply"} (diagnose_long._dump_llm's sections)."""
    text = open(path, encoding="utf-8").read()
    out = {"header": {}, "system": "", "user": "", "reply": ""}
    head, _, rest = text.partition("===== SYSTEM =====")
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            out["header"][key.strip()] = value.strip()
    system, _, rest = rest.partition("===== USER =====")
    user, _, rest = rest.partition("===== REPLY =====")
    reply = rest.split("===== RAW REPLY =====")[0]
    out.update(system=system.strip("\n"), user=user.strip("\n"), reply=reply.strip("\n"))
    return out


def writer_dump(case_dir):
    """The case's saved writer call (its SYSTEM opens with WRITER_LEAD), the last one; None."""
    found = [p for p in sorted(glob.glob(os.path.join(case_dir, "llm", "*.txt")))
             if read_dump(p)["system"].startswith(WRITER_LEAD)]
    return found[-1] if found else None


def split_message(user):
    """(before the texts, [(tier, label, status, block)], after the texts) of a writer message."""
    from src.rag import opinion_writer as O
    head_mark = f"{O.ARTICLES_HEADING}:"
    proc_mark = f"{O.PROCEDURE_HEADING}:"
    if head_mark not in user:
        return user, [], ""
    before, _, rest = user.partition(head_mark)
    body, sep, after = rest.partition(proc_mark)
    tiers = {f"{t.upper()}:": t for t in O.TIERS}
    blocks, tier, current = [], "", None
    for line in body.splitlines():
        if line.strip() in tiers:
            tier = tiers[line.strip()]
            current = None
            continue
        m = ARTICLE_RE.match(line)
        if m:
            current = {"tier": tier, "label": m.group(1).strip(), "status": "", "lines": [line]}
            blocks.append(current)
            continue
        if current is not None:
            s = STATUS_RE.match(line)
            if s and not current["status"]:
                current["status"] = s.group(1).strip()
            current["lines"].append(line)
    out = [(b["tier"], b["label"], b["status"], "\n".join(b["lines"]).strip()) for b in blocks]
    return before.rstrip() + "\n\n", out, (sep + after) if sep else ""


def verified_si(case):
    """The labels the case's applicability judged «sì», verified."""
    judgments = ((case or {}).get("applicability") or {}).get("judgments") or []
    return {str(j.get("article")) for j in judgments if isinstance(j, dict) and j.get("fit") == "si"
            and (j.get("verified") or j.get("state") == "verified")}


def reduced_message(user, confirmed=frozenset(), cap=8):
    """(the message with only the lines and the fit-confirmed «Confermati», at most cap texts -- the lines first --,
    the labels kept, the labels left out)."""
    from src.rag import opinion_writer as O
    before, blocks, after = split_message(user)
    if not blocks:
        return user, [], []
    lines = [b for b in blocks if b[0] == O.TIER_LINES]
    confirmed_blocks = [b for b in blocks if b[0] == O.TIER_CONFIRMED and
                        (FIT_CONFIRMED in b[2] or b[1] in confirmed)]
    kept = (lines + confirmed_blocks)[:cap]
    groups = []
    for tier in O.TIERS:
        own = [b[3] for b in kept if b[0] == tier]
        if own:
            groups.append(f"{tier.upper()}:\n\n" + "\n\n".join(own))
    text = before + f"{O.ARTICLES_HEADING}:\n\n" + "\n\n".join(groups) + ("\n\n" + after if after else "")
    kept_labels = [b[1] for b in kept]
    return text, kept_labels, [b[1] for b in blocks if b[1] not in kept_labels]


def case_text(user):
    from src.rag import opinion_writer as O
    head = f"{O.CASE_HEADING}:"
    rest = user.split(head, 1)[1] if head in user else user
    return re.split(r"\n\n(?=[A-ZÀ-Ü ]{6,}[^\n]*:\n)", rest, maxsplit=1)[0].strip()


def rendered_of(user):
    from src.rag import opinion_writer as O
    mark = f"{O.PROCEDURE_HEADING}:"
    return user.split(mark, 1)[1].strip() if mark in user else ""


def draft(raw, labels, user):
    """The printed draft: the code checks with the message's own articles, then the procedural section."""
    from src.rag import opinion_writer as O
    rendered = rendered_of(user)
    case = case_text(user)
    text, log = O.checks(raw or "", labels, rendered, None, known=f"{case}\n{user}", dated=f"{case}\n{rendered}") \
        if (raw or "").strip() else ("", O.empty_log())
    return O.final_text(text, rendered), log


def replay_case(case_json, case_dir, cap=8, call=None):
    """One case: {case, kept, dropped, full, reduced, checks_full, checks_reduced, seconds, error}."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from src.rag import opinion_writer as O
    path = writer_dump(case_dir)
    if not path:
        return {"error": "nessuna chiamata dello scrittore salvata"}
    saved = read_dump(path)
    case = json.load(open(case_json, encoding="utf-8")) if os.path.exists(case_json) else {}
    message, kept, dropped = reduced_message(saved["user"], verified_si(case), cap)
    all_labels = [b[1] for b in split_message(saved["user"])[1]]
    t0, error, raw = time.time(), "", ""
    try:
        raw = str((call or O._default_call)([SystemMessage(content=saved["system"]), HumanMessage(content=message)],
                                            O.max_tokens()) or "")     # 79.19.40.30: WRITER_MAX_TOKENS
    except Exception as exc:          # noqa: BLE001 -- the case is reported, the replay goes on
        error = f"{type(exc).__name__}: {exc}"[:300]
    full, log_full = draft(saved["reply"], all_labels, saved["user"])
    reduced, log_reduced = draft(raw, kept, message)
    return {"dump": os.path.basename(path), "kept": kept, "dropped": dropped, "texts_full": len(all_labels),
            "full": full, "reduced": reduced, "checks_full": log_full, "checks_reduced": log_reduced,
            "seconds": round(time.time() - t0, 1), "error": error}


def main(argv=None, call=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("cases_dirs", nargs="+")
    ap.add_argument("--cases", default="")
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--seed", type=int, default=37)
    args = ap.parse_args(argv)
    wanted = {x for x in args.cases.split(",") if x}
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out, "blind"), exist_ok=True)
    drafts, key = {}, {}
    for i, cases_dir in enumerate(args.cases_dirs, start=1):
        for case_json in sorted(glob.glob(os.path.join(cases_dir, "*.json"))):
            cid = os.path.basename(case_json)[:-5]
            name = f"r{i}_{cid}" if len(args.cases_dirs) > 1 else cid        # one folder a run: r1_, r2_ …
            if wanted and cid not in wanted:
                continue
            got = replay_case(case_json, os.path.join(cases_dir, cid), args.cap, call)
            drafts[name] = got
            print(json.dumps({"case": name, **{k: got.get(k) for k in ("kept", "texts_full", "seconds", "error")}},
                             ensure_ascii=False), flush=True)
            if got.get("error") and not got.get("reduced"):
                continue
            order = [FULL, REDUCED]
            rng.shuffle(order)
            key[name] = {"A": order[0], "B": order[1]}
            text = {FULL: got["full"], REDUCED: got["reduced"]}
            with open(os.path.join(args.out, "blind", f"{name}.md"), "w", encoding="utf-8") as fh:
                fh.write(f"# {name}\n\n## Bozza A\n\n{text[order[0]]}\n\n## Bozza B\n\n{text[order[1]]}\n")
    json.dump(key, open(os.path.join(args.out, "key.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(drafts, open(os.path.join(args.out, "drafts.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return drafts, key


if __name__ == "__main__":
    main()
