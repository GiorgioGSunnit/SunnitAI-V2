#!/usr/bin/env python3
"""v79.19.35.1: the analysis step replayed on the saved materials of the calls that failed -- one call each, before
and after the shorter reply format. Run only when the card is free (Flav says).

The material is the first failed call's prompt a recall run saved (scripts/retrieval_recall.py: the writer view's
analysis_step «malformed» -- 79.19.34 on -- and «failed», 79.19.35.1 on: a timed-out call with its prompt; the civil
part's too). «before»: that prompt as sent (the system text of its day); «after»: the same facts and norms with
today's system text (analysis_step.prompt_system: the elements without their article restated, the affermazioni di
diritto as at most three period ids). Each is one call with the step's own kwargs (analysis_step.request_kwargs:
temperature 0, thinking off, max_tokens as data/analysis_step.json), no deadline. Reported per case and side: the reply
complete (finish_reason not «length»), the JSON parsed (analysis_step.parse_reply), the lead (linea_principale's
«articolo» as the model wrote it), the reply's characters and tokens, the seconds.

    run.sh scripts/step_replay.py OUT.json RECALL.json [RECALL.json ...] [--cases id,id] [--side before|after|both]

v79.19.36 (--line-step): the new step (src/rag/line_step.py) replayed instead, one call per case: a saved line-step
call's prompt resent as it was; a saved 79.19.35 prompt (the old step's) read back into the step's input (line_input:
the facts, the questions and the norms the prompt sent, the frame, the charge, the records' grades, the reranker's
places and the contract type the recall result kept beside it -- the norms' text only where the prompt carried it) and
the candidates built from it (line_step.line_candidates). Reported per case: the candidates, the reply, parsed (the
strict reader), the lead, tokens, seconds.

    run.sh scripts/step_replay.py OUT.json RECALL.json [...] --line-step [--cases id,id]

v79.19.36.2 (--dry, with --line-step): no call -- per case the candidates, the step's «line_candidate_order» log and
the two messages as they would be sent (no card needed). The rebuilt input carries the recall's fit verdicts (the
writer view's «fit» «verdicts»: each norm's fit_check, its verified «no» -- as analysis_step.inputs sets them; the
recall keeps no «perché») and the frame's matters it kept («frame_matters»).

    python scripts/step_replay.py OUT.json RECALL.json [...] --line-step --dry [--cases id,id]

v79.19.37 (D, lever 3, --repeat N): can the model server repeat itself? One saved prompt (a diagnose_long dump:
cases/<id>/llm/01_other_read.txt, the first reading) sent N times on an idle server, then N times while --load calls
run beside it (the other dumps of the same llm folder, or --load-dumps, sent round robin by --load threads, started
before the first measured call and stopped after the last). Each call with the step's request settings (temperature
0, the deterministic seed, thinking off) and the dump's own max_tokens. Reported: per phase the distinct replies and
how many equal the first idle reply; whether the idle replies and the loaded ones are the same. Identical when idle and
different under load points at batching; different when idle, elsewhere. Runs when Flav opens the card.

    python scripts/step_replay.py OUT.json --repeat 5 --dump CASE/llm/01_other_read.txt [--load 4] [--load-dumps GLOB]

79.19.39 (lever B, --elements): the elements call (src/rag/line_elements.py) on saved case answers (a run's
cases/<id>.json): the lines the writer was given (opinion_writer «lines», the leading first), each line's elements its
record's requisites (no procedibilità condition, none «non pertinente») with the record's verdicts, the case's numbered
sentences (an allegation with its speaker), the client's side as the posture kept it (79.19.39.3: the lines given as
the call's candidates, C1.. in order). --dry: no call -- per case the lines, the elements and the messages with their
characters (79.19.39.3: one call per candidate, each its own message). Without --dry the calls (line_elements.run: the
strict reader, one retry each, the 20 s shared), reported per case: the status, the verdicts against the records'
(«changed»), the fact ids dropped, the invented candidate ids dropped, the seconds and the calls. The card waits until
Flav says.

    python scripts/step_replay.py OUT.json CASE.json [CASE.json ...] --elements [--dry]
"""
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def saved_calls(result):
    """[(part, the call)]: the case's failed step calls that kept a prompt, the step's then the civil part's."""
    step = (((result.get("round1") or {}).get("writer") or {}).get("analysis_step") or {})
    out = []
    for part, view in (("penale/principale", step), ("civile", step.get("civil") or {})):
        for c in list(view.get("malformed") or []) + list(view.get("failed") or []):
            if c.get("prompt"):
                out.append((part, c))
    return out


def messages_of(prompt, system=None):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    kinds = {"system": SystemMessage, "assistant": AIMessage, "user": HumanMessage}
    out = []
    for m in prompt:
        content = m.get("content") or ""
        if m.get("role") == "system" and system is not None:
            content = system
        out.append(kinds.get(m.get("role"), HumanMessage)(content=content))
    return out


def one_call(messages, call=None):
    """{complete, parsed, lead, finish_reason, chars, tokens_in, tokens_out, seconds, error}; call(messages, kwargs)
    -> (text, finish_reason, tokens_in, tokens_out) replaces the model (tests)."""
    from src.rag import ai_chat, analysis_step as A
    kwargs = A.request_kwargs()
    t0 = time.time()
    try:
        if call is not None:
            text, finish, t_in, t_out = call(messages, kwargs)
        else:
            response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
            text = ai_chat._reply_text(response, kwargs.get("max_tokens"))
            finish = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
            t_in, t_out = ai_chat._usage(response)
    except Exception as exc:        # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:300], "seconds": round(time.time() - t0, 1)}
    out = {"finish_reason": finish, "complete": finish != "length", "chars": len(text or ""), "tokens_in": t_in,
           "tokens_out": t_out, "seconds": round(time.time() - t0, 1), "max_tokens": kwargs.get("max_tokens")}
    try:
        data = A.parse_reply(text)
        out["parsed"] = True
        lead = (data.get("linea_principale") or {}) if isinstance(data, dict) else {}
        out["lead"] = lead.get("articolo") if isinstance(lead, dict) else None
        out["statements"] = len(data.get("affermazioni_di_diritto") or []) if isinstance(data, dict) else None
    except Exception as exc:        # noqa: BLE001
        out.update(parsed=False, lead=None, parse_error=str(exc)[:200])
    out["reply"] = text
    return out


_ARTICLE_RE = re.compile(r"^ARTICOLO: (.+?)(?: \((?:rimedio|[^)]*mai una linea)[^)]*\))?$")
_ELEMENT_RE = re.compile(r"^- \[[^\]]+\] (.+)$")
_PERIOD_RE = re.compile(r"^\[A[^\]]*\.\d+\] (.+)$")
_FACT_RE = re.compile(r"^(S\d+) (?:\[[^\]]*\] )?(.+)$")


def prompt_parts(prompt):
    """A saved 79.19.35 prompt's user message read back: {"sentences", "questions", "norms"} -- norms [{article,
    rubrica, text (its periods joined; "" when the prompt omitted them), elements [{id, testo}]}]."""
    from src.rag import analysis_step as A
    labels = A.config()["labels"]
    user = next((m.get("content") or "" for m in prompt if m.get("role") == "user"), "")
    out = {"sentences": [], "questions": [], "norms": []}
    section, norm = "", None
    for line in user.splitlines():
        line = line.rstrip()
        if line.startswith(labels["facts"] + ":"):
            section = "facts"
            continue
        if line.startswith(labels["norms"] + ":"):
            section = "norms"
            continue
        if line.startswith(labels["questions"] + ":"):
            section = "questions"
            continue
        if section == "facts":
            m = _FACT_RE.match(line)
            if m:
                out["sentences"].append({"id": m.group(1), "text": m.group(2), "source": "testo"})
        elif section == "questions":
            if line.startswith("- "):
                out["questions"].append(line[2:].strip())
        elif section == "norms":
            m = _ARTICLE_RE.match(line)
            if m:
                norm = {"article": m.group(1).strip(), "rubrica": "", "text": "", "elements": []}
                out["norms"].append(norm)
            elif norm is not None and line.startswith("Rubrica: "):
                norm["rubrica"] = line[len("Rubrica: "):].strip()
            elif norm is not None and _ELEMENT_RE.match(line):
                norm["elements"].append({"id": f"E{len(norm['elements']) + 1}",
                                         "testo": _ELEMENT_RE.match(line).group(1)})
            elif norm is not None and _PERIOD_RE.match(line):
                norm["text"] = (norm["text"] + " " + _PERIOD_RE.match(line).group(1)).strip()
    return out


def line_input(result, prompt):
    """The line step's input for a recall result whose saved call is a 79.19.35 prompt (prompt_parts) -- make_input on
    the writer view's frame, then the records' grades, the reranker's places, the charge, the contract type."""
    from src.rag import analysis_step as A
    from src.rag import interactive_flow as flow
    parts = prompt_parts(prompt)
    w = ((result.get("round1") or {}).get("writer") or {})
    # v79.19.36.2: the recall's fit verdicts on the norms, as analysis_step.inputs sets them
    fit_state = {"applicability": {"judgments": list((w.get("fit") or {}).get("verdicts") or [])}}
    checks, refused = A.fit_checks(fit_state), A.fit_no_verified(fit_state)
    verdicts = A.fit_verdicts(fit_state)
    for n in parts["norms"]:
        try:
            key = flow._key(flow._parse_label(n["article"]))
        except Exception:       # noqa: BLE001 -- an unparseable label: unjudged
            continue
        n["fit"], n["fit_no_verified"] = verdicts.get(key, ""), key in refused
        if checks.get(key):
            n["fit_check"] = checks[key]
    inp = A.make_input(w.get("frame") or {}, parts["norms"], parts["sentences"], parts["questions"])
    if isinstance(w.get("frame_matters"), list):
        inp["frame_matters"] = w["frame_matters"]
    records = w.get("records") or {}
    inp["graded"] = [{"article": label, "grade": g} for label, g in records.items()]
    places = (result.get("round1") or {}).get("rerank_positions") or {}
    inp["places"] = {label: {"grade": g, "rerank": places.get(label)} for label, g in records.items()}
    inp["settled_charge"] = str((w.get("charge") or {}).get("article") or "")
    inp["contract_type"] = dict((w.get("material") or {}).get("contract_type_of") or {})
    return inp


def line_dry(result, c):
    """v79.19.36.2: the line step's candidates on a saved call's material, no call -- {candidates, others, defences,
    order (the «line_candidate_order» log), system, human}."""
    from src.rag import analysis_step as A
    from src.rag import line_step as L
    got = []
    keep = A._log
    A._log = lambda event, data: got.append({"event": event, **data})
    try:
        inp = line_input(result, c["prompt"])
        cands, others = L.line_candidates(inp)
        defences = L.defence_candidates(inp, cands)
    finally:
        A._log = keep
    messages = L.build_messages(inp, cands, others, defences) if cands else []
    return {"rebuilt": True, "candidates": [{k: x.get(k) for k in ("id", "article", "grade", "road", "fit", "fit_note")}
                                            for x in cands],
            "others": [x["article"] for x in others], "defences": [x["article"] for x in defences],
            "order": next((e for e in got if e["event"] == "line_candidate_order"), {}),
            "logs": [e for e in got if e["event"] != "line_candidate_order"],
            "system": messages[0].content if messages else "", "human": messages[1].content if messages else ""}


def line_replay(result, part, c, call=None):
    """One line-step call on a saved call's material: {candidates, others, rebuilt, reply, parsed, roles, lead,
    tokens_out, seconds, error}."""
    from src.rag import line_step as L
    from src.rag.analysis_step import call_once
    if (next((m.get("content") for m in c["prompt"] if m.get("role") == "system"), "") or "") == L.prompt_system():
        messages, cands, others, defences, rebuilt = messages_of(c["prompt"]), None, None, None, False
    else:
        inp = line_input(result, c["prompt"])
        cands, others = L.line_candidates(inp)
        defences = L.defence_candidates(inp, cands)         # v79.19.36.1: an accused's «difesa» candidates
        if not cands:
            return {"rebuilt": True, "candidates": [], "error": "nessun candidato"}
        messages, rebuilt = L.build_messages(inp, cands, others, defences), True
    parsed = {}

    def parse(raw):
        items, cut = L.parse_reply(raw)          # v79.19.36: a cut-off reply up to its last complete item
        got = L.check_roles(items, cands, others, defences or ()) if cands is not None else {"roles": items}
        parsed.update(got, truncated=cut)
        return got
    got = call_once(messages, (lambda m, k: call(m, k)[0]) if call else None, L.reserve_s(), attempt=1,
                    kwargs=L.request_kwargs(), parse=parse)
    roles = parsed.get("roles") or []
    lead = next((r.get("article") or r.get("id") for r in roles if r.get("ruolo") == L.LINEA), None)
    subs = list(dict.fromkeys(r.get("article") or r.get("id") for r in roles
                              if r.get("ruolo") == L.SUBORDINATA and (r.get("article") or r.get("id")) != lead))
    return {"rebuilt": rebuilt, "candidates": [{k: x.get(k) for k in ("id", "article", "grade", "road", "text_chars")}
                                               for x in cands or []],
            "others": [x["article"] for x in others or []], "defences": [x["article"] for x in defences or []],
            "defence": next((r.get("article") or r.get("id") for r in roles if r.get("ruolo") == L.DIFENSIVA), None),
            "status": got["status"], "parsed": got["status"] == "ok",
            "reply": got.get("reply"), "roles": roles, "lead": lead, "subordinates": subs,
            "truncated": bool(parsed.get("truncated")), "ignored": parsed.get("ignored") or [],
            "tokens_out": got.get("tokens_out"),
            "seconds": got["seconds"], "error": got.get("error")}


def read_dump(path):
    """v79.19.37: a diagnose_long dump -- {"header" {key: value}, "system", "user", "reply"}."""
    text = open(path, encoding="utf-8").read()
    out = {"header": {}, "system": "", "user": "", "reply": ""}
    head, _, rest = text.partition("===== SYSTEM =====")
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            out["header"][key.strip()] = value.strip()
    system, _, rest = rest.partition("===== USER =====")
    user, _, rest = rest.partition("===== REPLY =====")
    out.update(system=system.strip("\n"), user=user.strip("\n"),
               reply=rest.split("===== RAW REPLY =====")[0].strip("\n"))
    return out


def dump_messages(dump):
    from langchain_core.messages import HumanMessage, SystemMessage
    return ([SystemMessage(content=dump["system"])] if dump["system"] else []) + [HumanMessage(content=dump["user"])]


def dump_kwargs(dump):
    """The step's request settings (analysis_step.request_kwargs: temperature 0, the seed, thinking off) with the dump's
    own max_tokens."""
    from src.rag import analysis_step as A
    out = dict(A.request_kwargs())
    try:
        out["max_tokens"] = int(dump["header"].get("max_tokens") or out.get("max_tokens") or 2000)
    except ValueError:
        pass
    return out


def _send(messages, kwargs, call=None):
    """One call: (reply, seconds, error); call(messages, kwargs) -> str or (str, …) replaces the model (tests)."""
    t0 = time.time()
    try:
        if call is not None:
            got = call(messages, kwargs)
            text = got[0] if isinstance(got, tuple) else got
        else:
            from src.rag import ai_chat
            response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
            text = ai_chat._reply_text(response, kwargs.get("max_tokens"))
        return str(text or ""), round(time.time() - t0, 1), ""
    except Exception as exc:        # noqa: BLE001
        return "", round(time.time() - t0, 1), f"{type(exc).__name__}: {exc}"[:300]


def repeat(dump_path, n=5, load=4, load_paths=(), call=None, settle_s=2.0):
    """v79.19.37 (D): the dump sent n times idle, then n times under load -- {"dump", "kwargs", "idle", "load", "summary"}
    (each phase [{reply, seconds, error}]; summary: per phase distinct / same_as_first_idle, idle_vs_load_same, and
    how many load calls ran)."""
    import threading
    dump = read_dump(dump_path)
    messages, kwargs = dump_messages(dump), dump_kwargs(dump)
    idle = [dict(zip(("reply", "seconds", "error"), _send(messages, kwargs, call))) for _ in range(n)]
    others = [read_dump(p) for p in load_paths if os.path.abspath(p) != os.path.abspath(dump_path)] or [dump]
    stop, sent = threading.Event(), []

    def loader(i):
        k = i
        while not stop.is_set():
            d = others[k % len(others)]
            k += load
            _send(dump_messages(d), dump_kwargs(d), call)
            sent.append(1)
    threads = [threading.Thread(target=loader, args=(i,), daemon=True) for i in range(max(0, load))]
    for t in threads:
        t.start()
    if threads and settle_s:
        time.sleep(settle_s)
    loaded = [dict(zip(("reply", "seconds", "error"), _send(messages, kwargs, call))) for _ in range(n)]
    stop.set()
    for t in threads:
        t.join(timeout=600)
    first = idle[0]["reply"] if idle else ""

    def phase(rows):
        replies = [r["reply"] for r in rows if not r["error"]]
        return {"calls": len(rows), "errors": sum(1 for r in rows if r["error"]), "distinct": len(set(replies)),
                "same_as_first_idle": sum(1 for x in replies if x == first)}
    summary = {"idle": phase(idle), "load": phase(loaded), "load_calls_beside": len(sent), "load_threads": load,
               "idle_vs_load_same": bool(idle and loaded) and {r["reply"] for r in idle} == {r["reply"] for r in loaded}}
    return {"dump": dump_path, "stage": dump["header"].get("stage"), "kwargs": {k: v for k, v in kwargs.items()},
            "idle": idle, "load": loaded, "summary": summary}


def elements_input(result):
    """79.19.39 (--elements): (inp, analysis) rebuilt from a saved case answer (see above); analysis None with no line."""
    from src.rag import analysis_step as A, issue_records, line_step as L
    records = result.get("records") or {}
    lines = [str(x) for x in (result.get("opinion_writer") or {}).get("lines") or [] if isinstance(records.get(x), dict)]
    norms, graded = [], []
    for label in lines:
        rec = records[label]
        reqs = [r for r in rec.get("requisites") or [] if isinstance(r, dict) and r.get("id") and r.get("text")
                and r.get("kind") != "procedibilita"
                and issue_records.element_status(rec, r) != issue_records.NOT_RELEVANT]
        norms.append({"article": label, "rubrica": str(rec.get("rubrica") or ""),
                      "elements": [{"id": str(r["id"]), "testo": " ".join(str(r["text"]).split()),
                                    "eid": A.element_id(label, i)} for i, r in enumerate(reqs, 1)]})
        graded.append({"article": label, "grade": rec.get("grade"),
                       "elements": [{"id": str(r["id"]), "status": str(r.get("status") or ""),
                                     "contested": bool(r.get("contested_by"))} for r in reqs]})
    sentences = [{"id": str(s["id"]), "text": str(s.get("text") or ""), "alleged_by": str(s.get("alleged_by") or "")}
                 for s in result.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
    posture = result.get("posture") if isinstance(result.get("posture"), dict) else {}
    client = result.get("client") if isinstance(result.get("client"), dict) else {}
    inp = {"sentences": sentences, "norms": norms, "graded": graded, "side": str(posture.get("side") or A.SIDE_NEUTRAL),
           "client": str(client.get("name") or ""), "frame": {}, "charge": str((result.get("charge") or {}).get(
               "article") or "") if isinstance(result.get("charge"), dict) else ""}
    if not lines:
        return inp, None
    subs = [{"articolo": x} for x in lines[1:]]
    return inp, L.build_analysis(inp, {"articolo": lines[0]}, subs[0] if subs else None, subs=subs)


def elements_replay(result, dry=False, call=None):
    """79.19.39 (--elements): the call's input rebuilt (elements_input) and, without dry, the call (line_elements.run)."""
    from src.rag import analysis_step as A, line_elements as LE
    inp, analysis = elements_input(result)
    # 79.19.39.3: the call reads the step's candidates -- here the writer's lines, in order, as C1..
    cands = [{"id": f"C{i}", "article": str(x.get("articolo"))}
             for i, (_, x) in enumerate(A.line_entries(analysis or {}), 1) if (x or {}).get("articolo")]
    lines = LE.candidate_lines(inp, cands)
    row = {"lines": [{"id": x["id"], "article": x["article"], "elements": [
        {"id": e["local"], "text": e["elemento"][:120], "record": e["esito"]} for e in x["elements"]]} for x in lines]}
    if not lines:
        return {**row, "why": "no line with an element"}
    # 79.19.39.3: one call per candidate (line_elements.run), each its own one-object message
    messages = [LE.build_messages(inp, [x]) for x in lines]
    row["system_chars"] = len(str(messages[0][0].content))
    row["human_chars"] = [len(str(m[1].content)) for m in messages]
    if dry:
        return {**row, "messages": [[str(x.content) for x in m] for m in messages]}
    got = LE.run(inp, cands, call=call)
    return {**row, **{k: got.get(k) for k in ("status", "error", "changed", "bad_fact_ids", "seconds", "calls",
                                               "missing", "missing_elements", "dropped_ids", "copies")},
            "verdicts": {a: [{"id": e.get("id"), "stato": e["esito"], "fatti": e["cita_fatti"],
                              "record": e["record_esito"]} for e in els] for a, els in got["elements"].items()}}


def main(argv=None, call=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("recalls", nargs="*")
    ap.add_argument("--cases", default="")
    ap.add_argument("--side", default="both", choices=("before", "after", "both"))
    ap.add_argument("--line-step", action="store_true", help="v79.19.36: the new step, one call per case")
    ap.add_argument("--dry", action="store_true", help="v79.19.36.2 (with --line-step): the candidates, no call")
    ap.add_argument("--repeat", type=int, default=0, help="v79.19.37: one saved prompt N times, idle then under load")
    ap.add_argument("--dump", default="", help="v79.19.37 (--repeat): the saved call (a diagnose_long llm dump)")
    ap.add_argument("--load", type=int, default=4, help="v79.19.37 (--repeat): the calls running beside it")
    ap.add_argument("--load-dumps", default="", help="v79.19.37 (--repeat): their dumps (glob; default: the folder's)")
    ap.add_argument("--elements", action="store_true", help="79.19.39: the elements call on saved case answers")
    args = ap.parse_args(argv)
    if args.elements:                   # 79.19.39 (lever B): the positional files are saved case answers
        rows = []
        for path in args.recalls:
            result = json.load(open(path, encoding="utf-8"))
            row = {"case": result.get("id") or os.path.basename(path), **elements_replay(result, args.dry, call)}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k not in ("messages", "calls", "lines")}
                             | {"lines": [x["article"] for x in row.get("lines") or []]}, ensure_ascii=False),
                  flush=True)
        from src.rag import line_elements as LE
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"elements_prompt": LE.prompt_system(), "dry": args.dry, "rows": rows}, fh, ensure_ascii=False,
                      indent=1)
        return rows
    if args.repeat:                     # v79.19.37 (D): the server's repeatability
        import glob as _glob
        paths = sorted(_glob.glob(args.load_dumps)) if args.load_dumps else \
            sorted(_glob.glob(os.path.join(os.path.dirname(args.dump), "*.txt")))
        got = repeat(args.dump, args.repeat, args.load, paths, call)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(got, fh, ensure_ascii=False, indent=1)
        print(json.dumps(got["summary"], ensure_ascii=False), flush=True)
        return got
    from src.rag import analysis_step as A
    wanted = {x for x in args.cases.split(",") if x}
    rows, seen = [], set()
    for path in args.recalls:
        for r in json.load(open(path, encoding="utf-8"))["results"]:
            if (wanted and r["id"] not in wanted) or r["id"] in seen:
                continue
            calls = saved_calls(r)
            if not calls:
                if wanted:
                    rows.append({"case": r["id"], "source": os.path.basename(path), "why": "no saved prompt"})
                continue
            seen.add(r["id"])
            part, c = calls[0]
            row = {"case": r["id"], "source": os.path.basename(path), "part": part, "saved_status": c.get("status"),
                   "saved_error": c.get("error")}
            if args.line_step and args.dry:     # v79.19.36.2: the candidates and their order, no call
                row["line_step"] = line_dry(r, c)
                rows.append(row)
                print(json.dumps({**{k: v for k, v in row.items() if k != "line_step"},
                                  "order": row["line_step"]["order"]}, ensure_ascii=False), flush=True)
                continue
            if args.line_step:          # v79.19.36: the new step on the saved material
                row["line_step"] = line_replay(r, part, c, call)
                rows.append(row)
                print(json.dumps({**{k: v for k, v in row.items() if k != "line_step"}, "line_step": {
                    k: row["line_step"].get(k) for k in ("rebuilt", "parsed", "lead", "subordinates", "truncated",
                                                         "ignored", "tokens_out", "seconds", "error")}},
                                 ensure_ascii=False), flush=True)
                continue
            for side in ("before", "after"):
                if args.side in (side, "both"):
                    row[side] = one_call(messages_of(c["prompt"], None if side == "before" else A.prompt_system()),
                                         call)
            rows.append(row)
            print(json.dumps({k: (v if not isinstance(v, dict) else {x: v.get(x) for x in (
                "complete", "parsed", "lead", "chars", "tokens_out", "seconds", "error")}) for k, v in row.items()},
                ensure_ascii=False), flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        from src.rag import line_step as L
        json.dump({"prompt_hash_after": A.prompt_hash(), "line_step_hash": L.prompt_hash(), "rows": rows}, fh,
                  ensure_ascii=False, indent=1)
    return rows


if __name__ == "__main__":
    main()
