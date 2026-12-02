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
"""
import argparse
import json
import os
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


def main(argv=None, call=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("recalls", nargs="+")
    ap.add_argument("--cases", default="")
    ap.add_argument("--side", default="both", choices=("before", "after", "both"))
    args = ap.parse_args(argv)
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
            for side in ("before", "after"):
                if args.side in (side, "both"):
                    row[side] = one_call(messages_of(c["prompt"], None if side == "before" else A.prompt_system()),
                                         call)
            rows.append(row)
            print(json.dumps({k: (v if not isinstance(v, dict) else {x: v.get(x) for x in (
                "complete", "parsed", "lead", "chars", "tokens_out", "seconds", "error")}) for k, v in row.items()},
                ensure_ascii=False), flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"prompt_hash_after": A.prompt_hash(), "rows": rows}, fh, ensure_ascii=False, indent=1)
    return rows


if __name__ == "__main__":
    main()
