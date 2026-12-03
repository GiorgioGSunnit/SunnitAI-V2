#!/usr/bin/env python3
"""v79.19.17: one answer's trace, as markdown -- per answer (1) the case's frame (matter, rito, charge or claim,
quesiti and their pieces); (2) every article retrieved, by the stages that found it; (3) where each one stopped (the
gate, the grade cap, the topic limit, its grade, the fit's verdict) or that it reached the writer, by which road and at
which grade; (4) the writer's material in order; (5) the writer's checks (articles removed, rulings stripped, terms
flagged, facts contested); (6) the seconds by stage. One table, one line per article, sorted by stage (--sort).

    scripts/answer_trace.py STATE.json                    an answer's saved state (or a session's anchors, or a session)
    scripts/answer_trace.py SESSIONS.json --session ID    one session of a sessions.json export: its interactive state
    scripts/answer_trace.py HELDOUT --answer ID --sessions SESSIONS.json
                                                          a held-out answer (a heldout/<id>.json, or the folder): its
                                                          session's state
    scripts/answer_trace.py CASE.json | RUN_DIR           a diagnose_long case (cases/<id>.json), or every case of a run
                                                          (RUN_DIR/cases/*.json): the state's fields the record keeps
                                                          (79.19.17: diagnose_long.TRACE_KEYS), else its saved events
    scripts/answer_trace.py RECALL.json [--case ID]       a retrieval_recall result: every case, or one
    [--sort stage|rank|stop|grade|article] [--out FILE]

The stages (STAGE_ORDER): the fusion's searches -- vector·primary / vector·shared (the case text on the primary
Sections' own index, then the shared one), fulltext, code_search / institution (v2's selection), distill, frame_search,
issues, rulings_map, vote, named (the text names it by number) --, the tools' rows (crossref, method_list, regime,
issue_spotting, relations), first_read (its channel), frame_query, rule_anchor, rito (the rito's procedure
articles), by_name (the charge named by its rubrica). An answer before 79.19.17 has no `retrieved_by`: the stages come from its rows' tags (_signals,
_first_read, ...) and its frame query's log, the others «pool»; a recall result adds, for its key articles, the
stages its own stage run found them by (marked °: run alone, not round 1's).

Where an article stopped, first match in the pipeline's order from the end: at the writer (its road: line, general
part, grade 3, grade 2 and the road that hands it over), in the material but left out of the writer's message by its
size limit (opinion_writer TOTAL_CHARS), removed by the fit («no» counted), withheld (a grade-2 record
no road hands over), its record dropped, saved without a record, past its topic's limit (TOPIC_ARTICLES) or in a topic
spilled past TOPICS_MAX, graded below 2, graded and not saved, cut by the grade cap, dropped by a gate (gate_of), else
never graded. No model call, no graph: JSON in, markdown out. Synthetic or the user's own runs only -- never an eval or
tester case read to tune anything.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# The stages in the pipeline's order (the table's default sort); a stage not listed sorts after them.
STAGE_ORDER = ("vector·primary", "vector·shared", "vector", "fulltext", "baseline", "code_search", "institution",
               "distill", "frame_search", "issues", "rulings_map", "vote", "named", "crossref", "method_list", "regime",
               "issue_spotting", "relations", "ruling_support", "first_read", "frame_query", "rule_anchor", "rito",
               "co_cited", "by_name", "pool")
# A state's fields the trace reads (scripts/diagnose_long.py keeps them in its case records: TRACE_KEYS)
STATE_KEYS = ("frame", "case_frame", "charge", "analysis", "retrieved", "retrieved_by", "gate_of", "grade_funnel",
              "round1_graded", "grade3_cited", "frame_query", "topics", "others", "rows", "reserve", "pool",
              "applicability", "opinion_writer", "timings", "records")
# 79.19.16's _signals names (before _found_by) as stages
SIGNAL_STAGES = {"current": "code_search", "baseline": "baseline", "distill": "distill", "frame": "frame_search",
                 "issues": "issues", "map": "rulings_map"}
SOURCE_STAGES = {"broaden_article_crossref": "crossref", "method_candidates": "method_list",
                 "regime_candidate": "regime", "issue_spotting": "issue_spotting", "ruling_support": "ruling_support"}
ROADS = (("lines", "line"), ("contract_type", "contract type"), ("general_part", "general part"), ("grade3", "grade 3"),
         ("grade2", "grade 2"))         # v79.19.28: the contract type's defining article
CHECKS = (("articles_removed", "articles removed"), ("rulings_stripped", "rulings stripped"),
          ("terms_flagged", "terms flagged"), ("terms_unmarked_by_known", "terms unmarked (known)"),
          ("facts_contested", "facts contested"),
          ("rito_removed", "riti removed"), ("pena_flagged", "pena flagged"))      # v79.19.37 (A)
SORTS = ("stage", "rank", "stop", "grade", "article")
# gate_of's names the flow's own words do not say
GATE_WORDS = {"grading": "grading prefilter (never graded)", "authority": "gate: authority (not a primary source)"}
RECALL_MARK = "°"


def norm(label: Any) -> str:
    return " ".join(str(label or "").split())


def labels_of(items: Iterable[Any]) -> List[str]:
    """Labels from a list of labels, of [number, code] pairs, of rows ({"_article"}) or of dicts with «article»."""
    out: List[str] = []
    for x in items or []:
        if isinstance(x, dict):
            x = x.get("article") or x.get("label") or (" ".join(map(str, x["_article"])) if x.get("_article") else "")
        elif isinstance(x, (list, tuple)):
            x = " ".join(str(p) for p in x)
        if norm(x):
            out.append(norm(x))
    return out


_LAW_OF_NAME: List[Any] = []


def law_of_name(name: str) -> str:
    """A special law's citation from its archive name (src.rag.corpus_laws: stdlib and data/corpus_expected.json only),
    "" when unmapped or the module cannot be read (the script then works on the labels as they are)."""
    if not _LAW_OF_NAME:
        try:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)
            from src.rag import corpus_laws
            _LAW_OF_NAME.append(corpus_laws.law_of_name)
        except Exception:           # noqa: BLE001 -- no repository beside the script: labels as given
            _LAW_OF_NAME.append(lambda _name: "")
    try:
        return str(_LAW_OF_NAME[0](name) or "")
    except Exception:               # noqa: BLE001
        return ""


def cited(label: str) -> str:
    """«21 Disciplina Organica dei Contratti di Lavoro 2026» -> «21 d.lgs. 81/2015»; a code's label as it is."""
    number, _, name = norm(label).partition(" ")
    law = law_of_name(name) if name else ""
    return f"{number} {law}" if law else norm(label)


def shown(label: str) -> str:
    return cited(label)


def int_or_none(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# --- the view: one answer, whatever the input ----------------------------------------------------------------------

def empty_view(title: str, source: str) -> Dict[str, Any]:
    return {"title": title, "source": source, "frame": {}, "notes": [], "retrieved": [], "stages": {},
            "gate_of": {}, "capped": [], "graded": {}, "to_2": [], "topic_past": [], "topic_spilled": [],
            "saved": [], "records": {}, "material": {}, "given": [], "fit": {}, "not_judged": [],
            "writer": {}, "seconds": {}, "answer_seconds": {}, "expected": []}


def add_stages(view: Dict[str, Any], label: str, stages: Iterable[str]) -> None:
    label = norm(label)
    if not label:
        return
    got = view["stages"].setdefault(label, [])
    for s in stages:
        if s and s not in got:
            got.append(s)


def row_stages(row: Dict[str, Any]) -> List[str]:
    """A saved row's stages: its _found_by (79.19.17), else its 79.19.16 tags (_signals, _source, _first_read, ...)."""
    out = list(row.get("_found_by") or []) or [SIGNAL_STAGES.get(s, s) for s in row.get("_signals") or []]
    if row.get("_source"):
        out.append(SOURCE_STAGES.get(str(row["_source"]), str(row["_source"])))
    if row.get("_related"):
        out.append("relations")
    if row.get("_first_read"):
        out.append(f"first_read·{row['_first_read_channel']}" if row.get("_first_read_channel") else "first_read")
    if row.get("_frame_query"):
        out.append("frame_query")
    if row.get("_rule_anchor"):
        out.append("rule_anchor")
    if row.get("_rito_procedure"):
        out.append("rito")
    if row.get("_co_cited"):            # v79.19.20 (item 4)
        out.append("co_cited")
    return out


def frame_read(holder: Any) -> Tuple[Dict[str, Any], str]:
    """(the frame's fields, how the read went) from a frame read's result (state["case_frame"], the settled
    state["frame"]: {"frame": {...}, "error", "fallback", "from_rules", "seconds", ...}) or from the fields alone."""
    if not isinstance(holder, dict):
        return {}, ""
    if not isinstance(holder.get("frame"), dict):
        return holder, ""
    how = [str(holder.get("status") or ("error: " + str(holder["error"])[:80] if holder.get("error") else "ok"))]
    if holder.get("seconds") is not None:
        how.append(f"{holder['seconds']} s")
    if holder.get("fallback"):
        how.append("rules' fields: " + ", ".join(map(str, holder["fallback"])))
    if holder.get("from_rules"):
        how.append("from the rules: " + ", ".join(map(str, holder["from_rules"])))
    return holder["frame"], "; ".join(how)


def claim_text(a: Any) -> str:
    """The frame's charge or claim -- one, or several (a list) -- in words."""
    if isinstance(a, list):
        return "; ".join(x for x in (claim_text(y) for y in a) if x)
    if isinstance(a, dict):
        return norm(" ".join(str(a.get(k) or "") for k in ("articolo", "descrizione")) or a.get("frase"))
    return norm(a)


def frame_view(frame: Dict[str, Any], analysis: Dict[str, Any], charge: Dict[str, Any], status: str = "",
               rito: str = "") -> Dict[str, Any]:
    """(1): the frame's fields in words -- matter (the analysis' areas), rito, charge or claim, quesiti (and their
    pieces), client, role, stage, institution; the charge the answer settled (state["charge"]) beside it."""
    f, how = frame_read(frame)
    status = status or how

    def value(k: str) -> str:
        v = f.get(k)
        return norm(v.get("valore") if isinstance(v, dict) else v)
    claim = claim_text(f.get("addebito_o_domanda"))
    areas = ((analysis or {}).get("frame") or {}).get("areas") or (analysis or {}).get("areas") or []
    matter = ", ".join(map(str, areas)) or norm((analysis or {}).get("area"))
    out = {"matter": matter, "rito": value("rito") or norm(rito), "charge or claim": claim,
           "quesiti": list(f.get("quesiti") or []), "sottoquesiti": dict(f.get("sottoquesiti") or {}),
           "client": norm((f.get("cliente") or {}).get("nome") if isinstance(f.get("cliente"), dict) else f.get("cliente")),
           "role": value("ruolo"), "stage": value("stadio"),
           "institution": norm((f.get("istituto") or {}).get("testo") if isinstance(f.get("istituto"), dict)
                               else f.get("istituto")),
           "frame read": status, "held": bool(f)}
    if charge:
        out["charge settled"] = norm(f"{charge.get('article') or '-'} ({charge.get('rule') or '-'})")
    return out


def from_state(state: Dict[str, Any], title: str, source: str) -> Dict[str, Any]:
    """The view of an answer's state (or a diagnose_long record holding its fields)."""
    view = empty_view(title, source)
    cf = state.get("case_frame") or {}
    view["frame"] = frame_view(state.get("frame") or cf, state.get("analysis") or {}, state.get("charge") or {},
                               rito=str((state.get("rito_procedure") or {}).get("rito") or ""))
    view["retrieved"] = labels_of(state.get("retrieved") or [])
    for label, stages in (state.get("retrieved_by") or {}).items():
        add_stages(view, label, stages)
    rows = list(state.get("rows") or []) + list(state.get("reserve") or [])
    for row in list(rows) + list(state.get("pool") or []):
        if isinstance(row, dict) and row.get("_article"):
            add_stages(view, labels_of([row])[0], row_stages(row))
    fq = state.get("frame_query") or {}
    for label in labels_of(list(fq.get("tagged") or []) + list(fq.get("added") or [])):
        add_stages(view, label, ["frame_query"])
    for label in labels_of((state.get("charge") or {}).get("by_name") or []):
        add_stages(view, label, ["by_name"])
    for label in labels_of((state.get("rito_procedure") or {}).get("articles") or []):
        add_stages(view, label, ["rito"])
    view["gate_of"] = {norm(k): v for k, v in (state.get("gate_of") or {}).items()}
    view["capped"] = labels_of((state.get("grade_funnel") or {}).get("capped") or [])
    graded = dict(state.get("round1_graded") or (state.get("grading") or {}).get("grades") or {})
    for t in list(state.get("topics") or []) + list(state.get("others") or []):
        for label, g in ((t or {}).get("grades") or {}).items():
            graded.setdefault(label, g)
    view["graded"] = {norm(k): int_or_none(v) for k, v in graded.items()}
    view["to_2"] = labels_of((state.get("grade3_cited") or {}).get("to_2") or [])
    view["saved"] = labels_of(rows)
    view["topic_past"], view["topic_spilled"] = topic_limits(state.get("topics") or [], state.get("others") or [],
                                                             set(view["saved"]))
    view["records"] = {norm(k): v for k, v in (state.get("records") or {}).items() if isinstance(v, dict)}
    op = state.get("opinion_writer") or {}
    view["material"] = dict(op.get("material") or {})
    view["given"] = labels_of(op.get("articles") or [])
    app = state.get("applicability") or {}
    view["fit"] = fit_verdicts(app)
    view["not_judged"] = labels_of(app.get("not_judged") or [])
    view["writer"] = writer_view(op, state)
    timings = state.get("timings") or {}
    view["seconds"], view["answer_seconds"] = seconds(timings)
    if op.get("seconds") is not None:
        view["answer_seconds"]["opinion_writer (whole)"] = op.get("seconds")
    if op.get("call_s") is not None:
        view["answer_seconds"]["opinion_writer call"] = op.get("call_s")
    read = state.get("frame") if isinstance((state.get("frame") or {}).get("frame"), dict) else cf
    if isinstance(read, dict) and read.get("seconds") is not None:
        view["seconds"]["frame read"] = read.get("seconds")
    if not state.get("retrieved_by"):
        view["notes"].append("no retrieved_by (an answer before 79.19.17): the stages are its rows' tags and its frame "
                             "query's log; an article neither saved nor tagged shows «pool»")
    return view


def topic_limits(topics: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]], saved: set
                 ) -> Tuple[List[str], List[str]]:
    """The graded-2+ articles a topic lists and the saved rows do not hold (past its TOPIC_ARTICLES), and those of the
    topics spilled past TOPICS_MAX (interactive_flow.topic_rows_cap's count, read from the state)."""
    def g(t, a):
        return int_or_none((t.get("grades") or {}).get(a)) or 0
    past = [norm(a) for t in topics or [] if isinstance(t, dict) for a in t.get("articles") or []
            if g(t, a) >= 2 and norm(a) not in saved]
    spilled = [norm(a) for t in others or [] if isinstance(t, dict) for a in t.get("articles") or []
               if g(t, a) >= 2 and norm(a) not in saved]
    return list(dict.fromkeys(past)), list(dict.fromkeys(spilled))


def fit_verdicts(app: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{label: {fit, state, failing}}: the second judge's verdicts (79.19.15), else the judgments (fit, verified)."""
    out: Dict[str, Dict[str, Any]] = {}
    verdicts = app.get("verdicts")
    if isinstance(verdicts, dict):
        for label, v in verdicts.items():
            out[norm(label)] = {"fit": (v or {}).get("fit"), "state": (v or {}).get("state"),
                                "failing": (v or {}).get("failing")}
    for j in app.get("judgments") or []:
        if isinstance(j, dict) and norm(j.get("article")) and norm(j.get("article")) not in out:
            out[norm(j["article"])] = {"fit": j.get("fit"),
                                       "state": j.get("state") or ("verified" if j.get("verified") else "unverified"),
                                       "failing": j.get("failing")}
    return out


def writer_view(op: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    if not op:
        return {"reached": None}
    return {"reached": True, "checks": dict(op.get("checks") or {}), "omitted": list(op.get("omitted") or []),
            "material_chars": op.get("material_chars"), "prompt_chars": op.get("prompt_chars"),
            "error": op.get("error") or "", "opinion_chars": len(op.get("text") or "") or None,
            "page_skipped": bool(state.get("opinion_text")) and not state.get("page_text")}


def seconds(timings: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(round 1's seconds: its stage meter's, the analysis', retrieval's, the first read's, the grading's; the answer's:
    its stages, the fit's)."""
    r1: Dict[str, Any] = {k: v for k, v in (timings.get("round1_stages") or {}).items() if isinstance(v, (int, float))}
    for k in ("analysis_s", "retrieval_s", "first_read_s", "first_read_wait_s", "grading_s", "topics_s"):
        if isinstance(timings.get(k), (int, float)) and k not in r1:
            r1[k] = timings[k]
    ans: Dict[str, Any] = {}
    for k, v in (timings.get("answer_stages") or {}).items():
        if isinstance(v, (int, float)):
            ans[k] = v
    for k in ("answer_grading_s", "applicability_s", "records_link_s", "records_s", "answer_s", "total_s"):
        if isinstance(timings.get(k), (int, float)) and k not in ans:
            ans[k] = timings[k]
    return r1, ans


def from_recall(case: Dict[str, Any], source: str) -> Dict[str, Any]:
    """The view of a retrieval_recall case: round 1 as the recall stored it, and «at the writer» (the writer's call is
    never made: no checks)."""
    r1 = case.get("round1") or {}
    w = r1.get("writer") or {}
    view = empty_view(f"{case.get('id')} (recall{', ' + case['set'] if case.get('set') else ''})", source)
    view["expected"] = labels_of(case.get("expected") or [])
    view["frame"] = frame_view(w.get("frame") or {}, {"area": case.get("area")}, w.get("charge") or {},
                               rito=str((r1.get("rito_procedure") or {}).get("rito") or ""))
    view["retrieved"] = labels_of(r1.get("retrieved") or [])
    for label, stages in (r1.get("retrieved_by") or {}).items():
        add_stages(view, label, stages)
    fq = r1.get("frame_query") or {}
    for label in labels_of(list(fq.get("tagged") or []) + list(fq.get("added") or [])):
        add_stages(view, label, ["frame_query"])
    for label in labels_of((r1.get("rito_procedure") or {}).get("articles") or []):
        add_stages(view, label, ["rito"])
    for label, stages in (case.get("found_by") or {}).items():          # the recall's own stage run, alone
        add_stages(view, label, [f"{s}{RECALL_MARK}" for s in stages or []])
    # before 79.19.17 (no retrieved_by): a key article's events by name
    for label, paths in ({} if r1.get("retrieved_by") else r1.get("paths") or {}).items():
        if any(str(p).startswith("interactive_first_read_search") for p in paths or []):
            add_stages(view, label, ["first_read"])
        if any(str(p).startswith(("hybrid_map", "hybrid_hypotheses")) for p in paths or []):
            add_stages(view, label, ["rulings_map"])
    view["gate_of"] = {norm(k): v for k, v in (r1.get("gate_of") or {}).items()}
    view["capped"] = labels_of((r1.get("funnel") or {}).get("capped") or [])
    graded = dict(r1.get("graded") or {})
    for k, g in (r1.get("grades_all") or {}).items():
        graded.setdefault(k, g)
    view["graded"] = {norm(k): int_or_none(v) for k, v in graded.items()}
    view["to_2"] = labels_of((r1.get("grade3_cited") or {}).get("to_2") or [])
    view["saved"] = labels_of(list(r1.get("saved") or []) + list((r1.get("saved_grades") or {}).keys()))
    cap = r1.get("cap") or {}
    view["topic_past"], view["topic_spilled"] = labels_of(cap.get("articles") or []), \
        labels_of(cap.get("spilled_articles") or [])
    view["records"] = {norm(k): {"grade": g, "kept": (w.get("kept") or {}).get(k) or []}
                       for k, g in (w.get("records") or {}).items()}
    view["material"] = dict(w.get("material") or {})
    view["given"] = labels_of(w.get("given") or [])
    if not view["given"] and w.get("reached"):       # before 79.19.17: the message's articles are the key + the noise
        handed = {cited(x) for x in labels_of(list(w.get("expected") or []) + list(w.get("noise") or []))}
        view["given"] = [x for x in roads(view) if cited(x) in handed]
    fit = w.get("fit") or {}
    view["fit"] = {norm(v.get("article")): {"fit": v.get("fit"), "state": v.get("state"), "failing": v.get("failing")}
                   for v in fit.get("verdicts") or [] if isinstance(v, dict) and v.get("article")}
    view["not_judged"] = labels_of(fit.get("not_judged") or [])
    view["writer"] = {"reached": bool(w.get("reached")) if w else None, "recall": True,
                      "human_chars": w.get("human_chars")}
    timings = dict(w.get("timings") or {})
    timings.setdefault("round1_stages", r1.get("stages_s") or {})
    view["seconds"], view["answer_seconds"] = seconds(timings)
    if isinstance(w.get("frame"), dict) and w["frame"].get("seconds") is not None:
        view["seconds"]["frame read"] = w["frame"]["seconds"]
    if not r1.get("retrieved_by"):
        view["notes"].append("no retrieved_by (a recall before 79.19.17): the stages are the frame query's log and, for "
                             f"the key articles, the recall's own stage run ({RECALL_MARK}) and their events; the "
                             "others «pool»")
    return view


def from_events(record: Dict[str, Any], title: str, source: str) -> Dict[str, Any]:
    """The view of a diagnose_long record that keeps no state fields (before 79.19.17): its saved events -- the gates'
    dropped lists, the grade funnel, the topic cap, the frame query, the first read's hits, the grade-3 re-ask, the
    fit, the writer -- and the record's own records, grading and timings."""
    view = from_state({k: record.get(k) for k in ("records", "timings", "grading") if record.get(k) is not None},
                      title, source)
    view["notes"] = ["no state fields in this record (before 79.19.17): read from its saved events -- an article no "
                     "event names is not listed"]
    events = [e for e in record.get("events") or [] if isinstance(e, (list, tuple)) and len(e) >= 2]
    for event, data, *_ in events:
        name = str(event).replace("interactive_", "", 1)
        data = data if isinstance(data, dict) else {}
        if name.endswith("_gate") and isinstance(data.get("dropped"), list):
            for label in labels_of(data["dropped"]):
                view["gate_of"].setdefault(label, name)
        elif name == "grade_funnel":
            view["capped"] = labels_of(data.get("capped") or [])
        elif name == "topic_rows_cap":
            view["topic_past"] = labels_of(data.get("articles") or [])
            view["topic_spilled"] = labels_of((data.get("spilled") or {}).get("articles") or [])
        elif name == "frame_query":
            for label in labels_of(list(data.get("tagged") or []) + list(data.get("added") or [])):
                add_stages(view, label, ["frame_query"])
        elif name == "co_cited_anchors":    # v79.19.20 (item 4)
            for label in labels_of(list(data.get("present") or []) + list(data.get("added") or [])):
                add_stages(view, label, ["co_cited"])
        elif name == "first_read_search":
            for hits in (data.get("hits") or {}).values():
                for label in labels_of(hits if isinstance(hits, list) else []):
                    add_stages(view, label, ["first_read"])
        elif name == "grade3_cited_round1":
            view["to_2"] = labels_of(data.get("to_2") or [])
        elif name == "applicability_second_judge":
            view["fit"] = fit_verdicts({"verdicts": data.get("verdicts") or {}})
            view["not_judged"] = labels_of(data.get("not_judged") or [])
        elif name == "opinion_writer":
            view["material"] = dict(data.get("material") or view["material"])
            view["given"] = labels_of(data.get("articles") or []) or view["given"]
            view["writer"] = {"reached": True, "checks": dict(data.get("opinion_checks") or {}),
                              "omitted": list(data.get("omitted") or []), "material_chars": data.get("material_chars"),
                              "error": data.get("error") or "", "opinion_chars": data.get("opinion_chars")}
        elif name == "retrieval" and not view["seconds"]:
            view["seconds"] = {k: v for k, v in data.items() if isinstance(v, (int, float))}
    for label in list(view["gate_of"]) + view["capped"] + list(view["graded"]):
        add_stages(view, label, [])
    return view


# --- where each article stopped --------------------------------------------------------------------------------------

def roads(view: Dict[str, Any]) -> Dict[str, str]:
    """{label: its road to the writer} from the material: line, general part, grade 3, grade 2 (and the road)."""
    m = view["material"] or {}
    why = m.get("grade2_why") or {}
    out: Dict[str, str] = {}
    for key, name in ROADS:
        for label in labels_of(m.get(key) or []):
            if label not in out:
                out[label] = f"{name}: {why.get(label)}" if key == "grade2" and why.get(label) else name
    return out


def grade_of(view: Dict[str, Any], label: str) -> Tuple[Optional[int], str]:
    """(the article's grade -- its record's, else round 1's --, its text: «3», «3→2 re-ask», «-»)."""
    rec = view["records"].get(label) or {}
    g = int_or_none(rec.get("grade")) if rec else None
    if g is None:
        g = view["graded"].get(label)
    text = "-" if g is None else str(g)
    if label in view["to_2"]:
        text = "3→2 re-ask" if g in (None, 2) else f"{text}, re-ask 3→2"
    return g, text


def fit_text(view: Dict[str, Any], label: str) -> str:
    if label in view["not_judged"]:
        return "not judged (procedure)"
    v = view["fit"].get(label)
    if not v:
        return "-"
    return "·".join(str(x) for x in (v.get("fit"), v.get("state"), v.get("failing")) if x)


def stop_of(view: Dict[str, Any], label: str, road: Dict[str, str]) -> Tuple[str, str]:
    """(where it stopped -- «writer» for one handed over --, the writer column)."""
    m = view["material"] or {}
    g, _ = grade_of(view, label)
    rec = view["records"].get(label)
    if label in labels_of(m.get("fit_rejected") or []):
        return f"fit «no» ({fit_text(view, label)})", "removed by the fit"
    if label in road:
        given = {cited(x) for x in view["given"]}
        if given and cited(label) not in given:
            return "omitted (the writer's size limit)", f"{road[label]}, omitted"
        return "writer", road[label]
    if label in labels_of(m.get("grade2_withheld") or []) or label in labels_of(m.get("general_part_withheld") or []):
        return "withheld (grade 2, no road)", "withheld"
    if rec and rec.get("dropped"):
        return f"record dropped: {norm(rec['dropped'])[:60]}", "-"
    if label in view["given"]:
        return "writer", "given"
    if rec is not None:
        return "record, not handed over" if view["material"] else "record (no writer's material recorded)", "-"
    if label in view["saved"]:
        return "saved, no record", "-"
    if label in view["topic_spilled"]:
        return "topic spilled (TOPICS_MAX)", "-"
    if label in view["topic_past"]:
        return "topic limit (TOPIC_ARTICLES)", "-"
    if g is not None and g < 2:
        return f"grade {g}", "-"
    if g is not None:
        return f"graded {g}, not saved", "-"
    gate = view["gate_of"].get(label)
    if gate == "grade_cap" or label in view["capped"]:
        return "grade cap", "-"
    if gate:
        return GATE_WORDS.get(gate, f"gate: {gate}"), "-"
    return "not graded", "-"


def stage_key(stage: str) -> Tuple[int, str]:
    base = stage.rstrip(RECALL_MARK).split("·")[0] if stage.startswith("first_read") else stage.rstrip(RECALL_MARK)
    return (STAGE_ORDER.index(base) if base in STAGE_ORDER else len(STAGE_ORDER), stage)


def article_rows(view: Dict[str, Any], sort: str = "stage") -> List[Dict[str, Any]]:
    """One row per article: every one retrieved, staged, gated, graded, saved, recorded or handed over."""
    road = roads(view)
    rank = {label: i for i, label in enumerate(view["retrieved"], 1)}
    every = list(dict.fromkeys(view["retrieved"] + list(view["stages"]) + list(view["gate_of"]) + view["capped"]
                               + list(view["graded"]) + view["saved"] + list(view["records"]) + list(road)
                               + view["given"] + labels_of((view["material"] or {}).get("grade2_withheld") or [])))
    rows = []
    for label in every:
        stages = sorted(view["stages"].get(label) or ["pool"], key=stage_key)
        g, gtext = grade_of(view, label)
        stop, writer = stop_of(view, label, road)
        rows.append({"article": label, "stages": stages, "first": stages[0], "rank": rank.get(label),
                     "stop": stop, "grade": g, "grade_text": gtext, "fit": fit_text(view, label), "writer": writer,
                     "key": cited(label) in {cited(x) for x in view["expected"]}})
    keys = {"stage": lambda r: (stage_key(r["first"]), r["rank"] or 10 ** 6, r["article"]),
            "rank": lambda r: (r["rank"] or 10 ** 6, r["article"]),
            "stop": lambda r: (r["stop"] != "writer", r["stop"], r["rank"] or 10 ** 6),
            "grade": lambda r: (-(r["grade"] if r["grade"] is not None else -1), r["rank"] or 10 ** 6),
            "article": lambda r: r["article"]}
    return sorted(rows, key=keys[sort])


# --- the report ---------------------------------------------------------------------------------------------------

def cell(x: Any) -> str:
    return str(x if x not in (None, "") else "-").replace("|", "\\|").replace("\n", " ")


def render(view: Dict[str, Any], sort: str = "stage") -> str:
    out = [f"# Answer trace: {view['title']}", "", f"source: {view['source']}"]
    out += [f"> {n}" for n in view["notes"]]
    f = view["frame"]
    out += ["", "## 1. The frame", ""]
    if not any(v for k, v in f.items() if k not in ("frame read", "held")):
        out.append("not in this record")
    else:
        if not f.get("held"):
            out.append("- the frame's own fields (charge or claim, quesiti, client, role): not in this record")
        for k in ("matter", "rito", "charge or claim", "charge settled", "client", "role", "stage", "institution",
                  "frame read"):
            if f.get(k):
                out.append(f"- {k}: {f[k]}")
        out.append(f"- quesiti: {len(f.get('quesiti') or [])}")
        for i, q in enumerate(f.get("quesiti") or [], 1):
            out.append(f"  {i}. {q}")
            for j, piece in enumerate((f.get("sottoquesiti") or {}).get(q) or []):
                out.append(f"     ({chr(97 + j)}) {piece}")
    rows = article_rows(view, sort)
    out += ["", f"## 2-3. Every article: found by, where it stopped ({len(rows)}; sorted by {sort})", ""]
    reached = [r for r in rows if r["stop"] == "writer"]
    out.append(f"retrieved {len(view['retrieved'])}, graded {len(view['graded'])}, saved {len(view['saved'])}, "
               f"records {len(view['records'])}, at the writer {len(reached)}"
               + (f"; key articles {len(view['expected'])}, at the writer "
                  f"{sum(1 for r in reached if r['key'])}" if view["expected"] else ""))
    out += ["", "| # | article | found by | rank | stopped at | grade | fit | at the writer |",
            "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        name = f"**{shown(r['article'])}** (key)" if r["key"] else shown(r["article"])
        out.append(f"| {i} | {cell(name)} | {cell(', '.join(r['stages']))} | {cell(r['rank'])} | {cell(r['stop'])} | "
                   f"{cell(r['grade_text'])} | {cell(r['fit'])} | {cell(r['writer'])} |")
    out += ["", "By stage (an article counts under each stage that found it):", "",
            "| stage | found | at the writer |", "|---|---|---|"]
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        for s in r["stages"]:
            by.setdefault(s, []).append(r)
    for s in sorted(by, key=stage_key):
        out.append(f"| {s} | {len(by[s])} | {sum(1 for r in by[s] if r['stop'] == 'writer')} |")
    stops: Dict[str, int] = {}
    for r in rows:
        k = r["stop"] if r["stop"].startswith("gate:") else r["stop"].split(":")[0].split(" (")[0]
        stops[k] = stops.get(k, 0) + 1
    out += ["", "Where they stopped: " + ", ".join(f"{k} {n}" for k, n in sorted(stops.items(), key=lambda x: -x[1]))]
    out += ["", "## 4. The writer's material, in order", ""]
    road = roads(view)
    order = view["given"] or list(road)
    left = [x for x in road if view["given"] and cited(x) not in {cited(g) for g in view["given"]}]
    if not order:
        out.append("none (the writer was not reached, or the answer has no opinion writer)")
    for i, label in enumerate(order, 1):
        _, gtext = grade_of(view, label)
        out.append(f"{i}. {shown(label)} -- {road.get(label, 'given')} (grade {gtext})")
    m = view["material"] or {}
    if left:
        out.append(f"- in the material, not in the writer's message (the size limit): {', '.join(map(shown, left))}")
    for key, name in (("grade2_withheld", "withheld (grade 2, no road)"), ("fit_rejected", "removed by the fit"),
                      ("fit_confirmed", "confirmed by the fit")):
        if m.get(key):
            out.append(f"- {name}: {', '.join(shown(x) for x in labels_of(m[key]))}")
    out += ["", "## 5. The writer's checks", ""]
    w = view["writer"] or {}
    if w.get("recall"):
        out.append("the recall stops at the writer's call: no opinion, no checks"
                   + (f" (writer's message {w['human_chars']} chars)" if w.get("human_chars") else ""))
    elif not w.get("reached"):
        out.append("the writer was not reached")
    else:
        checks = w.get("checks") or {}
        for key, name in CHECKS:
            items = checks.get(key) or []
            out.append(f"- {name}: {len(items)}")
            for item in items[:20]:
                out.append(f"  - {cell(json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item)[:300]}")
        for key in ("omitted", "material_chars", "prompt_chars", "opinion_chars", "error"):
            if w.get(key):
                out.append(f"- {key}: {w[key]}")
    out += ["", "## 6. Seconds by stage", ""]
    for name, secs in (("round 1", view["seconds"]), ("the answer", view["answer_seconds"])):
        items = sorted(((k, v) for k, v in (secs or {}).items() if isinstance(v, (int, float)) and v),
                       key=lambda x: -x[1])
        if not items:
            out.append(f"{name}: none recorded")
            continue
        out += [f"{name}:", "", "| stage | s |", "|---|---|"] + [f"| {k} | {round(v, 2)} |" for k, v in items] + [""]
    return "\n".join(out).rstrip() + "\n"


# --- inputs ---------------------------------------------------------------------------------------------------------

def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def state_of(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The interactive state in a state, a session's anchors, or a session (its anchors' «interactive»)."""
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("anchors"), dict):
        data = data["anchors"]
    if isinstance(data.get("interactive"), dict):
        return data["interactive"]
    return data if any(k in data for k in ("schema", "retrieved", "rows", "topics", "opinion_writer")) else None


def session_state(sessions: Any, session_id: str) -> Dict[str, Any]:
    items = sessions.get("sessions") if isinstance(sessions, dict) else sessions
    for s in items or []:
        if isinstance(s, dict) and s.get("session_id") == session_id:
            got = state_of(s)
            if got is None:
                sys.exit(f"session {session_id}: no interactive state in its anchors")
            return got
    sys.exit(f"no session {session_id} in the sessions file")


def heldout_session(path: str, answer_id: str) -> str:
    """A held-out answer's session id: heldout/<answer_id>.json, the folder's file of that id, or the file itself."""
    candidates = [path] if os.path.isfile(path) else [os.path.join(path, f"{answer_id}.json")] + \
        sorted(glob.glob(os.path.join(path, f"*{answer_id}*.json")))
    for p in candidates:
        if os.path.isfile(p):
            rec = read_json(p)
            if isinstance(rec, dict) and (rec.get("id") == answer_id or os.path.isfile(path)):
                if not rec.get("session_id"):
                    sys.exit(f"held-out answer {answer_id}: no session_id")
                return str(rec["session_id"])
    sys.exit(f"no held-out answer {answer_id} under {path}")


def views_of(path: str, case: str = "", session: str = "", answer: str = "", sessions: str = ""
             ) -> List[Dict[str, Any]]:
    """Every answer the input holds, as views."""
    if answer:
        if not sessions:
            sys.exit("--answer needs --sessions (a sessions.json export: the answer's state is its session's)")
        sid = heldout_session(path, answer)
        return [from_state(session_state(read_json(sessions), sid), f"answer {answer} (session {sid})",
                           f"{sessions} via {path}")]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "cases", "*.json"))) or sorted(glob.glob(os.path.join(path, "*.json")))
        if not files:
            sys.exit(f"no case files under {path} (looked for cases/*.json and *.json)")
        return [v for f in files if not case or os.path.basename(f)[:-5] == case for v in views_of(f)]
    data = read_json(path)
    if session:
        return [from_state(session_state(data, session), f"session {session}", path)]
    if isinstance(data, dict) and isinstance(data.get("results"), list):         # a retrieval_recall result
        cases = [c for c in data["results"] if not case or c.get("id") == case]
        if not cases:
            sys.exit(f"no case {case!r} in {path}")
        return [from_recall(c, path) for c in cases]
    if isinstance(data, dict) and isinstance(data.get("sessions"), list):
        sys.exit(f"{path} is a sessions file: name the session (--session ID)")
    if isinstance(data, dict) and "events" in data and "kind" in data:         # a diagnose_long case record
        title = f"{data.get('id')} (diagnose_long, {data.get('kind')}{', ' + str(data['version']) if data.get('version') else ''})"
        if any(data.get(k) is not None for k in ("retrieved", "retrieved_by", "opinion_writer", "gate_of")):
            return [from_state(data, title, path)]
        return [from_events(data, title, path)]
    state = state_of(data)
    if state is None:
        sys.exit(f"{path}: not a state, a session, a diagnose_long case or a recall result")
    return [from_state(state, os.path.basename(path), path)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="a state / session / sessions.json / diagnose_long case or run folder / recall json; "
                                  "with --answer, a held-out file or folder")
    ap.add_argument("--case", default="", help="a recall result's or a run folder's case id")
    ap.add_argument("--session", default="", help="the session id, in a sessions.json export")
    ap.add_argument("--answer", default="", help="a held-out answer id (its session's state; needs --sessions)")
    ap.add_argument("--sessions", default="", help="a sessions.json export, for --answer")
    ap.add_argument("--sort", default="stage", choices=SORTS, help="the table's order (default: stage)")
    ap.add_argument("--out", help="write the report here (default: printed)")
    args = ap.parse_args(argv)
    views = views_of(args.input, args.case, args.session, args.answer, args.sessions)
    text = "\n\n".join(render(v, args.sort) for v in views)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {args.out} ({len(views)} answer{'s' if len(views) != 1 else ''})")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
