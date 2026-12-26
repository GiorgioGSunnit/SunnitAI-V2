"""79.19.40.15 (item 6, ARTICLE_TRACE, default off): the uncut record of every article an answer retrieved -- a diagnostic,
no behaviour change. One JSON file per session, <logs>/article_trace/<sid>.json (state_paths.logs_dir(): the runtime
logs folder), rewritten at each answer of the session with that answer's record appended. Per article:

  channels     the stages that brought it (the fusion's searches and the tools' rows, as retrieved_by and the rows'
               tags name them: scripts/answer_trace.py's words), its rank in the retrieval when it has one
  tier, tier_why
               the writer's group (opinion_writer.tier_of: Linee, Confermati, Possibili) and the material's road that
               put it there (lines, contract type, general part, grade 3, limiting, grade 2 and the road's own why)
  grade, grade_reason, grade_issue
               the grader's grade and the grader's own sentence for it, as the grading call returned them (the record's
               grade when the grading left none)
  fit          every applicability judgment on it: verdict, state, its one sentence, the facts it cited
  gates        (per answer, 79.19.40.16) how many each chapter gate cut and how many passed as strong candidates
  reading_store, channel_missing
               (per answer, 79.19.40.18) whether the case's reading was a stored one (reading_store.status: hit, partial,
               miss, follow_up, off) and the steps that failed twice (channel_guard)
  line_step    (per answer, 79.19.40.20) each line step's given list, in its message's order, and every attempt's raw
               reply, with the lead and the subordinates made of it (line_steps; scripts/article_trace.py SID --line)
  fate         what became of it, in the pipeline's order -- each {"stage", "what", "why"}: a gate, the grade cap (79.19.40.20:
               with its fused rank and the last article the cap's free slots took; 79.19.40.21: graded_by_rank, one of
               the fused ranking's top GRADE_TOP_RANK_N graded beside the cap), a
               topic's limit, the record dropped, the fit's removal, a line of the step, given to the writer (with its
               characters, cut at the article's cap, left out by the total), withheld (and why), the ranked trace's
               status, a citation of it the writer's checks removed

Nothing is truncated. No model call, no graph: the state as the answer left it. Never fails the answer (logged)."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .feature_flags import enabled as _enabled

logger = logging.getLogger(__name__)

FLAG = "ARTICLE_TRACE"
FOLDER = "article_trace"
# the material's roads to the writer, in the material's order (opinion_writer.material)
ROADS = (("lines", "linea dell'analisi"), ("contract_type", "tipo contrattuale"), ("general_part", "parte generale"),
         ("grade3", "grado 3"), ("limiting", "limita una linea o un confermato"), ("grade2", "grado 2 per una via"),
         ("general_part_possible", "parte generale sotto il grado 3"))
WITHHELD = (("fit_rejected", "il giudizio di applicabilità ha detto «no»"),
            ("grade2_withheld", "grado 2 senza una via che lo consegni"),
            ("general_part_withheld", "parte generale di grado 2"))
# a row's tags as stages (scripts/answer_trace.py's words)
SIGNAL_STAGES = {"current": "code_search", "baseline": "baseline", "distill": "distill", "frame": "frame_search",
                 "issues": "issues", "map": "rulings_map"}
SOURCE_STAGES = {"broaden_article_crossref": "crossref", "method_candidates": "method_list",
                 "regime_candidate": "regime", "issue_spotting": "issue_spotting", "ruling_support": "ruling_support"}
LINE_KINDS = ("linea_principale", "linea_subordinata", "linee_subordinate", "linea_difensiva")


def enabled() -> bool:
    return _enabled(FLAG, False)


def norm(label: Any) -> str:
    return " ".join(str(label or "").split())


def labels_of(items: Iterable[Any]) -> List[str]:
    """Labels from labels, [number, code] pairs, rows ({"_article"}) or dicts with «article» / «label»."""
    out: List[str] = []
    for x in items or []:
        if isinstance(x, dict):
            x = x.get("article") or x.get("label") or (" ".join(map(str, x["_article"])) if x.get("_article") else "")
        elif isinstance(x, (list, tuple)):
            x = " ".join(str(p) for p in x)
        if norm(x):
            out.append(norm(x))
    return out


def row_stages(row: Dict[str, Any]) -> List[str]:
    """A saved row's stages: its _found_by, else its tags (_signals, _source, _first_read, ...)."""
    out = [str(x) for x in row.get("_found_by") or []] or [SIGNAL_STAGES.get(s, s) for s in row.get("_signals") or []]
    if row.get("_source"):
        out.append(SOURCE_STAGES.get(str(row["_source"]), str(row["_source"])))
    for key, stage in (("_related", "relations"), ("_frame_query", "frame_query"), ("_rule_anchor", "rule_anchor"),
                       ("_rito_procedure", "rito"), ("_co_cited", "co_cited")):
        if row.get(key):
            out.append(stage)
    if row.get("_first_read"):
        out.append(f"first_read·{row['_first_read_channel']}" if row.get("_first_read_channel") else "first_read")
    return out


def _add(into: Dict[str, List[str]], label: str, stages: Iterable[str]) -> None:
    label = norm(label)
    if not label:
        return
    got = into.setdefault(label, [])
    for s in stages:
        if s and s not in got:
            got.append(str(s))


def _int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def channels_of(state: Dict[str, Any]) -> Dict[str, List[str]]:
    """{label: the stages that brought it}: retrieved_by, the rows' tags (rows, reserve, pool), the frame query, the
    charge named by its rubrica, the rito's procedure, the method's candidates, the co-cited lines."""
    out: Dict[str, List[str]] = {}
    for label, stages in (state.get("retrieved_by") or {}).items():
        _add(out, label, stages if isinstance(stages, (list, tuple)) else [stages])
    for row in list(state.get("rows") or []) + list(state.get("reserve") or []) + list(state.get("pool") or []) \
            + list(state.get("co_cited_lines") or []):
        if isinstance(row, dict) and row.get("_article"):
            _add(out, labels_of([row])[0], row_stages(row))
    fq = state.get("frame_query") or {}
    for label in labels_of(list(fq.get("tagged") or []) + list(fq.get("added") or [])):
        _add(out, label, ["frame_query"])
    for label in labels_of((state.get("charge") or {}).get("by_name") or []):
        _add(out, label, ["by_name"])
    for label in labels_of((state.get("rito_procedure") or {}).get("articles") or []):
        _add(out, label, ["rito"])
    for label in labels_of(state.get("candidate_articles") or []):
        _add(out, label, ["method_candidate"])
    return out


def grades_of(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{label: {"grade", "reason", "issue", "by"}} -- the grading call's own verdicts (state «grade_verdicts», kept
    with this flag on), else the topics' grades, else the record's."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, v in (state.get("grade_verdicts") or {}).items():
        if isinstance(v, dict):
            out[norm(label)] = {"grade": _int(v.get("grade")), "reason": str(v.get("reason") or ""),
                                "issue": str(v.get("issue") or ""), "by": "grading"}
    for t in list(state.get("topics") or []) + list(state.get("others") or []):
        for label, g in ((t or {}).get("grades") or {}).items():
            out.setdefault(norm(label), {"grade": _int(g), "reason": "", "issue": "", "by": "topic"})
    for label, rec in (state.get("records") or {}).items():
        if isinstance(rec, dict) and rec.get("grade") is not None:
            got = out.setdefault(norm(label), {"grade": _int(rec.get("grade")), "reason": "", "issue": "",
                                               "by": "record"})
            if got.get("grade") != _int(rec.get("grade")):
                got["record_grade"] = _int(rec.get("grade"))
    return out


def fits_of(state: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{label: every applicability judgment on it} -- verdict, state, its sentence, the facts it cited, the failing
    element; the second judge's verdict too (79.19.15) when the state holds one."""
    app = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for j in (app or {}).get("judgments") or []:
        if isinstance(j, dict) and norm(j.get("article")):
            out.setdefault(norm(j["article"]), []).append({
                "fit": str(j.get("fit") or ""),
                "state": str(j.get("state") or ("verified" if j.get("verified") else "unverified")),
                "reason": str(j.get("perche") or j.get("perché") or ""),
                "facts": [str(x) for x in j.get("cita_fatti") or []],
                **({"failing": j.get("failing")} if j.get("failing") else {})})
    for label, v in ((app or {}).get("verdicts") or {}).items():
        if isinstance(v, dict):
            out.setdefault(norm(label), []).append({"fit": str(v.get("fit") or ""), "state": str(v.get("state") or ""),
                                                    "reason": str(v.get("perche") or v.get("reason") or ""),
                                                    "by": "second_judge",
                                                    **({"failing": v.get("failing")} if v.get("failing") else {})})
    for label in labels_of((app or {}).get("not_judged") or []):
        out.setdefault(label, []).append({"fit": "", "state": "not_judged", "reason": "procedura: non giudicato"})
    return out


def lines_of(verified: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """{label: the line it is} from the step's verified analysis."""
    a = (verified or {}).get("analysis") or {}
    out: Dict[str, str] = {}
    for kind in LINE_KINDS:
        got = a.get(kind)
        for x in (got if isinstance(got, list) else [got]):
            if isinstance(x, dict) and norm(x.get("articolo")):
                out.setdefault(norm(x["articolo"]), kind)
    return out


def tier_of(label: str, material: Dict[str, Any]) -> Dict[str, str]:
    """{"tier", "tier_why"}: the writer's group and the road that put the article in it ("" when none)."""
    from .opinion_writer import tier_of as writer_tier
    why = ""
    for key, name in ROADS:
        if label in labels_of(material.get(key) or []):
            road = (material.get("grade2_why") or {}).get(label) if key == "grade2" else ""
            why = f"{name}: {road}" if road else name
            break
    return {"tier": writer_tier(label, material) if material else "", "tier_why": why}


def verdict_of(state: Dict[str, Any], label: str) -> str:
    """The fit's verdict on the article as the writer's second judge read it («no», «si» … with its state), "" none."""
    app = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    for k, v in ((app or {}).get("verdicts") or {}).items():
        if norm(k) == label and isinstance(v, dict) and v.get("fit"):
            return f"{v.get('fit')} ({v.get('state') or '-'})"
    got = [j for j in (app or {}).get("judgments") or [] if isinstance(j, dict) and norm(j.get("article")) == label]
    return f"{got[0].get('fit')} ({got[0].get('state') or '-'})" if got and got[0].get("fit") else ""


def fate_of(label: str, state: Dict[str, Any], verified: Optional[Dict[str, Any]], lines: Dict[str, str],
            texts: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What became of the article, each step {"stage", "what", "why"} in the pipeline's order."""
    out: List[Dict[str, Any]] = []
    gate = (state.get("gate_of") or {}).get(label)
    if gate:
        out.append({"stage": "cut", "what": "gate", "why": str(gate)})
    for name, entry in (state.get("gate_strong_pass") or {}).items():     # 79.19.40.16 (item 2)
        for p in (entry or {}).get("passed") or []:
            if isinstance(p, dict) and norm(p.get("article")) == label:
                out.append({"stage": "gate_pass", "what": str(name), "why": str(p.get("why") or "")})
    funnel = state.get("grade_funnel") or {}
    if label in labels_of(funnel.get("capped") or []):
        # 79.19.40.20 (item 1c): its fused rank, and the last article the cap's free slots took (with its rank)
        cut = next((v for k, v in (funnel.get("cut") or {}).items() if norm(k) == label), None)
        extra = {}
        if isinstance(cut, dict):
            extra = {"rank": cut.get("rank"), **({"tier": cut["tier"]} if cut.get("tier") else {}),
                     **({"demoted": cut["demoted"]} if cut.get("demoted") else {}),
                     **({"rerank": cut["rerank"]} if cut.get("rerank") is not None else {})}
        if "cut" in funnel:
            extra["last_in"] = funnel.get("last_in")
            extra["by_rank"] = bool(funnel.get("by_rank"))
        out.append({"stage": "cut", "what": "grade cap", "why": "oltre il tetto degli articoli da graduare", **extra})
    if label in labels_of(funnel.get("top_rank_added") or []):     # 79.19.40.21 (item 1): graded by its rank
        out.append({"stage": "graded_by_rank", "what": "top rank",
                    "why": f"tra i primi {funnel.get('top_rank_n')} del rango fuso: graduato oltre il tetto"})
    rows = {norm(x) for x in labels_of(list(state.get("rows") or []) + list(state.get("reserve") or []))}
    for t in list(state.get("topics") or []) + list(state.get("others") or []):
        g = _int(((t or {}).get("grades") or {}).get(label))
        if label in labels_of((t or {}).get("articles") or []) and (g or 0) >= 2 and label not in rows:
            spilled = t in (state.get("others") or [])
            out.append({"stage": "cut", "what": "topics past TOPICS_MAX" if spilled else "topic limit",
                        "why": f"questione «{t.get('title') or ''}»"})
            break
    rec = (state.get("records") or {}).get(label)
    if isinstance(rec, dict) and rec.get("dropped"):
        out.append({"stage": "cut", "what": "record dropped", "why": str(rec["dropped"])})
    for key in ("fit_removed",):
        if label in labels_of(state.get(key) or []):
            out.append({"stage": "cut", "what": "fit removed", "why": "il giudizio di applicabilità lo esclude"})
    from . import fit_not_veto          # 79.19.40.68 (A): admitted despite the fit's verdict
    admitted = fit_not_veto.fate(state, label)
    if admitted:
        out.append(admitted)
    if label in lines:
        out.append({"stage": "line", "what": lines[label], "why": ""})
    material = (state.get("opinion_writer") or {}).get("material") or {}
    for key, why in WITHHELD:
        if label in labels_of(material.get(key) or []):
            out.append({"stage": "withheld", "what": key, "why": why})
    t = texts.get(label)
    if t is not None:
        given = label in labels_of((state.get("opinion_writer") or {}).get("articles") or [])
        if t.get("omitted"):
            out.append({"stage": "cut", "what": "writer total", "why": f"lasciato fuori dal totale ({t['omitted']})",
                        "chars": t.get("chars")})
        elif given:
            # 79.19.40.16 (item 1): given with its fit verdict -- a «no» handed over (FIT_WITHHOLD off) says so
            verdict = verdict_of(state, label)
            out.append({"stage": "given", "what": t.get("tier") or "", "why": t.get("status") or "",
                        "chars": t.get("chars"), **({"cut": t.get("cut")} if t.get("cut") else {}),
                        **({"fit": verdict} if verdict else {}),
                        **({"fit_no_given": True} if label in labels_of(material.get("fit_no_given") or []) else {})})
            if t.get("shelf_cut"):     # 79.19.40.68 (E): a reference text cut at WRITER_REFERENCE_CHARS
                out.append({"stage": "cut", "what": "reference text", "why": "testo ridotto (WRITER_REFERENCE_CHARS)",
                            "chars": t.get("chars"), "chars_before": t.get("shelf_chars_before")})
            elif t.get("cut"):
                out.append({"stage": "cut", "what": "article text", "why": "testo tagliato al limite dell'articolo",
                            "chars": t.get("chars")})
    for e in ((state.get("opinion_writer") or {}).get("checks") or {}).get("articles_removed") or []:
        if isinstance(e, dict) and label in labels_of(e.get("articles") or []):
            out.append({"stage": "removed_from_prose", "what": "articles_removed",
                        "why": "citato dal redattore senza essergli dato", "sentence": str(e.get("sentence") or "")})
    for r in state.get("ranked_trace") or []:
        if isinstance(r, dict) and norm(r.get("article")) == label:
            out.append({"stage": "ranked", "what": str(r.get("status") or ""), "why": str(r.get("why") or ""),
                        "rank": r.get("rank")})
    return out


def record(state: Dict[str, Any], verified: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The answer's record: {"at", "answer", "articles": [one per article retrieved, staged, graded, recorded or
    handed over]}."""
    channels = channels_of(state)
    grades = grades_of(state)
    fits = fits_of(state)
    lines = lines_of(verified)
    op = state.get("opinion_writer") or {}
    material = dict(op.get("material") or {})
    texts = {norm(t.get("label")): t for t in op.get("texts") or [] if isinstance(t, dict) and t.get("label")}
    rank = {label: i for i, label in enumerate(labels_of(state.get("retrieved") or []), 1)}
    for t in state.get("retrieval_top") or []:
        if isinstance(t, dict) and norm(t.get("article")):
            rank.setdefault(norm(t["article"]), t.get("rank"))
    every = list(dict.fromkeys(list(rank) + list(channels) + labels_of(list((state.get("gate_of") or {}).keys()))
                               + list(grades) + list(fits) + labels_of(list((state.get("records") or {}).keys()))
                               + list(lines) + list(texts)
                               + [x for key, _ in ROADS + WITHHELD for x in labels_of(material.get(key) or [])]))
    articles = []
    for label in every:
        g = grades.get(label) or {}
        articles.append({"article": label, "channels": channels.get(label) or [], "rank": rank.get(label),
                         **tier_of(label, material),
                         "grade": g.get("grade"), "grade_reason": g.get("reason") or "",
                         "grade_issue": g.get("issue") or "", "grade_by": g.get("by") or "",
                         **({"record_grade": g["record_grade"]} if "record_grade" in g else {}),
                         "fit": fits.get(label) or [],
                         "fate": fate_of(label, state, verified, lines, texts)})
    gates = {name: {"cut": len((e or {}).get("cut") or []), "passed": len((e or {}).get("passed") or []),
                    "on": bool((e or {}).get("on")), "top_n": (e or {}).get("top_n")}
             for name, e in (state.get("gate_strong_pass") or {}).items()}       # 79.19.40.16 (item 2)
    from . import channel_guard, reading_store
    reading = reading_store.status()        # 79.19.40.18 (part 2e): hit / partial / miss / follow_up / off ({}: none)
    missing = channel_guard.seen()          # 79.19.40.18 (part 1b): the steps that failed twice
    steps = line_steps(state)               # 79.19.40.20 (item 2b): what the line step was given, and its reply
    notes = distinction_of(state)           # 79.19.40.23 (DISTINCTION_NOTES): the notes applied, skipped and why
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "answer": len(state.get("history") or []),
            **({"gates": gates} if gates else {}), "reading_store": reading,
            **({"channel_missing": missing} if missing else {}),
            **({"line_step": steps} if steps else {}), **({"distinction_notes": notes} if notes else {}),
            "articles": articles}


def distinction_of(state: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.23 (DISTINCTION_NOTES): state «distinction_notes» without its block (the notes' text) and the writer's
    {given, not_loaded}; {} when no note stage ran."""
    got = state.get("distinction_notes")
    if not isinstance(got, dict):
        return {}
    out = {k: v for k, v in got.items() if k != "block"}
    material = ((state.get("opinion_writer") or {}).get("distinction_notes")
                if isinstance(state.get("opinion_writer"), dict) else None)
    if isinstance(material, dict):
        out["material"] = {k: material.get(k) for k in ("given", "not_loaded", "shown")}
    return out


def distinction_lines(notes: Dict[str, Any]) -> List[str]:
    """79.19.40.23: the notes in plain lines (scripts/article_trace.py --line)."""
    if not notes:
        return []
    out = [f"  note di distinzione (rito {notes.get('rito') or '-'}): applicate "
           f"{', '.join(notes.get('applied') or []) or 'nessuna'}"]
    for nid in notes.get("skipped") or []:
        out.append(f"    non applicata: {nid} -- {(notes.get('why') or {}).get(nid, '')}")
    for nid, labels in (notes.get("unresolved") or {}).items():         # 79.19.40.25 (part 1c)
        out.append(f"    leggi non risolte: {nid} -- {', '.join(labels)}")
    if notes.get("candidates"):
        out.append(f"    candidati dalla nota: {', '.join(notes['candidates'])}")
    for art, why in (notes.get("not_candidates") or {}).items():
        out.append(f"    non candidato: art. {art} -- {why}")
    material = notes.get("material") or {}
    if material.get("given"):
        out.append(f"    al redattore: {', '.join(material['given'])}")
    for art in material.get("not_loaded") or []:
        out.append(f"    non caricato, saltato: art. {art}")
    return out


def line_steps(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """79.19.40.20 (item 2b): per line step of the answer (the main one, a civil part's), the list it was given in its
    message's order (line_step.given_list) and every attempt's raw reply, with the lead and the subordinates it made of
    them -- [] when no line step ran (or ran with ARTICLE_TRACE off)."""
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    out: List[Dict[str, Any]] = []
    for part, trace in (("principale", (step or {}).get("line_step")),
                        ("civile", ((step or {}).get("civil") or {}).get("line_step"))):
        if not isinstance(trace, dict) or "given" not in trace:
            continue
        out.append({"part": part, "given": list(trace.get("given") or []), "replies": list(trace.get("replies") or []),
                    "lead": trace.get("lead") or "", "subordinates": list(trace.get("subordinates") or []),
                    "roles": [{k: r.get(k) for k in ("id", "article", "ruolo", "perche")}
                              for r in trace.get("roles") or [] if isinstance(r, dict)],
                    "fallback": bool(trace.get("fallback")), "retry_note": trace.get("retry_note") or "",
                    "left_out": dict(trace.get("left_out") or {})})          # 79.19.40.22 (item 1a)
    return out


def line_step_lines(answer: Dict[str, Any]) -> List[str]:
    """79.19.40.20 (item 2b): one answer's line steps in plain lines (scripts/article_trace.py --line)."""
    out: List[str] = distinction_lines(answer.get("distinction_notes") or {})       # 79.19.40.23
    steps = answer.get("line_step") or []
    if not steps:
        return out + ["  passo delle linee: non registrato (passo non eseguito, o ARTICLE_TRACE spento)"]
    for s in steps:
        out.append(f"  passo delle linee ({s.get('part')}): {len(s.get('given') or [])} voci date, in ordine")
        for g in s.get("given") or []:
            place = g.get("place") or {}
            if g.get("capo_ids") and g.get("id") == g["capo_ids"][0]:         # 79.19.40.22 (item 1c)
                out.append(f"    stesso istituto ({g.get('capo')}): {', '.join(g['capo_ids'])}, un solo posto")
            out.append(f"    [{g.get('id')}] art. {g.get('article')}" + (f" — {g['rubrica']}" if g.get("rubrica") else "")
                       + f" ({g.get('grade_shown')}" + (f"; strada: {g['road']}" if g.get("road") else "") + ")"
                       + f"  [ordine: reranker {place.get('rerank')}, rango fuso {place.get('fused_rank')}]")
            if g.get("fit_note"):
                out.append(f"      {g['fit_note']}")
            if g.get("kind") == "R":
                out.append("      testo: non dato (solo id, rubrica e grado)")
            else:
                out.append(f"      testo: {len(g.get('text') or '')} di {g.get('text_chars')} caratteri dati")
        for r in s.get("replies") or []:
            out.append(f"    risposta grezza, tentativo {r.get('attempt')} ({r.get('status')}"
                       + (f": {r['error']}" if r.get("error") else "") + "):")
            out += [f"      {x}" for x in (str(r.get("reply") or r.get("partial_reply") or "(vuota)").splitlines() or [""])]
        if s.get("retry_note"):
            out.append(f"    nota del secondo tentativo: {s['retry_note']}")
        for article, why in (s.get("left_out") or {}).items():       # 79.19.40.22 (item 1a)
            out.append(f"    escluso: art. {article} -- {why}")
        out.append(f"    linea: {s.get('lead') or '-'}" + (" (ripiego)" if s.get("fallback") else "")
                   + f"; subordinate: {', '.join(s.get('subordinates') or []) or '-'}")
    return out


def path_of(sid: str) -> str:
    from .. import state_paths
    return os.path.join(state_paths.logs_dir(), FOLDER, f"{sid}.json")


def session_id(state: Dict[str, Any]) -> str:
    """The bound session (answer_log), else the state's case id, else «nosid»."""
    from . import answer_log
    return answer_log.SID.get() or answer_log.clean_sid(state.get("case_id")) or "nosid"


def write(state: Dict[str, Any], verified: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """With ARTICLE_TRACE on: the answer's record appended to its session's file (the path), else None. Never fails."""
    if not enabled():
        return None
    try:
        sid = session_id(state)
        path = path_of(sid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, encoding="utf-8") as f:
                held = json.load(f)
        except (OSError, ValueError):
            held = {}
        answers = list(held.get("answers") or []) if isinstance(held, dict) else []
        answers.append(record(state, verified))
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"sid": sid, "answers": answers}, f, ensure_ascii=False, indent=1, default=str)
        from . import channel_guard
        channel_guard.taken()               # read once per answer
        return path
    except Exception as exc:        # noqa: BLE001 -- a diagnostic never fails the answer
        logger.warning("article_trace: not written: %s", exc)
        return None


def article_lines(entry: Dict[str, Any]) -> List[str]:
    """One article's path in plain lines (scripts/article_trace.py)."""
    out = [f"art. {entry.get('article')}"]
    out.append(f"  canali: {', '.join(entry.get('channels') or []) or '-'}"
               + (f" (rango {entry['rank']})" if entry.get("rank") is not None else ""))
    out.append(f"  fascia: {entry.get('tier') or '-'}" + (f" ({entry['tier_why']})" if entry.get("tier_why") else ""))
    grade = entry.get("grade")
    out.append(f"  grado: {grade if grade is not None else '-'}" + (f" [{entry['grade_by']}]" if entry.get("grade_by")
                                                                     else ""))
    if entry.get("grade_reason"):
        out.append(f"    motivo del grader: {entry['grade_reason']}")
    if entry.get("grade_issue"):
        out.append(f"    questione: {entry['grade_issue']}")
    if entry.get("record_grade") is not None:
        out.append(f"    grado del record: {entry['record_grade']}")
    for f in entry.get("fit") or []:
        out.append(f"  applicabilità: {f.get('fit') or '-'} ({f.get('state') or '-'})"
                   + (f" [{f['by']}]" if f.get("by") else ""))
        if f.get("reason"):
            out.append(f"    perché: {f['reason']}")
        if f.get("facts"):
            out.append(f"    fatti: {', '.join(f['facts'])}")
        if f.get("failing"):
            out.append(f"    elemento mancante: {f['failing']}")
    if not entry.get("fit"):
        out.append("  applicabilità: non giudicato")
    for step in entry.get("fate") or []:
        extra = "".join(f", {k} {step[k]}" for k in ("chars", "rank") if step.get(k) is not None)
        out.append(f"  esito: {step.get('stage')} -- {step.get('what') or '-'}"
                   + (f": {step['why']}" if step.get("why") else "") + extra)
        if step.get("what") == "grade cap" and "last_in" in step:     # 79.19.40.20 (item 1c)
            last = step.get("last_in") or {}
            out.append(f"    rango fuso: {step.get('rank') if step.get('rank') is not None else 'nessuno'}; "
                       + (f"ultimo ammesso: art. {last.get('article')} (rango "
                          f"{last.get('rank') if last.get('rank') is not None else 'nessuno'})" if last
                          else "ultimo ammesso: nessuno (il tetto pieno dei riservati)")
                       + f"; ordine: {'rango fuso' if step.get('by_rank') else 'fascia, poi rango o reranker'}"
                       + (f"; fascia T{step['tier']}" if step.get("tier") else "")
                       + (f"; retrocesso da {', '.join(step['demoted'])}" if step.get("demoted") else "")
                       + (f"; posto del reranker {step['rerank']}" if step.get("rerank") is not None else ""))
        if step.get("sentence"):
            out.append(f"    frase: {step['sentence']}")
    if not entry.get("fate"):
        out.append("  esito: nessun passo registrato (recuperato, mai graduato né consegnato)")
    return out


def find(answers: Sequence[Dict[str, Any]], article: str) -> List[Dict[str, Any]]:
    """The entries of an article across the answers (its label as given, whitespace and case aside; «art.» dropped)."""
    want = norm(article).lower()
    want = want[5:] if want.startswith("art. ") else want
    return [e for a in answers for e in a.get("articles") or [] if norm(e.get("article")).lower() == want]
