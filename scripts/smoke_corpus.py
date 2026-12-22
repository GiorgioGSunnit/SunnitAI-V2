#!/usr/bin/env python3
"""79.19.40.44 (part 4): a read-only check of one pipeline step on the real corpus, in seconds.

same_unit, the search by meaning and the charge fetch each passed their synthetic tests and failed, or were first
exercised, on the real corpus during a long run. Each subcommand runs one such step alone -- calling the functions
the pipeline calls, never a copy -- and prints JSON lines (one per article, institute or field, then a summary).

READ-ONLY: every graph read is a READ session (MATCH / RETURN); nothing is written to the graph, to the reading
store, to data/ or to any file. The settings are read as the app reads them (the environment; --env FILE loaded
first with dotenv, variables already exported win) and are never printed. «frame» and «role» make the model call
the pipeline makes (one call, its re-ask when the pipeline would make one).

Subcommands (docs/SMOKE_CORPUS.md has one example of each):
  fetch --articles LABEL [LABEL ...]   what charge_fetch resolves for each label (as a charge gives it): the alias,
                                       the corpus text, found or not, the heading, the text's length
  same-unit --article LABEL            what FIT_SAME_UNIT reads: the unit, its number of headings, the first ten
  name-step --name NAME --rito RITO    what the word match keeps and what the search by meaning returns
  frame --file PATH [--rito RITO]      the frame call alone: the frame_call line, each field with its ids and verified
  role --file PATH --client NAME [--rito RITO]
                                       the role call alone: client, ids, kinds, role
  pairs [--env F]                      79.19.40.48: the pairs' folder (ARTICLE_PAIRS_DIR), read-only -- cards, pairs,
                                       entries, the entries skipped and why, each ruling source in the corpus or not;
                                       79.19.40.50: cards_with_applies_when (the articles with a card for the checks)
  notes [--env F]                      79.19.40.51: the distinction notes, read-only -- the data file's and the folder's
                                       (NOTES_DIR, read whatever NOTES_DIR_LOAD says): the notes loaded by rito, the
                                       ones replaced, the ones skipped and why, per note every article of its groups,
                                       «fetch» and «lead» the corpus does not hold (the charge fetch's graph read), and
                                       every article number its text names that is not in its groups or «fetch»;
                                       79.19.40.53: per note with «branches», their count and every branch «lead» the
                                       corpus does not hold (whatever NOTE_BRANCHES says)
  act --case PATH [--env F]            79.19.40.52: the request as the API serves it up to the choice of the act
                                       and of its template, nothing drafted -- the intake (the blueprint, its parts),
                                       the act's analysis and choice (prepared), the catalogue search on the act's
                                       name; ACT_PICK_TEMPLATE, ACT_CHOOSE_BY_STAGE and REQUEST_ALL_PARTS read on in
                                       this process alone (the environment untouched): the act_choice, act_by_stage
                                       and request_parts lines, then the route, the act and the template;
                                       79.19.40.56: REMEDY_BY_STAGE read on too, and the remedy_by_stage line up to
                                       «handed» (the remedy the same case's opinion would argue, each article read
                                       from the corpus)
  remedies [--env F]                   79.19.40.56: read-only, no case -- every row of data/act_choice.json, its
                                       remedy's label and articles and whether the corpus holds each
  line --case PATH [--env F] [--compare]
                                       79.19.40.45 (part 5): the pipeline on the case up to the line step, stopped
                                       there (no answer written): the frame's rito and the stated charge or the
                                       guess, the «before_line» feed, charge_alternatives, line_pool in full, the
                                       roles, the lead with LINE_FROM_APPROVED / CHARGE_GUESS_OPEN /
                                       LINE_FALLBACK_APPROVED as set -- with --compare the lead with all three off too
                                       (the line step once more, on the state as it was before the «before_line» feed);
                                       79.19.40.47: HEAVIER_ONLY_STATED among the switches, the heavier_than_charge
                                       line when the rule ran or was skipped, --compare with every switch off;
                                       79.19.40.48: ARTICLE_PAIRS among the switches, the article_pairs line (as far as
                                       the line step), --compare without the records the pairs brought in
  cards --case PATH [--env F] [--compare]
                                       79.19.40.50: the pipeline on the case up to the line step, as «line», with
                                       CARD_RESCUE, CARD_AT_FIT and WRITER_MUST_USE read on in this process alone (the
                                       environment untouched): the card_rescue and card_at_fit lines; with --compare
                                       the run once more with the three read off, and the lead and the line step's
                                       candidates of each run (the model called again: two runs)

Exit code: 0 done; 1 the step found nothing (fetch: an article not read; same-unit: no unit; name-step: nothing by
either road; frame: status not ok; role: no id; line: the line step not reached, or no lead; act: the request not routed
to the act); 2 the step could not run (settings, graph, model).

«line» runs the pipeline's own functions (interactive_flow.request_case_first, as the API serves one request) and
stops it when the line step returns: the writer, the rulings check and the article trace never run, and the reading
store is read but not written (its no_write guard). The log lines are captured, not printed; the JSON lines below are
what it prints.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def emit(obj: Dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False, default=str), flush=True)


def _setup(env: str) -> None:
    if env:
        from dotenv import load_dotenv
        load_dotenv(env, override=False)


# --- fetch ------------------------------------------------------------------------------------------------------------

def charge_labels(raw: str) -> List[str]:
    """The labels a charge gives for what the operator writes («322 d.lgs. 14/2019», «art. 640 c.p.»): the frame's
    own reading of an «articolo» (case_frame.value_articles), each as the frame labels it."""
    from src.rag import case_frame
    out = []
    for a in case_frame.value_articles(raw):
        if a.get("number"):
            label = case_frame._article_text(a)
            if label and label not in out:
                out.append(label)
    return out or [raw]


def cmd_fetch(args) -> int:
    from src.rag import interactive_flow as flow
    labels: List[str] = []
    for raw in args.articles:
        labels += [x for x in charge_labels(raw) if x not in labels]
    rows: Dict[str, Any] = {}
    state: Dict[str, Any] = {}          # the step's own state, in memory only
    out = flow._charge_fetch(state, labels, None, None, rows_out=rows)
    missing = {m["article"]: m for m in out.get("missing") or []}
    for label in labels:
        res = (out.get("resolved") or {}).get(label) or {}
        row = rows.get(label) or {}
        s = row.get("s") or {}
        emit({"label": label, "alias": res.get("alias"), "store": res.get("store"), "corpus_text": res.get("document"),
              "text_in_corpus": res.get("in_corpus"), "found": label in rows,
              "missing_why": (missing.get(label) or {}).get("why", ""),
              "heading": str(s.get("titolo_articolo") or s.get("name") or "") if row else "",
              "text_chars": len(str(s.get("plain_text") or "")) if row else 0})
    emit({"summary": "fetch", "articles": len(labels), "found": sum(1 for x in labels if x in rows)})
    return 0 if all(x in rows for x in labels) else 1


# --- same-unit -------------------------------------------------------------------------------------------------------

def cmd_same_unit(args) -> int:
    from src.rag import fit_feed
    unit, row, why = fit_feed.same_unit_read(args.article, {})
    heads = (unit or {}).get("headings") or []
    emit({"article": args.article, "document": str(((row or {}).get("d") or {}).get("name") or ""),
          "unit": f"{unit.get('level', '')} {unit.get('name', '')}".strip() if unit else "",
          "headings_n": len(heads), "first_ten": [f"{h['number']} {h['heading']}".strip() for h in heads[:10]],
          "why": why, "k": fit_feed.same_unit_k()})
    return 0 if heads else 1


# --- name-step -------------------------------------------------------------------------------------------------------

def cmd_name_step(args) -> int:
    from src.rag import fit_feed, interactive_flow as flow, posture
    from src.rag.main import NEO4J_DATABASE, driver
    codes = list(flow.AREA_CODES.get(posture.family(args.rito)) or ())
    documents = flow._documents()
    rows, log = flow.first_read_search(driver, NEO4J_DATABASE, documents, [args.name], codes, user_text=args.name)
    hits = list((log.get("hits") or {}).get(args.name) or [])
    query = " ".join(f"{args.name}. {args.claim or ''}".split())
    try:
        refs = fit_feed.meaning_nearest(query, codes, [], fit_feed.name_step_k())
        error = ""
    except Exception as exc:        # noqa: BLE001 -- the search failing is a result too
        refs, error = [], f"{type(exc).__name__}: {exc}"[:200]
    meaning = [flow._label(r) for r in refs][:fit_feed.name_step_k()]
    emit({"name": args.name, "rito": args.rito, "codes": codes, "word_match": hits,
          "tried": (log.get("tried") or {}).get(args.name) or [], "by_meaning": meaning,
          "query": query, **({"error": error} if error else {})})
    emit({"summary": "name-step", "word": len(hits), "meaning": len(meaning)})
    return 0 if hits or meaning else 1


# --- frame -----------------------------------------------------------------------------------------------------------

def cmd_frame(args) -> int:
    from src.rag import case_frame
    text = Path(args.file).read_text(encoding="utf-8")
    seen: List[tuple] = []
    own_log = case_frame._log

    def keep(event, data):          # the step's own log lines, captured as they are written (and written as ever)
        seen.append((event, data))
        own_log(event, data)
    case_frame._log = keep
    try:
        result = case_frame.read(text, rito_hint=args.rito or "", case_text=text)
    finally:
        case_frame._log = own_log
    call = next((d for e, d in seen if e == case_frame.FRAME_CALL_EVENT), None)
    emit({"frame_call": call, "numbers": case_frame.numbers_on(), "status": result.get("status"),
          "error": result.get("error", "")})
    fields = {d.get("field"): d for e, d in seen if e == case_frame.NUMBERS_EVENT}
    frame = result.get("frame") or {}
    for field in case_frame.FIELDS:
        got = fields.get(field) or {}
        emit({"field": field, "ids": got.get("ids", []),
              "verified": field in (result.get("verified") or []), "why": got.get("why", ""),
              "value": frame.get(field)})
    return 0 if result.get("status") == case_frame.OK else 1


# --- role ------------------------------------------------------------------------------------------------------------

def cmd_role(args) -> int:
    from src.rag import request_blueprint as rb
    text = Path(args.file).read_text(encoding="utf-8")
    got = rb.role_by_numbers(text, args.client, named=True)
    kinds = [got["kinds"][i] for i in got["ids"]]
    side = rb.role_from_kinds(kinds, args.rito or "")[0]
    defending, claiming = rb.roles_of(args.rito or "")
    role = defending if side == rb.SIDE_DEFENCE else claiming if side == rb.SIDE_CLAIM else ""
    emit({"client": args.client, "rito": args.rito or "", "ids": got["ids"], "kinds": got["kinds"],
          "side": side, "role": role or "(quello dell'intake)", "mixed": rb.mixed_kinds(kinds, args.rito or ""),
          "reasked": bool(got.get("reasked")), "dropped": got.get("dropped") or [],
          **({"error": got["error"]} if got.get("error") else {})})
    return 0 if got["ids"] else 1


# --- line (79.19.40.45, part 5) ---------------------------------------------------------------------------------------

class StopAtLine(BaseException):
    """Raised when the line step returns: past every «except Exception» of the pipeline (_isolated), so nothing after
    the line step runs."""


def _lead(view: Any) -> str:
    return str((((view or {}).get("analysis") or {}).get("linea_principale") or {}).get("articolo") or "")


def run_to_line(text: str, run_flow=None) -> Dict[str, Any]:
    """The pipeline up to the line step (run_flow: tests; else interactive_flow.request_case_first): {"seen": the log
    lines [(event, data)], "state": the answer's state as the line step left it, "view": the step's view, "before":
    a copy of the state before the «before_line» feed (or before the step, the feed not run), "reached": bool}."""
    from src.rag import fit_feed, interactive_flow as flow, reading_store, verbose_logger
    seen: List[tuple] = []
    got: Dict[str, Any] = {"reached": False}
    own = (verbose_logger.vlog, flow.analysis_step_run, fit_feed.before_line)

    def keep(event, data=None, duration_ms=None):          # captured, never printed
        seen.append((event, copy.deepcopy(data)))

    def before(state, *a, **k):
        got["before"] = copy.deepcopy(state)
        return own[2](state, *a, **k)

    def step(state):
        got.setdefault("before", copy.deepcopy(state))
        view = own[1](state)
        got.update(state=state, view=view, reached=True)
        raise StopAtLine()

    verbose_logger.vlog, flow.analysis_step_run, fit_feed.before_line = keep, step, before
    try:
        with reading_store.no_write():                      # read-only: the store is read, never written
            (run_flow or (lambda t: flow.request_case_first(t, "it", "")))(text)
    except StopAtLine:
        pass
    finally:
        verbose_logger.vlog, flow.analysis_step_run, fit_feed.before_line = own
    got["seen"] = seen
    return got


def switches() -> Dict[str, bool]:
    """The switches as the app reads them (never the environment's text) -- 79.19.40.45's three and 79.19.40.46's
    three, 79.19.40.47's HEAVIER_ONLY_STATED, 79.19.40.48's ARTICLE_PAIRS."""
    from src.rag import article_pairs, established, fit_feed, line_step, request_blueprint
    return {"LINE_FROM_APPROVED": fit_feed.line_from_approved(), "CHARGE_GUESS_OPEN": fit_feed.charge_guess_open(),
            "LINE_FALLBACK_APPROVED": line_step.fallback_approved(), "STATED_ONLY": established.stated_only(),
            "REMEDY_BY_FUNCTION": established.remedy_by_function(),
            "LINE_BY_ELEMENTS": established.line_by_elements(),
            "HEAVIER_ONLY_STATED": request_blueprint.heavier_only_stated(),
            "ARTICLE_PAIRS": article_pairs.enabled()}


def lead_all_off(before: Dict[str, Any]) -> str:
    """--compare: the line step once more on the state before the «before_line» feed, every switch switches() prints
    read off in this process alone (the environment untouched). 79.19.40.48: the records ARTICLE_PAIRS brought in
    before the fit (source «coppia») taken out of the copy, a revived one dropped again (without_pairs)."""
    from src.rag import article_pairs, established, fit_feed, interactive_flow as flow, line_step, request_blueprint
    own = (fit_feed.line_from_approved, fit_feed.charge_guess_open, line_step.fallback_approved,
           established.stated_only, established.remedy_by_function, established.line_by_elements,
           request_blueprint.heavier_only_stated, article_pairs.enabled)
    off = lambda: False             # noqa: E731
    fit_feed.line_from_approved = fit_feed.charge_guess_open = line_step.fallback_approved = off
    established.stated_only = established.remedy_by_function = established.line_by_elements = off    # 79.19.40.46
    request_blueprint.heavier_only_stated = off                                                       # 79.19.40.47
    article_pairs.enabled = off                                                                       # 79.19.40.48
    try:
        return _lead(flow.analysis_step_run(without_pairs(copy.deepcopy(before))))
    finally:
        (fit_feed.line_from_approved, fit_feed.charge_guess_open, line_step.fallback_approved,
         established.stated_only, established.remedy_by_function, established.line_by_elements,
         request_blueprint.heavier_only_stated, article_pairs.enabled) = own


def without_pairs(state: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.48: the state as it would be with ARTICLE_PAIRS off before the fit -- the records it added gone, a
    record it revived dropped again (its «revived_from»)."""
    from src.rag import article_pairs
    records = state.get("records") or {}
    for label in [x for x, r in records.items() if isinstance(r, dict) and r.get("source") == article_pairs.SOURCE]:
        rec = records[label]
        if "revived_from" in rec:
            rec["dropped"] = rec.get("revived_from")
            for k in ("revived_from", "source", "pair_of"):
                rec.pop(k, None)
        else:
            records.pop(label)
    return state


def cmd_line(args, run_flow=None) -> int:
    from src.rag import fit_feed
    text = Path(args.case).read_text(encoding="utf-8")
    got = run_to_line(text, run_flow)
    seen = got["seen"]
    state = got.get("state") or {}
    posture = state.get("posture") if isinstance(state.get("posture"), dict) else {}
    guess = fit_feed.charge_guess(state) if state else {}
    emit({"frame": {"rito": str(posture.get("rito") or posture.get("family") or ""),
                    "stated_charge": guess.get("stated") or [], "guess": guess.get("guess") or "",
                    "readings": guess.get("readings") or []},
          "switches": switches()})
    feed = next((d for e, d in seen if e == "fit_feed" and (d or {}).get("phase") == fit_feed.PHASE_BEFORE), None)
    emit({"before_line": {"ran": feed is not None, "judged": len((feed or {}).get("judged") or []),
                          "by_source": (feed or {}).get("by_source") or {}, "seconds": (feed or {}).get("seconds"),
                          "verdicts": (feed or {}).get("verdicts") or {}}})
    alts = next((d for e, d in seen if e == "charge_alternatives"), None)
    if alts is not None:
        emit({"charge_alternatives": alts})
    pool = next((d for e, d in reversed(seen) if e == "line_pool"), None)
    emit({"line_pool": (pool or {}).get("pool"), "slots": (pool or {}).get("slots")})
    trace = ((state.get("analysis_step") or {}).get("line_step") or {}) if state else {}
    emit({"roles": [{k: r.get(k) for k in ("id", "article", "ruolo", "perche")} for r in trace.get("roles") or []],
          "fallback": bool(trace.get("fallback")), "fallback_by": trace.get("fallback_by") or ""})
    # 79.19.40.48: the answer's article_pairs line as far as the line step (the writer's part not reached)
    from src.rag import article_pairs
    if article_pairs.enabled() and state:
        emit({"article_pairs": article_pairs.summary(state)})
    # 79.19.40.47: heavier_than_charge's line, the rule run (removed) or skipped (skipped, would_remove)
    for heavier in [d for e, d in seen if e == "heavier_than_charge"]:
        emit({"heavier_than_charge": heavier})
    # 79.19.40.46 (part 4): the procedure articles by function, the element test, the lead fixed or the qualification
    remedy = next((d for e, d in seen if e == "remedy_by_function"), None)
    if remedy is not None:
        emit({"remedy_by_function": remedy})
    tested = next((d for e, d in seen if e == "elements_test"), None)
    if tested is not None:
        emit({"elements_test": tested})
    fixed = next((d for e, d in reversed(seen) if e == "lead_fixed"), None)
    plan = trace.get("elements_plan") or {}
    if fixed is not None or plan:
        emit({"lead_fixed": fixed, "qualification": plan.get("qualification")})
    lead = _lead(got.get("view"))
    out = {"lead": lead, "reached": got["reached"]}
    if not lead:            # 79.19.40.45.1 (part 2): no lead is an outcome, said -- not an error
        out["why"] = no_lead_why(got, seen)
    if args.compare and got.get("before") is not None:
        out["lead_all_off"] = lead_all_off(got["before"])
    emit(out)
    return 0                # 79.19.40.45.1 (part 2): non-zero only on an exception (main)


def cmd_pairs(args, lookup=None) -> int:
    """79.19.40.48: the pairs' folder, read-only -- the counts, the entries skipped and why, and for every ruling source
    whether the corpus holds it (its estremi read to the registry's form; the graph read, nothing written)."""
    from src.rag import article_pairs
    got = article_pairs.loaded()
    emit({"folder": got["folder"], "files": got["files"], "cards": got["cards"], "pairs": got["pairs"],
          "entries": got["entries"], "switch": article_pairs.enabled(),
          "cards_with_applies_when": got.get("with_applies_when", 0)})        # 79.19.40.50
    for x in got["skipped"]:
        emit({"skipped": x})
    sources = list(dict.fromkeys(e["source"] for es in got["by_card"].values() for e in es if e.get("source")))
    parsed = {s: p for s in sources for p in [article_pairs.parse_ruling(s)] if p is not None}
    found = (lookup or article_pairs.corpus_rulings)(parsed) if parsed else {}
    for s in sources:
        if s in parsed:
            hit = found.get(s)
            emit({"source": s, "kind": "pronuncia", "estremi": parsed[s]["estremi"], "in_corpus": hit is not None,
                  **({"id": hit["id"], "registry": hit["estremi"]} if hit else {})})
        else:
            emit({"source": s, "kind": "pronuncia non letta" if s.lower().startswith("cass") else "testo",
                  "in_corpus": None})
    emit({"summary": "pairs", "sources": len(sources), "rulings": len(parsed),
          "in_corpus": sum(1 for s in parsed if s in found)})
    return 0


# --- cards (79.19.40.50) ----------------------------------------------------------------------------------------------

def card_switches(on: bool):
    """A context: CARD_RESCUE, CARD_AT_FIT and WRITER_MUST_USE read as «on» in this process alone (the environment
    untouched), restored after."""
    import contextlib
    from src.rag import card_checks, must_use

    @contextlib.contextmanager
    def ctx():
        own = (card_checks.rescue_on, card_checks.at_fit_on, must_use.enabled)
        card_checks.rescue_on = card_checks.at_fit_on = must_use.enabled = (lambda: on)
        try:
            yield
        finally:
            card_checks.rescue_on, card_checks.at_fit_on, must_use.enabled = own
    return ctx()


def _candidates(state: Dict[str, Any]) -> List[str]:
    trace = ((state or {}).get("analysis_step") or {}).get("line_step") or {}
    return [str(c.get("article") or "") for c in trace.get("candidates") or [] if isinstance(c, dict)]


def cmd_cards(args, run_flow=None) -> int:
    """79.19.40.50: the card checks on one case, up to the line step (read-only, as «line»)."""
    from src.rag import article_pairs, card_checks
    text = Path(args.case).read_text(encoding="utf-8")
    with card_switches(True):
        got = run_to_line(text, run_flow)
        state = got.get("state") or {}
        emit({"switches": {"CARD_RESCUE": card_checks.rescue_on(), "CARD_AT_FIT": card_checks.at_fit_on()},
              "cards_with_applies_when": article_pairs.loaded().get("with_applies_when", 0)})
        emit({"card_rescue": card_checks.rescue_line(state) if state else {}})
        emit({"card_at_fit": card_checks.at_fit_line(state) if state else {}})
    on = {"lead": _lead(got.get("view")), "candidates": _candidates(state), "reached": got["reached"]}
    if args.compare:
        with card_switches(False):
            off_got = run_to_line(text, run_flow)
        emit({"compare": {"on": on, "off": {"lead": _lead(off_got.get("view")),
                                            "candidates": _candidates(off_got.get("state") or {}),
                                            "reached": off_got["reached"]}}})
    else:
        emit(on)
    return 0


# --- notes (79.19.40.51) ----------------------------------------------------------------------------------------------

def corpus_holds(labels: Sequence[str], fetch=None, documents=None) -> Dict[str, bool]:
    """{label: the corpus holds it} -- each read as the live path reads a «fetch» article: its fetch_form label
    (distinction_notes.fetch_form) handed as it is to the charge fetch (a READ session; nothing written).
    79.19.40.55 (repair B): no more through charge_labels, which cut a law whose name does not start like «Codice»,
    «Legge» or a citation («Testo unico in materia edilizia Edizione 2025») and reported it missing."""
    from src.rag import distinction_notes as dn
    from src.rag import interactive_flow as flow
    forms = {x: dn.fetch_form(x) for x in labels}
    rows: Dict[str, Any] = {}
    flow._charge_fetch({}, list(dict.fromkeys(forms.values())), fetch, documents, rows_out=rows)
    return {x: forms[x] in rows for x in labels}


def cmd_notes(args, lookup=None) -> int:
    """79.19.40.51: the notes, read-only (see the module's doc)."""
    from src.rag import distinction_notes as dn
    got = dn.folder_notes()
    emit({"folder": got["folder_path"], "folder_absent": bool(got.get("folder_absent")),
          "switches": {"NOTES_DIR_LOAD": dn.dir_load_on(), "DISTINCTION_NOTES": dn.mode(),
                       "NOTE_FACTS_EACH": dn.each_on(), "NOTE_BRANCHES": dn.branches_on()},
          "data": got["data"], "folder_notes": got["folder"], "replaced": got["replaced"],
          "skipped": len(got["skipped"])})
    by_rito: Dict[str, List[str]] = {}
    for n in got["notes"]:
        for r in n.get("rito") or []:
            by_rito.setdefault(dn.family(r), []).append(str(n["id"]))
    for r in sorted(by_rito):
        emit({"rito": r, "notes": len(by_rito[r]), "ids": by_rito[r]})
    for x in got["skipped"]:
        emit({"skipped": x})
    labels: Dict[str, List[str]] = {}
    for n in got["notes"]:
        own = [str(x) for g in n.get("groups") or [] for x in g or []] + [str(x) for x in n.get("fetch") or []] + \
            [str(x) for x in n.get("lead") or []]
        labels[str(n["id"])] = list(dict.fromkeys(own))
    # 79.19.40.53 (NOTE_BRANCHES): every note with «branches», whatever the switch -- their count and their leads
    branch_leads = {str(n["id"]): [b["lead"] for b in dn.branches_raw(n) if b["lead"]] for n in got["notes"]
                    if n.get("branches") is not None}
    every = list(dict.fromkeys([x for xs in labels.values() for x in xs] +
                               [x for xs in branch_leads.values() for x in xs]))
    held = (lookup or corpus_holds)(every) if every else {}
    absent_total = 0
    stray_total = 0
    for n in got["notes"]:
        nid = str(n["id"])
        absent = [x for x in labels[nid] if not held.get(x)]
        own_numbers = {dn.norm(dn.split_label(x)[0]) for g in n.get("groups") or [] for x in g or []} | \
            {dn.norm(dn.split_label(x)[0]) for x in n.get("fetch") or []}
        stray = [x for x in dn.text_numbers(n.get("text")) if x not in own_numbers]
        absent_total += len(absent)
        stray_total += len(stray)
        if absent or stray:
            emit({"note": nid, "source": got["sources"].get(nid, dn.SOURCE_DATA), "not_in_corpus": absent,
                  "text_numbers_not_in_note": stray})
        if nid in branch_leads:         # 79.19.40.53: the branch count, any branch lead the corpus does not hold
            emit({"note": nid, "branches": len(dn.branches_raw(n)),
                  "branch_lead_not_in_corpus": [x for x in branch_leads[nid] if not held.get(x)]})
    emit({"summary": "notes", "loaded": len(got["notes"]), "skipped": len(got["skipped"]),
          "articles": len(every), "not_in_corpus": absent_total, "text_numbers_not_in_note": stray_total})
    return 0


def no_lead_why(got: Dict[str, Any], seen: Sequence[tuple]) -> str:
    """79.19.40.45.1 (part 2): why the run printed no lead -- the line step not reached, no candidate allowed as the
    «linea» (line_pool_empty), else the step's status and error."""
    if not got.get("reached"):
        return "passo della linea non raggiunto"
    empty = next((d for e, d in seen if e == "line_pool_empty"), None)
    if empty is not None:
        return "line_pool_empty: " + ", ".join(f"{x.get('id')} {x.get('article')} ({x.get('why')})"
                                               for x in (empty or {}).get("refused") or [])
    step = ((got.get("state") or {}).get("analysis_step") or {})
    return f"status {step.get('status') or ''}: {step.get('error') or 'nessuna linea'}".strip()


# --- act (79.19.40.52) ------------------------------------------------------------------------------------------------

def act_switches(on: bool):
    """A context: ACT_PICK_TEMPLATE, ACT_CHOOSE_BY_STAGE and REQUEST_ALL_PARTS -- 79.19.40.56: and REMEDY_BY_STAGE --
    read as «on» in this process alone (the environment untouched), restored after."""
    import contextlib
    from src.rag import act_choice, remedy_by_stage, request_blueprint

    @contextlib.contextmanager
    def ctx():
        own = (act_choice.pick_on, act_choice.by_stage_on, request_blueprint.all_parts_on,
               act_choice.remedy_rules_on, remedy_by_stage.enabled)
        act_choice.pick_on = act_choice.by_stage_on = request_blueprint.all_parts_on = (lambda: on)
        act_choice.remedy_rules_on = remedy_by_stage.enabled = (lambda: on)
        try:
            yield
        finally:
            (act_choice.pick_on, act_choice.by_stage_on, request_blueprint.all_parts_on, act_choice.remedy_rules_on,
             remedy_by_stage.enabled) = own
    return ctx()


def run_to_act(text: str, classify=None, request_intake=None, single_shot=None) -> Dict[str, Any]:
    """The request up to the choice of the act and of its template, nothing drafted: intake.request_intake (the API's
    function), the act's analysis (interactive_flow.single_shot: the «atto» form writes no opinion, prepared chooses
    the act), then the catalogue search on the act's name (classify: tests; else document_generation's) and the
    template pick -- the drafting (act_drafting.on_template's generation) never runs. {"seen": the log lines, "route",
    "prep", "candidates", "picked"}."""
    from src.rag import act_choice, act_drafting, intake, interactive_flow as flow, reading_store, request_blueprint
    from src.rag import verbose_logger
    seen: List[tuple] = []
    own = verbose_logger.vlog

    def keep(event, data=None, duration_ms=None):          # captured, never printed
        seen.append((event, copy.deepcopy(data)))

    got: Dict[str, Any] = {"route": "", "prep": None, "candidates": [], "picked": None, "chosen_on": None}
    verbose_logger.vlog = keep
    own_choose = act_drafting.choose

    def choose(blueprint, posture, case, state=None, act_path=False):     # 79.19.40.56: what the choice read, kept
        if act_path:
            got["chosen_on"] = {"bp": blueprint, "posture": posture, "case": case, "state": state}
        return own_choose(blueprint, posture, case, state=state, act_path=act_path)
    act_drafting.choose = choose
    try:
        with reading_store.no_write():                      # read-only: the store is read, never written
            res = (request_intake or intake.request_intake)(text)
            got["route"] = str(res.get("route") or "")
            if got["route"] == request_blueprint.ROUTE_ACT:
                body, req = flow.entry_args(text, None)
                prep = (single_shot or flow.single_shot)(body, "it", req, intake=res)
                got["prep"] = prep
                if isinstance(prep, dict) and prep.get("kind") == "act" and (prep.get("choice") or {}).get("act") \
                        and not prep.get("not_drafted"):
                    if classify is None:
                        from src.rag.document_generation import classify_system_template
                        classify = lambda q: classify_system_template(q, "it", top_k=5)     # noqa: E731
                    cands = act_drafting._candidates(classify(act_drafting.template_query(prep["brief"])))
                    pick = act_choice.picked(cands)
                    used = act_drafting.USED_SKELETON if not cands else act_drafting.USED_TEMPLATE if (
                        pick is not None or len(cands) == 1) else act_drafting.USED_VARIANTS
                    act_choice.log_choice(act_choice.choice_line(prep, cands, pick, used))
                    got.update(candidates=cands, picked=pick)
    finally:
        verbose_logger.vlog = own
        act_drafting.choose = own_choose
    got["seen"] = seen
    return got


REMEDY_KEYS = ("ran", "why_not", "area", "client", "stage", "how_stage_found", "sentence", "row_id", "label",
               "articles", "articles_not_in_corpus", "note_remedy", "handed")
NOT_REACHED = "scelta dell'atto non raggiunta: nessuna lettura di area, parte e fase"


def remedy_line(chosen_on, lookup=None) -> Dict[str, Any]:
    """79.19.40.56: the remedy_by_stage line up to «handed» on what the act's choice read (remedy_by_stage.compute --
    the opinion's own reading), each article read from the corpus as a note's «fetch» (corpus_holds)."""
    from src.rag import distinction_notes as dn
    from src.rag import remedy_by_stage
    if not chosen_on:
        rec = {**remedy_by_stage.new_record(), "why_not": NOT_REACHED}
    else:
        rec = remedy_by_stage.compute(chosen_on.get("state") or {}, chosen_on.get("bp") or {},
                                      chosen_on.get("posture") or {}, chosen_on.get("case") or "")
        wanted = rec.pop("_writer", None) or []
        if wanted:
            held = (lookup or corpus_holds)(list(dict.fromkeys(wanted)))
            rec["articles_not_in_corpus"] = [a for a in rec["articles"] if not held.get(dn.fetch_form(a))]
            rec["handed"] = True
    return {k: rec.get(k) for k in REMEDY_KEYS}


def cmd_act(args, classify=None, request_intake=None, single_shot=None, lookup=None) -> int:
    """79.19.40.52: the act's choice on one case (read-only; nothing drafted). 79.19.40.56: the remedy_by_stage line."""
    from src.rag import act_choice, remedy_by_stage, request_blueprint
    text = Path(args.case).read_text(encoding="utf-8")
    with act_switches(True):
        emit({"switches": {"ACT_PICK_TEMPLATE": act_choice.pick_on(), "ACT_CHOOSE_BY_STAGE": act_choice.by_stage_on(),
                           "REQUEST_ALL_PARTS": request_blueprint.all_parts_on(),
                           "REMEDY_BY_STAGE": remedy_by_stage.enabled()},
              "min_score": act_choice.min_score()})
        got = run_to_act(text, classify, request_intake, single_shot)
        remedy = remedy_line(got.get("chosen_on"), lookup)
    seen = got["seen"]
    for event in (act_choice.CHOICE_EVENT, act_choice.STAGE_EVENT, request_blueprint.PARTS_EVENT):
        line = next((d for e, d in reversed(seen) if e == event), None)
        emit({event: line})
    emit({remedy_by_stage.EVENT: remedy})
    prep = got.get("prep") if isinstance(got.get("prep"), dict) else {}
    act = ((prep or {}).get("choice") or {}).get("act") or {}
    pick = got.get("picked") or {}
    cands = got.get("candidates") or []
    emit({"route": got["route"], "act": act.get("name") or None, "source": ((prep or {}).get("choice") or {}).get(
        "source"), "template": pick.get("key") or (cands[0].get("key") if len(cands) == 1 else None),
          "question": bool((prep or {}).get("answer")) or (len(cands) >= 2 and not pick), "drafted": False})
    return 0 if got["route"] == request_blueprint.ROUTE_ACT else 1


# --- remedies (79.19.40.56) -------------------------------------------------------------------------------------------

def cmd_remedies(args, lookup=None) -> int:
    """79.19.40.56: every row's remedy and whether the corpus holds each of its articles (read-only, no case)."""
    from src.rag import act_choice
    rows = [r for r in act_choice.table().get("rows") or [] if isinstance(r, dict)]
    remedies = {str(r.get("id")): (r.get("remedy") if isinstance(r.get("remedy"), dict) else {}) for r in rows}
    every = list(dict.fromkeys(str(a) for x in remedies.values() for a in x.get("articles") or []))
    held = (lookup or corpus_holds)(every) if every else {}
    for r in rows:
        rem = remedies[str(r.get("id"))]
        arts = [str(a) for a in rem.get("articles") or []]
        emit({"row": r.get("id"), "area": r.get("area"), "client": r.get("client"), "stage": r.get("stage"),
              "label": rem.get("label") or None, "articles": {a: bool(held.get(a)) for a in arts}})
    emit({"summary": "remedies", "rows": len(rows), "articles": len(every),
          "not_in_corpus": [a for a in every if not held.get(a)]})
    return 0


def main(argv: Sequence[str] = ()) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", default="", help="an env file loaded first (never printed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--articles", nargs="+", required=True)
    p = sub.add_parser("same-unit")
    p.add_argument("--article", required=True)
    p = sub.add_parser("name-step")
    p.add_argument("--name", required=True)
    p.add_argument("--rito", required=True)
    p.add_argument("--claim", default="", help="the case sentence the institute was read from (as the pipeline's)")
    p = sub.add_parser("frame")
    p.add_argument("--file", required=True)
    p.add_argument("--rito", default="")
    p = sub.add_parser("role")
    p.add_argument("--file", required=True)
    p.add_argument("--client", required=True)
    p.add_argument("--rito", default="")
    p = sub.add_parser("pairs")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    p = sub.add_parser("cards")
    p.add_argument("--case", required=True, help="a text file with the case, as a user would send it")
    p.add_argument("--compare", action="store_true", help="also the lead and the candidates with the three read off")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    p = sub.add_parser("notes")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    p = sub.add_parser("remedies")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    p = sub.add_parser("act")
    p.add_argument("--case", required=True, help="a text file with the case and its request, as a user would send it")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    p = sub.add_parser("line")
    p.add_argument("--case", required=True, help="a text file with the case, as a user would send it")
    p.add_argument("--compare", action="store_true", help="also the lead with every switch off")
    p.add_argument("--env", dest="env_after", default=None, help="an env file loaded first (never printed)")
    args = ap.parse_args(list(argv) or None)
    _setup(getattr(args, "env_after", None) or args.env)
    run = {"fetch": cmd_fetch, "same-unit": cmd_same_unit, "name-step": cmd_name_step, "frame": cmd_frame,
           "role": cmd_role, "line": cmd_line, "pairs": cmd_pairs, "cards": cmd_cards, "notes": cmd_notes,
           "act": cmd_act, "remedies": cmd_remedies}[args.cmd]
    try:
        return run(args)
    except Exception as exc:        # noqa: BLE001 -- the step could not run: said, the settings never printed
        emit({"error": f"{type(exc).__name__}: {str(exc)[:300]}", "cmd": args.cmd})
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
