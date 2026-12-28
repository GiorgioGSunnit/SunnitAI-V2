"""79.19.40.72 (3, CHOSEN_SUPPORT, default off; needs LINE_CHOICE): the chosen line arrives with full support.

When the lawyer chooses a line (line_choice.apply), each chosen article:

  Record (rebuild): its element record rebuilt over the whole article text -- every comma (rule_quote.row_commi on the
    cleaned text), each comma's requisites as the records split them (rule_quote.civil_split; a comma with none, the
    comma itself as one element), fragments left out as issue_records leaves them (rule_quote.fragment_why), at most
    issue_records.REQUISITES_PER_ARTICLE. An offence (rule_quote.offence: the code's book of crimes) keeps its own
    decomposition: the first comma's elements are the offence, its other commi are circumstances and penalties, not
    requirements. The new requisites are numbered after the records' own (R<n>), then linked to the case's sentences
    by issue_records.link -- one bounded call per article (issue_records.LINK_SECONDS), the call the records' link
    makes -- and settled. A rebuild that gives the requirements the record already has costs no call
    («unchanged»). With no row, or a failed link, the record stays as it was (said in the log).
  Anchors (anchors): the first ANCHORS_MAX articles the rulings cite with it (interactive_flow.line_anchors'
    state["co_cited_lines"], round 1's state["co_cited_anchors"]; in their order, by the number of rulings), skipping
    the procedure codes (c.p.c., c.p.p., c.p.a.: cited with every ruling) and the chosen articles themselves. They reach
    the writer on the consultation shelf whatever their grade or fit verdict (into_material: «depends_on»; their row
    from the rows, the reserve, else the graph), marked as provisions the chosen article depends on (DEPENDS_STATUS),
    never cut by the material's total.
  Writer (RULE): for each requirement of a chosen article, the case fact that meets it quoted, or said missing; no
    conclusion on a requirement without one of the two. The plan's facts for a chosen article are its rebuilt record's
    requisites, each with its linked sentence (plan_facts).

Logged «chosen_support» (line_choice's «applied» carries the per-article entries: {article, how «rebuilt» /
«unchanged» / «offence» / «no_row» / «no_element» / «link_failed», before, after, calls, seconds}) and the anchors in
the writer's material log (writer «depends_on»). Off: nothing read, nothing changed, no call.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "CHOSEN_SUPPORT"
EVENT = "chosen_support"
KEY = "chosen_support"                  # state: the rebuild's entries and the anchors
ANCHORS_MAX = 3
DEPENDS_KEY = "depends_on"              # the writer's material key
DEPENDS_OF_KEY = "depends_on_of"        # {anchor: {lead, rulings}}
TOPIC = "linea scelta dall'avvocato: {label}"                                                     # «bozza» (log)
KEPT = "linea scelta dall'avvocato, testo intero"                                                  # «bozza» (log)
DEPENDS_STATUS = "disposizione da cui dipende l'art. {lead} (citata con esso in {n} sentenze)"     # «bozza»
DEPENDS_STATUS_BARE = "disposizione da cui dipende l'art. {lead}"                                  # «bozza»
RULE = ("\n\nREQUISITI DELLA LINEA SCELTA. Per ciascun requisito di un articolo della linea scelta dall'avvocato "  # «bozza»
        "indica il fatto del caso che lo soddisfa, citandolo tra virgolette come il caso lo scrive, oppure di' che "
        "manca. Non trarre conclusioni su un requisito senza l'uno o l'altro. Le disposizioni indicate come quelle da "
        "cui dipende l'articolo scelto stanno tra gli articoli di consultazione: usale se limitano o condizionano la "
        "linea.")
HOW_REBUILT, HOW_UNCHANGED, HOW_OFFENCE = "rebuilt", "unchanged", "offence"
HOW_NO_ROW, HOW_NO_ELEMENT, HOW_LINK_FAILED = "no_row", "no_element", "link_failed"
_PROCEDURE_CODE_RE = re.compile(r"\sc\.\s?p\.\s?[cpa]\.$")


def enabled() -> bool:
    from . import feature_flags, line_choice
    return line_choice.enabled() and feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("chosen_support: not logged", exc_info=True)


# --- the record over the whole text ------------------------------------------------------------------------------

def whole_requisites(label: str, row: Dict[str, Any], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The article's requisites over every comma (see the module's doc); an offence's as issue_records reads them."""
    from . import issue_records, rule_quote
    from .interactive_flow import DA_PROVARE, _parse_label, facts_status
    ref = tuple(row.get("_article") or _parse_label(label))
    if rule_quote.offence(ref):
        return issue_records._requisites(row, analysis)
    sec = row.get("s") or {}
    clean = {**row, "s": {**sec, "plain_text": rule_quote.clean_text(sec.get("plain_text"))}} \
        if sec.get("plain_text") else row
    out: List[Dict[str, Any]] = []
    for k, text in rule_quote.row_commi(clean):
        flat = " ".join(str(text or "").split())
        if not flat:
            continue
        reqs = rule_quote.civil_split(flat) or rule_quote.civil_split(flat, single=True)
        items = reqs if reqs else [flat[:300]]
        for t in items:
            if not t or len(out) >= issue_records.REQUISITES_PER_ARTICLE:
                continue
            if reqs and rule_quote.fragment_why(t):
                continue
            status = facts_status(t, analysis) if reqs else DA_PROVARE
            alternatives = rule_quote.branches(t) if reqs else []
            out.append({"id": "", "comma": k, "text": t, "kind": "requisito" if reqs else "comma",
                        "facts_status": status, "status": status, "why": "", "supporting": [], "contradicting": [],
                        "missing": "", "question": "", **({"branches": alternatives} if alternatives else {})})
    return out


def _texts(reqs: Sequence[Dict[str, Any]]) -> List[str]:
    return [" ".join(str(r.get("text") or "").split()) for r in reqs or [] if isinstance(r, dict)]


def _renumber(records: Dict[str, Any], label: str, reqs: List[Dict[str, Any]]) -> None:
    n = max([int(m.group(1)) for x, r in records.items() if x != label and isinstance(r, dict)
             for q in r.get("requisites") or [] for m in [re.match(r"R(\d+)$", str(q.get("id") or ""))] if m] or [0])
    for q in reqs:
        n += 1
        q["id"] = f"R{n}"


def rebuild(state: Dict[str, Any], label: str, row: Optional[Dict[str, Any]],
            link: Optional[Callable] = None) -> Dict[str, Any]:
    """The record of a chosen article rebuilt over its whole text and linked (one call); its entry for the log."""
    from . import issue_records
    from .interactive_flow import _restored_analysis, case_sentences
    t0 = time.time()
    records = state.setdefault("records", {})
    rec = records.get(label)
    entry: Dict[str, Any] = {"article": label, "calls": 0}
    before = _texts((rec or {}).get("requisites"))
    entry["before"] = len(before)
    if row is None:
        entry.update(how=HOW_NO_ROW, after=len(before), seconds=0.0)
        return entry
    try:
        reqs = whole_requisites(label, row, _restored_analysis(state.get("analysis") or {}))
    except Exception as exc:        # noqa: BLE001 -- the record as it was
        entry.update(how=HOW_NO_ELEMENT, after=len(before), why=type(exc).__name__, seconds=0.0)
        return entry
    from . import rule_quote
    from .interactive_flow import _parse_label
    if rule_quote.offence(tuple(row.get("_article") or _parse_label(label))) and before:
        entry.update(how=HOW_OFFENCE, after=len(before), seconds=round(time.time() - t0, 2))
        return entry
    if not reqs:
        entry.update(how=HOW_NO_ELEMENT, after=len(before), seconds=round(time.time() - t0, 2))
        return entry
    if _texts(reqs) == before:
        entry.update(how=HOW_UNCHANGED, after=len(before), seconds=round(time.time() - t0, 2))
        return entry
    new = dict(rec) if isinstance(rec, dict) else {
        "article": label, "rubrica": "", "topic": "", "grade": None, "issue": "", "kept": [], "dropped": None,
        "linked": "", "answer": {}}
    _renumber(records, label, reqs)
    new.update(requisites=reqs, linked="", kept=list(dict.fromkeys(list(new.get("kept") or []) + [KEPT])))
    sents = state.get("sentences") or case_sentences(state)
    work = {label: new}
    try:
        got = (link or issue_records.link)(work, [{"title": TOPIC.format(label=label)}], [[label]], sents,
                                          seconds=issue_records.LINK_SECONDS)
        entry["calls"] = 1
        err = next((e.get("error") for e in (got or {}).get("topics") or [] if e.get("error")), "")
    except Exception as exc:        # noqa: BLE001 -- the link failing: the record as it was
        err = type(exc).__name__
        entry["calls"] = 1
    if err:
        entry.update(how=HOW_LINK_FAILED, after=len(before), why=str(err)[:200], seconds=round(time.time() - t0, 2))
        return entry
    by_id = {x["id"]: x for x in sents if isinstance(x, dict) and x.get("id")}
    for q in list(new.get("requisites") or []) + list(new.get("procedibilita") or []):
        issue_records.settle(q, by_id)
    new["verdict"] = issue_records.verdict(new)
    records[label] = issue_records.jsonable({label: new})[label]
    entry.update(how=HOW_REBUILT, after=len(reqs), seconds=round(time.time() - t0, 2),
                 met=sum(1 for q in reqs if str(q.get("status") or "") == "provato"))
    return entry


def rebuild_all(state: Dict[str, Any], ctx: Dict[str, Any], arts: Sequence[str], rows: Sequence[Dict[str, Any]],
                fetch=None, link: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """Each chosen article's rebuild (rebuild), in the lawyer's order; logged «chosen_support»."""
    from . import interactive_flow as flow, line_choice
    have = {flow._key(r["_article"]): r for r in list(rows or []) + list(ctx.get("all_rows") or [])
            if isinstance(r, dict) and r.get("_article")}
    out = []
    for art in arts:
        row = have.get(flow._key(flow._parse_label(art)))
        if row is None:
            row = line_choice._in_corpus(state, ctx, art, fetch)
        out.append(rebuild(state, art, row, link))
    state[KEY] = {"rebuilt": out}
    _log({"step": "records", "entries": out})
    return out


def plan_facts(state: Dict[str, Any], label: str) -> Optional[List[Dict[str, str]]]:
    """The plan's facts for a chosen article from its record -- each requisite, «accertato» with its first supporting
    sentence when the record settles it «provato», else «non indicato»; None when the switch is off or no record."""
    if not enabled():
        return None
    from .writer_plan import MET, NOT_STATED, _same
    rec = next((r for k, r in (state.get("records") or {}).items() if _same(k, label) and isinstance(r, dict)), None)
    if not rec or not rec.get("requisites"):
        return None
    out = []
    for q in rec["requisites"]:
        if not isinstance(q, dict):
            continue
        sup = [str(x) for x in q.get("supporting") or [] if str(x)]
        met = str(q.get("status") or "") == "provato" and bool(sup)
        out.append({"fact": " ".join(str(q.get("text") or "").split())[:200], "state": MET if met else NOT_STATED,
                    "sentence": sup[0] if met else ""})
    return out


# --- the anchors the chosen article depends on ---------------------------------------------------------------------

def procedure_code(label: Any) -> bool:
    return bool(_PROCEDURE_CODE_RE.search(str(label or "").strip()))


def anchors(state: Dict[str, Any], arts: Sequence[str]) -> List[Dict[str, Any]]:
    """[{article, lead, rulings}] -- each chosen article's first ANCHORS_MAX co-cited anchors (the procedure codes and
    the chosen articles skipped), each anchor once."""
    from .analysis_step import same_article
    logs = [x for x in (state.get("co_cited_lines") or []) if isinstance(x, dict)]
    first = state.get("co_cited_anchors")
    if isinstance(first, dict) and first.get("lead"):
        logs.append(first)
    out: List[Dict[str, Any]] = []
    for art in arts:
        log = next((x for x in logs if same_article(x.get("lead"), art)), None)
        if not log:
            continue
        taken = 0
        for item in log.get("anchors") or []:
            if taken >= ANCHORS_MAX:
                break
            label, n = (item[0], item[1]) if isinstance(item, (list, tuple)) and len(item) >= 2 else (item, None)
            label = str(label or "")
            if not label or procedure_code(label) or any(same_article(label, a) for a in arts):
                continue
            taken += 1
            if any(same_article(label, x["article"]) for x in out):
                continue
            out.append({"article": label, "lead": str(art), "rulings": n if isinstance(n, int) else None})
    return out


def into_material(given: Dict[str, Any], state: Dict[str, Any], held_keys: Sequence[str]) -> Dict[str, Any]:
    """The anchors under «depends_on», each with its lead and count under «depends_on_of» -- an anchor the material
    already holds stays where it is and gets the mark too; given unchanged with the switch off or no choice."""
    from . import line_choice
    if not enabled():
        return given
    arts = line_choice.chosen(state).get("articles") or []
    found = anchors(state, arts) if arts else []
    if not found:
        return given
    from . import distinction_notes as dn
    held = {dn.identity(x) for k in held_keys for x in (given.get(k) or [])
            if isinstance(given.get(k), (list, tuple))}
    new = [x["article"] for x in found if dn.identity(x["article"]) not in held]
    of = {x["article"]: {"lead": x["lead"], "rulings": x["rulings"]} for x in found}
    rec = state.setdefault(KEY, {})
    rec["anchors"] = found
    _log({"step": "anchors", "anchors": found, "new_in_material": new})
    return {**given, DEPENDS_KEY: new, DEPENDS_OF_KEY: of}


def mark(label: str, given: Dict[str, Any]) -> str:
    """The status of an anchor («disposizione da cui dipende l'art. …»), "" for any other article."""
    from .analysis_step import same_article
    for x, v in (given.get(DEPENDS_OF_KEY) or {}).items():
        if same_article(x, label):
            from . import corpus_laws
            lead = corpus_laws.cited_label(v.get("lead") or "")
            return DEPENDS_STATUS.format(lead=lead, n=v["rulings"]) if isinstance(v.get("rulings"), int) \
                else DEPENDS_STATUS_BARE.format(lead=lead)
    return ""


def rule(state: Dict[str, Any]) -> str:
    from . import client_stance, line_choice
    if not (enabled() and line_choice.chosen(state)):
        return ""
    return RULE + client_stance.requirement_rule(state)     # 79.19.40.74 (5, CLIENT_STANCE): "" off
