"""79.19.40.59 (part 4, ARTICLES_IN_GROUPS, default off): the writer gets each main article with its companions.

Main articles (mains): the writer plan's outcome leads when WRITER_PLAN runs, else the client's line
(must_use.client_line) and the subordinate lines (secondary_argued.subordinate_labels), each once.

Companions of a main article, in this order, each article once across the answer:
  1. «nota» -- an applied note (DISTINCTION_NOTES) whose leads (its «lead», its branches' leads) hold the main article
     (else the first main article): the note's «fetch», then its other branches' leads;
  2. «citato insieme in N pronunce su M» -- the main article's co-cited anchors (state «co_cited_lines», the counts of
     the «interactive_co_cited_anchors» log): N / M at least COMPANION_MIN_SHARE, at most COMPANION_MAX per main
     article, the boilerplate and another area's main code out (vote_pool.drop_reason, the case's areas);
  3. «rimedio» -- with CLIENT_POSITION verified, the remedy row's articles for the client's position and stage
     (remedy_by_stage: its record when it ran, else the row computed the same way, the state read only), attached to
     the first main article.

The material (opinion_writer.write, material key «companion»): a companion no other road hands over goes in by a road
of its own -- read from the rows, the reserve or the graph, never left out by the total -- so the grade cap,
applicability_fit, evidence_removal, the decompose_records gate, single_shot_cap and general_part_gate cannot take it
out (each one it would have: «exempted_from», read from their traces). It still goes when the corpus holds no text
(«no_text») or its law is repealed or not in force («not_in_force»). Its block follows its main article, with the
heading and the reason (COMPANION_STATUS); the writer is told (RULE) to use one only where a fact calls for it -- no
check forces it. writer_context.trim cuts the companions first, the longest first, each down to its heading and first
comma (companion_reduced).

Logged «articles_in_groups» once per answer: {mains, per_main {main: [{article, from, share, exempted_from, handed,
cut_by}]}, seconds}. Every printed line a draft («bozza», docs/copy_review.md).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "ARTICLES_IN_GROUPS"
EVENT = "articles_in_groups"
KEY = "articles_in_groups"
MATERIAL = "companion"
OF = "companion_of"
WHY = "companion_why"
MIN_SHARE_SETTING = "COMPANION_MIN_SHARE"
MAX_SETTING = "COMPANION_MAX"
MIN_SHARE_DEFAULT = 0.15
MAX_DEFAULT = 6
FROM_NOTE, FROM_CO_CITED, FROM_REMEDY = "nota", "co_citato", "rimedio"
REASON_NOTE = "nota"                                                                               # «bozza»
REASON_CO_CITED = "citato insieme in {n} pronunce su {m}"                                         # «bozza»
REASON_REMEDY = "rimedio"                                                                          # «bozza»
COMPANION_STATUS = "articolo collegato a {main} ({reason})"                                         # «bozza»
RULE = ("\n\nAlcuni articoli sono indicati come «articolo collegato» a un articolo principale: usane uno solo dove un "
        "fatto del caso lo richiede, accanto al suo articolo principale; altrimenti non citarlo.")      # «bozza»
WHY_NO_MAIN = "nessun articolo principale: né linea né esito del piano"                            # «bozza» (log)
CUT_NO_TEXT, CUT_NOT_IN_FORCE, CUT_CONTEXT, CUT_REDUCED, CUT_TOTAL = (
    "no_text", "not_in_force", "context", "reduced", "total")
# the steps a companion is exempt from (the brief's names, as logged)
STEPS = ("grade_cap", "applicability_fit", "evidence_removal", "decompose_records_gate", "single_shot_cap",
         "general_part_gate")


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def min_share() -> float:
    """env COMPANION_MIN_SHARE, else MIN_SHARE_DEFAULT."""
    try:
        return float(os.getenv(MIN_SHARE_SETTING, str(MIN_SHARE_DEFAULT)))
    except ValueError:
        return MIN_SHARE_DEFAULT


def max_per_main() -> int:
    """env COMPANION_MAX (0: none), else MAX_DEFAULT."""
    try:
        return max(0, int(os.getenv(MAX_SETTING, str(MAX_DEFAULT))))
    except ValueError:
        return MAX_DEFAULT


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("article_groups: %s not logged", event, exc_info=True)


def _same(a: Any, b: Any) -> bool:
    from .secondary_argued import _same as same
    return same(a, b)


# --- the main articles ------------------------------------------------------------------------------------------------

def mains(state: Dict[str, Any], verified: Optional[Dict[str, Any]], plan: Optional[Dict[str, Any]] = None
          ) -> List[str]:
    """The plan's outcome leads when given, else the client's line and the subordinates; each once."""
    out: List[str] = []
    if isinstance(plan, dict) and plan.get("outcomes"):
        wanted = [str(o["lead"]) for o in plan["outcomes"] if o.get("lead")]
    else:
        from . import must_use, secondary_argued
        line = must_use.client_line(verified, state)[0]
        wanted = ([line] if line else []) + secondary_argued.subordinate_labels(state, verified)
    for x in wanted:
        if x and not any(_same(x, y) for y in out):
            out.append(x)
    return out


# --- the three sources ------------------------------------------------------------------------------------------------

def note_companions(state: Dict[str, Any], main_list: Sequence[str]) -> List[Dict[str, Any]]:
    """[{main, article, from, reason}] of the applied notes: «fetch», then the branches' leads but the one the main
    article is."""
    from . import distinction_notes as dn
    from .secondary_argued import applied_notes
    out: List[Dict[str, Any]] = []
    for note in applied_notes(state):
        branches = dn.branches_of(note)
        leads = [str(x) for x in note.get("lead") or []] + [str(b["lead"]) for b in branches]
        main = next((m for m in main_list if any(_same(m, x) for x in leads)), main_list[0] if main_list else "")
        if not main:
            continue
        for x in list(note.get("fetch") or []) + [b["lead"] for b in branches]:
            if not any(_same(x, m) for m in main_list):
                out.append({"main": main, "article": str(x), "from": FROM_NOTE, "reason": REASON_NOTE,
                            "note": str(note.get("id") or "")})
    return out


def _areas(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> Optional[set]:
    from . import vote_pool
    analysis = (verified or {}).get("analysis") if isinstance(verified, dict) else None
    areas = vote_pool.case_areas(analysis if isinstance(analysis, dict) else (state or {}).get("analysis"))
    return vote_pool.allowed_codes(areas, [])


def co_cited_companions(state: Dict[str, Any], verified: Optional[Dict[str, Any]], main_list: Sequence[str],
                        candidates: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """[{main, article, from, reason, share, n, m}] from the line logs' anchors: share at least min_share(), at most
    max_per_main() per main article, the boilerplate and another area out. 79.19.40.60 (part 4, COMPANION_BY_LIFT): the
    outcome leads' logs too, and a candidate kept only with its lift (companion_lift.judge) -- each candidate past the
    boilerplate and the area appended to candidates {main, article, share, base_share, lift, kept}."""
    from . import companion_lift, vote_pool
    from .interactive_flow import _parse_label
    allowed = _areas(state, verified)
    floor, cap = min_share(), max_per_main()
    by_lift = companion_lift.enabled()
    out: List[Dict[str, Any]] = []
    for log in companion_lift.logs(state):
        if not isinstance(log, dict):
            continue
        main = next((m for m in main_list if _same(m, log.get("lead"))), None)
        m = int(log.get("rulings") or 0)
        if main is None or m <= 0:
            continue
        taken = 0
        for item in log.get("anchors") or []:
            if taken >= cap:
                break
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            label, n = str(item[0]), int(item[1] or 0)
            share = round(n / m, 3)
            if share < floor or any(_same(label, x) for x in main_list):
                continue
            try:
                ref = tuple(_parse_label(label))
            except Exception:       # noqa: BLE001 -- an unreadable label is no companion
                continue
            if vote_pool.drop_reason(tuple(ref), allowed, ""):
                continue
            if by_lift:                 # 79.19.40.60 (part 4): the share against the article's share everywhere
                base = companion_lift.base_of(state, label, str(log.get("lead") or ""))
                lift, kept = companion_lift.judge(share, base)
                if candidates is not None:
                    candidates.append({"main": main, "article": label, "share": share, "base_share": base,
                                       "lift": lift, "kept": kept})
                if not kept:
                    continue
            out.append({"main": main, "article": label, "from": FROM_CO_CITED, "share": share, "n": n, "m": m,
                        "reason": REASON_CO_CITED.format(n=n, m=m)})
            taken += 1
    return out


def remedy_companions(state: Dict[str, Any], main_list: Sequence[str], case: str = "") -> List[Dict[str, Any]]:
    """[{main, article, from, reason}] of the remedy row for the client's position (CLIENT_POSITION verified)."""
    from . import client_position, remedy_by_stage
    got = client_position.role_side(state)
    if got is None or not (state.get(client_position.KEY) or {}).get("verified") or not main_list:
        return []
    rec = state.get(remedy_by_stage.KEY) if isinstance(state.get(remedy_by_stage.KEY), dict) else None
    if not rec or not rec.get("articles"):
        try:
            bp = ((state or {}).get("intake") or {}).get("blueprint") or {}
            rec = remedy_by_stage.compute(state, bp, (state or {}).get("posture") or {}, case)
        except Exception:           # noqa: BLE001 -- no row read: no remedy companion
            logger.debug("article_groups: the remedy row not read", exc_info=True)
            return []
    return [{"main": main_list[0], "article": str(x), "from": FROM_REMEDY, "reason": REASON_REMEDY}
            for x in (rec or {}).get("articles") or [] if str(x).strip()]


# --- the steps a companion is exempt from -----------------------------------------------------------------------------

def exempted(state: Dict[str, Any], label: str) -> List[str]:
    """The steps whose traces show they took this article out (they cannot, for a companion): its record capped or cut
    by the grade funnel, the fit's «no», evidence removal, the decompose gate, single shot, the general-part gate."""
    from . import distinction_notes as dn
    records = (state or {}).get("records") or {}
    rec = next((v for k, v in records.items() if isinstance(v, dict) and dn.identity(k) == dn.identity(label)), None)
    out: List[str] = []
    funnel = (state or {}).get("grade_funnel") or {}

    def listed(*names: str, where: Any = None) -> bool:
        where = funnel if where is None else where
        for n in names:
            got = (where or {}).get(n) if isinstance(where, dict) else None
            items = got if isinstance(got, (list, tuple)) else (list(got) if isinstance(got, dict) else [])
            if any(_same(label, x[0] if isinstance(x, (list, tuple)) else x) for x in items):
                return True
        return False
    dropped = str((rec or {}).get("dropped") or "")
    if listed("capped", "cut") or "cap" in dropped:
        out.append("grade_cap")
    verdicts = ((state or {}).get("applicability") or {}).get("verdicts") or {}
    v = next((x for k, x in verdicts.items() if _same(k, label)), None)
    if isinstance(v, dict) and str(v.get("fit") or "").lower() == "no":
        out.append("applicability_fit")
    if listed("removed", where=(state or {}).get("evidence_removal")) or "evidence" in dropped:
        out.append("evidence_removal")
    if listed("gated", "dropped", where=(state or {}).get("decompose_gate")) or "decompos" in dropped:
        out.append("decompose_records_gate")
    if listed("dropped", "cut", where=(state or {}).get("single_shot")) or "single" in dropped:
        out.append("single_shot_cap")
    if listed("general_part_out", where=state) or "general" in dropped:
        out.append("general_part_gate")
    return out


# --- the groups --------------------------------------------------------------------------------------------------------

def groups(state: Dict[str, Any], verified: Optional[Dict[str, Any]], plan: Optional[Dict[str, Any]] = None,
           case: str = "") -> Optional[Dict[str, Any]]:
    """{mains, companions [{main, article, from, reason, share?, exempted_from}]} -- each article once, never a main
    article; None with the switch off; no main article: both empty, «why» WHY_NO_MAIN."""
    if not enabled() or not isinstance(state, dict):
        return None
    t0 = time.time()
    main_list = mains(state, verified, plan)
    if not main_list:                       # logged all the same, with why
        return {"mains": [], "companions": [], "why": WHY_NO_MAIN, "seconds": round(time.time() - t0, 2)}
    picked: List[Dict[str, Any]] = []
    seen: List[Dict[str, Any]] = []         # 79.19.40.60 (part 4): the co-cited candidates with their lift
    for entry in (note_companions(state, main_list) + co_cited_companions(state, verified, main_list, seen)
                  + remedy_companions(state, main_list, case)):
        if any(_same(entry["article"], x["article"]) for x in picked):
            continue
        entry["exempted_from"] = exempted(state, entry["article"])
        picked.append(entry)
    from . import companion_lift
    out = {"mains": main_list, "companions": picked, "seconds": round(time.time() - t0, 2)}
    if companion_lift.enabled():
        out["candidates"] = seen
        out["lift_seconds"] = (state or {}).get("companion_lift_seconds") or {}
    return out


def into_material(given: Dict[str, Any], got: Optional[Dict[str, Any]], held_keys: Sequence[str]) -> Dict[str, Any]:
    """The material with «companion» (the labels no other road hands over), «companion_of» {label: main},
    «companion_why» {label: reason}; unchanged with none. A companion another road hands keeps that road («handed by»)."""
    if not got or not got.get("companions"):
        return given
    from . import distinction_notes as dn
    held = {dn.identity(x): k for k in held_keys for x in given.get(k) or []}
    new: List[str] = []
    of: Dict[str, str] = {}
    why: Dict[str, str] = {}
    for e in got["companions"]:
        road = held.get(dn.identity(e["article"]))
        if road:
            e["road"] = road
            continue
        new.append(e["article"])
        of[e["article"]] = e["main"]
        why[e["article"]] = e["reason"]
    if not new:
        return given
    return {**given, MATERIAL: new, OF: of, WHY: why}


def status(label: str, given: Dict[str, Any]) -> str:
    from . import corpus_laws
    main = (given.get(OF) or {}).get(label) or ""
    return COMPANION_STATUS.format(main=f"art. {corpus_laws.cited_label(main)}" if main else "",
                                   reason=(given.get(WHY) or {}).get(label) or "")


def gone(rows: Sequence[Dict[str, Any]], labels: Sequence[str], case: str) -> Dict[str, str]:
    """{label: why} of the companions whose row says the article is repealed or its law not in force."""
    from .interactive_flow import _key, _label, _parse_label, abrogated_labels, in_force_rows
    want = {tuple(_key(tuple(_parse_label(x)))) for x in labels}
    mine = [r for r in rows or [] if r.get("_article") and tuple(_key(r["_article"])) in want]
    out: Dict[str, str] = {}
    for x in abrogated_labels(mine):
        out[x] = CUT_NOT_IN_FORCE
    kept = {_label(_key(r["_article"])) for r in in_force_rows(mine, case)}
    for r in mine:
        lab = _label(_key(r["_article"]))
        if lab not in kept:
            out[lab] = CUT_NOT_IN_FORCE
    return {x: out[y] for x in labels for y in out if _same(x, y)}


def order_texts(texts: List[Dict[str, Any]], given: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Each companion's text right after its main article's (a main article not in the texts: the companion where it
    was)."""
    of = given.get(OF) or {}
    if not of:
        return texts
    comp = [t for t in texts if t.get("label") in of]
    rest = [t for t in texts if t.get("label") not in of]
    out: List[Dict[str, Any]] = []
    placed = set()
    for t in rest:
        out.append(t)
        for c in comp:
            if id(c) not in placed and _same(of[c["label"]], t.get("label")):
                out.append(c)
                placed.add(id(c))
    out += [c for c in comp if id(c) not in placed]
    return out


def reduced(text: str) -> str:
    """The text down to its first comma («1. Il creditore,» -- the heading stays in the block)."""
    head = text.split(",", 1)[0]
    return (head + ",") if "," in text else head


def log(state: Dict[str, Any], got: Optional[Dict[str, Any]], texts: Sequence[Dict[str, Any]],
        cut: Dict[str, str], context_cuts: Sequence[Dict[str, Any]]) -> None:
    """«articles_in_groups» once: per main article [{article, from, share, exempted_from, handed, cut_by}]."""
    if not got:
        return
    by_label = {t.get("label"): t for t in texts}
    trimmed = {c.get("article"): c.get("what") for c in context_cuts or []}
    per: Dict[str, List[Dict[str, Any]]] = {m: [] for m in got["mains"]}
    for e in got["companions"]:
        t = by_label.get(e["article"])
        cut_by = cut.get(e["article"]) or ""
        if not cut_by and t is not None and t.get("omitted"):
            cut_by = CUT_TOTAL if t["omitted"] == "total" else CUT_NO_TEXT if t["omitted"] == "no_text" else \
                CUT_CONTEXT
        if not cut_by and e["article"] in trimmed:
            cut_by = CUT_REDUCED if t is not None and t.get("text") else CUT_CONTEXT
        handed = bool(t is not None and t.get("text"))
        per.setdefault(e["main"], []).append({
            "article": e["article"], "from": e["from"], "share": e.get("share"), "exempted_from": e["exempted_from"],
            "handed": handed, "cut_by": cut_by, **({"road": e["road"]} if e.get("road") else {})})
    state[KEY] = {"mains": got["mains"], "per_main": per}
    extra: Dict[str, Any] = {}
    if "candidates" in got:                 # 79.19.40.60 (part 4, COMPANION_BY_LIFT)
        cands: Dict[str, List[Dict[str, Any]]] = {m: [] for m in got["mains"]}
        for c in got["candidates"]:
            cands.setdefault(c["main"], []).append({k: c[k] for k in ("article", "share", "base_share", "lift",
                                                                       "kept")})
        extra = {"candidates": cands, "lift_seconds": got.get("lift_seconds") or {}}
    _vlog(EVENT, {"mains": got["mains"], "per_main": per, **({"why": got["why"]} if got.get("why") else {}),
                  "seconds": got.get("seconds", 0.0), **extra})
