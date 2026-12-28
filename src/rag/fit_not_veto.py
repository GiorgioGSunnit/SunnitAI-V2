"""79.19.40.68 (A, FIT_NOT_VETO, default off): the fit verdict informs, it does not remove.

An article is «admitted» (admitted) when the grader gave it 3, or gave it 2 and its rank -- the value the article trace
records as «rank» (ranks: its place in state «retrieved», else its «retrieval_top» rank) -- is within the first
FIT_NOT_VETO_GRADE2_TOP_N (default 30; 0: grade 3 only). Its record must be live (not dropped).

With the switch on, for an admitted article, the fit's verdict (a «no» verified or not, «dipende», none, rejected):

  the line step (admit_line, after line_candidates in line_step.analyse) -- a candidate's «fit_no» / «fit_said_no»
    cleared (check_roles then lets it take any role; the fallbacks and the fixed charge read the same marks); its norm's
    «fit_no_verified» cleared and «fit_not_veto» set (line_step.said_no reads it: the line check, the defence list and
    left_out no longer see a «no»). An admitted article the fit kept out of the candidates (line_step.left_out: «giudizio
    «no» verificato» / «non verificato», which covers the «no» the ordered list holds back) and that no other rule keeps
    out (left_out read again with the «no» lifted: only the room) is a candidate after today's ones, in grade then rank
    order, while today's room (max_candidates; APPROVED_SLOTS with LINE_FROM_APPROVED) holds; one that does not fit is
    in left_out with BEYOND_WHY. Today's candidates keep their order and their texts; the cap is not raised. The fit's
    note (fit_note) still shows the verdict. Traced «fit_not_veto» in the line step's trace.
  the writer's material (opinion_writer.material, fit_feed.writer_material) -- SecondJudge.rejects never takes it out
    (FIT_WITHHOLD on: kept, noted as a «no» given); a grade-2 record no road hands over is handed over whatever the
    NO_ROAD_TOP_N cut (material «fit_not_veto_given»); the limiting road does not refuse it on a verified «no»; with
    WRITER_APPROVED on, one the fit did not approve is handed over under material «admitted» (outside the approved cap,
    never in the must-address list). Its status line carries «giudizio di applicabilità: …» (status_suffix).

An article that is not admitted: as today. Off: nothing read, nothing marked.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLAG = "FIT_NOT_VETO"
# 79.19.40.74 (2, FIT_SI_ADMITS, default off; read only with FIT_NOT_VETO on): a grade-2 record the fit gave a verified
# «sì» is admitted whatever its rank (why WHY_SI) -- so the writer's material takes it as any admitted article, and,
# with LINE_RANKED, line_choice.ranked_lines offers it as a line after the grade-3 ones, within the four (r0138 k3/k4:
# art. 2041 c.c., graded 2 at rank 143, fit «sì» from both judges, offered in k3 and not in k4). A verified «sì»: the
# second judge's verdict (state «applicability» «verdicts») «si» with state «verified», else the fit's judgment
# («judgments») «si» and verified. Off: as .73.
SI_FLAG = "FIT_SI_ADMITS"
TOP_SETTING, TOP_DEFAULT = "FIT_NOT_VETO_GRADE2_TOP_N", 30
KEY = "fit_not_veto"                    # state: the answer's admitted articles (material time); the line step's trace
INPUT_KEY = "fit_not_veto"              # the line step's input: {label: {grade, rank, why}}
LEFT_KEY = "_fit_not_veto_left"         # the line step's input: {label: why} for line_step.left_out
NORM_MARK = "fit_not_veto"              # a norm or a candidate whose «no» is lifted
MATERIAL_GIVEN = "fit_not_veto_given"   # material: grade-2 records handed over past the NO_ROAD_TOP_N cut
MATERIAL_ADMITTED = "admitted"          # material (WRITER_APPROVED on): admitted, not approved
FIT_WHYS = ("giudizio «no» verificato", "giudizio «no» non verificato")      # line_step.left_out's fit reasons
ROOM_WHYS = ("oltre i posti dei candidati", "oltre gli altri elencati (max_others)")
ROAD = "ammesso: il giudizio di applicabilità non lo esclude"                        # «bozza» (the line step's road)
BEYOND_WHY = "ammesso (FIT_NOT_VETO), oltre i posti dei candidati (max_candidates)"   # «bozza» (trace)
WHY_GRADE3 = "grado 3"                                                               # «bozza» (trace)
WHY_GRADE2 = "grado 2, rango {rank}"                                                 # «bozza» (trace)
WHY_SI = "grado 2, giudizio di applicabilità «sì» verificato"                       # «bozza» (trace)
FIT_LINE = "giudizio di applicabilità: {word}"                                       # «bozza»
FIT_SI = "sì"                                                                    # «bozza»
FIT_NO = "no"                                                                    # «bozza»
FIT_DIPENDE = "dipende"                                                          # «bozza»
FIT_NONE = "non giudicato"                                                       # «bozza»
FIT_UNVERIFIED = " (non verificato)"                                                 # «bozza»
FIT_SHOWN = "giudizio di applicabilità"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def si_admits() -> bool:
    """79.19.40.74 (2): FIT_SI_ADMITS, read only with FIT_NOT_VETO on."""
    from . import feature_flags
    return enabled() and feature_flags.enabled(SI_FLAG, False)


def verified_si(state: Dict[str, Any], label: Any) -> bool:
    """79.19.40.74 (2): the fit gave the article a verified «sì» (the second judge's verdict, else the judgment)."""
    fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
    try:
        k = _key(label)
    except Exception:           # noqa: BLE001
        return False
    for lab, v in ((fit or {}).get("verdicts") or {}).items():
        try:
            same = isinstance(v, dict) and _key(lab) == k
        except Exception:       # noqa: BLE001
            same = False
        if same:
            return str(v.get("fit") or "") in ("si", "sì") and v.get("state") == "verified"
    for j in (fit or {}).get("judgments") or []:
        try:
            same = isinstance(j, dict) and _key(j.get("article")) == k
        except Exception:       # noqa: BLE001
            same = False
        if same and str(j.get("fit") or "") in ("si", "sì") and (
                j.get("state") == "verified" if j.get("state") else bool(j.get("verified"))):
            return True             # as analysis_step.fit_no_verified: the state when it has one, a weak «sì» none
    return False


def top_n() -> int:
    """FIT_NOT_VETO_GRADE2_TOP_N (default 30): a grade-2 article admitted within this rank; 0 grade 3 only."""
    raw = os.getenv(TOP_SETTING)
    if raw is None or not str(raw).strip():
        return TOP_DEFAULT
    try:
        v = int(str(raw).strip())
    except ValueError:
        logger.warning("fit_not_veto: %s=%r is not an integer: %s", TOP_SETTING, raw, TOP_DEFAULT)
        return TOP_DEFAULT
    return v if v >= 0 else TOP_DEFAULT


def _key(label: Any):
    from .opinion_writer import _key as key_
    return key_(str(label or ""))


def _norm(label: Any) -> str:
    return " ".join(str(label or "").split())


def ranks(state: Dict[str, Any]) -> Dict[str, Any]:
    """{label: rank} as article_trace.record computes it: the 1-based place in state «retrieved», else the
    «retrieval_top» entry's rank."""
    from .article_trace import labels_of
    out = {label: i for i, label in enumerate(labels_of((state or {}).get("retrieved") or []), 1)}
    for t in (state or {}).get("retrieval_top") or []:
        if isinstance(t, dict) and _norm(t.get("article")):
            out.setdefault(_norm(t["article"]), t.get("rank"))
    return out


def _grade(rec: Any) -> Optional[int]:
    try:
        return int(rec.get("grade")) if isinstance(rec, dict) and rec.get("grade") is not None else None
    except (TypeError, ValueError):
        return None


def admitted(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{record label: {grade, rank, why}} of the live records admitted; {} with the switch off."""
    if not enabled():
        return {}
    n = top_n()
    si = si_admits()
    rank = ranks(state)
    by_key = {}
    for label, r in rank.items():
        try:
            by_key.setdefault(_key(label), r)
        except Exception:       # noqa: BLE001 -- an unparseable label: no rank
            continue
    out: Dict[str, Dict[str, Any]] = {}
    for label, rec in ((state or {}).get("records") or {}).items():
        if not isinstance(rec, dict) or rec.get("dropped"):
            continue
        g = _grade(rec)
        try:
            r = rank.get(_norm(label), by_key.get(_key(label)))
        except Exception:       # noqa: BLE001
            r = rank.get(_norm(label))
        if g == 3:
            out[str(label)] = {"grade": 3, "rank": r, "why": WHY_GRADE3}
        elif g == 2 and n > 0 and isinstance(r, int) and r <= n:
            out[str(label)] = {"grade": 2, "rank": r, "why": WHY_GRADE2.format(rank=r)}
        elif g == 2 and si and verified_si(state, label):       # 79.19.40.74 (2, FIT_SI_ADMITS): whatever its rank
            out[str(label)] = {"grade": 2, "rank": r, "why": WHY_SI, "fit_si": True}
    return out


def admitted_keys(state: Dict[str, Any]) -> set:
    out = set()
    for label in admitted(state):
        try:
            out.add(_key(label))
        except Exception:       # noqa: BLE001
            continue
    return out


def store(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The answer's admitted articles kept in state[KEY]["admitted"] (the trace's fate, the record); {} off."""
    got = admitted(state)
    if enabled():
        state[KEY] = {**(state.get(KEY) if isinstance(state.get(KEY), dict) else {}), "admitted": got}
    return got


def verdict_word(state: Dict[str, Any], label: str) -> str:
    """«sì» | «no» | «dipende» | «non giudicato», «(non verificato)» after a verdict not verified -- the fit's verdict
    on the article as the writer's second judge keeps it (state «applicability» «verdicts»)."""
    verdicts = (((state or {}).get("applicability") or {}).get("verdicts") or {})
    try:
        k = _key(label)
        v = next((x for lab, x in verdicts.items() if isinstance(x, dict) and _key(lab) == k), None)
    except Exception:           # noqa: BLE001
        v = None
    fit = str((v or {}).get("fit") or "")
    word = {"si": FIT_SI, "sì": FIT_SI, "no": FIT_NO, "dipende": FIT_DIPENDE}.get(fit)
    if not word:
        return FIT_NONE
    return word + ("" if (v or {}).get("state") == "verified" else FIT_UNVERIFIED)


def status_suffix(state: Dict[str, Any], label: str, status: str) -> str:
    """The status line with «; giudizio di applicabilità: …» after it -- unchanged when it already says it."""
    if FIT_SHOWN in (status or ""):
        return status
    line = FIT_LINE.format(word=verdict_word(state, label))
    return f"{status}; {line}" if status else line


def fate(state: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The article trace's fate entry of an admitted article (state[KEY]["admitted"]), None otherwise."""
    got = ((state or {}).get(KEY) or {}).get("admitted") if isinstance((state or {}).get(KEY), dict) else None
    if not got:
        return None
    entry = got.get(label) or next((v for k, v in got.items() if _norm(k) == _norm(label)), None)
    if not entry:
        return None
    return {"stage": "admitted", "what": "fit_not_veto", "why": entry["why"]}


# --- the line step ----------------------------------------------------------------------------------------------------

def line_input(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """analysis_step.inputs' «fit_not_veto»: the admitted articles, by record label."""
    return admitted(state)


def admit_line(inp: Dict[str, Any], cands: List[Dict[str, Any]], others: List[Dict[str, Any]]
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """The line step's candidates with the admitted articles' «no» lifted (the module's docstring)."""
    from . import line_step as L
    adm = inp.get(INPUT_KEY) or {}
    if not adm:
        return cands, others, {}
    info: Dict[Any, Dict[str, Any]] = {}
    for label, v in adm.items():
        try:
            info[_key(label)] = v
        except Exception:       # noqa: BLE001
            continue

    def of(label: Any) -> Optional[Dict[str, Any]]:
        try:
            return info.get(_key(label))
        except Exception:       # noqa: BLE001
            return None
    labels, by_label, grades, places, order = L._book(inp)
    lifted = []
    for c in cands:
        if of(c.get("article")) and (c.get("fit_no") or c.get("fit_said_no")):
            c.update(fit_no=False, fit_said_no=False)
            c[NORM_MARK] = True
            lifted.append(c["article"])
    before = L.left_out(inp, cands, others)
    pending = [x for x, why in before.items() if why in FIT_WHYS and of(x)]
    # every admitted norm: no «no» for the rules after the candidates -- a copy in the input (a civil step's input
    # shares the norms: never changed under it)
    inp["norms"] = [dict(n, fit_no_verified=False, **{NORM_MARK: True}) if isinstance(n, dict) and of(n.get("article"))
                    else n for n in inp.get("norms") or []]
    labels, by_label, grades, places, order = L._book(inp)
    after = L.left_out(inp, cands, others)
    eligible = [x for x in pending if after.get(x) in ROOM_WHYS]
    kept_out = {x: after.get(x) or "" for x in pending if after.get(x) not in ROOM_WHYS}
    eligible.sort(key=lambda x: (-(grades.get(x) or 0),
                                 of(x).get("rank") if isinstance(of(x).get("rank"), int) else 10 ** 6,
                                 order.get(x, 10 ** 6)))
    cfg = L.config()
    cap = L.APPROVED_SLOTS if L.from_approved() else int(cfg.get("max_candidates") or 6)
    used = len(L.grouped(cands, inp)) if L.list_order() else len(cands)
    added, beyond = [], []
    for x in eligible:
        if used < cap:
            c = L._candidate(by_label[x], f"C{len(cands) + 1}", str((cfg.get("roads") or {}).get("fit_not_veto")
                                                                    or ROAD), grades.get(x), inp)
            c.update(fit_no=False, fit_said_no=False)
            c[NORM_MARK] = True
            cands.append(c)
            added.append(x)
            used += 1
        else:
            beyond.append(x)
    inp[LEFT_KEY] = {x: BEYOND_WHY for x in beyond}
    trace = {"admitted": [{"article": x, **{k: v for k, v in (of(x) or {}).items()}} for x in labels if of(x)],
             "lifted": lifted, "added": added, "beyond": beyond, "kept_out": kept_out, "cap": cap}
    try:
        from .verbose_logger import vlog
        vlog("line_fit_not_veto", {k: trace[k] for k in ("lifted", "added", "beyond", "kept_out", "cap")})
    except Exception:           # noqa: BLE001
        logger.debug("fit_not_veto: not logged", exc_info=True)
    return cands, others, trace
