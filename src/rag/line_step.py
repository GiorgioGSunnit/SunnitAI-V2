"""v79.19.36 (Flav, 3 Dec): the line decision, rebuilt -- the analysis step as one short call over at most six ordered
candidates (flag LINE_STEP, default on; off: 79.19.35.1's step, analysis_step.analyse). Data: data/line_step.json.

A. Candidates (line_candidates), after the records, ordered, at most «max_candidates» (6): (1) the settled charge
   (posture.choose_charge's, the input's «settled_charge»; the civil part's: its pretesa's claim article); (2) the
   istituto / pretesa claim article (analysis_step.institution_claim: «articles»); (3) the matter map's articles
   (matter_floor: data/matter_floor.json) for the matters the case's words name, each matter's by its rulings, at most
   «max_matter_floor» (2) of them; (4) the
   frame's contract-type article (opinion_writer.contract_type); (5) the grade-3 records by the reranker's place
   (opinion_writer.no_road_order's key: rerank, then the fused rank, then the records' order), to fill. Each a fitted
   norm of the input -- never a remedy / general-part one (analysis_step.never_line), never one the fit verifiably said
   «no» to -- once: {"id" C1.., "article", "rubrica", "text" (the record's, cut at «max_text_chars»), "grade", "road"}.
   The other grade-3 records (at most «max_others») are listed by id (R1..) and rubrica only. Logged «line_candidates».
   v79.19.36 (hole 1, Flav): the others are every record graded 2 or 3 the fit did not refuse (never a remedy /
   general-part one, as the candidates), grade 3 first, each grade by the reranker's place -- the .35 dry run lost three
   grade-2 key leads (2103, 699 c.p., 484) for want of a road.
B. The step (analyse): one call -- the facts (S-ids), the quesiti, the candidates -- answered with a JSON array only,
   [{id, ruolo: linea | subordinata | esclusa, perché}], max_tokens «max_tokens» (300). parse_roles reads it strictly
   (the whole reply one array, a ```json fence the only wrapping allowed; every item an object with a string id, a
   ruolo of the three and a string perché); checked: an id neither a candidate's nor a listed record's is dropped
   (line_step_bad_id), a listed record is «altro» (line_step_altro), exactly one «linea» must remain -- else the reply
   is malformed. One retry with the same input (the reserve's time left); then candidate 1 leads (stato FALLBACK_STATO,
   «regola» FALLBACK_RULE, tesi analysis_step.FALLBACK_TESI on its rubrica). The prompt's ordering rule: a line founded
   on a right already acquired ranks before one that asks the court to constitute a right.
   v79.19.36 (the replay of 3 Dec): roles for the C candidates only -- an R id only to name one as «linea» or
   «subordinata» (an R «esclusa» ignored, line_step_ignored); a cut-off reply -- its array never closed -- read up to its
   last complete item (parse_reply, line_step_truncated), still exactly one «linea»; every «subordinata» kept in the
   reply's order (the analysis' SUBORDINATES, «linea_subordinata» the first). max_tokens stays 300.
   v79.19.36 (row 152 in this step): an id written as an article («640 c.p.», «A640cp», an element or period id of it)
   is read as its candidate's or listed record's id (line_step_id_read), never dropped; a failed step's lead is the
   charge's candidate (the settled charge's road, else the article the text names), else candidate 1
   (fallback_candidate) -- as analysis_step.settled_line / charge_form_line.
   Downstream as before: the result has analysis_step.analyse's keys (status, error, analysis, counters, prompt_hash,
   seconds, calls, reasons, rejected) and «line_step» {candidates, others, roles, lead, subordinate, fallback,
   tokens_out}; the analysis has finish's keys -- the lines (stato analysis_step.VERIFIED, tesi the model's perché), the
   remedies, the side -- its «elementi» the lines' elements with the records' own verdicts (record_elements: «provato»,
   «contestato» or «da_provare», origine «record»); the view's general-part section and the rulings check unchanged.
C. Budget: the step's «reserve_s» (25 s) reserved before retrieval runs -- the call and the retry within it, whatever
   round 1 took; the retrieval's budget is «answer_target_s» less it (reserve_log, logged «step_reserve» at round 1's
   start by interactive_flow.analyse_case).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _flag_enabled

FLAG = "LINE_STEP"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "line_step.json")
LINEA, SUBORDINATA, ESCLUSA = "linea", "subordinata", "esclusa"
RUOLI = (LINEA, SUBORDINATA, ESCLUSA)
FALLBACK_STATO = "candidato_1"              # the call failed twice: candidate 1 leads
FALLBACK_RULE = "line_step_fallback"
RECORD_ORIGIN = "record"                    # an element's verdict read from its record
COUNTERS = ("line_step_candidates", "line_step_others", "line_step_bad_id", "line_step_altro", "line_step_retried",
            "line_step_fallback", "line_step_tokens_out",
            "line_step_id_read",             # v79.19.36 (row 152): an id written as an article, read as its candidate's
            "line_step_truncated",           # a cut-off reply read up to its last complete item
            "line_step_ignored")             # an R id given «esclusa» (the R ids name a line only)
_CONFIG: Dict[str, Any] = {}
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def enabled() -> bool:
    return _flag_enabled(FLAG, default=True)


def config() -> Dict[str, Any]:
    if not _CONFIG:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _CONFIG.update(json.load(fh))
    return _CONFIG


def reserve_s() -> float:
    return float(config().get("reserve_s") or 25)


def reserve_log() -> Dict[str, Any]:
    """C: {"reserve_s", "answer_target_s", "retrieval_budget_s"} -- the step's seconds reserved before retrieval runs."""
    target = float(config().get("answer_target_s") or 240)
    return {"reserve_s": reserve_s(), "answer_target_s": target, "retrieval_budget_s": round(target - reserve_s(), 1)}


def prompt_system() -> str:
    return "\n".join(config()["prompt_system"])


def prompt_hash() -> str:
    return hashlib.sha256(prompt_system().encode("utf-8")).hexdigest()[:12]


def request_kwargs() -> Dict[str, Any]:
    """The fit's kwargs (temperature 0, thinking off) with this step's reply budget."""
    from . import applicability
    out = dict(applicability.request_kwargs())
    out["max_tokens"] = int(config().get("max_tokens") or 300)
    return out


def _A():
    from . import analysis_step
    return analysis_step


def _log(event: str, data: Dict[str, Any]) -> None:
    _A()._log(event, data)


# --- A. the candidates ------------------------------------------------------------------------------------------------

def _place(label: str, places: Dict[str, Any], order: Dict[str, int]) -> tuple:
    p = places.get(label) or {}
    rr, fr = p.get("rerank"), p.get("fused_rank")
    return (rr if isinstance(rr, (int, float)) else float("inf"),
            fr if isinstance(fr, (int, float)) else float("inf"), order.get(label, len(order)))


def _matter_articles(text: str) -> List[Tuple[str, str]]:
    """(3): [(article, matter name)] -- the matter map's articles for the matters the words name, each by its rulings."""
    from . import matter_floor
    out: List[Tuple[str, str]] = []
    for mid in matter_floor.matters_of(text):
        m = (matter_floor.data().get("matters") or {}).get(mid) or {}
        arts = sorted((m.get("articles") or {}).items(), key=lambda kv: -(kv[1] or 0))
        out += [(label, str(m.get("name") or mid)) for label, _ in arts]
    return out


def line_candidates(inp: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """A: (the candidates, the other records graded 2 or 3 listed by id) -- see the module's docstring."""
    A = _A()
    cfg = config()
    roads = cfg.get("roads") or {}
    cap, text_cap = int(cfg.get("max_candidates") or 6), int(cfg.get("max_text_chars") or 1200)
    norms = [n for n in inp.get("norms") or [] if n.get("article")]
    labels = [n["article"] for n in norms]
    by_label = {n["article"]: n for n in norms}
    grades = {str(g.get("article")): g.get("grade") for g in inp.get("graded") or [] if isinstance(g, dict)}
    places = inp.get("places") or {}
    order = {label: i for i, label in enumerate(labels)}
    for label, p in places.items():
        if isinstance(p, dict) and isinstance(p.get("grade"), int):
            grades.setdefault(label, p["grade"])

    def usable(n: Optional[Dict[str, Any]]) -> bool:
        return bool(n) and not A.never_line(n) and not n.get("fit_no_verified")

    def find(raw: Any) -> Optional[Dict[str, Any]]:
        label = A.resolve(raw, labels) if raw else None
        return by_label.get(label) if label else None

    out: List[Dict[str, Any]] = []
    seen: set = set()

    def add(n: Optional[Dict[str, Any]], road: str) -> None:
        if len(out) >= cap or not usable(n) or n["article"] in seen:
            return
        seen.add(n["article"])
        body = " ".join(str(n.get("text") or "").split())
        out.append({"id": f"C{len(out) + 1}", "article": n["article"], "rubrica": str(n.get("rubrica") or ""),
                    "text": body[:text_cap], "text_chars": len(body), "grade": grades.get(n["article"]),
                    "road": road})
    add(find(inp.get("settled_charge")), str(roads.get("settled_charge") or "addebito definito"))
    for art in (inp.get("institution_claim") or {}).get("articles") or []:
        add(find(art), str(roads.get("claim") or "pretesa o istituto del caso"))
    text = " ".join(str(s.get("text") or "") for s in inp.get("sentences") or [] if isinstance(s, dict))
    room = int(cfg.get("max_matter_floor") or 0)       # the map's articles that may take a place (0: no bound)
    for art, name in _matter_articles(text):
        if room and sum(1 for c in out if c["road"].startswith("mappa")) >= room:
            break
        add(find(art), str(roads.get("matter_floor") or "mappa della materia: {name}").format(name=name))
    ct = inp.get("contract_type") or {}
    # v79.19.36: a penal frame's contract type is its civil matter's (79.19.35.2, row 148) -- the civil part's road only
    if ct.get("article") and not A.penal_frame(inp.get("frame"), inp.get("settled_charge") or ""):
        add(find(ct["article"]), str(roads.get("contract_type") or "tipo di contratto: {name}").format(
            name=ct.get("name") or ""))
    grade3 = sorted((label for label in labels if grades.get(label) == 3), key=lambda x: _place(x, places, order))
    for label in grade3:
        add(by_label[label], str(roads.get("grade3") or "grado 3"))
    # v79.19.36 (hole 1): the others -- every record graded 2 or 3 the fit did not refuse, grade 3 first
    rest = sorted((label for label in labels if grades.get(label) in (2, 3) and label not in seen
                   and usable(by_label[label])), key=lambda x: (-grades[x],) + _place(x, places, order))
    room_o = int(cfg.get("max_others") or 0)
    others = [{"id": f"R{i + 1}", "article": label, "rubrica": str(by_label[label].get("rubrica") or ""),
               "grade": grades[label]} for i, label in enumerate(rest[:room_o] if room_o else rest)]
    return out, others


# --- B. the call ------------------------------------------------------------------------------------------------------

def _grade_word(grade: Any) -> str:
    labels = config().get("labels") or {}
    return str(labels.get("grade") or "grado {grade}").format(grade=grade) if isinstance(grade, int) \
        else str(labels.get("ungraded") or "non graduato")


def human_text(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]]) -> str:
    labels = config().get("labels") or {}
    parts = [labels.get("facts") or "FATTI DEL CASO"]
    parts += [f"{s['id']}. {s['text']}" for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
    if inp.get("questions"):
        parts += ["", labels.get("questions") or "DOMANDE"] + [f"- {q}" for q in inp["questions"]]
    parts += ["", labels.get("candidates") or "ARTICOLI CANDIDATI (in ordine)"]
    for c in cands:
        road = str(labels.get("road") or "strada: {road}").format(road=c["road"])
        head = f"[{c['id']}] art. {c['article']}" + (f" — {c['rubrica']}" if c.get("rubrica") else "")
        parts.append(f"{head} ({_grade_word(c.get('grade'))}; {road})")
        if c.get("text"):
            parts.append(f"{labels.get('text') or 'Testo'}: {c['text']}")
    if others:
        parts += ["", labels.get("others") or "ALTRI ARTICOLI DI GRADO 2 O 3 (solo per id)"]
        parts += [f"[{o['id']}] art. {o['article']}" + (f" — {o['rubrica']}" if o.get("rubrica") else "")
                  + f" ({_grade_word(o.get('grade'))})" for o in others]
    return "\n".join(parts)


def build_messages(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]]
                   ) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content=prompt_system()), HumanMessage(content=human_text(inp, cands, others))]


_OPEN_FENCE_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)


def _complete_items(text: str) -> List[Any]:
    """The complete JSON values of an array never closed («[{…}, {…}, {"id": "R2", "ruolo":»), in order -- [] when
    the text opens no array or holds none whole."""
    dec = json.JSONDecoder()
    if not text.startswith("["):
        return []
    out, at = [], 1
    while True:
        while at < len(text) and text[at] in " \t\r\n,":
            at += 1
        try:
            value, at = dec.raw_decode(text, at)
        except ValueError:
            return out
        out.append(value)


def parse_reply(raw: Any) -> Tuple[List[Dict[str, str]], bool]:
    """B: (the reply read strictly -- [{id, ruolo, perche}], whether it was cut off); ValueError for anything else.
    v79.19.36: a reply whose array never closed (cut at max_tokens; an opening ```json fence never closed either) is
    read up to its last complete item -- at least one; an array closed but not JSON is malformed as before."""
    text = str(raw or "").strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    elif text.startswith("```"):
        text = _OPEN_FENCE_RE.sub("", text, count=1).strip()
    cut = False
    try:
        data = json.loads(text)
    except ValueError as exc:
        data = _complete_items(text) if text.startswith("[") and not text.rstrip().endswith("]") else []
        if not data:
            raise ValueError(f"nessun array JSON: {exc}") from None
        cut = True
    if not isinstance(data, list) or not data:
        raise ValueError("la risposta non è un array JSON di ruoli")
    return _items(data), cut


def parse_roles(raw: Any) -> List[Dict[str, str]]:
    """B: the reply read strictly -- [{id, ruolo, perche}]; ValueError for anything else (parse_reply's items)."""
    return parse_reply(raw)[0]


def _items(data: Sequence[Any]) -> List[Dict[str, str]]:
    out = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("un elemento dell'array non è un oggetto")
        rid, ruolo = item.get("id"), item.get("ruolo")
        why = item.get("perché", item.get("perche"))
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("un elemento senza id")
        if ruolo not in RUOLI:
            raise ValueError(f"ruolo non ammesso: {ruolo!r}")
        if not isinstance(why, str):
            raise ValueError("un elemento senza perché")
        out.append({"id": rid.strip(), "ruolo": ruolo, "perche": " ".join(why.split())})
    return out


def read_id(raw: str, entries: Sequence[Dict[str, Any]]) -> Optional[str]:
    """v79.19.36 (row 152 in this step): the id of the candidate or listed record an id written as an article names --
    «640 c.p.», «640cp», «A640cp», an element id «A640cp:E4» or a period id «A640cp.1» of it (analysis_step.resolve on
    the entries' articles); None for any other text."""
    A = _A()
    labels = [e["article"] for e in entries]
    text = str(raw or "").strip()
    got = A._eid_split(text)
    label = (A.resolve(got[0], labels) if got and got[0] else None) or A.resolve(text, labels)
    return next((e["id"] for e in entries if label and e["article"] == label), None)


def check_roles(items: Sequence[Dict[str, str]], cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]]
                ) -> Dict[str, Any]:
    """B: {"roles" [{id, article, ruolo, perche, altro}], "bad_ids", "altro", "read_ids", "ignored"} -- an id neither a
    candidate's nor a listed record's dropped (v79.19.36, row 152: unless it is written as one of their articles --
    read_id, «read_ids» {written: id}), an id once (its first item); a listed record given «esclusa» ignored (v79.19.36:
    an R id names a line only; «ignored»); ValueError unless exactly one «linea» remains."""
    known = {c["id"]: (c, False) for c in cands}
    known.update({o["id"]: (o, True) for o in others})
    roles: List[Dict[str, Any]] = []
    bad: List[str] = []
    read: Dict[str, str] = {}
    ignored: List[str] = []
    seen: set = set()
    for it in items:
        rid = it["id"].upper()
        if rid not in known:
            as_id = read_id(it["id"], list(cands) + list(others))
            if as_id is None:
                bad.append(it["id"])
                continue
            read[it["id"]] = rid = as_id
        if rid in seen:
            continue
        seen.add(rid)
        entry, altro = known[rid]
        if altro and it["ruolo"] == ESCLUSA:        # v79.19.36: an R id names a line only
            ignored.append(rid)
            continue
        roles.append({"id": rid, "article": entry["article"], "ruolo": it["ruolo"], "perche": it["perche"],
                      "altro": altro})
    lines = [r for r in roles if r["ruolo"] == LINEA]
    if len(lines) != 1:
        raise ValueError(f"{len(lines)} linee valide (una sola richiesta)" + (f"; id sconosciuti: {bad}" if bad else ""))
    return {"roles": roles, "bad_ids": bad, "altro": [r["id"] for r in roles if r["altro"]], "read_ids": read,
            "ignored": ignored}


# --- the analysis -----------------------------------------------------------------------------------------------------

def record_elements(label: str, inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The line article's schema elements (the input's, in order; a ruling's rule left out) with the record's own
    verdict -- «provato», «contestato» (an element its record marks contested), else «da_provare»; an element the record
    reads «non pertinente» (absent from the input's «graded») left out; origine RECORD_ORIGIN."""
    A = _A()
    norm = next((n for n in inp.get("norms") or [] if n.get("article") == label), None) or {}
    graded = next((g for g in inp.get("graded") or [] if isinstance(g, dict) and g.get("article") == label), None)
    status = {str(e.get("id")): e for e in (graded or {}).get("elements") or [] if isinstance(e, dict)}
    out = []
    for e in norm.get("elements") or []:
        if e.get("ruling"):
            continue
        rec = status.get(str(e.get("id")))
        if graded is not None and rec is None:
            continue
        base = A._base_element(e, RECORD_ORIGIN)
        if rec and rec.get("contested"):
            base["esito"] = A.CONTESTATO
        elif rec and str(rec.get("status") or "") == "provato":
            base["esito"] = A.PROVATO
        out.append(base)
    return out


def _line(c: Dict[str, Any], inp: Dict[str, Any], why: str, stato: str) -> Dict[str, Any]:
    n = next((x for x in inp.get("norms") or [] if x.get("article") == c["article"]), None) or {}
    return {"articolo": c["article"], "elemento_in_gioco": None, "elemento_id": None, "eid": None, "tesi": why,
            "tesi_modello": why, "cita_fatti": [], "cita_norma": [], "stato": stato, "candidato": c["id"],
            "strada": c.get("road") or (f"altro, {_grade_word(c.get('grade'))}" if str(c["id"]).startswith("R")
                                        else ""),
            "fit": str(n.get("fit") or "")}


def build_analysis(inp: Dict[str, Any], lead: Dict[str, Any], sub: Optional[Dict[str, Any]],
                   fallback: bool = False, subs: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """The analysis (finish's keys). v79.19.36: subs -- every «subordinata» in the reply's order (SUBORDINATES; sub the
    first)."""
    A = _A()
    subs = list(subs) or ([sub] if sub else [])
    lines = [x for x in [lead] + subs if x]
    return {"linea_principale": lead, "linea_subordinata": sub, A.SUBORDINATES: subs,
            "elementi": {x["articolo"]: record_elements(x["articolo"], inp) for x in lines},
            "element_from_ruling": [], "affermazioni_di_diritto": [],
            "rimedi": [n["article"] for n in inp.get("norms") or [] if n.get("remedy")],
            "frame_charge": inp.get("charge") or "", "frame_charge_missing": False,
            "contractual": inp.get("contractual"), "frame_charge_overridden": False,
            "charge_hypothesis": inp.get("charge_hypothesis") or "", "claimant": bool(inp.get("claimant")),
            "side": inp.get("side") or A.SIDE_NEUTRAL, "obiezioni": [], "eccezioni": [], "rejected": [],
            "fallback_skipped_reason": FALLBACK_RULE if fallback else A.SKIP_LINE_VERIFIED}


def analysis_from_roles(inp: Dict[str, Any], got: Dict[str, Any], cands: Sequence[Dict[str, Any]],
                        others: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    A = _A()
    entries = {c["id"]: c for c in list(cands) + list(others)}
    first = next(r for r in got["roles"] if r["ruolo"] == LINEA)
    lead = _line(entries[first["id"]], inp, first["perche"], A.VERIFIED)
    subs: List[Dict[str, Any]] = []         # v79.19.36: every «subordinata», in the reply's order, each article once
    for r in got["roles"]:
        if r["ruolo"] == SUBORDINATA and r["article"] != first["article"] and \
                r["article"] not in [x["articolo"] for x in subs]:
            subs.append(_line(entries[r["id"]], inp, r["perche"], A.VERIFIED))
    return build_analysis(inp, lead, subs[0] if subs else None, subs=subs)


def fallback_candidate(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.19.36 (row 152 in this step): the failed step's lead -- the charge's candidate (the settled charge's road,
    else the article the frame's text names: the input's «charge»), else candidate 1."""
    A = _A()
    road = str((config().get("roads") or {}).get("settled_charge") or "addebito definito")
    charge = str(inp.get("charge") or "")
    return next((c for c in cands if c.get("road") == road), None) or \
        next((c for c in cands if charge and A.same_article(c["article"], charge)), None) or cands[0]


def fallback_analysis(inp: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    A = _A()
    tesi = A.FALLBACK_TESI["penale" if A.penal_frame(inp.get("frame"), cand["article"]) else "civile"].format(
        rubrica=A._stop(cand.get("rubrica") or f"art. {cand['article']}"))
    lead = {**_line(cand, inp, tesi, FALLBACK_STATO), "regola": FALLBACK_RULE, "tesi_modello": ""}
    return build_analysis(inp, lead, None, fallback=True)


def _entry(attempt: int, got: Dict[str, Any]) -> Dict[str, Any]:
    out = {"attempt": attempt, "status": got["status"], "seconds": got["seconds"], "error": got["error"]}
    if got["status"] != _A().OK:                # the failed call kept whole, its prompt with it (step_replay)
        out.update({k: got.get(k) for k in ("reply", "raw", "finish_reason", "max_tokens", "prompt", "partial_reply")
                    if got.get(k) is not None})
    for k in ("tokens_in", "tokens_out"):
        if got.get(k) is not None:
            out[k] = got[k]
    return out


def analyse(inp: Dict[str, Any], call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
            started: Optional[float] = None) -> Dict[str, Any]:
    """B: the step on a ready input (analysis_step.inputs / civil_input) -- analysis_step.analyse's result keys and
    «line_step»; logged «line_candidates» and «line_step» (and «analysis_step», as the old step)."""
    A = _A()
    t0 = started if started is not None else time.time()
    deadline = reserve_s()
    counters = A.empty_counters()
    counters.update({k: 0 for k in COUNTERS})
    cands, others = line_candidates(inp)
    counters["line_step_candidates"], counters["line_step_others"] = len(cands), len(others)
    _log("line_candidates", {"candidates": [{k: c.get(k) for k in ("id", "article", "rubrica", "grade", "road",
                                                                     "text_chars")} for c in cands],
                             "others": [o["article"] for o in others]})
    calls: List[Dict[str, Any]] = []
    status, error, analysis, got = A.NO_INPUT, "", None, None
    if cands:
        messages = build_messages(inp, cands, others)
        kwargs = request_kwargs()

        def parse(raw: Any) -> Dict[str, Any]:
            items, cut = parse_reply(raw)
            return {**check_roles(items, cands, others), "truncated": cut}
        first = A.call_once(messages, call, deadline - (time.time() - t0), attempt=1, kwargs=kwargs, parse=parse)
        calls.append(_entry(1, first))
        if first["status"] != A.OK:             # one retry, the same input, the reserve's time left
            remaining = deadline - (time.time() - t0)
            if remaining > 0:
                counters["analysis_retried"] = counters["line_step_retried"] = 1
                again = A.call_once(messages, call, remaining, attempt=2, kwargs=kwargs, parse=parse)
                calls.append(_entry(2, again))
                first = again
        status, error = first["status"], first["error"]
        if first["status"] == A.OK:
            got = first["data"]
            counters["line_step_bad_id"] = len(got["bad_ids"])
            counters["line_step_altro"] = len(got["altro"])
            counters["line_step_id_read"] = len(got.get("read_ids") or {})
            counters["line_step_truncated"] = int(bool(got.get("truncated")))
            counters["line_step_ignored"] = len(got.get("ignored") or [])
            analysis = analysis_from_roles(inp, got, cands, others)
        else:
            counters["analysis_failed"] = 1
            counters["analysis_timeouts"] = int(first["status"] == A.TIMEOUT)
            counters["line_step_fallback"] = 1
            analysis = fallback_analysis(inp, fallback_candidate(inp, cands))
        counters[A.SKIPPED_REASON] = analysis["fallback_skipped_reason"]
    else:
        counters[A.SKIPPED_REASON] = A.SKIP_NO_INPUT
    counters["analysis_calls"] = len(calls)
    counters["line_step_tokens_out"] = sum(int(c.get("tokens_out") or 0) for c in calls)
    seconds = round(time.time() - t0, 3)
    counters["analysis_seconds"] = seconds
    lead = (analysis or {}).get("linea_principale") or {}
    sub = (analysis or {}).get("linea_subordinata") or {}
    trace = {"candidates": [{k: v for k, v in c.items() if k != "text"} for c in cands], "others": others,
             "roles": (got or {}).get("roles") or [], "bad_ids": (got or {}).get("bad_ids") or [],
             "read_ids": (got or {}).get("read_ids") or {},
             "lead": lead.get("articolo") or "", "subordinate": sub.get("articolo") or "",
             "subordinates": [x.get("articolo") for x in (analysis or {}).get(A.SUBORDINATES) or []],
             "truncated": bool((got or {}).get("truncated")), "ignored": (got or {}).get("ignored") or [],
             "fallback": bool(counters["line_step_fallback"]), "tokens_out": counters["line_step_tokens_out"],
             "reserve_s": deadline, "prompt_hash": prompt_hash()}
    result = {"status": status, "error": error, "analysis": analysis, "counters": counters,
              "prompt_hash": prompt_hash(), "seconds": seconds, "calls": calls, "reasons": [], "rejected": [],
              "deadline_s": deadline, "line_step": trace}
    try:                    # v79.19.4 (rule 2): every live record graded 2+ that is no line, with its reason
        accounted, counters["analysis_silent_records"] = A.account_records(result, inp)
        result["rejected"] = accounted
    except Exception:       # noqa: BLE001 -- the accounting never fails the step
        accounted = []
    _log("line_step", {"status": status, "error": error, "seconds": seconds, "lead": trace["lead"],
                       "subordinate": trace["subordinate"], "subordinates": trace["subordinates"],
                       "truncated": trace["truncated"], "fallback": trace["fallback"],
                       "roles": [{k: r[k] for k in ("id", "article", "ruolo", "perche")} for r in trace["roles"]],
                       "bad_ids": trace["bad_ids"], "read_ids": trace["read_ids"], "tokens_out": trace["tokens_out"],
                       "reserve_s": deadline,
                       "calls": [{k: c.get(k) for k in ("attempt", "status", "seconds", "error", "tokens_out")}
                                 for c in calls], "prompt_hash": trace["prompt_hash"]})
    _log("analysis_step", {"prompt_hash": result["prompt_hash"], "status": status, "line_step": True,
                           "fallback_skipped_reason": counters.get(A.SKIPPED_REASON) or "", "error": error,
                           "seconds": seconds, "counters": counters, "lines": A._line_log(analysis),
                           "records_accounted": len(accounted)})
    return result
