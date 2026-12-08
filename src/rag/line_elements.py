"""79.19.39 (lever B, Flav 7 Dec 2026): the elements tied to the case's facts -- switch LINE_ELEMENTS, default on.

79.19.39.3 (Flav, 8 Dec): the call runs before the line step's own call, on its candidates -- the C ones (at most
line_step «max_candidates», 6) and the «difesa» D ones when present (line_step.analyse). Each candidate's elements are
its record's requisites with the records' verdicts (line_step.record_elements; a ruling's rule left out); a call
(thinking off, temperature 0, max_tokens «max_tokens» 600; data/line_step.json «elements») reads them against the case's
numbered facts and answers elementi: [{nome, stato: provato | contestato | manca, fatti: [S-ids]}]. 79.19.39.3 (Flav, 8
Dec, after the card): one call per candidate, all at once (a thread each, run) -- a one-object reply each, the wall time
of one call; on the card the one call on six candidates closed its array after one or two. The step's message then shows
each candidate's elements table, facts quoted, as its main evidence -- the fit's verdict one line
(line_step.with_elements); after the step the chosen lines' readings are the analysis' «elementi_linea» (ANALYSIS_KEY,
line_step.chosen_elements) -- no second call. 79.19.39 ran the call after the step, on the lines it chose (lines_of,
gone).

The reply is read strictly (parse_reply): one JSON array (a ```json fence the only wrapping), one object per candidate
it answers ({"id": the candidate's id, "elementi": [...]}; 79.19.39.3 (Flav, 8 Dec): an id that is no candidate's
dropped, counted «dropped_ids», the real ones read -- on the card a one-candidate call read C1 and added a copy as an
invented C2, which made the whole reply malformed; a real id repeated with the same object, whitespace aside, is a copy,
dropped, counted «copies» -- on the re-run the model sent its one object twice, byte for byte (the appalto lead's call,
both attempts; 646's first); a real id repeated with a different object malformed -- two readings of one candidate, no
ground to choose), each element once (nome: its id as given, E1..; or its text whole), stato one of the three, fatti a
list of the facts' ids -- an id naming no fact dropped (counted «bad_fact_ids»), a «provato» or «contestato» left with
none malformed, a «manca»'s ids ignored. 79.19.39.2: a partial reply is read -- a candidate it leaves out keeps the
records' verdicts («missing»), an element it leaves out of an answered candidate keeps its record's (origine «record»,
«missing_elements»); a reply answering none is malformed. The format line shows two objects as placeholders, one with a
single candidate (prompt_system: «prompt_format_many» / «prompt_format_one») -- on 8 Dec the two-object example made a
one-line call copy its line as an invented «L2», malformed twice; run sends one candidate a call, so the one-object
line. Each candidate's call has one retry with the same input; then that candidate's records' verdicts stand
(«missing»). The calls share the seconds: at most «seconds» (20), inside the step's reserve (line_step.reserve_s),
before the step's call. opinion_writer reads «elementi_linea» first (called_elements) and prints it under «ELEMENTI
DELLA LINEA» with the fact sentences quoted; the records, §1's counts and the page keep the records' verdicts. Logged
«line_elements» {status, error, seconds, budget_s, candidates: {article: [{id, stato, fatti, record}]}, changed,
bad_fact_ids, missing, missing_elements, dropped_ids, copies, calls: [{id, article, attempt, status, seconds, error,
read, dropped_ids, copies, tokens_out}]}. scripts/step_replay.py --elements rebuilds it from saved answers (--dry: the
messages only).
"""
from __future__ import annotations

import contextvars
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence

from .feature_flags import enabled as _flag_enabled

FLAG = "LINE_ELEMENTS"
ANALYSIS_KEY = "elementi_linea"
ORIGIN = "line_elements"
STATI = ("provato", "contestato", "manca")
NEEDS_FACT = ("provato", "contestato")
FORMAT_SLOT = "{format}"            # the prompt_system line the format line takes (prompt_system)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_EID_RE = re.compile(r"^\s*\[?E(\d+)\]?\s*$", re.IGNORECASE)


def enabled() -> bool:
    return _flag_enabled(FLAG, default=True)


def _LS():
    from . import line_step
    return line_step


def _A():
    from . import analysis_step
    return analysis_step


def config() -> Dict[str, Any]:
    return dict(_LS().config().get("elements") or {})


def seconds() -> float:
    return float(config().get("seconds") or 20)


def prompt_system(candidates: int = 2) -> str:
    """The system text, its format line for the number of candidates given: two objects as placeholders
    («prompt_format_many»), one with a single candidate («prompt_format_one»)."""
    cfg = config()
    form = str(cfg.get("prompt_format_one" if candidates == 1 else "prompt_format_many") or "")
    return "\n".join(form if line == FORMAT_SLOT else line for line in cfg.get("prompt_system") or [])


def request_kwargs() -> Dict[str, Any]:
    """The fit's kwargs (temperature 0, thinking off) with this call's reply budget."""
    from . import applicability
    out = dict(applicability.request_kwargs())
    out["max_tokens"] = int(config().get("max_tokens") or 600)
    return out


def _flat(text: Any) -> str:
    return " ".join(str(text or "").split())


def candidate_lines(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """[{"id" (the candidate's: C1.., D1..), "article", "elements": [its record's elements, each with its local id
    E1..]}] in the candidates' order, each article once; a candidate with no element left out."""
    out: List[Dict[str, Any]] = []
    for c in cands:
        article = str((c or {}).get("article") or "")
        if not article or not c.get("id") or any(o["article"] == article for o in out):
            continue
        elements = [e for e in _LS().record_elements(article, inp) if isinstance(e, dict) and _flat(e.get("elemento"))
                    and not e.get("ruling")]
        if elements:
            out.append({"id": str(c["id"]), "article": article,
                        "elements": [{**e, "local": f"E{i}"} for i, e in enumerate(elements, 1)]})
    return out


def _fact_line(s: Dict[str, Any]) -> str:
    who = _flat(s.get("alleged_by"))
    lead = f"{s['id']}" + (f" (allegazione di {who})" if who else "")
    return f"{lead}. {_flat(s.get('text'))}"


def human_text(inp: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> str:
    """The message: the client's side (line_step.side_text), the facts (S-ids; an allegation with its speaker), the
    candidates with their elements (E-ids)."""
    labels = config().get("labels") or {}
    side = _LS().side_text(inp)
    parts = [labels.get("client") or "CLIENTE", side, ""] if side else []
    parts += [labels.get("facts") or "FATTI DEL CASO"]
    parts += [_fact_line(s) for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
    parts += ["", labels.get("candidates") or "CANDIDATI (gli elementi di ciascuno)"]
    rubriche = {str(n.get("article")): _flat(n.get("rubrica")) for n in inp.get("norms") or [] if isinstance(n, dict)}
    for line in lines:
        rubrica = rubriche.get(line["article"]) or ""
        parts.append(f"[{line['id']}] art. {line['article']}" + (f" — {rubrica}" if rubrica else ""))
        parts += [f"{e['local']}. {_flat(e.get('elemento'))}" for e in line["elements"]]
    return "\n".join(parts)


def build_messages(inp: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content=prompt_system(len(lines))), HumanMessage(content=human_text(inp, lines))]


def _element_of(nome: Any, line: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The candidate's element a reply's «nome» names: its E-id, else its text whole (spaces and case aside)."""
    raw = str(nome or "")
    m = _EID_RE.match(raw)
    if m:
        return next((e for e in line["elements"] if e["local"].lower() == f"e{m.group(1)}"), None)
    want = _flat(raw).lower().rstrip(" .;")
    return next((e for e in line["elements"] if _flat(e.get("elemento")).lower().rstrip(" .;") == want), None) \
        if want else None


def parse_reply(raw: Any, lines: Sequence[Dict[str, Any]], known: Sequence[str]) -> Dict[str, Any]:
    """The reply read strictly (see above): {"read": {candidate id: {element local id: {"stato", "fatti"}}},
    "bad_fact_ids", "missing" (the candidates it left out), "missing_elements" {candidate id: [E..]}, "dropped_ids" (the
    ids naming no candidate, their objects not read), "copies" (the ids whose object came again identical -- the copy
    not read)}; ValueError for any other reply."""
    text = str(raw or "").strip()
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"non è un JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("la risposta non è un array")
    by_id = {line["id"]: line for line in lines}
    known_ids = set(known)
    got: Dict[str, Dict[str, Dict[str, Any]]] = {}
    bad: List[str] = []
    missing_elements: Dict[str, List[str]] = {}
    dropped: List[str] = []
    copies: List[str] = []
    first: Dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("un oggetto senza «elementi»")
        cid = str(item.get("id") or "").strip().strip("[]")
        if cid not in by_id:            # 79.19.39.3 (Flav, 8 Dec): an invented id dropped -- the real ones still read
            dropped.append(cid)
            continue
        if not isinstance(item.get("elementi"), list):
            raise ValueError("un oggetto senza «elementi»")
        if cid in first:
            if _same_object(item) == first[cid]:        # 79.19.39.3 (Flav, 8 Dec): an identical copy is a copy
                copies.append(cid)
                continue
            raise ValueError(f"candidato ripetuto con un'altra lettura: {cid!r}")
        first[cid] = _same_object(item)
        line, seen = by_id[cid], {}
        for el in item["elementi"]:
            if not isinstance(el, dict):
                raise ValueError("un elemento non è un oggetto")
            target = _element_of(el.get("nome"), line)
            if target is None or target["local"] in seen:
                raise ValueError(f"{cid}: elemento sconosciuto o ripetuto: {el.get('nome')!r}")
            stato = str(el.get("stato") or "").strip().lower()
            if stato not in STATI:
                raise ValueError(f"{cid} {target['local']}: stato {stato!r}")
            facts = el.get("fatti") if el.get("fatti") is not None else []
            if not isinstance(facts, list):
                raise ValueError(f"{cid} {target['local']}: «fatti» non è una lista")
            ids = [str(x).strip().strip("[]") for x in facts]
            bad += [x for x in ids if x not in known_ids]
            ids = list(dict.fromkeys(x for x in ids if x in known_ids)) if stato in NEEDS_FACT else []
            if stato in NEEDS_FACT and not ids:
                raise ValueError(f"{cid} {target['local']}: «{stato}» senza un fatto del caso")
            seen[target["local"]] = {"stato": stato, "fatti": ids}
        missing = [e["local"] for e in line["elements"] if e["local"] not in seen]
        if missing:                 # 79.19.39.2: kept -- those elements keep the records' verdicts (elements_from)
            missing_elements[cid] = missing
        got[cid] = seen
    if not got:
        raise ValueError("nessun candidato letto" + (f" (id non tra i candidati: {dropped})" if dropped else ""))
    return {"read": got, "bad_fact_ids": bad, "missing": [cid for cid in by_id if cid not in got],
            "missing_elements": missing_elements, "dropped_ids": dropped, "copies": copies}


def _same_object(item: Dict[str, Any]) -> str:
    """The object as its text, whitespace between tokens aside (keys in the reply's order) -- two equal texts are one
    object sent twice."""
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def elements_from(lines: Sequence[Dict[str, Any]], data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{article: [the element as the writer reads it -- «elemento», «id», «esito» (the call's stato), «cita_fatti»,
    «origine» ORIGIN, «record_esito» the records' verdict it replaces]} for the candidates the reply answered, in each
    one's order; an element the reply left out keeps its record's verdict (origine line_step.RECORD_ORIGIN)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for line in lines:
        read = data["read"].get(line["id"])
        if read is None:            # 79.19.39.2: a candidate the reply left out -- its records' verdicts stand
            continue
        out[line["article"]] = [
            ({**{k: v for k, v in e.items() if k not in ("local", "esito", "cita_fatti", "origine")},
              "esito": read[e["local"]]["stato"], "cita_fatti": read[e["local"]]["fatti"], "origine": ORIGIN,
              "record_esito": str(e.get("esito") or "")} if e["local"] in read else
             {**{k: v for k, v in e.items() if k != "local"}, "esito": str(e.get("esito") or ""),
              "origine": _LS().RECORD_ORIGIN, "record_esito": str(e.get("esito") or "")})
            for e in line["elements"]]
    return out


def _entry(line: Dict[str, Any], attempt: int, got: Dict[str, Any]) -> Dict[str, Any]:
    out = {"id": line["id"], "article": line["article"], "attempt": attempt, "status": got["status"],
           "seconds": got["seconds"], "error": got["error"]}
    data = got.get("data") if got["status"] == _A().OK else None
    out["read"] = sorted((data or {}).get("read") or {})
    out["dropped_ids"] = list((data or {}).get("dropped_ids") or [])
    out["copies"] = list((data or {}).get("copies") or [])
    if got["status"] != _A().OK:
        out.update({k: got.get(k) for k in ("reply", "finish_reason", "max_tokens") if got.get(k) is not None})
    for k in ("tokens_in", "tokens_out"):
        if got.get(k) is not None:
            out[k] = got[k]
    return out


def _read_one(inp: Dict[str, Any], line: Dict[str, Any], known: Sequence[str],
              call: Optional[Callable[[List[Any], Dict[str, Any]], str]], budget: float,
              t0: float) -> Dict[str, Any]:
    """One candidate's call (its one-object message), one retry with the same input inside the shared budget's time
    left: {"got" (the last attempt), "calls" (its entries)}."""
    A = _A()
    messages = build_messages(inp, [line])

    def parse(raw: Any) -> Dict[str, Any]:
        return parse_reply(raw, [line], known)
    calls: List[Dict[str, Any]] = []
    got: Dict[str, Any] = {}
    for attempt in (1, 2):
        left = budget - (time.time() - t0)
        if attempt == 2 and left <= 0:
            break
        got = A.call_once(messages, call, left, attempt=attempt, kwargs=request_kwargs(), parse=parse)
        calls.append(_entry(line, attempt, got))
        if got["status"] == A.OK:
            break
    return {"got": got, "calls": calls}


def run(inp: Dict[str, Any], cands: Sequence[Dict[str, Any]],
        call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None,
        budget: Optional[float] = None) -> Dict[str, Any]:
    """The calls on the step's candidates (see above), one per candidate, all at once: {"status" (analysis_step's OK
    when any candidate was read; else the first candidate's MALFORMED / TIMEOUT / FAILED; NO_INPUT with no candidate
    holding an element), "error" (each unread candidate's last error, «C1: ..»), "elements" {article: [...]} (the
    candidates read), "candidates" (the articles given), "calls" (each attempt, its candidate's id and article, in the
    candidates' order), "seconds", "budget_s", "changed", "bad_fact_ids", "missing" (the articles not read: a call
    failed twice, or its reply answered none), "missing_elements" {article: [E..]}, "copies" (the candidates whose
    object a reply sent again identical, the copy dropped), "dropped_ids" (the invented ids
    the replies carried, «C1>C2» -- the call's candidate, the id)}; logged «line_elements». call: the model call (None:
    analysis_step's default); budget: the seconds the calls share, each one's retry inside them (default «seconds»)."""
    A = _A()
    t0 = time.time()
    budget = seconds() if budget is None else max(0.0, min(float(budget), seconds()))
    lines = candidate_lines(inp, cands)
    out: Dict[str, Any] = {"status": A.NO_INPUT, "error": "", "elements": {},
                           "candidates": [line["article"] for line in lines], "calls": [], "seconds": 0.0,
                           "budget_s": round(budget, 1), "changed": 0, "bad_fact_ids": [], "missing": [],
                           "missing_elements": {}, "dropped_ids": [], "copies": []}
    if lines:
        known = [str(s.get("id")) for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
        with ThreadPoolExecutor(max_workers=len(lines), thread_name_prefix="line_elements") as pool:
            futures = [pool.submit(contextvars.copy_context().run, _read_one, inp, line, known, call, budget, t0)
                       for line in lines]
            results = [f.result() for f in futures]    # call_once never raises and returns by its budget
        read: Dict[str, Dict[str, Any]] = {}
        data: Dict[str, Any] = {"read": read, "bad_fact_ids": [], "missing": [], "missing_elements": {}}
        errors: List[str] = []
        for line, res in zip(lines, results):
            got = res["got"]
            out["calls"] += res["calls"]
            if got.get("status") == A.OK:
                one = got["data"]
                read.update(one["read"])
                data["bad_fact_ids"] += one["bad_fact_ids"]
                data["missing_elements"].update(one.get("missing_elements") or {})
                out["dropped_ids"] += [f"{line['id']}>{x}" for x in one.get("dropped_ids") or []]
                out["copies"] += list(one.get("copies") or [])
            else:
                data["missing"].append(line["id"])
                errors.append(f"{line['id']}: {got.get('error') or got.get('status')}")
        first = results[0]["got"]
        out["status"] = A.OK if read else first.get("status") or A.FAILED
        out["error"] = "; ".join(errors)[:300]
        if read:
            article = {line["id"]: line["article"] for line in lines}
            out["elements"] = elements_from(lines, data)
            out["bad_fact_ids"] = data["bad_fact_ids"]
            out["changed"] = sum(1 for els in out["elements"].values() for e in els
                                 if _same(e["record_esito"]) != _same(e["esito"]))
            out["missing"] = [article[x] for x in data["missing"]]
            out["missing_elements"] = {article[k]: v for k, v in data["missing_elements"].items()}
    out["seconds"] = round(time.time() - t0, 3)
    _A()._log("line_elements", {
        "status": out["status"], "error": out["error"], "seconds": out["seconds"], "budget_s": out["budget_s"],
        "candidates": {a: [{"id": e.get("id"), "stato": e["esito"], "fatti": e["cita_fatti"],
                            "record": e["record_esito"]} for e in els] for a, els in out["elements"].items()}
        or out["candidates"],
        "changed": out["changed"], "bad_fact_ids": out["bad_fact_ids"], "missing": out["missing"],
        "missing_elements": out["missing_elements"], "dropped_ids": out["dropped_ids"], "copies": out["copies"],
        "calls": [{k: c.get(k) for k in ("id", "article", "attempt", "status", "seconds", "error", "read",
                                         "dropped_ids", "copies", "tokens_out")} for c in out["calls"]]})
    return out


def _same(esito: str) -> str:
    """A verdict compared across the two readings: «manca» is the records' «da_provare»."""
    return "da_provare" if esito in ("manca", "da_provare", "") else esito
