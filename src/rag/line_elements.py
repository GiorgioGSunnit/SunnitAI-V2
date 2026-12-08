"""79.19.39 (lever B, Flav 7 Dec 2026): the lines' elements tied to the case's facts -- switch LINE_ELEMENTS, default on.

After the line step (line_step.analyse) has its lines -- the «linea», the «subordinate», the «linea difensiva» -- one
call (thinking off, temperature 0, max_tokens «max_tokens» 400; data/line_step.json «elements») reads each line's
elements (the records' requisites, as the step's analysis lists them: analysis «elementi») against the case's numbered
facts and answers, per line, elementi: [{nome, stato: provato | contestato | manca, fatti: [S-ids]}]. The reply is read
strictly (parse_reply): one JSON array (a ```json fence the only wrapping), one object per line given, its «elementi» one
object per element of that line (nome: the element's id as given, E1..; or its text whole), stato one of the three,
fatti a list of the facts' ids -- an id naming no fact dropped (counted «bad_fact_ids»), a «provato» or «contestato»
left with none malformed, a «manca»'s ids ignored. One retry with the same input; then the records' verdicts stand.
79.19.39.2 (Flav, 8 Dec: on the card 3 of 5 replies on two or more lines answered L1 alone, the format line showing a
one-object array): the format line shows two lines, as placeholders; a partial reply is read -- the lines it answers
replace the records' verdicts, a line it leaves out keeps them (absent from «elementi_linea»), an element it leaves out
of an answered line keeps its record's verdict (origine «record»); a reply answering no line is malformed.
Its seconds: at most «seconds» (20), inside what the step's reserve has left (line_step.reserve_s). The answer replaces
the element verdicts handed to the writer -- the analysis' «elementi_linea» (ANALYSIS_KEY), which opinion_writer reads
first (called_elements) and prints under «ELEMENTI DELLA LINEA» with the fact sentences quoted; nothing else reads it
(the records, §1's counts and the page keep the records' verdicts). Logged «line_elements» {status, error, seconds,
lines: {article: [{id, stato, fatti, record}]}, changed, bad_fact_ids, calls}. scripts/step_replay.py --elements
rebuilds it from saved answers (--dry: the messages only).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _flag_enabled

FLAG = "LINE_ELEMENTS"
ANALYSIS_KEY = "elementi_linea"
ORIGIN = "line_elements"
STATI = ("provato", "contestato", "manca")
NEEDS_FACT = ("provato", "contestato")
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


def prompt_system() -> str:
    return "\n".join(config().get("prompt_system") or [])


def request_kwargs() -> Dict[str, Any]:
    """The fit's kwargs (temperature 0, thinking off) with this call's reply budget."""
    from . import applicability
    out = dict(applicability.request_kwargs())
    out["max_tokens"] = int(config().get("max_tokens") or 400)
    return out


def _flat(text: Any) -> str:
    return " ".join(str(text or "").split())


def lines_of(analysis: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """[{"id" L1.., "article", "kind", "elements": [the analysis' elements of it, each with its local id E1..]}] -- the
    step's lines in order (analysis_step.line_entries: the «linea», the «subordinate», the «linea difensiva»), each
    article once, at most «max_lines»; a line with no element left out."""
    A = _A()
    if not isinstance(analysis, dict):
        return []
    cap = int(config().get("max_lines") or 4)
    by_article = analysis.get("elementi") or {}
    out: List[Dict[str, Any]] = []
    for kind, x in A.line_entries(analysis):
        article = str((x or {}).get("articolo") or "")
        if not article or any(o["article"] == article for o in out):
            continue
        elements = [e for e in by_article.get(article) or [] if isinstance(e, dict) and _flat(e.get("elemento"))
                    and not e.get("ruling")]
        if not elements:
            continue
        out.append({"id": f"L{len(out) + 1}", "article": article, "kind": kind,
                    "elements": [{**e, "local": f"E{i}"} for i, e in enumerate(elements, 1)]})
        if len(out) >= cap:
            break
    return out


def _fact_line(s: Dict[str, Any]) -> str:
    who = _flat(s.get("alleged_by"))
    lead = f"{s['id']}" + (f" (allegazione di {who})" if who else "")
    return f"{lead}. {_flat(s.get('text'))}"


def human_text(inp: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> str:
    """The message: the client's side (line_step.side_text), the facts (S-ids; an allegation with its speaker), the lines
    with their elements (E-ids)."""
    labels = config().get("labels") or {}
    side = _LS().side_text(inp)
    parts = [labels.get("client") or "CLIENTE", side, ""] if side else []
    parts += [labels.get("facts") or "FATTI DEL CASO"]
    parts += [_fact_line(s) for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]
    parts += ["", labels.get("lines") or "LINEE"]
    rubriche = {str(n.get("article")): _flat(n.get("rubrica")) for n in inp.get("norms") or [] if isinstance(n, dict)}
    for line in lines:
        rubrica = rubriche.get(line["article"]) or ""
        parts.append(f"[{line['id']}] art. {line['article']}" + (f" — {rubrica}" if rubrica else ""))
        parts += [f"{e['local']}. {_flat(e.get('elemento'))}" for e in line["elements"]]
    return "\n".join(parts)


def build_messages(inp: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content=prompt_system()), HumanMessage(content=human_text(inp, lines))]


def _element_of(nome: Any, line: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The line's element a reply's «nome» names: its E-id, else its text whole (spaces and case aside)."""
    raw = str(nome or "")
    m = _EID_RE.match(raw)
    if m:
        return next((e for e in line["elements"] if e["local"].lower() == f"e{m.group(1)}"), None)
    want = _flat(raw).lower().rstrip(" .;")
    return next((e for e in line["elements"] if _flat(e.get("elemento")).lower().rstrip(" .;") == want), None) \
        if want else None


def parse_reply(raw: Any, lines: Sequence[Dict[str, Any]], known: Sequence[str]) -> Dict[str, Any]:
    """The reply read strictly (see above): {"lines": {line id: {element local id: {"stato", "fatti"}}},
    "bad_fact_ids": [...]}; ValueError for any other reply."""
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
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("elementi"), list):
            raise ValueError("un oggetto senza «elementi»")
        lid = str(item.get("linea") or "").strip().strip("[]")
        if lid not in by_id or lid in got:
            raise ValueError(f"linea sconosciuta o ripetuta: {lid!r}")
        line, seen = by_id[lid], {}
        for el in item["elementi"]:
            if not isinstance(el, dict):
                raise ValueError("un elemento non è un oggetto")
            target = _element_of(el.get("nome"), line)
            if target is None or target["local"] in seen:
                raise ValueError(f"{lid}: elemento sconosciuto o ripetuto: {el.get('nome')!r}")
            stato = str(el.get("stato") or "").strip().lower()
            if stato not in STATI:
                raise ValueError(f"{lid} {target['local']}: stato {stato!r}")
            facts = el.get("fatti") if el.get("fatti") is not None else []
            if not isinstance(facts, list):
                raise ValueError(f"{lid} {target['local']}: «fatti» non è una lista")
            ids = [str(x).strip().strip("[]") for x in facts]
            bad += [x for x in ids if x not in known_ids]
            ids = list(dict.fromkeys(x for x in ids if x in known_ids)) if stato in NEEDS_FACT else []
            if stato in NEEDS_FACT and not ids:
                raise ValueError(f"{lid} {target['local']}: «{stato}» senza un fatto del caso")
            seen[target["local"]] = {"stato": stato, "fatti": ids}
        missing = [e["local"] for e in line["elements"] if e["local"] not in seen]
        if missing:                 # 79.19.39.2: kept -- those elements keep the records' verdicts (elements_from)
            missing_elements[lid] = missing
        got[lid] = seen
    if not got:
        raise ValueError("nessuna linea letta")
    # 79.19.39.2 (Flav, 8 Dec): a partial reply is read -- the lines it answers replace the records' verdicts, the
    # others keep them (on the card, 3 of 5 replies on two or more lines answered L1 alone)
    absent = [lid for lid in by_id if lid not in got]
    return {"lines": got, "bad_fact_ids": bad, "missing_lines": absent, "missing_elements": missing_elements}


def elements_from(lines: Sequence[Dict[str, Any]], data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{article: [the element as the writer reads it -- «elemento», «id», «esito» (the call's stato), «cita_fatti»,
    «origine» ORIGIN, «record_esito» the records' verdict it replaces]} in the line's order."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for line in lines:
        read = data["lines"].get(line["id"])
        if read is None:            # 79.19.39.2: a line the reply left out -- its records' verdicts stand
            continue
        out[line["article"]] = [
            ({**{k: v for k, v in e.items() if k not in ("local", "esito", "cita_fatti", "origine")},
              "esito": read[e["local"]]["stato"], "cita_fatti": read[e["local"]]["fatti"], "origine": ORIGIN,
              "record_esito": str(e.get("esito") or "")} if e["local"] in read else
             # 79.19.39.2: an element the reply left out keeps its record's verdict
             {**{k: v for k, v in e.items() if k != "local"}, "esito": str(e.get("esito") or ""),
              "origine": _LS().RECORD_ORIGIN, "record_esito": str(e.get("esito") or "")})
            for e in line["elements"]]
    return out


def _entry(attempt: int, got: Dict[str, Any]) -> Dict[str, Any]:
    out = {"attempt": attempt, "status": got["status"], "seconds": got["seconds"], "error": got["error"]}
    if got["status"] != _A().OK:
        out.update({k: got.get(k) for k in ("reply", "finish_reason", "max_tokens") if got.get(k) is not None})
    for k in ("tokens_in", "tokens_out"):
        if got.get(k) is not None:
            out[k] = got[k]
    return out


def run(inp: Dict[str, Any], analysis: Optional[Dict[str, Any]], call: Optional[Callable[[List[Any], Dict[str, Any]],
        str]] = None, budget: Optional[float] = None) -> Dict[str, Any]:
    """The call on the step's lines (see above): {"status" (analysis_step's OK / MALFORMED / TIMEOUT / FAILED, NO_INPUT
    with no line holding an element), "error", "elements" {article: [...]} (ok only: the lines the reply answered),
    "lines", "calls", "seconds", "changed", "bad_fact_ids", "missing_lines" / "missing_elements" (79.19.39.2: what a
    partial reply left out, by article)}; logged «line_elements». call: the step's model call (None: analysis_step's default);
    budget: the seconds it may take, the retry inside them (default «seconds»)."""
    A = _A()
    t0 = time.time()
    budget = seconds() if budget is None else max(0.0, min(float(budget), seconds()))
    lines = lines_of(analysis)
    out: Dict[str, Any] = {"status": A.NO_INPUT, "error": "", "elements": {}, "lines": [l["article"] for l in lines],
                           "calls": [], "seconds": 0.0, "changed": 0, "bad_fact_ids": [], "budget_s": round(budget, 1),
                           "missing_lines": [], "missing_elements": {}}
    if lines:
        messages = build_messages(inp, lines)
        known = [str(s.get("id")) for s in inp.get("sentences") or [] if isinstance(s, dict) and s.get("id")]

        def parse(raw: Any) -> Dict[str, Any]:
            return parse_reply(raw, lines, known)
        got = A.call_once(messages, call, budget, attempt=1, kwargs=request_kwargs(), parse=parse)
        out["calls"].append(_entry(1, got))
        if got["status"] != A.OK:           # one retry, the same input, the budget's time left
            left = budget - (time.time() - t0)
            if left > 0:
                got = A.call_once(messages, call, left, attempt=2, kwargs=request_kwargs(), parse=parse)
                out["calls"].append(_entry(2, got))
        out["status"], out["error"] = got["status"], got["error"]
        if got["status"] == A.OK:
            out["elements"] = elements_from(lines, got["data"])
            out["bad_fact_ids"] = got["data"]["bad_fact_ids"]
            out["changed"] = sum(1 for els in out["elements"].values() for e in els
                                 if _same(e["record_esito"]) != _same(e["esito"]))
            # 79.19.39.2: what a partial reply left out (the records' verdicts stand there), by article
            article = {line["id"]: line["article"] for line in lines}
            out["missing_lines"] = [article[x] for x in got["data"].get("missing_lines") or []]
            out["missing_elements"] = {article[k]: v for k, v in (got["data"].get("missing_elements") or {}).items()}
    out["seconds"] = round(time.time() - t0, 3)
    _A()._log("line_elements", {
        "status": out["status"], "error": out["error"], "seconds": out["seconds"], "budget_s": round(budget, 1),
        "lines": {a: [{"id": e.get("id"), "stato": e["esito"], "fatti": e["cita_fatti"], "record": e["record_esito"]}
                      for e in els] for a, els in out["elements"].items()} or out["lines"],
        "changed": out["changed"], "bad_fact_ids": out["bad_fact_ids"],
        "missing_lines": out["missing_lines"], "missing_elements": out["missing_elements"],       # 79.19.39.2
        "calls": [{k: c.get(k) for k in ("attempt", "status", "seconds", "error", "tokens_out")} for c in out["calls"]]})
    return out


def _same(esito: str) -> str:
    """A verdict compared across the two readings: «manca» is the records' «da_provare»."""
    return "da_provare" if esito in ("manca", "da_provare", "") else esito
