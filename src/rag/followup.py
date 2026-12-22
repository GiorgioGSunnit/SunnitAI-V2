"""79.19.40 (FOLLOWUP_NARROW, default off): the follow-up on the working set -- opinion path only, any number of turns.

The first turn's material -- the articles the writer was given (full texts, status), the lines with their elements and
the facts that bear on them, the checked rulings, the code-rendered procedural section -- is saved with the session as
the working set (state["working_set"], build). Nothing is removed from it during the session.

Each later message selects a subset (select):
  by code   the articles it names (their number and code; a bare number that one item only carries), the lines it names
            (data «line_words»), an item's rubrica written out;
  by model  free text: one call that returns ids of the working set, or «fuori» when the message asks for something
            the set does not hold (and the sentence of the message that adds or corrects a fact, verified in the
            message). A bare request on named items («approfondisci l'art. …») makes no call.

Inside the set there is no retrieval: the writer receives only the turn's subset (write_subset: opinion_writer's message
with the subset's articles -- full text, status, a line's elements with their facts, the rulings -- and its checks,
unchanged). A sentence that still cites an article outside the subset is removed by code (outside_removed); what is left
is counted (cited_outside_subset: 0).

«fuori», or a named article not in the set: retrieval for the user's question only (expand: interactive_flow.
followup_expand -- the named article read from the graph, the question searched on the primary index), through the
first turn's grading and fit; what passes joins the working set marked with its turn. The answer says it went beyond
the original sources; an article the corpus lacks is said plainly.

A fact the user adds or corrects joins the case (state["additions"]) and the elements of the lines it touches are read
again before writing (reread: interactive_flow.followup_reread). «What must be proved» is answered by code: for each
kept line, the elements marked «manca» (the step's «da provare», with the link's note of what is missing) --
79.19.40.3 (row 203): that list is the writer's material; the answer is the writer's on the kept lines, with their
elements and the client's side from the frame, under one code-printed line on the burden chosen by side; with no side
in the frame the answer asks for it and writes nothing else.

Every answer ends with «Posso approfondire anche: …» (79.19.40.3: at most three items the turn did not treat, the
lines first; nothing when nothing is left). Logged per turn
«followup» {turn, set_size, kept, expanded, added, cited_outside_subset, seconds} (plus how the subset was chosen).

79.19.40.5: one side per conversation (settle_side, state["conversation_side"]) -- read from the frame at the first turn
and kept; a side a message states replaces it; by code a side stands only on its view (SIDE_VIEW: imputato / persona
offesa penal, attore / convenuto civil; views), else it is unknown. Every writer call but the untied article's receives
it. An unknown side is asked for once per conversation, before any writing (ask_side); the reply answers the turn it was
asked on. A line with no text and a penal side's «contestato» elements reach the proof turn's writer.

79.19.40.6 (item 2): the administrative rite's sides are «ricorrente» and «resistente» (SIDE_VIEW: the view
«amministrativo», from the matters, else the posture's family); the same side in the other view's words is carried
over (in_view: an attore on an administrative view is the ricorrente, a ricorrente on a civil one the attore).

79.19.40.12 (E): the tax rite's sides -- «ricorrente» (the taxpayer) and «resistente» (the tax office) on the view
«tributario» (views_of; in_view as on the administrative view); their names and burden by view (data
«ask_side_names_by_view», «burden_of_by_view»; the note's «party_names_by_view»).

The texts the code prints, the prompts and the patterns: data/followup.json (drafts for the lawyer's approval).
"""
import json
import logging
import os
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _enabled
from . import suffixes_full as _suffixes_full

logger = logging.getLogger(__name__)

FLAG = "FOLLOWUP_NARROW"
STATE_KEY = "working_set"
PROCEDURE_ID = "P"
KIND = "followup"                   # the reply's kind (api._INTERACTIVE_ANSWER_KINDS)
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "followup.json")
_DATA: Optional[Dict[str, Any]] = None
MISSING = "da_provare"              # the step's esito of an element the facts do not show: «manca»


def enabled() -> bool:
    return _enabled(FLAG, False)


def config() -> Dict[str, Any]:
    global _DATA
    if _DATA is None:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _DATA = json.load(fh)
    return _DATA


def _answers() -> Dict[str, Any]:
    return config().get("answers") or {}


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails a turn
        pass
    logger.info("%s: %s", event, json.dumps(data, ensure_ascii=False, default=str)[:2000])


def _fold(text: str) -> str:
    """Lower case, accents out, every run of non-letters one space."""
    text = unicodedata.normalize("NFKD", str(text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _key(label: str) -> Tuple[str, str]:
    from .interactive_flow import _key as key_, _parse_label
    return key_(_parse_label(label))


# --- the working set ----------------------------------------------------------------------------------------------------

def held(state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The session's working set (None: none saved -- the first turn ran without the flag, or wrote no opinion)."""
    ws = (state or {}).get(STATE_KEY)
    return ws if isinstance(ws, dict) and isinstance(ws.get("items"), list) and ws["items"] else None


def element_items(state: Dict[str, Any], label: str) -> List[Dict[str, Any]]:
    """A line's elements as the step holds them (state["analysis_step"]: its analysis, the civil part's) --
    [{id, testo, esito, fatti [the case sentences that bear on it], manca (the link's note of what is missing)}]; the
    facts: the element's own cited S-ids, else its record requisite's supporting and contradicting ones."""
    from . import opinion_writer
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    found: Optional[List[Any]] = None
    for analysis in (step.get("analysis"), (step.get("civil") or {}).get("analysis")):
        for k, v in ((analysis or {}).get("elementi") or {}).items() if isinstance(analysis, dict) else []:
            if _key(str(k)) == _key(label) and found is None:
                found = list(v or [])
    said = opinion_writer.sentence_texts(state)
    rec = (state.get("records") or {}).get(label) or {}
    reqs = {str(r.get("id")): r for r in rec.get("requisites") or [] if isinstance(r, dict)}
    out = []
    if not found:               # 79.19.40.1: a line the step gave no elements -- its record's requisites, as linked
        for r in rec.get("requisites") or []:
            if not isinstance(r, dict) or not str(r.get("text") or "").strip():
                continue
            status = str(r.get("status") or "")
            ids = [str(x) for x in list(r.get("supporting") or []) + list(r.get("contradicting") or [])]
            out.append({"id": str(r.get("id") or ""), "testo": " ".join(str(r["text"]).split()),
                        "esito": "provato" if status == "provato" else "escluso" if status == "non risulta" else MISSING,
                        "fatti": [said[i] for i in dict.fromkeys(ids) if said.get(i)],
                        "manca": " ".join(str(r.get("missing") or "").split())})
        return out
    for e in found or []:
        if not isinstance(e, dict):
            continue
        req = reqs.get(str(e.get("id"))) or {}
        ids = [str(x) for x in e.get("cita_fatti") or []] or \
            [str(x) for x in list(req.get("supporting") or []) + list(req.get("contradicting") or [])]
        out.append({"id": str(e.get("eid") or e.get("id") or ""),
                    "testo": " ".join(str(e.get("elemento") or e.get("testo") or "").split()),
                    "esito": str(e.get("esito") or MISSING),
                    "fatti": [said[i] for i in dict.fromkeys(ids) if said.get(i)],
                    "manca": " ".join(str(req.get("missing") or "").split())})
    return out


def element_lines(items: Sequence[Dict[str, Any]], missing: bool = False, open_label: Any = "") -> List[str]:
    """The elements as the writer reads them: «- <element>: provato (fatti: «…»; «…»)», «… : da provare». missing
    (79.19.40.3, «what must be proved»): a «da provare» element with the link's note of what is missing.
    79.19.40.4: open_label -- how an open element is labelled for the side (an accused: what the prosecution still has
    to prove), in place of «da provare». 79.19.40.5: open_label may be {esito: label} -- a penal side's «contestato»
    element is open too (the prosecution still proves it): labelled as such, with its note of what is missing."""
    from . import opinion_writer
    facts = str((config().get("labels") or {}).get("facts") or " (fatti: {facts})")
    labels = dict(open_label) if isinstance(open_label, dict) else ({MISSING: open_label} if open_label else {})
    out = []
    for e in items or []:
        esito = str(e.get("esito") or MISSING)
        word = labels.get(esito) or opinion_writer.ESITI.get(esito, esito.replace("_", " "))
        quoted = "; ".join(f"«{f}»" for f in e.get("fatti") or [])
        note = str((config().get("labels") or {}).get("missing") or "").format(note=str(e["manca"]).rstrip(" .")) \
            if missing and (esito == MISSING or esito in labels) and e.get("manca") else ""
        out.append(f"- {str(e.get('testo') or '')[:opinion_writer.ELEMENT_CHARS]}: {word}"
                   + (facts.format(facts=quoted) if quoted else "") + note)
    return out


def build(state: Dict[str, Any], texts: Sequence[Dict[str, Any]], rendered: str,
          procedure_input: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The first turn's working set, from the writer's own annotated texts (opinion_writer.write's, whole) -- one item
    per article with a text, and per line (a line whose text the writer could not be given keeps its elements):
    {id (L<n> a line, A<n> any other), label, rubrica, text, status, tier, line (its kind, "" for none), elements,
    passages, sources, turn 1}; «procedure» the rendered procedural section (id P). Saved in state["working_set"]."""
    from . import opinion_note
    kinds = {a: k for k, a in opinion_note.state_lines(state)}
    by_key = {_key(a): k for a, k in kinds.items()}
    items: List[Dict[str, Any]] = []
    n_line = n_art = 0
    seen = set()
    for t in texts or []:
        label = str(t.get("label") or "")
        kind = by_key.get(_key(label), "") if label else ""
        if not label or _key(label) in seen or not (t.get("text") or kind):
            continue
        seen.add(_key(label))
        if kind:
            n_line += 1
        else:
            n_art += 1
        items.append({"id": f"L{n_line}" if kind else f"A{n_art}", "label": label,
                      "rubrica": str(t.get("rubrica") or "").strip(), "text": str(t.get("text") or ""),
                      "status": str(t.get("status") or ""), "tier": str(t.get("tier") or ""), "line": kind,
                      "elements": element_items(state, label) if kind else [],
                      "passages": [{k: p.get(k) for k in ("estremi", "text", "frase", "fatto") if p.get(k)}
                                   for p in t.get("passages") or [] if isinstance(p, dict)],
                      "sources": bool(t.get("sources")), "turn": 1})
    ws = {"turn": 1, "items": items, "procedure": (rendered or "").strip(), "log": []}
    if procedure_input:         # 79.19.40.2: what the section was rendered from (interactive_flow.followup_procedure)
        ws["procedure_input"] = procedure_input
    state[STATE_KEY] = ws
    _log("followup_set", {"turn": 1, "set_size": len(items), "lines": [i["label"] for i in items if i["line"]],
                          "articles": [i["label"] for i in items if not i["line"]],
                          "procedure": bool(ws["procedure"])})
    return ws


def lines_of(ws: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [i for i in ws.get("items") or [] if i.get("line")]


def _rubrica(item: Dict[str, Any]) -> str:
    return str(_answers().get("rubrica") or ", {rubrica}").format(rubrica=item["rubrica"].rstrip(".")) \
        if item.get("rubrica") else ""


def _line_name(kind: str) -> str:
    from . import opinion_note
    return str((opinion_note.data().get("line_names") or {}).get(kind) or kind.replace("_", " "))


# --- the turn's subset --------------------------------------------------------------------------------------------------

_BARE_ART_RE = re.compile(r"\bart(?:t|icol[oi])?\.?\s*(\d+(?:[-\s]?(?:bis|ter|quater|quinquies|sexies|septies|octies|"
                          r"novies|decies))?)", re.IGNORECASE)


# 79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL): the same with the shared full list (suffixes_full.ALT)
_BARE_ART_FULL_RE = re.compile(r"\bart(?:t|icol[oi])?\.?\s*(\d+(?:[-\s]?(?:" + _suffixes_full.ALT + r"))?)", re.IGNORECASE)


def named(message: str, ws: Dict[str, Any]) -> Dict[str, Any]:
    """What the message names, by code: {"ids" (the set's items: an article by number and code, a bare number one item
    only carries, a line by its words, an item by its rubrica written out, the procedural section by its name),
    "missing" (the articles it names that the set does not hold, as labels), "rest" (the message's words once every
    name and the request words are out)}."""
    from . import citations
    cfg = config()
    items = ws.get("items") or []
    by_key = {_key(i["label"]): i for i in items}
    ids: List[str] = []
    missing: List[str] = []
    rest = " " + _fold(message) + " "

    def take(item_id: str) -> None:
        if item_id not in ids:
            ids.append(item_id)
    spans: List[str] = []
    for pos, ref in citations.article_cites(message or ""):
        label = citations.label(ref)
        item = by_key.get(_key(label))
        if item is not None:
            take(item["id"])
        elif str(ref[1] or "").strip():
            if label not in missing:
                missing.append(label)
        spans.append(str(ref[0]))
    known_numbers = {str(n) for n in spans}
    full = _suffixes_full.on()      # 79.19.40.55.1 (Repair 3): «novies» read as «nonies»
    for m in (_BARE_ART_FULL_RE if full else _BARE_ART_RE).finditer(message or ""):     # «l'art. 1490», no code: the
        number = re.sub(r"\s+", "-", m.group(1).lower())                              # one item with that number
        if full:
            number = _suffixes_full.canonical_text(number)
        if number in known_numbers:
            continue
        same = [i for i in items if _key(i["label"])[0].lower() == number]
        if len(same) == 1:
            take(same[0]["id"])
            spans.append(number)
    for kind, words in (cfg.get("line_words") or {}).items():
        for w in words:
            if f" {_fold(w)} " in rest:
                for i in items:
                    if i.get("line") == kind:
                        take(i["id"])
                rest = rest.replace(f" {_fold(w)} ", " ")
    floor = int(cfg.get("rubrica_min_chars") or 8)
    for i in sorted(items, key=lambda x: -len(x.get("rubrica") or "")):
        r = _fold(i.get("rubrica"))
        if len(r) >= floor and f" {r} " in rest:
            take(i["id"])
            rest = rest.replace(f" {r} ", " ")
    procedure = False
    for w in cfg.get("procedure_words") or []:
        if ws.get("procedure") and f" {_fold(w)} " in rest:
            procedure = True
            rest = rest.replace(f" {_fold(w)} ", " ")
    drop = {_fold(w) for w in cfg.get("request_words") or []} | {_fold(s) for s in spans}
    codes = {"c", "p", "cc", "cp", "cpc", "cpp", "cpa", "cod", "civ", "pen", "proc", "codice", "civile", "penale",
             "procedura", "bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "comma", "co", "n",
             "lgs", "d", "l", "legge", "decreto"}
    left = [w for w in rest.split() if w not in drop and w not in codes and not w.isdigit()]
    return {"ids": ids + ([PROCEDURE_ID] if procedure else []), "missing": missing, "rest": left}


def proof_asked(message: str) -> bool:
    return any(re.search(p, message or "", re.IGNORECASE) for p in config().get("proof_patterns") or [])


def fact_opened(message: str) -> str:
    """The fact of a message that opens with an adding or correcting word (data «fact_openers»), else ""."""
    m = re.match(str(config().get("fact_openers") or r"(?!)"), message or "", re.IGNORECASE)
    return " ".join((message or "")[m.end():].split()).strip(" .") if m else ""


def select_messages(message: str, ws: Dict[str, Any]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    cfg = config()
    labels = cfg.get("labels") or {}
    rows = []
    for i in ws.get("items") or []:
        tpl = labels.get("line") if i.get("line") else labels.get("article")
        rows.append(str(tpl).format(id=i["id"], name=_line_name(i.get("line") or ""), article=i["label"],
                                    rubrica=_rubrica(i)))
    if ws.get("procedure"):
        rows.append(str(labels.get("procedure")).format(id=PROCEDURE_ID))
    human = f"{labels.get('message')}:\n{(message or '').strip()}\n\n{labels.get('set')}:\n" + "\n".join(rows)
    return [SystemMessage(content="\n".join(cfg.get("prompt_select") or [])), HumanMessage(content=human)]


def _select_call(messages: List[Any], max_tokens: int) -> str:
    """The mapping call: thinking not asked, temperature 0 (deterministic_calls, as the fit's)."""
    from . import defensive_generation as dg, deterministic_calls
    return str(dg._call_chat(messages, max_tokens=max_tokens, **deterministic_calls.sampling(0)) or "")


def parse_selection(reply: str, ws: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
    """The mapping reply read strictly: one JSON object (a ```json fence the only wrapping) -- {"ids" (those of the
    set, in the set's order; an unknown id dropped, listed «bad_ids»), "fuori", "fatto" (kept only when the message
    holds it word for word, three words or more)}; None when it is no such object."""
    text = (reply or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        got = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(got, dict) or not isinstance(got.get("ids", []), list):
        return None
    known = [i["id"] for i in ws.get("items") or []] + ([PROCEDURE_ID] if ws.get("procedure") else [])
    said = [str(x).strip().upper() for x in got.get("ids") or []]
    ids = [k for k in known if k in said]
    fact = " ".join(str(got.get("fatto") or "").split()).strip(" .")
    if fact and not (len(fact.split()) >= 3 and _fold(fact) in _fold(message)):
        fact = ""
    return {"ids": ids, "bad_ids": [x for x in said if x not in known], "fuori": bool(got.get("fuori")) and not ids,
            "fatto": fact}


def select(message: str, ws: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None
           ) -> Dict[str, Any]:
    """The turn's subset: {"ids", "missing" (named articles the set lacks), "fuori", "fact", "proof", "how" (code |
    model | fallback), "calls" (0 or 1), "bad_ids"}. By code first (named); the one model call only for free text --
    nothing named, or words left beyond the names and the request words -- and never for «what must be proved». A call
    that fails or is unreadable: the named items, else every line (how «fallback»), never «fuori»."""
    cfg = config()
    got = named(message, ws)
    proof = proof_asked(message)
    fact = fact_opened(message)
    out = {"ids": list(got["ids"]), "missing": list(got["missing"]), "fuori": False, "fact": fact, "proof": proof,
           "how": "code", "calls": 0, "bad_ids": [], "capped": 0}
    bare = len(got["rest"]) <= int(cfg.get("bare_max") or 0)
    if proof or ((out["ids"] or out["missing"]) and (bare or fact)):
        return out
    out["calls"] = 1
    parsed = None
    try:
        parsed = parse_selection((call or _select_call)(select_messages(message, ws),
                                                        int(cfg.get("select_max_tokens") or 200)), ws, message)
    except Exception as exc:        # noqa: BLE001 -- the fallback below
        logger.warning("followup: the mapping call failed: %s", exc)
    if parsed is None:
        out["how"] = "fallback"
        if not (out["ids"] or out["missing"]):
            out["ids"] = [i["id"] for i in lines_of(ws)] or [i["id"] for i in ws.get("items") or []][:1]
        return out
    out["how"] = "model"
    out["bad_ids"] = parsed["bad_ids"]
    known = [i["id"] for i in ws.get("items") or []] + [PROCEDURE_ID]
    # 79.19.40.1: a mapping that returns more than the lines is capped to the lines, by code (what the message names
    # by code stays) -- the set-aside line names the rest
    line_ids = [i["id"] for i in lines_of(ws)]
    mapped = list(parsed["ids"])
    if line_ids and len(mapped) > len(line_ids):
        out["capped"] = len([x for x in mapped if x not in line_ids])
        mapped = line_ids
    out["ids"] = [k for k in known if k in set(out["ids"]) | set(mapped)]
    out["fact"] = fact or parsed["fatto"]
    # a message that states a fact asks for nothing the set lacks: never «fuori» (the first server run searched for one)
    out["fuori"] = parsed["fuori"] and not out["ids"] and not out["missing"] and not out["fact"]
    return out


# --- the answers the code writes ----------------------------------------------------------------------------------------

def side_stated(message: str) -> str:
    """79.19.40.3: the client's role a message states in so many words (data «side_words»: imputato, attore,
    convenuto, persona_offesa), "" for none or for more than one."""
    text = f" {_fold(message)} "
    hit = [role for role, words in (config().get("side_words") or {}).items()
           if any(f" {_fold(w)} " in text for w in words)]
    return hit[0] if len(hit) == 1 else ""


# --- 79.19.40.5: one side per conversation --------------------------------------------------------------------------------

SIDE_KEY = "conversation_side"      # state[SIDE_KEY]: the client's side, read once and kept with the session
# item 2, by code: the view each side stands on -- an accused and a persona offesa only on a penal view, an attore and a
# convenuto only on a civil one; a side that does not fit the opinion's view is unknown
SIDE_VIEW = {"imputato": "penale", "persona_offesa": "penale", "attore": "civile", "convenuto": "civile",
             "ricorrente": "amministrativo", "resistente": "amministrativo"}       # 79.19.40.6 (item 2)
VIEWS = ("penale", "civile", "amministrativo", "tributario")
ADMIN_VIEW = "amministrativo"
# 79.19.40.12 (E): the tax rite's sides are the administrative rite's words -- the ricorrente (the taxpayer) and the
# resistente (the tax office), on the view «tributario» too (views_of); its names and burden by view (data «*_by_view»)
TAX_VIEW = "tributario"
ADMIN_VIEWS = (ADMIN_VIEW, TAX_VIEW)
MORE_VIEWS = {"ricorrente": (TAX_VIEW,), "resistente": (TAX_VIEW,)}
# 79.19.40.6 (item 2): the administrative rite's side and the civil side it is -- one side, each view's words
SAME_SIDE = {"ricorrente": "attore", "resistente": "convenuto"}


def _view_of(matter: str) -> str:
    return "penale" if matter == "penale" else matter if matter in ADMIN_VIEWS else "civile"


def views_of(role: str) -> Tuple[str, ...]:
    """79.19.40.12 (E): the views a side stands on -- SIDE_VIEW's, and the tax view for the ricorrente / resistente."""
    return ((SIDE_VIEW[role],) if role in SIDE_VIEW else ()) + MORE_VIEWS.get(role, ())


def by_view(table: Any, role: str, on: Sequence[str]) -> str:
    """79.19.40.12 (E): a role's entry in a {view: {role: text}} table for the one view of «on» that holds it ("" for
    none or several)."""
    hits = [str(((table or {}).get(v) or {}).get(role) or "") for v in on or ()]
    hits = [h for h in hits if h]
    return hits[0] if len(set(hits)) == 1 else ""


def views(state: Dict[str, Any]) -> List[str]:
    """The views the opinion is written on, «penale» / «civile» / «amministrativo» in that order: the case's matters
    (state["frame_matters"], analysis_step.frame_matters -- «penale», «amministrativo» (79.19.40.6), any other matter a
    civil one); with none, the lines' articles (a penal provision, case_frame.is_penal: penale; any other: civile);
    with no line, the posture's family; [] when nothing says."""
    got = set()
    for m in state.get("frame_matters") or []:
        if isinstance(m, dict) and m.get("matter"):
            got.add(_view_of(str(m["matter"])))
    if not got:
        try:
            from . import case_frame, opinion_note
            for _, article in opinion_note.state_lines(state):
                got.add("penale" if case_frame.is_penal(case_frame.parse_article(article)) else "civile")
        except Exception as exc:        # noqa: BLE001 -- no line read: the posture's family
            logger.warning("followup: the lines' view could not be read: %s", exc)
    if not got:
        family = str((state.get("posture") or {}).get("family") or "")
        if family:
            got.add(_view_of(family))
    return [v for v in VIEWS if v in got]


def fits(role: str, on: Sequence[str]) -> bool:
    """A side fits the views: one of SIDE_VIEW's, on a view it stands on (no view known: nothing contradicts it)."""
    return role in SIDE_VIEW and (not on or any(v in on for v in views_of(role)))


def in_view(role: str, on: Sequence[str]) -> str:
    """79.19.40.6 (item 2): the side in the words of the view it stands on -- an attore / convenuto on an administrative
    view (and no civil one) is the ricorrente / resistente; a ricorrente / resistente on a civil view (and no
    administrative one: the labour rite's ricorrente) the attore / convenuto. Any other role as given."""
    back = {v: k for k, v in SAME_SIDE.items()}
    admin = any(v in on for v in ADMIN_VIEWS)       # 79.19.40.12 (E): the tax view's words are the administrative's
    if role in SAME_SIDE and "civile" in on and not admin:
        return SAME_SIDE[role]
    if role in back and admin and "civile" not in on:
        return back[role]
    return role


def _take(cs: Dict[str, Any], role: str, source: str) -> None:
    role = in_view(role, cs.get("views") or [])
    ok = fits(role, cs.get("views") or [])
    cs.update(role=role if ok else "", source=source, unfit="" if ok or not role else role)


def settle_side(state: Dict[str, Any], read: Optional[Callable[[Dict[str, Any]], str]] = None) -> Dict[str, Any]:
    """The conversation's side, read once -- at the first turn (interactive_flow.opinion_answer, the note), else at the
    first follow-up of a session saved without one -- and kept in state[SIDE_KEY]: {"role" (imputato, persona_offesa,
    attore, convenuto, ricorrente, resistente; "" unknown), "source" (frame | user), "frame" (the frame's own role, read: interactive_flow.
    followup_side), "unfit" (a role dropped as not fitting the views), "views", "asked" (the question asked, once)}.
    A session of 79.19.40.3-.4 keeps the side a message stated (its working set's «side»). Held: returned unchanged."""
    cs = state.get(SIDE_KEY)
    if isinstance(cs, dict) and "role" in cs:
        return cs
    raw = ""
    try:
        if read is None:
            from .interactive_flow import followup_side as read
        raw = str(read(state) or "")
    except Exception as exc:            # noqa: BLE001 -- no side read: unknown
        logger.warning("followup: the client's side could not be read: %s", exc)
    legacy = str((held(state) or {}).get("side") or "")
    cs = {"role": "", "source": "", "frame": raw, "unfit": "", "views": views(state), "asked": False}
    if not legacy:              # 79.19.40.35 (part 8f): a verified role of the case's own rito settles the side
        # 79.19.40.36 (3c): the case's rito however it was established -- the frame's verified one, else any the rules
        # read (the posture's, the intake's, the rito rule on the case's text): the role's own among them settles it
        own, sources = own_rito_views(state)
        role = in_view(raw, cs["views"])
        if verified_role(state, raw) and role in SIDE_VIEW and (not own or set(own) & set(views_of(role))):
            added = [v for v in views_of(role)[:1] if v not in cs["views"]]
            cs["views"] = [v for v in VIEWS if v in set(cs["views"]) | set(added)]
            if added:
                cs["by_role"] = {"role": role, "rito_view": [v for v in own if v in views_of(role)][:1] or own,
                                 "rito_from": sources, "added": added}
    _take(cs, legacy or raw, "user" if legacy else "frame")
    state[SIDE_KEY] = cs
    _log("conversation_side", {"event": "read", **cs})
    return cs


def verified_role(state: Dict[str, Any], role: str) -> bool:
    """79.19.40.35 (part 8f): the role is the case frame's verified «ruolo» (case_frame.bound: a field the frame read
    with a verified quote; an administrative side as the frame's civil word: SAME_SIDE), not a rule's guess."""
    try:
        from . import case_frame
        got = str(case_frame.bound(state, "ruolo") or "")
    except Exception:           # noqa: BLE001 -- no frame read: not verified
        return False
    unknown = "sconosciuto"
    return bool(role) and got not in ("", unknown) and (got == role or SAME_SIDE.get(role) == got)


def own_rito_view(state: Dict[str, Any]) -> str:
    """79.19.40.35 (part 8f): the view of the case's own rito -- the frame's verified rito, else the posture's family,
    else the intake's rito (_view_of); "" when none says."""
    rito = ""
    try:
        from . import case_frame
        rito = str(case_frame.bound(state, "rito") or "")
    except Exception:           # noqa: BLE001 -- no frame: the rules' rito
        rito = ""
    for source in (state.get("posture"), state.get("intake")):
        if rito:
            break
        if isinstance(source, dict):
            rito = str(source.get("family") or source.get("rito") or "")
    rito = "" if rito in ("", "sconosciuto", "unknown") else rito
    return _view_of("penale" if rito.startswith("penale") else rito) if rito else ""


def own_rito_views(state: Dict[str, Any]) -> Tuple[List[str], Dict[str, str]]:
    """79.19.40.36 (3c): (the views of the case's rito, {source: rito}) -- every rito the case's reading established:
    the frame's verified one, the posture's (its rito, else its family), the intake's, the rito rule (intake.rito_rule)
    on the case's text. ([], {}) when none says. 79.19.40.38 (3b): the frame's rito no longer stands alone (a frame
    rito of another view -- a scanned penal notice read «civile» or «tributario» -- left the verified «imputato»
    unfit, the views ['civile']), and the frame's own charge is a source: a penal provision charged
    (case_frame.charges, is_penal) is the penal rito («addebito»)."""
    unknown = ("", "sconosciuto", "unknown")
    try:
        from . import case_frame
        framed = str(case_frame.bound(state, "rito") or "")
    except Exception:           # noqa: BLE001 -- no frame: the rules' rito
        framed = ""
    view = lambda r: _view_of("penale" if r.startswith("penale") else r)      # noqa: E731
    sources: Dict[str, str] = {}
    if framed not in unknown:
        sources["frame"] = framed
    try:
        from . import case_frame
        if any(case_frame.is_penal(case_frame.parse_article(c)) for c in case_frame.charges(state)):
            sources["addebito"] = "penale"
    except Exception:           # noqa: BLE001 -- no charge read
        pass
    for name, source in (("posture", state.get("posture")), ("intake", state.get("intake"))):
        if isinstance(source, dict):
            got = str(source.get("rito") or "")
            got = got if got not in unknown else str(source.get("family") or "")
            if got not in unknown:
                sources[name] = got
    try:
        from . import defensive_generation as dg, intake
        ruled = intake.rito_rule(dg._case_text(str(state.get("text") or ""), str(state.get("request") or "")))[0]
    except Exception:           # noqa: BLE001 -- no rule read
        ruled = ""
    if ruled not in unknown:
        sources["rule"] = ruled
    out = [v for v in VIEWS if v in {view(r) for r in sources.values()}]
    return out, sources


def restate(state: Dict[str, Any], role: str) -> Dict[str, Any]:
    """A side the user states replaces the conversation's (item 1) -- unknown when it does not fit the views (item 2)."""
    cs = settle_side(state)
    was = cs.get("role") or ""
    _take(cs, role, "user")
    _log("conversation_side", {"event": "stated", "stated": role, "was": was, **cs})
    return cs


def side_reply(message: str, ws: Dict[str, Any]) -> bool:
    """79.19.40.5 (item 3): a message that answers the side question and asks nothing new -- no item of the set named,
    no proof asked, no fact opened, at most data «side_reply_max_words» words («non lo so», «preferisco non dirlo»)."""
    got = named(message, ws)
    return not (got["ids"] or got["missing"] or proof_asked(message) or fact_opened(message)) and \
        len(_fold(message).split()) <= int(config().get("side_reply_max_words") or 6)


def ask_side(on: Sequence[str], proof: bool) -> str:
    """The question the code asks once per conversation when the side is unknown (item 3): data «proof_ask_side» on a
    proof turn, «ask_side» on any other; {sides}: the sides that fit the views, in data «ask_side_names»' words.
    79.19.40.6 (item 2): the administrative sides only on an administrative view (no view known: the four others)."""
    names = config().get("ask_side_names") or {}
    sides = [str(by_view(config().get("ask_side_names_by_view"), r, on) or names.get(r) or r) for r in SIDE_VIEW
             if fits(r, on) and (on or SIDE_VIEW[r] != ADMIN_VIEW)]
    joined = (", ".join(sides[:-1]) + str(config().get("ask_side_or") or " o ") + sides[-1]) if len(sides) > 1 \
        else "".join(sides)
    return str(_answers().get("proof_ask_side" if proof else "ask_side") or "").format(sides=joined)


def burden(role: str, on: Sequence[str] = ()) -> Tuple[str, str]:
    """79.19.40.3 (row 203): (the burden's key, its code-printed line) for the client's role -- data «burden_of»
    {role: key} and answers «burden_<key>»: «accusa» for an accused (the proof of the charge is the prosecution's),
    «civile» for a civil party (each side proves the facts of its own claim or exception); ("", "") for no role.
    79.19.40.5: an unknown side on known views -- «ignota», the line of each view (answers «burden_view_<view>»)."""
    key = str(by_view(config().get("burden_of_by_view"), str(role or ""), on) or
              (config().get("burden_of") or {}).get(str(role or "")) or "")
    if key:
        return key, str(_answers().get(f"burden_{key}") or "")
    lines = [str(_answers().get(f"burden_view_{v}") or "") for v in on or ()]
    return ("ignota", " ".join(x for x in lines if x)) if any(lines) else ("", "")


def grouped(labels: Sequence[str]) -> List[str]:
    """The labels by code, in their order: «artt. 903, 904 c.c.», «art. 47 Codice del Consumo 2026»."""
    from .interactive_flow import _parse_label
    by_code: Dict[str, List[str]] = {}
    for label in labels:
        number, code = _parse_label(label)
        by_code.setdefault(code, []).append(number)
    return [("artt. " if len(numbers) > 1 else "art. ") + ", ".join(numbers) + (f" {code}" if code else "")
            for code, numbers in by_code.items()]


def more(ws: Dict[str, Any], kept: Sequence[str]) -> str:
    """79.19.40.3 (row 205): the answer's last line -- «Posso approfondire anche: …» with at most data «more_max»
    (three) items of the working set this turn did not treat, the lines first, then the other articles, then the
    procedural section; "" when nothing is left."""
    a = _answers()
    kept = set(kept)
    rest = [i for i in ws.get("items") or [] if i["id"] not in kept]
    parts = [f"{_line_name(i['line'])} (art. {i['label']})" for i in rest if i.get("line")]
    parts += [f"l'art. {i['label']}" for i in rest if not i.get("line")]
    if ws.get("procedure") and PROCEDURE_ID not in kept:
        parts.append(str(a.get("more_procedure") or ""))
    parts = [p for p in parts if p][:int(config().get("more_max") or 3)]
    if not parts:
        return ""
    return re.sub(r"\.\.$", ".", str(a.get("more")).format(items="; ".join(parts)))     # «… c.c.» ends it


# --- the writer on the subset -------------------------------------------------------------------------------------------

def subset_texts(items: Sequence[Dict[str, Any]], missing: bool = False, open_label: Any = ""
                 ) -> List[Dict[str, Any]]:
    """The subset as opinion_writer's message reads it (article_block): label, rubrica, text, status, a line's
    elements with their facts, the rulings' passages. No group («tier»): the turn has no «Possibili».
    79.19.40.5 (item 6): a line the first turn could not give its text keeps its place -- data labels «text_missing»
    stands for the text, so its heading, status and elements reach the writer (opinion_writer.human_message gives
    only texts that have one) and the line counts as given (a sentence citing it is not removed)."""
    out = []
    for i in items:
        text = i.get("text") or ""
        if not text and i.get("line"):
            text = str((config().get("labels") or {}).get("text_missing") or "")
        t = {"label": i["label"], "rubrica": i.get("rubrica") or "", "text": text,
             "status": i.get("status") or "", "chars": len(i.get("text") or "")}
        if i.get("line") and i.get("elements"):
            t["elements"] = element_lines(i["elements"], missing, open_label)
        if i.get("passages"):
            t["passages"] = [dict(p) for p in i["passages"]]
            if i.get("sources"):
                t["sources"] = True
        out.append(t)
    return out


def step_view(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The step's analysis as opinion_writer.checks reads a verified view ({"analysis", "parts"}); None without one."""
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    if not isinstance(step.get("analysis"), dict):
        return None
    civil = (step.get("civil") or {}).get("analysis")
    return {"analysis": step["analysis"],
            "parts": [{"matter": "civile", "analysis": civil}] if isinstance(civil, dict) else []}


def outside(text: str, allowed: Sequence[str]) -> List[str]:
    """The articles the text cites that are not among allowed (labels), each once, in the text's order."""
    from . import citations
    keys = {_key(x) for x in allowed}
    out: List[str] = []
    for ref in citations.article_refs(text or ""):
        label = citations.label(ref)
        if _key(label) not in keys and label not in out:
            out.append(label)
    return out


def without_outside(text: str, allowed: Sequence[str]) -> Tuple[str, List[Dict[str, Any]]]:
    """The text without the sentences that cite an article outside allowed (opinion_writer's sentence split, paragraph
    by paragraph; a paragraph left empty goes): (text, [{articles, sentence}])."""
    from . import opinion_writer
    removed: List[Dict[str, Any]] = []
    paragraphs = []
    for para in re.split(r"\n\s*\n", text or ""):
        if not outside(para, allowed):
            paragraphs.append(para)             # as written
            continue
        kept = []
        for s in opinion_writer._sentences(para):
            out = outside(s, allowed)
            if out:
                removed.append({"articles": out, "sentence": s.strip()[:300]})
            else:
                kept.append(s.strip())
        if any(kept):
            paragraphs.append(" ".join(x for x in kept if x))
    return ("\n\n".join(paragraphs) if removed else text), removed


_EMPTY_ITEM_RE = re.compile(r"^[ \t]*(?:\d+[.)]|[-*•])[ \t]*$\n?", re.MULTILINE)


def without_empty_items(text: str) -> str:
    """The text without the list markers a removed sentence left alone on their line («2.», «-»)."""
    return re.sub(r"\n{3,}", "\n\n", _EMPTY_ITEM_RE.sub("", text or ""))


def _d_proof(role: str) -> Dict[str, Any]:
    """79.19.40.4: the proof turn's texts for the client's role (data «proof» by the burden's key: «system», «task»,
    «open»); {} for a key with none (the civil side: prompt_proof and the user's own question). 79.19.40.5: an unknown
    side -- data «proof».«ignota» (no side assumed, the user's own question)."""
    got = (config().get("proof") or {}).get(burden(role)[0] or "ignota")
    return got if isinstance(got, dict) else {}


def defence_burden(text: str) -> List[str]:
    """79.19.40.4 (count only, nothing removed): the sentences of a proof reply for an accused that put a proof on
    the defence or the accused -- one that says so in so many words (data «defence_burden».explicit: «spetta alla
    difesa», «l'imputato deve dimostrare»), or one with an impersonal proving phrase (.impersonal: «è necessario
    dimostrare», «resta da provare che») that does not name the prosecution as the one proving (.prosecution)."""
    from . import opinion_writer
    cfg = config().get("defence_burden") or {}

    def hit(key: str, sentence: str) -> bool:
        return any(re.search(p, sentence, re.IGNORECASE) for p in cfg.get(key) or [])
    out = []
    for para in re.split(r"\n\s*\n|\n(?=\s*(?:\d+[.)]|[-*•]))", text or ""):
        for sentence in opinion_writer._sentences(para):
            if hit("explicit", sentence) or (hit("impersonal", sentence) and not hit("prosecution", sentence)):
                out.append(" ".join(sentence.split()))
    return out


def write_subset(state: Dict[str, Any], ws: Dict[str, Any], items: Sequence[Dict[str, Any]], procedure: bool,
                 message: str, call: Optional[Callable[[List[Any], int], str]] = None, bare: bool = False,
                 proof_role: str = "", side_role: Optional[str] = None, proof: bool = False) -> Dict[str, Any]:
    """The turn's answer on its subset only: opinion_writer's message (the case with its precisazioni, the subset's
    articles, the procedural section only when it is in the subset) with the user's question under it; one call; the
    writer's checks unchanged (opinion_writer.checks, the procedibilità reconciliation, the repeated rulings); then
    every sentence citing an article outside the subset removed. {"text", "raw", "error", "checks", "given",
    "outside_removed", "cited_outside_subset", "prompt_chars", "call_s"}. 79.19.40.2: bare -- an article the fit
    did not tie to the facts: the call receives the article's text and the user's question only (no case, no facts,
    no lines, no procedural section; data «prompt_untied»); the same checks and guard, on that text. 79.19.40.3 (row
    203): proof_role -- «what must be proved»: the kept lines' texts, their elements with states, facts and what is
    missing, and the client's side (label «side», under the case); data «prompt_proof». 79.19.40.5 (item 1): every
    call but the bare one receives the conversation's side (side_role; "" unknown: labels «side_unknown»); proof --
    the proof turn on any side, an unknown one too (proof_role, as before, sets both)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import interactive_flow as flow, opinion_writer as W
    cfg = config()
    if proof_role:
        proof, side_role = True, proof_role
    d_proof = _d_proof(side_role or "") if proof else {}
    texts = subset_texts(items, missing=proof, open_label=d_proof.get("open") or "")
    given = [t["label"] for t in texts if t.get("text")]
    rendered = str(ws.get("procedure") or "") if procedure and not bare else ""
    case = "" if bare else flow.case_text(state)
    reference = "" if bare else W.reference_date(state)
    sources = W.given_rulings(texts)
    question = f"{(cfg.get('labels') or {}).get('question')}:\n{(message or '').strip()}"
    if d_proof.get("task"):             # 79.19.40.4: the side's own task, by code -- not «what must the client prove»
        question = f"{(cfg.get('labels') or {}).get('task')}:\n{d_proof['task']}"
    if bare:
        system = "\n".join(list(cfg.get("prompt_untied") or []) + [W.NO_RULINGS_RAIL])
        human = f"{W.ARTICLES_HEADING}:\n\n" + "\n\n".join(W.article_block(t) for t in texts if t.get("text")) + \
            f"\n\n{question}"
    else:
        system = "\n".join(list((d_proof.get("system") or cfg.get("prompt_proof")) if proof
                                else cfg.get("prompt_system") or []) + [
            W.SYSTEM_RAILS, W.DATES_RULE, W.RULINGS_RAIL if sources else W.NO_RULINGS_RAIL])
        side = ""
        if side_role is not None:       # 79.19.40.5 (item 1): every kind -- a line, a question, the proof
            labels = cfg.get("labels") or {}
            side = "\n\n" + str(labels.get("side") or "").format(
                side=by_view(cfg.get("side_names_by_view"), side_role, (state.get(SIDE_KEY) or {}).get("views") or [])
                or (cfg.get("side_names") or {}).get(side_role) or labels.get("side_unknown") or "")
        human = W.human_message(case, texts, rendered, "", reference)
        if not (rendered or "").strip() and W.procedure_unavailable(state):     # 79.19.40.12 (F)
            human += f"\n\n{W.PROCEDURE_HEADING}:\n{W.PROCEDURE_NONE_WRITER}"
        human += f"{side}\n\n{question}"
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    raw, error = "", ""
    t0 = time.time()
    try:
        raw = str((call or W._default_call)(messages, int(cfg.get("max_tokens") or 1500)) or "")
    except Exception as exc:        # noqa: BLE001 -- no answer written: the code says so
        error = f"{type(exc).__name__}: {exc}"[:300]
        logger.warning("followup: the writer's call failed: %s", error)
    call_s = round(time.time() - t0, 1)
    text, log = "", W.empty_log()
    if raw.strip():
        known = case + "\n" + "\n".join(str(t.get("text") or "") for t in texts) + "\n" + (message or "")
        dated = f"{case}\n{rendered}\n{reference}\n{message or ''}" + ("\n" + "\n".join(sources) if sources else "")
        text, log = W.checks(raw, given, rendered, None if bare else step_view(state), known=known, dated=dated, rulings=sources,
                             passages=W.source_passages(texts), rites=() if bare else (state.get("rites") or ()),
                             offences=None if bare else state.get("offence_procedure"),
                             no_terms=not (rendered or "").strip() and bool(W.procedure_unavailable(state)))
        if text and state.get("offence_procedure") and not bare:
            from . import procedural_facts
            log["procedibilita_fixed"] = []
            text = procedural_facts.reconcile_prose(text, state["offence_procedure"], log["procedibilita_fixed"])
        if text:
            passages = [str(p.get("text") or "") for t in texts for p in t.get("passages") or []]
            text, log["repetition_removed"] = W.repeated_rulings(text, sources, passages,
                                                                 [str(t.get("text") or "") for t in texts])
    from . import citations
    allowed = list(given) + [citations.label(r) for r in citations.article_refs(rendered)]
    text, removed = without_outside(text, allowed)
    text = without_empty_items(text)
    # 79.19.40.14 (item 4a): one line per removal, with the session -- the writer's checks' and the subset's own
    log["removals"] = W.removal_entries(log) + [
        {"check": "outside_removed", "reason": "articolo fuori dai testi di questo turno: " + ", ".join(
            str(x) for x in r.get("articles") or []), "text": str(r.get("sentence") or "")[:300]} for r in removed]
    W.log_removals(log["removals"], "followup")
    return {"text": text.strip(), "raw": raw, "error": error, "checks": log, "given": given,
            "outside_removed": removed, "cited_outside_subset": outside(text, allowed),
            "prompt_chars": len(system) + len(human), "call_s": call_s}


# --- the turn -----------------------------------------------------------------------------------------------------------

def add_items(ws: Dict[str, Any], rows: Sequence[Dict[str, Any]], turn: int) -> List[Dict[str, Any]]:
    """What the turn's retrieval passed joins the working set, marked with its turn: rows [{label, rubrica, text,
    grade, fit}] -- an article the set already holds is not added again. The items added."""
    labels = config().get("labels") or {}
    have = {_key(i["label"]) for i in ws.get("items") or []}
    n = sum(1 for i in ws.get("items") or [] if not i.get("line"))
    added = []
    for r in rows or []:
        if not r.get("label") or not r.get("text") or _key(r["label"]) in have:
            continue
        have.add(_key(r["label"]))
        n += 1
        fit = str(labels.get("added_fit") or "").format(fit=r["fit"]) if r.get("fit") else ""
        how = str(labels.get("added_named") or "") if r.get("grade") is None else \
            str(labels.get("added_grade") or "").format(grade=r.get("grade"))
        item = {"id": f"A{n}", "label": r["label"], "rubrica": str(r.get("rubrica") or "").strip(),
                "text": str(r["text"]), "tier": "", "line": "", "elements": [], "passages": [], "sources": False,
                "status": str(labels.get("added_status") or "").format(turn=turn, how=how, fit=fit),
                "turn": turn, "grade": r.get("grade"), "fit": r.get("fit") or ""}
        ws["items"].append(item)
        added.append(item)
    return added


def untied_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """79.19.40.1: the named articles the fit did not tie to the facts, as items of this turn only (ids X<n>; never
    in the working set) -- the writer reads their text with a status that says so; expand returns them as «untied»."""
    status = str((config().get("labels") or {}).get("untied_status") or "")
    return [{"id": f"X{n}", "label": r["label"], "rubrica": str(r.get("rubrica") or "").strip(), "text": str(r["text"]),
             "status": status, "tier": "", "line": "", "elements": [], "passages": [], "sources": False}
            for n, r in enumerate(rows or [], 1) if r.get("label") and r.get("text")]


def turn(message: str, state: Dict[str, Any], select_call: Optional[Callable] = None,
         write_call: Optional[Callable] = None, reread: Optional[Callable] = None,
         expand: Optional[Callable] = None, procedure: Optional[Callable] = None,
         side: Optional[Callable] = None) -> Dict[str, Any]:
    """One follow-up turn on the session's working set: {"answer", "log", "kept" (items), "written" (write_subset's,
    None when the code wrote the answer)}. reread(state, [line labels]) -> {label: element items} reads the touched
    lines' elements again; expand(state, message, [named labels], free) -> {"rows", "lacking", "abrogated",
    "not_passed", "in_set" [labels]} is the retrieval beyond the set; procedure(state, message, fact) -> {"rendered",
    "changed"} computes the procedural section again with a fact mapped to it alone (79.19.40.2) -- all three given by
    interactive_flow.followup_turn. 79.19.40.5: side(state) reads the frame's side when the session holds none yet
    (settle_side); the conversation's side reaches every writer call; an unknown side is asked for once, before any
    writing -- the turn kept (ws «pending») and answered by the reply that states a side, or by one that asks nothing
    new (side_reply) with the side still unknown."""
    t0 = time.time()
    ws = held(state)
    if ws is None:
        raise ValueError("no working set")
    a = _answers()
    ws["turn"] = n = int(ws.get("turn") or 1) + 1
    # 79.19.40.5 (item 1): one side per conversation -- read from the frame at the first turn and kept; a side the
    # message states replaces it (item 2: unknown when it does not fit the views)
    cs = settle_side(state, side)
    stated = side_stated(message)
    if stated:
        restate(state, stated)
    reply = message
    pending = ws.pop("pending", None)
    legacy = ws.pop("pending_proof", None)              # a session of 79.19.40.3-.4 that asked on a proof turn
    if pending is None and isinstance(legacy, list):
        pending = {"message": "", "sel": {"ids": [x for x in legacy if isinstance(x, str)], "missing": [],
                                          "fuori": False, "fact": "", "proof": True, "how": "code", "calls": 0,
                                          "bad_ids": [], "capped": 0}}
    answered = isinstance(pending, dict) and isinstance(pending.get("sel"), dict) and \
        bool(stated or side_reply(message, ws))
    if answered:                        # the reply to the side question: the turn it was asked on, no mapping call
        sel = dict(pending["sel"])
        message = str(pending.get("message") or message)
    else:
        sel = select(message, ws, select_call)
    side_role = str(cs.get("role") or "")
    # item 3: an unknown side is asked for once per conversation, before anything is written
    ask = not side_role and not cs.get("asked")
    if ask:
        cs["asked"] = True
        ws["pending"] = {"message": message, "sel": sel}
    by_id = {i["id"]: i for i in ws["items"]}
    kept_ids = [] if ask else [x for x in sel["ids"] if x in by_id or x == PROCEDURE_ID]
    head: List[str] = []
    # a fact added or corrected: it joins the case, the lines it touches are read again
    reread_lines: List[str] = []
    recomputed: Optional[Dict[str, Any]] = None
    if not ask and sel["fact"] and kept_ids == [PROCEDURE_ID] and procedure is not None:
        # 79.19.40.2: a fact mapped to the procedural section alone -- the section computed again with it, and printed
        try:
            recomputed = procedure(state, message, sel["fact"]) or None
        except Exception as exc:            # noqa: BLE001 -- the section as it was; the fact still joins the case
            logger.warning("followup: the procedural section's recomputation failed: %s", exc)
        if recomputed is None:
            additions = list(state.get("additions") or [])
            state["additions"] = additions + ([sel["fact"]] if sel["fact"] not in additions else [])
            recomputed = {"rendered": str(ws.get("procedure") or ""), "changed": False, "failed": True}
        else:
            ws["procedure"] = str(recomputed.get("rendered") or "").strip()
        head.append(str(a.get("fact_added_no_line")).format(fact=sel["fact"]))
        head.append(str(a.get("procedure_recomputed" if recomputed.get("changed") else "procedure_unchanged")))
    elif not ask and sel["fact"]:
        additions = list(state.get("additions") or [])
        if sel["fact"] not in additions:
            additions.append(sel["fact"])
        state["additions"] = additions
        touched = [by_id[x] for x in kept_ids if x in by_id and by_id[x].get("line")] or \
            ([] if kept_ids else lines_of(ws))
        if not kept_ids:
            kept_ids = [i["id"] for i in touched]
        if touched and reread is not None:
            try:
                again = reread(state, [i["label"] for i in touched]) or {}
            except Exception as exc:        # noqa: BLE001 -- the elements as they were, said in the log
                logger.warning("followup: the elements' re-read failed: %s", exc)
                again = {}
            for i in touched:
                if i["label"] in again:
                    i["elements"] = again[i["label"]]
                    reread_lines.append(i["label"])
        head.append(str(a.get("fact_added")).format(fact=sel["fact"], lines=", ".join(
            f"art. {x}" for x in reread_lines)) if reread_lines else str(a.get("fact_added_no_line")).format(
            fact=sel["fact"]))
    # beyond the set: «fuori», or a named article the set does not hold
    expanded = not ask and bool(sel["fuori"] or sel["missing"])
    added: List[Dict[str, Any]] = []
    untied: List[Dict[str, Any]] = []
    if expanded:
        got: Dict[str, Any] = {}
        if expand is not None:
            try:
                got = expand(state, message, list(sel["missing"]), bool(sel["fuori"])) or {}
            except Exception as exc:        # noqa: BLE001 -- nothing found: said plainly
                logger.warning("followup: the retrieval beyond the set failed: %s", exc)
                got = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        else:
            got = {"lacking": list(sel["missing"])}
        added = add_items(ws, got.get("rows") or [], n)
        untied = untied_items(got.get("untied") or [])
        by_id = {i["id"]: i for i in ws["items"]}
        by_key = {_key(i["label"]): i for i in ws["items"]}
        for label in got.get("in_set") or []:           # the search found what the set already holds: kept, not added
            item = by_key.get(_key(label))
            if item is not None and item["id"] not in kept_ids:
                kept_ids.append(item["id"])
        kept_ids += [i["id"] for i in added]
        if added:
            verb = (a.get("beyond_verb") or {}).get("one" if len(added) == 1 else "many") or ""
            names = grouped([i["label"] for i in added])
            head.append(str(a.get("beyond")).format(articles=("l'" if len(added) == 1 else "gli ") + "; ".join(names),
                                                    verb=verb))
        for key_, labels_ in (("lacking", got.get("lacking")), ("abrogated", got.get("abrogated")),
                              ("not_in_force", got.get("not_in_force")),        # 79.19.40.13 (item 1)
                              ("not_passed", got.get("not_passed")), ("untied", [i["label"] for i in untied])):
            head += [str(a.get(key_)).format(article=x) for x in labels_ or []]
        if sel["fuori"] and not added and not (got.get("in_set") or []):
            head.append(str(a.get("nothing_found")))
    order = [i["id"] for i in ws["items"]]
    kept_ids = [x for x in order if x in set(kept_ids)] + ([PROCEDURE_ID] if PROCEDURE_ID in kept_ids else [])
    kept = [by_id[x] for x in kept_ids if x in by_id]
    written: Optional[Dict[str, Any]] = None
    written_untied: Optional[Dict[str, Any]] = None
    burden_key = ""
    if ask:                                 # item 3: the question alone -- nothing written, no «Posso …»
        body = ask_side(cs.get("views") or [], bool(sel["proof"]))
    elif recomputed is not None:            # 79.19.40.2: the section itself, by code -- no writer call
        body = f"**{a.get('procedure_title')}**\n\n{ws['procedure']}" if ws.get("procedure") else ""
    elif sel["proof"]:
        lines = [i for i in kept if i.get("line")] or lines_of(ws)
        kept_ids = [x for x in order if x in {i["id"] for i in lines} | set(kept_ids)]
        kept = lines                        # the kept lines are the turn's material: nothing else
        kept_ids = [i["id"] for i in lines]
        # the conversation's side; unknown (asked once already): the burden line of each view, no side assumed
        burden_key, burden_line = burden(side_role, cs.get("views") or [])
        if not lines:
            body = str(a.get("proof_no_lines") or "")
        else:
            if burden_line:
                head.append(burden_line)
            written = write_subset(state, ws, lines, False, message, write_call, side_role=side_role, proof=True)
            body = written["text"] or str(a.get("no_answer"))
    elif kept or untied or PROCEDURE_ID in kept_ids:
        parts = []
        if kept or PROCEDURE_ID in kept_ids:
            written = write_subset(state, ws, kept, PROCEDURE_ID in kept_ids, message, write_call,
                                   side_role=side_role)
            parts.append(written["text"] or str(a.get("no_answer")))
        if untied:
            # 79.19.40.1: a named article the fit did not tie to the facts is answered from its text, this turn only;
            # 79.19.40.2: in a call of its own that receives the article's text and the question, nothing of the case
            written_untied = write_subset(state, ws, untied, False, message, write_call, bare=True)
            parts.append(written_untied["text"] or str(a.get("no_answer")))
        body = "\n\n".join(parts)
    else:
        body = "" if head else str(a.get("nothing_found"))
    answer = "\n\n".join(x for x in ["\n".join(head), body, "" if ask else more(ws, kept_ids)] if x)
    # 79.19.40.11 (item 3, SOURCES_CURRENCY): the sources block of the turn's material -- by code, never the writer's
    src_log: Dict[str, Any] = {}
    sources = ""
    if not ask and (written is not None or written_untied is not None):
        from . import law_currency
        labels = [i["label"] for i in kept if i.get("label")] + [i["label"] for i in untied if i.get("label")]
        try:
            from .interactive_flow import case_text        # 79.19.40.13 (item 1): the case's facts
            sources = law_currency.block_for(labels, (), src_log, case=case_text(state))
        except Exception as exc:        # noqa: BLE001 -- the answer stands without the block
            src_log["error"] = f"{type(exc).__name__}: {exc}"[:200]
        if sources:
            answer = "\n\n".join(x for x in (answer, sources) if x)
    log = {"turn": n, "set_size": len(ws["items"]), "kept": len(kept) + len(untied), "expanded": expanded,
           "added": len(added), "untied": [i["label"] for i in untied], "capped": sel.get("capped") or 0,
           "cited_outside_subset": len((written or {}).get("cited_outside_subset") or [])
           + len((written_untied or {}).get("cited_outside_subset") or []),
           "procedure_recomputed": None if recomputed is None else bool(recomputed.get("changed")),
           "seconds": round(time.time() - t0, 1),
           # beyond the brief's seven: how the subset was chosen and what the turn did
           "how": sel["how"], "select_calls": sel["calls"], "kept_ids": kept_ids, "kept_articles":
               [i["label"] for i in kept], "added_articles": [i["label"] for i in added], "named_missing":
               sel["missing"], "fuori": sel["fuori"], "proof": sel["proof"], "fact": sel["fact"],
           # 79.19.40.5: the side every turn used ("" unknown), who set it, a stated one that did not fit, the question
           "side": side_role, "side_source": str(cs.get("source") or ""), "side_stated": stated,
           "side_unfit": str(cs.get("unfit") or ""), "views": list(cs.get("views") or []), "burden": burden_key,
           "asked_side": ask, "pending_answered": answered,
           "pending_dropped": isinstance(pending, dict) and not answered,
           "reply": reply if answered else "",
           # 79.19.40.4: counted, never removed -- only for an accused's proof reply
           "defence_burden": len(defence_burden((written or {}).get("text") or ""))
           if burden_key == "accusa" and written is not None else None,
           "reread": reread_lines, "outside_removed": len((written or {}).get("outside_removed") or [])
           + len((written_untied or {}).get("outside_removed") or []),
           "writer_called": written is not None or written_untied is not None,
           "sources_block": {**src_log, "block": sources} if src_log or sources else {},
           "writer_error": (written or {}).get("error") or (written_untied or {}).get("error") or ""}
    ws.setdefault("log", []).append({**{k: log[k] for k in ("turn", "set_size", "kept", "expanded", "added",
                                                            "cited_outside_subset", "seconds", "side", "side_source",
                                                            "side_stated", "side_unfit", "asked_side",
                                                            "pending_answered")},
                                     **({"burden": burden_key, "defence_burden": log["defence_burden"]}
                                        if sel["proof"] else {})})
    _log("followup", log)
    return {"answer": answer, "log": log, "kept": kept, "written": written, "written_untied": written_untied}
