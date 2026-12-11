"""79.19.40.23 (DISTINCTION_NOTES: off by default | approved | all): the distinction notes -- legal content the lawyer
supplies (data/distinction_notes.json: id, status, rito, min_groups, title, groups, fetch, text), never written here.

A note applies when the line step's candidates and the records graded 2 or more hold an article of at least
«min_groups» of its «groups» and the case's rito (rito_procedure.rito_of on the held frame's verified matter, else the
text's; «penale_gdp» reads «penale») is one of its «rito». At most MAX_APPLIED notes an answer: the ones matching most
groups (ties: the file's order). «approved» takes the notes whose «status» is «approved» only; «all» the drafts too (a
test copy's setting). A note is shown to the line step before its candidates and to the writer before its material,
under HEADING with RULE (block): an orientation to choose the institute the facts fit -- never cited, quoted or named;
every rule the opinion states still rests on a given article. No check reads it as a source: it is in no list of
given articles, no «known» text, no claims' source.

  prefetch(state, labels)  decompose_records (before the fit): the notes the live records and the decomposition's
                           articles match (no limit: a superset of the answer's) -- their «fetch» articles looked up
                           exactly (the decomposition's graph read), judged by the fit and decomposed like the others
                           (a gated article -- c.p. Libro I, a procedural code -- has a row, no record). Logged
                           distinction_notes_prefetch.
  apply(state, inp)        before the line step: the notes that apply (match); each «fetch» article that is a live
                           record and not refused by the fit (a verified «no», a «no» not verified) a candidate by the
                           road ROAD (line_step), every one handed to the writer (opinion_writer.material, road
                           «distinction_note»; one the graph does not hold skipped and logged there). state
                           «distinction_notes»; logged distinction_notes {applied, skipped, why, rito, candidates,
                           writer}.

  references_out(text)     79.19.40.24 (item 2): the writer's prose without a phrase pointing at the note (an orientation
                           indicated, guidance given, «nota di distinzione»), with a note shown (opinion_writer.write);
                           RULE asks for each rule as the writer's own reasoning on the given articles.

With the switch off nothing is read, nothing changes.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

NOTES_FLAG = "DISTINCTION_NOTES"
OFF, APPROVED, ALL = "off", "approved", "all"
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                    "distinction_notes.json")
MAX_APPLIED = 2
HEADING = "Nota di distinzione (orientamento, non è una fonte)"
# 79.19.40.24 (item 2): the rule stated as the writer's own reasoning on the given articles; the note never named
RULE = ("Usala solo per decidere quale istituto corrisponde ai fatti. Esponi ogni regola come tuo ragionamento sugli "
        "articoli forniti, citando quegli articoli. Non citare la nota, non riportarne le parole e non farvi alcun "
        "riferimento: niente «orientamento indicato», «indicazioni fornite», «nota», «guida» o simili. Chi legge il "
        "parere non sa che esiste.")
ROAD = "nota di distinzione"
EVENT = "distinction_notes"
PREFETCH_EVENT = "distinction_notes_prefetch"
MATERIAL_EVENT = "distinction_notes_material"

_NOTES: List[Dict[str, Any]] = []
_WARNED: Dict[str, bool] = {}


def mode() -> str:
    """off (unset, empty, off / false / no / 0) | approved (approved, or on / true / yes / 1) | all; any other value:
    off, with a warning."""
    raw = str(os.getenv(NOTES_FLAG) or "").strip().lower()
    if raw in ("", OFF, "false", "no", "0"):
        return OFF
    if raw in (APPROVED, "on", "true", "yes", "1"):
        return APPROVED
    if raw == ALL:
        return ALL
    if not _WARNED.get(raw):
        _WARNED[raw] = True
        logger.warning("%s=%r is not off / approved / all: off", NOTES_FLAG, raw)
    return OFF


def enabled() -> bool:
    return mode() != OFF


def notes() -> List[Dict[str, Any]]:
    """Every note of the file, in its order (read once)."""
    if not _NOTES:
        with open(FILE, encoding="utf-8") as fh:
            _NOTES.extend(n for n in json.load(fh) if isinstance(n, dict) and n.get("id"))
    return _NOTES


def norm(label: Any) -> str:
    """An article label as the notes compare it: lower case, no space, dot, hyphen; «legge» as «l»."""
    text = str(label or "").lower().replace("legge", "l")
    return re.sub(r"^art(?:icolo)?\.?\s*", "", re.sub(r"[\s.\-_]", "", text))


def family(rito: Any) -> str:
    """The case's rito as the notes read it: «penale_gdp» -> «penale»."""
    return str(rito or "").strip().lower().split("_")[0]


def case_rito(state: Dict[str, Any]) -> str:
    """The case's rito: rito_procedure.rito_of on the held frame's verified matter, else the case's text; "" none."""
    from . import case_frame, interactive_flow as flow, rito_procedure
    held = case_frame.held(state)
    frame = case_frame._frame(held) if held else {}
    matter = flow.verified_matter({"frame": frame}) if frame else ""
    return family(rito_procedure.rito_of(matter, flow.case_text(state))[0])


def groups_hit(note: Dict[str, Any], have: Iterable[str]) -> int:
    """How many of the note's groups hold an article of «have» (labels, compared normalised)."""
    keys = {norm(x) for x in have}
    return sum(1 for g in note.get("groups") or [] if any(norm(x) in keys for x in g or []))


def match(labels: Iterable[str], rito: str, limit: Optional[int] = MAX_APPLIED,
          which: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(the notes that apply, best first -- at most «limit», None: all; the log {applied, skipped, why, groups, rito}).
    which: the switch's value (mode() when None)."""
    which = mode() if which is None else which
    have = list(labels)
    fam = family(rito)
    fits: List[Tuple[int, int, Dict[str, Any]]] = []
    why: Dict[str, str] = {}
    hits: Dict[str, int] = {}
    for i, note in enumerate(notes()):
        nid = str(note["id"])
        if which != ALL and str(note.get("status") or "") != APPROVED:
            why[nid] = f"stato «{note.get('status') or '-'}»: DISTINCTION_NOTES={which}"
            continue
        ritos = [family(x) for x in note.get("rito") or []]
        if fam not in ritos:
            why[nid] = f"rito del caso «{fam or 'non letto'}», la nota: {', '.join(ritos) or '-'}"
            continue
        n = groups_hit(note, have)
        hits[nid] = n
        need = int(note.get("min_groups") or 1)
        if n < need:
            why[nid] = f"{n} gruppi di {need}"
            continue
        fits.append((n, i, note))
    fits.sort(key=lambda x: (-x[0], x[1]))
    applied = [note for _, _, note in fits] if limit is None else [note for _, _, note in fits[:limit]]
    for _, _, note in fits[len(applied):]:
        why[str(note["id"])] = f"oltre le {limit} note per risposta"
    log = {"applied": [str(n["id"]) for n in applied], "skipped": [x for x in why], "why": why, "groups": hits,
           "rito": fam}
    return applied, log


# 79.19.40.24 (item 2): a reference to the note in the prose -- an orientation, a note, guidance, indications «given»
# (indicato, fornito, ricevuto, dato, suggerito, segnalato, in premessa, sopra), or «nota di distinzione»; never one a
# court, a party or the client gave («... indicato dalla Cassazione», «fornite dal cliente»)
_ART = r"(?:l['’]\s*|la\s+|le\s+|il\s+|lo\s+|gli\s+|i\s+|quest[oaie]\s+|tal[ei]\s+)?"
_NOUN = r"(?:orientament[oi]|indicazion[ei]|not[ae]|guida|linee\s+guida|suggeriment[oi]|istruzion[ei])"
_GIVEN = (r"(?:(?:sopra\s+|qui\s+)?(?:indicat|fornit|ricevut|dat|suggerit|segnalat|propost)[oaie]|in\s+premessa"
          r"|di\s+distinzione)(?!\s+(?:da|dal|dallo|dalla|dalle|dai|dagli|dall['’]))\b")
_REF = rf"{_ART}{_NOUN}\s+{_GIVEN}|\bnot[ae]\s+di\s+distinzione\b"
_LEAD = (r"(?:secondo|come\s+da|conformemente\s+a(?:ll['’]\s*|lla\s+|lle\s+|l\s+|gli\s+|i\s+)?|in\s+linea\s+con|"
         r"coerentemente\s+con|alla\s+luce\s+de(?:ll['’]\s*|lla\s+|lle\s+|l\s+|gli\s+|i\s+)|"
         r"sulla\s+base\s+de(?:ll['’]\s*|lla\s+|lle\s+|l\s+|gli\s+|i\s+)|"
         r"in\s+base\s+a(?:ll['’]\s*|lla\s+|lle\s+|l\s+|gli\s+|i\s+)|seguendo|come\s+(?:indicat|suggerit)[oaie]\s+"
         r"(?:ne(?:ll['’]\s*|lla\s+|lle\s+|l\s+|i\s+|gli\s+)|da(?:ll['’]\s*|lla\s+|lle\s+|l\s+|i\s+|gli\s+)))\s*")
_PHRASE = rf"\b{_LEAD}(?:{_REF})"
_REF_RE = re.compile(_REF, re.IGNORECASE)
_PAREN_RE = re.compile(rf"\s*\((?:[^()]*?)(?:{_REF})(?:[^()]*?)\)", re.IGNORECASE)
_OPENING_RE = re.compile(rf"(^|(?<=[.!?:;]\s)|(?<=\n))(?P<ref>{_PHRASE})\s*,\s*(\w)", re.IGNORECASE)
_BETWEEN_RE = re.compile(rf"\s*,\s*(?P<ref>{_PHRASE})\s*,", re.IGNORECASE)
_INSIDE_RE = re.compile(rf"\s*,\s*(?P<ref>{_PHRASE})\s*(?=\.|;|:|$)", re.IGNORECASE | re.MULTILINE)
_TAIL_RE = re.compile(rf"\s+(?P<ref>{_PHRASE})\s*(?=[.;:]|$)", re.IGNORECASE | re.MULTILINE)
_SENTENCE_RE = re.compile(r"[^.!?\n]*[.!?]?")


def references_out(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """79.19.40.24 (item 2): (the prose without its references to the note, what was removed [{kind, text}]) -- a
    reference in brackets taken out; an opening «Secondo l'orientamento indicato,» taken out and the next word
    capitalised; one between commas or closing a clause taken out; a sentence that still names one taken out whole."""
    removed: List[Dict[str, str]] = []
    if not text or not _REF_RE.search(text):
        return text or "", removed

    def took(kind: str):
        def sub(m: "re.Match") -> str:
            ref = m.groupdict().get("ref") or m.group(0)
            removed.append({"kind": kind, "text": ref.strip(" ,")})
            if kind == "opening":
                return m.group(1) + m.group(m.lastindex).upper()
            return ""
        return sub
    out = _PAREN_RE.sub(took("brackets"), text)
    out = _OPENING_RE.sub(took("opening"), out)
    out = _BETWEEN_RE.sub(took("clause"), out)
    out = _INSIDE_RE.sub(took("clause"), out)
    out = _TAIL_RE.sub(took("clause"), out)
    lines = []
    for line in out.split("\n"):
        kept = []
        for sent in _SENTENCE_RE.findall(line):
            if sent and _REF_RE.search(sent):
                removed.append({"kind": "sentence", "text": sent.strip()})
                continue
            kept.append(sent)
        lines.append(re.sub(r"\s{2,}", " ", "".join(kept)).strip() if kept != [line] else line)
    return "\n".join(lines), removed


def fetch_labels(applied: Sequence[Dict[str, Any]]) -> List[str]:
    """The applied notes' «fetch» articles, each once, in the notes' order."""
    out: List[str] = []
    seen = set()
    for note in applied:
        for x in note.get("fetch") or []:
            if norm(x) and norm(x) not in seen:
                seen.add(norm(x))
                out.append(str(x))
    return out


def block(applied: Sequence[Dict[str, Any]]) -> str:
    """The text the line step and the writer are shown: HEADING, RULE, each note's title and text; "" with none."""
    if not applied:
        return ""
    parts = [f"{HEADING}:\n{RULE}"]
    for note in applied:
        parts.append(f"{str(note.get('title') or '').strip()}\n{str(note.get('text') or '').strip()}")
    return "\n\n".join(parts)


def _log(event: str, data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the answer
        pass


def live_records(state: Dict[str, Any], min_grade: Optional[int] = None) -> List[str]:
    """The live records' labels (graded min_grade or more, when given)."""
    out = []
    for label, rec in (state.get("records") or {}).items():
        if not isinstance(rec, dict) or rec.get("dropped"):
            continue
        g = rec.get("grade")
        if min_grade is None or (isinstance(g, int) and g >= min_grade):
            out.append(str(label))
    return out


def prefetch(state: Dict[str, Any], wanted: Sequence[str]) -> List[str]:
    """decompose_records: the «fetch» articles of every note the live records and the decomposition's articles
    (wanted) match, for the case's rito -- [] with the switch off. state «distinction_prefetch» {notes, articles}."""
    if not enabled():
        return []
    rito = case_rito(state)
    found, _ = match(live_records(state) + [str(x) for x in wanted], rito, limit=None)
    labels = fetch_labels(found)
    state["distinction_prefetch"] = {"notes": [str(n["id"]) for n in found], "articles": labels, "rito": rito}
    if found:
        _log(PREFETCH_EVENT, state["distinction_prefetch"])
    return labels


def apply(state: Dict[str, Any], inp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Before the line step: the notes that apply on the line step's candidates (line_candidates, quiet) and the
    records graded 2 or more; inp «distinction» {block, articles: the «fetch» records the fit did not refuse, ids};
    state «distinction_notes»; logged. None with the switch off (state's key removed) or no input."""
    state.pop("distinction_notes", None)
    if not enabled() or not isinstance(inp, dict):
        return None
    from . import line_step
    with line_step.quiet():
        cands, _ = line_step.line_candidates(inp)
    labels = [c["article"] for c in cands] + [str(g.get("article")) for g in inp.get("graded") or []
                                              if isinstance(g, dict) and isinstance(g.get("grade"), int)
                                              and g["grade"] >= 2]
    rito = case_rito(state)
    applied, log = match(labels, rito)
    wanted = fetch_labels(applied)
    by_norm = {norm(n.get("article")): n for n in inp.get("norms") or [] if isinstance(n, dict)}
    candidates: List[str] = []
    refused: Dict[str, str] = {}
    for x in wanted:
        n = by_norm.get(norm(x))
        if n is None:
            refused[x] = "non è un record (gate della scomposizione, o non letto): solo al redattore"
        elif n.get("fit_no_verified"):
            refused[x] = "giudizio «no» verificato"
        elif line_step.said_no(n):
            refused[x] = "giudizio «no» non verificato"
        else:
            candidates.append(str(n["article"]))
    out = {**log, "candidates": candidates, "not_candidates": refused, "writer": wanted,
           "prefetched": list((state.get("distinction_prefetch") or {}).get("articles") or []),
           "block": block(applied)}
    state["distinction_notes"] = out
    inp["distinction"] = {"block": out["block"], "articles": candidates, "ids": log["applied"]}
    _log(EVENT, {k: v for k, v in out.items() if k != "block"})
    return out


def given_note(state: Dict[str, Any]) -> str:
    """The block the writer is shown ("" with no note applied or the switch off)."""
    if not enabled():
        return ""
    got = state.get("distinction_notes")
    return str(got.get("block") or "") if isinstance(got, dict) else ""


def writer_labels(state: Dict[str, Any]) -> List[str]:
    """The «fetch» articles the writer is handed (opinion_writer.material); [] with the switch off."""
    if not enabled():
        return []
    got = state.get("distinction_notes")
    return [str(x) for x in (got.get("writer") or [])] if isinstance(got, dict) else []
