"""79.19.40.23 (DISTINCTION_NOTES: off by default | approved | all): the distinction notes -- legal content the lawyer
supplies (data/distinction_notes.json: id, status, rito, min_groups, title, groups, fetch, text), never written here.
79.19.40.27: data/distinction_notes.json holds the short notes (draft); the approved full texts are kept in
docs/lawyer/distinction_notes_approved_2026-12-14.json, never loaded. A law the corpus table does not list resolves to
the loaded document that states its act (loaded_key: its name, its heading, data/loaded_law_acts.json).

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

79.19.40.25: articles compared by identity (number + the law resolved through the corpus table: citation, archive name
with or without its year, alias, a code's sigla or name -- identity, law_key); a «fetch» article read by its record's
label, else by fetch_form (a special law's archive name); unresolved / startup_check: a note's laws the table cannot
resolve, logged once at the API's startup and in match's log; match's order: groups, then the note naming the line
step's best-graded candidate, then the file.

79.19.40.28: two optional fields. «yields_to» (note ids): a note does not apply when a note it names fits (match,
before the limit; its «why» «cede a …», log «yielded»). «lead» (articles the note presents as the line), with NOTE_LEAD
(default true): read with the «fetch» ones (prefetch), and each one a norm of the input set in inp «distinction»
«lead» (apply; logged lead, lead_fit -- the fit's judgment as it is -- and lead_not_held) -- the line step offers it as
a candidate whatever the fit says and lets it be the «linea» (line_step.line_candidates, check_roles). NOTE_LEAD off:
79.19.40.27.

79.19.40.32.1 (NOTE_FACTS_CHECK, default false): of the notes that fit by their articles, only the ones whose
situation the case tells apply -- facts_check, one batched call a case (FACTS_SYSTEM), asked by prefetch and read
by apply through match's «facts»; logged distinction_notes_facts, the note's «why» «controllo dei fatti: …».

79.19.40.35 (part 1, NOTES_FACTS_FIRST, default false, with NOTE_FACTS_CHECK): every note of the case's rito is judged,
whatever its groups; one answered «sì» applies (its articles fetched by prefetch), logged «by» «facts_first».

With the switch off nothing is read, nothing changes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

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


LEAD_FLAG = "NOTE_LEAD"


def note_lead() -> bool:
    """79.19.40.28 (part 2, NOTE_LEAD, default true): an applied note's «lead» articles the corpus holds are offered to
    the line step as candidates and may take the role «linea» whatever the fit's judgment on them (line_step)."""
    from . import feature_flags
    return feature_flags.enabled(LEAD_FLAG, True)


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


# 79.19.40.25 (part 1): an article's identity -- its number and its law resolved through the corpus table
# (data/corpus_expected.json, corpus_laws): the citation («L. 241/1990», «l. 241/1990»), the archive name with or without
# its year («Legge sul Procedimento Amministrativo 2026»), an alias, a code's sigla or name all one law
_LATIN = ("bis|ter|quater|quinquies|sexies|septies|octies|novies|nonies|decies|undecies|duodecies|terdecies|"
          "quaterdecies|quinquiesdecies|sexiesdecies|septiesdecies|octiesdecies|noviesdecies")
_LABEL_RE = re.compile(rf"^\s*(?:art(?:icolo)?\.?\s*)?(\d+(?:\s*-?\s*(?:{_LATIN})\b(?:\.\d+)?)?)\s*(.*)$",
                       re.IGNORECASE)    # 79.19.40.26: a suffixed number's dotted sub-number («473-bis.49 c.p.c.»)
MAIN_CODES = ("cc", "cp", "cpc", "cpp", "cost")      # the codes the corpus table does not list: by their sigla
_LAW_KEYS: Dict[str, str] = {}


def split_label(label: Any) -> Tuple[str, str]:
    """(the article's number -- «21-nonies» --, its law's text) of a label; ("", text) with no number."""
    m = _LABEL_RE.match(str(label or ""))
    if not m:
        return "", str(label or "").strip()
    parts = re.match(r"(\d+)\s*-?\s*([a-z]*)(\.\d+)?", m.group(1).strip(), re.IGNORECASE)
    number = parts.group(1) + (f"-{parts.group(2).lower()}" if parts.group(2) else "") + (parts.group(3) or "")
    return number, m.group(2).strip()


def law_key(text: Any) -> str:
    """The law's key in the corpus table («L. 241/1990», «c.p.a.»), «code:cc» for a main code, "" when the table
    cannot resolve it -- the key itself, an archive name (with or without its year), an alias, a code's name, then
    corpus_laws.law_for (a sigla, an abbreviated citation). Cached per text."""
    from . import corpus_laws
    t = corpus_laws.norm(text)
    if not t:
        return ""
    if t in _LAW_KEYS:
        return _LAW_KEYS[t]
    low = t.lower()
    bare = corpus_laws.without_edition(t).lower()
    exp = corpus_laws.expected()
    found = ""
    for table in (exp.get("laws") or {}, exp.get("codes") or {}):
        for key, spec in table.items():
            names = corpus_laws.archive_names(key)
            if low == str(key).lower() or t in names or bare in {corpus_laws.without_edition(n).lower() for n in names} \
                    or low in {str(a).lower() for a in spec.get("aliases") or []} \
                    or (spec.get("name") and low == str(spec["name"]).lower()):
                found = str(key)
                break
        if found:
            break
    if not found:
        found = corpus_laws.law_for(t)
    if not found:
        from .analysis_step import art_parts
        code = art_parts(f"1 {t}")[1]
        found = f"code:{code}" if code in MAIN_CODES else ""
    if not found:
        found = loaded_key(t)           # 79.19.40.27 (part 3): a loaded document the table does not list
    if len(_LAW_KEYS) > 4096:
        _LAW_KEYS.clear()
    _LAW_KEYS[t] = found
    return found


# 79.19.40.27 (part 3): a law the corpus table does not list, resolved to the loaded document that holds it whatever its
# archive name -- the act a loaded document states (its name, else its heading as the corpus records it: the corpus
# table's «currency» passage, else data/loaded_law_acts.json); key «doc:<its name without the edition, lower case>»
ACTS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "loaded_law_acts.json")
DOC = "doc:"
_KINDS = ((r"d\.?\s?lgs\.?|decreto\s+legislativo(?:\s+n\.)?", "dlgs"),
          (r"d\.?\s?p\.?\s?r\.?|decreto\s+(?:del\s+)?presidente\s+della\s+repubblica", "dpr"),
          (r"d\.?\s?l\.?|decreto[\s-]+legge", "dl"), (r"r\.?\s?d\.?|regio\s+decreto", "rd"), (r"l\.?|legge", "l"))
_KIND_RE = "|".join(f"(?P<{k}>{rx})" for rx, k in _KINDS)
_CITE_RE = re.compile(rf"^\s*(?:{_KIND_RE})\s*(?:n\.\s*)?(\d+)\s*/\s*(\d{{4}})\s*$", re.IGNORECASE)
# the act a document's name states: «(D.Lgs. 472/1997)», «D.Lgs. 10/2026 - …», «… L. 604/1966 2026»
_NAME_ACT_RE = re.compile(rf"(?<![\w.])(?:{_KIND_RE})\s*(?:n\.\s*)?(\d+)\s*/\s*(\d{{4}})\b", re.IGNORECASE)
# its heading: the act after the publisher's line («… Altalex Wolters Kluwer 28/05/2026 Decreto legislativo 16/04/1994,
# n. 297»), or opening the text («DECRETO LEGISLATIVO 31 dicembre 1992 , n. 546», «… Normattiva - Export LEGGE 15 luglio
# 1966 , n. 604») -- never an act the heading only mentions
_HEAD_ACT_RES = (
    re.compile(rf"Altalex\s+Wolters\s+Kluwer\s+\d{{1,2}}/\d{{1,2}}/\d{{4}}\s+(?:{_KIND_RE})\s+\d{{1,2}}/\d{{1,2}}/(\d{{4}}),"
               rf"\s*n\.\s*(\d+)", re.IGNORECASE),
    re.compile(rf"^(?:.{{0,24}}?Normattiva\s+-\s+Export\s+)?(?:{_KIND_RE})\s+\d{{1,2}}[º°]?\s+\w+\s+(\d{{4}})\s*,"
               rf"\s*n\.\s*(\d+)", re.IGNORECASE))
_LOADED: Dict[str, Any] = {}


def _kind(m: "re.Match") -> str:
    return next(k for _, k in _KINDS if m.group(k))


def act_of(text: Any) -> str:
    """A citation of an act as one key: «dlgs 297/1994» for «d.lgs. 297/1994», «Decreto Legislativo n. 297/1994»; ""
    for anything else."""
    m = _CITE_RE.match(str(text or ""))
    return f"{_kind(m)} {int(m.group(len(_KINDS) + 1))}/{m.group(len(_KINDS) + 2)}" if m else ""


def stated_act(name: str, record: Optional[Dict[str, Any]] = None) -> str:
    """The act a loaded document states (act_of's key): its name's, else its heading's (the corpus table's record of it,
    record «source» «text_as_of» «passage»), else data/loaded_law_acts.json's; "" for none."""
    n = len(_KINDS)
    m = _NAME_ACT_RE.search(name)
    if m:
        return f"{_kind(m)} {int(m.group(n + 1))}/{m.group(n + 2)}"
    passage = str((((record or {}).get("source") or {}).get("text_as_of") or {}).get("passage") or "")
    for rx in _HEAD_ACT_RES:
        m = rx.search(passage)
        if m:
            return f"{_kind(m)} {int(m.group(n + 2))}/{m.group(n + 1)}"
    return act_of(_acts_file().get(name, ""))


def _acts_file() -> Dict[str, str]:
    if "file" not in _LOADED:
        try:
            with open(ACTS_FILE, encoding="utf-8") as f:
                _LOADED["file"] = {corpus_laws_norm(k): str(v) for k, v in (json.load(f).get("acts") or {}).items()}
        except (OSError, ValueError):
            _LOADED["file"] = {}
    return _LOADED["file"]


def corpus_laws_norm(name: Any) -> str:
    from . import corpus_laws
    return corpus_laws.norm(name)


def loaded_documents() -> Dict[str, Dict[str, Any]]:
    """{the loaded documents' names (the corpus table's «currency»): {"key": DOC + the name without its edition, lower
    case, "act": stated_act}}, read once."""
    if "docs" not in _LOADED:
        from . import corpus_laws
        out: Dict[str, Dict[str, Any]] = {}
        for name, rec in (corpus_laws.expected().get("currency") or {}).items():
            name = corpus_laws.norm(name)
            if name:
                out[name] = {"key": DOC + corpus_laws.without_edition(name).lower(),
                             "act": stated_act(name, rec if isinstance(rec, dict) else {})}
        _LOADED["docs"] = out
    return _LOADED["docs"]


def loaded_key(text: str) -> str:
    """79.19.40.27 (part 3): DOC + … for a loaded document the corpus table does not list -- the text is its name (with
    or without its edition), or a citation of the act exactly one loaded document holds (editions of one document are
    one); "" otherwise."""
    from . import corpus_laws
    docs = loaded_documents()
    bare = corpus_laws.without_edition(text).lower()
    hit = next((d["key"] for n, d in docs.items() if n.lower() == text.lower() or d["key"] == DOC + bare), "")
    if hit:
        return hit
    act = act_of(text)
    keys = {d["key"] for d in docs.values() if act and d["act"] == act}
    return next(iter(keys)) if len(keys) == 1 else ""


def doc_name(key: str) -> str:
    """The loaded document's name for a DOC key (the first, for several editions); "" for none."""
    return next((n for n, d in loaded_documents().items() if d["key"] == key), "")


def identity(label: Any) -> str:
    """An article as the notes compare it: «<number>|<law_key>»; a law the table cannot resolve: «<number>|raw:» and its
    text normalised (norm) -- the same spelling still matches itself."""
    number, rest = split_label(label)
    key = law_key(rest)
    return f"{norm(number)}|{key}" if key else f"{norm(number)}|raw:{norm(rest)}"


def resolved(label: Any) -> bool:
    """The label's law resolves through the corpus table (or is a main code)."""
    return bool(law_key(split_label(label)[1]))


def fetch_form(label: Any) -> str:
    """The label a «fetch» article is read from the graph by (part 1b): a special law the table resolves -- its number
    and the law's first archive name (the document the graph holds); a code, an unresolved law: the label as written."""
    from . import corpus_laws
    from .defensive_generation import _CODE_PREFIXES
    number, rest = split_label(label)
    key = law_key(rest)
    if key.startswith(DOC):             # 79.19.40.27 (part 3): a loaded document the table does not list
        name = doc_name(key)
        return f"{number} {name}" if number and name else str(label)
    names = corpus_laws.archive_names(key) if key and not key.startswith("code:") and key not in _CODE_PREFIXES else []
    return f"{number} {names[0]}" if number and names else str(label)


def unresolved(notes_: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, List[str]]:
    """{note id: the articles of its groups and «fetch» whose law the corpus table cannot resolve} -- a note whose every
    group is so can never apply."""
    out: Dict[str, List[str]] = {}
    for note in notes() if notes_ is None else notes_:
        labels = [x for g in note.get("groups") or [] for x in g or []] + list(note.get("fetch") or [])
        bad = [str(x) for x in dict.fromkeys(labels) if not resolved(x)]
        if bad:
            out[str(note.get("id"))] = bad
    return out


_STARTUP: Dict[str, Any] = {}


def startup_check() -> Dict[str, List[str]]:
    """At the API's startup (switch on): every note's unresolved laws logged once (a warning per note)."""
    if not enabled() or "done" in _STARTUP:
        return dict(_STARTUP.get("done") or {})
    try:
        got = unresolved()
    except Exception as exc:        # noqa: BLE001 -- the check never stops the startup
        logger.warning("distinction_notes: the notes' laws not checked: %s", exc)
        got = {}
    _STARTUP["done"] = got
    for nid, labels in got.items():
        logger.warning("distinction_notes: note %s names laws the corpus table cannot resolve: %s", nid,
                       ", ".join(labels))
    if got:
        _log("distinction_notes_unresolved", {"notes": got})
    return got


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
    keys = {identity(x) for x in have}          # 79.19.40.25 (part 1a): by number and the law's identity
    return sum(1 for g in note.get("groups") or [] if any(identity(x) in keys for x in g or []))


def note_articles(note: Dict[str, Any]) -> set:
    """79.19.40.25 (part 3): the identities of every article a note names (its groups and its «fetch»)."""
    return {identity(x) for g in note.get("groups") or [] for x in g or []} | \
        {identity(x) for x in note.get("fetch") or []}


def match(labels: Iterable[str], rito: str, limit: Optional[int] = MAX_APPLIED,
          which: Optional[str] = None, best: str = "",
          facts: Optional[Callable[[List[Dict[str, Any]]], Dict[str, str]]] = None
          ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(the notes that apply, best first -- at most «limit», None: all; the log {applied, skipped, why, groups, rito,
    unresolved}). which: the switch's value (mode() when None). 79.19.40.25 (part 3): best first -- more groups matched,
    then a note naming «best» (the line step's best-graded candidate), then the file's order; (part 1c) a note left out
    with laws the corpus table cannot resolve says so in its «why». 79.19.40.32.1 (NOTE_FACTS_CHECK): facts -- asked
    once with the notes that fit by articles and rito, it answers {id: "" | why not} (facts_check); a note with a why
    does not apply («why» «controllo dei fatti: …», log «facts»), before «yields_to» and the limit. None: no check."""
    which = mode() if which is None else which
    have = list(labels)
    fam = family(rito)
    fits: List[Tuple[int, int, int, Dict[str, Any]]] = []
    why: Dict[str, str] = {}
    hits: Dict[str, int] = {}
    lost: Dict[str, List[str]] = {}
    low: List[Tuple[int, int, int, Dict[str, Any]]] = []      # 79.19.40.35 (part 1): of the rito, short of groups
    best_id = identity(best) if best else ""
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
        bad = unresolved([note]).get(nid) or []
        if bad:
            lost[nid] = bad
        if n < need:
            why[nid] = f"{n} gruppi di {need}" + (f" (leggi non risolte dalla tabella del corpus: {', '.join(bad)})"
                                                    if bad else "")
            low.append((n, 0 if best_id and best_id in note_articles(note) else 1, i, note))
            continue
        fits.append((n, 0 if best_id and best_id in note_articles(note) else 1, i, note))
    # 79.19.40.32.1 (NOTE_FACTS_CHECK): of the notes that fit by their articles, only the ones whose situation the
    # case tells -- before «yields_to» and the limit: a refused note takes no place and nothing yields to it
    # 79.19.40.35 (part 1, NOTES_FACTS_FIRST): every note of the case's rito judged in the same call, whatever its
    # groups; a «sì» applies it (by «facts_first»); a failed or unreadable call: 79.19.40.34 for the request
    first = facts is not None and facts_first_on()
    by: Dict[str, str] = {str(f[3]["id"]): "groups" for f in fits}
    fallback = ""
    if first and low:
        judged = [f[3] for f in fits] + [f[3] for f in low]
        told = facts(judged, [str(f[3]["id"]) for f in low])
        if all(told.get(str(n["id"]), FACTS_UNSEEN) in FACTS_NO_REPLY for n in judged):
            fallback = "chiamata fallita" if any(told.get(str(n["id"])) == FACTS_FAILED for n in judged) else \
                "nessuna frase del caso" if any(told.get(str(n["id"])) == FACTS_NO_CASE for n in judged) else \
                "risposta non leggibile"
            _log(FACTS_FIRST_EVENT, {"fallback": fallback, "without_groups": [str(f[3]["id"]) for f in low]})
        else:
            for f in low:
                nid = str(f[3]["id"])
                why.pop(nid, None)
                by[nid] = "facts_first"
                fits.append(f)
    else:
        told = facts([f[3] for f in fits]) if facts is not None and fits else {}
    if facts is not None:
        for f in fits:
            if told.get(str(f[3]["id"]), FACTS_UNSEEN):
                why[str(f[3]["id"])] = FACTS_WHY + told.get(str(f[3]["id"]), FACTS_UNSEEN)
        fits = [f for f in fits if str(f[3]["id"]) not in why]
    # 79.19.40.28 (part 1): a note does not apply when a note its «yields_to» names applies -- before the limit
    fitting = {str(f[3]["id"]) for f in fits}
    yielded = {str(f[3]["id"]): [str(x) for x in f[3].get("yields_to") or [] if str(x) in fitting] for f in fits}
    for nid, over in yielded.items():
        if over:
            why[nid] = "cede a " + ", ".join(f"«{x}»" for x in over)
    fits = [f for f in fits if not yielded.get(str(f[3]["id"]))]
    fits.sort(key=lambda x: (-x[0], x[1], x[2]))
    applied = [f[3] for f in fits] if limit is None else [f[3] for f in fits[:limit]]
    for f in fits[len(applied):]:
        why[str(f[3]["id"])] = f"oltre le {limit} note per risposta"
    log = {"applied": [str(n["id"]) for n in applied], "skipped": [x for x in why], "why": why, "groups": hits,
           "rito": fam, **({"best": best} if best else {}), **({"unresolved": lost} if lost else {}),
           **({"yielded": {k: v for k, v in yielded.items() if v}} if any(yielded.values()) else {}),
           **({"facts": {k: v or "sì" for k, v in told.items()}} if told else {})}
    if first:                   # 79.19.40.35 (part 1): how each applied note came to apply
        log["by"] = {str(n["id"]): by.get(str(n["id"]), "groups") for n in applied}
        if fallback:
            log["facts_first_fallback"] = fallback
    return applied, log


# --- 79.19.40.32.1 (NOTE_FACTS_CHECK, default false): a note applies only when the case tells its situation ------------
# match takes a note on one article shared with the case and the rito -- a note on a dismissal on a case with no
# dismissal, one on a theft in a shop on a case that only lists art. 624 c.p. On: one batched call a case asks, for each
# note that fits by its articles, whether a sentence of the case tells the situation the note treats. Only a note
# answered «sì» with an S-id the case holds stays (match: before «yields_to» and the limit; prefetch reads only its
# articles); a «no», no or an unknown S-id, no answer, a failed call, a case with no sentence: the note does not apply
# and the answer is the one without it. Off: 79.19.40.32, no call.
FACTS_FLAG = "NOTE_FACTS_CHECK"
FACTS_EVENT = "distinction_notes_facts"
FACTS_SYSTEM = (
    "Ricevi le frasi di un caso, numerate S1, S2, …, e alcune note di orientamento, ciascuna con un identificativo (N1, "
    "N2, …), un titolo e un testo. Ogni nota tratta una situazione di fatto precisa e aiuta a scegliere tra gli istituti "
    "che la regolano. Per ciascuna nota rispondi se il caso racconta quella situazione: «sì» solo se un fatto che il "
    "caso descrive è quello di cui la nota tratta (indica la frase S del caso che lo racconta); «no» se il caso racconta "
    "una situazione diversa, anche quando ha in comune con la nota la materia, un articolo di legge o un termine. Che "
    "una norma richiamata dalla nota possa applicarsi al caso non basta: conta il fatto raccontato. Non inventare "
    "identificativi: usa solo quelli ricevuti. Rispondi SOLO con un JSON: [{\"id\": \"N1\", \"riguarda\": \"sì\", "
    "\"frase\": \"S3\"}, {\"id\": \"N2\", \"riguarda\": \"no\", \"frase\": null}, …], un oggetto per ciascuna nota.")
FACTS_TOKENS = (120, 45)        # the rulings check's (rulings.CHECK_TOKENS): a base and so much a note
FACTS_WHY = "controllo dei fatti: "
FACTS_UNSEEN = "non risposto"
FACTS_FAILED = "chiamata fallita"
FACTS_NO_CASE = "nessuna frase del caso"
FACTS_NO_REPLY = (FACTS_UNSEEN, FACTS_FAILED, FACTS_NO_CASE)

# --- 79.19.40.35 (part 1, NOTES_FACTS_FIRST, default false; with NOTE_FACTS_CHECK on, else nothing) -------------------
# A note was judged only when one of its groups was among the graded records -- which depends on the first reading.
# On: every note of the case's rito (and of the status the switch takes) is judged in the one call, whatever its
# groups; a «sì» applies it (prefetch fetches its «fetch» and «lead»; apply as any applied note, log «by»
# «facts_first»); a «no» skips it. min_groups and the groups are still computed and logged and decide nothing else
# then. The call failed, no case sentence, or a reply answering none of the notes: 79.19.40.34 for the request (the
# notes short of groups not applied, logged distinction_notes_facts_first {fallback}).
FACTS_FIRST_FLAG = "NOTES_FACTS_FIRST"
FACTS_FIRST_EVENT = "distinction_notes_facts_first"


# --- 79.19.40.35.1 (NOTE_REQUIRED_FACTS, default false; with NOTE_FACTS_CHECK on, else nothing) ----------------------
# The situation a note treats was judged from its title and text alone. On: a note listed in data/distinction_note_
# facts.json (the facts each note requires, «bozza — da approvare dall'avvocato», as supplied, never edited by code) is
# sent to the same call with its facts (F1, F2, …); the model names, for each, the case's sentence that states it. The
# note applies only when the answer is «sì» with a sentence of the case and every listed fact has a sentence of the case
# (an unknown S-id is no sentence); else why «fatto non enunciato: F…». A note the file does not list: judged as today.
# The file missing or unreadable: as off (logged required_file «illeggibile»). Off: 79.19.40.35, the same call.
REQUIRED_FLAG = "NOTE_REQUIRED_FACTS"
REQUIRED_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                             "distinction_note_facts.json")
REQUIRED_RULE = (
    "Alcune note elencano i «Fatti richiesti» (F1, F2, …). Per una di queste note indica, per ciascun fatto, la frase S "
    "del caso che lo enuncia, oppure null se nessuna frase lo enuncia: un fatto simile, possibile o dedotto non basta. "
    "Rispondi «sì» solo se ogni fatto richiesto ha la sua frase; nell'oggetto di quella nota aggiungi "
    "\"fatti\": {\"F1\": \"S2\", \"F2\": null, …}, una chiave per ciascun fatto.")
REQUIRED_TOKENS = 12            # so much more a listed fact (its key and S-id)
REQUIRED_WHY = "fatto non enunciato: "
REQUIRED_HEAD = "Fatti richiesti (la nota riguarda il caso solo se il caso enuncia ciascuno):"


def required_on() -> bool:
    """NOTE_REQUIRED_FACTS on and NOTE_FACTS_CHECK on (alone it does nothing)."""
    from . import feature_flags
    return feature_flags.enabled(REQUIRED_FLAG) and facts_check_on()


def required_facts() -> Tuple[Dict[str, List[str]], str]:
    """({note id: its required facts}, the file's signature) -- ({}, "") when the file is missing or unreadable."""
    try:
        with open(REQUIRED_FILE, "rb") as fh:
            raw = fh.read()
        data = json.loads(raw.decode("utf-8"))
        notes = data.get("notes") if isinstance(data, dict) else None
        if not isinstance(notes, dict):
            return {}, ""
    except (OSError, ValueError):
        return {}, ""
    out = {str(k): [" ".join(str(x).split()) for x in (v or {}).get("facts") or [] if str(x).strip()]
           for k, v in notes.items() if isinstance(v, dict)}
    return {k: v for k, v in out.items() if v}, hashlib.sha1(raw).hexdigest()[:12]


def required_reply(raw: str, ids: Dict[str, int], known: set) -> Dict[str, Dict[str, str]]:
    """{N-id: {F-id: the S-id the case holds, else ""}} for each note of ids (N-id: its count of facts) the reply
    answers; «fatti» read as an object {"F1": "S2"} or a list [{"id"|"fatto": "F1", "frase": "S2"}]."""
    from .defensive_generation import _json_objects
    out: Dict[str, Dict[str, str]] = {}
    for obj in _json_objects(raw or ""):
        m = re.match(r"\[?\s*(N\d+)\b", str(obj.get("id") or ""), re.IGNORECASE)
        nid = m.group(1).upper() if m else ""
        if nid not in ids or nid in out:
            continue
        got = obj.get("fatti")
        pairs: List[Tuple[Any, Any]] = []
        if isinstance(got, dict):
            pairs = list(got.items())
        elif isinstance(got, list):
            pairs = [(x.get("id") or x.get("fatto"), x.get("frase")) for x in got if isinstance(x, dict)]
        read: Dict[str, str] = {f"F{i}": "" for i in range(1, ids[nid] + 1)}
        for key, frase in pairs:
            fm = re.match(r"\s*F(\d+)\s*$", str(key or ""), re.IGNORECASE)
            fid = f"F{int(fm.group(1))}" if fm else ""
            sids = re.findall(r"\b[Ss]\d+\b", str(frase or ""))
            if fid in read and not read[fid] and sids and sids[0].upper() in known:
                read[fid] = sids[0].upper()
        out[nid] = read
    return out


def facts_first_on() -> bool:
    """NOTES_FACTS_FIRST on and NOTE_FACTS_CHECK on (alone it does nothing)."""
    from . import feature_flags
    return feature_flags.enabled(FACTS_FIRST_FLAG) and facts_check_on()


def facts_check_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FACTS_FLAG)


def facts_message(found: Sequence[Dict[str, Any]], sentences: Sequence[Tuple[str, str]],
                  required: Optional[Dict[str, List[str]]] = None) -> str:
    """79.19.40.35.1: required -- {note id: its facts}; a listed note's block gains REQUIRED_HEAD and F1, F2, …"""
    case = "\n".join(f"{sid} {text}" for sid, text in sentences)
    ids = [f"N{i}" for i in range(1, len(found) + 1)]

    def listed(n: Dict[str, Any]) -> str:
        got = (required or {}).get(str(n.get("id")))
        return ("\n" + REQUIRED_HEAD + "".join(f"\nF{i} {f}" for i, f in enumerate(got, 1))) if got else ""
    blocks = [f"[{nid}] «{str(n.get('title') or '').strip()}»\n{str(n.get('text') or '').strip()}{listed(n)}"
              for nid, n in zip(ids, found)]
    return (f"Frasi del caso:\n{case}\n\nNote da valutare, {len(found)}: un oggetto per ciascuno degli identificativi "
            f"{', '.join(ids)}.\n\n" + "\n\n".join(blocks))


def facts_reply(raw: str, ids: Sequence[str], known: set) -> Dict[str, Tuple[bool, str]]:
    """{N-id: («sì»?, the S-id if the case holds it, else "")} for each note the reply answers (its first object)."""
    from .defensive_generation import _json_objects
    from .rulings import YES
    read: Dict[str, Tuple[bool, str]] = {}
    for obj in _json_objects(raw or ""):
        m = re.match(r"\[?\s*(N\d+)\b", str(obj.get("id") or ""), re.IGNORECASE)
        nid = m.group(1).upper() if m else ""
        if nid not in ids or nid in read:
            continue
        said = " ".join(str(obj.get("riguarda") or "").strip().lower().rstrip(".").split())
        frase = re.findall(r"\b[Ss]\d+\b", str(obj.get("frase") or ""))
        sid = frase[0].upper() if frase else ""
        read[nid] = (said in YES, sid if sid in known else "")
    return read


def _facts_call(messages: List[Any], max_tokens: int) -> str:
    from .defensive_generation import _chat
    return _chat(messages, max_tokens=max_tokens, temperature=0)


def facts_check(state: Dict[str, Any], found: Sequence[Dict[str, Any]],
                without: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """{note id: "" (a sentence of the case tells its situation) | why not} for each note of «found». One call a case:
    the answers are kept in state «distinction_facts» {case: the sentences' signature, said} -- the prefetch asks, the
    choice (apply) reads them, and asks only for a note not yet judged or when the case's sentences changed. A failed
    call is not tried again for that case. Logged distinction_notes_facts per call. 79.19.40.35 (part 1): without --
    the ids of the notes judged with none of their groups among the records (NOTES_FACTS_FIRST); the log gains
    {judged_without_groups, yes_without_groups}."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import interactive_flow as flow
    sents = [(str(x["id"]), str(x.get("text") or "")) for x in state.get("sentences") or flow.case_sentences(state)
             if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]
    case = hashlib.sha1("\n".join(text for _, text in sents).encode("utf-8")).hexdigest()[:12]
    # 79.19.40.35.1 (NOTE_REQUIRED_FACTS): the facts each listed note requires; the answers kept apart from .35's
    required, rsig = required_facts() if required_on() else ({}, "")
    unreadable = required_on() and not rsig
    if rsig:
        case += ":r" + rsig
    kept = state.get("distinction_facts")
    said: Dict[str, Dict[str, str]] = dict(kept["said"]) if isinstance(kept, dict) and kept.get("case") == case else {}
    new = [n for n in found if str(n["id"]) not in said]
    if new:
        t0 = time.time()
        ids = {f"N{i}": str(n["id"]) for i, n in enumerate(new, 1)}
        read: Dict[str, Tuple[bool, str]] = {}
        listed = {key: len(required[nid]) for key, nid in ids.items() if nid in required}
        stated: Dict[str, Dict[str, str]] = {}
        error = ""
        if sents:
            system = FACTS_SYSTEM + ("\n" + REQUIRED_RULE if listed else "")
            try:
                raw = _facts_call([SystemMessage(content=system),
                                   HumanMessage(content=facts_message(new, sents, required if listed else None))],
                                  FACTS_TOKENS[0] + FACTS_TOKENS[1] * len(new) + REQUIRED_TOKENS * sum(listed.values()))
                known = {sid for sid, _ in sents}
                read = facts_reply(str(raw or ""), list(ids), known)
                stated = required_reply(str(raw or ""), listed, known) if listed else {}
            except Exception as exc:        # noqa: BLE001 -- a note the check has not passed does not apply
                error = f"{type(exc).__name__}: {exc}"[:200]
        for key, nid in ids.items():
            got = read.get(key)
            if got is None:
                why = FACTS_NO_CASE if not sents else FACTS_FAILED if error else FACTS_UNSEEN
            else:
                why = "no" if not got[0] else "" if got[1] else "frase non valida"
            facts_said = stated.get(key, {f"F{i}": "" for i in range(1, listed[key] + 1)}) if key in listed else None
            if not why and facts_said is not None and not all(facts_said.values()):
                why = REQUIRED_WHY + ", ".join(f for f, sid in facts_said.items() if not sid)
            said[nid] = {"why": why, "frase": got[1] if got and not why else "",
                         **({"fatti": facts_said} if facts_said is not None and got is not None else {})}
        state["distinction_facts"] = {"case": case, "said": said}
        _log(FACTS_EVENT, {"judged": list(ids.values()),
                           "yes": {n: said[n]["frase"] for n in ids.values() if not said[n]["why"]},
                           "no": {n: said[n]["why"] for n in ids.values() if said[n]["why"]},
                           "calls": 1 if sents else 0, "s": round(time.time() - t0, 2), "error": error,
                           **({"required": {nid: said[nid]["fatti"] for nid in ids.values() if "fatti" in said[nid]},
                               "not_listed": [nid for key, nid in ids.items() if key not in listed]}
                              if required else {}),
                           **({"required_file": "illeggibile"} if unreadable else {}),
                           **({"judged_without_groups": [n for n in ids.values() if n in set(without)],
                               "yes_without_groups": [n for n in ids.values() if n in set(without)
                                                      and not said[n]["why"]]} if without is not None else {})})
    return {str(n["id"]): said[str(n["id"])]["why"] for n in found}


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
            if norm(x) and identity(x) not in seen:
                seen.add(identity(x))
                out.append(str(x))
    return out


def lead_labels(applied: Sequence[Dict[str, Any]]) -> List[str]:
    """79.19.40.28 (part 2): the applied notes' «lead» articles (the ones a note presents as the line), each once."""
    out: List[str] = []
    seen = set()
    for note in applied:
        for x in note.get("lead") or []:
            if norm(x) and identity(x) not in seen:
                seen.add(identity(x))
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
    have = live_records(state) + [str(x) for x in wanted]
    judge = (lambda fit, without=None: facts_check(state, fit, without)) if facts_check_on() else None   # .32.1
    found, plog = match(have, rito, limit=None, facts=judge)
    # 79.19.40.25 (part 1b): a «fetch» article a record or a wanted label already is (by identity) under that label,
    # else under the label the graph reads it by (fetch_form: a special law's archive name)
    by_id = {identity(x): x for x in have}
    wanted_ = fetch_labels(found) + (lead_labels(found) if note_lead() else [])     # 79.19.40.28: read the lead too
    labels = list(dict.fromkeys(by_id.get(identity(x)) or fetch_form(x) for x in wanted_))
    state["distinction_prefetch"] = {"notes": [str(n["id"]) for n in found], "articles": labels, "rito": rito,
                                     **({"facts_first": [k for k, v in plog["by"].items() if v == "facts_first"]}
                                        if plog.get("by") else {})}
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
    graded = [c for c in cands if isinstance(c.get("grade"), int)]
    best = str(min(graded, key=lambda c: (-c["grade"], cands.index(c)))["article"]) if graded else ""   # .25 (3)
    judge = (lambda fit, without=None: facts_check(state, fit, without)) if facts_check_on() else None   # .32.1
    applied, log = match(labels, rito, best=best, facts=judge)
    if log.get("by"):           # 79.19.40.35 (part 1): a note the prefetch brought in by its facts stays «facts_first»
        early = set((state.get("distinction_prefetch") or {}).get("facts_first") or [])
        log["by"] = {k: "facts_first" if k in early else v for k, v in log["by"].items()}
    wanted = fetch_labels(applied)
    by_norm = {identity(n.get("article")): n for n in inp.get("norms") or [] if isinstance(n, dict)}   # .25 (1b)
    candidates: List[str] = []
    refused: Dict[str, str] = {}
    writer: List[str] = []
    for x in wanted:
        n = by_norm.get(identity(x))
        writer.append(str(n["article"]) if n is not None else fetch_form(x))      # 79.19.40.25 (part 1b)
        if n is None:
            refused[x] = "non è un record (gate della scomposizione, o non letto): solo al redattore"
        elif n.get("fit_no_verified"):
            refused[x] = "giudizio «no» verificato"
        elif line_step.said_no(n):
            refused[x] = "giudizio «no» non verificato"
        else:
            candidates.append(str(n["article"]))
    # 79.19.40.28 (part 2, NOTE_LEAD): the «lead» articles the corpus holds (a norm of the input), the fit's judgment
    # on each kept as it is -- the line step offers them whatever it says
    lead: List[str] = []
    lead_out: Dict[str, str] = {}
    lead_fit: Dict[str, str] = {}
    if note_lead():
        for x in lead_labels(applied):
            n = by_norm.get(identity(x))
            if n is None:
                lead_out[x] = "non è un record (non letto, o gate della scomposizione)"
                continue
            lead.append(str(n["article"]))
            lead_fit[str(n["article"])] = "no verificato" if n.get("fit_no_verified") else \
                "no" if line_step.said_no(n) else str((n.get("fit_check") or {}).get("fit") or n.get("fit") or "")
    out = {**log, "candidates": candidates, "not_candidates": refused, "writer": writer,
           "prefetched": list((state.get("distinction_prefetch") or {}).get("articles") or []),
           **({"lead": lead, "lead_fit": lead_fit} if lead else {}),
           **({"lead_not_held": lead_out} if lead_out else {}),
           "block": block(applied)}
    state["distinction_notes"] = out
    inp["distinction"] = {"block": out["block"], "articles": candidates, "ids": log["applied"],
                          **({"lead": lead} if lead else {})}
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
