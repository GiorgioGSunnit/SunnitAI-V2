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

79.19.40.51: NOTES_DIR_LOAD (part 1, default false) -- the folder's notes (NOTES_DIR) join the data file's, checked and
skipped by rule (folder_notes); NOTE_FACTS_EACH (part 2, default false) -- the notes that pass rito and groups ranked,
capped, and judged one fact at a time, code deciding (facts_each); the applied notes' «lead» and main-line articles in
WRITER_MUST_USE's required set (must_use_articles); act_drafting's NOTES_TO_ACT reads apply's record.

79.19.40.53 (NOTE_BRANCHES, default false): a note's «branches» (2-4 {id, label, when, lead}) judged in NOTE_FACTS_EACH's
call and one picked by code from the facts (branch_choice); the chosen branch's «lead» a note lead, the other branches'
leads subordinate candidates, its line above the note's text (branch_record; see the section).

79.19.40.55: NOTES_BY_MEANING (default false, with NOTE_FACTS_EACH) -- the notes of the case's rito closest to the case
by meaning (title and facts, embedded) join the notes its articles match, judged after them; an applied one's articles
fetched (meaning_top, meaning_fetch). NOTE_BRANCH_BOUND (default false, with NOTE_BRANCHES) -- an applied note with
branches and none chosen bounds the line to its branches' leads (bound_choice; line_step check_roles «bound»).
LINE_FALLBACK_NOTE (line_step) -- a failed line step takes the note's line. See the sections.

79.19.40.55.1 (Repair 1, no switch of its own): a chosen, bound or note-level lead the corpus holds is offered to the
line step whatever retrieval returned and whatever the fit said -- a lead the decomposition read but made no record of
is a norm with no record (keep_lead_rows, lead_norm); only a role rule keeps it from the «linea», logged in note_branches
«held» «why_not_held» (held_check).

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


def data_notes() -> List[Dict[str, Any]]:
    """Every note of the data file, in its order (read once)."""
    if not _NOTES:
        with open(FILE, encoding="utf-8") as fh:
            _NOTES.extend(n for n in json.load(fh) if isinstance(n, dict) and n.get("id"))
    return _NOTES


def notes() -> List[Dict[str, Any]]:
    """Every note: the data file's (79.19.40.51: with NOTES_DIR_LOAD on, the folder's notes joined, folder_notes)."""
    if dir_load_on():
        return folder_notes()["notes"]
    return data_notes()


# --- 79.19.40.51 (part 1, NOTES_DIR_LOAD, default false): notes from a folder -----------------------------------------
# Every *.json file of NOTES_DIR (unset: the state folder's «note», src/state_paths.py; relative: from the checkout's
# root) is a list of notes in the data file's format plus «facts» (1-3 sentences, every one stated in the case) and
# «not_facts» (0-2, none stated). Each file read once, read again when its size or time changes (article_pairs.loaded's
# way). The folder's notes join the data file's: a folder note with a data note's id takes its place (logged
# «replaced»); the rest follow, files in name order. A note that fails a check is skipped and logged, never an error.
# The data file and its pinned hash are not touched.
DIR_LOAD_FLAG = "NOTES_DIR_LOAD"
DIR_SETTING = "NOTES_DIR"
DIR_DEFAULT = "note"
LOADED_EVENT = "notes_loaded"
SOURCE_DATA, SOURCE_FOLDER = "data", "folder"
NOTE_FIELDS = ("id", "rito", "groups", "facts", "text")
FACTS_RANGE = (1, 3)
NOT_FACTS_MAX = 2
STATUSES = (APPROVED, "draft")
# the reasons a folder note is skipped («bozza»: printed by the log and by smoke_corpus.py notes)
SKIP_FILE = "file non letto: {error}"
SKIP_NOT_LIST = "il file non è una lista di note"
SKIP_NOT_OBJECT = "la voce non è un oggetto"
SKIP_MISSING = "manca «{field}»"
SKIP_SHAPE = "«{field}» non ha la forma attesa"
SKIP_FACTS = "«facts» ha {n} voci (da 1 a 3)"
SKIP_NOT_FACTS = "«not_facts» ha {n} voci (al massimo 2)"
SKIP_STATUS = "«status» «{status}»: draft o approved"
SKIP_LEAD = "«lead» {article} non è in «groups» né in «fetch»"
SKIP_YIELDS = "«yields_to» nomina un id sconosciuto: {ids}"
SKIP_DUPLICATE = "id ripetuto nella cartella ({n} note): tutte escluse"
# 79.19.40.62 (part 1): «core» and «soft_not», checked whatever NOTE_FACT_STATES says («bozza»: the log, smoke_corpus)
SKIP_CORE_SHAPE = "«core» non è una lista non vuota di numeri"                                      # «bozza»
SKIP_SOFT_SHAPE = "«soft_not» non è una lista di numeri"                                            # «bozza»
SKIP_INDEX_RANGE = "«{field}» {n} fuori da 1-{m}"                                                   # «bozza»
SKIP_INDEX_REPEAT = "«{field}» ripete {n}"                                                          # «bozza»
SKIP_SOFT_NO_NOT = "«soft_not» senza «not_facts»"                                                   # «bozza»
_DIR_FILES: Dict[str, Dict[str, Any]] = {}     # {path: {"sig": (size, mtime_ns), "notes": [...], "skipped": [...]}}
_DIR_MERGED: Dict[str, Any] = {}


def dir_load_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(DIR_LOAD_FLAG)


def notes_dir() -> str:
    """NOTES_DIR: absolute as given, relative from the checkout's root; unset: the state folder's «note»."""
    raw = (os.getenv(DIR_SETTING) or "").strip()
    if not raw:
        from src import state_paths
        return state_paths.path(DIR_DEFAULT)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return raw if os.path.isabs(raw) else os.path.join(root, raw)


def _strings(value: Any) -> Optional[List[str]]:
    """A list of non-empty strings, spaces collapsed; None for anything else."""
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
        return None
    return [" ".join(x.split()) for x in value]


def note_problem(note: Any) -> str:
    """The reason a folder note cannot be loaded ("" none): a field missing, «facts» not 1-3, «not_facts» above 2, a
    status other than draft / approved, a «lead» article in neither its groups nor its «fetch»."""
    if not isinstance(note, dict):
        return SKIP_NOT_OBJECT
    for field in NOTE_FIELDS:
        if note.get(field) in (None, "", [], {}):
            return SKIP_MISSING.format(field=field)
    if not isinstance(note["id"], (str, int)) or not isinstance(note["text"], str):
        return SKIP_SHAPE.format(field="id" if not isinstance(note["id"], (str, int)) else "text")
    if _strings(note["rito"]) is None:
        return SKIP_SHAPE.format(field="rito")
    if not isinstance(note["groups"], list) or not all(_strings(g) for g in note["groups"]):
        return SKIP_SHAPE.format(field="groups")
    for field in ("fetch", "lead", "yields_to"):
        if note.get(field) not in (None, []) and _strings([str(x) for x in note[field]]
                                                         if isinstance(note[field], list) else None) is None:
            return SKIP_SHAPE.format(field=field)
    facts = _strings(note["facts"])
    if facts is None:
        return SKIP_SHAPE.format(field="facts")
    if not FACTS_RANGE[0] <= len(facts) <= FACTS_RANGE[1]:
        return SKIP_FACTS.format(n=len(facts))
    raw_not = note.get("not_facts")
    not_facts = [] if raw_not in (None, []) else _strings(raw_not)
    if not_facts is None:
        return SKIP_SHAPE.format(field="not_facts")
    if len(not_facts) > NOT_FACTS_MAX:
        return SKIP_NOT_FACTS.format(n=len(not_facts))
    why = index_problem(note, "core", len(facts))           # 79.19.40.62 (part 1): whatever the switch
    if why:
        return why
    if note.get("soft_not") is not None and not not_facts:
        return SKIP_SOFT_NO_NOT
    why = index_problem(note, "soft_not", len(not_facts))
    if why:
        return why
    if str(note.get("status") or "") not in STATUSES:
        return SKIP_STATUS.format(status=note.get("status") or "-")
    own = note_articles(note)
    for x in note.get("lead") or []:
        if identity(x) not in own:
            return SKIP_LEAD.format(article=x)
    if branches_on():               # 79.19.40.53 (NOTE_BRANCHES): the branches checked, the whole note skipped
        return branch_problem(note)
    return ""


def _read_notes_file(path: str) -> Dict[str, Any]:
    name = os.path.basename(path)
    out: Dict[str, Any] = {"notes": [], "skipped": []}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        out["skipped"].append({"id": "", "file": name, "why": SKIP_FILE.format(error=type(exc).__name__)})
        return out
    if not isinstance(data, list):
        out["skipped"].append({"id": "", "file": name, "why": SKIP_NOT_LIST})
        return out
    for i, note in enumerate(data):
        why = note_problem(note)
        nid = str(note.get("id") or "") if isinstance(note, dict) else ""
        if why:
            out["skipped"].append({"id": nid, "file": name, "index": i, "why": why})
            continue
        own = dict(note)
        own["id"] = nid
        own["facts"] = _strings(note["facts"])
        own["not_facts"] = _strings(note.get("not_facts") or []) or []
        out["notes"].append((own, name))
    return out


def folder_notes(where: Optional[str] = None) -> Dict[str, Any]:
    """{notes (the data file's with the folder's replacements, then the folder's own), sources {id: data | folder},
    data, folder, replaced [ids], skipped [{id, file, why}], folder_path}. Logged «notes_loaded» when a file was read
    (or the folder, or the data notes, changed)."""
    where = where or notes_dir()
    data = data_notes()
    try:
        names = sorted(n for n in os.listdir(where) if n.lower().endswith(".json"))
        absent = False
    except OSError:
        names, absent = [], True
    sigs = []
    read_now = []
    for n in names:
        full = os.path.join(where, n)
        try:
            st = os.stat(full)
        except OSError:
            continue
        sig = (st.st_size, st.st_mtime_ns) + ((BRANCHES_FLAG,) if branches_on() else ())    # .53: checked anew
        sigs.append((n, sig))
        held = _DIR_FILES.get(full)
        if held is None or held["sig"] != sig:
            _DIR_FILES[full] = {"sig": sig, **_read_notes_file(full)}
            read_now.append(n)
    for gone in [p for p in _DIR_FILES if os.path.dirname(p) == where and os.path.basename(p) not in dict(sigs)]:
        _DIR_FILES.pop(gone, None)
    key = (where, tuple(sigs), tuple(str(n.get("id")) for n in data), id(data))
    if _DIR_MERGED.get("key") == key:
        return _DIR_MERGED["value"]
    skipped: List[Dict[str, Any]] = []
    cand: List[Tuple[Dict[str, Any], str]] = []
    for n, _ in sigs:
        got = _DIR_FILES.get(os.path.join(where, n)) or {}
        skipped += got.get("skipped") or []
        cand += got.get("notes") or []
    count: Dict[str, int] = {}
    for note, _ in cand:
        count[note["id"]] = count.get(note["id"], 0) + 1
    for note, name in cand:
        if count[note["id"]] > 1:
            skipped.append({"id": note["id"], "file": name, "why": SKIP_DUPLICATE.format(n=count[note["id"]])})
    cand = [(note, name) for note, name in cand if count[note["id"]] == 1]
    data_ids = {str(n.get("id")) for n in data}
    while True:         # a note naming an unknown id; one skipped can make another's «yields_to» unknown
        known = data_ids | {note["id"] for note, _ in cand}
        bad = [(note, name) for note, name in cand if any(str(y) not in known for y in note.get("yields_to") or [])]
        if not bad:
            break
        for note, name in bad:
            skipped.append({"id": note["id"], "file": name, "why": SKIP_YIELDS.format(
                ids=", ".join(str(y) for y in note.get("yields_to") or [] if str(y) not in known))})
        cand = [x for x in cand if x not in bad]
    by_id = {note["id"]: note for note, _ in cand}
    merged: List[Dict[str, Any]] = []
    sources: Dict[str, str] = {}
    replaced: List[str] = []
    for n in data:
        nid = str(n.get("id"))
        if nid in by_id:
            merged.append(by_id.pop(nid))
            sources[nid] = SOURCE_FOLDER
            replaced.append(nid)
        else:
            merged.append(n)
            sources[nid] = SOURCE_DATA
    for note, _ in cand:
        if note["id"] in by_id:
            merged.append(by_id.pop(note["id"]))
            sources[note["id"]] = SOURCE_FOLDER
    value = {"notes": merged, "sources": sources, "data": len(data),
             "folder": sum(1 for v in sources.values() if v == SOURCE_FOLDER), "replaced": replaced,
             "skipped": skipped, "folder_path": where, **({"folder_absent": True} if absent else {})}
    _DIR_MERGED.clear()
    _DIR_MERGED.update(key=key, value=value)
    _log(LOADED_EVENT, {"data": value["data"], "folder": value["folder"], "replaced": replaced,
                        "skipped": [{"id": x["id"], "why": x["why"], "file": x.get("file", "")} for x in skipped],
                        "read": read_now, **({"folder_absent": True} if absent else {})})
    if replaced:
        logger.info("distinction_notes: the folder's notes replace the data file's %s", ", ".join(replaced))
    return value


def source_of(nid: Any) -> str:
    """data | folder: where the note the answer uses came from (data with NOTES_DIR_LOAD off)."""
    if not dir_load_on():
        return SOURCE_DATA
    return folder_notes()["sources"].get(str(nid), SOURCE_DATA)


def facts_of(note: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(facts, not_facts) of a note: a folder note's own; a data note's facts from data/distinction_note_facts.json
    (NOTE_REQUIRED_FACTS' file, read as it reads it) and no not_facts."""
    if isinstance(note.get("facts"), list):
        return [str(x) for x in note["facts"]], [str(x) for x in note.get("not_facts") or []]
    return list(required_facts()[0].get(str(note.get("id")), [])), []


def index_problem(note: Dict[str, Any], field: str, n: int) -> str:
    """79.19.40.62 (part 1): the reason «core» (a non-empty list) or «soft_not» (a list) is not a list of whole numbers
    from 1 to n, each once -- "" when absent (None) or right. A bool is not a number."""
    value = note.get(field)
    if value is None:
        return ""
    if not isinstance(value, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in value) or \
            (field == "core" and not value):
        return SKIP_CORE_SHAPE if field == "core" else SKIP_SOFT_SHAPE
    seen: set = set()
    for x in value:
        if not 1 <= x <= n:
            return SKIP_INDEX_RANGE.format(field=field, n=x, m=n)
        if x in seen:
            return SKIP_INDEX_REPEAT.format(field=field, n=x)
        seen.add(x)
    return ""


def core_of(note: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """79.19.40.62 (part 1): (the core fact keys, the soft contrary keys) -- «core» absent: every fact («F1», …);
    «soft_not» absent: none. A value index_problem refuses reads as absent (a data-file note is not checked by the
    loader)."""
    facts, not_facts = facts_of(note)
    core = note.get("core")
    keys = [f"F{i}" for i in core] if core is not None and not index_problem(note, "core", len(facts)) else \
        [f"F{i}" for i in range(1, len(facts) + 1)]
    soft = note.get("soft_not")
    softs = [f"N{i}" for i in soft] if soft is not None and not_facts and \
        not index_problem(note, "soft_not", len(not_facts)) else []
    return keys, softs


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
    """The label's law resolves through the corpus table (or is a main code). 79.19.40.83 (2): a table law marked
    «not_loaded» (added before its document is in the graph) does not -- unresolved, as before it was listed."""
    key = law_key(split_label(label)[1])
    if not key or key.startswith(("code:", DOC)):
        return bool(key)
    from . import corpus_laws
    return not ((corpus_laws.expected().get("laws") or {}).get(key) or {}).get("not_loaded")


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
          facts: Optional[Callable[[List[Dict[str, Any]]], Dict[str, str]]] = None,
          state: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(the notes that apply, best first -- at most «limit», None: all; the log {applied, skipped, why, groups, rito,
    unresolved}). which: the switch's value (mode() when None). 79.19.40.25 (part 3): best first -- more groups matched,
    then a note naming «best» (the line step's best-graded candidate), then the file's order; (part 1c) a note left out
    with laws the corpus table cannot resolve says so in its «why». 79.19.40.32.1 (NOTE_FACTS_CHECK): facts -- asked
    once with the notes that fit by articles and rito, it answers {id: "" | why not} (facts_check); a note with a why
    does not apply («why» «controllo dei fatti: …», log «facts»), before «yields_to» and the limit. None: no check.
    79.19.40.51 (NOTE_FACTS_EACH): facts is facts_each; the limit NOTES_MAX, the notes with more facts first, then
    facts_each's ranking (state's run «order»); NOTES_FACTS_FIRST not used."""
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
    each = facts is not None and each_on()
    first = facts is not None and facts_first_on() and not each
    by: Dict[str, str] = {str(f[3]["id"]): "groups" for f in fits}
    fallback = ""
    meaning_ids: List[str] = []
    if each and isinstance(state, dict) and meaning_on():
        # 79.19.40.55 (NOTES_BY_MEANING): of the rito's notes, the closest to the case by meaning join the ones the
        # articles match -- judged after them (each_rank), as one note when found both ways
        near = meaning_top(state, [f[3] for f in fits] + [f[3] for f in low])
        for f in sorted(low, key=lambda x: near.index(str(x[3]["id"])) if str(x[3]["id"]) in near else len(near)):
            nid = str(f[3]["id"])
            if nid in near:
                why.pop(nid, None)
                by[nid] = MEANING_BY
                fits.append(f)
                meaning_ids.append(nid)
        rec = meaning_run(state)
        rec["added"] = list(dict.fromkeys(list(rec["added"]) + meaning_ids))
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
    if each:        # 79.19.40.51 (part 2): more facts first, then the judging order
        order = list((each_run(state).get("order") if isinstance(state, dict) else None) or [])
        fits.sort(key=lambda x: (-len(facts_of(x[3])[0]), order.index(str(x[3]["id"])) if str(x[3]["id"]) in order
                                 else len(order), x[2]))
        limit = None if limit is None else notes_max()
    else:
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
    if each and isinstance(state, dict) and states_on():      # 79.19.40.62 (part 1): each judged note's state
        log["states"] = {k: v["state"] for k, v in (each_run(state).get("per_note") or {}).items()
                         if isinstance(v, dict) and v.get("state")}
    if each and isinstance(state, dict) and meaning_on():      # 79.19.40.55: the notes this call found by meaning
        log["by_meaning"] = meaning_ids
        rec = meaning_run(state)
        rec["applied"] = [str(n["id"]) for n in applied if str(n["id"]) in rec["added"]]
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


# --- 79.19.40.51 (part 2, NOTE_FACTS_EACH, default false): one fact at a time, decided by code ------------------------
# The notes that pass rito and groups / min_groups are ranked (more groups matched, then the best fused rank among their
# matched articles, then the order they came in) and at most NOTES_JUDGE_MAX are judged (the rest logged beyond_cap and
# not applied). The call shows the case's sentences as facts_check does (S1, S2, …: the case's own, never a «sistema»
# one) and, per note, its facts F1-F3 and its not-facts N1-N2 -- no title, no text; for each the reply names one sentence
# id or «no». Up to EACH_BATCH notes a call (79.19.40.64: the setting NOTES_PER_CALL, each_batch), the calls in
# parallel, NOTE_FACTS_TIMEOUT_S for all of an answer's calls.
# Code decides: a note applies only when every fact has a sentence id the call showed and no not-fact has one; an id
# the call did not show is «no». A failed or late call: no note applies for that answer (logged). The answers kept per
# case and per note's facts (state «distinction_facts_each»), the answer's own run in state «distinction_facts_each_run»
# (begin clears it). With the switch on it is the fact check (NOTE_FACTS_CHECK's call, NOTE_REQUIRED_FACTS and
# NOTES_FACTS_FIRST are not used); after a note applies, as before -- «yields_to», then at most NOTES_MAX notes (more
# facts first, then the ranking), «fetch», «lead». Off: nothing of this runs.
EACH_FLAG = "NOTE_FACTS_EACH"
JUDGE_MAX_SETTING = "NOTES_JUDGE_MAX"
JUDGE_MAX_DEFAULT = 8
EACH_TIMEOUT_SETTING = "NOTE_FACTS_TIMEOUT_S"
EACH_TIMEOUT_DEFAULT = 20.0
NOTES_MAX_SETTING = "NOTES_MAX"
EACH_BATCH = 4                      # 79.19.40.64 (part 3): the default of NOTES_PER_CALL (each_batch)
PER_CALL_SETTING = "NOTES_PER_CALL"
PER_CALL_RANGE = (1, 8)
EACH_TOKENS = (60, 50)              # the reply's budget: a base and so much a note
EACH_KEY = "distinction_facts_each"
EACH_RUN = "distinction_facts_each_run"
NO = "no"
EACH_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
EACH_SYSTEM = {                                                                                     # «bozza»
    "it": ("Ricevi le frasi di un caso, numerate S1, S2, …, e alcune note, ciascuna indicata da una lettera (A, B, …), "
           "con i suoi fatti (F1, F2, F3) e, a volte, i suoi fatti contrari (N1, N2). Per ogni fatto e per ogni fatto "
           "contrario indica l'unica frase del caso che lo afferma, con il suo identificativo S. Scrivi «no» se nessuna "
           "frase lo afferma in modo esplicito. Non indicare mai una frase che lo rende soltanto probabile, possibile o "
           "deducibile. Usa solo gli identificativi ricevuti. Rispondi SOLO con un JSON: [{\"nota\": \"A\", \"F1\": "
           "\"S3\", \"F2\": \"no\", \"N1\": \"no\"}, …], un oggetto per ciascuna nota e una chiave per ciascun fatto e "
           "fatto contrario."),
    "en": ("You receive the sentences of a case, numbered S1, S2, …, and some notes, each marked by a letter (A, B, …), "
           "with its facts (F1, F2, F3) and, at times, its contrary facts (N1, N2). For every fact and every contrary "
           "fact name the one sentence of the case that states it, by its S id. Write «no» when no sentence states it "
           "plainly. Never name a sentence that only makes it likely, possible or inferable. Use only the ids you "
           "received. Reply ONLY with JSON: [{\"nota\": \"A\", \"F1\": \"S3\", \"F2\": \"no\", \"N1\": \"no\"}, …], "
           "one object per note and one key per fact and contrary fact.")}
EACH_HEAD = {                                                                                       # «bozza»
    "it": ("Frasi del caso:", "Note da valutare, {n}: un oggetto per ciascuna delle note {ids}.", "Nota {label}",
           "Fatti", "Fatti contrari"),
    "en": ("Sentences of the case:", "Notes to judge, {n}: one object for each of the notes {ids}.", "Note {label}",
           "Facts", "Contrary facts")}
EACH_WHY_FACT = "fatto non enunciato: {ids}"                                                        # «bozza» (log)
EACH_WHY_NOT = "fatto contrario enunciato: {ids}"                                                   # «bozza» (log)
EACH_WHY_NO_FACTS = "nessun fatto per la nota"                                                      # «bozza» (log)
EACH_WHY_BEYOND = "oltre i {n} giudizi per risposta"                                                # «bozza» (log)
EACH_WHY_TIMEOUT = "tempo scaduto"


def each_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(EACH_FLAG)


def _setting(name: str, default: float, integer: bool) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = int(str(raw).strip()) if integer else float(str(raw).strip())
    except ValueError:
        logger.warning("distinction_notes: %s=%r is not a number: %s", name, raw, default)
        return default
    return max(0, v) if integer else (v if v > 0 else default)


def each_batch() -> int:
    """79.19.40.64 (part 3): NOTES_PER_CALL -- the notes one fact call judges, an integer from 1 to 8; unset or
    invalid: EACH_BATCH (4, as before; scripts/notes_selftest.py --batch-as-production sets both for its process)."""
    raw = os.getenv(PER_CALL_SETTING)
    if raw is None or not str(raw).strip():
        return EACH_BATCH
    try:
        v = int(str(raw).strip())
    except ValueError:
        v = 0
    if not PER_CALL_RANGE[0] <= v <= PER_CALL_RANGE[1]:
        logger.warning("distinction_notes: %s=%r is not an integer from %d to %d: %s", PER_CALL_SETTING, raw,
                       PER_CALL_RANGE[0], PER_CALL_RANGE[1], EACH_BATCH)
        return EACH_BATCH
    return v


def judge_max() -> int:
    return int(_setting(JUDGE_MAX_SETTING, JUDGE_MAX_DEFAULT, True))


def each_timeout_s() -> float:
    return float(_setting(EACH_TIMEOUT_SETTING, EACH_TIMEOUT_DEFAULT, False))


def notes_max() -> int:
    """NOTES_MAX (default MAX_APPLIED): the notes an answer applies at most -- read with NOTE_FACTS_EACH on only."""
    return int(_setting(NOTES_MAX_SETTING, MAX_APPLIED, True))


def _case_sentences(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The case's own sentences as facts_check shows them (no «sistema» sentence)."""
    from . import interactive_flow as flow
    return [(str(x["id"]), str(x.get("text") or "")) for x in state.get("sentences") or flow.case_sentences(state)
            if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema"]


def matched_articles(note: Dict[str, Any], have: Iterable[str]) -> List[str]:
    """The labels of «have» that are articles of the note's groups (by identity)."""
    own = {identity(x) for g in note.get("groups") or [] for x in g or []}
    return [str(x) for x in have if identity(x) in own]


def each_rank(state: Dict[str, Any], found: Sequence[Dict[str, Any]], have: Sequence[str]) -> List[Dict[str, Any]]:
    """The notes in judging order: more groups matched, then the best (lowest) fused rank among their matched
    articles (the rows' _fused_rank, else the grade cap's cut rank: card_checks._rank_of; none known: last), then the
    order they came in."""
    from . import card_checks
    from . import interactive_flow as flow
    rows = flow._restored_rows(state.get("rows") or []) + flow._restored_rows(state.get("reserve") or [])
    rank_of = card_checks._rank_of(state, rows)
    have = list(have)
    # 79.19.40.55 (NOTES_BY_MEANING): a note short of its groups came by meaning -- after every note the articles
    # match, the closest first
    sims = dict(meaning_run(state).get("sims") or {}) if meaning_on() else None

    def key(item: Tuple[int, Dict[str, Any]]):
        i, note = item
        if sims is not None and groups_hit(note, have) < int(note.get("min_groups") or 1):
            return (1, -float(sims.get(str(note["id"]), -2.0)), 0, i)
        ranks = [r for r in (rank_of(x) for x in matched_articles(note, have)) if isinstance(r, int)]
        if sims is not None:
            return (0, -groups_hit(note, have), min(ranks) if ranks else 10 ** 9, i)
        return (-groups_hit(note, have), min(ranks) if ranks else 10 ** 9, i)
    return [n for _, n in sorted(enumerate(found), key=key)]


def each_messages(items: Sequence[Tuple[str, Dict[str, Any]]], sentences: Sequence[Tuple[str, str]],
                  lang: str = "it") -> List[Any]:
    """[system, human] for one call: items -- (letter, note)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    head = EACH_HEAD[lang]
    blocks = []
    with_branches = False
    for label, note in items:
        facts, not_facts = facts_of(note)
        lines = [f"[{head[2].format(label=label)}]", f"{head[3]}:"] + [f"F{i} {f}" for i, f in enumerate(facts, 1)]
        if not_facts:
            lines += [f"{head[4]}:"] + [f"N{i} {f}" for i, f in enumerate(not_facts, 1)]
        branch = branch_keys(note)              # 79.19.40.53 (NOTE_BRANCHES): the branches' facts, numbered by branch
        if branch:
            with_branches = True
            lines += [f"{BRANCH_HEAD[lang]}:"] + [f"{key} {fact}" for key, fact in branch]
        blocks.append("\n".join(lines))
    case = "\n".join(f"{sid} {text}" for sid, text in sentences)
    human = (f"{head[0]}\n{case}\n\n{head[1].format(n=len(items), ids=', '.join(lb for lb, _ in items))}\n\n"
             + "\n\n".join(blocks))
    system = EACH_SYSTEM[lang] + (" " + BRANCH_RULE[lang] if with_branches else "")
    return [SystemMessage(content=system), HumanMessage(content=human)]


def each_reply(raw: Any, items: Sequence[Tuple[str, Dict[str, Any]]], known: set) -> Dict[str, Dict[str, Any]]:
    """{letter: {facts {F1: sid | «no»}, not_facts {N1: sid | «no»}, answered}} -- an id the call did not show, a
    missing key, anything not an S id: «no»; a note the reply does not answer: every key «no», answered False."""
    from .defensive_generation import _json_objects
    want = {lb: facts_of(n) for lb, n in items}
    out: Dict[str, Dict[str, Any]] = {lb: {"facts": {f"F{i}": NO for i in range(1, len(f) + 1)},
                                           "not_facts": {f"N{i}": NO for i in range(1, len(nf) + 1)},
                                           "answered": False} for lb, (f, nf) in want.items()}
    for lb, n in items:                 # 79.19.40.53 (NOTE_BRANCHES): {B1: {W1: sid | «no»}}
        if branch_keys(n):
            out[lb]["branches"] = {f"B{i}": {f"W{j}": NO for j in range(1, len(b["when"]) + 1)}
                                   for i, b in enumerate(branches_of(n), 1)}
    seen = set()
    for obj in _json_objects(str(raw or "")):
        m = re.match(r"\s*(?:nota\s+)?\[?([A-Z])\]?\s*$", str(obj.get("nota") or obj.get("note") or obj.get("id")
                                                              or ""), re.IGNORECASE)
        lb = m.group(1).upper() if m else ""
        if lb not in out or lb in seen:
            continue
        seen.add(lb)
        out[lb]["answered"] = True
        for key, value in obj.items():
            bm = re.match(BRANCH_KEY_RE, str(key), re.IGNORECASE) if "branches" in out[lb] else None
            if bm:                      # 79.19.40.53: a branch fact's key, «B1.W2»
                slot = out[lb]["branches"].get(f"B{int(bm.group(1))}")
                if slot is not None and f"W{int(bm.group(2))}" in slot:
                    sids = re.findall(r"\b[Ss]\d+\b", str(value or "")) if value is not None else []
                    sid = sids[0].upper() if sids else ""
                    slot[f"W{int(bm.group(2))}"] = sid if sid in known else NO
                continue
            km = re.match(r"\s*([FN])\s*(\d+)\s*$", str(key), re.IGNORECASE)
            if not km:
                continue
            k = f"{km.group(1).upper()}{int(km.group(2))}"
            bucket = out[lb]["facts"] if k[0] == "F" else out[lb]["not_facts"]
            if k not in bucket:
                continue
            sids = re.findall(r"\b[Ss]\d+\b", str(value or "")) if value is not None else []
            sid = sids[0].upper() if sids else ""
            bucket[k] = sid if sid in known else NO
    return out


def each_decide(got: Dict[str, Any]) -> Tuple[bool, str]:
    """(applies, why): every fact has a sentence id, no not-fact has one."""
    if not got["facts"]:
        return False, EACH_WHY_NO_FACTS
    missing = [k for k, v in got["facts"].items() if v == NO]
    if missing:
        return False, EACH_WHY_FACT.format(ids=", ".join(missing))
    met = [f"{k} ({v})" for k, v in got["not_facts"].items() if v != NO]
    if met:
        return False, EACH_WHY_NOT.format(ids=", ".join(met))
    return True, ""


# --- 79.19.40.62 (part 1, NOTE_FACT_STATES, default false; needs NOTE_FACTS_EACH): full / open / out ------------------
# A note's «core» facts (1-based numbers; absent: every fact) are the ones it requires; its «soft_not» contrary facts
# (absent: none) do not reject it when found. From the reply each_reply already parses (each_decide untouched):
#   full -- every core fact has a sentence id, no hard contrary fact has one;
#   open -- a fact (core or supporting) has one, a core fact is «no», no hard contrary fact has one;
#   out  -- a hard contrary fact has one, or no fact has one.
# A found soft contrary fact is recorded (contradicted, its sentence) and changes no state. An open note applies as
# guidance only (apply); with NOTE_AUTHORITY the table decides (authority). Off: .61.
STATES_FLAG = "NOTE_FACT_STATES"
FULL, OPEN, OUT = "full", "open", "out"
SUPPORTED, UNKNOWN, CONTRADICTED = "supported", "unknown", "contradicted"


def states_on() -> bool:
    """NOTE_FACT_STATES on, with NOTE_FACTS_EACH on (alone it does nothing)."""
    from . import feature_flags
    return feature_flags.enabled(STATES_FLAG, False) and each_on()


def each_state(got: Dict[str, Any], note: Dict[str, Any]) -> Dict[str, Any]:
    """{state, why, fact_states {F1: {state supported | unknown, sentence?, core}, N1: {state contradicted | unknown,
    sentence?, soft}}, contradicted_soft [{key, fact, sentence}], depends_on [the unknown core keys]} from a parsed
    reply ({facts, not_facts}: sid | «no»)."""
    core, soft = core_of(note)
    _, not_texts = facts_of(note)
    facts = dict(got.get("facts") or {})
    nots = dict(got.get("not_facts") or {})
    fact_states: Dict[str, Dict[str, Any]] = {}
    for k, v in facts.items():
        fact_states[k] = {**({"state": SUPPORTED, "sentence": v} if v != NO else {"state": UNKNOWN}), "core": k in core}
    hard: List[str] = []
    contradicted_soft: List[Dict[str, str]] = []
    for k, v in nots.items():
        is_soft = k in soft
        if v != NO:
            fact_states[k] = {"state": CONTRADICTED, "sentence": v, "soft": is_soft}
            if is_soft:
                i = int(k[1:]) - 1
                contradicted_soft.append({"key": k, "fact": not_texts[i] if 0 <= i < len(not_texts) else "",
                                          "sentence": v})
            else:
                hard.append(f"{k} ({v})")
        else:
            fact_states[k] = {"state": UNKNOWN, "soft": is_soft}
    missing = [k for k in core if facts.get(k, NO) == NO]
    if not facts:
        state, why = OUT, EACH_WHY_NO_FACTS
    elif hard:
        state, why = OUT, EACH_WHY_NOT.format(ids=", ".join(hard))
    elif all(v == NO for v in facts.values()):
        state, why = OUT, EACH_WHY_FACT.format(ids=", ".join(facts))
    elif missing:
        state, why = OPEN, ""
    else:
        state, why = FULL, ""
    return {"state": state, "why": why, "fact_states": fact_states, "contradicted_soft": contradicted_soft,
            "depends_on": missing if state == OPEN else []}


# --- 79.19.40.65 (NOTE_FACTS_CONFIRM, default false; needs NOTE_FACTS_EACH): a second check on a passed note's facts ----
# After the fact check's replies are read (facts_each), each note that applies under the rule in force (each_decide;
# with NOTE_FACT_STATES, its state full or open) has each fact F and each branch fact B<i>.W<j> answered with a sentence
# id asked again alone: one call a fact, reasoning on, all of an answer's calls in parallel within
# NOTE_CONFIRM_TIMEOUT_S (the answer's whole round). Contrary facts and facts answered «no» are not asked. A fact not
# confirmed becomes «no» and the note is decided again (each_decide, or each_state): a refused F makes it not apply
# («fatto non confermato: …»), a refused W leaves its branch not full. A failed, late or unreadable call: the first
# answer stands, counted and logged. Recorded per note («confirm») and per answer (confirm_calls, confirm_refused,
# confirm_failed, confirm_seconds); logged once per answer (distinction_notes_confirm). Off: .64's, no call.
CONFIRM_FLAG = "NOTE_FACTS_CONFIRM"
CONFIRM_TIMEOUT_SETTING = "NOTE_CONFIRM_TIMEOUT_S"
CONFIRM_TIMEOUT_DEFAULT = 45.0
CONFIRM_TOKENS = 2500
CONFIRM_EVENT = "distinction_notes_confirm"
CONFIRM_LOGGED = "_distinction_notes_confirm_logged"
CONFIRM_SYSTEM = (                                                                                  # «bozza»
    "Ricevi le frasi di un caso, un fatto e la frase del caso indicata come quella che lo afferma. Controlla se il caso "
    "afferma il fatto: la frase indicata, letta insieme alle altre frasi del caso, deve dirlo, non renderlo soltanto "
    "probabile, simile o deducibile. Se il fatto elenca alternative (con «o», «oppure»), ne basta una. Gli esempi tra "
    "parentesi non sono richiesti. Se il fatto contiene una qualità precisa (un luogo, un tipo di ente, di bene o di "
    "atto, una condizione come «non superata»), anche quella deve essere detta dal caso. Rispondi SOLO con un JSON: "
    "{\"manca\": \"<ciò che il fatto dice e il caso non dice, oppure niente>\", \"parole\": \"<le parole esatte del caso "
    "che affermano il fatto>\", \"enunciato\": \"si\" o \"no\", \"smentito\": \"<identificativo di una frase del caso "
    "che dice il contrario, oppure no>\"}.")
CONFIRM_HEAD = ("Frasi del caso:", "Fatto: {fact}", "Frase indicata ({sid}): {text}")                # «bozza»
CONFIRM_WHY = "fatto non confermato: {ids}"                                                         # «bozza» (log)
CONFIRM_LATE = "tempo scaduto"                                                                      # «bozza» (log)
CONFIRM_UNREAD = "risposta non leggibile"                                                           # «bozza» (log)


def confirm_on() -> bool:
    """NOTE_FACTS_CONFIRM on, with NOTE_FACTS_EACH on (alone it does nothing)."""
    from . import feature_flags
    return feature_flags.enabled(CONFIRM_FLAG, False) and each_on()


def confirm_timeout_s() -> float:
    """NOTE_CONFIRM_TIMEOUT_S (default 45): the seconds of an answer's whole confirm round."""
    return float(_setting(CONFIRM_TIMEOUT_SETTING, CONFIRM_TIMEOUT_DEFAULT, False))


def confirm_messages(sentences: Sequence[Tuple[str, str]], fact: str, sid: str) -> List[Any]:
    """[system, human] of one fact's confirm call: the case's sentences (the fact check's), the fact, the sentence the
    fact check named."""
    from langchain_core.messages import HumanMessage, SystemMessage
    text = dict(sentences).get(sid, "")
    case = "\n".join(f"{s}: {t}" for s, t in sentences)
    human = (f"{CONFIRM_HEAD[0]}\n{case}\n\n{CONFIRM_HEAD[1].format(fact=fact)}\n\n"
             f"{CONFIRM_HEAD[2].format(sid=sid, text=text)}")
    return [SystemMessage(content=CONFIRM_SYSTEM), HumanMessage(content=human)]


def confirm_reply(raw: Any) -> Optional[Dict[str, Any]]:
    """{confirmed, manca, smentito} from a confirm reply -- its JSON object after the reasoning; confirmed: «enunciato»
    starts with «s» (case ignored) and «smentito» is «no», empty or absent. None: no JSON object in it."""
    from .llm_reply import parse_json_reply
    try:
        got = parse_json_reply(str(raw or ""))
    except ValueError:
        return None
    if not isinstance(got, dict):
        return None
    said = str(got.get("enunciato") if got.get("enunciato") is not None else "").strip()
    against = got.get("smentito")
    against = "" if against is None else str(against).strip()
    return {"confirmed": said.lower().startswith("s") and against.lower() in ("", NO),
            "manca": "" if got.get("manca") is None else str(got.get("manca")), "smentito": against}


def _confirm_call(messages: List[Any], max_tokens: int) -> str:
    from .defensive_generation import _chat
    return _chat(messages, max_tokens=max_tokens, temperature=0, reasoning=True)


def _redecide(entry: Dict[str, Any], got: Dict[str, Any], note: Dict[str, Any]) -> None:
    """The entry decided again from its corrected answers, by the rule facts_each decided it with."""
    applies, why = each_decide(got)
    entry.update(applies=applies, why=why)
    if states_on():
        st = each_state(got, note)
        entry.update(applies=st["state"] in (FULL, OPEN), why=st["why"], state=st["state"],
                     fact_states=st["fact_states"], contradicted_soft=st["contradicted_soft"],
                     depends_on=st["depends_on"])


def confirm_round(state: Dict[str, Any], run: Dict[str, Any], sentences: Sequence[Tuple[str, str]],
                  judged: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
                  call: Optional[Callable[[List[Any], int], str]] = None) -> set:
    """The confirm calls for the notes of «judged» ([(note, got, entry)] as facts_each just read them) that apply:
    the entries corrected in place. Returns the ids of the notes with a failed call (not kept for a later answer)."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor, wait
    for key in ("confirm_calls", "confirm_refused", "confirm_failed"):
        run.setdefault(key, 0)
    run.setdefault("confirm_seconds", 0.0)
    jobs: List[Tuple[int, str, str]] = []           # (index in judged, key, sid)
    texts: List[str] = []
    for i, (note, got, entry) in enumerate(judged):
        if not entry.get("applies"):
            continue
        facts, _ = facts_of(note)
        for k, sid in got["facts"].items():
            if sid != NO and 0 < int(k[1:]) <= len(facts):
                jobs.append((i, k, sid))
                texts.append(facts[int(k[1:]) - 1])
        whens = dict(branch_keys(note))
        for b, slot in (got.get("branches") or {}).items():
            for w, sid in slot.items():
                if sid != NO and f"{b}.{w}" in whens:
                    jobs.append((i, f"{b}.{w}", sid))
                    texts.append(whens[f"{b}.{w}"])
    if not jobs:
        return set()
    t0 = time.time()
    fn = call or _confirm_call
    left = max(0.1, confirm_timeout_s() - float(run["confirm_seconds"]))
    pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="note_confirm")
    try:
        futs = [pool.submit(contextvars.copy_context().run, fn, confirm_messages(sentences, text, sid), CONFIRM_TOKENS)
                for (_, _, sid), text in zip(jobs, texts)]
        _, late = wait(futs, timeout=left)
    finally:
        pool.shutdown(wait=False)
    run["confirm_calls"] += len(jobs)
    failed_notes: set = set()
    refused: Dict[int, List[str]] = {}
    for (i, key, sid), fut in zip(jobs, futs):
        note, got, entry = judged[i]
        rec = entry.setdefault("confirm", {})
        if fut in late:
            read, why = None, CONFIRM_LATE
        else:
            try:
                read, why = confirm_reply(fut.result()), CONFIRM_UNREAD
            except Exception as exc:        # noqa: BLE001 -- a failed call: the first answer stands
                read, why = None, f"{type(exc).__name__}: {exc}"[:200]
        if read is None:
            rec[key] = {"sid": sid, "failed": why}
            run["confirm_failed"] += 1
            failed_notes.add(str(note["id"]))
            continue
        rec[key] = {"sid": sid, "confirmed": read["confirmed"], "manca": read["manca"], "smentito": read["smentito"]}
        if read["confirmed"]:
            continue
        run["confirm_refused"] += 1
        refused.setdefault(i, []).append(key)
        if "." in key:
            b, w = key.split(".", 1)
            got["branches"][b][w] = NO
        else:
            got["facts"][key] = NO
    for i, keys in refused.items():
        note, got, entry = judged[i]
        _redecide(entry, got, note)
        facts_refused = [k for k in keys if "." not in k]
        if not entry["applies"] and facts_refused:
            entry["why"] = CONFIRM_WHY.format(ids=", ".join(facts_refused))
    run["confirm_seconds"] = round(float(run["confirm_seconds"]) + time.time() - t0, 2)
    return failed_notes


def confirm_line(state: Dict[str, Any]) -> Dict[str, Any]:
    """The answer's confirm counts: {confirm_calls, confirm_refused, confirm_failed, confirm_seconds}."""
    run = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    return {"confirm_calls": int(run.get("confirm_calls") or 0), "confirm_refused": int(run.get("confirm_refused") or 0),
            "confirm_failed": int(run.get("confirm_failed") or 0),
            "confirm_seconds": float(run.get("confirm_seconds") or 0.0)}


def _note_sig(note: Dict[str, Any]) -> str:
    facts, not_facts = facts_of(note)
    branch = [f"{k} {f}" for k, f in branch_keys(note)]        # 79.19.40.53: a branch's facts asked too
    # 79.19.40.62 (part 1): «core» and «soft_not» when the note has them, and NOTE_FACT_STATES when on (an entry
    # decided by the other rule never reused); a note with neither, the switch off: .61's signature
    more = ([f"core={note['core']}"] if note.get("core") is not None else []) + \
        ([f"soft_not={note['soft_not']}"] if note.get("soft_not") is not None else []) + \
        ([STATES_FLAG] if states_on() else []) + \
        ([CONFIRM_FLAG] if confirm_on() else [])           # 79.19.40.65: an entry confirmed never reused unconfirmed
    return str(note.get("id")) + ":" + hashlib.sha1("\n".join(facts + ["--"] + not_facts + (["==="] + branch if branch
                                                                                           else [])
                                                              + (["+++"] + more if more else [])).encode(
        "utf-8")).hexdigest()[:10]


def each_run(state: Dict[str, Any]) -> Dict[str, Any]:
    run = state.get(EACH_RUN)
    if not isinstance(run, dict):
        run = {"judged": [], "beyond_cap": [], "per_note": {}, "calls": 0, "seconds": 0.0, "error": "",
               "failed": False, "order": []}
        state[EACH_RUN] = run
    return run


def facts_each(state: Dict[str, Any], found: Sequence[Dict[str, Any]], have: Sequence[str],
               call: Optional[Callable[[List[Any], int], str]] = None,
               confirm_call: Optional[Callable[[List[Any], int], str]] = None) -> Dict[str, str]:
    """{note id: "" (applies) | why not} for the notes of «found» (they pass rito and groups): ranked, the first
    NOTES_JUDGE_MAX of the answer judged (a note judged before in this answer, or on this case with the same facts,
    not asked again), the rest «beyond the cap». A failed or late call: every note «chiamata fallita» for the answer."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor, wait
    run = each_run(state)
    if run["failed"]:
        return {str(n["id"]): FACTS_FAILED for n in found}
    sents = _case_sentences(state)
    known = {sid for sid, _ in sents}
    case = hashlib.sha1("\n".join(text for _, text in sents).encode("utf-8")).hexdigest()[:12]
    kept = state.get(EACH_KEY)
    said: Dict[str, Dict[str, Any]] = dict(kept["said"]) if isinstance(kept, dict) and kept.get("case") == case else {}
    ranked = each_rank(state, found, have)
    cap = judge_max()
    ask: List[Dict[str, Any]] = []
    for note in ranked:
        nid = str(note["id"])
        if nid not in run["order"]:
            run["order"].append(nid)
        if nid in run["judged"] or nid in run["beyond_cap"]:
            continue
        if len(run["judged"]) >= cap:
            run["beyond_cap"].append(nid)
            continue
        run["judged"].append(nid)
        hit = said.get(_note_sig(note))
        if hit is not None:
            run["per_note"][nid] = dict(hit)
        else:
            ask.append(note)
    if ask and not sents:
        for note in ask:
            f, nf = facts_of(note)
            run["per_note"][str(note["id"])] = {"facts": {f"F{i}": NO for i in range(1, len(f) + 1)},
                                                "not_facts": {f"N{i}": NO for i in range(1, len(nf) + 1)},
                                                "applies": False, "why": FACTS_NO_CASE,
                                                **({"branches": no_branches(note)} if branch_keys(note) else {}),
                                                **({"state": OUT} if states_on() else {})}      # 79.19.40.62
    elif ask:
        t0 = time.time()
        size = each_batch()             # 79.19.40.64 (part 3): NOTES_PER_CALL
        batches = [ask[i:i + size] for i in range(0, len(ask), size)]
        jobs = []
        for batch in batches:
            items = [(EACH_LABELS[i], n) for i, n in enumerate(batch)]
            tokens = EACH_TOKENS[0] + EACH_TOKENS[1] * len(items) + \
                BRANCH_TOKENS * sum(len(branch_keys(n)) for _, n in items)      # 79.19.40.53: 0 with no branch
            jobs.append((items, each_messages(items, sents, state.get("lang") or "it"), tokens))
        fn = call or _facts_call
        left = max(0.1, each_timeout_s() - float(run["seconds"]))
        pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="note_facts")
        try:
            futs = [pool.submit(contextvars.copy_context().run, fn, msgs, tokens) for _, msgs, tokens in jobs]
            done, pending = wait(futs, timeout=left)
            run["calls"] += len(jobs)
            error = EACH_WHY_TIMEOUT if pending else ""
            replies = []
            for f in futs:
                if f in pending:
                    replies.append(None)
                    continue
                try:
                    replies.append(f.result())
                except Exception as exc:        # noqa: BLE001 -- a failed call: no note applies for the answer
                    error = error or f"{type(exc).__name__}: {exc}"[:200]
                    replies.append(None)
        finally:
            pool.shutdown(wait=False)
        from . import judging_fixed     # 79.19.40.60 (part 2, JUDGING_FIXED): a late or failed batch asked once more
        if error and judging_fixed.enabled():
            redo = [k for k, r in enumerate(replies) if r is None]
            budget = judging_fixed.retry_budget(each_timeout_s() - float(run["seconds"]) - (time.time() - t0))
            pool2 = ThreadPoolExecutor(max_workers=len(redo), thread_name_prefix="note_facts_retry")
            try:
                futs2 = {k: pool2.submit(contextvars.copy_context().run, fn, jobs[k][1], jobs[k][2]) for k in redo}
                wait(list(futs2.values()), timeout=budget)
                run["calls"] += len(redo)
                for k, f in futs2.items():
                    if f.done():
                        try:
                            replies[k] = f.result()
                        except Exception:       # noqa: BLE001 -- still failed: said below
                            replies[k] = None
            finally:
                pool2.shutdown(wait=False)
            left = [str(n["id"]) for k in redo if replies[k] is None for _, n in jobs[k][0]]
            judging_fixed.timeout("note_facts", [str(n["id"]) for k in redo for _, n in jobs[k][0]], True, not left,
                                  left)
            if not left:
                error = ""
        run["seconds"] = round(float(run["seconds"]) + time.time() - t0, 2)
        if error:
            run["failed"] = True
            run["error"] = error
            for note in ask:
                run["per_note"][str(note["id"])] = {"applies": False, "why": FACTS_FAILED,
                                                    **({"state": OUT} if states_on() else {})}      # 79.19.40.62
            return {str(n["id"]): FACTS_FAILED for n in found}
        judged: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for (items, _, _), raw in zip(jobs, replies):
            read = each_reply(raw, items, known)
            for lb, note in items:
                got = read[lb]
                applies, why = each_decide(got)
                if not got["answered"] and got["facts"]:
                    why = FACTS_UNSEEN
                entry = {"facts": got["facts"], "not_facts": got["not_facts"], "applies": applies, "why": why,
                         **({"branches": got["branches"]} if "branches" in got else {})}      # 79.19.40.53
                if states_on():         # 79.19.40.62 (part 1): full and open apply, the states recorded
                    st = each_state(got, note)
                    entry.update(applies=st["state"] in (FULL, OPEN),
                                 why=FACTS_UNSEEN if not got["answered"] and got["facts"] else st["why"],
                                 state=st["state"], fact_states=st["fact_states"],
                                 contradicted_soft=st["contradicted_soft"], depends_on=st["depends_on"])
                judged.append((note, got, entry))
        # 79.19.40.65 (NOTE_FACTS_CONFIRM): the facts of the notes that apply asked again, one a call -- before
        # «yields_to» and the limit (match reads this answer); a note with a failed confirm call not kept for later
        unconfirmed = confirm_round(state, run, sents, judged, confirm_call) if confirm_on() else set()
        for note, got, entry in judged:
            run["per_note"][str(note["id"])] = entry
            if got["answered"] and str(note["id"]) not in unconfirmed:
                said[_note_sig(note)] = entry
        state[EACH_KEY] = {"case": case, "said": said}
    out: Dict[str, str] = {}
    for note in found:
        nid = str(note["id"])
        if nid in run["beyond_cap"] and nid not in run["judged"]:
            out[nid] = EACH_WHY_BEYOND.format(n=cap)
            continue
        got = run["per_note"].get(nid) or {}
        out[nid] = "" if got.get("applies") else str(got.get("why") or FACTS_UNSEEN)
    return out


def each_line(state: Dict[str, Any]) -> Dict[str, Any]:
    """distinction_notes_facts with NOTE_FACTS_EACH: {judged, beyond_cap, per_note {id: {facts, not_facts, applies,
    why}}, calls, seconds, error}."""
    run = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    return {"judged": list(run.get("judged") or []), "beyond_cap": list(run.get("beyond_cap") or []),
            "per_note": {k: dict(v) for k, v in (run.get("per_note") or {}).items()},
            "calls": int(run.get("calls") or 0), "seconds": float(run.get("seconds") or 0.0),
            "error": str(run.get("error") or "")}


def begin(state: Dict[str, Any]) -> None:
    """Each answer's own: NOTE_FACTS_EACH's run and the logged marks cleared."""
    if isinstance(state, dict):
        state.pop(EACH_RUN, None)
        state.pop("_distinction_facts_each_logged", None)
        state.pop(BRANCHES_KEY, None)               # 79.19.40.53
        state.pop(BRANCHES_LOGGED, None)
        for key in (MEANING_KEY, MEANING_LOGGED, BOUND_KEY, BOUND_LOGGED, FALLBACK_NOTE_KEY,
                    FALLBACK_NOTE_LOGGED):          # 79.19.40.55
            state.pop(key, None)
        state.pop(LEAD_ROWS_KEY, None)              # 79.19.40.55.1
        state.pop(CONFIRM_LOGGED, None)             # 79.19.40.65


def log_once(state: Dict[str, Any]) -> None:
    """distinction_notes_facts once per answer, uncut, with NOTE_FACTS_EACH on (and the notes on); 79.19.40.53:
    note_branches once per answer, uncut, with NOTE_BRANCHES on (and the notes on). 79.19.40.55: notes_by_meaning,
    note_branch_bound, line_fallback_note once per answer, uncut, each with its switch on (and the notes on)."""
    if not isinstance(state, dict):
        return
    if enabled() and branches_on() and not state.get(BRANCHES_LOGGED):
        state[BRANCHES_LOGGED] = True
        _log(BRANCHES_EVENT, branches_line(state))
    if enabled() and meaning_on() and not state.get(MEANING_LOGGED):
        state[MEANING_LOGGED] = True
        _log(MEANING_EVENT, meaning_line(state))
    if enabled() and bound_on() and not state.get(BOUND_LOGGED):
        state[BOUND_LOGGED] = True
        _log(BOUND_EVENT, bound_line(state))
    if enabled() and fallback_note_on() and not state.get(FALLBACK_NOTE_LOGGED):
        state[FALLBACK_NOTE_LOGGED] = True
        _log(FALLBACK_NOTE_EVENT, fallback_note_line(state))
    if enabled() and confirm_on() and not state.get(CONFIRM_LOGGED):       # 79.19.40.65
        state[CONFIRM_LOGGED] = True
        _log(CONFIRM_EVENT, confirm_line(state))
    if not (enabled() and each_on()) or state.get("_distinction_facts_each_logged"):
        return
    state["_distinction_facts_each_logged"] = True
    _log(FACTS_EVENT, each_line(state))


# --- 79.19.40.53 (NOTE_BRANCHES, default false): the branch of a note picked by code, from facts -----------------------
# A note may carry «branches»: 2-4 items {id, label, when (1-2 facts), lead (one article of its groups or «fetch»)} and
# then no note-level «lead». With the switch on: the folder loader checks them (a bad branch skips the whole note,
# branch_problem); NOTE_FACTS_EACH's call shows each judged note's branch facts numbered by branch (B1.W1, B1.W2, B2.W1
# …), answered as its facts, in the same call (no extra call; its time budget and caps unchanged); code decides
# (branch_choice): of an applied note, exactly one branch with every «when» on a sentence id the call showed is the
# chosen one -- none or more than one, none chosen (the note as on .52). The chosen branch's «lead» is a note «lead»
# (NOTE_LEAD, NOTE_LEAD_ONLY, every role rule after it); the other branches' leads subordinate candidates (line_step:
# never the «linea»); BRANCH_LINE between the note's title and its text (the line step, the writer, NOTES_TO_ACT's
# act); WRITER_MUST_USE's set gains it. Two applied notes each with a chosen branch: the first in match's order gives
# the line, the other's chosen «lead» subordinate. Logged note_branches once per answer, uncut. Off: «branches» not read.
BRANCHES_FLAG = "NOTE_BRANCHES"
BRANCHES_EVENT = "note_branches"
BRANCHES_KEY = "distinction_note_branches"
BRANCHES_LOGGED = "_note_branches_logged"
BRANCHES_RANGE = (2, 4)
WHEN_RANGE = (1, 2)
BRANCH_TOKENS = 10                  # the reply's budget: so much more a branch fact («"B1.W1": "S3", »)
BRANCH_KEY_RE = r"\s*B\s*(\d+)\s*[.\-_/ ]?\s*W\s*(\d+)\s*$"
# the loader's reasons («bozza»: printed by the log and by smoke_corpus.py notes)
SKIP_BRANCHES_LEAD = "«branches» con un «lead» della nota: il «lead» sta in ciascun ramo"                # «bozza»
SKIP_BRANCHES_COUNT = "«branches» ha {n} voci (da 2 a 4)"                                             # «bozza»
SKIP_BRANCH_SHAPE = "ramo {n}: «{field}» non ha la forma attesa"                                      # «bozza»
SKIP_BRANCH_WHEN = "ramo «{bid}»: «when» ha {n} voci (da 1 a 2)"                                     # «bozza»
SKIP_BRANCH_LEAD = "ramo «{bid}»: «lead» {article} non è in «groups» né in «fetch»"                  # «bozza»
SKIP_BRANCH_DUPLICATE = "ramo «{bid}» ripetuto nella nota"                                           # «bozza»
# the call («bozza»): one sentence after EACH_SYSTEM when a note of the call has branches, the facts' heading
BRANCH_RULE = {                                                                                     # «bozza»
    "it": ("Alcune note hanno anche i fatti dei loro rami, numerati per ramo (B1.W1, B1.W2, B2.W1, …): per ciascuno "
           "vale la stessa regola, con una chiave per ciascuno, per esempio \"B1.W1\": \"S2\"."),
    "en": ("Some notes also have their branches' facts, numbered by branch (B1.W1, B1.W2, B2.W1, …): the same rule "
           "applies to each, one key for each, for example \"B1.W1\": \"S2\".")}
BRANCH_HEAD = {"it": "Fatti dei rami", "en": "Branch facts"}                                         # «bozza»
# the line the line step, the writer and the act read above the note's text («bozza»)
BRANCH_LINE = "Ramo accertato dai fatti: {label} ({lead}). Fatti: {facts}."                          # «bozza»
# the log's reasons («bozza»)
BRANCH_WHY_ONE = "un solo ramo con tutti i fatti: «{bid}»"                                          # «bozza» (log)
BRANCH_WHY_NONE = "nessun ramo con tutti i fatti"                                                   # «bozza» (log)
BRANCH_WHY_MANY = "{n} rami con tutti i fatti ({ids}): nessuno scelto"                              # «bozza» (log)
BRANCH_WHY_NOT_APPLIED = "nota non applicata: {why}"                                                # «bozza» (log)
BRANCH_WHY_NOT_JUDGED = "fatti dei rami non giudicati (NOTE_FACTS_EACH spento)"                     # «bozza» (log)
BRANCH_WHY_FAILED = "chiamata dei fatti fallita"                                                     # «bozza» (log)
BRANCH_WHY_BAD = "rami non validi, ignorati: {why}"                                                  # «bozza» (log)
BRANCH_WHY_SECOND = "ramo «{bid}» accertato, ma la linea viene dalla nota «{first}»: il suo «lead» è subordinato"  # «bozza»
BRANCH_WHY_CONTRADICTED = "ramo «{bid}» con tutti i fatti, ma fatti contrari enunciati ({facts}): nessuno scelto"  # «bozza» (log, .62)


def branches_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(BRANCHES_FLAG)


def _one_article(value: Any) -> Optional[str]:
    """A branch's «lead»: one article -- a non-empty string, or a list of exactly one; None for anything else."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, (str, int)) and str(value).strip():
        return " ".join(str(value).split())
    return None


def branch_problem(note: Dict[str, Any]) -> str:
    """The reason a note's «branches» make it unloadable ("" none, or no «branches»): a note-level «lead» beside them,
    fewer than 2 or more than 4, a branch without an id, a label, 1-2 «when» or one «lead», a «lead» in neither the
    note's groups nor its «fetch», an id repeated."""
    raw = note.get("branches") if isinstance(note, dict) else None
    if raw is None:
        return ""
    if not isinstance(raw, list):
        return SKIP_SHAPE.format(field="branches")
    if note.get("lead") not in (None, []):
        return SKIP_BRANCHES_LEAD
    if not BRANCHES_RANGE[0] <= len(raw) <= BRANCHES_RANGE[1]:
        return SKIP_BRANCHES_COUNT.format(n=len(raw))
    own = note_articles(note)
    seen: set = set()
    for i, b in enumerate(raw, 1):
        if not isinstance(b, dict):
            return SKIP_BRANCH_SHAPE.format(n=i, field="ramo")
        if not isinstance(b.get("id"), (str, int)) or not str(b.get("id")).strip():
            return SKIP_BRANCH_SHAPE.format(n=i, field="id")
        bid = str(b["id"]).strip()
        if not isinstance(b.get("label"), str) or not b["label"].strip():
            return SKIP_BRANCH_SHAPE.format(n=i, field="label")
        when = _strings(b.get("when"))
        if when is None:
            return SKIP_BRANCH_SHAPE.format(n=i, field="when") if b.get("when") not in (None, []) else \
                SKIP_BRANCH_WHEN.format(bid=bid, n=0)
        if not WHEN_RANGE[0] <= len(when) <= WHEN_RANGE[1]:
            return SKIP_BRANCH_WHEN.format(bid=bid, n=len(when))
        lead = _one_article(b.get("lead"))
        if lead is None:
            return SKIP_BRANCH_SHAPE.format(n=i, field="lead")
        if identity(lead) not in own:
            return SKIP_BRANCH_LEAD.format(bid=bid, article=lead)
        if bid in seen:
            return SKIP_BRANCH_DUPLICATE.format(bid=bid)
        seen.add(bid)
    return ""


def branches_raw(note: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A note's branches as written (whatever the switch; smoke_corpus.py notes): [{id, label, when, lead}] of the
    items with a dict shape, [] with none."""
    raw = note.get("branches") if isinstance(note, dict) else None
    if not isinstance(raw, list):
        return []
    return [{"id": str(b.get("id") or ""), "label": str(b.get("label") or ""), "when": _strings(b.get("when")) or [],
             "lead": _one_article(b.get("lead")) or ""} for b in raw if isinstance(b, dict)]


def branches_of(note: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The note's branches as code reads them ([{id, label, when, lead}]), [] with the switch off, none, or branches
    that fail branch_problem (a data-file note is not checked by the loader: its bad branches are ignored)."""
    if not branches_on() or not isinstance(note, dict) or note.get("branches") is None or branch_problem(note):
        return []
    return branches_raw(note)


def branch_keys(note: Dict[str, Any]) -> List[Tuple[str, str]]:
    """[(«B1.W1», fact), …] of the note's branches; [] with the switch off or no branch."""
    return [(f"B{i}.W{j}", w) for i, b in enumerate(branches_of(note), 1) for j, w in enumerate(b["when"], 1)]


def no_branches(note: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """{B1: {W1: «no», …}, …}: no branch fact answered."""
    return {f"B{i}": {f"W{j}": NO for j in range(1, len(b["when"]) + 1)} for i, b in enumerate(branches_of(note), 1)}


def branch_choice(note: Dict[str, Any], entry: Optional[Dict[str, Any]],
                  known: Optional[set] = None) -> Dict[str, Any]:
    """{branches {bid: {when {W1: sid | «no»}, met}}, chosen: bid | None, why}: a branch is met when every «when» has a
    sentence id (one of «known», when given); exactly one met is chosen. 79.19.40.62 (part 1, NOTE_FACT_STATES on):
    each branch also {contradicted_by: the note's soft contrary facts found}; with any, no branch is chosen (one met:
    why BRANCH_WHY_CONTRADICTED)."""
    got = (entry or {}).get("branches") or {}
    soft = [dict(x) for x in (entry or {}).get("contradicted_soft") or []] if states_on() else None
    per: Dict[str, Dict[str, Any]] = {}
    met: List[str] = []
    for i, b in enumerate(branches_of(note), 1):
        said = got.get(f"B{i}") or {}
        when = {}
        for j in range(1, len(b["when"]) + 1):
            sid = str(said.get(f"W{j}") or NO)
            when[f"W{j}"] = sid if sid != NO and (known is None or sid in known) else NO
        ok = all(v != NO for v in when.values())
        per[b["id"]] = {"when": when, "met": ok, **({"contradicted_by": list(soft)} if soft is not None else {})}
        if ok:
            met.append(b["id"])
    if len(met) == 1 and soft:          # 79.19.40.62: listed, never chosen
        return {"branches": per, "chosen": None, "why": BRANCH_WHY_CONTRADICTED.format(
            bid=met[0], facts=", ".join(f"{x['key']} ({x['sentence']})" for x in soft))}
    if len(met) == 1:
        return {"branches": per, "chosen": met[0], "why": BRANCH_WHY_ONE.format(bid=met[0])}
    why = BRANCH_WHY_NONE if not met else BRANCH_WHY_MANY.format(n=len(met), ids=", ".join(f"«{x}»" for x in met))
    return {"branches": per, "chosen": None, "why": why}


def branch_line(branch: Dict[str, Any], when: Dict[str, str], texts: Dict[str, str]) -> str:
    """BRANCH_LINE for a chosen branch: its label, its «lead», the sentences its facts were found in (in the case's
    order, each once, quoted, without the closing full stop)."""
    order = list(texts)
    sids = sorted({v for v in when.values() if v in texts}, key=order.index)
    facts = "; ".join("«" + texts[sid].strip().rstrip(".;: ") + "»" for sid in sids)
    return BRANCH_LINE.format(label=branch["label"], lead=branch["lead"], facts=facts)


def branch_record(state: Dict[str, Any], applied: Sequence[Dict[str, Any]], log: Dict[str, Any],
                  held: Optional[Callable[[str], bool]] = None,
                  levels: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """apply (switch on): {per_note {id: branch_choice + why}, line_from, subordinate_from, lead [the line note's
    chosen «lead»], subordinate [the other branches' leads, the other notes' chosen ones], chosen_leads, lines {id:
    BRANCH_LINE}} -- every note with branches the answer judged or applied; state BRANCHES_KEY. 79.19.40.62: levels
    (levels_for; {} or None: .61) -- only a settling level (fix, or None) settles the line (a chosen branch, a note
    «lead»), only a «bound» level (or None) may bound it; a recommend or guide note's line is note_line's."""
    run = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    sents = _case_sentences(state)
    texts = dict(sents)
    known = set(texts)
    applied_ids = [str(n["id"]) for n in applied]
    by_id = {str(n.get("id")): n for n in notes()}
    by_id.update({str(n["id"]): n for n in applied})
    per: Dict[str, Dict[str, Any]] = {}
    for nid in dict.fromkeys(list(run.get("judged") or []) + applied_ids):
        note = by_id.get(nid)
        if note is None or note.get("branches") is None:
            continue
        bad = branch_problem(note)
        if bad:
            per[nid] = {"branches": {}, "chosen": None, "why": BRANCH_WHY_BAD.format(why=bad)}
            continue
        entry = (run.get("per_note") or {}).get(nid)
        got = branch_choice(note, entry, known)
        if not each_on():
            got = {**branch_choice(note, None), "why": BRANCH_WHY_NOT_JUDGED}
        elif run.get("failed") or (entry or {}).get("why") == FACTS_FAILED:
            got = {**branch_choice(note, None), "why": BRANCH_WHY_FAILED}
        elif nid not in applied_ids:
            got = {**got, "chosen": None, "why": BRANCH_WHY_NOT_APPLIED.format(
                why=(log.get("why") or {}).get(nid) or str((entry or {}).get("why") or FACTS_UNSEEN))}
        per[nid] = got
    levels = levels or {}

    def level(nid: str) -> Optional[str]:
        return (levels.get(nid) or {}).get("level")
    settling = [n for n in applied if level(str(n["id"])) in SETTLING]
    chosen = [nid for nid in applied_ids if (per.get(nid) or {}).get("chosen") and level(nid) in SETTLING]
    line_from = chosen[0] if chosen else None
    lead: List[str] = []
    sub: List[str] = []
    chosen_leads: List[str] = []
    lines: Dict[str, str] = {}
    for nid in chosen:
        note = by_id[nid]
        bid = per[nid]["chosen"]
        mine = next(b for b in branches_of(note) if b["id"] == bid)
        lines[nid] = branch_line(mine, per[nid]["branches"][bid]["when"], texts)
        chosen_leads.append(mine["lead"])
        if nid == line_from:
            lead.append(mine["lead"])
        else:
            sub.append(mine["lead"])
            per[nid]["why"] = BRANCH_WHY_SECOND.format(bid=bid, first=line_from)
        sub += [b["lead"] for b in branches_of(note) if b["id"] != bid]
    lead_ids = {identity(x) for x in lead}
    # 79.19.40.55 (NOTE_BRANCH_BOUND): an applied note with none chosen bounds the line; its leads and the others'
    settled = bool(chosen) or bool(note_lead() and lead_labels(settling))
    settling_not_held: List[str] = []
    if held is not None and settled and bound_on():     # 79.19.40.57 (Repair 3, NOTE_BOUND_NEEDS_HELD)
        leads_ = list(dict.fromkeys(list(lead) + (lead_labels(settling) if note_lead() else [])))
        if not any(held(x) for x in leads_):
            settled, settling_not_held = False, leads_
    bound = bound_choice(per, [x for x in applied_ids if level(x) in (BOUND, None)], by_id, settled) \
        if bound_on() else {}
    if bound and settling_not_held:
        bound["settling_not_held"] = settling_not_held
    if bound:
        lead_ids |= {identity(x["lead"]) for x in bound.get("leads") or []}
        sub += list(bound.get("subordinate") or [])
    seen: set = set()
    subordinate = []
    for x in sub:
        if identity(x) not in lead_ids and identity(x) not in seen:
            seen.add(identity(x))
            subordinate.append(x)
    if levels:                  # 79.19.40.62: a recommend or guide note's line above its text
        run_ = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
        for note in applied:
            nid = str(note["id"])
            if level(nid) in (RECOMMEND, GUIDE):
                entry = (run_.get("per_note") or {}).get(nid)
                got_line = note_line(note, level(nid), per.get(nid) or branch_choice(note, entry, known), entry, texts)
                if got_line:
                    lines[nid] = got_line
    rec = {"per_note": per, "line_from": line_from, "subordinate_from": [x for x in chosen if x != line_from],
           "lead": lead, "subordinate": subordinate, "chosen_leads": list(dict.fromkeys(chosen_leads)),
           "lines": lines, **({"bound": bound} if bound else {})}
    state[BRANCHES_KEY] = rec
    return rec


def branch_leads_chosen(state: Dict[str, Any]) -> List[str]:
    """Each chosen branch's «lead» (the line's note first) -- [] with the switch off or none chosen."""
    if not branches_on() or not isinstance(state, dict) or not isinstance(state.get(BRANCHES_KEY), dict):
        return []
    return [str(x) for x in state[BRANCHES_KEY].get("chosen_leads") or []]


def branches_line(state: Dict[str, Any]) -> Dict[str, Any]:
    """note_branches: {per_note {id: {branches {bid: {when, met}}, chosen, why}}, line_from, subordinate_from, lead,
    subordinate, held {lead, subordinate: the labels the line step was offered}}."""
    rec = state.get(BRANCHES_KEY) if isinstance(state.get(BRANCHES_KEY), dict) else {}
    return {"per_note": {k: {"branches": v.get("branches") or {}, "chosen": v.get("chosen"), "why": v.get("why") or ""}
                         for k, v in (rec.get("per_note") or {}).items()},
            "line_from": rec.get("line_from"), "subordinate_from": list(rec.get("subordinate_from") or []),
            "lead": list(rec.get("lead") or []), "subordinate": list(rec.get("subordinate") or []),
            **({"held": rec["held"]} if rec.get("held") else {})}


# --- 79.19.40.55 (NOTES_BY_MEANING, default false): notes also candidates by meaning ----------------------------------
# A note is judged only when the case's articles match its groups; when retrieval misses that article the note for
# exactly that fork is never judged. On (and NOTE_FACTS_EACH on): each note of the case's rito that passes the status
# has a profile -- its title and its facts, joined (never its text nor its branches' facts) -- embedded once by the
# retrieval's embedding service (embed_documents) and kept by the profile's hash (a changed note embedded again); the
# case embedded once (the query side, with the retrieval's instruction: lookups._cached_embed_query, which reuses an
# embedding of the same text). The NOTES_MEANING_TOP closest, at NOTES_MEANING_MIN or more, join the notes the articles
# match (match: a note found both ways once), judged after them, the closest first (each_rank), within NOTES_JUDGE_MAX;
# NOTE_FACTS_EACH's call alone decides whether one applies. An applied note found by meaning only: its groups' articles,
# «fetch», lead and branch leads fetched by the prefetch (meaning_fetch) and its groups' articles offered as the note's
# «fetch» ones are (apply). A failed or late embedding (NOTES_MEANING_TIMEOUT_S): today's notes, logged. Logged
# notes_by_meaning once per answer, uncut. NOTE_FACTS_EACH off: nothing, the log says so. Off: nothing embedded.
MEANING_FLAG = "NOTES_BY_MEANING"
MEANING_TOP_SETTING = "NOTES_MEANING_TOP"
MEANING_TOP_DEFAULT = 12
MEANING_MIN_SETTING = "NOTES_MEANING_MIN"
MEANING_MIN_DEFAULT = 0.0
MEANING_TIMEOUT_SETTING = "NOTES_MEANING_TIMEOUT_S"
MEANING_TIMEOUT_DEFAULT = 5.0
MEANING_EVENT = "notes_by_meaning"
MEANING_KEY = "distinction_notes_meaning"
MEANING_LOGGED = "_notes_by_meaning_logged"
MEANING_BY = "meaning"
MEANING_CASE_CHARS = 4000           # as the grade prefilter embeds the case (defensive_generation._prefiltered)
MEANING_WHY_EACH_OFF = "NOTE_FACTS_EACH spento: nessuna nota cercata per significato"                 # «bozza» (log)
MEANING_WHY_NO_CASE = "nessun testo del caso da confrontare"                                        # «bozza» (log)
MEANING_WHY_TIMEOUT = "tempo scaduto"
_PROFILE_VECTORS: Dict[str, List[float]] = {}


def meaning_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(MEANING_FLAG, False)


def meaning_top_n() -> int:
    return int(_setting(MEANING_TOP_SETTING, MEANING_TOP_DEFAULT, True))


def meaning_min() -> float:
    """NOTES_MEANING_MIN: the least similarity a note found by meaning has (default 0; any number, a negative one too)."""
    raw = os.getenv(MEANING_MIN_SETTING)
    if raw is None or not str(raw).strip():
        return MEANING_MIN_DEFAULT
    try:
        return float(str(raw).strip())
    except ValueError:
        logger.warning("distinction_notes: %s=%r is not a number: %s", MEANING_MIN_SETTING, raw, MEANING_MIN_DEFAULT)
        return MEANING_MIN_DEFAULT


def meaning_timeout_s() -> float:
    return float(_setting(MEANING_TIMEOUT_SETTING, MEANING_TIMEOUT_DEFAULT, False))


def meaning_profile(note: Dict[str, Any]) -> str:
    """The note's profile: its title, then each fact, one a line."""
    facts, _ = facts_of(note)
    return "\n".join([str(note.get("title") or "").strip()] + [str(f).strip() for f in facts]).strip()


def _profile_key(text: str) -> str:
    """The profile's cache key: its text and the embedding model (another model, another vector)."""
    from . import embedding_config
    model = f"{os.getenv('EMBEDDING_MODEL') or ''}|{embedding_config.text_mode()}"
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


def _embed_profiles(texts: List[str]) -> List[List[float]]:
    """The profiles embedded as the retrieval embeds documents."""
    from .ai_chat import embedding_model
    return [list(v) for v in embedding_model.embed_documents(texts)]


def _embed_case(text: str) -> List[float]:
    """The case embedded as the retrieval embeds a query (cached by its text)."""
    from .lookups import _cached_embed_query
    return list(_cached_embed_query(text))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return num / den if den else 0.0


def meaning_run(state: Dict[str, Any]) -> Dict[str, Any]:
    """The answer's record: {sims {id: similarity}, profiles, top, added, applied, fetched_for, seconds, error, failed}."""
    rec = state.get(MEANING_KEY)
    if not isinstance(rec, dict):
        rec = {"sims": {}, "profiles": 0, "top": [], "added": [], "applied": [], "fetched_for": {}, "seconds": 0.0,
               "error": "", "failed": False}
        state[MEANING_KEY] = rec
    return rec


def meaning_case(state: Dict[str, Any]) -> str:
    """The case as the writer reads it (interactive_flow.case_text), else its sentences; cut at MEANING_CASE_CHARS."""
    text = ""
    try:
        from . import interactive_flow as flow
        text = flow.case_text(state)
    except Exception:           # noqa: BLE001 -- the sentences then
        text = ""
    if not str(text or "").strip():
        text = " ".join(t for _, t in _case_sentences(state))
    return str(text or "")[:MEANING_CASE_CHARS]


def meaning_sims(state: Dict[str, Any], pool: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """{note id: similarity to the case} for the pool's notes -- embedded within NOTES_MEANING_TIMEOUT_S an answer; a
    failed or late embedding: {} for the answer (logged «error»)."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
    rec = meaning_run(state)
    if rec["failed"]:
        return {}
    want = [n for n in pool if str(n["id"]) not in rec["sims"]]
    if want:
        case = meaning_case(state)
        if not case.strip():
            rec["failed"], rec["error"] = True, MEANING_WHY_NO_CASE
            return {}

        def work() -> Dict[str, float]:
            texts = {str(n["id"]): meaning_profile(n) for n in want}
            missing = {}
            for text in texts.values():
                key = _profile_key(text)
                if key not in _PROFILE_VECTORS and key not in missing:
                    missing[key] = text
            if missing:
                for key, vec in zip(list(missing), _embed_profiles(list(missing.values()))):
                    _PROFILE_VECTORS[key] = list(vec)
            query = _embed_case(case)
            return {nid: _cosine(query, _PROFILE_VECTORS[_profile_key(text)]) for nid, text in texts.items()}
        t0 = time.time()
        pool_ = ThreadPoolExecutor(max_workers=1, thread_name_prefix="notes_meaning")
        error = ""
        got: Dict[str, float] = {}
        try:
            fut = pool_.submit(contextvars.copy_context().run, work)
            got = fut.result(timeout=max(0.1, meaning_timeout_s() - float(rec["seconds"])))
        except FutTimeout:
            error = MEANING_WHY_TIMEOUT
        except Exception as exc:        # noqa: BLE001 -- a failed embedding: today's notes for the answer
            error = f"{type(exc).__name__}: {exc}"[:200]
        finally:
            pool_.shutdown(wait=False)
        rec["seconds"] = round(float(rec["seconds"]) + time.time() - t0, 3)
        if error:
            rec["failed"], rec["error"] = True, error
            return {}
        rec["sims"].update(got)
    return {str(n["id"]): float(rec["sims"][str(n["id"])]) for n in pool if str(n["id"]) in rec["sims"]}


def meaning_top(state: Dict[str, Any], pool: Sequence[Dict[str, Any]]) -> List[str]:
    """The ids of the NOTES_MEANING_TOP notes of the pool closest to the case, at NOTES_MEANING_MIN or more, closest
    first (a tie by the pool's order); [] when the embedding failed."""
    sims = meaning_sims(state, pool)
    order = {str(n["id"]): i for i, n in enumerate(pool)}
    floor = meaning_min()
    ranked = sorted((k for k in sims if k in order), key=lambda k: (-sims[k], order[k]))
    top = [k for k in ranked if sims[k] >= floor][:meaning_top_n()]
    rec = meaning_run(state)
    rec["profiles"] = max(int(rec["profiles"]), len(sims))
    rec["top"] = [{"id": k, "sim": round(sims[k], 4)} for k in top]
    return top


def note_own_articles(note: Dict[str, Any]) -> List[str]:
    """The note's articles: its groups', its «fetch», its «lead», its branches' leads -- each once, by identity."""
    out: List[str] = []
    seen: set = set()
    labels = [str(x) for g in note.get("groups") or [] for x in g or []] + [str(x) for x in note.get("fetch") or []] + \
        [str(x) for x in note.get("lead") or []] + [b["lead"] for b in branches_of(note)]
    for x in labels:
        if norm(x) and identity(x) not in seen:
            seen.add(identity(x))
            out.append(x)
    return out


def meaning_fetch(state: Dict[str, Any], found: Sequence[Dict[str, Any]], plog: Dict[str, Any],
                  by_id: Dict[str, str]) -> List[str]:
    """prefetch: the articles of each applied note this call found by meaning only (note_own_articles) -- wanted as a
    «fetch» article is; the record's «fetched_for» {id: [labels as fetched]}."""
    ids = set(plog.get("by_meaning") or [])
    rec = meaning_run(state)
    out: List[str] = []
    for note in found:
        nid = str(note["id"])
        if nid not in ids:
            continue
        mine = note_own_articles(note)
        rec["fetched_for"][nid] = list(dict.fromkeys(by_id.get(identity(x)) or fetch_form(x) for x in mine))
        out += mine
    return out


def meaning_offered(state: Dict[str, Any], applied: Sequence[Dict[str, Any]], wanted: List[str]) -> List[str]:
    """apply: «wanted» (the applied notes' «fetch» articles) and the groups' articles of each applied note found by
    meaning in this answer -- offered to the line step and handed to the writer as «fetch» articles are."""
    added = set(meaning_run(state)["added"])
    have = {identity(x) for x in wanted}
    out = list(wanted)
    for note in applied:
        if str(note["id"]) not in added:
            continue
        for x in [str(a) for g in note.get("groups") or [] for a in g or []]:
            if norm(x) and identity(x) not in have:
                have.add(identity(x))
                out.append(x)
    return out


def meaning_line(state: Dict[str, Any]) -> Dict[str, Any]:
    """notes_by_meaning: {on, profiles, top [{id, sim}], added, judged_from_meaning, applied_from_meaning, fetched_for,
    seconds, error} (and «why» with NOTE_FACTS_EACH off)."""
    rec = state.get(MEANING_KEY) if isinstance(state.get(MEANING_KEY), dict) else {}
    run = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    added = list(rec.get("added") or [])
    return {"on": meaning_on(), "profiles": int(rec.get("profiles") or 0), "top": list(rec.get("top") or []),
            "added": added, "judged_from_meaning": [x for x in added if x in (run.get("judged") or [])],
            "applied_from_meaning": list(rec.get("applied") or []),
            "fetched_for": {k: list(v) for k, v in (rec.get("fetched_for") or {}).items()},
            "seconds": float(rec.get("seconds") or 0.0), "error": str(rec.get("error") or ""),
            **({} if each_on() else {"why": MEANING_WHY_EACH_OFF})}


# --- 79.19.40.55 (NOTE_BRANCH_BOUND, default false): no branch chosen, the line still chosen inside the note ------------
# With NOTE_BRANCHES on, an applied note with «branches» where the facts met no branch, or two or more, gives up on .53
# and the model picks the line among every candidate, often outside the fork. On: such a note bounds the line --
# none met, its branches' leads; two or more met, the met branches' leads (bound_choice). The leads the corpus holds are
# C candidates whatever the fit said, as a chosen lead is (line_step: marked «note_bound», kept in the six, «linea» over
# a «no»), ordered by fused rank; check_roles takes one of them as the «linea» -- another named so is «subordinata» and
# the first bound lead of the model's own ranking takes its place. Every role rule before it still wins (a fixed charge
# or act, the charge forced for an accused, a penal view's offence, heavier_than_charge's norms are never candidates).
# A chosen branch, or a note «lead», of an applied note wins: then no note bounds and the unbound notes' leads are
# subordinate; two unbound notes: the first in match's order bounds, the other's leads subordinate. BOUND_LINE above the
# bounding note's text (line step, writer, act). Needs NOTE_LEAD on (the leads offered as a chosen lead is). Logged
# note_branch_bound once per answer, uncut. Off: .54.
BOUND_FLAG = "NOTE_BRANCH_BOUND"
BOUND_EVENT = "note_branch_bound"
BOUND_KEY = "distinction_note_bound"
BOUND_LOGGED = "_note_branch_bound_logged"
BOUND_WHY_NONE = "nessun ramo"
BOUND_WHY_MANY = "più rami"
BOUND_WHY_CONTRADICTED = "un ramo con fatti contrari enunciati"                                   # «bozza» (log, .62)
BOUND_LINE = "Il caso rientra in questa distinzione; la linea va scelta tra: {choices}."                 # «bozza»
BOUND_CHOICE = "{label} ({lead})"
BOUND_NOT_BRANCHES = "NOTE_BRANCHES spento: nessun ramo letto"                                       # «bozza» (log)
BOUND_NOT_LEAD = "NOTE_LEAD spento: i rami non offerti alla linea"                                  # «bozza» (log)
BOUND_NOT_HELD = "nessun «lead» dei rami nel corpus"                                                # «bozza» (log)
BOUND_SETTLED = "un ramo scelto o il «lead» di una nota: i rami di {ids} subordinati"               # «bozza» (log)


def bound_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(BOUND_FLAG, False)


# --- 79.19.40.57 (Repair 3, NOTE_BOUND_NEEDS_HELD, default false): a settling lead wins only when held ----------------
# Above, a chosen branch, or a note «lead», of an applied note wins over another note's bound set whether or not the
# line step can take it: on the server's log the chosen lead was kept from the «linea» (a fixed charge, not offered) and
# the other note's bound set gave way all the same (note_branch_bound «un ramo scelto o il lead di una nota…»), leaving
# the model free outside both forks. On: the settling leads (the line note's chosen branch's lead, the applied notes'
# «lead») win only when one of them is held -- offered and able to be the «linea» (lead_holds: a norm of the input or
# one read from its row; no role rule; among the line step's candidates; no fixed charge or act that is another
# article), the test held_check makes after the step's input is set. None held: the other note's bound set applies as if
# no branch had been chosen elsewhere; the record's «settling_not_held» names the leads. Needs NOTE_BRANCHES,
# NOTE_BRANCH_BOUND and NOTE_LEAD on. Off: .56.
NEEDS_HELD_FLAG = "NOTE_BOUND_NEEDS_HELD"


def bound_needs_held() -> bool:
    from . import feature_flags
    return feature_flags.enabled(NEEDS_HELD_FLAG, False)


def lead_holds(state: Dict[str, Any], inp: Dict[str, Any], label: str, heavier: Sequence[str],
               by_norm: Dict[str, Dict[str, Any]]) -> bool:
    """The lead is held: a norm (the input's, else one read from its row: lead_norm), no role rule (line_step.lead_rule
    without candidates), offered among the line step's candidates with it as a lead (line_candidates on the input with
    this lead alone), and no rule on those candidates (lead_rule with them: a fixed charge or act that is another
    article)."""
    from . import line_step
    n = by_norm.get(identity(label)) or lead_norm(state, inp, label)
    if n is None or line_step.lead_rule(n, inp, heavier):
        return False
    art = str(n["article"])
    probe = {**inp, "distinction": {"lead": [art], **({"lead_norms": [n]} if n.get("no_record") else {})}}
    with line_step.quiet():
        cands, _ = line_step.line_candidates(probe)
    if not any(c["article"] == art for c in cands):
        return False
    return not line_step.lead_rule(n, inp, heavier, cands)


# --- 79.19.40.57 (Repair 2, NOTE_LEAD_AS_DEFENCE, default false; line_step): a lighter lead is the defence's line -----
# Where each lead offered to the line step comes from: {article: {note, branch}} (branch: the chosen branch's id, a
# bound lead's branch id, None for a note «lead»), with heavier_than_charge's articles -- inp «distinction» «lead_from» and
# «heavier», set with the switch on only.
DEFENCE_FLAG = "NOTE_LEAD_AS_DEFENCE"


def lead_as_defence_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(DEFENCE_FLAG, False)


# --- 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL, default false; needs NOTE_LEAD): a general-part lead is the defence's --
# An accused (line_step.accused: the side the defence, a penal frame) and an applied note settling a lead the role rule
# keeps from the «linea» only as a non-offence (line_step.lead_rule: LEAD_RULE_NON_OFFENCE) that is a c.p.
# general-part article (analysis_step.in_defence_set) listed in data/defence_articles.json (line_step.defence_listed):
# apply records it as «defence_lead» {article, note, branch} -- not a lead (never a C candidate, never the «linea»), not
# a lead that cannot be held; the first such lead only. With NOTE_AUTHORITY on, only from a note at fix or bound. The
# article is handed to the writer as a note's «fetch» article is (apply's «writer»), when the note's «fetch» lacks it. A
# general-part lead not listed: as before, logged «defence_not_listed» [{article, note, branch}]. The line step makes it
# the «linea difensiva» (line_step.note_defence). Off: .63.
DEFENCE_GENERAL_FLAG = "NOTE_DEFENCE_GENERAL"


def defence_general_on() -> bool:
    from . import feature_flags
    return feature_flags.enabled(DEFENCE_GENERAL_FLAG, False) and note_lead()


def lead_origin(applied: Sequence[Dict[str, Any]], branched: Dict[str, Any], label: str,
                bound_note: Optional[str] = None) -> Dict[str, Any]:
    """{note, branch} of a lead label: the applied note whose chosen branch leads with it, else whose «lead» it is,
    else (bound_note) the bounding note's branch it leads; {} for none."""
    k = identity(label)
    per = (branched or {}).get("per_note") or {}
    for note in applied:
        nid = str(note.get("id"))
        bid = (per.get(nid) or {}).get("chosen")
        if bid and any(b["id"] == bid and identity(b["lead"]) == k for b in branches_of(note)):
            return {"note": nid, "branch": bid}
    for note in applied:
        if any(identity(x) == k for x in note.get("lead") or []):
            return {"note": str(note.get("id")), "branch": None}
    for note in applied:
        if bound_note and str(note.get("id")) == str(bound_note):
            b = next((b for b in branches_of(note) if identity(b["lead"]) == k), None)
            if b is not None:
                return {"note": str(bound_note), "branch": b["id"]}
    return {}


def bound_choice(per: Dict[str, Dict[str, Any]], applied_ids: Sequence[str], by_id: Dict[str, Dict[str, Any]],
                 settled: bool) -> Dict[str, Any]:
    """{note, why, leads [{label, lead}], subordinate [leads], not_bound [ids], settled?} -- {} when no applied note is
    unbound (none chosen because none met, or two or more). settled: a chosen branch or a note «lead» -- no note bounds."""
    eligible = []
    for nid in applied_ids:
        p, note = per.get(nid), by_id.get(nid)
        if not p or note is None or p.get("chosen"):
            continue
        met = [bid for bid, v in (p.get("branches") or {}).items() if v.get("met")]
        contradicted = any((v or {}).get("contradicted_by") for v in (p.get("branches") or {}).values())
        if p.get("why") == BRANCH_WHY_NONE or (contradicted and len(met) == 1):
            # 79.19.40.62: one branch met with a soft contrary fact found -- bound to every branch, as none met
            eligible.append((nid, BOUND_WHY_CONTRADICTED if contradicted and p.get("why") != BRANCH_WHY_NONE
                             else BOUND_WHY_NONE, list(branches_of(note)), []))
        elif len(met) >= 2 and p.get("why") == BRANCH_WHY_MANY.format(n=len(met), ids=", ".join(f"«{x}»" for x in met)):
            eligible.append((nid, BOUND_WHY_MANY, [b for b in branches_of(note) if b["id"] in met],
                             [b for b in branches_of(note) if b["id"] not in met]))
    if not eligible:
        return {}
    if settled:
        subs = [b["lead"] for _, _, mine, rest in eligible for b in mine + rest]
        return {"note": None, "why": BOUND_SETTLED.format(ids=", ".join(f"«{e[0]}»" for e in eligible)), "leads": [],
                "subordinate": subs, "not_bound": [e[0] for e in eligible], "settled": True}
    nid, why, mine, rest = eligible[0]
    bound = {identity(b["lead"]) for b in mine}
    subs = [x for x in [b["lead"] for b in rest] + [b["lead"] for _, _, m, r in eligible[1:] for b in m + r]
            if identity(x) not in bound]
    return {"note": nid, "why": why, "leads": [{"label": b["label"], "lead": b["lead"]} for b in mine],
            "subordinate": subs, "not_bound": [e[0] for e in eligible[1:]]}


def bound_rank(state: Dict[str, Any], items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """The bound leads by fused rank (card_checks._rank_of: the rows', else the grade cap's cut rank), unknown last, a
    tie in the note's order."""
    from . import card_checks
    from . import interactive_flow as flow
    rows = flow._restored_rows(state.get("rows") or []) + flow._restored_rows(state.get("reserve") or [])
    rank_of = card_checks._rank_of(state, rows)

    def key(p: Tuple[int, Dict[str, str]]):
        r = rank_of(p[1]["lead"])
        return (r if isinstance(r, int) else 10 ** 9, p[0])
    return [x for _, x in sorted(enumerate(items), key=key)]


def bound_line(state: Dict[str, Any]) -> Dict[str, Any]:
    """note_branch_bound: {note, why, bound, model_line, line_taken, replaced} (and what kept a note from bounding)."""
    rec = state.get(BOUND_KEY) if isinstance(state.get(BOUND_KEY), dict) else None
    if rec is None:
        return {"note": None, "why": "" if branches_on() else BOUND_NOT_BRANCHES, "bound": [], "model_line": None,
                "line_taken": None, "replaced": False}
    return {"note": rec.get("note"), "why": rec.get("why") or "", "bound": list(rec.get("bound") or []),
            "model_line": rec.get("model_line"), "line_taken": rec.get("line_taken"),
            "replaced": bool(rec.get("replaced")),
            **{k: rec[k] for k in ("not_held", "subordinate", "not_bound", "not_offered", "step", "settling_not_held")
               if rec.get(k)}}


# --- 79.19.40.55 (LINE_FALLBACK_NOTE, line_step; default false): a failed line step takes the note's line -------------
# apply keeps the answer's record {ran, from, line} (state FALLBACK_NOTE_KEY, inp «distinction» «fallback_record»);
# line_step.analyse fills it; logged line_fallback_note once per answer, uncut.
FALLBACK_NOTE_KEY = "distinction_line_fallback_note"
FALLBACK_NOTE_LOGGED = "_line_fallback_note_logged"
FALLBACK_NOTE_EVENT = "line_fallback_note"


def bound_taken(state: Dict[str, Any]) -> List[str]:
    """The bound lead the line step took as the «linea» -- [] with the switch off, no bound, or another line."""
    if not bound_on() or not isinstance(state, dict) or not isinstance(state.get(BOUND_KEY), dict):
        return []
    rec = state[BOUND_KEY]
    taken = rec.get("line_taken")
    return [str(taken)] if taken and taken in (rec.get("bound") or []) else []


def fallback_note_on() -> bool:
    from . import line_step
    return line_step.fallback_note_on()


def fallback_note_line(state: Dict[str, Any]) -> Dict[str, Any]:
    rec = state.get(FALLBACK_NOTE_KEY) if isinstance(state.get(FALLBACK_NOTE_KEY), dict) else {}
    return {"ran": bool(rec.get("ran")), "from": rec.get("from"), "line": rec.get("line"),
            **{k: rec[k] for k in ("why",) if rec.get(k)}}


# --- 79.19.40.55.1 (Repair 1): a chosen, bound or note-level lead the corpus holds is offered --------------------------
# Found on a .54 server test: a chosen branch's «lead» logged under «lead» but «held.lead» empty. The cause, traced on
# invented notes: the decomposition reads the lead's row (prefetch asks for it) but makes no record of it -- a civil
# article whose text gives no requisite is «undecomposed», a penal general-part article (c.p. Libro I) is «gated»
# (issue_records.decomposed_by_gate), a «no» of the fit removes it before both -- and apply took only a record (a norm of
# the input) as a lead. Now (under NOTE_LEAD / NOTE_BRANCHES / NOTE_BRANCH_BOUND, no switch of its own): prefetch keeps
# the notes it found (state «distinction_prefetch»), decompose_records the row of each of their leads that became no
# live record (keep_lead_rows, prefetch_leads; LEAD_ROWS_KEY), and apply makes it a norm with no record (lead_norm:
# analysis_step.note_lead_norm, «no_record», «fed_source» LEAD_SOURCE) the line step offers as a lead whatever
# retrieval returned and whatever the fit said. Only a
# role rule keeps a lead from the «linea» (line_step.lead_rule: a fixed charge or act, a non-offence on a penal view,
# heavier than the charge); a lead with no row is not offered (LEAD_UNREAD). note_branches «held» names each lead not
# held and why («why_not_held»). A lead kept out still reaches the writer (writer_labels: its note's «fetch») and
# WRITER_MUST_USE's set (must_use_articles).
LEAD_ROWS_KEY = "_distinction_lead_rows"
LEAD_SOURCE = "nota di distinzione"
LEAD_UNREAD = "non letto: il corpus non ha restituito l'articolo"           # «bozza»
LEAD_NOT_OFFERED = "non offerto al passo della linea"                       # «bozza»


def prefetch_leads(state: Dict[str, Any]) -> List[str]:
    """The leads of the notes prefetch found (state «distinction_prefetch» «notes»): their «lead» articles and, with
    NOTE_BRANCHES on, every branch's -- each under the label prefetch read it by (its «articles», by identity), else
    fetch_form's; [] with NOTE_LEAD off."""
    got = state.get("distinction_prefetch") if isinstance(state, dict) else None
    if not note_lead() or not isinstance(got, dict) or not got.get("notes"):
        return []
    by_id = {str(n.get("id")): n for n in notes()}
    found = [by_id[i] for i in got["notes"] if i in by_id]
    leads = lead_labels(found) + ([b["lead"] for n in found for b in branches_of(n)] if branches_on() else [])
    read = {identity(x): str(x) for x in got.get("articles") or []}
    return list(dict.fromkeys(read.get(identity(x)) or fetch_form(x) for x in leads))


def keep_lead_rows(state: Dict[str, Any], have: Dict[Any, Dict[str, Any]], keys: Dict[str, Any],
                   aliases: Dict[str, str], outcome: Dict[str, str]) -> Dict[str, Any]:
    """decompose_records, after its loop: {label: compact row} of each lead of the notes prefetch found
    (prefetch_leads) that was read (have) and is no live record (none, a dropped stub, or removed by the fit) -- never
    an abrogated one; state LEAD_ROWS_KEY. {} with the switch off or no lead."""
    if not enabled() or not isinstance(state, dict):
        return {}
    labels = prefetch_leads(state)
    if not labels:
        return {}
    from . import interactive_flow as flow
    from .article_text import row_abrogated
    records = state.get("records") or {}
    out: Dict[str, Any] = {}
    for label in labels:
        name = aliases.get(label, label)
        try:
            key = keys.get(name) or flow._key(flow._parse_label(name))
        except Exception:       # noqa: BLE001 -- an unparseable label: never read
            continue
        row = have.get(key)
        if row is None or outcome.get(name) == "abrogated" or row_abrogated(row):
            continue
        rec = records.get(name)
        if isinstance(rec, dict) and not rec.get("dropped") and outcome.get(name) != "fit_removed":
            continue
        out[str(name)] = flow._compact_row(row)
    if out:
        state[LEAD_ROWS_KEY] = out
    return out


def lead_norm(state: Dict[str, Any], inp: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """A lead with no norm of the input: a norm with no record from its row (the decomposition's, LEAD_ROWS_KEY, by
    identity; else the answer's rows by key), «no_record» True, «fed_source» LEAD_SOURCE -- None with no row read or an
    abrogated one."""
    from . import analysis_step, interactive_flow as flow
    from .article_text import row_abrogated
    kept = state.get(LEAD_ROWS_KEY) if isinstance(state.get(LEAD_ROWS_KEY), dict) else {}
    name = next((k for k in kept if identity(k) == identity(label)), None)
    row = flow._restored_rows([kept[name]])[0] if name else None
    if row is None:
        try:
            key = flow._key(flow._parse_label(fetch_form(label)))
        except Exception:       # noqa: BLE001
            return None
        row = next((r for r in flow._restored_rows(state.get("rows") or []) if r.get("_article")
                    and flow._key(r["_article"]) == key), None)
        name = fetch_form(label)
    if row is None or row_abrogated(row):
        return None
    return analysis_step.note_lead_norm(state, inp, str(name), row, LEAD_SOURCE)


def held_check(inp: Dict[str, Any], leads: Sequence[str], lead_out: Dict[str, str], heavier: Sequence[str],
               norms: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """{lead: why} for each lead (by its held article when it has one) that cannot take the «linea»: lead_out's reason
    (not offered: unread, a role rule), else the line step's own role rule on the candidates it is offered
    (line_step.lead_rule with them: a fixed charge or act), else LEAD_NOT_OFFERED when the candidates lack it."""
    from . import line_step
    with line_step.quiet():
        cands, _ = line_step.line_candidates(inp)
    why: Dict[str, str] = {}
    for x in leads:
        if x in lead_out:
            why[x] = lead_out[x]
            continue
        n = norms.get(identity(x))
        if n is None:
            continue
        art = str(n["article"])
        if not any(c["article"] == art for c in cands):
            why[art] = line_step.lead_rule(n, inp, heavier) or LEAD_NOT_OFFERED
            continue
        rule = line_step.lead_rule(n, inp, heavier, cands)
        if rule:
            why[art] = rule
    return why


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


def block(applied: Sequence[Dict[str, Any]], lines: Optional[Dict[str, str]] = None) -> str:
    """The text the line step and the writer are shown: HEADING, RULE, each note's title and text; "" with none.
    79.19.40.53 (NOTE_BRANCHES): lines -- {note id: BRANCH_LINE}, put between a note's title and its text."""
    if not applied:
        return ""
    parts = [f"{HEADING}:\n{RULE}"]
    for note in applied:
        extra = (lines or {}).get(str(note.get("id")))
        parts.append(f"{str(note.get('title') or '').strip()}\n" + (f"{extra}\n" if extra else "")
                     + f"{str(note.get('text') or '').strip()}")
    return "\n\n".join(parts)


# --- 79.19.40.62 (part 2, NOTE_AUTHORITY, default false; needs NOTE_FACTS_EACH and NOTE_BRANCHES): what a note may do ---
# Validation («status») and applicability (NOTE_FACT_STATES' «state»; off: every applied note «full») are two inputs;
# authority gives one level from both and from the branches the facts meet:
#   full, exactly one branch met, no soft contrary fact found  -> fix        (lead + branch_lead, as .61)
#   full, one met, a soft contrary fact found                   -> bound      (bound)
#   full, none or several met, no escape                        -> bound      (bound, as .61)
#   full, none or several met, an escape                        -> recommend  (recommended)
#   open                                                        -> guide      (articles)
#   out                                                         -> reject     (nothing: it does not apply)
# A note with no branches (a note-level «lead» or none): full -- fix; with a soft contrary fact found or an escape --
# recommend. 79.19.40.63 (part 2): a draft note as an approved one (on .62 a draft full note was «recommend»); the
# status stays in the record and the log. Outside the line step (remedy_by_stage.note_leads, secondary_argued.required)
# a note's leads are read only at fix or bound (leading_notes). The escape (escape_of, computed in apply before the line step): the fit gave a verified «sì» to
# an article none of the note's, citing a case sentence none of the note's facts or branch facts cites.
AUTHORITY_FLAG = "NOTE_AUTHORITY"
FIX, BOUND, RECOMMEND, GUIDE, REJECT = "fix", "bound", "recommend", "guide", "reject"
SETTLING = (FIX, None)                  # a level that settles the line (None: the note as on .61)
AUTH_WHY = {                                                                                         # «bozza» (log)
    "one": "fatti completi, un solo ramo accertato",                                                # .63: no status
    "lead": "fatti completi, senza rami",
    "soft": "fatti contrari non decisivi enunciati: {facts}",
    "none": "fatti completi, nessun ramo o più rami accertati",
    "escape": "il fit indica un altro articolo ({article}) su una frase che la nota non cita ({sentence})",
    "open": "fatti essenziali non enunciati: {facts}",
    "out": "la nota non si applica"}
# the note's line above its text for a recommendation or guidance (block; never «Ramo accertato dai fatti»)
RECOMMEND_BRANCH_LINE = "Ramo raccomandato, da verificare sui fatti: {label} ({lead}). Fatti: {facts}."  # «bozza»
RECOMMEND_LINE = "Linea raccomandata, da verificare sui fatti, tra: {choices}."                      # «bozza»
GUIDE_LINE = "Solo orientamento, nessuna linea accertata: da accertare {facts}."                     # «bozza»
GUIDE_NO_FACTS = "i fatti della nota"                                                                # «bozza»


def authority_on() -> bool:
    """NOTE_AUTHORITY on, with NOTE_FACTS_EACH and NOTE_BRANCHES on (else nothing of it runs)."""
    from . import feature_flags
    return feature_flags.enabled(AUTHORITY_FLAG, False) and each_on() and branches_on()


def _state_of(entry: Optional[Dict[str, Any]]) -> str:
    """The entry's state; with NOTE_FACT_STATES off (no «state») an applied note is full, any other out."""
    e = entry or {}
    return str(e.get("state") or (FULL if e.get("applies") else OUT))


def authority(note: Dict[str, Any], entry: Optional[Dict[str, Any]], choice: Optional[Dict[str, Any]],
              escape: Optional[Dict[str, Any]]) -> str:
    """One level (fix | bound | recommend | guide | reject) from its entry's state, the branches its facts meet
    (branch_choice) and the escape (escape_of, None: none). 79.19.40.63: the note's status is not read."""
    st = _state_of(entry)
    if st == OUT:
        return REJECT
    if st == OPEN:
        return GUIDE
    # 79.19.40.63 (part 2): «status» no longer lowers the level -- a draft note's facts decide as an approved one's
    soft = bool((entry or {}).get("contradicted_soft"))
    if not branches_of(note):
        return RECOMMEND if soft or escape else FIX
    met = [bid for bid, v in ((choice or {}).get("branches") or {}).items() if v.get("met")]
    if len(met) == 1:
        return BOUND if soft else FIX
    return RECOMMEND if escape else BOUND


def authority_why(note: Dict[str, Any], entry: Optional[Dict[str, Any]], choice: Optional[Dict[str, Any]],
                  escape: Optional[Dict[str, Any]], level: str) -> str:
    st = _state_of(entry)
    if level == REJECT:
        return AUTH_WHY["out"]
    if st == OPEN:
        return AUTH_WHY["open"].format(facts=", ".join((entry or {}).get("depends_on") or []) or "-")
    soft = (entry or {}).get("contradicted_soft") or []
    if soft:
        return AUTH_WHY["soft"].format(facts=", ".join(f"{x['key']} ({x['sentence']})" for x in soft))
    if escape and level == RECOMMEND:
        return AUTH_WHY["escape"].format(**escape)
    if not branches_of(note):
        return AUTH_WHY["lead"]
    return AUTH_WHY["one"] if level == FIX else AUTH_WHY["none"]


def leading_notes(state: Dict[str, Any], notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """79.19.40.63 (part 2, NOTE_AUTHORITY): the notes whose leads a reader outside the line step may take -- those at
    fix or bound in apply's «authority»; every note given with the switch off (.62)."""
    if not authority_on():
        return list(notes)
    got = (state or {}).get("distinction_notes") if isinstance((state or {}).get("distinction_notes"), dict) else {}
    levels = got.get("authority") or {}
    return [n for n in notes if (levels.get(str(n.get("id") or "")) or {}).get("level") in (FIX, BOUND)]


def _cited(why: Any) -> List[str]:
    m = re.search(r"cita_fatti:\s*([^|]*)", str(why or ""))
    return re.findall(r"\bS\d+\b", m.group(1)) if m else []


def escape_of(fit: Optional[Dict[str, Any]], note: Dict[str, Any], entry: Optional[Dict[str, Any]],
              known: Optional[set] = None) -> Optional[Dict[str, str]]:
    """{article, sentence} of the first verified «sì» of the fit (state «applicability»: its verdicts, then its
    judgments) on an article none of the note's (groups, «fetch», «lead», branch leads) citing a case sentence (one of
    «known», when given) none of the note's facts or branch facts cites; None with none."""
    own = note_articles(note) | {identity(x) for x in note.get("lead") or []} | \
        {identity(b["lead"]) for b in branches_of(note)}
    e = entry or {}
    used = {str(v) for v in (e.get("facts") or {}).values() if v != NO} | \
        {str(v) for b in (e.get("branches") or {}).values() for v in (b or {}).values() if v != NO}
    fit = fit if isinstance(fit, dict) else {}
    seen: List[Tuple[str, List[str]]] = []
    for label, v in (fit.get("verdicts") or {}).items():
        if isinstance(v, dict) and str(v.get("fit") or "").lower() in ("si", "sì") and v.get("state") == "verified":
            seen.append((str(label), _cited(v.get("why"))))
    for j in fit.get("judgments") or []:
        if isinstance(j, dict) and str(j.get("fit") or "").lower() in ("si", "sì") and j.get("state") == "verified":
            seen.append((str(j.get("article") or ""), [str(x) for x in j.get("cita_fatti") or []]))
    for label, sids in seen:
        if not label or identity(label) in own:
            continue
        for sid in sids:
            if sid not in used and (known is None or sid in known):
                return {"article": label, "sentence": sid}
    return None


def levels_for(state: Dict[str, Any], applied: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """{id: {status, state, level, why, escape}} of each applied note -- NOTE_AUTHORITY on: authority's level; else
    NOTE_FACT_STATES on: «guide» for an open note, None (as .61) for any other; {} with both off."""
    if not (authority_on() or states_on()):
        return {}
    run = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    known = {sid for sid, _ in _case_sentences(state)}
    fit = state.get("applicability") if isinstance(state.get("applicability"), dict) else {}
    out: Dict[str, Dict[str, Any]] = {}
    for note in applied:
        nid = str(note["id"])
        entry = (run.get("per_note") or {}).get(nid)
        if authority_on():
            choice = branch_choice(note, entry, known)
            esc = escape_of(fit, note, entry, known)
            level = authority(note, entry, choice, esc)
            out[nid] = {"status": str(note.get("status") or ""), "state": _state_of(entry), "level": level,
                        "why": authority_why(note, entry, choice, esc, level), "escape": esc}
        else:
            st = _state_of(entry)
            out[nid] = {"status": str(note.get("status") or ""), "state": st, "level": GUIDE if st == OPEN else None,
                        "why": AUTH_WHY["open"].format(facts=", ".join((entry or {}).get("depends_on") or []) or "-")
                        if st == OPEN else "", "escape": None}
    return out


def note_line(note: Dict[str, Any], level: Optional[str], choice: Dict[str, Any], entry: Optional[Dict[str, Any]],
              texts: Dict[str, str]) -> str:
    """The line above a recommend or guide note's text (block): a met branch recommended, the choices recommended,
    or guidance with the facts still to establish; "" for any other level."""
    if level == RECOMMEND:
        branches = branches_of(note)
        met = [b for b in branches if ((choice.get("branches") or {}).get(b["id"]) or {}).get("met")]
        if len(met) == 1:
            when = choice["branches"][met[0]["id"]]["when"]
            order = list(texts)
            sids = sorted({v for v in when.values() if v in texts}, key=order.index)
            return RECOMMEND_BRANCH_LINE.format(label=met[0]["label"], lead=met[0]["lead"], facts="; ".join(
                "«" + texts[sid].strip().rstrip(".;: ") + "»" for sid in sids))
        pick = met or branches
        choices = [BOUND_CHOICE.format(label=b["label"], lead=b["lead"]) for b in pick] or \
            [str(x) for x in note.get("lead") or []]
        return RECOMMEND_LINE.format(choices=", ".join(choices)) if choices else ""
    if level == GUIDE:
        facts, _ = facts_of(note)
        missing = [facts[int(k[1:]) - 1] for k in (entry or {}).get("depends_on") or []
                   if 0 < int(k[1:]) <= len(facts)]
        return GUIDE_LINE.format(facts="; ".join("«" + f.strip().rstrip(".;: ") + "»" for f in missing)
                                 or GUIDE_NO_FACTS)
    return ""


def recommended_of(note: Dict[str, Any], choice: Dict[str, Any]) -> List[str]:
    """A recommend note's leads: the met branches' (one or several), else every branch's, else its «lead»."""
    branches = branches_of(note)
    met = [b["lead"] for b in branches if ((choice.get("branches") or {}).get(b["id"]) or {}).get("met")]
    return met or [b["lead"] for b in branches] or [str(x) for x in note.get("lead") or []]


def guide_of(note: Dict[str, Any]) -> List[str]:
    """A guide note's leads and branch leads (ordinary candidates)."""
    return list(dict.fromkeys([str(x) for x in note.get("lead") or []] + [b["lead"] for b in branches_of(note)]))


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
    if each_on():               # 79.19.40.51 (part 2): one fact at a time
        judge = (lambda fit, without=None: facts_each(state, fit, have))
    found, plog = match(have, rito, limit=None, facts=judge, state=state)
    # 79.19.40.25 (part 1b): a «fetch» article a record or a wanted label already is (by identity) under that label,
    # else under the label the graph reads it by (fetch_form: a special law's archive name)
    by_id = {identity(x): x for x in have}
    wanted_ = fetch_labels(found) + (lead_labels(found) if note_lead() else [])     # 79.19.40.28: read the lead too
    if note_lead() and branches_on():   # 79.19.40.53: every branch's lead (the chosen one leads, the others subordinate)
        wanted_ += [b["lead"] for n in found for b in branches_of(n)]
    if meaning_on() and each_on():      # 79.19.40.55: a note found by meaning only -- its articles read too
        wanted_ += meaning_fetch(state, found, plog, by_id)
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
    if each_on():               # 79.19.40.51 (part 2): one fact at a time
        judge = (lambda fit, without=None: facts_each(state, fit, labels))
    applied, log = match(labels, rito, best=best, facts=judge, state=state)
    if log.get("by"):           # 79.19.40.35 (part 1): a note the prefetch brought in by its facts stays «facts_first»
        early = set((state.get("distinction_prefetch") or {}).get("facts_first") or [])
        log["by"] = {k: "facts_first" if k in early else v for k, v in log["by"].items()}
    wanted = fetch_labels(applied)
    if meaning_on() and each_on():      # 79.19.40.55: a note found by meaning -- its groups' articles offered too
        wanted = meaning_offered(state, applied, wanted)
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
    # 79.19.40.53 (NOTE_BRANCHES): the branch the facts settle -- its «lead» a note «lead» (the first note's), the other
    # branches' and the other notes' chosen ones subordinate candidates; {} with the switch off
    heavier = [str(x) for x in state.get("heavier_than_charge") or []]
    # 79.19.40.57 (Repair 3, NOTE_BOUND_NEEDS_HELD): a settling lead wins over a bound set only when held
    holds = (lambda x: lead_holds(state, inp, x, heavier, by_norm)) if bound_needs_held() and note_lead() else None
    # 79.19.40.62 (NOTE_FACT_STATES, NOTE_AUTHORITY): each applied note's level ({} with both off: .61)
    levels = levels_for(state, applied)

    def level(note: Dict[str, Any]) -> Optional[str]:
        return (levels.get(str(note["id"])) or {}).get("level")
    settling = [n for n in applied if level(n) in SETTLING]
    branched = branch_record(state, applied, log, holds, levels) if branches_on() else {}
    # 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL): an accused's listed general-part lead -- the defence's
    defence_lead: Dict[str, Any] = {}
    defence_unlisted: List[Dict[str, Any]] = []
    general_on = defence_general_on() and line_step.accused(inp)

    def as_defence(x: str) -> bool:
        """True: x is an accused's general-part lead of the list from a note that may lead -- not a lead."""
        if not general_on:
            return False
        n = by_norm.get(identity(x)) or lead_norm(state, inp, x)
        if n is None or line_step.lead_rule(n, inp, heavier) != line_step.LEAD_RULE_NON_OFFENCE:
            return False
        art = str(n["article"])
        from .analysis_step import in_defence_set
        if not in_defence_set(art):
            return False
        origin = lead_origin(applied, branched, x, (branched.get("bound") or {}).get("note"))
        rec = {"article": art, "note": origin.get("note"), "branch": origin.get("branch")}
        if not line_step.defence_listed(art):
            if rec not in defence_unlisted:
                defence_unlisted.append(rec)
            return False
        if authority_on() and (levels.get(str(rec["note"])) or {}).get("level") not in (FIX, BOUND):
            return False
        if not defence_lead:
            defence_lead.update(rec)
            if identity(art) not in {identity(w) for w in writer}:
                writer.append(art if identity(art) in by_norm else fetch_form(x))
        return True
    sub: List[str] = []
    branch_lead: List[str] = []
    bound_held: List[Dict[str, str]] = []           # 79.19.40.55 (NOTE_BRANCH_BOUND)
    # 79.19.40.55.1 (Repair 1): a lead with no norm of the input, read by the decomposition -- a norm with no record
    row_norms: Dict[str, Dict[str, Any]] = {}

    def lead_of(x: str) -> Optional[Dict[str, Any]]:
        n = by_norm.get(identity(x)) or row_norms.get(identity(x))
        if n is not None:
            return n
        n = lead_norm(state, inp, x)
        if n is None:
            lead_out[x] = LEAD_UNREAD
            return None
        rule = line_step.lead_rule(n, inp, heavier)
        if rule:                # a role rule: not offered
            lead_out[x] = rule
            return None
        row_norms[identity(x)] = n
        return n
    if note_lead():
        for x in lead_labels(settling) + list(branched.get("lead") or []):
            if as_defence(x):               # 79.19.40.64 (part 2): the defence's lead, not a lead
                continue
            n = lead_of(x)
            if n is None:
                continue
            if str(n["article"]) in lead:
                continue
            lead.append(str(n["article"]))
            if x in (branched.get("lead") or []):
                branch_lead.append(str(n["article"]))
            lead_fit[str(n["article"])] = "no verificato" if n.get("fit_no_verified") else \
                "no" if line_step.said_no(n) else str((n.get("fit_check") or {}).get("fit") or n.get("fit") or "")
        # 79.19.40.55 (NOTE_BRANCH_BOUND): the bounding note's leads the corpus holds, by fused rank
        for item in (branched.get("bound") or {}).get("leads") or []:
            if as_defence(item["lead"]):    # 79.19.40.64 (part 2)
                continue
            n = lead_of(item["lead"])
            if n is None:
                continue
            if str(n["article"]) not in lead and all(str(n["article"]) != h["lead"] for h in bound_held):
                bound_held.append({"label": item["label"], "lead": str(n["article"])})
        bound_held = bound_rank(state, bound_held) if bound_held else []
        for x in branched.get("subordinate") or []:
            n = by_norm.get(identity(x))
            if n is None:
                lead_out[x] = "non è un record (non letto, o gate della scomposizione)"
            elif str(n["article"]) not in lead and str(n["article"]) not in sub and \
                    all(str(n["article"]) != h["lead"] for h in bound_held):
                sub.append(str(n["article"]))
    bound = [h["lead"] for h in bound_held]
    # 79.19.40.62: a guide note's leads and branch leads ordinary candidates (the fit's verdict stands); a recommend
    # note's leads «recommended» (line_step: pinned, never forced)
    recommended: List[str] = []
    recommended_out: Dict[str, str] = {}
    known_ = {sid for sid, _ in _case_sentences(state)} if levels else set()
    run_ = state.get(EACH_RUN) if isinstance(state.get(EACH_RUN), dict) else {}
    for note in applied:
        lv = level(note)
        if lv == GUIDE:
            for x in guide_of(note):
                n = by_norm.get(identity(x))
                if n is None:
                    refused[x] = "non è un record (gate della scomposizione, o non letto): solo al redattore"
                elif n.get("fit_no_verified"):
                    refused[x] = "giudizio «no» verificato"
                elif line_step.said_no(n):
                    refused[x] = "giudizio «no» non verificato"
                elif str(n["article"]) not in candidates:
                    candidates.append(str(n["article"]))
        elif lv == RECOMMEND:
            entry = (run_.get("per_note") or {}).get(str(note["id"]))
            choice = ((branched.get("per_note") or {}).get(str(note["id"])) if branched else None) or \
                branch_choice(note, entry, known_)
            for x in recommended_of(note, choice):
                n = by_norm.get(identity(x))
                if n is None:
                    recommended_out[x] = "non è un record (non letto, o gate della scomposizione)"
                elif str(n["article"]) not in recommended and str(n["article"]) not in lead:
                    recommended.append(str(n["article"]))
    plan = branched.get("bound") if branched else None
    bound_rec: Optional[Dict[str, Any]] = None
    if bound_on() and plan:             # 79.19.40.55: the answer's record, the line step fills the rest
        bound_rec = {"note": plan.get("note"), "why": plan.get("why") or "", "bound": bound, "model_line": None,
                     "line_taken": None, "replaced": False,
                     **({"subordinate": sub} if sub else {}),
                     **({"not_bound": list(plan["not_bound"])} if plan.get("not_bound") else {}),
                     **({"not_held": [x["lead"] for x in plan.get("leads") or [] if x["lead"] in lead_out]}
                        if plan.get("note") and any(x["lead"] in lead_out for x in plan.get("leads") or []) else {}),
                     **({"not_offered": BOUND_NOT_LEAD} if plan.get("note") and not note_lead() else {}),
                     **({"not_offered": BOUND_NOT_HELD} if plan.get("note") and note_lead() and not bound else {}),
                     **({"settling_not_held": list(plan["settling_not_held"])}       # 79.19.40.57 (Repair 3)
                        if plan.get("settling_not_held") else {})}
        state[BOUND_KEY] = bound_rec
        if bound:
            branched["lines"] = {**(branched.get("lines") or {}), str(plan["note"]): BOUND_LINE.format(
                choices=", ".join(BOUND_CHOICE.format(label=h["label"], lead=h["lead"]) for h in bound_held))}
    fallback_rec: Optional[Dict[str, Any]] = None
    if fallback_note_on():              # 79.19.40.55 (LINE_FALLBACK_NOTE): the answer's record, the line step fills it
        fallback_rec = {"ran": False, "from": None, "line": None}
        state[FALLBACK_NOTE_KEY] = fallback_rec
    if dir_load_on():           # 79.19.40.51 (part 1): where each applied note came from
        log["source"] = {str(n["id"]): source_of(n["id"]) for n in applied}
    out = {**log, "candidates": candidates, "not_candidates": refused, "writer": writer,
           "prefetched": list((state.get("distinction_prefetch") or {}).get("articles") or []),
           **({"lead": lead, "lead_fit": lead_fit} if lead else {}),
           **({"lead_not_held": lead_out} if lead_out else {}),
           **({"branch_subordinate": sub} if sub else {}),
           **({"bound": bound} if bound else {}),                                       # 79.19.40.55
           **({"recommended": recommended} if recommended else {}),                     # 79.19.40.62
           **({"recommended_not_held": recommended_out} if recommended_out else {}),
           **({"authority": levels} if levels and authority_on() else {}),
           **({"guide": [k for k, v in levels.items() if v.get("level") == GUIDE]}
              if levels and not authority_on() else {}),
           **({"writer_plan": "plan_off"} if states_on() and not _plan_on() else {}),
           **({"defence_lead": dict(defence_lead)} if defence_lead else {}),               # 79.19.40.64 (part 2)
           **({"defence_not_listed": defence_unlisted} if defence_unlisted else {}),
           "block": block(applied, branched.get("lines") if branched else None)}
    state["distinction_notes"] = out
    inp["distinction"] = {"block": out["block"], "articles": candidates, "ids": log["applied"],
                          **({"lead": lead} if lead else {}),
                          **({"branch_lead": branch_lead} if branch_lead else {}),      # 79.19.40.53
                          **({"subordinate": sub} if sub else {}),
                          **({"bound": bound, "bound_record": bound_rec} if bound else {}),     # 79.19.40.55
                          **({"recommended": recommended} if recommended else {}),              # 79.19.40.62
                          **({"fallback_record": fallback_rec} if fallback_rec is not None else {}),
                          **({"lead_norms": list(row_norms.values())} if row_norms else {}),    # 79.19.40.55.1
                          **({"defence_lead": dict(defence_lead)} if defence_lead else {})}     # 79.19.40.64
    from . import client_position       # 79.19.40.59 (part 1, CLIENT_POSITION): a procedure lead the other side's
    if client_position.enabled():
        state.pop(client_position.OPPONENT_KEY, None)
        taken = client_position.take_opponent_leads(state, inp)
        if taken:
            out["opponent_action"] = taken
    if lead_as_defence_on():    # 79.19.40.57 (Repair 2, NOTE_LEAD_AS_DEFENCE): each offered lead's note and branch
        lead_from: Dict[str, Dict[str, Any]] = {}
        for x in lead_labels(settling) + list(branched.get("lead") or []) + \
                [item["lead"] for item in (branched.get("bound") or {}).get("leads") or []]:
            n = by_norm.get(identity(x)) or row_norms.get(identity(x))
            got = lead_origin(applied, branched, x, (branched.get("bound") or {}).get("note"))
            if n is not None and got and str(n["article"]) not in lead_from:
                lead_from[str(n["article"])] = got
        inp["distinction"].update(lead_from=lead_from, heavier=list(heavier))
    if branched:                # 79.19.40.55.1 (Repair 1): the leads that cannot take the «linea», and why
        leads = list(dict.fromkeys(lead_labels(settling) + list(branched.get("lead") or []) +
                                   [x["lead"] for x in (branched.get("bound") or {}).get("leads") or []]))
        if defence_lead:        # 79.19.40.64 (part 2): the defence's lead is no lead that cannot be held
            leads = [x for x in leads if identity(x) != identity(defence_lead["article"])]
        why = held_check(inp, leads, lead_out, heavier, {**by_norm, **row_norms}) if note_lead() else {}
        branched["held"] = {"lead": [x for x in branch_lead if x not in why], "subordinate": sub,
                            **({"why_not_held": why} if why else {})}
    from . import run_record            # 79.19.40.62 (part 3, RUN_RECORD): what the line step was handed, by key
    if run_record.enabled():
        state[run_record.HANDED_KEY] = {k: list(inp["distinction"].get(k) or []) for k in run_record.HANDED_KEYS}
    _log(EVENT, {k: v for k, v in out.items() if k != "block"})
    return out


def _plan_on() -> bool:
    from . import writer_plan
    return writer_plan.enabled()


# --- 79.19.40.51 (part 3): the applied notes' articles the writer must use (must_use.required, WRITER_MUST_USE) ---------
# A note's main line in its text: from a marker below to the end of its line, or to the next «linea» marker (the
# subordinate line's); the articles cited there that are the note's own (groups, «fetch», «lead»; by number).
MAIN_LINE_RE = re.compile(r"\b(?:linea\s+principale|in\s+via\s+principale|tesi\s+principale)\b", re.IGNORECASE)  # «bozza»
_LINE_STOP_RE = re.compile(r"\b(?:linea\s+(?:subordinata|alternativa)|in\s+via\s+subordinata|in\s+subordine)\b",
                           re.IGNORECASE)                                                                   # «bozza»
_ART_LIST_RE = re.compile(r"\bart(?:t|icol[oi])?\.?\s*((?:\d+(?:\s*-?\s*(?:" + _LATIN + r"))?(?:\s*(?:,|e|ed)\s*)?)+)",
                          re.IGNORECASE)


def text_numbers(text: Any) -> List[str]:
    """The article numbers a text names after «art.» / «artt.» / «articolo» («artt. 56 e 628» -> 56, 628), as norm
    reads them, each once, in order."""
    out: List[str] = []
    for m in _ART_LIST_RE.finditer(str(text or "")):
        for num in re.findall(r"\d+(?:\s*-?\s*(?:" + _LATIN + r")\b)?", m.group(1), re.IGNORECASE):
            n = norm(split_label(num)[0] or num)
            if n and n not in out:
                out.append(n)
    return out


def main_line_articles(note: Dict[str, Any]) -> List[str]:
    """The note's articles (groups, «fetch», «lead») its text names as the main line (MAIN_LINE_RE), each once."""
    text = str(note.get("text") or "")
    own = [str(x) for g in note.get("groups") or [] for x in g or []] + [str(x) for x in note.get("fetch") or []] + \
        [str(x) for x in note.get("lead") or []]
    out: List[str] = []
    for line in text.split("\n"):
        for m in MAIN_LINE_RE.finditer(line):
            part = line[m.end():]
            stop = _LINE_STOP_RE.search(part)
            nums = set(text_numbers(part[:stop.start()] if stop else part))
            for x in own:
                if norm(split_label(x)[0]) in nums and identity(x) not in {identity(y) for y in out}:
                    out.append(x)
    return out


def must_use_articles(state: Dict[str, Any]) -> List[str]:
    """The applied notes' «lead» articles and the articles their text names as the main line -- as the answer holds
    them (inp's norms, apply's «lead» / «writer» labels, by identity), else as the note writes them; [] with the notes
    off or none applied."""
    if not enabled() or not isinstance(state, dict):
        return []
    got = state.get("distinction_notes")
    if not isinstance(got, dict) or not got.get("applied"):
        return []
    by_id = {str(n.get("id")): n for n in notes()}
    # 79.19.40.62: a recommend or guide note's lead and main line are not required (apply's «authority», «guide»)
    advisory = set(got.get("guide") or []) | {k for k, v in (got.get("authority") or {}).items()
                                              if isinstance(v, dict) and v.get("level") in (RECOMMEND, GUIDE)}
    applied = [by_id[i] for i in got["applied"] if i in by_id and i not in advisory]
    held = {identity(x): str(x) for x in list(got.get("lead") or []) + list(got.get("writer") or [])}
    out: List[str] = []
    chosen = branch_leads_chosen(state)     # 79.19.40.53 (NOTE_BRANCHES): each chosen branch's «lead»; [] off
    chosen += bound_taken(state)            # 79.19.40.55 (NOTE_BRANCH_BOUND): the bound lead the line took; [] off
    for x in lead_labels(applied) + chosen + [y for n in applied for y in main_line_articles(n)]:
        label = held.get(identity(x), str(x))
        if identity(label) not in {identity(y) for y in out}:
            out.append(label)
    return out


def given_note(state: Dict[str, Any]) -> str:
    """The block the writer is shown ("" with no note applied or the switch off)."""
    if not enabled():
        return ""
    got = state.get("distinction_notes")
    return str(got.get("block") or "") if isinstance(got, dict) else ""


def short_note(state: Dict[str, Any]) -> str:
    """79.19.40.57 (Repair 1d): the writer's block with each applied note's text down to its first paragraph -- the
    heading, the rule, each title and branch line kept; "" when the block cannot be rebuilt as given (then never
    cut)."""
    from .writer_context import first_paragraph
    full = given_note(state)
    got = state.get("distinction_notes") if isinstance(state, dict) else None
    if not full or not isinstance(got, dict) or not got.get("applied"):
        return ""
    by_id = {str(n.get("id")): n for n in notes()}
    applied = [by_id[i] for i in got["applied"] if i in by_id]
    branched = state.get(BRANCHES_KEY) if isinstance(state.get(BRANCHES_KEY), dict) else {}
    lines = branched.get("lines") if branched else None
    if block(applied, lines) != full:
        return ""
    return block([{**n, "text": first_paragraph(str(n.get("text") or ""))} for n in applied], lines)


def writer_labels(state: Dict[str, Any]) -> List[str]:
    """The «fetch» articles the writer is handed (opinion_writer.material); [] with the switch off."""
    if not enabled():
        return []
    got = state.get("distinction_notes")
    return [str(x) for x in (got.get("writer") or [])] if isinstance(got, dict) else []
