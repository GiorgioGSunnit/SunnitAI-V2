"""79.19.40.48 (ARTICLE_PAIRS, default off): the article pairs -- for two neighbouring articles, the fact that decides
between them, with its source -- attached at three points. Nothing here asks the model whether a pair applies: code
attaches a pair when both its articles are present.

The data. A folder (ARTICLE_PAIRS_DIR; unset: the state folder's «schede», src/state_paths.py -- the server's
/opt/chatbot/state/schede, a checkout's state/schede; a relative value is read from the checkout's root) of JSON files,
each a list of cards: {"article": "628 c.p.", "status": "bozza", "confused_with": [{"article": "624 c.p.",
"deciding_fact": "…", "only_when": "…" (optional), "source": "Cass. pen., Sez. II, sent. n. 45589/2024" | "art. 586
c.p."}, …], …}. The pair is (the card's article, the entry's article); the same pair on both cards, mirrored, is kept
twice, each under its own card. «questo articolo» in deciding_fact is the card's article, «l'altro articolo» the
entry's: the sentence is never rewritten, it is shown under a header naming the two in that order (item_text). A card
with «part» is one of several cards of its article: its entries are the article's. A missing folder, an unreadable
file, a card with no article, an entry with no article or no deciding_fact: skipped, logged, never an error. The
folder is read once and cached; a file whose size or time changed is read again, a removed one dropped. 79.19.40.50: a
card may also carry «applies_when» and «not_when» (lists of sentences): the cards of one article merged, their lines
joined, a repeated one dropped (card; one with no «applies_when» line is none) -- read by card_checks (CARD_RESCUE,
CARD_AT_FIT), never by the pairs' three points below.

1. Brought in (bring_in, before the fit): for every stated charge (interactive_flow.exposure_stated), the first
   reading's hypothesis (posture.named_articles of its hypotheses; the charge already chosen when the read's) and
   every live record graded 3, the pairs' other articles that are no live record are read by charge_fetch's reading
   (interactive_flow._charge_fetch, on a state of its own, its log line not written) and join the rows and the records
   as records of source «coppia» (grade 2: a listed record, not a candidate of its own), judged by the fit after the
   records graded 3 (fit_order) inside FIT_MAX_VERDICTS. At most PAIRS_FETCH_MAX (3) per answer, in the order of the
   articles that called them. An article the corpus does not hold, a repealed one, one the fit removed before: skipped.
2. At the line step (line_step.analyse): promote -- a C candidate's pair partner among the listed records (R) becomes a
   C candidate right after it, inside the step's cap (a full cap: the last candidate no rule holds there goes to the
   listed records), never one with a verified «no»; line_block -- both articles of a pair among the step's items (C or
   R): the block LINE_TITLE after the candidates, one item per pair (the entry on the card of the article first in the
   step's list), at most PAIRS_SHOWN_MAX (4), in the list's order, and LINE_RULE. No pair: the message unchanged.
3. At the writer (opinion_writer.write): both articles of a pair among the articles handed to the writer with their
   text: the items in a block of their own (WRITER_TITLE) with WRITER_RULE. A ruling source is looked up in the corpus by
   its estremi (parse_ruling: the section's numeral and «sent.» / «ord.» read to the registry's form,
   rulings.render_estremi): found, it joins the answer's rulings record (rulings_record «kept», «pair_criterion») under
   the card's article with the deciding_fact as what it says on the point -- the writer may cite it under the existing
   rule, §5 prints it as rulings.PAIR_POINT_LABEL; not found (or no checked record to join): the item without the
   ruling's estremi, NOT_IN_ARCHIVE. An article-text source is printed as given.

Logged «article_pairs» once per answer, uncut (log_once). Every printed line and instruction is a draft («bozza»,
docs/copy_review.md).
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "ARTICLE_PAIRS"
DIR_SETTING = "ARTICLE_PAIRS_DIR"
DIR_DEFAULT = "schede"                      # under the state folder (src/state_paths.py)
FETCH_MAX_SETTING, FETCH_MAX_DEFAULT = "PAIRS_FETCH_MAX", 3
SHOWN_MAX_SETTING, SHOWN_MAX_DEFAULT = "PAIRS_SHOWN_MAX", 4
EVENT = "article_pairs"
LOAD_EVENT = "article_pairs_load"
STATE_KEY = "article_pairs"
SOURCE = "coppia"                           # the record's «source», the fit's and the trace's
PAIR_GRADE = 2
RECORD_KEPT = "coppia di articoli con l'art. {article}"                                             # «bozza»
PROMOTED_ROAD = "coppia di articoli con l'art. {article}"                                           # «bozza»
LINE_TITLE = "DISTINZIONI TRA ARTICOLI"                                                             # «bozza»
WRITER_TITLE = "DISTINZIONI TRA ARTICOLI"                                                           # «bozza»
ITEM_HEAD = ("- art. {a} / art. {b} («questo articolo» = art. {a}, «l'altro articolo» = art. {b}): "  # «bozza»
             "{fact}")
ONLY_WHEN = "  Vale solo se: {only_when}"                                                           # «bozza»
SOURCE_LINE = "  (fonte: {source})"                                                                 # «bozza»
NOT_IN_ARCHIVE = "  criterio (fonte non in archivio)"                                               # «bozza»
LINE_RULE = ("Dove è data una distinzione tra due articoli, il ruolo di ciascuno dei due segue il fatto che la "  # «bozza»
             "distinzione indica; nel «perché» indica quale fatto del caso ha deciso.")
WRITER_RULE = ("Nella parte che argomenta la linea, spiega perché si applica quell'articolo e non l'altro, usando il "  # «bozza»
               "fatto che la distinzione indica. Non copiare il testo delle distinzioni.")
WHY_NOT_IN_CORPUS = "non nel corpus"
WHY_ABROGATED = "abrogato"
WHY_REMOVED = "rimosso dal giudizio di applicabilità"
WHY_MAX = "PAIRS_FETCH_MAX"
WHY_CAP = "limite dei candidati"
WHY_FIT_NO = "«no» verificato"
WHY_NO_RECORD = "nessun registro delle pronunce verificato"
WHY_NOT_FOUND = "non nel corpus"
WHY_UNPARSED = "estremi non letti"


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("article_pairs: %s not logged", event, exc_info=True)


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        logger.warning("article_pairs: %s=%r is not a number: %d", name, raw, default)
        return default


def fetch_max() -> int:
    return _int(FETCH_MAX_SETTING, FETCH_MAX_DEFAULT)


def shown_max() -> int:
    return _int(SHOWN_MAX_SETTING, SHOWN_MAX_DEFAULT)


def folder() -> str:
    """ARTICLE_PAIRS_DIR: absolute as given, relative from the checkout's root; unset: the state folder's «schede»."""
    raw = (os.getenv(DIR_SETTING) or "").strip()
    if not raw:
        from src import state_paths
        return state_paths.path(DIR_DEFAULT)
    path = Path(raw)
    return str(path if path.is_absolute() else Path(__file__).resolve().parents[2] / path)


def key(label: Any) -> Tuple[str, str]:
    """An article's identity (interactive_flow._key: number and law, the pipeline's own); else its words."""
    from . import interactive_flow as flow
    text = " ".join(str(label or "").split())
    text = re.sub(r"^art(?:icolo|t)?\.?\s+", "", text, flags=re.IGNORECASE)
    try:
        return tuple(flow._key(flow._parse_label(text)))
    except Exception:           # noqa: BLE001 -- not a label: the text itself
        return (text.lower(), "")


def _clean(label: Any) -> str:
    return re.sub(r"^art(?:icolo|t)?\.?\s+", "", " ".join(str(label or "").split()), flags=re.IGNORECASE)


# --- the folder --------------------------------------------------------------------------------------------------------

_FILES: Dict[str, Dict[str, Any]] = {}      # {path: {"sig": (size, mtime_ns), "cards": [...], "entries": [...], …}}


def _read_file(path: str) -> Dict[str, Any]:
    name = os.path.basename(path)
    out: Dict[str, Any] = {"cards": 0, "entries": [], "skipped": []}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        out["skipped"].append({"file": name, "why": f"file non letto: {type(exc).__name__}"})
        return out
    if not isinstance(data, list):
        out["skipped"].append({"file": name, "why": "il file non è una lista di schede"})
        return out
    for i, card in enumerate(data):
        if not isinstance(card, dict) or not _clean(card.get("article")):
            out["skipped"].append({"file": name, "card": i, "why": "scheda senza «article»"})
            continue
        out["cards"] += 1
        own = _clean(card["article"])
        lines = {f: [" ".join(str(x).split()) for x in (card.get(f) or []) if isinstance(x, str) and x.strip()]
                 for f in ("applies_when", "not_when")}
        if lines["applies_when"] or lines["not_when"]:      # 79.19.40.50: the card's own lines
            out.setdefault("lines", []).append({"card": own, **lines, "file": name,
                                                **({"part": card["part"]} if card.get("part") is not None else {})})
        for j, e in enumerate(card.get("confused_with") or []):
            if not isinstance(e, dict) or not _clean(e.get("article")) or not str(e.get("deciding_fact") or "").strip():
                out["skipped"].append({"file": name, "card": i, "article": own, "entry": j,
                                       "why": "voce senza «article»" if not (isinstance(e, dict) and
                                                                            _clean(e.get("article")))
                                       else "voce senza «deciding_fact»"})
                continue
            out["entries"].append({"card": own, "other": _clean(e["article"]),
                                   "deciding_fact": " ".join(str(e["deciding_fact"]).split()),
                                   "only_when": " ".join(str(e.get("only_when") or "").split()),
                                   "source": " ".join(str(e.get("source") or "").split()),
                                   "file": name, **({"part": card["part"]} if card.get("part") is not None else {})})
    return out


def loaded(path: Optional[str] = None) -> Dict[str, Any]:
    """The pairs: {folder, files, cards, pairs (distinct, either order), entries (kept), skipped [{file, card?, entry?,
    why}], by_card {key: [entry]}, cards_by {key: {article, applies_when, not_when}} (79.19.40.50: the cards with an
    «applies_when» line, parts merged), with_applies_when (their count)}. Each file read once; read again when its size or
    time changes."""
    where = path or folder()
    out: Dict[str, Any] = {"folder": where, "files": 0, "cards": 0, "pairs": 0, "entries": 0, "skipped": [],
                           "by_card": {}, "cards_by": {}, "with_applies_when": 0}
    try:
        names = sorted(n for n in os.listdir(where) if n.lower().endswith(".json"))
    except OSError:
        out["skipped"].append({"file": "", "why": "cartella assente"})
        return out
    seen = set()
    read_now = []
    for n in names:
        full = os.path.join(where, n)
        try:
            st = os.stat(full)
        except OSError:
            continue
        sig = (st.st_size, st.st_mtime_ns)
        seen.add(full)
        held = _FILES.get(full)
        if held is None or held["sig"] != sig:
            _FILES[full] = {"sig": sig, **_read_file(full)}
            read_now.append(n)
        got = _FILES[full]
        out["files"] += 1
        out["cards"] += got["cards"]
        out["skipped"] += got["skipped"]
        for e in got["entries"]:
            out["by_card"].setdefault(key(e["card"]), []).append(e)
        for c in got.get("lines") or []:
            _merge_lines(out["cards_by"], c)
    for gone in [p for p in _FILES if os.path.dirname(p) == where and p not in seen]:
        _FILES.pop(gone, None)
    out["cards_by"] = {k: c for k, c in out["cards_by"].items() if c["applies_when"]}
    out["with_applies_when"] = len(out["cards_by"])
    entries = [e for es in out["by_card"].values() for e in es]
    out["entries"] = len(entries)
    out["pairs"] = len({frozenset((key(e["card"]), key(e["other"]))) for e in entries})
    if read_now:
        _vlog(LOAD_EVENT, {"folder": where, "read": read_now, "cards": out["cards"], "entries": out["entries"],
                           "skipped": out["skipped"]})
    return out


def _merge_lines(into: Dict[Tuple[str, str], Dict[str, Any]], c: Dict[str, Any]) -> None:
    """79.19.40.50: the cards of one article (its parts, any file) as one -- their lines joined in the order read, a
    line repeated (the same words, case and spacing aside) dropped."""
    held = into.setdefault(key(c["card"]), {"article": c["card"], "applies_when": [], "not_when": []})
    for f in ("applies_when", "not_when"):
        seen = {x.lower() for x in held[f]}
        for line in c.get(f) or []:
            if line.lower() not in seen:
                seen.add(line.lower())
                held[f].append(line)


def card(article: Any, data: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """79.19.40.50: the article's card -- {article, applies_when [str], not_when [str]}, its parts merged -- or None (no
    card, or one with no «applies_when» line: not a card for the card checks)."""
    got = data if data is not None else loaded()
    held = (got.get("cards_by") or {}).get(key(article))
    if not held:
        return None
    return {"article": held["article"], "applies_when": list(held["applies_when"]),
            "not_when": list(held["not_when"])}


def between(a: Any, b: Any, data: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The entries for the pair in either direction: the ones on a's card first, then on b's."""
    got = data if data is not None else loaded()
    ka, kb = key(a), key(b)
    if ka == kb:
        return []
    own = [e for e in got["by_card"].get(ka) or [] if key(e["other"]) == kb]
    return own + [e for e in got["by_card"].get(kb) or [] if key(e["other"]) == ka]


def partners(label: Any, data: Optional[Dict[str, Any]] = None) -> List[str]:
    """The articles a pair links to label, in either direction -- label's own card first -- each once."""
    got = data if data is not None else loaded()
    k = key(label)
    out: List[str] = []
    keys = set()
    for e in got["by_card"].get(k) or []:
        if key(e["other"]) not in keys:
            keys.add(key(e["other"]))
            out.append(e["other"])
    for card, es in got["by_card"].items():
        if card == k or card in keys:
            continue
        if any(key(e["other"]) == k for e in es):
            keys.add(card)
            out.append(es[0]["card"])
    return out


def item_text(entry: Dict[str, Any], a: str = "", b: str = "", source: Optional[str] = None) -> str:
    """One item: the header naming the card's article then the entry's (a, b: as the step or the writer labels them),
    the deciding_fact as written, «Vale solo se» when given, the source line (source: in place of the entry's -- ""
    gives NOT_IN_ARCHIVE)."""
    lines = [ITEM_HEAD.format(a=a or entry["card"], b=b or entry["other"], fact=entry["deciding_fact"])]
    if entry.get("only_when"):
        lines.append(ONLY_WHEN.format(only_when=entry["only_when"]))
    src = (entry.get("source") or "") if source is None else source
    if src:
        lines.append(SOURCE_LINE.format(source=src))
    elif source is not None:
        lines.append(NOT_IN_ARCHIVE)
    return "\n".join(lines)


def _run(state: Dict[str, Any]) -> Dict[str, Any]:
    return state.setdefault(STATE_KEY, {"fetched": [], "skipped": [], "shown_writer": [], "registry_added": [],
                                        "source_not_found": []})


# --- 1. the other article brought in ------------------------------------------------------------------------------------

def hypothesis_articles(state: Dict[str, Any], posture: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]]
                        ) -> List[str]:
    """The first reading's hypothesis before the fit: the charge already chosen from the read (state «charge», rule
    «read_hypothesis»), then the records each of the read's hypotheses names (posture.named_articles), in order."""
    from . import posture as posture_mod
    out: List[str] = []
    charge = state.get("charge") if isinstance(state.get("charge"), dict) else {}
    if charge.get("rule") == "read_hypothesis" and charge.get("article"):
        out.append(str(charge["article"]))
    records = state.get("records") or {}
    try:
        for h, labels in posture_mod.read_hypotheses(state, posture, rows):
            out += [x for x in posture_mod.named_articles(h, records, labels) if x not in out]
    except Exception:           # noqa: BLE001 -- the read not readable: no hypothesis
        logger.debug("article_pairs: the read's hypotheses not read", exc_info=True)
    return out


def callers(state: Dict[str, Any], posture: Optional[Dict[str, Any]], rows: Sequence[Dict[str, Any]]
            ) -> List[Tuple[str, str]]:
    """[(article, why)] in order: the stated charges, the hypothesis, the live records graded 3 -- each once."""
    from . import interactive_flow as flow
    out: List[Tuple[str, str]] = []
    keys = set()

    def add(label: str, why: str) -> None:
        if label and key(label) not in keys:
            keys.add(key(label))
            out.append((label, why))
    try:
        for x in flow.exposure_stated(state, posture or {}):
            add(str(x), "addebito")
    except Exception:           # noqa: BLE001 -- nothing stated read
        logger.debug("article_pairs: the stated charges not read", exc_info=True)
    for x in hypothesis_articles(state, posture, rows):
        add(x, "ipotesi")
    for label, rec in (state.get("records") or {}).items():
        if isinstance(rec, dict) and not rec.get("dropped") and rec.get("grade") == 3:
            add(str(label), "grado 3")
    return out


def bring_in(state: Dict[str, Any], posture: Optional[Dict[str, Any]], fetch=None, documents=None,
             data: Optional[Dict[str, Any]] = None) -> List[str]:
    """Part 1 (before the fit): the pairs' other articles of the callers that are no live record, read and made records
    of source «coppia»; returns their labels. Recorded in state «article_pairs» (fetched, skipped)."""
    from . import interactive_flow as flow
    got = data if data is not None else loaded()
    run = _run(state)
    run["loaded"] = {k: got[k] for k in ("folder", "files", "cards", "pairs", "entries")}
    run["skipped"] += [dict(x, step="cartella") for x in got["skipped"]]
    if not got["by_card"]:
        return []
    rows = flow._restored_rows(state.get("rows") or [])
    records = state.get("records")
    if not isinstance(records, dict):
        records = state["records"] = {}
    live = {key(x) for x, r in records.items() if isinstance(r, dict) and not r.get("dropped")}
    try:
        removed = flow.fit_removed_keys(state)
    except Exception:           # noqa: BLE001
        removed = set()
    wanted: List[Tuple[str, str]] = []
    taken = set()
    limit = fetch_max()
    for caller, _why in callers(state, posture, rows):
        for other in partners(caller, got):
            k = key(other)
            if k in live or k in taken:
                continue
            taken.add(k)
            if k in removed:
                run["skipped"].append({"step": "fetch", "for": caller, "article": other, "why": WHY_REMOVED})
                continue
            if len(wanted) >= limit:
                run["skipped"].append({"step": "fetch", "for": caller, "article": other, "why": WHY_MAX})
                continue
            wanted.append((caller, other))
    if not wanted:
        return []
    scratch: Dict[str, Any] = {"rows": list(state.get("rows") or []),
                               "charge_aliases": dict(state.get("charge_aliases") or {})}
    read: Dict[str, Any] = {}
    labels = [o for _, o in wanted]
    try:
        out = flow._charge_fetch(scratch, labels, fetch, documents, rows_out=read, quiet=True)
    except Exception as exc:    # noqa: BLE001 -- nothing read: each logged
        out = {"charge": labels, "missing": [{"article": x, "kind": "fetch_failed"} for x in labels]}
        logger.info("article_pairs: the read failed: %s", exc)
    missing = {m["article"]: m for m in out.get("missing") or []}
    names = list(out.get("charge") or labels)
    have = {flow._key(r["_article"]) for r in rows if r.get("_article")}
    added: List[str] = []
    for i, (caller, other) in enumerate(wanted):
        row = read.get(other)
        if row is None:
            kind = (missing.get(other) or {}).get("kind") or "unread"
            why = WHY_ABROGATED if kind == "abrogated" else WHY_NOT_IN_CORPUS if kind == "not_in_corpus" else kind
            run["fetched"].append({"for": caller, "article": other, "ok": False, "why": why})
            continue
        name = names[i] if i < len(names) else other
        if key(name) in live:
            continue
        if flow._key(row["_article"]) not in have:
            state["rows"] = list(state.get("rows") or []) + [flow._compact_row(row)]
            have.add(flow._key(row["_article"]))
        rec = records.get(name)
        kept = RECORD_KEPT.format(article=caller)
        if isinstance(rec, dict):           # a dropped record: back, as a pair's
            rec.update(revived_from=rec.get("dropped"), dropped=None, source=SOURCE, pair_of=caller,
                       grade=rec.get("grade") if isinstance(rec.get("grade"), int) and rec["grade"] >= 2
                       else PAIR_GRADE)
            rec["kept"] = list(rec.get("kept") or []) + [kept]
        else:
            records[name] = {"article": name, "rubrica": flow._row_rubrica(row) or "", "topic": "", "grade": PAIR_GRADE,
                             "issue": "", "kept": [kept], "dropped": None, "requisites": [], "linked": "",
                             "answer": {}, "source": SOURCE, "pair_of": caller}
        live.add(key(name))
        added.append(name)
        run["fetched"].append({"for": caller, "article": name, "ok": True})
    if added:
        state["retrieved"] = list(dict.fromkeys(list(state.get("retrieved") or []) + added))
    return added


def fit_order(labels: Sequence[str], records: Dict[str, Any]) -> List[str]:
    """The fit's labels with the pair records («coppia») right after the last record graded 3 (first with none)."""
    pairs = [x for x in labels if (records.get(x) or {}).get("source") == SOURCE]
    if not pairs:
        return list(labels)
    rest = [x for x in labels if x not in pairs]
    at = max((i + 1 for i, x in enumerate(rest) if (records.get(x) or {}).get("grade") == 3), default=0)
    return rest[:at] + pairs + rest[at:]


# --- 2. the line step ---------------------------------------------------------------------------------------------------

def promote(inp: Dict[str, Any], cands: List[Dict[str, Any]], others: List[Dict[str, Any]],
            data: Optional[Dict[str, Any]] = None
            ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """A C candidate's pair partner among the listed records (R) becomes a C candidate right after it, inside the step's
    cap; never one with a verified «no». A full cap: the last candidate no rule holds there (a charge, the settled
    charge's or the act's road, a note's lead, a pair's own) goes to the listed records; none: not promoted. Returns
    (cands, others, {promoted [{article, next_to, displaced?}], not_promoted [{article, next_to, why}]})."""
    from . import line_step as L
    got = data if data is not None else loaded()
    trace: Dict[str, Any] = {"promoted": [], "not_promoted": []}
    if not got["by_card"] or not cands or not others:
        return cands, others, trace
    cfg = L.config()
    cap = L.APPROVED_SLOTS if L.from_approved() else int(cfg.get("max_candidates") or 6)
    settled_road = str((cfg.get("roads") or {}).get("settled_charge") or "addebito definito")
    norms = {n["article"]: n for n in inp.get("norms") or [] if isinstance(n, dict) and n.get("article")}
    out, rest = list(cands), list(others)
    every = [x["article"] for x in list(cands) + list(others)]
    paired = {a for i, a in enumerate(every) for b in every[i + 1:] if between(a, b, got)} | \
        {b for i, a in enumerate(every) for b in every[i + 1:] if between(a, b, got)}
    for c in list(out):
        for o in list(rest):
            if o not in rest or c not in out or not between(c["article"], o["article"], got):
                continue
            n = norms.get(o["article"])
            if n is None or n.get("fit_no_verified"):
                trace["not_promoted"].append({"article": o["article"], "next_to": c["article"],
                                              "why": WHY_FIT_NO if n is not None else "nessun testo"})
                continue
            displaced = None
            if len(L.grouped(out, inp)) >= cap:
                held = [x for x in out if x.get("charged") or x.get("road") == settled_road or L.act_road(x)
                        or x.get("note_lead") or x["article"] in paired or x is c]
                free = [x for x in out if x not in held]
                if not free:
                    trace["not_promoted"].append({"article": o["article"], "next_to": c["article"], "why": WHY_CAP})
                    continue
                displaced = free[-1]
                out.remove(displaced)
                for x in out:
                    if displaced["id"] in (x.get("capo_ids") or []):
                        x["capo_ids"] = [i for i in x["capo_ids"] if i != displaced["id"]]
            new = L._candidate(n, f"P{len(trace['promoted']) + 1}",
                               PROMOTED_ROAD.format(article=c["article"]), o.get("grade"), inp)
            if L.from_approved() or L.guessed(inp):
                new["verdict"] = L.verdict_of(n)
            new["pair_promoted"] = True
            out.insert(out.index(c) + 1, new)
            rest.remove(o)
            if displaced is not None:
                rest.insert(0, {"id": "", "article": displaced["article"], "rubrica": displaced.get("rubrica") or "",
                                "grade": displaced.get("grade")})
            trace["promoted"].append({"article": o["article"], "next_to": c["article"],
                                      **({"displaced": displaced["article"]} if displaced is not None else {})})
    if trace["promoted"]:
        L._renumber(out)
        for i, o in enumerate(rest):
            o["id"] = f"R{i + 1}"
    return out, rest, trace


def shown_pairs(items: Sequence[Tuple[str, str]], data: Optional[Dict[str, Any]] = None, limit: Optional[int] = None
                ) -> List[Tuple[Dict[str, Any], str, str]]:
    """[(entry, the card's article as the list names it, the other's)] for every pair whose both articles are among
    items ([(label, _)] in the list's order): the entry on the card of the article first in the list (else the other
    card's), at most limit (PAIRS_SHOWN_MAX), in the list's order."""
    got = data if data is not None else loaded()
    room = shown_max() if limit is None else limit
    out: List[Tuple[Dict[str, Any], str, str]] = []
    labels = [x for x, _ in items]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if len(out) >= room:
                return out
            es = between(a, b, got)
            if not es:
                continue
            e = es[0]
            first, second = (a, b) if key(e["card"]) == key(a) else (b, a)
            out.append((e, first, second))
    return out


def line_block(cands: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]],
               data: Optional[Dict[str, Any]] = None) -> Tuple[str, List[List[str]]]:
    """The block after the candidates ("" with no pair among the step's items) and the pairs shown [[a, b]]."""
    got = data if data is not None else loaded()
    if not got["by_card"]:
        return "", []
    items = [(c["article"], "C") for c in cands] + [(o["article"], "R") for o in others]
    shown = shown_pairs(items, got)
    if not shown:
        return "", []
    lines = [LINE_TITLE] + [item_text(e, a, b) for e, a, b in shown] + [LINE_RULE]
    return "\n".join(lines), [[a, b] for _, a, b in shown]


# --- 3. the writer ------------------------------------------------------------------------------------------------------

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}
_RULING_RE = re.compile(
    r"Cass(?:azione)?\.?\s*,?\s*(pen|civ)\.?\s*,?\s*"
    r"(?:(?:Sez(?:ione|\.)?\s*)(Un(?:ite)?\.?|[IVXL]+|\d+)(?:\s*-\s*(\d+))?\s*,?\s*)?"
    r"(?:(sent|ord)(?:enza|inanza|\.)?\s*,?\s*)?n\.?\s*(\d+)\s*/\s*((?:19|20)\d{2})", re.IGNORECASE)


def _roman(text: str) -> Optional[int]:
    total, prev = 0, 0
    for ch in reversed(text.upper()):
        v = _ROMAN.get(ch)
        if v is None:
            return None
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total or None


def parse_ruling(source: str) -> Optional[Dict[str, Any]]:
    """A ruling source's estremi as the registry prints them: {archive, section (the Italgiure code: «U», «2»), sub,
    act (S | O), number, year, estremi «Cass. pen., Sez. 2, n. 45589/2024»} -- the section's Roman numeral read as a
    number, «sent.» / «ord.» kept as the act only; None for an article's text («art. 586 c.p.») or a form not read."""
    m = _RULING_RE.search(str(source or ""))
    if not m:
        return None
    court, sec, sub, act, number, year = m.groups()
    code = ""
    if sec:
        if sec.lower().startswith("un"):
            code = "U"
        else:
            n = int(sec) if sec.isdigit() else _roman(sec)
            if n is None:
                return None
            code = str(n)
    from . import rulings
    p = {"archive": "penale" if court.lower() == "pen" else "civile", "section": (code + (sub or "0")) if code else "",
         "year": year, "number": int(number), "act": {"sent": "S", "ord": "O"}.get((act or "").lower(), "")}
    estremi = rulings.undated(rulings.render_estremi(p)) if code else \
        f"{'Cass. pen.' if p['archive'] == 'penale' else 'Cass. civ.'}, n. {p['number']}/{p['year']}"
    return {**p, "estremi": rulings.undated(estremi)}


LOOKUP_QUERY = (
    "UNWIND $items AS it MATCH (d:Document) WHERE d.document_type = 'interpretation' AND d.file_name =~ it.pattern "
    "RETURN it.key AS key, d.id AS id, d.file_name AS file_name, toString(d.date_enacted) AS date_enacted LIMIT 50")


def file_pattern(p: Dict[str, Any]) -> str:
    """The Cypher regex of the ruling's Italgiure file name (rulings._ITALGIURE_RE's shape)."""
    arch = "snpen" if p["archive"] == "penale" else "snciv"
    sec = re.escape(p["section"][:1]) + (re.escape(p["section"][1:]) if p["section"][1:] not in ("", "0") else r"\w") \
        if p.get("section") else r"\w\w"
    act = {"S": "s", "O": "[oi]"}.get(p.get("act") or "", "[a-z]")
    return f"(?i).*{arch}[@_ ]s{sec}[@_ ]a{p['year']}[@_ ]n0*{p['number']}[@_ ]t{act}.*"


def corpus_rulings(parsed: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """{source: {id, estremi}} for the parsed sources the corpus holds (the graph, read-only); {} when it cannot be
    read (logged)."""
    if not parsed:
        return {}
    try:
        import neo4j
        from .main import NEO4J_DATABASE, driver
        from . import rulings
        items = [{"key": s, "pattern": file_pattern(p)} for s, p in parsed.items()]
        with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
            rows = session.run(LOOKUP_QUERY, items=items).data()
    except Exception as exc:    # noqa: BLE001 -- not read: none found
        logger.info("article_pairs: the corpus lookup failed: %s", exc)
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r["key"] in out:
            continue
        p = rulings.parse_estremi(r.get("file_name") or "") or parsed[r["key"]]
        out[r["key"]] = {"id": str(r["id"]), "estremi": rulings.undated(rulings.render_estremi(p)) if p.get("section")
                         else parsed[r["key"]]["estremi"]}
    return out


def for_writer(state: Dict[str, Any], labels: Sequence[str], lookup: Optional[Callable] = None,
               data: Optional[Dict[str, Any]] = None) -> str:
    """Part 3: the block for the writer ("" with no pair among labels -- the articles handed with their text, in the
    material's order). A ruling source the corpus holds joins state «rulings_record» «kept» under the card's article
    (once), its item's source the registry's estremi; one not held, or with no checked record to join, the item without
    them (NOT_IN_ARCHIVE). Recorded in state «article_pairs» (shown_writer, registry_added, source_not_found)."""
    got = data if data is not None else loaded()
    run = _run(state)
    if not got["by_card"]:
        return ""
    shown = shown_pairs([(x, "") for x in labels], got)
    if not shown:
        return ""
    parsed = {}
    for e, _, _ in shown:
        p = parse_ruling(e.get("source") or "")
        if p is not None:
            parsed[e["source"]] = p
    record = state.get("rulings_record") if isinstance(state.get("rulings_record"), dict) else None
    checked = record is not None and bool(record.get("checked")) and state.get("rulings_check") is not None
    found = (lookup or corpus_rulings)(parsed) if parsed and checked else {}
    items = []
    for e, a, b in shown:
        src = e.get("source") or ""
        if src in parsed:
            hit = found.get(src)
            if hit is None:
                run["source_not_found"].append({"source": src, "estremi": parsed[src]["estremi"], "pair": [a, b],
                                                "why": WHY_NOT_FOUND if checked else WHY_NO_RECORD})
                items.append(item_text(e, a, b, source=""))
                continue
            kept = record.setdefault("kept", [])
            if not any(r.get("estremi") == hit["estremi"] and key(r.get("article")) == key(a) for r in kept):
                kept.append({"id": hit["id"], "estremi": hit["estremi"], "article": a, "passage": e["deciding_fact"],
                             "frase": "", "element": "", "element_id": "", "verso": "neutro", "pair": [a, b],
                             "pair_criterion": True})
                run["registry_added"].append({"estremi": hit["estremi"], "article": a, "pair": [a, b]})
            items.append(item_text(e, a, b, source=hit["estremi"]))
        elif src and re.match(r"^\s*cass", src, re.IGNORECASE):     # a ruling whose estremi are not read
            run["source_not_found"].append({"source": src, "pair": [a, b], "why": WHY_UNPARSED})
            items.append(item_text(e, a, b, source=""))
        else:
            items.append(item_text(e, a, b))
    run["shown_writer"] = [[a, b] for _, a, b in shown]
    return "\n".join([WRITER_TITLE] + items + [WRITER_RULE])


# --- the log ------------------------------------------------------------------------------------------------------------

def summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """The answer's «article_pairs» line: {loaded, fetched, promoted, shown_line, shown_writer, registry_added,
    source_not_found, skipped} -- the line step's from its trace (state «analysis_step» «line_step» «pairs»)."""
    run = (state or {}).get(STATE_KEY) or {}
    trace = (((state or {}).get("analysis_step") or {}).get("line_step") or {}).get("pairs") or {}
    return {"loaded": run.get("loaded") or {}, "fetched": list(run.get("fetched") or []),
            "promoted": list(trace.get("promoted") or []), "shown_line": list(trace.get("shown_line") or []),
            "shown_writer": list(run.get("shown_writer") or []), "registry_added": list(run.get("registry_added") or []),
            "source_not_found": list(run.get("source_not_found") or []),
            "skipped": list(run.get("skipped") or []) + [dict(x, step="linea") for x in trace.get("not_promoted") or []]}


def log_once(state: Dict[str, Any]) -> None:
    """The «article_pairs» line, once per answer (the switch on)."""
    if not enabled() or not isinstance(state, dict) or state.get("_article_pairs_logged"):
        return
    state["_article_pairs_logged"] = True
    _vlog(EVENT, summary(state))


def begin(state: Dict[str, Any]) -> None:
    """Each answer's own: the run's record and the logged mark cleared."""
    if isinstance(state, dict):
        state.pop(STATE_KEY, None)
        state.pop("_article_pairs_logged", None)
