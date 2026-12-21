"""79.19.40.50 (WRITER_MUST_USE, default off): the articles the opinion's body must cite, checked after the writer and
put in by one rewrite of the section that argues the line.

The required set (required): the step's lines -- the lead and every subordinate (opinion_writer.line_labels: each
matter part's too, the «linea difensiva» with them); every rescued article (card_checks: CARD_RESCUE) the fit did not
reject with a verified «no»; and for every pair shown to the writer (state «article_pairs» «shown_writer»,
ARTICLE_PAIRS) with at least one of its two articles a line, both its articles -- the pair counts only with both in the
same section. A pair with neither article a line stays optional. Only articles handed to the writer with their text are
required (one not handed: «not_given», logged).

The check (missing), on the body the writer returned (the computed block is not the body): an article is present when
its number with its code is cited in any form the registry or the writer prints (opinion_writer._cites:
citations.article_refs, a special law's by law_cited); the sections are the body's top headings (draft_headings).

The rewrite (apply): anything missing -- the section that argues the line (line_span: the main-line section as
opinion_writer.main_line_section finds it; with none, the body) rewritten once, given the section as written, each
missing article with the text the writer had (cut at MUST_USE_TEXT_CHARS), each missing pair's item
(article_pairs.item_text), and the case's facts. Code checks the result: shorter than the section, or an article the
section cited gone -- the original kept; still missing something -- the rewrite kept, logged; never a second rewrite.
The rewrite takes the section's place; every check after the writer runs on the final text. MUST_USE_TIMEOUT_S (60):
past it, or a failed call, the original kept.

Logged «writer_must_use» once per answer, uncut: {required, missing_before, rewritten, missing_after, kept «rewrite» |
«original», why, seconds}. Every instruction a draft («bozza», docs/copy_review.md).
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

WRITER_MUST_USE_FLAG = "WRITER_MUST_USE"
TIMEOUT_SETTING = "MUST_USE_TIMEOUT_S"
TIMEOUT_DEFAULT = 60.0
TEXT_CHARS = 1500                                   # MUST_USE_TEXT_CHARS: each missing article's text, at most
EVENT = "writer_must_use"
KEPT_REWRITE = "rewrite"
KEPT_ORIGINAL = "original"
WHY_NOTHING = "niente da aggiungere"
WHY_SHORTER = "riscrittura più corta della sezione"
WHY_DROPPED = "riscrittura senza un articolo che la sezione citava"
WHY_STILL = "riscrittura tenuta: manca ancora qualcosa"
WHY_DONE = "riscrittura tenuta: completa"
WHY_TIMEOUT = "tempo scaduto"
WHY_FAILED = "chiamata fallita"
WHY_EMPTY = "risposta vuota"

REWRITE_SYSTEM = {                                                                                   # «bozza»
    "it": ("Ricevi una sezione di un parere legale e alcuni articoli (con il loro testo) o distinzioni tra articoli che "
           "la sezione non cita. Riscrivi la sezione aggiungendo ciascuno di essi, ciascuno con il fatto del caso su "
           "cui si fonda. Non cambiare nient'altro: lo stesso titolo, le stesse frasi, gli stessi articoli, nello "
           "stesso ordine. Non tagliare nulla. Cita ogni articolo con il suo numero e il suo codice o la sua legge. "
           "Rispondi solo con la sezione riscritta, senza premesse."),
    "en": ("You receive a section of a legal opinion and some articles (with their text) or distinctions between "
           "articles the section does not cite. Rewrite the section adding each of them, each with the fact of the "
           "case it rests on. Change nothing else: the same heading, the same sentences, the same articles, in the "
           "same order. Do not cut anything. Cite each article by its number and its code or law. Reply with the "
           "rewritten section only, with no preamble."),
}
REWRITE_HEAD = {"it": ("SEZIONE COME SCRITTA:", "ARTICOLI DA AGGIUNGERE:", "DISTINZIONI DA AGGIUNGERE:",
                       "FATTI DEL CASO:"),                                                           # «bozza»
                "en": ("THE SECTION AS WRITTEN:", "ARTICLES TO ADD:", "DISTINCTIONS TO ADD:", "THE CASE'S FACTS:")}


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(WRITER_MUST_USE_FLAG, False)


def timeout_s() -> float:
    raw = os.getenv(TIMEOUT_SETTING)
    if raw is None or not str(raw).strip():
        return TIMEOUT_DEFAULT
    try:
        v = float(str(raw).strip())
    except ValueError:
        logger.warning("must_use: %s=%r is not a number: %s", TIMEOUT_SETTING, raw, TIMEOUT_DEFAULT)
        return TIMEOUT_DEFAULT
    return v if v > 0 else TIMEOUT_DEFAULT


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("must_use: %s not logged", event, exc_info=True)


def _same(a: Any, b: Any) -> bool:
    from .opinion_writer import _key
    return _key(a) == _key(b)


# --- the required set ---------------------------------------------------------------------------------------------------

def required(state: Dict[str, Any], verified: Optional[Dict[str, Any]], given: Sequence[str]
             ) -> Dict[str, Any]:
    """{articles [labels, the lines first], pairs [[a, b]], not_given [labels]}."""
    from . import card_checks, distinction_notes, fit_feed
    from .opinion_writer import line_labels
    lines = line_labels(verified)
    wanted: List[str] = list(lines)
    # 79.19.40.51 (part 3): each applied note's «lead» and the articles its text names as the main line
    notes_wanted = distinction_notes.must_use_articles(state)
    wanted += notes_wanted
    verdicts = fit_feed.verdicts(state)
    for x in card_checks.rescued(state):
        v = next((verdicts[k] for k in verdicts if _same(k, x)), None)
        if not (v and v.get("fit") == "no" and v.get("state") == "verified"):
            wanted.append(x)
    pairs: List[List[str]] = []
    shown = ((state.get("article_pairs") or {}).get("shown_writer") or []) if isinstance(state, dict) else []
    for p in shown:
        if isinstance(p, (list, tuple)) and len(p) == 2 and any(_same(a, y) for a in p for y in lines):
            pairs.append([str(p[0]), str(p[1])])
            wanted += [str(p[0]), str(p[1])]
    out: List[str] = []
    for x in wanted:
        if not any(_same(x, y) for y in out):
            out.append(x)
    as_given = []
    not_given = []
    for x in out:
        g = next((y for y in given if _same(x, y)), None)
        if g is None and any(x == y for y in notes_wanted):     # 79.19.40.51: a note's article by its identity too
            g = next((y for y in given if distinction_notes.identity(y) == distinction_notes.identity(x)), None)
        (as_given.append(g) if g is not None else not_given.append(x))
    pairs = [p for p in pairs if all(any(_same(a, y) for y in as_given) for a in p)]
    pairs = [[next(y for y in as_given if _same(a, y)) for a in p] for p in pairs]
    return {"articles": as_given, "pairs": pairs, "not_given": not_given,
            **({"from_notes": list(notes_wanted)} if notes_wanted else {})}


# --- the check ----------------------------------------------------------------------------------------------------------

def sections(text: str) -> List[str]:
    """The body's sections: split at its top headings (opinion_writer.draft_headings, a bold lead aside); none: one."""
    from .opinion_writer import LEAD_RANK, draft_headings
    lines = (text or "").split("\n")
    heads = [h for h in draft_headings(lines) if h["rank"] < LEAD_RANK]
    if not heads:
        return [text or ""]
    top = min(h["rank"] for h in heads)
    cuts = [h["at"] for h in heads if h["rank"] == top]
    starts = ([0] if cuts[0] > 0 else []) + cuts
    return ["\n".join(lines[a:b]) for a, b in zip(starts, starts[1:] + [len(lines)])]


def present(text: str, label: str) -> bool:
    from .opinion_writer import _cites
    return _cites(text or "", label)


def missing(text: str, need: Dict[str, Any]) -> Dict[str, Any]:
    """{articles [not cited], pairs [[a, b] not both in one section]}."""
    parts = sections(text)
    return {"articles": [x for x in need["articles"] if not present(text, x)],
            "pairs": [p for p in need["pairs"] if not any(present(s, p[0]) and present(s, p[1]) for s in parts)]}


def _flat(m: Dict[str, Any]) -> List[Any]:
    return list(m["articles"]) + [list(p) for p in m["pairs"]]


def line_span(text: str) -> Tuple[int, int]:
    """(first line, line past the last) of the section that argues the line -- the main-line section as
    opinion_writer.main_line_section finds it (a heading naming the main line, else the sentence announcing it, to the
    next heading); none: the whole body."""
    from .opinion_writer import _MAIN_LINE_RE, _unbold, draft_headings
    lines = (text or "").split("\n")
    heads = draft_headings(lines)
    main = [h for h in heads if _MAIN_LINE_RE.search(h["title"])]
    if main:
        top = min(h["rank"] for h in main)
        anchor = next(h for h in main if h["rank"] == top)
        end = next((h["at"] for h in heads if h["at"] > anchor["at"] and h["rank"] <= anchor["rank"]
                    and not _MAIN_LINE_RE.match(h["title"])), len(lines))
        return anchor["at"], end
    starts = {h["at"] for h in heads if h["kind"] != "lead"}
    for at, line in enumerate(lines):
        if at not in starts and line.strip() and _MAIN_LINE_RE.search(_unbold(line)):
            return at, next((x for x in sorted(starts) if x > at), len(lines))
    return 0, len(lines)


# --- the rewrite --------------------------------------------------------------------------------------------------------

def rewrite_messages(section: str, gone: Dict[str, Any], texts: Sequence[Dict[str, Any]], case: str,
                     lang: str = "it") -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import article_pairs
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    head, arts, dists, facts = REWRITE_HEAD[lang]
    parts = [f"{head}\n{section.strip()}"]
    if gone["articles"]:
        items = []
        for x in gone["articles"]:
            t = next((t for t in texts if _same(t.get("label"), x)), {})
            body = " ".join(str(t.get("text") or "").split())
            body = body[:TEXT_CHARS] + (" […]" if len(body) > TEXT_CHARS else "")
            rub = str(t.get("rubrica") or "").strip()
            items.append(f"- art. {x}" + (f" ({rub})" if rub else "") + (f": {body}" if body else ""))
        parts.append(f"{arts}\n" + "\n".join(items))
    if gone["pairs"]:
        items = []
        for a, b in gone["pairs"]:
            entries = article_pairs.between(a, b)
            items.append(article_pairs.item_text(entries[0], a, b) if entries else f"- art. {a} / art. {b}")
        parts.append(f"{dists}\n" + "\n".join(items))
    parts.append(f"{facts}\n{(case or '').strip()}")
    return [SystemMessage(content=REWRITE_SYSTEM[lang]), HumanMessage(content="\n\n".join(parts))]


def _default_call(messages: List[Any], max_tokens: int) -> str:
    from .opinion_writer import _default_call as writer_call
    return writer_call(messages, max_tokens)


def apply(state: Dict[str, Any], verified: Optional[Dict[str, Any]], raw: str, given: Sequence[str],
          texts: Sequence[Dict[str, Any]], case: str, call: Optional[Callable[[List[Any], int], str]] = None,
          limit: Optional[int] = None) -> str:
    """The body with the required articles in: the original, or the line section rewritten once. Logged."""
    from .card_checks import _timed
    t0 = time.time()
    need = required(state, verified, given)
    before = missing(raw, need)
    log: Dict[str, Any] = {"required": need["articles"] + [list(p) for p in need["pairs"]],
                           "missing_before": _flat(before), "rewritten": False, "missing_after": _flat(before),
                           "kept": KEPT_ORIGINAL, "why": "", "seconds": 0.0}
    if need["not_given"]:
        log["not_given"] = need["not_given"]
    if need.get("from_notes"):          # 79.19.40.51 (part 3): the applied notes' articles among the required
        log["from_notes"] = need["from_notes"]
    out = raw
    if not _flat(before):
        log["why"] = WHY_NOTHING
    else:
        lines = raw.split("\n")
        a, b = line_span(raw)
        section = "\n".join(lines[a:b])
        log["section"] = {"from_line": a, "to_line": b, "chars": len(section)}
        messages = rewrite_messages(section, before, texts, case, state.get("lang") or "it")
        fn = call or _default_call
        if limit is None:
            from .opinion_writer import max_tokens
            limit = max_tokens()
        try:
            new = str(_timed(lambda: fn(messages, limit), timeout_s()) or "").strip()
        except FutureTimeout:
            new, log["why"] = None, WHY_TIMEOUT
        except Exception as exc:    # noqa: BLE001 -- the original stands
            new, log["why"] = None, f"{WHY_FAILED}: {type(exc).__name__}: {exc}"[:200]
        if new is not None:
            log["rewritten"] = True
            from .opinion_writer import _named
            had = _named(section, list(given))
            lost = [x for x in had if not present(new, x)]
            if not new:
                log["why"] = WHY_EMPTY
            elif len(new) < len(section.strip()):
                log["why"] = WHY_SHORTER
                log["rewrite_chars"] = len(new)
            elif lost:
                log["why"] = WHY_DROPPED
                log["lost"] = lost
            else:
                tail = len(lines[a:b]) - len("\n".join(lines[a:b]).rstrip("\n").split("\n")) \
                    if section.strip() else 0       # the blank lines before the next heading kept
                out = "\n".join(lines[:a] + [new] + [""] * tail + lines[b:])
                after = missing(out, need)
                log.update(kept=KEPT_REWRITE, missing_after=_flat(after),
                           why=WHY_STILL if _flat(after) else WHY_DONE, rewrite_chars=len(new))
    log["seconds"] = round(time.time() - t0, 2)
    if isinstance(state, dict) and not state.get("_writer_must_use_logged"):
        state["_writer_must_use_logged"] = True
        _vlog(EVENT, log)
    if isinstance(state, dict):
        state[EVENT] = log
    return out
