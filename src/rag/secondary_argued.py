"""79.19.40.58 (SECONDARY_ARGUED, default off): the opinion argues its secondary set, not only its main line.

The main line is checked strictly (WRITER_LINE_HOLDS); a subordinate line only has to appear (WRITER_MUST_USE), and an
applied note's articles reach the writer as material no one checks. On an opinion only (not the institutes form, not
an act request), code builds the required secondary set before the writer (required):
  (1) every subordinate line the line step kept (analysis_step.line_entries, kind «linea_subordinata», each matter
      part's too) -- not the client's main line, not the accusation's thesis;
  (2) each applied note's «fetch» articles handed to the writer with their text, in the note's own «fetch» order, the
      notes in their applied order -- not an article already a line (lead, subordinate, «linea difensiva»), not the
      remedy of REMEDY_BY_STAGE, not an article of a procedure code (c.p.a., c.p.c., c.p.p.); at most SECONDARY_NOTE_MAX
      (4) per answer, the rest logged in «beyond_cap».
Nothing else: other approved material stays optional.

The writer's message gets one block (block: BLOCK_*) listing the set and asking, after the main-line section, a section
«In via subordinata» (a paragraph per subordinate line) and a section «Circostanze e argomenti ulteriori» (a paragraph
per note article): the rule in one sentence, the fact of the case it rests on, what follows for the client; with the
fact not stated, «da verificare» and what to ask.

The check (check), by code on the body: an article is argued when a paragraph outside the main-line section (main_span:
must_use.line_span, cut at a secondary heading inside it; no main-line section, nothing excluded) names it (must_use.
present: any form the registry and the writer print), is at least SECONDARY_MIN_CHARS (250) long, and shares a run of
RUN_WORDS (4) consecutive content words with one sentence of the case (the fit's plain words: accents folded,
punctuation out, lowercased; claims_first.STOP_WORDS out) or says «da verificare».

Something not argued: one addendum call (addendum_messages) writes only the missing paragraphs -- given the case, the
main line and its one-sentence reason, each missing article's text as the writer had it (cut as WRITER_MUST_USE cuts
it) and, for a note article, the note's paragraph naming it. Each returned paragraph checked as above; one that fails
is dropped and logged; no second call. Code inserts the kept ones (insert) under the two headings -- an existing one
(SUB_HEAD_RE, MORE_HEAD_RE) at its section's end, else created after the main-line and remedy sections -- the body
already written untouched; the computed block is printed after the body (opinion_writer.final_text). The call is
measured and trimmed as the rewrite is (79.19.40.57: must_use.rewrite_fit, its record under the writer's
«writer_context» as «secondary»), at most SECONDARY_TIMEOUT_S (45); past it or failed, the body as written. Runs in
opinion_writer.write after must_use.apply and before every check after the writer. It never changes the line, the
roles or the remedy.

Logged «secondary_argued» once per answer, uncut. Every printed line and instruction a draft («bozza»,
docs/copy_review.md).
"""
from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "SECONDARY_ARGUED"
EVENT = "secondary_argued"
LOGGED = "_secondary_argued_logged"
WORK = "_secondary_argued_work"         # the set built before the writer, never logged
NOTE_MAX_SETTING = "SECONDARY_NOTE_MAX"
NOTE_MAX_DEFAULT = 4
MIN_CHARS_SETTING = "SECONDARY_MIN_CHARS"
MIN_CHARS_DEFAULT = 250
TIMEOUT_SETTING = "SECONDARY_TIMEOUT_S"
TIMEOUT_DEFAULT = 45.0
RUN_WORDS = 4                           # consecutive content words shared with one sentence of the case
SUBORDINATE_KIND = "linea_subordinata"

HEAD_SUB = "In via subordinata"                                                                     # «bozza»
HEAD_MORE = "Circostanze e argomenti ulteriori"                                                     # «bozza»
TO_VERIFY = "da verificare"                                                                         # «bozza»
SUB_HEAD_RE = re.compile(r"\b(?:in\s+via\s+subordinata|linee?\s+subordinat[ae]|subordinatamente)\b", re.IGNORECASE)
MORE_HEAD_RE = re.compile(r"\b(?:circostanz[ae]|argomenti\s+ulteriori|ulteriori\s+argomenti)\b", re.IGNORECASE)

# the writer's block («bozza»)
BLOCK_HEAD = "ARGOMENTI DA SVILUPPARE DOPO LA LINEA PRINCIPALE:"                                    # «bozza»
BLOCK_SUB = ("Dopo la sezione sulla linea principale, una sezione «" + HEAD_SUB + "» con un paragrafo per ciascuna di "
             "queste linee subordinate:")                                                          # «bozza»
BLOCK_MORE = ("Poi una sezione «" + HEAD_MORE + "» con un paragrafo per ciascuno di questi articoli:")   # «bozza»
BLOCK_ITEM = "- art. {article}"                                                                     # «bozza»
BLOCK_RULE = ("Ogni paragrafo: la regola in una frase, il fatto del caso su cui si fonda, che cosa ne segue per "
              "l'assistito. Cita l'articolo con il suo numero e il suo codice o la sua legge. Se il caso non dice il "
              "fatto, scrivi «" + TO_VERIFY + "» e che cosa chiedere.")                             # «bozza»

# the addendum call («bozza»)
ADD_SYSTEM = ("Ricevi i fatti di un caso, la linea principale di un parere legale già scritto e alcuni articoli che il "
              "parere non argomenta. Scrivi soltanto un paragrafo per ciascun articolo, nell'ordine dato. Ogni "
              "paragrafo comincia con una riga che contiene solo il segno [[art. NUMERO CODICE]] dell'articolo, poi: la "
              "regola in una frase, il fatto del caso su cui si fonda, che cosa ne segue per l'assistito. Cita "
              "l'articolo con il suo numero e il suo codice o la sua legge. Se il caso non dice il fatto, scrivi «"
              + TO_VERIFY + "» e che cosa chiedere. Non ripetere la linea principale, non scrivere titoli, premesse "
              "o conclusioni.")                                                                     # «bozza»
ADD_HEAD = ("FATTI DEL CASO:", "LINEA PRINCIPALE:", "ARTICOLI DA ARGOMENTARE:", "Linea subordinata",
            "Articolo indicato dalla nota", "Paragrafo della nota che lo nomina:")                  # «bozza»
MARK_RE = re.compile(r"^\s*\[\[\s*(?:art\.?\s*)?(?P<label>[^\]]+?)\s*\]\]\s*:?\s*", re.IGNORECASE)

# why the check did not run, and why a paragraph was dropped («bozza», log)
WHY_FORM = "modulo degli istituti"                                                                  # «bozza» (log)
WHY_ACT = "richiesta di un atto"                                                                    # «bozza» (log)
WHY_NOTHING = "nessuna linea subordinata e nessuna nota applicata: nulla da argomentare"            # «bozza» (log)
WHY_NO_TEXT = "nessun parere scritto"                                                               # «bozza» (log)
DROP_SHORT = "paragrafo troppo corto ({n} caratteri, minimo {min})"                                 # «bozza» (log)
DROP_OTHER = "non nomina l'articolo (nomina {other})"                                               # «bozza» (log)
DROP_UNNAMED = "non nomina l'articolo"                                                              # «bozza» (log)
DROP_NO_FACT = "nessun fatto del caso e nessun «" + TO_VERIFY + "»"                                 # «bozza» (log)
DROP_TWICE = "secondo paragrafo per lo stesso articolo"                                             # «bozza» (log)
DROP_NOT_ASKED = "paragrafo per un articolo non richiesto"                                          # «bozza» (log)
DROP_MISSING = "nessun paragrafo restituito"                                                        # «bozza» (log)
DROP_TIMEOUT = "tempo scaduto"                                                                      # «bozza» (log)
DROP_FAILED = "chiamata fallita"                                                                    # «bozza» (log)


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _number(name: str, default: float, integer: bool) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = int(str(raw).strip()) if integer else float(str(raw).strip())
    except ValueError:
        logger.warning("secondary_argued: %s=%r is not a number: %s", name, raw, default)
        return default
    return v if v > 0 else default


def note_max() -> int:
    """SECONDARY_NOTE_MAX: 0 -- no note article required; not a number or below 0: the default."""
    raw = os.getenv(NOTE_MAX_SETTING)
    if raw is not None and str(raw).strip() == "0":
        return 0
    return int(_number(NOTE_MAX_SETTING, NOTE_MAX_DEFAULT, True))


def min_chars() -> int:
    return int(_number(MIN_CHARS_SETTING, MIN_CHARS_DEFAULT, True))


def timeout_s() -> float:
    return float(_number(TIMEOUT_SETTING, TIMEOUT_DEFAULT, False))


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("secondary_argued: %s not logged", event, exc_info=True)


def new_record() -> Dict[str, Any]:
    return {"ran": False, "why_not": "", "subordinates": [], "note_articles": [], "beyond_cap": [],
            "argued_before": [], "missing": [], "addendum_call": False, "added": [], "dropped": [], "seconds": 0.0}


# --- the required set ---------------------------------------------------------------------------------------------------

def _same(a: Any, b: Any) -> bool:
    from . import distinction_notes as dn
    from .opinion_writer import _key
    return _key(a) == _key(b) or (bool(dn.norm(a)) and dn.identity(a) == dn.identity(b))


def act_request(state: Dict[str, Any]) -> bool:
    """An act asked: the recipe's form «atto» (answered with the opinion when ACT_DRAFTING is off), or the blueprint's
    «asked» «atto»."""
    intake = (state or {}).get("intake") or {}
    return str((state or {}).get("request_form") or "") == "atto" or str(intake.get("form") or "") == "atto" \
        or str((intake.get("blueprint") or {}).get("asked") or "") == "atto"


def why_not(state: Dict[str, Any]) -> str:
    from .opinion_writer import istituti_form
    if istituti_form(state):
        return WHY_FORM
    if act_request(state):
        return WHY_ACT
    return ""


def subordinate_labels(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> List[str]:
    """The step's subordinate lines (each matter part's too), each once: not the client's main line, not a line the
    defence relabel marks as the accusation's."""
    from . import must_use
    from .analysis_step import line_entries
    from .opinion_writer import _analyses, defence_lines
    main = must_use.client_line(verified, state)[0]
    accusa = defence_lines(verified)[0]
    r = (verified or {}).get("relabel") if isinstance(verified, dict) else None
    accuse = ([accusa] + [str(x) for x in (r or {}).get("accuse") or []]) if accusa else []
    out: List[str] = []
    for _, a in _analyses(verified):
        for kind, x in line_entries(a):
            label = str(x["articolo"])
            if kind != SUBORDINATE_KIND or (main and _same(label, main)) or any(y and _same(label, y) for y in accuse):
                continue
            if not any(_same(label, y) for y in out):
                out.append(label)
    return out


def remedy_labels(state: Dict[str, Any]) -> List[str]:
    """REMEDY_BY_STAGE's remedy: the row's articles, the note's lead it names, the check's accepted ones."""
    from . import remedy_by_stage
    if not remedy_by_stage.enabled() or not isinstance(state, dict):
        return []
    rec = state.get(remedy_by_stage.KEY) if isinstance(state.get(remedy_by_stage.KEY), dict) else {}
    work = state.get(remedy_by_stage.WORK) if isinstance(state.get(remedy_by_stage.WORK), dict) else {}
    note = rec.get("note_remedy") if isinstance(rec.get("note_remedy"), dict) else {}
    return [str(x) for x in list(rec.get("articles") or []) + ([note["lead"]] if note.get("lead") else [])
            + list(work.get("accept") or []) + list(work.get("writer") or [])]


def applied_notes(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The applied notes, in their applied order (DISTINCTION_NOTES on)."""
    from . import distinction_notes as dn
    got = (state or {}).get("distinction_notes")
    if not dn.enabled() or not isinstance(got, dict):
        return []
    by_id = {str(n.get("id")): n for n in dn.notes()}
    return [by_id[str(i)] for i in got.get("applied") or [] if str(i) in by_id]


def required(state: Dict[str, Any], verified: Optional[Dict[str, Any]], texts: Sequence[Dict[str, Any]]
             ) -> Dict[str, Any]:
    """{subordinates [labels], note_articles [{note, article}], beyond_cap [{note, article}]} -- the article labels as
    the writer was handed them when it was."""
    from . import distinction_notes as dn
    from .opinion_writer import defence_lines, line_labels
    from .remedy_by_stage import _law, procedure_codes
    given = [str(t["label"]) for t in texts or [] if t.get("text") and t.get("label")]

    def as_given(x: str) -> str:
        return next((y for y in given if _same(x, y)), x)
    subs = [as_given(x) for x in subordinate_labels(state, verified)]
    lines = list(line_labels(verified)) + [x for x in defence_lines(verified) if x]
    taken = lines + subs + remedy_labels(state)
    codes = procedure_codes()
    picked: List[Dict[str, str]] = []
    over: List[Dict[str, str]] = []
    cap = note_max()
    # 79.19.40.63 (part 2, NOTE_AUTHORITY): only a note at fix or bound argued (dn.leading_notes; off: every one)
    for note in dn.leading_notes(state, applied_notes(state)):
        for x in note.get("fetch") or []:
            label = next((y for y in given if _same(x, y)), None)
            if label is None or any(_same(label, y) for y in taken) or _law(label) in codes:
                continue
            if any(_same(label, e["article"]) for e in picked + over):
                continue
            entry = {"note": str(note.get("id") or ""), "article": label}
            (picked if len(picked) < cap else over).append(entry)
    return {"subordinates": subs, "note_articles": picked, "beyond_cap": over}


def prepare(state: Dict[str, Any], verified: Optional[Dict[str, Any]], texts: Sequence[Dict[str, Any]]
            ) -> Optional[Dict[str, Any]]:
    """Before the writer (switch on): the record and the set in the state (WORK); None with the switch off."""
    if not enabled() or not isinstance(state, dict):
        return None
    t0 = time.time()
    state.pop(LOGGED, None)
    state.pop(WORK, None)
    rec = new_record()
    rec["why_not"] = why_not(state)
    if not rec["why_not"]:
        got = required(state, verified, texts)
        rec.update(got)
        if not got["subordinates"] and not got["note_articles"]:
            rec["why_not"] = WHY_NOTHING
        else:
            rec["ran"] = True
    rec["seconds"] = round(time.time() - t0, 2)
    state[WORK] = rec
    return rec


def block(rec: Optional[Dict[str, Any]]) -> str:
    """The writer's block ("" with nothing required)."""
    if not isinstance(rec, dict) or not rec.get("ran"):
        return ""
    parts = [BLOCK_HEAD]
    if rec["subordinates"]:
        parts.append(BLOCK_SUB + "\n" + "\n".join(BLOCK_ITEM.format(article=x) for x in rec["subordinates"]))
    if rec["note_articles"]:
        parts.append(BLOCK_MORE + "\n" + "\n".join(BLOCK_ITEM.format(article=e["article"])
                                                   for e in rec["note_articles"]))
    parts.append(BLOCK_RULE)
    return "\n".join(parts)


# --- the check ----------------------------------------------------------------------------------------------------------

def content_words(text: Any) -> List[str]:
    """The fit's plain words (applicability._plain_words: accents folded, punctuation out, lowercased), the stop
    words (claims_first.STOP_WORDS) out."""
    from .applicability import _plain_words
    from .claims_first import STOP_WORDS
    return [w for w in _plain_words(text) if w not in STOP_WORDS]


def case_sentences(case: str) -> List[str]:
    return [" ".join(x.split()) for x in re.split(r"(?<=[.;!?])\s+|\n+", case or "") if x.strip()]


def rests_on_case(paragraph: str, sentences: Sequence[str], n: int = RUN_WORDS) -> bool:
    """The paragraph shares a run of n consecutive content words with one sentence of the case."""
    words = content_words(paragraph)
    grams = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    if not grams:
        return False
    for s in sentences:
        t = content_words(s)
        if any(tuple(t[i:i + n]) in grams for i in range(len(t) - n + 1)):
            return True
    return False


def says_to_verify(paragraph: str) -> bool:
    from .applicability import _plain_words
    return " ".join(_plain_words(TO_VERIFY)) in " ".join(_plain_words(paragraph))


def main_span(text: str) -> Tuple[int, int]:
    """(first line, line past the last) of the main-line section (must_use.line_span), cut at the first heading
    inside it that opens a secondary section (SUB_HEAD_RE, MORE_HEAD_RE); (0, 0) with no main-line section."""
    from . import must_use
    from .opinion_writer import draft_headings, main_line_section
    if main_line_section(text)["form"] == "none":
        return 0, 0
    a, b = must_use.line_span(text)
    for h in draft_headings((text or "").split("\n")):
        if a < h["at"] < b and (SUB_HEAD_RE.search(h["title"]) or MORE_HEAD_RE.search(h["title"])):
            return a, h["at"]
    return a, b


def paragraphs(text: str) -> List[Tuple[int, str]]:
    """(first line, text) of the body's paragraphs: runs of lines between blank lines, heading lines (a bold lead's
    text kept) out."""
    from .opinion_writer import LEAD_RANK, draft_headings
    lines = (text or "").split("\n")
    heads = {h["at"]: h for h in draft_headings(lines)}
    out: List[Tuple[int, str]] = []
    start, buf = None, []
    for at, line in enumerate(lines + [""]):
        h = heads.get(at)
        if not line.strip() or (h is not None and h["rank"] < LEAD_RANK):
            if buf:
                out.append((start, "\n".join(buf)))
            start, buf = None, []
            continue
        if start is None:
            start = at
        buf.append(line)
    return out


def paragraph_fails(paragraph: str, label: str, sentences: Sequence[str], others: Sequence[str] = ()) -> str:
    """"" when the paragraph argues the article; else why not (DROP_*)."""
    from . import must_use
    from .opinion_writer import _named
    body = MARK_RE.sub("", paragraph, count=1)
    if not must_use.present(body, label):
        named = [x for x in _named(body, list(others)) if not _same(x, label)]
        return DROP_OTHER.format(other=", ".join(named)) if named else DROP_UNNAMED
    n = len(body.strip())
    if n < min_chars():
        return DROP_SHORT.format(n=n, min=min_chars())
    if not (rests_on_case(body, sentences) or says_to_verify(body)):
        return DROP_NO_FACT
    return ""


def check(text: str, labels: Sequence[str], case: str) -> Dict[str, List[str]]:
    """{argued, missing}: each label argued in a paragraph outside the main-line section, or not."""
    a, b = main_span(text)
    sentences = case_sentences(case)
    outside = [p for at, p in paragraphs(text) if not a <= at < b]
    argued = [x for x in labels if any(not paragraph_fails(p, x, sentences) for p in outside)]
    return {"argued": argued, "missing": [x for x in labels if x not in argued]}


# --- the addendum -------------------------------------------------------------------------------------------------------

def main_line(state: Dict[str, Any], verified: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """(the client's main line, its one-sentence reason: the line's «tesi», first sentence) -- the step's lead when
    the client's line is not read (must_use.client_line)."""
    from . import must_use
    from .analysis_step import line_entries
    from .opinion_writer import _analyses
    line = must_use.client_line(verified, state)[0]
    entries = [x for _, a in _analyses(verified) for _, x in line_entries(a)]
    if not line and entries:
        line = str(entries[0]["articolo"])
    x = next((x for x in entries if _same(x["articolo"], line)), {}) if line else {}
    why = " ".join(str(x.get("tesi") or "").split())
    first = re.split(r"(?<=[.;!?])\s+", why)[0] if why else ""
    return line, first


def note_paragraph(note_id: str, label: str) -> str:
    """The note's paragraph that names the article ("" none)."""
    from . import distinction_notes as dn
    from . import must_use
    note = next((n for n in dn.notes() if str(n.get("id")) == str(note_id)), None)
    for p in re.split(r"\n\s*\n", str((note or {}).get("text") or "")):
        if p.strip() and must_use.present(p, label):
            return " ".join(p.split())
    return ""


def addendum_messages(case: str, line: Tuple[str, str], items: Sequence[Dict[str, Any]],
                      texts: Sequence[Dict[str, Any]]) -> List[Any]:
    """[system, human]. items: [{article, kind «sub» / «note», note (id)}]."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from .must_use import _article_item
    facts, main, arts, sub_word, note_word, note_par = ADD_HEAD
    parts = [f"{facts}\n{(case or '').strip()}"]
    if line[0]:
        parts.append(f"{main}\nart. {line[0]}" + (f" — {line[1]}" if line[1] else ""))
    rows = []
    for it in items:
        row = f"{_article_item(it['article'], texts)}\n  ({sub_word if it['kind'] == 'sub' else note_word})"
        if it["kind"] == "note":
            par = note_paragraph(it.get("note") or "", it["article"])
            if par:
                row += f"\n  {note_par} {par}"
        rows.append(row)
    parts.append(f"{arts}\n" + "\n".join(rows))
    return [SystemMessage(content=ADD_SYSTEM), HumanMessage(content="\n\n".join(parts))]


def reply_paragraphs(raw: str, wanted: Sequence[str], others: Sequence[str]
                     ) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """({article: its paragraph}, dropped [{article, why}]) -- a mark ([[art. …]]) opens a paragraph, an unmarked block
    right after it is its continuation (one paragraph); with no mark, each block goes to the first asked article it
    names. A second paragraph for the same article, and one for an article not asked (or naming none), dropped. Each
    kept paragraph is checked by the caller (paragraph_fails)."""
    from .opinion_writer import _named
    items: List[List[Any]] = []             # [mark label or None, body]
    for b in [b.strip() for b in re.split(r"\n\s*\n", raw or "") if b.strip()]:
        m = MARK_RE.match(b)
        if m:
            items.append([m.group("label").strip(), MARK_RE.sub("", b, count=1).strip()])
        elif items and items[-1][0] is not None:
            items[-1][1] = f"{items[-1][1]} {' '.join(b.split())}".strip()
        else:
            items.append([None, b])
    got: Dict[str, str] = {}
    dropped: List[Dict[str, str]] = []
    for mark, body in items:
        if mark is not None:
            target = next((x for x in wanted if _same(x, mark)), None)
        else:
            named = _named(body, list(wanted) + list(others))
            target = next((y for x in named for y in wanted if _same(x, y)), None)
        if target is None:
            named = _named(body, list(others))
            dropped.append({"article": mark if mark is not None else (named[0] if named else ""),
                            "why": DROP_NOT_ASKED if mark is not None or named else DROP_UNNAMED})
        elif target in got:
            dropped.append({"article": target, "why": DROP_TWICE})
        else:
            got[target] = body
    return got, dropped


def _heading(text: str, title: str) -> str:
    """A heading in the draft's own form: the main-line heading's (markdown at its level, or bold), else «## »."""
    from .opinion_writer import _MAIN_LINE_RE, draft_headings
    heads = draft_headings((text or "").split("\n"))
    ref = next((h for h in heads if _MAIN_LINE_RE.search(h["title"]) and h["kind"] != "lead"), None) or \
        next((h for h in heads if h["kind"] != "lead"), None)
    if ref is not None and ref["kind"] == "bold":
        return f"**{title}**"
    level = len(re.match(r"^\s*(#+)", (text or "").split("\n")[ref["at"]]).group(1)) if ref is not None else 2
    return f"{'#' * level} {title}"


def _section_end(lines: Sequence[str], at: int) -> int:
    from .opinion_writer import draft_headings
    heads = draft_headings(lines)
    h = next(h for h in heads if h["at"] == at)
    return next((x["at"] for x in heads if x["at"] > at and x["rank"] <= h["rank"]), len(lines))


def _find_section(lines: Sequence[str], pattern: "re.Pattern") -> Optional[int]:
    from .opinion_writer import LEAD_RANK, draft_headings
    return next((h["at"] for h in draft_headings(lines) if h["rank"] < LEAD_RANK and pattern.search(h["title"])), None)


def insert_at(text: str, state: Dict[str, Any]) -> int:
    """The line after the main-line section and the remedy section (REMEDY_BY_STAGE's heading), whichever ends later;
    the body's end with neither."""
    from . import remedy_by_stage
    from .opinion_writer import main_line_section
    lines = (text or "").split("\n")
    ends = []
    if main_line_section(text)["form"] != "none":
        from . import must_use
        ends.append(must_use.line_span(text)[1])
    if remedy_by_stage.pending(state) is not None:
        found = remedy_by_stage.check(state, text)
        if found["found"]:
            from .opinion_writer import draft_headings
            h = next((h for h in draft_headings(lines) if str(h.get("title") or "") == found["heading"]), None)
            if h is not None:
                ends.append(_section_end(lines, h["at"]))
    return max(ends) if ends else len(lines)


def insert(text: str, subs: Sequence[str], more: Sequence[str], state: Dict[str, Any]) -> str:
    """The body with the paragraphs under their headings: at an existing section's end, else in a section created at
    insert_at -- everything already written untouched."""
    lines = (text or "").split("\n")
    adds: List[Tuple[int, List[str]]] = []          # (line, the lines put before it)
    made: List[str] = []
    for pars, pattern, title in ((subs, SUB_HEAD_RE, HEAD_SUB), (more, MORE_HEAD_RE, HEAD_MORE)):
        if not pars:
            continue
        at = _find_section(lines, pattern)
        if at is not None:
            end = _section_end(lines, at)
            while end > at + 1 and not lines[end - 1].strip():
                end -= 1
            adds.append((end, [""] + [x for p in pars for x in (p, "")][:-1]))
        else:
            made += [_heading(text, title), ""] + [x for p in pars for x in (p, "")]
    if made:
        at = insert_at(text, state)
        for pattern in (SUB_HEAD_RE, MORE_HEAD_RE):         # after a secondary section the draft already has
            got = _find_section(lines, pattern)
            if got is not None:
                at = max(at, _section_end(lines, got))
        lead = [""] if at > 0 and lines[at - 1].strip() else []
        adds.append((at, lead + made[:-1] + ([""] if at < len(lines) else [])))
    for _, at, new in sorted(((i, at, new) for i, (at, new) in enumerate(adds)), key=lambda x: (-x[1], -x[0])):
        lines[at:at] = new          # the last first: one at the same line as an earlier one goes after it
    return "\n".join(lines)


def _call(messages: List[Any], max_tokens: int) -> str:
    from .opinion_writer import _default_call as writer_call
    return writer_call(messages, max_tokens)


def log_once(state: Dict[str, Any], rec: Dict[str, Any]) -> None:
    if isinstance(state, dict) and not state.get(LOGGED):
        state[LOGGED] = True
        _vlog(EVENT, rec)


def apply(state: Dict[str, Any], verified: Optional[Dict[str, Any]], raw: str, texts: Sequence[Dict[str, Any]],
          case: str, call: Optional[Callable[[List[Any], int], str]] = None, limit: Optional[int] = None) -> str:
    """After the writer (switch on): the body with the missing paragraphs added -- or as written. Logged once."""
    if not enabled() or not isinstance(state, dict):
        return raw
    t0 = time.time()
    rec = state.pop(WORK, None)
    if not isinstance(rec, dict):           # not prepared (a path that does not hand the block): read now
        rec = prepare(state, verified, texts) or new_record()
        state.pop(WORK, None)
    rec = dict(rec)
    out = raw
    if rec.get("ran") and not (raw or "").strip():
        rec.update(ran=False, why_not=WHY_NO_TEXT)
    if rec.get("ran"):
        wanted = list(rec["subordinates"]) + [e["article"] for e in rec["note_articles"]]
        got = check(raw, wanted, case)
        rec["argued_before"], rec["missing"] = got["argued"], got["missing"]
        if got["missing"]:
            out = addendum(state, verified, raw, rec, texts, case, call, limit)
    rec["seconds"] = round(float(rec.get("seconds") or 0.0) + time.time() - t0, 2)
    log_once(state, rec)
    return out


def addendum(state: Dict[str, Any], verified: Optional[Dict[str, Any]], raw: str, rec: Dict[str, Any],
             texts: Sequence[Dict[str, Any]], case: str, call: Optional[Callable[[List[Any], int], str]],
             limit: Optional[int]) -> str:
    """The one call for the missing paragraphs, checked and inserted; rec updated (addendum_call, added, dropped)."""
    from . import must_use, writer_context
    from .card_checks import _timed
    notes_of = {e["article"]: e["note"] for e in rec["note_articles"]}
    items = [{"article": x, "kind": "note" if x in notes_of else "sub", "note": notes_of.get(x, "")}
             for x in rec["missing"]]
    line = main_line(state, verified)
    given = [str(t["label"]) for t in texts or [] if t.get("text") and t.get("label")]
    if limit is None:
        from .opinion_writer import max_tokens
        limit = max_tokens()

    def build(ts: Sequence[Dict[str, Any]]) -> List[Any]:
        return addendum_messages(case, line, items, ts)
    messages, ctx, smaller = must_use.rewrite_fit(state, build, texts, case, limit, build(texts), key="secondary")
    fn = call or _call
    rec["addendum_call"] = True
    reply: Optional[str] = None
    why = ""
    try:
        try:
            reply = str(_timed(lambda: fn(messages, limit), timeout_s()) or "")
        except FutureTimeout:
            raise
        except Exception as exc:    # noqa: BLE001 -- 79.19.40.57: refused for length, once more, smaller
            if not writer_context.is_length_error(exc):
                raise
            ctx["retried"] = True
            again = smaller(writer_context.retry_budget(ctx["budget"]))
            if [m.content for m in again] == [m.content for m in messages]:
                ctx.update(fell_back=True, why=writer_context.WHY_NOTHING_MORE)
                raise
            messages = again
            try:
                reply = str(_timed(lambda: fn(messages, limit), timeout_s()) or "")
                ctx["why"] = writer_context.WHY_RETRIED
            except Exception as exc2:   # noqa: BLE001
                ctx.update(fell_back=True, why=writer_context.WHY_FELL_BACK if
                           writer_context.is_length_error(exc2) else writer_context.WHY_OTHER_ERROR)
                raise
    except FutureTimeout:
        why = DROP_TIMEOUT
    except Exception as exc:        # noqa: BLE001 -- the body as written
        why = f"{DROP_FAILED}: {type(exc).__name__}: {exc}"[:200]
        if not ctx["fell_back"]:
            ctx.update(fell_back=True, why=writer_context.WHY_OTHER_ERROR)
    if reply is None:
        rec["dropped"] = [{"article": x, "why": why} for x in rec["missing"]]
        logger.warning("secondary_argued: the addendum call did not answer (%s): the opinion as written", why)
        return raw
    got, dropped = reply_paragraphs(reply, rec["missing"], given)
    sentences = case_sentences(case)
    kept: Dict[str, str] = {}
    for x in rec["missing"]:
        if x not in got:
            dropped.append({"article": x, "why": DROP_MISSING})
            continue
        fail = paragraph_fails(got[x], x, sentences, given)
        if fail:
            dropped.append({"article": x, "why": fail})
        else:
            kept[x] = got[x]
    rec["dropped"] = dropped
    rec["added"] = list(kept)
    if dropped:
        logger.info("secondary_argued: %d paragraph(s) dropped: %s", len(dropped),
                    "; ".join(f"{d['article']}: {d['why']}" for d in dropped))
    if not kept:
        return raw
    subs = [kept[x] for x in rec["missing"] if x in kept and x not in notes_of]
    more = [kept[x] for x in rec["missing"] if x in kept and x in notes_of]
    return insert(raw, subs, more, state)
