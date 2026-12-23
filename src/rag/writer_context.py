"""79.19.40.57 (Repair 1, no switch): the writer's prompt fits the model.

The cause (server log, 5 of 32 answers: opinion_text "", BadRequestError 400 «maximum context length», prompt_chars 90k
to 121k, call_s 0.2-0.3, «omitted» empty in four): the writer's only budget was characters of article text
(opinion_writer.TOTAL_CHARS, 45,000), and the labels it never leaves out (an applied note's «fetch» under
NOTE_FETCH_TO_WRITER, the remedy) counted in that total but could not be left out -- so the total ran past 45,000 with
nothing «omitted». Nothing else in the prompt was counted: the instruction, the case, the computed block, the questions,
each article's status line, elements and rulings' passages, the notes' block, the pairs, the must / charged / cover /
remedy blocks, nor the reply's max_tokens (and the thinking's extra). The call layer (ai_chat._call_chat), on an
overflow, only shrinks max_tokens: a prompt alone past the window leaves no room and the error is raised at once.

Now: the whole prompt measured in tokens, by estimate (no tokenizer is reachable offline: the model is served over
HTTP), at WRITER_CHARS_PER_TOKEN characters per token (default 2.5 -- ai_chat's own retry figure: Italian legal text runs about
3, 2.5 errs towards the larger count), plus MESSAGE_OVERHEAD tokens per message (its chat template). The budget: the
window (MODEL_CONTEXT_TOKENS, as section_fit and the writer's RULINGS_LINE_FIXED fit read it) less the reply
(max_tokens, and the thinking's extra when the writer's thinking is asked) less WRITER_CONTEXT_MARGIN (default 600).
Over it: trimmed by priority (trim), each cut logged; the call refused for length all the same: once more at three
quarters of the budget; refused again: the legacy page, said so. Logged «writer_context» once per answer, uncut."""
from __future__ import annotations

import logging
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

KEY = "writer_context"
EVENT = "writer_context"
MARGIN_SETTING = "WRITER_CONTEXT_MARGIN"
MARGIN_DEFAULT = 600
CPT_SETTING = "WRITER_CHARS_PER_TOKEN"
CPT_DEFAULT = 2.5
MESSAGE_OVERHEAD = 8            # tokens per message the chat template adds (role, separators)
RETRY_SHARE = 0.75              # the budget of the one retry after a refusal for length
PASSAGES_KEPT = 2               # (b): an article's rulings' passages beyond these go
FOCUS_MIN_SHARED = 2            # (c): a part sharing this many word stems with the line's elements is pointed to

# the reduced article's mark, in the writer's message («bozza»)
REDUCED = "[testo ridotto]"                                                                          # «bozza»
GAP = "[…]"
# how the prompt was measured («bozza», log)
# «bozza» (log)
HOW_MEASURED = "stima: {cpt} caratteri per token, {overhead} token per messaggio (nessun tokenizer raggiungibile)"
# each cut's «what» («bozza», log)
CUT_GRADE2 = "materiale di grado 2 oltre le linee"                                                    # «bozza» (log)
CUT_PASSAGES = "passi delle pronunce oltre i primi due"                                              # «bozza» (log)
CUT_FETCH = "articolo di una nota applicata ridotto ai commi indicati"                                # «bozza» (log)
CUT_LINE = "articolo della linea ridotto ai commi indicati"                                          # «bozza» (log)
CUT_NOTE = "testo della nota ridotto alla riga del ramo e al primo paragrafo"                         # «bozza» (log)
CUT_PAIRS = "blocco delle coppie di articoli"                                                        # «bozza» (log)
CUT_OTHER = "altro articolo oltre le linee"                                                          # «bozza» (log)
CUT_COMPANION = "articolo collegato ridotto all'intestazione e alla prima virgola"                   # «bozza» (log)
CUT_REWRITE_REDUCED = "testo dell'articolo nella riscrittura ridotto ai commi indicati"              # «bozza» (log)
CUT_REWRITE_OUT = "testo dell'articolo tolto dalla riscrittura (resta il riferimento)"               # «bozza» (log)
CUT_ACT_NOTE = "nota nell'atto ridotta al primo paragrafo"                                           # «bozza» (log)
CUT_ACT_NOTE_OUT = "nota tolta dall'atto"                                                            # «bozza» (log)
# the outcome («bozza», log)
WHY_FITS = "nei limiti: nulla tagliato"                                                              # «bozza» (log)
WHY_TRIMMED = "oltre il budget: ridotto per priorità"                                                # «bozza» (log)
WHY_STILL_OVER = "oltre il budget anche dopo ogni taglio consentito: chiamata fatta comunque"         # «bozza» (log)
WHY_RETRIED = "rifiutato per lunghezza: riprovato una volta con il budget ridotto di un quarto"        # «bozza» (log)
# «bozza» (log)
WHY_FELL_BACK = "rifiutato per lunghezza anche al secondo tentativo: nessun parere, resta la pagina precedente"
# «bozza» (log)
WHY_NOTHING_MORE = "rifiutato per lunghezza e nulla più da tagliare: nessun parere, resta la pagina precedente"
WHY_OTHER_ERROR = "chiamata fallita per un altro motivo: nessun parere, resta la pagina precedente"     # «bozza» (log)
WHY_CLAIMS = "percorso a tesi (CLAIMS_FIRST): chiamate proprie, non misurate qui"                      # «bozza» (log)

LENGTH_RE = re.compile(r"maximum context length|max_model_len|context[ _]length|context window|prompt is too long"
                       r"|too many (?:input )?tokens", re.IGNORECASE)


# --- the settings and the count ---------------------------------------------------------------------------------------

def margin() -> int:
    raw = os.getenv(MARGIN_SETTING)
    try:
        n = int(str(raw).strip()) if raw is not None and str(raw).strip() else MARGIN_DEFAULT
    except ValueError:
        logger.warning("%s=%r is not a number: %d", MARGIN_SETTING, raw, MARGIN_DEFAULT)
        return MARGIN_DEFAULT
    return n if n >= 0 else MARGIN_DEFAULT


def chars_per_token() -> float:
    raw = os.getenv(CPT_SETTING)
    try:
        x = float(str(raw).strip()) if raw is not None and str(raw).strip() else CPT_DEFAULT
    except ValueError:
        logger.warning("%s=%r is not a number: %s", CPT_SETTING, raw, CPT_DEFAULT)
        return CPT_DEFAULT
    return x if x > 0 else CPT_DEFAULT


def window() -> int:
    from . import section_fit
    return section_fit.context_tokens()


def tokens(text: str) -> int:
    return int(math.ceil(len(text or "") / chars_per_token()))


def measure(contents: Sequence[str]) -> int:
    """The prompt's tokens: each message's text by the estimate, and its overhead."""
    return sum(tokens(c) + MESSAGE_OVERHEAD for c in contents)


def measure_messages(messages: Sequence[Any]) -> int:
    return measure([str(getattr(m, "content", "") or "") for m in messages or []])


def thinking_asked() -> bool:
    """The writer's call asks for thinking (opinion_writer._default_call's own reading)."""
    from .lawyer_method import thinking_supported
    from .opinion_writer import writer_thinking
    return thinking_supported() and writer_thinking()


def reply_tokens(limit: int, thinking: Optional[bool] = None) -> int:
    think = thinking_asked() if thinking is None else thinking
    if not think:
        return int(limit)
    from .ai_chat import THINKING_EXTRA_TOKENS
    return int(limit) + int(THINKING_EXTRA_TOKENS)


def new_record(limit: int, thinking: Optional[bool] = None) -> Dict[str, Any]:
    """{window, reply_tokens, margin, budget, measured_before, measured_after, how_measured, cuts, retried, fell_back,
    why} -- the measures filled by the caller."""
    w, r, m = window(), reply_tokens(limit, thinking), margin()
    return {"window": w, "reply_tokens": r, "margin": m, "budget": w - r - m, "measured_before": 0,
            "measured_after": 0, "how_measured": HOW_MEASURED.format(cpt=chars_per_token(), overhead=MESSAGE_OVERHEAD),
            "cuts": [], "retried": False, "fell_back": False, "why": ""}


def retry_budget(budget: int) -> int:
    return int(budget * RETRY_SHARE)


def is_length_error(exc: Any) -> bool:
    return bool(LENGTH_RE.search(str(exc or "")))


# --- (c) an article down to its pointed commas ------------------------------------------------------------------------

def _stems(text: str) -> Set[str]:
    from .comma_material import _stems as stems
    return stems(text)


def reduce_text(text: str, pointed: Set[str], focus: str = "") -> Optional[str]:
    """The article's text down to its opening, the commi pointed to (their number: «2», «1-bis») and the parts sharing
    FOCUS_MIN_SHARED word stems with the focus (the fit's passage, the line's elements), in article order, gaps marked,
    REDUCED at the end; None when the text does not split or nothing would be cut."""
    from . import comma_material
    parts, how = comma_material.article_parts(text)
    if len(parts) < 2:
        return None
    labels = comma_material.comma_labels(parts, how)
    words = _stems(focus) if focus else set()
    keep: List[int] = []
    for i, (part, lab) in enumerate(zip(parts, labels)):
        base = comma_material._base(lab)
        if i == 0 or (lab is not None and (str(lab) in pointed or (base is not None and str(base) in pointed))):
            keep.append(i)
        elif words and len(words & _stems(part)) >= FOCUS_MIN_SHARED:
            keep.append(i)
    if len(keep) == len(parts):
        return None
    out: List[str] = []
    last = -1
    for i in keep:
        if i != last + 1:
            out.append(GAP)
        out.append(parts[i])
        last = i
    if last != len(parts) - 1:
        out.append(GAP)
    reduced = " ".join(out) + f" {REDUCED}"
    return reduced if len(reduced) < len(text) else None


def _comma_key(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace(" ", "")
    m = re.match(r"(\d+)(?:-?([a-z]+))?", s)
    if not m:
        return ""
    return f"{int(m.group(1))}-{m.group(2)}" if m.group(2) else str(int(m.group(1)))


def pointers(state: Dict[str, Any], label: str, named_in: str = "", elements: Sequence[str] = ()
             ) -> Tuple[Set[str], str]:
    """(the commi pointed to in `label`, the focus text): the commi the case or the applied notes name for it
    (comma_material.named_commi on named_in), the fit's verdict's comma(s) and its passage, its record's requisites'
    commi; the focus: the verdict's passage and the line's elements."""
    from . import comma_material
    from .opinion_writer import _key
    from .defensive_generation import _article_num
    k = _key(label)
    pointed: Set[str] = set()
    try:
        for (num, abbr), ks in comma_material.named_commi(named_in).items():
            if _key(f"{_article_num(num)} {abbr}") == k:
                pointed |= {str(x) for x in ks}
    except Exception:           # noqa: BLE001 -- a pointer not read is a comma not kept, never a failure
        pass
    focus: List[str] = [str(e) for e in elements or []]
    verdicts = ((state or {}).get("applicability") or {}).get("verdicts") if isinstance(
        (state or {}).get("applicability"), dict) else None
    for name, v in (verdicts or {}).items():
        if not isinstance(v, dict) or _key(str(name)) != k:
            continue
        for c in [v.get("comma")] + list(v.get("commi") or []):
            if _comma_key(c):
                pointed.add(_comma_key(c))
        if v.get("passage"):
            focus.append(str(v["passage"]))
    records = (state or {}).get("records") or {}
    for name, rec in records.items():
        if not isinstance(rec, dict) or _key(str(name)) != k:
            continue
        for r in rec.get("requisites") or []:
            if isinstance(r, dict) and _comma_key(r.get("comma")):
                pointed.add(_comma_key(r.get("comma")))
    return pointed, "\n".join(focus)


# --- the writer's trim ------------------------------------------------------------------------------------------------

def trim(texts: List[Dict[str, Any]], note: str, pairs: str,
         compose: Callable[[List[Dict[str, Any]], str, str], List[str]], target: int, groups: Dict[str, Any], state: Dict[str, Any], case: str, short_note: str = ""
         ) -> Tuple[List[Dict[str, Any]], str, str, List[Dict[str, Any]], int]:
    """(texts, note, pairs, cuts, measured): the writer's prompt (compose: its messages' texts from these) brought
    within target tokens, in this order, one piece at a time, each logged {what, article, tokens}:
      (a) grade-2 material beyond the lines (groups["grade2"]), whole, the longest first;
      (b) each article's rulings' passages beyond the first PASSAGES_KEPT, the article with the most first;
      (c) the applied notes' «fetch» articles (groups["fetch"]), then the lines' (groups["lines"]), each down to its
          pointed commi (reduce_text), the longest first;
      (d) the notes' block down to each note's branch line and first paragraph (short_note);
      (e) beyond the brief's list, still over: the pairs' block, then the other articles beyond the lines, the notes'
          «fetch» and the remedy, whole, the longest first.
    Never cut: the case, the lines' pointed commi, a branch line, the remedy's block and articles (groups["remedy"]),
    the instruction. Still over after all: returned as it stands (the call is made). 79.19.40.59 (part 4,
    ARTICLES_IN_GROUPS): before (a), the companions (groups["companion"]) each down to its heading and first comma, the
    longest first; never cut whole by (a) or (e). No companion: as before."""
    from .opinion_writer import _key
    texts = [dict(t) for t in texts]
    cuts: List[Dict[str, Any]] = []
    now = measure(compose(texts, note, pairs))

    def keys(name: str) -> Set[Any]:
        return {_key(x) for x in groups.get(name) or []}
    lines, fetch, remedy, grade2 = keys("lines"), keys("fetch"), keys("remedy"), keys("grade2")
    never = lines | remedy
    companion = keys("companion") - never           # 79.19.40.59 (part 4): empty with the switch off

    def step(what: str, article: str, change: Callable[[], None]) -> None:
        nonlocal now
        change()
        after = measure(compose(texts, note, pairs))
        cuts.append({"what": what, "article": article, "tokens": now - after})
        now = after

    def by_length(pred: Callable[[Dict[str, Any]], bool]) -> List[Dict[str, Any]]:
        return sorted([t for t in texts if t.get("text") and pred(t)], key=lambda t: -len(str(t.get("text") or "")))

    def out(t: Dict[str, Any]) -> Callable[[], None]:
        def go() -> None:
            t.update(text="", chars=0, omitted="context")
            t.pop("passages", None)
            t.pop("elements", None)
        return go

    if now <= target:
        return texts, note, pairs, cuts, now
    if companion:                                                                      # (0) 79.19.40.59 (part 4)
        from .article_groups import reduced as companion_reduced
        for t in by_length(lambda t: _key(t["label"]) in companion):
            if now <= target:
                break
            r = companion_reduced(str(t["text"]))
            if r != str(t["text"]):
                step(CUT_COMPANION, t["label"], lambda t=t, r=r: t.update(text=r, chars=len(r), reduced=True))
    for t in by_length(lambda t: _key(t["label"]) in grade2 - never - fetch - companion):          # (a)
        if now <= target:
            break
        step(CUT_GRADE2, t["label"], out(t))
    for t in sorted([t for t in texts if t.get("text") and len(t.get("passages") or []) > PASSAGES_KEPT],
                    key=lambda t: -len(t.get("passages") or [])):                      # (b)
        if now <= target:
            break
        step(CUT_PASSAGES, t["label"], lambda t=t: t.update(passages=list(t["passages"])[:PASSAGES_KEPT]))
    named_in = f"{case}\n{note}"
    for group, what in ((fetch - lines, CUT_FETCH), (lines, CUT_LINE)):               # (c)
        for t in by_length(lambda t: _key(t["label"]) in group and _key(t["label"]) not in remedy):
            if now <= target:
                break
            pointed, focus = pointers(state, t["label"], named_in, t.get("elements") or ())
            reduced = reduce_text(str(t["text"]), pointed, focus)
            if reduced is None:
                continue
            step(what, t["label"], lambda t=t, r=reduced: t.update(text=r, chars=len(r), reduced=True))
    if now > target and short_note and short_note != note:                             # (d)
        def shorten() -> None:
            nonlocal note
            note = short_note
        step(CUT_NOTE, "", shorten)
    if now > target and pairs:                                                         # (e)
        def no_pairs() -> None:
            nonlocal pairs
            pairs = ""
        step(CUT_PAIRS, "", no_pairs)
    for t in by_length(lambda t: _key(t["label"]) not in never | fetch | companion):
        if now <= target:
            break
        step(CUT_OTHER, t["label"], out(t))
    return texts, note, pairs, cuts, now


# --- the record and its log -------------------------------------------------------------------------------------------

def store(state: Dict[str, Any], rec: Dict[str, Any]) -> None:
    """The writer's record in the state while the writer runs (the rewrite's joins it: must_use.rewrite_fit)."""
    if isinstance(state, dict):
        state[KEY] = rec


def log_once(state: Dict[str, Any]) -> None:
    """«writer_context» once per answer (the writer runs once), uncut -- the writer's record, the rewrite's under
    «rewrite»; taken out of the state as it is logged (nothing of it stays there)."""
    if not isinstance(state, dict) or not isinstance(state.get(KEY), dict):
        return
    _vlog(EVENT, dict(state.pop(KEY)))


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- the log never fails the answer
        pass


def first_paragraph(text: str) -> str:
    """A note's first paragraph (up to its first blank line); the whole text with one."""
    parts = [p for p in re.split(r"\n\s*\n", str(text or "").strip()) if p.strip()]
    return parts[0].strip() if parts else ""
