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

79.19.40.54 (WRITER_LINE_HOLDS, default off): the main-line section must open on the client's main line (client_line,
line_holds); failing, the same one rewrite -- one call with WRITER_MUST_USE's when both find something (see the
section). Logged «writer_line_holds».

79.19.40.56 (REMEDY_BY_STAGE, default off): the remedy section (remedy_by_stage.section_check) is a third check of the
same one rewrite -- joined to the call when either of the other two finds something (remedy_by_stage.joined), alone
otherwise (remedy_by_stage.messages); its guard: the result has the remedy section. Its outcome in «remedy_by_stage».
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


# --- 79.19.40.54 (WRITER_LINE_HOLDS, default false): the main-line section argues the client's line ----------------------
# The client's main line (client_line): the «linea difensiva» when the step gave one (opinion_writer.defence_lines: the
# relabel's «difesa», else the step's DEFENCE_LINE); for an accused without it, none (the step's lead is then the
# accusation's thesis or the charge to contest); else the step's «linea principale» (a claimant, a civil defendant, a
# neutral side) -- none when the step failed (its lead FALLBACK_STATO), gave no lead, or the answer exposes no lead.
# The check (line_holds), by code on the body: the main-line section (opinion_writer.main_line_section, as
# WRITER_LINE_MATCH finds it) holds the line when its heading names it, or a citation of it starts within the first
# LINE_HOLDS_HEAD_CHARS characters of the section, and the heading names no other article first. No section: fails.
# Failing: one rewrite of that section (line_span; none: the body) with LINE_SYSTEM -- shared with WRITER_MUST_USE's
# rewrite when both find something (one call, both instructions, both guards). The result kept only when the line
# holds on the new body, it is not shorter than the section and drops no article the section had; else the original.
# Logged «writer_line_holds» once per answer, uncut. Off: nothing of this runs.
LINE_FLAG = "WRITER_LINE_HOLDS"
HEAD_CHARS_SETTING = "LINE_HOLDS_HEAD_CHARS"
HEAD_CHARS_DEFAULT = 400
LINE_EVENT = "writer_line_holds"
# how the client's line was read, and why the check did not run («bozza», log)
LINE_HOW_DEFENCE = "linea difensiva"                                                                # «bozza» (log)
LINE_HOW_LEAD = "linea principale"                                                                  # «bozza» (log)
LINE_HOW_DEFENDANT = "linea principale (assistito convenuto)"                                       # «bozza» (log)
LINE_NOT_VIEW = "nessuna vista verificata"                                                          # «bozza» (log)
LINE_NOT_ACCUSED = "assistito imputato senza linea difensiva: la prima linea è la tesi dell'accusa"  # «bozza» (log)
LINE_NOT_LEAD = "nessuna linea principale"                                                          # «bozza» (log)
LINE_NOT_FAILED = "passo della linea fallito"                                                       # «bozza» (log)
LINE_NOT_EXPOSED = "nessuna linea esposta"                                                          # «bozza» (log)
# the check's outcome («bozza», log)
LINE_WHY_HOLDS = "la sezione apre sulla linea dell'assistito"                                        # «bozza» (log)
LINE_WHY_NO_SECTION = "nessuna sezione sulla linea principale"                                      # «bozza» (log)
LINE_WHY_LATE = "l'articolo non è nel titolo né nei primi {n} caratteri della sezione"              # «bozza» (log)
LINE_WHY_OTHER = "il titolo presenta come linea principale un altro articolo: {other}"              # «bozza» (log)
LINE_WHY_STILL = "riscrittura scartata: la sezione non apre ancora sulla linea dell'assistito"       # «bozza» (log)
LINE_WHY_DONE = "riscrittura tenuta: la sezione apre sulla linea dell'assistito"                    # «bozza» (log)
LINE_SYSTEM = {                                                                                      # «bozza»
    "it": ("Ricevi una parte di un parere legale, la linea principale dell'assistito (un articolo, con il suo testo), "
           "le altre linee e i fatti del caso. Quella parte non apre sulla linea principale dell'assistito. Riscrivila "
           "così: la linea principale è l'articolo indicato; nominalo nel titolo della sezione sulla linea principale e "
           "argomentalo per primo, sui fatti del caso. Ciò che la parte argomentava prima resta, come linea "
           "subordinata o come tesi contraria. Non tagliare nulla: restano tutte le frasi e tutti gli articoli. Cita "
           "ogni articolo con il suo numero e il suo codice o la sua legge. Rispondi solo con la parte riscritta, "
           "senza premesse."),
    "en": ("You receive part of a legal opinion, the client's main line (one article, with its text), the other lines "
           "and the case's facts. That part does not open on the client's main line. Rewrite it so: the main line is "
           "the article given; name it in the heading of the main-line section and argue it first, on the case's "
           "facts. What the part argued before stays, as a subordinate line or as the opposing thesis. Cut nothing: "
           "every sentence and every article stays. Cite each article by its number and its code or law. Reply with "
           "the rewritten part only, with no preamble."),
}
LINE_ADD = {                                                                                         # «bozza»
    "it": ("Aggiungi inoltre ciascuno degli articoli o delle distinzioni elencati sotto, che la parte non cita, "
           "ciascuno con il fatto del caso su cui si fonda."),
    "en": "Also add each of the articles or distinctions listed below, which the part does not cite, each with the "
          "fact of the case it rests on.",
}
LINE_HEAD = {"it": ("PARTE COME SCRITTA:", "LINEA PRINCIPALE DELL'ASSISTITO:", "ALTRE LINEE:", "linea subordinata"),
             "en": ("THE PART AS WRITTEN:", "THE CLIENT'S MAIN LINE:", "OTHER LINES:", "subordinate line")}  # «bozza»


def line_holds_on() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(LINE_FLAG, False)


def head_chars() -> int:
    raw = os.getenv(HEAD_CHARS_SETTING)
    if raw is None or not str(raw).strip():
        return HEAD_CHARS_DEFAULT
    try:
        v = int(str(raw).strip())
    except ValueError:
        logger.warning("must_use: %s=%r is not a number: %s", HEAD_CHARS_SETTING, raw, HEAD_CHARS_DEFAULT)
        return HEAD_CHARS_DEFAULT
    return v if v > 0 else HEAD_CHARS_DEFAULT


def _note_defence(verified: Optional[Dict[str, Any]]) -> str:
    """79.19.40.64 (part 2): the step's «linea difensiva» when NOTE_DEFENCE_GENERAL set it (line_step.note_defence:
    candidate NOTE_DEFENCE_ID) and it is among the line labels; "" otherwise or with the switch off."""
    from . import distinction_notes
    from .analysis_step import DEFENCE_LINE
    from .line_step import NOTE_DEFENCE_ID
    from .opinion_writer import line_labels
    if not distinction_notes.defence_general_on() or not isinstance(verified, dict):
        return ""
    own = (verified.get("analysis") or {}).get(DEFENCE_LINE) if isinstance(verified.get("analysis"), dict) else None
    if not isinstance(own, dict) or own.get("candidato") != NOTE_DEFENCE_ID or not own.get("articolo"):
        return ""
    return str(own["articolo"]) if any(_same(own["articolo"], x) for x in line_labels(verified)) else ""


def client_line(verified: Optional[Dict[str, Any]], state: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """(the client's main line's article, how it was read) -- ("", why none) when the check does not run."""
    from .analysis_step import SIDE_DEFENCE
    from .line_step import FALLBACK_STATO
    from .opinion_writer import defence_lines, line_labels
    if isinstance(state, dict) and state.get("no_lead_exposure"):
        # 79.19.40.64 (part 2, NOTE_DEFENCE_GENERAL): the note's general-part «linea difensiva» (line_step.note_defence)
        # is the accused's line all the same -- the exposure is the charge's, not the defence's
        own = _note_defence(verified)
        return (own, LINE_HOW_DEFENCE) if own else ("", LINE_NOT_EXPOSED)
    if not isinstance(verified, dict) or not isinstance(verified.get("analysis"), dict):
        return "", LINE_NOT_VIEW
    a = verified["analysis"]
    accusa, difesa = defence_lines(verified)
    lines = line_labels(verified)
    if difesa and any(_same(difesa, x) for x in lines):
        return difesa, LINE_HOW_DEFENCE
    if accusa or (a.get("side") == SIDE_DEFENCE and verified.get("penal")):
        return "", LINE_NOT_ACCUSED
    lead = a.get("linea_principale")
    if not isinstance(lead, dict) or not lead.get("articolo") or not lines:
        return "", LINE_NOT_LEAD
    if lead.get("stato") == FALLBACK_STATO:
        return "", LINE_NOT_FAILED
    return str(lead["articolo"]), LINE_HOW_DEFENDANT if a.get("side") == SIDE_DEFENCE else LINE_HOW_LEAD


def line_holds(text: str, line: str, labels: Sequence[str]) -> Dict[str, Any]:
    """{section_found, held, why}: the main-line section names the line in its heading or starts a citation of it
    within its first head_chars() characters, and its heading names no other article first."""
    from . import citations
    from .opinion_writer import _cites, _key, _named, main_line_section
    got = main_line_section(text)
    if got["form"] == "none":
        return {"section_found": False, "held": False, "why": LINE_WHY_NO_SECTION}
    heads = got["announce"]
    for h in heads:
        names = _named(h, labels)
        if names and not _same(names[0], line):
            return {"section_found": True, "held": False, "why": LINE_WHY_OTHER.format(other=names[0])}
    body, n = got["text"], head_chars()
    # a code's article: a citation of it starting within the first n characters (read on the whole section, never cut)
    early = any(_key(citations.label(r)) == _key(line) for at, r in citations.article_cites(body) if at < n)
    if not early:               # a special law's: within the first n characters and the rest of the line they end in
        from .opinion_writer import law_cited
        early = law_cited(body[:n] + body[n:].split("\n", 1)[0], line)
    if not early and not any(_cites(h, line) for h in heads):
        return {"section_found": True, "held": False, "why": LINE_WHY_LATE.format(n=n)}
    return {"section_found": True, "held": True, "why": LINE_WHY_HOLDS}


def other_lines(verified: Optional[Dict[str, Any]], line: str, lang: str = "it") -> List[Tuple[str, str]]:
    """(article, its role as the writer was told) of the step's other lines: the accusation's thesis, else a
    subordinate line."""
    from .opinion_writer import ACCUSA_STATUS, defence_lines, line_labels
    accusa = defence_lines(verified)[0]
    r = verified.get("relabel") if isinstance(verified, dict) else None
    accuse = ([accusa] + list((r or {}).get("accuse") or [])) if accusa else []
    word = LINE_HEAD["en" if str(lang).startswith("en") else "it"][3]
    return [(x, ACCUSA_STATUS if any(y and _same(x, y) for y in accuse) else word)
            for x in line_labels(verified) if not _same(x, line)]


def _article_item(label: str, texts: Sequence[Dict[str, Any]]) -> str:
    t = next((t for t in texts if _same(t.get("label"), label)), {})
    body = " ".join(str(t.get("text") or "").split())
    body = body[:TEXT_CHARS] + (" […]" if len(body) > TEXT_CHARS else "")
    rub = str(t.get("rubrica") or "").strip()
    return f"- art. {label}" + (f" ({rub})" if rub else "") + (f": {body}" if body else "")


def line_messages(section: str, line: str, others: Sequence[Tuple[str, str]], texts: Sequence[Dict[str, Any]],
                  case: str, gone: Optional[Dict[str, Any]] = None, lang: str = "it") -> List[Any]:
    """The line rewrite's [system, human]; gone -- WRITER_MUST_USE's missing articles and pairs, the shared call."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import article_pairs
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    part, main, rest, _ = LINE_HEAD[lang]
    _, arts, dists, facts = REWRITE_HEAD[lang]
    shared = bool(gone and (gone["articles"] or gone["pairs"]))
    parts = [f"{part}\n{section.strip()}", f"{main}\n{_article_item(line, texts)}"]
    if others:
        parts.append(f"{rest}\n" + "\n".join(f"- art. {x}: {role}" for x, role in others))
    if shared and gone["articles"]:
        parts.append(f"{arts}\n" + "\n".join(_article_item(x, texts) for x in gone["articles"]))
    if shared and gone["pairs"]:
        items = []
        for a, b in gone["pairs"]:
            entries = article_pairs.between(a, b)
            items.append(article_pairs.item_text(entries[0], a, b) if entries else f"- art. {a} / art. {b}")
        parts.append(f"{dists}\n" + "\n".join(items))
    parts.append(f"{facts}\n{(case or '').strip()}")
    system = LINE_SYSTEM[lang] + (" " + LINE_ADD[lang] if shared else "")
    return [SystemMessage(content=system), HumanMessage(content="\n\n".join(parts))]


def rewrite_fit(state: Dict[str, Any], build: Callable[[Sequence[Dict[str, Any]]], List[Any]],
                texts: Sequence[Dict[str, Any]], case: str, limit: int, messages: List[Any], key: str = "rewrite"
                ) -> Tuple[List[Any], Dict[str, Any], Callable[[int], List[Any]]]:
    """79.19.40.57 (Repair 1, no switch): the rewrite's prompt measured as the writer's (writer_context); over its
    budget, the articles' texts in it down to their pointed commi (writer_context.reduce_text), then, still over, out
    (the reference stays) -- never the section, the case, the remedy's block or articles. (the messages, the record --
    under the writer's «writer_context» as «rewrite», when the writer is running --, smaller: the messages trimmed to a
    given target). 79.19.40.58: key -- the record's name under the writer's (SECONDARY_ARGUED's addendum: «secondary»)."""
    from . import remedy_by_stage, writer_context
    from .opinion_writer import _key
    ctx = writer_context.new_record(limit)
    ctx["measured_before"] = ctx["measured_after"] = writer_context.measure_messages(messages)
    ctx["why"] = writer_context.WHY_FITS
    if isinstance(state, dict) and isinstance(state.get(writer_context.KEY), dict):    # the writer's, while it runs
        state[writer_context.KEY][key] = ctx
    work = (state or {}).get(remedy_by_stage.WORK) or {}
    keep = {_key(str(x)) for x in work.get("accept") or []}

    def smaller(target: int) -> List[Any]:
        ts = [dict(t) for t in texts]
        now = writer_context.measure_messages(build(ts))
        cuts: List[Dict[str, Any]] = []
        for reduce in (True, False):
            for t in sorted([t for t in ts if t.get("text") and _key(str(t.get("label"))) not in keep],
                            key=lambda t: -len(str(t.get("text") or ""))):
                if now <= target:
                    break
                if reduce:
                    pointed, focus = writer_context.pointers(state, t["label"], case, t.get("elements") or ())
                    got = writer_context.reduce_text(str(t["text"]), pointed, focus)
                    if got is None:
                        continue
                    t["text"] = got
                else:
                    t["text"] = ""
                after = writer_context.measure_messages(build(ts))
                if after < now:
                    cuts.append({"what": writer_context.CUT_REWRITE_REDUCED if reduce else
                                 writer_context.CUT_REWRITE_OUT, "article": t["label"], "tokens": now - after})
                now = after
        ctx["cuts"], ctx["measured_after"] = cuts, now
        return build(ts)
    if ctx["measured_before"] > ctx["budget"]:
        messages = smaller(ctx["budget"])
        ctx["why"] = writer_context.WHY_TRIMMED if ctx["measured_after"] <= ctx["budget"] \
            else writer_context.WHY_STILL_OVER
    return messages, ctx, smaller


def line_check(state: Dict[str, Any], verified: Optional[Dict[str, Any]], raw: str,
               given: Sequence[str]) -> Dict[str, Any]:
    """The writer_line_holds log as the check leaves it (before any rewrite)."""
    line, how = client_line(verified, state)
    log: Dict[str, Any] = {"client_line": line, "how": how, "ran": bool(line), "section_found": False,
                           "held_before": False, "why": "", "rewritten": False, "shared_with_must_use": False,
                           "held_after": False, "kept": KEPT_ORIGINAL, "seconds": 0.0}
    if not line:
        log["why"] = how
        return log
    got = line_holds(raw, line, given)
    log.update(section_found=got["section_found"], held_before=got["held"], held_after=got["held"], why=got["why"])
    if not got["held"]:
        log["why_before"] = got["why"]          # the check's own reason, kept whatever the rewrite's outcome
    return log


def _log_once(state: Dict[str, Any], key: str, event: str, log: Dict[str, Any]) -> None:
    if isinstance(state, dict) and not state.get(key):
        state[key] = True
        _vlog(event, log)
    if isinstance(state, dict):
        state[event] = log


def apply(state: Dict[str, Any], verified: Optional[Dict[str, Any]], raw: str, given: Sequence[str],
          texts: Sequence[Dict[str, Any]], case: str, call: Optional[Callable[[List[Any], int], str]] = None,
          limit: Optional[int] = None) -> str:
    """The body with the required articles in (WRITER_MUST_USE) and the client's line opening the main-line section
    (79.19.40.54, WRITER_LINE_HOLDS): the original, or the line section rewritten once -- one call for both. Logged."""
    from .card_checks import _timed
    from . import remedy_by_stage
    t0 = time.time()
    lh = line_holds_on()
    rem = remedy_by_stage.pending(state)    # 79.19.40.56 (REMEDY_BY_STAGE): None with the switch off or none handed
    mu = enabled() or not (lh or rem is not None)   # called with WRITER_LINE_HOLDS off: the required articles (.53)
    held = line_check(state, verified, raw, given) if lh else None
    line_bad = bool(held and held["ran"] and not held["held_before"])
    rem_bad = False
    if rem is not None:
        found = remedy_by_stage.check(state, raw)["found"]
        rem.update(section_found_before=found, section_found_after=found, rewritten=False, shared_with=[],
                   kept=KEPT_ORIGINAL)
        rem_bad = not found
    log: Optional[Dict[str, Any]] = None
    before: Dict[str, Any] = {"articles": [], "pairs": []}
    need: Dict[str, Any] = {"articles": [], "pairs": []}
    if mu:
        need = required(state, verified, given)
        before = missing(raw, need)
        log = {"required": need["articles"] + [list(p) for p in need["pairs"]],
               "missing_before": _flat(before), "rewritten": False, "missing_after": _flat(before),
               "kept": KEPT_ORIGINAL, "why": "", "seconds": 0.0}
        if need["not_given"]:
            log["not_given"] = need["not_given"]
        if need.get("from_notes"):          # 79.19.40.51 (part 3): the applied notes' articles among the required
            log["from_notes"] = need["from_notes"]
    mu_bad = bool(mu and _flat(before))
    out = raw
    if mu and not mu_bad:
        log["why"] = WHY_NOTHING
    if mu_bad or line_bad or rem_bad:
        shared = mu_bad and line_bad
        lines = raw.split("\n")
        a, b = line_span(raw)
        section = "\n".join(lines[a:b])
        if mu_bad:
            log["section"] = {"from_line": a, "to_line": b, "chars": len(section)}
            if shared:
                log["shared_with_line"] = True
        if line_bad:
            held["shared_with_must_use"] = shared
            held["section"] = {"from_line": a, "to_line": b, "chars": len(section)}
        lang = state.get("lang") or "it"

        def build(ts: Sequence[Dict[str, Any]]) -> List[Any]:     # 79.19.40.57 (Repair 1): rebuilt when trimmed
            if line_bad:
                got = line_messages(section, held["client_line"], other_lines(verified, held["client_line"], lang),
                                    ts, case, before if mu_bad else None, lang)
            elif mu_bad:
                got = rewrite_messages(section, before, ts, case, lang)
            else:               # 79.19.40.56: the remedy alone
                got = remedy_by_stage.messages(state, section, ts, case, lang)
            if rem_bad and (mu_bad or line_bad):    # one call: the remedy joined to the other instruction
                got = remedy_by_stage.joined(state, got, ts, lang)
            return got
        messages = build(texts)
        if rem_bad:
            rem["shared_with"] = [x for x, on in ((remedy_by_stage.OTHER_MUST_USE, mu_bad),
                                                  (remedy_by_stage.OTHER_LINE_HOLDS, line_bad)) if on]
            rem["section"] = {"from_line": a, "to_line": b, "chars": len(section)}
            if mu_bad or line_bad:
                for mine, on in ((log, mu_bad), (held, line_bad)):
                    if on:
                        mine["shared_with_remedy"] = True
        fn = call or _default_call
        if limit is None:
            from .opinion_writer import max_tokens
            limit = max_tokens()
        why = ""
        from . import writer_context
        messages, ctx, smaller = rewrite_fit(state, build, texts, case, limit, messages)
        try:
            try:
                new = str(_timed(lambda: fn(messages, limit), timeout_s()) or "").strip()
            except FutureTimeout:
                raise
            except Exception as exc:    # noqa: BLE001 -- 79.19.40.57 (Repair 1): refused for length, once more
                if not writer_context.is_length_error(exc):
                    raise
                ctx["retried"] = True
                again = smaller(writer_context.retry_budget(ctx["budget"]))
                if [m.content for m in again] == [m.content for m in messages]:
                    ctx.update(fell_back=True, why=writer_context.WHY_NOTHING_MORE)
                    raise
                messages = again
                try:
                    new = str(_timed(lambda: fn(messages, limit), timeout_s()) or "").strip()
                    ctx["why"] = writer_context.WHY_RETRIED
                except Exception as exc2:   # noqa: BLE001
                    ctx.update(fell_back=True, why=writer_context.WHY_FELL_BACK if
                               writer_context.is_length_error(exc2) else writer_context.WHY_OTHER_ERROR)
                    raise
        except FutureTimeout:
            new, why = None, WHY_TIMEOUT
        except Exception as exc:    # noqa: BLE001 -- the original stands
            new, why = None, f"{WHY_FAILED}: {type(exc).__name__}: {exc}"[:200]
            if not ctx["fell_back"]:
                ctx.update(fell_back=True, why=writer_context.WHY_OTHER_ERROR)
        extra: Dict[str, Any] = {}
        candidate = None
        if new is not None:
            from .opinion_writer import _named
            had = _named(section, list(given))
            lost = [x for x in had if not present(new, x)]
            if not new:
                why = WHY_EMPTY
            elif len(new) < len(section.strip()):
                why = WHY_SHORTER
                extra["rewrite_chars"] = len(new)
            elif lost:
                why = WHY_DROPPED
                extra["lost"] = lost
            else:
                tail = len(lines[a:b]) - len("\n".join(lines[a:b]).rstrip("\n").split("\n")) \
                    if section.strip() else 0       # the blank lines before the next heading kept
                candidate = "\n".join(lines[:a] + [new] + [""] * tail + lines[b:])
                if line_bad:
                    after = line_holds(candidate, held["client_line"], given)
                    if not after["held"]:
                        why, extra["line_after"] = LINE_WHY_STILL, after["why"]
                        candidate = None
                if rem_bad and candidate is not None and not remedy_by_stage.check(state, candidate)["found"]:
                    why, candidate = remedy_by_stage.WHY_STILL, None        # 79.19.40.56: the remedy's own guard
        for mine, on in ((log, mu_bad), (held, line_bad), (rem, rem_bad)):
            if not on:
                continue
            mine["rewritten"] = new is not None
            if candidate is None:
                mine["why"] = why
                mine.update(extra)
        if candidate is not None:
            out = candidate
            if mu_bad:
                after_mu = missing(out, need)
                log.update(kept=KEPT_REWRITE, missing_after=_flat(after_mu),
                           why=WHY_STILL if _flat(after_mu) else WHY_DONE, rewrite_chars=len(new))
            if line_bad:
                held.update(kept=KEPT_REWRITE, held_after=True, why=LINE_WHY_DONE, rewrite_chars=len(new))
            if rem_bad:
                rem.update(kept=KEPT_REWRITE, section_found_after=True, rewrite_chars=len(new))
    seconds = round(time.time() - t0, 2)
    if rem is not None:
        rem["seconds"] = round(float(rem.get("seconds") or 0.0) + seconds, 2)
    if log is not None:
        log["seconds"] = seconds
        _log_once(state, "_writer_must_use_logged", EVENT, log)
    if held is not None:
        held["seconds"] = seconds
        _log_once(state, "_writer_line_holds_logged", LINE_EVENT, held)
    return out
