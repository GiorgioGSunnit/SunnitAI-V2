"""79.19.40.72 (4, under PROCEDURAL_NOTE): procedure from tables stays out of the body.

The .70 instruction (opinion_writer.PROCEDURAL_RULE: the block's items come from tables, not to be advised on) did not
hold in the third run. With PROCEDURAL_NOTE on:

  The writer's block (for_writer): the writer no longer receives the procedural block's table-sourced items at all --
    the mediation, the competent court, the rites, the table terms, the parties, the instruments, the hypothesis
    line. It keeps the items the block quotes from an article text of the writer's material: in a block line headed by
    an article («Lesione personale (art. 582 c.p.): …»), the clauses the block marks as read from that article's own
    text («(testo)», «(co. 6)», «(comma 2)»), the article being among the texts the writer is given. Nothing kept: no
    block at all. The rule beside it (RULE) replaces .70's: the kept items are the articles' own words; a mediation
    duty, a competent court or a rite the article texts do not give is not stated. The computed intervals
    (INTERVALS_COMPUTED) are a block of their own and stay. The printed section (opinion_writer.final_text) is
    unchanged.
  The check after the writer (mark): a sentence of the body that states a mediation duty (MEDIATION_RE with a duty
    word, DUTY_RE), names a court as the one to go before (COURT_RE with COURT_ACT_RE, an article cited beside it, or
    the sentence opening on it: «- **Giudice di pace** per …»), names a rite (RITE_RE) or puts the civil claim inside
    the criminal trial (CIVIL_IN_PENAL_RE with CIVIL_CLAIM_RE: «condanna penale con liquidazione del danno») gets
    «[da verificare]» appended (opinion_writer.VERIFY_MARK), and is logged -- unless the words it uses are in an
    article text the writer was given (the articles the sentence cites, else any given text: every word of four
    letters or more of the match, cut to seven, found in it) or in the case itself (a fact the case states, «il decreto
    ingiuntivo notificato»). Never deleted. A heading line, a sentence already marked: left as they are.

Logged «procedure_out» {kept [the block lines kept], dropped (count), marked [{what, words, sentence}]}. Off: the block
and the body as .71.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

EVENT = "procedure_out"
RULE = ("\nLe voci in «Profili processuali (calcolati)» riportano soltanto ciò che il testo degli articoli indicati "  # «bozza»
        "dice. Non affermare un obbligo di mediazione, un giudice competente o un rito che non risultino dal testo di un "
        "articolo che ti è dato: se servono, indicali tra i punti da verificare.")
_TITLE_RE = re.compile(r"^\s*\*\*[^*\n]+\*\*\s*$")
_HEAD_RE = re.compile(r"^(?P<head>[^:;]{2,160}?\((?:artt?\.)\s*[^()]{1,80}\))\s*:\s*")
_TEXT_MARK_RE = re.compile(r"\((?:testo|co\.\s*\d+[^()]{0,20}|comma\s+\d+[^()]{0,20})\)")
MEDIATION_RE = re.compile(r"\bmediazion[ei]\b", re.IGNORECASE)
DUTY_RE = re.compile(r"\bobbligatori\w*|\bcondizione\s+di\s+procedibilit\w*|\besperi(?:re|ta|to|mento)\b|"
                     r"\bpreventiv\w*|\boccorre\b|\bnecessari\w*|\bdeve\b|\bdovr\w*|\bva\s+(?:attivat|avviat|esperit)\w*|"
                     r"\b(?:attivare|avviare|promuovere)\b", re.IGNORECASE)
COURT_RE = re.compile(r"\bgiudice\s+di\s+pace\b|\btribunale(?:\s+per\s+i\s+minorenni|\s+ordinario|\s+civile|\s+penale|"
                      r"\s+amministrativo\s+regionale)?\b|\bcorte\s+d['’](?:appello|assise)\b|\bT\.?A\.?R\.?\b|"
                      r"\bgiudice\s+del\s+lavoro\b|\bgiudice\s+tutelare\b", re.IGNORECASE)
COURT_ACT_RE = re.compile(r"\bcompeten\w*|\b(?:davanti|dinanzi|innanzi|avanti)\s+(?:al|alla|allo|ai|alle|il|la)\b|"
                          r"\b(?:adire|adendo|adito|rivolgersi|ricorrere|ricorso\s+al|citare|citazione\s+davanti)\b",
                          re.IGNORECASE)
RITE_RE = re.compile(r"\b(?:rito|giudizio)\s+(?:abbreviato|direttissimo|immediato|semplificato|sommario|del\s+lavoro|"
                     r"monitorio)\b|\bpatteggiament\w*|\bapplicazione\s+della\s+pena\s+su\s+richiesta\b|"
                     r"\bprocedimento\s+(?:per\s+decreto|monitorio|semplificato\s+di\s+cognizione)\b|"
                     r"\bmessa\s+alla\s+prova\b|\bdecreto\s+ingiuntivo\b|"
                     r"\bcostitu\w*\s+(?:di\s+|come\s+)?parte\s+civile\b|"
                     r"\bazione\s+civile\s+(?:nel|all['’]interno\s+del)\s+(?:processo|procedimento)\s+penale\b",
                     re.IGNORECASE)
CIVIL_IN_PENAL_RE = re.compile(r"\b(?:processo|procedimento|giudizio)\s+penale\b|\bcondanna\s+penale\b|"
                               r"\bsede\s+penale\b|\bparte\s+civile\b|\b538\s+c\.\s?p\.\s?p\.", re.IGNORECASE)
CIVIL_CLAIM_RE = re.compile(r"\brisarc\w*|\bliquidazion\w*\s+del\s+danno\b|\brestituzion\w*", re.IGNORECASE)
_OPENS_RE = re.compile(r"^[\s\-*•\d.)]*")
WHAT_MEDIATION = "mediazione"                                                                    # «bozza» (log)
WHAT_COURT = "giudice competente"                                                               # «bozza» (log)
WHAT_RITE = "rito"                                                                              # «bozza» (log)
WHAT_CIVIL = "azione civile nel processo penale"                                                 # «bozza» (log)


def enabled() -> bool:
    from .opinion_writer import procedural_note
    return procedural_note()


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("procedure_out: not logged", exc_info=True)


def _clauses(text: str) -> List[str]:
    """The line's clauses at «; » outside brackets."""
    out, depth, at = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            out.append(text[at:i].strip())
            at = i + 1
    out.append(text[at:].strip())
    return [x for x in out if x]


def _given(label: str, given: Sequence[str]) -> bool:
    from .analysis_step import same_article
    return any(same_article(label, g) for g in given or [])


def _head_article(head: str) -> str:
    from . import citations
    refs = citations.article_refs(head)
    return citations.label(refs[0]) if refs else ""


def for_writer(rendered: str, given: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    """(the block the writer is shown, its log {kept, dropped}) -- see the module's doc."""
    out: List[str] = []
    title: Optional[str] = None
    kept_lines: List[str] = []
    dropped = 0
    for line in (rendered or "").split("\n"):
        if not line.strip():
            continue
        if _TITLE_RE.match(line):
            title = line.strip()
            continue
        body = re.sub(r"^\s*[-*•]\s+", "", line).strip()
        m = _HEAD_RE.match(body)
        art = _head_article(m.group("head")) if m else ""
        keep: List[str] = []
        if art and _given(art, given):
            rest = body[m.end():]
            keep = [c for c in _clauses(rest) if _TEXT_MARK_RE.search(c)]
        if not keep:
            dropped += 1
            continue
        if title is not None:
            out.append(title)
            title = None
        kept = f"- {m.group('head')}: " + "; ".join(keep) + "."
        out.append(kept.replace("..", "."))
        kept_lines.append(kept)
    return "\n".join(out), {"kept": kept_lines, "dropped": dropped}


def rule(shown: str) -> str:
    return RULE if (shown or "").strip() else ""


# --- the check after the writer -------------------------------------------------------------------------------------

def _keys(words: str) -> List[str]:
    return [w.lower()[:7] for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", words or "")]


def _found(words: str, haystack: str) -> bool:
    keys = _keys(words)
    folded = " ".join(str(haystack or "").lower().replace("’", "'").split())
    return bool(keys) and all(k in folded for k in keys)


def _claims(sentence: str) -> List[Tuple[str, str]]:
    """[(what, the words)] the sentence states: a mediation duty, a court to go before, a rite."""
    out: List[Tuple[str, str]] = []
    m = MEDIATION_RE.search(sentence)
    if m and DUTY_RE.search(sentence):
        out.append((WHAT_MEDIATION, m.group(0)))
    m = COURT_RE.search(sentence)
    opens = m is not None and m.start() <= len(_OPENS_RE.match(sentence).group(0)) + 2
    if m and (COURT_ACT_RE.search(sentence) or _cites(sentence) or opens):
        out.append((WHAT_COURT, m.group(0)))
    m = RITE_RE.search(sentence)
    if m:
        out.append((WHAT_RITE, m.group(0)))
    elif CIVIL_IN_PENAL_RE.search(sentence) and CIVIL_CLAIM_RE.search(sentence):
        out.append((WHAT_CIVIL, CIVIL_IN_PENAL_RE.search(sentence).group(0)))
    return out


def _cites(sentence: str) -> bool:
    from . import citations
    return bool(citations.article_refs(sentence))


def mark(text: str, texts: Sequence[Dict[str, Any]], case: str) -> Tuple[str, List[Dict[str, str]]]:
    """(the body, the sentences marked) -- see the module's doc."""
    from . import citations
    from .opinion_writer import VERIFY_MARK, _HEADING_LINE, _sentences
    if not (text or "").strip():
        return text, []
    by_label = {str(t.get("label") or ""): str(t.get("text") or "") for t in texts or [] if t.get("text")}
    marked: List[Dict[str, str]] = []
    lines = (text or "").split("\n")
    for i, line in enumerate(lines):
        if not line.strip() or _HEADING_LINE.match(line):
            continue
        parts = _sentences(line)
        changed = False
        for j, sentence in enumerate(parts):
            s = sentence.rstrip()
            if s.endswith(VERIFY_MARK):
                continue
            claims = _claims(s)
            if not claims:
                continue
            cited = [citations.label(r) for r in citations.article_refs(s)]
            pool = [v for k, v in by_label.items() if any(_given(k, [c]) for c in cited)] if cited else \
                list(by_label.values())
            open_ = [(w, words) for w, words in claims if not any(_found(words, x) for x in pool)
                     and not _found(words, case)]
            if not open_:
                continue
            parts[j] = f"{s} {VERIFY_MARK}"
            changed = True
            for w, words in open_:
                marked.append({"what": w, "words": words, "sentence": s[:200]})
        if changed:
            lead = re.match(r"^\s*", line).group(0)
            lines[i] = lead + " ".join(p.strip() for p in parts)
    return "\n".join(lines), marked
