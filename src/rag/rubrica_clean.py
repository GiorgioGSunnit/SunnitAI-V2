"""79.19.40.83 (6, RUBRICA_CLEAN, default off): a rubrica as shown to the user, without its note numbers.

Where a rubrica reaches the user -- the line question (line_choice.line_text / short_label), the options card
(line_options), «Istituti in gioco» (opinion_writer.opening_by_code and the writer's own section, its item lines) and
«È possibile chiedere di approfondire» (opinion_note.names) -- it is shown through shown(): the bracketed and
parenthesised note numbers («Estorsione (1) (6) (7)», «Annullamento d'ufficio[156]», «…procedimento[34] [35]»), the
«(L …)» / «(R …)» marks of a testo unico («((L commi 3 e 4 - R commi 1, 2, 5, 6 e 7) Interventi …») and the «((…))»
wrappers taken out, the words kept. A rubrica that is empty afterwards («((43) (45))») is not shown: the callers print
the article alone, never empty parentheses. The stored text is never touched. Off: every rubrica as today.
"""
from __future__ import annotations

import re
from typing import Any

FLAG = "RUBRICA_CLEAN"

_NOTE_RE = re.compile(r"[\[(]\s*\d+(?:[-\s]?[a-z]{1,3})?\s*[\])]")          # «(1)», «[156]», «(12-bis)»
_EMPTY_RE = re.compile(r"[\[(]\s*[\])]")
_MARK_RE = re.compile(r"\(\s*[LR](?:\s+comm[ai]\b[^()]*)?\s*\)")             # «(L)», «(L commi 3 e 4 - R commi 1)»
_WRAP_RE = re.compile(r"\(\(|\)\)")
# a line of «Istituti in gioco»: the note numbers and wrappers only (an article's own «(art. N)» has letters)
_LINE_NOTE_RE = re.compile(r"\s*[\[(]\s*\d+\s*[\])]")


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _balanced(text: str) -> str:
    """The text with each unmatched parenthesis taken out."""
    keep = [True] * len(text)
    stack = []
    for i, ch in enumerate(text):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                keep[i] = False
    for i in stack:
        keep[i] = False
    return "".join(c for c, k in zip(text, keep) if k)


def clean(rubrica: Any) -> str:
    """The rubrica without note numbers, testo-unico marks and «((…))» wrappers; "" when nothing else is left."""
    t = str(rubrica or "")
    for _ in range(3):              # «((43) (45))»: the numbers, then the empty pair they leave
        before = t
        t = _EMPTY_RE.sub(" ", _MARK_RE.sub(" ", _NOTE_RE.sub(" ", t)))
        if t == before:
            break
    t = _balanced(_WRAP_RE.sub(" ", t))
    t = _EMPTY_RE.sub(" ", t)
    t = re.sub(r"\s+([,.;:)\]])", r"\1", re.sub(r"([(\[])\s+", r"\1", " ".join(t.split())))
    t = t.strip(" -–—,;:")
    return t if re.search(r"[A-Za-zÀ-ÿ]", t) else ""


def shown(rubrica: Any) -> str:
    """The rubrica as the user sees it: clean() with the switch on, else as given."""
    return clean(rubrica) if enabled() else str(rubrica or "")


def section_lines(text: str, title: str) -> str:
    """The text with the lines under «## <title>» (to the next heading) cleaned of note numbers and «((…))» wrappers;
    the switch off, or no such section: the text as it is."""
    if not enabled() or not text or title not in text:
        return text
    lines = text.split("\n")
    inside = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            inside = line.lstrip("# ").strip().rstrip(":") == title
            continue
        if inside and line.strip():
            new = _balanced(_WRAP_RE.sub("", _EMPTY_RE.sub("", _LINE_NOTE_RE.sub("", line))))
            lines[i] = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"(?<=\S) {2,}", " ", new))
    return "\n".join(lines)
