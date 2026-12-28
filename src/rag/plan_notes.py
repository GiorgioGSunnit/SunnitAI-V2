"""79.19.40.75 (3, PLAN_NOTES_HIDDEN, default off; needs WRITER_PLAN): the plan's notes are instructions, not text.

n2 r1782, r1108, r2071: the opinion reproduced the plan's lines as sections -- «Chi invoca la norma: L'assistito invoca
questa norma contro …», «Fatti: … accertato», «Base di fatto: Nessun fatto enunciato», «Stato: Condizionato; da
accertare: …». The plan printed them as «- label: value» lines under each ESITO heading, the form of a section to fill.

Under the switch:
  - the stance (client_stance) and the requirement list (writer_plan's facts line) are printed as one note to the writer
    in brackets (STANCE_NOTE, FACTS_NOTE, FACT_MET / FACT_NOT), never as a labelled line;
  - the plan's rule says so (RULE): the bracketed notes and the lines «base di fatto», «stato», «passaggio dell'articolo
    indicato per il caso» are instructions, not text of the opinion; client_stance's requirement rule names the note,
    not «la riga» (client_stance.RULE_NOTE);
  - after the writer (remove, before the code checks): the stance sentences found verbatim (STANCE_PATTERNS: both fixed
    sentences, any counterparty, either apostrophe) and the labels LABELS at the start of a line (a list marker, bold or
    a heading mark around them, the colon inside or after the bold) are taken out; the words after a label stay; a line
    left with nothing is dropped. Each removal logged «plan_notes_removed» {kind, label, line}.
Off: the plan as on .74, nothing removed.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

FLAG = "PLAN_NOTES_HIDDEN"
EVENT = "plan_notes_removed"
STANCE_NOTE = "(Nota per te, da non riportare nel parere: {line})"                                # «bozza»
FACTS_NOTE = ("(Nota per te, da non riportare nel parere: i requisiti dell'articolo e i fatti del caso che li "  # «bozza»
              "soddisfano — {facts}. Ragiona su ciascuno nel testo dell'esito.)")
FACT_MET = "{fact}, accertato ({sentence})"                                                        # «bozza»
FACT_NOT = "{fact}, non indicato nel caso"                                                         # «bozza»
RULE = (" Le note tra parentesi del piano («Nota per te, …») e le righe «base di fatto», «stato» e «passaggio "  # «bozza»
        "dell'articolo indicato per il caso» sono istruzioni per te, non testo del parere: non riportarle, né come "
        "righe né come titoli, e non copiarne le etichette; usale per ragionare.")
LABELS = ("Chi invoca la norma", "Base di fatto", "Stato", "Passaggio dell'articolo indicato per il caso")
KIND_STANCE, KIND_LABEL = "stance", "label"


def enabled() -> bool:
    from . import feature_flags, writer_plan
    return writer_plan.enabled() and feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("plan_notes: not logged", exc_info=True)


# --- the plan's form ---------------------------------------------------------------------------------------------------

def stance_note(line: str) -> str:
    return STANCE_NOTE.format(line=line)


def facts_note(facts: List[Dict[str, Any]], met: str) -> str:
    """The requirement list as one bracketed note (met: writer_plan.MET, the state of a fact found)."""
    items = [FACT_MET.format(fact=str(f["fact"]).rstrip(".;: "), sentence=f["sentence"]) if f["state"] == met
             else FACT_NOT.format(fact=str(f["fact"]).rstrip(".;: ")) for f in facts]
    return FACTS_NOTE.format(facts="; ".join(items))


def rule() -> str:
    return RULE if enabled() else ""


# --- after the writer --------------------------------------------------------------------------------------------------

def _loose(text: str) -> str:
    """A fixed sentence as a pattern: either apostrophe, any run of spaces."""
    out = []
    for ch in text:
        if ch in "'’":
            out.append("['’]")
        elif ch.isspace():
            out.append(r"\s+")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def stance_patterns() -> List["re.Pattern"]:
    from . import client_stance as ST
    head, _, tail = ST.ADVANCES_LINE.partition("{controparte}")
    advances = _loose(head) + r"[^:\n]{1,160}?" + _loose(tail)
    return [re.compile(r"\*{0,2}" + advances + r"\*{0,2}"), re.compile(r"\*{0,2}" + _loose(ST.RESISTS_LINE) + r"\*{0,2}")]


def _label_re() -> "re.Pattern":
    names = "|".join(_loose(x) for x in LABELS)
    # a list marker or heading mark, bold around the label, the colon inside or after the bold, a bracket after the
    # passage's label («(frasi del caso: S2)»)
    return re.compile(r"^(?P<lead>[ \t]*(?:#{1,6}[ \t]+|[-*•][ \t]+|\d+[.)][ \t]+)?)(?:\*\*|__)?[ \t]*(?P<label>"
                      + names + r")(?:[ \t]*\([^)\n]*\))?[ \t]*(?::[ \t]*(?:\*\*|__)?|(?:\*\*|__)[ \t]*:?|(?=[ \t]*$))[ \t]*",
                      re.IGNORECASE)


def remove(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """(the text without the copied notes, [{kind, label, line}]) -- see the module's doc; logged when anything went."""
    if not text or not enabled():
        return text, []
    removed: List[Dict[str, str]] = []
    pats = stance_patterns()
    label_re = _label_re()
    out: List[str] = []
    for line in text.split("\n"):
        now = line
        m = label_re.match(now)
        if m:
            removed.append({"kind": KIND_LABEL, "label": m.group("label"), "line": line.strip()[:200]})
            rest = now[m.end():]
            now = (m.group("lead") if not m.group("lead").lstrip().startswith("#") else "") + rest
        for p in pats:
            if p.search(now):
                removed.append({"kind": KIND_STANCE, "label": "", "line": line.strip()[:200]})
                now = p.sub("", now)
        if now == line:
            out.append(line)
            continue
        body = now.strip()
        if not body or re.fullmatch(r"[-*•:\s]*|\d+[.)]", body):
            continue                    # nothing of the writer's own left on the line
        indent = re.match(r"^[ \t]*", line).group(0)          # the line's own indentation, never a removal's gap
        marker = re.match(r"^[ \t]*((?:[-*•][ \t]+|\d+[.)][ \t]+)?)", now)
        rest = now[marker.end():].lstrip(" :")
        out.append(indent + marker.group(1) + rest[:1].upper() + rest[1:])
    if removed:
        _log({"removed": removed})
    return "\n".join(out), removed
