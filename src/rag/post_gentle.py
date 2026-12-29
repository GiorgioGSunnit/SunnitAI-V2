"""79.19.40.80 (4, POST_CHECKS_GENTLE, default off): two checks after the writer, gentler on the separate writer's text.

Applies only when the answer's writer calls were made by the separate writer model (writer_model's record: used, at
least one call, none fallen back). In opinion_writer.checks:
  a) the ruling strip (log «rulings_stripped» / «rulings_ungrounded»): a ruling reference the input does not hold --
     inside parentheses: the parentheses go with their content; otherwise the whole sentence goes (logged
     «ruling_sentence_removed», «gentle»). Never a sentence with a hole.
  b) the article check (log «articles_removed»): a sentence citing an article outside the input is kept, with
     «[da verificare]» after it (logged «articles_removed», «gentle»: «da verificare»).
Off, or the writer on the default model: the checks as before.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

FLAG = "POST_CHECKS_GENTLE"
KEPT = "da verificare"


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def applies(state: Optional[Dict[str, Any]]) -> bool:
    """On, and the writer's calls of this answer all made by the separate writer model."""
    if not enabled() or not isinstance(state, dict):
        return False
    rec = state.get("writer_model")
    if not isinstance(rec, dict) or not rec.get("used") or rec.get("fell_back"):
        return False
    calls = [c for c in rec.get("calls") or [] if isinstance(c, dict)]
    return bool(calls) and not any(c.get("fallback") for c in calls)


def _bracket_spans(text: str) -> List[Tuple[int, int]]:
    """The outermost (…) spans of the text (an unbalanced bracket: none from it)."""
    out, depth, start = [], 0, -1
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
            if depth == 0:
                out.append((start, i + 1))
    return out


def brackets_out(sentence: str, spans: Sequence[Tuple[int, int]]) -> Optional[str]:
    """The sentence with the parentheses holding each removed reference taken out whole; None when a reference stands
    outside parentheses (the whole sentence goes)."""
    brackets = _bracket_spans(sentence)
    drop = []
    for a, b in spans:
        hit = next(((x, y) for x, y in brackets if x <= a and b <= y), None)
        if hit is None:
            return None
        if hit not in drop:
            drop.append(hit)
    out = sentence
    for x, y in sorted(drop, reverse=True):
        after = out[y:].lstrip(" ")
        out = out[:x].rstrip() + ("" if not after or after[:1] in ",.;:!?)»" else " ") + after
    out = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    return out


GONE = "\x00ruling\x00"             # a removed reference's place while the sentence is read


def gone_out(text: str) -> Optional[str]:
    """The sentence with each removed reference's parentheses taken out; None when one stands outside parentheses or
    nothing with words is left (the whole sentence goes)."""
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(GONE), text)]
    out = brackets_out(text, spans)
    if out is None or GONE in out or not re.search(r"\w", out):
        return None
    return out


def mark(matched: str) -> str:
    """A removed reference's place, keeping the brackets the reference's own match took («(Cass. …)» -> «(GONE)»)."""
    m = matched.strip()
    return ("(" if m.startswith("(") else "") + GONE + (")" if m.endswith(")") else "")
