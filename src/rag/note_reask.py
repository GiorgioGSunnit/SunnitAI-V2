"""79.19.40.80 (9, NOTE_REASK, default off; needs WRITER_PLAN): a distinction note's article the opinion never mentions
joins the plan's single re-ask (writer_plan.run_check).

The note as the writer received it (opinion_writer.distinction_notes_block, after any trimming); its articles as
citations.article_refs reads them («art. N c.c.», «artt. N e M c.p.», …), each by its exact number and code. One the
first draft never cites: one line per article (REASK_LINE) added to the existing re-ask -- or the re-ask made for it
when nothing else asked one. No second re-ask, no other call. Logged note_reask {articles, reasked, still_missing}.
"""
from __future__ import annotations

from typing import List, Sequence

FLAG = "NOTE_REASK"
EVENT = "note_reask"
REASK_LINE = ("La nota di orientamento richiama l'art. {article}: applicalo ai fatti oppure spiega in una frase "  # «bozza»
              "perché non rileva.")
REASK_ALONE = "Scrivi di nuovo il parere intero, con le stesse sezioni, tenendo conto di questo:\n{lines}"  # «bozza»


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG)


def _key(label: str):
    try:
        from .interactive_flow import _key as key_, _parse_label
        return key_(_parse_label(str(label)))
    except Exception:           # noqa: BLE001
        return None


def articles(note: str) -> List[str]:
    """The note's articles, in its order, each once («1456 c.c.»)."""
    from . import citations
    out: List[str] = []
    for r in citations.article_refs(note or ""):
        label = citations.label(r)
        if label and label not in out:
            out.append(label)
    return out


def missing(text: str, note: str) -> List[str]:
    """The note's articles the text never cites (exact number and code)."""
    from . import citations
    cited = {_key(citations.label(r)) for r in citations.article_refs(text or "")}
    return [a for a in articles(note) if _key(a) not in cited]


def reask(labels: Sequence[str], alone: bool) -> str:
    from .corpus_laws import cited_label
    lines = "\n".join(REASK_LINE.format(article=cited_label(a)) for a in labels)
    return REASK_ALONE.format(lines=lines) if alone else f"\n\n{lines}"


def log(labels: Sequence[str], reasked: bool, still: Sequence[str]) -> None:
    from .verbose_logger import vlog
    vlog(EVENT, {"articles": list(labels), "reasked": reasked, "still_missing": list(still)})
