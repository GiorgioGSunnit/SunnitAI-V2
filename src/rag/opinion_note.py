"""79.19.40 (OPINION_NOTE, default off): a note and a closing line around the opinion, rendered by code -- the writer's
text is not touched.

  note     one fixed sentence at the top: the opinion is a reading built on the sources found for the case as described.
  closing  one line at the end: the opinion's lines and the articles it cites, each by name (its number and rubrica),
           as what the user can ask to deepen.

79.19.40.5 (item 4): the note names the party the opinion is written for -- the conversation's side
(followup.settle_side: the frame's, kept for the session and the follow-ups), «party» with its name, «party_unknown»
when the side is unknown.

79.19.40.6: (item 2) the administrative rite's sides, «ricorrente» and «resistente», named as the others (party_names).
79.19.40.12 (E): the tax rite's, by view (party_names_by_view «tributario»: the taxpayer, the tax office).
(item 3) one line under the opinion, printed by code: the articles the case analysis names that the fetch did not find
in the primary corpus (state["sources_missing"], interactive_flow.sources_missing at round 1), as sources indicated and
not available (missing_line; data «sources_missing»); none when there is none.

Both texts are data (data/opinion_note.json), drafts marked for the lawyer's approval («status»). apply() is called by
interactive_flow.opinion_answer on the opinion as printed (after the checks, the rulings section and the titles); the
log «opinion_note» {note, lines, articles, status}. Off: nothing read, nothing added.
"""
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .feature_flags import enabled as _enabled

FLAG = "OPINION_NOTE"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "opinion_note.json")
_DATA: Optional[Dict[str, Any]] = None


def enabled() -> bool:
    return _enabled(FLAG, False)


def data() -> Dict[str, Any]:
    global _DATA
    if _DATA is None:
        with open(DATA_FILE, encoding="utf-8") as fh:
            _DATA = json.load(fh)
    return _DATA


def note() -> str:
    return str(data().get("note") or "").strip()


def party(state: Dict[str, Any]) -> Tuple[str, str]:
    """79.19.40.5 (item 4): (the side, the sentence naming it) -- the conversation's side (followup.settle_side, read
    once and kept in the state); «party_unknown»'s sentence for an unknown side."""
    from . import followup
    cs = followup.settle_side(state)
    role = str(cs.get("role") or "")
    from . import client_stance         # 79.19.40.74 (5, CLIENT_STANCE): the frame's verified stance, else no side
    if client_stance.enabled():
        line74 = client_stance.header(state)
        if line74 is not None:
            return role, line74
        return role, str(data().get("party_unknown") or "").strip()
    from . import client_position       # 79.19.40.60 (part 3, CLIENT_POSITION_ALWAYS): the one side line, the result's
    line60 = client_position.side_line(state)
    if line60:
        return role, line60
    d = data()
    name = followup.by_view(d.get("party_names_by_view"), role, cs.get("views") or []) or \
        str((d.get("party_names") or {}).get(role) or "")      # 79.19.40.12 (E): the tax rite's own names
    return role, (str(d.get("party") or "").format(party=name) if name else str(d.get("party_unknown") or "")).strip()


def missing_line(state: Dict[str, Any]) -> Tuple[List[str], str]:
    """79.19.40.6 (item 3): (the articles, the line) -- state["sources_missing"]: the articles the case analysis names
    and the fetch did not find in the primary corpus; data «sources_missing» with {items} (each «sources_missing_item»);
    ([], "") with none."""
    got = [str(x) for x in (state or {}).get("sources_missing") or [] if str(x or "").strip()]
    got = list(dict.fromkeys(got))
    if not got:
        return [], ""
    d = data()
    items = ", ".join(str(d.get("sources_missing_item") or "art. {article}").format(article=a) for a in got)
    return got, str(d.get("sources_missing") or "").format(items=items).strip()


def state_lines(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(kind, article) of the step's lines as the state keeps them (state["analysis_step"]: its analysis, then the
    civil part's), each article once -- kind «linea_principale», «linea_subordinata» (every subordinate) or
    «linea_difensiva»."""
    from . import analysis_step as A
    step = state.get("analysis_step") if isinstance(state.get("analysis_step"), dict) else {}
    out: List[Tuple[str, str]] = []
    for analysis in (step.get("analysis"), (step.get("civil") or {}).get("analysis")):
        if not isinstance(analysis, dict):
            continue
        for kind, x in A.line_entries(analysis):
            article = str((x or {}).get("articolo") or "")
            if article and article not in [a for _, a in out]:
                kind = kind if kind in (A.LINE_KINDS + (A.DEFENCE_LINE,)) else "linea_subordinata"
                out.append((kind, article))
    return out


def names(state: Dict[str, Any], labels: Sequence[str]) -> Dict[str, str]:
    """{label: its rubrica} from the records, else the session's rows ("" when neither has one)."""
    from . import interactive_flow as flow
    records = state.get("records") or {}
    rows = {flow._key(r["_article"]): r for r in state.get("rows") or [] if r.get("_article")}
    out = {}
    for label in labels:
        rubrica = str((records.get(label) or {}).get("rubrica") or "").strip()
        if not rubrica:
            row = rows.get(flow._key(flow._parse_label(label))) or {}
            rubrica = str((row.get("s") or {}).get("titolo_articolo") or "").strip()
        from . import rule_quote        # 79.19.40.12 (G): never a footnote marker («[153]») in the closing line
        out[label] = rule_quote.clean_rubrica(rubrica).rstrip(".")
        from . import rubrica_clean     # 79.19.40.83 (6, RUBRICA_CLEAN): «((…))» and testo-unico marks too
        if rubrica_clean.enabled():
            out[label] = rubrica_clean.clean(rubrica).rstrip(".")
    return out


def cited(text: str, given: Sequence[str]) -> List[str]:
    """The given articles the text cites, in the text's order, each once."""
    from . import citations, interactive_flow as flow
    by_key = {flow._key(flow._parse_label(x)): x for x in given}
    out: List[str] = []
    for ref in citations.article_refs(text or ""):
        label = by_key.get(flow._key(flow._parse_label(citations.label(ref))))
        if label and label not in out:
            out.append(label)
    return out


def closing(lines: Sequence[Tuple[str, str]], articles: Sequence[str], rubriche: Dict[str, str]) -> str:
    """The closing line ("" with nothing to name): the lines (line_item), then the articles that are no line
    (article_item), at most max_articles."""
    d = data()

    def rub(label: str) -> str:
        return str(d.get("rubrica") or "").format(rubrica=rubriche[label]) if rubriche.get(label) else ""
    line_names = d.get("line_names") or {}
    from .corpus_laws import cited_label        # 79.19.40.12 (G): the law by its legal citation, no loading year
    items = [str(d.get("line_item") or "").format(name=line_names.get(kind) or kind.replace("_", " "),
                                                  article=cited_label(a), rubrica=rub(a)) for kind, a in lines]
    taken = {a for _, a in lines}
    rest = [a for a in articles if a not in taken][:int(d.get("max_articles") or 0) or None]
    items += [str(d.get("article_item") or "").format(article=cited_label(a), rubrica=rub(a)) for a in rest]
    return str(d.get("closing") or "").format(items="; ".join(items)) if items else ""


def apply(text: str, state: Dict[str, Any], log: Optional[Dict[str, Any]] = None) -> str:
    """The opinion with the note above it and the closing line under it (the text between them as given). The lines:
    state_lines; the articles: those the writer was given (state["opinion_writer"]["articles"]) that the text cites.
    79.19.40.5: the note ends with the sentence naming the party (party); logged «party» (the side, "" unknown).
    79.19.40.6 (item 3): the missing sources' line (missing_line) between the text and the closing line; logged
    «sources_missing». 79.19.40.11: state["matter_limits"] (out_of_corpus.limits' block) after it, before the
    closing line."""
    if not (text or "").strip():
        return text
    lines = state_lines(state)
    given = list((state.get("opinion_writer") or {}).get("articles") or [])
    articles = cited(text, given)
    from . import lists_same_code       # 79.19.40.80 (6, LISTS_SAME_CODE): only what the body or the plan cites
    if lists_same_code.enabled():
        lines, articles = lists_same_code.for_closing(lines, articles, text, state)
    rubriche = names(state, [a for _, a in lines] + articles)
    end = closing(lines, articles, rubriche)
    side, named = party(state)
    if str(state.get("request_form") or "") == "istituti" and \
            not (state.get("answered") or {}).get("parte_assistita"):
        side, named = "", ""            # 79.19.40.37 (REQUEST_TYPES): the institutes form names no party
    top = " ".join(x for x in (note(), named) if x)
    missing, gap = missing_line(state)              # 79.19.40.6 (item 3)
    only = str(state.get("matter_limits") or "").strip()   # 79.19.40.11: out_of_corpus.limits' block
    if log is not None:
        log.update({"note": bool(note()), "lines": [a for _, a in lines],
                    "articles": [a for a in articles if a not in {x for _, x in lines}],
                    "status": str(data().get("status") or ""), "party": side, "sources_missing": missing})
    return "\n\n".join(x for x in (top, text.strip(), gap, only, end) if x)
