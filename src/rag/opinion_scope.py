"""79.19.39.1 (Flav, 7 Dec): «Parere limitato» -- the opinion's scope, behind OPINION_SCOPE (default on; false: the
opinion as 79.19.39 prints it, nothing computed).

After the writer's checks (opinion_writer.write), a deterministic scope from signals the answer already has -- no call:
  lead_fallback / no_lead   the leading line came from a fallback (the line step's or the old step's: a failed or
                            unanswered step, the frame's rubrica, the best fitted article), or there is none;
  lead_fit_no               the fit's verdict on the leading line is «no»;
  lead_unverified           the fit's verdict on it is «unverified», or the fit never judged it;
  law_absent                a law the case names by number (and year) that data/corpus_expected.json does not hold;
  no_claim_no_map           no institution claim (the line step's «institution_claim») and no matter-map row
                            (data/matter_floor.json: a matter the case's words name, of the frame's matters);
  step_failed / step_cut    the analysis step not «ok» / the line step's reply truncated (79.19.39.3 addendum, row 197:
                            logged only -- 79.19.39.2's «only when the lead was lost» gone);
  writer_failed / writer_cut  no checked prose / the kept draft cut at its token limit (finish_reason «length»);
  marks                     more «[da verificare]» marks in the checked prose than marks_max (4);
  procedibility_open        an offence's §5 line leaves its procedibilità open (procedural_facts.line_verdict: OPEN);
  no_line_rulings           no ruling given under any line (opinion_writer.line_rulings_logged: «line_rulings_given»).
79.19.39.1 addendum (Flav): where each reason counts (data «where») --
  the whole opinion   the leading line from a fallback, none, its fit «no» or unverified; the step failed; the
                      writer failed or cut; a law the case names absent; no claim and no map row only beside an
                      unverified leading line (else logged);
  the sources         no ruling under any line: a note line before the sources' closing line (with_notes);
  §5                  an open procedibilità: §5's own line says it, the .39 guard removes a writer sentence stating
                      one for that offence -- nothing added, the opinion whole;
  the log             the «[da verificare]» marks over marks_max; the line step's reply cut at its token limit (8 Dec,
                      row 197: a cut reply that was read gave the lines it holds; one not read is «step_failed»).
79.19.39.3 addendum (Flav, 8 Dec, row 197): the «Non verificabile» lines are written for the client -- step_failed,
writer_failed and writer_cut read «l'analisi non ha potuto essere completata con le fonti disponibili», never
«troncata» / «non è riuscita»; a line two reasons share is printed once (block).
Scope: «none» when the writer failed or no line stands verified (the leading line does not stand and no subordinate or
defence line does); «limited» with a reason of the whole opinion; «full» otherwise.
  limited  a section replaced only when it argues an unverified article (it cites the leading line that does not stand,
           or the absent law: limited_text), every other kept -- «Rischi», «Conclusione», «Risposte» with the leading
           line standing; the text before §1 kept, the whole text one section when it has none. One block in place of
           the replaced («Verificato con le fonti disponibili»: the verified lines; «Non verificabile»: each reason of
           the whole opinion, the article or law named), at the first replaced section's place (at the end when none
           is); the title line «Parere legale (limitato) per <client>» (the writer's own replaced, else added).
  none     the title, the framing (the client, the position, the matter, the counterparts, the questions asked), the
           articles found (the material given to the writer, the lines' roles) and «Un parere completo richiede: …»
           (each whole-opinion reason's need).
The code-made sections after the prose (§5, the rulings) follow as on every opinion (interactive_flow.opinion_answer).
Wording, threshold, each reason's place: data/opinion_scope.json. Logged «opinion_scope» {scope, reasons [{code, where,
text, …}], lines, kept, replaced, notes}; the writer's result keeps it («opinion_scope») and the prose before it
(«text_before_scope»).

  enabled()                                the flag
  reasons(state, verified, out, case)      ([reason], {"ok": [labels], "bad": [labels]}) -- the lines verified or not
  scope_of(out, lines, found, verified)    «full» / «limited» / «none»
  limited_text(text, lines, found, client, rubriche, line_rulings)   (text, kept, replaced)
  none_text(state, verified, out, found, client)                    the none answer's prose
  apply(state, verified, out, case)        the scope computed, out["text"] rewritten, logged; the log
  with_notes(answer, log)                  the answer with the notes in its sources (interactive_flow.opinion_answer)
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import feature_flags

FLAG = "OPINION_SCOPE"
DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "opinion_scope.json")
FULL, LIMITED, NONE = "full", "limited", "none"
# 79.19.39.1 addendum (Flav): where a reason counts -- the whole opinion (the scope, the block, «Un parere completo
# richiede»), a note line in the sources (the rulings section), §5 and the procedure prose (its own line and the
# procedibilità guard already say it), the log only. data/opinion_scope.json «reasons» «where»
OPINION, SOURCES, PROCEDURE, LOG = "opinion", "sources", "procedure", "log"
VERIFY_MARK = "[da verificare]"         # opinion_writer.VERIFY_MARK
STEP_OK = "ok"                          # analysis_step.OK
LINE_STEP_FALLBACK = "line_step_fallback"       # line_step.FALLBACK_RULE
# analysis_step's fallback lines' «stato»: FALLBACK_LINE (the frame's rubrica), FIT_LINE (the best fitted article),
# UNDETERMINED; FRAME_LINE is the settled charge a failed step leads with (settled_line) -- the step's status says so
FALLBACK_STATI = ("rubrica_del_quadro", "norma_applicabile", "da_determinare")
INSTITUTION_CLAIM = "institution_claim"         # analysis_step.INSTITUTION_CLAIM_RULE
LEAD_REASONS = ("lead_fallback", "no_lead", "lead_fit_no", "lead_unverified")
_TITLE_LINE_RE = re.compile(r"^[\s#*_]*parere\s+legale\b", re.IGNORECASE)      # opinion_export._TITLE_LINE_RE
# a numbered section heading: «**1. Title**» (answer_ledger._SECTION_RE), «### **1. Title**», «## 1. Title» -- the
# writer heads its sections either way, and numbers its sub-questions one level down («#### **1. …**»)
_HEADING_RE = re.compile(r"(?m)^(?P<hashes>#{1,6}[ \t]*)?(?:\*\*\d+[.)][ \t]*[^*\n]+\*\*|(?<=#)\d+[.)][ \t]*\S[^\n]*?|"
                         r"(?<=# )\d+[.)][ \t]*\S[^\n]*?)[ \t]*$")


def enabled() -> bool:
    return feature_flags.enabled(FLAG, default=True)


@lru_cache(maxsize=1)
def data() -> Dict[str, Any]:
    with open(DATA_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def marks_max() -> int:
    return int(data().get("marks_max", 4))


def _fill(template: str, **values: Any) -> str:
    out = str(template or "")
    for k, v in values.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _key(label: Any) -> Tuple[str, str]:
    from .opinion_writer import _key as key_
    try:
        return key_(str(label))
    except Exception:           # noqa: BLE001 -- an unreadable label: itself
        return (str(label), "")


def article(label: Any, rubriche: Optional[Dict[str, str]] = None) -> str:
    """«art. 609-bis c.p. (Violenza sessuale)» -- the rubrica when known, without its closing period."""
    label = " ".join(str(label or "").split())
    rubrica = ""
    for k, v in (rubriche or {}).items():
        if v and _key(k) == _key(label):
            rubrica = " ".join(str(v).split()).rstrip(" .")
            break
    return f"art. {label}" + (f" ({rubrica})" if rubrica else "")


def _rubriche(verified: Optional[Dict[str, Any]], out: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, str]:
    got: Dict[str, str] = {}
    for n, o in ((state or {}).get("offence_procedure") or {}).items():
        if isinstance(o, dict) and o.get("rubrica"):
            got[f"{n} c.p."] = str(o["rubrica"])
    got.update({str(k): str(v) for k, v in ((verified or {}).get("rubriche") or {}).items() if v})
    got.update({str(t["label"]): str(t["rubrica"]) for t in out.get("texts") or []
                if isinstance(t, dict) and t.get("label") and t.get("rubrica")})
    return got


# --- the lines -------------------------------------------------------------------------------------------------------

def lines_of(verified: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """[(role, label)] of the step's lines, leading first (role: «principale» / «subordinata» / «difensiva»), each
    matter part's after (opinion_writer._analyses, analysis_step.line_entries)."""
    from .analysis_step import DEFENCE_LINE, line_entries
    from .opinion_writer import _analyses
    out: List[Tuple[str, str]] = []
    for part, a in _analyses(verified):
        for kind, x in line_entries(a):
            role = "principale" if kind == "linea_principale" else "difensiva" if kind == DEFENCE_LINE \
                else "subordinata"
            if part and role == "principale":
                role = "subordinata"        # a matter part's leading line is no leading line of the opinion
            label = str(x.get("articolo") or "")
            if label and all(_key(label) != _key(y) for _, y in out):
                out.append((role, label))
    return out


def lead_line(verified: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    a = (verified or {}).get("analysis") if isinstance(verified, dict) else None
    lead = (a or {}).get("linea_principale") if isinstance(a, dict) else None
    return lead if isinstance(lead, dict) else {}


def lead_fallback(verified: Optional[Dict[str, Any]]) -> str:
    """Why the leading line is a fallback's -- the step's status (not «ok»), the line step's fallback, the line's
    «stato» (the frame's rubrica, the best fitted article, «da determinare»); "" when the step chose it."""
    if not isinstance(verified, dict):
        return ""
    a = verified.get("analysis") or {}
    lead = lead_line(verified)
    if str(verified.get("status") or STEP_OK) != STEP_OK:
        return f"step {verified.get('status')}"
    if a.get("fallback_skipped_reason") == LINE_STEP_FALLBACK:
        return LINE_STEP_FALLBACK
    if lead.get("stato") in FALLBACK_STATI and lead.get("regola") != INSTITUTION_CLAIM:
        return str(lead["stato"])
    return ""


def fit_of(state: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The fit's verdict on the article (state «applicability» «verdicts», by label or by key); None when not judged."""
    verdicts = ((state or {}).get("applicability") or {}).get("verdicts") or {}
    v = verdicts.get(label)
    if not isinstance(v, dict):
        v = next((x for k, x in verdicts.items() if isinstance(x, dict) and _key(k) == _key(label)), None)
    return v if isinstance(v, dict) else None


# --- the other signals -----------------------------------------------------------------------------------------------

def laws_absent(case: str) -> List[str]:
    """The laws the case names by number (opinion_writer._LAW_REF_RE) that data/corpus_expected.json does not hold --
    by number and year; a number without its year: absent when no expected law has that number. As written."""
    from . import corpus_laws
    from .opinion_writer import _LAW_REF_RE
    laws = [(str(s.get("number") or ""), str(s.get("year") or ""))
            for s in (corpus_laws.expected().get("laws") or {}).values()]
    out: List[str] = []
    for m in _LAW_REF_RE.finditer(case or ""):
        number = m.group("n1") or m.group("n2") or ""
        year = m.group("y1") or m.group("y2") or m.group("y3") or ""
        if len(year) == 2:
            year = ("19" if int(year) > 30 else "20") + year
        if not number or any(n == number and (not year or y == year) for n, y in laws):
            continue
        written = " ".join(m.group(0).split())
        if written not in out:
            out.append(written)
    return out


def claimed(verified: Optional[Dict[str, Any]]) -> bool:
    """An institution claim stands for the case (the line step's analysis «institution_claim», any part)."""
    from .opinion_writer import _analyses
    return any(isinstance(a.get(INSTITUTION_CLAIM), dict) and a[INSTITUTION_CLAIM] for _, a in _analyses(verified))


def mapped(case: str, verified: Optional[Dict[str, Any]]) -> List[str]:
    """The matter-map rows for the case (matter_floor.matters_of: its words), of the frame's matters (in_frame)."""
    from . import matter_floor
    frame_matters = (verified or {}).get("frame_matters") if isinstance(verified, dict) else None
    return [m for m in matter_floor.matters_of(case or "") if matter_floor.in_frame(m, frame_matters)]


def open_procedibility(state: Dict[str, Any]) -> List[str]:
    """The offences (their numbers) whose §5 line leaves the procedibilità open (procedural_facts.line_verdict)."""
    from . import procedural_facts as P
    out = []
    for n, o in ((state or {}).get("offence_procedure") or {}).items():
        if isinstance(o, dict) and o.get("shown", True) and P.line_verdict(o.get("facts")) == P.LINE_OPEN:
            out.append(str(n))
    return out


def _reason(code: str, many: bool = False, **values: Any) -> Dict[str, Any]:
    """{code, where, text, needs, the values} -- the data's two lines filled («text_many» / «needs_many» for many
    articles), «where» the data's (WHERE); a value named with a leading «_» is kept, never printed."""
    spec = (data().get("reasons") or {}).get(code) or {}
    shown = {k: v for k, v in values.items() if not k.startswith("_")}
    text = (many and spec.get("text_many")) or spec.get("text") or code
    needs = (many and spec.get("needs_many")) or spec.get("needs") or ""
    return {"code": code, "where": str(spec.get("where") or OPINION), "text": _fill(text, **shown),
            "needs": _fill(needs, **shown), **{k.lstrip("_"): v for k, v in values.items()}}


def reasons(state: Dict[str, Any], verified: Optional[Dict[str, Any]], out: Dict[str, Any], case: str
            ) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """(the reasons, in the brief's order; {"ok": the verified lines' labels, "bad": the unverified leading line's}).
    Without a step's view (the step off) no line is read: the line reasons are not given, no line is «bad»."""
    state = state or {}
    rub = _rubriche(verified, out, state)
    found: List[Dict[str, Any]] = []
    lines = lines_of(verified)
    bad: List[str] = []
    if isinstance(verified, dict):
        lead = lead_line(verified)
        label = str(lead.get("articolo") or "")
        why = lead_fallback(verified)
        if not label:
            found.append(_reason("no_lead", _why=why or "undetermined"))
        elif why:
            found.append(_reason("lead_fallback", article=article(label, rub), _label=label, _why=why))
        else:
            v = fit_of(state, label)
            if v is not None and v.get("fit") == "no":
                found.append(_reason("lead_fit_no", article=article(label, rub), _label=label,
                                     _fit=v.get("fit"), _state=v.get("state")))
            elif v is None or v.get("state") == "unverified":
                found.append(_reason("lead_unverified", article=article(label, rub), _label=label,
                                     _fit=(v or {}).get("fit") or "", _state=(v or {}).get("state") or "non giudicato"))
        if label and any(r["code"] in LEAD_REASONS for r in found):
            bad.append(label)
    for law in laws_absent(case):
        found.append(_reason("law_absent", law=law))
    if isinstance(verified, dict) and not claimed(verified) and not mapped(case, verified):
        # 79.19.39.1 addendum: a reason of the whole opinion only beside an unverified leading line; else logged
        r = _reason("no_claim_no_map")
        spec = (data().get("reasons") or {}).get("no_claim_no_map") or {}
        if spec.get("only_with_lead") and not bad:
            r["where"] = LOG
        found.append(r)
    if isinstance(verified, dict) and str(verified.get("status") or STEP_OK) != STEP_OK:
        found.append(_reason("step_failed", _status=str(verified.get("status"))))
    trace = (state.get("analysis_step") or {}).get("line_step") or {}
    if trace.get("truncated"):
        # 79.19.39.3 addendum (Flav, 8 Dec, row 197): a cut reply is logged only (data «where» «log») -- one that was
        # read gave the lines it holds (line_step.parse_reply: up to its last complete item), one not read is
        # step_failed, a lead lost to a fallback is lead_fallback's. 79.19.39.2 limited the opinion when the lead was
        # lost; on the 24 answers of 8 Dec both «limited» opinions came from a cut reply read with its «linea»
        found.append(_reason("step_cut", _lead_lost=bool(trace.get("charge_forced") or trace.get("fallback"))))
    text = str(out.get("text") or "")
    if not text.strip():
        found.append(_reason("writer_failed", _error=str(out.get("error") or "")[:200]))
    elif out.get("cut"):
        found.append(_reason("writer_cut"))
    count = text.count(VERIFY_MARK)
    if count > marks_max():
        found.append(_reason("marks", count=count, _max=marks_max()))
    for n in open_procedibility(state):
        found.append(_reason("procedibility_open", article=article(f"{n} c.p.", rub), _label=f"{n} c.p."))
    if lines and not out.get("line_rulings_given"):
        found.append(_reason("no_line_rulings", many=len(lines) > 1,
                             article=", ".join(article(x, rub) for _, x in lines), _labels=[x for _, x in lines]))
    ok = [x for _, x in lines if all(_key(x) != _key(b) for b in bad)]
    return found, {"ok": ok, "bad": bad}


def scope_of(out: Dict[str, Any], lines: Dict[str, List[str]], found: Sequence[Dict[str, Any]],
             verified: Optional[Dict[str, Any]]) -> str:
    """«none»: the writer failed, or no line stands verified; «limited»: a reason of the whole opinion; else «full» (a
    note in the sources, a reason of §5 or one logged only leave the opinion whole)."""
    if any(r["code"] == "writer_failed" for r in found):
        return NONE
    if isinstance(verified, dict) and not lines.get("ok"):
        return NONE
    return LIMITED if any(r.get("where") == OPINION for r in found) else FULL


def whole(found: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The reasons of the whole opinion (where «opinion»)."""
    return [r for r in found if r.get("where") == OPINION]


# --- the texts -------------------------------------------------------------------------------------------------------

def title_line(client: str) -> str:
    t = data().get("titles") or {}
    name = " ".join(str(client or "").split())
    return f"**{_fill(t.get('limited'), client=name) if name else t.get('limited_bare')}**"


def split_title(text: str) -> Tuple[str, str]:
    """(the writer's title line, the rest) -- ("", text) when its first line with text is no «Parere legale …»."""
    lines = (text or "").split("\n")
    for i, line in enumerate(lines):
        if line.strip():
            if _TITLE_LINE_RE.match(line):
                return line, "\n".join(lines[i + 1:])
            break
    return "", text or ""


def units(body: str) -> List[Tuple[str, str]]:
    """[(heading line, its text)] -- the text before the first section with heading "", then each section: a numbered
    heading (_HEADING_RE) at the outermost level the text uses (bold alone outermost, then «#», «##» …), a numbered
    heading deeper than that staying in its section."""
    found = list(_HEADING_RE.finditer(body or ""))
    if not found:
        return [("", body or "")] if (body or "").strip() else []
    level = min(len((m.group("hashes") or "").strip()) for m in found)
    marks = [m for m in found if len((m.group("hashes") or "").strip()) == level]
    head = body[:marks[0].start()]
    out = [("", head)] if head.strip() else []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.append((m.group(0).strip(), body[m.end():end]))
    return out


def _cited(text: str) -> set:
    from . import citations
    return {_key(citations.label(r)) for r in citations.article_refs(text or "")}


_FOLD_RE = re.compile(r"\s+")
_LAW_NUMBER_RE = re.compile(r"\b(l|legge|d\.lgs|d\.l|d\.p\.r)(\.?)\s+n\.\s*", re.IGNORECASE)


def _fold(text: str) -> str:
    """Lower case, «n.» after a law's kind dropped, spaces one: «d.lgs. n. 81/2015» reads «d.lgs. 81/2015»."""
    return _FOLD_RE.sub(" ", _LAW_NUMBER_RE.sub(r"\1\2 ", str(text or "")).lower())


def law_forms(label: str) -> Tuple[str, List[str]]:
    """(the article number, the forms its law is written in) of a special law's label -- the archive name and the name
    without its edition year, the citation (corpus_laws.cited_label: «d.lgs. 81/2015»), the law's aliases; ("", [])
    for a code article («1453 c.c.»: citations reads those)."""
    from . import corpus_laws
    number, _, name = " ".join(str(label or "").split()).partition(" ")
    if not name or _key(label) in _cited(f"art. {label}"):
        return "", []
    forms = list(corpus_laws.title_forms(name))
    try:
        cited = corpus_laws.cited_label(label)
        law = corpus_laws.law_of_name(name)
    except Exception:           # noqa: BLE001 -- the names only
        cited, law = "", ""
    if cited and cited != label:
        forms.append(cited.partition(" ")[2])
    if law:
        forms += list(((corpus_laws.expected().get("laws") or {}).get(law) or {}).get("aliases") or [])
    return number, [_fold(f) for f in dict.fromkeys(forms) if f]


LAW_WINDOW = 60             # the characters after «art. N» a special law's name or citation is read in


def cites_line(text: str, label: str) -> bool:
    """The text cites the line's article -- a code article by its key (citations.article_refs), a special law's by
    «art(icolo) N» followed within LAW_WINDOW characters by one of its law's forms (law_forms)."""
    number, forms = law_forms(label)
    if not forms:
        return _key(label) in _cited(text)
    folded = _fold(text)
    for m in re.finditer(rf"\bart(?:icol[oi]|t?\.)\s*{re.escape(number.lower())}(?![\w-])", folded):
        window = folded[m.end():m.end() + LAW_WINDOW]
        if any(f in window for f in forms):
            return True
    return False


def _item(text: str) -> str:
    text = " ".join(str(text or "").split()).rstrip(" .;")
    return f"- {text[:1].upper()}{text[1:]}." if text else ""


def block(lines: Dict[str, List[str]], found: Sequence[Dict[str, Any]], roles: Dict[str, str],
          rubriche: Dict[str, str], line_rulings: Optional[Dict[str, List[str]]] = None) -> str:
    """«Verificato con le fonti disponibili» (the verified lines, their rulings among the sources) / «Non verificabile»
    (each reason)."""
    b = data().get("block") or {}
    role_words = data().get("roles") or {}
    verified = []
    for label in lines.get("ok") or []:
        line = _fill(b.get("line"), article=article(label, rubriche),
                     role=role_words.get(roles.get(label, ""), roles.get(label, "")))
        given = next((v for k, v in (line_rulings or {}).items() if _key(k) == _key(label)), [])
        if given:
            line += "; " + _fill(b.get("rulings"), count=len(given))
        verified.append(_item(line))
    if not verified:
        verified = [_item(b.get("nothing"))]
    unverifiable = [_item(t) for t in dict.fromkeys(r["text"] for r in whole(found))]   # row 197: a shared line once
    return (f"**{b.get('verified')}**\n\n" + "\n".join(verified) + f"\n\n**{b.get('unverifiable')}**\n\n"
            + "\n".join(x for x in unverifiable if x))


def _law_key(number: str, year: str) -> Tuple[str, str]:
    return number, (("19" if int(year) > 30 else "20") + year) if len(year) == 2 else year


def cites_law(text: str, laws: Sequence[Tuple[str, str]]) -> bool:
    """The text names one of the laws ((number, year); a year "": any year) -- opinion_writer._LAW_REF_RE."""
    from .opinion_writer import _LAW_REF_RE
    for m in _LAW_REF_RE.finditer(text or ""):
        number, year = _law_key(m.group("n1") or m.group("n2") or "", m.group("y1") or m.group("y2") or m.group("y3")
                                or "")
        if any(n == number and (not y or not year or y == year) for n, y in laws):
            return True
    return False


def unverified(found: Sequence[Dict[str, Any]], lines: Dict[str, List[str]]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """(the unverified articles' labels, the absent laws' (number, year)) the whole opinion's reasons name: the
    leading line they say does not stand, the laws the case names that the corpus does not hold."""
    from .opinion_writer import _LAW_REF_RE
    laws = []
    for r in whole(found):
        m = _LAW_REF_RE.search(r.get("law") or "") if r["code"] == "law_absent" else None
        if m:
            laws.append(_law_key(m.group("n1") or m.group("n2") or "", m.group("y1") or m.group("y2") or m.group("y3")
                                 or ""))
    return list(lines.get("bad") or []), laws


def limited_text(text: str, lines: Dict[str, List[str]], found: Sequence[Dict[str, Any]], client: str,
                 rubriche: Dict[str, str], roles: Dict[str, str], line_rulings: Optional[Dict[str, List[str]]] = None,
                 classify: bool = True) -> Tuple[str, List[str], List[str]]:
    """(the limited opinion, the headings kept, the headings replaced) -- «(testo iniziale)» for the text before the
    first section. 79.19.39.1 addendum: a section is replaced only when it argues an unverified article (unverified:
    it cites the leading line that does not stand, or a law the corpus does not hold); every other stays («Rischi»,
    «Conclusione», «Risposte» with the leading line standing). classify False (no step's view): every section kept;
    the block at the first replaced section's place, at the end when none is."""
    _, body = split_title(text)
    bad, laws = unverified(found, lines)
    the_block = block(lines, found, roles, rubriche, line_rulings)
    parts, kept, replaced, placed = [title_line(client)], [], [], False
    sections = units(body)
    for heading, body_text in sections:
        name = heading or "(testo iniziale)"
        opening = not heading and len(sections) > 1      # the text before §1 (a date, the request): no section
        if not classify or opening or not (any(cites_line(body_text, x) for x in bad)
                                           or (laws and cites_law(body_text, laws))):
            parts.append((f"{heading}\n\n{body_text.strip()}" if heading else body_text.strip()))
            kept.append(name)
            continue
        replaced.append(name)
        if not placed:
            parts.append(the_block)
            placed = True
    if not placed:
        parts.append(the_block)
    return "\n\n".join(p for p in parts if p.strip()), kept, replaced


def framing(state: Dict[str, Any], client: str) -> str:
    """The none answer's framing: the client, the position and the matter (posture), the counterparts (the frame's
    parties on the other side), the questions asked (opinion_writer.questions_line)."""
    from .opinion_writer import questions_line
    n = data().get("none") or {}
    posture = (state or {}).get("posture") or {}
    first = [_fill(n.get("client"), client=client)] if client else []
    if posture.get("role"):
        first.append(_fill(n.get("role"), role=posture["role"]))
    if posture.get("rito"):
        first.append(_fill(n.get("rito"), rito=posture["rito"]))
    frame = ((state or {}).get("case_frame") or {}).get("frame") or (state or {}).get("frame") or {}
    frame = frame.get("frame") if isinstance(frame.get("frame"), dict) else frame
    names = [str(p.get("nome") or "").strip() for p in frame.get("parti") or []
             if isinstance(p, dict) and p.get("lato") == "controparte" and p.get("nome")]
    out = ["; ".join(first) + "." if first else ""]
    if names:
        out.append(_fill(n.get("counterparts"), names=", ".join(dict.fromkeys(names))) + ".")
    try:
        asked = questions_line(state)
    except Exception:           # noqa: BLE001 -- no questions read: the framing without them
        asked = ""
    if asked:
        out.append(asked)
    return "\n".join(x for x in out if x)


def none_text(state: Dict[str, Any], verified: Optional[Dict[str, Any]], out: Dict[str, Any],
              found: Sequence[Dict[str, Any]], client: str, rubriche: Dict[str, str], roles: Dict[str, str],
              bad: Sequence[str] = ()) -> str:
    """The none answer: the title, «Inquadramento», «Articoli individuati» (the material given to the writer, a line's
    role beside it, the unverified leading line said so), «Un parere completo richiede:» (each reason's need, once)."""
    n = data().get("none") or {}
    role_words = data().get("roles") or {}
    labels = [str(t["label"]) for t in out.get("texts") or [] if isinstance(t, dict) and t.get("label")]
    labels = list(dict.fromkeys(list(roles) + labels))
    bad_keys = {_key(x) for x in bad}
    items = []
    for label in labels:
        role = roles.get(label, "")
        if role:
            words = role_words.get(role, role)
            if _key(label) in bad_keys:
                words = f"{words}, {role_words.get('unverified')}"
            items.append(_item(_fill(n.get("article_line"), article=article(label, rubriche), role=words)))
        else:
            items.append(_item(_fill(n.get("article_other"), article=article(label, rubriche))))
    needs = list(dict.fromkeys(r["needs"] for r in whole(found) if r.get("needs")))
    parts = [title_line(client), f"**{n.get('framing')}**", framing(state, client)]
    if items:
        parts += [f"**{n.get('articles')}**", "\n".join(items)]
    parts += [f"**{n.get('needs')}**", "\n".join(_item(x).rstrip(".") + ";" for x in needs).rstrip(";") + "."]
    return "\n\n".join(p for p in parts if p and p.strip())


def note(reason: Dict[str, Any]) -> str:
    """A reason's note line (data «notes» «sources»: «Nota: <text>.»)."""
    text = " ".join(str(reason.get("text") or "").split()).rstrip(" .")
    return _fill((data().get("notes") or {}).get(SOURCES) or "{text}.", text=text)


def with_notes(answer: str, log: Optional[Dict[str, Any]]) -> str:
    """The answer with the scope's notes in the sources: each note line just before the sources' closing line
    («Corpus giurisprudenziale disponibile: …», rulings.corpus_line), else at the end under «Pronunce sulle norme
    applicate» (rulings.SECTION_TITLES) -- a note already there not added again."""
    from . import rulings
    notes = [x for x in ((log or {}).get("notes") or {}).get(SOURCES) or [] if x and x not in (answer or "")]
    if not notes:
        return answer
    text = "\n".join(notes)
    at = (answer or "").rfind(rulings.CORPUS_LEAD + ":")
    if at >= 0 and (at == 0 or answer[at - 1] == "\n"):
        return f"{answer[:at]}{text}\n\n{answer[at:]}"
    return f"{(answer or '').rstrip()}\n\n{rulings.SECTION_TITLES['rulings']}\n\n{text}"


def _client(state: Dict[str, Any]) -> str:
    try:
        from .interactive_flow import opinion_client
        return opinion_client(state or {})
    except Exception:           # noqa: BLE001 -- no name read: the bare title
        return ""


def apply(state: Dict[str, Any], verified: Optional[Dict[str, Any]], out: Dict[str, Any], case: str
          ) -> Dict[str, Any]:
    """The scope on the writer's result: out «opinion_scope» {scope, reasons, kept, replaced}, «text» the limited or
    none answer («text_before_scope» the checked prose), logged «opinion_scope». Never raises: a failure logs and
    leaves the text as it was."""
    from .verbose_logger import vlog
    try:
        found, lines = reasons(state, verified, out, case)
        scope = scope_of(out, lines, found, verified)
        log: Dict[str, Any] = {"scope": scope,
                               "reasons": [{k: v for k, v in r.items() if k != "needs"} for r in found],
                               "lines": lines, "kept": [], "replaced": [],
                               "notes": {SOURCES: [note(r) for r in found if r.get("where") == SOURCES]}}
        if scope != FULL:
            rub = _rubriche(verified, out, state)
            roles = {label: role for role, label in lines_of(verified)}
            client = _client(state)
            before = str(out.get("text") or "")
            if scope == LIMITED:
                text, log["kept"], log["replaced"] = limited_text(
                    before, lines, found, client, rub, roles, out.get("line_rulings_given"),
                    classify=isinstance(verified, dict))
            else:
                text = none_text(state, verified, out, found, client, rub, roles, lines.get("bad") or [])
            out["text_before_scope"], out["text"] = before, text
    except Exception as exc:    # noqa: BLE001 -- the opinion as written
        log = {"scope": "", "error": f"{type(exc).__name__}: {exc}"[:300]}
    out["opinion_scope"] = log
    vlog("opinion_scope", log)
    return log
