"""79.19.40.37 (REQUEST_TYPES, step 3): an act from a narrated case or a document.

3.1 The analysis runs first -- case-first, to the line, the notes and the rulings, exactly as for an opinion
    (interactive_flow.single_shot with the «atto» form: _write_answer keeps its material and writes no opinion).
3.2 The brief (brief): built by rule from what the analysis holds -- the parties and their roles, the authority and the
    stage, the facts in order by sentence id, the line and the subordinate lines with their norms, the grounds (each
    with its norm, the facts it rests on and the rulings handed over for it: estremi only, the rulings the check kept),
    the requests, the terms from the computed block. Nothing the analysis did not produce. Logged «act_brief»
    {sections, tokens}.
3.3 Which act (choose): named in the request (the blueprint's act reading), else data/act_by_stage.json (supplied,
    rows «bozza»): a row matches on rito, role and stage and, with «when_any», on one of its expressions in a sentence
    of the case that states a fact (79.19.40.35's general-or-conditional rule: stage_title.stated). Exactly one act:
    that act, and the answer says at its top which and why (the row's why). None or several: no act written; the
    premise, the candidates with their why, and one question. The model never proposes an act. Logged «act_choice»
    {source «named» / «table» / «asked_user», rows_matched, acts}.
3.4 The act as text (write_act): data/act_skeleton.json's sections («bozza»), written from the brief -- one writer
    call for the whole act, or one per section when the whole prompt is above SPLIT_TOKENS or the whole act's reply was
    cut at the writer's cap (finish_reason «length»; never a raised limit: the reply's cap is the writer's own,
    WRITER_MAX_TOKENS; a section's own cut closed at its last complete sentence). The opinion's checks (opinion_writer.checks: the removals, and
    UNSOURCED_CASELAW when on) applied to the act's text as to an opinion.
3.5 The answer (compose): the act chosen and why (from the table) or as named, a premise of a few lines (the line and
    its basis; with also [istituti], the institutes in short), then the act.

Every printed line and instruction below is a draft («bozza», docs/copy_review.md).
"""
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
TABLE_FILE = os.path.join(_DATA, "act_by_stage.json")
SKELETON_FILE = os.path.join(_DATA, "act_skeleton.json")
SOURCE_NAMED, SOURCE_TABLE, SOURCE_ASKED = "named", "table", "asked_user"
SPLIT_TOKENS = 6000         # the whole act's prompt above it: one writer call per section
TERM_RE = re.compile(r"\b(?:termin\w*|entro|giorni|decadenz\w*|scadenz\w*|prescrizion\w*)\b", re.IGNORECASE)

# --- printed lines and instructions («bozza») ------------------------------------------------------------------------
PREMISE_HEAD = "Premessa"
PREMISE_LINE = "Linea scelta: {tesi} ({norma})."
PREMISE_LINE_BARE = "Linea scelta: {norma}."
PREMISE_NO_LINE = "L'analisi non ha verificato una linea: l'atto si fonda sulle norme che il caso solleva."
PREMISE_BASIS = "Si fonda sui fatti {fatti} e sulle norme {norme}."
PREMISE_SUBORDINATE = "In via subordinata: {norme}."
PREMISE_ISTITUTI = "Istituti in breve: {istituti}."
ACT_FROM_TABLE = "Atto redatto: {name} ({article}). Perché: {why}"
ACT_FROM_REQUEST = "Atto redatto: {name}, come richiesto."
ASK_SEVERAL = "Dal caso risultano più atti possibili; dimmi quale vuoi che rediga:"
ASK_NONE = ("Dal caso non risulta quale atto redigere: dimmi quale atto vuoi (il suo nome, ad esempio come lo "
            "indicheresti nella richiesta).")
CANDIDATE_LINE = "- {name} ({article}): {why}"
NO_TEMPLATE_LINE = "Atto redatto senza un modello del catalogo."
GROUNDS_HEADING = "Motivi in diritto"
ACT_SYSTEM = (
    "Sei un avvocato italiano. Redigi l'atto «{act}» dalla scheda che ti è data: è l'unica fonte. Scrivi le sezioni "
    "nell'ordine e con questi titoli, ciascuno su una riga propria preceduto da «## »:\n{sections}\n"
    "Regole:\n"
    "- usa solo i fatti della scheda; non aggiungere fatti, date, importi o nomi che la scheda non riporta;\n"
    "- cita solo le norme della scheda e, per ciascun motivo, solo le pronunce che la scheda gli assegna, con i loro "
    "estremi esatti; nessun'altra pronuncia;\n"
    "- un dato che la scheda non dà (il numero del procedimento, il difensore, il luogo, la data) è [DA COMPILARE];\n"
    "- scrivi testo d'atto vero, non uno schema; nessuna nota o spiegazione fuori dall'atto.")
SECTION_SYSTEM = (
    "Sei un avvocato italiano. Stai redigendo l'atto «{act}» dalla scheda che ti è data, una sezione alla volta. "
    "Scrivi SOLO la sezione «{title}»: {holds}. Comincia con la riga «## {title}».\n"
    "Regole:\n"
    "- usa solo i fatti della scheda; non aggiungere fatti, date, importi o nomi che la scheda non riporta;\n"
    "- cita solo le norme della scheda e solo le pronunce che la scheda assegna a un motivo, con i loro estremi esatti;\n"
    "- un dato che la scheda non dà è [DA COMPILARE];\n"
    "- nessuna nota o spiegazione fuori dalla sezione.")


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("act_drafting: %s unreadable: %s", path, exc)
        return {}


def table() -> Dict[str, Any]:
    return _load(TABLE_FILE)


def skeleton() -> Dict[str, Any]:
    return _load(SKELETON_FILE)


def _vlog(event: str, data: Dict[str, Any]) -> None:
    from .verbose_logger import vlog
    vlog(event, data)


def _tokens(text: str) -> int:
    from . import opinion_writer
    return opinion_writer.estimate_tokens(text or "")


def _same(a: Any, b: Any) -> bool:
    from . import opinion_writer
    try:
        return opinion_writer._key(str(a)) == opinion_writer._key(str(b))
    except Exception:           # noqa: BLE001
        return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


# --- 3.2 the brief -----------------------------------------------------------------------------------------------------

def _stated_sentences(case: str) -> List[str]:
    """The case's sentences that state a fact: 79.19.40.35's general-or-conditional ones left out (stage_title.stated)."""
    from . import intake, stage_title
    kept, _removed = stage_title.stated(case or "")
    return [s for line in (kept or "").split("\n") for s in intake.sentences(line)]


def _authority(case: str) -> str:
    from . import intake
    for s in _stated_sentences(case):
        m = intake._COURT_RE.search(s)
        if m:
            return " ".join(m.group(0).split())
    return ""


def _parties(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    from . import interactive_flow as flow
    try:
        facts = flow._facts(flow._restored_analysis(state.get("analysis") or {}))
    except Exception:           # noqa: BLE001
        facts = {}
    client = str((state.get("answered") or {}).get("parte_assistita") or
                 (state.get("analysis") or {}).get("parte_assistita") or "")
    out = []
    for p in facts.get("parties") or []:
        name = str(p.get("name") or "").strip()
        if name and all(name != x["nome"] for x in out):
            out.append({"nome": name, "ruolo": str(p.get("role") or ""),
                        "cliente": bool(client) and (client.lower() in name.lower() or name.lower() in client.lower())})
    if client and not any(x["cliente"] for x in out):
        out.insert(0, {"nome": client, "ruolo": "", "cliente": True})
    return out


def _lines(verified: Optional[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    from .analysis_step import DEFENCE_LINE, LINE_KINDS, line_entries
    from . import opinion_writer
    out: List[Tuple[str, Dict[str, Any]]] = []
    for _, a in opinion_writer._analyses(verified):
        for kind, x in line_entries(a):
            if kind == DEFENCE_LINE or any(_same(x["articolo"], y["articolo"]) for _, y in out):
                continue
            out.append(("principale" if kind == LINE_KINDS[0] else "subordinata", x))
    return out


def brief(state: Dict[str, Any], material: Dict[str, Any]) -> Dict[str, Any]:
    """The act's brief, by rule, from the analysis the state holds (see the module's doc)."""
    case = str(material.get("case") or "")
    verified = material.get("verified")
    posture = state.get("posture") or {}
    known = {str(s.get("id")) for s in state.get("sentences") or []}
    facts = [{"id": str(s["id"]), "testo": str(s.get("text") or "")} for s in state.get("sentences") or []
             if s.get("id") and s.get("source", "caso") == "caso"]
    kept = list((state.get("rulings_record") or {}).get("kept") or []) if state.get("rulings_check") is not None \
        else []
    lines = _lines(verified)
    grounds = []
    for via, x in lines:
        grounds.append({"via": via, "norma": str(x["articolo"]),
                        "tesi": str(x.get("tesi") or x.get("label") or ""),
                        "fatti": [str(i) for i in x.get("cita_fatti") or [] if str(i) in known],
                        "pronunce": list(dict.fromkeys(str(r.get("estremi")) for r in kept
                                                       if r.get("estremi") and _same(r.get("article"), x["articolo"])))})
    analysis = ((state.get("analysis_step") or {}).get("analysis") or {}) if isinstance(state.get("analysis_step"),
                                                                                         dict) else {}
    remedies = [str(r) for r in analysis.get("rimedi") or [] if r]
    requests = [{"via": g["via"], "norma": g["norma"], "oggetto": g["tesi"]} for g in grounds] + \
        [{"via": "rimedio", "norma": r, "oggetto": ""} for r in remedies
         if not any(_same(r, g["norma"]) for g in grounds)]
    rendered = str(material.get("rendered") or "")
    terms = [" ".join(x.split()) for x in rendered.split("\n") if x.strip() and TERM_RE.search(x)]
    out = {"atto": "", "rito": str(posture.get("rito") or ""), "famiglia": str(posture.get("family") or ""),
           "ruolo": str(posture.get("role") or ""), "stadio": str(posture.get("stage") or ""),
           "autorita": _authority(case), "parti": _parties(state), "fatti": facts,
           "linea": next(({"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]} for g in grounds
                          if g["via"] == "principale"), None),
           "subordinata": [{"norma": g["norma"], "tesi": g["tesi"], "fatti": g["fatti"]} for g in grounds
                           if g["via"] == "subordinata"],
           "motivi": grounds, "richieste": requests, "termini": terms,
           "istituti": [str(k) for k in (state.get("records") or {})]}
    sections = [k for k in ("autorita", "parti", "fatti", "linea", "subordinata", "motivi", "richieste", "termini")
                if out.get(k)]
    _vlog("act_brief", {"sections": sections, "tokens": _tokens(brief_text(out)), "facts": len(facts),
                        "grounds": len(grounds), "rulings": sum(len(g["pronunce"]) for g in grounds)})
    return out


def brief_text(b: Dict[str, Any], parts: Optional[Sequence[str]] = None) -> str:
    """The brief as the writer and the generator read it (parts: only those of the brief, a section's «from»)."""
    want = set(parts) if parts else None

    def on(key: str) -> bool:
        return want is None or key in want
    out: List[str] = ["SCHEDA DELL'ATTO"]
    if b.get("atto") and on("atto"):
        out.append(f"Atto: {b['atto']}")
    if on("autorita"):
        out.append(f"Autorità: {b.get('autorita') or '[DA COMPILARE]'}")
    if on("stadio"):
        out.append(f"Rito e fase: {b.get('rito') or '-'}, {b.get('stadio') or '-'}")
    if b.get("parti") and on("parti"):
        out.append("Parti:")
        out += [f"- {p['nome']}{' (' + p['ruolo'] + ')' if p.get('ruolo') else ''}"
                f"{' — parte per cui si redige l’atto' if p.get('cliente') else ''}" for p in b["parti"]]
    if b.get("fatti") and on("fatti"):
        out.append("Fatti (nell'ordine del caso):")
        out += [f"{f['id']} {f['testo']}" for f in b["fatti"]]
    if b.get("motivi") and (on("motivi") or on("linea") or on("subordinata")):
        out.append("Motivi:")
        for i, g in enumerate(b["motivi"], 1):
            out.append(f"{i}. ({'in via ' + g['via']}) norma: {g['norma']}; tesi: {g['tesi'] or '-'}; fatti: "
                       f"{', '.join(g['fatti']) or '-'}; pronunce: {'; '.join(g['pronunce']) or 'nessuna'}")
    if b.get("richieste") and on("richieste"):
        out.append("Richieste:")
        out += [f"- {r['via']}: {r['norma']}{' — ' + r['oggetto'] if r.get('oggetto') else ''}" for r in b["richieste"]]
    if b.get("termini") and on("termini"):
        out.append("Termini (dal blocco calcolato):")
        out += [f"- {t}" for t in b["termini"]]
    return "\n".join(out)


# --- 3.3 which act ---------------------------------------------------------------------------------------------------------

def _stage_ok(row: Dict[str, Any], stage: str) -> bool:
    stages = row.get("stage")
    return stage in (stages if isinstance(stages, list) else [stages])


def choose(blueprint: Dict[str, Any], posture: Dict[str, Any], case: str) -> Dict[str, Any]:
    """{"source", "rows_matched" [row index], "acts" [{name, article, why}], "act" (the one, or None)}."""
    act = (blueprint or {}).get("act") or {}
    if act.get("named") and act.get("name"):
        acts = [{"name": str(act["name"]), "article": "", "why": ""}]
        out = {"source": SOURCE_NAMED, "rows_matched": [], "acts": acts, "act": acts[0]}
    else:
        family = str((posture or {}).get("family") or (posture or {}).get("rito") or "")
        family = "penale" if family.startswith("penale") else family
        from . import request_blueprint        # 79.19.40.38 (part 3c): the title's stage when there is one
        role, stage = str((posture or {}).get("role") or ""), request_blueprint.title_stage(blueprint, posture)
        stated = [s.lower() for s in _stated_sentences(case)]
        matched: List[int] = []
        acts: List[Dict[str, str]] = []
        for i, row in enumerate(table().get("rows") or []):
            if row.get("rito") != family or row.get("role") != role or not _stage_ok(row, stage):
                continue
            when = [str(x).lower() for x in row.get("when_any") or []]
            if when and not any(w in s for w in when for s in stated):
                continue
            matched.append(i)
            for a in row.get("acts") or []:
                if all(a.get("name") != x["name"] for x in acts):
                    acts.append({"name": str(a.get("name") or ""), "article": str(a.get("article") or ""),
                                 "why": str(a.get("why") or "")})
        one = acts[0] if len(acts) == 1 else None
        out = {"source": SOURCE_TABLE if one else SOURCE_ASKED, "rows_matched": matched, "acts": acts, "act": one}
    _vlog("act_choice", {"source": out["source"], "rows_matched": out["rows_matched"],
                         "acts": [a["name"] for a in out["acts"]]})
    return out


# --- 3.5 the premise and the answer ----------------------------------------------------------------------------------------

def premise(b: Dict[str, Any], blueprint: Optional[Dict[str, Any]] = None) -> str:
    """A few lines, by rule: the line chosen and its basis (its facts and norms); the subordinate lines; with also
    [istituti], the institutes in short (the analysis' records)."""
    lines = [f"**{PREMISE_HEAD}**"]
    lead = b.get("linea")
    if lead:
        lines.append(PREMISE_LINE.format(tesi=lead["tesi"], norma=lead["norma"]) if lead.get("tesi")
                     else PREMISE_LINE_BARE.format(norma=lead["norma"]))
        norms = [g["norma"] for g in b.get("motivi") or []]
        if lead.get("fatti"):
            lines.append(PREMISE_BASIS.format(fatti=", ".join(lead["fatti"]), norme=", ".join(norms)))
    else:
        lines.append(PREMISE_NO_LINE)
    if b.get("subordinata"):
        lines.append(PREMISE_SUBORDINATE.format(norme=", ".join(x["norma"] for x in b["subordinata"])))
    if "istituti" in ((blueprint or {}).get("also") or []) and b.get("istituti"):
        lines.append(PREMISE_ISTITUTI.format(istituti=", ".join(b["istituti"][:12])))
    return "\n".join(lines)


def act_line(choice: Dict[str, Any]) -> str:
    """The answer's top line: which act and why (the table's row), or as the request named it."""
    act = choice.get("act") or {}
    if not act:
        return ""
    if choice.get("source") == SOURCE_TABLE:
        return ACT_FROM_TABLE.format(name=act["name"], article=act.get("article") or "-", why=act.get("why") or "")
    return ACT_FROM_REQUEST.format(name=act["name"])


def ask_text(choice: Dict[str, Any]) -> str:
    """No act written: the candidates with their why and one question, or the question alone."""
    acts = choice.get("acts") or []
    if len(acts) >= 2:
        return "\n".join([ASK_SEVERAL] + [CANDIDATE_LINE.format(name=a["name"], article=a.get("article") or "-",
                                                                why=a.get("why") or "") for a in acts])
    return ASK_NONE


def compose(prep: Dict[str, Any], body: str = "", line: str = "") -> str:
    """The answer: the act chosen (and why), the premise, then the act (body) -- or, with no act, the premise and the
    question; line: a closing line (NO_TEMPLATE_LINE)."""
    choice = prep.get("choice") or {}
    if not choice.get("act"):
        return "\n\n".join(x for x in (prep.get("premise") or "", ask_text(choice)) if x)
    return "\n\n".join(x for x in (act_line(choice), prep.get("premise") or "", (body or "").strip(), line) if x)


# --- 3.4 the act as text ----------------------------------------------------------------------------------------------------

def _default_call(messages: List[Any], max_tokens: int) -> str:
    from . import opinion_writer
    return opinion_writer._default_call(messages, max_tokens)


def _given_norms(b: Dict[str, Any]) -> List[str]:
    return list(dict.fromkeys([g["norma"] for g in b.get("motivi") or []] + [r["norma"] for r in b.get("richieste")
                                                                             or []] + list(b.get("istituti") or [])))


def write_act(b: Dict[str, Any], act: str, call: Optional[Callable[[List[Any], int], str]] = None,
              only: Optional[Sequence[str]] = None, material: Optional[Dict[str, Any]] = None,
              split_tokens: Optional[int] = None) -> Dict[str, Any]:
    """{"text", "sections" [ids], "calls", "split", "tokens_in", "tokens_out", "checks"}: the act from the brief, on
    data/act_skeleton.json's sections (only: those ids alone -- step 4's grounds), one call for the whole act when its
    prompt is within SPLIT_TOKENS, else one call per section; then the opinion's checks on the text."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import opinion_writer
    sk = skeleton()
    sections = [s for s in sk.get("sections") or [] if not only or s.get("id") in set(only)]
    limit = opinion_writer.max_tokens()
    cap = int(split_tokens if split_tokens is not None else SPLIT_TOKENS)
    human = brief_text(b)
    whole_system = ACT_SYSTEM.format(act=act, sections="\n".join(f"## {s['title']}" for s in sections))
    section_jobs = [(SECTION_SYSTEM.format(act=act, title=s["title"], holds=s.get("holds") or ""),
                     brief_text(b, list(s.get("from") or []) + ["atto"]) if s.get("from") else brief_text(b, ["atto"]))
                    for s in sections]
    split = _tokens(whole_system) + _tokens(human) > cap and len(sections) > 1
    cut = False
    t_in, t_out, calls = 0, 0, 0

    def run(system: str, msg: str) -> Tuple[str, bool]:
        nonlocal t_in, t_out, calls
        opinion_writer.reply_reset()
        calls += 1
        try:
            raw = str((call or _default_call)([SystemMessage(content=system), HumanMessage(content=msg)], limit) or "")
        except Exception as exc:        # noqa: BLE001 -- a section not written stays out (logged)
            logger.warning("act_drafting: a writer call failed: %s", exc)
            raw = ""
        seen = opinion_writer.reply_seen()
        t_in += int(seen.get("tokens_in") or 0) or _tokens(system) + _tokens(msg)
        t_out += int(seen.get("tokens_out") or 0) or _tokens(raw)
        return raw, seen.get("finish_reason") == opinion_writer.CUT_FINISH

    texts: List[str] = []
    if not split:
        raw, was_cut = run(whole_system, human)
        if was_cut and len(sections) > 1:
            # the whole act did not fit the writer's reply cap (WRITER_MAX_TOKENS, never raised here): one call per
            # section instead
            cut = split = True
        else:
            texts.append((opinion_writer.cut_closed(raw, opinion_writer.reply_seen())[0] if was_cut else raw).strip())
    if split:
        for system, msg in section_jobs:
            raw, was_cut = run(system, msg)
            if was_cut:
                raw = opinion_writer.close_cut(raw)[0]
            texts.append(raw.strip())
    raw_text = "\n\n".join(t for t in texts if t)
    mat = material or {}
    case = str(mat.get("case") or "")
    estremi = [e for g in b.get("motivi") or [] for e in g.get("pronunce") or []]
    known = case + "\n" + human
    text, log = (opinion_writer.checks(raw_text, _given_norms(b), "", mat.get("verified"), known=known,
                                       dated=f"{case}\n{mat.get('rendered') or ''}", rulings=estremi,
                                       caselaw=opinion_writer.caselaw_on())
                 if raw_text.strip() else ("", opinion_writer.empty_log()))
    out = {"text": text, "sections": [s["id"] for s in sections], "calls": calls, "split": split, "cut": cut,
           "tokens_in": t_in, "tokens_out": t_out,
           "checks": {k: v for k, v in log.items() if v and k in ("articles_removed", "rulings_stripped",
                                                                   "rulings_ungrounded", "caselaw_removed",
                                                                   "unbounded_removed", "date_removed")}}
    _vlog("act_text", {**{k: out[k] for k in ("sections", "calls", "split", "cut", "tokens_in", "tokens_out")},
                       "chars": len(text), "removed": {k: len(v) for k, v in out["checks"].items()}})
    return out


def grounds_heading_in(sections: Sequence[Dict[str, Any]]) -> bool:
    """Step 4.5: a catalogue template has a place for the grounds -- one of its sections' headings matches the
    skeleton's «grounds_headings»."""
    pats = [re.compile(p, re.IGNORECASE) for p in skeleton().get("grounds_headings") or []]
    return any(p.search(str(s.get("heading") or "")) for s in sections or [] for p in pats)


# --- the analysis' end: what the API needs for steps 3 and 4 ---------------------------------------------------------

def prepared(state: Dict[str, Any], seconds: float = 0.0) -> Dict[str, Any]:
    """single_shot's end for the «atto» form: {"kind": "act", "state", "blueprint", "brief", "choice", "premise",
    "material" (in memory only: never saved), "answer" (the premise and the question when no act is chosen, else "")}."""
    material = state.pop("act_material", None) or {}
    from . import request_blueprint            # 79.19.40.38 (part 3c): blueprint and posture on the title's stage
    request_blueprint.sync_stage(state)
    bp = dict((state.get("intake") or {}).get("blueprint") or {})
    b = brief(state, material)
    choice = choose(bp, state.get("posture") or {}, str(material.get("case") or ""))
    if choice.get("act"):
        b["atto"] = choice["act"]["name"]
    prep = {"kind": "act", "state": state, "blueprint": bp, "brief": b, "choice": choice,
            "premise": premise(b, bp), "material": material, "seconds": round(seconds, 1)}
    prep["answer"] = "" if choice.get("act") else compose(prep)
    return prep


# --- step 4: the act on a catalogue template ----------------------------------------------------------------------------
# document_generation.py is not reworked: what it is given changes. The selection reads the act's name alone (with the
# rito's word when the name does not carry it), never the narrated message; the generator reads the brief (its facts
# and its grounds) in place of the raw message; the brief is kept with the conversation (the assistant message's
# «act_pending»), so the variants answer generates from it without a second analysis.
VARIANTS_HEAD = "Nel catalogo ci sono più modelli per «{act}»; dimmi quale preferisci (il numero o il nome):"
VARIANT_LINE = "{n}. {label}"
RITO_WORDS = {"penale": "penale", "civile": "civile", "amministrativo": "amministrativo", "lavoro": "lavoro",
              "tributario": "tributario"}
USED_TEMPLATE, USED_SKELETON, USED_VARIANTS = "template", "skeleton", "variants"
GROUNDS_IN, GROUNDS_APPENDED = "in_template", "appended"


def template_query(b: Dict[str, Any]) -> str:
    """4.1: the selection's query -- the act's name only, plus the rito's word when the name does not carry it."""
    name = " ".join(str(b.get("atto") or "").split())
    family = str(b.get("famiglia") or b.get("rito") or "")
    word = next((w for k, w in RITO_WORDS.items() if family.startswith(k)), "")
    return f"{name} {word}" if word and word not in name.lower() else name


def _candidates(result: Any) -> List[Dict[str, Any]]:
    if isinstance(result, str):
        return [] if result in ("", "unknown") else [{"key": result, "label": result, "score": None}]
    return [dict(r) for r in result or [] if isinstance(r, dict) and r.get("key")]


def variants_text(act: str, candidates: Sequence[Dict[str, Any]]) -> str:
    """The variants question with the variants listed (numbered): the list reaches the user in the answer's text
    itself, and so in the history, the logs and any replay -- not only in the response's generation_candidates."""
    return "\n".join([VARIANTS_HEAD.format(act=act)] + [
        VARIANT_LINE.format(n=i, label=(c.get("label") or c["key"]) + (f" — {c['sublabel']}" if c.get("sublabel")
                                                                       else ""))
        for i, c in enumerate(candidates, 1)])


def _sections_of(catalog: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    return list(((catalog or {}).get(key) or {}).get("sections") or [])


def _generated(b: Dict[str, Any], key: str, generate: Callable[[str, str], Dict[str, Any]],
               catalog: Dict[str, Any], grounds_text: str) -> Tuple[Dict[str, Any], str]:
    """The template's document from the brief, the grounds appended under their own heading when the template has
    no place for them (4.5). (gen, grounds) -- grounds GROUNDS_IN / GROUNDS_APPENDED."""
    gen = dict(generate(brief_text(b), key) or {})
    draft = str(gen.get("draft") or "")
    if grounds_heading_in(_sections_of(catalog, key)) or not grounds_text.strip():
        return {**gen, "draft": draft}, GROUNDS_IN
    return {**gen, "draft": f"{draft.rstrip()}\n\n## {GROUNDS_HEADING}\n\n{grounds_text.strip()}"}, GROUNDS_APPENDED


def _grounds_text(b: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]],
                  material: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    grounds = write_act(b, b.get("atto") or "", call, only=[skeleton().get("grounds") or "diritto"],
                        material=material)
    text = re.sub(r"^\s*##\s*[^\n]*\n", "", grounds["text"] or "", count=1)     # its own heading is ours
    return text.strip(), grounds


def on_template(prep: Dict[str, Any], classify: Callable[[str], Any], generate: Callable[[str, str], Dict[str, Any]],
                catalog: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None,
                floor: Optional[float] = None) -> Dict[str, Any]:
    """Step 4 for an act chosen (prep["choice"]["act"]): {"used", "body", "line", "draft", "doc_type", "case_details",
    "sources", "candidates", "pending" (the variants: what the next turn needs), "tokens" (the text act's, when one was
    written)}. classify(query) -> the catalogue's candidates (document_generation.classify_system_template); generate
    (message, key) -> {"draft", "case_details", "sources", "doc_type"} (the API's _run_generation_sync)."""
    b = prep["brief"]
    material = prep.get("material") or {}
    query = template_query(b)
    try:
        cands = _candidates(classify(query))
    except Exception as exc:            # noqa: BLE001 -- no catalogue: the act on the skeleton
        logger.warning("act_drafting: the template selection failed: %s", exc)
        cands = []
    if floor is None:
        try:
            from .template_selection import FLOOR as floor
        except Exception:               # noqa: BLE001
            floor = None
    best = cands[0].get("score") if cands else None
    out: Dict[str, Any] = {"used": "", "body": "", "line": "", "draft": "", "doc_type": "", "case_details": {},
                           "sources": [], "candidates": cands if len(cands) >= 2 else [], "pending": None,
                           "tokens": None}
    grounds = ""
    if not cands:                                                       # 4.4 below the floor
        act = write_act(b, b.get("atto") or "", call, material=material)
        out.update(used=USED_SKELETON, body=act["text"], draft=act["text"], line=NO_TEMPLATE_LINE,
                   tokens={k: act[k] for k in ("calls", "split", "tokens_in", "tokens_out")})
        grounds = GROUNDS_IN
    elif len(cands) == 1:                                               # 4.2 above the floor, one template
        key = cands[0]["key"]
        gtext = ""
        if not grounds_heading_in(_sections_of(catalog, key)):
            gtext, g = _grounds_text(b, call, material)
            out["tokens"] = {k: g[k] for k in ("calls", "split", "tokens_in", "tokens_out")}
        gen, grounds = _generated(b, key, generate, catalog, gtext)
        out.update(used=USED_TEMPLATE, body=gen["draft"], draft=gen["draft"], doc_type=key,
                   case_details=gen.get("case_details") or {}, sources=gen.get("sources") or [])
    else:                                                               # the variants question, as today
        gtext = ""
        if any(not grounds_heading_in(_sections_of(catalog, c["key"])) for c in cands):
            gtext, g = _grounds_text(b, call, material)       # written now, while the analysis' material is in memory
            out["tokens"] = {k: g[k] for k in ("calls", "split", "tokens_in", "tokens_out")}
        out.update(used=USED_VARIANTS, body=variants_text(b.get("atto") or "", cands))
        out["pending"] = {"brief": b, "premise": prep.get("premise") or "", "choice": prep.get("choice") or {},
                          "candidates": [{k: c.get(k) for k in ("key", "label", "sublabel", "codice", "score")}
                                         for c in cands],
                          "grounds_text": gtext, "query": query}
    _vlog("act_template", {"query": query, "best": best, "floor": floor, "used": out["used"],
                           "candidates": [c["key"] for c in cands], "grounds": grounds or None})
    return out


def picked(pending: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
    """The variants answer: a candidate picked by its number («2», «il secondo»?) or its label in the message; None
    when the message picks none (another request)."""
    cands = (pending or {}).get("candidates") or []
    low = " ".join((message or "").lower().split())
    if not cands or not low:
        return None
    m = re.fullmatch(r"\W*(?:il\s+|la\s+|numero\s+|n\.?\s*)?(\d{1,2})\W*", low)
    if m and 1 <= int(m.group(1)) <= len(cands):
        return cands[int(m.group(1)) - 1]
    hits = [c for c in cands if str(c.get("label") or "").strip() and str(c["label"]).lower() in low]
    hits = hits or [c for c in cands if str(c.get("key") or "").lower() in low]
    return hits[0] if len(hits) == 1 else None


def from_pending(pending: Dict[str, Any], key: str, generate: Callable[[str, str], Dict[str, Any]],
                 catalog: Dict[str, Any]) -> Dict[str, Any]:
    """4.3: the variants answer -- the template picked, generated from the kept brief; no analysis runs again."""
    b = pending["brief"]
    gen, grounds = _generated(b, key, generate, catalog, str(pending.get("grounds_text") or ""))
    _vlog("act_template", {"query": pending.get("query") or template_query(b), "best": None, "floor": None,
                           "used": USED_TEMPLATE, "candidates": [key], "grounds": grounds, "turn": "variants"})
    return {"used": USED_TEMPLATE, "body": gen["draft"], "line": "", "draft": gen["draft"], "doc_type": key,
            "case_details": gen.get("case_details") or {}, "sources": gen.get("sources") or [], "candidates": [],
            "pending": None, "tokens": None}
