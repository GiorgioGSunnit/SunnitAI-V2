"""79.19.40.56 (REMEDY_BY_STAGE, default off): the opinion argues the remedy the stage of the proceedings gives.

A note fixes what the case is; data/act_choice.json (ACT_CHOOSE_BY_STAGE, .52) gives what to do now. On an opinion only
(not an act request, not the institutes form), after the line step and before the writer, code -- never the model --
picks the remedy: the area, the client's side and the stage read exactly as ACT_CHOOSE_BY_STAGE reads them
(act_choice.by_stage, with this switch's three stages: act_choice.stage_reading), the first matching row wins, and its
«remedy» {label, articles} is the remedy. No row, or the side or the stage not established: nothing happens, logged why.

(1) Handed to the writer (prepare, hand): the row's articles are read as a note's «fetch» articles are (their
fetch_form label in the writer's material, opinion_writer.material «remedy», never left out by the total) and reach
the writer as citable material; the writer's message gets one block (BLOCK). An article the corpus does not hold: the
label is kept and used without it, logged in «articles_not_in_corpus» -- never an error.
(2) Checked after writing (section_check): a heading matching HEADINGS whose section names one of the row's articles the
corpus holds (with none held: every word of the label).
(3) Failing: the remedy joins the single shared rewrite of WRITER_MUST_USE / WRITER_LINE_HOLDS (must_use.apply: one
call, REMEDY_ADD after their instruction); alone, it runs the rewrite by itself (REMEDY_SYSTEM) under the same guards
and the same time budget -- the result kept only if it passes this check, is no shorter than the section and drops no
article.
(4) The line step's lead and roles are never touched: everything here is read after them.

With a note (DISTINCTION_NOTES): an applied note's chosen branch lead, bound lead or note-level lead equal to one of the
row's articles -- the remedy is already the line: nothing handed, nothing checked. A note lead that is another article
of the same procedure code (c.p.a., c.p.c., c.p.p.) -- the note wins: the block names the note's article first and the
row's as the alternative, and the check accepts either.

Logged «remedy_by_stage» once per answer, uncut (log_once). Every printed line and instruction is a draft («bozza»,
docs/copy_review.md).
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "REMEDY_BY_STAGE"
EVENT = "remedy_by_stage"
KEY = "remedy_by_stage"
LOGGED = "_remedy_by_stage_logged"
WORK = "_remedy_by_stage_work"          # what the writer and the check use, never logged

# --- the writer's block («bozza») -------------------------------------------------------------------------------------
BLOCK = "Rimedio per lo stato del procedimento: {label}{articles}. Perché: {client} — {stage}."
BLOCK_NOTE = ("Rimedio per lo stato del procedimento: {note}; in alternativa: {label}{articles}. Perché: {client} — "
              "{stage}.")
BLOCK_ARTICLES = " ({articles})"
BLOCK_ARTICLE = "art. {article}"
BLOCK_STAGE = "{stage} («{sentence}»)"
REMEDY_STATUS = "rimedio per lo stato del procedimento"        # the article's status line in the writer's message

# --- the check's headings («bozza»): the brief's list, then the writer's own (79.19.40.56 report) ---------------------
HEADINGS = ("rimedio", "rimedi", "azione", "azioni esperibili", "cosa fare", "iniziative", "strategia processuale",
            "iniziativa", "impugnazione", "impugnazioni", "mezzi di tutela", "strumenti di tutela", "prossimi passi")
HEADING_RE = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(h) for h in sorted(HEADINGS, key=len, reverse=True))
                        + r")(?![\w])", re.IGNORECASE)
LABEL_STOP = {"alla", "alle", "agli", "allo", "dalla", "dalle", "dagli", "della", "delle", "degli", "dello", "dopo",
              "nella", "nelle", "negli", "nello", "sulla", "sulle", "sugli", "avverso", "contro", "nel", "per"}

# --- the rewrite («bozza») --------------------------------------------------------------------------------------------
REMEDY_SYSTEM = {
    "it": ("Ricevi una parte di un parere legale, il rimedio che lo stato del procedimento dà all'assistito (con gli "
           "articoli che lo prevedono e il loro testo) e i fatti del caso. Dopo la parte aggiungi una sezione con il "
           "titolo «Rimedio»: indica il rimedio, l'articolo che lo prevede e il fatto del caso che porta il "
           "procedimento a questo stato. Non cambiare nient'altro: la parte resta com'è, con le stesse frasi e gli "
           "stessi articoli. Non tagliare nulla. Cita ogni articolo con il suo numero e il suo codice. Rispondi solo "
           "con la parte seguita dalla nuova sezione, senza premesse."),
    "en": ("You receive part of a legal opinion, the remedy the stage of the proceedings gives the client (with the "
           "articles that provide for it and their text) and the case's facts. After the part add a section headed "
           "«Rimedio»: state the remedy, the article that provides for it and the fact of the case that puts the "
           "proceedings at this stage. Change nothing else: the part stays as it is, with the same sentences and the "
           "same articles. Cut nothing. Cite each article by its number and its code. Reply with the part followed by "
           "the new section only, with no preamble."),
}
REMEDY_ADD = {
    "it": ("Dopo la parte aggiungi inoltre una sezione con il titolo «Rimedio»: indica il rimedio dato sotto, "
           "l'articolo che lo prevede e il fatto del caso che porta il procedimento a questo stato; rispondi con la "
           "parte riscritta seguita da questa sezione."),
    "en": ("After the part also add a section headed «Rimedio»: state the remedy given below, the article that "
           "provides for it and the fact of the case that puts the proceedings at this stage; reply with the rewritten"
           " part followed by this section."),
}
REMEDY_HEAD = {"it": ("PARTE COME SCRITTA:", "RIMEDIO DA AGGIUNGERE (sezione «Rimedio»):", "FATTI DEL CASO:"),
               "en": ("THE PART AS WRITTEN:", "THE REMEDY TO ADD (section «Rimedio»):", "THE CASE'S FACTS:")}

# --- the log's reasons («bozza», log only) ----------------------------------------------------------------------------
WHY_FORM = "modulo degli istituti: nessun rimedio"
WHY_NO_REMEDY = "la riga non ha un rimedio"
WHY_NOTE_SAME = "il rimedio è già la linea della nota: nulla da aggiungere"
WHY_STILL = "riscrittura scartata: nessuna sezione sul rimedio"
NOTE_AS_LINE = "linea"
NOTE_AS_FIRST = "prima, la riga in alternativa"
NOT_IN_CORPUS = "il corpus non ha l'articolo: usata l'etichetta"
OTHER_MUST_USE = "writer_must_use"
OTHER_LINE_HOLDS = "writer_line_holds"
KEPT_REWRITE = "rewrite"
KEPT_ORIGINAL = "original"


def enabled() -> bool:
    from .feature_flags import enabled as _enabled
    return _enabled(FLAG, False)


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("remedy_by_stage: %s not logged", event, exc_info=True)


# --- the row ----------------------------------------------------------------------------------------------------------

def new_record() -> Dict[str, Any]:
    return {"ran": False, "why_not": "", "area": "", "client": "", "stage": "", "how_stage_found": "", "sentence": "",
            "row_id": None, "label": "", "articles": [], "articles_not_in_corpus": [], "note_remedy": None,
            "handed": False, "section_found_before": None, "rewritten": False, "shared_with": [],
            "section_found_after": None, "kept": None, "seconds": 0.0}


def _law(label: Any) -> str:
    from . import distinction_notes as dn
    return dn.law_key(dn.split_label(label)[1])


def procedure_codes() -> set:
    """The law keys of the three procedure codes (distinction_notes.law_key of «c.p.a.», «c.p.c.», «c.p.p.»)."""
    return {_law(f"1 {c}") for c in ("c.p.a.", "c.p.c.", "c.p.p.")}


def note_leads(state: Dict[str, Any]) -> List[str]:
    """An applied note's chosen branch lead, bound leads and note-level leads (DISTINCTION_NOTES on), each once --
    [] with no note applied."""
    from . import distinction_notes as dn
    got = (state or {}).get("distinction_notes")
    if not dn.enabled() or not isinstance(got, dict):
        return []
    out: List[str] = []
    br = state.get(dn.BRANCHES_KEY) if isinstance(state.get(dn.BRANCHES_KEY), dict) else {}
    out += [str(x) for x in br.get("lead") or []]
    out += [str(x.get("lead")) for x in (br.get("bound") or {}).get("leads") or [] if isinstance(x, dict)]
    out += [str(x) for x in got.get("bound") or []]
    by_id = {str(n.get("id")): n for n in dn.notes()}
    # 79.19.40.63 (part 2, NOTE_AUTHORITY): a note's own «lead» only at fix or bound (dn.leading_notes; off: every one)
    out += dn.lead_labels(dn.leading_notes(state, [by_id[i] for i in got.get("applied") or [] if i in by_id]))
    out += [str(x) for x in got.get("lead") or []]
    seen: set = set()
    kept: List[str] = []
    for x in out:
        if dn.norm(x) and dn.identity(x) not in seen:
            seen.add(dn.identity(x))
            kept.append(x)
    return kept


def note_remedy(state: Dict[str, Any], articles: Sequence[str]) -> Optional[Dict[str, Any]]:
    """{lead, as}: a note lead equal to one of the row's articles (as NOTE_AS_LINE); else the first that is another
    article of a procedure code one of the row's articles is in (as NOTE_AS_FIRST, the row's as «alternative»); None."""
    from . import distinction_notes as dn
    leads = note_leads(state)
    own = {dn.identity(a) for a in articles}
    same = next((x for x in leads if dn.identity(x) in own), None)
    if same is not None:
        return {"lead": same, "as": NOTE_AS_LINE}
    codes = {_law(a) for a in articles} & procedure_codes()
    other = next((x for x in leads if _law(x) in codes), None)
    if other is not None:
        return {"lead": other, "as": NOTE_AS_FIRST, "alternative": list(articles)}
    return None


def compute(state: Dict[str, Any], bp: Dict[str, Any], posture: Dict[str, Any], case: str) -> Dict[str, Any]:
    """The record up to the hand-over: the row (act_choice.by_stage), its remedy, the note's lead -- the state read
    only. «_writer» (the labels to hand) and «_client_label», «_stage_label» are kept for hand()."""
    from . import act_choice
    from . import distinction_notes as dn
    got = act_choice.by_stage(state or {}, bp or {}, posture or {}, case or "")
    rec = new_record()
    rec.update(area=got.get("area") or "", client=got.get("client") or "", stage=got.get("stage") or "",
               how_stage_found=got.get("how_stage_found") or "", sentence=got.get("sentence") or "",
               row_id=got.get("row_id"))
    if not got.get("row_id"):
        rec["why_not"] = got.get("why") or act_choice.NO_ROW
        return rec
    rows = [r for r in act_choice.table().get("rows") or [] if isinstance(r, dict)]
    row = next((r for r in rows if r.get("id") == got["row_id"]), {})
    remedy = row.get("remedy") if isinstance(row.get("remedy"), dict) else {}
    label = str(remedy.get("label") or "").strip()
    articles = [str(x) for x in remedy.get("articles") or [] if str(x).strip()]
    rec.update(label=label, articles=articles)
    if not label:
        rec["why_not"] = WHY_NO_REMEDY
        return rec
    rec["ran"] = True
    note = note_remedy(state or {}, articles)
    rec["note_remedy"] = note
    if note and note["as"] == NOTE_AS_LINE:
        rec["why_not"] = WHY_NOTE_SAME
        return rec
    wanted = ([note["lead"]] if note else []) + articles
    rec["_writer"] = [dn.fetch_form(x) for x in wanted]
    rec["_client_label"] = got.get("client_label") or rec["client"]
    rec["_stage_label"] = got.get("stage_label") or rec["stage"]
    return rec


def prepare(state: Dict[str, Any], case: str) -> Optional[Dict[str, Any]]:
    """On the opinion's path, before the writer (switch on): the record in state[KEY], the writer's labels in
    state[WORK]. None with the switch off."""
    if not enabled() or not isinstance(state, dict):
        return None
    t0 = time.time()
    state.pop(LOGGED, None)
    state.pop(WORK, None)
    from .opinion_writer import istituti_form
    if istituti_form(state):
        rec = {**new_record(), "why_not": WHY_FORM}
    else:
        rec = compute(state, ((state.get("intake") or {}).get("blueprint") or {}), state.get("posture") or {}, case)
    work = {k[1:]: rec.pop(k) for k in [k for k in rec if k.startswith("_")]}
    rec["seconds"] = round(time.time() - t0, 2)
    state[KEY] = rec
    if work.get("writer"):
        state[WORK] = work
    return rec


def writer_labels(state: Dict[str, Any]) -> List[str]:
    """The labels opinion_writer.material hands the writer ([] with the switch off or nothing to hand)."""
    if not enabled() or not isinstance(state, dict) or not isinstance(state.get(WORK), dict):
        return []
    return [str(x) for x in state[WORK].get("writer") or []]


def _articles_text(labels: Sequence[str]) -> str:
    return BLOCK_ARTICLES.format(articles=", ".join(BLOCK_ARTICLE.format(article=x) for x in labels)) if labels else ""


def hand(state: Dict[str, Any], texts: Sequence[Dict[str, Any]]) -> str:
    """The writer's block (BLOCK, BLOCK_NOTE): the articles the writer was given with a text (the corpus holds them)
    named, the others left out and logged; "" with nothing to hand. The check's articles kept in state[WORK]."""
    work = state.get(WORK) if enabled() and isinstance(state, dict) else None
    rec = state.get(KEY) if isinstance(state, dict) else None
    if not isinstance(work, dict) or not isinstance(rec, dict) or not work.get("writer"):
        return ""
    t0 = time.time()
    from . import distinction_notes as dn
    have = {dn.identity(t["label"]): str(t["label"]) for t in texts or [] if t.get("text") and t.get("label")}
    held = [have[dn.identity(x)] for x in rec["articles"] if dn.identity(x) in have]
    rec["articles_not_in_corpus"] = [x for x in rec["articles"] if dn.identity(x) not in have]
    note = rec.get("note_remedy") if isinstance(rec.get("note_remedy"), dict) else None
    note_held = have.get(dn.identity(note["lead"])) if note else None
    if note and not note_held:
        note["not_in_corpus"] = True
    if rec["articles_not_in_corpus"] or (note and not note_held):
        logger.info("remedy_by_stage: %s -- %s", NOT_IN_CORPUS,
                    ", ".join(rec["articles_not_in_corpus"] + ([note["lead"]] if note and not note_held else [])))
    sentence = " ".join(str(rec.get("sentence") or "").split())
    stage_label = str(work.get("stage_label") or rec["stage"])
    stage = BLOCK_STAGE.format(stage=stage_label, sentence=sentence) if sentence else stage_label
    client = str(work.get("client_label") or rec["client"])
    if note_held:
        text = BLOCK_NOTE.format(note=BLOCK_ARTICLE.format(article=note_held), label=rec["label"],
                                 articles=_articles_text(held), client=client, stage=stage)
    else:
        text = BLOCK.format(label=rec["label"], articles=_articles_text(held), client=client, stage=stage)
    work["accept"] = ([note_held] if note_held else []) + held
    work["block"] = text
    rec["handed"] = True
    rec["seconds"] = round(float(rec.get("seconds") or 0.0) + time.time() - t0, 2)
    return text


# --- the check --------------------------------------------------------------------------------------------------------

def label_words(label: str) -> List[str]:
    """The label's words the check looks for (stems: a word less its last letter), the short ones and LABEL_STOP out."""
    words = [w for w in re.findall(r"[a-zà-ÿ]+", (label or "").lower()) if len(w) >= 4 and w not in LABEL_STOP]
    return [w[:-1] for w in words]


def section_check(text: str, accept: Sequence[str], label: str) -> Dict[str, Any]:
    """{found, heading}: a heading matching HEADINGS whose section (to the next heading of its rank or above) names
    one of accept -- with accept empty, every word of the label."""
    from . import must_use
    from .opinion_writer import draft_headings
    lines = (text or "").split("\n")
    heads = draft_headings(lines)
    stems = label_words(label)
    for h in heads:
        if not HEADING_RE.search(str(h.get("title") or "")):
            continue
        end = next((x["at"] for x in heads if x["at"] > h["at"] and x["rank"] <= h["rank"]), len(lines))
        section = "\n".join(lines[h["at"]:end])
        if accept:
            ok = any(must_use.present(section, x) for x in accept)
        else:
            low = section.lower()
            ok = bool(stems) and all(s in low for s in stems)
        if ok:
            return {"found": True, "heading": str(h.get("title") or "")}
    return {"found": False, "heading": None}


def pending(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The record when a block was handed (the check runs); None otherwise."""
    if not enabled() or not isinstance(state, dict):
        return None
    rec, work = state.get(KEY), state.get(WORK)
    if isinstance(rec, dict) and rec.get("handed") and isinstance(work, dict) and work.get("block"):
        return rec
    return None


def check(state: Dict[str, Any], text: str) -> Dict[str, Any]:
    work = state.get(WORK) or {}
    rec = state.get(KEY) or {}
    return section_check(text, list(work.get("accept") or []), str(rec.get("label") or ""))


def _item(label: str, texts: Sequence[Dict[str, Any]]) -> str:
    from .must_use import _article_item
    return _article_item(label, texts)


def remedy_part(state: Dict[str, Any], texts: Sequence[Dict[str, Any]], lang: str = "it") -> str:
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    work = state.get(WORK) or {}
    items = [str(work.get("block") or "")] + [_item(x, texts) for x in work.get("accept") or []]
    return f"{REMEDY_HEAD[lang][1]}\n" + "\n".join(x for x in items if x)


def messages(state: Dict[str, Any], section: str, texts: Sequence[Dict[str, Any]], case: str,
             lang: str = "it") -> List[Any]:
    """The rewrite's [system, human] when the remedy is the only check failing."""
    from langchain_core.messages import HumanMessage, SystemMessage
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    part, _, facts = REMEDY_HEAD[lang]
    human = "\n\n".join([f"{part}\n{section.strip()}", remedy_part(state, texts, lang),
                         f"{facts}\n{(case or '').strip()}"])
    return [SystemMessage(content=REMEDY_SYSTEM[lang]), HumanMessage(content=human)]


def joined(state: Dict[str, Any], base: List[Any], texts: Sequence[Dict[str, Any]], lang: str = "it") -> List[Any]:
    """The shared rewrite's [system, human] with the remedy joined: REMEDY_ADD after the system's instruction, the
    remedy's part at the end of the human message."""
    from langchain_core.messages import HumanMessage, SystemMessage
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    system, human = str(base[0].content), str(base[1].content)
    return [SystemMessage(content=f"{system} {REMEDY_ADD[lang]}"),
            HumanMessage(content=f"{human}\n\n{remedy_part(state, texts, lang)}")]


def log_once(state: Dict[str, Any]) -> None:
    """«remedy_by_stage» once per answer (switch on, the record prepared), uncut."""
    if not enabled() or not isinstance(state, dict) or not isinstance(state.get(KEY), dict) or state.get(LOGGED):
        return
    state[LOGGED] = True
    _vlog(EVENT, dict(state[KEY]))
