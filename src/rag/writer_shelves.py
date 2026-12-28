"""79.19.40.68 (E, WRITER_SHELVES, default off): two shelves instead of three tiers.

With the switch on and a plan (WRITER_PLAN: writer_plan.build gave outcomes), the writer's material is two shelves in
place of «Linee / Confermati / Possibili» (opinion_writer.tier_of; the message's groups, human_message):

  Apply («DA APPLICARE», SHELF_APPLY) -- the lead article of every outcome of the plan, those the message holds a text
    of: whole text, as today; the status line with the fit's verdict (fit_not_veto.status_suffix); the plan its
    passage when WRITER_FIT_PASSAGE puts one there (the two switches independent).
  Reference («DI CONSULTAZIONE», SHELF_REFERENCE) -- every other article with a text in the message: heading, status
    line with the fit's verdict, text. With WRITER_REFERENCE_CHARS = N > 0 a reference text longer than N is cut at
    the last sentence end or comma within N and ends «[testo ridotto]» (REDUCED); the article's fit passage («sì» or
    «dipende», passage_of) printed whole before the cut text (REF_PASSAGE). Apply texts are never cut by it. The
    context trimming after it is unchanged.

The duty to address articles (fit_feed.must_address's list, its block, duty and repair; opinion_writer.cover_labels'
list) holds the Apply shelf only. TIERS_RULE is replaced by APPLY_RULE and REFERENCE_RULE (two paragraphs), in both
system builds; a system text without it (the institutes form) gets them at its end. Traced: each text's «tier» is its
shelf (the article trace's «given» what), «shelf_cut» when the cap shortened it. Logged «writer_shelves».

No plan, or no outcome lead among the texts: the three tiers as today, logged. Off: nothing read.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "WRITER_SHELVES"
CHARS_SETTING, CHARS_DEFAULT = "WRITER_REFERENCE_CHARS", 0
KEY = "writer_shelves"                  # state: the answer's shelves record
SHELF_APPLY, SHELF_REFERENCE = "Applicare", "Consultazione"
SHELVES = (SHELF_APPLY, SHELF_REFERENCE)
HEADINGS = {SHELF_APPLY: "DA APPLICARE", SHELF_REFERENCE: "DI CONSULTAZIONE"}                     # «bozza»
REDUCED = " [testo ridotto]"                                                                      # «bozza»
REF_PASSAGE = "passaggio indicato: «{passage}»"                                                    # «bozza»
APPLY_RULE = (                                                                                    # «bozza»
    "DA APPLICARE. Questi sono gli articoli scelti dal piano. Trattali tutti nel ragionamento giuridico, nell'ordine "
    "del piano. Per ciascuno: riporta la regola nei suoi termini (numeri, termini, condizioni, eccezioni), applicala ai "
    "fatti indicati e di' che cosa ne segue per l'assistito. Leggi l'articolo intero: il passaggio indicato non lo "
    "sostituisce. Non forzare un articolo: se le sue condizioni non sono soddisfatte dai fatti, dillo e spiega quale "
    "condizione manca.")
REFERENCE_RULE = (                                                                                # «bozza»
    "DI CONSULTAZIONE. Questi articoli sono a disposizione, non sono da trattare. Usane uno solo quando serve davvero "
    "al ragionamento: quando limita, estende o chiarisce la regola applicata, oppure fornisce il rimedio, la pena o il "
    "termine. Non elencarli, non commentarli uno per uno e non citarli solo perché sono presenti. Accanto a ciascuno "
    "trovi un giudizio di applicabilità dato da un controllo precedente: è un'indicazione, non una decisione; un "
    "articolo con giudizio «no» può comunque essere quello giusto.")
RULES = APPLY_RULE + "\n\n" + REFERENCE_RULE
WHY_NO_PLAN = "nessun piano"                                                                      # «bozza» (log)
WHY_NO_LEAD = "nessun articolo di un esito tra i testi"                                           # «bozza» (log)
_BOUNDARY = re.compile(r"[.;:!?](?=\s|$)|,(?=\s)")
_NUMBERED = re.compile(r"(?:^|\s)\d+(?:-[a-z]+)?$")


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def reference_chars() -> int:
    """WRITER_REFERENCE_CHARS (default 0: no cap)."""
    raw = os.getenv(CHARS_SETTING)
    if raw is None or not str(raw).strip():
        return CHARS_DEFAULT
    try:
        v = int(str(raw).strip())
    except ValueError:
        logger.warning("writer_shelves: %s=%r is not an integer: %s", CHARS_SETTING, raw, CHARS_DEFAULT)
        return CHARS_DEFAULT
    return v if v > 0 else CHARS_DEFAULT


def _key(label: Any):
    from .opinion_writer import _key as key_
    return key_(str(label or ""))


def apply_labels(plan: Optional[Dict[str, Any]]) -> List[str]:
    """The plan's outcome leads, in the plan's order; 79.19.40.72 (2, PLAN_QUESTIONS): then its question entries'
    articles."""
    from . import plan_questions
    out = [str(o["lead"]) for o in (plan or {}).get("outcomes") or [] if isinstance(o, dict) and o.get("lead")]
    return out + [x for x in plan_questions.apply_labels(plan) if x not in out]


def passage_of(state: Dict[str, Any], label: str) -> str:
    """The fit's passage on the article -- a «sì» or «dipende» judgment's (the late ones too), the first verified one
    else the first; "" none."""
    fit = (state or {}).get("applicability") if isinstance((state or {}).get("applicability"), dict) else {}
    from .fit_passage import LATE_KEY
    best = None
    try:
        k = _key(label)
    except Exception:           # noqa: BLE001
        return ""
    for j in list((fit or {}).get("judgments") or []) + list((fit or {}).get(LATE_KEY) or []):
        if not isinstance(j, dict) or str(j.get("fit") or "").strip().lower() not in ("si", "sì", "dipende"):
            continue
        if not " ".join(str(j.get("passage") or "").split()) or not j.get("article"):
            continue
        try:
            if _key(j["article"]) != k:
                continue
        except Exception:       # noqa: BLE001
            continue
        if best is None or (best.get("state") != "verified" and j.get("state") == "verified"):
            best = j
    return " ".join(str((best or {}).get("passage") or "").split())


def cut_text(text: str, n: int) -> str:
    """The text within n characters, cut after its last sentence end or comma there (none: after its last whole word,
    else at n), «[testo ridotto]» after it; the text itself when it fits."""
    if n <= 0 or len(text or "") <= n:
        return text
    head = text[:n]
    # a full stop after a bare number («1.», a paragraph's number) ends no sentence
    ends = [m.end() for m in _BOUNDARY.finditer(head)
            if not (m.group() == "." and _NUMBERED.search(head[:m.start()]))]
    spaces = [m.start() for m in re.finditer(r"\s", head)]
    at = ends[-1] if ends else (spaces[-1] if spaces else n)     # none: at the last word's end
    return head[:at].rstrip() + REDUCED


def shelve(texts: List[Dict[str, Any]], plan: Optional[Dict[str, Any]], state: Dict[str, Any]
           ) -> List[Dict[str, Any]]:
    """The texts on their shelves (tier SHELF_APPLY / SHELF_REFERENCE), the status lines with the fit's verdict, the
    reference texts cut at WRITER_REFERENCE_CHARS; the texts unchanged (three tiers) with no plan or no lead given."""
    if not enabled():
        return texts
    from . import fit_not_veto
    leads = apply_labels(plan)
    try:
        lead_keys = {_key(x) for x in leads}
    except Exception:           # noqa: BLE001
        lead_keys = set()
    given = [t for t in texts if t.get("text")]
    applied = [t for t in given if _key(t["label"]) in lead_keys]
    if not plan or not applied:
        rec = {"applied": False, "why": WHY_NO_PLAN if not plan else WHY_NO_LEAD, "leads": leads}
        state[KEY] = rec
        _log(rec)
        return texts
    n = reference_chars()
    out: List[Dict[str, Any]] = []
    for t in texts:
        if not t.get("text"):
            out.append(t)
            continue
        apply_ = _key(t["label"]) in lead_keys
        t = {**t, "tier": SHELF_APPLY if apply_ else SHELF_REFERENCE,
             "status": fit_not_veto.status_suffix(state, t["label"], str(t.get("status") or ""))}
        if not apply_ and n > 0 and len(t["text"]) > n:
            cut = cut_text(t["text"], n)
            passage = passage_of(state, t["label"])
            t.update(text=cut, chars=len(cut), cut=True, shelf_cut=True, shelf_chars_before=len(t["text"]))
            if passage:
                t["ref_passage"] = passage
        out.append(t)
    # Apply in the plan's order, before the reference shelf (each shelf's own order otherwise kept)
    order = {k: i for i, k in enumerate(_key(x) for x in leads)}
    apply_texts = sorted([t for t in out if t.get("tier") == SHELF_APPLY], key=lambda t: order.get(_key(t["label"]), 0))
    it = iter(apply_texts)
    out = [next(it) if t.get("tier") == SHELF_APPLY else t for t in out]
    rec = record(out, leads)
    state[KEY] = rec
    _log(rec)
    return out


def record(texts: Sequence[Dict[str, Any]], leads: Sequence[str]) -> Dict[str, Any]:
    shelves: Dict[str, Dict[str, Any]] = {}
    for shelf in SHELVES:
        ts = [t for t in texts if t.get("text") and t.get("tier") == shelf]
        shelves[shelf] = {"articles": [t["label"] for t in ts], "chars": sum(len(t["text"]) for t in ts),
                          "cut": [t["label"] for t in ts if t.get("shelf_cut")],
                          "cut_chars": sum(int(t.get("shelf_chars_before") or 0) - len(t["text"])
                                           for t in ts if t.get("shelf_cut"))}
    return {"applied": True, "leads": list(leads), "reference_chars": reference_chars(), "shelves": shelves}


def active(texts: Sequence[Dict[str, Any]]) -> bool:
    return any(t.get("tier") in SHELVES for t in texts or [])


def apply_given(texts: Sequence[Dict[str, Any]]) -> List[str]:
    return [t["label"] for t in texts if t.get("text") and t.get("tier") == SHELF_APPLY]


def system(text: str, texts: Sequence[Dict[str, Any]]) -> str:
    """The system text with the shelves' rules in place of TIERS_RULE (at its end when it has none) -- the shelves on."""
    if not active(texts):
        return text
    from .opinion_writer import TIERS_RULE
    if TIERS_RULE in text:
        return text.replace(TIERS_RULE, RULES, 1)
    return text + "\n\n" + RULES


def _log(rec: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog("writer_shelves", rec)
    except Exception:           # noqa: BLE001
        logger.debug("writer_shelves: not logged", exc_info=True)
