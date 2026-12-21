"""79.19.40.50: the cards' own lines -- «applies_when» / «not_when» on the article pairs' cards (article_pairs.card: the
cards of one article merged, a card with no «applies_when» line none) -- read at two points. Each behind its own switch,
both default off.

1. CARD_RESCUE (rescue, after the old grader and the gates, before the fit): every article of the answer's retrieved
   material (state «retrieved», the records, round 1's graded) that has a card and was left out -- graded 0-1, held by
   the grade cap, held by a gate (gate_of, gate_demoted_by), held by the general part (general_part_out: a c.p. Libro I
   article the user does not name), a live grade-2 record (opinion_writer's grade2_withheld is decided at the writer,
   after the line: every grade-2 record may be held there), or a dropped record -- is checked against its card in one
   call. The order: the articles a pair links to a caller (article_pairs.callers: a stated charge, the first reading's
   hypothesis, a record graded 3) first, then the rest by fused rank; at most CARD_CHECK_MAX (12), the rest logged with
   their rank. Not checked: an article already in the material (a live record graded 3, a verified charge, a pair's
   record «coppia», one the user names), a repealed or misaligned one, one the fit removed before.
   The call, in the case's language: each article's «applies_when» and «not_when» lines, numbered; per article
   «riscontro» (the case's sentence copied, the line's number), «escluso» (the sentence meeting a «not_when» line) or
   «nessuno». The code decides: a quote counts only if found in the case's sentences (quote_found: the fit's plain
   words -- accents folded, punctuation out, lowercased -- every word of the quote, in order, in one sentence, at least
   QUOTE_MIN_WORDS or the whole sentence); not found: «nessuno». An «escluso» found: the article stays out.
   A verified «riscontro»: the article rejoins as a record of source «scheda», graded 3 (a dropped record revived, a
   missing one built from its row -- the rows, the reserve, else charge_fetch's reading, as article_pairs.bring_in), and
   from then on: fit_protected (a «no» never removes it), the general part's hold never (general_part_out's named
   keys), judged by the fit after the other grade-3 records (fit_order) inside FIT_MAX_VERDICTS, and at the line step a
   C candidate (place) -- or an R record when the fit's «no» is verified -- never removed; hold() puts it back if a
   later step drops it. A slow or failed call: no rescue, logged, never blocking (CARD_CHECK_TIMEOUT_S, 20 s, its own).
2. CARD_AT_FIT (card_block, applicability._norm_block): the fit's item of an article with a card carries the block
   «Scheda (bozza)» -- «Si applica quando:» / «Non si applica quando:» -- and the batch's message one line
   (AT_FIT_RULE); an article with no card: its item, and a batch with none its message, byte for byte as before.

Logged once per answer, uncut (log_once): «card_rescue» {checked [{article, why_out, rank}], beyond_cap, verified
[{article, line_no, sentence}], quote_not_found, escluso, nessuno, seconds} and «card_at_fit» {articles_with_card,
verdicts {article: fit}}. Every printed line and instruction a draft («bozza», docs/copy_review.md).
"""
from __future__ import annotations

import contextvars
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

CARD_RESCUE_FLAG = "CARD_RESCUE"
CARD_AT_FIT_FLAG = "CARD_AT_FIT"
CHECK_MAX_SETTING = "CARD_CHECK_MAX"
CHECK_MAX_DEFAULT = 12
TIMEOUT_SETTING = "CARD_CHECK_TIMEOUT_S"
TIMEOUT_DEFAULT = 20.0
RESCUE_EVENT = "card_rescue"
AT_FIT_EVENT = "card_at_fit"
STATE_KEY = "card_rescue"
SOURCE = "scheda"                           # the rescued record's «source»
RESCUE_GRADE = 3
CHECK_TOKENS = (120, 90)                    # the reply's budget: a base, and per article

RECORD_KEPT = "scheda dell'articolo: riscontro con la riga {line_no}"                                # «bozza»
RESCUED_ROAD = "scheda dell'articolo: riscontro nel caso"                                            # «bozza»

# why an article was left out (the «why_out» of the log)
WHY_GRADE = "voto {grade}"
WHY_CAP = "oltre il limite della graduazione"
WHY_GATE = "tagliato da {gate}"
WHY_DEMOTED = "retrocesso da {gate}"
WHY_GENERAL = "parte generale non nominata (general_part_out)"
WHY_GRADE2 = "grado 2: può essere trattenuto dallo scrittore (grade2_withheld)"
WHY_DROPPED = "scheda esclusa: {dropped}"

RIS = "riscontro"
ESC = "escluso"
NONE = "nessuno"

CHECK_SYSTEM = {                                                                                     # «bozza»
    "it": (
        "Ricevi le frasi di un caso, numerate, e per alcuni articoli le righe della loro scheda: «Si applica quando» "
        "e «Non si applica quando», numerate. Per ciascun articolo dai un solo esito:\n"
        "- «riscontro»: una frase del caso soddisfa chiaramente una riga «Si applica quando». Indica il numero della "
        "riga e copia quella frase del caso esattamente come è scritta, parola per parola, senza parafrasare: una "
        "sola frase.\n"
        "- «escluso»: una frase del caso soddisfa chiaramente una riga «Non si applica quando». Indica il numero della "
        "riga e copia quella frase esattamente come è scritta: una sola frase.\n"
        "- «nessuno»: nessuna frase del caso soddisfa chiaramente una riga.\n"
        "Se nessuna frase soddisfa chiaramente una riga, l'esito è «nessuno». Non dedurre fatti che il caso non dice.\n"
        "Rispondi solo con JSON: {\"esiti\": [{\"id\": \"A1\", \"esito\": \"riscontro\" | \"escluso\" | \"nessuno\", "
        "\"riga\": 1, \"frase\": \"…\"}]} -- un oggetto per ciascun articolo."),
    "en": (
        "You receive the numbered sentences of a case and, for some articles, the lines of their card: «Applies when» "
        "and «Does not apply when», numbered. For each article give one outcome only:\n"
        "- «riscontro»: a sentence of the case plainly meets an «Applies when» line. Give the line's number and copy "
        "that sentence of the case exactly as written, word for word, without paraphrasing: one sentence.\n"
        "- «escluso»: a sentence of the case plainly meets a «Does not apply when» line. Give the line's number and "
        "copy that sentence exactly as written: one sentence.\n"
        "- «nessuno»: no sentence of the case plainly meets a line.\n"
        "If no sentence plainly meets a line, the outcome is «nessuno». Do not infer facts the case does not state.\n"
        "Reply with JSON only: {\"esiti\": [{\"id\": \"A1\", \"esito\": \"riscontro\" | \"escluso\" | \"nessuno\", "
        "\"riga\": 1, \"frase\": \"…\"}]} -- one object for each article."),
}
CHECK_HEAD = {"it": ("Frasi del caso:", "Articoli da valutare, {n}: un oggetto per ciascuno degli identificativi {ids}.",
                     "Si applica quando:", "Non si applica quando:"),                                # «bozza»
              "en": ("Sentences of the case:", "Articles to assess, {n}: one object for each of the ids {ids}.",
                     "Applies when:", "Does not apply when:")}                                         # «bozza»

AT_FIT_TITLE = "Scheda (bozza)"                                                                      # «bozza»
AT_FIT_APPLIES = "Si applica quando:"                                                                # «bozza»
AT_FIT_NOT = "Non si applica quando:"                                                                # «bozza»
AT_FIT_RULE = ("Dove una frase del caso soddisfa una riga della scheda di un articolo, indica quale riga nella "     # «bozza»
               "spiegazione del giudizio.")


def _vlog(event: str, data: Any) -> None:
    try:
        from .verbose_logger import vlog
        vlog(event, data)
    except Exception:           # noqa: BLE001 -- logging never fails an answer
        logger.debug("card_checks: %s not logged", event, exc_info=True)


def rescue_on() -> bool:
    from .feature_flags import enabled
    return enabled(CARD_RESCUE_FLAG, False)


def at_fit_on() -> bool:
    from .feature_flags import enabled
    return enabled(CARD_AT_FIT_FLAG, False)


def check_max() -> int:
    raw = os.getenv(CHECK_MAX_SETTING)
    if raw is None or not str(raw).strip():
        return CHECK_MAX_DEFAULT
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        logger.warning("card_checks: %s=%r is not a number: %d", CHECK_MAX_SETTING, raw, CHECK_MAX_DEFAULT)
        return CHECK_MAX_DEFAULT


def timeout_s() -> float:
    raw = os.getenv(TIMEOUT_SETTING)
    if raw is None or not str(raw).strip():
        return TIMEOUT_DEFAULT
    try:
        v = float(str(raw).strip())
    except ValueError:
        logger.warning("card_checks: %s=%r is not a number: %s", TIMEOUT_SETTING, raw, TIMEOUT_DEFAULT)
        return TIMEOUT_DEFAULT
    return v if v > 0 else TIMEOUT_DEFAULT


def _data(data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from . import article_pairs
    return data if data is not None else article_pairs.loaded()


def _key(label: Any) -> Tuple[str, str]:
    from . import article_pairs
    return article_pairs.key(label)


# --- 2. the card at the fit -------------------------------------------------------------------------------------------

def card_block(article: Any, data: Optional[Dict[str, Any]] = None) -> str:
    """The fit item's block for an article with a card ("" with none, or the switch off)."""
    if not at_fit_on():
        return ""
    try:
        from . import article_pairs
        c = article_pairs.card(article, _data(data))
    except Exception:           # noqa: BLE001 -- the cards not read: the item as it was
        logger.debug("card_checks: the card of %s not read", article, exc_info=True)
        return ""
    if not c:
        return ""
    lines = [AT_FIT_TITLE, AT_FIT_APPLIES] + [f"- {x}" for x in c["applies_when"]]
    if c["not_when"]:
        lines += [AT_FIT_NOT] + [f"- {x}" for x in c["not_when"]]
    return "\n".join(lines)


def fit_rule(norms: Sequence[Dict[str, Any]], data: Optional[Dict[str, Any]] = None) -> str:
    """AT_FIT_RULE when some norm of the batch carries a card block, else ""."""
    if not at_fit_on():
        return ""
    return AT_FIT_RULE if any(card_block((n or {}).get("article"), data) for n in norms or []) else ""


# --- 1. the rescue: who is checked ------------------------------------------------------------------------------------

def _plain(text: Any) -> List[str]:
    from .applicability import _plain_words
    return _plain_words(text)


def quote_found(quote: Any, sentences: Sequence[str]) -> str:
    """The case's sentence the quote is taken from ("" when none): every word of the quote, in order and contiguous,
    in one sentence (the fit's plain words: accents folded, punctuation out, lowercased) -- at least QUOTE_MIN_WORDS
    words, or the whole sentence when it is shorter."""
    from .applicability import QUOTE_MIN_WORDS
    words = _plain(quote)
    if not words:
        return ""
    n = len(words)
    for s in sentences or []:
        t = _plain(s)
        if n < QUOTE_MIN_WORDS and n != len(t):
            continue
        if any(t[i:i + n] == words for i in range(len(t) - n + 1)):
            return str(s)
    return ""


def _rank_of(state: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> Callable[[str], Optional[int]]:
    """The fused rank of an article: its row's (_fused_rank), else the grade cap's cut rank; None unknown."""
    from . import interactive_flow as flow
    ranks: Dict[Tuple[str, str], int] = {}
    for r in rows:
        if r.get("_article") and isinstance(r.get("_fused_rank"), (int, float)):
            k = flow._key(r["_article"])
            ranks[k] = min(ranks.get(k, 10 ** 9), int(r["_fused_rank"]))
    for label, cut in ((state.get("grade_funnel") or {}).get("cut") or {}).items():
        if isinstance(cut, dict) and isinstance(cut.get("rank"), (int, float)):
            ranks.setdefault(_key(label), int(cut["rank"]))
    return lambda label: ranks.get(_key(label))


def left_out(state: Dict[str, Any], posture: Optional[Dict[str, Any]], dead: Optional[set] = None,
             data: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(checked [{article, why_out, rank, caller?}], beyond_cap [{article, why_out, rank}]): the articles of the
    retrieved material with a card that were left out, in the check's order, cut at CARD_CHECK_MAX."""
    from . import article_pairs, cenni
    from . import interactive_flow as flow
    got = _data(data)
    if not got.get("cards_by"):
        return [], []
    rows = flow._restored_rows(state.get("rows") or []) + flow._restored_rows(state.get("reserve") or [])
    records = state.get("records") if isinstance(state.get("records"), dict) else {}
    graded = {_key(x): g for x, g in (state.get("round1_graded") or {}).items()}
    gate_of = {_key(x): g for x, g in (state.get("gate_of") or {}).items()}
    demoted = {_key(x): g for x, g in (state.get("gate_demoted_by") or {}).items()}
    capped = {_key(x) for x in (state.get("grade_funnel") or {}).get("capped") or []}
    try:
        named = set(flow.user_named(state))
    except Exception:           # noqa: BLE001
        named = set()
    try:
        removed = flow.fit_removed_keys(state)
    except Exception:           # noqa: BLE001
        removed = set()
    charged = {_key(x) for x in ((state.get("charge_fetch") or {}).get("charged") or [])} \
        if isinstance(state.get("charge_fetch"), dict) else set()
    gone = set(dead or set()) | {_key(x) for x in state.get("abrogated") or []} | removed
    pool = list(dict.fromkeys([str(x) for x in state.get("retrieved") or []] + [str(x) for x in records]
                              + [str(x) for x in state.get("round1_graded") or {}]))
    rec_of = {_key(x): (x, r) for x, r in records.items() if isinstance(r, dict)}
    rank = _rank_of(state, rows)
    out: List[Dict[str, Any]] = []
    seen = set()
    for label in pool:
        k = _key(label)
        if k in seen or k in gone or k in charged or not article_pairs.card(label, got):
            continue
        seen.add(k)
        name, rec = rec_of.get(k, (label, None))
        why = ""
        grade = rec.get("grade") if isinstance(rec, dict) else graded.get(k)
        if isinstance(rec, dict) and rec.get("dropped"):
            why = WHY_DROPPED.format(dropped=rec["dropped"])
        elif isinstance(rec, dict):
            if k in named or rec.get("source") == article_pairs.SOURCE or rec.get("charged"):
                continue                    # in the material: named, a pair's record, a charge
            if cenni.general_part(k):
                why = WHY_GENERAL
            elif isinstance(grade, int) and grade <= 1:
                why = WHY_GRADE.format(grade=grade)
            elif grade == 2:
                why = WHY_GRADE2
            else:
                continue                    # graded 3 (or ungraded and live): in the material
        elif k in gate_of:
            g = str(gate_of[k])
            why = WHY_GRADE.format(grade=0) if g == "grading" else WHY_GATE.format(gate=g)
        elif k in capped:
            why = WHY_CAP
        elif k in demoted:
            why = WHY_DEMOTED.format(gate=demoted[k])
        elif isinstance(grade, int) and grade <= 1:
            why = WHY_GRADE.format(grade=grade)
        else:
            continue
        out.append({"article": str(name), "why_out": why, "rank": rank(name)})
    if not out:
        return [], []
    try:
        callers = article_pairs.callers(state, posture, rows)
    except Exception:           # noqa: BLE001 -- no caller read: by rank alone
        callers = []
    first: List[Dict[str, Any]] = []
    for caller, why in callers:
        for other in article_pairs.partners(caller, got):
            hit = next((x for x in out if _key(x["article"]) == _key(other) and x not in first), None)
            if hit is not None:
                hit["caller"] = f"{caller} ({why})"
                first.append(hit)
    at = {id(x): i for i, x in enumerate(out)}
    rest = sorted((x for x in out if x not in first),
                  key=lambda x: (x["rank"] is None, x["rank"] if x["rank"] is not None else 0, at[id(x)]))
    ordered = first + rest
    limit = check_max()
    return ordered[:limit], ordered[limit:]


# --- 1. the call --------------------------------------------------------------------------------------------------------

def _sentences(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    from . import interactive_flow as flow
    return [(str(x["id"]), " ".join(str(x.get("text") or "").split()))
            for x in state.get("sentences") or flow.case_sentences(state)
            if isinstance(x, dict) and x.get("id") and x.get("source") != "sistema" and str(x.get("text") or "").strip()]


def check_messages(items: Sequence[Dict[str, Any]], sentences: Sequence[Tuple[str, str]], lang: str = "it"
                   ) -> List[Any]:
    """[system, human] for the one call: the case's sentences, each article's card lines numbered."""
    from langchain_core.messages import HumanMessage, SystemMessage
    lang = "en" if str(lang or "").lower().startswith("en") else "it"
    head, ask, applies, not_when = CHECK_HEAD[lang]
    ids = [f"A{i}" for i in range(1, len(items) + 1)]
    blocks = []
    for aid, it in zip(ids, items):
        lines = [f"[{aid}] art. {it['article']}", applies] + [f"{i}. {x}" for i, x in enumerate(it["applies_when"], 1)]
        if it["not_when"]:
            lines += [not_when] + [f"{i}. {x}" for i, x in enumerate(it["not_when"], 1)]
        blocks.append("\n".join(lines))
    case = "\n".join(f"{sid} {text}" for sid, text in sentences)
    human = f"{head}\n{case}\n\n{ask.format(n=len(items), ids=', '.join(ids))}\n\n" + "\n\n".join(blocks)
    return [SystemMessage(content=CHECK_SYSTEM[lang]), HumanMessage(content=human)]


def _default_call(messages: List[Any], max_tokens: int) -> str:
    from .defensive_generation import _chat
    return _chat(messages, max_tokens=max_tokens, temperature=0)


def read_reply(raw: Any, items: Sequence[Dict[str, Any]], sentences: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """{article: {esito (riscontro / escluso / nessuno, as the code decides), line_no, sentence, said, why}}: a quote
    the case does not hold, or a line number the card does not have, is «nessuno»; an id the reply does not answer
    too."""
    from .defensive_generation import _json_objects
    by_id = {f"A{i}": it for i, it in enumerate(items, 1)}
    out: Dict[str, Dict[str, Any]] = {}
    for obj in _json_objects(str(raw or "")):
        objs = obj.get("esiti") if isinstance(obj.get("esiti"), list) else [obj]
        for o in objs:
            if not isinstance(o, dict):
                continue
            m = re.match(r"\[?\s*(A\d+)\b", str(o.get("id") or ""), re.IGNORECASE)
            it = by_id.get(m.group(1).upper()) if m else None
            if it is None or it["article"] in out:
                continue
            said = " ".join(str(o.get("esito") or "").strip().lower().strip("«»\"' .").split())
            quote = " ".join(str(o.get("frase") or "").split())
            try:
                line_no = int(str(o.get("riga") or "").strip().rstrip("."))
            except ValueError:
                line_no = 0
            entry = {"esito": NONE, "line_no": 0, "sentence": "", "said": said, "quote": quote, "why": ""}
            if said in (RIS, ESC):
                lines = it["applies_when"] if said == RIS else it["not_when"]
                found = quote_found(quote, sentences)
                if not found:
                    entry["why"] = "frase non trovata nel caso"
                elif not 1 <= line_no <= len(lines):
                    entry["why"] = "riga non della scheda"
                else:
                    entry.update(esito=said, line_no=line_no, sentence=found)
            out[it["article"]] = entry
    for it in items:
        out.setdefault(it["article"], {"esito": NONE, "line_no": 0, "sentence": "", "said": "", "quote": "",
                                       "why": "non risposto"})
    return out


def _timed(fn: Callable[[], Any], seconds: float) -> Any:
    """fn() in a thread of its own, at most seconds: FutureTimeout past them (the thread left to finish alone)."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="card_check")
    ctx = contextvars.copy_context()
    try:
        return pool.submit(ctx.run, fn).result(timeout=seconds)
    finally:
        pool.shutdown(wait=False)


# --- 1. the rescue ------------------------------------------------------------------------------------------------------

def rescue(state: Dict[str, Any], posture: Optional[Dict[str, Any]], dead: Optional[set] = None,
           call: Optional[Callable[[List[Any], int], str]] = None, fetch=None, documents=None,
           data: Optional[Dict[str, Any]] = None) -> List[str]:
    """Part 1: the left-out articles with a card checked in one call; each verified «riscontro» back as a record of
    source «scheda», graded 3. Returns the rescued labels; recorded in state «card_rescue» (its log line's fields and
    «rescued»)."""
    from . import article_pairs
    from . import interactive_flow as flow
    t0 = time.time()
    got = _data(data)
    run: Dict[str, Any] = {"checked": [], "beyond_cap": [], "verified": [], "quote_not_found": [], "escluso": [],
                           "nessuno": [], "seconds": 0.0, "rescued": []}
    state[STATE_KEY] = run
    checked, beyond = left_out(state, posture, dead, got)
    run["checked"] = [{k: x[k] for k in ("article", "why_out", "rank")} for x in checked]
    run["beyond_cap"] = [{k: x[k] for k in ("article", "why_out", "rank")} for x in beyond]
    if not checked:
        run["seconds"] = round(time.time() - t0, 2)
        return []
    sents = _sentences(state)
    if not sents:
        run["error"] = "nessuna frase del caso"
        run["seconds"] = round(time.time() - t0, 2)
        return []
    items = []
    for x in checked:
        c = article_pairs.card(x["article"], got) or {"applies_when": [], "not_when": []}
        items.append({"article": x["article"], "applies_when": c["applies_when"], "not_when": c["not_when"]})
    messages = check_messages(items, sents, state.get("lang") or "it")
    budget = CHECK_TOKENS[0] + CHECK_TOKENS[1] * len(items)
    fn = call or _default_call
    try:
        raw = _timed(lambda: fn(messages, budget), timeout_s())
    except FutureTimeout:
        run["error"] = f"timeout {timeout_s():.0f}s"
        run["seconds"] = round(time.time() - t0, 2)
        logger.info("card_checks: the check timed out: no rescue")
        return []
    except Exception as exc:    # noqa: BLE001 -- a failed check: no rescue
        run["error"] = f"{type(exc).__name__}: {exc}"[:200]
        run["seconds"] = round(time.time() - t0, 2)
        logger.info("card_checks: the check failed: %s", exc)
        return []
    said = read_reply(raw, items, [text for _, text in sents])
    for it in items:
        e = said[it["article"]]
        if e["esito"] == RIS:
            run["verified"].append({"article": it["article"], "line_no": e["line_no"], "sentence": e["sentence"]})
        elif e["esito"] == ESC:
            run["escluso"].append({"article": it["article"], "line_no": e["line_no"], "sentence": e["sentence"]})
        elif e["said"] in (RIS, ESC):
            run["quote_not_found"].append({"article": it["article"], "said": e["said"], "quote": e["quote"],
                                           "why": e["why"]})
        else:
            run["nessuno"].append(it["article"])
    for v in run["verified"]:
        name = _rejoin(state, v, fetch, documents)
        if name:
            run["rescued"].append(name)
        else:
            v["not_read"] = True
    if run["rescued"]:
        state["retrieved"] = list(dict.fromkeys(list(state.get("retrieved") or []) + run["rescued"]))
    run["seconds"] = round(time.time() - t0, 2)
    return list(run["rescued"])


def _row_for(state: Dict[str, Any], label: str, fetch=None, documents=None) -> Tuple[Optional[Dict[str, Any]], str]:
    """(the article's row, its name): the answer's rows, the reserve, else charge_fetch's reading (a state of its own,
    its log line not written)."""
    from . import interactive_flow as flow
    k = _key(label)
    for r in flow._restored_rows(state.get("rows") or []) + flow._restored_rows(state.get("reserve") or []):
        if r.get("_article") and tuple(flow._key(r["_article"])) == tuple(k):
            return r, label
    scratch: Dict[str, Any] = {"rows": list(state.get("rows") or []),
                               "charge_aliases": dict(state.get("charge_aliases") or {})}
    read: Dict[str, Any] = {}
    try:
        out = flow._charge_fetch(scratch, [label], fetch, documents, rows_out=read, quiet=True)
    except Exception as exc:    # noqa: BLE001 -- not read: no rescue for it
        logger.info("card_checks: %s not read: %s", label, exc)
        return None, label
    names = list(out.get("charge") or [label])
    return read.get(label), (names[0] if names else label)


def _rejoin(state: Dict[str, Any], v: Dict[str, Any], fetch=None, documents=None) -> str:
    """The verified article back in the material: a record of source «scheda», graded 3, its row in the rows."""
    from . import interactive_flow as flow
    records = state.get("records")
    if not isinstance(records, dict):
        records = state["records"] = {}
    label = v["article"]
    name = next((x for x in records if _key(x) == _key(label)), None)
    row, read_name = _row_for(state, name or label, fetch, documents)
    if row is None:
        return ""
    name = name or read_name
    have = {flow._key(r["_article"]) for r in flow._restored_rows(state.get("rows") or []) if r.get("_article")}
    if flow._key(row["_article"]) not in have:
        state["rows"] = list(state.get("rows") or []) + [flow._compact_row(row)]
    kept = RECORD_KEPT.format(line_no=v["line_no"])
    rec = records.get(name)
    mark = {"source": SOURCE, "grade": RESCUE_GRADE, "card_rescued": True, "card_line": v["line_no"],
            "card_sentence": v["sentence"], "dropped": None}
    if isinstance(rec, dict):
        rec.update({**({"revived_from": rec.get("dropped")} if rec.get("dropped") else {}),
                    "source_was": rec.get("source"), "grade_was": rec.get("grade"), **mark})
        rec["kept"] = list(rec.get("kept") or []) + [kept]
    else:
        records[name] = {"article": name, "rubrica": flow._row_rubrica(row) or "", "topic": "", "issue": "",
                         "kept": [kept], "requisites": [], "linked": "", "answer": {}, **mark}
    return name


# --- 1. the rescue's protection ----------------------------------------------------------------------------------------

def rescued(state: Dict[str, Any]) -> List[str]:
    """The labels rescued this answer (the switch on), else []."""
    if not rescue_on() or not isinstance(state, dict):
        return []
    return list(((state.get(STATE_KEY) or {}) if isinstance(state.get(STATE_KEY), dict) else {}).get("rescued") or [])


def rescued_keys(state: Dict[str, Any]) -> set:
    return {_key(x) for x in rescued(state)}


def fit_order(labels: Sequence[str], state: Dict[str, Any], room: Optional[int] = None) -> List[str]:
    """The fit's labels with the rescued right after the other records graded 3 (first with none). room: the places
    FIT_MAX_VERDICTS leaves (None: no bound) -- a rescued label past them moves up, ahead of the records not graded 3
    before it (the last of those first), never ahead of a record graded 3; the records it passes follow it, in their
    order."""
    keys = rescued_keys(state)
    if not keys:
        return list(labels)
    records = state.get("records") or {}
    mine = [x for x in labels if _key(x) in keys]
    rest = [x for x in labels if x not in mine]
    graded3 = lambda x: (records.get(x) or {}).get("grade") == 3     # noqa: E731
    at = max((i + 1 for i, x in enumerate(rest) if graded3(x)), default=0)
    head, moved = list(rest[:at]), []
    while room is not None and mine and len(head) + len(mine) > room:
        i = max((j for j, x in enumerate(head) if not graded3(x)), default=None)
        if i is None:
            break
        moved.insert(0, head.pop(i))
    moved = [x for x in rest[:at] if x in moved]
    return head + mine + moved + rest[at:]


def wanted(state: Dict[str, Any], labels: Sequence[str]) -> List[str]:
    """The rescued labels the fit's list lacks (a later step dropped them: hold() puts them back first)."""
    have = {_key(x) for x in labels}
    return [x for x in rescued(state) if _key(x) not in have]


def hold(state: Dict[str, Any], step: str = "") -> List[str]:
    """A rescued record a later step dropped or graded down: back, grade 3, logged in state «card_rescue» «held»."""
    out: List[str] = []
    records = state.get("records") if isinstance(state.get("records"), dict) else {}
    for name in rescued(state):
        rec = records.get(name)
        if not isinstance(rec, dict):
            continue
        if rec.get("dropped") or rec.get("grade") != RESCUE_GRADE:
            (state[STATE_KEY].setdefault("held", [])).append({"article": name, "step": step,
                                                              "dropped": rec.get("dropped"),
                                                              "grade": rec.get("grade")})
            rec.update(dropped=None, grade=RESCUE_GRADE)
            out.append(name)
    return out


# --- 1. the line step ---------------------------------------------------------------------------------------------------

def place(inp: Dict[str, Any], cands: List[Dict[str, Any]], others: List[Dict[str, Any]]
          ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Each rescued article (inp «card_rescued») a C candidate -- or, with the fit's verified «no», an R record --
    never out of the step: one the candidates lack is added after them (a full cap: the last candidate no rule holds
    there -- a charge, the settled charge's or the act's road, a note's lead, a pair's own, a rescued one -- goes to
    the listed records; none: added all the same). Returns (cands, others, {placed [{article, as, displaced?}]})."""
    from . import line_step as L
    trace: Dict[str, Any] = {"placed": []}
    wanted_ = [x for x in inp.get("card_rescued") or [] if x]
    if not wanted_:
        return cands, others, trace
    A = L._A()
    cfg = L.config()
    cap = L.APPROVED_SLOTS if L.from_approved() else int(cfg.get("max_candidates") or 6)
    settled_road = str((cfg.get("roads") or {}).get("settled_charge") or "addebito definito")
    norms = [n for n in inp.get("norms") or [] if isinstance(n, dict) and n.get("article")]
    out, rest = list(cands), list(others)
    changed = False
    for art in wanted_:
        n = next((x for x in norms if A.same_article(x["article"], art)), None)
        if n is None:
            trace["placed"].append({"article": art, "as": "", "why": "nessun testo"})
            continue
        in_c = next((x for x in out if x["article"] == n["article"]), None)
        in_r = next((x for x in rest if x["article"] == n["article"]), None)
        if n.get("fit_no_verified"):
            if in_c is not None:            # a verified «no» is listed, not a candidate
                out.remove(in_c)
            if in_r is None:
                rest.append({"id": "", "article": n["article"], "rubrica": str(n.get("rubrica") or ""),
                             "grade": RESCUE_GRADE})
            changed = changed or in_c is not None or in_r is None
            trace["placed"].append({"article": n["article"], "as": "R"})
            continue
        if in_c is not None:
            in_c["card_rescued"] = True
            trace["placed"].append({"article": n["article"], "as": "C"})
            continue
        if in_r is not None:
            rest.remove(in_r)
        displaced = None
        if len(L.grouped(out, inp)) >= cap:
            held = [x for x in out if x.get("charged") or x.get("road") == settled_road or L.act_road(x)
                    or x.get("note_lead") or x.get("pair_promoted") or x.get("card_rescued")]
            free = [x for x in out if x not in held]
            if free:
                displaced = free[-1]
                out.remove(displaced)
                for x in out:
                    if displaced["id"] in (x.get("capo_ids") or []):
                        x["capo_ids"] = [i for i in x["capo_ids"] if i != displaced["id"]]
                rest.insert(0, {"id": "", "article": displaced["article"], "rubrica": displaced.get("rubrica") or "",
                                "grade": displaced.get("grade")})
        new = L._candidate(n, f"K{len(trace['placed']) + 1}", RESCUED_ROAD, RESCUE_GRADE, inp)
        if L.from_approved() or L.guessed(inp):
            new["verdict"] = L.verdict_of(n)
        new["card_rescued"] = True
        out.append(new)
        changed = True
        trace["placed"].append({"article": n["article"], "as": "C",
                                **({"displaced": displaced["article"]} if displaced is not None else {})})
    if changed:
        L._renumber(out)
        for i, o in enumerate(rest):
            o["id"] = f"R{i + 1}"
    return out, rest, trace


# --- the logs -----------------------------------------------------------------------------------------------------------

def rescue_line(state: Dict[str, Any]) -> Dict[str, Any]:
    run = state.get(STATE_KEY) if isinstance(state.get(STATE_KEY), dict) else {}
    out = {k: run.get(k, [] if k != "seconds" else 0.0)
           for k in ("checked", "beyond_cap", "verified", "quote_not_found", "escluso", "nessuno", "seconds")}
    for k in ("error", "rescued", "held"):
        if run.get(k):
            out[k] = run[k]
    return out


def at_fit_line(state: Dict[str, Any], data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """{articles_with_card, verdicts {article: fit}}: the articles the fit judged that carry a card."""
    from . import article_pairs, fit_feed
    got = _data(data)
    judged = fit_feed.verdicts(state)
    with_card = [x for x in judged if article_pairs.card(x, got)]
    return {"articles_with_card": with_card,
            "verdicts": {x: str((judged.get(x) or {}).get("fit") or "") for x in with_card}}


def log_once(state: Dict[str, Any]) -> None:
    """«card_rescue» and «card_at_fit», each once per answer (its switch on)."""
    if not isinstance(state, dict):
        return
    if rescue_on() and not state.get("_card_rescue_logged"):
        state["_card_rescue_logged"] = True
        _vlog(RESCUE_EVENT, rescue_line(state))
    if at_fit_on() and not state.get("_card_at_fit_logged"):
        state["_card_at_fit_logged"] = True
        try:
            _vlog(AT_FIT_EVENT, at_fit_line(state))
        except Exception:       # noqa: BLE001
            logger.debug("card_checks: card_at_fit not logged", exc_info=True)


def begin(state: Dict[str, Any]) -> None:
    """Each answer's own: the run's record and the logged marks cleared."""
    if isinstance(state, dict):
        state.pop(STATE_KEY, None)
        state.pop("_card_rescue_logged", None)
        state.pop("_card_at_fit_logged", None)
        state.pop("writer_must_use", None)          # must_use's (WRITER_MUST_USE): each answer's own too
        state.pop("_writer_must_use_logged", None)
