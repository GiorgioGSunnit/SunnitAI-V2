"""79.19.40.68 (F, LEGAL_CHECK, default off): a verification call, strictly record-only.

After the writer's stage and every check after it (opinion_writer.write has returned; api._interactive_reply, before
the run record is emitted), one call per group of articles, in parallel, checks the opinion's prose -- the writer
stage's text (state «opinion_writer» «text»: before the code's blocks, the procedural block and the sources block) --
against the ORIGINAL full text of: every Apply article (the plan's outcome leads, writer_shelves.apply_labels -- with
or without WRITER_SHELVES) and every article the prose cites that was supplied to the writer. The texts are the rows'
whole plain_text, never a text cut by WRITER_REFERENCE_CHARS or the article cap (opinion_writer.write keeps them for
this call: state MATERIAL_KEY, read once). The context holds only those: no writer's prompt, reasoning or plan, no
note, no fit verdict, no line step, no claim that the opinion is right.

A context over the window (writer_context's measure, the window less LEGAL_CHECK_TOKENS and the margin) is split:
the articles in groups, each call with the whole opinion. Temperature 0, the seed JUDGING_FIXED uses
(deterministic_calls.SEED), reasoning on (ai_chat._call_chat(reasoning=True)), LEGAL_CHECK_TOKENS (4000) each; all the
calls within LEGAL_CHECK_TIMEOUT_S (120). Merged by «frase»: CONTRADICTED if any call says so, else SUPPORTED if any,
else NOT_IN_MATERIAL; each call's own answer kept. Per proposition, by code: sentence_verified (the «frase» in the
checked text, verbatim up to spaces), quote_verified (the «citazione» in the named article's text, likewise); an
unknown class or an unreadable item kept, «invalid». The model's class is never changed.

It never changes the opinion, the plan or the answer, and triggers no writing call: the state's «legal_check» only
(the run record's), the messages to answer_messages. A failed or late call: recorded, the answer as it is.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait as _wait
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FLAG = "LEGAL_CHECK"
TOKENS_SETTING, TOKENS_DEFAULT = "LEGAL_CHECK_TOKENS", 4000
TIMEOUT_SETTING, TIMEOUT_DEFAULT = "LEGAL_CHECK_TIMEOUT_S", 120.0
KEY = "legal_check"                     # state: the answer's record
MATERIAL_KEY = "_legal_check_material"  # state: {apply, given {label: {rubrica, text}}}, set by write, read once
SUPPORTED, NOT_IN_MATERIAL, CONTRADICTED = "SUPPORTED", "NOT_IN_MATERIAL", "CONTRADICTED"
CLASSES = (SUPPORTED, NOT_IN_MATERIAL, CONTRADICTED)
SYSTEM = (                                                                                         # «bozza»
    "Sei un revisore giuridico indipendente. Ricevi un parere e il testo originale di alcuni articoli di legge. Non "
    "dare per corretto il parere: valuta ogni sua affermazione di diritto solo sul testo degli articoli che hai "
    "davanti, non sul ragionamento del parere.\n\n"
    "Individua nel parere ogni frase che afferma una regola di diritto: un requisito, un effetto, una pena, un "
    "termine, un rimedio, un passo processuale, la qualificazione giuridica di un fatto. Non considerare le frasi che "
    "riferiscono soltanto i fatti del caso.\n\n"
    "Per ciascuna di queste frasi, una per una, indica:\n"
    "- \"frase\": la frase esatta del parere, copiata senza modifiche;\n"
    "- \"classe\": SUPPORTED se il testo degli articoli forniti sostiene l'affermazione; CONTRADICTED se il testo degli "
    "articoli forniti dice il contrario; NOT_IN_MATERIAL se gli articoli forniti non permettono di stabilire se "
    "l'affermazione è corretta. NOT_IN_MATERIAL non significa che l'affermazione sia sbagliata;\n"
    "- \"articolo\": l'articolo fornito che la sostiene o la contraddice, oppure \"\" se nessuno;\n"
    "- \"citazione\": le parole esatte di quell'articolo che la sostengono o la contraddicono, oppure \"\";\n"
    "- \"perche\": una spiegazione breve.\n\n"
    "Rispondi SOLO con un JSON: {\"proposizioni\": [{\"frase\": \"...\", \"classe\": "
    "\"SUPPORTED|NOT_IN_MATERIAL|CONTRADICTED\", \"articolo\": \"...\", \"citazione\": \"...\", \"perche\": \"...\"}]}")
OPINION_LEAD = "PARERE:"                                                                            # «bozza»
ARTICLES_LEAD = "ARTICOLI:"                                                                         # «bozza»
FIELDS = ("frase", "classe", "articolo", "citazione", "perche")


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _number(name: str, default: float, integer: bool) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = int(str(raw).strip()) if integer else float(str(raw).strip())
    except ValueError:
        logger.warning("legal_check: %s=%r is not a number: %s", name, raw, default)
        return default
    return v if v > 0 else default


def tokens() -> int:
    """LEGAL_CHECK_TOKENS (default 4000): each call's reply budget, its reasoning included."""
    return int(_number(TOKENS_SETTING, TOKENS_DEFAULT, True))


def timeout_s() -> float:
    """LEGAL_CHECK_TIMEOUT_S (default 120): the seconds of all the answer's calls."""
    return float(_number(TIMEOUT_SETTING, TIMEOUT_DEFAULT, False))


def _fold(text: Any) -> str:
    return " ".join(str(text or "").split())


def _key(label: Any):
    from .opinion_writer import _key as key_
    return key_(str(label or ""))


# --- the material (opinion_writer.write keeps it) -----------------------------------------------------------------------

def keep_material(state: Dict[str, Any], given: Sequence[str], rows: Sequence[Dict[str, Any]],
                  records: Dict[str, Any], plan: Optional[Dict[str, Any]]) -> None:
    """For the call: the plan's outcome leads and each given article's whole text and rubrica, from its row (the graph's
    plain_text, uncut)."""
    if not enabled() or not isinstance(state, dict):
        return
    from .interactive_flow import _key as row_key
    from .writer_shelves import apply_labels
    by_key: Dict[Any, Dict[str, Any]] = {}
    for r in rows or []:
        if isinstance(r, dict) and r.get("_article"):
            by_key.setdefault(row_key(r["_article"]), r)
    out: Dict[str, Dict[str, str]] = {}
    for label in list(given) + [x for x in apply_labels(plan) if x not in given]:
        try:
            sec = (by_key.get(_key(label)) or {}).get("s") or {}
        except Exception:       # noqa: BLE001
            sec = {}
        text = str(sec.get("plain_text") or "").strip()      # as the graph has it: never folded, never cut
        if text:
            out[str(label)] = {"rubrica": str(sec.get("titolo_articolo") or (records.get(label) or {}).get("rubrica")
                                              or "").strip(), "text": text}
    state[MATERIAL_KEY] = {"apply": apply_labels(plan), "given": out}


def chosen(material: Dict[str, Any], prose: str) -> List[str]:
    """Every Apply article with a text, then every given article the prose cites, each once."""
    from . import citations
    given = material.get("given") or {}
    by_key = {}
    for label in given:
        try:
            by_key.setdefault(_key(label), label)
        except Exception:       # noqa: BLE001
            continue
    out: List[str] = []
    for label in material.get("apply") or []:
        try:
            have = by_key.get(_key(label))
        except Exception:       # noqa: BLE001
            have = None
        if have and have not in out:
            out.append(have)
    for r in citations.article_refs(prose or ""):
        try:
            have = by_key.get(_key(citations.label(r)))
        except Exception:       # noqa: BLE001
            have = None
        if have and have not in out:
            out.append(have)
    return out


def article_block(label: str, art: Dict[str, str]) -> str:
    from . import corpus_laws
    head = corpus_laws.cited_label(label) + (f" — {art['rubrica']}" if art.get("rubrica") else "")
    return f"{head}\n{art['text']}"


def messages_for(prose: str, labels: Sequence[str], given: Dict[str, Dict[str, str]]) -> List[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    human = f"{OPINION_LEAD}\n{prose.strip()}\n\n{ARTICLES_LEAD}\n\n" + \
        "\n\n".join(article_block(x, given[x]) for x in labels)
    return [SystemMessage(content=SYSTEM), HumanMessage(content=human)]


def budget() -> int:
    from . import writer_context
    return max(1, writer_context.window() - tokens() - writer_context.margin())


def groups(prose: str, labels: Sequence[str], given: Dict[str, Dict[str, str]], limit: Optional[int] = None
           ) -> List[List[str]]:
    """The articles in groups whose call (the whole opinion, the group) fits the budget, in order; an article too long
    for any group alone in its own."""
    from . import writer_context
    room = budget() if limit is None else limit

    def size(xs: Sequence[str]) -> int:
        return writer_context.measure_messages(messages_for(prose, xs, given))
    out: List[List[str]] = []
    cur: List[str] = []
    for x in labels:
        if cur and size(cur + [x]) > room:
            out.append(cur)
            cur = []
        cur.append(x)
    if cur or not out:
        out.append(cur)
    return out


# --- the reply ------------------------------------------------------------------------------------------------------------

def read_reply(raw: Any) -> Tuple[List[Any], str]:
    """(the reply's «proposizioni» items, "") or ([], why it cannot be read)."""
    from .llm_reply import parse_json_reply
    try:
        data = parse_json_reply(str(raw or ""))
    except ValueError:
        return [], "risposta non JSON"
    items = data.get("proposizioni") if isinstance(data, dict) else data if isinstance(data, list) else None
    if not isinstance(items, list):
        return [], "nessun elenco «proposizioni»"
    return items, ""


def _art_text(name: Any, given: Dict[str, Dict[str, str]], labels: Sequence[str]) -> Optional[str]:
    from . import citations
    refs = citations.article_refs(str(name or ""))
    keys = set()
    for r in refs:
        try:
            keys.add(_key(citations.label(r)))
        except Exception:       # noqa: BLE001
            continue
    for x in labels:
        try:
            if _key(x) in keys or _fold(x) == _fold(name):
                return given[x]["text"]
        except Exception:       # noqa: BLE001
            continue
    return None


def mark(item: Any, checked: str, given: Dict[str, Dict[str, str]], labels: Sequence[str]) -> Dict[str, Any]:
    """The item as the model gave it, with sentence_verified, quote_verified and «invalid» (an unknown class, a missing
    sentence, not an object)."""
    if not isinstance(item, dict):
        return {**{k: "" for k in FIELDS}, "raw": str(item)[:500], "sentence_verified": False,
                "quote_verified": False, "invalid": True}
    out = {k: str(item.get(k) or "") if not isinstance(item.get(k), str) else item[k] for k in FIELDS}
    frase, quote = _fold(out["frase"]), _fold(out["citazione"])
    text = _art_text(out["articolo"], given, labels) if out["articolo"] else None
    out["sentence_verified"] = bool(frase) and frase in _fold(checked)
    out["quote_verified"] = bool(quote) and text is not None and quote in _fold(text)
    out["invalid"] = out["classe"] not in CLASSES or not frase
    return out


def merge(per_call: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """By «frase» (spaces folded): CONTRADICTED if any call says so, else SUPPORTED if any, else NOT_IN_MATERIAL --
    the deciding call's item (its call index in «from_call»); the invalid items after, each as given."""
    rank = {CONTRADICTED: 0, SUPPORTED: 1, NOT_IN_MATERIAL: 2}
    best: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    invalid: List[Dict[str, Any]] = []
    for i, c in enumerate(per_call):
        for p in c.get("propositions") or []:
            if p.get("invalid"):
                invalid.append({**p, "from_call": i})
                continue
            k = _fold(p["frase"])
            if k not in best:
                order.append(k)
                best[k] = {**p, "from_call": i}
            elif rank[p["classe"]] < rank[best[k]["classe"]]:
                best[k] = {**p, "from_call": i}
    return [best[k] for k in order] + invalid


# --- the run ---------------------------------------------------------------------------------------------------------------

def _default_call(messages: List[Any], max_tokens: int) -> str:
    from . import ai_chat, deterministic_calls
    return ai_chat._call_chat(messages, max_tokens=max_tokens, temperature=0, seed=deterministic_calls.SEED,
                              reasoning=True)


def run(state: Dict[str, Any], call: Optional[Callable[[List[Any], int], str]] = None) -> Optional[Dict[str, Any]]:
    """The check on the answer's opinion (the module's docstring): state[KEY], also returned; None with the switch off
    or no opinion written for this answer. Never raises, never touches the answer."""
    if not enabled() or not isinstance(state, dict):
        return None
    material = state.pop(MATERIAL_KEY, None)
    op = state.get("opinion_writer") if isinstance(state.get("opinion_writer"), dict) else {}
    prose = str((op or {}).get("text") or "")
    if not isinstance(material, dict) or not prose.strip():
        return None
    t0 = time.time()
    from . import answer_messages, deterministic_calls
    rec: Dict[str, Any] = {
        "checked_sha256": hashlib.sha256(prose.encode("utf-8")).hexdigest(), "checked_chars": len(prose),
        "checked": "opinion_writer.text", "material": [], "calls": 0, "seconds": 0.0, "model": _model(),
        "reasoning": True, "temperature": 0, "seed": deterministic_calls.SEED, "tokens": tokens(),
        "timeout_s": timeout_s(), "failed": [], "counts": {k: 0 for k in CLASSES + ("invalid",)},
        "propositions": [], "per_call": []}
    try:
        given = material.get("given") or {}
        labels = chosen(material, prose)
        rec["material"] = list(labels)
        rec["apply"] = [x for x in material.get("apply") or []]
        parts = groups(prose, labels, given)
        rec["groups"] = [list(g) for g in parts]
        jobs = [messages_for(prose, g, given) for g in parts]
        for i, m in enumerate(jobs):
            answer_messages.add(state, "legal_check", m, call=f"group {i + 1}")
        fn = call or _default_call
        n = tokens()
        pool = ThreadPoolExecutor(max_workers=max(1, len(jobs)), thread_name_prefix="legal_check")
        try:
            futures = [pool.submit(fn, m, n) for m in jobs]
            done, _ = _wait(futures, timeout=timeout_s())
        finally:
            pool.shutdown(wait=False)
        rec["calls"] = len(jobs)
        for i, (g, f) in enumerate(zip(parts, futures)):
            entry: Dict[str, Any] = {"call": i + 1, "articles": list(g)}
            if f not in done:
                entry.update(status="timeout", error=f"oltre {timeout_s()} s")
            elif f.exception() is not None:
                exc = f.exception()
                entry.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            else:
                raw = str(f.result() or "")
                items, why = read_reply(raw)
                entry.update(status="ok" if not why else "malformed", error=why, raw=raw,
                             propositions=[mark(x, prose, given, labels) for x in items])
            if entry["status"] != "ok":
                rec["failed"].append({"call": i + 1, "status": entry["status"], "error": entry.get("error") or ""})
            rec["per_call"].append(entry)
        merged = merge(rec["per_call"])
        rec["propositions"] = merged
        for p in merged:
            rec["counts"]["invalid" if p.get("invalid") else p["classe"]] += 1
    except Exception as exc:        # noqa: BLE001 -- recorded, never the answer's
        rec["failed"].append({"call": 0, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]})
        logger.warning("legal_check: not run", exc_info=True)
    rec["seconds"] = round(time.time() - t0, 3)
    state[KEY] = rec
    try:
        from .verbose_logger import vlog
        vlog("legal_check", {k: rec[k] for k in ("checked_sha256", "checked_chars", "material", "calls", "seconds",
                                                 "failed", "counts")})
    except Exception:           # noqa: BLE001
        logger.debug("legal_check: not logged", exc_info=True)
    return rec


def _model() -> str:
    try:
        from .ai_chat import _chat_kwargs
        return str(_chat_kwargs.get("model") or "")
    except Exception:           # noqa: BLE001
        return ""
