"""79.19.40.69 (LINE_WIDE, default off): where the lines LINE_CHOICE offers come from -- one wide call.

The call receives every article that reaches the writer's shelves (opinion_writer.material's handed groups: the lines,
the contract type, the general part, grade 3, grade 2 within NO_ROAD_TOP_N), each with its rubrica, its text as the
writer gets it (opinion_writer.article_texts) and the fit's verdict («sì», «no», «dipende», «non giudicato»), in
alphabetical order (the position says nothing), with the case's numbered sentences, the questions and the client line
(client_line, when CLIENT_LINE is on). No six-candidate cap, no title-only list. Thinking on, temperature 0, a reply
budget of BUDGET tokens.

The reply (SYSTEM: g_build's SYS_P with the «frase» field): a plan of at most 8 entries, most important first,
{tema, articolo, ruolo: principale | subordinata | tesi_avversaria, fatto, frase: <case sentence id>}, and at most 6
«esclusi». Parsed strictly (parse): a JSON object, every label in the list given (an entry with another label dropped,
logged), «ruolo» one of the three. A malformed reply or an unknown first label: one retry, then None -- LINE_CHOICE
offers today's step's lead and subordinates (line_choice.old_step_lines, source «fallback»).

The offered lines (lines_of): every «principale» entry together is L1 (at most 3 articles; none: the first entry that
is not «tesi_avversaria»); the next entries that are not «tesi_avversaria», in order, L2 and L3 (one article each, an
article once). Each line's sentence the first of its entries' «frase» the case holds verbatim
(line_choice.case_sentence). Logged «line_wide» {articles, chars, calls, status, plan, lines}. Effective only with
LINE_CHOICE on.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FLAG = "LINE_WIDE"
EVENT = "line_wide"
BUDGET = 1500
MAX_PLAN, MAX_EXCLUDED = 8, 6
ROLES = ("principale", "subordinata", "tesi_avversaria")
NOT_JUDGED = "non giudicato"
FIT_WORDS = {"si": "sì", "sì": "sì", "no": "no", "dipende": "dipende"}
COMMON = (                                                                                        # «bozza» (prompt)
    "Sei un avvocato italiano. Leggi il caso, le domande poste e gli articoli forniti (ciascuno con il suo testo). Non "
    "scrivi il parere: decidi su quali articoli il parere va costruito.\n"
    "Regole:\n"
    "- Individua prima chi è l'assistito: la parte per cui il parere è richiesto. Riporta la frase del caso che lo "
    "indica, copiata alla lettera. Se il caso non lo indica, scrivi \"non indicato\".\n"
    "- Scegli gli articoli leggendo il loro testo e confrontandolo con i fatti: conta la norma che regola la situazione "
    "dell'assistito e risponde alle domande poste, non la più generale né la più citata.\n"
    "- Il «giudizio» accanto a ogni articolo è un indizio di un controllo precedente e può essere sbagliato.\n"
    "- Usa soltanto articoli dell'elenco, con l'etichetta scritta esattamente come nell'elenco.\n"
    "- Se l'assistito è indagato o imputato, la norma principale è quella dell'addebito che gli viene mosso.\n"
    "Rispondi solo con un oggetto JSON, senza altro testo.")
SYSTEM = COMMON + (                                                                               # «bozza» (prompt)
    "\n- Il piano ha una voce per ogni domanda posta e, se i fatti lo richiedono, per ogni periodo, condotta o "
    "soggetto distinto.\n"
    "- Per ogni voce indica in «frase» l'identificativo della frase del caso (ad esempio S3) che riporta il fatto.\n"
    "{\"assistito\": {\"nome\": \"...\", \"posizione\": \"...\", \"frase\": \"...\"},\n"
    " \"piano\": [{\"tema\": \"<domanda, periodo o soggetto>\", \"articolo\": \"<etichetta>\", \"ruolo\": \"principale | "
    "subordinata | tesi_avversaria\", \"fatto\": \"<una frase: il fatto del caso che la rende applicabile>\", "
    "\"frase\": \"<id della frase del caso>\"}],\n"
    " \"esclusi\": [{\"articolo\": \"<etichetta>\", \"motivo\": \"<una frase>\"}]}\n"
    "Al più otto voci nel piano, la più importante per prima; al più sei esclusi.")
RETRY_NOTE = ("La risposta precedente non è utilizzabile: {why}. Rispondi di nuovo con il solo oggetto JSON, usando le "
              "etichette scritte esattamente come nell'elenco.")                                  # «bozza» (prompt)
CASE_HEAD = "CASO (frasi numerate)"                                                                # «bozza» (prompt)
QUESTIONS_HEAD = "DOMANDE POSTE"                                                                  # «bozza» (prompt)
ARTICLES_HEAD = "ARTICOLI FORNITI"                                                                # «bozza» (prompt)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class Malformed(ValueError):
    pass


def enabled() -> bool:
    from . import feature_flags
    return feature_flags.enabled(FLAG, False)


def _log(data: Dict[str, Any]) -> None:
    try:
        from .verbose_logger import vlog
        vlog(EVENT, data)
    except Exception:           # noqa: BLE001
        logger.debug("line_wide: not logged", exc_info=True)


def request_kwargs() -> Dict[str, Any]:
    from . import ai_chat, deterministic_calls
    return {"temperature": 0, **deterministic_calls.sampling(0), "max_tokens": BUDGET,
            "extra_body": ai_chat.thinking_body()}


def _default_call(messages: List[Any], kwargs: Dict[str, Any]) -> str:
    from . import ai_chat
    ai_chat._stage_count()
    started = time.time()
    response = ai_chat.chat_model.bind(**kwargs).invoke(messages)
    ai_chat._stage_call(EVENT, started, response)
    return ai_chat._reply_text(response, kwargs.get("max_tokens"))


def articles(state: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """[{label, rubrica, text, fit}] of the articles the writer's shelves would hold, alphabetical."""
    from . import opinion_writer as ow
    given = ow.material(state, ctx.get("verified"))
    labels = list(dict.fromkeys(x for k in ow.HANDED_KEYS for x in given.get(k) or []))
    texts = ow.article_texts(labels, ctx.get("all_rows") or [], state.get("records") or {})
    verdicts = ((state.get("applicability") or {}).get("verdicts") or {})
    out = []
    for t in texts:
        if not t.get("text"):
            continue
        v = verdicts.get(t["label"]) if isinstance(verdicts.get(t["label"]), dict) else {}
        out.append({"label": t["label"], "rubrica": t.get("rubrica") or "", "text": t["text"],
                    "fit": FIT_WORDS.get(str(v.get("fit") or "").lower(), NOT_JUDGED)})
    return sorted(out, key=lambda a: a["label"])


def user_text(state: Dict[str, Any], arts: Sequence[Dict[str, Any]]) -> str:
    from . import client_line, interactive_flow as flow, opinion_writer as ow
    sents = [s for s in state.get("sentences") or flow.case_sentences(state) if isinstance(s, dict)]
    case = "\n".join(f"{s.get('id')} {' '.join(str(s.get('text') or '').split())}" for s in sents)
    out = [f"{CASE_HEAD}:\n{case}"]
    asked = ow.engine_questions(state) or []
    q = ow.questions_line(state) or ow.asked_line(state)
    if asked or q:
        out.append(f"{QUESTIONS_HEAD}:\n" + ("\n".join(f"- {x}" for x in asked) if asked else q))
    who = client_line.writer_line(state)
    if who:
        out.append(who)
    out.append(f"{ARTICLES_HEAD} ({len(arts)}):")
    for a in arts:
        out.append(f"ARTICOLO: {a['label']}" + (f" — {a['rubrica']}" if a["rubrica"] else "")
                   + f"\ngiudizio: {a['fit']}\n{a['text']}")
    return "\n\n".join(out)


def parse(raw: Any, labels: Sequence[str]) -> Dict[str, Any]:
    """{plan [...], excluded [...], dropped [labels]} -- Malformed: no JSON object, no plan, or its first entry's label
    not in the list."""
    text = str(raw or "").strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise Malformed("nessun oggetto JSON")
    try:
        data = json.loads(text[start:end + 1])
    except ValueError as exc:
        raise Malformed(f"JSON non valido ({exc.__class__.__name__})") from exc
    plan = data.get("piano") if isinstance(data, dict) else None
    if not isinstance(plan, list) or not plan:
        raise Malformed("nessun piano")
    known = set(labels)
    first = plan[0] if isinstance(plan[0], dict) else {}
    if str(first.get("articolo") or "").strip() not in known:
        raise Malformed(f"etichetta sconosciuta nella prima voce: «{str(first.get('articolo') or '')[:60]}»")
    kept, dropped = [], []
    for e in plan[:MAX_PLAN]:
        if not isinstance(e, dict):
            continue
        label = str(e.get("articolo") or "").strip()
        ruolo = str(e.get("ruolo") or "").strip().lower()
        if label not in known or ruolo not in ROLES:
            dropped.append(label)
            continue
        kept.append({"tema": str(e.get("tema") or ""), "articolo": label, "ruolo": ruolo,
                     "fatto": str(e.get("fatto") or ""), "frase": str(e.get("frase") or "").strip()})
    excluded = [{"articolo": str(x.get("articolo") or ""), "motivo": str(x.get("motivo") or "")}
                for x in (data.get("esclusi") or [])[:MAX_EXCLUDED] if isinstance(x, dict)]
    return {"plan": kept, "excluded": excluded, "dropped": dropped,
            "assistito": data.get("assistito") if isinstance(data.get("assistito"), dict) else {}}


def lines_of(state: Dict[str, Any], plan: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from . import line_choice
    usable = [e for e in plan if e["ruolo"] != "tesi_avversaria"]
    main = [e for e in plan if e["ruolo"] == "principale"] or usable[:1]
    if not main:
        return []

    def sentence(entries: Sequence[Dict[str, Any]]) -> Optional[Dict[str, str]]:
        for e in entries:
            got = line_choice.case_sentence(state, e.get("frase"))
            if got:
                return got
        return None
    l1 = list(dict.fromkeys(e["articolo"] for e in main))[:line_choice.MAX_ARTICLES]
    out = [{"articles": l1, "sentence": sentence(main), "why": main[0].get("fatto") or ""}]
    seen = set(l1)
    for e in usable:
        if e in main or e["articolo"] in seen:
            continue
        seen.add(e["articolo"])
        out.append({"articles": [e["articolo"]], "sentence": sentence([e]), "why": e.get("fatto") or ""})
        if len(out) >= line_choice.MAX_LINES:
            break
    return out


def plan(state: Dict[str, Any], ctx: Dict[str, Any], call: Optional[Callable[[List[Any], Dict[str, Any]], str]] = None
         ) -> Dict[str, Any]:
    """{status (ok | failed | no_articles), lines, plan, excluded, calls, articles, chars, error} -- logged."""
    from langchain_core.messages import HumanMessage, SystemMessage
    arts = articles(state, ctx)
    labels = [a["label"] for a in arts]
    rec: Dict[str, Any] = {"status": "no_articles", "lines": [], "plan": [], "excluded": [], "calls": 0,
                           "articles": labels, "chars": 0, "error": ""}
    if not arts:
        _log({k: v for k, v in rec.items() if k != "lines"})
        return rec
    human = user_text(state, arts)
    rec["chars"] = len(human)
    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=human)]
    kwargs = request_kwargs()
    got: Optional[Dict[str, Any]] = None
    for attempt in (1, 2):
        rec["calls"] = attempt
        try:
            raw = (call or _default_call)(messages, kwargs)
            got = parse(raw, labels)
            break
        except Exception as exc:    # noqa: BLE001 -- malformed or failed: one retry, then today's step
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            if attempt == 1:
                messages = [SystemMessage(content=SYSTEM), HumanMessage(
                    content=f"{human}\n\n{RETRY_NOTE.format(why=str(exc)[:200])}")]
    if got is not None:
        lines = lines_of(state, got["plan"])
        rec.update(status="ok" if lines else "failed", plan=got["plan"], excluded=got["excluded"],
                   dropped=got["dropped"], lines=lines, error="" if lines else "nessuna linea dal piano")
    else:
        rec["status"] = "failed"
    _log({**{k: v for k, v in rec.items() if k != "lines"},
          "lines": [{"articles": x["articles"], "sentence": (x.get("sentence") or {}).get("id")} for x in rec["lines"]]})
    return rec
