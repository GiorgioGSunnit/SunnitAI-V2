"""v79.19.30: claims first -- the opinion writer may state only law it can point to. Behind CLAIMS_FIRST (default off:
opinion_writer.write as before, nothing here called).

Call 1 (claims_messages): the material the writer is given today -- the article texts with their status lines, the
computed procedural block, the checked ruling passages, the case's sentences, the questions -- each source by an id
(sources): A<n> an article, P<n> a line of the procedural block, R<n> a ruling passage, S<n> a sentence of the case
(the state's own S-ids). The reply: JSON only, a list of claims {id, kind, text, source, quote}; kind qualificazione /
linea / risposta / rischio; source one id; quote at least QUOTE_WORDS consecutive words of that source.

The check (check -- code, no model): a claim is kept when its source is given and its quote, normalised (words only,
lower case, accents folded), is found word by word in that source's text; else struck with its reason: «no_source»
(none named), «source_not_given» (an id the material does not hold), «quote_not_found» (no quote, under QUOTE_WORDS
words, or not in the source). A claim about the facts cites an S-id and is checked against that sentence the same way.

Call 2 (prose_messages): the opinion written from the kept claims and the case only -- the system text the writer's four
parts (opinion_writer.SYSTEM_ROW_112) and PROSE_RULE. Then (unmatched) a legal statement of the prose that matches no
kept claim is marked «[da verificare]» and counted; the writer's four checks run after, as the backstop.

  sources(texts, rendered, sentences)         [{id, kind, label, text}] in the message's order
  claims_messages(case, questions, srcs)      call 1's messages
  read_claims(raw)                            the reply's claim objects
  check(claims, srcs)                         {"kept": [...], "struck": [{..., "reason"}], "total"}
  prose_messages(case, questions, kept, srcs) call 2's messages
  unmatched(text, kept)                       (the prose with the unmatched legal sentences marked, their list)
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import feature_flags

FLAG = "CLAIMS_FIRST"
QUOTE_WORDS = 6
CLAIMS_TOKENS = 6000            # 3500 cut one reply of the 1 Dec measure at 11618 characters (no claim read: fallback)
KINDS = ("qualificazione", "linea", "risposta", "rischio")
STRUCK_REASONS = ("no_source", "source_not_given", "quote_not_found")
CLAIMS_SYSTEM = (
    "Sei un avvocato italiano. Prima di scrivere il parere, elenca le affermazioni che intendi fare, ciascuna "
    "ancorata a una fonte del materiale che ricevi. Ogni fonte ha un identificativo tra parentesi quadre: A per il testo "
    "di un articolo, P per una riga del blocco processuale calcolato, R per un passo di una sentenza, S per una frase del "
    "caso.\n"
    "Rispondi SOLO con un array JSON, nessun altro testo. Un oggetto per affermazione: "
    '{"id": "C<numero>", "kind": "qualificazione | linea | risposta | rischio", "text": "<l\'affermazione, una '
    'frase>", "source": "<un solo identificativo>", "quote": "<almeno sei parole consecutive copiate esattamente dalla '
    'fonte>"}.\n'
    "Regole: un'affermazione di diritto cita un articolo, una riga del blocco processuale o un passo di sentenza; "
    "un'affermazione su ciò che è accaduto cita la frase del caso; la citazione è copiata parola per parola dalla fonte "
    "indicata, mai riassunta; non fare affermazioni per cui nessuna fonte del materiale ha le parole che le sostengono. "
    "Dai almeno un'affermazione per la qualificazione, la linea, ciascuna domanda posta e i rischi, se il materiale le "
    "sostiene.")
PROSE_RULE = ("Ogni affermazione di diritto deve corrispondere a una delle affermazioni verificate elencate; non "
              "aggiungerne altre. Dove le affermazioni verificate non bastano a rispondere a una domanda, dillo.")
CLAIMS_HEADING = "AFFERMAZIONI VERIFICATE"
FACTS_HEADING = "FATTI DEL CASO (frasi numerate)"
PROCEDURE_HEADING = "BLOCCO PROCESSUALE CALCOLATO"
PASSAGES_HEADING = "PASSI DI SENTENZE"
VERIFY_MARK = "[da verificare]"
# a sentence of the prose that states law: it cites an article, or says what a rule gives, takes or requires
_LEGAL_RE = re.compile(
    r"\bart(?:icol\w*|t)?\.?\s*\d|\b(?:norma|codice|legge|d\.\s*lgs|decreto|prescri\w*|decad\w*|termin[ei]|"
    r"risarc\w*|risoluzion\w*|risolv\w*|nullit\w*|annullab\w*|responsabil\w*|obblig\w*|dirit\w*|azion[ei]|ricors\w*|"
    r"impugna\w*|querel\w*|reato|reati|pena|pene|sanzion\w*|competen\w*|tribunale|giudice|restituzion\w*|indennit\w*|"
    r"inadempim\w*|recesso|diffida|onere|prova)\b", re.IGNORECASE)
_STOP = {"della", "delle", "dello", "degli", "nella", "nelle", "sulla", "sulle", "dalla", "dalle", "alla", "alle",
         "anche", "come", "quando", "perché", "quindi", "questo", "questa", "quello", "quella", "sono", "essere", "viene",
         "deve", "può", "puo", "possono", "dove", "ogni", "ciascun", "cliente", "assistito", "assistita", "caso", "parte"}


def enabled() -> bool:
    return feature_flags.enabled(FLAG)


def words(text: Any) -> List[str]:
    """The text as the check reads it: accents folded, lower case, words only (apostrophes and punctuation dropped)."""
    flat = unicodedata.normalize("NFKD", str(text or ""))
    flat = "".join(c for c in flat if not unicodedata.combining(c)).lower()
    return re.findall(r"[a-z0-9]+", flat)


def _found(quote: Sequence[str], source: Sequence[str]) -> bool:
    n = len(quote)
    return any(list(source[i:i + n]) == list(quote) for i in range(len(source) - n + 1)) if n else False


def sources(texts: Sequence[Dict[str, Any]], rendered: str, sentences: Sequence[Dict[str, Any]]
            ) -> List[Dict[str, str]]:
    """The material's sources by id, in the message's order: A<n> each article given (label, rubrica, status, text),
    R<n> each checked passage under it, P<n> each line of the procedural block, the case's sentences by their S-ids."""
    out: List[Dict[str, str]] = []
    passages: List[Tuple[str, Dict[str, Any]]] = []
    for t in texts:
        if not t.get("text"):
            continue
        out.append({"id": f"A{sum(1 for x in out if x['kind'] == 'A') + 1}", "kind": "A", "label": t["label"],
                    "rubrica": str(t.get("rubrica") or ""), "status": str(t.get("status") or ""), "text": t["text"]})
        passages += [(t["label"], p) for p in t.get("passages") or []]
    for n, (label, p) in enumerate(passages, 1):
        out.append({"id": f"R{n}", "kind": "R", "label": label, "text": str(p.get("text") or ""),
                    "frase": str(p.get("frase") or "")})
    lines = [x.strip() for x in (rendered or "").split("\n") if x.strip()]
    for n, line in enumerate(lines, 1):
        out.append({"id": f"P{n}", "kind": "P", "label": "blocco processuale", "text": line})
    for s in sentences or []:
        if isinstance(s, dict) and s.get("id") and str(s.get("text") or "").strip():
            out.append({"id": str(s["id"]), "kind": "S", "label": "fatto", "text": str(s["text"])})
    return out


def _block(src: Dict[str, str]) -> str:
    if src["kind"] == "A":
        head = f"[{src['id']}] ARTICOLO: {src['label']}" + (f" — {src['rubrica']}" if src.get("rubrica") else "")
        return head + (f"\nSTATO: {src['status']}" if src.get("status") else "") + f"\n{src['text']}"
    if src["kind"] == "R":
        return f"[{src['id']}] (su {src['label']}) «{src['text']}»" + (f" (riguarda {src['frase']})"
                                                                       if src.get("frase") else "")
    return f"[{src['id']}] {src['text']}"


def claims_messages(case: str, questions: str, srcs: Sequence[Dict[str, str]]) -> List[Any]:
    """Call 1: the system text and the material, each source by its id."""
    from langchain_core.messages import HumanMessage, SystemMessage
    by_kind = lambda k: [s for s in srcs if s["kind"] == k]
    parts = [f"CASO:\n{(case or '').strip()}" + (f"\n{questions.strip()}" if (questions or "").strip() else "")]
    if by_kind("S"):
        parts.append(f"{FACTS_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("S")))
    if by_kind("A"):
        parts.append("TESTI DEGLI ARTICOLI:\n\n" + "\n\n".join(_block(s) for s in by_kind("A")))
    if by_kind("R"):
        parts.append(f"{PASSAGES_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("R")))
    if by_kind("P"):
        parts.append(f"{PROCEDURE_HEADING}:\n" + "\n".join(_block(s) for s in by_kind("P")))
    return [SystemMessage(content=CLAIMS_SYSTEM), HumanMessage(content="\n\n".join(parts))]


def read_claims(raw: str) -> List[Dict[str, Any]]:
    """The reply's claim objects (a JSON array, else the objects found in it); [] when none."""
    text = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.MULTILINE).strip()
    try:
        got = json.loads(text)
        if isinstance(got, dict):
            got = got.get("claims") or got.get("affermazioni") or []
        return [x for x in got if isinstance(x, dict)] if isinstance(got, list) else []
    except ValueError:
        out = []
        for m in re.finditer(r"\{[^{}]*\}", text):
            try:
                x = json.loads(m.group(0))
            except ValueError:
                continue
            if isinstance(x, dict):
                out.append(x)
        return out


def check(claims: Sequence[Dict[str, Any]], srcs: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Each claim kept when its source is given and its quote (QUOTE_WORDS words at least) is in that source's text,
    word for word after normalising (words()); else struck with its reason. {"total", "kept", "struck"}."""
    by_id = {s["id"].upper(): s for s in srcs}
    kept: List[Dict[str, Any]] = []
    struck: List[Dict[str, Any]] = []
    for n, c in enumerate(claims, 1):
        item = {"id": str(c.get("id") or f"C{n}"), "kind": str(c.get("kind") or ""), "text": " ".join(
            str(c.get("text") or "").split()), "source": str(c.get("source") or "").strip().strip("[]").upper(),
                "quote": " ".join(str(c.get("quote") or "").split())}
        if not item["text"]:
            continue
        src = by_id.get(item["source"])
        quote = words(item["quote"])
        if not item["source"]:
            reason = "no_source"
        elif src is None:
            reason = "source_not_given"
        elif len(quote) < QUOTE_WORDS or not _found(quote, words(src["text"]) if src["kind"] != "A" else
                                                    words(f"{src.get('rubrica') or ''} {src['text']}")):
            reason = "quote_not_found"
        else:
            kept.append({**item, "label": src["label"], "source_kind": src["kind"]})
            continue
        struck.append({**item, "reason": reason})
    return {"total": len(kept) + len(struck), "kept": kept, "struck": struck}


def _claim_line(c: Dict[str, Any]) -> str:
    where = {"A": f"art. {c['label']}", "P": "blocco processuale", "R": f"giurisprudenza su art. {c['label']}",
             "S": f"fatto {c['source']}"}.get(c.get("source_kind"), c.get("label") or "")
    return f"- [{c['id']}] ({c.get('kind') or '-'}; {where}) {c['text']}"


def prose_messages(case: str, questions: str, kept: Sequence[Dict[str, Any]], system_parts: str) -> List[Any]:
    """Call 2: the writer's four parts and PROSE_RULE; the case and the kept claims only."""
    from langchain_core.messages import HumanMessage, SystemMessage
    human = (f"CASO:\n{(case or '').strip()}" + (f"\n{questions.strip()}" if (questions or "").strip() else "")
             + f"\n\n{CLAIMS_HEADING}:\n" + ("\n".join(_claim_line(c) for c in kept) or "- (nessuna)"))
    return [SystemMessage(content=system_parts + "\n" + PROSE_RULE), HumanMessage(content=human)]


def _stems(text: str) -> set:
    return {w[:6] for w in words(text) if len(w) > 3 and w not in _STOP}


def matches(sentence: str, claim: Dict[str, Any]) -> bool:
    """A prose sentence restates a kept claim: they share at least min(4, half the claim's content stems, at least 2)."""
    mine, theirs = _stems(sentence), _stems(claim.get("text") or "")
    return bool(theirs) and len(mine & theirs) >= min(4, max(2, len(theirs) // 2))


def unmatched(text: str, kept: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """(the prose with each legal sentence -- _LEGAL_RE -- that matches no kept claim marked VERIFY_MARK, those
    sentences). A sentence already marked is left as it is; headings and short lines are not statements."""
    from .opinion_writer import _sentences
    flagged: List[str] = []
    out: List[str] = []
    for paragraph in (text or "").split("\n"):
        if not paragraph.strip() or paragraph.lstrip().startswith("#") or len(words(paragraph)) < 5:
            out.append(paragraph)
            continue
        kept_sentences = []
        for sentence in _sentences(paragraph):
            s = sentence.strip()
            if s and _LEGAL_RE.search(s) and not s.endswith(VERIFY_MARK) and not any(matches(s, c) for c in kept):
                flagged.append(s[:200])
                s = f"{s} {VERIFY_MARK}"
            kept_sentences.append(s)
        out.append(" ".join(kept_sentences))
    return "\n".join(out), flagged
