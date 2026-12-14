"""79.19.40.17 (part A): a bare article request on the direct route («articolo N <law>», «art. 640 c.p.») that the
router resolved -- the article and the law it is in -- answered from the article as loaded.

Why (A1): the request reached the general synthesis, which
  - handed the model the rows as JSON node dumps: the document's «description», the section's «abstract», its internal
    name («640.0.0») and its text cut at 1,500 characters, nowhere labelled «art. 640 c.p.» -- the model read the
    article as «non citato direttamente nei dati forniti» and quoted «la descrizione del documento»;
  - read the request as a «cenni» (intake.DIRECT_ARTICLE) and restricted the rows to the code area its words share a
    stem with (plain_grounding.cenni_restrict: «articolo», «codice», the law's name are content stems), reading that
    area's first articles in their place -- the asked article's row could leave the material and another article
    (one of the area's, under its raw section name) come in;
  - then grounded the answer on what was left (plain_grounding.ground): a citation whose article no row holds is
    dropped with its words, so «Nell'articolo 640 del Codice Penale si punisce …» printed «Nel del Codice Penale si
    punisce …»;
  - and closed with the Fonti line's archive names and section ids.

Now (A2), in this order:
  a. the answer opens with the article as loaded: «Art. N <citation>», its rubrica, its text in full -- the section's
     text (article_text.article_rows: N, N.0.0 and its fragments one article), never its abstract;
  b. a short explanation follows, from one model call given that text only (EXPLAIN_SYSTEM);
  c. the call is handed the row labelled as the text of that article;
  d. the explanation's checks run on the asked article's row too: its citation is never dropped;
  e. the only other rows: the articles its text refers to (nodes.retrieval.text_references), once each;
  f. no raw label: a section id («640-quater.0.0») and an archive name with its edition year («Codice Penale 2026»)
     are written as citations in the explanation (clean_labels); the Fonti line is not printed;
  g. an article the resolved law does not hold: NOT_FOUND, nothing else, no model call;
  h. the sources-and-currency block as the opinion path prints it (law_currency.block_for, SOURCES_CURRENCY).
Logged «article_answer» {numbers, law, found, missing, related, dropped, grounding, block}.
79.19.40.26 (part 3a, BARE_ARTICLE_CONTEXT_LAW, default false): a request naming no law is answered from the one loaded
law of the conversation's matter that holds the article (context_law), the reply saying which (CONTEXT_LAW, draft);
else asked, as before."""
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .verbose_logger import vlog

RELATED_MAX = 6                 # the articles its text refers to, as broaden_article_context reads them
NOT_FOUND = "L'articolo {number} non risulta nel testo di «{law}» caricato nel sistema."
# 79.19.40.18 (part 3): the law the router resolved is not the one the request names -- said, and nothing else
LAW_NOT_FOUND = "Non ho trovato l'articolo {number} di «{law}» tra i testi caricati nel sistema."
# 79.19.40.18 (part 3): the request names no law -- which one is not guessed
NO_LAW = ("Non ho cercato l'articolo {number}: la richiesta non dice di quale legge o codice. Indica la legge o il "
          "codice e lo riporto.")
# 79.19.40.26 (part 3a, BARE_ARTICLE_CONTEXT_LAW, default false): the request names no law -- the law chosen from the
# conversation's matter (context_law: exactly one loaded law of the matter holds the article), said before the article
CONTEXT_FLAG = "BARE_ARTICLE_CONTEXT_LAW"
CONTEXT_LAW = ("La richiesta non indica la legge: riporto l'art. {number} {law}, perché nella materia {matter} del caso "
               "è l'unica tra le leggi caricate che contiene questo articolo.")
CONTEXT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                            "bare_article_laws.json")
_CONTEXT: Dict[str, Any] = {}
OPENING = "**{citation}**{heading}\n\n{text}"
RELATED_HEAD = "ARTICOLO RICHIAMATO DAL TESTO"
ASKED_HEAD = "ARTICOLO RICHIESTO"
EXPLAIN_SYSTEM = (
    "Sei un avvocato italiano. L'utente ha chiesto un articolo di legge: il testo dell'articolo è già stampato sopra la "
    "tua risposta, parola per parola. Scrivi una breve spiegazione di quel testo (uno o due paragrafi): che cosa "
    "dispone, a chi si applica, quali sono i suoi elementi. Fondati solo sul testo dell'articolo richiesto e, se "
    "servono a spiegarlo, sugli articoli che quel testo richiama, forniti sotto. Non riportare di nuovo il testo per "
    "intero, non aggiungere altre norme, sentenze o fonti, non porre domande. Cita gli articoli nella forma in cui "
    "sono intestati sotto.")
SECTION_RE = re.compile(r"^(\d+(?:-[a-z]+)?)(?:[._]|$)", re.IGNORECASE)
# a section id as the graph names it: «640.0.0», «640-quater.0.0», «2051.1», «36_3» -- never a date («4.5.2020»)
_SECTION_ID_RE = re.compile(r"(?<![\w./])(\d{1,4}(?:-[a-z]{3,16})?)(?:\.\d{1,2}){1,2}(?![\w/]|\.\d)|"
                            r"(?<![\w./])(\d{1,4}(?:-[a-z]{3,16})?)_\d{1,2}(?![\w./])", re.IGNORECASE)


def number_of(section_name: Any) -> str:
    """The article number a section's name belongs to («640.0.0», «640_3», «640» -> «640»), "" for none."""
    from .article_suffix import normalize_number
    m = SECTION_RE.match(str(section_name or "").strip())
    return normalize_number(m.group(1)) if m else ""


def citation(number: str, law_name: str) -> str:
    """«Art. 640 c.p.», «Art. 21-quinquies l. 241/1990» -- the standard form (article_codes._label), never the archive
    name with its year."""
    from . import article_codes
    from .corpus_laws import without_edition
    label = article_codes._label(law_name) or without_edition(law_name)
    return f"Art. {number} {label}".strip()


# 79.19.40.18 (part 3): a law's number and year as a request or a document's name writes them -- «241/1990», «n. 241
# del 1990», «7 agosto 1990, n. 241»
_PAIR_RES = (re.compile(r"(?<![\w.])(\d{1,5})\s*/\s*((?:18|19|20)\d{2})(?!\d)"),
             re.compile(r"\bn(?:\.|um\.|umero)?\s*(\d{1,5})\s*,?\s*(?:del(?:l['’])?\s*)?(?:\d{1,2}\s+[a-zà-ù]+\s+)?"
                        r"((?:18|19|20)\d{2})(?!\d)", re.IGNORECASE))
_PAIR_DATE_RE = re.compile(r"\b\d{1,2}°?\s+[a-zà-ù]+\s+((?:18|19|20)\d{2})\s*,?\s*n(?:\.|um\.|umero)?\s*(\d{1,5})(?!\d)",
                           re.IGNORECASE)


def pairs_of(text: Any) -> set:
    """{(number, year)} of the laws the text writes by number and year."""
    text = str(text or "")
    out = {(m.group(1).lstrip("0") or "0", m.group(2)) for r in _PAIR_RES for m in r.finditer(text)}
    out |= {(m.group(2).lstrip("0") or "0", m.group(1)) for m in _PAIR_DATE_RE.finditer(text)}
    return out


def tokens(text: Any) -> List[str]:
    """The words of a law's name or a request, its abbreviations as one word each («c.p.p.» -> «cpp», «c.p.» -> «cp»),
    the articles and prepositions left out."""
    from .reading_store import normalise
    low = normalise(text).lower()
    low = re.sub(r"(?<![a-zà-ù])((?:[a-zà-ù]\.\s?){2,})", lambda m: re.sub(r"[.\s]", "", m.group(1)) + " ", low)
    return [w for w in re.findall(r"[a-zà-ù0-9]+", low) if w not in _GLUE]


_GLUE = frozenset("di del della dello dei degli delle d e ed in per sul sulla sui a al alla il lo la i gli le l "
                  "n".split())          # «Codice Procedura Penale» is «Codice di Procedura Penale»


def asked_numbers(message: Any) -> List[str]:
    """The article numbers the user's own message names, each with its suffix in its canonical form («articolo
    21-nonies» -> «21-nonies»; «art. 21 novies» too), in order, once each."""
    from .article_codes import _NUMBER_RE, _RUN_RE
    from .article_suffix import normalize_number
    out: List[str] = []
    for run in _RUN_RE.finditer(str(message or "")):
        for m in _NUMBER_RE.finditer(run.group(0)):
            n = normalize_number(m.group(0))
            if n and n not in out:
                out.append(n)
    return out


def law_asked(message: Any) -> Dict[str, Any]:
    """The law the request names: {"text": its words as written, "pairs": [[number, year]]}; text "" when it names
    none (no code, law, decree … word: article_codes._CODE)."""
    from .article_codes import _CODE, _RUN_RE
    text = str(message or "")
    rest = _RUN_RE.sub(" ", text)
    m = re.search(rf"(?<![\w])(?:{_CODE})", rest, re.IGNORECASE)
    words = ""
    if m:
        words = re.split(r"[?!;\n]", rest[m.start():])[0]
        words = " ".join(words.split()).strip(" ,:")[:90]
    pairs = sorted(pairs_of(text))
    return {"text": words, "pairs": [list(p) for p in pairs]}


_GENERIC = frozenset("codice legge decreto testo unico regolamento disposizioni norme legislativo".split())


def law_score(asked: Dict[str, Any], law_name: str, aliases: Sequence[str] = ()) -> int:
    """How the law is the one the request names: 100 for its number and year (the request gives them: the name's, its
    citation's, the corpus table's); else the words of its longest name written in the request as a run -- its citation
    («c.p.»), its title without the edition year, the corpus table's citation and aliases, the document's own aliases
    (a lone generic word -- «codice», «legge» -- never a name); 0 for none."""
    from . import article_codes, corpus_laws
    if not law_name:
        return 0
    wanted = {tuple(p) for p in asked.get("pairs") or []}
    label = article_codes._label(law_name) or ""
    key = corpus_laws.citation_of(law_name)
    spec = corpus_laws._spec(key) if key else {}
    if wanted:
        have = pairs_of(law_name) | pairs_of(label) | pairs_of(key)
        if spec.get("number") and spec.get("year"):
            have.add((str(spec["number"]).lstrip("0"), str(spec["year"])))
        return 100 if wanted & have else 0
    said = tokens(asked.get("text") or "")
    forms = [label.strip("()"), corpus_laws.without_edition(law_name), key] \
        + [str(a) for a in spec.get("aliases") or []] + [str(a) for a in aliases or []]
    best = 0
    for form in forms:
        want = tokens(form)
        if not want or (len(want) == 1 and want[0] in _GENERIC):
            continue
        if any(said[i:i + len(want)] == want for i in range(len(said) - len(want) + 1)):
            best = max(best, len(want))
    return best


def law_matches(asked: Dict[str, Any], law_name: str, aliases: Sequence[str] = ()) -> bool:
    """The resolved law is the one the request names (law_score above 0)."""
    return law_score(asked, law_name, aliases) > 0


def named_document(message: Any, docs: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """79.19.40.19 (item 3): the loaded document the request's law is, whatever its archive name -- «legge 241/1990»
    by its number and year (the corpus table's entry for an archive name that carries none), a short name by the
    corpus table's or the document's aliases, an abbreviation by its citation («c.p.p.»). The best score
    (law_score); a tie between documents: the first by name. None when the request names no law or none matches."""
    asked = law_asked(message)
    if not asked.get("text") and not asked.get("pairs"):
        return None
    scored = [(law_score(asked, str(d.get("name") or ""), d.get("aliases") or []), str(d.get("name") or ""), d)
              for d in docs or [] if d.get("id") and d.get("name")]
    scored = [x for x in scored if x[0] > 0]
    if not scored:
        return None
    return min(scored, key=lambda x: (-x[0], x[1]))[2]


def context_enabled() -> bool:
    """79.19.40.26 (part 3a): BARE_ARTICLE_CONTEXT_LAW."""
    from .feature_flags import enabled
    return enabled(CONTEXT_FLAG)


def context_table() -> Dict[str, Any]:
    """data/bare_article_laws.json, read once ({} when missing or unreadable)."""
    if "d" not in _CONTEXT:
        try:
            with open(CONTEXT_FILE, encoding="utf-8") as f:
                _CONTEXT["d"] = json.load(f)
        except (OSError, ValueError):
            _CONTEXT["d"] = {}
    return _CONTEXT["d"]


def matter_laws(rito: str) -> List[str]:
    """The law keys (distinction_notes.law_key) consistent with the rito -- data/bare_article_laws.json «riti»; a
    citation the corpus table cannot resolve left out."""
    from .distinction_notes import law_key
    keys = [law_key(x) for x in (context_table().get("riti") or {}).get(str(rito or ""), []) or []]
    return list(dict.fromkeys(k for k in keys if k))


def context_law(holders: Sequence[Dict[str, Any]], rito: str) -> Optional[Dict[str, Any]]:
    """79.19.40.26 (part 3a): among the loaded documents that hold the asked article (holders: {"id", "name"}), the one
    whose law (distinction_notes.law_key of its name) is consistent with the rito -- {"id", "name", "law"}, only when
    exactly one document is; None otherwise (none, several, no rito)."""
    from .distinction_notes import law_key
    allowed = set(matter_laws(rito))
    if not allowed:
        return None
    fit = {str(h.get("id")): h for h in holders or [] if h.get("id") and law_key(str(h.get("name") or "")) in allowed}
    if len(fit) != 1:
        return None
    h = next(iter(fit.values()))
    return {"id": str(h["id"]), "name": str(h.get("name") or ""), "law": law_key(str(h.get("name") or ""))}


def conversation_rito(anchors: Optional[Dict[str, Any]]) -> str:
    """79.19.40.26 (part 3a): the rito of the case the conversation established -- the session's open case
    (interactive_flow.active): its held frame's verified matter, else its text (rito_procedure.rito_of); "" for none."""
    from . import case_frame, interactive_flow as flow, rito_procedure
    state = flow.active(anchors)
    if not state:
        return ""
    held = case_frame.held(state)
    frame = case_frame._frame(held) if held else {}
    matter = flow.verified_matter({"frame": frame}) if frame else ""
    rito = rito_procedure.rito_of(matter, flow.case_text(state))[0]
    return "" if rito in ("", "sconosciuto") else str(rito)


def context_line(number: str, law_name: str, rito: str) -> str:
    """CONTEXT_LAW for the chosen law."""
    from . import article_codes
    from .corpus_laws import without_edition
    law = article_codes._label(law_name) or without_edition(law_name)
    matter = str((context_table().get("names") or {}).get(rito) or rito)
    return CONTEXT_LAW.format(number=number, law=law, matter=matter)


def applies(state: Dict[str, Any]) -> bool:
    """The turn is a bare article request the router resolved: «article_request» (article_router) with a law."""
    req = state.get("article_request") or {}
    return bool(req.get("numbers")) and bool(req.get("law_id"))


def _doc(row: Dict[str, Any]) -> Dict[str, Any]:
    return row.get("d") if isinstance(row.get("d"), dict) else {}


def _sec(row: Dict[str, Any]) -> Dict[str, Any]:
    return row.get("s") if isinstance(row.get("s"), dict) else {}


def article_of(number: str, law_id: str, rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The article N of the law as one row -- its stored copies (N, N.0.0) and its fragments one article, the whole
    text the shared rule chooses (article_text.article_rows) -- tagged «_article» (N, the law's label); None when the
    law's rows hold no text of it (an abstract is no text)."""
    from . import article_codes, article_text
    mine = [r for r in rows or [] if _doc(r).get("id") == law_id and number_of(_sec(r).get("name")) == number]
    if not mine:
        return None
    got = article_text.article_rows(number, [dict(r) for r in mine])
    if not got:
        return None
    row = dict(got[0])
    s = dict(_sec(row))
    text = str(s.get("plain_text") or s.get("text") or "").strip()
    if not text:
        return None
    if len(got) > 1:                # no canonical row: its fragments in order, one text
        text = "\n".join(str(_sec(g).get("plain_text") or "").strip() for g in got if _sec(g).get("plain_text"))
    s["plain_text"] = text
    if not article_text.heading(s):         # the rubrica of any of its stored copies (N carries it, N.0.0 may not)
        s["titolo_articolo"] = next((article_text.heading(_sec(r)) for r in mine if article_text.heading(_sec(r))), "")
    name = str(_doc(row).get("name") or "")
    row.update({"s": s, "_article": (number, article_codes._label(name) or name)})
    return row


def related_of(asked: Sequence[Dict[str, Any]], law_id: str, rows: Sequence[Dict[str, Any]]
               ) -> List[Dict[str, Any]]:
    """The articles the asked ones' texts refer to (nodes.retrieval.text_references), among the rows, of the same law,
    each once (N and N.0.0 one), in the texts' order; at most RELATED_MAX."""
    from .nodes.retrieval import text_references
    own = {r["_article"][0] for r in asked}
    out: List[Dict[str, Any]] = []
    for r in asked:
        for number in text_references(str(_sec(r).get("plain_text") or "")):
            if number in own or any(x["_article"][0] == number for x in out):
                continue
            row = article_of(number, law_id, rows)
            if row is not None:
                out.append(row)
    return out[:RELATED_MAX]


def human_message(query: str, asked: Sequence[Dict[str, Any]], related: Sequence[Dict[str, Any]],
                  law_name: str) -> str:
    """c: each row labelled as the text of its article."""
    from . import article_text
    parts = [f"Domanda: {query}", ""]
    for head, rows in ((ASKED_HEAD, asked), (RELATED_HEAD, related)):
        for r in rows:
            rubrica = article_text.heading(_sec(r))
            parts += [f"{head}: {citation(r['_article'][0], law_name)}" + (f" ({rubrica})" if rubrica else ""),
                      "Testo dell'articolo:", str(_sec(r).get("plain_text") or "").strip(), ""]
    return "\n".join(parts).strip()


def opening(row: Dict[str, Any], law_name: str) -> str:
    """a: «**Art. N <citation>** – rubrica», then the text in full."""
    from . import article_text
    rubrica = article_text.heading(_sec(row))
    return OPENING.format(citation=citation(row["_article"][0], law_name),
                          heading=f" – {rubrica}" if rubrica else "",
                          text=str(_sec(row).get("plain_text") or "").strip())


def clean_labels(text: str, rows: Sequence[Dict[str, Any]]) -> str:
    """f: a section id written as a number («640-quater.0.0» -> «640-quater»), an archive name with its year written
    as its citation («del Codice Penale 2026» -> «c.p.»)."""
    from . import article_codes
    from .corpus_laws import without_edition
    out = _SECTION_ID_RE.sub(lambda m: m.group(1) or m.group(2), text or "")
    names = sorted({str(_doc(r).get("name") or "") for r in rows or [] if _doc(r).get("name")}, key=len, reverse=True)
    for name in names:
        if without_edition(name) == name:
            continue                # no edition year: its own words
        label = article_codes._label(name) or without_edition(name)
        # a label ending in a period takes the sentence's own («… c.p..» is «… c.p.»)
        tail = r"(\.(?!\.))?" if label.endswith(".") else "()"
        out = re.sub(rf"\b(?:del|della|dello|dell['’]|nel|nella|nello|nell['’])\s*{re.escape(name)}{tail}", label, out)
        out = re.sub(rf"{re.escape(name)}{tail}", label, out)
    return out


_CLAUSE_LEFT = (",", ";", ":", " – ", " — ")
# after the clause's closing comma, a word that opens a clause of its own -- the comma stays (« …, e la pena …»)
_GOES_ON_RE = re.compile(r"\s*(?:e|ed|o|od|ma|che|mentre|poiché|perché|quindi|cioè|anche|inoltre|tuttavia|purché|"
                         r"se|quando|sicché|ossia|ovvero)\b", re.IGNORECASE)


def drop_clauses(text: str, material: Sequence[Dict[str, Any]], log: Optional[Dict[str, Any]] = None) -> str:
    """79.19.40.18 (part 3c): a citation of an article the material does not hold goes with its clause -- from the comma
    (semicolon, colon, dash) before it to the comma after it, a rubrica in brackets right after the citation with it;
    a citation in a sentence's only clause takes the sentence. Never «che richiama. (Colpa)». log["dropped_clauses"]."""
    from . import article_codes, plain_grounding, plan_then_write as ptw
    if not (text or "").strip():
        return text
    documents = plain_grounding._documents(material)
    table = article_codes.codes_by_article(material)
    cuts: List[Tuple[int, int, bool]] = []          # (start, end, a sentence's start: the next word capitalised)
    for s0, e0 in ptw._sentence_spans(text):
        sentence = text[s0:e0]
        spans = [(a, b) for a, b, refs in ptw._citations(sentence, documents)
                 if any(not plain_grounding._known(r[0], r[1], table) for r in refs)]
        for m in plain_grounding._BARE_RE.finditer(sentence):
            if not article_codes._has_code(sentence, m.start("num") - 4, m.end("num")) \
                    and not plain_grounding._known(m.group("num"), "", table) \
                    and not any(a <= m.start("num") < b for a, b in spans):
                spans.append((m.start(), m.end()))
        if not spans:
            continue
        body_end = s0 + len(sentence.rstrip().rstrip(".!?"))
        whole = False
        for a, b in sorted(spans):
            start, end = s0 + a, s0 + b
            code = article_codes._AFTER_RE.match(text[end:])            # its code («c.p.»), then its rubrica in brackets
            if code:
                end += code.end()
            rubrica = re.match(r"\s*\([^()\n]{1,80}\)", text[end:])
            if rubrica:
                end += rubrica.end()
            left = max((text.rfind(c, s0, start) for c in _CLAUSE_LEFT), default=-1)
            rights = [i for i in (text.find(c, end, max(end, body_end)) for c in (",", ";")) if i >= 0]
            if left < 0 and not rights:         # the sentence's only clause: the sentence, its period and rubrica
                tail = re.match(r"[ \t]*[.!?]?", text[max(end, e0):])
                cuts.append((s0, max(end, e0) + (tail.end() if tail else 0), True))
                whole = True
                break
            if left < 0:
                cuts.append((s0, min(rights) + 1, True))    # the first clause, with the comma after it
            elif rights and not _GOES_ON_RE.match(text[min(rights) + 1:]):
                cuts.append((left, min(rights) + 1, False))     # an aside between commas: both commas with it
            else:
                cuts.append((left, min(rights) if rights else max(end, body_end), False))
        if log is not None:
            log.setdefault("dropped_clauses", []).append(" ".join(sentence.split())[:200] + (" [frase]" if whole else ""))
    if not cuts:
        return text
    merged: List[List[Any]] = []
    for a, b, first in sorted(cuts):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
            continue
        merged.append([a, b, first])
    for a, b, first in reversed(merged):
        rest = text[b:].lstrip(" \t")
        if first and rest[:1].islower():
            rest = rest[0].upper() + rest[1:]
        glue = " " if not first and rest[:1] not in tuple(".,;:!?") else ""
        text = text[:a] + glue + rest
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r",([.;:!?])", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", text)).strip()


def answer(state: Dict[str, Any], call: Callable[..., str], max_tokens: int = 900,
           block: Optional[Callable[[List[str], List[Dict[str, Any]], Dict[str, Any]], str]] = None
           ) -> Dict[str, Any]:
    """The turn's result {"answer", "references", "citations", "status_messages"} for a bare article request.
    call(messages, max_tokens=…) -> the explanation; block(labels, rows, log) -> the sources block (default
    law_currency.block_for)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import plain_grounding
    from .answer_processing import _extract_citations, _strip_vague_closing
    from .article_codes import complete_codes
    req = state.get("article_request") or {}
    law_id, law_name = str(req.get("law_id") or ""), str(req.get("law_name") or "")
    rows = [r for r in list(req.get("rows") or []) + list(state.get("raw_result") or []) if isinstance(r, dict)]
    if not law_name:
        law_name = next((str(_doc(r).get("name") or "") for r in rows if _doc(r).get("id") == law_id), "")
    numbers = [str(n) for n in req.get("asked") or req.get("numbers") or []]
    log: Dict[str, Any] = {"numbers": numbers, "law": law_name}
    wanted = req.get("law_asked")
    if isinstance(wanted, dict):
        # 79.19.40.18 (part 3): the law resolved is the request's (number and year, else a name) -- else said, and
        # stop: never another law's article
        stop = ""
        if req.get("law_context"):                     # 79.19.40.26 (part 3a): chosen from the case's matter
            log["law_context"] = dict(req["law_context"])
        elif not wanted.get("text") and not wanted.get("pairs"):
            stop = "\n\n".join(NO_LAW.format(number=n) for n in numbers)
            log["refused"] = "no law named"
        elif not law_matches(wanted, law_name, req.get("law_aliases") or []):
            said = wanted.get("text") or " ".join("/".join(p) for p in wanted.get("pairs") or [])
            stop = "\n\n".join(LAW_NOT_FOUND.format(number=n, law=said) for n in numbers)
            log["refused"] = f"law resolved «{law_name}» is not «{said}»"
        if stop:
            vlog("article_answer", log)
            return {"answer": stop, "references": [], "citations": [],
                    "status_messages": state.get("status_messages") or []}
    asked, missing = [], []
    for number in numbers:
        row = article_of(str(number), law_id, rows)
        (asked.append(row) if row is not None else missing.append(str(number)))
    log.update({"found": [r["_article"][0] for r in asked], "missing": missing})
    from .corpus_laws import without_edition
    law_words = without_edition(law_name) if law_name else "la legge indicata"
    gone = "\n\n".join(NOT_FOUND.format(number=n, law=law_words) for n in missing)
    if not asked:                   # g: say so plainly and stop
        vlog("article_answer", log)
        return {"answer": gone, "references": [], "citations": [], "status_messages": state.get("status_messages") or []}
    related = related_of(asked, law_id, rows)
    kept = {id(r) for r in rows if (_doc(r).get("id"), number_of(_sec(r).get("name")))
            in {(law_id, x["_article"][0]) for x in asked + related}}
    log["related"] = [r["_article"][0] for r in related]
    log["dropped"] = [f"{_doc(r).get('name') or ''} {_sec(r).get('name') or ''}".strip() for r in rows
                      if id(r) not in kept][:30]
    material = list(asked) + list(related)
    query = str(state.get("raw_query") or state.get("query") or "")
    text = call([SystemMessage(content=EXPLAIN_SYSTEM),
                 HumanMessage(content=human_message(query, asked, related, law_name))], max_tokens=max_tokens)
    text = _strip_vague_closing(str(text or "")).strip()
    text = clean_labels(text, rows)
    grounding: Dict[str, Any] = {"deliverable": "article"}
    text = drop_clauses(text, material, grounding)                    # 79.19.40.18 (3c): a citation with its clause
    text = plain_grounding.ground(text, material, grounding)          # d: the asked row is among them
    text = plain_grounding.no_closing_question(text)
    text, _ = complete_codes(text, material)
    log["grounding"] = {k: v for k, v in grounding.items() if v}
    labels = [f"{r['_article'][0]} {r['_article'][1]}" for r in material]
    src_log: Dict[str, Any] = {}
    try:
        if block is None:
            from . import law_currency
            sources = law_currency.block_for(labels, material, src_log)
        else:
            sources = block(labels, material, src_log)
    except Exception as exc:        # noqa: BLE001 -- no block: the answer without it
        src_log["error"] = f"{type(exc).__name__}: {exc}"[:200]
        sources = ""
    log["block"] = bool(sources)
    head = "\n\n".join(opening(r, law_name) for r in asked)
    if req.get("law_context"):          # 79.19.40.26 (part 3a): which law was chosen, said first
        said = context_line(", ".join(r["_article"][0] for r in asked), law_name, str(req["law_context"].get("rito")))
        head = f"{said}\n\n{head}"
    out = "\n\n".join(x for x in (head, text, gone, sources) if x and x.strip())
    vlog("article_answer", log)
    return {"answer": out, "references": material, "citations": _extract_citations(material),
            "status_messages": state.get("status_messages") or []}
