#!/usr/bin/env python3
"""79.19.40.11 (item 2): how current each loaded law is, derived from the corpus itself -- offline, once per law and
again after any load. Read-only on the graph; writes one JSON file (--out); --apply merges a file into
data/corpus_expected.json «currency» and «not_statutes» (a local file, no graph).

    venv/bin/python scripts/law_currency.py --env .env --pdf-dir DIR [--pdf-dir DIR] [--load-days days.json] \
        --out /root/r791910/out/currency.json [--law NAME] [--no-model]
    venv/bin/python scripts/law_currency.py --apply currency.json        # into data/corpus_expected.json
    venv/bin/python scripts/law_currency.py --own-application PDF [PDF ...] --out own.json    # offline: no graph
    venv/bin/python scripts/law_currency.py --add own.json               # those records only, the rest kept

Per primary Document (its name, properties and sections, read-only; its PDF when a --pdf-dir holds the file the
Document's «file_name» names, matched whitespace/punctuation-blind):
  statute?          src/rag/law_currency.statute_kind on its name: no statute -> «not_statutes», no record
  text_as_of        the document itself: a Normattiva print's «Vigente al: dd-mm-yyyy» (code, no model); else the
                    model picks among the PDF's first page's dated lines and the file name (properties) the one that
                    states the date the text is current to -- never a publication or enactment date
  status, status_from, replaced_by
                    the model reads the candidate passages: the PDF's header notes, the law's own notes that speak of
                    the law as a whole («il presente decreto», its own citation, «nuova disciplina», repeated notes) and
                    the later loaded laws' sentences that cite it beside «abrogat», «sostitu», «cessa», «a decorrere»
                    -- and answers only from them, with the passage's id and its exact words; «vigente» from a print's
                    «Vigente al» when nothing says otherwise
  every value       kept only when the code finds the quote in the passage, the passage in the loaded text, the date
                    among the quote's dates and the replacing law's number and year in the quote (law_currency.verify_*);
                    else empty. Nothing from the model's own knowledge.
  loaded_on         --load-days (scripts/ingest_load_days.py, run on be2): the day the BE ingest log names the
                    Document's hash -- stored as the loading day, never as the date the text is current to.

79.19.40.13 (item 1): --own-application reads, by code and with no graph and no model, a law's own application clause
from its PDF («Le disposizioni del presente testo unico si applicano a decorrere dal 1° gennaio 2027»): status «non
ancora in vigore» from that date, the sentence as its quote and passage (the same checks: the date among the quote's
dates outside a citation). The record's name is the PDF's .name sidecar, exactly. For a law not loaded yet, so that it
is never a line before its date from the moment it is loaded. --add merges such a file into «currency», every other
record kept; --apply keeps a code-read status («from»: «code») when the derivation it applies has none for the law.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import law_currency as L  # noqa: E402

DOCS_QUERY = "MATCH (d:Document) WHERE d.document_type = 'primary' RETURN d.name AS name, d.id AS id, " \
             "d.hash AS hash, d.file_name AS file_name, d.extracted_title AS extracted_title, " \
             "d.document_number AS document_number, d.date_enacted AS date_enacted ORDER BY name"
SECS_QUERY = "MATCH (d:Document {id: $id})-[:CONTAINS]->(s:Section) RETURN s.name AS name, " \
             "coalesce(s.titolo_articolo, '') AS rubrica, coalesce(s.plain_text, '') AS text"
STATUS_WORDS = re.compile(r"abrogat|sostituit|sostituisc|cessa(?:no)?\s+di\s+(?:avere|produrre)|nuova\s+disciplina|"
                          r"entra(?:no)?\s+in\s+vigore|entrat[oa]\s+in\s+vigore|a\s+decorrere\s+dal|non\s+(?:è|e')\s+"
                          r"ancora\s+in\s+vigore|si\s+applica(?:no)?\s+(?:a\s+decorrere|dal)|i\s+rinvii", re.I)
SELF_WORDS = re.compile(r"\bpresente\s+(?:decreto|legge|testo\s+unico|codice|regio\s+decreto|provvedimento|"
                        r"regolamento)|\bintero\s+(?:decreto|testo)", re.I)
ARTICLE_LEVEL = re.compile(r"^\W*(?:\[\d+\]\s*|\(\d+\)\s*)*(?:l'\s*)?(?:articolo|comma|lettera|numero|periodo|"
                           r"parole|rubrica)\b", re.I)
PDF_DATE_WORDS = re.compile(r"vigente|aggiornat|edizione|altalex|wolters|testo\s+(?:coordinato|consolidato)|"
                            r"in\s+vigore\s+dal|normattiva|data\s+di\s+aggiornamento", re.I)
NOT_AS_OF = re.compile(r"pubblicat|gazz|g\.\s*u\.|suppl|promulg|emanat", re.I)
MAX_CANDIDATES = 24
PASSAGE_CHARS = 520
MODEL_TOKENS = 500

SYSTEM = (
    "Ricevi l'identità di una legge caricata in un corpus e alcuni PASSAGGI numerati presi dai testi del corpus "
    "(la legge stessa, le sue note, leggi successive caricate). Rispondi SOLO con un oggetto JSON. Usa SOLO i passaggi: "
    "mai la tua conoscenza. Se nessun passaggio lo dice, lascia il campo vuoto.\n"
    "Campi:\n"
    "- text_as_of: la data a cui il TESTO caricato è aggiornato (es. «Vigente al», «aggiornato al», la data "
    "dell'edizione accanto all'editore, la data nel nome del file se indica l'aggiornamento); MAI la data di "
    "pubblicazione in Gazzetta né di emanazione. Formato AAAA-MM-GG. text_as_of_passage: l'id; text_as_of_quote: le "
    "parole esatte del passaggio che contengono la data.\n"
    "- status: lo stato della LEGGE NEL SUO INSIEME (non di un singolo articolo o comma): «abrogata», «sostituita» (da "
    "un'altra legge, anche da una data futura), «non ancora in vigore», oppure «vigente» solo se un passaggio dice che "
    "il testo è vigente; vuoto se nessun passaggio parla della legge nel suo insieme. status_from: la data da cui vale "
    "(AAAA-MM-GG), vuota se il passaggio non la dice. replaced_by: la legge che la sostituisce o la abroga, come il "
    "passaggio la cita (es. «D.Lgs. 19 gennaio 2026, n. 10»), vuota se non la cita. status_passage: l'id; "
    "status_quote: le parole esatte del passaggio.\n"
    "Una nota che abroga o sostituisce un solo articolo NON rende abrogata la legge. Una nota ripetuta su molti "
    "articoli che rinvia a una nuova disciplina può riguardare la legge nel suo insieme.\n"
    'Formato: {"text_as_of": "", "text_as_of_passage": "", "text_as_of_quote": "", "status": "", "status_from": "", '
    '"replaced_by": "", "status_passage": "", "status_quote": ""}')


def _norm_file(name: Any) -> str:
    base = os.path.basename(str(name or ""))
    base = re.sub(r"\.pdf$", "", base, flags=re.I)
    return re.sub(r"[^0-9a-z]", "", base.lower())


def pdf_index(dirs: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for d in dirs or []:
        for p in sorted(Path(d).glob("*.pdf")):
            out.setdefault(_norm_file(p.name), str(p))
    return out


def pdf_pages(path: str, first: int = 2) -> Tuple[str, str]:
    """(the first pages' text, the last page's text) via pdftotext; ("", "") when it fails."""
    def run(*args):
        try:
            return subprocess.run(["pdftotext", "-layout", *args, path, "-"], capture_output=True, text=True,
                                  timeout=120).stdout
        except Exception:       # noqa: BLE001
            return ""
    head = run("-l", str(first))
    try:
        info = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=60).stdout
        n = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    except Exception:           # noqa: BLE001
        n = 0
    tail = run("-f", str(n), "-l", str(n)) if n > first else ""
    return head, tail


def sentences(text: str) -> List[str]:
    t = " ".join(str(text or "").split())
    return [x.strip() for x in re.split(r"(?<=[.;])\s+(?=[A-Z«(\[])", t) if x.strip()]


def window(text: str, at: int, size: int = PASSAGE_CHARS) -> str:
    a = max(0, at - size // 3)
    return text[a:a + size]


def cite_res(cite: Optional[Tuple[str, str]], day_month: Optional[Tuple[str, str]] = None) -> List["re.Pattern"]:
    if not cite:
        return []
    n, y = cite
    out = [re.compile(rf"(?<![\d/]){n}\s*/\s*{y}(?!\d)"),
           re.compile(rf"\b{y}\s*,?\s*n\.?\s*{n}(?!\d)", re.I),
           re.compile(rf"\bn\.?\s*{n}\s+del\s+\d{{1,2}}\s*(?:°)?\s*\w+\s+{y}\b", re.I)]
    return out


def later_index(docs: List[Dict[str, Any]], texts: Dict[str, List[Dict[str, str]]]) -> Dict[Tuple[str, str], List[Dict[str, str]]]:
    """{(number, year): [{doc, section, passage}]} -- the sentences of every loaded law that cite a law beside a status
    word."""
    out: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for d in docs:
        for s in texts.get(d["id"]) or []:
            t = " ".join((s["text"] or "").split())
            if not STATUS_WORDS.search(t):
                continue
            for sent in sentences(t):
                if not STATUS_WORDS.search(sent):
                    continue
                for c in L.citations_in(sent):
                    out.setdefault(c, []).append({"doc": d["name"], "section": s["name"], "passage": sent[:PASSAGE_CHARS]})
    return out


ARTICLE_SELF = re.compile(r"\bpresent[ei]\s+(?:articol[oi]|comm[ai]|tabell[ae]|allegat[oi]|capo|titolo|sezione|parte|"
                          r"lettera|numero|paragrafo)\b|\b(?:dell'|l')\s*articolo\s+(?:è|e')\s+abrogat", re.I)
REPEAT_SHARE, REPEAT_MIN = 0.2, 5
_SELF = r"(?:presente|intero)\s+(?:decreto(?:\s+legislativo)?|legge|testo\s+unico|codice|regio\s+decreto|provvedimento|regolamento)"
# the status bound to the law as a whole: «il presente decreto è abrogato», «è abrogato il presente codice», «i rinvii al
# presente provvedimento ... si intendono effettuati alle disposizioni del ...» (every reference moved to another law)
WHOLE_STATUS = re.compile(rf"{_SELF}\W+(?:\w+\W+){{0,3}}?(?:abrogat|sostituit)|(?:abroga(?:t|zion)|sostitu(?:it|zion))\w*\s+(?:\w+\s+){{0,2}}?"
                          rf"{_SELF}|\brinvii\s+al\s+{_SELF}\b", re.I)
# the verb each status needs in its quote
STATUS_VERB = {"abrogata": re.compile(r"abroga(?:t|zion)", re.I),
               "sostituita": re.compile(r"abroga(?:t|zion)|sostitu(?:it|zion)|nuova\s+disciplina|\brinvii\s+al\s+presente", re.I),
               "non ancora in vigore": re.compile(r"entr\w*\s+in\s+vigore|a\s+decorrere|hanno\s+effetto|si\s+applica",
                                                  re.I)}
# a part of the law the quote is about (a note on it, not on the law): never read as the law's status unless repeated
PART_WORDS = re.compile(r"^\W*(?:\[\d+\]\s*|\(\d+\)\s*)*(?:l'\s*)?(?:articol[oi]|comm[ai]|letter[ae]|numer[oi]|period[oi]|"
                        r"parole|rubrica|allegat[oi]|tabell[ae]|titolo|capo|sezione|parte|libro)\b|\bintero\s+(?:titolo|capo|"
                        r"libro|allegato|articolo)|\bagli?\s+articol[oi]\b|\bcome\s+sostituit", re.I)


def whole_law(quote: str, cand: Dict[str, Any], cite: Optional[Tuple[str, str]]) -> str:
    """Why the quote can speak of the law as a whole ("" when it cannot): a note repeated on REPEAT_SHARE of its
    articles; the status bound to «il presente decreto ...» (WHOLE_STATUS) and about no part of it; a later law naming
    this law's own citation beside «abrogat/sostituit»."""
    if float(cand.get("share") or 0) >= REPEAT_SHARE:
        return "repeated"
    if cand.get("from") == "later_law":
        for r in cite_res(cite):
            for m in r.finditer(quote):
                near = quote[max(0, m.start() - 120):m.end() + 120]
                if re.search(r"abroga(?:t|zion)|sostitu(?:it|zion)", near, re.I) and not PART_WORDS.search(near):
                    return "later law"
        return ""
    return "self" if WHOLE_STATUS.search(quote) and not PART_WORDS.search(quote) else ""


def _note_key(sent: str) -> str:
    """A note's words with its numbers, letters of a list and footnote marks blind: the same note on many articles."""
    t = re.sub(r"\[\d+\]|\(\d+\)", " ", sent)
    t = re.sub(r"\blett\.\s*\w+\)?|\d+", "#", t)
    return L.norm_text(t)[:220]


def own_candidates(doc: Dict[str, Any], secs: List[Dict[str, str]], cite: Optional[Tuple[str, str]],
                   head: str, tail: str) -> List[Dict[str, Any]]:
    """The law's own passages on its status: the PDF's first and last pages' sentences with a status word (not a note on
    one article); its sections' sentences that speak of the law as a whole (self words or its own citation), and a
    note repeated on REPEAT_SHARE of its articles or more (at least REPEAT_MIN) -- «share» kept on the candidate."""
    out: List[Dict[str, Any]] = []
    first_article = re.search(r"(?m)^\s*(?:Art\.|Articolo)\s*1\b", head)
    head = head[:first_article.start()] if first_article else head     # the header's notes, before the articles
    for where, text in (("document: header", head), ("document: last page", tail)):
        for sent in sentences(text):
            if STATUS_WORDS.search(sent) and not ARTICLE_LEVEL.search(sent) and not ARTICLE_SELF.search(sent):
                out.append({"from": "document", "where": where, "passage": sent[:PASSAGE_CHARS], "share": 0.0})
    res = cite_res(cite)
    articles = {re.match(r"[^._]+", str(s["name"] or "")).group(0) for s in secs if re.match(r"[^._]+", str(s["name"] or ""))}
    total = max(1, len(articles))
    notes: Dict[str, Dict[str, Any]] = {}
    for s in secs:
        t = " ".join(((s.get("rubrica") or "") + " " + (s["text"] or "")).split())
        if not STATUS_WORDS.search(t):
            continue
        base = (re.match(r"[^._]+", str(s["name"] or "")) or re.match(r".*", "")).group(0)
        for sent in sentences(t):
            if not STATUS_WORDS.search(sent):
                continue
            whole = bool(SELF_WORDS.search(sent) or any(r.search(sent) for r in res)) and not ARTICLE_LEVEL.search(sent) \
                and not ARTICLE_SELF.search(sent)
            n = notes.setdefault(_note_key(sent), {"from": "notes", "where": f"art. {s['name']}",
                                                   "passage": sent[:PASSAGE_CHARS], "articles": set(), "whole": False})
            n["articles"].add(base)
            n["whole"] = n["whole"] or whole
    kept = []
    for n in notes.values():
        k = len(n["articles"])
        share = k / total
        if n["whole"] or (k >= REPEAT_MIN and share >= REPEAT_SHARE):
            where = n["where"] + (f" (ripetuta in {k} articoli su {total})" if k > 1 else "")
            kept.append({"from": "notes", "where": where, "passage": n["passage"], "share": round(share, 3), "k": k})
    kept.sort(key=lambda x: (-x["k"], x["where"]))
    return out + [{k: v for k, v in x.items() if k != "k"} for x in kept]


def as_of_candidates(doc: Dict[str, Any], head: str) -> List[Dict[str, str]]:
    """The dated lines of the PDF's header (before its first article) and the file name: passages for text_as_of only
    (kind «date»: a status read from one is dropped)."""
    out = []
    first_article = re.search(r"(?m)^\s*(?:Art\.|Articolo)\s*1\b", head)
    head = head[:first_article.start()] if first_article else head
    lines = [" ".join(x.split()) for x in head.splitlines() if x.strip()]
    for i, line in enumerate(lines[:60]):
        if L.dates_in(line) and (PDF_DATE_WORDS.search(line) or i < 6):
            ctx = " ".join(lines[max(0, i - 2):i + 2])
            out.append({"from": "document", "where": "document: header", "passage": ctx[:PASSAGE_CHARS], "kind": "date"})
    if L.name_dates(doc.get("file_name")):
        out.append({"from": "properties", "where": "properties: file_name", "passage": str(doc.get("file_name")),
                    "kind": "date"})
    return out


def vigente_al(head: str) -> Tuple[str, str]:
    """A Normattiva print's «Vigente al: dd-mm-yyyy» (code): (ISO, the passage)."""
    flat = " ".join(head.split())
    m = re.search(r"Vigente al:?\s*(\d{1,2}-\d{1,2}-\d{4})", flat)
    if not m:
        return "", ""
    got = L.dates_in(m.group(1))
    return (got[0], window(flat, m.start(), 300)) if got else ("", "")


def ask_model(doc: Dict[str, Any], cite: Optional[Tuple[str, str]], cands: List[Dict[str, str]]) -> Dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage
    from src.rag.ai_chat import _call_chat
    ident = f"LEGGE: {doc['name']}" + (f" (n. {cite[0]} del {cite[1]})" if cite else "")
    body = "\n\n".join(f"[P{i + 1}] ({c['where']})\n{c['passage']}" for i, c in enumerate(cands))
    reply = _call_chat([SystemMessage(content=SYSTEM), HumanMessage(content=f"{ident}\n\nPASSAGGI:\n\n{body}")],
                       max_tokens=MODEL_TOKENS, temperature=0)
    m = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except (ValueError, TypeError):
        return {}


def _cand(cands: List[Dict[str, str]], pid: Any, quote: str = "") -> Optional[Dict[str, str]]:
    """The passage the reply names; when its quote is not there, the one candidate that holds the quote."""
    m = re.match(r"\s*P?(\d+)\s*$", str(pid or ""))
    i = int(m.group(1)) - 1 if m else -1
    named = cands[i] if 0 <= i < len(cands) else None
    if named is not None and (not quote or L.quote_in(quote, named["passage"])):
        return named
    holding = [c for c in cands if quote and L.quote_in(quote, c["passage"])]
    return holding[0] if len(holding) == 1 else named


def checked(reply: Dict[str, Any], cands: List[Dict[str, str]], loaded_texts: List[str],
            file_name: str, cite: Optional[Tuple[str, str]] = None) -> Tuple[Dict[str, Any], List[str]]:
    """The reply's values the code can support: each with its passage (in the loaded text or the file name), its quote
    in the passage, its date among the quote's, its replacing law in the quote. (values, the reasons a value was
    dropped)."""
    out: Dict[str, Any] = {}
    dropped: List[str] = []
    value = str(reply.get("text_as_of") or "").strip()
    quote = str(reply.get("text_as_of_quote") or "")
    a = _cand(cands, reply.get("text_as_of_passage"), quote)
    if value:
        if not a or not quote_in(quote, a):
            dropped.append("text_as_of: quote not in passage")
        elif a["from"] == "document" and not L.passage_in(a["passage"], loaded_texts):
            dropped.append("text_as_of: passage not in the document")
        elif a["from"] == "properties" and value not in L.name_dates(file_name):
            dropped.append("text_as_of: date not in the file name")
        elif a["from"] == "document" and not L.verify_date(value, quote):
            dropped.append("text_as_of: date not in quote")
        elif NOT_AS_OF.search(quote) and a["from"] == "document":
            dropped.append("text_as_of: a publication date")
        else:
            out["text_as_of"] = value
            out["text_as_of_source"] = {"from": a["from"], "where": a["where"], "passage": a["passage"]}
    status = str(reply.get("status") or "").strip().lower()
    quote = str(reply.get("status_quote") or "")
    s = _cand(cands, reply.get("status_passage"), quote)
    frm_given = str(reply.get("status_from") or "").strip()
    if status:
        if status not in L.STATUSES:
            dropped.append(f"status: {status!r} not a status")
        elif status == "vigente":
            dropped.append("status: «vigente» only from a print's «Vigente al» (code)")
        elif status == "non ancora in vigore" and not (L.verify_effective_date(frm_given, quote) and frm_given > time.strftime("%Y-%m-%d")):
            dropped.append("status: «non ancora in vigore» without a future date in the quote")
        elif not s or not quote_in(quote, s):
            dropped.append("status: quote not in passage")
        elif s.get("kind") == "date":
            dropped.append("status: read from a date passage, not a status passage")
        elif s["from"] != "properties" and not L.passage_in(s["passage"], loaded_texts):
            dropped.append("status: passage not in the loaded texts")
        elif ARTICLE_SELF.search(quote) and float(s.get("share") or 0) < REPEAT_SHARE:
            dropped.append("status: a note on one article, not repeated on the law's articles")
        elif not STATUS_VERB[status].search(quote):
            dropped.append(f"status: «{status}» with no such word in the quote")
        elif not whole_law(quote, s, cite):
            dropped.append("status: the quote does not speak of the law as a whole")
        else:
            out["status"] = status
            src = {"from": s["from"], "where": s["where"], "passage": s["passage"], "quote": quote}
            frm = str(reply.get("status_from") or "").strip()
            if frm:
                if L.verify_effective_date(frm, quote):
                    out["status_from"] = frm
                elif L.verify_date(frm, quote):
                    dropped.append("status_from: the date of a cited law, not the day the status runs from")
                else:
                    dropped.append("status_from: date not in quote")
            by = str(reply.get("replaced_by") or "").strip()
            if by:
                if L.verify_law(by, quote):
                    out["replaced_by"] = by
                else:
                    dropped.append("replaced_by: law not in quote")
            src["whole"] = whole_law(quote, s, cite)
            out["status_source"] = src
    return out, dropped


def quote_in(quote: str, cand: Dict[str, str]) -> bool:
    return L.quote_in(quote, cand["passage"])


def derive(doc: Dict[str, Any], secs: List[Dict[str, str]], later: Dict[Tuple[str, str], List[Dict[str, str]]],
           pdfs: Dict[str, str], use_model: bool, cites: Dict[str, Optional[Tuple[str, str]]]) -> Dict[str, Any]:
    path = pdfs.get(_norm_file(doc.get("file_name")))
    head, tail = pdf_pages(path) if path else ("", "")
    cite = cites.get(doc["name"])
    rec: Dict[str, Any] = {"pdf": os.path.basename(path) if path else "", "citation_read": "/".join(cite) if cite else ""}
    loaded_texts = [head, tail] + [(s.get("rubrica") or "") + " " + (s["text"] or "") for s in secs]
    vig, vig_passage = vigente_al(head)
    if vig:
        rec["text_as_of"] = vig
        rec["text_as_of_source"] = {"from": "document", "where": "document: first page (Vigente al)", "passage": vig_passage}
    own = own_candidates(doc, secs, cite, head, tail)
    others = [{"from": "later_law", "where": f"{x['doc']}, art. {x['section']}", "passage": x["passage"]}
              for x in (later.get(cite) or []) if x["doc"] != doc["name"]] if cite else []
    loaded_texts += [x["passage"] for x in others]
    status_cands = (own + others)[:MAX_CANDIDATES - 4]
    date_cands = [] if vig else as_of_candidates(doc, head)[:4]
    cands = date_cands + status_cands
    rec["candidates"] = len(cands)
    rec["candidate_passages"] = [f"P{i + 1} {c['where']}: {c['passage'][:160]}" for i, c in enumerate(cands)]
    if use_model and cands:
        reply = ask_model(doc, cite, cands)
        values, dropped = checked(reply, cands, loaded_texts, str(doc.get("file_name") or ""), cite)
        rec["model_reply"] = reply
        rec["dropped"] = dropped
        for k, v in values.items():
            if k.startswith("text_as_of") and vig:
                continue
            rec[k] = v
    if not rec.get("status") and vig:
        rec["status"] = "vigente"
        rec["status_source"] = {"from": "document", "where": "document: first page (Vigente al)", "passage": vig_passage,
                                "quote": vig_passage}
    return rec


def replaced_document(rec: Dict[str, Any], cites: Dict[str, Optional[Tuple[str, str]]]) -> str:
    want = L.citations_in(rec.get("replaced_by") or "")
    for name, c in cites.items():
        if c and c in want:
            return name
    return ""


def run(args) -> int:
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    import neo4j
    from src.rag.main import NEO4J_DATABASE, driver
    t0 = time.time()
    pdfs = pdf_index(args.pdf_dir or [])
    days = json.loads(Path(args.load_days).read_text(encoding="utf-8")).get("days") if args.load_days else {}
    with driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS) as session:
        docs = session.run(DOCS_QUERY).data()
        texts = {d["id"]: session.run(SECS_QUERY, id=d["id"]).data() for d in docs}
    statutes = [d for d in docs if not L.statute_kind(d["name"])]
    not_statutes = {d["name"]: L.statute_kind(d["name"]) for d in docs if L.statute_kind(d["name"])}
    cites = {d["name"]: L.own_citation(d, d["name"]) for d in statutes}
    later = later_index(statutes, texts)
    out: Dict[str, Any] = {}
    for d in statutes:
        if args.law and d["name"] != args.law:
            continue
        try:
            rec = derive(d, texts[d["id"]], later, pdfs, not args.no_model, cites)
        except Exception as exc:        # noqa: BLE001 -- one law's failure is recorded, the rest go on
            rec = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if rec.get("replaced_by"):
            rec["replaced_by_document"] = replaced_document(rec, cites)
        if days and d.get("hash") in days:
            rec["loaded_on"] = days[d["hash"]]
        out[d["name"]] = rec
        print(f"{d['name'][:60]:60} as_of={rec.get('text_as_of', ''):10} status={rec.get('status', ''):20} "
              f"from={rec.get('status_from', ''):10} by={str(rec.get('replaced_by', ''))[:30]}", flush=True)
    result = {"date": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - t0), "pdfs_matched":
              sum(1 for r in out.values() if r.get("pdf")), "laws": out, "not_statutes": not_statutes}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} laws, {len(not_statutes)} not statutes, {result['pdfs_matched']} PDFs matched; {args.out}")
    return 0


STORED = ("text_as_of", "status", "status_from", "replaced_by", "replaced_by_document", "loaded_on")

# 79.19.40.13 (item 1): a law's own application clause -- the whole law, from a date
OWN_APPLICATION = re.compile(
    r"(?:Le\s+disposizioni\s+del\s+presente\s+(?:testo\s+unico|decreto(?:\s+legislativo)?|codice)|Il\s+presente\s+"
    r"(?:testo\s+unico|decreto(?:\s+legislativo)?|codice))\s+(?:si\s+applica(?:no)?|ha(?:nno)?\s+effetto|"
    r"acquista(?:no)?\s+efficacia)\s*,?\s*(?:a\s+decorrere\s+)?dal(?:l['’])?\s*\(*\s*(\d{1,2}\s*°?\s*[a-z]+\s+\d{4})\s*\)*\s*\.",
    re.IGNORECASE)


def own_application(text: str) -> Dict[str, Any]:
    """The law's own application clause in its text: {status «non ancora in vigore», status_from, status_source} with
    the sentence as quote and passage -- kept only when the date is one the quote writes outside a citation; {} for
    none or for clauses giving different dates."""
    flat = " ".join(str(text or "").split())
    found = [(m.group(0), L.dates_in(m.group(1))) for m in OWN_APPLICATION.finditer(flat)]
    days = sorted({d[0] for _, d in found if d})
    if len(days) != 1:
        return {}
    quote = next(q for q, d in found if d and d[0] == days[0])
    if not L.verify_effective_date(days[0], quote):
        return {}
    return {"status": L.NOT_YET, "status_from": days[0],
            "status_source": {"from": "code", "where": "document: its own application clause", "passage": quote,
                              "quote": quote}}


def pdf_text(path: str) -> str:
    try:
        return subprocess.run(["pdftotext", path, "-"], capture_output=True, text=True, timeout=300).stdout
    except Exception:           # noqa: BLE001
        return ""


def sidecar_name(path: str) -> str:
    side = Path(path).with_suffix(".name")
    return side.read_text(encoding="utf-8-sig").strip() if side.exists() else Path(path).stem


def own_applications(paths: Sequence[str]) -> Dict[str, Any]:
    """{"date", "laws": {sidecar name: record}} for the PDFs with an application clause; the others listed «none»."""
    laws: Dict[str, Any] = {}
    none: List[str] = []
    for p in paths:
        rec = own_application(pdf_text(p))
        if rec:
            laws[sidecar_name(p)] = rec
        else:
            none.append(sidecar_name(p))
    return {"date": time.strftime("%Y-%m-%d"), "by": "scripts/law_currency.py --own-application", "laws": laws,
            "none": none}


def _entry(rec: Dict[str, Any]) -> Dict[str, Any]:
    entry = {k: rec.get(k, "") for k in STORED}
    source = {}
    if rec.get("text_as_of_source") and rec.get("text_as_of"):
        source["text_as_of"] = rec["text_as_of_source"]
    if rec.get("status_source") and rec.get("status"):
        source["status"] = rec["status_source"]
    entry["source"] = source
    return entry


def add(path: str, target: Path = ROOT / "data" / "corpus_expected.json") -> int:
    """The records of `path` into «currency», each replacing that law's record; every other record kept."""
    got = json.loads(Path(path).read_text(encoding="utf-8"))
    data = json.loads(target.read_text(encoding="utf-8"))
    currency = dict(data.get("currency") or {})
    for name, rec in (got.get("laws") or {}).items():
        currency[name] = _entry(rec)
    data["currency"] = dict(sorted(currency.items()))
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(got.get('laws') or {})} records added or replaced, {len(currency)} in all -> {target}")
    return 0


def apply(path: str, target: Path = ROOT / "data" / "corpus_expected.json") -> int:
    """The derived file into data/corpus_expected.json: «currency» per law (the stored fields and «source»: each
    value's passage), «not_statutes» {name: kind}."""
    got = json.loads(Path(path).read_text(encoding="utf-8"))
    data = json.loads(target.read_text(encoding="utf-8"))
    currency: Dict[str, Any] = {}
    before = data.get("currency") or {}
    for name, rec in sorted((got.get("laws") or {}).items()):
        entry = _entry(rec)
        old = before.get(name) or {}
        if not entry["status"] and ((old.get("source") or {}).get("status") or {}).get("from") == "code":
            for k in ("status", "status_from"):          # 79.19.40.13 (item 1): a code-read status the derivation lacks
                entry[k] = old.get(k, "")
            entry["source"]["status"] = old["source"]["status"]
        currency[name] = entry
    for name, old in before.items():                     # 79.19.40.13: a code-read record of a law not loaded yet
        if name not in currency and ((old.get("source") or {}).get("status") or {}).get("from") == "code":
            currency[name] = old
    data["currency"] = currency
    data["currency_derived"] = {"date": got.get("date"), "by": "scripts/law_currency.py"}
    data["not_statutes"] = dict(sorted((got.get("not_statutes") or {}).items()))
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(currency)} laws, {len(data['not_statutes'])} not statutes -> {target}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env")
    ap.add_argument("--pdf-dir", action="append")
    ap.add_argument("--load-days")
    ap.add_argument("--out")
    ap.add_argument("--law")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--apply")
    ap.add_argument("--own-application", nargs="+")
    ap.add_argument("--add")
    args = ap.parse_args(argv)
    if args.apply:
        return apply(args.apply)
    if args.add:
        return add(args.add)
    if args.own_application:
        if not args.out:
            ap.error("--own-application needs --out")
        got = own_applications(args.own_application)
        Path(args.out).write_text(json.dumps(got, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name, rec in got["laws"].items():
            print(f"{name}: {rec['status']} dal {rec['status_from']} -- «{rec['status_source']['quote']}»")
        for name in got["none"]:
            print(f"{name}: no application clause read")
        return 0
    if not args.out:
        ap.error("--out is required (or --apply FILE)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
