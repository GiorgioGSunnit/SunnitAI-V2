"""Issue spotting for narrative questions (round 3, item 2).

ISSUE_SPOTTING_ENABLED (default false). For a narrative / fact-pattern
question, one model call names the legal institutions at stake, each with the
article and the code or law that governs it; each code is resolved against the
real document names in Neo4j (not a fixed list, so "codice del consumo" or
"legge 392/1978" work when those documents exist), and each article is fetched
in that document, whatever the law hint: by its title (rubrica) when one holds
the institution's name, else by the model's number. On production (15 Oct) the
model named the right institutions with wrong numbers (rapina -> 625, estorsione
-> 607), so the title wins over the number. The fetched articles
then go through the applicability check (defensive_generation, item 3), and
the survivors are added tagged ISSUE_SPOTTING_SOURCE, protected like the
keyword (bm25) and cross-reference rows.

Used by the chat graph (node `issue_spotting`, after context_retrieval on
article_router's "pass" branch) and by the strategy pipeline (_select_articles),
whose own case analysis only knows six codes. Everything fails open: any error
adds nothing.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from . import feature_flags
from .ai_chat import _call_chat, parse_json_reply
from .article_suffix import SUFFIX, canonical_suffix
from .verbose_logger import vlog

logger = logging.getLogger(__name__)

ISSUE_SPOTTING_FLAG = "ISSUE_SPOTTING_ENABLED"
NARRATIVE_MIN_WORDS = 20
MAX_PROPOSALS = 8

# Every spelling, longest first, normalised by canonical_suffix (article_suffix.py).
_SUFFIX = SUFFIX
_ARTICLE = re.compile(rf"^\s*(?:art(?:icolo)?\.?\s*)?(\d+)(?:[\s-]*({_SUFFIX}))?\s*$", re.IGNORECASE)

_SPOT_SYSTEM = (
    "Sei un avvocato italiano. Leggi il caso e individua gli istituti giuridici in gioco: per ciascuno "
    "l'articolo che lo disciplina e il codice o la legge che lo contiene. Includi anche le qualificazioni "
    "alternative e le norme utili alla difesa. Rispondi SOLO con un array JSON, al massimo "
    f"{MAX_PROPOSALS} elementi, nessun altro testo:\n"
    '[{"institution": "<istituto>", "article": "<numero, con bis/ter se c\'è>", '
    '"code": "<nome del codice o della legge, come si scrive in italiano>"}]'
)

# Abbreviations a model writes for the codes, as the words the document names use.
_ABBREVIATIONS = [
    (r"^c\.?\s*p\.?\s*p\.?$|^cod\.?\s*proc\.?\s*pen\.?$", "codice di procedura penale"),
    (r"^c\.?\s*p\.?\s*c\.?$|^cod\.?\s*proc\.?\s*civ\.?$", "codice di procedura civile"),
    (r"^c\.?\s*p\.?$|^cod\.?\s*pen\.?$", "codice penale"),
    (r"^c\.?\s*c\.?$|^cod\.?\s*civ\.?$", "codice civile"),
    (r"^c\.?\s*d\.?\s*s\.?$", "codice della strada"),
    (r"^cod\.?\s*cons\.?$|^c\.?\s*cons\.?$", "codice del consumo"),
    (r"^cost\.?$", "costituzione"),
]
# Not codes or laws: commentaries, collective agreements and books (round 8,
# 19 Oct: "Manuale di diritto processuale penale" turned up in a resolved
# institution's article pool, its own article numbering mistaken for a
# code's) are never the target.
_NOT_A_LAW = re.compile(r"commentat|^\W*ccnl|fiscalit|manuale|trattato|dispens|prontuario|formulario",
                        re.IGNORECASE)
_STOP = {"del", "della", "dello", "dei", "delle", "di", "il", "la", "lo", "le", "gli", "n", "art", "nr"}
_TITLE_STOP = _STOP | {"per", "con", "dal", "dalla", "nel", "nella", "sul", "sulla", "nei", "una", "uno", "che",
                       "non", "alla", "allo", "agli", "alle", "dell", "nell", "sull", "dall", "all"}
_SECTION_ARTICLE = re.compile(rf"^\s*(?:art(?:icolo)?\.?\s*)?(\d+)(?:[\s_-]*({_SUFFIX})\b)?", re.IGNORECASE)


def is_narrative(text: str) -> bool:
    return len((text or "").split()) >= NARRATIVE_MIN_WORDS


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w/]+", " ", (text or "").lower()).split())


def _article(value) -> Optional[str]:
    m = _ARTICLE.match(str(value or ""))
    if not m:
        return None
    return f"{m.group(1)}-{canonical_suffix(m.group(2))}" if m.group(2) else m.group(1)


def spot_issues(text: str) -> List[Dict[str, str]]:
    """[{institution, article, code}] proposed by the model; [] on any failure."""
    try:
        raw = _call_chat([SystemMessage(content=_SPOT_SYSTEM), HumanMessage(content=text[:6000])], max_tokens=1000)
        proposals = parse_json_reply(raw)
    except Exception as exc:
        logger.warning("issue spotting: proposal call failed: %s", exc)
        return []
    out, seen = [], set()
    for p in proposals if isinstance(proposals, list) else []:
        if not isinstance(p, dict):
            continue
        number, code = _article(p.get("article")), str(p.get("code") or "").strip()
        if number and code and (number, code.lower()) not in seen:
            seen.add((number, code.lower()))
            out.append({"institution": str(p.get("institution") or "").strip(), "article": number, "code": code})
    return out[:MAX_PROPOSALS]


def _phrase(code: str) -> str:
    """A code or law name as the words document names use."""
    for pattern, words in _ABBREVIATIONS:
        if re.match(pattern, code.strip(), re.IGNORECASE):
            return words
    return _norm(code)


def _searchable(document: Dict[str, Any]) -> str:
    """The document's name and aliases; v79.12.5 (item 8): with its legal citation when data/corpus_expected.json maps
    its name exactly (corpus_laws.citation_of: «d.P.R. 309/1990» for «Testo Unico sugli Stupefacenti 2026») -- the
    printed text cites a special law so (corpus_laws.cite_titles), and a citation read back finds its document."""
    from . import corpus_laws
    cited = corpus_laws.citation_of(document["name"])
    # 79.19.40.8 (B1): and the law's aliases in data/corpus_expected.json («codice dell'ambiente» for the d.lgs. 152/2006)
    return _norm(" ".join([document["name"]] + list(document.get("aliases") or []) + ([cited] if cited else [])
                          + corpus_laws.aliases_of(document["name"])))


# 79.19.40.83 (3, LAW_TABLE_FETCH): a law cited by its number («d.lgs. 28/2010») or a table alias is the table's
# document (data/special_laws.json, data/corpus_expected.json: its archive names, in their order) -- never the other
# edition whose name happens to carry the number («Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025»);
# a law the table maps that no document holds is unresolved (not loaded yet); a number and year no table entry and no
# document carries is unresolved too, never a document matched on generic words. A document's own name is that
# document, as before.
LAW_TABLE_FLAG = "LAW_TABLE_FETCH"
_UNDECIDED = object()


def _table_document(code: str, documents: List[Dict[str, Any]]) -> Any:
    from . import corpus_laws, special_laws
    text = corpus_laws.norm(code)
    by_name = {corpus_laws.norm(d.get("name")): d for d in documents if d.get("name")}
    if not text or text in by_name:
        return _UNDECIDED
    names: List[str] = []
    law = special_laws.law_of(text)
    if law and law.get("archive_names"):
        names = [corpus_laws.norm(x) for x in law["archive_names"]]
    if not names:
        cited = corpus_laws.law_for(text)
        names = corpus_laws.archive_names(cited) if cited else []
    if names:
        return next((by_name[n] for n in names if n in by_name), None)
    number = re.search(r"\b(\d{1,4})\s*(?:/|del\s+|del\b|,\s*)\s*((?:19|20)\d{2})\b", _phrase(code))
    if number and not any(re.search(rf"\b{number.group(1)}\b", _searchable(d))
                          and re.search(rf"\b{number.group(2)}\b", _searchable(d)) for d in documents if d.get("name")):
        return None
    return _UNDECIDED


def resolve_code(code: str, documents: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The document a code or law name refers to, from the real document names
    (and their aliases); None when nothing matches clearly. The phrase matches
    whole words: "l" is not "Legge sul divorzio" (v37: art. 21-nonies "L. 241/1990"),
    "cod" not "Codice antimafia", "si" not "Sicurezza Urbana".

    "c.p." / "codice penale" -> the document whose name contains "codice
    penale" (not "codice di procedura penale", not a commentary); "legge
    392/1978" / "L. n. 392 del 1978" -> a document naming both 392 and 1978.
    79.19.40.83 (3, LAW_TABLE_FETCH): the table's document first (_table_document).
    """
    if feature_flags.enabled(LAW_TABLE_FLAG):
        got = _table_document(code, documents)
        if got is not _UNDECIDED:
            return got
    phrase = _phrase(code)
    laws = [d for d in documents if d.get("name") and not _NOT_A_LAW.search(d["name"])]
    searchable = _searchable

    number = re.search(r"\b(\d{1,4})\s*(?:/|del\s+|del\b|,\s*)\s*((?:19|20)\d{2})\b", phrase)
    if number:   # a law's number and year; if no name carries them, try the words
        n, year = number.group(1), number.group(2)
        hits = [d for d in laws if re.search(rf"\b{n}\b", searchable(d)) and re.search(rf"\b{year}\b", searchable(d))]
        if hits:
            return min(hits, key=lambda d: len(d["name"]))

    hits = [d for d in laws if phrase and f" {phrase} " in f" {searchable(d)} "]
    if hits:
        starts = [d for d in hits if _norm(d["name"]).startswith(phrase)]
        return min(starts or hits, key=lambda d: len(d["name"]))
    words = {w for w in phrase.split() if w.isalpha() and w not in _STOP and len(w) > 2 and w != "lgs"}
    if len(words) < 2:
        return None
    scored = [(len(words & set(searchable(d).split())), d) for d in laws]
    best = max((s for s, _ in scored), default=0)
    if best < max(2, round(0.75 * len(words))):
        return None
    return min((d for s, d in scored if s == best), key=lambda d: len(d["name"]))


# Words that name no act: "art. 927 del codice", "art. 3 della legge".
_GENERIC_ACT_WORDS = {"codice", "legge", "leggi", "decreto", "legislativo", "testo", "unico", "norme", "norma",
                      "disposizioni", "disciplina", "generale", "generali", "sul", "sulla", "sui", "sulle",
                      "per", "con", "nel", "nella", "dal", "dalla", "alla", "allo"}


def _content_words(text: str) -> set:
    return {w for w in text.split() if w.isalpha() and len(w) > 2 and w not in _STOP and w not in _GENERIC_ACT_WORDS}


def names_document(code: str, document: Dict[str, Any]) -> bool:
    """Do these words, read after an article number, really name the document? Its law number and year; or every
    word of the phrase in it and either two such words or the document's whole name ("legge sul divorzio", "codice
    antimafia"). "codice", "legge sul" and "sicurezza" name nothing."""
    phrase, searchable = _phrase(code), f" {_searchable(document)} "
    number = re.search(r"\b(\d{1,4})\s*(?:/|del\s+|del\b|,\s*)\s*((?:19|20)\d{2})\b", phrase)
    if number:
        return f" {number.group(1)} " in searchable.replace("/", " ") and f" {number.group(2)} " in searchable.replace("/", " ")
    words = _content_words(phrase)
    if not words or not all(f" {w} " in searchable for w in words):
        return False
    return len(words) >= 2 or _content_words(_norm(document["name"])) <= words \
        or any(_norm(a) == phrase for a in document.get("aliases") or [])


def cited_document(code: str, documents: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The document these words really name (names_document): resolve_code's, else the shortest law they name; or None."""
    doc = resolve_code(code, documents)
    if doc and names_document(code, doc):
        return doc
    named = [d for d in documents if d.get("name") and not _NOT_A_LAW.search(d["name"]) and names_document(code, d)]
    return min(named, key=lambda d: len(d["name"])) if named else None


def fetch_article(session, doc_id: str, number: str, visibility: str = "", **params) -> List[Dict[str, Any]]:
    """The article's canonical row with its real text (article_text.fetch_article: "N.0.0" unless it holds
    only its date in force, else the bare "N", else the commi joined), else its dot fragments ("N.1", "N.2"),
    never another article that merely starts with the same digits."""
    from .article_text import fetch_article as shared_fetch

    return shared_fetch(session, doc_id, number, visibility, **params)


def _stems(text: str) -> set:
    """Content words cut to five letters, so "lesioni personali" meets
    "Lesione personale" and word order doesn't matter."""
    return {w[:5] for w in _norm(text).split() if w.isalpha() and len(w) > 2 and w not in _TITLE_STOP}


_TITLE_FIELDS = {"title", "titolo_articolo"}

# Round 6, 19 Oct: the CONTAINS scan below is an unindexed full-document
# property scan, run per stem per field per institution (up to 2*(1+len(
# parole_chiave)) times in _resolve_institution's title-match loop) --
# a plausible contributor to c3's 70s/189s/>400s(timeout) latency spread.
# "CREATE FULLTEXT INDEX section_title_fulltext IF NOT EXISTS FOR (s:Section)
# ON EACH [s.titolo_articolo, s.title]" turns it into a term-dictionary
# lookup instead. Used when present, falling back to the scan when not (the
# index doesn't exist until that statement is run on prod) -- see
# _title_fulltext_rows.
_TITLE_FULLTEXT_INDEX = "section_title_fulltext"


def _title_fulltext_rows(session, doc_id: str, stems: set, field: str, visibility: str, **params):
    """Candidate rows from _TITLE_FULLTEXT_INDEX, or None if it doesn't
    exist yet (or the call fails for any other reason) -- the caller then
    falls back to the CONTAINS scan rather than treating "no index" as "no
    match". A prefix wildcard per stem, field-qualified since titolo_
    articolo and title share one index, approximates the scan's CONTAINS
    semantics; article_by_title's own stems-subset check below re-verifies
    every row this returns exactly, the same way it already does for the
    scan's rows, so a looser Lucene match can only cost recall, never
    correctness."""
    lucene = " ".join(f"+{field}:{w}*" for w in sorted(stems))
    try:
        return session.run(
            "CALL db.index.fulltext.queryNodes($index, $lucene) YIELD node "
            "MATCH (d:Document)-[:CONTAINS]->(node) WHERE d.id = $doc_id "
            + (f"AND {visibility} " if visibility else "")
            + f"RETURN DISTINCT node.name AS name, node.{field} AS title LIMIT 50",
            index=_TITLE_FULLTEXT_INDEX, lucene=lucene, doc_id=doc_id, **params,
        ).data()
    except Exception as exc:
        logger.info("title fulltext index unavailable, falling back to a CONTAINS scan: %s", exc)
        return None


def article_by_title(session, doc_id: str, institution: str, visibility: str = "", *,
                     field: str = "title", **params) -> Optional[str]:
    """The number of the article whose title (rubrica) holds every content
    word of the institution's name, with the fewest other words: "Rapina" ->
    628, "legittima difesa" -> 52 ("Difesa legittima"), "lesioni personali" ->
    582, not 590 ("Lesioni personali colpose"). A one-word name needs a title of
    exactly that word, a longer one allows two other words. None otherwise.

    field: "title" (default — today's s.title, which may be LLM-generated)
    or "titolo_articolo" (the parser's own official rubrica, set on ingestion
    — see BE §7.1 — and populated only on documents already re-ingested
    under it). Restricted to these two known Section properties: field is
    interpolated into the Cypher text below, so it must never come from
    anything other than this fixed set."""
    if field not in _TITLE_FIELDS:
        raise ValueError(f"article_by_title: unsupported field {field!r}")
    stems = _stems(institution)
    if not stems:
        return None
    rows = _title_fulltext_rows(session, doc_id, stems, field, visibility, **params)
    if rows is None:
        rows = session.run(
            "MATCH (d:Document)-[:CONTAINS]->(s:Section) "
            f"WHERE d.id = $doc_id AND ALL(w IN $stems WHERE toLower(coalesce(s.{field}, '')) CONTAINS w) "
            + (f"AND {visibility} " if visibility else "")
            + f"RETURN DISTINCT s.name AS name, s.{field} AS title LIMIT 50",
            doc_id=doc_id, stems=sorted(stems), **params,
        ).data()
    best = None
    for r in rows:
        m = _SECTION_ARTICLE.match(str(r.get("name") or ""))
        title_stems = _stems(r.get("title") or "")
        if not m or not stems <= title_stems:
            continue
        extra = len(title_stems - stems)
        if extra > (0 if len(stems) == 1 else 2):
            continue
        number = f"{m.group(1)}-{canonical_suffix(m.group(2))}" if m.group(2) else m.group(1)
        key = (extra, len(r.get("title") or ""), int(m.group(1)))
        if best is None or key < best[0]:
            best = (key, number)
    return best[1] if best else None


def _article_tag(number: str, doc_name: str) -> tuple:
    """(number, code) as the strategy pipeline tags rows: "c.p." for the
    Codice Penale, the document's own name for any other law."""
    from .defensive_generation import _CODE_PREFIXES
    for abbr, prefix in sorted(_CODE_PREFIXES.items(), key=lambda kv: -len(kv[1])):
        if doc_name.lower().startswith(prefix.lower()):
            return (number, abbr)
    return (number, doc_name)


def spotted_rows(session, documents: List[Dict[str, Any]], text: str, existing: List[Dict[str, Any]],
                 visibility: str = "", **params) -> List[Dict[str, Any]]:
    """The proposed articles that exist, pass the applicability check and are
    not already among `existing` (same document and section name)."""
    from .defensive_generation import _filter_applicable_articles
    from .nodes.cypher import ISSUE_SPOTTING_SOURCE

    proposals = spot_issues(text)
    have = {((r.get("d") or {}).get("id"), (r.get("s") or {}).get("name")) for r in existing}
    unresolved, missing, fetched, by_title = [], [], [], []
    for p in proposals:
        doc = resolve_code(p["code"], documents)
        if not doc:
            unresolved.append(f"art. {p['article']} {p['code']}")
            continue
        number = article_by_title(session, doc["id"], p["institution"], visibility, **params)
        rows = fetch_article(session, doc["id"], number, visibility, **params) if number else []
        if rows:
            by_title.append(f"{p['institution']}: {p['article']} -> {number}")
        else:
            number = p["article"]
            rows = fetch_article(session, doc["id"], number, visibility, **params)
        if not rows:
            missing.append(f"art. {number} {doc['name']}")
        for row in rows:
            key = ((row.get("d") or {}).get("id"), (row.get("s") or {}).get("name"))
            if key in have:
                continue
            have.add(key)
            row["_source"] = ISSUE_SPOTTING_SOURCE
            row["_article"] = _article_tag(number, doc["name"])
            row["_institution"] = p["institution"]
            fetched.append(row)
    checked = _filter_applicable_articles(text, "", fetched) if fetched else []
    vlog("issue_spotting", {
        "proposals": [f"{p['institution']}: art. {p['article']} {p['code']}" for p in proposals],
        "by_title": by_title, "unresolved": unresolved, "not_found": missing,
        "fetched": [f"art. {r['_article'][0]} {r['_article'][1]}" for r in fetched],
        "dropped_by_check": [f"art. {r['_article'][0]} {r['_article'][1]}" for r in fetched if r not in checked],
        "added": len(checked),
    })
    return checked


def issue_spotting(state: Dict[str, Any], driver, database: str) -> Dict[str, Any]:
    """Graph node: adds the spotted articles to raw_result. A no-op unless
    ISSUE_SPOTTING_ENABLED, for comparisons and for short questions."""
    if not feature_flags.enabled(ISSUE_SPOTTING_FLAG) or state.get("is_comparison"):
        return {}
    query = state.get("query") or ""
    if not is_narrative(query):
        return {}
    try:
        from .answer_processing import _visibility_filter
        from .doc_lookup import _fetch_doc_names
        documents = _fetch_doc_names(driver, database)
        existing = list(state.get("raw_result") or [])
        with driver.session(database=database) as session:
            added = spotted_rows(session, documents, query, existing, _visibility_filter(),
                                 user_id=state.get("user_id") or "", tenant_id=state.get("tenant_id") or "")
    except Exception as exc:
        logger.warning("issue spotting failed, nothing added: %s", exc)
        return {}
    return {"raw_result": existing + added} if added else {}
