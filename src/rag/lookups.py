"""Neo4j lookup strategies: B-tree, full-text, and vector search."""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Pattern, Set, Tuple

from neo4j.exceptions import Neo4jError

from . import embedding_config
from .ai_chat import embedding_model, _embed_query_with_prefix
from .lookup_indexes import (
    BTREE_LOOKUPS,
    FULLTEXT_INDEXES,
    VECTOR_K,
)
from .utils import canonical_name
from .verbose_logger import vlog

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & patterns
# ---------------------------------------------------------------------------

DEFAULT_FULLTEXT_LIMIT = 3
GENERIC_REFERENCE_PATTERN = re.compile(r"\bno\.?\b", re.IGNORECASE)
_AL_PREFIX_PATTERN = re.compile(r"^al[\s\-]+", re.IGNORECASE)

LEGAL_ACT_TYPE_ALIASES: Dict[str, str] = {
    "decree": "Decree",
    "amiri decree": "Decree",
    "emiri decree": "Decree",
    "decree law": "DecreeLaw",
    "decision": "Decision",
    "ministerial resolution": "MinisterialResolution",
    "committee resolution": "CommitteeResolution",
    "regulation": "Regulation",
}

# Thresholds for token-ID question vectors (EMBEDDING_QUERY_MODE=token_ids). In
# text mode the migrated indexes use embedding_config.TEXT_MODE_INDEX_SETTINGS
# instead (see _index_config); keys are always the base index names.
VECTOR_INDEX_SETTINGS: Dict[str, Dict[str, Any]] = {
    "company_embeddings": {"k": 1, "min_score": 0.35},
    "legalparty_embeddings": {"k": 1, "min_score": 0.35},
    "institution_embeddings": {"k": 1, "min_score": 0.3},
    "legalact_embeddings": {"k": 2, "min_score": 0.3},
    "document_embeddings": {"min_score": 0.25},
    "section_embeddings": {"k": 30, "min_score": 0.25},
    "courtcase_embeddings": {"k": 5, "min_score": 0.3},
    "tender_embeddings": {"k": 2, "min_score": 0.28},
    "contract_embeddings": {"k": 2, "min_score": 0.28},
    "penalty_embeddings": {"k": 1, "min_score": 0.32},
    "award_embeddings": {"k": 2, "min_score": 0.28},
    "commentato_section_embeddings": {"k": 3, "min_score": 0.72},
    "fiscalita_section_embeddings": {"k": 3, "min_score": 0.72},
    "ccnl_section_embeddings": {"k": 5, "min_score": 0.3},
}

LABEL_VECTOR_HINTS: Dict[str, List[str]] = {
    "LegalAct": ["legalact_embeddings"],
    "Resolution": ["legalact_embeddings"],
    "Institution": ["institution_embeddings"],
    "Company": ["company_embeddings"],
    "Person": ["person_embeddings"],
    "Court": ["court_embeddings"],
    "CourtCase": ["courtcase_embeddings"],
    "LegalParty": ["legalparty_embeddings"],
    "Tender": ["tender_embeddings"],
    "Award": ["award_embeddings"],
    "Contract": ["contract_embeddings"],
    "ChangeOrder": ["changeorder_embeddings"],
    "Auction": ["auction_embeddings"],
    "Penalty": ["penalty_embeddings"],
    "Meeting": ["document_embeddings"],
    "Article": ["article_embeddings"],
    "Section": ["section_embeddings"],
    "Clause": ["clause_embeddings"],
    "Document": ["document_embeddings"],
    "Complaint": ["complaint_embeddings"],
    "Vote": ["vote_embeddings"],
    "Correction": ["correction_embeddings"],
    "Addendum": ["addendum_embeddings"],
    "Topic": ["topic_embeddings"],
}

DEFAULT_VECTOR_INDEXES = ["document_embeddings"]


@lru_cache(maxsize=64)
def _cached_embed_query(text: str) -> tuple:
    """Embed text and cache the result. Returns a tuple (hashable) for LRU cache compatibility."""
    return tuple(_embed_query_with_prefix(text))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedLegalAct:
    act_type: str
    act_number: int
    act_year: int


@dataclass
class EntityLookupHints:
    allowed_labels: Optional[Set[str]]
    vector_indexes: List[str]
    fulltext_indexes: List[str]
    fulltext_limit: int
    legal_act: Optional[ParsedLegalAct]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _strip_al_prefix(value: str) -> str:
    return _AL_PREFIX_PATTERN.sub("", value).strip()


def _build_btree_candidates(value: str, property_name: str) -> List[str]:
    raw = (value or "").strip()
    if not raw:
        return []

    candidates: List[str] = []
    seen: Set[str] = set()

    def _add(candidate: Optional[str]) -> None:
        if not candidate:
            return
        lowered = candidate.lower()
        if lowered and lowered not in seen:
            seen.add(lowered)
            candidates.append(lowered)

    _add(raw)

    if property_name in {"normalized_name"}:
        canonical = canonical_name(raw)
        _add(canonical)
        if canonical:
            _add(canonical.replace("-", " "))
            _add(_strip_al_prefix(canonical))
            sans_hyphen = canonical.replace("-", " ")
            _add(_strip_al_prefix(sans_hyphen))

    return candidates


def _unique_preserve_order(values: Iterable) -> List[str]:
    return list(dict.fromkeys(values))


def _normalize_numeric_token(token: Optional[str]) -> Optional[int]:
    if token is None:
        return None
    cleaned = re.sub(r"[^0-9]", "", token)
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def _build_legal_act_patterns(keyword: str) -> List[Pattern[str]]:
    escaped = re.escape(keyword)
    return [
        re.compile(
            rf"{escaped}\s*(?:no\.?|number)?\s*(?P<number>[0-9()]+)\s*/\s*(?P<year>\d{{4}})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"{escaped}\s*(?:no\.?|number)?\s*(?P<number>[0-9()]+)\s+(?:of|for\s+the\s+year|for\s+year|year)\s*(?P<year>\d{{4}})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"{escaped}\s*(?:no\.?|number)?\s*(?P<number>[0-9()]+)\s*\(?(?P<year>\d{{4}})\)?",
            re.IGNORECASE,
        ),
    ]


def _parse_legal_act_reference(text: str) -> Optional[ParsedLegalAct]:
    candidate = text.strip()
    if not candidate:
        return None
    lowered = candidate.lower()
    for keyword, normalized_type in LEGAL_ACT_TYPE_ALIASES.items():
        if keyword not in lowered:
            continue
        for pattern in _build_legal_act_patterns(keyword):
            match = pattern.search(candidate)
            if not match:
                continue
            number = _normalize_numeric_token(match.group("number"))
            year = _normalize_numeric_token(match.group("year"))
            if number is None or year is None:
                continue
            return ParsedLegalAct(
                act_type=normalized_type,
                act_number=number,
                act_year=year,
            )
    return None


# ---------------------------------------------------------------------------
# Entity hint computation
# ---------------------------------------------------------------------------

def compute_entity_hints(entity: str) -> EntityLookupHints:
    normalized = entity.strip()
    lowered = normalized.lower()

    allowed_labels: Set[str] = set()
    vector_indexes: List[str] = []
    fulltext_indexes: List[str] = []
    fulltext_limit = DEFAULT_FULLTEXT_LIMIT

    def add_label_hint(label: str) -> None:
        allowed_labels.add(label)
        vector_indexes.extend(LABEL_VECTOR_HINTS.get(label, []))

    legal_act = _parse_legal_act_reference(normalized)
    if legal_act:
        add_label_hint("LegalAct")
        fulltext_indexes.append("legal_text_keywords")
        fulltext_limit = min(fulltext_limit, 2)

    if any(
        keyword in lowered
        for keyword in ("decree", "decision", "regulation", "resolution", "law")
    ):
        add_label_hint("LegalAct")
        if "resolution" in lowered:
            add_label_hint("Resolution")
        fulltext_indexes.append("legal_text_keywords")

    if "bank" in lowered:
        add_label_hint("Institution")
        fulltext_indexes.extend(["entity_names", "legal_text_keywords"])

    if re.search(
        r"\b(ministry|authority|agency|commission|council|committee|department)\b",
        lowered,
    ):
        add_label_hint("Institution")
        fulltext_indexes.append("entity_names")

    if re.search(r"\b(company|co\.?|corp|corporation|ltd|inc|holding)\b", lowered):
        add_label_hint("Company")
        fulltext_indexes.append("entity_names")

    if "court" in lowered:
        add_label_hint("Court")
        fulltext_indexes.append("entity_names")

    if re.search(r"court case|case\s+no\.", lowered):
        add_label_hint("CourtCase")
        fulltext_indexes.append("legal_text_keywords")

    if "tender" in lowered:
        add_label_hint("Tender")
        fulltext_indexes.append("event_keywords")

    if "contract" in lowered:
        add_label_hint("Contract")
        fulltext_indexes.append("event_keywords")

    if "penalty" in lowered:
        add_label_hint("Penalty")
        fulltext_indexes.append("event_keywords")

    if "auction" in lowered:
        add_label_hint("Auction")
        fulltext_indexes.append("event_keywords")

    if "award" in lowered:
        add_label_hint("Award")
        fulltext_indexes.append("event_keywords")

    if "meeting" in lowered or "session" in lowered:
        add_label_hint("Meeting")
        fulltext_indexes.append("event_keywords")

    if re.search(r"\barticle\s+\d+", lowered):
        add_label_hint("Article")
        fulltext_indexes.append("legal_text_keywords")

    if re.search(r"\bsection\s+\d+", lowered):
        add_label_hint("Section")
        fulltext_indexes.append("legal_text_keywords")

    if re.search(r"\bclause\s+\d+", lowered):
        add_label_hint("Clause")
        fulltext_indexes.append("legal_text_keywords")

    if not vector_indexes:
        vector_indexes = list(DEFAULT_VECTOR_INDEXES)
    else:
        vector_indexes = _unique_preserve_order(vector_indexes)

    if not fulltext_indexes:
        fulltext_indexes = ["entity_names", "legal_text_keywords", "event_keywords"]

    fulltext_indexes = [
        index
        for index in _unique_preserve_order(fulltext_indexes)
        if index in FULLTEXT_INDEXES
    ]

    if GENERIC_REFERENCE_PATTERN.search(normalized) and not any(
        keyword in lowered
        for keyword in ("decree", "decision", "regulation", "resolution", "law")
    ):
        fulltext_indexes = [idx for idx in fulltext_indexes if idx != "entity_names"]

    if allowed_labels and "LegalAct" in allowed_labels:
        fulltext_indexes = [
            idx
            for idx in fulltext_indexes
            if idx != "entity_names" or "Institution" in allowed_labels
        ]

    return EntityLookupHints(
        allowed_labels=allowed_labels or None,
        vector_indexes=vector_indexes,
        fulltext_indexes=fulltext_indexes,
        fulltext_limit=fulltext_limit,
        legal_act=legal_act,
    )


# ---------------------------------------------------------------------------
# Neo4j lookup functions
# ---------------------------------------------------------------------------

def legal_act_lookup(
    session, parsed: Optional[ParsedLegalAct]
) -> Iterable[Dict[str, Any]]:
    if not parsed:
        return []

    logger.debug(
        "Deterministic LegalAct lookup",
        extra={
            "act_type": parsed.act_type,
            "act_number": parsed.act_number,
            "act_year": parsed.act_year,
        },
    )

    queries: List[Tuple[str, Dict[str, Any]]] = [
        (
            (
                "MATCH (n:LegalAct) "
                "WHERE n.act_type = $act_type "
                "AND n.act_number = $act_number "
                "AND n.act_year = $act_year "
                "RETURN elementId(n) AS element_id, labels(n) AS labels"
            ),
            {
                "act_type": parsed.act_type,
                "act_number": parsed.act_number,
                "act_year": parsed.act_year,
            },
        ),
        (
            (
                "MATCH (n:LegalAct) "
                "WHERE n.act_type = $act_type "
                "AND toString(n.act_number) = $act_number "
                "AND toString(n.act_year) = $act_year "
                "RETURN elementId(n) AS element_id, labels(n) AS labels"
            ),
            {
                "act_type": parsed.act_type,
                "act_number": str(parsed.act_number),
                "act_year": str(parsed.act_year),
            },
        ),
    ]

    seen_ids: Set[str] = set()
    for query, params in queries:
        try:
            records = session.run(query, **params)
        except Neo4jError as exc:
            logger.warning(
                "LegalAct deterministic lookup failed",
                extra={"params": params, "error": str(exc)},
            )
            continue
        for record in records:
            element_id = record["element_id"]
            if element_id in seen_ids:
                continue
            seen_ids.add(element_id)
            yield {
                "element_id": element_id,
                "labels": record["labels"],
                "source": "legalact:key",
            }


def btree_lookup(
    session, value: str, *, allowed_labels: Optional[Set[str]] = None
) -> Iterable[Dict[str, Any]]:
    for config in BTREE_LOOKUPS:
        if allowed_labels and config.label not in allowed_labels:
            continue
        candidates = _build_btree_candidates(value, config.property)
        if not candidates:
            continue
        query = (
            f"MATCH (n:{config.label}) "
            f"WHERE toLower(n.{config.property}) IN $candidates "
            "RETURN elementId(n) AS element_id, labels(n) AS labels"
        )
        try:
            records = session.run(query, candidates=candidates)
        except Neo4jError as exc:
            logger.warning(
                "B-tree lookup failed",
                extra={
                    "entity": value,
                    "label": config.label,
                    "property": config.property,
                    "error": str(exc),
                },
            )
            continue
        for record in records:
            yield {
                "element_id": record["element_id"],
                "labels": record["labels"],
                "source": "btree",
            }


def fulltext_lookup(
    session,
    value: str,
    *,
    indexes: Optional[List[str]] = None,
    limit: int = DEFAULT_FULLTEXT_LIMIT,
    allowed_labels: Optional[Set[str]] = None,
) -> Iterable[Dict[str, Any]]:
    limit_value = max(1, limit)
    indexes_to_use = indexes or FULLTEXT_INDEXES
    matches: List[Dict[str, Any]] = []
    for index_name in indexes_to_use:
        label_clause = (
            "WHERE any(label IN labels(node) WHERE label IN $labels) "
            if allowed_labels
            else ""
        )
        query = (
            "CALL db.index.fulltext.queryNodes($index, $text) "
            "YIELD node, score "
            f"{label_clause}"
            "RETURN elementId(node) AS element_id, labels(node) AS labels, score "
            "ORDER BY score DESC, element_id "
            f"LIMIT {limit_value}"
        )
        params: Dict[str, Any] = {"index": index_name, "text": value}
        if allowed_labels:
            params["labels"] = list(allowed_labels)
        try:
            records = session.run(query, **params)
        except Neo4jError as exc:
            logger.warning(
                "Full-text lookup failed",
                extra={
                    "entity": value,
                    "index": index_name,
                    "error": str(exc),
                },
            )
            continue
        matches.extend(
            {
                "element_id": record["element_id"],
                "labels": record["labels"],
                "source": f"fulltext:{index_name}",
                "score": record.get("score"),
            }
            for record in records
        )
    return matches


def _sanitize_fulltext_query(query: str) -> str:
    """Remove Lucene special characters that cause fulltext parse errors."""
    sanitized = re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', ' ', query)
    sanitized = re.sub(r'\s+', ' ', sanitized).strip()
    return sanitized[:200]


def bm25_lookup(query: str, driver, database: str, k: int = 15) -> List[tuple]:
    """BM25 fulltext search on Section.plain_text using Neo4j fulltext index.

    Returns List[Tuple[str, float]] of (element_id, score) ordered by score desc.
    """
    search_text = _sanitize_fulltext_query(query)
    try:
        with driver.session(database=database) as session:
            result = session.run(
                'CALL db.index.fulltext.queryNodes("section_fulltext", $search_text, {limit: $k}) '
                "YIELD node, score "
                "RETURN elementId(node) AS eid, score "
                "ORDER BY score DESC, eid",
                search_text=search_text,
                k=k,
            )
            hits = [(r["eid"], r["score"]) for r in result]
    except Neo4jError as exc:
        logger.warning("BM25 lookup failed: %s", exc)
        hits = []
    vlog("bm25_search", {"query_length": len(query), "results_found": len(hits)})
    return hits


# Text mode, migrated indexes: the corpus holds exact duplicate Section nodes
# (same document, name and text; up to 7 copies). With working vectors the
# copies score identically and fill the top k, so k x 8 candidates (at most
# 240) are fetched, one node per (document id, section name) is kept, and the
# list is cut back to k. 2026-10-15: raised from k x 4 (cap 200) — on
# Codice Penale, 4x still let duplicate copies of a handful of articles fill
# the fetched pool, leaving no room for other articles to surface at all
# (not merely duplicated); the cap rose with it so k=30 (section_embeddings)
# still gets its full 8x (240), not a factor shrunk back down by the cap.
_DEDUP_FETCH_FACTOR = 8
_DEDUP_FETCH_CAP = 240


def _deduplicates(index: str) -> bool:
    return embedding_config.text_mode() and index in embedding_config.MIGRATED_INDEXES


def _distinct_sections(records: List[Dict[str, Any]], k: int, min_score: Optional[float]) -> Tuple[list, int]:
    """(record, key) pairs, best first: below-threshold records dropped, one
    record per (document id, section name), at most k; and how many copies were
    dropped. A record without a document or a name has no key and is kept."""
    kept: List[Tuple[Dict[str, Any], Optional[tuple]]] = []
    seen: Set[tuple] = set()
    dropped = 0
    for record in sorted(records, key=lambda r: -(r.get("score") or 0)):
        score = record.get("score")
        if min_score is not None and score is not None and score < min_score:
            continue
        key = (record["doc_id"], record["name"]) if record.get("doc_id") and record.get("name") else None
        if key is not None:
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
        kept.append((record, key))
        if len(kept) == k:
            break
    return kept, dropped


def merge_vector_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The vector matches of several searches (query variants, a second
    document) as one list: in text mode one match per section, i.e. per
    (document id, section name), or per node when it has no such key. The
    best-scoring copy is kept with the sources of every copy and search that
    found it ("sources"; "source" stays the best copy's). Token-ID mode: the
    list unchanged."""
    if not embedding_config.text_mode():
        return matches
    merged: Dict[Any, Dict[str, Any]] = {}
    for match in matches:
        key = match.get("dedup_key") or ("element", match["element_id"])
        sources = set(match.get("sources") or [match.get("source", "context")])
        current = merged.get(key)
        if current is None:
            merged[key] = {**match, "sources": sorted(sources)}
            continue
        sources |= set(current["sources"])
        score, best = match.get("score"), current.get("score")
        if score is not None and (best is None or score > best):
            merged[key] = {**match, "sources": sorted(sources)}
        else:
            current["sources"] = sorted(sources)
    return list(merged.values())


def _index_config(index: str, index_settings: Optional[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """k and min_score for a base index name. In text mode the migrated indexes
    always use the text-mode thresholds, whatever the caller passes: the
    token-ID ones (0.25, 0.72) mean nothing for plain-text vectors, and the
    dottrina searches pass no settings at all."""
    if embedding_config.text_mode() and index in embedding_config.TEXT_MODE_INDEX_SETTINGS:
        return embedding_config.TEXT_MODE_INDEX_SETTINGS[index]
    return (index_settings or {}).get(index, {})


def vector_lookup(
    session,
    value: str,
    *,
    indexes: List[str],
    index_settings: Optional[Dict[str, Dict[str, Any]]] = None,
    k: int = VECTOR_K,
    source_prefix: str = "vector",
    doc_id: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    """Vector search on each index, given by its base name: the index actually
    queried, the vector property and the thresholds come from embedding_config."""
    try:
        embedding = list(_cached_embed_query(value))
    except Exception as exc:
        logger.warning(
            "Embedding generation failed: %s",
            exc,
            extra={"value": value, "error": str(exc)},
        )
        return []

    index_filter = (
        "CALL db.index.vector.queryNodes($index, $k, $embedding) "
        "YIELD node, score "
        "WHERE NOT ("
        "  ('LegalAct' IN labels(node) AND (node.name IS NULL OR node.name = '' OR node.name IN ['string', 'Fonte non classificata']))"
        "  OR ('Section' IN labels(node) AND (node.plain_text IS NULL OR node.plain_text = ''))"
        ") "
    )
    query = index_filter + "RETURN elementId(node) AS element_id, labels(node) AS labels, score ORDER BY score DESC, element_id"
    # Text mode, migrated indexes: the same search plus each node's document id
    # and name, the key that tells duplicate copies apart (_distinct_sections).
    keyed_query = (
        index_filter
        + "OPTIONAL MATCH (d:Document)-[:CONTAINS]->(node) "
        "WITH node, score, head(collect(d.id)) AS doc_id "
        "RETURN elementId(node) AS element_id, labels(node) AS labels, score, doc_id, "
        "node.name AS name ORDER BY score DESC, doc_id, name, element_id"
    )
    # When the target document is already known, skip the global ANN index
    # (which ranks across all documents and can bury a small document's
    # sections below the global top-k) and rank that document's own sections
    # directly. Only applies to Section-backed indexes — the query walks
    # Document-[:CONTAINS]->Section, so it has no meaning for indexes over
    # other labels (Document, LegalAct, Penalty, CourtCase, ...).
    # A property name can't be a Cypher parameter; VECTOR_PROPERTY is checked to
    # be a plain identifier when the config is read.
    prop = embedding_config.VECTOR_PROPERTY
    doc_scoped_query = (
        "MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(s:Section) "
        f"WHERE s.{prop} IS NOT NULL "
        f"WITH s, vector.similarity.cosine(s.{prop}, $embedding) AS score "
        "WHERE score >= $min_score "
        "RETURN elementId(s) AS element_id, score "
        "ORDER BY score DESC, element_id LIMIT $k"
    )
    keyed_doc_scoped_query = (
        "MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(s:Section) "
        f"WHERE s.{prop} IS NOT NULL "
        f"WITH d, s, vector.similarity.cosine(s.{prop}, $embedding) AS score "
        "WHERE score >= $min_score "
        "RETURN elementId(s) AS element_id, score, d.id AS doc_id, s.name AS name "
        "ORDER BY score DESC, doc_id, name LIMIT $k"
    )
    matches: List[Dict[str, Any]] = []
    for index in indexes:
        if not embedding_config.searched(index):   # token-ID vectors, in text mode
            continue
        config = _index_config(index, index_settings)
        k_value = max(1, int(config.get("k", k)))
        min_score = config.get("min_score")
        index_name = embedding_config.vector_index_name(index)
        before = len(matches)
        use_doc_scoped = bool(doc_id) and "section" in index
        if _deduplicates(index):
            fetch_k = max(k_value, min(k_value * _DEDUP_FETCH_FACTOR, _DEDUP_FETCH_CAP))
            try:
                if use_doc_scoped:
                    records = list(session.run(
                        keyed_doc_scoped_query, doc_id=doc_id, embedding=embedding,
                        min_score=min_score if min_score is not None else -1.0, k=fetch_k,
                    ))
                else:
                    records = list(session.run(keyed_query, index=index_name, k=fetch_k, embedding=embedding))
                kept, dropped = _distinct_sections(records, k_value, min_score)
                for record, key in kept:
                    matches.append(
                        {
                            "element_id": record["element_id"],
                            "labels": ["Section"] if use_doc_scoped else record["labels"],
                            "source": f"{source_prefix}:{index}:doc_scoped" if use_doc_scoped
                            else f"{source_prefix}:{index}",
                            "score": record.get("score"),
                            "dedup_key": key,
                        }
                    )
            except Neo4jError as exc:
                logger.warning(
                    "Vector lookup failed on %s (doc_scoped=%s): %s",
                    index_name, use_doc_scoped, exc,
                    extra={"value": value, "index": index_name, "k": fetch_k,
                           "doc_scoped": use_doc_scoped, "error": str(exc)},
                )
                records, dropped = [], 0
            vlog("vector_search", {"index_name": index_name, "k": k_value, "fetched": len(records),
                                   "duplicates_dropped": dropped, "result_count": len(matches) - before,
                                   "doc_scoped": use_doc_scoped})
            continue
        try:
            if use_doc_scoped:
                records = session.run(
                    doc_scoped_query,
                    doc_id=doc_id,
                    embedding=embedding,
                    min_score=min_score if min_score is not None else -1.0,
                    k=k_value,
                )
                for record in records:
                    matches.append(
                        {
                            "element_id": record["element_id"],
                            "labels": ["Section"],
                            "source": f"{source_prefix}:{index}:doc_scoped",
                            "score": record.get("score"),
                        }
                    )
            else:
                records = session.run(query, index=index_name, k=k_value, embedding=embedding)
                for record in records:
                    score = record.get("score")
                    if min_score is not None and score is not None and score < min_score:
                        continue
                    matches.append(
                        {
                            "element_id": record["element_id"],
                            "labels": record["labels"],
                            "source": f"{source_prefix}:{index}",
                            "score": score,
                        }
                    )
        except Neo4jError as exc:
            # The text goes in the message: the log format doesn't print `extra`.
            logger.warning(
                "Vector lookup failed on %s (doc_scoped=%s): %s",
                index_name, use_doc_scoped, exc,
                extra={
                    "value": value,
                    "index": index_name,
                    "k": k_value,
                    "doc_scoped": use_doc_scoped,
                    "error": str(exc),
                },
            )
        vlog("vector_search", {"index_name": index_name, "k": k_value, "result_count": len(matches) - before, "doc_scoped": use_doc_scoped})
    return matches
