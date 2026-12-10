"""Answer synthesis and clarification nodes for the RAG agent pipeline."""

import json
import logging
import os
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..ai_chat import _call_chat
from .. import abrogated_answer, plain_grounding, protected_sources
from ..article_codes import complete_codes
from ..article_suffix import SUFFIX, normalize_number
from ..answer_processing import (
    _GAP_PHRASES,
    _extract_citations,
    _is_primary_gap_response,
    _strip_hallucinated_fonti,
    _strip_vague_closing,
)
from .cypher import CROSSREF_SOURCE
from ..cypher_logger import log_cypher_event
from ..formatting import _session_lang, _summarize_for_synthesis
from ..llm_reply import parse_json_reply
from ..prompts import (
    setting_level,
    synthesis_empty_system,
    synthesis_error_system,
    synthesis_human_footer,
    synthesis_system_message,
)
from ..reranker import rerank_results
from ..verbose_logger import vlog

logger = logging.getLogger(__name__)

# Answer ceiling per response-length setting (1 brief, 2 standard, 3 in-depth),
# sized to what each level asks for in prompts._LENGTH. A flat 600 cut the
# 4-6 paragraphs of the longest level mid-sentence. It is a ceiling, not a
# target: the model stops when done, so only answers that would have been cut
# spend more.
_ANSWER_TOKENS = {1: 600, 2: 900, 3: 2400}

# Text kept from each retrieved section. The shared default of 500 is about a
# third of a page: too little to quote an article from.
_SECTION_CHARS = 1500


# The doctrine note follows the response-length setting: present at every
# level and growing with it. Before Oct 2026 it was always as long as the main
# answer could be, so a "brief" reply came with a 200-word note.
_NOTE_LENGTH = {
    1: "Lunghezza: 1 o 2 frasi (circa 40-60 parole), solo il punto dottrinale più rilevante.",
    2: "Lunghezza: un paragrafo di 3-5 frasi (circa 80-130 parole).",
    3: "Lunghezza: 2 o 3 paragrafi (circa 180-300 parole).",
}
_NOTE_TOKENS = {1: 250, 2: 450, 3: 1000}

# What the note writer answers when no extract concerns the question. Notes
# that only say so in words ("gli estratti non contengono informazioni...")
# are caught too; both are dropped instead of shown.
_NO_NOTE = "NESSUNA_NOTA"
_EMPTY_NOTE_RE = re.compile(
    r"estratti[^.]{0,60}\bnon (contengono|forniscono|riportano|trattano|offrono|riguardano)"
    r"|non (sono|risultano|appaiono) (direttamente |strettamente )?pertinenti",
    re.IGNORECASE,
)

# Shown when the commentary was the only material and it does not concern the
# question either (Rule 3 of the answer instructions, same wording).
_NOTHING_FOUND = {
    "it": ("La documentazione specifica su questo tema non è attualmente presente nella mia base "
           "documentale. Le suggerisco di consultare la fonte ufficiale competente. Se desidera, posso "
           "aiutarla con domande correlate presenti nella mia base documentale."),
    "en": ("The specific documentation on this topic is not currently in my knowledge base. I suggest "
           "consulting the relevant official source. If you wish, I can help you with related topics "
           "available in my knowledge base."),
    "es": ("La documentación específica sobre este tema no está actualmente en mi base de conocimiento. "
           "Le sugiero consultar la fuente oficial competente. Si lo desea, puedo ayudarle con temas "
           "relacionados disponibles en mi base de conocimiento."),
}


def _note_is_empty(note: str) -> bool:
    return not note.strip() or _NO_NOTE in note or bool(_EMPTY_NOTE_RE.search(note[:300]))


def _sources_named_in(text: str, cites: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The citations whose work the text names (at least 2 of the first 3
    significant words of the title). All of them when it names none, since the
    note was written from these extracts."""
    lower = text.lower()
    named = []
    for c in cites:
        words = [w for w in re.findall(r"[^\W\d_]{4,}", c.get("document_name", "").lower())][:3]
        if words and sum(w in lower for w in words) >= min(2, len(words)):
            named.append(c)
    return named or cites


_ARTICLE_ID_RE = re.compile(
    rf"^(\d+(?:-{SUFFIX})?)(?:[._]\w+)*$",
    re.IGNORECASE,
)


def _fonti_entry(c: Dict[str, Any]) -> str:
    """One document for the Fonti line. Section names are internal ids or text
    fragments ('1386.0.0', 'corte_cassazione.6', '2011) , . Difforme, Cass.');
    for a code they are shown as article numbers, otherwise left out."""
    name = c["document_name"]
    if not name.lower().startswith("codice"):
        return name
    articles = []
    for s in c.get("sections", []):
        m = _ARTICLE_ID_RE.match((s.get("name") or "").strip())
        if m and normalize_number(m.group(1)) not in articles:
            articles.append(normalize_number(m.group(1)))
    return f"{name} sezioni: {', '.join('art. ' + a for a in articles)}" if articles else name


def _synthesis_data_chars() -> int:
    """Characters of retrieved law the answer is written from (~2.6k tokens).

    Was 3,000, and five sections rarely fit, so the answer fell back to two
    500-character excerpts. Read per call: .env is loaded after this module is
    imported, so SYNTHESIS_DATA_CHARS set there would be missed at import time.
    """
    return int(os.environ.get("SYNTHESIS_DATA_CHARS", "9000"))


# ---------------------------------------------------------------------------
# Node F: Answer synthesis
# ---------------------------------------------------------------------------

def synthesize_answer(state: Dict[str, Any]) -> Dict[str, Any]:
    abrogated = abrogated_answer.guard(state)      # v79.19.30: an abrogated article -- the note, nothing else
    if abrogated is not None:
        return abrogated
    from .. import article_answer                  # 79.19.40.17 (part A): a bare article request, from its text
    if article_answer.applies(state):
        return article_answer.answer(state, _call_chat,
                                     max_tokens=_ANSWER_TOKENS[setting_level(state.get("response_length"))])
    lang = _session_lang(state)
    error = state.get("execution_error") or state.get("cypher_generation_error")
    _raw_result = state.get("raw_result") or []
    logger.debug(
        "synthesize_answer: raw_result arriving — len=%d, first_entry_keys=%s",
        len(_raw_result),
        list(_raw_result[0].keys()) if _raw_result else None,
    )
    data = rerank_results(state.get("query", ""), _raw_result)
    _cenni_notes = None
    if state.get("deliverable") == "cenni":      # v69: inside the area the subject names, its notes from the same code
        _area_log: Dict[str, Any] = {}
        data, _cenni_notes = plain_grounding.cenni_restrict(
            state.get("raw_query") or state.get("query", ""), data, state.get("special_dottrina_rows") or [], _area_log,
            fetch=plain_grounding.graph_fetch)
        vlog("plain_cenni_area", _area_log)
    logger.info("synthesize_answer: data=%d, raw_result=%d, bm25_doc_ids=%s", len(data), len(state.get('raw_result') or []), state.get('bm25_doc_ids'))
    _dottrina_only = False

    qfb = state.get("quality_feedback")
    log_cypher_event(
        "z_pipeline_terminal",
        "retrieval pipeline snapshot — entering final answer synthesis",
        detail={
            "user_query": state["query"],
            "session_language": state.get("session_language"),
            "generalized_query": state.get("generalized_query"),
            "retrieval_keywords": state.get("retrieval_keywords"),
            "entry_nodes_count": len(state.get("entry_nodes") or []),
            "context_nodes_count": len(state.get("context_nodes") or []),
            "cypher_attempt": state.get("cypher_attempt"),
            "cypher_generated": bool(state.get("cypher_query")),
            "neo4j_executed": state.get("neo4j_executed"),
            "neo4j_row_count": len(data),
            "cypher_generation_error": state.get("cypher_generation_error"),
            "execution_error": state.get("execution_error"),
            "critical_evaluation_ran": bool(state.get("retrieval_evaluated")),
            "retrieval_quality_ok": state.get("retrieval_quality_ok"),
            "quality_reformulation_round": state.get("quality_reformulation_round"),
            "quality_feedback_excerpt": (qfb[:400] + "...") if isinstance(qfb, str) and len(qfb) > 400 else qfb,
        },
    )

    tone = setting_level(state.get("tone"))
    standing = setting_level(state.get("standing"))
    response_length = setting_level(state.get("response_length"))
    answer_tokens = _ANSWER_TOKENS[response_length]

    def _with_history(system_content: str, human_content: str):
        """Build a message list with full conversation history injected."""
        msgs = [SystemMessage(content=system_content)]
        for msg in (state.get("chat_history") or []):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))
            elif role == "system":
                msgs.append(SystemMessage(content=content))
        msgs.append(HumanMessage(content=human_content))
        return msgs

    if error:
        answer = _call_chat(
            _with_history(
                synthesis_error_system(lang, tone=tone, standing=standing, length=response_length),
                (
                    "Original question: {question}\n"
                    "Internal retrieval note (do not quote literally or discuss IT systems): {error}\n\n"
                    "Provide the legal consultation as instructed."
                ).format(question=state["query"], error=error)
                + synthesis_human_footer(lang),
            )
        )
        answer = _strip_vague_closing(answer)
        return {
            "answer": answer,
            "references": state.get("raw_result", []) or [],
            "status_messages": state.get("status_messages") or [],
        }

    if not data:
        # Main corpus has nothing but dottrina might — fall through to the dottrina
        # section below by treating the special sections as the primary source.
        _fallback_special_rows = _cenni_notes if _cenni_notes is not None else (state.get("special_dottrina_rows") or [])
        if _fallback_special_rows:            # v69: a cenni's, of its own code family only
            data = _fallback_special_rows
            _dottrina_only = True
        else:
            answer = _call_chat(
                _with_history(
                    synthesis_empty_system(lang, tone=tone, standing=standing, length=response_length),
                    (
                        "Original question: {question}\n"
                        "The knowledge graph query returned no rows.\n\n"
                        "Provide the legal consultation as instructed."
                    ).format(question=state["query"])
                    + synthesis_human_footer(lang),
                )
            )
            answer = _strip_vague_closing(answer)
            return {
                "answer": answer,
                "references": [],
                "status_messages": state.get("status_messages") or [],
            }

    _is_cmp = state.get("is_comparison", False)
    if _is_cmp:
        char_cap = 4000
        serialized = json.dumps(
            _summarize_for_synthesis(data, is_comparison=True), ensure_ascii=False,
        )
        if len(serialized) > char_cap:
            serialized = json.dumps(
                _summarize_for_synthesis(data, max_records=2, is_comparison=True),
                ensure_ascii=False,
            )
    else:
        char_cap = _synthesis_data_chars()
        rows = _summarize_for_synthesis(
            data, section_chars=_SECTION_CHARS, max_total_chars=char_cap,
        )
        serialized = json.dumps(rows, ensure_ascii=False)
        # Rows arrive reranked, so drop from the least relevant end until the
        # rest fit, rather than falling back to the top two.
        while len(serialized) > char_cap and len(rows) > 1:
            rows = rows[:-1]
            serialized = json.dumps(rows, ensure_ascii=False)
    all_citations = _extract_citations(data)
    primary_citations = [c for c in all_citations if c.get("document_type") in (None, "primary", "ccnl")]
    secondary_citations = [c for c in all_citations if c.get("document_type") == "interpretation"]
    # Special/dottrina sources are retrieved and carried separately from the main
    # pipeline (context_retrieval's dedicated state key) — never part of `data`.
    special_dottrina_rows = _cenni_notes if _cenni_notes is not None else (state.get("special_dottrina_rows") or [])
    special_citations = _extract_citations(special_dottrina_rows)
    # Tiered synthesis only applies to the standard (non-comparison) answer flow —
    # comparison mode builds Data from paired document rows and has its own prompt shape.
    is_tiered = bool(secondary_citations) and not state.get("is_comparison")

    def _citation_source_blocks(cites: List[Dict[str, Any]], label: str) -> List[str]:
        blocks = []
        for c in cites:
            text = "\n\n".join(
                s["plain_text"] for s in c.get("sections", []) if s.get("plain_text")
            )
            if text:
                blocks.append(f"[{label} - {c['document_name']}]{protected_sources.citation_tag(c)}\n{text}")
        return blocks

    if is_tiered:
        main_citations = primary_citations + secondary_citations
        data_blob = "\n\n".join(
            _citation_source_blocks(primary_citations, "FONTE PRIMARIA")
            + _citation_source_blocks(secondary_citations, "FONTE SECONDARIA")
        )
        if len(data_blob) > char_cap:
            data_blob = data_blob[:char_cap]
    else:
        main_citations = all_citations
        data_blob = serialized

    citation_strings = [
        f"Fonte: {c['document_name']}" if not c["sections"]
        else f"Fonte: {c['document_name']}, sezione: {c['sections'][0]['name']}" if len(c["sections"]) == 1
        else f"Fonte: {c['document_name']}, sezioni: {', '.join(s['name'] for s in c['sections'])}"
        for c in main_citations
    ]

    human_parts = [
        f"Question: {state['query']}\n",
        f"Data: {data_blob}\n",
    ]
    if citation_strings:
        human_parts.append("Fonti disponibili:\n" + "\n".join(citation_strings) + "\n")
    if plain_grounding.applies(state.get("deliverable")) and not plain_grounding.rulings_in(data):
        human_parts.append(plain_grounding.NO_RULINGS_NOTE)          # v68: grounded below too (plain_grounding)
    if state.get("deliverable") == "quesito":                       # v69: a term asked -- the store's, with its article
        _store = plain_grounding.store_lines(data)
        if _store:
            human_parts.append(plain_grounding.STORE_TERMS_NOTE.format(lines="\n".join(_store)))
            vlog("plain_store_terms", {"lines": _store})
    if state.get("bm25_doc_ids") and state.get("bm25_from_article_lookup"):
        human_parts.append(
            "Answer ONLY using the data provided above. Do not use any knowledge outside of the retrieved data. "
            "The retrieved data contains sections of the requested article — synthesize them into a coherent answer. "
            "Do NOT say the article is not present — it IS present in the data above. "
            "Quote relevant passages directly and explain their meaning."
        )
    elif state.get("bm25_doc_ids") and not state.get("bm25_from_article_lookup"):
        human_parts.append(
            "Answer ONLY using the data provided above. "
            "The retrieved sections are directly relevant to the question — "
            "use them as your primary source. "
            "Do NOT say the information is not present — it IS present in "
            "the data above. Cite the specific sections that address the "
            "question most directly."
        )
    else:
        human_parts.append(
            "Answer ONLY using the data provided above. Do not use any knowledge outside of the retrieved data. "
            "If the retrieved data does not contain enough information to answer the question, you MUST say one of these phrases: "
            "'non è presente nei documenti' or 'non trovo informazioni nei documenti forniti'. "
            "Never invent, infer, or extrapolate beyond what is explicitly stated in the data. "
            "Quote short passages in their original language from the data; explain and synthesize in the session language."
        )
    if citation_strings:
        human_parts.append(
            "\nIf your answer draws from the retrieved data, end with "
            "a 'Fonti:' line citing the relevant documents and sections from the list above. "
            "If no retrieved data was used, omit the Fonti line entirely."
        )

    if state.get("retrieval_fallback") and not data:
        _lang = state.get("session_language", "it")
        if _lang == "es":
            fallback_answer = "El tema de su consulta no está presente en los documentos disponibles en mi base de conocimiento. Le recomiendo consultar las fuentes oficiales pertinentes para obtener información precisa. Si lo desea, puedo ayudarle con temas relacionados disponibles en mi base documental."
        elif _lang == "en":
            fallback_answer = "The topic of your query is not present in the documents available in my knowledge base. I recommend consulting the relevant official sources for accurate information. If you wish, I can help you with related topics available in my knowledge base."
        else:
            fallback_answer = "L'argomento della sua domanda non è presente nei documenti disponibili nella mia base di conoscenza. Le consiglio di consultare le fonti ufficiali pertinenti per ottenere informazioni precise. Se desidera, posso aiutarla con domande correlate presenti nella mia base documentale."
        return {"answer": fallback_answer, "citations": [], "references": []}

    log_cypher_event(
        "e_synthesize_start",
        "synthesis LLM call starting",
        detail={"citations_count": len(all_citations)},
    )
    import time as _time
    _t1 = _time.time()
    if state.get("is_comparison"):
        system_prompt = (
            "Sei un assistente legale. Confronta i due documenti forniti nei dati. "
            "Usa bullet points con •. Un bullet per tema. "
            "Per ogni bullet: Documento 1 dice X, Documento 2 dice Y. "
            "Solo testo semplice, niente markdown **."
        )
    else:
        system_prompt = synthesis_system_message(
            lang,
            retrieval_fallback=state.get("retrieval_fallback", False),
            is_comparison=False,
            tone=tone,
            standing=standing,
            length=response_length,
            tiered=is_tiered,
        )
    if not _dottrina_only:
        footer = (synthesis_human_footer(lang) if state.get("is_comparison")
                  else synthesis_human_footer(lang, tone, standing, response_length))
        answer = _call_chat(
            _with_history(system_prompt, protected_sources.with_rule("".join(human_parts) + footer)),
            max_tokens=answer_tokens,
        )
    else:
        answer = ""
    vlog("synthesis_llm", {"citations_count": len(all_citations), "answer_length": len(answer)}, (_time.time() - _t1) * 1000)
    log_cypher_event(
        "e_synthesize_end",
        "synthesis LLM call complete",
        detail={"answer_length": len(answer)},
    )
    answer = _strip_vague_closing(answer)
    bm25_doc_ids = state.get("bm25_doc_ids") or []
    existing_doc_refs = state.get("document_references") or []
    merged_doc_refs = list(set(existing_doc_refs + bm25_doc_ids))
    # Separate cross-reference rows: broaden_article_context adds them deterministically
    # from literal article references in the matched text. They must NOT be filtered by
    # answer-text matching — the LLM may write about percosse/lesioni without explicitly
    # citing art. 581/582 by number, which would cause _extract_citations(answer=answer)
    # to silently drop those sections even though all downstream quality filters pass.
    _crossref_rows = [r for r in data if r.get('_source') == CROSSREF_SOURCE]
    _main_rows = [r for r in data if r.get('_source') != CROSSREF_SOURCE]
    citations = _extract_citations(
        _main_rows, answer=answer, doc_refs=merged_doc_refs if merged_doc_refs else None
    )
    if _crossref_rows:
        _crossref_cites = _extract_citations(_crossref_rows)
        for _xc in _crossref_cites:
            _xdoc_id = _xc.get('document_id')
            _matching = next((c for c in citations if c.get('document_id') == _xdoc_id), None)
            if _matching:
                _existing_names = {s.get('name') for s in _matching['sections']}
                for _xs in _xc.get('sections', []):
                    if _xs.get('name') not in _existing_names:
                        _matching['sections'].append(_xs)
                _matching['_has_crossref_sections'] = True
            else:
                _xc['_from_crossref'] = True
                citations.append(_xc)
    # Limit to top 5 most-cited documents to reduce noise
    if len(citations) > 5:
        citations = sorted(citations, key=lambda c: len(c['sections']), reverse=True)[:5]
    # Filter citations to only sections that survived reranker
    crossref_texts = {
        r.get('s', {}).get('plain_text', '').strip()[:100]
        for r in data
        if r.get('_source') == CROSSREF_SOURCE
    }

    if data and any(r.get('_reranker_score') is not None for r in data) and not state.get("is_comparison"):
        reranker_texts = {
            r.get('s', {}).get('plain_text', '')[:100]
            for r in data
            if r.get('_reranker_score') is not None and r.get('_reranker_score', 0) >= 0.25
        }
        citations = [
            {**c, 'sections': [
                s for s in c['sections']
                if s.get('plain_text', '')[:100] in reranker_texts
                or s.get('plain_text', '').strip()[:100] in crossref_texts
                or c.get('document_id', '') in bm25_doc_ids
                or c.get('document_type') == 'ccnl'
            ]}
            for c in citations
        ]
        citations = [c for c in citations if c['sections']]

    # Keyword relevance filter: drop sections that don't contain at least one
    # meaningful query keyword. Prevents sections that match a single legal term
    # (e.g. "nullità") from appearing when the query is about a different context
    # (e.g. "nullità matrimonio" vs "nullità contratti").
    keywords = [
        k.lower() for k in (state.get("retrieval_keywords") or [])
        if len(k) > 3
    ]
    if keywords and not state.get("is_comparison"):
        # Build a set of section plain_text prefixes that came directly from BM25,
        # or from the doc_id-scoped cosine scan in vector_lookup (tagged
        # "scoped_vector" where raw_result rows are resolved from it in
        # cypher.py) — these sections were already targeted at the right
        # document by a different mechanism (keyword search, or a vector
        # search scoped to the one document the query was resolved to), so
        # literal keyword/token overlap with the extracted retrieval_keywords
        # isn't a meaningful relevance signal for them the way it is for an
        # unscoped corpus-wide match.
        bm25_section_texts = {
            r.get('s', {}).get('plain_text', '')[:100]
            for r in data
            if r.get('_source') in ('bm25', 'scoped_vector', CROSSREF_SOURCE)
        }

        # Also build individual tokens from keyword phrases for partial matching
        keyword_tokens = {
            token
            for kw in keywords
            for token in kw.split()
            if len(token) > 4
        }

        def _section_matches_keywords(section: dict) -> bool:
            text = (section.get('plain_text') or '').lower()
            # Match full phrase first
            if any(kw in text for kw in keywords):
                return True
            # Fall back to individual token matching — require at least 2 tokens to match
            # to avoid false positives from common legal terms
            token_hits = sum(1 for t in keyword_tokens if t in text)
            return token_hits >= 2

        def _section_from_bm25(section: dict) -> bool:
            return section.get('plain_text', '')[:100] in bm25_section_texts

        citations = [
            {**c, 'sections': [
                s for s in c['sections']
                if _section_matches_keywords(s) or _section_from_bm25(s)
            ]}
            for c in citations
        ]
        citations = [c for c in citations if c['sections']]

    # Answer reference filter: only keep sections whose article number is
    # explicitly mentioned in the answer, or whose plain_text has substantial
    # overlap with the answer content. This ensures cited sections were actually used.
    answer_lower = answer.lower()
    # Accepts "articolo 5", "art. 5", "sezione 5" and - the form the model
    # actually writes - "sezioni: 371-ter.0.0, 371-ter_3": plural, colon, list.
    cited_section_pattern = re.compile(
        r'\b(?:articol[oi]|art\.?|sezion[ei]|sez\.?)\s*:?\s*'
        r'(\d+(?:[.\-_]\w+)*(?:[\s\-]*(?:bis|ter|quater))?)',
        re.IGNORECASE,
    )
    answer_article_refs = {m.group(1).strip().lower().replace(' ', '') for m in cited_section_pattern.finditer(answer)}
    # Also add base article numbers (e.g. "124" from "124.0.0")
    answer_article_refs |= {ref.split('.')[0] for ref in answer_article_refs}
    # Whitespace-stripped answer, so a section name can be matched verbatim
    # regardless of how the model punctuated the citation around it.
    answer_normalised = answer.lower().replace(" ", "")

    # Reranker-score-based citation filter.
    # Trust the reranker's semantic relevance score rather than keyword matching.
    # Sections with score >= 0.5 are always included.
    # Sections with score 0.3-0.5 are included only if article number also in answer.
    # Sections with score < 0.3 are excluded (noise).
    # BM25 article-lookup sections bypass the filter entirely (already highly targeted).
    if not state.get("is_comparison"):
        def _section_passes_quality(section: dict, doc_id: str) -> bool:
            # BM25 article lookup — always include
            if doc_id in bm25_doc_ids and state.get("bm25_from_article_lookup"):
                return True
            # Cross-reference broadening — always include (deterministic, grounded)
            if section.get('plain_text', '').strip()[:100] in crossref_texts:
                return True
            # Dottrina sections (special books) — always include, never filter by article ref
            if doc_id in {c.get("document_id") for c in special_citations}:
                return True
            score = section.get("score")
            if score is None:
                # No reranker score — fall back to article reference check
                name = (section.get('name') or '').lower().replace(' ', '')
                base_name = name.split('.')[0]
                # Full name matched verbatim too: the extraction pattern cannot
                # anticipate every citation style. Full name only, never base_name,
                # or a bare "40" would match any stray number in the prose.
                return (name in answer_article_refs
                        or base_name in answer_article_refs
                        or (len(name) > 3 and name in answer_normalised))
            if score >= 0.65:
                return True
            if score >= 0.3:
                # Medium confidence — only include if article number in answer
                name = (section.get('name') or '').lower().replace(' ', '')
                base_name = name.split('.')[0]
                # Full name matched verbatim too: the extraction pattern cannot
                # anticipate every citation style. Full name only, never base_name,
                # or a bare "40" would match any stray number in the prose.
                return (name in answer_article_refs
                        or base_name in answer_article_refs
                        or (len(name) > 3 and name in answer_normalised))
            return False

        filtered = [
            {**c, 'sections': [
                s for s in c['sections']
                if _section_passes_quality(s, c.get('document_id', ''))
            ]}
            for c in citations
        ]
        # Only apply if filter keeps at least 1 section
        if any(fc['sections'] for fc in filtered):
            citations = [c for c in filtered if c['sections']]

    answer = _strip_hallucinated_fonti(answer)

    # v68: a cenni or a quesito -- every article cited among the retrieved sections, no case law without a ruling
    if plain_grounding.applies(state.get("deliverable")):
        _grounding: Dict[str, Any] = {"deliverable": state.get("deliverable")}
        answer = plain_grounding.ground(answer, data, _grounding)
        vlog("plain_grounding", _grounding)
    if state.get("deliverable") == "cenni":      # v69: a cenni never closes with a question
        answer = plain_grounding.no_closing_question(answer)

    # Citation quality filter disabled — corpus too small for meaningful filtering
    # Gap phrase detection handles hallucination prevention instead
    filtered_citations = citations
    citations = filtered_citations

    answer_before_gap = answer

    # Hard stop enforcement: if the answer acknowledges a gap, clear all citations.
    # Comparison answers legitimately say "document X doesn't cover this" — skip gap detection.
    if state.get("is_comparison"):
        is_gap = False
    else:
        is_gap = _is_primary_gap_response(answer)
    if is_gap and citations:
        if not (state.get("bm25_doc_ids") and state.get("bm25_from_article_lookup")) and not state.get("is_clarification_rerank"):
            citations = [c for c in citations if c.get('_from_crossref') or c.get('_has_crossref_sections')]
            logger.debug("Hard stop detected: citations cleared")

    # Truncate answer at gap phrase if hard stop detected
    if is_gap:
        answer_lower = answer.lower()
        for phrase in _GAP_PHRASES:
            idx = answer_lower.find(phrase)
            if idx != -1:
                gap_sentence_end = answer.find('.', idx + len(phrase))
                if gap_sentence_end == -1:
                    gap_sentence_end = len(answer) - 1
                period_count = 0
                cut_pos = len(answer)
                for i, ch in enumerate(answer[gap_sentence_end + 1:], start=gap_sentence_end + 1):
                    if ch == '.':
                        period_count += 1
                        if period_count == 2:
                            cut_pos = i + 1
                            break
                answer = answer[:cut_pos].strip()
                if not (state.get("bm25_doc_ids") and state.get("bm25_from_article_lookup")) and not state.get("is_clarification_rerank"):
                    citations = [c for c in citations if c.get('_from_crossref') or c.get('_has_crossref_sections')]
                logger.debug("Hard stop: answer truncated after 3-sentence polite response")
                break

    # Remove redundant "In definitiva" closing after gap acknowledgment
    if is_gap:
        for closing in ["In definitiva,", "In definitiva ", "In summary,", "In summary ", "En definitiva,"]:
            idx = answer.find(closing)
            if idx != -1:
                last_period = answer.rfind('.', 0, idx)
                if last_period != -1:
                    answer = answer[:last_period + 1].strip()
                break

    # Final citation clear for primary gap responses
    if is_gap:
        if not (state.get("bm25_doc_ids") and state.get("bm25_from_article_lookup")) and not state.get("is_clarification_rerank"):
            citations = [c for c in citations if c.get('_from_crossref') or c.get('_has_crossref_sections')]

    # Strip trailing question if LLM appended one despite instructions
    import re as _re
    answer = _re.sub(r'\n[A-Z][^\n]{0,500}\?[^\n]*$', '', answer.rstrip()).rstrip()

    # Built at the end of this function instead: the dottrina block below adds
    # its own sources to `citations`. Building it here listed only the main
    # citations while the frontend received the merged list, so dottrina sources
    # showed in the side panel but never in the answer.

    if _dottrina_only and not special_citations:
        special_citations = all_citations

    if (special_citations or _dottrina_only) and not state.get("is_comparison"):
        special_context = "\n\n".join(_citation_source_blocks(special_citations, "DOTTRINA"))
        if special_context:
            dottrina_system = (
                "Sei un assistente legale italiano specializzato in dottrina giuridica. Ti vengono forniti estratti "
                "da opere dottrinali e commentari giuridici, insieme alla risposta principale già redatta. "
                "DIVIETO ASSOLUTO DI CITAZIONE VERBATIM: non riportare MAI frasi intere o brani dal testo originale, "
                "nemmeno tra virgolette. Riformula SEMPRE con parole completamente diverse, mantenendo solo il "
                "significato. Se senti la tentazione di copiare una frase, riscrivila da zero con struttura "
                "sintattica diversa. Non aggiungere contenuti non presenti "
                "negli estratti. Scegli i punti degli estratti più rilevanti per la domanda. Regole: parafrasa "
                "fedelmente preservando l'essenza e il significato originale degli autori; attribuisci sempre la "
                "fonte nominando l'opera come compare tra parentesi quadre negli estratti (es. 'Secondo <titolo "
                "dell'opera>, ...'); includi "
                "riferimenti bibliografici e note a piè di pagina se presenti negli estratti; non usare virgolette "
                "o apici. Non porre domande all'utente e non chiedere chiarimenti. "
                "Usa solo il contenuto degli estratti forniti. Ignora gli estratti che riguardano un altro "
                "istituto o un'altra area del diritto (un estratto su un altro istituto per una "
                "domanda che non lo riguarda). "
                f"Rispondi esattamente {_NO_NOTE} e nient'altro SOLO se tutti gli estratti sono di questo tipo: "
                "se anche un solo estratto riguarda l'istituto della domanda, scrivi la nota, anche breve. "
                "VIETATO ripetere o parafrasare la risposta principale già fornita sopra. "
                "Aggiungi solo ciò che gli estratti dottrinali contengono in aggiunta; se gli estratti "
                "confermano la risposta principale, riporta la conferma della dottrina con i suoi riferimenti "
                "(es. le sentenze citate) invece di rinunciare alla nota. "
                "Non porre mai domande all'utente. Non chiedere mai chiarimenti o informazioni aggiuntive. "
                "Termina sempre con un punto fermo."
                # When the commentary is the only material, the note is the
                # whole answer and keeps the answer's own size.
                + ("" if _dottrina_only else " " + _NOTE_LENGTH[response_length])
            )
            dottrina_human = (
                f"Domanda originale: {state['query']}\n\n"
                f"Risposta principale già fornita:\n{'' if _is_primary_gap_response(answer_before_gap.split('---')[0].strip()) else answer_before_gap}\n\n"
                f"Estratti dottrinali disponibili:\n{special_context}\n\n"
                f"IMPORTANTE: scrivi la nota dottrinale dagli estratti che riguardano l'istituto della domanda. "
                f"Rispondi {_NO_NOTE} solo se nessun estratto lo riguarda."
            )
            dottrina_answer = _call_chat(
                [SystemMessage(content=dottrina_system),
                 HumanMessage(content=protected_sources.with_rule(dottrina_human))],
                max_tokens=answer_tokens if _dottrina_only else _NOTE_TOKENS[response_length],
                stop=["Nel contesto", "Puoi precisare", "Vuoi specificare", "Hai ulteriori"],
            )
            dottrina_answer = re.sub(r'^[\s"\'“”]+', '', dottrina_answer).strip()
            dottrina_answer = re.sub(r'©[^\n]{0,100}', '', dottrina_answer)
            dottrina_answer = re.sub(r'\n[^\n]{0,600}\?[^\n]*$', '', dottrina_answer.rstrip()).rstrip()
            if _note_is_empty(dottrina_answer):
                # Nothing in the commentary concerns the question: no note, and
                # none of its sources in Fonti or the side panel.
                logger.info("dottrina note dropped: no extract concerns the question")
                dottrina_answer = ""
                if _dottrina_only and not answer.strip():
                    # The commentary was all there was; its rows are the
                    # citations here, so they go too.
                    answer = _NOTHING_FOUND.get(lang, _NOTHING_FOUND["it"])
                    citations = []
            if dottrina_answer and dottrina_answer.strip():
                answer = (
                    answer.rstrip()
                    + "\n\n---\n**Nota dottrinale:**\n"
                    + dottrina_answer.strip()
                )
                # Only the works the note draws on, not every commentary hit.
                existing_doc_ids = {c.get("document_id") for c in citations}
                citations = citations + [
                    c for c in _sources_named_in(dottrina_answer, special_citations)
                    if c.get("document_id") not in existing_doc_ids
                ]

                # If main answer is a gap response but dottrina has content, promote dottrina to main answer
                if dottrina_answer and _is_primary_gap_response(answer_before_gap.split('---')[0].strip()):
                    answer = dottrina_answer.strip()

    answer = re.sub(r'\n[A-Z][^\n]{0,500}\?[^\n]*$', '', answer.rstrip()).rstrip()

    # PROTECTED_PARAPHRASE_ENABLED: no sentence reproduces a protected source the answer was written from
    # (counted only, with the flag off); their citations show the reference only.
    answer, _ = protected_sources.enforce(answer, rows=list(data) + list(special_dottrina_rows),
                                          stage="chat_synthesis")
    citations = protected_sources.redact(citations, "chat_synthesis")

    # Every article cited carries its code or law ("art. 585 c.p.p."): a bare one gets the code of the
    # retrieved rows when exactly one of them has that article (article_codes.py).
    answer, _code_check = complete_codes(answer, state.get("raw_result") or [])
    if _code_check["bare"]:
        vlog("article_code_check", _code_check)

    # Dottrina sources are merged into `citations` above, so build the Fonti
    # line from the complete list. Kept above the dottrina note so the layout is
    # unchanged; if that note became the whole answer there is no marker and it
    # simply goes at the end.
    if citations:
        fonti_line = "Fonti: " + ", ".join(_fonti_entry(c) for c in citations)
        _marker = "\n\n---\n**Nota dottrinale:**"
        if _marker in answer:
            _head, _sep, _tail = answer.partition(_marker)
            answer = _head.rstrip() + "\n\n" + fonti_line + _sep + _tail
        else:
            answer = answer.rstrip() + "\n\n" + fonti_line

    return {
        "answer": answer,
        "references": data,
        "citations": citations,
        "status_messages": state.get("status_messages") or [],
    }


# ---------------------------------------------------------------------------
# Node: Clarification flow
# ---------------------------------------------------------------------------


def generate_clarifying_question(state: Dict[str, Any]) -> Dict[str, Any]:
    """When the answer draws on 2+ distinct source documents, ask the user
    one contextual clarifying question to narrow down which context applies,
    and stash the candidate sections so the next turn can re-rank instead of
    re-retrieving from scratch."""
    if state.get("pending_sections"):
        return {}
    if state.get("deliverable") == "cenni":      # v69: a cenni never closes with a question
        return {}
    citations = state.get("citations") or []
    unique_doc_names = {c.get("document_name") for c in citations if c.get("document_name")}
    if len(unique_doc_names) < 2:
        return {}

    def _normalize_type(t):
        return "corpus" if t in (None, "primary", "interpretation") else t
    unique_doc_types = {_normalize_type(c.get("document_type")) for c in citations}
    if len(unique_doc_types) <= 1:
        return {}

    system = (
        "Sei un assistente legale italiano. Hai appena risposto a una domanda legale citando più fonti diverse. "
        "Genera UNA SOLA domanda di chiarimento in italiano, breve e specifica, che aiuti a capire quale contesto "
        "si applica alla situazione dell'utente. La domanda deve essere contestuale alla risposta data, non generica."
    )
    human = (
        f"Domanda originale: {state['query']}\n\n"
        f"Risposta data: {state['answer']}\n\n"
        f"Fonti citate: {[c['document_name'] for c in citations]}"
    )

    try:
        clarifying_question = _call_chat(
            [SystemMessage(content=system), HumanMessage(content=human)],
            max_tokens=150,
        ).strip()
    except Exception as e:
        logger.warning("generate_clarifying_question: LLM call failed: %s", e)
        return {}

    pending_sections: List[Dict[str, Any]] = [
        {
            "document_name": c.get("document_name"),
            "document_id": c.get("document_id"),
            "document_type": c.get("document_type"),
            "name": s.get("name"),
            "title": s.get("title"),
            "plain_text": s.get("plain_text"),
            "score": s.get("score"),
        }
        for c in citations
        for s in (c.get("sections") or [])
    ]

    return {
        "answer": state.get("answer", "") + "\n" + clarifying_question,
        "awaiting_clarification": True,
        "pending_sections": pending_sections,
    }


_SUMMARY_CONFIRMATION_ACK = {
    "it": "Ho aggiornato il riepilogo della conversazione in base alla tua risposta.",
    "es": "He actualizado el resumen de la conversación según tu respuesta.",
    "en": "I've updated the conversation summary based on your reply.",
}


def apply_summary_confirmation(state: Dict[str, Any]) -> Dict[str, Any]:
    """Validate/correct the candidate summary against the user's confirmation
    reply, then hand the confirmed text back for session.py to compress.

    Ends the turn here (edge goes straight to END) rather than flowing into
    synthesize_answer: no retrieval ran for this turn, so there is no
    raw_result to synthesize from. Routing through synthesis with empty data
    would treat the confirmation reply itself (e.g. "sì, corretto") as an
    unanswerable legal question and return a "nothing found" answer instead
    of acknowledging the summary.
    """
    pending = state.get("pending_summary") or {}
    summary_text = pending.get("text", "")
    covers_turns = pending.get("covers_turns", 0)
    user_reply = state.get("query", "")
    lang = _session_lang(state)

    try:
        corrected_summary = _call_chat(
            [
                SystemMessage(content=(
                    "Hai proposto un riepilogo di una conversazione legale all'utente. "
                    "L'utente ha risposto. Se l'utente conferma (es. 'sì', 'corretto', 'ok'), "
                    "restituisci il riepilogo invariato. "
                    "Se l'utente corregge o aggiunge informazioni, aggiorna il riepilogo di "
                    "conseguenza. Restituisci SOLO il testo del riepilogo aggiornato, niente altro."
                )),
                HumanMessage(
                    content=f"Riepilogo proposto:\n{summary_text}\n\nRisposta utente: {user_reply}"
                ),
            ],
            max_tokens=400,
        ).strip()
    except Exception as e:
        logger.warning("apply_summary_confirmation: LLM call failed: %s", e)
        corrected_summary = summary_text

    return {
        "answer": _SUMMARY_CONFIRMATION_ACK.get(lang, _SUMMARY_CONFIRMATION_ACK["it"]),
        "references": [],
        "citations": [],
        "status_messages": state.get("status_messages") or [],
        "awaiting_summary_confirmation": False,
        "pending_summary": None,
        "confirmed_summary": corrected_summary,
        "confirmed_summary_covers_turns": covers_turns,
    }


def rerank_from_clarification(state: Dict[str, Any]) -> Dict[str, Any]:
    """Re-score the sections retrieved last turn against the user's
    clarification message, instead of re-running retrieval from scratch."""
    pending_sections = state.get("pending_sections") or []
    query = state.get("query", "")

    if not pending_sections:
        return {
            "raw_result": [],
            "context_nodes": [],
            "awaiting_clarification": False,
        }

    system = (
        "Sei un assistente legale italiano. L'utente ha chiarito il contesto della sua domanda. "
        "Devi classificare le seguenti sezioni di testi legali in base alla loro rilevanza per il contesto chiarito dall'utente. "
        "Restituisci SOLO un array JSON con TUTTI gli indici (0-based) in ordine di rilevanza, dal più al meno pertinente. Includi tutti gli indici nell'array. "
        "Esempio: [2, 0, 4]"
    )
    sections_list = "\n".join(
        f"{i}. {s.get('document_name', '')} — {s.get('title') or s.get('name') or ''}: "
        f"{(s.get('plain_text') or '')[:200]}"
        for i, s in enumerate(pending_sections)
    )
    human = f"Chiarimento utente: {query}\n\nSezioni disponibili:\n{sections_list}"

    try:
        raw = _call_chat(
            [SystemMessage(content=system), HumanMessage(content=human)],
            max_tokens=200,
        )
        indices = parse_json_reply(raw)
        if not isinstance(indices, list):
            raise ValueError("LLM did not return a JSON array")
    except Exception as e:
        logger.warning("rerank_from_clarification: LLM call/parse failed: %s", e)
        indices = list(range(len(pending_sections)))

    selected = [
        pending_sections[i] for i in indices
        if isinstance(i, int) and 0 <= i < len(pending_sections)
    ]

    new_raw_result = [
        {
            "d": {
                "id": s.get("document_id", f"LEGAL_DOC::{s.get('document_name', '')}"),
                "name": s.get("document_name"),
                "document_type": s.get("document_type"),
            },
            "s": {
                "id": f"DOCUMENT_SECTION::{s.get('document_id', '').replace('LEGAL_DOC::', '')}{'::'}{s.get('name', '')}",
                "name": s.get("name"),
                "title": s.get("title"),
                "plain_text": s.get("plain_text"),
                "score": s.get("score"),
            },
            "_reranker_score": s.get("score") or 0.9,  # carry the original score forward; fall back to high-confidence only if it was never set
            "_source": "clarification",
        }
        for s in selected
    ]

    clarification_doc_ids = list({row["d"]["id"] for row in new_raw_result if row.get("d", {}).get("id")})

    logger.info("rerank_from_clarification: returning %d rows, bm25_doc_ids=%s", len(new_raw_result), clarification_doc_ids)

    return {
        "raw_result": new_raw_result,
        "context_nodes": new_raw_result,
        "bm25_doc_ids": clarification_doc_ids,
        "awaiting_clarification": False,
        "is_clarification_rerank": True,
        "retrieval_quality_ok": True,
    }
