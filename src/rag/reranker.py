"""Cross-encoder reranking of retrieved rows.

v79.19.27: every request in Qwen3-Reranker's own prompt format (qwen3_query, qwen3_document: the model card's template
for vLLM's /v1/rerank -- the system line asking for «yes» / «no», <Instruct>, <Query>, each <Document>, the empty think
block): the legacy chat path (rerank_results, INSTRUCTION_CHAT) and the candidate pool (score, INSTRUCTION_CASE). Sent as
before («Instruct: ...\nQuery: ...» and the bare documents) the scores came back flat -- on an invented theft case the
theft article 0.40, two unrelated ones 0.11 and 0.10; in the format 0.99, 0.0002, 0.0001.
"""

import logging
import os

from .verbose_logger import vlog

logger = logging.getLogger(__name__)


_RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "false").lower() == "true"
_RERANKER_URL = os.getenv("RERANKER_URL", "http://217.160.8.129:8002/v1/rerank")


def _format_for_reranker(row: dict) -> str:
    """Build structured reranker input that emphasises title and
    document context over raw text length. Works for any document
    regardless of name, version, or section length."""
    s = row.get("s") or {}
    d = row.get("d") or {}

    name = s.get("name", "")
    abstract = (s.get("abstract") or "").strip()
    plain_text = (s.get("plain_text") or "").strip()
    doc_name = d.get("name", "")

    parts = []

    # Document context — skip raw filenames
    if doc_name and not doc_name.lower().endswith(
            ('.pdf', '.docx', '.xlsx', '.txt')):
        parts.append(f"Fonte: {doc_name}")

    # Section identifier
    if name:
        parts.append(f"Articolo: {name}")

    # Content — combine abstract and plain_text for maximum signal
    # Abstract already has title prepended (e.g. "Omicidio - ...")
    # Plain text has the actual legal provision
    content = abstract or plain_text
    if plain_text and plain_text not in (abstract or ""):
        content = f"{content} {plain_text}"[:500]
    else:
        content = content[:500]

    if content:
        parts.append(content)

    return " | ".join(parts)


def _row_key(row: dict):
    """(document id, section name), the key V2-1 and broaden_article_context
    use; None when the row has no document id or no section name."""
    d, s = row.get("d") or {}, row.get("s") or {}
    doc_id = d.get("id") if hasattr(d, "get") else None
    name = s.get("name") if hasattr(s, "get") else None
    return (doc_id, name) if doc_id and name else None


def dedup_rows(rows: list) -> list:
    """Text mode: one row per section, i.e. per (document id, section name).

    The corpus holds exact duplicate Section nodes (up to 7 copies). They reach
    the reranker through keyword search, the article lookup, Cypher results and
    cross-references; it scores each copy the same, and its own merge works on
    s.id, which differs between copies, so three copies of one article took
    three of the answer's 12 slots. The kept copy is the first one, unless a
    later copy carries a protected source ("bm25", "broaden_article_crossref":
    cypher.PROTECTED_SOURCES), which then takes its place; "sources" lists are
    merged. Rows without a key are kept as they are; copies from different
    documents are never merged. Token-ID mode: the list unchanged.
    """
    from . import embedding_config
    if not embedding_config.text_mode() or not rows:
        return rows
    from .nodes.cypher import PROTECTED_SOURCES

    kept: list = []
    position: dict = {}
    dropped = 0
    for row in rows:
        key = _row_key(row)
        if key is None:
            kept.append(row)
            continue
        if key not in position:
            position[key] = len(kept)
            kept.append(row)
            continue
        dropped += 1
        current = kept[position[key]]
        best = row if (row.get("_source") in PROTECTED_SOURCES
                       and current.get("_source") not in PROTECTED_SOURCES) else current
        if row.get("sources") or current.get("sources"):
            best = {**best, "sources": sorted(set(current.get("sources") or []) | set(row.get("sources") or []))}
        kept[position[key]] = best
    vlog("rerank_dedup", {"input_count": len(rows), "rerank_duplicates_dropped": dropped})
    return kept


# v79.19.27: Qwen3-Reranker's prompt format (its model card's prefix and suffix) and the two instructions
QWEN3_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION_CHAT = "Given a legal query in Italian, retrieve the most relevant legal document sections"
INSTRUCTION_CASE = "Given a legal case in Italian, judge whether the article of law governs the facts of the case"


def qwen3_query(query: str, instruction: str) -> str:
    return f"{QWEN3_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n"


def qwen3_document(document: str) -> str:
    return f"<Document>: {document}{QWEN3_SUFFIX}"


def _request(query: str, documents: list, timeout: float, instruction: str = INSTRUCTION_CHAT):
    """One request to the reranker service (RERANKER_URL, RERANKER_MODEL, the LLM key), the query and the documents in
    Qwen3-Reranker's format (v79.19.27): its results, [{index, relevance_score}]; raises on an HTTP error."""
    import requests
    payload = {"model": os.getenv("RERANKER_MODEL", "reranker"), "query": qwen3_query(query, instruction),
               "documents": [qwen3_document(d) for d in documents]}
    resp = requests.post(
        _RERANKER_URL,
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', '')}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def score(query: str, documents: list, timeout: float = 5.0, requests_max: int = 2,
          instruction: str = INSTRUCTION_CASE) -> list:
    """v79.19.25: each document's relevance score against the query, in the documents' order -- rerank_results' request
    (_request: the same service, model and key; v79.19.27: the case's instruction, INSTRUCTION_CASE), the documents in
    at most requests_max requests sent at once, every one back within timeout seconds in all. Raises on an error, a
    missing score or the timeout (the caller keeps its own order); RERANKER_ENABLED is not read (the caller has its own
    flag)."""
    from concurrent.futures import ThreadPoolExecutor, wait
    if not documents:
        return []
    n = max(1, min(int(requests_max), len(documents)))
    size = -(-len(documents) // n)
    parts = [(i, documents[i:i + size]) for i in range(0, len(documents), size)]
    pool = ThreadPoolExecutor(max_workers=len(parts))
    try:
        futures = {pool.submit(_request, query, docs, timeout, instruction): start for start, docs in parts}
        done, pending = wait(futures, timeout=timeout)
        if pending:
            raise TimeoutError(f"reranker: {len(pending)} of {len(parts)} requests not back in {timeout:g} s")
        out: list = [None] * len(documents)
        for fut in done:
            start = futures[fut]
            for result in fut.result():
                i = start + int(result["index"])
                if start <= i < len(out):
                    out[i] = float(result["relevance_score"])
        missing = sum(1 for x in out if x is None)
        if missing:
            raise ValueError(f"reranker: {missing} of {len(documents)} documents without a score")
        return out
    finally:
        pool.shutdown(wait=False)


def rerank_results(query: str, rows: list, top_k: int = 12) -> list:
    """Re-sort rows by reranker score. Fail-open: returns rows unchanged on any error.

    In text mode duplicate copies of a section are removed first (dedup_rows),
    also when the reranker is off or fails."""
    rows = dedup_rows(rows)
    if not _RERANKER_ENABLED or not rows:
        return rows
    if all(r.get("_source") == "clarification" for r in rows):
        return rows  # skip reranker for clarification rerank — scores already set
    import time as _time
    t0 = _time.time()
    try:
        scored = _request(query, [_format_for_reranker(row) for row in rows], timeout=10, instruction=INSTRUCTION_CHAT)
        if not scored:
            return rows
        for result in scored:
            original_idx = result["index"]
            score = result["relevance_score"]
            if original_idx < len(rows):
                rows[original_idx]["_reranker_score"] = score
        reranker_top = sorted(rows, key=lambda r: r.get("_reranker_score", 0), reverse=True)[:top_k - 2]

        # PROTECTED_SOURCES, not just "bm25": a crossref row (broaden_article_context)
        # that scores below the cut is as grounded as a bm25 one and gets the same
        # injection chance, not just dedup_rows' earlier collision protection.
        from .nodes.cypher import PROTECTED_SOURCES
        protected_rows = [r for r in rows if r.get("_source") in PROTECTED_SOURCES]
        reranker_ids = {
            (r.get("s") or {}).get("id") for r in reranker_top
            if (r.get("s") or {}).get("id")
        }
        BM25_INJECTION_MIN_RERANKER_SCORE = 0.3
        protected_candidates = [
            r for r in protected_rows
            if (r.get("s") or {}).get("id") not in reranker_ids
            and r.get("_reranker_score", 0) >= BM25_INJECTION_MIN_RERANKER_SCORE
        ]
        protected_top = sorted(
            protected_candidates, key=lambda r: r.get("_reranker_score", 0), reverse=True
        )[:2]

        merged_ids = reranker_ids | {
            (r.get("s") or {}).get("id") for r in protected_top
            if (r.get("s") or {}).get("id")
        }
        slots_remaining = top_k - len(reranker_top) - len(protected_top)
        overflow = [
            r for r in sorted(rows, key=lambda r: r.get("_reranker_score", 0), reverse=True)
            if (r.get("s") or {}).get("id") not in merged_ids
        ][:slots_remaining]

        reranked = reranker_top + protected_top + overflow
        logger.info(
            "Reranker merge: reranker_top=%d protected_injected=%d overflow=%d total=%d",
            len(reranker_top), len(protected_top), len(overflow), len(reranked),
        )

        score_debug = []
        for r in reranked:
            s = r.get("s") or {}
            if hasattr(s, "get"):
                name = s.get("name") or s.get("title") or "?"
            else:
                name = str(s)[:20]
            score_debug.append((name, round(r.get("_reranker_score", 0), 3)))
        logger.info("Reranker scores (top %d): %r", len(score_debug), score_debug)
        vlog("reranker", {"input_count": len(rows), "output_count": len(reranked)}, (_time.time() - t0) * 1000)
        return reranked
    except Exception as exc:
        logger.warning("Reranker failed (fail-open): %s", exc)
        vlog("reranker", {"input_count": len(rows), "output_count": len(rows), "error": str(exc)[:120]}, (_time.time() - t0) * 1000)
        return rows
