"""v79.19.27: the reranker's requests in Qwen3-Reranker's own prompt format -- the candidate pool's (reranker.score, the
case's instruction) and the legacy chat path's (rerank_results, its own instruction); the response read as before. The
request body is read where requests.post receives it; synthetic text only, no network.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
import requests  # noqa: E402

from src.rag import embedding_config as ec  # noqa: E402
from src.rag import interactive_flow as IF  # noqa: E402
from src.rag import reranker  # noqa: E402

# the model card's template, written out once more here: a change to it must be a change to this test too
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@pytest.fixture
def posted(monkeypatch):
    """Every request body sent; the service scores the documents 1, 0.9, 0.8, ... in the order received."""
    seen = []

    class Response:
        def __init__(self, n):
            self.n = n

        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [{"index": i, "relevance_score": 1 - i / 10} for i in range(self.n)]}

    def post(url, headers=None, json=None, timeout=None):
        seen.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return Response(len(json["documents"]))
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("RERANKER_MODEL", "qwen3-reranker-8b")
    return seen


def test_the_candidate_pool_s_request_in_the_model_s_format(posted):
    docs = ["Art. 624 c.p. — Furto\nChiunque s'impossessa della cosa mobile altrui.", "Art. 1490 c.c. — Garanzia"]
    assert reranker.score("Caso inventato: Mario ha preso una bicicletta.", docs, requests_max=1) == [1.0, 0.9]
    [body] = [p["json"] for p in posted]
    assert body["model"] == "qwen3-reranker-8b"
    assert body["query"] == (f"{PREFIX}<Instruct>: Given a legal case in Italian, judge whether the article of law "
                             "governs the facts of the case\n<Query>: Caso inventato: Mario ha preso una bicicletta.\n")
    assert body["documents"] == [f"<Document>: {d}{SUFFIX}" for d in docs]
    assert "Instruct: Given a legal query" not in body["query"]                 # the legacy string is gone


def test_the_two_requests_of_a_split_pool_carry_the_same_query(posted):
    docs = [f"Art. {n} c.c." for n in range(1, 6)]
    assert len(reranker.score("Caso.", docs)) == 5 and len(posted) == 2
    assert posted[0]["json"]["query"] == posted[1]["json"]["query"] == reranker.qwen3_query("Caso.",
                                                                                         reranker.INSTRUCTION_CASE)
    assert sorted(d for p in posted for d in p["json"]["documents"]) == sorted(reranker.qwen3_document(d) for d in docs)


def _row(sid, name):
    return {"s": {"id": sid, "name": name, "plain_text": f"Testo inventato {name}."}, "d": {"id": "d1", "name": "Codice"}}


def test_the_legacy_chat_path_s_request_in_the_model_s_format_with_its_own_instruction(posted, monkeypatch):
    monkeypatch.setattr(reranker, "_RERANKER_ENABLED", True)
    monkeypatch.setattr(ec, "text_mode", lambda: False)                   # no dedup: the rows as given
    rows = [_row("a", "1.0.0"), _row("b", "2.0.0"), _row("c", "3.0.0")]
    out = reranker.rerank_results("termine per l'appello", rows, top_k=12)
    [body] = [p["json"] for p in posted]
    assert body["query"] == (f"{PREFIX}<Instruct>: Given a legal query in Italian, retrieve the most relevant legal "
                             "document sections\n<Query>: termine per l'appello\n")
    assert body["documents"] == [f"<Document>: {reranker._format_for_reranker(r)}{SUFFIX}" for r in rows]
    assert [r["s"]["id"] for r in out] == ["a", "b", "c"] and out[0]["_reranker_score"] == 1.0


def test_the_flow_s_call_still_takes_the_case_instruction_by_default(posted):
    """interactive_flow.rerank_candidates calls reranker.score with no instruction: the case's."""
    rows = [{"_article": (str(n), "c.c."), "_fused_rank": n, "s": {"name": f"{n}.0.0", "plain_text": "Testo.",
                                                                  "titolo_articolo": ""}} for n in (1, 2)]
    assert IF.rerank_candidates(rows, "Caso inventato.") is not None
    assert all(reranker.INSTRUCTION_CASE in p["json"]["query"] for p in posted)
    assert not IF.rerank_candidates_enabled()                                  # RERANK_CANDIDATES: still off by default
