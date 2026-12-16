"""v79.19.25: the reranker orders the candidate pool before the grade cap (RERANK_CANDIDATES) -- grade_cap with the
reranker's positions in the retrieval rank's place within each tier, the kept labels and the anchors inside the cap as
before, today's order on a late or failing reranker (rerank_candidates.fallback), the service's documents in at most two
requests. Synthetic rows only (invented article numbers and texts); the reranker is stubbed, no network.
"""

import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import interactive_flow as IF  # noqa: E402
from src.rag import reranker  # noqa: E402


@pytest.fixture(autouse=True)
def _cap_order_of_79_19_40_19(monkeypatch):
    """79.19.40.20: these tests read the cap's order before GRADE_CAP_BY_RANK (tier, then the reranker or the rank)."""
    monkeypatch.setenv("GRADE_CAP_BY_RANK", "false")


def _row(n, rank, tier=None, text=None, rubrica=""):
    r = {"_article": (str(n), "c.c."), "_fused_rank": rank,
         "s": {"name": f"{n}.0.0", "plain_text": text if text is not None else f"Testo inventato dell'articolo {n}.",
               "titolo_articolo": rubrica}}
    if tier:
        r["_tier"] = tier
    return r


def _labels(rows):
    return {f"{r['_article'][0]} {r['_article'][1]}" for r in rows}


def _pool(n=90):
    return [_row(1000 + i, i + 1) for i in range(n)]       # 1000 c.c. best ranked ... 1089 c.c. worst


def _reverse(query, docs, timeout=None, requests_max=None):
    """The stub reranker: the worse an article's retrieval rank (its number), the higher its score."""
    return [float(int(d.split()[1])) for d in docs]


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(IF, "_log", lambda event, data, *a, **k: seen.append((event, data)))
    return seen


def test_the_reranker_s_order_decides_who_enters_the_cap(logged):
    rows = _pool()
    positions = IF.rerank_candidates(rows, "Caso inventato: una vendita.", score=_reverse)
    today, _ = IF.grade_cap(rows, [])
    reranked, _ = IF.grade_cap(rows, [], reranked=positions)
    assert _labels(today) == {f"{1000 + i} c.c." for i in range(80)}
    assert _labels(reranked) == {f"{1010 + i} c.c." for i in range(80)}
    event, data = logged[-1]
    assert event == "rerank_candidates" and data["n"] == 90 and isinstance(data["seconds"], float)
    assert sorted(data["moved_into_cap"]) == sorted(f"{1080 + i} c.c." for i in range(10))
    assert sorted(data["moved_out_of_cap"]) == sorted(f"{1000 + i} c.c." for i in range(10))


def test_the_kept_labels_and_the_anchors_stay_inside_whatever_their_score(logged):
    rows = _pool()
    keep, held = ["1000 c.c.", "1001 c.c."], ["1002 c.c."]          # scored lowest by the stub
    positions = IF.rerank_candidates(rows, "Caso inventato.", keep, held, score=_reverse)
    capped, log = IF.grade_cap(rows, keep, anchors=held, reranked=positions)
    got = _labels(capped)
    assert {"1000 c.c.", "1001 c.c.", "1002 c.c."} <= got and len(got) == 80
    assert {f"{1013 + i} c.c." for i in range(77)} <= got           # the rest: the 77 the reranker puts first
    assert "1000 c.c." not in logged[-1][1]["moved_out_of_cap"]


def test_the_tiers_still_come_first():
    """Evidence before rank (evidence_tiers, Rule 1): a T1/T2 article the reranker scores lowest keeps its place."""
    rows = [_row(1000 + i, i + 1, tier=(2 if i < 5 else 3)) for i in range(90)]
    positions = IF.rerank_candidates(rows, "Caso inventato.", score=_reverse)
    capped, _ = IF.grade_cap(rows, [], reranked=positions)
    assert {f"{1000 + i} c.c." for i in range(5)} <= _labels(capped)


def test_late_or_failing_reranker_keeps_today_s_order(logged):
    rows = _pool()

    def late(query, docs, timeout=None, requests_max=None):
        raise TimeoutError("reranker: 1 of 2 requests not back in 5 s")

    def short(query, docs, timeout=None, requests_max=None):
        return [1.0] * (len(docs) - 1)
    for stub in (late, short):
        assert IF.rerank_candidates(rows, "Caso inventato.", score=stub) is None
        assert logged[-1][0] == "rerank_candidates.fallback" and logged[-1][1]["n"] == 90
    assert "TimeoutError" in logged[0][1]["error"]
    assert _labels(IF.grade_cap(rows, [], reranked=None)[0]) == _labels(IF.grade_cap(rows, [])[0])


def test_the_flag_is_off_by_default_and_the_flow_reads_it(monkeypatch):
    assert not IF.rerank_candidates_enabled()
    monkeypatch.setenv(IF.RERANK_CANDIDATES_FLAG, "true")
    assert IF.rerank_candidates_enabled()
    src = Path(IF.__file__).read_text(encoding="utf-8")
    assert "if rerank_candidates_enabled() else None" in src
    # 79.19.40.31 (part 5): the cap read once per answer (GRADE_CAP) passed beside them
    assert "grade_cap(article_rows, keep_now, cap_n, anchors=held, reranked=reranked)" in src


def test_the_document_is_the_rubrica_and_the_first_1500_characters():
    doc = IF.rerank_document(_row(1490, 1, text="x" * 3000, rubrica="Garanzia per i vizi della cosa venduta"))
    head, text = doc.split("\n", 1)
    assert head == "Art. 1490 c.c. — Garanzia per i vizi della cosa venduta" and text == "x" * IF.RERANK_TEXT_CHARS
    assert IF.rerank_document(_row(7, 1, text="")) == "Art. 7 c.c."


def test_the_service_gets_at_most_two_requests_and_the_scores_come_back_in_order(monkeypatch):
    calls = []
    lock = threading.Lock()

    def fake(query, docs, timeout, instruction=None):
        with lock:
            calls.append(list(docs))
        return [{"index": i, "relevance_score": float(d)} for i, d in reversed(list(enumerate(docs)))]
    monkeypatch.setattr(reranker, "_request", fake)
    docs = [str(i) for i in range(101)]
    assert reranker.score("caso", docs) == [float(i) for i in range(101)]
    assert len(calls) == 2 and sorted(len(c) for c in calls) == [50, 51]
    calls.clear()
    assert reranker.score("caso", ["1"]) == [1.0] and len(calls) == 1


def test_the_service_late_raises_within_the_timeout(monkeypatch):
    def slow(query, docs, timeout, instruction=None):
        time.sleep(1.0)
        return []
    monkeypatch.setattr(reranker, "_request", slow)
    t0 = time.time()
    with pytest.raises(TimeoutError):
        reranker.score("caso", ["a", "b", "c"], timeout=0.2)
    assert time.time() - t0 < 0.8
