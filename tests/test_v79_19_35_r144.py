"""v79.19.35 (row 144, Flav's brief) -- a kept institute the institutions index resolves to a chapter (a Capo) brings
every article of the chapter as a candidate, not only the articles whose rubrica shares the institute's words (at most
INDEX_KEPT): those first, as before, then the chapter's others in its order, tagged _chapter_candidate and logged
institution_chapter_candidates; the round-1 reranker orders them under its cap (GRADE_CAP unchanged). Any other unit --
a Sezione, a Titolo, an article's leaf -- as before; cenni's index keeps its name-matched articles (whole_chapter=False).
Synthetic fixtures only (an invented code chapter «Della delega di fiducia», invented articles 901-905); no model, no
graph, no database.
"""

import os
import sys
import types
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import fact_resolver as fr  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402


@pytest.fixture(autouse=True)
def _cap_order_of_79_19_40_19(monkeypatch):
    """79.19.40.20: these tests read the cap's order before GRADE_CAP_BY_RANK (tier, then the reranker or the rank)."""
    monkeypatch.setenv("GRADE_CAP_BY_RANK", "false")

DOCS = [{"id": "cc", "name": "Codice Civile 2026"}]
RUBRICHE = {"901": "Fonti della delega di fiducia", "902": "Atto compiuto dal delegato", "903": "Forma della delega",
            "904": "Ratifica", "905": "Delega senza potere"}


def _unit(level, name="Della delega di fiducia"):
    return {"name": name, "rubricated": name, "level": level, "articles": list(RUBRICHE), "rubriche": dict(RUBRICHE)}


def _index(level="CAPO"):
    leaf = {"name": "Forma della delega", "rubricated": "Forma della delega", "level": "ARTICOLO", "articles": ["903"],
            "rubriche": {"903": "Forma della delega"}, "parent": "Della delega di fiducia", "parent_level": level}
    return [_unit(level), leaf]


@pytest.fixture
def fetched(monkeypatch):
    """_rows_for without a graph: one row per article, its rubrica as titolo_articolo."""
    asked = []

    def rows_for(session, doc, code, numbers):
        asked.append(list(numbers))
        return [{"_article": (n, code), "s": {"titolo_articolo": RUBRICHE.get(n, ""), "plain_text": f"Testo {n}."}}
                for n in numbers]
    monkeypatch.setattr(fr, "_rows_for", rows_for)
    return asked


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(fr, "_log", lambda event, data: seen.append((event, data)))
    return seen


# --- the chapter: every article a candidate -----------------------------------------------------------------------------

def test_a_kept_institute_resolving_to_a_chapter_brings_every_article_of_the_chapter(fetched, logged):
    rows, log = fr.index_channel(None, DOCS, "delega di fiducia", "c.c.", index=_index())
    numbers = [r["_article"][0] for r in rows]
    # the name-matched first, as before (at most INDEX_KEPT), then the chapter's others: 905 shares the name's word but
    # came after the cut, 904 («Ratifica») shares none with the institute's name
    assert numbers == ["901", "902", "903", "905", "904"]
    assert not fr._words_of("delega di fiducia") & fr._stems(RUBRICHE["904"])
    assert log["level"] == "CAPO" and log["unit"] == "Della delega di fiducia"
    assert log["chapter"] == {"unit": "Della delega di fiducia", "level": "CAPO",
                              "name_matched": ["901 c.c.", "902 c.c.", "903 c.c."], "added": ["905 c.c.", "904 c.c."]}
    assert log["kept"] == [f"{n} c.c." for n in numbers]
    assert {r["_article"][0]: r.get("_chapter_candidate") for r in rows} == {
        "901": None, "902": None, "903": None, "905": "Della delega di fiducia", "904": "Della delega di fiducia"}
    assert logged == [("institution_chapter_candidates", {
        "institution": "delega di fiducia", "code": "c.c.", "chapter": "Della delega di fiducia", "level": "CAPO",
        "name_matched": ["901 c.c.", "902 c.c.", "903 c.c."], "added": ["905 c.c.", "904 c.c."]})]
    assert fetched == [["901", "902", "903", "905", "904"]]          # one read, every article of the chapter


def test_a_chapter_no_rubrica_of_which_names_the_institute_brings_every_article_too(fetched, logged):
    index = [{"name": "Della delega di fiducia", "rubricated": "Della delega di fiducia", "level": "CAPO",
              "articles": ["911", "912", "913", "914"], "rubriche": {"911": "Ambito", "912": "Effetti",
                                                                    "913": "Revoca", "914": "Estinzione"}}]
    rows, log = fr.index_channel(None, DOCS, "delega di fiducia", "c.c.", index=index)
    assert [r["_article"][0] for r in rows] == ["911", "912", "913", "914"]       # before: its first three only
    assert log["chapter"]["name_matched"] == ["911 c.c.", "912 c.c.", "913 c.c."]
    assert log["chapter"]["added"] == ["914 c.c."] and rows[-1]["_chapter_candidate"] == "Della delega di fiducia"


# --- any other unit: as before ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["SEZIONE", "TITOLO", "PARAGRAFO"])
def test_a_unit_that_is_no_chapter_keeps_its_name_matched_articles_at_most_index_kept(fetched, logged, level):
    rows, log = fr.index_channel(None, DOCS, "delega di fiducia", "c.c.", index=_index(level))
    assert [r["_article"][0] for r in rows] == ["901", "902", "903"] and len(rows) == fr.INDEX_KEPT
    assert "chapter" not in log and not any(r.get("_chapter_candidate") for r in rows)
    assert log["kept"] == ["901 c.c.", "902 c.c.", "903 c.c."] and logged == []


def test_an_article_leaf_and_no_unit_resolve_as_before(fetched, logged):
    rows, log = fr.index_channel(None, DOCS, "forma della delega", "c.c.", index=_index())
    assert [r["_article"][0] for r in rows] == ["903"] and log["level"] == "ARTICOLO" and "chapter" not in log
    rows, log = fr.index_channel(None, DOCS, "pegno irregolare", "c.c.", index=_index())
    assert rows == [] and log["why"] == "no unit holds the words"
    assert logged == []


def test_whole_chapter_off_is_the_name_matched_pick_of_before(fetched, logged):
    rows, log = fr.index_channel(None, DOCS, "delega di fiducia", "c.c.", index=_index(), whole_chapter=False)
    assert [r["_article"][0] for r in rows] == ["901", "902", "903"] and "chapter" not in log and logged == []


def test_cenni_reads_the_index_without_the_whole_chapter(monkeypatch):
    from src.rag import article_text, cenni
    calls = []

    def channel(session, documents, subject, code, nouns="", index=None, whole_chapter=True):
        calls.append(whole_chapter)
        return [{"_article": ("901", code)}], {}

    class Driver:
        def session(self, **kw):
            class S:
                def __enter__(self):
                    return object()

                def __exit__(self, *a):
                    return False
            return S()
    monkeypatch.setattr(fr, "index_channel", channel)
    monkeypatch.setattr(fr, "load_index", lambda code: [])
    monkeypatch.setattr(article_text, "fill_texts", lambda session, rows, *a, **k: rows)
    monkeypatch.setitem(sys.modules, "src.rag.main", types.SimpleNamespace(NEO4J_DATABASE="db", driver=Driver()))
    _, index = cenni.graph_tools(lambda: DOCS)
    assert [r["_article"] for r in index("delega di fiducia", "c.c.")] == [("901", "c.c.")]
    assert calls == [False]


# --- the first read and the reranker: the chapter's articles reach it, the cap unchanged --------------------------------

def test_the_first_read_takes_the_chapter_from_the_index_channel(fetched, logged):
    rows, log = flow.first_read_search(
        None, "db", DOCS, [{"name": "delega di fiducia", "rubricated": "", "claim": ""}], ["c.c."], session=object(),
        resolve=lambda own, documents, istituto: ([], {}), text_search=lambda *a: ([], {}),
        index_search=lambda own, documents, query, code, nouns: fr.index_channel(own, documents, query, code, nouns,
                                                                                  index=_index()))
    assert [r["_article"][0] for r in rows] == ["901", "902", "903", "905", "904"]
    assert {r["_first_read_channel"] for r in rows} == {"indice"}
    assert [r["_article"][0] for r in rows if r.get("_chapter_candidate")] == ["905", "904"]
    # v79.19.35 (Flav, any channel): a chapter's other article is a candidate, never the institution's hit
    assert log["hits"]["delega di fiducia"] == ["901 c.c.", "902 c.c.", "903 c.c."]
    assert log["chapter"] == {"delega di fiducia": ["905 c.c.", "904 c.c."]}


def test_the_reranker_orders_the_chapters_articles_under_the_unchanged_cap(fetched, logged):
    assert flow.GRADE_CAP == 80 and fr.INDEX_KEPT == 3
    chapter, _ = fr.index_channel(None, DOCS, "delega di fiducia", "c.c.", index=_index())
    others = [{"_article": (str(n), "c.c."), "_fused_rank": k, "s": {"titolo_articolo": f"Rubrica {n}"}}
              for k, n in enumerate(range(2001, 2081), 1)]
    rows = others + chapter                 # 85 candidates: the chapter's last by the retrieval's rank
    best = {"904": 0.99, "905": 0.98, "901": 0.97, "902": 0.96, "903": 0.95}

    def score(query, documents, timeout=None, requests_max=None):
        return [best.get(d.split()[1], 0.1) for d in documents]
    positions = flow.rerank_candidates(rows, "Il delegato ha concluso il contratto senza potere.", score=score)
    assert {flow._label(k) for k in positions} >= {"901 c.c.", "902 c.c.", "903 c.c.", "904 c.c.", "905 c.c."}
    kept, cap_log = flow.grade_cap(rows, [], reranked=positions)
    labels = {f"{r['_article'][0]} {r['_article'][1]}" for r in kept}
    assert cap_log["kept"] == flow.GRADE_CAP                          # the cap unchanged
    assert {"904 c.c.", "905 c.c."} <= labels                         # the reranker brings them inside it
    assert len(cap_log["dropped"]) == len(rows) - flow.GRADE_CAP
    unranked, _ = flow.grade_cap(rows, [])                           # without the reranker: the retrieval's rank
    assert "904 c.c." not in {f"{r['_article'][0]} {r['_article'][1]}" for r in unranked}
