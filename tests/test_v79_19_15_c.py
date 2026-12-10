"""v79.19.15, on 02fd73f: item 4 (a record the build left «non scrivibile» and graded 2+ later is writable) and item 5
(the frame's own queries: one per quesito, one for the pretesa / addebito sentence, on the primary index, merged into
round 1). The fit guards (item 1) are in tests/test_v79_19_15_ab.py. Synthetic fixtures only (invented names and
facts, archive names); no model, no database.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.rag import interactive_flow as flow, issue_records as IR  # noqa: E402
import test_v79_19_10 as T10  # noqa: E402


# --- item 4: «non scrivibile» cleared by a later grade 2+ ---------------------------------------------------------------

def test_a_later_grade_2_or_more_makes_an_unwritable_record_writable():
    rec = {"article": "52 c.p.", "grade": None, "dropped": IR.UNWRITABLE, "kept": ["elencato nel tema"]}
    assert IR.graded_later(rec, 3) is True
    assert rec["dropped"] is None and rec["kept"] == ["grado 3"]
    low = {"article": "55 c.p.", "grade": None, "dropped": IR.UNWRITABLE, "kept": ["elencato nel tema"]}
    assert IR.graded_later(low, 1) is False and low["dropped"] == IR.UNWRITABLE      # grade 1: still not writable
    other = {"article": "56 c.p.", "grade": None, "dropped": "prefiltro (fuori dai primi N per somiglianza)", "kept": []}
    assert IR.graded_later(other, 3) is False and other["dropped"].startswith("prefiltro")   # another drop stays


def test_general_part_grading_clears_the_builds_unwritable_label(monkeypatch):
    from src.rag import defensive_generation as dg
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    events = T10._gp_events(monkeypatch)
    monkeypatch.setattr(dg, "_filter_applicable_articles", lambda f, r, rows, a: [
        dict(x, _grade=3 if x["_article"][0] == "52" else 2 if x["_article"][0] == "55" else 1) for x in rows])
    state = T10._pini(**{"52 c.p.": IR.UNWRITABLE, "55 c.p.": IR.UNWRITABLE, "62 c.p.": IR.UNWRITABLE})
    state["client"] = {"name": "Paolo Sarti"}
    rows = [T10._row("52", T10.ART_52), T10._row("55", "Quando, nel commettere alcuno dei fatti preveduti dagli articoli "
                                                       "51, 52, 53 e 54, si eccedono colposamente i limiti."),
            T10._row("62", "Attenuano il reato, quando non ne sono elementi costitutivi.")]
    got = flow.general_part_grading(state, {"rito": "penale"}, rows)
    assert sorted(got) == ["52 c.p.", "55 c.p.", "62 c.p."]
    recs = state["records"]
    assert recs["52 c.p."]["dropped"] is None and recs["52 c.p."]["kept"][0] == "grado 3"
    assert recs["55 c.p."]["dropped"] is None and recs["55 c.p."]["kept"][0] == "grado 2"
    assert recs["62 c.p."]["dropped"] == IR.UNWRITABLE and recs["62 c.p."]["grade"] == 1       # graded 1: as before
    [g] = T10._gate(events)
    assert g["writable"] == ["52 c.p.", "55 c.p."]


# --- item 5: the frame's own queries -------------------------------------------------------------------------------------

FRAME = {"frame": {"quesiti": ["Posso impugnare la delibera, entro quale termine e davanti a chi?",
                               "Chi paga?", "Posso impugnare la delibera, entro quale termine e davanti a chi?"],
                   "addebito_o_domanda": {"articolo": None, "descrizione": "annullamento della delibera",
                                          "frase": "sono stati approvati lavori straordinari al tetto per 120.000 euro"}}}


def test_the_queries_are_each_quesito_then_the_addebitos_sentence_once_each():
    assert flow.frame_queries(FRAME) == [
        ("quesito 1", "Posso impugnare la delibera, entro quale termine e davanti a chi?"),
        ("addebito", "sono stati approvati lavori straordinari al tetto per 120.000 euro")]      # «Chi paga?»: 2 words
    many = {"frame": {"addebiti": [{"frase": "la prima pretesa del caso"}, {"frase": "la seconda pretesa del caso"}]}}
    assert flow.frame_queries(many) == [("addebito", "la prima pretesa del caso")]            # the principal one
    assert flow.frame_queries(None) == [] and flow.frame_queries({"frame": None}) == []


class _Session:
    def __init__(self, hits):
        self.hits, self.asked = hits, []

    def run(self, query, **kw):
        self.asked.append(kw)
        rows = self.hits.pop(0)

        class _R:
            def data(self_inner):
                return rows
        return _R()


def _hit(n, doc="Codice Civile 2026"):
    return {"name": f"{n}.0.0", "doc_name": doc, "score": 0.9}


def test_frame_query_rows_tag_the_candidates_and_add_the_new_ones_at_their_place(monkeypatch):
    from src.rag import article_text, defensive_generation as dg
    monkeypatch.setattr(dg, "_CASE_POOL_PRIMARY_INDEX", "primary_section_embeddings_v2")
    logged = []
    monkeypatch.setattr(flow, "_log", lambda e, d, ms=None: logged.append((e, d)))
    monkeypatch.setattr(article_text, "fill_texts", lambda session, rows, store=None: None)
    session = _Session([[_hit("1137"), _hit("1136"), {"name": "Titolo II", "doc_name": "Codice Civile 2026"}],
                        [_hit("1123"), _hit("1137"), _hit("5", "Manuale di diritto condominiale")]])
    rows = [{"_article": ("1136", "c.c."), "_fused_rank": 4, "s": {}}]
    fetched = []

    def fetch(refs):
        fetched.append(list(refs))
        return [{"_article": tuple(r), "s": {"plain_text": "testo"}} for r in refs]
    out = {}
    got = flow.frame_query_rows(session, [], None, rows, flow.frame_queries(FRAME), out,
                                embed=lambda texts: [[0.1] * 3 for _ in texts], fetch=fetch)
    assert [kw["index"] for kw in session.asked] == ["primary_section_embeddings_v2"] * 2
    assert session.asked[0]["fetch"] == flow.FRAME_QUERY_K * flow.FRAME_QUERY_OVERFETCH
    # 79.19.40.17 (part B3): two new rows of one rank in the article id's order (1123 before 1137)
    assert [r["_article"] for r in got] == [("1136", "c.c."), ("1123", "c.c."), ("1137", "c.c.")]
    assert got[0]["_frame_query"] == "quesito 1" and got[0]["_fused_rank"] == 4       # a candidate: tagged, rank kept
    assert got[2]["_fused_rank"] == 1 and got[2]["_frame_query"] == "quesito 1"       # its best place over the queries
    assert got[1]["_fused_rank"] == 1 and got[1]["_frame_query"] == "addebito"
    assert fetched == [[("1137", "c.c."), ("1123", "c.c.")]]                          # the manual never (a book)
    log = out["frame_query"]
    assert log["tagged"] == ["1136 c.c."] and log["added"] == ["1123 c.c.", "1137 c.c."] and log["missing"] == []
    assert [q["kind"] for q in log["queries"]] == ["quesito 1", "addebito"] and "errors" not in log
    assert [e for e, _ in logged] == ["frame_query"]
    # k 0 (FRAME_QUERY_K=0), no query: the rows as given, nothing asked
    monkeypatch.setenv("FRAME_QUERY_K", "0")
    assert flow.frame_query_rows(_Session([]), [], None, rows, flow.frame_queries(FRAME), {}) == rows
    monkeypatch.delenv("FRAME_QUERY_K")
    assert flow.frame_query_rows(_Session([]), [], None, rows, [], {}) == rows


def test_a_failed_query_or_embedding_leaves_round_1_as_it_was(monkeypatch):
    monkeypatch.setattr(flow, "_log", lambda e, d, ms=None: None)

    class _Broken:
        def run(self, query, **kw):
            raise RuntimeError("no such index")
    rows = [{"_article": ("1136", "c.c."), "s": {}}]
    out = {}
    assert flow.frame_query_rows(_Broken(), [], None, rows, [("quesito 1", "una domanda del caso")], out,
                                 embed=lambda texts: [[0.1]]) == rows
    assert out["frame_query"]["errors"]["quesito 1"].startswith("RuntimeError")

    def no_embedding(texts):
        raise RuntimeError("embedding down")
    out = {}
    assert flow.frame_query_rows(_Broken(), [], None, rows, [("quesito 1", "una domanda del caso")], out,
                                 embed=no_embedding) == rows
    assert "embedding" in out["frame_query"]["errors"] and out["frame_query"]["queries"] == []


def test_a_frame_query_hit_keeps_its_query_in_the_records_kept_reasons():
    topics = [{"title": "Impugnazione", "anchor": "1137 c.c.", "articles": ["1137 c.c."], "grades": {"1137 c.c.": 3}}]
    rows = [{"_article": ("1137", "c.c."), "_frame_query": "quesito 1",
             "s": {"plain_text": "Contro le deliberazioni contrarie alla legge.", "titolo_articolo": "Impugnazione"}}]
    recs = IR.build(topics, rows, {})
    assert "ricerca dal quadro: quesito 1" in recs["1137 c.c."]["kept"]
    assert json.dumps(recs)          # the record as before otherwise, serialisable
