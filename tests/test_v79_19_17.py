"""v79.19.17, on v79.19.16: scripts/answer_trace.py -- one answer's trace (the frame; every article retrieved, by the
stages that found it; where each one stopped or its road to the writer; the writer's material in order; its checks;
the seconds by stage) from a saved state, a session, a held-out answer, a diagnose_long case or a recall result; and the
flow's own bookkeeping it reads (state["retrieved_by"]: defensive_generation.fusion_stages / baseline_stages on each
fusion row, interactive_flow.found_by / note_found for the later stages). Synthetic fixtures only (invented names and
facts); no model, no graph, no database.
"""

import importlib.util
import inspect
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
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import defensive_generation as dg, interactive_flow as flow  # noqa: E402
import answer_trace as T  # noqa: E402

QUESTION = "Posso impugnare la delibera, entro quale termine e davanti a chi?"
PIECES = ["Posso impugnare la delibera?", "Entro quale termine?", "Davanti a chi?"]


def row(number, code, **tags):
    return {"_article": [number, code], "s": {"name": number}, "d": {"name": code}, **tags}


def state():
    """An invented condominium case's answer state: one article for every place an article can stop."""
    return {
        "schema": 1,
        "case_frame": {"frame": {"rito": {"valore": "civile"}}, "seconds": 9.9},
        # the settled frame: the read's result, its fields under «frame» (case_frame.settle)
        "frame": {"settled": True, "seconds": 4.2, "error": "", "fallback": ["cliente"], "from_rules": [],
                  "frame": {"rito": {"valore": "civile", "intake": "civile"}, "ruolo": {"valore": "attore"},
                            "stadio": {"valore": "pre_contenzioso"}, "cliente": {"nome": "Marta Bellini"},
                            "addebito_o_domanda": {"articolo": "1137 c.c.", "descrizione": "impugnazione della delibera"},
                            "istituto": {"testo": "impugnazione delle delibere assembleari"},
                            "quesiti": [QUESTION], "sottoquesiti": {QUESTION: PIECES}}},
        "analysis": {"frame": {"areas": ["civile"]}},
        "charge": {"article": "1137 c.c.", "rule": "user_article", "by_name": ["1137 c.c."]},
        "retrieved": ["1137 c.c.", "1136 c.c.", "2377 c.c.", "585 c.p.p.", "1129 c.c.", "1118 c.c.", "1110 c.c.",
                      "1105 c.c.", "1123 c.c.", "21 c.c.", "1102 c.c.", "1109 c.c.", "1134 c.c.", "1124 c.c."],
        "retrieved_by": {"1137 c.c.": ["vector·primary", "fulltext", "institution"], "1136 c.c.": ["vector·shared"],
                         "2377 c.c.": ["distill"], "585 c.p.p.": ["fulltext"], "1129 c.c.": ["rulings_map"],
                         "1118 c.c.": ["vector·primary"], "1110 c.c.": ["code_search"],
                         "1105 c.c.": ["first_read·rubrica"], "1123 c.c.": ["frame_query"], "21 c.c.": ["vote"],
                         "1102 c.c.": ["issues"], "702 c.p.c.": ["rito"], "1134 c.c.": ["crossref"]},
        "gate_of": {"585 c.p.p.": "area_gate", "1118 c.c.": "grade_cap", "1110 c.c.": "grading"},
        "grade_funnel": {"capped": ["1118 c.c."]},
        "round1_graded": {"1137 c.c.": 3, "1136 c.c.": 2, "2377 c.c.": 2, "1129 c.c.": 2, "1105 c.c.": 1,
                          "1123 c.c.": 3, "21 c.c.": 3, "1102 c.c.": 2, "702 c.p.c.": 2, "1124 c.c.": 1},
        "grade3_cited": {"asked": 3, "to_2": ["1123 c.c."]},
        "topics": [{"title": "Impugnazione", "articles": ["1137 c.c.", "1136 c.c.", "1123 c.c.", "1129 c.c."],
                    "grades": {"1137 c.c.": 3, "1136 c.c.": 2, "1123 c.c.": 2, "1129 c.c.": 2}}],
        "others": [{"title": "Spese", "articles": ["1102 c.c."], "grades": {"1102 c.c.": 2}}],
        "rows": [row("1137", "c.c."), row("1136", "c.c."), row("2377", "c.c."), row("1123", "c.c."),
                 row("21", "c.c."), row("702", "c.p.c.", _rito_procedure="procedura del rito: impugnazione"),
                 row("1134", "c.c.", _source="broaden_article_crossref"), row("1124", "c.c.")],
        "reserve": [],
        "records": {"1137 c.c.": {"grade": 3, "kept": ["grado 3", "ancora del tema"]}, "1136 c.c.": {"grade": 2},
                    "2377 c.c.": {"grade": 2}, "1123 c.c.": {"grade": 2}, "21 c.c.": {"grade": 3},
                    "702 c.p.c.": {"grade": 2}, "1124 c.c.": {"grade": 1, "dropped": "non scrivibile"}},
        "applicability": {"verdicts": {"1136 c.c.": {"fit": "si", "state": "verified"},
                                       "2377 c.c.": {"fit": "no", "state": "verified"},
                                       "1123 c.c.": {"fit": "no", "state": "verified_weak", "failing": "cita_fatti"}},
                          "not_judged": ["702 c.p.c."]},
        "opinion_writer": {"text": "Il parere.", "articles": ["1137 c.c.", "21 c.c.", "1136 c.c."],
                           "material": {"lines": ["1137 c.c."], "general_part": [], "grade3": ["21 c.c."],
                                        "grade2": ["1136 c.c.", "702 c.p.c."],
                                        "grade2_why": {"1136 c.c.": "confermato dal giudizio di applicabilità",
                                                       "702 c.p.c.": "procedura del rito"},
                                        "grade2_withheld": ["1123 c.c."], "fit_rejected": ["2377 c.c."],
                                        "fit_confirmed": ["1136 c.c."]},
                           "checks": {"articles_removed": [{"articles": ["1418 c.c."], "sentence": "Ai sensi..."}],
                                      "rulings_stripped": ["Cass. 1234/2020"],
                                      "terms_flagged": [{"terms": ["entro 30 giorni"], "sentence": "Entro 30 giorni."}],
                                      "terms_unmarked_by_known": [], "facts_contested": []},
                           "omitted": ["702 c.p.c."], "material_chars": 21000, "seconds": 61.0, "call_s": 58.2},
        "timings": {"analysis_s": 40.0, "retrieval_s": 100.0, "first_read_s": 18.0,
                    "round1_stages": {"select_fusion_branches_s": 19.0, "grading_s": 33.0, "frame_query_s": 1.6,
                                      "analysis_s": 40.1},
                    "answer_stages": {"opinion_writer_s": 61.0, "applicability_fit_s": 12.0}, "applicability_s": 12.1},
    }


STOPS = {"1137 c.c.": ("writer", "line"), "21 c.c.": ("writer", "grade 3"),
         "1136 c.c.": ("writer", "grade 2: confermato dal giudizio di applicabilità"),
         "702 c.p.c.": ("omitted (the writer's size limit)", "grade 2: procedura del rito, omitted"),
         "2377 c.c.": ("fit «no» (no·verified)", "removed by the fit"),
         "1123 c.c.": ("withheld (grade 2, no road)", "withheld"),
         "1124 c.c.": ("record dropped: non scrivibile", "-"), "1134 c.c.": ("saved, no record", "-"),
         "1102 c.c.": ("topic spilled (TOPICS_MAX)", "-"), "1129 c.c.": ("topic limit (TOPIC_ARTICLES)", "-"),
         "1105 c.c.": ("grade 1", "-"), "1118 c.c.": ("grade cap", "-"),
         "1110 c.c.": ("grading prefilter (never graded)", "-"), "585 c.p.p.": ("gate: area_gate", "-"),
         "1109 c.c.": ("not graded", "-")}


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


# --- the flow's bookkeeping ------------------------------------------------------------------------------------------

def test_fusion_rows_say_which_search_found_them():
    vector = dg._refs_by_index([(dg._CASE_POOL_PRIMARY_INDEX, ["a"]), ("section_embeddings_v2", ["b"])],
                               lambda rows: [(x, "c.c.") for x in rows], None, {})
    assert isinstance(vector, dg.FoundRefs) and list(vector) == [("a", "c.c."), ("b", "c.c.")]
    assert vector.by == {("a", "c.c."): ["vector·primary"], ("b", "c.c."): ["vector·shared"]}
    fulltext = [("c", "c.c."), ("a", "c.c.")]
    merged = dg.baseline_stages(vector, fulltext)
    assert list(merged) == dg._fusion_best_rank_merge(vector, fulltext)          # the ranking unchanged
    assert merged.by[("a", "c.c.")] == ["vector·primary", "fulltext"] and merged.by[("c", "c.c.")] == ["fulltext"]
    assert dg.baseline_stages([("d", "c.c.")], []).by == {("d", "c.c."): ["vector"]}       # a plain list: «vector»
    others = [("distill", {("a", "c.c.")}), ("frame_search", set()), ("issues", {("e", "c.c.")})]
    assert dg.fusion_stages(("a", "c.c."), merged, {("a", "c.c.")}, {("a", "c.c.")}, others, {("a", "c.c.")},
                            mapped=True, voted=True) == ["vector·primary", "fulltext", "institution", "distill",
                                                         "rulings_map", "vote", "named"]
    assert dg.fusion_stages(("e", "c.c."), merged, {("e", "c.c.")}, set(), others, set()) == ["code_search", "issues"]
    assert dg.fusion_stages(("f", "c.c."), [("f", "c.c.")], set(), set(), [], set()) == ["baseline"]
    src = inspect.getsource(dg._select_articles_fusion)
    assert 'row["_found_by"] = fusion_stages(' in src


def test_the_flow_keeps_every_stage_and_the_late_rows_in_the_gate_tracking():
    assert flow.found_by({"_found_by": ["vector·primary"], "_source": "broaden_article_crossref"}) == \
        ["vector·primary", "crossref"]
    assert flow.found_by({"_first_read": "x", "_first_read_channel": "rubrica", "_frame_query": "quesito 1",
                          "_rule_anchor": "r", "_rito_procedure": "p", "_related": "y"}) == \
        ["relations", "first_read·rubrica", "frame_query", "rule_anchor", "rito"]
    assert flow.found_by({"_source": "something_new"}) == ["something_new"] and flow.found_by({}) == ["pool"]
    found, every = {}, [{"article": "1137 c.c.", "rank": 1}]
    flow.note_found(found, [row("1137", "c.c.", _found_by=["fulltext"])], every)
    flow.note_found(found, [row("1137", "c.c.", _first_read="i"), row("1123", "c.c.", _frame_query="quesito 1"),
                            {"no": "article"}], every)
    assert found == {"1137 c.c.": ["fulltext", "first_read"], "1123 c.c.": ["frame_query"]}
    assert every == [{"article": "1137 c.c.", "rank": 1}, {"article": "1123 c.c.", "rank": 2}]
    gates = {}
    flow.track_gate(every, gates, "area_gate", [row("1137", "c.c.")])              # the late row is tracked too
    assert gates == {"1123 c.c.": "area_gate"}
    src = inspect.getsource(flow)
    assert '"retrieved_by": _jsonable(found.get("retrieved_by") or {})' in src
    assert 'out["retrieved_by"] = dict(retrieved_by)' in src
    assert src.count("note_found(") >= 6      # the fusion's rows, the first read, frame query, rule anchors, rito


# --- the trace -------------------------------------------------------------------------------------------------------

def test_every_article_with_where_it_stopped(tmp_path):
    view = T.views_of(write(tmp_path, "state.json", state()))[0]
    rows = {r["article"]: r for r in T.article_rows(view)}
    for label, (stop, writer) in STOPS.items():
        assert (rows[label]["stop"], rows[label]["writer"]) == (stop, writer), label
    assert rows["1123 c.c."]["grade_text"] == "3→2 re-ask" and rows["702 c.p.c."]["fit"] == "not judged (procedure)"
    assert rows["1123 c.c."]["fit"] == "no·verified_weak·cita_fatti"
    assert rows["1137 c.c."]["stages"] == ["vector·primary", "fulltext", "institution", "by_name"]
    assert rows["702 c.p.c."]["stages"] == ["rito"] and rows["1109 c.c."]["stages"] == ["pool"]
    assert [r["first"] for r in T.article_rows(view)][:2] == ["vector·primary", "vector·primary"]


def test_the_report_has_the_six_sections(tmp_path):
    text = T.render(T.views_of(write(tmp_path, "state.json", state()))[0])
    for heading in ("## 1. The frame", "## 2-3. Every article", "## 4. The writer's material, in order",
                    "## 5. The writer's checks", "## 6. Seconds by stage"):
        assert heading in text
    assert f"  1. {QUESTION}" in text and "     (a) Posso impugnare la delibera?" in text and "(c) Davanti a chi?" in text
    assert "- rito: civile" in text and "- matter: civile" in text and "- charge settled: 1137 c.c. (user_article)" in text
    assert "- charge or claim: 1137 c.c. impugnazione della delibera" in text
    assert "- frame read: ok; 4.2 s; rules' fields: cliente" in text and "- client: Marta Bellini" in text
    assert "1. 1137 c.c. -- line (grade 3)" in text and "3. 1136 c.c. -- grade 2: confermato" in text
    assert "not in the writer's message (the size limit): 702 c.p.c." in text
    assert "- articles removed: 1" in text and "- rulings stripped: 1" in text and "- terms flagged: 1" in text
    assert "- facts contested: 0" in text and "| select_fusion_branches_s | 19.0 |" in text
    assert "| opinion_writer call | 58.2 |" in text and "| frame read | 4.2 |" in text
    assert "| analysis_s | 40.1 |" in text and "| analysis_s | 40.0 |" not in text     # the meter's, once
    assert "| vector·primary | 2 | 1 |" in text and "| rito | 1 | 0 |" in text
    assert "retrieved 14, graded 10, saved 8, records 7, at the writer 3" in text


def test_the_table_sorts(tmp_path):
    view = T.views_of(write(tmp_path, "state.json", state()))[0]
    assert [r["article"] for r in T.article_rows(view, "rank")][:3] == ["1137 c.c.", "1136 c.c.", "2377 c.c."]
    assert [r["stop"] for r in T.article_rows(view, "stop")][:3] == ["writer"] * 3
    assert T.article_rows(view, "grade")[0]["grade"] == 3
    assert [r["article"] for r in T.article_rows(view, "article")][:2] == ["1102 c.c.", "1105 c.c."]


def test_a_session_an_answer_and_a_sessions_file(tmp_path, capsys):
    s = state()
    session = {"session_id": "sess-1", "anchors": {"interactive": s}}
    assert T.views_of(write(tmp_path, "session.json", session))[0]["frame"]["rito"] == "civile"
    assert T.views_of(write(tmp_path, "anchors.json", session["anchors"]))[0]["writer"]["reached"]
    sessions = write(tmp_path, "sessions.json", {"sessions": [{"session_id": "other", "anchors": {}}, session]})
    assert T.views_of(sessions, session="sess-1")[0]["title"] == "session sess-1"
    with pytest.raises(SystemExit, match="name the session"):
        T.views_of(sessions)
    with pytest.raises(SystemExit, match="no interactive state"):
        T.views_of(sessions, session="other")
    heldout = tmp_path / "heldout"
    heldout.mkdir()
    write(heldout, "2026-11-30_ab12cd34.json", {"id": "2026-11-30_ab12cd34", "session_id": "sess-1", "answer": "x"})
    got = T.views_of(str(heldout), answer="2026-11-30_ab12cd34", sessions=sessions)
    assert got[0]["title"] == "answer 2026-11-30_ab12cd34 (session sess-1)"
    with pytest.raises(SystemExit, match="needs --sessions"):
        T.views_of(str(heldout), answer="2026-11-30_ab12cd34")
    out = tmp_path / "trace.md"
    assert T.main([sessions, "--session", "sess-1", "--sort", "rank", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Answer trace: session sess-1")
    assert "wrote" in capsys.readouterr().out


def recall_case():
    """A recall result's case, as retrieval_recall stores it before 79.19.17 (no retrieved_by, no given)."""
    return {"id": "cond_tetto", "set": "new6", "area": "civile",
            "expected": {"1137 c.c.": [], "1136 c.c.": []},
            "found_by": {"1137 c.c.": ["vector", "first_read"], "1136 c.c.": []},
            "round1": {"retrieved": ["1137 c.c.", "1136 c.c.", "2377 c.c.", "585 c.p.p."],
                       "gate_of": {"585 c.p.p.": "area_gate"}, "funnel": {"capped": []},
                       "graded": {"1137 c.c.": 3, "1136 c.c.": 2, "2377 c.c.": 3}, "grades_all": {"585 c.p.p.": 0},
                       "saved": [["1137", "c.c."], ["1136", "c.c."], ["2377", "c.c."]], "saved_grades": {},
                       "cap": {"articles": [], "spilled_articles": []},
                       "frame_query": {"tagged": ["1136 c.c."], "added": []},
                       "paths": {"1136 c.c.": ["hybrid_map.hypotheses"]},
                       "rito_procedure": {"rito": "civile", "articles": []},
                       "stages_s": {"grading_s": 30.0},
                       "writer": {"reached": True, "expected": ["1137 c.c."], "noise": ["2377 c.c."],
                                  "records": {"1137 c.c.": 3, "1136 c.c.": 2, "2377 c.c.": 3},
                                  "material": {"lines": ["1137 c.c."], "grade3": ["2377 c.c."], "grade2": [],
                                               "grade2_withheld": ["1136 c.c."]},
                                  "fit": {"verdicts": [{"article": "1136 c.c.", "fit": "no", "state": "verified"}]},
                                  "human_chars": 9000, "timings": {"answer_stages": {"plan_s": 20.0}},
                                  "frame": {"seconds": 5.5, "frame": {
                                      "rito": {"valore": "civile"}, "quesiti": [QUESTION],
                                      "addebito_o_domanda": [{"articolo": "1137 c.c."}, {"descrizione": "spese"}]}},
                                  "charge": {"article": "1137 c.c.", "rule": "user_article"}}}}


def test_a_recall_result(tmp_path):
    path = write(tmp_path, "recall.json", {"results": [recall_case(), {**recall_case(), "id": "other"}]})
    assert len(T.views_of(path)) == 2
    view = T.views_of(path, case="cond_tetto")[0]
    rows = {r["article"]: r for r in T.article_rows(view)}
    assert rows["1137 c.c."]["stages"] == ["vector°", "first_read°"] and rows["1137 c.c."]["key"]
    assert rows["1136 c.c."]["stages"] == ["rulings_map", "frame_query"] and rows["1136 c.c."]["stop"].startswith("withheld")
    assert (rows["1137 c.c."]["stop"], rows["2377 c.c."]["stop"]) == ("writer", "writer")
    assert rows["585 c.p.p."]["stop"] == "grade 0"
    text = T.render(view)
    assert "the recall stops at the writer's call: no opinion, no checks (writer's message 9000 chars)" in text
    assert "key articles 2, at the writer 1" in text and "**1137 c.c.** (key)" in text
    assert "no retrieved_by (a recall before 79.19.17)" in text and "| plan_s | 20.0 |" in text
    assert "- charge or claim: 1137 c.c.; spese" in text and "- frame read: ok; 5.5 s" in text
    assert "| frame read | 5.5 |" in text and f"  1. {QUESTION}" in text
    with pytest.raises(SystemExit, match="no case"):
        T.views_of(path, case="missing")
    new = recall_case()
    new["round1"]["retrieved_by"] = {"1136 c.c.": ["vector·shared"]}
    rows = {r["article"]: r for r in T.article_rows(T.from_recall(new, "x"))}
    assert rows["1136 c.c."]["stages"] == ["vector·shared", "frame_query"]


def test_a_diagnose_long_case_with_the_state_fields(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("diagnose_long_17", ROOT / "scripts" / "diagnose_long.py")
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    assert set(T.STATE_KEYS) - {"records"} <= set(dl.TRACE_KEYS) and "intake" not in dl.TRACE_KEYS
    monkeypatch.setattr(dl, "mentioned_score", lambda *a, **k: {})
    record = {"id": "cond_tetto", "kind": "interactive", "version": "79.19.17", "intake": {"rito": "civile"},
              "errors": [], "events": []}
    dl._sim_tail(record, state(), {"expected": []}, None, {}, "", [])
    assert record["retrieved_by"] and record["opinion_writer"] and record["intake"] == {"rito": "civile"}
    run = tmp_path / "run" / "cases"
    run.mkdir(parents=True)
    write(run, "cond_tetto.json", record)
    views = T.views_of(str(tmp_path / "run"))
    assert len(views) == 1 and views[0]["title"] == "cond_tetto (diagnose_long, interactive, 79.19.17)"
    rows = {r["article"]: r for r in T.article_rows(views[0])}
    assert all(rows[label]["stop"] == stop for label, (stop, _) in STOPS.items())


def test_an_older_diagnose_long_case_from_its_events(tmp_path):
    events = [["interactive_area_gate", {"dropped": ["585 c.p.p."]}, None],
              ["interactive_grade_funnel", {"capped": ["1118 c.c."]}, None],
              ["interactive_topic_rows_cap", {"articles": ["1129 c.c."], "spilled": {"articles": ["1102 c.c."]}}, None],
              ["interactive_frame_query", {"tagged": ["1123 c.c."], "added": []}, None],
              ["interactive_first_read_search", {"hits": {"impugnazione": ["1137 c.c."]}, "seconds": 3.0}, None],
              ["interactive_grade3_cited_round1", {"to_2": ["1123 c.c."]}, None],
              ["interactive_applicability_second_judge", {"verdicts": {"2377 c.c.": {"fit": "no", "state": "verified"}},
                                                          "not_judged": []}, None],
              ["interactive_opinion_writer", {"articles": ["1137 c.c."], "material": {"lines": ["1137 c.c."],
                                                                                      "fit_rejected": ["2377 c.c."]},
                                              "opinion_checks": {"rulings_stripped": ["Cass. 1/2020"]}}, None],
              ["interactive_retrieval", {"grading_s": 30.0, "frame_query_s": 1.0}, None]]
    record = {"id": "cond_tetto", "kind": "interactive", "events": events,
              "records": {"1137 c.c.": {"grade": 3}, "2377 c.c.": {"grade": 2}}, "timings": {}}
    view = T.views_of(write(tmp_path, "case.json", record))[0]
    rows = {r["article"]: r for r in T.article_rows(view)}
    assert rows["585 c.p.p."]["stop"] == "gate: area_gate" and rows["1118 c.c."]["stop"] == "grade cap"
    assert rows["1137 c.c."]["stop"] == "writer" and rows["1137 c.c."]["stages"] == ["first_read"]
    assert rows["2377 c.c."]["stop"].startswith("fit «no»") and rows["1123 c.c."]["stages"] == ["frame_query"]
    text = T.render(view)
    assert "no state fields in this record (before 79.19.17)" in text and "- rulings stripped: 1" in text
    assert "| grading_s | 30.0 |" in text


def test_the_recall_stores_what_the_trace_reads():
    import retrieval_recall as R
    view = R.round1_view({"retrieved_by": {"1137 c.c.": ["fulltext"]}})
    assert view["retrieved_by"] == {"1137 c.c.": ["fulltext"]}
    w = R.at_writer({"reached": True, "given": ["1137 c.c."], "frame": {"quesiti": [QUESTION]},
                     "charge": {"article": "1137 c.c."}}, {})
    assert w["given"] == ["1137 c.c."] and w["frame"]["quesiti"] == [QUESTION] and w["charge"]["article"] == "1137 c.c."
    src = inspect.getsource(R.writer_view)
    assert 'out["frame"] = dict(state.get("frame") or (state.get("case_frame") or {}).get("frame") or {})' in src
