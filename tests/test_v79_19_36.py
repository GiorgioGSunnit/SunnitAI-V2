"""v79.19.36 (Flav, 3 Dec) -- the line decision, rebuilt: A the line candidates (ordered, at most six), B the one call
(a JSON array of roles, read strictly, one retry, candidate 1 as the fallback), C the step's reserve, D the recall's
--stability, E the boot's warm-up and the rule_anchors window's graph queries one line each, F no Capo / Sezione pull from
the first read. Synthetic fixtures only; no model, no graph.
"""

import json
import os
import sys
import time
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

from src.rag import analysis_step as A  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import stage_meter  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")



def _norm(article, rubrica="", text="", remedy=False, fit="", fit_no=False, elements=()):
    return {"article": article, "rubrica": rubrica or f"Rubrica {article}", "text": text or f"Testo dell'art. {article}.",
            "elements": [{"id": f"r{i}", "testo": t, "eid": f"A{L._A()._id_token(article)}:E{i + 1}"}
                         for i, t in enumerate(elements)],
            "periods": [], "fit": fit, "remedy": remedy, **({"fit_no_verified": True} if fit_no else {})}


def _inp(**over):
    norms = [_norm("901 c.c."), _norm("902 c.c."), _norm("903 c.c."), _norm("1455 c.c."), _norm("1453 c.c.", remedy=True),
             _norm("1655 c.c."), _norm("904 c.c.", fit_no=True), _norm("905 c.c."), _norm("906 c.c."),
             _norm("907 c.c.")]
    grades = {"901 c.c.": 2, "902 c.c.": 3, "903 c.c.": 3, "1455 c.c.": 2, "1453 c.c.": 3, "1655 c.c.": 1,
              "904 c.c.": 3, "905 c.c.": 3, "906 c.c.": 3, "907 c.c.": 3}
    inp = {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
           "places": {"902 c.c.": {"rerank": 7}, "903 c.c.": {"rerank": 2}, "905 c.c.": {"rerank": 5},
                      "906 c.c.": {"rerank": 1}, "907 c.c.": {}},
           # v79.19.36.2: a civil frame has no «addebito definito» slot -- the settled article is the claim's first,
           # as analysis_step.civil_input builds a civil part's input (test_v79_19_36_2.py: the civil order)
           "settled_charge": "901 c.c.", "institution_claim": {"articles": ["901 c.c.", "902 c.c."]},
           "contract_type": {"article": "1655 c.c.", "name": "appalto"},
           "sentences": [{"id": "S1", "text": "Il debitore non ha pagato: un grave inadempimento del contratto."}],
           "questions": ["Posso risolvere il contratto?"], "side": "attore", "claimant": True, "charge": ""}
    inp.update(over)
    return inp


# --- A. the candidates ------------------------------------------------------------------------------------------------

def test_the_candidates_come_in_the_brief_s_order_at_most_six_with_their_road():
    cands, others = L.line_candidates(_inp())
    assert [c["article"] for c in cands] == ["901 c.c.", "902 c.c.", "1455 c.c.", "1655 c.c.", "906 c.c.", "903 c.c."]
    # (3): 1453 c.c. is the map's first (a remedy: never), 1455 its second
    assert [c["id"] for c in cands] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    roads = [c["road"] for c in cands]
    # v79.19.36.2: a civil frame has no «addebito definito» slot -- 901 c.c. is the claim's first article here
    assert roads[0] == roads[1] == "pretesa o istituto del caso"
    assert roads[2].startswith("mappa della materia: ") and roads[3] == "tipo di contratto: appalto"
    assert roads[4:] == ["grado 3", "grado 3"]                   # the grade-3 records by the reranker's place
    assert [c["grade"] for c in cands] == [2, 3, 2, 1, 3, 3]
    assert all(c["text"] and c["rubrica"] for c in cands)
    # a remedy (1453) and a verified «no» (904) never; the rest of the grade 3 listed by id for «altro»
    assert [(o["id"], o["article"]) for o in others] == [("R1", "905 c.c."), ("R2", "907 c.c.")]


def test_the_matter_map_takes_at_most_its_places(monkeypatch):
    monkeypatch.setitem(L.config(), "max_matter_floor", 1)
    inp = _inp(norms=[_norm("1453 c.c."), _norm("1455 c.c."), _norm("1456 c.c."), _norm("902 c.c.")],
               settled_charge="", institution_claim={}, contract_type={},
               graded=[{"article": "902 c.c.", "grade": 3}], places={})
    cands, _ = L.line_candidates(inp)
    assert [(c["article"], c["road"].split(":")[0]) for c in cands] == [("1453 c.c.", "mappa della materia"),
                                                                         ("902 c.c.", "grado 3")]
    monkeypatch.setitem(L.config(), "max_matter_floor", 0)          # no bound: every map article first
    assert [c["article"] for c in L.line_candidates(inp)[0]] == ["1453 c.c.", "1455 c.c.", "1456 c.c.", "902 c.c."]
    assert json.load(open(L.DATA_FILE))["max_matter_floor"] == 2


def test_a_record_s_text_is_cut_and_its_length_kept():
    long = "parola " * 400
    cands, _ = L.line_candidates(_inp(norms=[_norm("901 c.c.", text=long)], institution_claim={"articles": ["901 c.c."]},
                                      contract_type={}))
    # v79.19.36.1: the fit's note and the record's text share the budget (tests/test_v79_19_36_1.py)
    assert len(cands[0]["text"]) + len(cands[0]["fit_note"]) == L.config()["max_text_chars"]
    assert cands[0]["text_chars"] == len(long.strip())


# --- B. the call --------------------------------------------------------------------------------------------------------

def test_the_prompt_asks_for_roles_only_with_the_ordering_rule_and_300_tokens():
    system = L.prompt_system()
    assert '"ruolo"' in system and "«subordinata»" in system and "«esclusa»" in system
    # v79.19.36.2: the ordering rule as a principle, no example case (test_v79_19_36_2.py)
    assert "Un diritto che il cliente ha già" in system and "il giudice dovrebbe costituire" in system
    assert L.request_kwargs()["max_tokens"] == 450 and L.request_kwargs()["temperature"] == 0
    cands, others = L.line_candidates(_inp())
    human = L.human_text(_inp(), cands, others)
    assert "[C1] art. 901 c.c." in human and "[R1] art. 905 c.c." in human and "S1." in human
    assert human.index("ARTICOLI CANDIDATI") < human.index("ALTRI ARTICOLI DI GRADO 2 O 3")     # v79.19.36 (hole 1)


def test_the_reply_is_read_strictly():
    ok = '[{"id": "C2", "ruolo": "linea", "perché": "Il contratto è inadempiuto."}]'
    assert L.parse_roles(ok) == [{"id": "C2", "ruolo": "linea", "perche": "Il contratto è inadempiuto."}]
    assert L.parse_roles("```json\n" + ok + "\n```")[0]["id"] == "C2"        # a fence the only wrapping
    for bad in ('Ecco: ' + ok, '{"id": "C2", "ruolo": "linea", "perché": "x"}', '[{"id": "C2", "ruolo": "principale",'
                ' "perché": "x"}]', '[{"id": "C2", "ruolo": "linea"}]', "[]", '[{"id": "C2", "ruolo": "linea", "per'):
        with pytest.raises(ValueError):
            L.parse_roles(bad)


def test_unknown_ids_are_dropped_a_listed_record_is_altro_and_one_linea_must_remain():
    cands, others = L.line_candidates(_inp())
    items = L.parse_roles(json.dumps([{"id": "C9", "ruolo": "linea", "perché": "x"},
                                      {"id": "R2", "ruolo": "linea", "perché": "y"},
                                      {"id": "C1", "ruolo": "subordinata", "perché": "z"}]))
    got = L.check_roles(items, cands, others)
    assert got["bad_ids"] == ["C9"] and got["altro"] == ["R2"]
    assert [(r["article"], r["ruolo"]) for r in got["roles"]] == [("907 c.c.", "linea"), ("901 c.c.", "subordinata")]
    with pytest.raises(ValueError):
        L.check_roles(L.parse_roles('[{"id": "C9", "ruolo": "linea", "perché": "x"}]'), cands, others)
    with pytest.raises(ValueError):
        L.check_roles(L.parse_roles('[{"id": "C1", "ruolo": "linea", "perché": "x"}, '
                                    '{"id": "C2", "ruolo": "linea", "perché": "y"}]'), cands, others)


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def test_one_call_decides_the_lines_and_the_elements_carry_the_records_verdicts():
    inp = _inp()
    inp["norms"][1] = _norm("902 c.c.", elements=("il contratto", "l'inadempimento", "la gravità"))
    inp["graded"][1] = {"article": "902 c.c.", "grade": 3, "elements": [
        {"id": "r0", "status": "provato"}, {"id": "r1", "status": "da provare", "contested": True},
        {"id": "r2", "status": "da provare"}]}
    call, seen = _replies(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il debitore non ha pagato."},
                                      {"id": "C1", "ruolo": "subordinata", "perché": "L'addebito resta."},
                                      {"id": "C3", "ruolo": "esclusa", "perché": "Non serve."}]))
    res = L.analyse(inp, call=call)
    assert res["status"] == "ok" and len(seen) == 1 and seen[0][1]["max_tokens"] == 450
    a = res["analysis"]
    assert a["linea_principale"]["articolo"] == "902 c.c." and a["linea_principale"]["stato"] == A.VERIFIED
    assert a["linea_principale"]["tesi"] == "Il debitore non ha pagato." and a["linea_principale"]["candidato"] == "C2"
    assert a["linea_subordinata"]["articolo"] == "901 c.c."
    assert [e["esito"] for e in a["elementi"]["902 c.c."]] == ["provato", "contestato", "da_provare"]
    assert all(e["origine"] == "record" for e in a["elementi"]["902 c.c."])
    assert res["line_step"]["lead"] == "902 c.c." and not res["line_step"]["fallback"]
    assert [c["article"] for c in res["line_step"]["candidates"]][:2] == ["901 c.c.", "902 c.c."]
    assert res["counters"]["line_step_candidates"] == 6 and res["counters"]["analysis_calls"] == 1
    v = A.view(res, inp)
    assert v["analysis"]["linea_principale"]["articolo"] == "902 c.c."


def test_a_malformed_reply_is_asked_once_more_with_the_same_input():
    call, seen = _replies("La linea è C2.", '[{"id": "C2", "ruolo": "linea", "perché": "x"}]')
    res = L.analyse(_inp(), call=call)
    assert res["status"] == "ok" and len(seen) == 2 and seen[0][0] == seen[1][0]
    assert res["counters"]["line_step_retried"] == 1 and res["calls"][0]["status"] == "malformed"
    assert res["calls"][0]["prompt"] and res["calls"][0]["reply"] == "La linea è C2."    # kept for the replay


def test_two_failures_and_candidate_1_leads():
    call, seen = _replies("nessun JSON", '[{"id": "C2", "ruolo": "subordinata", "perché": "x"}]')
    res = L.analyse(_inp(), call=call)
    assert len(seen) == 2 and res["status"] == "malformed" and res["counters"]["line_step_fallback"] == 1
    lead = res["analysis"]["linea_principale"]
    assert lead["articolo"] == "901 c.c." and lead["stato"] == L.FALLBACK_STATO and lead["regola"] == L.FALLBACK_RULE
    assert res["analysis"]["linea_subordinata"] is None and res["line_step"]["fallback"]
    v = A.view(res, _inp())                       # the fallback stands though the call failed
    assert v["analysis"]["linea_principale"]["articolo"] == "901 c.c."


def test_no_candidate_no_call_and_the_view_falls_back_as_before():
    call, seen = _replies("[]")
    res = L.analyse(_inp(norms=[], graded=[], places={}), call=call)
    assert res["status"] == A.NO_INPUT and not seen and res["analysis"] is None


def test_run_takes_the_line_step_by_default_and_the_old_step_with_the_flag_off(monkeypatch):
    got = []
    monkeypatch.setattr(L, "analyse", lambda inp, call=None, started=None: got.append("line") or {"status": "ok"})
    monkeypatch.setattr(A, "analyse", lambda inp, call=None, started=None: got.append("old") or {"status": "ok"})
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    A.run({}, inp={"norms": []})
    monkeypatch.setenv("LINE_STEP", "false")
    A.run({}, inp={"norms": []})
    assert got == ["line", "old"]


# --- C. the reserve -----------------------------------------------------------------------------------------------------

def test_the_step_s_25_seconds_are_its_own_whatever_round_1_took(monkeypatch):
    assert L.reserve_log() == {"reserve_s": 25.0, "answer_target_s": 240.0, "retrieval_budget_s": 215.0}
    budgets = []

    def once(messages, call, budget, attempt=0, kwargs=None, parse=None):
        budgets.append(round(budget))
        return {"status": "ok", "data": parse('[{"id": "C1", "ruolo": "linea", "perché": "x"}]'), "seconds": 0.1,
                "error": "", "reply": ""}
    monkeypatch.setattr(A, "call_once", once)
    L.analyse(_inp())                   # the reserve counts from the step's own start (analysis_step_run's t0)
    assert budgets == [25]
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    run = src[src.index("def analysis_step_run("):src.index("\ndef ", src.index("def analysis_step_run(") + 10)]
    # 79.19.40.46.1 (question 1): plus the seconds .46's passes spent before the step (0 with their switches off)
    assert run.index("t0 = time.time()") < run.index("analysis_step.run(state, inp=inp, started=t0 + spent)")
    assert run.index("spent = 0.0") < run.index("analysis_step.run(state, inp=inp, started=t0 + spent)")


def test_the_reserve_is_logged_at_round_1_s_start_and_the_retrieval_against_its_budget():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    start = src.index("def analyse_case(")
    body = src[start:src.index("\ndef ", start + 10)]
    assert body.index('_log("step_reserve", reserve)') < body.index("case_read.start(")
    assert '_log("retrieval_budget", reserve)' in body and '"step_reserve": reserve' in body


# --- D. --stability ---------------------------------------------------------------------------------------------------

def _result(cid, run, lead, fallback=False):
    return {"id": cid, "run": run, "round1": {"writer": {"lines": [lead] if lead else [], "analysis_step": {
        "line_step": {"fallback": fallback}}}}}


def test_the_stability_report_says_per_case_whether_the_lead_held_and_the_total():
    import retrieval_recall as RR
    results = [_result("a", 1, "1490 c.c."), _result("a", 2, "1490 c.c."), _result("a", 3, "1490 c.c."),
               _result("b", 1, "1453 c.c."), _result("b", 2, "1455 c.c.", True), _result("b", 3, "1453 c.c."),
               _result("c", 1, ""), _result("c", 2, ""), _result("c", 3, "")]
    st = RR.stability(results)
    assert [(c["id"], c["identical"]) for c in st["cases"]] == [("a", True), ("b", False), ("c", False)]
    assert st["identical"] == 1 and st["total"] == 3 and st["cases"][1]["fallbacks"] == [False, True, False]
    md = RR.stability_markdown(results)
    assert "the lead identical in 1 of 3 cases" in md and "| b | 3 | 1453 c.c. / 1455 c.c. / 1453 c.c. | no | 1 |" in md
    assert RR.stability_markdown([dict(r, run=None) for r in results]) == ""


def test_the_recall_runs_each_case_n_times_and_writes_each_run_s_summary(monkeypatch, tmp_path):
    import retrieval_recall as RR
    runs = []

    def run_case(case, backend, round1=True, writer=False):
        runs.append(case["id"])
        return {"id": case["id"], "expected": {}, "stages": {s: {"hits": []} for s in RR.STAGES}, "none": [],
                "misses": [], "found_by": {}, "round1": {"writer": {"lines": ["1490 c.c."]}}}
    monkeypatch.setattr(RR, "run_case", run_case)
    monkeypatch.setattr(RR, "markdown", lambda results, head="": "")
    out = tmp_path / "out.json"
    got = RR.main(["--cases", RR.CASES[0]["id"], "--stability", "3", "--out", str(out), "--md",
                   str(tmp_path / "out.md")], backend=object())
    assert runs == [RR.CASES[0]["id"]] * 3 and [r["run"] for r in got["results"]] == [1, 2, 3]
    saved = json.loads(out.read_text())
    assert set(saved["runs"]) == {"1", "2", "3"} and saved["stability"]["identical"] == 1


# --- E. the warm-up, the traced queries ---------------------------------------------------------------------------------

class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return list(self.rows)

    def __iter__(self):
        return iter(self.rows)


class _Session:
    def run(self, query, **kw):
        time.sleep(0.01)
        return _Result([{"n": 1}, {"n": 2}])


def test_each_graph_query_inside_rule_anchors_is_one_line_with_its_time_and_step(monkeypatch):
    logged = []
    monkeypatch.setattr(stage_meter, "_trace_log", lambda stage, entry: logged.append((stage, entry)))
    session = stage_meter._CountedSession(_Session())
    meter = stage_meter.Meter()
    with meter.active():
        meter.mark("select")
        session.run("MATCH (n) RETURN n").data()                  # not traced
        meter.mark("rule_anchors")
        flow._isolated("capo_gate", lambda: session.run("MATCH (d:Document)-[:CONTAINS]->(s:Section) RETURN s").data())
        list(session.run("MATCH (u:Unit) RETURN u"))
        meter.mark("grading")
    meter.stop()
    assert [s for s, _ in logged] == ["rule_anchors", "rule_anchors"]
    first, second = logged[0][1], logged[1][1]
    assert first["step"] == "capo_gate" and first["query"].startswith("MATCH (d:Document)") and first["rows"] == 2
    assert first["t"] >= 0 and first["s"] >= first["run_s"] and second["t"] >= first["t"] and second["step"] == ""
    log = meter.as_log()
    assert len(log["rule_anchors_queries"]) == 2 and "select_queries" not in log and log["rule_anchors_graph"] == 2


def test_the_idf_is_counted_once_at_boot(monkeypatch):
    from src.rag import vote_pool
    counted = []
    monkeypatch.setattr(vote_pool, "_computed", {"table": None, "started": False})
    monkeypatch.delenv(vote_pool.IDF_FILE_ENV, raising=False)

    def count(driver, database):
        counted.append(database)
        vote_pool._computed["table"] = ({}, 1.0)
    monkeypatch.setattr(vote_pool, "_count", count)
    assert vote_pool.warm(object(), "db") is True and vote_pool.warm(object(), "db") is True
    assert counted == ["db"]


def test_the_warm_up_runs_both_parts_and_logs_done_with_its_seconds(monkeypatch):
    from src.rag import vote_pool, warm_up
    seen = []
    monkeypatch.setattr(vote_pool, "warm", lambda driver, db: seen.append("idf") or True)
    monkeypatch.setattr(warm_up, "_anchors", lambda driver, db: seen.append("anchors"))
    logged = []
    monkeypatch.setattr(warm_up, "_log", lambda out: logged.append(out))
    out = warm_up.run()
    assert seen == ["idf", "anchors"] and out["done"] and out["idf_ready"] and out["error"] == ""
    assert {"seconds", "idf_s", "anchors_s"} <= set(out) and logged == [out]
    monkeypatch.setattr(warm_up, "_anchors", lambda driver, db: (_ for _ in ()).throw(RuntimeError("graph down")))
    assert "anchors: RuntimeError: graph down" in warm_up.run()["error"]          # never raises


def test_the_api_warms_up_on_boot():
    src = (ROOT / "src" / "chatbot" / "api.py").read_text(encoding="utf-8")
    life = src[src.index("async def _lifespan"):src.index("yield", src.index("async def _lifespan"))]
    assert "warm_up.run" in life and "run_in_executor" in life


# --- F. no pull from the first read ---------------------------------------------------------------------------------------

def test_the_first_read_pulls_no_chapter():
    asked = []

    def chapter(own, rows, inst, channel=""):
        asked.append(inst)
        return [{"_article": ("902", "c.c."), "d": {"id": "cc"}, "_chapter_candidate": "Capo I"}], []
    row = {"_article": ("901", "c.c."), "d": {"id": "cc"}, "s": {"name": "901"}}
    rows, log = flow.first_read_search(
        None, "db", [{"id": "cc", "name": "Codice Civile"}], [{"name": "delega di fiducia", "rubricated": "",
                                                                "claim": ""}], ["c.c."], session=object(),
        resolve=lambda own, documents, istituto: [dict(row)], text_search=lambda *a: ([], {}),
        index_search=lambda *a: ([], {}), chapter=chapter)
    assert flow.FIRST_READ_CHAPTER_PULL is False and asked == []
    assert [r["_article"][0] for r in rows] == ["901"] and not log.get("chapter")


# --- the replay of the new step on a saved 79.19.35 prompt ---------------------------------------------------------------

OLD_PROMPT = [{"role": "system", "content": "IL VECCHIO SISTEMA"}, {"role": "user", "content": "\n".join([
    "QUADRO DEL CASO (verificato):", "Rito: civile", "", "FATTI:", "S1 [certo] Ho comprato una barca usata.",
    "S2 [certo] Il motore era corroso alla consegna.", "", "NORME APPLICABILI:", "", "ARTICOLO: 1490 c.c.",
    "Rubrica: Garanzia per i vizi della cosa venduta.", "Elementi dello schema:", "- [A1490cc:E1] la cosa sia immune",
    "Testo (periodi numerati):", "[A1490cc.1] Il venditore è tenuto a garantire.", "", "ARTICOLO: 1453 c.c. (rimedio o "
    "parte generale: mai una linea)", "Rubrica: Risolubilità del contratto.", "Elementi dello schema:", "- [A1453cc:E1] x",
    "Testo (periodi numerati): (testo omesso per lunghezza: nessun periodo da citare, cita_norma vuoto)", "",
    "ARTICOLO: 1492 c.c.", "Rubrica: Effetti della garanzia.", "Elementi dello schema:", "- [A1492cc:E1] y",
    "Testo (periodi numerati):", "[A1492cc.1] Il compratore può domandare la risoluzione.", "",
    "QUESITI DELL'UTENTE:", "- Posso restituire la barca?"])}]


def test_the_replay_rebuilds_the_step_s_input_from_a_saved_old_prompt_and_its_recall_result(tmp_path):
    import step_replay
    recall = {"results": [{"id": "civ_vizi_barca", "round1": {"rerank_positions": {"1492 c.c.": 1, "1490 c.c.": 4},
                                                                "writer": {
        "frame": {}, "charge": {}, "records": {"1490 c.c.": 3, "1453 c.c.": 3, "1492 c.c.": 3},
        "analysis_step": {"malformed": [{"status": "malformed", "error": "no JSON", "prompt": OLD_PROMPT}]}}}}]}
    path = tmp_path / "recall.json"
    path.write_text(json.dumps(recall), encoding="utf-8")
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return '[{"id": "C2", "ruolo": "linea", "perché": "I vizi c\'erano alla consegna."}]', "stop", 900, 40
    rows = step_replay.main([str(tmp_path / "out.json"), str(path), "--line-step"], call=call)
    got = rows[0]["line_step"]
    assert got["rebuilt"] and [c["article"] for c in got["candidates"]] == ["1492 c.c.", "1490 c.c."]
    assert got["parsed"] and got["lead"] == "1490 c.c." and seen[0][1]["max_tokens"] == 450
    assert seen[0][0][0].content == L.prompt_system() and "S2. Il motore era corroso" in seen[0][0][1].content
    assert "- Posso restituire la barca?" in seen[0][0][1].content
    assert "Il venditore è tenuto a garantire." in seen[0][0][1].content
