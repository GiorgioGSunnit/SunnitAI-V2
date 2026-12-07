"""v79.19.10 (branch v79.19) -- patch 114/115 (tests/test_v79_19_9_rows114_115.py) and five items; the retrieval recall
script. Synthetic fixtures only: invented names and facts, statutory article texts; no model, no database.

1. opinion_writer.checks logs terms_unmarked_by_known {terms, sentence} for each term the known text let through.
2. The writer receives the texts of an accused's general-part articles the page's section holds (verified
   «general_part», side «difesa»), a dropped record and a reserve row too: a 52 c.p. sentence survives.
3. opinion_answer cites the archive titles (corpus_laws.cite_titles) after step_aside_answer.
4. OPINION_WRITER on, an opinion written: the page's method and write stages are not run; the answer carries the
   rendered procedural section and the rulings section; logged opinion_page_skipped.
5. general_part_grading logs its decision on every call (the condition that stopped it, the articles graded 0 or left
   ungraded); every penal defence page of the fixtures logs it.
6. scripts/retrieval_recall.py runs with the graph stubbed.
"""

import json
import os
import sys
import types
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import _fixture_79_15_0 as H  # noqa: E402
import test_v79_15_0_fixture_penal as P  # noqa: E402
import test_v79_19_9 as N  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import plan_then_write as ptw  # noqa: E402
from src.rag import rulings  # noqa: E402

ART_52 = ("Non è punibile chi ha commesso il fatto, per esservi stato costretto dalla necessità di difendere un diritto "
          "proprio od altrui contro il pericolo attuale di un'offesa ingiusta, sempre che la difesa sia proporzionata "
          "all'offesa.")
ART_582 = "Chiunque cagiona ad alcuno una lesione personale, dalla quale deriva una malattia nel corpo o nella mente, è punito."


# --- 1. the terms the known text let through ---------------------------------------------------------------------------

def test_a_term_the_known_text_lets_through_is_logged_once_per_sentence():
    known = "Il contratto è stato concluso il 10 gennaio 2023. Il conduttore deve pagare entro venti giorni."
    text, log = O.checks("Il contratto è del 10 gennaio 2023 e il canone va pagato entro venti giorni. "
                         "Il ricorso va proposto entro novanta giorni.", [], "", None, known=known)
    assert log["terms_unmarked_by_known"] == [{"terms": ["10 gennaio 2023", "entro venti giorni"],
                                               "sentence": "Il contratto è del 10 gennaio 2023 e il canone va pagato "
                                                           "entro venti giorni."}]
    assert log["terms_flagged"][0]["terms"] == ["entro novanta giorni"] and text.endswith(O.VERIFY_MARK)
    # a term the rendered section holds is no let-through; nothing known, nothing let through
    _, log = O.checks("La querela va proposta entro tre mesi.", [], "Querela: entro tre mesi.", None,
                      known="entro tre mesi")
    assert log["terms_unmarked_by_known"] == [] and log["terms_flagged"] == []
    _, log = O.checks("La querela va proposta entro tre mesi.", [], "", None)
    assert log["terms_unmarked_by_known"] == [] and log["terms_flagged"][0]["terms"] == ["entro tre mesi"]


# --- 2. the general-part articles of an accused ------------------------------------------------------------------------

def _gp_state(dropped="parte generale (gate)"):         # v79.19.15 (Part A): 52 c.p. graded 3 (the writer's grade)
    return {"records": {"582 c.p.": {"grade": 3, "dropped": None, "rubrica": "Lesione personale"},
                        "52 c.p.": {"grade": 3, "dropped": dropped, "rubrica": "Difesa legittima"}},
            "reserve": [{"_article": ["52", "c.p."], "s": {"plain_text": ART_52, "titolo_articolo": "Difesa legittima"}}]}


def _gp_verified(side="difesa", records=("52 c.p.",)):
    return {"analysis": {"linea_principale": {"articolo": "582 c.p."}},
            "general_part": {"title": "Profili di parte generale", "side": side,
                             "records": [{"article": a, "rubrica": "Difesa legittima", "grade": 3, "elements": []}
                                         for a in records]}}


REPLY_52 = ("Marco Ferri risponde dell'art. 582 c.p. solo se la lesione non è scriminata. "
            "Ai sensi dell'art. 52 c.p. non è punibile chi agisce per difendersi da un'offesa ingiusta e attuale.")


def test_a_52_cp_sentence_survives_when_the_section_holds_it(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    rows = [{"_article": ("582", "c.p."), "s": {"plain_text": ART_582, "titolo_articolo": "Lesione personale"}}]
    out = O.write(_gp_state(), _gp_verified(), rows, "Marco Ferri ha colpito Luca Sarti.", "",
                  call=lambda messages, max_tokens: REPLY_52)
    assert out["articles"] == ["582 c.p.", "52 c.p."]                    # the line first, then the section's article
    assert "art. 52 c.p." in out["text"] and out["checks"]["articles_removed"] == []
    assert next(t for t in out["texts"] if t["label"] == "52 c.p.")["chars"] == len(ART_52)   # read from the reserve


def test_without_the_section_or_for_another_side_the_52_cp_sentence_goes():
    rows = [{"_article": ("582", "c.p."), "s": {"plain_text": ART_582, "titolo_articolo": "Lesione personale"}}]
    for verified in ({"analysis": {"linea_principale": {"articolo": "582 c.p."}}}, _gp_verified(side="attore"),
                     _gp_verified(records=())):
        out = O.write(_gp_state(), verified, rows, "Marco Ferri ha colpito Luca Sarti.", "",
                      call=lambda messages, max_tokens: REPLY_52)
        assert out["articles"] == ["582 c.p."] and "52 c.p." not in out["text"]
        assert out["checks"]["articles_removed"][0]["articles"] == ["52 c.p."]
    assert O.general_part_labels(_gp_verified()) == ["52 c.p."] and O.general_part_labels(None) == []


# --- 3. the archive titles in their citations -------------------------------------------------------------------------

def test_the_opinion_cites_an_archive_title_after_step_aside_answer(monkeypatch):
    events = []
    monkeypatch.setattr(flow, "_log", lambda e, d, ms=None: events.append((e, d)))
    seen = {}

    def step_aside(state, draft, rows, case="", rendered="", build=None):
        seen["draft"] = draft               # the step sees the prose as written; what it adds is cited too
        return draft + "\n\n**Giurisprudenza**\n\nSull'art. 73 del Testo Unico sugli Stupefacenti 2026: nessuna."
    monkeypatch.setattr(flow, "step_aside_answer", step_aside)
    state = {"opinion_writer": {"text": "La detenzione è punita dall'art. 73 Testo Unico sugli Stupefacenti 2026.",
                                "checks": O.empty_log(), "articles": ["73 Testo Unico sugli Stupefacenti 2026"]}}
    text = flow.opinion_answer(state, "", [], "Tommaso Greco detiene hashish.", "RENDERED BLOCK")
    assert "Testo Unico sugli Stupefacenti 2026" in seen["draft"]
    assert "Testo Unico sugli Stupefacenti" not in text and text.count("d.P.R. 309/1990") == 2
    assert state["opinion_text"] == text
    logged = [d for e, d in events if e == "opinion_writer"][0]
    assert [x["citation"] for x in logged["titles_cited"]] == ["d.P.R. 309/1990", "d.P.R. 309/1990"]


# --- 4. the page's method and write stages skipped --------------------------------------------------------------------

def _record():
    # v79.19.20 (moved pin): a ruling with a passage -- the check judges passages; one with none is dropped
    return {"kept": [{"article": "646 c.p.", "estremi": "Cass. pen., Sez. II, n. 1111/2024",
                      "passage": "Integra l'appropriazione indebita il trattenere la somma ricevuta per un incarico."}],
            "orientations": [], "landmarks": {}}


def test_flag_on_skips_the_method_and_write_stages_and_keeps_rendered_and_the_rulings(monkeypatch, tmp_path):
    monkeypatch.setattr(O, "_default_call", lambda messages, max_tokens: N.PROSE)
    monkeypatch.setattr(flow, "rulings_record", lambda ctx, rows: _record())
    # v79.19.20 (moved pin): the rulings check keeps the passage (it bears on the case's first sentence)
    monkeypatch.setattr(rulings, "_default_check_call",
                        lambda messages, max_tokens: '[{"id": "R1", "riguarda": "sì", "frase": "S1"}]')

    def never(name):
        def refuse(*a, **k):
            raise AssertionError(f"{name} ran with an opinion written")
        return refuse
    for name in ("method_inputs", "method_inputs_clients", "_jobs", "_reviewed"):
        monkeypatch.setattr(flow, name, never(name))
    run = H.run(monkeypatch, tmp_path, N._case(CASE_ID="v791910_skip",
                                               ENV={"OPINION_WRITER": "true", "RULINGS_RECORD": "true"}))
    out, state, answer = run["out"], run["state"], run["answer"]
    assert [x for x in run["failed"] if x.split(":")[0] in ("opinion_writer", "opinion_answer", "opinion_only")] == []
    stages = state["timings"]["answer_stages"]
    assert "method_s" not in stages and "write_s" not in stages and "jobs_s" not in stages
    for kept in ("records_link_s", "analysis_step_s", "render_s", "opinion_writer_s"):
        assert kept in stages
    assert out["opinion_text"] == state["opinion_text"] and out["page_text"] == ""
    assert f"**5. {ptw.SECTION_TITLES[4]}**\n\nRENDERED BLOCK" in answer               # rendered
    checked = rulings.check_against_case(_record(), [("S1", "x")],
                                         lambda m, t: '[{"id": "R1", "riguarda": "sì", "frase": "S1"}]')[0]
    # v79.19.33: the prose cites no ruling -- the checked one under «Altre pronunce»
    assert rulings.section_text(checked, used=[]) in answer and "Cass. pen., Sez. II, n. 1111/2024" in answer
    assert rulings.SECTION_TITLES["others"] in answer and rulings.SECTION_TITLES["rulings"] not in answer
    assert state.get("rulings_record") == checked and state["rulings_check"]["kept"][0]["frase"] == "S1"
    assert "Cass. n. 123/2020" not in answer and "entro 90 giorni dalla conoscenza del fatto. [da verificare]" in answer
    skipped = [d for e, d, _ in run["events"] if e == "interactive_opinion_page_skipped"]
    assert len(skipped) == 1 and skipped[0]["stages"] == ["method", "write"]
    assert isinstance(skipped[0]["answer_s"], float) and skipped[0]["opinion_s"] is not None
    logged = [d for e, d, _ in run["events"] if e == "interactive_opinion_writer"]
    assert len(logged) == 1 and logged[0]["page_chars"] == 0 and logged[0]["opinion_text"] == out["opinion_text"]


def test_an_opinion_the_checks_left_empty_builds_the_page(monkeypatch, tmp_path):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setattr(O, "_default_call", lambda messages, max_tokens: "Si applica l'art. 2043 c.c.")
    run = H.run(monkeypatch, tmp_path, N._case(CASE_ID="v791910_empty", ENV={"OPINION_WRITER": "true"}))
    assert run["state"]["opinion_writer"]["text"] == "" and "opinion_text" not in run["out"]
    assert "method_s" in run["state"]["timings"]["answer_stages"]
    assert "Linea principale: art. 646 c.p." in H.section(run["answer"], "sintesi")
    assert not [e for e, _, _ in run["events"] if e == "interactive_opinion_page_skipped"]


# --- 5. general_part_grading: the decision logged, the grade-0 and no-row paths, the penal test before the charge ------

ART_41 = ("Il concorso di cause preesistenti o simultanee o sopravvenute, anche se indipendenti dall'azione od omissione "
          "del colpevole, non esclude il rapporto di causalità fra l'azione od omissione e l'evento.")
ART_61 = "Aggravano il reato, quando non ne sono elementi costitutivi o circostanze aggravanti speciali, le circostanze seguenti."
import test_v79_15_0_analysis as T  # noqa: E402

PENAL_FRAME = {k: v for k, v in T.PENAL_FRAME.items() if k != "addebito_o_domanda"}     # no charge in the frame


def _gp_events(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")         # the frame held (case_frame.held)
    events = []
    monkeypatch.setattr(flow, "_log", lambda e, d, ms=None: events.append((e, d)))
    return events


def _gate(events):
    return [d["graded_for_defence"] for e, d in events if e == "general_part_gate"]


def _pini(frame=PENAL_FRAME, **records):
    return {"case_frame": {"frame": json.loads(json.dumps(frame))}, "analysis": {}, "rows": [], "text": "Giorgio Pini …",
            "records": {"624 c.p.": {"article": "624 c.p.", "rubrica": "Furto", "grade": 3, "dropped": None},
                        **{k: {"article": k, "rubrica": "", "grade": None, "dropped": v} for k, v in records.items()}}}


def _row(n, text):
    return {"_article": [n, "c.p."], "s": {"name": f"{n}.0.0", "plain_text": text}, "d": {"name": "Codice Penale 2026"}}


def test_a_grade_0_and_a_row_the_graph_gives_are_logged_and_the_fetched_one_graded(monkeypatch):
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    events = _gp_events(monkeypatch)

    def grader(facts, request, rows, analysis):          # 41 c.p. judged 0 (removed, as the grader does), 61 graded 2
        out = [dict(r, _grade=2) for r in rows if r["_article"][0] == "61"]
        return out
    from src.rag import defensive_generation as dg
    monkeypatch.setattr(dg, "_filter_applicable_articles", grader)
    asked = []

    def fetch(refs):
        asked.append(list(refs))
        return [_row("61", ART_61)]
    state = _pini(**{"41 c.p.": None, "61 c.p.": "elencato, non scrivibile (né graduato né del tema)"})
    state["client"] = {"name": "Paolo Sarti"}
    got = flow.general_part_grading(state, {"rito": "penale"}, [_row("41", ART_41)], fetch=fetch)
    assert got == ["61 c.p."] and asked == [[("61", "c.p.")]]
    assert state["records"]["61 c.p."]["grade"] == 2 and state["records"]["41 c.p."]["grade"] is None    # no 0 written
    [g] = _gate(events)
    assert g["ran"] is True and g["why"] == "" and g["grades"] == {"61 c.p.": 2} and g["fetched"] == ["61 c.p."]
    assert g["graded_0"] == ["41 c.p."] and g["ungraded"] == [] and g["no_row"] == []
    assert g["side"] == "difesa" and g["penal"] == "rito" and g["held"] == {"41 c.p.": None, "61 c.p.": None}
    assert state["general_part_rows"][0]["_article"] == ["61", "c.p."]
    assert [r["_article"] for r in O.reserve_rows(state)] == [("61", "c.p.")]
    # nothing graded: the step ran, the reason said
    events.clear()
    state = _pini(**{"41 c.p.": None, "61 c.p.": "x"})
    assert flow.general_part_grading(state, {"rito": "penale"}, [_row("41", ART_41)], fetch=lambda refs: []) == []
    [g] = _gate(events)
    assert g["ran"] is True and g["why"] == flow.GENERAL_PART_WHY["no_grade"] and g["graded_0"] == ["41 c.p."]
    assert g["no_row"] == ["61 c.p."] and g["fetched"] == []


def test_with_no_verified_rito_the_posture_decides_the_penal_test_before_the_charge_is_settled(monkeypatch):
    from src.rag import defensive_generation as dg
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    monkeypatch.setattr(dg, "_filter_applicable_articles", lambda f, r, rows, a: [dict(x, _grade=3) for x in rows])
    events = _gp_events(monkeypatch)
    unverified = {**PENAL_FRAME, "rito": {"valore": None, "intake": None, "perche": ""}}
    state = _pini(frame=unverified, **{"52 c.p.": None})          # no state["charge"]: mark_sides has not run yet
    assert flow.general_part_grading(state, {"rito": "penale", "family": "penale"}, [_row("52", ART_52)]) == ["52 c.p."]
    assert _gate(events)[0]["penal"] == "postura" and state["records"]["52 c.p."]["grade"] == 3
    # the frame's own charge, when it names one
    events.clear()
    state = _pini(frame={**unverified, "addebito_o_domanda": {"articolo": "624 c.p."}}, **{"52 c.p.": None})
    assert flow.general_part_grading(state, {}, [_row("52", ART_52)]) == ["52 c.p."] and _gate(events)[0]["penal"] == "accusa"
    # a verified civil rito: the posture never overrides it
    events.clear()
    civil = {**PENAL_FRAME, "rito": {"valore": "civile", "intake": "civile", "perche": "«causa civile»"}}
    state = _pini(frame=civil, **{"52 c.p.": None})
    assert flow.general_part_grading(state, {"rito": "penale"}, [_row("52", ART_52)]) == []
    assert _gate(events) and _gate(events)[0]["why"] == flow.GENERAL_PART_WHY["penal"]


def test_every_stop_is_logged_with_its_condition(monkeypatch):
    events = _gp_events(monkeypatch)
    monkeypatch.delenv("ANALYSIS_STEP", raising=False)
    assert flow.general_part_grading(_pini(**{"52 c.p.": None}), {}, []) == []
    assert _gate(events)[-1] == {"ran": False, "why": flow.GENERAL_PART_WHY["step"]}
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    state = _pini(**{"52 c.p.": None})
    state["records"]["52 c.p."]["grade"] = 2
    flow.general_part_grading(state, {}, [])
    assert _gate(events)[-1]["why"] == flow.GENERAL_PART_WHY["graded"] and _gate(events)[-1]["held"] == {"52 c.p.": 2}
    flow.general_part_grading(_pini(), {}, [])
    assert _gate(events)[-1]["why"] == flow.GENERAL_PART_WHY["none"]
    victim = {**PENAL_FRAME, "ruolo": {"valore": "persona offesa", "intake": "persona offesa", "perche": "«vittima»"},
              "parti": [{"nome": "Paolo Sarti", "ruolo_nel_fatto": "vittima", "lato": "cliente"}]}
    flow.general_part_grading(_pini(frame=victim, **{"52 c.p.": None}), {}, [])
    assert _gate(events)[-1]["why"] == flow.GENERAL_PART_WHY["side"] and _gate(events)[-1]["ran"] is False


def _penal_pages():
    import test_v79_15_1_fixtures as F15
    return [("v79150_penal", P), ("v79151_noarticle", F15.NOARTICLE), ("v79151_truffa", F15.TRUFFA)]


def test_general_part_grading_fires_on_every_penal_defence_page_of_the_fixtures(monkeypatch, tmp_path):
    for name, case in _penal_pages():
        run = H.run(monkeypatch, tmp_path / name, case)
        gates = [d["graded_for_defence"] for e, d, _ in run["events"] if e == "interactive_general_part_gate"
                 and "graded_for_defence" in (d or {})]
        assert len(gates) == 1, name
        g = gates[0]
        assert g["side"] == "difesa" and g["penal"] == "rito", name
        assert g["ran"] or g["why"] in (flow.GENERAL_PART_WHY["graded"], flow.GENERAL_PART_WHY["none"]), name
        assert not [x for x in run["failed"] if x.startswith("general_part")], name


def test_the_79_14_2_penal_page_without_the_analysis_step_logs_why(monkeypatch, tmp_path):
    import test_v79_14_2_fixture as F142
    run = F142.run_fixture(monkeypatch, tmp_path / "f142")
    gates = [d["graded_for_defence"] for e, d, _ in run["events"] if e == "interactive_general_part_gate"
             and "graded_for_defence" in (d or {})]
    assert gates and gates[-1]["why"] == flow.GENERAL_PART_WHY["step"]


# --- 6. the recall script, the graph stubbed --------------------------------------------------------------------------

class StubBackend:
    """Three expected articles of one case: one found by two stages and saved, one found by a stage and cut by a gate,
    one in a document of no Section holding it."""

    def __init__(self):
        self.calls = []

    def vector(self, text):
        self.calls.append("vector")
        return [("1490", "Codice Civile 2026"), ("2043", "c.c.")]

    def fulltext(self, text):
        return [("1490", "c.c."), ("1492", "c.c.")]

    def rulings_map(self, text):
        return []

    def by_name(self, text):
        return ["1495 c.c."]

    def first_read(self, text, area):
        assert area == "civile"
        return []

    def round1(self, text):
        return {"saved": [("1490", "c.c.")], "pool": [("1490", "c.c."), ("1492", "c.c.")],
                "grades": {"1490 c.c.": 3, "1492 c.c.": 1},
                "events": [("interactive_fact_signals", json.dumps({"text": "art. 1495 c.c."})),
                           ("interactive_area_gate", json.dumps({"dropped": [["1495", "c.c."]]}))]}

    def law_documents(self, label):
        return ["Codice Civile 2026"]

    def graph_forms(self, label):
        return [] if label == "1494 c.c." else [f"Codice Civile 2026 :: {label.split()[0]}.0.0"]

    def lookup(self, label):
        return {"citation": True}

    def registered(self, label):
        return True


def test_the_recall_script_runs_with_the_graph_stubbed(tmp_path, capsys):
    import retrieval_recall as R
    assert len(R.CASES) == 22 and all(3 <= len(c["expected"]) <= 5 for c in R.CASES)        # v79.19.15: + six
    assert [c["id"] for c in R.CASES if c.get("set") == R.SET_30] == ["civ_appalto_diffida", "pen_dipendente_vendita"]
    assert [c["id"] for c in R.CASES if c.get("set") == R.SET_34] == ["pen_auto_prestata"]     # v79.19.34
    twelve = [c for c in R.CASES if not c.get("set")]                          # v79.19.28: + the appalto, its own set
    assert [c["id"] for c in R.CASES if c.get("set") == R.SET_28] == ["civ_appalto_in_corso"]
    assert len(twelve) == 12 and sum(len(c["expected"]) for c in twelve) == 51
    assert {c["area"] for c in R.CASES} >= {"civile", "lavoro", "penale", "amministrativo"}
    assert any(c["id"].startswith("loc_") for c in R.CASES)
    tags = [t for c in R.CASES for ts in c["expected"].values() for t in ts]
    for tag in (R.SPECIAL_27_NOV, R.COMMON_NAME, R.BIS, R.PROCEDURE):
        assert tag in tags
    backend = StubBackend()
    got = R.main(["--cases", "civ_vizi_barca", "--out", str(tmp_path / "r.json"), "--md", str(tmp_path / "r.md")],
                 backend=backend)
    [res] = got["results"]
    assert res["found_by"] == {"1490 c.c.": ["vector", "fulltext"], "1492 c.c.": ["fulltext"], "1494 c.c.": [],
                               "1495 c.c.": ["by_name"]}
    assert res["round1"]["saved"] == ["1490 c.c."] and res["round1"]["grades"]["1492 c.c."] == 1
    classes = {m["article"]: m["class"] for m in res["misses"]}
    assert classes == {"1492 c.c.": "cut_before_rows", "1494 c.c.": "not_in_graph", "1495 c.c.": "cut_before_rows"}
    cut = {m["article"]: m for m in res["misses"]}
    assert cut["1492 c.c."]["grade"] == 1 and cut["1492 c.c."]["cut"] == "graduato 1: nessun tema (ne serve 2)"
    assert cut["1495 c.c."]["events"] == ["interactive_fact_signals", "interactive_area_gate"]
    assert cut["1495 c.c."]["paths"] == ["interactive_fact_signals.text", "interactive_area_gate.dropped"]
    assert cut["1495 c.c."]["cut"] == "prima del pool: interactive_area_gate.dropped"     # a mention only: left out
    s = got["summary"]
    assert s["per_stage"] == {"vector": 1, "fulltext": 2, "rulings_map": 0, "by_name": 1, "first_read": 0}
    assert s["classes"]["cut_before_rows"] == 2 and s["classes"]["not_in_graph"] == 1 and s["misses"] == 3
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "| 1492 c.c. |  | x |  |  |  |  | cut_before_rows (graduato 1: nessun tema (ne serve 2)) |" in md
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["summary"]["misses"] == 3
    # the report again from the results, no backend
    again = R.main(["--from-json", str(tmp_path / "r.json"), "--md", str(tmp_path / "r2.md")])
    assert again["summary"] == s and (tmp_path / "r2.md").read_text(encoding="utf-8") == md
    # the stages only: a miss is an article no stage returns, classed without round 1
    got = R.main(["--cases", "civ_vizi_barca", "--no-round1", "--md", str(tmp_path / "s.md")], backend=StubBackend())
    assert [(m["article"], m["class"]) for m in got["results"][0]["misses"]] == [("1494 c.c.", "not_in_graph")]


def test_the_recall_labels_read_a_special_law_by_its_archive_name_and_a_bis_number_in_any_spelling():
    import retrieval_recall as R
    assert R.key("8 d.l. 11/2009") == R.key(("8", "Misure Urgenti Sicurezza Pubblica e Stalking 2026"))
    assert R.key("612-bis c.p.") == R.key(("612 bis", "Codice Penale 2026")) == R.key(("612bis", "c.p."))
    assert R.key("29 c.p.a.") == R.key(("29", "Codice del processo amministrativo 2025"))
    assert R.article_of_section("612-bis.0.0") == R.article_of_section("612 bis") == "612-bis"
    assert R.article_of_section("52.1.0") == "52" and R.article_of_section("Allegato A") == ""
