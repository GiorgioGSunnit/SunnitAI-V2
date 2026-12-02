"""v79.19.15 (branch v79.19, on 79.19.14) -- a topic of the case's own family never spills, the rito's articles reach
the writer at grade 2, the giudice di pace's rito from the d.lgs. 274/2000's signal, an accused's general part from the
rulings map and the first read only, the graded check six calls at once, the leggi speciali's first read in chunks.
Synthetic fixtures only (invented names and facts, archive names); no model, no database.
"""

import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.rag import cenni, defensive_generation as dg, interactive_flow as flow, opinion_writer as O  # noqa: E402
from src.rag import rito_procedure as RP, topic_groups  # noqa: E402

LOC = "Locazioni di Immobili Urbani 2026"
TUTELE = "Contratto a Tutele Crescenti 2026"
GDP = "Competenza Penale del Giudice di Pace 2026"


# --- 1. a topic of the case's own family never spills -----------------------------------------------------------------

def _topic(code, grade=2, title=""):
    return {"title": title or code, "code": code, "primary": code in topic_groups.PRIMARY_CODES, "best_grade": grade}


def test_a_topic_of_the_cases_own_family_stays_and_the_others_spill_as_before(monkeypatch):
    monkeypatch.setattr(topic_groups, "TOPICS_MAX", 3)
    topics = [_topic("c.c.", title="vendita"), _topic("c.c.", title="garanzia"), _topic("c.c.", title="danno"),
              _topic(LOC), _topic(TUTELE), _topic("Codice del Consumo 2026", 3)]
    kept, spilled = topic_groups.capped([dict(t) for t in topics], own_families=["locazioni", "procedura civile"])
    assert [t["title"] for t in kept] == ["vendita", "garanzia", "danno", LOC, "Codice del Consumo 2026"]
    assert [t["title"] for t in spilled] == [TUTELE]                    # another family's grade-2 topic: as before
    assert kept[3]["own_family"] == "locazioni" and "own_family" not in kept[4]     # grade 3 stays by its grade
    kept, spilled = topic_groups.capped([dict(t) for t in topics])     # no families: 79.19.14's spill
    assert [t["title"] for t in spilled] == [LOC, TUTELE]


def test_the_cases_own_families_are_its_ritos_and_civiles_take_the_cases():
    assert flow.own_families("lavoro", ["locazioni"]) == ["lavoro", "sicurezza sul lavoro"]
    assert flow.own_families("civile", ["locazioni", "procedura civile"]) == ["procedura civile", "locazioni"]
    assert flow.own_families("", ["locazioni"]) == []
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert "own_families=fams_own" in src and '_log("topic_own_family", out["topic_own_family"])' in src


# --- 2. the rito's articles reach the writer at grade 2 -----------------------------------------------------------------

def test_a_grade_2_article_of_the_rito_goes_to_the_writer(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")      # v79.19.35: the «no road» withholding, restored (tests/test_v79_19_35)
    rec = lambda grade, *kept: {"grade": grade, "dropped": None, "rubrica": "", "kept": [f"grado {grade}", *kept]}
    state = {"records": {"2119 c.c.": rec(3), "414 c.p.c.": rec(2, "procedura del rito: rito del lavoro"),
                         "2697 c.c.": rec(2), "409 c.p.c.": rec(1, "procedura del rito: rito del lavoro")}}
    m = O.material(state, {"analysis": {"linea_principale": {"articolo": "2119 c.c."}}})
    assert m["grade2_why"] == {"414 c.p.c.": "procedura del rito"} and m["grade2_withheld"] == ["2697 c.c."]
    assert "409 c.p.c." not in m["grade2"] + m["grade3"]                # grade 1: never
    assert O.GRADE2_ROADS["rito"] == "procedura del rito"


# --- the giudice di pace's rito ------------------------------------------------------------------------------------------

def test_a_penal_case_with_the_274_signal_is_the_giudice_di_paces_and_a_civil_one_never():
    text = ("Mario Neri è imputato davanti al giudice di pace per percosse ai danni di un vicino durante una lite in "
            "cortile.")
    assert RP.rito_of("penale", text) == ("penale_gdp", "quadro + d.lgs. 274/2000")
    assert RP.rito_of("civile", text) == ("civile", "quadro")
    assert RP.rito_of("penale", "Luca Bassi è indagato per furto in abitazione.") == ("penale", "quadro")
    labels = [x for x, _ in RP.articles("penale_gdp", text, accused=True)]
    assert labels[0] == f"4 {GDP}" and "438 c.p.p." not in labels            # no riti alternativi before the GdP


# --- 3. an accused's general part: the rulings map's and the first read's ---------------------------------------------

def _cp(n, **tags):
    return {"_article": (n, "c.p."), "s": {"plain_text": "..."}, **tags}


def test_only_the_general_part_the_rulings_map_or_the_first_read_brought_is_kept():
    rows = [_cp("52", _map=True), _cp("55", _first_read="eccesso colposo"), _cp("168-bis", _vote=True),
            _cp("62-bis", _signals=["baseline"]), _cp("133"), _cp("582", _map=True)]
    evidenced = flow.general_part_evidenced(rows)
    assert evidenced == {"52 c.p.": "mappa delle sentenze", "55 c.p.": "prima lettura",
                         "168-bis c.p.": "voto delle sentenze"}                 # 582: no general part
    as_records = []
    kept, dropped = cenni.general_part_gate(rows, set(), evidenced.__contains__, as_records)
    assert as_records == ["52 c.p.", "55 c.p.", "168-bis c.p."] and dropped == ["62-bis c.p.", "133 c.p."]
    kept, dropped = cenni.general_part_gate(rows, {("133", "c.p.")}, evidenced.__contains__, [])
    assert "133 c.p." not in dropped                                          # a named one stays, as before
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert "evidenced = general_part_evidenced(article_rows + regime_rows) if accused else {}" in src


# --- 4. the graded check: six calls at once ------------------------------------------------------------------------------

def test_the_graded_check_runs_six_calls_at_once(monkeypatch):
    monkeypatch.setenv("SEQUENTIAL_JUDGES", "false")       # v79.19.26: the pool of 79.19.15
    monkeypatch.setenv(dg.GRADED_BATCH_ENV, "12")           # v79.19.29 (B1): the batches of 79.19.28
    monkeypatch.delenv(dg.GRADED_WORKERS_ENV, raising=False)
    monkeypatch.delenv(dg.GRADER_VOTE_FLAG, raising=False)
    assert dg.graded_workers() == 6 and dg._APPLICABILITY_WORKERS == 3
    monkeypatch.setenv(dg.GRADED_WORKERS_ENV, "4")
    assert dg.graded_workers() == 4
    monkeypatch.setenv(dg.GRADED_WORKERS_ENV, "x")
    assert dg.graded_workers() == 6
    monkeypatch.delenv(dg.GRADED_WORKERS_ENV)
    now, most, lock = [0], [0], threading.Lock()

    def batch(case, texts, retry=False, *a, **k):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.05)
        with lock:
            now[0] -= 1
        return {label: {"grade": "2"} for label in texts}, ""
    monkeypatch.setattr(dg, "_graded_batch", batch)
    texts = {f"{1000 + i} c.c.": "testo" for i in range(dg._APPLICABILITY_BATCH * 8)}
    got, ungraded = dg._graded_verdicts("Fatti.", texts)
    assert ungraded == [] and len(got) == len(texts) and most[0] == 6


# --- 4. the leggi speciali's first read (the chunks undone by Part A) -----------------------------------------------

def test_the_leggi_speciali_rubrica_pass_one_job_per_institution_with_the_same_rows_and_order(monkeypatch):
    laws = [{"id": f"l{i}", "name": f"Legge di prova {i} 2026"} for i in range(1, 20)]
    asked, texts = [], []

    def resolve(session, documents, istituto):
        name = (istituto.get("documento") or {}).get("name")
        asked.append((istituto["nome"], name))
        if name in ("Legge di prova 12 2026", "Legge di prova 3 2026") and istituto["nome"] == "recesso":
            return [{"_article": ("5", name), "s": {"plain_text": "Il recesso..."}}], {}
        return [], {}

    def text_many(session, docs, name, nouns=""):
        texts.append([d["name"] for d in docs])
        return [{"_article": ("9", "Legge di prova 17 2026"), "s": {"plain_text": "recesso"}}], {}
    nothing = lambda *a, **k: ([], {})       # noqa: E731
    rows, log = flow.first_read_search(None, "neo4j", laws, [{"name": "recesso", "rubricated": "", "claim": ""}], [],
                                       session=object(), resolve=resolve, text_search=nothing, index_search=nothing,
                                       laws=laws, text_many=text_many)
    assert [r["_article"] for r in rows] == [("5", "Legge di prova 3 2026"), ("5", "Legge di prova 12 2026"),
                                             ("9", "Legge di prova 17 2026")]        # documents' order, text last
    assert texts == [[d["name"] for d in laws if d["name"] not in ("Legge di prova 3 2026", "Legge di prova 12 2026")]]
    assert [t[2] for t in log["tried"]["recesso"]] == ["Legge di prova 3 2026", "Legge di prova 12 2026",
                                                       "leggi speciali"]
    assert log["laws_hits"]["recesso"] == ["5 Legge di prova 3 2026", "5 Legge di prova 12 2026",
                                           "9 Legge di prova 17 2026"]
    # v79.19.15 (Part A): the chunked pass undone -- with a driver, one job per institution beside the codes', once
    jobs_seen = []
    monkeypatch.setattr(dg, "graph_parallel", lambda driver, db, jobs, workers=8: jobs_seen.append(len(jobs)) or
                        [job(object()) for job in jobs])
    flow.first_read_search(object(), "neo4j", laws, [{"name": "recesso", "rubricated": "", "claim": ""}], ["c.c."],
                           resolve=resolve, text_search=nothing, index_search=nothing, laws=laws, text_many=text_many)
    assert not hasattr(flow, "LAW_CHUNKS") and jobs_seen == [1 + 1]     # the codes' job, then the leggi speciali's
