"""79.19.40.25: the distinction notes match a special law's articles by the law's identity (the corpus table), a note's
laws the table cannot resolve are logged, and the notes kept when more than two apply. An invented special law (added to
the corpus table for the test only) and invented notes throughout; data/distinction_notes.json is read, never edited;
no model, no graph."""

import copy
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

import pytest  # noqa: E402

from src.rag import article_trace as T  # noqa: E402
from src.rag import corpus_laws  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import intake  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402

LAW = "L. 77/2077"
ARCHIVE = "Legge Inventata sulle Prove 2026"
ALIAS = "legge sulle prove inventate"
SPELLINGS = (f"12-ter {LAW}", f"12-ter {ARCHIVE}", "12 ter Legge Inventata sulle Prove", f"12-ter {ALIAS}",
             "art. 12-ter l. 77/2077")

NOTES = [
    {"id": "uno", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Uno",
     "groups": [[f"12-ter {LAW}"]], "fetch": [f"12-ter {LAW}", f"13 {LAW}"], "text": "Testo inventato uno."},
    {"id": "due", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Due",
     "groups": [["5 L. 88/2088"]], "fetch": ["6 L. 88/2088"], "text": "Testo inventato due."},
]


@pytest.fixture
def table(monkeypatch):
    """The corpus table with the invented law added (for this test only); the caches emptied."""
    exp = copy.deepcopy(corpus_laws.expected())
    exp.setdefault("laws", {})[LAW] = {"number": "77", "year": "2077", "aliases": [ALIAS], "archive_names": [ARCHIVE]}
    monkeypatch.setitem(corpus_laws._EXPECTED, "d", exp)
    monkeypatch.setattr(corpus_laws, "_FOR", {})
    monkeypatch.setattr(DN, "_LAW_KEYS", {})
    yield exp
    DN._LAW_KEYS.clear()


@pytest.fixture
def notes(monkeypatch, table):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    return NOTES


def _norm(article, fit="", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _inp(norms, grades):
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": [{"id": "S1", "text": "Alfa ha comprato un bene per conto di Beta."}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


# --- 1a. one law however written --------------------------------------------------------------------------------------------

def test_a_special_law_s_article_is_one_identity_however_written(table):
    ids = {DN.identity(x) for x in SPELLINGS}
    assert ids == {f"12ter|{LAW}"}
    assert DN.identity(f"13 {ARCHIVE}") != DN.identity(f"12-ter {ARCHIVE}")      # another article
    assert DN.identity("12-ter L. 78/2077") != DN.identity(f"12-ter {LAW}")        # another law
    assert all(DN.resolved(x) for x in SPELLINGS)
    assert DN.identity("901 c.c.") == DN.identity("art. 901 c.c.") == "901|code:cc"


@pytest.mark.parametrize("spelling", SPELLINGS[1:])
def test_the_note_applies_on_the_candidate_s_archive_name(notes, spelling):
    applied, log = DN.match([spelling], "civile", which="all")
    assert [n["id"] for n in applied] == ["uno"] and log["groups"]["uno"] == 1


# --- 1b. the «fetch» list ----------------------------------------------------------------------------------------------------

def test_fetch_reads_a_special_law_by_its_archive_name(table):
    assert DN.fetch_form(f"13 {LAW}") == f"13 {ARCHIVE}"
    assert DN.fetch_form(f"12-ter {ALIAS}") == f"12-ter {ARCHIVE}"
    assert DN.fetch_form("901 c.c.") == "901 c.c." and DN.fetch_form("55 c.p.a.") == "55 c.p.a."       # by sigla
    assert DN.fetch_form("6 L. 88/2088") == "6 L. 88/2088"                         # unresolved: as written


def test_prefetch_takes_the_record_s_label_else_the_archive_name(notes, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    state = {"records": {f"12-ter {ARCHIVE}": {"grade": 1}}}
    got = DN.prefetch(state, [])
    assert got == [f"12-ter {ARCHIVE}", f"13 {ARCHIVE}"]
    assert state["distinction_prefetch"]["notes"] == ["uno"]


def test_apply_finds_the_record_under_its_archive_name(notes, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    rec = f"12-ter {ARCHIVE}"
    state, inp = {}, _inp([_norm("901 c.c.", fit="si"), _norm(rec)], {"901 c.c.": 3, rec: 2})
    out = DN.apply(state, inp)
    assert out["applied"] == ["uno"]
    assert out["candidates"] == [rec]                   # the note's «12-ter L. 77/2077» is the record
    assert out["writer"] == [rec, f"13 {ARCHIVE}"]      # the other read by the graph's document name
    assert list(out["not_candidates"]) == [f"13 {LAW}"]


def test_the_writer_hands_over_the_record_by_identity(table, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    rec = f"12-ter {ARCHIVE}"
    state = {"records": {rec: {"grade": 1}},
             "distinction_notes": {"applied": ["uno"], "writer": [f"12-ter {LAW}", f"13 {ARCHIVE}"], "block": "B"}}
    got = ow.material(state, None)
    assert got["distinction_note"] == [rec, f"13 {ARCHIVE}"]
    src = inspect.getsource(ow.material)
    assert "distinction_notes.identity(x): x for x in records" in src


# --- 1c. a law the table cannot resolve --------------------------------------------------------------------------------------

def test_a_note_s_unresolved_law_is_in_its_why_and_the_log(notes):
    assert DN.unresolved() == {"due": ["5 L. 88/2088", "6 L. 88/2088"]}
    applied, log = DN.match(["901 c.c."], "civile", which="all")
    assert applied == []
    assert log["why"]["due"] == ("0 gruppi di 1 (leggi non risolte dalla tabella del corpus: 5 L. 88/2088, "
                                 "6 L. 88/2088)")
    assert log["why"]["uno"] == "0 gruppi di 1"
    assert log["unresolved"] == {"due": ["5 L. 88/2088", "6 L. 88/2088"]}
    applied, _ = DN.match(["5 L. 88/2088"], "civile", which="all")       # the same spelling still matches itself
    assert [n["id"] for n in applied] == ["due"]


def test_the_trace_shows_the_unresolved_laws():
    lines = T.distinction_lines({"applied": [], "skipped": ["due"], "why": {"due": "0 gruppi di 1"}, "rito": "civile",
                                 "unresolved": {"due": ["5 L. 88/2088"]}})
    assert "    leggi non risolte: due -- 5 L. 88/2088" in lines
    assert not any("leggi non risolte" in x for x in T.distinction_lines({"applied": ["uno"], "rito": "civile"}))


def test_startup_logs_them_once_with_the_switch_on_only(notes, monkeypatch):
    got = []
    monkeypatch.setattr(DN, "_log", lambda e, d: got.append((e, d)))
    monkeypatch.setattr(DN, "_STARTUP", {})
    assert DN.startup_check() == {} and got == []                 # off: nothing read, nothing logged
    monkeypatch.setenv("DISTINCTION_NOTES", "approved")
    assert DN.startup_check() == {"due": ["5 L. 88/2088", "6 L. 88/2088"]}
    assert DN.startup_check() == {"due": ["5 L. 88/2088", "6 L. 88/2088"]}
    assert got == [("distinction_notes_unresolved", {"notes": {"due": ["5 L. 88/2088", "6 L. 88/2088"]}})]


def test_the_api_runs_the_check_at_startup():
    src = (ROOT / "src/chatbot/api.py").read_text(encoding="utf-8")
    life = src[src.index("async def _lifespan"):]
    assert "distinction_notes.startup_check" in life[:life.index("warm_up.run")]


# --- 2. the file -------------------------------------------------------------------------------------------------------------

def test_the_file_s_rito_values_are_the_system_s_and_its_unresolved_laws():
    notes = json.loads((ROOT / "data/distinction_notes.json").read_text(encoding="utf-8"))
    assert len(notes) == 17 and notes[4]["id"] == "donazione_trasferimento_denaro"      # 79.19.40.26: the final file
    assert {r for n in notes for r in n["rito"]} <= set(intake.RITI)
    assert DN.unresolved(notes) == {
        "annullamento_autotutela": ["123 d.lgs. 36/2023", "5 d.lgs. 36/2023"],
        "titolo_edilizio_e_concessione": ["47 R.D. 327/1942", "54 R.D. 327/1942"],
        "schema_di_atto_tributario": ["6-bis L. 212/2000", "7 L. 212/2000", "32 d.P.R. 600/1973"],
        "infortunio_alunno_scuola": ["574 d.lgs. 297/1994", "61 L. 312/1980"],
        "revocatoria_ordinaria_o_concorsuale": ["163 d.lgs. 14/2019", "164 d.lgs. 14/2019", "165 d.lgs. 14/2019",
                                                "166 d.lgs. 14/2019", "67 R.D. 267/1942", "170 d.lgs. 14/2019"]}


# --- 3. which notes when more than two apply -----------------------------------------------------------------------------

THREE = [
    {"id": "p", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "P", "groups": [["801 c.c."]],
     "fetch": [], "text": "x"},
    {"id": "q", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Q", "groups": [["802 c.c."]],
     "fetch": [], "text": "x"},
    {"id": "r", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "R", "groups": [["803 c.c."]],
     "fetch": ["805 c.c."], "text": "x"},
    {"id": "s", "status": "draft", "rito": ["civile"], "min_groups": 2, "title": "S",
     "groups": [["801 c.c."], ["804 c.c."]], "fetch": [], "text": "x"},
]


@pytest.fixture
def three(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in THREE])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")


def test_groups_then_the_best_graded_candidate_then_the_file(three):
    have = ["801 c.c.", "802 c.c.", "803 c.c."]
    applied, log = DN.match(have, "civile", which="all")
    assert [n["id"] for n in applied] == ["p", "q"]                                   # file order
    applied, log = DN.match(have, "civile", which="all", best="803 c.c.")
    assert [n["id"] for n in applied] == ["r", "p"] and log["best"] == "803 c.c."     # the note naming it first
    assert log["why"]["q"] == "oltre le 2 note per risposta"
    applied, _ = DN.match(have, "civile", which="all", best="805 c.c.")
    assert [n["id"] for n in applied] == ["r", "p"]                                   # its «fetch» counts too
    applied, _ = DN.match(have + ["804 c.c."], "civile", which="all", best="803 c.c.")
    assert [n["id"] for n in applied] == ["s", "r"]                                   # more groups still first


def test_apply_takes_the_best_graded_candidate(three, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    norms = [_norm("801 c.c.", fit="si"), _norm("802 c.c.", fit="si"), _norm("803 c.c.", fit="si")]
    out = DN.apply({}, _inp(norms, {"801 c.c.": 2, "802 c.c.": 2, "803 c.c.": 3}))
    assert out["best"] == "803 c.c." and out["applied"] == ["r", "p"]
