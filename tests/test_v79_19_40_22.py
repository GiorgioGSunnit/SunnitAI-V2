"""79.19.40.22: (1) the line step's C candidates hold every record graded 3 with the fit's verified «sì» whatever brought
it (LINE_LIST_ORDER), up to the six slots, one Capo's articles one slot shown together, and the trace says why each
graded record left out was; (2) READING_STORE_ACROSS_BUILDS -- a stored reading reused by another build of a test
copy, refused when the reading steps' prompts changed. Synthetic fixtures only (invented facts); no model, no graph."""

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

import pytest  # noqa: E402,F401

from src.rag import analysis_step as A  # noqa: E402
from src.rag import article_trace as T  # noqa: E402
from src.rag import answer_log  # noqa: E402
from src.rag import channel_guard as CG  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import fact_signals  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import reading_store as RS  # noqa: E402


def _norm(article, fit="", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _inp(norms, grades, places=None, **over):
    inp = {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
           "places": places or {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
           "sentences": [{"id": "S1", "text": "Alfa ha consegnato a Beta un bene, Beta non lo ha restituito."}],
           "questions": [], "side": "attore", "claimant": True, "charge": ""}
    inp.update(over)
    return inp


def _arts(entries):
    return [e["article"] for e in entries]


# --- 1b. a grade-3 «sì» is a candidate whatever brought it -------------------------------------------------------------

def _crowded():
    """The claim's road brings six grade-2 articles first; two grade-3 «sì» records ranked low by the reranker."""
    road = [f"{n} c.c." for n in range(801, 807)]
    norms = [_norm(a) for a in road] + [_norm("950 c.c.", fit="si"), _norm("952 c.c.", fit="si")]
    grades = {**{a: 2 for a in road}, "950 c.c.": 3, "952 c.c.": 3}
    places = {"950 c.c.": {"rerank": 1}, "952 c.c.": {"rerank": 3}}
    return _inp(norms, grades, places, institution_claim={"articles": road})


def test_grade_3_si_records_are_candidates_though_the_roads_filled_the_six():
    cands, others = L.line_candidates(_crowded())
    assert _arts(cands)[:2] == ["950 c.c.", "952 c.c."] and len(cands) == 6
    assert [c["id"] for c in cands] == [f"C{i}" for i in range(1, 7)]
    cut = [a for a in (f"{n} c.c." for n in range(801, 807)) if a not in _arts(cands)]
    assert cut and set(cut) <= set(_arts(others))           # a road's candidate past the six: still a listed record


def test_with_the_switch_off_the_roads_fill_the_six_first(monkeypatch):
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    cands, _ = L.line_candidates(_crowded())
    assert "950 c.c." not in _arts(cands)


def test_a_grade_3_si_of_another_contract_is_a_candidate_a_grade_2_one_is_not():
    # the case's contract a sale (1470 c.c.); 1575 c.c. is the lease's
    norms = [_norm("1470 c.c.", fit="si"), _norm("1575 c.c.", fit="si"), _norm("1576 c.c.", fit="si")]
    inp = _inp(norms, {"1470 c.c.": 3, "1575 c.c.": 3, "1576 c.c.": 2}, contract_type={"article": "1470 c.c."})
    cands, others = L.line_candidates(inp)
    assert "1575 c.c." in _arts(cands) and "1576 c.c." not in _arts(cands) + _arts(others)
    assert L.left_out(inp, cands, others) == {"1576 c.c.": "altro tipo di contratto"}


def test_an_unverified_si_is_not_strong():
    assert L.fit_si(_norm("1 c.c.", fit="si"))
    assert not L.fit_si(_norm("1 c.c.", fit="si", fit_check={"fit": "si", "state": "unverified"}))
    assert L.fit_si(_norm("1 c.c.", fit_check={"fit": "si", "state": "verified"}))
    assert not L.fit_si(_norm("1 c.c.", fit="dipende"))


def test_seven_grade_3_si_records_take_six_slots_the_seventh_is_listed():
    arts = [f"{n} c.c." for n in range(901, 908)]
    inp = _inp([_norm(a, fit="si") for a in arts], {a: 3 for a in arts},
               {a: {"rerank": i} for i, a in enumerate(arts, 1)})
    cands, others = L.line_candidates(inp)
    assert _arts(cands) == arts[:6] and "907 c.c." in _arts(others)


def test_the_settled_charge_joins_past_the_six():
    arts = [f"{n} c.p." for n in range(607, 613)]       # 79.19.40.24: offences all (a penal rito's C candidates)
    norms = [_norm(a, fit="si") for a in arts] + [_norm("640 c.p.")]
    inp = _inp(norms, {**{a: 3 for a in arts}, "640 c.p.": 2}, {a: {"rerank": i} for i, a in enumerate(arts, 1)},
               settled_charge="640 c.p.", side="persona offesa")
    cands, _ = L.line_candidates(inp)
    assert set(arts) <= set(_arts(cands)) and "640 c.p." in _arts(cands) and len(cands) == 7


# --- 1c. one Capo, one slot ----------------------------------------------------------------------------------------------

def _capo_case():
    arts = [f"{n} c.c." for n in range(901, 906)] + ["1470 c.c.", "1490 c.c."]
    places = {a: {"rerank": i} for i, a in enumerate(arts, 1)}
    capi = {"1470 c.c.": "CAPO I – Della vendita", "1490 c.c.": "CAPO I – Della vendita"}
    return _inp([_norm(a, fit="si") for a in arts], {a: 3 for a in arts}, places, capi=capi)


def test_two_articles_of_one_capo_count_as_one_slot_and_stand_together():
    cands, others = L.line_candidates(_capo_case())
    assert len(cands) == 7 and {"1470 c.c.", "1490 c.c."} <= set(_arts(cands))
    i = _arts(cands).index("1470 c.c.")
    assert _arts(cands)[i + 1] == "1490 c.c."
    assert cands[i]["capo_ids"] == cands[i + 1]["capo_ids"] == [cands[i]["id"], cands[i + 1]["id"]]
    assert L.grouped(cands, _capo_case())[-1] == cands[i:i + 2]


def test_the_message_and_the_given_list_show_them_together():
    inp = _capo_case()
    cands, others = L.line_candidates(inp)
    text = L.human_text(inp, cands, others)
    ids = [c["id"] for c in cands if c.get("capo_ids")]
    assert f"Stesso istituto (CAPO I – Della vendita): {', '.join(ids)}, un solo posto" in text
    given = L.given_list(inp, cands, others)
    assert [g["capo_ids"] for g in given if g.get("capo_ids")] == [ids, ids]
    lines = T.line_step_lines({"line_step": [{"part": "principale", "given": given, "left_out": {"1 c.c.": "x"}}]})
    assert any(x.strip().startswith("stesso istituto (CAPO I – Della vendita)") for x in lines)
    assert "    escluso: art. 1 c.c. -- x" in lines


def test_without_the_capo_each_article_is_its_own_slot():
    inp = _capo_case()
    inp["capi"] = {}
    cands, _ = L.line_candidates(inp)
    assert len(cands) == 6 and not any(c.get("capo_ids") for c in cands)


def test_the_input_reads_each_record_s_capo_and_leaves_a_generic_one():
    state = {"records": {"1470 c.c.": {"grade": 3}, "1218 c.c.": {"grade": 3}, "2043 c.c.": {"grade": 2,
                                                                                            "dropped": True}},
             "units": {"1470 c.c.": ["CAPO I – Della vendita", "SEZIONE I – Disposizioni generali"],
                       "1218 c.c.": ["CAPO I – Disposizioni generali"], "2043 c.c.": ["CAPO IX – Dei fatti illeciti"]}}
    assert A.inputs(state)["capi"] == {"1470 c.c.": "CAPO I – Della vendita"}


# --- 1a. the trace says why ----------------------------------------------------------------------------------------------

def test_the_trace_gives_each_graded_record_left_out_its_reason():
    norms = [_norm("901 c.c.", fit="si"), _norm("1218 c.c.", fit="si", remedy=True),
             _norm("902 c.c.", fit_no_verified=True), _norm("414 c.p.c.", rito_procedure=True), _norm("903 c.c.")]
    grades = {"901 c.c.": 3, "1218 c.c.": 3, "902 c.c.": 3, "414 c.p.c.": 3, "903 c.c.": 1}
    inp = _inp(norms, grades)
    result = L.analyse(inp, call=lambda m, k: '[{"id": "C1", "ruolo": "linea", "perché": "x"}]')
    why = result["line_step"]["left_out"]
    assert why["1218 c.c."].startswith("insieme dei rimedi") and why["414 c.p.c."] == "procedura del rito"
    assert "901 c.c." not in why and "903 c.c." not in why        # a candidate; a grade 1 is no record of the list


# --- 2. readings that survive a build --------------------------------------------------------------------------------------

class _Msg:
    def __init__(self, kind, content):
        self.type, self.content = kind, content


def _msgs(system, human="CASO: Alfa ha prestato a Beta un'auto."):
    return [_Msg("system", system), _Msg("human", human)]


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(RS, "_log", lambda event, data: got.append((event, data)))
    return got


@pytest.fixture
def store(monkeypatch, tmp_path):
    token = answer_log.SID.set(f"t22-{time.time_ns()}")
    monkeypatch.setenv("READING_STORE", "true")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.21+a")
    yield tmp_path
    RS.end()
    CG.taken()
    answer_log.SID.reset(token)


def _turn(prompts, replies, case="caso Delta"):
    """One first turn: each step through the store with its prompt; the replies it gave back."""
    RS.open(case, first_turn=True)
    got = [dg._reading_call(step, _msgs(prompts[step]), lambda r=replies[step]: r) for step in ("intake", "frame")]
    RS.finish()
    return got


def _next_build(monkeypatch):
    RS.end()
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.22+b")


def test_the_setting_is_off_by_default_and_documented(monkeypatch):
    assert RS.across() is False and RS.ACROSS_FLAG == "READING_STORE_ACROSS_BUILDS"
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    assert RS.across() is True
    flags = (ROOT / "docs/FLAGS.md").read_text(encoding="utf-8")
    row = next(x for x in flags.splitlines() if "READING_STORE_ACROSS_BUILDS" in x)
    assert "never" in row.lower() or "mai" in row.lower()


def test_the_key_leaves_out_the_build_only_with_the_setting_on(store, monkeypatch):
    plain = RS.key_of("caso Delta")
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    wide = RS.key_of("caso Delta")
    assert plain != wide and wide == RS.key_of("caso  Delta", RS.ACROSS_BUILD)
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.22+b")
    assert RS.key_of("caso Delta") == wide


def test_another_build_reuses_the_stored_reading_and_never_writes_over_it(store, monkeypatch, events):
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    prompts = {"intake": "Leggi la richiesta.", "frame": "Inquadra il caso."}
    assert _turn(prompts, {"intake": "a1", "frame": "f1"}) == ["a1", "f1"]
    saved = json.loads(next((store / RS.FOLDER).glob("*.json")).read_text(encoding="utf-8"))
    assert saved["version"] == "79.19.40.21+a" and saved["across"] is True
    assert saved["prompts"] == {"intake": [RS.prompt_hash(prompts["intake"])], "frame": [RS.prompt_hash(prompts["frame"])]}
    _next_build(monkeypatch)
    assert _turn(prompts, {"intake": "a2", "frame": "f2"}) == ["a1", "f1"]
    assert RS.status()["result"] == "hit" and RS.status()["from_build"] == "79.19.40.21+a"
    again = json.loads(next((store / RS.FOLDER).glob("*.json")).read_text(encoding="utf-8"))
    assert again["version"] == "79.19.40.21+a"


def test_a_changed_prompt_refuses_the_entry_from_that_step_on(store, monkeypatch, events):
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    _turn({"intake": "Leggi la richiesta.", "frame": "Inquadra il caso."}, {"intake": "a1", "frame": "f1"})
    _next_build(monkeypatch)
    got = _turn({"intake": "Leggi la richiesta.", "frame": "Inquadra il caso, ora diverso."},
                {"intake": "a2", "frame": "f2"})
    assert got == ["a1", "f2"]                  # the intake's prompt unchanged; the frame's changed: made
    status = RS.status()
    assert status["result"] == "refused" and status["step"] == "frame" and status["why"] == "prompt changed"
    assert any(d.get("result") == "refused" for e, d in events if e == "reading_store")
    assert any(d.get("why") == "another build's entry" for e, d in events if e == "reading_store")


def test_an_entry_without_prompt_hashes_is_refused(store, monkeypatch):
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    RS.open("caso Delta", first_turn=True)
    RS.through("intake", "x", lambda: "a1")             # no prompt given: no hash kept
    RS.finish()
    _next_build(monkeypatch)
    RS.open("caso Delta", first_turn=True)
    assert RS.through("intake", "x", lambda: "a2", prompt="Leggi.") == "a2"
    assert RS.status()["result"] == "refused" and RS.status()["why"] == "no prompt hash in the entry"


def test_with_the_setting_off_another_build_never_reuses(store, monkeypatch):
    prompts = {"intake": "Leggi la richiesta.", "frame": "Inquadra il caso."}
    _turn(prompts, {"intake": "a1", "frame": "f1"})
    _next_build(monkeypatch)
    assert _turn(prompts, {"intake": "a2", "frame": "f2"}) == ["a2", "f2"]


def test_the_same_build_with_the_setting_on_reuses_and_saves_as_before(store, monkeypatch):
    monkeypatch.setenv("READING_STORE_ACROSS_BUILDS", "true")
    prompts = {"intake": "Leggi la richiesta.", "frame": "Inquadra il caso."}
    _turn(prompts, {"intake": "a1", "frame": "f1"})
    RS.end()
    assert _turn(prompts, {"intake": "a2", "frame": "f2"}) == ["a1", "f1"] and RS.status()["result"] == "hit"


def test_every_reading_step_passes_its_prompt():
    for name in ("intake", "case_frame"):        # the module's file: a fixture may stand in for its function
        assert "prompt=reading_store.prompt_of(messages)" in (ROOT / f"src/rag/{name}.py").read_text(encoding="utf-8")
    assert "prompt=fact_signals.extract_system()" in (ROOT / "src/rag/defensive_generation.py").read_text("utf-8")
    assert "prompt = reading_store.prompt_of(messages)" in (ROOT / "src/rag/defensive_generation.py").read_text("utf-8")
    assert fact_signals.extract_system().startswith(fact_signals._EXTRACT_SYSTEM[:40])
    assert RS.prompt_of(_msgs("Uno.") + [_Msg("system", "Due.")]) == "Uno.\nDue."
