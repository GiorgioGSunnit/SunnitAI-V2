"""79.19.40.47 -- HEAVIER_ONLY_STATED (default off): request_blueprint.heavier_than_charge removes offences only against
a stated charge -- «stated» as the computed part reads it (interactive_flow.exposure_stated, exposure_sources' list).
Nothing else changes: the guess keeps its road and its fixing. With the switch off, heavier_than_charge and
line_candidates are 79.19.40.44's on the three golden inputs (tests/fixtures/line_candidates_44.json). Synthetic
fixtures only: invented names (Alfa, Beta, Gamma S.r.l.), invented facts, no real matter, no model, no graph."""

import copy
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

import conftest  # noqa: E402
import line45_inputs as I  # noqa: E402
from src.rag import established as E  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

GOLDEN = json.loads((HERE / "fixtures" / "line_candidates_44.json").read_text(encoding="utf-8"))
FLAG = "HEAVIER_ONLY_STATED"
OTHERS = ("LINE_FROM_APPROVED", "CHARGE_GUESS_OPEN", "LINE_FALLBACK_APPROVED", "STATED_ONLY", "REMEDY_BY_FUNCTION",
          "LINE_BY_ELEMENTS", "PASSAGE_BY_NUMBERS")
PENA = {"640 c.p.": 3.0, "629 c.p.": 10.0, "646 c.p.": 3.0, "483 c.p.": 2.0, "479 c.p.": 6.0}
NO_CHARGE_TEXT = "Alfa ha ricevuto denaro da Beta dopo averle mostrato documenti non veri."


@pytest.fixture
def logs(monkeypatch):
    seen = []
    monkeypatch.setattr(L, "_log", lambda event, data: seen.append((event, data)))
    return seen


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def defence(monkeypatch):
    """A client settled on the defence side of a penal matter, the store's maximum pena by label."""
    monkeypatch.setattr(RB, "settled_role", lambda st: {"side": RB.SIDE_DEFENCE, "family": "penale",
                                                        "role": "imputato"})
    monkeypatch.setattr(P, "max_pena", lambda label, rows: PENA.get(label))


def _json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _guess_state():
    """The first reading's hypothesis (640 c.p., rule read_hypothesis) as the charge: no record named in the case, no
    contestazione, no charge sentence, no frame verification."""
    return {"text": NO_CHARGE_TEXT, "posture": {"family": "penale", "prior_decisions": []},
            "charge": {"article": "640 c.p.", "rule": "read_hypothesis"},
            "records": {"640 c.p.": {"rubrica": "Truffa", "grade": 3, "charged": 1, "side_why": P.READ_WHY},
                        "629 c.p.": {"rubrica": "Estorsione", "grade": 3}}}


def _heavier_lines(vlogged):
    return [d for e, d in vlogged if e == "heavier_than_charge"]


# --- the switch ---------------------------------------------------------------------------------------------------------

def test_switch_default_off_and_known_to_the_suite():
    assert FLAG in conftest.FLAGS and RB.HEAVIER_FLAG == FLAG
    assert RB.heavier_only_stated() is False


def test_switch_reads_true(monkeypatch):
    monkeypatch.setenv(FLAG, "true")
    assert RB.heavier_only_stated() is True


# --- one definition of «stated» -----------------------------------------------------------------------------------------

def test_exposure_sources_reads_exposure_stated(monkeypatch):
    """The computed part's «stated» list and the rule's are the one function's."""
    state = {"text": "Il PM contesta ad Alfa l'art. 640 c.p.", "posture": {"prior_decisions": []},
             "records": {"646 c.p.": {"rubrica": "Appropriazione indebita", "charged": 1,
                                      "side_why": P.NAMED_WHY}}}
    got = flow.exposure_stated(state, state["posture"])
    assert set(got) == {"646 c.p.", "640 c.p."}
    seen = []
    monkeypatch.setattr(flow, "exposure_stated", lambda st, po: seen.append(1) or ["999 c.p."])
    src = flow.exposure_sources(state, None, state["posture"])
    assert seen == [1] and src[flow.EXPOSURE_STATED] == ["999 c.p."]


def test_charge_stated_by_article_and_law(monkeypatch):
    monkeypatch.setattr(flow, "exposure_stated", lambda st, po: ["640 c.p."])
    assert RB.charge_stated({}, "640 c.p.") is True
    assert RB.charge_stated({}, "640-bis c.p.") is False
    assert RB.charge_stated({}, "640 c.c.") is False
    assert RB.charge_stated({}, "629 c.p.") is False


def test_charge_stated_nothing_read_is_not_stated(monkeypatch):
    def boom(st, po):
        raise RuntimeError("x")
    monkeypatch.setattr(flow, "exposure_stated", boom)
    assert RB.charge_stated({}, "640 c.p.") is False


# --- a hypothesis: nothing removed, skipped logged, still «addebito definito» -------------------------------------------

def test_a_hypothesis_removes_nothing_and_is_logged(monkeypatch, defence, vlogged):
    monkeypatch.setenv(FLAG, "true")
    assert RB.heavier_than_charge(_guess_state(), ["629 c.p.", "646 c.p."]) == []
    assert _heavier_lines(vlogged) == [{"skipped": "ipotesi", "charge": "640 c.p.", "would_remove": ["629 c.p."]}]
    assert E.GUESS_SKIPPED == "ipotesi"


def test_a_hypothesis_skipped_logged_with_nothing_to_remove(monkeypatch, defence, vlogged):
    monkeypatch.setenv(FLAG, "true")
    assert RB.heavier_than_charge(_guess_state(), ["646 c.p."]) == []
    assert _heavier_lines(vlogged) == [{"skipped": "ipotesi", "charge": "640 c.p.", "would_remove": []}]


def test_the_switch_off_the_hypothesis_removes_as_on_44(defence, vlogged):
    assert RB.heavier_than_charge(_guess_state(), ["629 c.p.", "646 c.p."]) == ["629 c.p."]
    assert _heavier_lines(vlogged) == [{"charge": "640 c.p.", "charge_max": 3.0, "removed": ["629 c.p."]}]


def _step_input(heavier):
    """The line step's input as analysis_step.inputs builds it: the norms less the ones heavier_than_charge removed.
    The penal guess (640 c.p., read_hypothesis) with a heavier offence graded 3 (629 c.p., the fit's «sì», rank 1)."""
    inp = I.penal_guess()
    extra = I.norm("629 c.p.", check="si")
    inp["norms"] = [n for n in inp["norms"] + flow_norms([extra]) if n["article"] not in heavier]
    inp["graded"] = [g for g in inp["graded"] + [{"article": "629 c.p.", "grade": 3}] if g["article"] not in heavier]
    places = dict(inp["places"])
    places = {"629 c.p.": {"rerank": 1}, **{k: {"rerank": v["rerank"] + 1} for k, v in places.items()}}
    inp["places"] = {k: v for k, v in places.items() if k not in heavier}
    return inp


def flow_norms(norms):
    from src.rag import analysis_step as A
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "imputato"}, "cliente": {"nome": "Alfa"}}
    return A.make_input(frame, norms, I.FACTS)["norms"]


def test_the_hypothesis_keeps_its_road_and_the_heavier_offence_stays(monkeypatch, defence, vlogged, logs):
    monkeypatch.setenv(FLAG, "true")
    heavier = RB.heavier_than_charge(_guess_state(), ["640 c.p.", "629 c.p.", "646 c.p.", "483 c.p.", "479 c.p."])
    assert heavier == []
    cands, _ = L.line_candidates(_step_input(heavier))
    road = {c["article"]: c.get("road") for c in cands}
    assert road["640 c.p."] == "addebito definito"
    assert "629 c.p." in road
    fixed = L.fixed_charge(_step_input(heavier), cands)
    assert (fixed["fixed"], fixed["why"]) == (False, "hypothesis")     # fixed_charge as on .44 for a read hypothesis


def test_the_switch_off_the_heavier_offence_is_removed_as_on_44(defence, vlogged, logs):
    heavier = RB.heavier_than_charge(_guess_state(), ["640 c.p.", "629 c.p.", "646 c.p.", "483 c.p.", "479 c.p."])
    assert heavier == ["629 c.p.", "479 c.p."]
    cands, _ = L.line_candidates(_step_input(heavier))
    road = {c["article"]: c.get("road") for c in cands}
    assert road["640 c.p."] == "addebito definito" and "629 c.p." not in road


# --- a stated charge: the rule as on .44 ---------------------------------------------------------------------------------

def test_a_charge_named_in_words_with_no_number_counts_as_stated(monkeypatch, defence, vlogged):
    """«imputato di truffa»: no article number in the case; the posture charged 640 c.p. as named (by its rubrica)."""
    monkeypatch.setenv(FLAG, "true")
    state = _guess_state()
    state["text"] = "Alfa è imputato di truffa ai danni di Beta."
    state["charge"] = {"article": "640 c.p.", "rule": "user_article"}
    state["records"]["640 c.p."]["side_why"] = P.NAMED_WHY
    assert not any(ch.isdigit() for ch in state["text"])
    assert RB.heavier_than_charge(state, ["629 c.p.", "646 c.p."]) == ["629 c.p."]
    assert _heavier_lines(vlogged) == [{"charge": "640 c.p.", "charge_max": 3.0, "removed": ["629 c.p."]}]


def test_the_frames_verified_charge_as_on_44(monkeypatch, defence, vlogged):
    for on in (True, False):
        vlogged.clear()
        monkeypatch.setenv(FLAG, "true" if on else "false")
        monkeypatch.setenv("CASE_FRAME", "true")
        monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
        state = _guess_state()
        state["charge"] = {"article": "640 c.p.", "rule": P.FRAME_CHARGE_RULE}
        state["charge_fetch"] = {"charged": ["640 c.p."], "charge": ["640 c.p."]}
        assert RB.heavier_than_charge(state, ["629 c.p.", "646 c.p."], (), "640 c.p.") == ["629 c.p."]
        assert _heavier_lines(vlogged) == [{"charge": "640 c.p.", "charge_max": 3.0, "removed": ["629 c.p."]}]


def test_the_frames_charge_unverified_is_a_guess(monkeypatch, defence, vlogged):
    """FRAME_BY_NUMBERS off: the frame's charge is stated only where the case states it too."""
    monkeypatch.setenv(FLAG, "true")
    state = _guess_state()
    state["charge"] = {"article": "640 c.p.", "rule": P.FRAME_CHARGE_RULE}
    state["charge_fetch"] = {"charged": ["640 c.p."], "charge": ["640 c.p."]}
    assert RB.heavier_than_charge(state, ["629 c.p."], (), "640 c.p.") == []
    assert _heavier_lines(vlogged)[0]["skipped"] == "ipotesi"


def test_the_intakes_contestazione_and_a_charge_sentence_count_as_stated(monkeypatch, defence, vlogged):
    monkeypatch.setenv(FLAG, "true")
    state = _guess_state()
    state["posture"]["prior_decisions"] = [{"outcome": P.CHARGE_OUTCOME, "articles": ["640 c.p."]}]
    assert RB.heavier_than_charge(state, ["629 c.p."]) == ["629 c.p."]
    state = _guess_state()
    state["text"] = "Il PM contesta ad Alfa l'art. 640 c.p. per i fatti del 2020."
    assert "640 c.p." in flow.exposure_stated(state, state["posture"])
    assert RB.heavier_than_charge(state, ["629 c.p."]) == ["629 c.p."]


def test_another_stated_charge_does_not_make_the_guess_stated(monkeypatch, defence, vlogged):
    """The rule compares against the charge it is given: a guess stays a guess when the case states another."""
    monkeypatch.setenv(FLAG, "true")
    state = _guess_state()
    state["posture"]["prior_decisions"] = [{"outcome": P.CHARGE_OUTCOME, "articles": ["646 c.p."]}]
    assert RB.heavier_than_charge(state, ["629 c.p."]) == []
    assert _heavier_lines(vlogged)[0] == {"skipped": "ipotesi", "charge": "640 c.p.", "would_remove": ["629 c.p."]}


def test_the_rule_not_applying_logs_nothing(monkeypatch, vlogged):
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setattr(RB, "settled_role", lambda st: {"side": "attore", "family": "civile", "role": "attore"})
    assert RB.heavier_than_charge(_guess_state(), ["629 c.p."]) == []
    assert _heavier_lines(vlogged) == []


def test_with_stated_only_its_own_check_runs_first(monkeypatch, defence, vlogged):
    """STATED_ONLY is not part of this build: its narrower check still runs first, one line logged."""
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("STATED_ONLY", "true")
    assert RB.heavier_than_charge(_guess_state(), ["629 c.p."]) == []
    assert len(_heavier_lines(vlogged)) == 1


# --- the switch off: .44 on the three golden inputs ----------------------------------------------------------------------

def _golden_states():
    """The states the three golden inputs stand for: the penal one's charge verified by the frame (640 c.p.); the civil
    and the administrative ones, whose clients are not on a penal defence."""
    penal = _guess_state()
    penal["charge"] = {"article": "640 c.p.", "rule": P.FRAME_CHARGE_RULE}
    penal["charge_fetch"] = {"charged": ["640 c.p."], "charge": ["640 c.p."]}
    return {"penal_stated": (penal, {"side": RB.SIDE_DEFENCE, "family": "penale", "role": "imputato"},
                             ["479 c.p.", "629 c.p."]),
            "civil": ({"text": "", "charge": {}, "records": {}}, {"side": "attore", "family": "civile",
                                                                   "role": "attore"}, []),
            "administrative": ({"text": "", "charge": {}, "records": {}},
                               {"side": "ricorrente", "family": "amministrativo", "role": "ricorrente"}, [])}


@pytest.mark.parametrize("name", sorted(GOLDEN))
@pytest.mark.parametrize("on", (False, True))
def test_golden_heavier_and_candidates_as_on_44(name, on, monkeypatch, logs, vlogged):
    for s in OTHERS:
        monkeypatch.setenv(s, "false")
    monkeypatch.setenv(FLAG, "true" if on else "false")
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    monkeypatch.setattr(P, "max_pena", lambda label, rows: PENA.get(label))
    state, role, removed = _golden_states()[name]
    monkeypatch.setattr(RB, "settled_role", lambda st: dict(role))
    inp = I.GOLDEN[name]()
    labels = [n["article"] for n in inp["norms"]] + ["629 c.p."] * (name == "penal_stated")
    assert RB.heavier_than_charge(copy.deepcopy(state), labels, (), "640 c.p." if removed else "") == removed
    assert _json(I.snapshot(L, I.GOLDEN[name](), logs)) == GOLDEN[name]


# --- act_drafting follows the rule ---------------------------------------------------------------------------------------

def test_act_drafting_reads_the_rules_result():
    src = (ROOT / "src" / "rag" / "act_drafting.py").read_text(encoding="utf-8")
    assert "request_blueprint.heavier_than_charge(" in src
    a_src = (ROOT / "src" / "rag" / "analysis_step.py").read_text(encoding="utf-8")
    assert "request_blueprint.heavier_than_charge(state" in a_src


# --- smoke_corpus.py line ------------------------------------------------------------------------------------------------

def test_smoke_line_prints_the_switch_and_the_rules_line(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text(NO_CHARGE_TEXT, encoding="utf-8")
    monkeypatch.setenv(FLAG, "true")
    assert SC.switches()[FLAG] is True

    def fake_step(state):
        if RB.heavier_only_stated():
            verbose_logger.vlog("heavier_than_charge", {"skipped": "ipotesi", "charge": "640 c.p.",
                                                        "would_remove": ["629 c.p."]})
        state["analysis_step"] = {"status": "ok", "line_step": {"roles": []}}
        lead = "629 c.p." if RB.heavier_only_stated() else "640 c.p."
        return {"analysis": {"linea_principale": {"articolo": lead}}}

    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        flow.analysis_step_run({"posture": {"rito": "penale"}, "records": {}})

    args = SC.argparse.Namespace(case=str(case), compare=True)
    assert SC.cmd_line(args, run_flow=fake_flow) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["switches"][FLAG] is True
    got = [x["heavier_than_charge"] for x in lines if "heavier_than_charge" in x]
    assert got == [{"skipped": "ipotesi", "charge": "640 c.p.", "would_remove": ["629 c.p."]}]
    assert lines[-1]["lead"] == "629 c.p." and lines[-1]["lead_all_off"] == "640 c.p."
    assert RB.heavier_only_stated() and os.environ[FLAG] == "true"      # restored after the comparison


def test_smoke_line_no_rule_line_when_it_did_not_run(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text(NO_CHARGE_TEXT, encoding="utf-8")

    def fake_step(state):
        state["analysis_step"] = {"status": "ok", "line_step": {"roles": []}}
        return {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}

    monkeypatch.setattr(flow, "analysis_step_run", fake_step)
    args = SC.argparse.Namespace(case=str(case), compare=False)
    assert SC.cmd_line(args, run_flow=lambda t: flow.analysis_step_run({"records": {}})) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["switches"][FLAG] is False
    assert not any("heavier_than_charge" in x for x in lines)


def test_docs_name_the_switch():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert f"| `{FLAG}` | false |" in flags
    assert FLAG in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert FLAG in (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
