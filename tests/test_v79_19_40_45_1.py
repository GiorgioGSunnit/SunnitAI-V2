"""79.19.40.45.1 -- three repairs to 79.19.40.45. Part 1: with a stated charge and the client accused no approved
offence the charge does not hold is a candidate (line_pool lists it, «non contestato»). Part 2: with no guess, the
alternatives are read from a record's offence (grade 3, else 2: «anchor_from»); a pool where no candidate may be the
«linea» is logged (line_pool_empty) and the step is not called; smoke_corpus.py line exits 0 with no lead. Part 3: a
reply that leaves a C candidate without a role is re-asked once (roles_missing). Synthetic fixtures only: invented
names (Alfa, Beta), invented facts, no real matter, no model, no graph."""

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

import line45_inputs as I  # noqa: E402
from src.rag import analysis_step as A  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

SWITCHES = ("LINE_FROM_APPROVED", "CHARGE_GUESS_OPEN", "LINE_FALLBACK_APPROVED")
SENTS = [{"id": "S1", "text": "Alfa ha consegnato a Beta un assegno senza copertura."},
         {"id": "S2", "text": "Beta ha consegnato la merce ad Alfa."}]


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
def off(monkeypatch):
    for s in SWITCHES:
        monkeypatch.setenv(s, "false")


def _arts(entries):
    return [e["article"] for e in entries]


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def _short(cands):
    return [(c["id"], c["article"], c["road"]) for c in cands]


# --- Part 1: with a stated charge, no other offence is a candidate --------------------------------------------------------

def _two_charged():
    """A stated charge of two articles (640, 483 c.p.), the client accused; a third offence (646 c.p.) graded 2 with
    the fit's verified «sì», not charged."""
    inp = I.penal_stated()
    inp["norms"] = [n for n in inp["norms"] if n["article"] != "479 c.p."]
    inp["graded"] = [g for g in inp["graded"] if g["article"] != "479 c.p."]
    inp.update(frame_charged=["640 c.p.", "483 c.p."], frame_charge=["640 c.p.", "483 c.p."])
    return inp


def test_1_a_stated_charge_two_candidates_the_third_offence_non_contestato(monkeypatch, logs, off):
    cands_off, others_off = L.line_candidates(_two_charged())
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    logs.clear()
    cands, others = L.line_candidates(_two_charged())
    assert _arts(cands) == ["640 c.p.", "483 c.p."]
    assert _short(cands) == _short(cands_off) and others == others_off
    assert "646 c.p." in _arts(others)                      # a listed record, as on .44
    pool = next(d for e, d in logs if e == "line_pool")["pool"]
    third = next(m for m in pool if m["article"] == "646 c.p.")
    assert third["slot"] is False and third["why"] == L.NOT_CHARGED == "non contestato"
    assert third["verdict"] == "si" and third["grade"] == 2


def test_1_the_injured_party_is_not_touched(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = _two_charged()
    inp["side"] = A.SIDE_CLAIMANT
    cands, _ = L.line_candidates(inp)
    assert "646 c.p." in _arts(cands)
    pool = next(d for e, d in logs if e == "line_pool")["pool"]
    assert not any(m.get("why") for m in pool)


def test_1_the_charge_still_fixed_and_leading(monkeypatch, logs):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = _two_charged()
    cands, _ = L.line_candidates(inp)
    fixed = L.fixed_charge(inp, cands)
    assert fixed["fixed"] and fixed["article"] == "640 c.p." and fixed["charged_ids"] == ["C1", "C2"]


# --- Part 2: no guess, no approved offence ------------------------------------------------------------------------------------

def _row(label):
    num, code = label.split(" ", 1)
    return {"_article": (num, code), "s": {"titolo_articolo": f"Rubrica {label}", "testo": f"Testo dell'art. {label}."},
            "d": {"name": "Codice penale", "id": "doc-cp"}}


def _no_guess_state():
    return {"records": {"380 c.p.p.": {"grade": 3}, "640 c.p.": {"grade": 3}, "646 c.p.": {"grade": 2}},
            "sentences": SENTS, "rows": [], "charge": {},
            "applicability": {"judge": "writer", "verdicts": {"640 c.p.": {"fit": "no", "state": "verified",
                                                                           "why": "cita_fatti: S1"}},
                              "judgments": []}}


def test_2_the_anchor_grade3_then_grade2_never_a_non_offence(monkeypatch):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    monkeypatch.setattr(FF, "stated_charge", lambda st: [])
    monkeypatch.setattr(A, "penal_frame", lambda frame, label="": True)
    assert FF.record_anchor(_no_guess_state()) == ("640 c.p.", "grade3")
    st = _no_guess_state()
    st["records"]["640 c.p."]["grade"] = 2
    assert FF.record_anchor(st) == ("640 c.p.", "grade2")
    st["records"] = {"380 c.p.p.": {"grade": 3}}
    assert FF.record_anchor(st) == ("", "")
    got = FF.charge_anchor(_no_guess_state())
    assert got == {"anchor": "640 c.p.", "anchor_from": "grade3", "penal": True}
    monkeypatch.setattr(FF, "stated_charge", lambda st: ["640 c.p."])
    assert FF.charge_anchor(_no_guess_state())["anchor"] == ""          # a stated charge: no anchor
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "false")
    assert FF.charge_anchor(_no_guess_state()) == {}


def test_2_no_guess_the_alternatives_read_from_the_grade3_offence(monkeypatch, vlogged):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    monkeypatch.setattr(FF, "stated_charge", lambda st: [])
    monkeypatch.setattr(A, "penal_frame", lambda frame, label="": True)
    state = _no_guess_state()
    unit = [{"unit": "u1", "level": "CAPO", "unit_name": "Capo II", "name": n, "heading": f"Rubrica {n}"}
            for n in ("640", "641", "643")]
    asked = []

    def call(messages):
        asked.append(messages)
        return '{"scelte": ["R1", "R2"]}'

    def judge(st, posture, labels, have):
        return {"641 c.p.": {"fit": "si", "state": "verified", "why": "cita_fatti: S1"},
                "643 c.p.": {"fit": "no", "state": "verified", "why": "cita_fatti: S2"}}

    rows = [_row(x) for x in ("640 c.p.", "641 c.p.", "643 c.p.")]
    FF.before_line(state, {}, rows, set(), judge=judge, query=lambda doc, num: unit, call=call)
    assert len(asked) == 1 and FF.CHARGE_ALT_TITLE in asked[0][-1].content
    log = next(d for e, d in vlogged if e == "charge_alternatives")
    assert log["anchor_from"] == "grade3" and log["guess"] == "640 c.p."
    assert log["chosen"] == ["641 c.p.", "643 c.p."] and log["verdicts"] == {"641 c.p.": "si", "643 c.p.": "no"}
    assert state["fit_feed_before"]["alternatives"] == ["641 c.p.", "643 c.p."]


def _penal_no_guess(alt_fit):
    """A penal case, no charge stated, no guess: one offence graded 3 with a verified «no» (640 c.p.); the alternative
    641 c.p. fed with alt_fit (None: no alternative)."""
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "imputato"}, "cliente": {"nome": "Alfa"}}
    no = I.norm("640 c.p.", fit="no")
    no["fit_check"] = {"fit": "no", "state": "verified", "cita_fatti": ["S1"], "perche": "manca l'induzione"}
    inp = A.make_input(frame, [no], I.FACTS, ["Come può difendersi Alfa?"], "Alfa")
    inp["norms"][0]["fit_no_verified"] = True
    inp.update(graded=[{"article": "640 c.p.", "grade": 3}], places={"640 c.p.": {"rerank": 1}},
               settled_charge="", settled_charge_rule="", aliases={}, contract_type={}, frame_charged=[],
               frame_charge=[], read_charges=[], frame_matters=[], rito_procedure=[], user_named=[], capi={})
    if alt_fit:
        fed = A.make_input(frame, [I.norm("641 c.p.", check=alt_fit)], [])["norms"]
        fed[0].update(no_record=True, fed_source=FF.SRC_CHARGE_ALT, fit=alt_fit)
        inp.update(fed=fed, charge_alternatives=["641 c.p."])
    else:
        inp.update(fed=[], charge_alternatives=[])
    return inp


def test_2_an_approved_alternative_is_a_candidate_and_may_lead(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    inp = _penal_no_guess("si")
    cands, _ = L.line_candidates(inp)
    alt = next(c for c in cands if c["article"] == "641 c.p.")
    assert alt["road"].startswith("alternativa all'ipotesi")
    call, seen = _replies(json.dumps([{"id": alt["id"], "ruolo": "linea", "perché": "Le frasi lo sostengono."}]))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and res["status"] == "ok"
    assert res["analysis"]["linea_principale"]["articolo"] == "641 c.p."
    assert not any(e == "line_pool_empty" for e, _ in logs)


def test_2_no_alternative_approved_the_pool_empty_and_no_call(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUESS_OPEN", "true")
    inp = _penal_no_guess("no")
    res = L.analyse(inp, call=lambda m, k: pytest.fail("the step is not called on an empty pool"))
    empty = next(d for e, d in logs if e == "line_pool_empty")
    assert empty["refused"] == [{"id": "C1", "article": "640 c.p.", "why": "no", "verified": True}]
    assert res["calls"] == [] and res["analysis"] is None and res["status"] == A.NO_INPUT
    assert res["line_step"]["fallback_by"] == L.FALLBACK_NONE == "nessuna" and not res["line_step"]["fallback"]
    step = next(d for e, d in logs if e == "line_step")
    assert step["fallback_by"] == "nessuna" and step["calls"] == []
    assert res["counters"]["line_step_pool_empty"] == 1
    assert A.view(res, inp)["analysis"]["linea_principale"]["articolo"] in ("", None)     # the «no line» path


def test_2_switches_off_the_pool_empty_is_called_as_on_45(monkeypatch, logs, off):
    inp = _penal_no_guess(None)
    call, seen = _replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert len(seen) == 2 and res["status"] == "malformed"
    assert not any(e == "line_pool_empty" for e, _ in logs) and "fallback_by" not in res["line_step"]


def test_2_smoke_line_no_lead_exits_0_with_why(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Alfa ha consegnato a Beta un assegno senza copertura.", encoding="utf-8")

    def fake_step(state):
        verbose_logger.vlog("line_pool_empty", {"refused": [{"id": "C1", "article": "640 c.p.", "why": "no"}]})
        state["analysis_step"] = {"status": "no_input", "error": "line_pool_empty",
                                  "line_step": {"roles": [], "fallback": False, "fallback_by": "nessuna"}}
        return {"analysis": {"linea_principale": {"articolo": ""}}}

    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        flow.analysis_step_run({"posture": {"rito": "penale"}, "records": {}})

    args = SC.argparse.Namespace(case=str(case), compare=False)
    assert SC.cmd_line(args, run_flow=fake_flow) == 0
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert last["lead"] == "" and last["reached"] is True
    assert last["why"] == "line_pool_empty: C1 640 c.p. (no)"


def test_2_smoke_line_an_exception_exits_non_zero(tmp_path, capsys, monkeypatch):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Una domanda.", encoding="utf-8")

    def broken(args):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(SC, "_setup", lambda env: None)
    monkeypatch.setattr(SC, "cmd_line", broken)
    assert SC.main(["line", "--case", str(case)]) == 2


# --- Part 3: every candidate gets a role --------------------------------------------------------------------------------------

def _four(monkeypatch):
    monkeypatch.setenv("LINE_FROM_APPROVED", "true")
    inp = I.civil()
    cands, _ = L.line_candidates(inp)
    assert len(cands) == 4
    return inp, cands


def _roles(cands, n):
    return json.dumps([{"id": c["id"], "ruolo": "linea" if i == 0 else "subordinata" if i == 1 else "esclusa",
                        "perché": f"Ragione {i + 1}."} for i, c in enumerate(cands[:n])])


def test_3_one_role_then_four_the_second_used(monkeypatch, logs):
    inp, cands = _four(monkeypatch)
    call, seen = _replies(_roles(cands, 1), _roles(cands, 4))
    res = L.analyse(inp, call=call)
    assert len(seen) == 2 and res["status"] == "ok"
    assert [r["id"] for r in res["line_step"]["roles"]] == ["C1", "C2", "C3", "C4"]
    missing = res["line_step"]["roles_missing"]
    assert missing == {"first": ["C2", "C3", "C4"], "second": []}
    assert next(d for e, d in logs if e == "line_step")["roles_missing"] == missing
    note = seen[1][-1].content
    assert "mancavano il ruolo e il perché di: C2 (art." in note and "C4 (art." in note
    assert "la «linea» era C1 (art." in note and "conferma o cambia la «linea»" in note
    assert seen[1][0].content == seen[0][0].content          # the same system message: the call's own format


def test_3_a_second_reply_still_incomplete_is_accepted_and_logged(monkeypatch, logs):
    inp, cands = _four(monkeypatch)
    call, seen = _replies(_roles(cands, 1), _roles(cands, 2))
    res = L.analyse(inp, call=call)
    assert len(seen) == 2 and res["status"] == "ok"
    assert res["line_step"]["roles_missing"] == {"first": ["C2", "C3", "C4"], "second": ["C3", "C4"]}
    assert res["analysis"]["linea_principale"]["articolo"] == cands[0]["article"]
    assert res["analysis"]["linea_subordinata"]["articolo"] == cands[1]["article"]


def test_3_a_failed_second_reply_keeps_the_first(monkeypatch, logs):
    inp, cands = _four(monkeypatch)
    call, seen = _replies(_roles(cands, 1), "non è JSON")
    res = L.analyse(inp, call=call)
    assert len(seen) == 2 and res["status"] == "ok"
    assert res["analysis"]["linea_principale"]["articolo"] == cands[0]["article"]
    assert res["line_step"]["roles_missing"]["second"] is None
    assert res["line_step"]["roles_missing"]["second_status"] == "malformed"


def test_3_a_complete_reply_is_not_re_asked(monkeypatch, logs):
    inp, cands = _four(monkeypatch)
    call, seen = _replies(_roles(cands, 4))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and "roles_missing" not in res["line_step"]


def test_3_switch_off_nothing_changes(monkeypatch, logs, off):
    inp = I.civil()
    cands, _ = L.line_candidates(inp)
    call, seen = _replies(_roles(cands, 1))
    res = L.analyse(inp, call=call)
    assert len(seen) == 1 and "roles_missing" not in res["line_step"]
    assert "roles_missing" not in next(d for e, d in logs if e == "line_step")


def test_3_missing_roles_a_fixed_id_and_a_capo_count_as_given():
    cands = [{"id": "C1", "article": "1 c.p."}, {"id": "C2", "article": "2 c.p.", "capo_ids": ["C2", "C3"]},
             {"id": "C3", "article": "3 c.p.", "capo_ids": ["C2", "C3"]}, {"id": "C4", "article": "4 c.p."}]
    got = {"roles": [{"id": "C3", "ruolo": "linea"}]}
    assert L.missing_roles(got, cands) == ["C1", "C4"]
    assert L.missing_roles(got, cands, fixed_id="C1") == ["C4"]


# --- the build ---------------------------------------------------------------------------------------------------------------

def test_no_new_switch_and_the_new_lines_are_bozza():
    text = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for line in (L.ROLES_MISSING_NOTE, L.NOT_CHARGED, L.FALLBACK_NONE):
        assert line.split("{")[0][:40] in text
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "79.19.40.45.1" in flags
