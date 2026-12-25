"""79.19.40.67: the fit check's passage in the plan only (WRITER_FIT_PASSAGE_SCOPE). Invented articles and an invented
case only (test_v79_19_40_66's): no real article text, no case tried before, no model (the writer is a stub)."""
import copy
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import test_v79_19_40_66 as T66  # noqa: E402
from src.rag import fit_passage as FP  # noqa: E402
from src.rag import run_record as RR  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402

material = T66.material
PASSAGE = T66.PASSAGE
LINE_SIDS = f"- passaggio dell'articolo indicato per il caso (frasi del caso: S1): «{PASSAGE}»"
LINE_PLAIN = f"- passaggio dell'articolo indicato per il caso: «{PASSAGE}»"


@pytest.fixture
def plan_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")


def _write(state, prose="Il venditore doveva consegnare (art. 9100 c.c.)."):
    return T66._write(state, prose)


def _strip(plan):
    out = copy.deepcopy(plan)
    for o in out["outcomes"]:
        o.pop("fit_passage", None)
        o.pop(FP.SIDS_KEY, None)
    return out


# --- the setting ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,want", [(None, "all"), ("", "all"), ("all", "all"), ("plan", "plan"), (" PLAN ", "plan"),
                                      ("piano", "all"), ("plans", "all")])
def test_scope_reader(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv(FP.SCOPE_SETTING, raising=False)
    else:
        monkeypatch.setenv(FP.SCOPE_SETTING, raw)
    assert FP.scope() == want


def test_other_value_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(FP, "_SCOPE_LOGGED", set())
    monkeypatch.setenv(FP.SCOPE_SETTING, "articoli")
    with caplog.at_level(logging.WARNING, logger=FP.__name__):
        assert FP.scope() == FP.scope() == "all"
    assert sum("WRITER_FIT_PASSAGE_SCOPE" in r.getMessage() for r in caplog.records) == 1


def test_scope_not_read_with_the_switch_off(monkeypatch):
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    read = []
    monkeypatch.setattr(FP, "scope", lambda: read.append(1) or "plan")
    assert FP.recorded_scope() is None and FP.block_passages(T66._state()) == {} and not FP.plan_only()
    assert read == []


def test_record_settings_list_the_scope(material, monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    assert RR.settings()["WRITER_FIT_PASSAGE_SCOPE"] is None
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    assert RR.settings()["WRITER_FIT_PASSAGE_SCOPE"] == "all"
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    assert RR.settings()["WRITER_FIT_PASSAGE_SCOPE"] == "plan"


# --- «all» is .66 ----------------------------------------------------------------------------------------------------------

def _run(monkeypatch, scope, plan):
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv("RUN_RECORD", "true")
    if plan:
        monkeypatch.setenv("WRITER_PLAN", "true")
        monkeypatch.setenv("PLAN_ASSESSED", "true")
    if scope is None:
        monkeypatch.delenv(FP.SCOPE_SETTING, raising=False)
    else:
        monkeypatch.setenv(FP.SCOPE_SETTING, scope)
    RR.begin()                                                  # the switches read, per run
    state = T66._plan_state() if plan else T66._state()
    out, seen = _write(state)
    rec = RR.build(state, out["text"])
    rec["settings"].pop("WRITER_FIT_PASSAGE_SCOPE")
    return seen, state.get("writer_plan"), rec, state


@pytest.mark.parametrize("plan", [False, True])
def test_all_and_unset_are_66(material, monkeypatch, plan):
    unset = _run(monkeypatch, None, plan)
    all_ = _run(monkeypatch, "all", plan)
    other = _run(monkeypatch, "piano", plan)
    assert unset[0] == all_[0] == other[0]                        # prompt and system text
    assert unset[1] == all_[1] == other[1]                        # the plan
    assert unset[2] == all_[2] == other[2]                        # the record
    assert "scope" not in unset[2]["fit_passage"] and "scope" not in unset[3][FP.KEY]
    human = unset[0][0]["human"]
    assert T66.BLOCK in human or "frasi del caso: S1 «" in human  # .66's block under the article
    assert unset[0][0]["system"].endswith(FP.RULE)
    if plan:
        assert LINE_PLAIN in human and FP.SIDS_KEY not in str(unset[1])


def test_all_block_and_rule_as_66(material, monkeypatch):
    _, off = _write(T66._state())
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "all")
    _, on = _write(T66._state())
    assert on[0]["human"].replace(T66.BLOCK + "\n", "") == off[0]["human"]
    assert on[0]["system"] == off[0]["system"] + FP.RULE


# --- «plan» ----------------------------------------------------------------------------------------------------------------

@pytest.fixture
def scope_plan(monkeypatch):
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")


def test_plan_scope_blocks_untouched_line_with_ids_rule_plan(material, plan_on, monkeypatch):
    off_state = T66._plan_state()
    _, off = _write(off_state)
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    state = T66._plan_state()
    _, on = _write(state)
    human = on[0]["human"]
    assert "Passaggio indicato per il caso" not in human        # no article carries it
    assert human.count(LINE_SIDS) == 1
    assert human.replace(LINE_SIDS + "\n", "") == off[0]["human"]   # every article block as with the switch off
    assert on[0]["system"] == off[0]["system"] + FP.RULE_PLAN
    assert FP.RULE.strip() not in on[0]["system"]
    assert len(on) == len(off)                                  # no added writer call (the plan check's own re-ask)
    assert [c["human"].replace(LINE_SIDS + "\n", "") for c in on] == [c["human"] for c in off]
    lines = human.split("\n")
    i = lines.index(LINE_SIDS)
    assert lines[i - 1].startswith("- base di fatto")
    assert _strip(state["writer_plan"]) == off_state["writer_plan"]   # outcomes, standing, order, basis, risk


def test_plan_scope_build_equal_once_line_removed(plan_on, monkeypatch):
    off = WP.build(T66._plan_state(), copy.deepcopy(T66.VIEW), T66.ROWS)
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    on = WP.build(T66._plan_state(), copy.deepcopy(T66.VIEW), T66.ROWS)
    assert on["outcomes"][0]["fit_passage"] == PASSAGE and on["outcomes"][0][FP.SIDS_KEY] == ["S1"]
    assert _strip(on) == off
    assert WP.block(on).replace(LINE_SIDS + "\n", "") == WP.block(off)


def test_plan_scope_no_cited_sentence_the_66_line(plan_on, scope_plan):
    state = T66._plan_state()
    state["applicability"]["judgments"][0]["cita_fatti"] = ["S9"]       # not a case sentence
    plan = WP.build(state, copy.deepcopy(T66.VIEW), T66.ROWS)
    assert plan["outcomes"][0][FP.SIDS_KEY] == []
    assert LINE_PLAIN in WP.block(plan).split("\n")
    assert FP.plan_line("x", ["S2", "S5"]) == "- passaggio dell'articolo indicato per il caso (frasi del caso: S2, S5): «x»"


def test_plan_scope_without_assessed_plan_identical_to_off(material, monkeypatch):
    _, off = _write(T66._state())
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    state = T66._state()
    _, on = _write(state)
    assert on[0] == off[0]
    assert state[FP.KEY] == {"articles": {}, "scope": "plan"}


@pytest.mark.parametrize("judgments", [
    [{"article": "9100 c.c.", "fit": "si", "state": "verified", "passage": "", "cita_fatti": ["S1"]}],
    [{"article": "9100 c.c.", "fit": "dipende", "state": "verified", "passage": PASSAGE, "cita_fatti": ["S1"]}],
    [{"article": "9101 c.c.", "fit": "si", "state": "verified", "passage": "Il compratore può recedere dal contratto.",
      "cita_fatti": ["S2"]}],                                                   # «sì», but not an outcome's lead
])
def test_plan_scope_no_plan_passage_no_rule(material, plan_on, monkeypatch, judgments):
    def st():
        s = T66._state(judgments, verdicts={})
        return s
    _, off = _write(st())
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    state = st()
    _, on = _write(state)
    assert on[0] == off[0]
    assert state[FP.KEY]["articles"] == {}


def test_plan_scope_rule():
    assert FP.rule([], {"outcomes": [{"lead": "9100 c.c.", "fit_passage": "x"}]}) == FP.RULE      # «all»
    assert FP.RULE_PLAN.startswith("\n\nIn alcuni esiti del piano trovi un «passaggio dell'articolo indicato")


def test_plan_scope_rule_switch(monkeypatch):
    monkeypatch.setenv(FP.SCOPE_SETTING, "plan")
    assert FP.rule([], {"outcomes": [{"lead": "9100 c.c.", "fit_passage": "x"}]}) == FP.RULE_PLAN
    assert FP.rule([{"label": "9100 c.c.", "text": "t", "fit_passage": {"passage": "x"}}], None) == ""
    assert FP.rule([], {"outcomes": [{"lead": "9100 c.c."}]}) == ""


def test_plan_scope_diagnostic_plan_articles_only(material, plan_on, scope_plan, monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    state = T66._plan_state()
    state["applicability"]["judgments"][1]["fit"] = "si"          # 9101 «sì» with a passage, not a lead
    state["applicability"]["verdicts"]["9101 c.c."] = T66._verdict("si")
    out, seen = _write(state, "Entro un termine ragionevole (art. 9100 c.c.).")
    assert "Passaggio indicato per il caso" not in seen[0]["human"]
    rec = RR.build(state, out["text"])
    d = rec["fit_passage"]
    assert list(d["articles"]) == ["9100 c.c."] and d["scope"] == "plan"
    a = d["articles"]["9100 c.c."]
    assert (a["in_block"], a["in_plan"], a["sids"], a["figures_missing"]) == (False, True, ["S1"], ["sei mesi"])
    assert (d["passages_given"], d["with_figures"], d["figures_missing_count"]) == (1, 1, 1)
    logged = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda e, x=None, *a, **k: logged.append((e, x)))
    FP.emit(state, out["text"])
    assert logged == [("fit_passage", {"passages_given": 1, "with_figures": 1, "figures_missing_count": 1,
                                       "scope": "plan"})]


def test_plan_scope_late_passage_only_on_a_lead(plan_on, scope_plan):
    state = T66._plan_state()
    state["applicability"]["judgments"] = []
    state["applicability"][FP.LATE_KEY] = [
        {"article": "9100 c.c.", "fit": "si", "state": "verified", "passage": "Tardivo.", "cita_fatti": ["S2"]},
        {"article": "9103 c.c.", "fit": "si", "state": "verified", "passage": "Altro tardivo.", "cita_fatti": ["S1"]}]
    plan = WP.build(state, copy.deepcopy(T66.VIEW), T66.ROWS)
    assert [o.get("fit_passage") for o in plan["outcomes"] if o.get("fit_passage")] == ["Tardivo."]
    assert "Altro tardivo." not in WP.block(plan)


def test_docs():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `WRITER_FIT_PASSAGE_SCOPE` | `all` |" in flags
    assert "79.19.40.67" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy_ = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "In alcuni esiti del piano trovi un «passaggio dell'articolo indicato per il caso»" in copy_
    assert "(frasi del caso: {sids})" in copy_
