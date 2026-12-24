"""79.19.40.66: the fit check's passage reaches the writer (WRITER_FIT_PASSAGE). Invented articles and an invented case
only: no real article text, no case tried before, no graph, no model (the writer and the fit are stubs)."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import fit_feed as FF  # noqa: E402
from src.rag import fit_passage as FP  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import run_record as RR  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402

TEXT_A = ("1. Il venditore consegna il bene entro un termine ragionevole, comunque non superiore a sei mesi dalla "
          "richiesta. 2. Il termine resta sospeso durante la forza maggiore.")                        # invented
TEXT_B = "1. Il compratore può recedere dal contratto. 2. Il recesso si esercita per iscritto entro dieci giorni."
PASSAGE = "Il venditore consegna il bene entro un termine ragionevole, comunque non superiore a sei mesi dalla richiesta."
S1 = "Alfa ha chiesto la consegna il 3 marzo 2031."                                                  # invented
S2 = "Beta non ha consegnato in otto mesi."                                                          # invented
ROWS = [{"_article": ("9100", "c.c."), "s": {"plain_text": TEXT_A, "titolo_articolo": "Termine di consegna"}},
        {"_article": ("9101", "c.c."), "s": {"plain_text": TEXT_B, "titolo_articolo": "Recesso"}}]
VIEW = {"analysis": {"linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"}}}
BLOCK = ("Passaggio indicato per il caso (art. 9100 c.c.; frasi del caso: S1 «" + S1 + "», S2 «" + S2 + "»):\n«"
         + PASSAGE + "»")


def _verdict(fit, state="verified", why="cita_fatti: S1"):
    return {"fit": fit, "state": state, "failing": "", "why": why, "contradicts": False}


def _state(judgments=None, verdicts=None):
    j = [{"article": "9100 c.c.", "fit": "si", "state": "verified", "passage": PASSAGE, "cita_fatti": ["S1", "S2"]},
         {"article": "9101 c.c.", "fit": "dipende", "state": "verified",
          "passage": "Il compratore può recedere dal contratto.", "cita_fatti": ["S2"]}] if judgments is None \
        else judgments
    v = {"9100 c.c.": _verdict("si"), "9101 c.c.": _verdict("dipende")} if verdicts is None else verdicts
    return {"records": {"9100 c.c.": {"grade": 3}, "9101 c.c.": {"grade": 3}},
            "applicability": {"verdicts": v, "judgments": j},
            "sentences": [{"id": "S1", "text": S1}, {"id": "S2", "text": S2}]}


@pytest.fixture
def material(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [],
                                                      "grade3": ["9101 c.c."], "grade2": [], "grade2_why": {},
                                                      "grade2_withheld": []})


def _write(state, prose="Il venditore doveva consegnare (art. 9100 c.c.)."):
    seen = []

    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "human": messages[-1].content})
        return prose
    out = O.write(state, copy.deepcopy(VIEW), ROWS, "Il caso di Alfa.", "", call=call)
    return out, seen


# --- A and C: the article block and the rule ---------------------------------------------------------------------------

def test_off_nothing_added(material):
    state = _state()
    out, seen = _write(state)
    assert "Passaggio indicato" not in seen[0]["human"] and FP.RULE.strip() not in seen[0]["system"]
    assert FP.KEY not in state and len(seen) == 1


def test_on_the_block_only_for_si_with_passage_and_text_unchanged(material, monkeypatch):
    off_state = _state()
    _, off = _write(off_state)
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    state = _state()
    out, on = _write(state)
    human = on[0]["human"]
    assert human.count("Passaggio indicato per il caso") == 1 and BLOCK in human
    status = human.index("STATO: linea verificata (principale)")
    assert status < human.index(BLOCK) < human.index(TEXT_A)
    assert TEXT_A in human and TEXT_B in human                 # the texts whole
    assert human.replace(BLOCK + "\n", "") == off[0]["human"]  # nothing else in the message moved
    assert on[0]["system"] == off[0]["system"] + FP.RULE        # the rule, once, at the end
    assert len(on) == 1                                         # no extra writer call


@pytest.mark.parametrize("judgments", [
    [{"article": "9100 c.c.", "fit": "si", "state": "verified", "passage": "", "cita_fatti": ["S1"]}],
    [{"article": "9100 c.c.", "fit": "si", "state": "verified", "passage": "   ", "cita_fatti": ["S1"]}],
    [{"article": "9100 c.c.", "fit": "no", "state": "verified", "passage": PASSAGE, "cita_fatti": ["S1"]}],
    [{"article": "9100 c.c.", "fit": "dipende", "state": "verified", "passage": PASSAGE, "cita_fatti": ["S1"]}],
    [],
])
def test_on_no_si_passage_nothing_added_and_no_rule(material, monkeypatch, judgments):
    _, off = _write(_state(judgments))
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    state = _state(judgments)
    _, on = _write(state)
    assert on[0] == off[0]
    assert state[FP.KEY] == {"articles": {}}


def test_a_si_judgment_whose_verdict_is_not_si_gives_none(material, monkeypatch):
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    state = _state(verdicts={"9100 c.c.": _verdict("no"), "9101 c.c.": _verdict("dipende")})
    assert FP.passages(state) == {}


def test_of_several_the_verified_one(monkeypatch):
    state = _state([{"article": "9100 c.c.", "fit": "si", "state": "verified_weak", "passage": "Primo.",
                     "cita_fatti": ["S1"]},
                    {"article": "9100 c.c.", "fit": "sì", "state": "verified", "passage": "Secondo.",
                     "cita_fatti": ["S2", "S9"]}])
    got = FP.passages(state)
    assert list(got.values()) == [{"label": "9100 c.c.", "passage": "Secondo.", "sids": [["S2", S2]]}]


def test_block_without_sentences():
    assert FP.block_text("9100 c.c.", {"passage": "Testo.", "sids": []}) == \
        "Passaggio indicato per il caso (art. 9100 c.c.):\n«Testo.»"


# --- B: the plan ----------------------------------------------------------------------------------------------------------

def _plan_state():
    state = _state()
    state["applicability"]["judgments"][0]["cita_fatti"] = ["S1"]
    return state


@pytest.fixture
def plan_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")


def test_plan_line_after_the_basis_and_nothing_else_changes(plan_on, monkeypatch):
    off = WP.build(_plan_state(), copy.deepcopy(VIEW), ROWS)
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    on = WP.build(_plan_state(), copy.deepcopy(VIEW), ROWS)
    assert on["outcomes"][0]["fit_passage"] == PASSAGE
    stripped = copy.deepcopy(on)
    for o in stripped["outcomes"]:
        o.pop("fit_passage", None)
    assert stripped == off                                      # standing, order, basis, risk the same
    lines = WP.block(on).split("\n")
    i = next(k for k, x in enumerate(lines) if x.startswith("- base di fatto"))
    assert lines[i + 1] == f"- passaggio dell'articolo indicato per il caso: «{PASSAGE}»"
    assert WP.block(on).replace(lines[i + 1] + "\n", "") == WP.block(off)


def test_plan_without_assessed_no_line(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    plan = WP.build(_plan_state(), copy.deepcopy(VIEW), ROWS)
    assert plan is None or all("fit_passage" not in o for o in plan["outcomes"])


def test_rule_with_a_plan_passage_only():
    assert FP.rule([], {"outcomes": [{"lead": "9100 c.c.", "fit_passage": "x"}]}) == FP.RULE
    assert FP.rule([{"label": "9100 c.c.", "text": "", "fit_passage": {"passage": "x"}}], None) == ""


# --- D: the diagnostic ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("prose,missing,cited", [
    ("Il venditore doveva consegnare entro un termine ragionevole (art. 9100 c.c.).", ["sei mesi"], True),
    ("Il termine massimo è di sei mesi dalla richiesta (art. 9100 c.c.).", [], True),
    ("Il termine massimo è di 180 giorni dalla richiesta.", [], False),
])
def test_diagnostic_figures_and_label(material, monkeypatch, prose, missing, cited):
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    state = _state()
    out, seen = _write(state, prose)
    d = FP.diagnostic(state, out["text"])
    a = d["articles"]["9100 c.c."]
    assert a["figures"] == ["sei mesi"] and a["figures_missing"] == missing and a["label_cited"] is cited
    assert a["in_block"] is True and a["in_plan"] is False and a["sids"] == ["S1", "S2"]
    assert (d["passages_given"], d["with_figures"], d["figures_missing_count"]) == (1, 1, len(missing))


def test_diagnostic_changes_nothing(material, monkeypatch):
    prose = "Il venditore doveva consegnare entro un termine ragionevole (art. 9100 c.c.)."
    off_state = _state()
    off, off_seen = _write(off_state, prose)
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    state = _state()
    on, on_seen = _write(state, prose)
    FP.diagnostic(state, on["text"])
    assert on["text"] == off["text"] and len(on_seen) == len(off_seen) == 1


def test_diagnostic_range_and_fraction():
    state = {FP.KEY: {"articles": {"9102 c.c.": {"passage": "La pena è da due a cinque anni, ridotta di un terzo.",
                                                 "sids": [], "in_block": True, "in_plan": False}}}}
    a = FP.diagnostic(state, "Pena da due a cinque anni (art. 9102 c.c.).")["articles"]["9102 c.c."]
    assert a["figures"] == ["da due a cinque anni", "un terzo"] and a["figures_missing"] == ["un terzo"]


def test_record_and_log(material, monkeypatch):
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv("RUN_RECORD", "true")
    state = _state()
    out, _ = _write(state, "Entro un termine ragionevole (art. 9100 c.c.).")
    rec = RR.build(state, out["text"])
    assert rec["switches"]["WRITER_FIT_PASSAGE"] is True
    assert rec["fit_passage"]["figures_missing_count"] == 1
    assert rec["fit_passage"]["articles"]["9100 c.c."]["figures_missing"] == ["sei mesi"]
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, **k: seen.append((e, d)))
    assert FP.emit(state, out["text"]) == {"passages_given": 1, "with_figures": 1, "figures_missing_count": 1}
    assert seen == [("fit_passage", {"passages_given": 1, "with_figures": 1, "figures_missing_count": 1})]


def test_record_off_no_key(material, monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    state = _state()
    out, _ = _write(state)
    rec = RR.build(state, out["text"])
    assert "fit_passage" not in rec and rec["switches"].get("WRITER_FIT_PASSAGE") is False
    assert FP.emit(state, out["text"]) is None


# --- E: the late-judged articles ------------------------------------------------------------------------------------------

LATE = [{"article": "9103 c.c.", "fit": "si", "state": "verified", "passage": "Il recesso è gratuito.",
         "cita_fatti": ["S1"], "perche": "x", "verified": True},
        {"article": "9104 c.c.", "fit": "no", "state": "verified", "passage": "Altro.", "cita_fatti": ["S2"]}]


def _judge(seen):
    def judge(st, posture, labels, have):
        seen.append(bool(st.get("_fit_keep_judgments")))
        if st.get("_fit_keep_judgments"):           # as interactive_flow._co_cited_judge does
            st["fit_judgments_last"] = [dict(j) for j in LATE]
        return {"9103 c.c.": _verdict("si"), "9104 c.c.": _verdict("no")}
    return judge


def _after_line(monkeypatch, on):
    if on:
        monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    monkeypatch.setenv("FIT_GRADE2", "true")
    state = {"records": {"9103 c.c.": {"grade": 3}, "9104 c.c.": {"grade": 3}},
             "sentences": [{"id": "S1", "text": S1, "source": "caso"}, {"id": "S2", "text": S2, "source": "caso"}],
             "applicability": {"judge": "writer", "verdicts": {}, "judgments": []}}
    rows = [{"_article": ("9103", "c.c."), "s": {"plain_text": "Testo inventato."}},
            {"_article": ("9104", "c.c."), "s": {"plain_text": "Testo inventato."}}]
    seen = []
    FF.after_line(state, None, {}, rows, set(), judge=_judge(seen))
    return state, seen


def test_late_after_line_keeps_the_passage_apart(monkeypatch):
    off, off_seen = _after_line(monkeypatch, False)
    on, on_seen = _after_line(monkeypatch, True)
    assert off_seen == [False] and on_seen == [True]
    assert on["applicability"]["verdicts"] == off["applicability"]["verdicts"]
    assert on["applicability"]["judgments"] == off["applicability"]["judgments"] == []
    assert on["applicability"][FP.LATE_KEY] == [{"article": "9103 c.c.", "fit": "si", "state": "verified",
                                                 "passage": "Il recesso è gratuito.", "cita_fatti": ["S1"]}]
    assert FP.LATE_KEY not in off["applicability"]
    assert "_fit_keep_judgments" not in on and "fit_judgments_last" not in on
    assert FP.passages(on)[O._key("9103 c.c.")]["passage"] == "Il recesso è gratuito."


def test_late_line_anchors_keeps_the_passage_apart(monkeypatch):
    import test_v79_19_20 as T20
    from src.rag import applicability, co_cited
    monkeypatch.setattr(flow, "_log", lambda *a, **k: None)
    monkeypatch.setattr(co_cited, "enabled", lambda: True)
    monkeypatch.setattr(applicability, "enabled", lambda: True)

    def run():
        state = {"co_cited_anchors": {"lead": "1137 c.c."}, "records": {"1137 c.c.": {"grade": 3, "dropped": None}},
                 "rows": [], "applicability": {"verdicts": {"1137 c.c.": _verdict("si")}, "judgments": []}}

        def judge(st, posture, labels, have):
            if st.get("_fit_keep_judgments"):
                st["fit_judgments_last"] = [{"article": x, "fit": "si", "state": "verified", "passage": f"P {x}",
                                             "cita_fatti": ["S1"]} for x in labels]
            return {x: _verdict("si") for x in labels}
        flow.line_anchors(state, T20.verified(), {"role": "attore"}, [], set(),
                          query=lambda lead: {"lead": lead, "rulings": 3, "anchors": [["1108 c.c.", 7]]},
                          fetch=lambda keys: [T20.row(f"{n} {c}") for n, c in keys],
                          grade=lambda st, rows: [{**r, "_grade": 3} for r in rows], judge=judge)
        return state
    off = run()
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    on = run()
    assert on["applicability"]["verdicts"] == off["applicability"]["verdicts"]
    assert on["applicability"]["judgments"] == off["applicability"]["judgments"] == []
    assert [x["article"] for x in on["applicability"][FP.LATE_KEY]] == ["1108 c.c."]
    assert FP.LATE_KEY not in off["applicability"]


def test_co_cited_judge_hands_the_judgments_under_the_flag(monkeypatch):
    from src.rag import applicability
    result = {"judgments": [{"article": "9103 c.c.", "fit": "si", "state": "verified", "passage": "Il recesso.",
                             "cita_fatti": ["S1"], "why": "cita_fatti: S1"}]}
    monkeypatch.setattr(applicability, "judge", lambda *a, **k: result)
    state = {"sentences": [{"id": "S1", "text": S1, "source": "caso"}], "_fit_keep_judgments": True}
    flow._co_cited_judge(state, {}, ["9103 c.c."], {})
    assert state["fit_judgments_last"][0]["passage"] == "Il recesso."


# --- size, docs -----------------------------------------------------------------------------------------------------------

def test_added_characters(material, monkeypatch):
    _, off = _write(_state())
    monkeypatch.setenv("WRITER_FIT_PASSAGE", "true")
    _, on = _write(_state())
    added = len(on[0]["human"]) + len(on[0]["system"]) - len(off[0]["human"]) - len(off[0]["system"])
    assert added == len(BLOCK) + 1 + len(FP.RULE)


def test_docs():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `WRITER_FIT_PASSAGE` | false |" in flags
    assert "79.19.40.66" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy_ = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "Sotto alcuni articoli trovi un «passaggio indicato per il caso»" in copy_
    assert "passaggio dell'articolo indicato per il caso" in copy_
