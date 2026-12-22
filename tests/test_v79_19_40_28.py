"""79.19.40.28: the notes' «lead» and «yields_to» (part 1), NOTE_LEAD (part 2), NO_LEAD_NO_EXPOSURE (part 3).
Synthetic notes and invented article numbers throughout (the notes' content is the lawyer's: data/distinction_notes.json
is checked only as saved and for its fields' shape); no model, no graph."""

import hashlib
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

from src.rag import analysis_step as A  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import render_computed as R  # noqa: E402

SHA = "2e0554571f51134387fe558c9795e64bc1b3f065bbc23311b631fa92c21966fc"

NOTES = [
    {"id": "uno", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Uno",
     "groups": [["901 c.c."]], "fetch": ["911 c.c."], "lead": ["930 c.c."], "text": "Testo inventato della nota uno."},
    {"id": "due", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Due",
     "groups": [["902 c.c."]], "fetch": ["940 c.c."], "yields_to": ["uno"], "text": "Testo inventato della nota due."},
    {"id": "tre", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Tre",
     "groups": [["903 c.c."]], "fetch": [], "text": "Testo inventato della nota tre."},
]


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    return NOTES


# --- part 1: the notes' file and its two new fields ----------------------------------------------------------------------

def test_the_v28_notes_are_saved_as_given():
    raw = (ROOT / "data" / "distinction_notes.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    assert not (ROOT / "data" / "distinction_notes_v28.json").exists()
    notes = json.loads(raw)
    ids = [n["id"] for n in notes]
    assert len(notes) == 17 and {n["status"] for n in notes} == {"draft"}
    assert sum(1 for n in notes if n.get("lead")) == 2 and sum(1 for n in notes if n.get("yields_to")) == 1
    for n in notes:                          # the fields' shape: lists of articles, lists of known note ids
        assert all(isinstance(x, str) and x for x in n.get("lead") or [])
        assert all(x in ids and x != n["id"] for x in n.get("yields_to") or [])


def test_a_note_yields_to_the_note_it_names(notes):
    applied, log = DN.match(["901 c.c.", "902 c.c.", "903 c.c."], "civile")
    assert [n["id"] for n in applied] == ["uno", "tre"]            # «due» yields to «uno», before the limit of two
    assert log["why"]["due"] == "cede a «uno»" and log["yielded"] == {"due": ["uno"]}
    applied, log = DN.match(["902 c.c."], "civile")
    assert [n["id"] for n in applied] == ["due"] and "yielded" not in log     # «uno» does not fit: «due» applies


def test_lead_labels_and_the_prefetch_reads_the_lead(notes, monkeypatch):
    assert DN.lead_labels(NOTES) == ["930 c.c."]
    state = {"records": {"901 c.c.": {"grade": 2}}}
    assert DN.prefetch(state, []) == ["911 c.c.", "930 c.c."]
    monkeypatch.setenv("NOTE_LEAD", "false")
    assert DN.prefetch(state, []) == ["911 c.c."]                  # off: the «fetch» articles only, as .27


# --- part 2: NOTE_LEAD -------------------------------------------------------------------------------------------------------

def _norm(article, fit="", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _case(lead_fit=None):
    lead_fit = {"fit_no_verified": True} if lead_fit is None else lead_fit
    norms = [_norm("901 c.c.", fit="si"), _norm("905 c.c.", fit="si"), _norm("906 c.c.", fit="si"),
             _norm("907 c.c.", fit="si"), _norm("930 c.c.", **lead_fit)]
    grades = {"901 c.c.": 3, "905 c.c.": 3, "906 c.c.": 3, "907 c.c.": 3, "930 c.c.": 2}
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": [{"id": "S1", "text": "Alfa ha comprato un bene per conto di Beta."}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def test_switch_reads_true_by_default(monkeypatch):
    assert DN.note_lead() and DN.LEAD_FLAG == "NOTE_LEAD"
    monkeypatch.setenv("NOTE_LEAD", "false")
    assert not DN.note_lead()


def test_apply_sets_the_lead_with_the_fit_s_judgment_as_it_is(notes):
    state, inp = {}, _case()
    out = DN.apply(state, inp)
    assert inp["distinction"]["lead"] == ["930 c.c."]
    assert out["lead"] == ["930 c.c."] and out["lead_fit"] == {"930 c.c.": "no verificato"}
    assert next(n for n in inp["norms"] if n["article"] == "930 c.c.")["fit_no_verified"] is True   # unchanged


def test_a_lead_the_corpus_does_not_hold_is_logged_not_offered(notes, monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [{**NOTES[0], "lead": ["999 c.c."]}])
    state, inp = {}, _case()
    out = DN.apply(state, inp)
    # 79.19.40.55.1 (Repair 1): a lead the decomposition read is offered now -- one not held is one never read
    assert "lead" not in inp["distinction"] and out["lead_not_held"]["999 c.c."] == DN.LEAD_UNREAD


@pytest.mark.parametrize("fit", [{"fit_no_verified": True}, {"fit_check": {"fit": "no", "state": "weak"}}])
def test_a_lead_judged_no_is_a_candidate_never_held_back(notes, fit):
    inp = _case(fit)
    DN.apply({}, inp)
    cands, others = L.line_candidates(inp)
    lead = next(c for c in cands if c["article"] == "930 c.c.")
    assert lead["note_lead"] and lead["road"] == "nota di distinzione: linea"
    assert lead["fit_no"] or lead["fit_said_no"]                    # the judgment kept on the candidate
    assert L.config()["labels"]["note_lead_fit"] in lead["fit_note"]
    assert "930 c.c." not in [o["article"] for o in others]


def test_switch_off_the_lead_is_no_candidate_as_on_27(notes, monkeypatch):
    monkeypatch.setenv("NOTE_LEAD", "false")
    inp = _case()
    DN.apply({}, inp)
    assert "lead" not in inp["distinction"]
    cands, _ = L.line_candidates(inp)
    assert "930 c.c." not in [c["article"] for c in cands]           # a verified «no» with three others: held back
    assert not any(c.get("note_lead") for c in cands)


def test_the_lead_survives_the_six_slots(notes, monkeypatch):
    monkeypatch.setitem(L.config(), "max_candidates", 2)
    inp = _case()
    DN.apply({}, inp)
    cands, _ = L.line_candidates(inp)
    assert "930 c.c." in [c["article"] for c in cands]              # pinned past the cut, as the settled charge


def test_check_roles_lets_the_lead_be_the_line(notes, monkeypatch):
    got = []
    monkeypatch.setattr(L, "_log", lambda e, d: got.append((e, d)))
    cand = {"id": "C1", "article": "930 c.c.", "fit_no": True, "fit_said_no": True, "fit_reason": "motivo",
            "note_lead": True}
    other = {"id": "C2", "article": "901 c.c."}
    items = [{"id": "C1", "ruolo": "linea", "perche": "la nota"}, {"id": "C2", "ruolo": "subordinata", "perche": "y"}]
    out = L.check_roles(items, [cand, other], [], refuse_fit_no=True)
    assert [r["ruolo"] for r in out["roles"]] == ["linea", "subordinata"] and out["over_fit_no"] == []
    assert [e for e, _ in got if e == "line_note_lead"] and [d for e, d in got if e == "line_note_lead"][0]["fit_no"]
    with pytest.raises(L.FitNoLine):                                 # the same candidate without the mark: refused
        L.check_roles(items, [{**cand, "note_lead": False}, other], [], refuse_fit_no=True)


def test_the_step_leads_with_the_note_s_lead_on_and_falls_back_off(notes, monkeypatch):
    # the lead judged «no», graded 3, is listed either way (fewer than three others); the reply names it the «linea»
    def run():
        inp = _case()
        inp["norms"] = [n for n in inp["norms"] if n["article"] in ("901 c.c.", "930 c.c.")]
        inp["graded"] = [{"article": "901 c.c.", "grade": 3}, {"article": "930 c.c.", "grade": 3}]   # a grade-3 road
        DN.apply({}, inp)
        cands, _ = L.line_candidates(inp)
        lid = next(c["id"] for c in cands if c["article"] == "930 c.c.")
        reply = json.dumps([{"id": lid, "ruolo": "linea", "perché": "x"}])
        return L.analyse(inp, call=lambda m, k: reply)
    on = run()
    assert on["status"] == A.OK and on["line_step"]["lead"] == "930 c.c." and not on["line_step"]["fallback"]
    monkeypatch.setenv("NOTE_LEAD", "false")
    off = run()                         # .27: refused, read «esclusa» on the retry, no «linea» -- the fallback leads
    assert off["status"] != A.OK and off["line_step"]["fallback"] and off["line_step"]["lead"] != "930 c.c."
    assert [x["outcome"] for x in off["line_step"]["over_fit_no"]] == ["refused", "esclusa"]


# --- part 3: NO_LEAD_NO_EXPOSURE ---------------------------------------------------------------------------------------------

PENAL = {"rito": "penale", "family": "penale", "intake_rito": "penale", "role": "imputato", "stage": "primo_grado"}


def _verified(lead, stato=A.VERIFIED, status=A.OK):
    return {"status": status, "analysis": {"linea_principale": {"articolo": lead, "stato": stato}}}


def _step(status=A.OK, fallback=False):
    return {"analysis_step": {"status": status, "line_step": {"fallback": fallback}}}


@pytest.mark.parametrize("state,verified,why", [
    (_step(A.MALFORMED, True), _verified("614 c.p.", L.FALLBACK_STATO, A.MALFORMED), "step_malformed"),
    (_step(A.TIMEOUT), _verified("614 c.p.", A.FIT_LINE, A.TIMEOUT), "step_timeout"),
    (_step(A.OK, True), _verified("614 c.p.", L.FALLBACK_STATO), "fallback"),
    (_step(), _verified(""), "no_lead"),
    (_step(), _verified("614 c.p.", A.FRAME_LINE), f"stato_{A.FRAME_LINE}"),
    (_step(), _verified("614 c.p."), ""),                         # a verified lead: valid
    (_step(A.NO_INPUT), _verified(None, A.UNDETERMINED, A.NO_INPUT), ""),     # no input: as .27
    ({}, {"analysis": {"linea_principale": {"articolo": "614 c.p."}}}, ""),     # no step state, no status: as .27
    ({}, _verified("614 c.p.", L.FALLBACK_STATO, A.MALFORMED), "step_malformed"),   # no step state: the view's status
])
def test_lead_unsettled(state, verified, why):
    assert flow.lead_unsettled(state, verified, PENAL) == why


def test_lead_unsettled_off_or_civil_or_no_step(monkeypatch):
    state, verified = _step(A.MALFORMED, True), _verified("614 c.p.", L.FALLBACK_STATO, A.MALFORMED)
    assert flow.lead_unsettled(state, None, PENAL) == ""
    civil = {"rito": "civile", "family": "civile", "intake_rito": "civile", "role": "attore", "stage": "pre_filing"}
    assert flow.lead_unsettled(state, verified, civil) == ""
    monkeypatch.setenv("NO_LEAD_NO_EXPOSURE", "false")
    assert flow.lead_unsettled(state, verified, PENAL) == "" and flow.NO_LEAD_FLAG == "NO_LEAD_NO_EXPOSURE"


def test_a_fallback_lead_is_no_lead_for_the_exposure(monkeypatch):
    monkeypatch.setattr(flow, "user_named", lambda state: [])
    state = {"records": {}, "posture": dict(PENAL), "text": "Fatti inventati.", **_step(A.MALFORMED, True)}
    verified = _verified("614 c.p.", L.FALLBACK_STATO, A.MALFORMED)
    got = flow.exposure_sources(state, verified, PENAL)
    assert got[flow.EXPOSURE_LEAD] == [] and got["_lead"] == []
    monkeypatch.setenv("NO_LEAD_NO_EXPOSURE", "false")
    got = flow.exposure_sources(state, verified, PENAL)              # off: .27 -- the fallback article leads
    assert got["_lead"] == ["614 c.p."]


def test_the_block_prints_the_line_and_no_rites(monkeypatch):
    rites = [{"id": "patteggiamento", "status": "ammesso", "line": "Patteggiamento: ammesso.", "charge": "614 c.p."}]
    monkeypatch.setattr(LM, "rite_stage_lines", lambda r: [x["line"] for x in r])
    base = {"posture": dict(PENAL), "rites": rites}
    before = R.render(base)
    assert "Patteggiamento: ammesso." in before and R.NO_LEAD_LINE not in before
    after = R.render({**base, "rites": [], R.NO_LEAD_KEY: True})
    assert after.startswith(f"**{R.NO_LEAD_TITLE}**\n\n{R.NO_LEAD_LINE}")
    assert R.RITES_TITLE not in after and "giudizio abbreviato" not in after     # the stage's own riti lines gone too
    assert "giudizio abbreviato" in R.render({**base, "rites": []})              # without the key: .27's closed list
    late = {**PENAL, "stage": "impugnazione"}
    assert R.NO_LEAD_LINE not in R.render({"posture": late, "rites": [], R.NO_LEAD_KEY: True})
    civil = {"rito": "civile", "family": "civile", "intake_rito": "civile", "role": "attore", "stage": "pre_filing"}
    assert R.no_lead_block({"posture": civil, R.NO_LEAD_KEY: True}) is None


def test_the_flow_skips_the_exposure_and_the_method_s_rites_with_no_valid_lead():
    src = inspect.getsource(flow)
    at = src.index('unled = _isolated("no_lead_exposure", lambda: lead_unsettled(state, verified, posture), "")')
    assert at < src.index("if not unled:\n        on_lead = _isolated(\"procedure_on_lead\"")
    assert 'state["rites"] = []' in src[at:at + 2500] and "render_computed.NO_LEAD_KEY: True" in src[at:at + 2500]
    assert 'if method_ctx is not None and not state.get("no_lead_exposure")' in src


def test_the_line_is_a_draft_in_the_copy_review():
    review = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("NO_LEAD_TITLE", "NO_LEAD_LINE"):
        row = next(x for x in review.splitlines() if f"`render_computed.{name}`" in x)
        assert row.rstrip().endswith("| bozza |")


def test_both_switches_are_documented():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("NOTE_LEAD", "NO_LEAD_NO_EXPOSURE"):
        assert f"| `{name}` | **true** |" in flags
    assert "`NOTE_LEAD` and\n    `NO_LEAD_NO_EXPOSURE` (79.19.40.28)" in flags
