"""79.19.40.62: a note's core facts and full / open / out (NOTE_FACT_STATES), what a note may do by table
(NOTE_AUTHORITY), the run record (RUN_RECORD), scripts/notes_replay.py. Invented notes and invented cases only: no real
note, no case tried before, no graph, no model."""
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

from src.rag import distinction_notes as DN
from src.rag import feature_flags as FF
from src.rag import line_step as LS
from src.rag import run_record as RR
from src.rag import verbose_logger
from src.rag import writer_plan as WP
import test_v79_19_40_55 as T55
from test_v79_19_40_53 import Judge, branch, folder, vlogged  # noqa: F401 -- fixtures

ROOT = Path(__file__).resolve().parent.parent
REF_61 = "3a1dd6c"          # 79.19.40.61's code: the switch-off tests compare with it

S1 = "Alfa si è fatto male a scuola durante la ricreazione."                     # invented
S2 = "Beta, l'insegnante di turno, era nel cortile con la classe."                # invented
S3 = "La scuola aveva chiuso il cancello del cortile."                            # invented
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((S1, S2, S3), 1)]
LEADS = ("930 c.c.", "931 c.c.", "932 c.c.")
SWITCHES = ("NOTE_FACT_STATES", "NOTE_AUTHORITY", "RUN_RECORD")


def _state(**more):
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": " ".join((S1, S2, S3)), **more}


def cnote(nid="rami", met=(), leads=LEADS, status="draft", facts=("Alfa si è fatto male SI:S1",), **kw):
    """An invented civil note: a branch for each lead, a branch in «met» has its fact on S1."""
    labels = ("Ramo A", "Ramo B", "Ramo C", "Ramo D")
    base = {"id": nid, "status": status, "rito": ["civile"], "min_groups": 1, "title": f"Nota {nid}",
            "groups": [["901 c.c."]], "fetch": list(leads), "facts": list(facts), "not_facts": [],
            "branches": [branch(f"r{i}", [f"Fatto del ramo {i}" + (" SI:S1" if i in met else "")], lead, labels[i])
                         for i, lead in enumerate(leads)],
            "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    if base.get("branches") is None:
        base.pop("branches")
    return base


@pytest.fixture
def notes62(monkeypatch):
    for k, v in (("DISTINCTION_NOTES", "all"), ("NOTE_FACTS_EACH", "true"), ("NOTE_BRANCHES", "true"),
                 ("NOTE_BRANCH_BOUND", "true")):
        monkeypatch.setenv(k, v)
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(DN, "_facts_call", Judge())
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")

    def ready(notes_, states=False, authority=False, fit=None, extra=(), state=None):
        for k, on in (("NOTE_FACT_STATES", states), ("NOTE_AUTHORITY", authority)):
            if on:
                monkeypatch.setenv(k, "true")
            else:
                monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in notes_])
        state = state if state is not None else _state()
        if fit is not None:
            state["applicability"] = fit
        inp = T55._civil(extra)
        DN.apply(state, inp)
        return state, inp
    return ready


def _fit_escape(article="905 c.c.", sid="S2", state="verified"):
    return {"verdicts": {article: {"fit": "si", "state": state, "failing": "", "why": f"cita_fatti: {sid}"}}}


def _cands(inp):
    cands, _ = LS.line_candidates(inp)
    return {c["article"]: c for c in cands}


# --- the switches ---------------------------------------------------------------------------------------------------------

def test_every_switch_defaults_off(monkeypatch):
    for k in SWITCHES + ("NOTE_FACTS_EACH", "NOTE_BRANCHES"):
        monkeypatch.delenv(k, raising=False)
    assert not DN.states_on() and not DN.authority_on() and not RR.enabled() and not FF.recording()


def test_each_note_switch_needs_its_companions(monkeypatch):
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    monkeypatch.setenv("NOTE_AUTHORITY", "true")
    for k in ("NOTE_FACTS_EACH", "NOTE_BRANCHES"):
        monkeypatch.delenv(k, raising=False)
    assert not DN.states_on() and not DN.authority_on()
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    assert DN.states_on() and not DN.authority_on()
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    assert DN.authority_on()


# --- part 1: core and soft_not, the loader -----------------------------------------------------------------------------

def _folder_note(**kw):
    base = {"id": "n1", "status": "draft", "rito": ["civile"], "groups": [["901 c.c."]],
            "facts": ["Fatto uno", "Fatto due", "Fatto tre"], "not_facts": ["Contrario uno", "Contrario due"],
            "text": "Testo inventato."}
    base.update(kw)
    return base


@pytest.mark.parametrize("states", [False, True])
@pytest.mark.parametrize("kw,why", [
    ({}, ""),
    ({"core": [1, 3]}, ""),
    ({"core": [2]}, ""),
    ({"core": None}, ""),
    ({"core": []}, DN.SKIP_CORE_SHAPE),
    ({"core": "1"}, DN.SKIP_CORE_SHAPE),
    ({"core": [1, "2"]}, DN.SKIP_CORE_SHAPE),
    ({"core": [True]}, DN.SKIP_CORE_SHAPE),
    ({"core": [1.0]}, DN.SKIP_CORE_SHAPE),
    ({"core": [0]}, DN.SKIP_INDEX_RANGE.format(field="core", n=0, m=3)),
    ({"core": [4]}, DN.SKIP_INDEX_RANGE.format(field="core", n=4, m=3)),
    ({"core": [1, 1]}, DN.SKIP_INDEX_REPEAT.format(field="core", n=1)),
    ({"soft_not": [1]}, ""),
    ({"soft_not": [1, 2]}, ""),
    ({"soft_not": []}, ""),
    ({"soft_not": None}, ""),
    ({"soft_not": "1"}, DN.SKIP_SOFT_SHAPE),
    ({"soft_not": [False]}, DN.SKIP_SOFT_SHAPE),
    ({"soft_not": [3]}, DN.SKIP_INDEX_RANGE.format(field="soft_not", n=3, m=2)),
    ({"soft_not": [0]}, DN.SKIP_INDEX_RANGE.format(field="soft_not", n=0, m=2)),
    ({"soft_not": [2, 2]}, DN.SKIP_INDEX_REPEAT.format(field="soft_not", n=2)),
    ({"soft_not": [1], "not_facts": []}, DN.SKIP_SOFT_NO_NOT),
    ({"soft_not": [], "not_facts": []}, DN.SKIP_SOFT_NO_NOT),
])
def test_core_and_soft_not_are_checked_whatever_the_switch(monkeypatch, states, kw, why):
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    if states:
        monkeypatch.setenv("NOTE_FACT_STATES", "true")
    else:
        monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    assert DN.note_problem(_folder_note(**kw)) == why


def test_a_bad_core_never_loads_and_is_logged(folder, monkeypatch):  # noqa: F811
    monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    folder({"a.json": [_folder_note(id="buona", core=[1]), _folder_note(id="cattiva", core=[9])]})
    got = DN.folder_notes()
    assert [n["id"] for n in got["notes"] if n.get("id") in ("buona", "cattiva")] == ["buona"]
    assert [x["why"] for x in got["skipped"] if x["id"] == "cattiva"] == [
        DN.SKIP_INDEX_RANGE.format(field="core", n=9, m=3)]


def test_core_of_reads_absent_as_every_fact_and_no_soft():
    assert DN.core_of(_folder_note()) == (["F1", "F2", "F3"], [])
    assert DN.core_of(_folder_note(core=[2, 1], soft_not=[2])) == (["F2", "F1"], ["N2"])
    assert DN.core_of(_folder_note(core=[7], soft_not=[5])) == (["F1", "F2", "F3"], [])      # unchecked: as absent
    facts, not_facts = DN.facts_of(_folder_note(core=[1]))                                    # facts_of's shape kept
    assert (facts, not_facts) == (["Fatto uno", "Fatto due", "Fatto tre"], ["Contrario uno", "Contrario due"])


# --- part 1: each_state -------------------------------------------------------------------------------------------------

def _got(facts, nots=None):
    return {"facts": {f"F{i}": v for i, v in enumerate(facts, 1)},
            "not_facts": {f"N{i}": v for i, v in enumerate(nots or [], 1)}}


@pytest.mark.parametrize("facts,nots,kw,state", [
    (["S1", "S2", "S3"], [], {}, DN.FULL),
    (["S1", "no", "S3"], [], {}, DN.OPEN),                       # core absent: every fact core
    (["S1", "no", "no"], [], {"core": [1]}, DN.FULL),            # the supporting facts unknown: still full
    (["no", "S2", "no"], [], {"core": [1]}, DN.OPEN),            # a supporting fact found, the core one not
    (["no", "no", "no"], [], {}, DN.OUT),
    (["S1", "S2", "S3"], ["S3", "no"], {}, DN.OUT),               # a hard contrary fact
    (["S1", "S2", "S3"], ["S3", "no"], {"soft_not": [1]}, DN.FULL),   # a soft one: recorded, no change
    (["S1", "no", "S3"], ["no", "S2"], {"soft_not": [1]}, DN.OUT),    # N2 is hard
])
def test_the_three_states(facts, nots, kw, state):
    note = _folder_note(**kw)
    got = DN.each_state(_got(facts, nots or ["no", "no"]), note)
    assert got["state"] == state


def test_each_fact_and_contrary_fact_recorded():
    note = _folder_note(core=[1, 2], soft_not=[1])
    got = DN.each_state(_got(["S1", "no", "S3"], ["S2", "no"]), note)
    assert got["state"] == DN.OPEN and got["depends_on"] == ["F2"]
    assert got["fact_states"]["F1"] == {"state": DN.SUPPORTED, "sentence": "S1", "core": True}
    assert got["fact_states"]["F2"] == {"state": DN.UNKNOWN, "core": True}
    assert got["fact_states"]["F3"] == {"state": DN.SUPPORTED, "sentence": "S3", "core": False}
    assert got["fact_states"]["N1"] == {"state": DN.CONTRADICTED, "sentence": "S2", "soft": True}
    assert got["fact_states"]["N2"] == {"state": DN.UNKNOWN, "soft": False}
    assert got["contradicted_soft"] == [{"key": "N1", "fact": "Contrario uno", "sentence": "S2"}]


def test_each_decide_is_untouched():
    assert DN.each_decide(_got(["S1", "no", "S3"], ["no"])) == (False, DN.EACH_WHY_FACT.format(ids="F2"))


# --- part 1: facts_each, match, the signature -----------------------------------------------------------------------------

OPEN_NOTE = dict(facts=("Alfa si è fatto male SI:S1", "La scuola sapeva del pericolo"))


def test_an_open_note_applies_with_the_switch_and_its_entry_carries_the_states(notes62, vlogged):  # noqa: F811
    state, _ = notes62([cnote(met=(0,), **OPEN_NOTE)], states=True)
    entry = state[DN.EACH_RUN]["per_note"]["rami"]
    assert (entry["applies"], entry["state"], entry["depends_on"]) == (True, DN.OPEN, ["F2"])
    assert entry["fact_states"]["F2"] == {"state": DN.UNKNOWN, "core": True} and entry["contradicted_soft"] == []
    assert state["distinction_notes"]["applied"] == ["rami"]
    assert [d["states"] for e, d in vlogged if e == DN.EVENT] == [{"rami": DN.OPEN}]


def test_switch_off_an_open_note_does_not_apply_as_on_61(notes62, vlogged):  # noqa: F811
    state, _ = notes62([cnote(met=(0,), **OPEN_NOTE)])
    entry = state[DN.EACH_RUN]["per_note"]["rami"]
    assert entry["applies"] is False and "state" not in entry and state["distinction_notes"]["applied"] == []
    assert all("states" not in d for e, d in vlogged if e == DN.EVENT)


def test_the_signature_changes_with_core_soft_not_and_the_switch(monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    plain = _folder_note()
    sig = DN._note_sig(plain)
    assert DN._note_sig(_folder_note(core=[1])) != sig and DN._note_sig(_folder_note(soft_not=[1])) != sig
    assert DN._note_sig(_folder_note(core=[1])) != DN._note_sig(_folder_note(core=[2]))
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    assert DN._note_sig(plain) != sig


def test_the_signature_of_a_note_without_either_is_61_s(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    old = _module_61(tmp_path, "distinction_notes")
    assert old._note_sig(_folder_note()) == DN._note_sig(_folder_note())


# --- part 1: branch_choice --------------------------------------------------------------------------------------------

SOFT = dict(not_facts=["Alfa era stato avvisato SI:S2"], soft_not=[1])


def test_a_soft_contrary_fact_lists_the_branch_never_chosen(notes62):
    state, inp = notes62([cnote(met=(0,), status="approved", **SOFT)], states=True)
    per = state[DN.BRANCHES_KEY]["per_note"]["rami"]
    soft = [{"key": "N1", "fact": "Alfa era stato avvisato SI:S2", "sentence": "S2"}]
    assert per["chosen"] is None and per["branches"]["r0"]["met"] is True
    assert all(b["contradicted_by"] == soft for b in per["branches"].values())
    assert per["why"] == DN.BRANCH_WHY_CONTRADICTED.format(bid="r0", facts="N1 (S2)")
    assert "lead" not in inp["distinction"] and "branch_lead" not in inp["distinction"]


def test_without_the_switch_branch_choice_has_no_contradicted_by(notes62):
    state, _ = notes62([cnote(met=(0,), status="approved")])
    assert "contradicted_by" not in state[DN.BRANCHES_KEY]["per_note"]["rami"]["branches"]["r0"]


# --- part 1 with NOTE_AUTHORITY off: an open note is guidance only --------------------------------------------------------

@pytest.mark.parametrize("met", [(), (0,), (0, 1)])
@pytest.mark.parametrize("lead_note", [False, True])
def test_an_open_note_never_reaches_lead_branch_lead_or_bound(notes62, met, lead_note):
    kw = dict(OPEN_NOTE, status="approved")
    if lead_note:
        kw.update(branches=None, lead=["931 c.c."])
    state, inp = notes62([cnote(met=met, **kw)], states=True)
    dist = inp["distinction"]
    assert not any(dist.get(k) for k in ("lead", "branch_lead", "bound"))
    assert "931 c.c." in dist["articles"] and "932 c.c." in dist["articles"]
    assert "930 c.c." not in dist["articles"]          # the fit's «no» stands
    assert state["distinction_notes"]["guide"] == ["rami"]
    assert state[DN.BOUND_KEY]["note"] is None if DN.BOUND_KEY in state else True


def test_a_full_note_with_states_on_is_61_s(notes62):
    a_state, a_inp = notes62([cnote(met=(0,))], states=True)
    b_state, b_inp = notes62([cnote(met=(0,))], states=False)
    keys = ("lead", "branch_lead", "subordinate", "bound", "articles", "block")
    assert {k: a_inp["distinction"].get(k) for k in keys} == {k: b_inp["distinction"].get(k) for k in keys}


# --- part 2: the authority table, row by row --------------------------------------------------------------------------

def _level(state, nid="rami"):
    return state["distinction_notes"]["authority"][nid]["level"]


def test_row_approved_full_one_met_is_fix(notes62):
    state, inp = notes62([cnote(met=(0,), status="approved")], authority=True)
    assert _level(state) == DN.FIX
    assert inp["distinction"]["lead"] == ["930 c.c."] and inp["distinction"]["branch_lead"] == ["930 c.c."]
    assert "Ramo accertato dai fatti: Ramo A (930 c.c.)" in inp["distinction"]["block"]


def test_row_approved_full_one_met_soft_contrary_is_bound(notes62):
    state, inp = notes62([cnote(met=(0,), status="approved", **SOFT)], states=True, authority=True)
    assert _level(state) == DN.BOUND
    assert inp["distinction"]["bound"] == list(LEADS) and "lead" not in inp["distinction"]
    assert state[DN.BOUND_KEY]["why"] == DN.BOUND_WHY_CONTRADICTED


@pytest.mark.parametrize("met", [(), (0, 1)])
def test_row_approved_full_none_or_several_met_no_escape_is_bound(notes62, met):
    state, inp = notes62([cnote(met=met, status="approved")], authority=True)
    assert _level(state) == DN.BOUND and state["distinction_notes"]["authority"]["rami"]["escape"] is None
    assert inp["distinction"]["bound"] == (list(LEADS) if not met else ["930 c.c.", "931 c.c."])


@pytest.mark.parametrize("met,recommended", [((), list(LEADS)), ((0, 1), ["930 c.c.", "931 c.c."])])
def test_row_approved_full_none_or_several_met_escape_is_recommend(notes62, met, recommended):
    state, inp = notes62([cnote(met=met, status="approved")], authority=True, fit=_fit_escape())
    rec = state["distinction_notes"]["authority"]["rami"]
    assert rec["level"] == DN.RECOMMEND and rec["escape"] == {"article": "905 c.c.", "sentence": "S2"}
    assert inp["distinction"]["recommended"] == recommended
    assert not any(inp["distinction"].get(k) for k in ("lead", "branch_lead", "bound"))
    assert "Ramo accertato" not in inp["distinction"]["block"]
    assert DN.RECOMMEND_LINE.split(":")[0] in inp["distinction"]["block"]


def test_row_approved_open_is_guide(notes62):
    state, inp = notes62([cnote(met=(0,), status="approved", **OPEN_NOTE)], states=True, authority=True)
    assert _level(state) == DN.GUIDE
    assert not any(inp["distinction"].get(k) for k in ("lead", "branch_lead", "bound", "recommended"))
    assert {"931 c.c.", "932 c.c."} <= set(inp["distinction"]["articles"])
    assert DN.GUIDE_LINE.format(facts="«La scuola sapeva del pericolo»") in inp["distinction"]["block"]


def test_row_draft_full_is_as_approved(notes62):
    # 79.19.40.63 (part 2): a draft note's facts decide as an approved one's (on .62: «recommend»)
    state, inp = notes62([cnote(met=(0,), status="draft")], authority=True)
    assert _level(state) == DN.FIX and inp["distinction"]["lead"] == ["930 c.c."]
    assert state["distinction_notes"]["authority"]["rami"]["status"] == "draft"
    # the one-branch recommendation line, still printed by note_line when a level is recommend with one branch met
    note = cnote(met=(0,))
    choice = {"branches": {"r0": {"met": True, "when": {"W1": "S1"}}}}
    assert DN.note_line(note, DN.RECOMMEND, choice, None, {"S1": S1}) == DN.RECOMMEND_BRANCH_LINE.format(
        label="Ramo A", lead="930 c.c.", facts=f"«{S1.rstrip('.')}»")


def test_row_draft_open_is_guide(notes62):
    state, inp = notes62([cnote(met=(0,), status="draft", **OPEN_NOTE)], states=True, authority=True)
    assert _level(state) == DN.GUIDE and not inp["distinction"].get("recommended")


def test_row_out_is_reject_nothing_handed(notes62):
    hard = dict(not_facts=["Alfa era stato avvisato SI:S2"])          # no soft_not: a hard contrary fact
    state, inp = notes62([cnote(met=(0,), status="approved", **hard)], states=True, authority=True)
    assert state["distinction_notes"]["applied"] == [] and state[DN.EACH_RUN]["per_note"]["rami"]["state"] == DN.OUT
    assert not any(inp["distinction"].get(k) for k in ("lead", "branch_lead", "bound", "recommended"))
    note = cnote(status="approved")
    assert DN.authority(note, {"applies": False}, {}, None) == DN.REJECT
    assert DN.authority(note, {"state": DN.OUT}, {}, None) == DN.REJECT


@pytest.mark.parametrize("escape,level", [(None, DN.FIX), ({"article": "905 c.c.", "sentence": "S2"}, DN.RECOMMEND)])
def test_a_note_without_branches_approved_full_fix_or_recommend(notes62, escape, level):
    fit = _fit_escape() if escape else None
    state, inp = notes62([cnote(status="approved", branches=None, lead=["931 c.c."])], authority=True, fit=fit)
    assert _level(state) == level
    if level == DN.FIX:
        assert inp["distinction"]["lead"] == ["931 c.c."] and "recommended" not in inp["distinction"]
    else:
        assert inp["distinction"]["recommended"] == ["931 c.c."] and "lead" not in inp["distinction"]


def test_authority_with_states_off_takes_every_applied_note_full(notes62):
    state, _ = notes62([cnote(met=(0,), status="approved")], authority=True)
    assert state["distinction_notes"]["authority"]["rami"]["state"] == DN.FULL


def test_the_authority_record_is_logged(notes62, vlogged):  # noqa: F811
    notes62([cnote(met=(), status="approved")], authority=True, fit=_fit_escape())
    rec = [d["authority"] for e, d in vlogged if e == DN.EVENT][-1]
    assert rec == {"rami": {"status": "approved", "state": DN.FULL, "level": DN.RECOMMEND,
                            "why": DN.AUTH_WHY["escape"].format(article="905 c.c.", sentence="S2"),
                            "escape": {"article": "905 c.c.", "sentence": "S2"}}}


# --- part 2: the escape -----------------------------------------------------------------------------------------------

def test_the_escape_needs_a_verified_si_on_another_article_and_a_sentence_the_note_does_not_cite(monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    note = cnote(met=(0,))
    entry = {"facts": {"F1": "S1"}, "branches": {"B1": {"W1": "S1"}}}
    known = {"S1", "S2", "S3"}
    assert DN.escape_of(_fit_escape(), note, entry, known) == {"article": "905 c.c.", "sentence": "S2"}
    assert DN.escape_of(_fit_escape(sid="S1"), note, entry, known) is None             # a sentence the note cites
    assert DN.escape_of(_fit_escape(article="931 c.c."), note, entry, known) is None   # the note's own article
    assert DN.escape_of(_fit_escape(state="verified_weak"), note, entry, known) is None
    assert DN.escape_of(_fit_escape(sid="S9"), note, entry, known) is None             # not a case sentence
    no = {"verdicts": {"905 c.c.": {"fit": "no", "state": "verified", "why": "cita_fatti: S2"}}}
    assert DN.escape_of(no, note, entry, known) is None
    judged = {"judgments": [{"article": "905 c.c.", "fit": "si", "state": "verified", "cita_fatti": ["S3"]}]}
    assert DN.escape_of(judged, note, entry, known) == {"article": "905 c.c.", "sentence": "S3"}


# --- part 2: the line step ----------------------------------------------------------------------------------------------

def test_a_recommended_lead_is_marked_and_kept_in_the_six(notes62):
    _, inp = notes62([cnote(met=(), status="approved")], authority=True, fit=_fit_escape(),
                     extra=tuple(f"{910 + i} c.c." for i in range(7)))
    cands = _cands(inp)
    for a in ("931 c.c.", "932 c.c."):
        assert cands[a]["note_recommended"] and not cands[a].get("note_lead") and not cands[a].get("note_bound")
    assert "930 c.c." not in cands or not cands["930 c.c."].get("note_lead")       # the fit's «no»: as any


def test_a_recommended_candidate_is_never_forced_nor_a_fallback(notes62):
    _, inp = notes62([cnote(met=(), status="draft")], authority=True, fit=_fit_escape(), extra=("905 c.c.",))
    cands, _ = LS.line_candidates(inp)
    rec = next(c for c in cands if c.get("note_recommended"))
    other = next(c for c in cands if c["article"] == "905 c.c.")
    items = [{"id": other["id"], "ruolo": "linea", "perche": "p"}]
    plain = [{k: v for k, v in c.items() if k != "note_recommended"} for c in cands]
    assert LS.check_roles(items, cands, []) == LS.check_roles(items, plain, [])
    assert LS.note_fallback(inp, cands, False) == (None, None)
    assert rec["article"] in ("931 c.c.", "932 c.c.")


def test_without_the_switch_nothing_is_recommended(notes62):
    _, inp = notes62([cnote(met=(), status="approved")], fit=_fit_escape())
    assert "recommended" not in inp["distinction"]
    assert not any(c.get("note_recommended") for c in _cands(inp).values())


# --- part 2: must_use, branch_record ---------------------------------------------------------------------------------

def test_a_recommend_or_guide_note_s_lead_is_not_required(notes62, monkeypatch):
    note = cnote(status="draft", branches=None, lead=["931 c.c."], text="Linea principale: art. 931 c.c.")
    state, _ = notes62([note], authority=True, fit=_fit_escape())         # .63: an escape makes it recommend
    assert _level(state) == DN.RECOMMEND and DN.must_use_articles(state) == []
    state, _ = notes62([dict(note, status="approved")], authority=True)
    assert DN.must_use_articles(state) == ["931 c.c."]


def test_settled_only_by_a_fix_level(notes62):
    fixed = cnote("fissa", met=(0,), status="approved", leads=("930 c.c.", "931 c.c."))
    other = cnote("aperta", met=(), status="approved", leads=("932 c.c.", "905 c.c."))
    state, inp = notes62([fixed, other], authority=True)
    assert state[DN.BOUND_KEY]["why"].startswith(DN.BOUND_SETTLED.split(":")[0])
    # 79.19.40.63: a draft no longer lowers the level -- an open note (guide) does not settle
    guide = cnote("fissa", met=(0,), status="approved", leads=("930 c.c.", "931 c.c."), **OPEN_NOTE)
    state, inp = notes62([guide, other], states=True, authority=True)
    assert state[DN.BOUND_KEY]["note"] == "aperta" and inp["distinction"]["bound"] == ["932 c.c.", "905 c.c."]


# --- part 1: the writer plan ------------------------------------------------------------------------------------------

def _plan(state, n=None):
    outs = WP.note_outcomes(state)
    return {"outcomes": outs[:n] if n else outs, "order_by": [], "move": ""}


def test_the_plan_prints_accertato_and_condizionato_differently(notes62, monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    state, _ = notes62([cnote(met=(0,), status="approved")], states=True)
    plan = _plan(state)
    by = {o["lead"]: o["standing"] for o in plan["outcomes"]}
    assert by["930 c.c."] == {"state": WP.STANDING_MET, "depends_on": [], "contradicted": []}
    assert by["931 c.c."] == {"state": WP.STANDING_COND, "depends_on": ["Fatto del ramo 1"], "contradicted": []}
    text = WP.block(plan)
    first, second = text.split("\n\n")[1], text.split("\n\n")[2]
    assert first.splitlines()[2] == WP.BLOCK_STANDING_MET
    assert second.splitlines()[2] == WP.BLOCK_STANDING_COND.format(facts="Fatto del ramo 1")


def test_an_open_note_s_chosen_branch_depends_on_its_core_facts(notes62, monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    state, _ = notes62([cnote(met=(0,), status="approved", **OPEN_NOTE)], states=True)
    st = _plan(state)["outcomes"][0]["standing"]
    assert st == {"state": WP.STANDING_COND, "depends_on": ["La scuola sapeva del pericolo"], "contradicted": []}


def test_the_soft_contrary_facts_are_printed_with_their_sentence(notes62, monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    state, _ = notes62([cnote(met=(0,), status="approved", **SOFT)], states=True)
    text = WP.block(_plan(state))
    assert WP.BLOCK_CONTRARY.format(facts="Alfa era stato avvisato SI:S2 (S2)") in text


def test_the_rule_sentence_only_with_a_conditional_outcome(notes62, monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    state, _ = notes62([cnote(met=(0,), status="approved")], states=True)
    assert WP.rule(_plan(state, n=1)) == WP.RULE                         # the chosen branch alone: accertato
    assert WP.rule(_plan(state)).endswith(WP.RULE_CONDITIONAL)
    monkeypatch.delenv("NOTE_FACT_STATES")
    state, _ = notes62([cnote(met=(0,), status="approved")])
    plan = _plan(state)
    assert all("standing" not in o for o in plan["outcomes"]) and WP.rule(plan) == WP.RULE
    assert "stato:" not in WP.block(plan)


def test_without_writer_plan_the_states_say_plan_off(notes62, monkeypatch):
    monkeypatch.delenv("WRITER_PLAN", raising=False)
    state, _ = notes62([cnote(met=(0,))], states=True)
    assert state["distinction_notes"]["writer_plan"] == "plan_off"
    monkeypatch.setenv("WRITER_PLAN", "true")
    state, _ = notes62([cnote(met=(0,))], states=True)
    assert "writer_plan" not in state["distinction_notes"]


# --- part 3: the run record -------------------------------------------------------------------------------------------

def test_the_flags_read_are_kept_only_with_the_switch(monkeypatch):
    monkeypatch.delenv("RUN_RECORD", raising=False)
    FF.reset_read()
    monkeypatch.setenv("NOTE_X_62", "true")
    assert FF.enabled("NOTE_X_62") and FF.read_flags() == {}
    monkeypatch.setenv("RUN_RECORD", "true")
    assert FF.enabled("NOTE_X_62") and not FF.enabled("NOTE_Y_62") and FF.enabled("NOTE_Z_62", True)
    assert FF.read_flags() == {"NOTE_X_62": True, "NOTE_Y_62": False, "NOTE_Z_62": True}
    RR.begin()
    assert FF.read_flags() == {}


def test_enabled_returns_what_it_returned_before(monkeypatch):
    for v, d, want in (("", True, True), ("off", True, False), ("si", False, False), ("YES", False, True)):
        monkeypatch.setenv("NOTE_W_62", v)
        assert FF.enabled("NOTE_W_62", d) is want


def test_the_record_holds_every_stage(notes62, monkeypatch, vlogged):  # noqa: F811
    monkeypatch.setenv("RUN_RECORD", "true")
    RR.begin()
    state, inp = notes62([cnote(met=(), status="approved")], states=True, authority=True, fit=_fit_escape())
    state["analysis_step"] = {"status": "ok", "line_step": {
        "candidates": [dict(c, text="x") for c in LS.line_candidates(inp)[0]],
        "roles": [{"id": "C1", "article": "931 c.c.", "ruolo": "linea"}], "lead": "931 c.c.", "fallback": False}}
    rec = RR.emit(state, "Testo finale inventato.")
    for k in ("version", "switches", "settings", "model", "sentences", "retrieved", "fit", "notes", "line_step",
              "writer_plan", "writer_call", "final_text"):
        assert k in rec
    assert rec["switches"]["NOTE_AUTHORITY"] is True and rec["switches"]["DISTINCTION_NOTES"] == "all"
    assert rec["notes"]["handed"]["recommended"] == ["930 c.c.", "931 c.c.", "932 c.c."]
    assert rec["notes"]["authority"]["rami"]["level"] == DN.RECOMMEND
    assert rec["notes"]["per_note"]["rami"]["facts"] == {"F1": "S1"}
    assert rec["line_step"]["line"] == "931 c.c." and "text" not in rec["line_step"]["candidates"][0]
    assert any(c.get("note_recommended") for c in rec["line_step"]["candidates"])
    assert rec["settings"]["NOTES_JUDGE_MAX"] == DN.JUDGE_MAX_DEFAULT
    assert [d for e, d in vlogged if e == RR.EVENT] == [rec]


def test_the_record_is_one_whole_json_line_logged_whatever_verbose_says(monkeypatch, capsys):
    monkeypatch.setattr(verbose_logger, "VERBOSE", False)
    verbose_logger.vlog(RR.EVENT, {"final_text": "x" * 500})
    line = capsys.readouterr().out.strip()
    assert line.startswith("[VERBOSE:run_record] {") and json.loads(line.split(" ", 1)[1])["final_text"] == "x" * 500


def test_off_nothing_is_kept_or_logged(notes62, monkeypatch, vlogged):  # noqa: F811
    monkeypatch.delenv("RUN_RECORD", raising=False)
    state, _ = notes62([cnote(met=(0,))])
    assert RR.HANDED_KEY not in state and RR.emit(state, "x") is None
    assert not [e for e, _ in vlogged if e == RR.EVENT]


def test_the_record_is_read_back_from_the_log(tmp_path):
    log = tmp_path / "serve_test.log"
    log.write_text('[sid=a] [VERBOSE:run_record] {"n": 1}\n[sid=b] [VERBOSE:run_record] {"n": 2}\n'
                   '[sid=a] [VERBOSE:run_record] {"n": 3}\n', encoding="utf-8")
    assert RR.from_log(str(log), "a") == {"n": 3} and RR.from_log(str(log), "c") is None


def test_the_header_s_switches_never_a_secret():
    env = {"NOTE_AUTHORITY": "true", "OPENAI_API_KEY": "true", "LLM_MODEL": "m", "DISTINCTION_NOTES": "all",
           "X_TOKEN": "1", "NOTES_MAX": "2", "WRITER_PLAN": "off"}
    assert RR.header_switches(env) == {"DISTINCTION_NOTES": "all", "NOTE_AUTHORITY": "true", "WRITER_PLAN": "off"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def served(tmp_path, monkeypatch):
    (tmp_path / "serve_test.pid").write_text(f"{os.getpid()} 8037\n")
    monkeypatch.delenv("ENV_FILE", raising=False)
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "elsewhere"))
    return tmp_path


def test_repeat_run_writes_the_header_once_and_stages_beside_each_answer(served, tmp_path, capsys):
    (served / ".env.v45").write_text("RUN_RECORD=true\nNOTE_AUTHORITY=false\nLLM_API_KEY=segreta\n")
    rr = _script("repeat_run")
    run_dir = tmp_path / "run"
    sent = []

    def post(port, text):
        sent.append(text)
        sid = f"s{len(sent)}"
        with open(served / "serve_test.log", "a", encoding="utf-8") as f:
            f.write(f'[sid={sid}] [VERBOSE:run_record] {{"version": "v", "case": {json.dumps(text)}}}\n')
        return {"session_id": sid, "answer": "Risposta"}
    for name in ("c01_civ", "c02_pen"):
        case = tmp_path / f"{name}.txt"
        case.write_text(f"Caso inventato {name}.", encoding="utf-8")
        assert rr.main([str(case), "--n", "1", "--out", str(run_dir / name)], root=str(served), post=post) == 0
    head = json.loads((run_dir / "run_header.json").read_text())
    assert head["cases"] == ["c01_civ", "c02_pen"] and head["switches"] == {"NOTE_AUTHORITY": "false",
                                                                           "RUN_RECORD": "true"}
    assert head["env_sha256"] == hashlib.sha256((served / ".env.v45").read_bytes()).hexdigest()
    assert "segreta" not in (run_dir / "run_header.json").read_text() and "env_changed" not in head
    assert json.loads((run_dir / "c02_pen" / "stages.json").read_text()) == {"version": "v",
                                                                              "case": "Caso inventato c02_pen."}


def test_repeat_run_without_the_switch_writes_neither(served, tmp_path):
    (served / ".env.v45").write_text("NOTE_AUTHORITY=true\n")
    rr = _script("repeat_run")
    case = tmp_path / "c.txt"
    case.write_text("Caso inventato.", encoding="utf-8")
    out = tmp_path / "run" / "c"
    assert rr.main([str(case), "--n", "1", "--out", str(out)], root=str(served),
                   post=lambda p, t: {"session_id": "s1", "answer": "R"}) == 0
    assert not (tmp_path / "run" / "run_header.json").exists() and not (out / "stages.json").exists()


# --- part 4: scripts/notes_replay.py --------------------------------------------------------------------------------------

def _stages(per_note, applied, line, handed=None, switches=None, authority=None, sents=SENTS, fit=None):
    sw = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": True, "NOTE_BRANCHES": True, "NOTE_BRANCH_BOUND": True,
          "NOTE_LEAD": True, "NOTE_FACT_STATES": False, "NOTE_AUTHORITY": False, **(switches or {})}
    return {"version": "79.19.40.62+test", "switches": sw, "settings": {"NOTES_MAX": 2},
            "sentences": [{"id": s["id"], "text": s["text"]} for s in sents], "fit": fit or {"verdicts": {}},
            "notes": {"applied": applied, "judged": list(per_note), "per_note": per_note,
                      "authority": authority or {}, **({"handed": handed} if handed is not None else {})},
            "line_step": {"line": line}}


def _replay_note(nid, status, facts, branches_when, **kw):
    """A folder note for the replay: its facts as written, its branches' facts, no «SI:» marker needed."""
    return {"id": nid, "status": status, "rito": ["civile"], "min_groups": 1, "groups": [["901 c.c."]],
            "fetch": list(LEADS), "facts": list(facts), "not_facts": kw.pop("not_facts", []),
            "branches": [branch(f"r{i}", [w], lead, f"Ramo {i}") for i, (w, lead) in enumerate(zip(branches_when,
                                                                                                 LEADS))],
            "text": "Testo inventato.", "title": f"Nota {nid}", **kw}


@pytest.fixture
def baseline(tmp_path):
    base = tmp_path / "baseline"
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    notes_ = [_replay_note("aperta", "approved", ["Fatto uno", "Fatto due"], ["Ramo zero", "Ramo uno", "Ramo due"]),
              _replay_note("bozza", "draft", ["Fatto uno"], ["Ramo zero", "Ramo uno", "Ramo due"], core=[1])]
    (notes_dir / "a.json").write_text(json.dumps(notes_, ensure_ascii=False), encoding="utf-8")
    cases = {
        # «aperta»: F2 unknown -- out on .61 (not applied), open with the states
        "c01": _stages({"aperta": {"facts": {"F1": "S1", "F2": "no"}, "not_facts": {}, "applies": False,
                                   "why": "fatto non enunciato: F2",
                                   "branches": {"B1": {"W1": "S1"}, "B2": {"W1": "no"}, "B3": {"W1": "no"}}}},
                       [], "905 c.c.", handed={"articles": [], "lead": []}),
        # «bozza»: full, one branch met -- fix on .61, fix with the authority (79.19.40.63: a draft as an approved)
        "c02": _stages({"bozza": {"facts": {"F1": "S1"}, "not_facts": {}, "applies": True, "why": "",
                                  "branches": {"B1": {"W1": "no"}, "B2": {"W1": "S2"}, "B3": {"W1": "no"}}}},
                       ["bozza"], "931 c.c.", handed={"lead": ["931 c.c."], "branch_lead": ["931 c.c."]}),
        # no fact replies saved
        "c03": _stages({}, [], ""),
    }
    for name, st in cases.items():
        (base / name).mkdir(parents=True)
        (base / name / "stages.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        (base / name / "run1.md").write_text("Risposta inventata.", encoding="utf-8")
    (base / "run_header.json").write_text(json.dumps({"version": "v", "cases": ["c01", "c02", "c03"]}),
                                          encoding="utf-8")
    return base, notes_dir


def _hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _run_replay(base, notes_dir, out, *flags):
    return _script("notes_replay").main([str(base), str(notes_dir), "--out", str(out), *flags])


def test_the_replay_leaves_the_baseline_s_hashes_unchanged(baseline, tmp_path):
    base, notes_dir = baseline
    before = _hashes(base)
    assert _run_replay(base, notes_dir, tmp_path / "out", "--states", "on", "--authority", "on") == 0
    assert _hashes(base) == before
    summary = json.loads((tmp_path / "out" / "replay_summary.json").read_text())
    assert summary["baseline_unchanged"] is True
    assert set(summary["baseline_sha256"]) == {"run_header.json", "c01/stages.json", "c02/stages.json",
                                               "c03/stages.json"}
    assert summary["baseline_sha256"]["c01/stages.json"] == before["c01/stages.json"]


def test_the_replay_refuses_an_output_inside_the_baseline(baseline):
    base, notes_dir = baseline
    before = _hashes(base)
    assert _run_replay(base, notes_dir, base / "replay") == 2
    assert _run_replay(base, notes_dir, base) == 2
    assert _hashes(base) == before


def test_the_replay_reads_states_levels_and_the_main_article(baseline, tmp_path):
    base, notes_dir = baseline
    assert _run_replay(base, notes_dir, tmp_path / "out", "--states", "on", "--authority", "on") == 0
    lines = [json.loads(x) for x in (tmp_path / "out" / "replay.jsonl").read_text().splitlines()]
    by = {(x["case"], x["note"]): x for x in lines}
    a = by[("c01", "aperta")]
    assert (a["state_before"], a["state_after"], a["level_before"], a["level_after"]) == \
        (DN.OUT, DN.OPEN, DN.REJECT, DN.GUIDE)
    assert a["handed_after"]["articles"] == list(LEADS) and a["main"] == {"outcome": "same as baseline"}
    b = by[("c02", "bozza")]
    assert (b["state_before"], b["state_after"], b["level_before"], b["level_after"]) == \
        (DN.FULL, DN.FULL, DN.FIX, DN.FIX)
    assert b["level_before_source"].startswith("computed") and b["handed_before_source"] == "recorded"
    assert b["handed_after"]["lead"] == ["931 c.c."] and b["main"] == {"outcome": "determined", "article": "931 c.c."}
    assert by[("c03", None)]["no_fact_replies"] is True


def test_with_both_switches_off_the_replay_changes_nothing(baseline, tmp_path):
    base, notes_dir = baseline
    assert _run_replay(base, notes_dir, tmp_path / "out") == 0
    s = json.loads((tmp_path / "out" / "replay_summary.json").read_text())["counts"]
    assert (s["changed_states"], s["changed_levels"]) == (0, 0)
    lines = [json.loads(x) for x in (tmp_path / "out" / "replay.jsonl").read_text().splitlines()]
    b = next(x for x in lines if x["note"] == "bozza")
    assert b["main"] == {"outcome": "determined", "article": "931 c.c."}


def test_the_three_outputs_agree(baseline, tmp_path):
    base, notes_dir = baseline
    out = tmp_path / "out"
    assert _run_replay(base, notes_dir, out, "--states", "on", "--authority", "on") == 0
    lines = [json.loads(x) for x in (out / "replay.jsonl").read_text().splitlines()]
    summary = json.loads((out / "replay_summary.json").read_text())
    md = (out / "replay.md").read_text()
    replay = _script("notes_replay")
    assert replay.counts(lines) == summary["counts"]
    c = summary["counts"]
    for label, n in (("changed states", c["changed_states"]), ("changed levels", c["changed_levels"]),
                     ("main article determined", c["main"]["determined"]),
                     ("main article same as baseline", c["main"]["same as baseline"]),
                     ("main article needs the model", c["main"]["needs the model"]),
                     ("notes replayed", c["notes"]), ("cases", c["cases"])):
        assert f"- {label}: {n}" in md
    rows = [r for r in md.splitlines() if r.startswith("| c0")]
    assert len(rows) == len(lines)
    assert c["cases_without_replies"] == ["c03"] and "c03" in md


def test_a_case_without_a_record_is_said(baseline, tmp_path):
    base, notes_dir = baseline
    (base / "c04").mkdir()
    head = json.loads((base / "run_header.json").read_text())
    (base / "run_header.json").write_text(json.dumps({**head, "cases": head["cases"] + ["c04"]}))
    assert _run_replay(base, notes_dir, tmp_path / "out") == 0
    lines = [json.loads(x) for x in (tmp_path / "out" / "replay.jsonl").read_text().splitlines()]
    assert {"case": "c04", "note": None, "no_record": True, "why": _script("notes_replay").WHY_NO_RECORD} in lines


def test_the_main_article_rules():
    replay = _script("notes_replay")
    m = replay.main_article
    assert m("931 c.c.", {}, {"lead": ["930 c.c."], "branch_lead": ["930 c.c."]}) == \
        {"outcome": "determined", "article": "930 c.c."}
    assert m("931 c.c.", {}, {"bound": ["930 c.c.", "931 c.c."]}) == {"outcome": "same as baseline"}
    assert m("905 c.c.", {}, {"bound": ["930 c.c.", "931 c.c."]}) == {"outcome": "needs the model"}
    assert m("930 c.c.", {"lead": ["930 c.c."]}, {"recommended": ["930 c.c."]}) == {"outcome": "same as baseline"}
    assert m("930 c.c.", {"lead": ["930 c.c."]}, {"articles": []}) == {"outcome": "needs the model"}
    assert m("930 c.c.", {}, {"subordinate": ["930 c.c."]}) == {"outcome": "needs the model"}
    assert m("", {}, {}) == {"outcome": "needs the model"}


# --- all off: .61's, from git -----------------------------------------------------------------------------------------

def _module_61(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_61}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_61.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}61_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    return mod


SETS = {"chosen": [cnote(met=(0,), status="approved")], "none": [cnote(status="approved")],
        "many": [cnote(met=(0, 1))], "lead": [cnote(branches=None, lead=["931 c.c."])],
        "open": [cnote(met=(0,), **OPEN_NOTE)],
        "core_soft": [cnote(met=(0,), core=[1], not_facts=["Alfa era stato avvisato"], soft_not=[1])],
        "soft_found": [cnote(met=(0,), **SOFT)],
        "two": [cnote("primo", met=(0,), leads=("930 c.c.", "931 c.c.")),
                cnote("secondo", leads=("932 c.c.", "905 c.c."))]}


@pytest.mark.parametrize("name", sorted(SETS))
@pytest.mark.parametrize("record", [False, True])
def test_all_off_apply_is_61_s(tmp_path, notes62, monkeypatch, name, record):
    monkeypatch.delenv("NOTE_FACT_STATES", raising=False)
    monkeypatch.delenv("NOTE_AUTHORITY", raising=False)
    monkeypatch.delenv("RUN_RECORD", raising=False)
    old = _module_61(tmp_path, "distinction_notes")
    out = []
    for mod in (old, DN):
        monkeypatch.setattr(mod, "notes", lambda: [dict(n) for n in SETS[name]])
        monkeypatch.setattr(mod, "_facts_call", Judge())
        monkeypatch.setattr(mod, "case_rito", lambda state: "civile")
        state = _state(applicability=_fit_escape())
        inp = T55._civil(("905 c.c.",))
        mod.apply(state, inp)
        state.pop(DN.EACH_RUN, None)
        state.pop(DN.EACH_KEY, None)
        out.append((json.dumps(state, sort_keys=True, default=str), json.dumps(inp, sort_keys=True, default=str),
                    json.dumps(mod.must_use_articles(state), default=str)))
    assert out[0] == out[1]


@pytest.mark.parametrize("name", sorted(SETS))
def test_all_off_the_plan_and_the_candidates_are_61_s(tmp_path, notes62, monkeypatch, name):
    monkeypatch.setenv("WRITER_PLAN", "true")
    old_wp = _module_61(tmp_path, "writer_plan")
    old_ls = _module_61(tmp_path, "line_step")
    old_ls.DATA_FILE, old_ls.DEFENCE_FILE = LS.DATA_FILE, LS.DEFENCE_FILE
    state, inp = notes62(SETS[name])
    plan_new, plan_old = _plan(state), {"outcomes": old_wp.note_outcomes(state), "order_by": [], "move": ""}
    assert plan_new == plan_old and WP.block(plan_new) == old_wp.block(plan_old)
    assert WP.rule(plan_new) == old_wp.rule(plan_old)
    assert LS.line_candidates(inp) == old_ls.line_candidates(inp)


# --- docs -------------------------------------------------------------------------------------------------------------

def test_the_flags_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for row in ("| `NOTE_FACT_STATES` | false |", "| `NOTE_AUTHORITY` | false |", "| `RUN_RECORD` | false |"):
        assert row in flags
    assert "79.19.40.62" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for s in (WP.BLOCK_STANDING_MET, WP.RULE_CONDITIONAL.strip(), DN.GUIDE_LINE, DN.RECOMMEND_LINE,
              DN.RECOMMEND_BRANCH_LINE, LS.RECOMMENDED_ROAD, DN.SKIP_SOFT_NO_NOT):
        assert s in copy, s
