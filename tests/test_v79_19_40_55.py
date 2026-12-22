"""79.19.40.55: notes found by meaning (NOTES_BY_MEANING), a note's branches bounding the line when none is chosen
(NOTE_BRANCH_BOUND), a failed line step taking the note's line (LINE_FALLBACK_NOTE), every Latin suffix read in a
charge's «articolo» (ARTICLE_SUFFIXES_FULL), smoke_corpus's notes checked as the live path fetches them, one act row.
Synthetic notes, invented facts, a fake embedding: no real note, no test case, no graph, no model."""
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

from src.rag import case_frame as CF
from src.rag import distinction_notes as DN
from src.rag import line_step as LS
from src.rag import verbose_logger
from test_v79_19_40_53 import Judge, branch, folder, vlogged  # noqa: F401 -- fixtures

ROOT = Path(__file__).resolve().parent.parent
REF_54 = "ef21406"          # VERSION 79.19.40.54: the reference the switch-off tests compare with

S1 = "Il cassiere Gamma teneva le chiavi della cassa del negozio di Delta."                 # invented
S2 = "A fine mese Gamma ha trattenuto per sé il denaro degli incassi di tre giorni."         # invented
S3 = "Delta non aveva mai autorizzato Gamma a prelevare denaro."                              # invented
CASE = " ".join((S1, S2, S3))
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((S1, S2, S3), 1)]
NORMS = [{"article": a} for a in ("624 c.p.", "646 c.p.", "640 c.p.", "61 c.p.", "999 c.p.", "998 c.p.")]


def _state():
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": CASE}


def pnote(nid, groups, title, facts, **kw):
    """An invented penal note."""
    base = {"id": nid, "status": "draft", "rito": ["penale"], "min_groups": 1, "title": title, "groups": groups,
            "fetch": [], "facts": facts, "not_facts": [], "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    return base


# the fake embedding: a word count over a small vocabulary (and a constant, no zero vector)
VOCAB = ("cassa", "denaro", "trattenuto", "custodia", "edilizia", "permesso", "inganno", "artifizi")


def vec(text):
    low = str(text).lower()
    return [float(low.count(w)) for w in VOCAB] + [0.01]


class Emb:
    def __init__(self):
        self.docs, self.queries, self.fail, self.delay = [], [], False, 0.0

    def profiles(self, texts):
        self.docs.append(list(texts))
        return [vec(t) for t in texts]

    def case(self, text):
        self.queries.append(text)
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("servizio di embedding non raggiungibile")
        return vec(text)


@pytest.fixture
def emb(monkeypatch):
    e = Emb()
    monkeypatch.setattr(DN, "_embed_profiles", e.profiles)
    monkeypatch.setattr(DN, "_embed_case", e.case)
    monkeypatch.setattr(DN, "_PROFILE_VECTORS", {})
    return e


@pytest.fixture
def meaning(monkeypatch):
    for k, v in (("DISTINCTION_NOTES", "all"), ("NOTE_FACTS_EACH", "true"), ("NOTES_BY_MEANING", "true")):
        monkeypatch.setenv(k, v)
    judge = Judge()
    monkeypatch.setattr(DN, "_facts_call", judge)
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    return judge


G = pnote("furto", [["624 c.p."]], "Sottrazione di una cosa", ["Qualcuno ha preso una cosa altrui SI:S2"])
M = pnote("custode", [["646 c.p."]], "Denaro trattenuto da chi aveva la cassa in custodia",
          ["Chi ha trattenuto il denaro aveva la cassa in custodia SI:S1"], fetch=["640 c.p."])
M2 = pnote("custode_bis", [["998 c.p."]], "Una cassa del negozio", ["La cassa era chiusa SI:S1"])
E = pnote("edilizia", [["999 c.p."]], "Opere senza permesso", ["Opere in edilizia senza permesso SI:S1"])


def _notes(monkeypatch, notes_, cands=("624 c.p.",)):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in notes_])
    monkeypatch.setattr(LS, "line_candidates", lambda inp: ([{"article": a, "grade": 3} for a in cands], {}))


def _line(vlogged, event):
    return [d for e, d in vlogged if e == event]


# --- the switches ---------------------------------------------------------------------------------------------------------

def test_every_switch_defaults_off():
    assert not DN.meaning_on() and not DN.bound_on() and not LS.fallback_note_on() and not CF.suffixes_full()
    assert (DN.meaning_top_n(), DN.meaning_min(), DN.meaning_timeout_s()) == (12, 0.0, 5.0)


def test_the_settings_are_read(monkeypatch):
    monkeypatch.setenv("NOTES_MEANING_TOP", "3")
    monkeypatch.setenv("NOTES_MEANING_MIN", "-0.2")
    monkeypatch.setenv("NOTES_MEANING_TIMEOUT_S", "1.5")
    assert (DN.meaning_top_n(), DN.meaning_min(), DN.meaning_timeout_s()) == (3, -0.2, 1.5)


def test_the_profile_is_the_title_and_the_facts_only():
    n = pnote("x", [["1 c.p."]], "Titolo", ["Fatto uno", "Fatto due"], text="testo da non usare",
              branches=[branch("a", ["ramo da non usare"], "1 c.p.")])
    assert DN.meaning_profile(n) == "Titolo\nFatto uno\nFatto due"


# --- switch 1: notes by meaning ---------------------------------------------------------------------------------------------

def test_a_note_found_by_meaning_is_judged_applies_and_its_articles_are_fetched(meaning, emb, monkeypatch, vlogged):
    monkeypatch.setenv("NOTES_MEANING_TOP", "1")
    _notes(monkeypatch, [G, M, E])
    state = _state()
    labels = DN.prefetch(state, ["624 c.p."])
    assert "646 c.p." in labels and "640 c.p." in labels            # its groups' article and its «fetch»
    run = DN.each_run(state)
    assert run["judged"] == ["furto", "custode"] and run["per_note"]["custode"]["applies"]
    inp = {"norms": [dict(n) for n in NORMS], "graded": []}
    out = DN.apply(state, inp)
    assert out["applied"] == ["furto", "custode"] and "646 c.p." in out["candidates"]     # offered to the line step
    assert "646 c.p." in out["writer"] and len(meaning.calls) == 1                         # judged once
    DN.log_once(state)
    DN.log_once(state)
    line = _line(vlogged, DN.MEANING_EVENT)
    assert len(line) == 1
    got = line[0]
    assert got["on"] and got["profiles"] == 3 and [t["id"] for t in got["top"]] == ["custode"]
    assert got["added"] == ["custode"] and got["judged_from_meaning"] == ["custode"]
    assert got["applied_from_meaning"] == ["custode"] and got["fetched_for"] == {"custode": ["646 c.p.", "640 c.p."]}
    assert got["error"] == "" and got["seconds"] >= 0 and "why" not in got
    assert _line(vlogged, DN.PREFETCH_EVENT)[0]["notes"] == ["furto", "custode"]


def test_the_judging_order_groups_first_then_by_meaning_closest_first_and_the_cap(meaning, emb, monkeypatch):
    monkeypatch.setenv("NOTES_JUDGE_MAX", "3")
    g2 = pnote("furto_bis", [["624 c.p."]], "Altra sottrazione", ["Una cosa presa SI:S2"])
    _notes(monkeypatch, [E, M2, G, M, g2])
    state = _state()
    DN.prefetch(state, ["624 c.p."])
    run = DN.each_run(state)
    assert run["order"][:2] == ["furto", "furto_bis"]                         # the articles' notes first
    assert run["order"][2:] == ["custode", "custode_bis", "edilizia"]         # then by meaning, the closest first
    assert run["judged"] == ["furto", "furto_bis", "custode"] and run["beyond_cap"] == ["custode_bis", "edilizia"]
    shown = meaning.calls[0][0][-1].content
    assert shown.index("Qualcuno ha preso") < shown.index("Una cosa presa") < shown.index("in custodia")


def test_a_note_found_both_ways_counts_once(meaning, emb, monkeypatch):
    both = pnote("custode", [["624 c.p."]], M["title"], M["facts"])
    _notes(monkeypatch, [both, E])
    state = _state()
    DN.prefetch(state, ["624 c.p."])
    run = DN.each_run(state)
    assert run["judged"].count("custode") == 1 and "custode" not in DN.meaning_run(state)["added"]
    assert DN.meaning_run(state)["added"] == ["edilizia"]


def test_the_floor_keeps_a_far_note_out(meaning, emb, monkeypatch):
    monkeypatch.setenv("NOTES_MEANING_MIN", "0.5")
    _notes(monkeypatch, [G, M, E])
    state = _state()
    DN.prefetch(state, ["624 c.p."])
    assert DN.meaning_run(state)["added"] == ["custode"]


def _today(monkeypatch, notes_):
    """The same answer with the switch off: (prefetch's labels, its record, apply's output)."""
    monkeypatch.setenv("NOTES_BY_MEANING", "false")
    _notes(monkeypatch, notes_)
    state = _state()
    labels = DN.prefetch(state, ["624 c.p."])
    out = DN.apply(state, {"norms": [dict(n) for n in NORMS], "graded": []})
    monkeypatch.setenv("NOTES_BY_MEANING", "true")
    return labels, state["distinction_prefetch"], out


@pytest.mark.parametrize("how", ["fail", "late"])
def test_a_failed_or_late_embedding_gives_today_s_notes_logged(meaning, emb, monkeypatch, vlogged, how):
    want = _today(monkeypatch, [G, M, E])
    if how == "fail":
        emb.fail = True
    else:
        emb.delay = 0.5
        monkeypatch.setenv("NOTES_MEANING_TIMEOUT_S", "0.1")
    _notes(monkeypatch, [G, M, E])
    state = _state()
    labels = DN.prefetch(state, ["624 c.p."])
    out = DN.apply(state, {"norms": [dict(n) for n in NORMS], "graded": []})
    assert labels == want[0] and state["distinction_prefetch"] == want[1]
    assert {k: v for k, v in out.items() if k != "by_meaning"} == {k: v for k, v in want[2].items()}
    assert out["by_meaning"] == []
    DN.log_once(state)
    got = _line(vlogged, DN.MEANING_EVENT)[-1]
    assert got["added"] == [] and got["error"] == (DN.MEANING_WHY_TIMEOUT if how == "late" else
                                                   "RuntimeError: servizio di embedding non raggiungibile")
    assert len(emb.queries) == 1                        # not asked again in the answer


def test_with_note_facts_each_off_nothing_is_embedded_and_the_log_says_so(monkeypatch, emb, vlogged):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTES_BY_MEANING", "true")
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    _notes(monkeypatch, [G, M, E])
    state = _state()
    labels = DN.prefetch(state, ["624 c.p."])
    assert "646 c.p." not in labels and emb.docs == [] and emb.queries == []
    DN.log_once(state)
    got = _line(vlogged, DN.MEANING_EVENT)[0]
    assert got["why"] == DN.MEANING_WHY_EACH_OFF and got["added"] == [] and got["profiles"] == 0


def test_profiles_are_embedded_once_and_a_changed_note_again(meaning, emb, monkeypatch):
    _notes(monkeypatch, [G, M])
    DN.prefetch(_state(), ["624 c.p."])
    DN.prefetch(_state(), ["624 c.p."])
    assert len(emb.docs) == 1 and sorted(emb.docs[0]) == sorted([DN.meaning_profile(G), DN.meaning_profile(M)])
    changed = {**M, "facts": ["Chi ha trattenuto il denaro della cassa SI:S1"]}
    _notes(monkeypatch, [G, changed])
    DN.prefetch(_state(), ["624 c.p."])
    assert len(emb.docs) == 2 and emb.docs[1] == [DN.meaning_profile(changed)]
    assert len(emb.queries) == 3                        # the case once an answer (the same text: the cache's)


def test_the_case_is_the_writer_s_text(meaning, emb, monkeypatch):
    _notes(monkeypatch, [G, M])
    DN.prefetch(_state(), ["624 c.p."])
    assert emb.queries == [CASE]


def test_switch_off_nothing_is_embedded(monkeypatch, emb):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.setattr(DN, "_facts_call", Judge())
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    _notes(monkeypatch, [G, M, E])
    state = _state()
    DN.prefetch(state, ["624 c.p."])
    assert emb.docs == [] and emb.queries == [] and DN.MEANING_KEY not in state


# --- switch 2 and 3: a civil harness (as 79.19.40.29's) ---------------------------------------------------------------------

C1 = "Alfa si è fatto male a scuola durante la ricreazione."          # invented
CSTATE_SENTS = [{"id": "S1", "text": C1, "source": "caso"}]


def _cstate(**more):
    return {"lang": "it", "sentences": [dict(s) for s in CSTATE_SENTS], "text": C1, **more}


def cnote(nid="rami", met=(), leads=("930 c.c.", "931 c.c.", "932 c.c."), groups=(("901 c.c.",),), **kw):
    """An invented civil note with a branch for each lead; a branch in «met» has its fact on S1."""
    labels = ("Ramo A", "Ramo B", "Ramo C", "Ramo D")
    base = {"id": nid, "status": "draft", "rito": ["civile"], "min_groups": 1, "title": f"Nota {nid}",
            "groups": [list(g) for g in groups], "fetch": list(leads), "facts": ["Alfa si è fatto male SI:S1"],
            "not_facts": [],
            "branches": [branch(f"r{i}", [f"Fatto del ramo {i}" + (" SI:S1" if i in met else "")], lead, labels[i])
                         for i, lead in enumerate(leads)],
            "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    return base


def _norm(article, fit="si", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _civil(extra=()):
    """901 c.c. the note's groups article, 905 c.c. another, 930 c.c. judged «no» by the fit, 931 and 932 c.c."""
    norms = [_norm("901 c.c."), _norm("905 c.c."), _norm("930 c.c.", fit="", fit_check={"fit": "no", "state": "weak",
                                                                                        "perche": "x"}),
             _norm("931 c.c.", fit=""), _norm("932 c.c.")] + [_norm(a) for a in extra]
    grades = {"901 c.c.": 3, "905 c.c.": 3, "930 c.c.": 2, "931 c.c.": 2, "932 c.c.": 2, **{a: 3 for a in extra}}
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": [{"id": "S1", "text": C1}], "questions": [], "side": "attore", "claimant": True,
            "charge": ""}


@pytest.fixture
def bound(monkeypatch):
    for k, v in (("DISTINCTION_NOTES", "all"), ("NOTE_FACTS_EACH", "true"), ("NOTE_BRANCHES", "true"),
                 ("NOTE_BRANCH_BOUND", "true")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(DN, "_facts_call", Judge())
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")

    def ready(notes_, state=None, extra=()):
        monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in notes_])
        state = state if state is not None else _cstate()
        inp = _civil(extra)
        DN.apply(state, inp)
        return state, inp
    return ready


def _ids(inp):
    cands, _ = LS.line_candidates(inp)
    return {c["article"]: c["id"] for c in cands}, {c["article"]: c for c in cands}


def _replies(*items):
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return json.dumps(items[min(len(seen), len(items)) - 1])
    return call, seen


def test_no_branch_met_bounds_the_line_to_every_branch_lead_with_the_line_above_the_text(bound):
    state, inp = bound([cnote()])
    rec = state[DN.BOUND_KEY]
    assert (rec["note"], rec["why"], rec["bound"]) == ("rami", DN.BOUND_WHY_NONE, ["930 c.c.", "931 c.c.", "932 c.c."])
    assert inp["distinction"]["bound"] == ["930 c.c.", "931 c.c.", "932 c.c."]
    line = DN.BOUND_LINE.format(choices="Ramo A (930 c.c.), Ramo B (931 c.c.), Ramo C (932 c.c.)")
    assert line == ("Il caso rientra in questa distinzione; la linea va scelta tra: Ramo A (930 c.c.), Ramo B "
                    "(931 c.c.), Ramo C (932 c.c.).")
    assert f"Nota rami\n{line}\nTesto inventato della nota rami." in inp["distinction"]["block"]
    assert "lead" not in inp["distinction"] and "subordinate" not in inp["distinction"]


def test_the_bound_leads_are_candidates_whatever_the_fit_and_kept_in_the_six(bound):
    state, inp = bound([cnote()], extra=tuple(f"{910 + i} c.c." for i in range(7)))
    _, cands = _ids(inp)
    assert all(cands[a].get("note_bound") for a in ("930 c.c.", "931 c.c.", "932 c.c."))
    assert cands["930 c.c."]["fit_said_no"]                      # the fit's «no» kept on it, the lead offered


def test_the_model_naming_another_article_is_replaced_by_the_first_bound_it_ranked(bound, vlogged):
    state, inp = bound([cnote()])
    ids, _ = _ids(inp)
    call, seen = _replies([{"id": ids["901 c.c."], "ruolo": "linea", "perché": "a"},
                           {"id": ids["930 c.c."], "ruolo": "esclusa", "perché": "b"},
                           {"id": ids["932 c.c."], "ruolo": "subordinata", "perché": "c"}])
    got = LS.analyse(inp, call=call)
    assert len(seen) == 1 and got["status"] == "ok"
    assert got["line_step"]["lead"] == "932 c.c." and "901 c.c." in got["line_step"]["subordinates"]
    assert got["line_step"]["note_bound"]["replaced"] and got["line_step"]["note_bound"]["model_line"] == "901 c.c."
    rec = state[DN.BOUND_KEY]
    assert (rec["model_line"], rec["line_taken"], rec["replaced"]) == ("901 c.c.", "932 c.c.", True)
    assert _line(vlogged, LS.BOUND_EVENT)[0]["set_article"] == "932 c.c."
    DN.log_once(state)
    got = _line(vlogged, DN.BOUND_EVENT)
    assert len(got) == 1 and {k: got[0][k] for k in ("note", "why", "bound", "model_line", "line_taken",
                                                     "replaced")} == {
        "note": "rami", "why": "nessun ramo", "bound": ["930 c.c.", "931 c.c.", "932 c.c."],
        "model_line": "901 c.c.", "line_taken": "932 c.c.", "replaced": True}


def test_a_bound_lead_the_fit_said_no_to_may_be_the_line_and_is_kept(bound):
    state, inp = bound([cnote()])
    ids, _ = _ids(inp)
    call, seen = _replies([{"id": ids["930 c.c."], "ruolo": "linea", "perché": "a"}])
    got = LS.analyse(inp, call=call)
    assert got["line_step"]["lead"] == "930 c.c." and len(seen) == 1
    assert state[DN.BOUND_KEY]["replaced"] is False and state[DN.BOUND_KEY]["model_line"] == "930 c.c."


def test_every_bound_lead_excluded_the_first_by_fused_rank_leads(bound):
    state = _cstate(grade_funnel={"cut": {"932 c.c.": {"rank": 1}, "930 c.c.": {"rank": 5}}})
    state, inp = bound([cnote()], state=state)
    assert inp["distinction"]["bound"] == ["932 c.c.", "930 c.c.", "931 c.c."]        # by fused rank, unknown last
    ids, _ = _ids(inp)
    call, _ = _replies([{"id": ids["901 c.c."], "ruolo": "linea", "perché": "a"}] +
                       [{"id": ids[a], "ruolo": "esclusa", "perché": "x"} for a in ("930 c.c.", "931 c.c.", "932 c.c.")])
    assert LS.analyse(inp, call=call)["line_step"]["lead"] == "932 c.c."


def test_two_branches_met_bound_only_those_the_third_subordinate(bound):
    state, inp = bound([cnote(met=(0, 2))])
    rec = state[DN.BOUND_KEY]
    assert rec["why"] == DN.BOUND_WHY_MANY and rec["bound"] == ["930 c.c.", "932 c.c."]
    assert inp["distinction"]["subordinate"] == ["931 c.c."]
    ids, cands = _ids(inp)
    assert cands["931 c.c."].get("note_sub") and not cands["931 c.c."].get("note_bound")
    call, _ = _replies([{"id": ids["931 c.c."], "ruolo": "linea", "perché": "a"}])
    got = LS.analyse(inp, call=call)
    assert got["line_step"]["lead"] == "930 c.c." and got["line_step"]["subordinate"] == "931 c.c."


def test_one_branch_met_is_53_s_choice_no_bound(bound):
    state, inp = bound([cnote(met=(1,))])
    assert DN.BOUND_KEY not in state and inp["distinction"]["lead"] == ["931 c.c."]
    assert "bound" not in inp["distinction"]


def test_a_chosen_branch_of_another_note_wins_the_unbound_leads_subordinate(bound, vlogged):
    first = cnote("primo", leads=("930 c.c.", "931 c.c."))
    second = cnote("secondo", met=(0,), leads=("932 c.c.", "905 c.c."))
    state, inp = bound([first, second])
    assert inp["distinction"]["lead"] == ["932 c.c."] and "bound" not in inp["distinction"]
    assert set(inp["distinction"]["subordinate"]) == {"905 c.c.", "930 c.c.", "931 c.c."}
    DN.log_once(state)
    got = _line(vlogged, DN.BOUND_EVENT)[0]
    assert got["note"] is None and got["bound"] == [] and "«primo»" in got["why"] and got["not_bound"] == ["primo"]


def test_two_unbound_notes_the_first_bounds_the_other_s_leads_subordinate(bound):
    first = cnote("primo", leads=("930 c.c.", "931 c.c."))
    second = cnote("secondo", leads=("932 c.c.", "905 c.c."))
    state, inp = bound([first, second])
    rec = state[DN.BOUND_KEY]
    assert rec["note"] == "primo" and rec["bound"] == ["930 c.c.", "931 c.c."] and rec["not_bound"] == ["secondo"]
    assert inp["distinction"]["subordinate"] == ["932 c.c.", "905 c.c."]
    assert DN.BOUND_LINE.split(";")[0] in inp["distinction"]["block"].split("Nota secondo")[0]
    assert DN.BOUND_LINE.split(";")[0] not in inp["distinction"]["block"].split("Nota secondo")[1]


def test_a_note_level_lead_of_another_note_wins(bound):
    plain = {**cnote("piano"), "lead": ["905 c.c."], "fetch": ["905 c.c."]}
    plain.pop("branches")
    state, inp = bound([plain, cnote("rami")])
    assert inp["distinction"]["lead"] == ["905 c.c."] and "bound" not in inp["distinction"]
    assert state[DN.BOUND_KEY]["note"] is None


def _cands(*rows):
    return [{"id": f"C{i}", "article": a, **flags} for i, (a, flags) in enumerate(rows, 1)]


def test_a_fixed_charge_still_leads_over_the_bound():
    cands = _cands(("646 c.p.", {"note_bound": True}), ("624 c.p.", {"note_bound": True}), ("640 c.p.", {}))
    got = LS.check_roles([{"id": "C1", "ruolo": "linea", "perche": "p"}], cands, [], fixed_id="C3",
                         charge_id="C3", bound=["C1", "C2"])
    assert [r["id"] for r in got["roles"] if r["ruolo"] == "linea"] == ["C3"] and got["bound"] == {}


def test_a_penal_view_never_takes_a_non_offence_bound_lead():
    cands = _cands(("62-bis c.p.", {"note_bound": True}), ("646 c.p.", {"note_bound": True}), ("640 c.p.", {}))
    got = LS.check_roles([{"id": "C3", "ruolo": "linea", "perche": "p"}, {"id": "C1", "ruolo": "subordinata",
                                                                         "perche": "q"}],
                         cands, [], refuse_non_offence=True, bound=["C1", "C2"])
    assert [r["article"] for r in got["roles"] if r["ruolo"] == "linea"] == ["646 c.p."]
    assert got["bound"]["model_line"] == "640 c.p." and got["bound"]["replaced"]


def test_the_charge_forced_for_an_accused_still_wins():
    cands = _cands(("640 c.p.", {}), ("646 c.p.", {"note_bound": True}))
    got = LS.check_roles([{"id": "C1", "ruolo": "esclusa", "perche": "p"}], cands, [], charge_id="C1", bound=["C2"])
    assert got["charge_forced"] == "C1" and [r["id"] for r in got["roles"] if r["ruolo"] == "linea"] == ["C1"]


def test_writer_must_use_requires_the_lead_taken(bound, monkeypatch):
    state, inp = bound([cnote()])
    ids, _ = _ids(inp)
    call, _ = _replies([{"id": ids["901 c.c."], "ruolo": "linea", "perché": "a"}])
    LS.analyse(inp, call=call)
    state["distinction_notes"]["applied"] = ["rami"]
    assert "930 c.c." in DN.must_use_articles(state)
    from src.rag import must_use
    verified = {"linea_principale": {"articolo": "930 c.c."}}
    monkeypatch.setattr("src.rag.opinion_writer.line_labels", lambda v: ["930 c.c."])
    assert "930 c.c." in must_use.required(state, verified, ["930 c.c.", "901 c.c."])["articles"]


def test_without_note_branches_nothing_bounds_and_the_log_says_so(bound, monkeypatch, vlogged):
    monkeypatch.setenv("NOTE_BRANCHES", "false")
    state, inp = bound([cnote()])
    assert "bound" not in inp["distinction"] and DN.BOUND_KEY not in state
    DN.log_once(state)
    assert _line(vlogged, DN.BOUND_EVENT)[0]["why"] == DN.BOUND_NOT_BRANCHES


def test_without_note_lead_the_bound_is_not_offered_logged(bound, monkeypatch):
    monkeypatch.setenv("NOTE_LEAD", "false")
    state, inp = bound([cnote()])
    assert "bound" not in inp["distinction"] and state[DN.BOUND_KEY]["not_offered"] == DN.BOUND_NOT_LEAD


# --- switch 3: a failed line step takes the note's line ----------------------------------------------------------------------

def _failed_step(inp):
    return LS.analyse(inp, call=lambda m, k: "non è JSON")


@pytest.fixture
def fallback(bound, monkeypatch):
    monkeypatch.setenv("LINE_FALLBACK_NOTE", "true")
    return bound


def test_a_failed_step_with_a_bound_set_leads_with_the_first_by_fused_rank(fallback, vlogged):
    state = _cstate(grade_funnel={"cut": {"931 c.c.": {"rank": 2}}})
    state, inp = fallback([cnote()], state=state)
    got = _failed_step(inp)
    assert got["line_step"]["fallback"] and got["line_step"]["lead"] == "931 c.c."
    assert state[DN.FALLBACK_NOTE_KEY]["from"] == "vincolo"
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT) == [{"ran": True, "from": "vincolo", "line": "931 c.c."}]
    assert state[DN.BOUND_KEY]["line_taken"] == "931 c.c." and state[DN.BOUND_KEY]["model_line"] is None


def test_a_failed_step_with_a_chosen_branch_leads_with_its_lead(fallback, vlogged):
    state, inp = fallback([cnote(met=(2,))])
    got = _failed_step(inp)
    assert got["line_step"]["lead"] == "932 c.c."
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT) == [{"ran": True, "from": "ramo", "line": "932 c.c."}]


def test_a_failed_step_with_a_note_lead_leads_with_it(fallback, vlogged):
    plain = {**cnote("piano"), "lead": ["932 c.c."]}
    plain.pop("branches")
    state, inp = fallback([plain])
    assert _failed_step(inp)["line_step"]["lead"] == "932 c.c."
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT) == [{"ran": True, "from": "lead", "line": "932 c.c."}]


def test_a_failed_step_with_nothing_of_the_note_is_today_s(fallback, monkeypatch, vlogged):
    plain = cnote("piano")
    plain.pop("branches")
    state, inp = fallback([plain])
    on = _failed_step(inp)
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT) == [{"ran": True, "from": None, "line": None}]
    monkeypatch.setenv("LINE_FALLBACK_NOTE", "false")
    state, inp = fallback([plain])
    off = _failed_step(inp)
    assert on["line_step"]["lead"] == off["line_step"]["lead"] and on["analysis"] == off["analysis"]


def test_a_step_that_answers_does_not_run_the_fallback(fallback, vlogged):
    state, inp = fallback([cnote(met=(2,))])
    ids, _ = _ids(inp)
    LS.analyse(inp, call=_replies([{"id": ids["932 c.c."], "ruolo": "linea", "perché": "a"}])[0])
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT) == [{"ran": False, "from": None, "line": None}]


def test_no_note_applied_the_fallback_does_not_run(fallback, vlogged):
    state, inp = fallback([cnote(groups=(("999 c.c.",),))])
    assert inp["distinction"]["ids"] == []
    _failed_step(inp)
    DN.log_once(state)
    assert _line(vlogged, DN.FALLBACK_NOTE_EVENT)[0]["ran"] is False


def test_note_fallback_respects_the_role_rules():
    inp = {"distinction": {"ids": ["n"], "bound": ["62-bis c.p.", "646 c.p."]}}
    cands = _cands(("62-bis c.p.", {"note_bound": True}), ("646 c.p.", {"note_bound": True}),
                   ("640 c.p.", {"note_sub": True, "note_lead": True}))
    pick, how = LS.note_fallback(inp, cands, penal=True)
    assert (pick["article"], how) == ("646 c.p.", "vincolo")
    assert LS.note_fallback(inp, cands, penal=True, fixed_id="C3") == (None, None)       # a fixed charge leads
    assert LS.note_fallback(inp, cands, penal=False, plan_lead="C1") == (None, None)     # the elements' lead
    assert LS.note_fallback({"distinction": {"ids": []}}, cands, penal=False) == (None, None)


# --- repair A: every Latin suffix in a charge's «articolo» --------------------------------------------------------------------

@pytest.mark.parametrize("value,whole", [
    ("art. 21-nonies l. 241/1990", "21-nonies"), ("art. 21-novies l. 241/1990", "21-nonies"),
    ("21 nonies l. 241/1990", "21-nonies"), ("2-undecies d.lgs. 196/2003", "2-undecies"),
    ("600-quinquiesdecies c.p.", "600-quinquiesdecies"), ("452-terdecies c.p.", "452-terdecies"),
    ("2545-octiesdecies c.c.", "2545-octiesdecies")])
def test_the_full_list_reads_the_suffix_whole(monkeypatch, value, whole):
    monkeypatch.setenv("ARTICLE_SUFFIXES_FULL", "true")
    assert [a["number"] for a in CF.value_articles(value)] == [whole]


@pytest.mark.parametrize("value", ["640-bis c.p.", "416-ter c.p.", "609-quater c.p.", "648-quinquies c.p.",
                                   "270-sexies c.p.", "600-septies c.p.", "600-octies c.p.", "452-decies c.p.",
                                   "640 e 61 n. 5 c.p.", "322 e 323 del d.lgs. 12 gennaio 2019, n. 14", "73, comma 5, "
                                   "d.P.R. 309/1990", "commi 1 e 2 dell'art. 2043 c.c."])
def test_bis_to_decies_and_the_rest_read_as_today(monkeypatch, value):
    today = CF.value_articles(value)
    monkeypatch.setenv("ARTICLE_SUFFIXES_FULL", "true")
    assert CF.value_articles(value) == today


def test_switch_off_the_suffixes_read_as_54(tmp_path):
    old = _module_54(tmp_path, "case_frame")
    for value in ("art. 21-nonies l. 241/1990", "2-undecies d.lgs. 196/2003", "600-quinquiesdecies c.p.",
                  "21-novies l. 241/1990", "640-bis c.p."):
        assert old.value_articles(value) == CF.value_articles(value)
    assert CF.value_articles("art. 21-nonies l. 241/1990")[0]["number"] == "21"          # today's reading, off


# --- repair B: smoke_corpus notes as the live path fetches ----------------------------------------------------------------------

TU = "Testo unico in materia edilizia Edizione 2025"
SL = "Statuto dei Lavoratori 2026"          # the corpus table's archive name (fetch_form)


def _corpus(monkeypatch):
    from src.rag import cenni
    from src.rag import interactive_flow as flow
    held = {flow._key(("380", TU)): {"_article": ["380", TU], "s": {"name": "380.0.0", "plain_text": "x"},
                                     "d": {"id": "LEGAL_DOC::tue", "name": TU}},
            flow._key(("18", SL)): {"_article": ["18", SL], "s": {"name": "18.0.0", "plain_text": "x"},
                                    "d": {"id": "LEGAL_DOC::sl", "name": SL}},
            flow._key(("646", "c.p.")): {"_article": ["646", "c.p."], "s": {"name": "646.0.0", "plain_text": "x"},
                                         "d": {"id": "LEGAL_DOC::cp", "name": "Codice Penale 2026"}}}
    asked = []

    def fetch(keys):
        asked.append(list(keys))
        return [held[k] for k in keys if k in held]
    monkeypatch.setattr(flow, "_documents", lambda: [   # two testi unici, as the corpus holds several
        {"id": "LEGAL_DOC::tue", "name": TU}, {"id": "LEGAL_DOC::tuir", "name": "Testo unico delle imposte sui redditi "
                                                                               "Edizione 2025"},
        {"id": "LEGAL_DOC::sl", "name": SL}, {"id": "LEGAL_DOC::cp", "name": "Codice Penale 2026"}])
    monkeypatch.setattr(cenni, "graph_tools", lambda docs: (fetch,))
    return asked


def test_smoke_a_law_named_without_a_citation_the_corpus_holds_is_held(monkeypatch):
    import smoke_corpus
    _corpus(monkeypatch)
    got = smoke_corpus.corpus_holds([f"380 {TU}", f"18 {SL}", "646 c.p.", "647 c.p."])
    assert got == {f"380 {TU}": True, f"18 {SL}": True, "646 c.p.": True, "647 c.p.": False}


def test_smoke_54_reported_it_missing(monkeypatch, tmp_path):
    asked = _corpus(monkeypatch)
    old = _script_54(tmp_path, "smoke_corpus")
    assert old.corpus_holds([f"18 {SL}"]) == {f"18 {SL}": False}              # read as a bare «18»
    assert smoke_corpus_labels(f"18 {SL}")[0] == "18"


def smoke_corpus_labels(raw):
    import smoke_corpus
    return smoke_corpus.charge_labels(raw)


# --- the data row ---------------------------------------------------------------------------------------------------------

def test_the_claimant_s_pending_suit_row_after_the_defendant_s():
    data = json.loads((ROOT / "data" / "act_choice.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in data["rows"]]
    row = {k: v for k, v in data["rows"][ids.index("C1") + 1].items() if k != "remedy"}      # 79.19.40.56: «remedy»
    assert row == {"id": "C8", "area": "civile", "client": "attore", "stage": "causa_pendente",
                   "act": "Memoria integrativa ex art. 171-ter c.p.c.", "status": "bozza"}
    assert data["rows"][ids.index("C1")]["client"] == "convenuto"


# --- switch off: .54's modules, from git -------------------------------------------------------------------------------------

def _module_54(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_54}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_54.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}54_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    if name == "distinction_notes":     # its data files where today's module reads them
        for key in ("FILE", "ACTS_FILE", "REQUIRED_FILE"):
            setattr(mod, key, getattr(DN, key))
    if name == "line_step":
        mod.DATA_FILE, mod.DEFENCE_FILE = LS.DATA_FILE, LS.DEFENCE_FILE
    return mod


def _script_54(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_54}:scripts/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_54.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_{name}54_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("notes_", ["plain", "branches"])
def test_switches_off_prefetch_apply_and_the_logs_are_54_s(tmp_path, monkeypatch, emb, notes_):
    old = _module_54(tmp_path, "distinction_notes")
    for k, v in (("DISTINCTION_NOTES", "all"), ("NOTE_FACTS_EACH", "true"), ("NOTE_BRANCHES", "true")):
        monkeypatch.setenv(k, v)
    pick = [cnote()] if notes_ == "branches" else [G, M, E]
    results = []
    for mod in (old, DN):
        seen = []
        monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, seen=seen, **k: seen.append((e, d)))
        monkeypatch.setattr(mod, "notes", lambda: [dict(n) for n in pick])
        monkeypatch.setattr(mod, "case_rito", lambda st: "civile" if notes_ == "branches" else "penale")
        judge = Judge()
        monkeypatch.setattr(mod, "_facts_call", judge)
        state = _cstate() if notes_ == "branches" else _state()
        inp = _civil() if notes_ == "branches" else {"norms": [dict(n) for n in NORMS], "graded": []}
        if notes_ != "branches":
            monkeypatch.setattr(LS, "line_candidates", lambda i: ([{"article": "624 c.p.", "grade": 3}], {}))
        wanted = mod.prefetch(state, ["624 c.p."] if notes_ != "branches" else ["901 c.c."])
        out = mod.apply(state, inp)
        mod.log_once(state)
        results.append(([([m.content for m in c[0]], c[1]) for c in judge.calls], wanted, out, inp, dict(state), seen))
    assert results[0] == results[1]
    assert results[1][2]["applied"] and emb.docs == []


def test_switches_off_check_roles_and_the_failed_step_are_54_s(tmp_path, bound, monkeypatch):
    old = _module_54(tmp_path, "line_step")
    monkeypatch.setenv("NOTE_BRANCH_BOUND", "false")
    cands = _cands(("646 c.p.", {"note_lead": True}), ("624 c.p.", {}), ("640 c.p.", {"fit_no": True}))
    for items, kw in [([{"id": "C2", "ruolo": "linea", "perche": "p"}], {"lead_only": ["C1"]}),
                      ([{"id": "C1", "ruolo": "linea", "perche": "p"}], {"fixed_id": "C2"}),
                      ([{"id": "C2", "ruolo": "linea", "perche": "p"}, {"id": "C3", "ruolo": "subordinata",
                                                                      "perche": "q"}], {})]:
        assert old.check_roles(items, cands, [], [], **kw) == LS.check_roles(items, cands, [], [], **kw)
    for met in ((), (1,)):
        got = []
        for mod in (old, LS):
            state, inp = bound([cnote(met=met)])
            res = mod.analyse(inp, call=lambda m, k: "non è JSON")
            got.append((res["analysis"], {k: v for k, v in res["line_step"].items() if k != "reserve_s"},
                        res["counters"]))
        assert got[0][0] == got[1][0] and got[0][1] == got[1][1]


# --- a full answer: the 79.15.0 civil fixture, the line step on ---------------------------------------------------------------

FIXTURE_NOTE = {"id": "caparra_o_risoluzione", "status": "draft", "rito": ["civile"], "min_groups": 1,
                "title": "Caparra versata e promittente venditore inadempiente: recesso o risoluzione",
                "groups": [["1386 c.c."]], "fetch": ["1385 c.c.", "1453 c.c."],
                "facts": ["Una parte ha versato una caparra confirmatoria all'altra."],
                "branches": [branch("recesso", ["La parte che ha versato dichiara di recedere dal contratto."],
                                    "1385 c.c.", "Recesso e doppio della caparra"),
                             branch("risoluzione", ["La parte che ha versato chiede al giudice la risoluzione."],
                                    "1453 c.c.", "Risoluzione e danno")],
                "text": "Testo inventato: si sceglie tra il recesso con il doppio della caparra e la risoluzione."}
FAR_NOTE = {"id": "lontana", "status": "draft", "rito": ["civile"], "min_groups": 1,
            "title": "Opere edilizie senza permesso", "groups": [["31 d.P.R. 380/2001"]], "fetch": [],
            "facts": ["Sono state eseguite opere edilizie senza permesso."], "text": "Testo inventato lontano."}


def _fixture_case(env):
    import test_v79_15_0_fixture_civil as CIVIL

    class C:
        pass
    c = C()
    for k in dir(CIVIL):
        if not k.startswith("__"):
            setattr(c, k, getattr(CIVIL, k))
    c.ENV = {**dict(getattr(CIVIL, "ENV", None) or {}), **env}
    return c


def _fixture_judge(messages, max_tokens):
    """The fact call: the note's fact on the payment's sentence, no branch fact found (none met)."""
    import re
    human = messages[-1].content
    sid = re.search(r"^(S\d+) Anna Corsi ha versato", human, re.MULTILINE).group(1)
    out = []
    for block in human.split("\n\n[")[1:]:
        label = re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)
        obj = {"nota": label}
        for key, text in re.findall(r"^([FN]\d|B\d+\.W\d+) (.+)$", block, re.MULTILINE):
            obj[key] = sid if key == "F1" and "caparra" in text else "no"
        out.append(obj)
    return json.dumps(out)


def _fixture_emb(monkeypatch):
    def v(t):
        low = t.lower()
        return [float(low.count(w)) for w in ("caparra", "recedere", "risoluzione", "edilizie", "permesso")] + [0.01]
    monkeypatch.setattr(DN, "_embed_profiles", lambda texts: [v(t) for t in texts])
    monkeypatch.setattr(DN, "_embed_case", v)
    monkeypatch.setattr(DN, "_PROFILE_VECTORS", {})


ALL_ON = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "NOTE_BRANCHES": "true", "NOTES_BY_MEANING": "true",
          "NOTE_BRANCH_BOUND": "true", "LINE_FALLBACK_NOTE": "true", "LINE_STEP": "true", "NOTES_MEANING_TOP": "1"}


def _fixture_run(monkeypatch, tmp_path, env):
    import _fixture_79_15_0 as H
    where = tmp_path / "note"
    where.mkdir(parents=True, exist_ok=True)
    (where / "a.json").write_text(json.dumps([FIXTURE_NOTE, FAR_NOTE], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    DN._DIR_MERGED.clear()
    monkeypatch.setattr(DN, "_facts_call", _fixture_judge)
    monkeypatch.setattr(DN, "data_notes", lambda: [])          # the invented notes only
    _fixture_emb(monkeypatch)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    return H.run(monkeypatch, tmp_path, _fixture_case({"NOTES_DIR_LOAD": "true", **env}))


def _failed(run):
    return [f for f in run["failed"] if not f.startswith(("decompose_fetch:", "general_fetch:"))]


def test_a_full_answer_finds_the_note_by_meaning_bounds_and_falls_back_logged_once(monkeypatch, tmp_path):
    run = _fixture_run(monkeypatch, tmp_path, ALL_ON)
    assert run["answer"].strip() and not _failed(run)
    lines = {e: [d for d, _ in run["by"].get(e) or []] for e in (DN.MEANING_EVENT, DN.BOUND_EVENT,
                                                                  DN.FALLBACK_NOTE_EVENT)}
    assert all(len(v) == 1 for v in lines.values()), lines
    m = lines[DN.MEANING_EVENT][0]
    assert m["added"] == ["caparra_o_risoluzione"] and m["applied_from_meaning"] == ["caparra_o_risoluzione"]
    assert m["fetched_for"]["caparra_o_risoluzione"][:1] == ["1386 c.c."]
    b = lines[DN.BOUND_EVENT][0]
    assert b["note"] == "caparra_o_risoluzione" and b["why"] == DN.BOUND_WHY_NONE
    assert set(b["bound"]) == {"1385 c.c.", "1453 c.c."}
    f = lines[DN.FALLBACK_NOTE_EVENT][0]
    assert f["ran"] and f["from"] == "vincolo" and f["line"] == b["line_taken"] and b["line_taken"] in b["bound"]
    for e in (DN.MEANING_EVENT, DN.BOUND_EVENT, DN.FALLBACK_NOTE_EVENT):
        print(e, json.dumps(lines[e][0], ensure_ascii=False))


def test_a_full_answer_with_the_new_switches_off_has_none_of_their_lines(monkeypatch, tmp_path):
    env = {k: v for k, v in ALL_ON.items() if k in ("DISTINCTION_NOTES", "NOTE_FACTS_EACH", "NOTE_BRANCHES",
                                                     "LINE_STEP")}
    run = _fixture_run(monkeypatch, tmp_path, env)
    assert run["answer"].strip() and not _failed(run)
    for e in (DN.MEANING_EVENT, DN.BOUND_EVENT, DN.FALLBACK_NOTE_EVENT, LS.BOUND_EVENT):
        assert not run["by"].get(e)
    assert run["state"]["distinction_notes"]["applied"] == []       # retrieval never reached its groups' article


# --- docs ------------------------------------------------------------------------------------------------------------------

def test_the_flag_rows_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("NOTES_BY_MEANING", "NOTE_BRANCH_BOUND", "LINE_FALLBACK_NOTE", "ARTICLE_SUFFIXES_FULL"):
        assert f"| `{name}` | false |" in flags
    for name in ("NOTES_MEANING_TOP", "NOTES_MEANING_MIN", "NOTES_MEANING_TIMEOUT_S"):
        assert f"`{name}`" in flags
    assert "79.19.40.55" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("BOUND_LINE", "BOUND_ROAD", "MEANING_WHY_EACH_OFF", "BOUND_SETTLED"):
        assert name in copy
