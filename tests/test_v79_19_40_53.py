"""79.19.40.53 (NOTE_BRANCHES): a note's branch picked by code from the facts -- the chosen branch's lead a note lead,
the other branches' leads subordinate candidates, its line above the note's text, in the writer's required set and on
the act path. Synthetic notes, invented facts: no real note, no test case."""
import importlib.util
import json
import re
import subprocess
import time
from pathlib import Path

import pytest

from src.rag import act_drafting as AD
from src.rag import distinction_notes as DN
from src.rag import line_step as LS
from src.rag import must_use as MU
from src.rag import verbose_logger

ROOT = Path(__file__).resolve().parent.parent
REF_52 = "fce16f2"          # VERSION 79.19.40.52: the reference the switch-off tests compare with

S1 = "Il cassiere Gamma teneva le chiavi della cassa del negozio di Delta."                 # invented
S2 = "A fine mese Gamma ha trattenuto per sé gli incassi di tre giorni."                      # invented
S3 = "Delta non aveva mai autorizzato Gamma a prelevare denaro."                              # invented
CASE = " ".join((S1, S2, S3))
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((S1, S2, S3), 1)]


def branch(bid, when, lead, label=None):
    return {"id": bid, "label": label or f"Ramo {bid}", "when": list(when), "lead": lead}


def note(nid, **kw):
    """An invented folder note with three branches (every required field)."""
    base = {"id": nid, "status": "draft", "rito": ["penale"], "min_groups": 1, "title": f"Nota {nid}",
            "groups": [["646 c.p.", "624 c.p."]], "fetch": ["640 c.p.", "61 c.p."],
            "facts": ["Qualcuno ha trattenuto denaro altrui SI:S2"], "not_facts": [],
            "branches": [branch("appropriazione", ["Chi trattiene aveva già il denaro SI:S1"], "646 c.p.",
                                "Appropriazione indebita"),
                         branch("furto", ["Chi prende il denaro non ne aveva la disponibilità"], "624 c.p.", "Furto"),
                         branch("truffa", ["Il denaro fu consegnato per un inganno"], "640 c.p.", "Truffa")],
            "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    return base


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def folder(monkeypatch, tmp_path):
    where = tmp_path / "note"
    where.mkdir()
    monkeypatch.setenv("NOTES_DIR", str(where))
    monkeypatch.setenv("NOTES_DIR_LOAD", "true")
    DN._DIR_MERGED.clear()

    def write(files):
        for name, content in files.items():
            (where / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
        return where
    return write


class Judge:
    """The fact call faked: a fact (F, N or a branch's B.W) containing «SI:Sn» answered Sn, else «no»."""

    def __init__(self, fail=False, delay=0.0):
        self.calls, self.fail, self.delay = [], fail, delay

    def __call__(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("chiamata non riuscita")
        out = []
        for block in messages[-1].content.split("\n\n[")[1:]:
            obj = {"nota": re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)}
            for key, text in re.findall(r"^([FN]\d|B\d+\.W\d+) (.+)$", block, re.MULTILINE):
                m = re.search(r"SI:(S\d+)", text)
                obj[key] = m.group(1) if m else "no"
            out.append(obj)
        return json.dumps(out)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    judge = Judge()
    monkeypatch.setattr(DN, "_facts_call", judge)
    return judge


def _state():
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": CASE}


NORMS = [{"article": a} for a in ("646 c.p.", "624 c.p.", "640 c.p.", "61 c.p.")]


def _apply(monkeypatch, notes_, state=None, cands=("646 c.p.",)):
    monkeypatch.setattr(DN, "notes", lambda: notes_)
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    monkeypatch.setattr(LS, "line_candidates", lambda inp: ([{"article": a, "grade": 3} for a in cands], {}))
    state = state or _state()
    inp = {"norms": [dict(n) for n in NORMS], "graded": []}
    out = DN.apply(state, inp)
    return state, inp, out


def _skipped(got, nid):
    return [x["why"] for x in got["skipped"] if x["id"] == nid]


# --- the switch and the loader ----------------------------------------------------------------------------------------

def test_the_switch_defaults_off():
    assert not DN.branches_on() and DN.branch_keys(note("x")) == [] and DN.branches_of(note("x")) == []


def test_a_good_note_with_branches_loads(folder, monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    folder({"a.json": [note("rami")]})
    got = DN.folder_notes()
    assert got["skipped"] == [] and got["notes"][-1]["id"] == "rami"
    assert [b["id"] for b in DN.branches_of(got["notes"][-1])] == ["appropriazione", "furto", "truffa"]


@pytest.mark.parametrize("bad,why", [
    ({"lead": ["646 c.p."]}, DN.SKIP_BRANCHES_LEAD),
    ({"branches": [branch("a", ["x"], "646 c.p.")]}, DN.SKIP_BRANCHES_COUNT.format(n=1)),
    ({"branches": [branch(f"b{i}", ["x"], "646 c.p.") for i in range(5)]}, DN.SKIP_BRANCHES_COUNT.format(n=5)),
    ({"branches": [branch("a", ["x"], "646 c.p."), branch("b", ["y"], "628 c.p.")]},
     DN.SKIP_BRANCH_LEAD.format(bid="b", article="628 c.p.")),
    ({"branches": [branch("a", ["x"], "646 c.p."), branch("a", ["y"], "624 c.p.")]},
     DN.SKIP_BRANCH_DUPLICATE.format(bid="a")),
    ({"branches": [branch("a", ["x", "y", "z"], "646 c.p."), branch("b", ["y"], "624 c.p.")]},
     DN.SKIP_BRANCH_WHEN.format(bid="a", n=3)),
    ({"branches": [branch("a", ["x"], "646 c.p."), {"id": "b", "when": ["y"], "lead": "624 c.p."}]},
     DN.SKIP_BRANCH_SHAPE.format(n=2, field="label")),
    ({"branches": [branch("a", ["x"], "646 c.p."), branch("b", ["y"], ["624 c.p.", "640 c.p."])]},
     DN.SKIP_BRANCH_SHAPE.format(n=2, field="lead")),
    ({"branches": "due rami"}, DN.SKIP_SHAPE.format(field="branches")),
])
def test_the_loader_skips_the_whole_note_and_logs_why(folder, monkeypatch, vlogged, bad, why):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    folder({"a.json": [note("cattiva", **bad), note("buona")]})
    got = DN.folder_notes()
    assert _skipped(got, "cattiva") == [why] and "cattiva" not in {n["id"] for n in got["notes"]}
    assert got["notes"][-1]["id"] == "buona"
    assert {"id": "cattiva", "why": why, "file": "a.json"} in [d for e, d in vlogged if e == DN.LOADED_EVENT][-1][
        "skipped"]


def test_with_the_switch_off_branches_are_not_checked(folder):
    folder({"a.json": [note("rami", lead=["646 c.p."])]})
    got = DN.folder_notes()
    assert got["skipped"] == [] and got["notes"][-1]["id"] == "rami" and DN.branches_of(got["notes"][-1]) == []


def test_the_switch_turned_on_reads_the_folder_again(folder, monkeypatch):
    folder({"a.json": [note("rami", lead=["646 c.p."])]})
    assert DN.folder_notes()["skipped"] == []
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    assert _skipped(DN.folder_notes(), "rami") == [DN.SKIP_BRANCHES_LEAD]


# --- the call -----------------------------------------------------------------------------------------------------------

def test_the_call_shows_the_branch_facts_numbered_by_branch_in_the_same_call(on, monkeypatch):
    _apply(monkeypatch, [note("rami")])
    assert len(on.calls) == 1
    system, human = on.calls[0][0][0].content, on.calls[0][0][-1].content
    assert system == DN.EACH_SYSTEM["it"] + " " + DN.BRANCH_RULE["it"]
    assert "Fatti dei rami:\nB1.W1 Chi trattiene aveva già il denaro SI:S1\nB2.W1 Chi prende" in human
    assert "B3.W1 Il denaro fu consegnato per un inganno" in human
    assert "Appropriazione indebita" not in human and "646" not in human        # no label, no lead shown
    assert on.calls[0][1] == DN.EACH_TOKENS[0] + DN.EACH_TOKENS[1] + 3 * DN.BRANCH_TOKENS


def test_a_note_without_branches_keeps_52_s_message(on, monkeypatch):
    plain = note("piana")
    plain.pop("branches")
    _apply(monkeypatch, [plain])
    assert on.calls[0][0][0].content == DN.EACH_SYSTEM["it"] and "Fatti dei rami" not in on.calls[0][0][-1].content
    assert on.calls[0][1] == DN.EACH_TOKENS[0] + DN.EACH_TOKENS[1]


def test_the_reply_reads_branch_keys_in_several_spellings():
    items = [("A", {"facts": ["f"], "branches": [branch("x", ["w1", "w2"], "646 c.p."), branch("y", ["w"], "624 c.p.")],
                    "groups": [["646 c.p.", "624 c.p."]]})]
    import os
    os.environ["NOTE_BRANCHES"] = "true"
    try:
        got = DN.each_reply('[{"nota": "A", "F1": "S1", "B1.W1": "S2", "b1 w2": "S3", "B2-W1": "S9"}]', items,
                            {"S1", "S2", "S3"})
    finally:
        os.environ.pop("NOTE_BRANCHES")
    assert got["A"]["branches"] == {"B1": {"W1": "S2", "W2": "S3"}, "B2": {"W1": "no"}}


# --- code decides -------------------------------------------------------------------------------------------------------

def test_one_branch_met_is_chosen_its_lead_the_line_the_others_subordinate(on, monkeypatch, vlogged):
    state, inp, out = _apply(monkeypatch, [note("rami")])
    assert out["applied"] == ["rami"]
    rec = state[DN.BRANCHES_KEY]
    assert rec["per_note"]["rami"]["chosen"] == "appropriazione" and rec["line_from"] == "rami"
    assert inp["distinction"]["lead"] == ["646 c.p."] and inp["distinction"]["branch_lead"] == ["646 c.p."]
    assert inp["distinction"]["subordinate"] == ["624 c.p.", "640 c.p."]
    line = DN.BRANCH_LINE.format(label="Appropriazione indebita", lead="646 c.p.",
                                 facts="«Il cassiere Gamma teneva le chiavi della cassa del negozio di Delta»")
    assert line == ("Ramo accertato dai fatti: Appropriazione indebita (646 c.p.). Fatti: «Il cassiere Gamma teneva le "
                    "chiavi della cassa del negozio di Delta».")
    assert f"Nota rami\n{line}\nTesto inventato della nota rami." in out["block"]
    assert inp["distinction"]["block"] == out["block"]


def test_the_line_step_offers_the_subordinate_branches_and_never_as_the_line(on, monkeypatch):
    cands = [{"id": "C1", "article": "646 c.p.", "note_lead": True, "note_branch_lead": True},
             {"id": "C2", "article": "624 c.p.", "note_sub": True}, {"id": "C3", "article": "61 c.p."}]
    items = [{"id": "C2", "ruolo": "linea", "perche": "p"}, {"id": "C1", "ruolo": "subordinata", "perche": "q"}]
    got = LS.check_roles(items, cands, [], [], branch_sub=["C2"], branch_lead=["C1"])
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea"), ("C2", "subordinata")]
    items = [{"id": "C2", "ruolo": "linea", "perche": "p"}]
    got = LS.check_roles(items, cands, [], [], branch_sub=["C2"], branch_lead=["C1"])
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea"), ("C2", "subordinata")]


def test_line_candidates_mark_the_chosen_lead_and_offer_the_others_whatever_the_fit(on, monkeypatch):
    import test_v79_19_40_28 as T28
    civ = {"id": "civ", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Civ",
           "groups": [["901 c.c."]], "fetch": ["930 c.c.", "940 c.c."], "facts": ["Alfa ha comprato SI:S1"],
           "branches": [branch("mandato", ["Alfa agiva per Beta SI:S1"], "930 c.c.", "Mandato"),
                        branch("proprio", ["Alfa agiva per sé"], "940 c.c.", "Acquisto in proprio")],
           "text": "Testo inventato."}
    monkeypatch.setattr(DN, "notes", lambda: [civ])
    monkeypatch.setattr(DN, "case_rito", lambda st: "civile")
    inp = T28._case({})
    inp["norms"].append(T28._norm("940 c.c.", fit_no_verified=True))
    state = {"lang": "it", "sentences": [dict(x, source="caso") for x in inp["sentences"]]}
    DN.apply(state, inp)
    assert inp["distinction"]["lead"] == ["930 c.c."] and inp["distinction"]["subordinate"] == ["940 c.c."]
    cands, others = LS.line_candidates(inp)
    lead = next(c for c in cands if c["article"] == "930 c.c.")
    sub = next(c for c in cands if c["article"] == "940 c.c.")
    assert lead["note_lead"] and lead["note_branch_lead"] and not sub.get("note_lead")
    assert sub["note_sub"] and sub["road"] == LS.BRANCH_SUB_ROAD and sub["fit_no"]


def test_a_stated_charge_still_leads_over_a_chosen_branch():
    cands = [{"id": "C1", "article": "646 c.p.", "note_lead": True, "note_branch_lead": True},
             {"id": "C2", "article": "624 c.p.", "note_sub": True}, {"id": "C3", "article": "640 c.p."}]
    items = [{"id": "C1", "ruolo": "linea", "perche": "p"}, {"id": "C3", "ruolo": "subordinata", "perche": "q"}]
    got = LS.check_roles(items, cands, [], [], fixed_id="C3", lead_only=["C1"], refuse_lead_only=True,
                         branch_sub=["C2"], branch_lead=["C1"])
    lines = [r["id"] for r in got["roles"] if r["ruolo"] == "linea"]
    assert lines == ["C3"] and got["charge_forced"] == "C3"      # the charge is the line, the branch lead demoted
    assert got["charge_fixed"]["demoted"][0]["id"] == "C1"
    assert ("C1", "subordinata") in [(r["id"], r["ruolo"]) for r in got["roles"]]
    # the charge itself a subordinate branch's lead: it still leads
    items = [{"id": "C2", "ruolo": "linea", "perche": "p"}]
    got = LS.check_roles(items, cands, [], [], fixed_id="C2", branch_sub=["C2"], branch_lead=["C1"])
    assert [r["id"] for r in got["roles"] if r["ruolo"] == "linea"] == ["C2"]


def test_a_non_offence_branch_lead_is_still_refused_as_the_penal_line():
    cands = [{"id": "C1", "article": "62-bis c.p.", "note_lead": True, "note_branch_lead": True}]
    with pytest.raises(LS.NonOffenceLine):
        LS.check_roles([{"id": "C1", "ruolo": "linea", "perche": "p"}], cands, [], [], refuse_non_offence=True,
                       branch_lead=["C1"])


@pytest.mark.parametrize("met", [[], ["appropriazione", "furto"]])
def test_no_branch_or_two_met_nothing_chosen_today_s_behaviour_logged(on, monkeypatch, vlogged, met):
    n = note("rami")
    for b in n["branches"]:
        b["when"] = [f"Fatto del ramo {b['id']}" + (" SI:S1" if b["id"] in met else "")]
    state, inp, out = _apply(monkeypatch, [n])
    rec = state[DN.BRANCHES_KEY]["per_note"]["rami"]
    assert out["applied"] == ["rami"] and rec["chosen"] is None
    assert rec["why"] == (DN.BRANCH_WHY_NONE if not met else
                          DN.BRANCH_WHY_MANY.format(n=2, ids="«appropriazione», «furto»"))
    assert "lead" not in inp["distinction"] and "subordinate" not in inp["distinction"]
    assert "Ramo accertato" not in out["block"] and out["block"] == DN.block([n])
    DN.log_once(state)
    line = [d for e, d in vlogged if e == DN.BRANCHES_EVENT]
    assert len(line) == 1 and line[0]["line_from"] is None and line[0]["per_note"]["rami"]["chosen"] is None


def test_an_invented_sentence_id_counts_as_no(on, monkeypatch):
    n = note("rami")
    n["branches"][0]["when"] = ["Chi trattiene aveva già il denaro SI:S7"]
    state, inp, _ = _apply(monkeypatch, [n])
    rec = state[DN.BRANCHES_KEY]["per_note"]["rami"]
    assert rec["branches"]["appropriazione"] == {"when": {"W1": "no"}, "met": False} and rec["chosen"] is None
    assert "lead" not in inp["distinction"]


def test_a_branch_needs_every_fact(on, monkeypatch):
    n = note("rami")
    n["branches"][0]["when"] = ["Gamma teneva la cassa SI:S1", "Gamma era stato minacciato"]
    state, _, _ = _apply(monkeypatch, [n])
    assert state[DN.BRANCHES_KEY]["per_note"]["rami"]["branches"]["appropriazione"] == {
        "when": {"W1": "S1", "W2": "no"}, "met": False}


def test_two_notes_with_chosen_branches_the_first_gives_the_line_the_other_subordinate(on, monkeypatch, vlogged):
    second = note("seconda", groups=[["646 c.p.", "640 c.p."]], fetch=["624 c.p."], facts=["Ancora denaro SI:S2"],
                  branches=[branch("inganno", ["Delta fu ingannato SI:S3"], "640 c.p.", "Truffa"),
                            branch("presa", ["Gamma prese il denaro di nascosto"], "624 c.p.", "Furto")])
    state, inp, out = _apply(monkeypatch, [note("rami"), second])
    rec = state[DN.BRANCHES_KEY]
    assert out["applied"] == ["rami", "seconda"] and rec["line_from"] == "rami"
    assert rec["subordinate_from"] == ["seconda"]
    assert inp["distinction"]["lead"] == ["646 c.p."]
    assert set(inp["distinction"]["subordinate"]) == {"624 c.p.", "640 c.p."}
    assert rec["per_note"]["seconda"]["why"] == DN.BRANCH_WHY_SECOND.format(bid="inganno", first="rami")
    assert "Ramo accertato dai fatti: Truffa (640 c.p.)" in out["block"]
    DN.log_once(state)
    DN.log_once(state)
    line = [d for e, d in vlogged if e == DN.BRANCHES_EVENT]
    assert len(line) == 1 and line[0]["line_from"] == "rami" and line[0]["subordinate_from"] == ["seconda"]


def test_a_note_level_lead_of_another_note_still_offered(on, monkeypatch):
    plain = note("piana", lead=["61 c.p."], groups=[["646 c.p."]], fetch=["61 c.p."])
    plain.pop("branches")
    state, inp, _ = _apply(monkeypatch, [note("rami"), plain])
    assert inp["distinction"]["lead"] == ["61 c.p.", "646 c.p."]


def test_a_note_not_applied_has_no_chosen_branch(on, monkeypatch):
    n = note("rami", facts=["Un fatto mai detto"])
    state, inp, out = _apply(monkeypatch, [n])
    rec = state[DN.BRANCHES_KEY]["per_note"]["rami"]
    assert out["applied"] == [] and rec["chosen"] is None and rec["why"].startswith("nota non applicata: ")
    assert rec["branches"]["appropriazione"]["met"] is True


def test_a_failed_call_no_note_applies_no_branch(on, monkeypatch):
    on.fail = True
    state, inp, out = _apply(monkeypatch, [note("rami")])
    assert out["applied"] == [] and state[DN.BRANCHES_KEY]["per_note"]["rami"]["why"] == DN.BRANCH_WHY_FAILED
    assert "lead" not in inp["distinction"]


def test_a_timeout_no_note_applies(on, monkeypatch):
    on.delay = 0.5
    monkeypatch.setenv("NOTE_FACTS_TIMEOUT_S", "0.1")
    state, inp, out = _apply(monkeypatch, [note("rami")])
    assert out["applied"] == [] and state[DN.EACH_RUN]["error"] == DN.EACH_WHY_TIMEOUT


def test_without_note_facts_each_branches_are_not_judged(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    state, inp, out = _apply(monkeypatch, [note("rami")])
    assert out["applied"] == ["rami"]
    assert state[DN.BRANCHES_KEY]["per_note"]["rami"]["why"] == DN.BRANCH_WHY_NOT_JUDGED
    assert "lead" not in inp["distinction"]


def test_a_data_note_with_bad_branches_ignores_them_logged(on, monkeypatch):
    n = note("rami", lead=["646 c.p."])
    state, inp, _ = _apply(monkeypatch, [n])
    assert state[DN.BRANCHES_KEY]["per_note"]["rami"]["why"] == DN.BRANCH_WHY_BAD.format(why=DN.SKIP_BRANCHES_LEAD)
    assert inp["distinction"]["lead"] == ["646 c.p."]            # the note-level lead, as on .52
    assert "Fatti dei rami" not in on.calls[0][0][-1].content


def test_prefetch_reads_every_branch_lead(on, monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [note("rami", fetch=["61 c.p."], groups=[["646 c.p.", "624 c.p.",
                                                                                       "640 c.p."]])])
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    got = DN.prefetch(_state(), ["646 c.p."])
    assert {"61 c.p.", "624 c.p.", "640 c.p."} <= set(got)


# --- the writer and the act -----------------------------------------------------------------------------------------------

VIEW = {"status": "ok", "analysis": {"linea_principale": {"articolo": "61 c.p."}}}


def test_writer_must_use_requires_the_chosen_lead(on, monkeypatch):
    state, _, _ = _apply(monkeypatch, [note("rami")])
    need = MU.required(state, VIEW, ["61 c.p.", "646 c.p.", "624 c.p."])
    assert "646 c.p." in need["articles"] and "646 c.p." in need["from_notes"]
    assert "624 c.p." not in need["articles"]
    monkeypatch.setenv("NOTE_BRANCHES", "false")
    assert DN.branch_leads_chosen(state) == []


def test_the_act_path_receives_the_line_and_the_lead(on, monkeypatch):
    monkeypatch.setenv("NOTES_TO_ACT", "true")
    state, _, out = _apply(monkeypatch, [note("rami")])
    state["posture"] = {"family": "penale"}
    got = AD.notes_for_act(state)
    assert got["lead"] == ["646 c.p."] and "Ramo accertato dai fatti: Appropriazione indebita" in got["block"]
    b = AD.brief(state, {"case": CASE, "verified": None})
    assert "Ramo accertato dai fatti" in b["nota"] and "646 c.p." in b["nota_norme"]
    assert "Ramo accertato dai fatti" in AD.brief_text(b)


# --- switch off: .52's module, from git ------------------------------------------------------------------------------------

def _module_52(tmp_path, name="distinction_notes"):
    src = subprocess.run(["git", "show", f"{REF_52}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_52.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}52_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    if name == "distinction_notes":     # its data files where today's module reads them
        for key in ("FILE", "ACTS_FILE", "REQUIRED_FILE"):
            setattr(mod, key, getattr(DN, key))
    return mod


def _plain(n):
    n = dict(n)
    n.pop("branches", None)
    return n


@pytest.mark.parametrize("with_branches", [True, False])
def test_switch_off_loader_call_and_apply_are_52_s(tmp_path, monkeypatch, with_branches):
    old = _module_52(tmp_path)
    where = tmp_path / "note"
    where.mkdir()
    notes_ = [note("rami"), note("cattiva", lead=["646 c.p."]), note("seconda", facts=["Altro SI:S3"])]
    if not with_branches:
        notes_ = [_plain(n) for n in notes_]
    (where / "a.json").write_text(json.dumps(notes_, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    monkeypatch.setenv("NOTES_DIR_LOAD", "true")
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    monkeypatch.setattr(old, "case_rito", lambda st: "penale")
    monkeypatch.setattr(LS, "line_candidates", lambda inp: ([{"article": "646 c.p.", "grade": 3}], {}))
    results = []
    for mod in (old, DN):
        seen = []
        monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, seen=seen, **k: seen.append((e, d)))
        mod._DIR_MERGED.clear()
        mod._DIR_FILES.clear()
        judge = Judge()
        monkeypatch.setattr(mod, "_facts_call", judge)
        loaded = mod.folder_notes()
        state = _state()
        inp = {"norms": [dict(n) for n in NORMS], "graded": []}
        wanted = mod.prefetch(state, ["646 c.p."])
        out = mod.apply(state, inp)
        mod.log_once(state)
        results.append((loaded, [([m.content for m in c[0]], c[1]) for c in judge.calls], wanted, out, inp,
                        {k: v for k, v in state.items()}, seen))
    assert results[0] == results[1]
    assert results[1][3]["applied"] and results[1][1]


def test_switch_off_check_roles_is_52_s(tmp_path):
    old = _module_52(tmp_path, "line_step")
    cands = [{"id": "C1", "article": "646 c.p.", "note_lead": True}, {"id": "C2", "article": "624 c.p."},
             {"id": "C3", "article": "640 c.p.", "fit_no": True}]
    for items, kw in [([{"id": "C2", "ruolo": "linea", "perche": "p"}, {"id": "C1", "ruolo": "subordinata",
                                                                      "perche": "q"}], {"lead_only": ["C1"]}),
                      ([{"id": "C1", "ruolo": "linea", "perche": "p"}], {"fixed_id": "C2"}),
                      ([{"id": "C2", "ruolo": "linea", "perche": "p"}, {"id": "C3", "ruolo": "subordinata",
                                                                      "perche": "q"}], {})]:
        assert old.check_roles(items, cands, [], [], **kw) == LS.check_roles(items, cands, [], [], **kw)


# --- a full answer: the 79.15.0 penal fixture ------------------------------------------------------------------------------

def _fixture_case(env):
    import test_v79_15_0_fixture_penal as PENAL

    class C:
        pass
    c = C()
    for k in dir(PENAL):
        if not k.startswith("__"):
            setattr(c, k, getattr(PENAL, k))
    c.ENV = {**dict(getattr(PENAL, "ENV", None) or {}), **env}
    return c


FIXTURE_NOTE = {"id": "cassa_rami", "status": "draft", "rito": ["penale"], "min_groups": 1,
                "title": "Denaro trattenuto: quale reato", "groups": [["646 c.p.", "624 c.p."]],
                "fetch": ["62-bis c.p."], "facts": ["Chi ha trattenuto il denaro ne aveva la custodia."],
                "branches": [branch("appropriazione", ["Il denaro era già nella disponibilità di chi lo trattiene."],
                                    "646 c.p.", "Appropriazione indebita"),
                             branch("furto", ["Il denaro è stato preso a chi lo deteneva."], "624 c.p.", "Furto")],
                "text": "Linea principale: appropriazione (art. 646 c.p.). In subordine: furto (art. 624 c.p.)."}


def _branch_yes(messages, max_tokens):
    return json.dumps([{"nota": "A", "F1": "S1", "B1.W1": "S1", "B2.W1": "no"}])


def _run(monkeypatch, tmp_path, env, call, branches=True):
    import _fixture_79_15_0 as H
    where = tmp_path / "note"
    where.mkdir(parents=True, exist_ok=True)
    n = dict(FIXTURE_NOTE) if branches else _plain(FIXTURE_NOTE)
    (where / "a.json").write_text(json.dumps([n], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    DN._DIR_MERGED.clear()
    monkeypatch.setattr(DN, "_facts_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    return H.run(monkeypatch, tmp_path, _fixture_case({"NOTES_DIR_LOAD": "true", **env}))


def _failed(run):
    return [f for f in run["failed"] if not f.startswith(("decompose_fetch:", "general_fetch:"))]


ON = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "NOTE_BRANCHES": "true"}


def test_a_full_answer_chooses_the_branch_logged_once(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, ON, _branch_yes)
    assert run["answer"].strip() and not _failed(run)
    got = run["state"]["distinction_notes"]
    assert got["applied"] == ["cassa_rami"] and got["lead"] == ["646 c.p."]
    assert "Ramo accertato dai fatti: Appropriazione indebita (646 c.p.)" in got["block"]
    line = [d for d, _ in run["by"].get(DN.BRANCHES_EVENT) or []]
    assert len(line) == 1 and line[0]["line_from"] == "cassa_rami"
    assert line[0]["per_note"]["cassa_rami"]["branches"] == {"appropriazione": {"when": {"W1": "S1"}, "met": True},
                                                             "furto": {"when": {"W1": "no"}, "met": False}}
    print("NOTE_BRANCHES_LINE", json.dumps(line[0], ensure_ascii=False))


def test_a_failed_call_the_full_answer_still_completes(monkeypatch, tmp_path):
    def boom(messages, max_tokens):
        raise TimeoutError("lento")
    run = _run(monkeypatch, tmp_path, ON, boom)
    assert run["answer"].strip() and not _failed(run)
    assert run["state"]["distinction_notes"]["applied"] == []
    line = [d for d, _ in run["by"].get(DN.BRANCHES_EVENT) or []]
    assert len(line) == 1 and line[0]["per_note"]["cassa_rami"]["why"] == DN.BRANCH_WHY_FAILED


def test_the_act_path_full_receives_the_chosen_lead(monkeypatch, tmp_path):
    from src.rag import interactive_flow as flow
    monkeypatch.setattr(flow, "request_form", lambda state: flow.FORM_ATTO)
    env = {**ON, "REQUEST_TYPES": "true", "ACT_DRAFTING": "true", "NOTES_TO_ACT": "true"}
    run = _run(monkeypatch, tmp_path, env, _branch_yes)
    out = run["out"]
    assert out["kind"] == "act" and not _failed(run)
    assert "Ramo accertato dai fatti: Appropriazione indebita" in out["brief"]["nota"]
    assert "646 c.p." in AD._given_norms(out["brief"])
    log = [d for d, _ in run["by"].get(AD.NOTES_TO_ACT_EVENT) or []]
    assert len(log) == 1 and log[0]["lead_offered"] == ["646 c.p."]


def test_switch_off_a_full_answer_with_branches_is_the_one_without(monkeypatch, tmp_path):
    env = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true"}
    yes = lambda m, t: json.dumps([{"nota": "A", "F1": "S1"}])         # noqa: E731
    a = _run(monkeypatch, tmp_path / "a", env, yes, branches=True)
    b = _run(monkeypatch, tmp_path / "b", env, yes, branches=False)
    assert a["answer"] == b["answer"] and a["answer"].strip()
    for event in (DN.EVENT, DN.FACTS_EVENT, DN.PREFETCH_EVENT):
        assert [d for d, _ in a["by"].get(event) or []] == [d for d, _ in b["by"].get(event) or []]
    assert not a["by"].get(DN.BRANCHES_EVENT)


# --- smoke_corpus.py notes, docs ---------------------------------------------------------------------------------------------

def test_smoke_notes_prints_the_branch_count_and_absent_branch_leads(folder, monkeypatch, capsys):
    import smoke_corpus
    folder({"a.json": [note("rami")]})
    monkeypatch.setattr(DN, "data_notes", lambda: [])
    code = smoke_corpus.cmd_notes(None, lookup=lambda labels: {x: x != "640 c.p." for x in labels})
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert code == 0 and lines[0]["switches"]["NOTE_BRANCHES"] is False
    assert {"note": "rami", "branches": 3, "branch_lead_not_in_corpus": ["640 c.p."]} in lines


def test_the_flag_row_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `NOTE_BRANCHES` | false |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("BRANCH_LINE", "BRANCH_RULE", "BRANCH_SUB_ROAD", "SKIP_BRANCHES_LEAD", "BRANCH_WHY_ONE"):
        assert name in copy
    assert "NOTE_BRANCHES" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "NOTE_BRANCHES" in (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
