"""79.19.40.51: distinction notes from a folder (NOTES_DIR_LOAD), one fact at a time (NOTE_FACTS_EACH), the notes on the
act path (NOTES_TO_ACT) and in the writer check (WRITER_MUST_USE), Antonelo's template fixes merged. Synthetic notes,
invented facts: no real note, no test case."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.rag import act_drafting as AD
from src.rag import distinction_notes as DN
from src.rag import must_use as MU
from src.rag import verbose_logger

ROOT = Path(__file__).resolve().parent.parent
REF_50 = "09aed3c"          # VERSION 79.19.40.50: the reference the switches-off tests compare with

S1 = "Il cassiere Gamma teneva le chiavi della cassa del negozio di Delta."                 # invented
S2 = "A fine mese Gamma ha trattenuto per sé gli incassi di tre giorni."                      # invented
S3 = "Delta non aveva mai autorizzato Gamma a prelevare denaro."                              # invented
CASE = " ".join((S1, S2, S3))
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((S1, S2, S3), 1)]


def note(nid, **kw):
    """An invented folder note in the format (every required field)."""
    base = {"id": nid, "status": "draft", "rito": ["penale"], "min_groups": 1, "title": f"Nota {nid}",
            "groups": [["646 c.p."]], "fetch": ["61 c.p."], "facts": ["Chi trattiene il denaro lo aveva già."],
            "not_facts": [], "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    return base


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def folder(monkeypatch, tmp_path):
    """NOTES_DIR a new folder under tmp_path, NOTES_DIR_LOAD on; returns a function writing its files."""
    where = tmp_path / "note"
    where.mkdir()
    monkeypatch.setenv("NOTES_DIR", str(where))
    monkeypatch.setenv("NOTES_DIR_LOAD", "true")
    DN._DIR_MERGED.clear()

    def write(files):
        for name, content in files.items():
            (where / name).write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                                      encoding="utf-8")
        return where
    return write


def _skipped_why(got, nid):
    return [x["why"] for x in got["skipped"] if x["id"] == nid]


# --- part 1: loading -----------------------------------------------------------------------------------------------------

def test_switches_default_off_and_the_data_notes_alone():
    assert not DN.dir_load_on() and not DN.each_on() and not AD.notes_to_act_on()
    data = json.loads((ROOT / "data" / "distinction_notes.json").read_text(encoding="utf-8"))
    assert len(DN.notes()) == len(data) == 17 and DN.notes() is DN.data_notes()


def test_with_the_switch_off_the_folder_is_not_read(folder, monkeypatch, vlogged):
    folder({"a.json": [note("nuova")]})
    monkeypatch.setenv("NOTES_DIR_LOAD", "false")
    assert len(DN.notes()) == 17 and "nuova" not in {n["id"] for n in DN.notes()}
    assert not [e for e, _ in vlogged if e == DN.LOADED_EVENT] and DN.source_of("nuova") == DN.SOURCE_DATA


def test_a_folder_note_loads_after_the_data_notes(folder, vlogged):
    folder({"a.json": [note("nuova")]})
    got = DN.notes()
    assert len(got) == 18 and got[-1]["id"] == "nuova" and got[-1]["facts"] == ["Chi trattiene il denaro lo aveva già."]
    assert DN.source_of("nuova") == DN.SOURCE_FOLDER and DN.source_of(got[0]["id"]) == DN.SOURCE_DATA
    log = [d for e, d in vlogged if e == DN.LOADED_EVENT]
    assert log == [{"data": 17, "folder": 1, "replaced": [], "skipped": [], "read": ["a.json"]}]


def test_the_folder_read_once_and_again_when_a_file_changes(folder, vlogged):
    where = folder({"a.json": [note("nuova")]})
    DN.notes()
    DN.notes()
    assert len([e for e, _ in vlogged if e == DN.LOADED_EVENT]) == 1
    time.sleep(0.01)
    (where / "a.json").write_text(json.dumps([note("nuova"), note("altra")]), encoding="utf-8")
    os.utime(where / "a.json", ns=(time.time_ns(), time.time_ns() + 10 ** 6))
    assert [n["id"] for n in DN.notes()][-2:] == ["nuova", "altra"]
    assert len([e for e, _ in vlogged if e == DN.LOADED_EVENT]) == 2


def test_a_same_id_folder_note_replaces_the_data_note_in_its_place_logged(folder, monkeypatch, vlogged):
    data = [{"id": "uno", "status": "draft", "rito": ["civile"], "groups": [["1 c.c."]], "text": "dati"},
            {"id": "due", "status": "draft", "rito": ["civile"], "groups": [["2 c.c."]], "text": "dati"}]
    monkeypatch.setattr(DN, "data_notes", lambda: data)
    folder({"a.json": [note("uno", text="dalla cartella")]})
    got = DN.notes()
    assert [n["id"] for n in got] == ["uno", "due"] and got[0]["text"] == "dalla cartella"
    assert DN.source_of("uno") == DN.SOURCE_FOLDER and DN.source_of("due") == DN.SOURCE_DATA
    log = [d for e, d in vlogged if e == DN.LOADED_EVENT]
    assert log[-1]["replaced"] == ["uno"] and log[-1]["data"] == 2 and log[-1]["folder"] == 1


@pytest.mark.parametrize("field", ["id", "rito", "groups", "facts", "text"])
def test_a_note_lacking_a_field_is_skipped_and_logged(folder, vlogged, field):
    bad = note("manca")
    bad.pop(field)
    folder({"a.json": [bad, note("buona")]})
    got = DN.folder_notes()
    assert [n["id"] for n in got["notes"]][-1] == "buona" and "manca" not in {n["id"] for n in got["notes"]}
    assert [x["why"] for x in got["skipped"]] == [DN.SKIP_MISSING.format(field=field)]
    assert [d for e, d in vlogged if e == DN.LOADED_EVENT][-1]["skipped"][0]["why"] == DN.SKIP_MISSING.format(
        field=field)


@pytest.mark.parametrize("facts", [[], ["a", "b", "c", "d"]])
def test_facts_outside_one_to_three_skipped(folder, facts):
    folder({"a.json": [note("x", facts=facts)]})
    got = DN.folder_notes()
    why = DN.SKIP_MISSING.format(field="facts") if not facts else DN.SKIP_FACTS.format(n=4)
    assert _skipped_why(got, "x") == [why] and got["folder"] == 0


def test_three_facts_load_and_more_than_two_not_facts_skipped(folder):
    folder({"a.json": [note("tre", facts=["a", "b", "c"], not_facts=["n1", "n2"]),
                       note("troppi", not_facts=["n1", "n2", "n3"])]})
    got = DN.folder_notes()
    assert [n["id"] for n in got["notes"]][-1] == "tre"
    assert _skipped_why(got, "troppi") == [DN.SKIP_NOT_FACTS.format(n=3)]


def test_a_lead_outside_groups_and_fetch_skipped(folder):
    folder({"a.json": [note("ok", lead=["61 c.p."]), note("fuori", lead=["640 c.p."])]})
    got = DN.folder_notes()
    assert "ok" in {n["id"] for n in got["notes"]}
    assert _skipped_why(got, "fuori") == [DN.SKIP_LEAD.format(article="640 c.p.")]


def test_a_yields_to_naming_an_unknown_id_skipped_also_in_a_chain(folder, monkeypatch):
    monkeypatch.setattr(DN, "data_notes", lambda: [{"id": "dato", "rito": ["penale"], "groups": [["1 c.p."]],
                                                    "text": "t", "status": "draft"}])
    folder({"a.json": [note("verso_dato", yields_to=["dato"]), note("ignota", yields_to=["nessuna"]),
                       note("catena", yields_to=["ignota"])]})
    got = DN.folder_notes()
    assert [n["id"] for n in got["notes"]] == ["dato", "verso_dato"]
    assert _skipped_why(got, "ignota") == [DN.SKIP_YIELDS.format(ids="nessuna")]
    assert _skipped_why(got, "catena") == [DN.SKIP_YIELDS.format(ids="ignota")]


def test_two_folder_notes_sharing_an_id_both_skipped(folder):
    folder({"a.json": [note("doppia")], "b.json": [note("doppia", text="altro"), note("sola")]})
    got = DN.folder_notes()
    assert "doppia" not in {n["id"] for n in got["notes"]} and "sola" in {n["id"] for n in got["notes"]}
    assert _skipped_why(got, "doppia") == [DN.SKIP_DUPLICATE.format(n=2)] * 2


def test_a_status_other_than_draft_or_approved_skipped(folder):
    folder({"a.json": [note("x", status="bozza"), note("y", status="approved")]})
    got = DN.folder_notes()
    assert _skipped_why(got, "x") == [DN.SKIP_STATUS.format(status="bozza")]
    assert "y" in {n["id"] for n in got["notes"]}


def test_a_broken_file_and_a_non_list_skipped_never_an_error(folder):
    folder({"a.json": "{non è json", "b.json": {"id": "x"}, "c.json": [note("buona"), "testo"]})
    got = DN.folder_notes()
    whys = sorted(x["why"] for x in got["skipped"])
    assert DN.SKIP_FILE.format(error="JSONDecodeError") in whys and DN.SKIP_NOT_LIST in whys
    assert DN.SKIP_NOT_OBJECT in whys and got["folder"] == 1


def test_an_absent_folder_leaves_the_data_notes(monkeypatch, tmp_path):
    monkeypatch.setenv("NOTES_DIR_LOAD", "true")
    monkeypatch.setenv("NOTES_DIR", str(tmp_path / "assente"))
    DN._DIR_MERGED.clear()
    assert len(DN.notes()) == 17 and DN.folder_notes().get("folder_absent")


def test_the_default_folder_is_the_state_folder_s_note(monkeypatch):
    monkeypatch.delenv("NOTES_DIR", raising=False)
    from src import state_paths
    assert DN.notes_dir() == state_paths.path("note")


def test_the_data_notes_keep_their_facts_from_the_required_facts_file():
    facts = json.loads((ROOT / "data" / "distinction_note_facts.json").read_text(encoding="utf-8"))["notes"]
    for n in DN.data_notes():
        got, nots = DN.facts_of(n)
        assert got == [" ".join(x.split()) for x in facts[n["id"]]["facts"]] and nots == []
        assert 1 <= len(got) <= 3


def test_the_data_files_untouched():
    got = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json"], cwd=ROOT)
    assert got.returncode == 0
    assert not list((ROOT / "state").glob("note*")) if (ROOT / "state").exists() else True


# --- part 2: judging and applying ------------------------------------------------------------------------------------

def _row(label, rank):
    n, c = label.split(" ", 1)
    return {"_article": (n, c), "_fused_rank": rank, "s": {"name": n, "plain_text": "t"}, "d": {"name": "C", "id": "d"}}


class Judge:
    """The fact call faked: replies by the facts' words -- a fact containing «SI:Sn» answered Sn, else «no»; every
    call recorded."""

    def __init__(self, delay=0.0, fail=False):
        self.calls, self.delay, self.fail = [], delay, fail

    def __call__(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("chiamata non riuscita")
        import re
        out = []
        for block in messages[-1].content.split("\n\n[")[1:]:
            label = re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)
            obj = {"nota": label}
            for key, text in re.findall(r"^([FN]\d) (.+)$", block, re.MULTILINE):
                m = re.search(r"SI:(S\d+)", text)
                obj[key] = m.group(1) if m else "no"
            out.append(obj)
        return json.dumps(out)


def _state():
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": CASE,
            "rows": [_row("646 c.p.", 9), _row("640 c.p.", 3), _row("61 c.p.", 20), _row("624 c.p.", 40)]}


@pytest.fixture
def each(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    judge = Judge()
    monkeypatch.setattr(DN, "_facts_call", judge)
    return judge


def _match(state, notes_, labels, monkeypatch, limit=DN.MAX_APPLIED):
    monkeypatch.setattr(DN, "notes", lambda: notes_)
    return DN.match(labels, "penale", limit=limit, facts=lambda fit, without=None: DN.facts_each(state, fit, labels),
                    state=state)


def test_all_facts_met_applies(each, monkeypatch):
    n = note("a", facts=["Gamma teneva la cassa SI:S1", "Gamma ha trattenuto gli incassi SI:S2"])
    applied, log = _match(_state(), [n], ["646 c.p."], monkeypatch)
    assert [x["id"] for x in applied] == ["a"] and log["facts"] == {"a": "sì"}


def test_one_fact_no_does_not_apply(each, monkeypatch):
    state = _state()
    n = note("a", facts=["Gamma teneva la cassa SI:S1", "Gamma era stato minacciato"])
    applied, log = _match(state, [n], ["646 c.p."], monkeypatch)
    assert applied == [] and log["why"]["a"] == DN.FACTS_WHY + DN.EACH_WHY_FACT.format(ids="F2")
    assert state[DN.EACH_RUN]["per_note"]["a"]["facts"] == {"F1": "S1", "F2": "no"}


def test_a_not_fact_met_does_not_apply(each, monkeypatch):
    state = _state()
    n = note("a", facts=["Gamma teneva la cassa SI:S1"], not_facts=["Delta aveva autorizzato i prelievi SI:S3"])
    applied, log = _match(state, [n], ["646 c.p."], monkeypatch)
    assert applied == [] and log["why"]["a"] == DN.FACTS_WHY + DN.EACH_WHY_NOT.format(ids="N1 (S3)")


def test_an_invented_sentence_id_counts_as_no(each, monkeypatch):
    state = _state()
    n = note("a", facts=["Gamma teneva la cassa SI:S9"], not_facts=["Una frase inventata SI:S7"])
    applied, _ = _match(state, [n], ["646 c.p."], monkeypatch)
    got = state[DN.EACH_RUN]["per_note"]["a"]
    assert applied == [] and got["facts"] == {"F1": "no"} and got["not_facts"] == {"N1": "no"}


def test_a_system_sentence_is_not_shown_and_counts_as_no(each, monkeypatch):
    state = _state()
    state["sentences"].append({"id": "S4", "text": "Frase del sistema.", "source": "sistema"})
    n = note("a", facts=["Gamma teneva la cassa SI:S4"])
    applied, _ = _match(state, [n], ["646 c.p."], monkeypatch)
    assert applied == [] and "Frase del sistema" not in each.calls[0][0][-1].content


def test_the_call_shows_numbered_sentences_and_facts_only(each, monkeypatch):
    n = note("a", facts=["Primo fatto SI:S1", "Secondo fatto SI:S2"], not_facts=["Fatto contrario"],
             text="TESTO DELLA NOTA", title="TITOLO")
    _match(_state(), [n], ["646 c.p."], monkeypatch)
    system, human = each.calls[0][0][0].content, each.calls[0][0][1].content
    assert system == DN.EACH_SYSTEM["it"]
    assert human == (f"Frasi del caso:\nS1 {S1}\nS2 {S2}\nS3 {S3}\n\nNote da valutare, 1: un oggetto per ciascuna delle "
                     "note A.\n\n[Nota A]\nFatti:\nF1 Primo fatto SI:S1\nF2 Secondo fatto SI:S2\nFatti contrari:\n"
                     "N1 Fatto contrario")
    assert "TESTO DELLA NOTA" not in human and "TITOLO" not in human


def test_the_ranking_and_the_cap_beyond_logged(each, monkeypatch):
    monkeypatch.setenv("NOTES_JUDGE_MAX", "2")
    state = _state()
    one_far = note("uno_lontano", groups=[["624 c.p."]], facts=["f SI:S1"])            # 1 group, rank 40
    two = note("due_gruppi", groups=[["624 c.p."], ["646 c.p."]], facts=["f SI:S1"])    # 2 groups, ranks 40, 9
    one_near = note("uno_vicino", groups=[["640 c.p."]], facts=["f SI:S1"])             # 1 group, rank 3
    labels = ["646 c.p.", "640 c.p.", "624 c.p."]
    applied, log = _match(state, [one_far, two, one_near], labels, monkeypatch, limit=None)
    run = state[DN.EACH_RUN]
    assert run["judged"] == ["due_gruppi", "uno_vicino"] and run["beyond_cap"] == ["uno_lontano"]
    assert log["why"]["uno_lontano"] == DN.FACTS_WHY + DN.EACH_WHY_BEYOND.format(n=2)
    assert {x["id"] for x in applied} == {"due_gruppi", "uno_vicino"}
    human = each.calls[0][0][-1].content
    assert len(each.calls) == 1 and "note A, B." in human
    DN.log_once(state)
    DN.log_once(state)


def test_more_than_four_notes_more_calls_in_parallel(each, monkeypatch):
    each.delay = 0.3
    state = _state()
    notes_ = [note(f"n{i}", facts=["f SI:S1"]) for i in range(6)]
    t0 = time.time()
    applied, _ = _match(state, notes_, ["646 c.p."], monkeypatch, limit=None)
    assert len(each.calls) == 2 and time.time() - t0 < 0.55 and len(applied) == 6
    assert state[DN.EACH_RUN]["calls"] == 2


def test_notes_max_prefers_more_facts_then_the_ranking(each, monkeypatch):
    state = _state()
    a = note("una_fatto", groups=[["646 c.p."], ["640 c.p."]], facts=["f SI:S1"])
    b = note("due_fatti", groups=[["624 c.p."]], facts=["f SI:S1", "g SI:S2"])
    c = note("tre_fatti", groups=[["624 c.p."]], facts=["f SI:S1", "g SI:S2", "h SI:S3"])
    applied, log = _match(state, [a, b, c], ["646 c.p.", "640 c.p.", "624 c.p."], monkeypatch)
    assert [x["id"] for x in applied] == ["tre_fatti", "due_fatti"]
    assert log["why"]["una_fatto"] == "oltre le 2 note per risposta"
    monkeypatch.setenv("NOTES_MAX", "3")
    applied, _ = _match(state, [a, b, c], ["646 c.p.", "640 c.p.", "624 c.p."], monkeypatch)
    assert [x["id"] for x in applied] == ["tre_fatti", "due_fatti", "una_fatto"]


def test_yields_to_still_applies_after_the_facts(each, monkeypatch):
    a = note("cede", facts=["f SI:S1"], yields_to=["vince"])
    b = note("vince", facts=["f SI:S1"])
    applied, log = _match(_state(), [a, b], ["646 c.p."], monkeypatch)
    assert [x["id"] for x in applied] == ["vince"] and log["why"]["cede"] == "cede a «vince»"


def test_a_failed_call_no_note_applies_for_the_answer_logged(each, monkeypatch, vlogged):
    each.fail = True
    state = _state()
    applied, log = _match(state, [note("a", facts=["f SI:S1"])], ["646 c.p."], monkeypatch)
    assert applied == [] and log["why"]["a"] == DN.FACTS_WHY + DN.FACTS_FAILED
    each.fail = False           # a later judging in the same answer: still none
    applied, _ = _match(state, [note("b", facts=["f SI:S1"])], ["646 c.p."], monkeypatch)
    assert applied == [] and len(each.calls) == 1
    DN.log_once(state)
    line = [d for e, d in vlogged if e == DN.FACTS_EVENT]
    assert len(line) == 1 and line[0]["error"].startswith("RuntimeError") and line[0]["per_note"]["a"]["applies"] is False


def test_a_timeout_no_note_applies(each, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_TIMEOUT_S", "0.2")
    each.delay = 1.0
    state = _state()
    t0 = time.time()
    applied, _ = _match(state, [note("a", facts=["f SI:S1"])], ["646 c.p."], monkeypatch)
    assert applied == [] and time.time() - t0 < 0.9 and state[DN.EACH_RUN]["error"] == DN.EACH_WHY_TIMEOUT


def test_judged_once_per_case_the_answers_kept(each, monkeypatch):
    state = _state()
    n = note("a", facts=["f SI:S1"])
    _match(state, [n], ["646 c.p."], monkeypatch)
    DN.begin(state)
    applied, _ = _match(state, [n], ["646 c.p."], monkeypatch)
    assert len(each.calls) == 1 and [x["id"] for x in applied] == ["a"]
    assert state[DN.EACH_RUN]["judged"] == ["a"]


def test_the_log_line_once_per_answer_uncut(each, monkeypatch, vlogged):
    state = _state()
    _match(state, [note("a", facts=["f SI:S1", "g"], not_facts=["n"])], ["646 c.p."], monkeypatch)
    DN.log_once(state)
    DN.log_once(state)
    line = [d for e, d in vlogged if e == DN.FACTS_EVENT]
    assert line == [{"judged": ["a"], "beyond_cap": [], "per_note": {"a": {
        "facts": {"F1": "S1", "F2": "no"}, "not_facts": {"N1": "no"}, "applies": False,
        "why": DN.EACH_WHY_FACT.format(ids="F2")}}, "calls": 1, "seconds": line[0]["seconds"], "error": ""}]
    assert verbose_logger.FULL_EVENT_KEYS[DN.FACTS_EVENT] is None
    assert all(verbose_logger.FULL_EVENT_KEYS[e] is None for e in ("distinction_notes", "notes_loaded",
                                                                     "notes_to_act"))


def test_the_english_instruction_for_an_english_case(each, monkeypatch):
    state = _state()
    state["lang"] = "en"
    _match(state, [note("a", facts=["f SI:S1"])], ["646 c.p."], monkeypatch)
    assert each.calls[0][0][0].content == DN.EACH_SYSTEM["en"] and "[Note A]\nFacts:" in each.calls[0][0][1].content


# --- off means unchanged: .50's module, from git, beside today's -----------------------------------------------------------

def _module_50(tmp_path):
    src = subprocess.run(["git", "show", f"{REF_50}:src/rag/distinction_notes.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    path = tmp_path / "dn50.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("src.rag._dn50_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    return mod


OLD_NOTES = [{"id": "a", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "A", "groups": [["646 c.p."]],
              "fetch": ["61 c.p."], "text": "Testo A."},
             {"id": "b", "status": "draft", "rito": ["penale"], "min_groups": 2, "title": "B",
              "groups": [["646 c.p."], ["640 c.p."]], "fetch": [], "text": "Testo B."},
             {"id": "c", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "C", "groups": [["624 c.p."]],
              "fetch": [], "text": "Testo C."}]


@pytest.mark.parametrize("extra", [{}, {"NOTE_REQUIRED_FACTS": "true"}, {"NOTES_FACTS_FIRST": "true"}])
def test_with_note_facts_each_off_the_fact_call_and_results_are_50_s(monkeypatch, tmp_path, extra):
    old = _module_50(tmp_path)
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    monkeypatch.setenv("NOTES_DIR_LOAD", "false")
    for k, v in extra.items():
        monkeypatch.setenv(k, v)
    facts_file = tmp_path / "facts.json"
    facts_file.write_text(json.dumps({"notes": {"a": {"facts": ["Gamma teneva la cassa."]}}}), encoding="utf-8")
    reply = json.dumps([{"id": "N1", "riguarda": "sì", "frase": "S1", "fatti": {"F1": "S1"}},
                        {"id": "N2", "riguarda": "no", "frase": None}, {"id": "N3", "riguarda": "sì", "frase": "S9"}])
    results = []
    for mod in (old, DN):
        seen = []
        monkeypatch.setattr(mod, "notes", lambda: [dict(n) for n in OLD_NOTES])
        monkeypatch.setattr(mod, "REQUIRED_FILE", str(facts_file))
        monkeypatch.setattr(mod, "_facts_call", lambda m, t, seen=seen: seen.append(
            ([x.content for x in m], t)) or reply)
        state = _state()
        labels = ["646 c.p.", "640 c.p."]
        got = mod.match(labels, "penale", limit=None,
                        facts=lambda fit, without=None, mod=mod, state=state: mod.facts_check(state, fit, without))
        results.append((seen, [n["id"] for n in got[0]], got[1], state.get("distinction_facts")))
    assert results[0] == results[1] and results[0][0]


def test_with_every_new_switch_off_match_and_apply_s_log_are_50_s(monkeypatch, tmp_path):
    old = _module_50(tmp_path)
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    out = []
    for mod in (old, DN):
        monkeypatch.setattr(mod, "notes", lambda: [dict(n) for n in OLD_NOTES])
        out.append(mod.match(["646 c.p.", "640 c.p.", "624 c.p."], "penale", best="640 c.p."))
    assert [[n["id"] for n in a] for a, _ in out] == [["b", "a"]] * 2 and out[0][1] == out[1][1]


# --- part 1 + 2 in apply: the source per applied note ----------------------------------------------------------------------

def test_apply_logs_the_source_per_applied_note_with_the_folder_on(folder, each, monkeypatch, vlogged):
    from src.rag import line_step
    folder({"a.json": [note("dalla_cartella", facts=["f SI:S1"], lead=["646 c.p."])]})
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    monkeypatch.setattr(line_step, "line_candidates", lambda inp: ([{"article": "646 c.p.", "grade": 3}], {}))
    state = _state()
    inp = {"norms": [{"article": "646 c.p."}, {"article": "61 c.p."}], "graded": []}
    out = DN.apply(state, inp)
    assert out["applied"] == ["dalla_cartella"] and out["source"] == {"dalla_cartella": "folder"}
    assert out["lead"] == ["646 c.p."] and inp["distinction"]["lead"] == ["646 c.p."]
    assert [d for e, d in vlogged if e == DN.EVENT][0]["source"] == {"dalla_cartella": "folder"}


# --- part 3: the writer check ---------------------------------------------------------------------------------------------

VIEW = {"status": "ok", "analysis": {"linea_principale": {"articolo": "902 c.c."}}}
TEXTS = [{"label": "901 c.c.", "text": "Testo inventato del 901."}, {"label": "902 c.c.", "text": "Testo del 902."},
         {"label": "903 c.c.", "text": "Testo inventato del 903."}]
GIVEN = [t["label"] for t in TEXTS]
BODY = ("## 1. Linea principale\n\nAlfa può chiedere la restituzione: la regola dell'art. 902 c.c. vale perché Beta "
        "ha venduto le merci.\n\n## 2. Rischi\n\nBeta può opporre la vendita al terzo.")


def _applied_state(monkeypatch, text="Testo.", lead=("901 c.c.",)):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    n = {"id": "civ", "status": "draft", "rito": ["civile"], "groups": [["901 c.c."], ["903 c.c."]],
         "fetch": ["903 c.c."], "lead": list(lead), "text": text}
    monkeypatch.setattr(DN, "notes", lambda: [n])
    return {"lang": "it", "distinction_notes": {"applied": ["civ"], "lead": list(lead), "writer": ["903 c.c."]}}


def test_the_required_set_gains_the_note_lead_and_its_main_line_articles(monkeypatch):
    state = _applied_state(monkeypatch, text="Linea principale: restituzione (art. 903 c.c.). Linea subordinata: "
                                             "art. 902 c.c.")
    need = MU.required(state, VIEW, GIVEN)
    assert need["articles"] == ["902 c.c.", "901 c.c.", "903 c.c."] and need["from_notes"] == ["901 c.c.", "903 c.c."]


def test_with_the_notes_off_the_required_set_is_50_s(monkeypatch):
    state = _applied_state(monkeypatch)
    monkeypatch.setenv("DISTINCTION_NOTES", "off")
    assert MU.required(state, VIEW, GIVEN) == {"articles": ["902 c.c."], "pairs": [], "not_given": []}


def test_a_missing_note_lead_triggers_the_one_rewrite(monkeypatch, vlogged):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    state = _applied_state(monkeypatch)
    asked = []
    new = ("## 1. Linea principale\n\nAlfa può chiedere la restituzione ai sensi dell'art. 901 c.c., e la regola "
           "dell'art. 902 c.c. vale perché Beta ha venduto le merci.")
    out = MU.apply(state, VIEW, BODY, GIVEN, TEXTS, CASE, call=lambda m, t: asked.append(m) or new, limit=100)
    assert len(asked) == 1 and "- art. 901 c.c.: Testo inventato del 901." in asked[0][-1].content
    assert out.startswith(new)
    log = [d for e, d in vlogged if e == MU.EVENT]
    assert log[0]["missing_before"] == ["901 c.c."] and log[0]["from_notes"] == ["901 c.c."]
    assert log[0]["kept"] == "rewrite"


def test_main_line_reads_to_the_subordinate_marker():
    n = {"groups": [["628 c.p."], ["624 c.p."]], "fetch": ["56 c.p."], "lead": [],
         "text": "Fatto decisivo: la violenza.\nLinea principale: tentata rapina impropria (artt. 56 e 628 c.p.). "
                 "Linea subordinata della difesa: tentato furto (art. 624 c.p.)."}
    assert DN.main_line_articles(n) == ["628 c.p.", "56 c.p."]
    assert DN.text_numbers(n["text"]) == ["56", "628", "624"]


# --- part 3: the act path ------------------------------------------------------------------------------------------------

def _act_state(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    block = DN.block([{"title": "Nota inventata", "text": "Se Gamma aveva già il denaro, la linea è l'art. 646 c.p."}])
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "posture": {"family": "penale"},
            "distinction_notes": {"applied": ["inv"], "block": block, "writer": ["61 c.p."], "lead": ["646 c.p."],
                                  "candidates": ["61 c.p."]}}


def test_the_act_brief_without_notes_to_act_carries_no_note(monkeypatch, vlogged):
    state = _act_state(monkeypatch)
    b = AD.brief(state, {"case": CASE, "verified": None})
    assert "nota" not in b and "61 c.p." not in AD._given_norms(b) and DN.HEADING not in AD.brief_text(b)
    AD.notes_log(state, b)
    assert [d for e, d in vlogged if e == AD.NOTES_TO_ACT_EVENT] == [
        {"on": False, "applied": ["inv"], "block_given": False, "fetch_given": [], "lead_offered": ["646 c.p."]}]


def test_notes_to_act_the_brief_the_writer_and_the_citable_norms(monkeypatch, vlogged):
    monkeypatch.setenv("NOTES_TO_ACT", "true")
    state = _act_state(monkeypatch)
    b = AD.brief(state, {"case": CASE, "verified": None})
    assert b["nota"] == state["distinction_notes"]["block"] and b["nota_norme"] == ["61 c.p.", "646 c.p."]
    assert {"61 c.p.", "646 c.p."} <= set(AD._given_norms(b))
    text = AD.brief_text(b)
    assert DN.HEADING in text and AD.NOTE_NORMS_LINE.format(norme="61 c.p., 646 c.p.") in text
    assert DN.HEADING in AD.brief_text(b, ["linea", "motivi"]) and DN.HEADING not in AD.brief_text(b, ["parti"])
    asked = []

    def call(messages, max_tokens):
        asked.append(messages)
        return "## Motivi\n\nSecondo l'orientamento indicato, la condotta rientra nell'art. 646 c.p. e nell'art. 61 c.p."
    got = AD.write_act(b, "Atto di prova", call=call, material={"case": CASE})
    assert DN.HEADING in asked[0][-1].content
    assert "orientamento" not in got["text"] and "646 c.p." in got["text"] and "61 c.p." in got["text"]
    assert got["checks"]["note_refs_removed"]
    AD.notes_log(state, b)
    assert [d for e, d in vlogged if e == AD.NOTES_TO_ACT_EVENT][-1] == {
        "on": True, "applied": ["inv"], "block_given": True, "fetch_given": ["61 c.p."], "lead_offered": ["646 c.p."]}


def test_notes_to_act_with_no_note_applied_changes_nothing(monkeypatch):
    monkeypatch.setenv("NOTES_TO_ACT", "true")
    state = _act_state(monkeypatch)
    state["distinction_notes"] = {"applied": [], "block": ""}
    b = AD.brief(state, {"case": CASE, "verified": None})
    assert "nota" not in b


# --- the act path end to end: the 79.15.0 penal fixture, routed as an act ---------------------------------------------------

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


def _fixture_notes(folder):
    folder({"a.json": [note("appropriazione_cassa", groups=[["646 c.p."]], fetch=["62-bis c.p."],
                            lead=["646 c.p."], facts=["Chi ha trattenuto il denaro ne aveva la custodia."],
                            text="Linea principale: appropriazione (art. 646 c.p.).")]})


def _run(monkeypatch, tmp_path, env, call):
    import _fixture_79_15_0 as H
    monkeypatch.setattr(DN, "_facts_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    return H.run(monkeypatch, tmp_path, _fixture_case(env))


def _notes_failed(run):
    """The isolated steps that failed, the fixture's own graph reads aside (decompose_fetch, general_fetch: no graph
    in the fixture, with or without notes)."""
    return [f for f in run["failed"] if not f.startswith(("decompose_fetch:", "general_fetch:"))]


def _yes(messages, max_tokens):
    return json.dumps([{"nota": "A", "F1": "S1"}])


def test_a_failed_fact_call_the_answer_still_completes(folder, monkeypatch, tmp_path):
    _fixture_notes(folder)

    def boom(messages, max_tokens):
        raise TimeoutError("lento")
    run = _run(monkeypatch, tmp_path, {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true"}, boom)
    assert run["answer"].strip() and not _notes_failed(run)
    assert run["state"]["distinction_notes"]["applied"] == []
    line = [d for d, _ in run["by"].get(DN.FACTS_EVENT) or []]
    assert len(line) == 1 and line[0]["error"].startswith("TimeoutError") and line[0]["judged"] == [
        "appropriazione_cassa"]


def test_a_note_applies_in_a_full_answer_logged_once(folder, monkeypatch, tmp_path):
    _fixture_notes(folder)
    run = _run(monkeypatch, tmp_path, {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true"}, _yes)
    got = run["state"]["distinction_notes"]
    assert got["applied"] == ["appropriazione_cassa"] and got["source"] == {"appropriazione_cassa": "folder"}
    line = [d for d, _ in run["by"].get(DN.FACTS_EVENT) or []]
    assert len(line) == 1 and line[0]["per_note"]["appropriazione_cassa"]["applies"] is True
    assert len(run["by"].get(DN.EVENT) or []) == 1


@pytest.mark.parametrize("to_act", [False, True])
def test_the_act_path_gets_the_notes_at_the_line_step_and_with_notes_to_act_in_the_act(folder, monkeypatch, tmp_path,
                                                                                       to_act):
    from src.rag import interactive_flow as flow
    _fixture_notes(folder)
    monkeypatch.setattr(flow, "request_form", lambda state: flow.FORM_ATTO)
    env = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "REQUEST_TYPES": "true", "ACT_DRAFTING": "true",
           "NOTES_TO_ACT": "true" if to_act else "false"}
    run = _run(monkeypatch, tmp_path, env, _yes)
    out = run["out"]
    assert out["kind"] == "act" and not _notes_failed(run)
    got = run["state"]["distinction_notes"]
    assert got["applied"] == ["appropriazione_cassa"] and got["lead"] == ["646 c.p."]     # offered at the line step
    log = [d for d, _ in run["by"].get(AD.NOTES_TO_ACT_EVENT) or []]
    assert len(log) == 1 and log[0]["lead_offered"] == ["646 c.p."] and log[0]["on"] is to_act
    if to_act:
        assert out["brief"]["nota"] == got["block"] and log[0]["fetch_given"] == ["62-bis c.p."]
        assert {"62-bis c.p.", "646 c.p."} <= set(AD._given_norms(out["brief"]))
        assert DN.HEADING in AD.brief_text(out["brief"])
    else:
        assert "nota" not in out["brief"] and log[0]["fetch_given"] == []
    assert len([d for d, _ in run["by"].get(DN.FACTS_EVENT) or []]) == 1


# --- smoke_corpus.py notes ---------------------------------------------------------------------------------------------------

def test_smoke_notes_prints_by_rito_skipped_absent_and_stray_numbers(folder, monkeypatch, capsys):
    import smoke_corpus
    folder({"a.json": [note("nuova", text="Linea principale: art. 646 c.p.; vedi art. 999 c.p."),
                       note("rotta", facts=[])]})
    monkeypatch.setattr(DN, "data_notes", lambda: [])
    code = smoke_corpus.cmd_notes(None, lookup=lambda labels: {x: x != "61 c.p." for x in labels})
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert code == 0 and lines[0]["folder_notes"] == 1 and lines[0]["skipped"] == 1
    assert {"rito": "penale", "notes": 1, "ids": ["nuova"]} in lines
    assert {"skipped": {"id": "rotta", "file": "a.json", "index": 1, "why": DN.SKIP_MISSING.format(field="facts")}} in lines
    assert {"note": "nuova", "source": "folder", "not_in_corpus": ["61 c.p."], "text_numbers_not_in_note": ["999"]} in lines
    assert lines[-1] == {"summary": "notes", "loaded": 1, "skipped": 1, "articles": 2, "not_in_corpus": 1,
                         "text_numbers_not_in_note": 1}


def test_smoke_notes_in_the_parser():
    import smoke_corpus
    assert "notes [--env F]" in smoke_corpus.__doc__


# --- part 4: the merge ---------------------------------------------------------------------------------------------------------

def test_the_merge_keeps_both_sides_of_generate_download():
    api = (ROOT / "src" / "chatbot" / "api.py").read_text(encoding="utf-8")
    assert "if not is_comparison_request and not _act_pend and not _file_request(request):" in api
    assert "def _file_request(" in api and "_act_pending(chatbot.get_session(" in api


def test_template_asked_act_keeps_the_branch_s_default(monkeypatch):
    from src.rag import document_generation
    assert document_generation.ASKED_ACT is True
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `TEMPLATE_ASKED_ACT` | true |" in flags


def test_both_branches_template_tests_are_in_the_suite():
    assert (ROOT / "tests" / "test_template_asked_act.py").exists()
    assert (ROOT / "tests" / "test_v79_19_40_33_templates.py").exists()
    assert "NOTE_REQUIRED_FACTS" in (ROOT / "tests" / "test_v79_19_40_35_1.py").read_text(encoding="utf-8")


# --- docs ---------------------------------------------------------------------------------------------------------------------

def test_the_flag_and_setting_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("NOTES_DIR_LOAD", "NOTE_FACTS_EACH", "NOTES_TO_ACT"):
        assert f"| `{name}` | false |" in flags
    for name in ("NOTES_DIR", "NOTES_JUDGE_MAX", "NOTE_FACTS_TIMEOUT_S", "NOTES_MAX"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "EACH_SYSTEM" in copy and "NOTE_NORMS_LINE" in copy and "MAIN_LINE_RE" in copy
