"""79.19.40.23: the distinction notes (DISTINCTION_NOTES off | approved | all) -- the mechanism only. Synthetic notes and
invented article numbers throughout (the notes' content is the lawyer's: data/distinction_notes.json is checked only as
saved, unchanged); no model, no graph."""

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

from src.rag import article_trace as T  # noqa: E402
from src.rag import claims_first  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402

NOTES = [
    {"id": "alfa", "status": "draft", "rito": ["civile"], "min_groups": 2, "title": "Alfa o Beta",
     "groups": [["901 c.c.", "902 c.c."], ["911 c.c."], ["921 c.c."]], "fetch": ["911 c.c.", "930 c.c.", "931 c.c."],
     "text": "Testo inventato della nota alfa; richiama l'art. 990 c.c."},
    {"id": "beta", "status": "approved", "rito": ["civile"], "min_groups": 1, "title": "Gamma",
     "groups": [["901 c.c."]], "fetch": ["940 c.c."], "text": "Testo inventato della nota beta."},
    {"id": "gamma", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "Delta",
     "groups": [["901 c.c."]], "fetch": ["950 c.p."], "text": "Testo inventato della nota gamma."},
    {"id": "delta", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Epsilon",
     "groups": [["902 c.c."]], "fetch": [], "text": "Testo inventato della nota delta."},
    {"id": "eps", "status": "draft", "rito": ["amministrativo"], "min_groups": 1, "title": "Zeta",
     "groups": [["21-nonies L. 99/1999"]], "fetch": [], "text": "Testo inventato."},
]


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    return NOTES


# --- a. the switch ---------------------------------------------------------------------------------------------------------

def test_the_switch_reads_off_approved_all(monkeypatch):
    assert DN.mode() == "off" and DN.NOTES_FLAG == "DISTINCTION_NOTES"
    for raw, got in (("approved", "approved"), ("true", "approved"), ("ON", "approved"), ("all", "all"),
                     ("off", "off"), ("false", "off"), ("tutte", "off")):
        monkeypatch.setenv("DISTINCTION_NOTES", raw)
        assert DN.mode() == got
    flags = (ROOT / "docs/FLAGS.md").read_text(encoding="utf-8")
    assert "`DISTINCTION_NOTES`" in flags


# --- b. when a note applies --------------------------------------------------------------------------------------------------

def test_approved_takes_the_approved_notes_only(notes):
    applied, log = DN.match(["901 c.c.", "911 c.c."], "civile", which="approved")
    assert [n["id"] for n in applied] == ["beta"]
    assert log["why"]["alfa"].startswith("stato «draft»")


def test_all_takes_the_drafts_at_most_two_most_groups_first(notes):
    applied, log = DN.match(["901 c.c.", "911 c.c.", "902 c.c."], "civile", which="all")
    assert [n["id"] for n in applied] == ["alfa", "beta"]           # alfa 2 groups; beta and delta 1 -- file order
    assert log["why"]["delta"] == "oltre le 2 note per risposta"
    assert log["why"]["gamma"].startswith("rito del caso «civile»") and log["groups"]["alfa"] == 2


def test_min_groups_and_rito(notes):
    applied, log = DN.match(["901 c.c."], "civile", which="all")
    assert "alfa" not in [n["id"] for n in applied] and log["why"]["alfa"] == "1 gruppi di 2"
    applied, _ = DN.match(["901 c.c."], "penale_gdp", which="all")
    assert [n["id"] for n in applied] == ["gamma"]                  # a GdP penal case is «penale»
    applied, _ = DN.match(["21-nonies l. 99/1999"], "amministrativo", which="all")
    assert [n["id"] for n in applied] == ["eps"]                    # the labels compared normalised


# --- c, d. the line step ---------------------------------------------------------------------------------------------------

def _norm(article, fit="", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _inp(norms, grades):
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": [{"id": "S1", "text": "Alfa ha comprato un bene per conto di Beta."}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _case():
    norms = [_norm("901 c.c.", fit="si"), _norm("921 c.c."), _norm("911 c.c."), _norm("930 c.c.", fit_no_verified=True)]
    return _inp(norms, {"901 c.c.": 3, "921 c.c.": 2})


def test_apply_reads_the_candidates_and_the_graded_records(notes, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    state, inp = {}, _case()
    out = DN.apply(state, inp)
    assert out["applied"] == ["alfa", "beta"]           # 901 (candidate) + 921 (graded 2): alfa's two groups
    assert out["candidates"] == ["911 c.c."]            # a record the fit did not refuse
    assert out["not_candidates"]["930 c.c."] == "giudizio «no» verificato"
    assert out["not_candidates"]["931 c.c."].startswith("non è un record")
    assert out["writer"] == ["911 c.c.", "930 c.c.", "931 c.c.", "940 c.c."]
    assert inp["distinction"]["articles"] == ["911 c.c."] and state["distinction_notes"] is out
    assert out["block"].startswith(f"{DN.HEADING}:\n{DN.RULE}")


def test_the_note_s_record_is_a_candidate_and_the_block_comes_before_the_candidates(notes, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    inp = _case()
    DN.apply({}, inp)
    cands, _ = L.line_candidates(inp)
    road = {c["article"]: c["road"] for c in cands}
    assert road["911 c.c."] == "nota di distinzione" and "930 c.c." not in road
    text = L.human_text(inp, cands, [])
    assert text.index(DN.HEADING) < text.index("ARTICOLI CANDIDATI")
    result = L.analyse(inp, call=lambda m, k: '[{"id": "C1", "ruolo": "linea", "perché": "x"}]')
    assert result["line_step"]["distinction_notes"] == ["alfa", "beta"]


def test_the_quiet_read_logs_nothing(monkeypatch):
    got = []
    monkeypatch.setattr(L._A(), "_log", lambda e, d: got.append(e))
    with L.quiet():
        L.line_candidates(_case())
    assert got == []
    L.line_candidates(_case())
    assert got


def test_off_changes_nothing(notes):
    state, inp = {"distinction_notes": {"old": 1}}, _case()
    assert DN.apply(state, inp) is None and "distinction_notes" not in state and "distinction" not in inp
    assert DN.prefetch({"records": {"901 c.c.": {"grade": 3}}}, ["921 c.c."]) == []
    assert DN.given_note({"distinction_notes": {"block": "x"}}) == "" and DN.writer_labels(
        {"distinction_notes": {"writer": ["1 c.c."]}}) == []


def test_prefetch_takes_every_matching_note_s_fetch_for_the_decomposition(notes, monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    state = {"records": {"901 c.c.": {"grade": 1}, "903 c.c.": {"grade": 3, "dropped": True}}}
    got = DN.prefetch(state, ["911 c.c."])
    assert got == ["911 c.c.", "930 c.c.", "931 c.c.", "940 c.c."]     # alfa (901 + 911 wanted), beta
    assert state["distinction_prefetch"]["notes"] == ["alfa", "beta"]          # a grade-1 record counts here
    src = inspect.getsource(flow.decompose_records)
    assert 'distinction_notes.prefetch(state, list(wanted))' in src
    assert src.index("distinction_notes.prefetch") < src.index("missing = [k for k in")      # read with the others
    assert src.index("distinction_notes.prefetch") < src.index("fit(list(wanted), have)")    # judged by the fit


def test_the_flow_applies_the_notes_before_the_line_steps():
    src = inspect.getsource(flow.analysis_step_run)
    at = src.index("distinction_notes.apply(state, inp)")
    assert src.index('inp["frame_matters"] = matters') < at < src.index("analysis_step.civil_input(")
    assert 'civ_inp["distinction"] = dict(inp["distinction"])' in src


# --- c, d, e. the writer ---------------------------------------------------------------------------------------------------

def _writer_state():
    return {"records": {"901 c.c.": {"grade": 3}, "911 c.c.": {}},
            "distinction_notes": {"applied": ["alfa"], "writer": ["911 c.c.", "931 c.c.", "901 c.c."],
                                  "block": DN.block([NOTES[0]])}}


def test_the_writer_is_given_the_note_s_articles_and_the_block_before_the_material(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setattr(ow, "reserve_rows", lambda state: [])
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[1].content
        return ("La regola dell'art. 990 c.c. decide il caso. Il bene va ritrasferito (art. 911 c.c.). "
                "Il contratto vale (art. 901 c.c.).")
    rows = [{"_article": ("901", "c.c."), "s": {"plain_text": "Testo inventato del 901."}},
            {"_article": ("911", "c.c."), "s": {"plain_text": "Testo inventato del 911."}}]
    out = ow.write(_writer_state(), None, rows, "Caso inventato.", "", call=call, fetch=lambda keys: [])
    human = seen["human"]
    assert human.index(DN.HEADING) < human.index(ow.ARTICLES_HEADING)
    assert out["material"]["distinction_note"] == ["911 c.c.", "931 c.c."]       # 901 already graded 3
    assert out["distinction_notes"] == {"given": ["911 c.c."], "not_loaded": ["931 c.c."], "shown": True}
    assert "911 c.c." in out["articles"] and "931 c.c." not in out["articles"]
    # the note is no source: the article only the note names is removed from the prose
    assert "990" not in out["text"] and "911" in out["text"]
    assert "per distinguere gli istituti" in human


def test_status_and_tier():
    given = {"distinction_note": ["911 c.c."]}
    assert ow.status_line("911 c.c.", given, None, {}) == ow.DISTINCTION_STATUS
    assert ow.tier_of("911 c.c.", given) == ow.TIER_POSSIBLE


def test_with_the_switch_off_the_writer_sees_nothing_of_it(monkeypatch):
    monkeypatch.setattr(ow, "reserve_rows", lambda state: [])
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[1].content
        return "Il contratto vale (art. 901 c.c.)."
    rows = [{"_article": ("901", "c.c."), "s": {"plain_text": "Testo inventato del 901."}}]
    out = ow.write(_writer_state(), None, rows, "Caso inventato.", "", call=call, fetch=lambda keys: [])
    assert DN.HEADING not in seen["human"] and "distinction_note" not in out["material"]
    assert "distinction_notes" not in out


def test_the_claims_call_shows_it_before_the_articles():
    srcs = [{"kind": "A", "id": "A1", "label": "901 c.c.", "text": "Testo inventato."}]
    human = claims_first.claims_messages("Caso.", "", srcs, note="NOTA")[1].content
    assert human.index("NOTA") < human.index("TESTI DEGLI ARTICOLI")
    assert "NOTA" not in claims_first.claims_messages("Caso.", "", srcs)[1].content


# --- e. the trace ----------------------------------------------------------------------------------------------------------

def test_the_trace_and_line_show_applied_skipped_and_why():
    state = {"distinction_notes": {"applied": ["alfa"], "skipped": ["gamma"], "why": {"gamma": "rito"},
                                   "rito": "civile", "candidates": ["911 c.c."],
                                   "not_candidates": {"931 c.c.": "non è un record"}, "block": "TESTO"},
             "opinion_writer": {"distinction_notes": {"given": ["911 c.c."], "not_loaded": ["931 c.c."]}}}
    got = T.distinction_of(state)
    assert "block" not in got and got["material"]["not_loaded"] == ["931 c.c."]
    lines = T.line_step_lines({"distinction_notes": got})
    assert lines[0] == "  note di distinzione (rito civile): applicate alfa"
    assert "    non applicata: gamma -- rito" in lines and "    non caricato, saltato: art. 931 c.c." in lines
    assert T.distinction_of({}) == {}


# --- 2. the file, as given -------------------------------------------------------------------------------------------------

def test_the_notes_file_is_saved_as_given():
    raw = (ROOT / "data/distinction_notes.json").read_bytes()
    # 79.19.40.27: the short notes (17, draft); the lawyer's full texts kept in docs/lawyer only
    assert hashlib.sha256(raw).hexdigest() == "5e2254e2cd679fdb854144aaebaff702a72c8c3ab7d02e5de207cc37adcb6866"
    notes = json.loads(raw)
    assert [n["status"] for n in notes] == ["draft"] * 17
    assert DN.notes()[0]["id"] == "interposizione_acquisto"
