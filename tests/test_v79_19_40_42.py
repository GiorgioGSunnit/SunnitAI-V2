"""79.19.40.42 -- two repairs that remove a dependence on chance, and three small ones. Part 1 (FRAME_BY_NUMBERS): every
article of a verified charge is fetched and enters the pool, the records and the one list the line step's fixed charge,
the exposure, the block and the writer read -- never graded, never judged. Part 2 (PROCEDURAL_SEARCH, WRITER_APPROVED):
each event's first search result is delivered whatever its grade. 3b: a special law's article named with its own law,
its procedibilità by the general rule. 3c: an opinion's empty heading removed. Synthetic fixtures only: invented
names (Alfa, Beta, Caio), invented facts, no real matter, no model, no graph.
"""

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

import test_v79_19_36 as T36  # noqa: E402
import test_v79_19_36_1 as T361  # noqa: E402
from src.rag import act_drafting as AD  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import procedural_facts as PF  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(flow, "_log", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _events(logged, name):
    return [d for e, d in logged if e == name]


# --- Part 1: a verified charge is fetched and is the line -----------------------------------------------------------------

LAW = "d.lgs. 14/2019"
A322, A323 = f"322 {LAW}", f"323 {LAW}"


def _row(number, text):
    return {"_article": (number, LAW), "s": {"name": f"Art. {number}", "titolo_articolo": f"Rubrica {number}",
                                             "plain_text": text}, "d": {"name": "Decreto di prova"}}


ROW_322 = _row("322", "È punito con la reclusione da tre a dieci anni l'imprenditore che ha distratto i beni.")
ROW_323 = _row("323", "È punito con la reclusione da sei mesi a due anni l'imprenditore che ha aggravato il dissesto.")
# 79.19.40.44 (part 1): the store keys a special law's rows by its document's name, never by the law as written -- the
# fetch reads «323» of that document (the alias data/special_laws.json gives «d.lgs. 14/2019»)
DOC = "Codice della crisi d'impresa e dell'insolvenza 2026"
STORE_323 = f"323 {DOC}"
ROW_323_STORE = {**ROW_323, "_article": ("323", DOC), "d": {"id": "d1", "name": DOC}}
DOCS = lambda: [{"id": "d1", "name": DOC}]          # noqa: E731


@pytest.fixture
def frame_on(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}})
    monkeypatch.setattr(CF, "charges", lambda holder: [A322, A323])


def _state():
    return {"rows": [flow._compact_row(ROW_322)], "records": {A322: {"article": A322, "grade": 2, "dropped": None}},
            "retrieved": [A322], "posture": {"rito": "penale", "role": "imputato"}}


def test_part1_a_charge_search_missed_is_fetched_into_the_pool(frame_on, logged):
    asked = []
    state = _state()
    got = flow.charge_fetch(state, fetch=lambda refs: asked.append(list(refs)) or [ROW_323_STORE], documents=DOCS)
    assert asked == [[flow._key(("323", DOC))]]                 # only the one search did not return, by its store name
    assert (got["charge"], got["charged"], got["fetched"], got["missing"]) == \
        ([A322, STORE_323], [A322, STORE_323], [STORE_323], [])
    assert {flow._key(r["_article"]) for r in flow._restored_rows(state["rows"])} == \
        {flow._key(ROW_322["_article"]), flow._key(ROW_323_STORE["_article"])}
    rec = state["records"][STORE_323]
    assert rec["charged_by_frame"] and rec["grade"] == 3 and rec["kept"] == [flow.CHARGE_RECORD_KEPT]
    assert state["records"][A322]["charged_by_frame"] and state["records"][A322]["grade"] == 2   # kept as it was
    assert state["retrieved"] == [A322, STORE_323] and flow.frame_charged(state) == [A322, STORE_323]
    fates = FF.fates(state)
    assert fates[STORE_323] == {"step": flow.CHARGE_FATE_STEP, "why": flow.CHARGE_FATE_WHY}
    assert _events(logged, flow.CHARGE_FETCH_EVENT) == [got] and state["charge_aliases"][A323] == STORE_323


def test_part1_an_article_the_corpus_lacks_is_logged_and_named_in_the_block(frame_on, logged):
    state = _state()
    got = flow.charge_fetch(state, fetch=lambda refs: [], documents=lambda: [{"id": "d9", "name": "Codice Penale"}])
    assert got["charged"] == [A322] and got["missing"] == [{"article": A323, "why": "non presente nel corpus",
                                                            "kind": "not_in_corpus", "document": DOC}]
    title, line = RC.charge_missing_block({"charge_missing": [A323]})
    assert title == RC.CHARGE_MISSING_TITLE and f"art. {A323}" in line and "questo articolo" in line


def test_part1_off_nothing_is_fetched(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.delenv("FRAME_BY_NUMBERS", raising=False)
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}})
    state = _state()
    assert flow.charge_fetch(state, fetch=lambda refs: pytest.fail("no fetch")) == {}
    assert flow.frame_charged(state) == [] and A323 not in state["records"]


def test_part1_the_fit_never_judges_a_verified_charge(frame_on, monkeypatch):
    from src.rag import applicability
    state = _state()
    flow.charge_fetch(state, fetch=lambda refs: [ROW_323])
    state["records"]["640 c.p."] = {"article": "640 c.p.", "grade": 3, "dropped": None}
    seen = []
    monkeypatch.setattr(applicability, "judge", lambda norms, *a, **k: seen.append([n["article"] for n in norms])
                        or {"judgments": [], "verdicts": {}})
    monkeypatch.setattr(applicability, "effects", lambda result, protected: {"removed": [], "counters": {}})
    monkeypatch.setattr(flow, "opinion_flag", lambda: False)
    try:
        flow.applicability_fit(state, {"rito": "penale"}, flow._restored_rows(state["rows"]), set())
    except Exception:           # noqa: BLE001 -- only what the judgment was given matters here
        pass
    assert seen and seen[0] == ["640 c.p."]
    assert flow.frame_charged_keys(state) == {flow._key(flow._parse_label(A322)), flow._key(flow._parse_label(A323))}


def test_part1_the_exposure_reads_the_charge_and_no_lead_is_not_asked(frame_on):
    state = _state()
    flow.charge_fetch(state, fetch=lambda refs: [ROW_323_STORE], documents=DOCS)
    src = flow.exposure_sources(state, {"analysis": {}}, {"rito": "penale"})
    assert src[flow.EXPOSURE_STATED][:2] == [A322, STORE_323]
    malformed = {"analysis": {"linea_principale": {}}, "status": "malformed"}
    state["analysis_step"] = {"status": "malformed"}
    assert flow.lead_unsettled(state, malformed, {"rito": "penale"}) == ""
    assert RC.hypothesis_block({"hypothesis_lead": {"article": A322, "source": "lead"}, "frame_charged": [A322]}) is None


def test_part1_the_writer_s_block_reads_the_same_list(frame_on, monkeypatch):
    state = _state()
    flow.charge_fetch(state, fetch=lambda refs: [ROW_323])
    monkeypatch.setattr(CF, "charges", lambda holder: [])
    assert O.charged_labels(state)[:2] == [A322, A323]


def test_part1_the_block_is_computed_on_the_more_serious():
    req = [{"text": "la condotta", "status": "integrato"}]
    records = {A323: {"article": A323, "side": "threat", "charged": 1, "rubrica": "Bancarotta semplice", "requisites": req},
               A322: {"article": A322, "side": "threat", "charged": 2, "rubrica": "Bancarotta fraudolenta",
                      "requisites": req}}
    assert P.heaviest([A323, A322], [ROW_322, ROW_323]) == A322
    got = LM.charge_rites(records, [ROW_322, ROW_323], {"rito": "penale"})
    assert got and got[0]["charge"] == A322 and "dieci anni" in got[0]["pena"]


def _charged_inp(**over):
    inp = T361._accused_inp(**over)
    for n in inp["norms"]:
        if n["article"] == "612 c.p.":
            n["fit_no_verified"] = True           # a «no» the fit gave in an earlier answer: no effect on a charge
    inp["frame_charged"] = ["582 c.p.", "612 c.p."]
    return inp


@pytest.mark.parametrize("ordered", ["true", "false"])
def test_part1_on_the_defence_side_every_charged_article_is_the_fixed_charge(monkeypatch, ordered):
    monkeypatch.setenv(L.LIST_FLAG, ordered)
    inp = _charged_inp()
    cands, others = L.line_candidates(inp)
    charged = [c for c in cands if c.get("charged")]
    assert [c["article"] for c in charged] == ["582 c.p.", "612 c.p."]
    assert all(c["road"] == "addebito definito" and not c["fit_no"] for c in charged)
    fixed = L.fixed_charge(inp, cands)
    assert fixed["fixed"] and fixed["article"] == "582 c.p." and len(fixed["charged_ids"]) == 2
    text = L.human_text(inp, cands, others)
    assert "sono l'addebito definito" in text and "582 c.p., 612 c.p." in text


def test_part1_the_reply_cannot_exclude_a_charged_article():
    inp = _charged_inp()
    cands, others = L.line_candidates(inp)
    fixed = L.fixed_charge(inp, cands)
    first, second = fixed["charged_ids"]
    items = [{"id": first, "ruolo": "esclusa", "perche": "x"}, {"id": second, "ruolo": "esclusa", "perche": "y"}]
    got = L.check_roles(items, cands, others, charge_id=first, fixed_id=first, charged_ids=fixed["charged_ids"])
    roles = {r["id"]: r["ruolo"] for r in got["roles"]}
    assert roles[first] == "linea" and roles[second] == "subordinata" and got["charge_forced"] == first
    left_out = L.check_roles([], cands, others, charge_id=first, fixed_id=first, charged_ids=fixed["charged_ids"])
    assert {r["id"]: r["ruolo"] for r in left_out["roles"]} == {first: "linea", second: "subordinata"}


def test_part1_a_claimant_s_step_is_as_before():
    inp = T36._inp(frame_charged=["901 c.c."])
    assert L.frame_charged(inp) == [] and not any(c.get("charged") for c in L.line_candidates(inp)[0])


# --- Part 2: the procedural search's first result -------------------------------------------------------------------------

def _proc_state():
    return {"posture": {"family": "civile", "role": "convenuto"},
            "records": {"9001 c.c.": {"grade": 3}, "700 c.p.c.": {"grade": 1, "dropped": "grado 1"},
                        "702 c.p.c.": {"grade": 1, "dropped": "grado 1"}, "669-bis c.p.c.": {"grade": 2}},
            "applicability": {"verdicts": {"9001 c.c.": {"fit": "si", "state": "verified", "failing": "", "why": "",
                                                         "contradicts": []}}},
            "procedural_search": {"events": [{"sentence": "S3", "name": "ricorso cautelare",
                                              "top": [["700 c.p.c.", 0.9], ["702 c.p.c.", 0.4]]},
                                             {"sentence": "S5", "name": "altro", "top": [["669-bis c.p.c.", 0.8]]}],
                                  "places": {"placed": [{"article": "702 c.p.c.", "why": "cap"}], "in_cap": [],
                                             "over_limit": []}}}


def test_part2_a_first_result_graded_1_is_delivered_a_second_is_not(monkeypatch):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    state = _proc_state()
    out = FF.writer_material(state, {"lines": ["9001 c.c."], "general_part": [], "grade3": [], "grade2": []})
    assert out["procedural"][:2] == ["700 c.p.c.", "669-bis c.p.c."] and "702 c.p.c." not in out["procedural"]
    log = state["writer_approved"]
    assert log["procedural_first"][0] == {"event": "S3", "article": "700 c.p.c.", "grade": 1}
    assert {"article": "702 c.p.c.", "why": "scheda esclusa: grado 1"} in log["procedural_left"]


def test_part2_a_first_result_of_another_rito_or_removed_is_not_delivered(monkeypatch):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    state = _proc_state()
    state["procedural_search"]["events"][0]["top"] = [["324 c.p.p.", 0.9]]
    state["fit_removed"] = [{"article": "669-bis c.p.c."}]
    got, _ = FF.procedural_group(state, set(), first := [])
    assert "324 c.p.p." not in got and "669-bis c.p.c." not in got and first == []


# --- 3b: a special law's article with its own law ---------------------------------------------------------------------------

def test_part3b_a_law_s_article_keeps_its_law():
    assert flow.offence_id("640 c.p.") == "640" and flow.offence_id(A323) == A323
    assert flow.offence_label("640") == "640 c.p." and flow.offence_label(A323) == A323
    records = {A323: {"charged": 1, "rubrica": "Bancarotta semplice"}}
    kept, _ = P.procedure_offences(records, [])
    assert kept == [(A323, "Bancarotta semplice")]


def test_part3b_procedibilita_by_the_general_rule_and_the_head_with_its_law():
    facts = PF.law_facts(A323, [ROW_323])
    assert facts["procedibilita"] == PF.UFFICIO_DEFAULT and facts["querela"] is False and "due anni" in facts["pena"]
    line = PF.line(A323, "Bancarotta semplice", facts)
    assert line.startswith(f"- Bancarotta semplice (art. {A323}):") and "c.p.)" not in line.split(":")[0]
    assert "da verificare" not in line
    querela = _row("324", "Il fatto è punibile a querela della persona offesa con la reclusione fino a un anno.")
    assert PF.law_facts(f"324 {LAW}", [querela])["querela"] is True


def test_part3b_the_block_reads_its_facts_from_its_own_row():
    got = flow.offence_facts_of([(A323, "Bancarotta semplice")], [], [ROW_323])
    assert got[A323]["procedibilita"] == PF.UFFICIO_DEFAULT
    lines = RC._fact_lines([], [(A323, "Bancarotta semplice")], True, got)
    assert lines and f"(art. {A323})" in lines[0] and "non lette" not in lines[0]


# --- 3c: an opinion's empty heading ---------------------------------------------------------------------------------------

def test_part3c_an_empty_heading_in_an_opinion_goes_with_the_same_protections():
    text = ("## Fatti\nCaio fu aggredito da Beta.\n\n## Diritto\nLa difesa richiede proporzione.\n\n"
            "**Rischi per la tesi dell'eccesso colposo:**\n\n## Conclusioni\nSi conclude.")
    log = {}
    out = AD.heading_tidy(text, log)
    assert "Rischi per la tesi" not in out and log["empty_headings_removed"] and "## Conclusioni" in out
    kept = "Rischi:\n- il primo\n- il secondo"
    assert AD.heading_tidy(kept, {}) == kept                        # a heading with its list under it stays
    head = "**Tribunale di Alfa**\n\n## Fatti\nTesto."
    assert AD.heading_tidy(head, {}) == head                        # before the body: never removed


def test_part3c_the_act_tidy_is_unchanged():
    text = "Il difensore espone.\n\n## Motivi\n\n## Conclusioni\nSi chiede l'assoluzione."
    got = AD.act_tidy(text, log := {})
    assert "## Motivi" not in got and "## Conclusioni" in got and log["empty_headings_removed"] == ["## Motivi"]
    assert AD.act_tidy("Il difensore espone.\n\nMotivi:\n\n## Conclusioni\nSì.", {}).count("Motivi:") == 1


# --- the whole build ------------------------------------------------------------------------------------------------------

def test_docs_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "79.19.40.42" in flags
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "79.19.40.42" in limits
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (flow.CHARGE_FATE_WHY, flow.CHARGE_RECORD_KEPT, RC.CHARGE_MISSING_LINE[:40], L.CHARGE_FIXED_MANY[:40]):
        assert text in copy, text


def test_the_protected_files_are_unchanged():
    import subprocess
    got = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json", "data/act_by_stage.json"], cwd=ROOT)
    assert got.returncode == 0
