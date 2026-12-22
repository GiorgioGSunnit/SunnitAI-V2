"""79.19.40.55.1: a chosen, bound or note-level lead the corpus holds is offered to the line step (Repair 1), a branch not
settled stands as the «linea» when the chosen lead is not offered (Repair 2), one shared full list of article suffixes
under ARTICLE_SUFFIXES_FULL (Repair 3). Invented notes, invented facts, invented article texts: no real note, no test
case."""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

from src.rag import analysis_step as AS
from src.rag import case_frame as CF
from src.rag import cenni
from src.rag import distinction_notes as DN
from src.rag import line_step as LS
from src.rag import must_use as MU
from src.rag import suffixes_full as SX
from src.rag import verbose_logger
from test_v79_19_40_53 import branch

ROOT = Path(__file__).resolve().parent.parent
REF_55 = "5808576"          # VERSION 79.19.40.55: the reference the switch-off tests compare with

# invented article texts, served by a fake graph fetch -- the corpus «holds» them, retrieval did not return them
ROWS = {("1454", "c.c."): ("Diffida inventata", "Alla parte inadempiente l'altra può intimare per iscritto di adempiere "
                                                "in un congruo termine, decorso il quale il contratto è risolto."),
        ("56", "c.p."): ("Tentativo inventato", "Chi compie atti idonei, diretti in modo non equivoco a commettere un "
                                                "delitto, risponde di delitto tentato, se l'azione non si compie.")}


def fake_tools(documents):
    def fetch(refs):
        out = []
        for n, c in refs:
            if (str(n), str(c)) in ROWS:
                rub, text = ROWS[(str(n), str(c))]
                out.append({"_article": (str(n), str(c)), "d": {"id": "doc_" + c, "name": c},
                            "s": {"name": f"{n}.0.0", "plain_text": text, "titolo_articolo": rub}})
        return out
    return fetch, (lambda subject, code: [])


def judge_for(chosen):
    """The fact call: every note fact on the first sentence; branch «chosen» (1-based) met, the others not."""
    def judge(messages, max_tokens):
        human = messages[-1].content
        sid = re.findall(r"^(S\d+) ", human, re.MULTILINE)[0]
        out = []
        for block in human.split("\n\n[")[1:]:
            obj = {"nota": re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)}
            for key, text in re.findall(r"^([FN]\d|B\d+\.W\d+) (.+)$", block, re.MULTILINE):
                obj[key] = sid if key.startswith("F") or key.startswith(f"B{chosen}.") else "no"
            out.append(obj)
        return json.dumps(out)
    return judge


CIVIL_NOTE = {"id": "caparra_rami", "status": "draft", "rito": ["civile"], "min_groups": 1,
              "title": "Caparra: recesso o diffida", "groups": [["1385 c.c."]], "fetch": ["1454 c.c."],
              "facts": ["Una parte ha versato una caparra."],
              "branches": [branch("recesso", ["Chi ha versato recede."], "1385 c.c.", "Recesso"),
                           branch("diffida", ["Chi ha versato ha intimato di adempiere."], "1454 c.c.", "Diffida")],
              "text": "Testo inventato."}
PENAL_NOTE = {"id": "cassa_tentativo", "status": "draft", "rito": ["penale"], "min_groups": 1,
              "title": "Cassa: consumato o tentato", "groups": [["646 c.p."]], "fetch": ["56 c.p."],
              "facts": ["Qualcuno custodiva la cassa."],
              "branches": [branch("consumato", ["Il denaro è uscito dalla cassa."], "646 c.p.", "Consumato"),
                           branch("tentato", ["Il denaro non è mai uscito dalla cassa."], "56 c.p.", "Tentato")],
              "text": "Testo inventato."}
ON = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "NOTE_BRANCHES": "true", "LINE_STEP": "true",
      "NOTES_DIR_LOAD": "true"}


def _case(module, env):
    M = __import__(module)

    class C:
        pass
    c = C()
    for k in dir(M):
        if not k.startswith("__"):
            setattr(c, k, getattr(M, k))
    c.ENV = {**dict(getattr(M, "ENV", None) or {}), **env}
    return c


def _run(monkeypatch, tmp_path, note, module, chosen, serve=True, env=None):
    import _fixture_79_15_0 as H
    where = tmp_path / "note"
    where.mkdir(parents=True, exist_ok=True)
    (where / "a.json").write_text(json.dumps([note], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    DN._DIR_MERGED.clear()
    monkeypatch.setattr(DN, "_facts_call", judge_for(chosen))
    monkeypatch.setattr(DN, "data_notes", lambda: [])          # the invented note only
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    if serve:
        monkeypatch.setattr(cenni, "graph_tools", fake_tools)
    return H.run(monkeypatch, tmp_path, _case(module, {**ON, **(env or {})}))


def _failed(run):
    return [f for f in run["failed"] if not f.startswith(("decompose_fetch:", "general_fetch:"))]


def _one(run, event):
    got = [d for d, _ in run["by"].get(event) or []]
    assert len(got) == 1, (event, got)
    return got[0]


# --- Repair 1: the two shapes, traced in a full answer ------------------------------------------------------------------

def test_a_civil_lead_read_not_retrieved_is_offered_and_leads(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, CIVIL_NOTE, "test_v79_15_0_fixture_civil", 2)
    assert run["answer"].strip() and not _failed(run)
    assert run["state"]["decompose_why"]["1454 c.c."] == "undecomposed"         # the cause: read, no record
    branches = _one(run, DN.BRANCHES_EVENT)
    assert branches["lead"] == ["1454 c.c."] and branches["held"]["lead"] == ["1454 c.c."]
    assert "why_not_held" not in branches["held"]
    cands = _one(run, "line_candidates")["candidates"]
    lead = next(c for c in cands if c["article"] == "1454 c.c.")
    assert lead["road"] == "nota di distinzione: linea" and lead["text_chars"] > 0
    assert _one(run, "line_step")["lead"] == "1454 c.c."            # the fake model fails: the settled branch leads
    print("CIVIL", json.dumps(branches["held"], ensure_ascii=False), json.dumps(lead, ensure_ascii=False))


def test_a_penal_general_part_lead_is_kept_out_by_its_rule_and_still_required(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, PENAL_NOTE, "test_v79_15_0_fixture_penal", 2, env={"LINE_LIST_ORDER": "true"})
    assert run["answer"].strip() and not _failed(run)
    assert run["state"]["decompose_why"]["56 c.p."] == "gated"                  # the cause: c.p. Libro I, gated
    branches = _one(run, DN.BRANCHES_EVENT)
    assert branches["held"]["lead"] == []
    assert branches["held"]["why_not_held"] == {"56 c.p.": LS.LEAD_RULE_NON_OFFENCE}
    assert "56 c.p." not in [c["article"] for c in _one(run, "line_candidates")["candidates"]]
    state = run["state"]
    assert "56 c.p." in DN.writer_labels(state)                                  # handed to the writer
    assert "56 c.p." in DN.must_use_articles(state)                              # required by WRITER_MUST_USE
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    need = MU.required(state, None, DN.writer_labels(state))
    assert "56 c.p." in need["articles"] and "56 c.p." in need["from_notes"]
    print("PENAL", json.dumps(branches["held"], ensure_ascii=False))


def test_a_lead_the_corpus_does_not_hold_is_not_offered_logged_nothing_breaks(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, CIVIL_NOTE, "test_v79_15_0_fixture_civil", 2, serve=False)
    assert run["answer"].strip() and not _failed(run)
    branches = _one(run, DN.BRANCHES_EVENT)
    assert branches["held"]["lead"] == [] and branches["held"]["why_not_held"] == {"1454 c.c.": DN.LEAD_UNREAD}
    assert "1454 c.c." not in [c["article"] for c in _one(run, "line_candidates")["candidates"]]


def test_the_chosen_record_lead_stays_as_on_55(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, CIVIL_NOTE, "test_v79_15_0_fixture_civil", 1)
    branches = _one(run, DN.BRANCHES_EVENT)
    assert branches["held"] == {"lead": ["1385 c.c."], "subordinate": ["1454 c.c."]} or \
        branches["held"] == {"lead": ["1385 c.c."], "subordinate": []}
    assert DN.LEAD_ROWS_KEY not in run["state"] or "1385 c.c." not in run["state"][DN.LEAD_ROWS_KEY]


# --- Repair 1: the pieces ----------------------------------------------------------------------------------------------

def _row(n, c, text="Testo inventato dell'articolo.", rub="Rubrica inventata"):
    return {"_article": (n, c), "s": {"name": f"{n}.0.0", "plain_text": text, "titolo_articolo": rub},
            "d": {"id": "d", "name": c}}


@pytest.fixture
def leads_on(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    monkeypatch.setattr(DN, "notes", lambda: [dict(CIVIL_NOTE)])


def test_keep_lead_rows_keeps_the_leads_no_live_record_holds(leads_on):
    from src.rag import interactive_flow as flow
    state = {"distinction_prefetch": {"notes": ["caparra_rami"], "articles": ["1454 c.c.", "1385 c.c."]},
             "records": {"1385 c.c.": {"article": "1385 c.c."}}}
    have = {flow._key(("1454", "c.c.")): _row("1454", "c.c."), flow._key(("1385", "c.c.")): _row("1385", "c.c.")}
    keys = {"1454 c.c.": flow._key(("1454", "c.c.")), "1385 c.c.": flow._key(("1385", "c.c."))}
    got = DN.keep_lead_rows(state, have, keys, {}, {"1454 c.c.": "undecomposed"})
    assert list(got) == ["1454 c.c."] and state[DN.LEAD_ROWS_KEY] == got
    state.pop(DN.LEAD_ROWS_KEY)          # a live record removed by the fit: kept too
    got = DN.keep_lead_rows(state, have, keys, {}, {"1385 c.c.": "fit_removed", "1454 c.c.": "abrogated"})
    assert list(got) == ["1385 c.c."]


def test_keep_lead_rows_with_the_switch_off_keeps_nothing(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "false")
    state = {"distinction_prefetch": {"notes": ["caparra_rami"], "articles": ["1454 c.c."]}}
    assert DN.keep_lead_rows(state, {}, {}, {}, {}) == {} and DN.LEAD_ROWS_KEY not in state


def test_a_lead_the_fit_said_no_to_is_offered_with_its_judgment(leads_on):
    from src.rag import interactive_flow as flow
    state = {"lang": "it", "rows": [], "applicability": {"verdicts": {"1454 c.c.": {"fit": "no", "state": "verified",
                                                                                     "why": "non pertinente"}}},
             DN.LEAD_ROWS_KEY: {"1454 c.c.": flow._compact_row(_row("1454", "c.c."))}}
    n = DN.lead_norm(state, {"frame": {}}, "1454 c.c.")
    assert n["no_record"] and n["fed_source"] == DN.LEAD_SOURCE and n["fit_no_verified"]
    inp = {"frame": {}, "norms": [], "graded": [], "sentences": [],
           "distinction": {"lead": ["1454 c.c."], "branch_lead": ["1454 c.c."], "lead_norms": [n]}}
    cands, _ = LS.line_candidates(inp)
    c = next(x for x in cands if x["article"] == "1454 c.c.")
    assert c["note_lead"] and c["note_branch_lead"] and c["no_record"] and c["fit_no"]
    got = LS.check_roles([{"id": c["id"], "ruolo": "linea", "perche": "p"}], cands, [])
    assert got["roles"][0]["ruolo"] == "linea"                  # the fit's «no» never refuses a lead


def test_lead_norm_none_without_a_row():
    assert DN.lead_norm({"rows": []}, {"frame": {}}, "1454 c.c.") is None


def test_note_lead_norm_shapes_as_a_fed_article():
    n = AS.note_lead_norm({"rows": []}, {"frame": {}}, "1454 c.c.", _row("1454", "c.c.", rub="Diffida inventata"), "x")
    assert n["article"] == "1454 c.c." and n["rubrica"] == "Diffida inventata" and n["text"]
    assert n["no_record"] and n["fed_source"] == "x" and not n.get("fit") and not n.get("fit_no_verified")


def test_the_role_rules(monkeypatch):
    A = LS._A()
    assert LS.lead_rule({"article": "640 c.p."}, {}, heavier=["640 c.p."]) == LS.LEAD_RULE_HEAVIER
    assert LS.lead_rule({"article": "56 c.p.", A.DEFENCE_GENERAL: True}, {}) == LS.LEAD_RULE_NON_OFFENCE
    monkeypatch.setattr(LS, "penal_view", lambda inp: True)
    assert LS.lead_rule({"article": "56 c.p."}, {}) == LS.LEAD_RULE_NON_OFFENCE
    monkeypatch.setattr(LS, "penal_view", lambda inp: False)
    assert LS.lead_rule({"article": "56 c.p."}, {}) == ""
    cands = [{"id": "C1", "article": "646 c.p."}, {"id": "C2", "article": "640 c.p."}]
    monkeypatch.setattr(LS, "fixed_charge", lambda inp, c: {"id": "C1", "article": "646 c.p.", "fixed": True})
    assert LS.lead_rule({"article": "640 c.p."}, {}, cands=cands) == LS.LEAD_RULE_CHARGE.format(article="646 c.p.")
    assert LS.lead_rule({"article": "646 c.p."}, {}, cands=cands) == ""
    monkeypatch.setattr(LS, "fixed_charge", lambda inp, c: {})
    monkeypatch.setattr(LS, "fixed_act", lambda inp, c: {"id": "C1", "article": "21 l. 241/1990", "fixed": True})
    assert LS.lead_rule({"article": "3 l. 241/1990"}, {}, cands=cands) == \
        LS.LEAD_RULE_ACT.format(article="21 l. 241/1990")


def test_held_check_names_a_fixed_charge_and_keeps_the_lead_offered(monkeypatch):
    monkeypatch.setattr(LS, "fixed_charge", lambda inp, c: {"id": "C1", "article": "646 c.p.", "fixed": True})
    norm = {"article": "640 c.p.", "text": "t", "rubrica": "r"}
    inp = {"frame": {}, "norms": [norm], "graded": [], "sentences": [], "distinction": {"lead": ["640 c.p."]}}
    why = DN.held_check(inp, ["640 c.p."], {}, [], {DN.identity("640 c.p."): norm})
    assert why == {"640 c.p.": LS.LEAD_RULE_CHARGE.format(article="646 c.p.")}
    assert "640 c.p." in [c["article"] for c in LS.line_candidates(inp)[0]]


def test_a_view_rule_no_longer_keeps_a_lead_out(monkeypatch):
    monkeypatch.setattr(LS, "other_contract", lambda label, ct: label == "1655 c.c.")
    norm = {"article": "1655 c.c.", "text": "t", "rubrica": "r"}
    inp = {"frame": {}, "norms": [norm], "graded": [], "sentences": [], "contract_type": {"article": "1470 c.c."},
           "distinction": {"lead": ["1655 c.c."]}}
    assert "1655 c.c." in [c["article"] for c in LS.line_candidates(inp)[0]]


# --- Repair 2 ----------------------------------------------------------------------------------------------------------

def _cands(*specs):
    return [{"id": f"C{i}", "article": a, "rubrica": "", "grade": 3, "road": "r", **kw}
            for i, (a, kw) in enumerate(specs, 1)]


def test_a_branch_not_settled_named_linea_is_demoted_when_the_chosen_lead_is_offered(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, **k: seen.append((e, d)))
    cands = _cands(("646 c.p.", {"note_lead": True, "note_branch_lead": True}), ("624 c.p.", {"note_sub": True}))
    got = LS.check_roles([{"id": "C2", "ruolo": "linea", "perche": "p"}], cands, [], branch_sub=["C2"],
                         branch_lead=["C1"])
    assert [(r["id"], r["ruolo"]) for r in got["roles"]][:2] == [("C1", "linea"), ("C2", "subordinata")]
    assert [d["outcome"] for e, d in seen if e == LS.BRANCH_SUB_EVENT] == ["subordinata", "lead_set"]


def test_a_branch_not_settled_named_linea_stands_when_the_chosen_lead_is_not_offered(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, **k: seen.append((e, d)))
    cands = _cands(("646 c.p.", {}), ("624 c.p.", {"note_sub": True}))
    got = LS.check_roles([{"id": "C2", "ruolo": "linea", "perche": "p"}], cands, [], branch_sub=["C2"])
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C2", "linea")]
    assert [d["outcome"] for e, d in seen if e == LS.BRANCH_SUB_EVENT] == [LS.BRANCH_SUB_KEPT]


# --- Repair 3 ----------------------------------------------------------------------------------------------------------

FORMS = [("21-nonies", "21", "nonies"), ("21-novies", "21", "nonies"), ("2-undecies", "2", "undecies"),
         ("600-quinquiesdecies", "600", "quinquiesdecies")]


def _module_55(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_55}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_55.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}55_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    return mod


def test_the_shared_list():
    assert SX.FULL[:2] == ("bis", "ter") and "octiesdecies" in SX.FULL and {"novies", "nonies"} <= set(SX.FULL)
    assert SX.position("novies") == SX.position("nonies") == 8 and SX.position("octiesdecies") == 17
    assert SX.canonical_text("21-novies") == "21-nonies" and CF._SUFFIXES_FULL == SX.ALT
    assert SX.ALT.index("quaterdecies") < SX.ALT.index("|quater|")


def _readers():
    from src.rag import (act_drafting, ccnl_path, claims_first, comma_material, edge_expand, interactive_flow,
                         limiting, opinion_writer, stage_title)
    return {
        "case_frame._frase_articles": lambda m, f, n, s: [x["number"] for x in
                                                          m._frase_articles(f"contestato l'art. {f} c.p.")],
        "case_frame.marked_numbers": lambda m, f, n, s: [x[0] for x in m.marked_numbers(f"art. {f} c.p.")],
        "case_frame.chunk_numbers": lambda m, f, n, s: sorted(m.chunk_numbers(f"art. {f} c.p.")),
        "ccnl_path.article_headings": lambda m, f, n, s: [x[1] for x in m.article_headings(f"Art. {f} - Titolo\n")],
        "interactive_flow.bare_article": lambda m, f, n, s: m.bare_article({"name": f"art. {f}"}),
        "opinion_writer.grade_words_out": lambda m, f, n, s: m.grade_words_out(f"art. {f} c.p., grado 3")[0],
        "comma_material.comma_labels": lambda m, f, n, s: m.comma_labels(["1. Primo.", f"{f}. Altro."], "numbered"),
        "comma_material.comma_order": lambda m, f, n, s: m.comma_order(f),
        "followup.bare": lambda m, f, n, s: [x.group(1) for x in (m._BARE_ART_FULL_RE if SX.on() else
                                                                  m._BARE_ART_RE).finditer(f"l'art. {f}")],
        "act_drafting.labels_out": lambda m, f, n, s: m.labels_out(f"come da art. {f}.1.0 del codice"),
        "stage_title._order": lambda m, f, n, s: m._order(f),
        "edge_expand._number": lambda m, f, n, s: m._number(f),
        "edge_expand._label_ref": lambda m, f, n, s: m._label_ref(f"{f} c.p."),
        "limiting.number_of": lambda m, f, n, s: m.number_of(f"{f}.1.0"),
        "limiting.order": lambda m, f, n, s: m.order(f),
        "limiting.names_number": lambda m, f, n, s: m.names_number(f"l'art. {f} del codice", f"{n}-{s}"),
        "claims_first.numbers": lambda m, f, n, s: sorted(m.numbers(f"art. {f} c.p.")),
    }, {"case_frame": CF, "ccnl_path": ccnl_path, "interactive_flow": interactive_flow,
        "opinion_writer": opinion_writer, "comma_material": comma_material, "act_drafting": act_drafting,
        "stage_title": stage_title, "edge_expand": edge_expand, "limiting": limiting, "claims_first": claims_first,
        "followup": __import__("src.rag.followup", fromlist=["x"])}


def _whole(place, got, n, s):
    """The number read whole, «novies» as «nonies»."""
    whole = f"{n}-{s}"
    flat = f"{n}{s}"
    checks = {
        "case_frame._frase_articles": lambda g: g == [whole],
        "case_frame.marked_numbers": lambda g: g == [flat],
        "case_frame.chunk_numbers": lambda g: flat in g,
        "ccnl_path.article_headings": lambda g: g in ([f"Art. {whole}"], [whole]),
        "interactive_flow.bare_article": lambda g: g is True,
        "opinion_writer.grade_words_out": lambda g: "grado" not in g and s in SX.canonical_text(g),
        "comma_material.comma_labels": lambda g: g[-1] == whole,
        "comma_material.comma_order": lambda g: g == (int(n), SX.position(s)),
        "followup.bare": lambda g: len(g) == 1 and SX.canonical_text(g[0].lower()) == whole,
        "act_drafting.labels_out": lambda g: ".1.0" not in g and s in SX.canonical_text(g),
        "stage_title._order": lambda g: g == (int(n), SX.position(s)),
        "edge_expand._number": lambda g: g == int(n) + SX.position(s) / 100,
        "edge_expand._label_ref": lambda g: g is not None and s in SX.canonical_text(str(g[0]).lower()),
        "limiting.number_of": lambda g: g == whole,
        "limiting.order": lambda g: g == int(n) + SX.position(s) / 100,
        "limiting.names_number": lambda g: g is True,
        "claims_first.numbers": lambda g: whole in g,
    }
    return checks[place](got)


@pytest.mark.parametrize("form,n,s", FORMS)
def test_with_the_switch_on_every_place_reads_the_number_whole(monkeypatch, form, n, s):
    monkeypatch.setenv("ARTICLE_SUFFIXES_FULL", "true")
    readers, mods = _readers()
    bad = {}
    for place, read in readers.items():
        got = read(mods[place.split(".")[0]], form, n, s)
        if not _whole(place, got, n, s):
            bad[place] = got
    assert bad == {}


@pytest.mark.parametrize("form,n,s", FORMS)
def test_with_the_switch_off_every_place_reads_as_on_55(tmp_path, monkeypatch, form, n, s):
    monkeypatch.delenv("ARTICLE_SUFFIXES_FULL", raising=False)
    readers, mods = _readers()
    light = ("case_frame", "ccnl_path", "comma_material", "act_drafting", "stage_title", "edge_expand", "limiting",
             "claims_first", "followup")
    old = {name: _module_55(tmp_path, name) for name in light}
    for place, read in readers.items():
        name = place.split(".")[0]
        if name in old:
            assert read(mods[name], form, n, s) == read(old[name], form, n, s), place
    # the two large modules: their .55 patterns, unchanged objects with the switch off
    from src.rag import interactive_flow, opinion_writer
    src_flow = subprocess.run(["git", "show", f"{REF_55}:src/rag/interactive_flow.py"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
    assert "_BARE_ARTICLE_RE = re.compile(" in src_flow and interactive_flow._BARE_ARTICLE_RE.pattern.startswith(
        r"^\s*(?:(?:l['’]\s*)?(?:art(?:icol[oi]|t)?\.?)\s*)?\d+(?:\s*-?\s*(?:bis|ter|quater|quinquies|sexies|septies|")
    assert readers["interactive_flow.bare_article"](interactive_flow, form, n, s) == (form == "21-novies")
    assert "octies|novies|" in opinion_writer._ARTICLE_REF and "undecies" not in opinion_writer._ARTICLE_REF
    assert readers["opinion_writer.grade_words_out"](opinion_writer, form, n, s) == opinion_writer.grade_words_out(
        f"art. {form} c.p., grado 3")[0]


# --- docs --------------------------------------------------------------------------------------------------------------

def test_the_limits_flags_and_the_copy():
    assert "79.19.40.55.1" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "79.19.40.55.1" in (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("LEAD_UNREAD", "LEAD_NOT_OFFERED", "BRANCH_SUB_KEPT", "LEAD_RULE_HEAVIER", "LEAD_RULE_NON_OFFENCE",
                 "LEAD_RULE_CHARGE", "LEAD_RULE_ACT"):
        assert name in copy
